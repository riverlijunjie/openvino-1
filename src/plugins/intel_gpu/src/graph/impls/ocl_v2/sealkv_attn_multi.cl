// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV K7: causal attention of multi-token steps (prefill, chunked prefill, mixed batches). A work-group of
// 2 * SEALKV_GQA subgroups takes one tile of up to 16 consecutive query tokens of one sequence for one kv head;
// subgroup sg handles query head h * G + sg % G for the 8 queries starting at q_start + 8 * (sg / G).
// History rows (pos < past) are read in the state the slot table gives (slot >= 0: dense pool,
// slot < 0: sealed cache page decoded while staging), rows of this step (pos >= past) from CUR_KV.
// Per 16-row page the work-group stages K and V as f16 in the DPAS operand layouts, then each subgroup computes
// S = Q K^T (8 queries x 16 keys) and O += P V with intel_sub_group_f16_f16_matrix_mad_k16 (online softmax in base 2).
// Dispatch: gws = [32 * SEALKV_GQA, SEALKV_KV_HEADS, n_qtiles], lws = [32 * SEALKV_GQA, 1, 1]; qtiles[2 t] = (seq, q_start)

#include "sealkv_common.cl"

#ifdef cl_intel_subgroup_local_block_io
#    pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#    define SK_SLM_W8(p, v) intel_sub_group_block_write8((__local uint*)(p), v)
#    define SK_SLM_R8(p) intel_sub_group_block_read8((const __local uint*)(p))
#else
#    define SK_SLM_W8(p, v) FUNC_CALL(sk_slm_w8)(p, v)
#    define SK_SLM_R8(p) FUNC_CALL(sk_slm_r8)(p)
inline void FUNC(sk_slm_w8)(__local uint* p, uint8 v) {
    const uint l = get_sub_group_local_id();
    p[l] = v.s0;
    p[16 + l] = v.s1;
    p[32 + l] = v.s2;
    p[48 + l] = v.s3;
    p[64 + l] = v.s4;
    p[80 + l] = v.s5;
    p[96 + l] = v.s6;
    p[112 + l] = v.s7;
}
inline uint8 FUNC(sk_slm_r8)(const __local uint* p) {
    const uint l = get_sub_group_local_id();
    return (uint8)(p[l], p[16 + l], p[32 + l], p[48 + l], p[64 + l], p[80 + l], p[96 + l], p[112 + l]);
}
#endif

#define SK_G SEALKV_GQA
#define SK_QT 8
#define SK_NSG (2 * SK_G)
#define SK_LOG2E 1.4426950408889634f
#define SK_UNROLL __attribute__((opencl_unroll_hint))

inline uint FUNC(sk_pack2)(float a, float b) {
    return as_uint(convert_half2_rte((float2)(a, b)));
}

// 10-bit window of channel c in a sealed row (cyclic stream of 4 * bits 32-bit words).
inline uint FUNC(sk_win)(const __global uint* row, uint bits, uint c) {
    const uint o = bits * c;
    const uint wi = o >> 5;
    const uint sh = o & 31;
    uint v = row[wi] >> sh;
    if (sh > 22)
        v |= row[(wi + 1) & (bits * 4 - 1)] << (32 - sh);
    return v & 1023u;
}

// Mean of channel c of a sealed page: m * (u_c - 8).
inline float FUNC(sk_mean_c)(const __global uchar* page, uint bits, uint c) {
    const uint w = ((const __global uint*)(page + SK_MEAN_OFF(bits)))[c >> 3];
    const float m = FUNC_CALL(sk_bf16)(((const __global ushort*)(page + SK_MSCALE_OFF(bits)))[0]);
    return m * (float)((int)((w >> (4 * (c & 7))) & 15u) - 8);
}

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_attn_multi)(const __global half* query,
                          const __global uchar* key_cache,
                          const __global uchar* value_cache,
                          const __global int* past_lens,
                          const __global int* subsequence_begins,
                          const __global int* block_indices,
                          const __global int* block_indices_begins,
                          const __global int* slot_table,
                          const __global half* pool,
                          const __global half* cur_kv,
                          const __global uint* qtiles,
                          __global half* output,
                          uint q_pitch,
                          uint q_offset,
                          uint out_pitch,
                          uint out_offset) {
    SK_DECLARE_V64;
    // kq[p * 16 + n] = (K[n][2p], K[n][2p + 1]); vq[j * 128 + i * 16 + n] = (V[2i][16j + n], V[2i + 1][16j + n])
    __local uint kq[8 * 128];
    __local uint vq[8 * 128];
    __local float lut[1024];
    __local float xs[SK_NSG][SK_D];

    const uint lane = get_sub_group_local_id();
    const uint sg = get_sub_group_id();
    const uint g = sg % SK_G;
    FUNC_CALL(sk_fill_lut)(sk_v64, lut, get_local_id(0), 16 * SK_NSG);
    const uint h = get_global_id(1);
    const uint task = get_global_id(2);
    const uint s = qtiles[2 * task];
    const uint q_tile = qtiles[2 * task + 1];
    const uint q_start = q_tile + SK_QT * (sg / SK_G);
    const uint P = (uint)past_lens[s];
    const uint sb = (uint)subsequence_begins[s];
    const uint q_len = (uint)subsequence_begins[s + 1] - sb;
    const uint N = P + q_len;
    const uint hq = h * SK_G + g;

    // Q tile as the A operand of S = Q K^T: qa[j][m] on lane k = Q'[m][16j + k] (rotated, scaled to base 2).
    short8 qa[8];
    SK_UNROLL for (uint m = 0; m < SK_QT; m++) {
        float x[8];
        if (q_start + m < q_len) {
            FUNC_CALL(sk_load_row8)(query + q_offset + (size_t)(sb + q_start + m) * q_pitch + hq * SK_D, x);
        } else {
            SK_UNROLL for (uint c = 0; c < 8; c++) x[c] = 0.0f;
        }
        FUNC_CALL(sk_rotate)(x);
        SK_UNROLL for (uint c = 0; c < 8; c++) xs[sg][lane * 8 + c] = x[c] * (SEALKV_SCALE * SK_LOG2E);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        SK_UNROLL for (uint j = 0; j < 8; j++) qa[j][m] = as_short(convert_half_rte(xs[sg][16 * j + lane]));
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

    float8 o[8];
    float mrun[SK_QT], zl[SK_QT];
    SK_UNROLL for (uint m = 0; m < SK_QT; m++) {
        mrun[m] = -INFINITY;
        zl[m] = 0.0f;
    }
    SK_UNROLL for (uint j = 0; j < 8; j++) o[j] = (float8)(0.0f);

    const __global int* tbl = block_indices + block_indices_begins[s];
    const uint last = min(N - 1, P + min(q_tile + SK_QT * 2, q_len) - 1);
    for (uint p = 0; p <= last / SK_PAGE; p++) {
        const int blk = tbl[p];
        const int slot = slot_table[blk];
        const uint pos0 = p * SK_PAGE;
        // whole page from CUR_KV (rows of this step) or from one dense pool slot: uniform row stride (halves)
        const bool all_cur = pos0 >= P && pos0 + SK_PAGE <= N;
        const bool all_pool = slot >= 0 && pos0 + SK_PAGE <= P;
        const uint fstride = all_cur ? 2 * SEALKV_KV_HEADS * SK_D : SK_D;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint job = sg; job < 16; job += SK_NSG) {
            const uint j = job & 7;
            if (job < 8 && (all_cur || all_pool)) {
                const __global half* r0 = all_cur ? cur_kv + SK_CUR_ROW(sb + pos0 - P, SK_ROLE_K, h) : pool + SK_POOL_ROW(slot, SK_ROLE_K, h, 0);
                SK_SLM_W8(kq + j * 128, vload8(0, (const __global uint*)(r0 + lane * fstride + 16 * j)));
            } else if (all_cur || all_pool) {
                const __global ushort* r0 = (const __global ushort*)(all_cur ? cur_kv + SK_CUR_ROW(sb + pos0 - P, SK_ROLE_V, h)
                                                                            : pool + SK_POOL_ROW(slot, SK_ROLE_V, h, 0)) +
                                            16 * j + lane;
                uint pk[8];
                SK_UNROLL for (uint i = 0; i < 8; i++) pk[i] = (uint)r0[2 * i * fstride] | ((uint)r0[(2 * i + 1) * fstride] << 16);
                SK_SLM_W8(vq + j * 128, (uint8)(pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7]));
            } else if (job < 8) {
                // K chunk j, lane n = key row n
                const uint pos = p * SK_PAGE + lane;
                uint8 w = (uint8)(0u);
                if (pos < N) {
                    if (pos < P && slot < 0) {
                        const __global uchar* page = SK_KPAGE(key_cache, blk, h);
                        const __global uint* row = (const __global uint*)(page + lane * SEALKV_K_BITS * 16);
                        const float a = FUNC_CALL(sk_bf16)(((const __global ushort*)(page + SK_SCALE_OFF(SEALKV_K_BITS)))[lane]);
                        uint wv[8];
                        SK_UNROLL for (uint i = 0; i < 8; i++) {
                            const uint c0 = 16 * j + 2 * i;
                            const float v0 = a * lut[FUNC_CALL(sk_win)(row, SEALKV_K_BITS, c0)] + FUNC_CALL(sk_mean_c)(page, SEALKV_K_BITS, c0);
                            const float v1 = a * lut[FUNC_CALL(sk_win)(row, SEALKV_K_BITS, c0 + 1)] + FUNC_CALL(sk_mean_c)(page, SEALKV_K_BITS, c0 + 1);
                            wv[i] = FUNC_CALL(sk_pack2)(v0, v1);
                        }
                        w = (uint8)(wv[0], wv[1], wv[2], wv[3], wv[4], wv[5], wv[6], wv[7]);
                    } else {
                        const __global half* src = pos >= P ? cur_kv + SK_CUR_ROW(sb + pos - P, SK_ROLE_K, h) : pool + SK_POOL_ROW(slot, SK_ROLE_K, h, lane);
                        w = vload8(0, (const __global uint*)(src + 16 * j));
                    }
                }
                SK_SLM_W8(kq + j * 128, w);
            } else {
                // V chunk j, lane n = channel 16j + n
                const uint c = 16 * j + lane;
                const __global uchar* vpage = SK_VPAGE(value_cache, blk, h);
                const float mu = (slot < 0 && p * SK_PAGE < P) ? FUNC_CALL(sk_mean_c)(vpage, SEALKV_V_BITS, c) : 0.0f;
                float v[SK_PAGE];
                SK_UNROLL for (uint k = 0; k < SK_PAGE; k++) {
                    const uint pos = p * SK_PAGE + k;
                    float x = 0.0f;
                    if (pos < N) {
                        if (pos < P && slot < 0) {
                            const __global uint* row = (const __global uint*)(vpage + k * SEALKV_V_BITS * 16);
                            const float a = FUNC_CALL(sk_bf16)(((const __global ushort*)(vpage + SK_SCALE_OFF(SEALKV_V_BITS)))[k]);
                            x = a * lut[FUNC_CALL(sk_win)(row, SEALKV_V_BITS, c)] + mu;
                        } else {
                            const __global half* src = pos >= P ? cur_kv + SK_CUR_ROW(sb + pos - P, SK_ROLE_V, h) : pool + SK_POOL_ROW(slot, SK_ROLE_V, h, k);
                            x = (float)src[c];
                        }
                    }
                    v[k] = x;
                }
                SK_SLM_W8(vq + j * 128,
                          (uint8)(FUNC_CALL(sk_pack2)(v[0], v[1]),
                                  FUNC_CALL(sk_pack2)(v[2], v[3]),
                                  FUNC_CALL(sk_pack2)(v[4], v[5]),
                                  FUNC_CALL(sk_pack2)(v[6], v[7]),
                                  FUNC_CALL(sk_pack2)(v[8], v[9]),
                                  FUNC_CALL(sk_pack2)(v[10], v[11]),
                                  FUNC_CALL(sk_pack2)(v[12], v[13]),
                                  FUNC_CALL(sk_pack2)(v[14], v[15])));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // S[m] on lane n: query m, key 16p + n (base-2 logits)
        float8 sc = (float8)(0.0f);
        SK_UNROLL for (uint j = 0; j < 8; j++) {
            sc = intel_sub_group_f16_f16_matrix_mad_k16(qa[j], as_int8(SK_SLM_R8(kq + j * 128)), sc);
        }
        const uint kpos = p * SK_PAGE + lane;
        float pr[SK_QT], corr[SK_QT];
        SK_UNROLL for (uint m = 0; m < SK_QT; m++) {
            const bool ok = (q_start + m < q_len) && kpos < N && kpos <= P + q_start + m;
            const float l = ok ? sc[m] : -INFINITY;
            const float mn = fmax(mrun[m], sub_group_reduce_max(l));
            corr[m] = isinf(mrun[m]) ? 0.0f : native_exp2(mrun[m] - mn);
            pr[m] = (ok && !isinf(mn)) ? native_exp2(l - mn) : 0.0f;
            zl[m] = zl[m] * corr[m] + pr[m];
            mrun[m] = mn;
        }
        const float8 cv = (float8)(corr[0], corr[1], corr[2], corr[3], corr[4], corr[5], corr[6], corr[7]);
        const short8 pa = as_short8(convert_half8_rte((float8)(pr[0], pr[1], pr[2], pr[3], pr[4], pr[5], pr[6], pr[7])));
        SK_UNROLL for (uint j = 0; j < 8; j++) {
            o[j] = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(SK_SLM_R8(vq + j * 128)), o[j] * cv);
        }
    }

    // O[m][16j + n] = o[j][m] on lane n: normalize, transpose to lane -> 8 channels through SLM, rotate back.
    SK_UNROLL for (uint m = 0; m < SK_QT; m++) {
        const float zt = sub_group_reduce_add(zl[m]);
        const float inv = zt > 0.0f ? 1.0f / zt : 0.0f;
        SK_UNROLL for (uint j = 0; j < 8; j++) xs[sg][16 * j + lane] = o[j][m] * inv;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float x[8];
        SK_UNROLL for (uint c = 0; c < 8; c++) x[c] = xs[sg][lane * 8 + c];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        FUNC_CALL(sk_unrotate)(x);
        if (q_start + m < q_len) {
            __global half* dst = output + out_offset + (size_t)(sb + q_start + m) * out_pitch + hq * SK_D + lane * 8;
            SK_UNROLL for (uint c = 0; c < 8; c++) dst[c] = convert_half_rte(x[c]);
        }
    }
}
