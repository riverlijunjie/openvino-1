// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV K5: decode attention (one query token per sequence), split over context partitions. One subgroup handles the
// SEALKV_GQA query heads of one kv head for one partition of part_pages pages and writes unnormalized partial results
// (running max in base 2, sum, accumulator) that sealkv_attn_reduce combines. The SK_DW subgroups of a work-group take
// consecutive partitions of the same (sequence, kv head) and share the codebook in SLM.
// Per 16-token page: S = Q K^T and O += P V with intel_sub_group_f16_f16_matrix_mad_k16 (rows = query heads).
//   K (B operand, lane n = token n): sealed rows are decoded lane -> token into codebook values C10[w]; the row scale and
//   the mean term are applied to the logits: l = a_t * (q . C10[w_t]) + q . mean.
//   V (B operand, lane n <-> channel 8n + j of tile j): sealed rows are decoded lane -> channel into a_t * C10[w] + mean.
//   Dense pages (slot >= 0) are f16 rows of the pool; rows past the context are zeroed.
// Dispatch: gws = [16, SK_DW * ceil(p_max / SK_DW), num_seqs * SEALKV_KV_HEADS], lws = [16, SK_DW, 1]
// ml[((s * Hq + hq) * p_max + part) * 2 + {0,1}] = (max (log2 domain), sum); acc[((s * Hq + hq) * p_max + part) * 128 + c]

#include "sealkv_common.cl"

#define SK_G SEALKV_GQA
#define SK_HQ (SEALKV_KV_HEADS * SEALKV_GQA)
// 32-bit words of one sealed K row
#define SK_KW (SEALKV_K_BITS * 4)
#define SK_LOG2E 1.4426950408889634f
#define SK_UNROLL __attribute__((opencl_unroll_hint))
#define SK_DW 16
// DPAS rows: query heads rounded up to 1, 2, 4 or 8
#if SK_G == 1
#    define SK_M 1
#    define SK_AV short
#    define SK_CV float
#    define SK_C(v, g) (v)
#    define SK_ROWS(T, a) ((T)(a)[0])
#elif SK_G == 2
#    define SK_M 2
#    define SK_AV short2
#    define SK_CV float2
#    define SK_C(v, g) (v)[g]
#    define SK_ROWS(T, a) ((T)((a)[0], (a)[1]))
#elif SK_G <= 4
#    define SK_M 4
#    define SK_AV short4
#    define SK_CV float4
#    define SK_C(v, g) (v)[g]
#    define SK_ROWS(T, a) ((T)((a)[0], (a)[1], (a)[2], (a)[3]))
#else
#    define SK_M 8
#    define SK_AV short8
#    define SK_CV float8
#    define SK_C(v, g) (v)[g]
#    define SK_ROWS(T, a) ((T)((a)[0], (a)[1], (a)[2], (a)[3], (a)[4], (a)[5], (a)[6], (a)[7]))
#endif

inline uint FUNC(sk_pack2)(float a, float b) {
    return as_uint(convert_half2_rte((float2)(a, b)));
}

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_attn_decode)(const __global half* query,
                           const __global uchar* key_cache,
                           const __global uchar* value_cache,
                           const __global int* past_lens,
                           const __global int* subsequence_begins,
                           const __global int* block_indices,
                           const __global int* block_indices_begins,
                           const __global int* slot_table,
                           const __global half* pool,
                           __global float* ml,
                           __global float* acc_out,
                           uint q_pitch,
                           uint q_offset,
                           uint part_pages,
                           uint p_max) {
    __constant float sk_lut[1024] = {SEALKV_LUT_INIT};
    __local float lut[1024];
    __local float xsw[SK_DW][SK_D];
    const uint lane = get_sub_group_local_id();
    const uint sg = get_local_id(1);
    for (uint w = get_local_id(1) * 16 + lane; w < 1024; w += 16 * SK_DW) lut[w] = sk_lut[w];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local float* xs = xsw[sg];
    const uint part = get_global_id(1);
    const uint h = get_global_id(2) % SEALKV_KV_HEADS;
    const uint s = get_global_id(2) / SEALKV_KV_HEADS;
    if (part >= p_max)
        return;
    const uint N = (uint)past_lens[s] + 1;
    const uint np = (N + SK_PAGE - 1) / SK_PAGE;
    const uint p0 = part * part_pages;
    const uint p1 = min(np, p0 + part_pages);
    const uint tok = (uint)subsequence_begins[s];

    if (p0 >= np) {
        if (lane < SK_G) {
            const size_t o = ((size_t)s * SK_HQ + h * SK_G + lane) * p_max + part;
            ml[o * 2] = -INFINITY;
            ml[o * 2 + 1] = 0.0f;
        }
        return;
    }

    // qa[j][g] on lane k = q'[g][16j + k] (rotated, scaled to base 2, f16)
    short qa[8][SK_M];
    SK_UNROLL for (uint g = 0; g < SK_M; g++) {
        float x[8];
        if (g < SK_G) {
            FUNC_CALL(sk_load_row8)(query + q_offset + (size_t)tok * q_pitch + (h * SK_G + g) * SK_D, x);
            FUNC_CALL(sk_rotate)(x);
            SK_UNROLL for (uint i = 0; i < 8; i++) x[i] *= SEALKV_SCALE * SK_LOG2E;
        } else {
            SK_UNROLL for (uint i = 0; i < 8; i++) x[i] = 0.0f;
        }
        SK_UNROLL for (uint i = 0; i < 8; i++) xs[lane * 8 + i] = x[i];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        SK_UNROLL for (uint j = 0; j < 8; j++) qa[j][g] = as_short(convert_half_rte(xs[16 * j + lane]));
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

    float mrun[SK_G], zl[SK_G];
    SK_CV o[8];
    SK_UNROLL for (uint g = 0; g < SK_G; g++) {
        mrun[g] = -INFINITY;
        zl[g] = 0.0f;
    }
    SK_UNROLL for (uint j = 0; j < 8; j++) o[j] = (SK_CV)(0.0f);

    const __global int* tbl = block_indices + block_indices_begins[s];
    for (uint p = p0; p < p1; p++) {
        const int blk = tbl[p];
        const int slot = slot_table[blk];
        const bool sealed = slot < 0;
        const uint ntok = min((uint)SK_PAGE, N - p * SK_PAGE);
        const bool valid = lane < ntok;

        // ---- S = Q K^T: sc[g] on lane n = logit of head g, token n
        SK_CV sc = (SK_CV)(0.0f);
        float ak = 1.0f;
        float gk[SK_G];
        SK_UNROLL for (uint g = 0; g < SK_G; g++) gk[g] = 0.0f;
        if (sealed) {
            // sealed pages are full: every lane decodes its own row
            const __global uchar* kpage = SK_KPAGE(key_cache, blk, h);
            const __global uint* krow = (const __global uint*)(kpage + lane * SK_KW * 4);
            uint rw[SK_KW];
            SK_UNROLL for (uint w = 0; w < SK_KW; w++) rw[w] = krow[w];
            SK_UNROLL for (uint j = 0; j < 8; j++) {
                uint b[8];
                SK_UNROLL for (uint i = 0; i < 8; i++) {
                    float cv[2];
                    SK_UNROLL for (uint e = 0; e < 2; e++) {
                        const uint c = 16 * j + 2 * i + e;
                        const uint off = c * SEALKV_K_BITS;
                        const uint sh = off & 31;
                        uint v = rw[off >> 5] >> sh;
                        if (sh > 22)
                            v |= rw[((off >> 5) + 1) & (SK_KW - 1)] << (32 - sh);
                        cv[e] = lut[v & 1023u];
                    }
                    b[i] = FUNC_CALL(sk_pack2)(cv[0], cv[1]);
                }
                sc = intel_sub_group_f16_f16_matrix_mad_k16(SK_ROWS(SK_AV, qa[j]), as_int8((uint8)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7])), sc);
            }
            ak = FUNC_CALL(sk_bf16)(((const __global ushort*)(kpage + SK_SCALE_OFF(SEALKV_K_BITS)))[lane]);
            // q . mean with the f16 Q of the A operand: lane k takes channel 16j + k of mean word 2j + k / 8
            const uint mw = ((const __global uint*)(kpage + SK_MEAN_OFF(SEALKV_K_BITS)))[lane];
            const float msc = FUNC_CALL(sk_bf16)(((const __global ushort*)(kpage + SK_MSCALE_OFF(SEALKV_K_BITS)))[0]);
            float t[SK_G];
            SK_UNROLL for (uint g = 0; g < SK_G; g++) t[g] = 0.0f;
            SK_UNROLL for (uint j = 0; j < 8; j++) {
                const uint w = intel_sub_group_shuffle(mw, 2 * j + (lane >> 3));
                const float mu = msc * (float)((int)((w >> (4 * (lane & 7))) & 15u) - 8);
                SK_UNROLL for (uint g = 0; g < SK_G; g++) t[g] = fma((float)as_half(qa[j][g]), mu, t[g]);
            }
            SK_UNROLL for (uint g = 0; g < SK_G; g++) gk[g] = sub_group_reduce_add(t[g]);
        } else {
            // rows past the context are not initialized in the pool: zero them
            const __global uint* krow = (const __global uint*)(pool + SK_POOL_ROW(slot, SK_ROLE_K, h, valid ? lane : 0));
            SK_UNROLL for (uint j = 0; j < 8; j++) {
                const uint8 b = valid ? vload8(j, krow) : (uint8)(0u);
                sc = intel_sub_group_f16_f16_matrix_mad_k16(SK_ROWS(SK_AV, qa[j]), as_int8(b), sc);
            }
        }

        // ---- online softmax (base 2); zl is a per-lane partial sum
        float pr[SK_M], corr[SK_M];
        short ps[SK_M];
        SK_UNROLL for (uint g = 0; g < SK_M; g++) {
            pr[g] = 0.0f;
            corr[g] = 1.0f;
        }
        SK_UNROLL for (uint g = 0; g < SK_G; g++) {
            const float l = valid ? fma(ak, SK_C(sc, g), gk[g]) : -INFINITY;
            const float mn = fmax(mrun[g], sub_group_reduce_max(l));
            corr[g] = isinf(mrun[g]) ? 0.0f : native_exp2(mrun[g] - mn);
            pr[g] = valid ? native_exp2(l - mn) : 0.0f;
            zl[g] = zl[g] * corr[g] + pr[g];
            mrun[g] = mn;
        }

        // ---- O += P V: vb[j][i] on lane n = (V[2i][8n + j], V[2i + 1][8n + j])
        uint vb[8][8];
        if (sealed) {
            const __global uchar* vpage = SK_VPAGE(value_cache, blk, h);
            const float av_lane = FUNC_CALL(sk_bf16)(((const __global ushort*)(vpage + SK_SCALE_OFF(SEALKV_V_BITS)))[lane]);
            float mu[8];
            FUNC_CALL(sk_page_mean8)(vpage, SEALKV_V_BITS, mu);
            SK_UNROLL for (uint i = 0; i < 8; i++) {
                float x[2][8];
                SK_UNROLL for (uint e = 0; e < 2; e++) {
                    const uint t = 2 * i + e;
                    uint win[8];
                    FUNC_CALL(sk_row_windows8)(vpage, SEALKV_V_BITS, t, win);
                    const float av = sub_group_broadcast(av_lane, t);
                    SK_UNROLL for (uint c = 0; c < 8; c++) x[e][c] = fma(av, lut[win[c]], mu[c]);
                }
                SK_UNROLL for (uint j = 0; j < 8; j++) vb[j][i] = FUNC_CALL(sk_pack2)(x[0][j], x[1][j]);
            }
        } else {
            SK_UNROLL for (uint i = 0; i < 8; i++) {
                uint4 x[2];
                SK_UNROLL for (uint e = 0; e < 2; e++) {
                    const uint t = 2 * i + e;
                    x[e] = t < ntok ? vload4(lane, (const __global uint*)(pool + SK_POOL_ROW(slot, SK_ROLE_V, h, t))) : (uint4)(0u);
                }
                SK_UNROLL for (uint j = 0; j < 8; j++) {
                    const uint lo = (x[0][j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
                    const uint hi = (x[1][j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
                    vb[j][i] = lo | (hi << 16);
                }
            }
        }
        const SK_CV cv = SK_ROWS(SK_CV, corr);
        SK_UNROLL for (uint g = 0; g < SK_M; g++) ps[g] = as_short(convert_half_rte(pr[g]));
        const SK_AV pa = SK_ROWS(SK_AV, ps);
        SK_UNROLL for (uint j = 0; j < 8; j++) {
            const int8 b = as_int8((uint8)(vb[j][0], vb[j][1], vb[j][2], vb[j][3], vb[j][4], vb[j][5], vb[j][6], vb[j][7]));
            o[j] = intel_sub_group_f16_f16_matrix_mad_k16(pa, b, o[j] * cv);
        }
    }

    // lane n holds channels 8n .. 8n + 7 of every head: o[j][g] = O[g][8n + j]
    SK_UNROLL for (uint g = 0; g < SK_G; g++) {
        const size_t idx = ((size_t)s * SK_HQ + h * SK_G + g) * p_max + part;
        const float zt = sub_group_reduce_add(zl[g]);
        if (lane == 0) {
            ml[idx * 2] = mrun[g];
            ml[idx * 2 + 1] = zt;
        }
        vstore8((float8)(SK_C(o[0], g), SK_C(o[1], g), SK_C(o[2], g), SK_C(o[3], g), SK_C(o[4], g), SK_C(o[5], g), SK_C(o[6], g), SK_C(o[7], g)),
                lane,
                acc_out + idx * SK_D);
    }
}
