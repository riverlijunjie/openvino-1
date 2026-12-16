// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV seal kernels (one stage per SEALKV_SEAL_STAGE): encode full 16-row pages of rotated f16 rows into the sealed
// page format (intel_gpu/op/sealkv_layout.hpp). The arithmetic follows the CPU reference (sealkv_reference.hpp)
// operation by operation: fixed reduction trees, no contraction, correctly rounded division / sqrt (build option).
// Seal task k: seal_tasks[5k..5k+4] = (seq, page, block, slot, rows_from_slot); row t of the page comes from the dense
// pool slot when t < rows_from_slot, else from the CUR_KV rows of this step.
// Scratch (per task k, kv head h, role r; rr = (k * SEALKV_KV_HEADS + h) * 2 + r):
//   rec[rr * 68]         : 64 B mean nibbles (channel d in byte d / 2, even d low) + BF16 mean scale
//   rows[(rr * 16 + t) * 8]: f32 rho + BF16 a = rho / 2 of row t
//   codes[(rr * 16 + t) * 64]: packed LSB-first symbols of row t (b = 2 uses the first 32 bytes)

#include "sealkv_common.cl"

#pragma OPENCL FP_CONTRACT OFF

#define SK_REC_BYTES 68

inline const __global half* FUNC(sk_seal_src)(const __global half* pool,
                                              const __global half* cur_kv,
                                              const __global int* past_lens,
                                              const __global int* subsequence_begins,
                                              const __global uint* task,
                                              uint role,
                                              uint h,
                                              uint t) {
    if (t < task[4])
        return pool + SK_POOL_ROW((int)task[3], role, h, t);
    const uint s = task[0];
    return cur_kv + SK_CUR_ROW((uint)subsequence_begins[s] + task[1] * SK_PAGE + t - (uint)past_lens[s], role, h);
}

// Sum over the 128 channels of a row held lane -> channel: per-lane sequential partial sums, then an xor butterfly
// (every lane ends with the same value).
inline float FUNC(sk_sum128)(const float* v) {
    float s = v[0];
    for (uint i = 1; i < 8; i++) s += v[i];
    __attribute__((opencl_unroll_hint)) for (uint m = 1; m < 16; m <<= 1) s += intel_sub_group_shuffle_xor(s, m);
    return s;
}

#if SEALKV_SEAL_STAGE == 1
// K2: block mean record and per-row residual scales.
// Dispatch: gws = [16, SEALKV_KV_HEADS * 2, n_tasks], lws = [16, 1, 1]
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_seal_prep)(const __global int* past_lens,
                         const __global int* subsequence_begins,
                         const __global uint* seal_tasks,
                         const __global half* pool,
                         const __global half* cur_kv,
                         __global uchar* rec,
                         __global uchar* rows) {
    const uint lane = get_sub_group_local_id();
    const uint h = get_global_id(1) >> 1;
    const uint role = get_global_id(1) & 1;
    const uint task = get_global_id(2);
    const __global uint* tk = seal_tasks + 5 * task;
    const uint rr = (task * SEALKV_KV_HEADS + h) * 2 + role;

    float x[SK_PAGE][8];
    for (uint t = 0; t < SK_PAGE; t++) {
        FUNC_CALL(sk_load_row8)(FUNC_CALL(sk_seal_src)(pool, cur_kv, past_lens, subsequence_begins, tk, role, h, t), x[t]);
    }

    float mu[8];
    float mabs = 0.0f;
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) {
        float tr[SK_PAGE];
        for (uint r = 0; r < SK_PAGE; r++) tr[r] = x[r][i];
        __attribute__((opencl_unroll_hint)) for (uint w = 1; w < SK_PAGE; w <<= 1) {
            __attribute__((opencl_unroll_hint)) for (uint r = 0; r + w < SK_PAGE; r += 2 * w) tr[r] = tr[r] + tr[r + w];
        }
        mu[i] = tr[0] * (1.0f / 16.0f);
        mabs = fmax(mabs, fabs(mu[i]));
    }
    mabs = sub_group_reduce_max(mabs);
    const uint m16 = FUNC_CALL(sk_bf16_rne)(mabs / 7.0f);
    const float mf = FUNC_CALL(sk_bf16)(m16);
    uint ucode = 0;
    float mu_hat[8];
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) {
        const int u = mf == 0.0f ? 8 : clamp((int)rint(mu[i] / fmax(mf, 1e-30f)) + 8, 0, 15);
        ucode |= (uint)u << (4 * i);
        mu_hat[i] = mf * (float)(u - 8);
    }
    __global uchar* rp = rec + (size_t)rr * SK_REC_BYTES;
    ((__global uint*)rp)[lane] = ucode;
    if (lane == 0)
        ((__global ushort*)(rp + 64))[0] = (ushort)m16;

    for (uint t = 0; t < SK_PAGE; t++) {
        float e[8];
        for (uint i = 0; i < 8; i++) e[i] = x[t][i] - mu_hat[i];
        const float avg = FUNC_CALL(sk_sum128)(e) / 128.0f;
        float d2[8];
        for (uint i = 0; i < 8; i++) d2[i] = (e[i] - avg) * (e[i] - avg);
        const float rho = fmax(sqrt(FUNC_CALL(sk_sum128)(d2) / 128.0f), 1e-12f);
        if (lane == 0) {
            __global uchar* row = rows + ((size_t)rr * SK_PAGE + t) * 8;
            ((__global float*)row)[0] = rho;
            ((__global ushort*)(row + 4))[0] = (ushort)FUNC_CALL(sk_bf16_rne)(rho / 2.0f);
        }
    }
}
#endif  // SEALKV_SEAL_STAGE == 1

#if SEALKV_SEAL_STAGE == 2
// K3: two-pass closed-loop Viterbi of one row per subgroup, 4 subgroups per work-group (SLM slices per subgroup, no
// work-group barrier). SEALKV_VB = bits of the stage, SEALKV_ROLE = -1 (both roles, bK == bV), 0 (K) or 1 (V).
// Dispatch: gws = [16, 4, ceil(n_rows / 4)], lws = [16, 4, 1]
#    define SK_VB SEALKV_VB
#    define SK_NS (1 << (10 - SK_VB))
#    define SK_GPL (1 << (6 - SK_VB))
#    define SK_NB (1 << SK_VB)
#    define SK_SGS 4
#    if SK_VB == 4
#        define SK_PRED_T ushort
#    else
#        define SK_PRED_T uint
#    endif

typedef struct {
    float cost;
    int state;
} FUNC(sk_pass_res);

// Trellis pass over steps [d_begin, d_end) of z (rotated by 64 when rot); init / fin < 0 = any state; symbols of steps
// >= keep_from in sym. Ties keep the smallest symbol (strict <) and the smallest end state, as the CPU reference.
inline FUNC(sk_pass_res) FUNC(sk_vpass)(__local const float* zs,
                                        const float* cw,
                                        __local float* c0,
                                        __local float* c1,
                                        __local SK_PRED_T (*pred)[16],
                                        __local uchar* sym,
                                        int rot,
                                        int init,
                                        int fin,
                                        int d_begin,
                                        int d_end,
                                        int keep_from) {
    const int lane = get_sub_group_local_id();
    __local float* cc = c0;
    __local float* cn = c1;
    for (int k = lane; k < SK_NS; k += 16) cc[k] = (init < 0 || k == init) ? 0.0f : INFINITY;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = d_begin; d < d_end; d++) {
        const float zd = zs[rot ? ((d + 64) & (SK_D - 1)) : d];
        SK_PRED_T packed = 0;
        __attribute__((opencl_unroll_hint)) for (int k = 0; k < SK_GPL; k++) {
            float cv[SK_NB];
            uint av[SK_NB];
            __attribute__((opencl_unroll_hint)) for (int lo = 0; lo < SK_NB; lo++) {
                const int j = (k << SK_VB) | lo;
                const float df = zd - cw[j];
                cv[lo] = fma(df, df, cc[((lane << 6) | j) & (SK_NS - 1)]);
                av[lo] = lo;
            }
            // Pairwise (cost, symbol) lexicographic min: the right half wins only if strictly smaller, which equals the
            // sequential strict-< scan (ties keep the smallest symbol) with a log2 instead of linear dependency chain.
            __attribute__((opencl_unroll_hint)) for (int w = 1; w < SK_NB; w <<= 1) {
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < SK_NB; i += 2 * w) {
                    const bool tk = cv[i + w] < cv[i];
                    cv[i] = tk ? cv[i + w] : cv[i];
                    av[i] = tk ? av[i + w] : av[i];
                }
            }
            cn[(lane << (6 - SK_VB)) | k] = cv[0];
            packed |= (SK_PRED_T)(av[0] << (k * SK_VB));
        }
        if (d >= keep_from)
            pred[d][lane] = packed;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        __local float* tmp = cc;
        cc = cn;
        cn = tmp;
    }
    int n;
    float total;
    if (fin < 0) {
        float bv = INFINITY;
        int bi = 0x7fffffff;
        for (int k = lane; k < SK_NS; k += 16) {
            const float v = cc[k];
            if (v < bv) {
                bv = v;
                bi = k;
            }
        }
        total = sub_group_reduce_min(bv);
        n = sub_group_reduce_min(bv == total ? bi : 0x7fffffff);
    } else {
        n = fin;
        total = cc[fin];
    }
    for (int d = d_end - 1; d >= keep_from; d--) {
        const uint lo = (pred[d][n >> (6 - SK_VB)] >> ((n & (SK_GPL - 1)) * SK_VB)) & (SK_NB - 1);
        if (lane == 0)
            sym[d] = (uchar)lo;
        n = ((n << SK_VB) | (int)lo) & (SK_NS - 1);
    }
    FUNC(sk_pass_res) r;
    r.cost = total;
    r.state = n;
    return r;
}

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_seal_viterbi)(const __global int* past_lens,
                            const __global int* subsequence_begins,
                            const __global uint* seal_tasks,
                            const __global half* pool,
                            const __global half* cur_kv,
                            const __global uchar* rec,
                            const __global uchar* rows,
                            __global uint* codes,
                            uint n_rows) {
    SK_DECLARE_V64;
    __local float zl[SK_SGS][SK_D];
    __local float cl[SK_SGS][2][SK_NS];
    __local SK_PRED_T pl[SK_SGS][SK_D][16];
    __local uchar syml[SK_SGS][SK_D];
    const uint lane = get_sub_group_local_id();
    const uint sg = get_local_id(1);
    const uint stage_row = get_group_id(2) * SK_SGS + sg;
    if (stage_row >= n_rows)
        return;
#    if SEALKV_ROLE < 0
    const uint task = stage_row / (SEALKV_KV_HEADS * 32);
    const uint h = (stage_row / 32) % SEALKV_KV_HEADS;
    const uint role = (stage_row / 16) & 1;
#    else
    const uint task = stage_row / (SEALKV_KV_HEADS * 16);
    const uint h = (stage_row / 16) % SEALKV_KV_HEADS;
    const uint role = SEALKV_ROLE;
#    endif
    const uint t = stage_row % 16;
    const uint rr = (task * SEALKV_KV_HEADS + h) * 2 + role;
    const uint r = rr * SK_PAGE + t;

    float x[8];
    FUNC_CALL(sk_load_row8)(FUNC_CALL(sk_seal_src)(pool, cur_kv, past_lens, subsequence_begins, seal_tasks + 5 * task, role, h, t), x);
    const __global uchar* rp = rec + (size_t)rr * SK_REC_BYTES;
    const uint ucode = ((const __global uint*)rp)[lane];
    const float mf = FUNC_CALL(sk_bf16)(((const __global ushort*)(rp + 64))[0]);
    const float rho = ((const __global float*)(rows + (size_t)r * 8))[0];
    __local float* zs = zl[sg];
    for (uint i = 0; i < 8; i++) {
        const float e = x[i] - mf * (float)((int)((ucode >> (4 * i)) & 15u) - 8);
        zs[lane * 8 + i] = (float)convert_half_rte(2.0f * e / rho);
    }
    float cw[64];
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 64; j++) cw[j] = FUNC_CALL(sk_c10)(sk_v64, (lane << 6) | j);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const FUNC(sk_pass_res) p1 =
        FUNC_CALL(sk_vpass)(zs, cw, cl[sg][0], cl[sg][1], pl[sg], syml[sg], 1, -1, -1, SEALKV_P1_BEGIN, SEALKV_P1_END, 64);
    FUNC_CALL(sk_vpass)(zs, cw, cl[sg][0], cl[sg][1], pl[sg], syml[sg], 0, p1.state, p1.state, 0, SK_D, 0);
    // backtracking writes sym from lane 0, packing reads it from all lanes
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    __local const uchar* sym = syml[sg];
    __global uint* out = codes + (size_t)r * 16;
#    if SK_VB == 4
    uint word = 0;
    for (uint i = 0; i < 8; i++) word |= (uint)sym[8 * lane + i] << (4 * i);
    out[lane] = word;
#    else
    if (lane < 8) {
        uint word = 0;
        for (uint i = 0; i < 16; i++) word |= (uint)sym[16 * lane + i] << (2 * i);
        out[lane] = word;
    }
#    endif
}
#endif  // SEALKV_SEAL_STAGE == 2

#if SEALKV_SEAL_STAGE == 3
// K4: writes the sealed pages (codes, row scales, mean record, zero padding) into the PagedAttention caches.
// Dispatch: gws = [16, SEALKV_KV_HEADS * 2, n_tasks], lws = [16, 1, 1]
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_seal_commit)(__global uchar* key_cache,
                           __global uchar* value_cache,
                           const __global uint* seal_tasks,
                           const __global uchar* rec,
                           const __global uchar* rows,
                           const __global uint* codes) {
    const uint lane = get_sub_group_local_id();
    const uint h = get_global_id(1) >> 1;
    const uint role = get_global_id(1) & 1;
    const uint task = get_global_id(2);
    const int blk = (int)seal_tasks[5 * task + 2];
    const uint rr = (task * SEALKV_KV_HEADS + h) * 2 + role;
    const uint bits = role == SK_ROLE_K ? SEALKV_K_BITS : SEALKV_V_BITS;
    __global uchar* page = role == SK_ROLE_K ? SK_KPAGE(key_cache, blk, h) : SK_VPAGE(value_cache, blk, h);
    const __global uint* src = codes + (size_t)rr * SK_PAGE * 16;
    for (uint t = 0; t < SK_PAGE; t++) {
        if (lane < bits * 4)
            ((__global uint*)(page + t * bits * 16))[lane] = src[t * 16 + lane];
    }
    ((__global ushort*)(page + SK_SCALE_OFF(bits)))[lane] = ((const __global ushort*)(rows + ((size_t)rr * SK_PAGE + lane) * 8 + 4))[0];
    const __global uchar* rp = rec + (size_t)rr * SK_REC_BYTES;
    ((__global uint*)(page + SK_MEAN_OFF(bits)))[lane] = ((const __global uint*)rp)[lane];
    // mean scale followed by the zero padding up to 256b + 128
    ((__global ushort*)(page + SK_MSCALE_OFF(bits)))[lane] = lane == 0 ? ((const __global ushort*)(rp + 64))[0] : (ushort)0;
}
#endif  // SEALKV_SEAL_STAGE == 3

#pragma OPENCL FP_CONTRACT ON
