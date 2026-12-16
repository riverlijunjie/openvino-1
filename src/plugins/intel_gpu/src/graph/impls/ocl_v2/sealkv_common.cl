// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV helpers shared by the sealkv_*.cl kernels (format: intel_gpu/op/sealkv_layout.hpp).
// One subgroup of 16 lanes holds one 128-value row lane -> channel: lane l owns channels 8l..8l+7.
// JIT: SUBGROUP_SIZE (16), SEALKV_KV_HEADS, SEALKV_GQA, SEALKV_K_BITS, SEALKV_V_BITS, SEALKV_SIGN0..3, SEALKV_SCALE

#include "include/batch_headers/common.cl"

#ifdef cl_intel_subgroups
#    pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif
#ifdef cl_intel_subgroups_short
#    pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#endif

#define SK_D 128
#define SK_PAGE 16
#define SK_ROLE_K 0
#define SK_ROLE_V 1
#define SK_RSQRT128 0.08838834764831845f
// f16 offsets inside the dense pool / the per-step CUR_KV rows
#define SK_POOL_ROW(slot, role, h, r) ((((size_t)(slot) * 2 + (role)) * SEALKV_KV_HEADS + (h)) * SK_PAGE + (r)) * SK_D
#define SK_CUR_ROW(tok, role, h) ((((size_t)(tok) * 2 + (role)) * SEALKV_KV_HEADS + (h)) * SK_D)

inline uint FUNC(sk_sign_word)(uint w) {
    return w == 0 ? (uint)SEALKV_SIGN0 : w == 1 ? (uint)SEALKV_SIGN1 : w == 2 ? (uint)SEALKV_SIGN2 : (uint)SEALKV_SIGN3;
}

// Signs of channels 8 * lane .. 8 * lane + 7 (bit i set: s = -1).
inline uint FUNC(sk_lane_signs)(uint lane) {
    return (FUNC_CALL(sk_sign_word)(lane >> 2) >> ((lane & 3) * 8)) & 0xFFu;
}

// Orthonormal 128-point Walsh-Hadamard transform of the row held lane -> channel (all lanes must call it).
inline void FUNC(sk_fwht)(float* x) {
    const uint lane = get_sub_group_local_id();
    __attribute__((opencl_unroll_hint)) for (uint h = 1; h < 8; h <<= 1) {
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) {
            if ((i & h) == 0) {
                const float a = x[i];
                const float b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
        }
    }
    __attribute__((opencl_unroll_hint)) for (uint m = 1; m < 16; m <<= 1) {
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) {
            const float p = intel_sub_group_shuffle_xor(x[i], m);
            x[i] = (lane & m) ? p - x[i] : x[i] + p;
        }
    }
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) x[i] *= SK_RSQRT128;
}

// x' = (x H / sqrt(128)) * s
inline void FUNC(sk_rotate)(float* x) {
    FUNC_CALL(sk_fwht)(x);
    const uint sg = FUNC_CALL(sk_lane_signs)(get_sub_group_local_id());
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) x[i] = ((sg >> i) & 1) ? -x[i] : x[i];
}

// x = ((x' * s) H) / sqrt(128)
inline void FUNC(sk_unrotate)(float* x) {
    const uint sg = FUNC_CALL(sk_lane_signs)(get_sub_group_local_id());
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) x[i] = ((sg >> i) & 1) ? -x[i] : x[i];
    FUNC_CALL(sk_fwht)(x);
}

// Lane -> channel load of 8 halves of a row that may start at any element offset (padded inputs).
inline void FUNC(sk_load_row8)(const __global half* row, float* x) {
    const uint lane = get_sub_group_local_id();
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) x[i] = (float)row[lane * 8 + i];
}

// ---- sealed page format (intel_gpu/op/sealkv_layout.hpp) ----
// u8 page of one (block, kv head, role) with b-bit codes: 16 rows x 16b bytes of LSB-first symbols, BF16 row scales at
// 256b, mean nibbles at 256b + 32 (channel d in byte d / 2, even d low), BF16 mean scale at 256b + 96, zeros to 256b + 128.
#define SK_PAGE_BYTES(b) (256 * (b) + 128)
#define SK_SCALE_OFF(b) (256 * (b))
#define SK_MEAN_OFF(b) (256 * (b) + 32)
#define SK_MSCALE_OFF(b) (256 * (b) + 96)
#define SK_KPAGE(cache, blk, h) ((cache) + ((size_t)(blk) * SEALKV_KV_HEADS + (h)) * SK_PAGE_BYTES(SEALKV_K_BITS))
#define SK_VPAGE(cache, blk, h) ((cache) + ((size_t)(blk) * SEALKV_KV_HEADS + (h)) * SK_PAGE_BYTES(SEALKV_V_BITS))
// Codebook table: declare in the outermost scope of a kernel (program scope constants would clash in batched programs).
#define SK_DECLARE_V64 __constant uchar sk_v64[64] = {SEALKV_V64_INIT}

inline float FUNC(sk_bf16)(uint v) {
    return as_float(v << 16);
}

inline uint FUNC(sk_bf16_rne)(float x) {
    uint u = as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (u >> 16) | 0x40u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

inline float FUNC(sk_e2m5)(uint v) {
    const uint e = (v >> 5) & 3u;
    const float m = (float)(v & 31u) * (1.0f / 32.0f);
    const float a = e == 0 ? m : (1.0f + m) * (float)(1u << (e - 1));
    return (v & 0x80u) ? -a : a;
}

// CPTC L=10 codebook value of a 10-bit window.
inline float FUNC(sk_c10)(__constant const uchar* v64, uint w) {
    const uint h = (((0x39C0u * w) & 0xFFFFu) >> 10) + (((0x4E00u * w) & 0xFFFFu) >> 10);
    return h < 64 ? FUNC_CALL(sk_e2m5)(v64[h]) : FUNC_CALL(sk_e2m5)(v64[126 - h] ^ 0x80u);
}

// Fills lut[0..1023] cooperatively (n_items work-items with linear ids lid); caller synchronizes.
inline void FUNC(sk_fill_lut)(__constant const uchar* v64, __local float* lut, uint lid, uint n_items) {
    for (uint w = lid; w < 1024; w += n_items) lut[w] = FUNC_CALL(sk_c10)(v64, w);
}

// Mean of channels 8 * lane .. 8 * lane + 7 of a sealed page: m * (u - 8).
inline void FUNC(sk_page_mean8)(const __global uchar* page, uint bits, float* mu) {
    const uint lane = get_sub_group_local_id();
    const uint words = ((const __global uint*)(page + SK_MEAN_OFF(bits)))[lane];
    const float m = FUNC_CALL(sk_bf16)(((const __global ushort*)(page + SK_MSCALE_OFF(bits)))[0]);
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) mu[i] = m * (float)((int)((words >> (4 * i)) & 15u) - 8);
}

// 10-bit windows of channels 8 * lane .. 8 * lane + 7 of row t of a sealed page (rows are cyclic bit streams: the
// windows of the last lane wrap to the bits of lane 0). All lanes must call it.
inline void FUNC(sk_row_windows8)(const __global uchar* page, uint bits, uint t, uint* win) {
    const uint lane = get_sub_group_local_id();
    if (bits == 4) {
        const uint w0 = ((const __global uint*)(page + t * 64))[lane];
        const uint w1 = intel_sub_group_shuffle(w0, (lane + 1) & 15);
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 6; i++) win[i] = (w0 >> (4 * i)) & 1023u;
        win[6] = ((w0 >> 24) | (w1 << 8)) & 1023u;
        win[7] = ((w0 >> 28) | (w1 << 4)) & 1023u;
    } else {
        const uint h0 = ((const __global ushort*)(page + t * 32))[lane];
        const uint h1 = intel_sub_group_shuffle(h0, (lane + 1) & 15);
        const uint v = h0 | ((h1 & 0xFFu) << 16);
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) win[i] = (v >> (2 * i)) & 1023u;
    }
}

// Decoded row t of a sealed page, lane -> channel: a_t * C10[w] + mean.
inline void FUNC(sk_decode_row8)(const __global uchar* page, uint bits, uint t, __local const float* lut, float* x) {
    uint win[8];
    float mu[8];
    FUNC_CALL(sk_row_windows8)(page, bits, t, win);
    FUNC_CALL(sk_page_mean8)(page, bits, mu);
    const float a = FUNC_CALL(sk_bf16)(((const __global ushort*)(page + SK_SCALE_OFF(bits)))[t]);
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; i++) x[i] = a * lut[win[i]] + mu[i];
}
