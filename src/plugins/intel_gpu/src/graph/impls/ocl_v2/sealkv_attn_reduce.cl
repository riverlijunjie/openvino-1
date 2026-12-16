// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV K6: combines the decode partitions of sealkv_attn_decode (running max in base 2), normalizes, rotates back
// and writes the output. A work-group of SK_RS subgroups takes one (sequence, query head): subgroup r merges the
// partitions r, r + SK_RS, ... online, subgroup 0 merges the SK_RS partial results through SLM.
// Dispatch: gws = [16, Hq * SK_RS, num_seqs], lws = [16, SK_RS, 1]

#include "sealkv_common.cl"

#define SK_HQ (SEALKV_KV_HEADS * SEALKV_GQA)
#define SK_RS 8

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_attn_reduce)(const __global int* subsequence_begins,
                           const __global float* ml,
                           const __global float* acc_in,
                           __global half* output,
                           uint out_pitch,
                           uint out_offset,
                           uint p_max) {
    __local float sm[SK_RS][2];
    __local float so[SK_RS][SK_D];
    const uint lane = get_sub_group_local_id();
    const uint r = get_local_id(1);
    const uint hq = get_global_id(1) / SK_RS;
    const uint s = get_global_id(2);
    const size_t base = ((size_t)s * SK_HQ + hq) * p_max;

    float mx = -INFINITY;
    float zt = 0.0f;
    float8 o = (float8)(0.0f);
    for (uint part = r; part < p_max; part += SK_RS) {
        const float2 mz = vload2(base + part, ml);
        if (mz.s1 > 0.0f) {
            const float mn = fmax(mx, mz.s0);
            const float c0 = isinf(mx) ? 0.0f : native_exp2(mx - mn);
            const float c1 = native_exp2(mz.s0 - mn);
            zt = zt * c0 + mz.s1 * c1;
            o = o * c0 + vload8(lane, acc_in + (base + part) * SK_D) * c1;
            mx = mn;
        }
    }
    if (lane == 0) {
        sm[r][0] = mx;
        sm[r][1] = zt;
    }
    vstore8(o, lane, so[r]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r != 0)
        return;

    float m = -INFINITY;
    for (uint i = 0; i < SK_RS; i++) {
        if (sm[i][1] > 0.0f)
            m = fmax(m, sm[i][0]);
    }
    float z = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = 0; i < SK_RS; i++) {
        if (sm[i][1] > 0.0f) {
            const float g = native_exp2(sm[i][0] - m);
            z += g * sm[i][1];
            const float8 a = vload8(lane, so[i]);
            acc[0] += g * a.s0;
            acc[1] += g * a.s1;
            acc[2] += g * a.s2;
            acc[3] += g * a.s3;
            acc[4] += g * a.s4;
            acc[5] += g * a.s5;
            acc[6] += g * a.s6;
            acc[7] += g * a.s7;
        }
    }
    const float inv = z > 0.0f ? 1.0f / z : 0.0f;
    for (uint i = 0; i < 8; i++) acc[i] *= inv;
    FUNC_CALL(sk_unrotate)(acc);
    const uint tok = (uint)subsequence_begins[s];
    __global half* dst = output + out_offset + (size_t)tok * out_pitch + hq * SK_D + lane * 8;
    for (uint i = 0; i < 8; i++) dst[i] = convert_half_rte(acc[i]);
}
