// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV K1: rotate the step's new K / V rows and store them as f16 into CUR_KV (multi-token steps) and into the dense
// pool slot of every page that stays dense after the step. One subgroup per (write task = sequence page, kv head).
// Dispatch: gws = [16, SEALKV_KV_HEADS, n_write_tasks], lws = [16, 1, 1]
// write_tasks[3 t] = (seq, page, slot | -1). Row addressing of KEY / VALUE: offset + token * pitch + head * 128 (pitch and
// offset are the physical ones, so padded views of a fused QKV projection are read correctly).

#include "sealkv_common.cl"

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sealkv_kv_write)(const __global half* key,
                        const __global half* value,
                        const __global int* past_lens,
                        const __global int* subsequence_begins,
                        const __global uint* write_tasks,
                        __global half* pool,
                        __global half* cur_kv,
                        uint k_pitch,
                        uint k_offset,
                        uint v_pitch,
                        uint v_offset,
                        uint write_cur) {
    const uint lane = get_sub_group_local_id();
    const uint h = get_global_id(1);
    const uint task = get_global_id(2);
    const uint s = write_tasks[3 * task];
    const uint page = write_tasks[3 * task + 1];
    const int slot = (int)write_tasks[3 * task + 2];
    const uint P = (uint)past_lens[s];
    const uint sb = (uint)subsequence_begins[s];
    const uint N = P + ((uint)subsequence_begins[s + 1] - sb);
    const uint pos0 = max(P, page * SK_PAGE);
    const uint pos1 = min(N, page * SK_PAGE + SK_PAGE);
    for (uint pos = pos0; pos < pos1; pos++) {
        const uint tok = sb + (pos - P);
        __attribute__((opencl_unroll_hint)) for (uint role = 0; role < 2; role++) {
            const __global half* src = role == SK_ROLE_K ? key + k_offset + (size_t)tok * k_pitch : value + v_offset + (size_t)tok * v_pitch;
            float x[8];
            FUNC_CALL(sk_load_row8)(src + h * SK_D, x);
            FUNC_CALL(sk_rotate)(x);
            const half8 xh = convert_half8_rte((float8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]));
            if (write_cur) {
                vstore8(xh, 0, cur_kv + SK_CUR_ROW(tok, role, h) + lane * 8);
            }
            if (slot >= 0) {
                vstore8(xh, 0, pool + SK_POOL_ROW(slot, role, h, pos % SK_PAGE) + lane * 8);
            }
        }
    }
}
