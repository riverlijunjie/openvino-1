// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "sealkv_shadow.hpp"

namespace ov::intel_gpu::ocl::sealkv {

/// Cross-step SealKV state of one PagedAttention layer (held by its paged_attention_inst).
struct SealKVState {
    explicit SealKVState(std::string name) : shadow(std::move(name)) {}

    SealKVShadow shadow;
    cldnn::memory::ptr pool;                  ///< f16 [cap_slots][2][kv_heads][16][128], usm_device
    cldnn::memory::ptr slot_table;            ///< int32 [table_cap], usm_device
    cldnn::memory::ptr slot_table_stage;      ///< int32 [table_cap], usm_host upload staging
    std::vector<cldnn::memory::ptr> retired;  ///< replaced buffers, released once retire_ev completes
    cldnn::event::ptr step_end_ev;
    cldnn::event::ptr retire_ev;
    size_t cap_slots = 0;
    size_t table_cap = 0;
    std::vector<int32_t> slot_table_mirror;  ///< values last uploaded to slot_table
};

}  // namespace ov::intel_gpu::ocl::sealkv
