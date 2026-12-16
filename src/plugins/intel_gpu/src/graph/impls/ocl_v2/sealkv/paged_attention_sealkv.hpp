// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "paged_attention_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

namespace ov::intel_gpu::ocl {

/// @brief SealKV PagedAttention (GPU_KV_CACHE_CODEC=SEALKV_*): rotated, trellis-coded low-bit KV pages plus a dense
/// f16 pool for the sink / tail pages, with new OpenCL kernels (see sealkv_layout.hpp and the sealkv_*.cl kernels).
struct PagedAttentionSealKV : public cldnn::ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_attention::sealkv")
    explicit PagedAttentionSealKV(cldnn::shape_types shape_type, cldnn::ValidateFunc vf = nullptr)
        : ImplementationManager(cldnn::impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> create_impl(const cldnn::program_node& node, const cldnn::kernel_impl_params& params) const override;
    [[nodiscard]] bool validate_impl(const cldnn::program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
