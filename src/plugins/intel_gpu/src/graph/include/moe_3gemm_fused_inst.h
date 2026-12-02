// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "primitive_inst.h"

namespace cldnn {
namespace details {}

struct moe_weight_provider_base {
    virtual ~moe_weight_provider_base() = default;
};

template <>
struct typed_program_node<moe_3gemm_fused_compressed> : public typed_program_node_base<moe_3gemm_fused_compressed> {
private:
    using parent = typed_program_node_base<moe_3gemm_fused_compressed>;
    mutable std::mutex _wp_mutex;
    mutable std::shared_ptr<moe_weight_provider_base> _shared_weight_provider;

public:
    using parent::parent;

    typed_program_node(std::shared_ptr<moe_3gemm_fused_compressed> prim, program& prog) : parent(prim, prog) {}

    using parent::get_kernel_impl_params;
    std::unique_ptr<kernel_impl_params> get_kernel_impl_params(const std::vector<layout>& in_layouts, const std::vector<layout>& out_layouts) const override {
        auto params = parent::get_kernel_impl_params(in_layouts, out_layouts);

        return params;
    }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }

    template <typename Factory>
    std::shared_ptr<moe_weight_provider_base> get_or_create_weight_provider(Factory&& factory) const {
        std::lock_guard<std::mutex> lock(_wp_mutex);
        if (!_shared_weight_provider) {
            _shared_weight_provider = std::forward<Factory>(factory)();
        }
        return _shared_weight_provider;
    }
};

using moe_node = typed_program_node<moe_3gemm_fused_compressed>;

template <>
class typed_primitive_inst<moe_3gemm_fused_compressed> : public typed_primitive_inst_base<moe_3gemm_fused_compressed> {
    using parent = typed_primitive_inst_base<moe_3gemm_fused_compressed>;
    using parent::parent;
    using primitive_inst::update_output_memory;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const moe_node& /*node*/, const kernel_impl_params& impl_param);
    static layout calc_output_layout(const moe_node& /* node */, const kernel_impl_params& impl_param);
    static std::string to_string(const moe_node& node);
    typed_primitive_inst(network& network, const moe_node& node);
    cldnn::moe_weights _weights;
};

using moe_inst = typed_primitive_inst<moe_3gemm_fused_compressed>;
}  // namespace cldnn
