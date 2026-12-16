// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convert_paged_sealkv_inputs.hpp"

#include "openvino/core/except.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::intel_gpu {

namespace {

ov::pass::ConvertPagedAttnInputs::KVCacheConfig make_kv_cache_config(const op::SealKVCodec& codec) {
    OPENVINO_ASSERT(codec.enabled(), "[GPU] ConvertPagedSealKVInputs requires a SealKV codec");
    ov::pass::ConvertPagedAttnInputs::KVCacheConfig config;
    config.keyCachePrecision = ov::element::u8;
    config.valueCachePrecision = ov::element::u8;
    config.inferencePrecision = ov::element::f16;
    // The base pass passes these as the initial "block size" of the key / value shape callbacks: the page rows.
    config.keyCacheBlockSize = op::sealkv_cache_rows(codec.k_bits);
    config.valueCacheBlockSize = op::sealkv_cache_rows(codec.v_bits);
    config.keyCacheDimOrder = {0, 1, 2, 3};
    config.valueCacheDimOrder = {0, 1, 2, 3};
    config.keyCacheQuantBychannel = false;
    config.valueCacheQuantBychannel = false;
    config.keyCacheGroupSize = 0;
    config.valueCacheGroupSize = 0;
    return config;
}

void update_shape(const ov::element::Type /*precision*/, const bool /*by_channel*/, const size_t /*group_num*/, int64_t& head_size, int64_t& /*rows*/) {
    head_size = static_cast<int64_t>(op::kSealKVCacheRowBytes);
}

void update_precision(ov::element::Type& precision) {
    precision = ov::element::u8;
}

}  // namespace

ConvertPagedSealKVInputs::ConvertPagedSealKVInputs(const op::SealKVCodec& codec)
    : ov::pass::ConvertPagedAttnInputs(make_kv_cache_config(codec), update_shape, update_precision) {}

bool ConvertPagedSealKVInputs::skip(const std::shared_ptr<const ov::Node>& node) {
    if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
        return true;
    }
    for (const auto* key : {"num_k_heads", "k_head_size", "num_v_heads", "v_head_size"}) {
        OPENVINO_ASSERT(node->get_rt_info().count(key) != 0,
                        "[GPU] GPU_KV_CACHE_CODEC is not supported with PagedAttention '",
                        node->get_friendly_name(),
                        "' without the '",
                        key,
                        "' runtime info");
    }
    const auto key_cache = ov::as_type_ptr<const ov::op::v0::Parameter>(node->get_input_node_shared_ptr(3));
    const auto value_cache = ov::as_type_ptr<const ov::op::v0::Parameter>(node->get_input_node_shared_ptr(4));
    const bool exclusive = key_cache && value_cache && key_cache != value_cache && key_cache->get_output_target_inputs(0).size() == 1 &&
                           value_cache->get_output_target_inputs(0).size() == 1;
    OPENVINO_ASSERT(exclusive,
                    "[GPU] GPU_KV_CACHE_CODEC is not supported with PagedAttention '",
                    node->get_friendly_name(),
                    "': key_cache / value_cache must be distinct Parameters read only by this layer");
    return false;
}

}  // namespace ov::intel_gpu
