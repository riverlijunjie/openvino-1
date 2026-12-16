// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "intel_gpu/op/sealkv_layout.hpp"
#include "openvino/core/node.hpp"
#include "transformations/paged_attention/convert_pagedattn_inputs.hpp"

namespace ov::intel_gpu {

/// Lays out the key/value cache Parameters of every PagedAttentionExtension as SealKV pages (see sealkv_layout.hpp):
/// u8 [blocks, kv_heads, 4 * bits + 2, 64], the key and value caches with their own bit width.
class ConvertPagedSealKVInputs : public ov::pass::ConvertPagedAttnInputs {
public:
    OPENVINO_RTTI("ConvertPagedSealKVInputs", "0", ov::pass::ConvertPagedAttnInputs);

    explicit ConvertPagedSealKVInputs(const op::SealKVCodec& codec);

    /// The transformation callback of this pass: true (skip) for nodes that are not PagedAttentionExtension. Throws for a
    /// PagedAttentionExtension without the head geometry runtime info or whose caches are not Parameters it alone reads.
    static bool skip(const std::shared_ptr<const ov::Node>& node);
};

}  // namespace ov::intel_gpu
