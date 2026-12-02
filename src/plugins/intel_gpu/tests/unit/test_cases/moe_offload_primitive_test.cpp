// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "test_utils/test_utils.h"

using cldnn::MOECompressed;

TEST(moe_offload_primitive_test, default_offload_fields) {
    cldnn::moe_3gemm_fused_compressed prim;
    ASSERT_TRUE(prim._otd.weight_bin_offsets.empty());
    ASSERT_TRUE(prim._otd.weights_path.empty());
    ASSERT_EQ(prim._otd.lru_expert_num, 0U);
}

TEST(moe_offload_primitive_test, construct_with_offload_params) {
    MOECompressed::Config config{};
    std::vector<size_t> offsets = {0, 100, 800};
    std::string path = "/path/to/weights.bin";
    size_t lru_num = 16;

    cldnn::moe_3gemm_fused_compressed prim(
        "test_moe",
        {cldnn::input_info("input0"), cldnn::input_info("input1")},
        config,
        offsets,
        path,
        lru_num);

    ASSERT_EQ(prim._otd.weight_bin_offsets.size(), cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count);
    ASSERT_EQ(prim._otd.weight_bin_offsets[0], 0U);
    ASSERT_EQ(prim._otd.weight_bin_offsets[2], 800U);
    ASSERT_EQ(prim._otd.weights_path, path);
    ASSERT_EQ(prim._otd.lru_expert_num, lru_num);
}

TEST(moe_offload_primitive_test, equality_with_offload_fields) {
    MOECompressed::Config config{};
    std::vector<size_t> offsets = {0, 100, 200};

    cldnn::moe_3gemm_fused_compressed prim1(
        "test_moe",
        {cldnn::input_info("input0")},
        config,
        offsets,
        "/path/a.bin",
        16);

    cldnn::moe_3gemm_fused_compressed prim2(
        "test_moe",
        {cldnn::input_info("input0")},
        config,
        offsets,
        "/path/a.bin",
        16);

    ASSERT_TRUE(prim1 == prim2);

    // Different weights_path -> not equal
    cldnn::moe_3gemm_fused_compressed prim3(
        "test_moe",
        {cldnn::input_info("input0")},
        config,
        offsets,
        "/path/b.bin",
        16);
    ASSERT_FALSE(prim1 == prim3);

    // Different lru_expert_num -> not equal
    cldnn::moe_3gemm_fused_compressed prim4(
        "test_moe",
        {cldnn::input_info("input0")},
        config,
        offsets,
        "/path/a.bin",
        32);
    ASSERT_FALSE(prim1 == prim4);

    // Different offsets -> not equal
    std::vector<size_t> offsets2 = {0, 100, 999};
    cldnn::moe_3gemm_fused_compressed prim5(
        "test_moe",
        {cldnn::input_info("input0")},
        config,
        offsets2,
        "/path/a.bin",
        16);
    ASSERT_FALSE(prim1 == prim5);
}

TEST(moe_offload_primitive_test, les_router_descriptor_equality_and_serialization) {
    cldnn::moe_3gemm_fused_compressed default_prim;
    ASSERT_FALSE(default_prim._otd.les_router.is_valid());

    MOECompressed::Config config{};
    config.hidden_size = 8;
    config.inter_size = 16;
    config.num_expert = 4;
    config.top_k = 2;
    config.group_size = 8;
    config.has_zp = true;
    config.out_type = cldnn::data_types::f16;

    cldnn::moe_les_router_desc router_desc{};
    router_desc.routing_type = cldnn::moe_les_routing_type::sigmoid_bias;
    router_desc.has_rms = true;
    router_desc.rms_eps = 1e-6F;
    router_desc.rms_gamma = {1.0F, 1.1F, 0.9F, 1.05F, 0.95F, 1.2F, 0.85F, 1.0F};
    router_desc.gate_weights_nk.resize(config.num_expert * config.hidden_size);
    for (size_t i = 0; i < router_desc.gate_weights_nk.size(); ++i) {
        router_desc.gate_weights_nk[i] = ov::float16(0.05F * static_cast<float>(i));
    }
    router_desc.gate_linear_bias = {0.01F, -0.02F, 0.03F, -0.04F};
    router_desc.routing_bias = {0.1F, -0.2F, 0.3F, -0.1F};
    ASSERT_TRUE(router_desc.is_valid());

    const std::vector<size_t> offsets = {64, 256, 512};
    cldnn::moe_3gemm_fused_compressed
        prim1("test_moe_les", {cldnn::input_info("input0"), cldnn::input_info("input1")}, config, offsets, "/path/les_weights.bin", 2, router_desc);
    cldnn::moe_3gemm_fused_compressed
        prim2("test_moe_les", {cldnn::input_info("input0"), cldnn::input_info("input1")}, config, offsets, "/path/les_weights.bin", 2, router_desc);
    ASSERT_TRUE(prim1 == prim2);

    auto router_modified = router_desc;
    router_modified.gate_weights_nk[0] = ov::float16(-1.5F);
    cldnn::moe_3gemm_fused_compressed prim_diff_gate("test_moe_les",
                                                     {cldnn::input_info("input0"), cldnn::input_info("input1")},
                                                     config,
                                                     offsets,
                                                     "/path/les_weights.bin",
                                                     2,
                                                     router_modified);
    ASSERT_FALSE(prim1 == prim_diff_gate);

    auto& engine = ::tests::get_test_engine();
    cldnn::membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        cldnn::BinaryOutputBuffer ob(out_mem);
        prim1.save(ob);
    }

    cldnn::moe_3gemm_fused_compressed loaded_prim;
    {
        std::istream in_mem(&mem_buf);
        cldnn::BinaryInputBuffer ib(in_mem, engine);
        loaded_prim.load(ib);
    }

    ASSERT_TRUE(prim1 == loaded_prim);
    ASSERT_TRUE(loaded_prim._otd.les_router.is_valid());
    ASSERT_EQ(loaded_prim._otd.les_router.routing_type, cldnn::moe_les_routing_type::sigmoid_bias);
    ASSERT_EQ(loaded_prim._otd.les_router.gate_weights_nk, router_desc.gate_weights_nk);
    ASSERT_EQ(loaded_prim._otd.les_router.rms_gamma, router_desc.rms_gamma);
    ASSERT_EQ(loaded_prim._otd.les_router.routing_bias, router_desc.routing_bias);
}
