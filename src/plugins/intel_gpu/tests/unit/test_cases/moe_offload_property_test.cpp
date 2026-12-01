// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/core.hpp"
#include "test_utils/test_utils.h"

namespace ov::test {

using ::tests::get_engine_gpu_device_name;
using ::tests::get_test_default_config;
using ::tests::get_test_engine;

TEST(moe_offload_property_test, execution_config_roundtrip) {
    auto config = get_test_default_config(get_test_engine());

    ASSERT_EQ(config.get_offload_ratio(), 0U);

    config.set_property(ov::intel_gpu::offload_ratio(37));

    ASSERT_EQ(config.get_offload_ratio(), 37U);
}

TEST(moe_offload_property_test, default_value_is_zero) {
    auto config = get_test_default_config(get_test_engine());
    ASSERT_EQ(config.get_offload_ratio(), 0U);
}

TEST(moe_offload_property_test, set_and_get_various_values) {
    auto config = get_test_default_config(get_test_engine());

    config.set_property(ov::intel_gpu::offload_ratio(1));
    ASSERT_EQ(config.get_offload_ratio(), 1U);

    config.set_property(ov::intel_gpu::offload_ratio(50));
    ASSERT_EQ(config.get_offload_ratio(), 50U);

    config.set_property(ov::intel_gpu::offload_ratio(100));
    ASSERT_EQ(config.get_offload_ratio(), 100U);
    EXPECT_ANY_THROW(config.set_property(ov::intel_gpu::offload_ratio(101)));
}

TEST(moe_offload_property_test, set_back_to_zero_disables) {
    auto config = get_test_default_config(get_test_engine());

    config.set_property(ov::intel_gpu::offload_ratio(37));
    ASSERT_EQ(config.get_offload_ratio(), 37U);

    config.set_property(ov::intel_gpu::offload_ratio(0));
    ASSERT_EQ(config.get_offload_ratio(), 0U);
}

TEST(moe_offload_property_test, les_properties_default_and_roundtrip) {
    auto config = get_test_default_config(get_test_engine());

    ASSERT_TRUE(config.get_moe_offload_les());
    ASSERT_EQ(config.get_moe_offload_les_threads(), 0U);
    ASSERT_EQ(config.get_moe_offload_les_lookahead_depth(), 2U);
    ASSERT_EQ(config.get_moe_offload_les_max_prefetch(), 0U);

    config.set_property(ov::intel_gpu::moe_offload_les(false));
    ASSERT_FALSE(config.get_moe_offload_les());
    config.set_property(ov::intel_gpu::moe_offload_les(true));
    ASSERT_TRUE(config.get_moe_offload_les());

    config.set_property(ov::intel_gpu::moe_offload_les_threads(4));
    ASSERT_EQ(config.get_moe_offload_les_threads(), 4U);
    config.set_property(ov::intel_gpu::moe_offload_les_threads(32));
    ASSERT_EQ(config.get_moe_offload_les_threads(), 32U);
    EXPECT_ANY_THROW(config.set_property(ov::intel_gpu::moe_offload_les_threads(33)));

    config.set_property(ov::intel_gpu::moe_offload_les_lookahead_depth(0));
    ASSERT_EQ(config.get_moe_offload_les_lookahead_depth(), 0U);
    config.set_property(ov::intel_gpu::moe_offload_les_lookahead_depth(8));
    ASSERT_EQ(config.get_moe_offload_les_lookahead_depth(), 8U);
    EXPECT_ANY_THROW(config.set_property(ov::intel_gpu::moe_offload_les_lookahead_depth(9)));

    config.set_property(ov::intel_gpu::moe_offload_les_max_prefetch(16));
    ASSERT_EQ(config.get_moe_offload_les_max_prefetch(), 16U);
    config.set_property(ov::intel_gpu::moe_offload_les_max_prefetch(256));
    ASSERT_EQ(config.get_moe_offload_les_max_prefetch(), 256U);
    EXPECT_ANY_THROW(config.set_property(ov::intel_gpu::moe_offload_les_max_prefetch(257)));

    ov::Core core;
    const auto supported = core.get_property(get_engine_gpu_device_name(), ov::supported_properties);
    const auto has_prop = [&](const std::string& name) {
        return std::any_of(supported.begin(), supported.end(), [&](const ov::PropertyName& prop) {
            return static_cast<std::string>(prop) == name;
        });
    };
    EXPECT_FALSE(has_prop(ov::intel_gpu::moe_offload_les.name()));
    EXPECT_FALSE(has_prop(ov::intel_gpu::moe_offload_les_threads.name()));
    EXPECT_FALSE(has_prop(ov::intel_gpu::moe_offload_les_lookahead_depth.name()));
    EXPECT_FALSE(has_prop(ov::intel_gpu::moe_offload_les_max_prefetch.name()));
}

}  // namespace ov::test