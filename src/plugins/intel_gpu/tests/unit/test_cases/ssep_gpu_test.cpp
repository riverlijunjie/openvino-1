// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "random_generator.hpp"

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/softmax.hpp"

#include "primitive_inst.h"
#include "ssep_manager.hpp"

#include <memory>
#include <vector>

using namespace cldnn;
using namespace ::tests;

namespace {

ExecutionConfig make_config(engine& engine, int ssep_mode, bool dynamic) {
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (dynamic) {
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    }
    config.set_property(ov::intel_gpu::ssep(ssep_mode));
    return config;
}

std::vector<float> read(network& net, const primitive_id& id) {
    auto outputs = net.execute();
    auto output = outputs.at(id).get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> lock(output, net.get_stream());
    return std::vector<float>(lock.data(), lock.data() + output->count());
}

std::vector<float> read_f16(network& net, const primitive_id& id) {
    auto outputs = net.execute();
    auto output = outputs.at(id).get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> lock(output, net.get_stream());
    return std::vector<float>(lock.begin(), lock.end());
}

void expect_equal(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (size_t i = 0; i < expected.size(); ++i) {
        // Both networks run the same kernels: results are bit exact
        ASSERT_EQ(actual[i], expected[i]) << what << " at " << i;
    }
}

const ssep_stats& stats_of(const network& net) {
    auto stats = net.get_ssep_stats();
    OPENVINO_ASSERT(stats != nullptr, "SSEP is not enabled on the network");
    return *stats;
}

topology static_topology(const layout& in_layout, memory::ptr bias) {
    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("bias", bias));
    topology.add(activation("clamp", input_info("input"), activation_func::clamp, {-5.f, 5.f}));
    topology.add(eltwise("sum", {input_info("clamp"), input_info("bias")}, eltwise_mode::sum));
    topology.add(activation("relu", input_info("sum"), activation_func::relu));
    topology.add(softmax("softmax", input_info("relu"), 3));
    topology.add(reorder("out", input_info("softmax"), format::bfyx, data_types::f32));
    return topology;
}

}  // namespace

TEST(ssep_gpu_test, disabled_by_default) {
    auto& engine = get_test_engine();
    layout in_layout{{1, 2, 4, 4}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    network net(engine, static_topology(in_layout, bias), get_test_default_config(engine));
    ASSERT_EQ(net.get_ssep_stats(), nullptr);
}

TEST(ssep_gpu_test, static_network_replays_bit_exact) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    layout in_layout{{1, 2, 4, 8}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    set_values(bias, rg.generate_random_1d<float>(in_layout.count(), -2, 2));

    auto ref_input = engine.allocate_memory(in_layout);
    auto input = engine.allocate_memory(in_layout);
    network ref_net(engine, static_topology(in_layout, bias), make_config(engine, 0, false));
    network net(engine, static_topology(in_layout, bias), make_config(engine, 1, false));
    ASSERT_EQ(ref_net.get_ssep_stats(), nullptr);
    ref_net.set_input_data("input", ref_input);
    net.set_input_data("input", input);

    constexpr size_t iterations = 10;
    for (size_t iter = 0; iter < iterations; ++iter) {
        // New input values every step: a replay reads the current contents of the bound buffers
        const auto values = rg.generate_random_1d<float>(in_layout.count(), -10, 10);
        set_values(ref_input, values);
        set_values(input, values);
        expect_equal(read(net, "out"), read(ref_net, "out"), "iteration " + std::to_string(iter));
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.steps, iterations);
    EXPECT_EQ(stats.captures, 2u);
    EXPECT_EQ(stats.arms, 1u);
    EXPECT_EQ(stats.capture_failures, 0u);
    EXPECT_EQ(stats.replays, iterations - 2);
}

TEST(ssep_gpu_test, input_buffer_change_falls_back) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    layout in_layout{{1, 2, 4, 8}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    set_values(bias, rg.generate_random_1d<float>(in_layout.count(), -2, 2));

    network ref_net(engine, static_topology(in_layout, bias), make_config(engine, 0, false));
    network net(engine, static_topology(in_layout, bias), make_config(engine, 1, false));
    std::vector<memory::ptr> inputs = {engine.allocate_memory(in_layout), engine.allocate_memory(in_layout)};
    for (auto& mem : inputs) {
        set_values(mem, rg.generate_random_1d<float>(in_layout.count(), -10, 10));
    }

    size_t step = 0;
    for (size_t round = 0; round < 3; ++round) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            ref_net.set_input_data("input", inputs[i]);
            net.set_input_data("input", inputs[i]);
            for (size_t iter = 0; iter < 4; ++iter, ++step) {
                expect_equal(read(net, "out"), read(ref_net, "out"), "step " + std::to_string(step));
            }
        }
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.steps, step);
    // The first plan needs two captures. Every switch of the input buffer drops the plan, and one capture arms it again:
    // it differs from the dropped plan only in the input buffer.
    EXPECT_EQ(stats.arms, 6u);
    EXPECT_EQ(stats.single_capture_arms, 5u);
    EXPECT_EQ(stats.captures, 7u);
    EXPECT_EQ(stats.replays, 17u);
    EXPECT_EQ(stats.misses_key + stats.misses_epoch, 5u);
}

TEST(ssep_gpu_test, output_memory_change_falls_back) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    layout in_layout{{1, 2, 4, 8}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    set_values(bias, rg.generate_random_1d<float>(in_layout.count(), -2, 2));

    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -10, 10));
    network ref_net(engine, static_topology(in_layout, bias), make_config(engine, 0, false));
    network net(engine, static_topology(in_layout, bias), make_config(engine, 1, false));
    ref_net.set_input_data("input", input);
    net.set_input_data("input", input);
    const auto expected = read(ref_net, "out");

    for (size_t iter = 0; iter < 4; ++iter) {
        expect_equal(read(net, "out"), expected, "before output change, iteration " + std::to_string(iter));
    }
    ASSERT_TRUE(stats_of(net).replays > 0);

    auto user_output = engine.allocate_memory(in_layout);
    net.set_output_memory("out", user_output);
    for (size_t iter = 0; iter < 4; ++iter) {
        auto outputs = net.execute();
        ASSERT_TRUE(engine.is_the_same_buffer(*outputs.at("out").get_memory(), *user_output));
        cldnn::mem_lock<float, mem_lock_type::read> lock(user_output, net.get_stream());
        expect_equal(std::vector<float>(lock.data(), lock.data() + user_output->count()), expected,
                     "after output change, iteration " + std::to_string(iter));
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.arms, 2u);
    EXPECT_EQ(stats.single_capture_arms, 1u);
    EXPECT_EQ(stats.replays, 5u);
    EXPECT_EQ(stats.misses_key + stats.misses_epoch, 1u);
}

TEST(ssep_gpu_test, dynamic_network_replays_until_shape_changes) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t features = 32;
    const int64_t out_features = 16;
    auto weights = engine.allocate_memory({ov::PartialShape{out_features, features}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(out_features * features, -1, 1));

    layout dyn_layout{ov::PartialShape{ov::Dimension::dynamic(), features}, data_types::f32, format::bfyx};
    auto make_topology = [&]() {
        topology topology;
        topology.add(input_layout("input", dyn_layout));
        topology.add(data("weights", weights));
        topology.add(activation("relu", input_info("input"), activation_func::relu));
        topology.add(fully_connected("fc", input_info("relu"), "weights", "", 2, 2));
        topology.add(shape_of("shape", input_info("fc"), data_types::i64));
        topology.add(reshape("reshape", input_info("fc"), input_info("shape"), false, ov::PartialShape::dynamic(2)));
        topology.add(activation("out", input_info("reshape"), activation_func::hyperbolic_tan));
        return topology;
    };

    network ref_net(engine, make_topology(), make_config(engine, 0, true));
    network net(engine, make_topology(), make_config(engine, 1, true));

    size_t step = 0;
    size_t steps_per_shape = 6;
    for (int64_t batch : {3, 3, 7, 1}) {
        layout in_layout{ov::PartialShape{batch, features}, data_types::f32, format::bfyx};
        auto input = engine.allocate_memory(in_layout);
        ref_net.set_input_data("input", input);
        net.set_input_data("input", input);
        for (size_t iter = 0; iter < steps_per_shape; ++iter, ++step) {
            set_values(input, rg.generate_random_1d<float>(in_layout.count(), -3, 3));
            expect_equal(read(net, "out"), read(ref_net, "out"), "batch " + std::to_string(batch) + " step " + std::to_string(step));
        }
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.steps, step);
    EXPECT_EQ(stats.capture_failures, 0u);
    // A new input buffer (or shape) drops the plan. The first capture after it refreshes shape_info on the host, the
    // second one finds it unchanged: they still match, so the plan is armed again after two steps.
    EXPECT_EQ(stats.capture_mismatches, 0u);
    EXPECT_EQ(stats.arms, 4u);
    EXPECT_EQ(stats.misses_key + stats.misses_epoch, 3u);
    // A new buffer with the same shape (second batch of 3) needs one capture, a new shape two
    EXPECT_EQ(stats.single_capture_arms, 1u);
    EXPECT_EQ(stats.replays, 4u * (steps_per_shape - 2) + 1);
}

TEST(ssep_gpu_test, onednn_fully_connected_replays) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN is not used without immad support";
    }
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t batch = 8;
    const int64_t features = 64;
    const int64_t out_features = 32;
    auto weights = engine.allocate_memory({ov::PartialShape{out_features, features}, data_types::f16, format::bfyx});
    set_values(weights, rg.generate_random_1d<ov::float16>(out_features * features, -1, 1));
    layout in_layout{ov::PartialShape{batch, features}, data_types::f16, format::bfyx};

    auto make_topology = [&]() {
        topology topology;
        topology.add(input_layout("input", in_layout));
        topology.add(data("weights", weights));
        topology.add(fully_connected("fc", input_info("input"), "weights", "", 2, 2));
        return topology;
    };

    auto make = [&](int mode) {
        auto config = make_config(engine, mode, false);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc", {format::bfyx, "", impl_types::onednn}}}));
        return config;
    };
    network ref_net(engine, make_topology(), make(0));
    network net(engine, make_topology(), make(1));
    ASSERT_TRUE(net.get_primitive("fc")->get_impl()->is_onednn());

    auto input = engine.allocate_memory(in_layout);
    ref_net.set_input_data("input", input);
    net.set_input_data("input", input);
    constexpr size_t iterations = 8;
    for (size_t iter = 0; iter < iterations; ++iter) {
        set_values(input, rg.generate_random_1d<ov::float16>(in_layout.count(), -2, 2));
        expect_equal(read_f16(net, "fc"), read_f16(ref_net, "fc"), "iteration " + std::to_string(iter));
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.capture_failures, 0u);
    EXPECT_EQ(stats.arms, 1u);
    EXPECT_EQ(stats.replays, iterations - 2);
}

TEST(ssep_gpu_test, shadow_mode_detects_no_mismatch) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    layout in_layout{{1, 2, 4, 8}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    set_values(bias, rg.generate_random_1d<float>(in_layout.count(), -2, 2));

    auto input = engine.allocate_memory(in_layout);
    network ref_net(engine, static_topology(in_layout, bias), make_config(engine, 0, false));
    auto config = make_config(engine, 2, false);
    config.set_property(ov::intel_gpu::ssep_shadow_period(3));
    network net(engine, static_topology(in_layout, bias), config);
    ref_net.set_input_data("input", input);
    net.set_input_data("input", input);

    constexpr size_t iterations = 14;
    for (size_t iter = 0; iter < iterations; ++iter) {
        set_values(input, rg.generate_random_1d<float>(in_layout.count(), -10, 10));
        expect_equal(read(net, "out"), read(ref_net, "out"), "iteration " + std::to_string(iter));
    }

    const auto& stats = stats_of(net);
    EXPECT_EQ(stats.arms, 1u);
    EXPECT_GE(stats.shadow_checks, 3u);
    EXPECT_EQ(stats.shadow_mismatches, 0u);
    EXPECT_EQ(stats.replays + stats.shadow_checks + 2, iterations);
}

TEST(ssep_gpu_test, not_supported_with_profiling) {
    auto& engine = get_test_engine();
    layout in_layout{{1, 2, 4, 4}, data_types::f32, format::bfyx};
    auto bias = engine.allocate_memory(in_layout);
    auto config = make_config(engine, 1, false);
    config.set_property(ov::enable_profiling(true));
    network net(engine, static_topology(in_layout, bias), config);
    ASSERT_EQ(net.get_ssep_stats(), nullptr);
}
