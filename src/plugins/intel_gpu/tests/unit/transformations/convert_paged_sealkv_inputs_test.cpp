// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/convert_paged_sealkv_inputs.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"

namespace {

using Pass = ov::intel_gpu::ConvertPagedSealKVInputs;
namespace v0 = ov::op::v0;
const auto DYN = ov::Dimension::dynamic();

struct PaModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<v0::Parameter> key_cache, value_cache;
};

std::shared_ptr<ov::op::PagedAttentionExtension> make_pa(const std::shared_ptr<v0::Parameter>& key_cache,
                                                         const std::shared_ptr<v0::Parameter>& value_cache,
                                                         ov::ParameterVector& params,
                                                         bool rt_info) {
    auto p = [&params](ov::element::Type t, ov::PartialShape s) {
        auto x = std::make_shared<v0::Parameter>(t, s);
        params.push_back(x);
        return x;
    };
    ov::OutputVector in{p(ov::element::f32, {DYN, 32 * 128}),
                        p(ov::element::f32, {DYN, 8 * 128}),
                        p(ov::element::f32, {DYN, 8 * 128}),
                        key_cache,
                        value_cache,
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        std::make_shared<v0::Constant>(ov::element::f32, ov::Shape{}, 0.088F),
                        std::make_shared<v0::Constant>(ov::element::i32, ov::Shape{}, 0),
                        std::make_shared<v0::Constant>(ov::element::f32, ov::Shape{0}),
                        p(ov::element::i32, {}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::f32, {DYN}),
                        p(ov::element::f32, {DYN}),
                        p(ov::element::i32, ov::PartialShape{}),
                        p(ov::element::i32, ov::PartialShape{}),
                        std::make_shared<v0::Constant>(ov::element::f32, ov::Shape{0, 0, 0, 0}),
                        p(ov::element::i32, ov::PartialShape{}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {DYN}),
                        p(ov::element::i32, {0}),
                        p(ov::element::u8, {DYN}),
                        p(ov::element::i32, {DYN})};
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(in);
    if (rt_info) {
        pa->get_rt_info()["num_k_heads"] = 8;
        pa->get_rt_info()["k_head_size"] = 128;
        pa->get_rt_info()["num_v_heads"] = 8;
        pa->get_rt_info()["v_head_size"] = 128;
    }
    return pa;
}

PaModel make_model(bool rt_info = true, bool shared_cache = false) {
    PaModel m;
    ov::ParameterVector params;
    m.key_cache = std::make_shared<v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
    m.value_cache = std::make_shared<v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
    params.push_back(m.key_cache);
    params.push_back(m.value_cache);
    ov::OutputVector outs{make_pa(m.key_cache, m.value_cache, params, rt_info)->output(0)};
    if (shared_cache) {
        outs.push_back(make_pa(m.key_cache, m.value_cache, params, rt_info)->output(0));
    }
    m.model = std::make_shared<ov::Model>(outs, params);
    return m;
}

void run_pass(const std::shared_ptr<ov::Model>& model, const ov::intel_gpu::op::SealKVCodec& codec) {
    ov::pass::Manager manager;
    manager.get_pass_config()->set_callback<Pass>(Pass::skip);
    manager.register_pass<Pass>(codec);
    manager.run_passes(model);
}

TEST(sealkv_transformation, k4v4_pages) {
    auto m = make_model();
    run_pass(m.model, {4, 4});
    EXPECT_EQ(m.key_cache->get_element_type(), ov::element::u8);
    EXPECT_EQ(m.key_cache->get_partial_shape(), (ov::PartialShape{DYN, 8, 18, 64}));
    EXPECT_EQ(m.value_cache->get_partial_shape(), (ov::PartialShape{DYN, 8, 18, 64}));
}

TEST(sealkv_transformation, k4v2_and_k2v2_pages) {
    auto m = make_model();
    run_pass(m.model, {4, 2});
    EXPECT_EQ(m.key_cache->get_partial_shape(), (ov::PartialShape{DYN, 8, 18, 64}));
    EXPECT_EQ(m.value_cache->get_partial_shape(), (ov::PartialShape{DYN, 8, 10, 64}));
    EXPECT_EQ(m.value_cache->get_element_type(), ov::element::u8);
    auto m2 = make_model();
    run_pass(m2.model, {2, 2});
    EXPECT_EQ(m2.key_cache->get_partial_shape(), (ov::PartialShape{DYN, 8, 10, 64}));
}

TEST(sealkv_transformation, rejects_missing_head_geometry) {
    auto m = make_model(false);
    EXPECT_THROW(run_pass(m.model, {4, 4}), ov::Exception);
}

TEST(sealkv_transformation, rejects_caches_shared_between_layers) {
    auto m = make_model(true, true);
    EXPECT_THROW(run_pass(m.model, {4, 4}), ov::Exception);
}

}  // namespace
