// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "les_coordinator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#    define OV_GPU_LES_X86_AVX2_TARGET 1
#endif

#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "moe_3gemm_base.hpp"
#include "moe_3gemm_fused_inst.h"

namespace ov::intel_gpu::ocl::moe {

namespace {

bool cpu_has_avx2_fma_f16c() noexcept {
#if defined(OV_GPU_LES_X86_AVX2_TARGET)
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return supported;
#else
    return false;
#endif
}

#if defined(OV_GPU_LES_X86_AVX2_TARGET)
__attribute__((target("avx2,fma,f16c"))) void convert_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t count) {
    size_t i = 0U;
    for (; (i + 8U) <= count; i += 8U) {
        const __m128i half_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(half_vec));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(ov::float16::from_bits(src[i]));
    }
}

__attribute__((target("avx2,fma,f16c"))) float hsum256_ps(__m256 v) noexcept {
    const __m128 low = _mm256_castps256_ps128(v);
    const __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

__attribute__((target("avx2,fma,f16c"))) bool rescale_rmsnorm_avx2(const float* u_src,
                                                                   const float* g_src,
                                                                   const float* g_dst,
                                                                   size_t hidden_size,
                                                                   float dst_eps,
                                                                   float* out_u) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 thresh_vec = _mm256_set1_ps(1e-3F);
    const __m256 one_vec = _mm256_set1_ps(1.0F);
    const __m256 zero_vec = _mm256_setzero_ps();
    const __m256 inf_vec = _mm256_set1_ps(std::numeric_limits<float>::infinity());

    __m256 sum_sq_vec = _mm256_setzero_ps();
    size_t j = 0U;
    for (; (j + 8U) <= hidden_size; j += 8U) {
        const __m256 g_vec = _mm256_loadu_ps(g_src + j);
        const __m256 abs_g = _mm256_andnot_ps(sign_mask, g_vec);
        const __m256 valid_mask = _mm256_cmp_ps(abs_g, thresh_vec, _CMP_GT_OQ);
        const __m256 safe_g = _mm256_blendv_ps(one_vec, g_vec, valid_mask);
        const __m256 u_vec = _mm256_loadu_ps(u_src + j);
        const __m256 h_vec = _mm256_blendv_ps(zero_vec, _mm256_div_ps(u_vec, safe_g), valid_mask);
        const __m256 abs_h = _mm256_andnot_ps(sign_mask, h_vec);
        if (_mm256_movemask_ps(_mm256_cmp_ps(abs_h, inf_vec, _CMP_LT_OQ)) != 0xFF) {
            return false;
        }
        _mm256_storeu_ps(out_u + j, h_vec);
        sum_sq_vec = _mm256_fmadd_ps(h_vec, h_vec, sum_sq_vec);
    }

    float sum_sq = hsum256_ps(sum_sq_vec);
    for (; j < hidden_size; ++j) {
        float h_hat = 0.0F;
        if (std::abs(g_src[j]) > 1e-3F) {
            h_hat = u_src[j] / g_src[j];
        }
        if (!std::isfinite(h_hat)) {
            return false;
        }
        out_u[j] = h_hat;
        sum_sq += (h_hat * h_hat);
    }
    if (!std::isfinite(sum_sq)) {
        return false;
    }

    const float mean_sq = sum_sq / static_cast<float>(hidden_size);
    const float safe_eps = std::max(dst_eps, 1e-12F);
    const float inv_rms = 1.0F / std::sqrt(mean_sq + safe_eps);
    const __m256 inv_rms_vec = _mm256_set1_ps(inv_rms);

    j = 0U;
    for (; (j + 8U) <= hidden_size; j += 8U) {
        const __m256 h_vec = _mm256_loadu_ps(out_u + j);
        const __m256 gd_vec = _mm256_loadu_ps(g_dst + j);
        _mm256_storeu_ps(out_u + j, _mm256_mul_ps(_mm256_mul_ps(h_vec, inv_rms_vec), gd_vec));
    }
    for (; j < hidden_size; ++j) {
        out_u[j] = out_u[j] * inv_rms * g_dst[j];
    }
    return true;
}

__attribute__((target("avx2,fma,f16c"))) void compute_gate_logits_avx2(const float* weights_nk,
                                                                       const float* u_vec,
                                                                       const std::vector<float>& linear_bias,
                                                                       size_t num_expert,
                                                                       size_t hidden_size,
                                                                       float* out_logits) {
    size_t e = 0U;
    for (; (e + 4U) <= num_expert; e += 4U) {
        const float* w0 = weights_nk + (e * hidden_size);
        const float* w1 = w0 + hidden_size;
        const float* w2 = w1 + hidden_size;
        const float* w3 = w2 + hidden_size;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        size_t j = 0U;
        for (; (j + 8U) <= hidden_size; j += 8U) {
            const __m256 u = _mm256_loadu_ps(u_vec + j);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), u, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), u, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), u, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), u, acc3);
        }

        float l0 = hsum256_ps(acc0) + ((e < linear_bias.size()) ? linear_bias[e] : 0.0F);
        float l1 = hsum256_ps(acc1) + (((e + 1U) < linear_bias.size()) ? linear_bias[e + 1U] : 0.0F);
        float l2 = hsum256_ps(acc2) + (((e + 2U) < linear_bias.size()) ? linear_bias[e + 2U] : 0.0F);
        float l3 = hsum256_ps(acc3) + (((e + 3U) < linear_bias.size()) ? linear_bias[e + 3U] : 0.0F);

        for (; j < hidden_size; ++j) {
            const float u_val = u_vec[j];
            l0 += (w0[j] * u_val);
            l1 += (w1[j] * u_val);
            l2 += (w2[j] * u_val);
            l3 += (w3[j] * u_val);
        }

        out_logits[e] = l0;
        out_logits[e + 1U] = l1;
        out_logits[e + 2U] = l2;
        out_logits[e + 3U] = l3;
    }

    for (; e < num_expert; ++e) {
        const float* w_row = weights_nk + (e * hidden_size);
        __m256 acc = _mm256_setzero_ps();
        size_t j = 0U;
        for (; (j + 8U) <= hidden_size; j += 8U) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j), _mm256_loadu_ps(u_vec + j), acc);
        }
        float logit = hsum256_ps(acc) + ((e < linear_bias.size()) ? linear_bias[e] : 0.0F);
        for (; j < hidden_size; ++j) {
            logit += (w_row[j] * u_vec[j]);
        }
        out_logits[e] = logit;
    }
}
#endif

}  // namespace

void convert_f16_to_f32_cpu(const ov::float16* src, float* dst, size_t count) {
    if (src == nullptr || dst == nullptr || count == 0U) {
        return;
    }
#if defined(OV_GPU_LES_X86_AVX2_TARGET)
    if (cpu_has_avx2_fma_f16c()) {
        convert_f16_to_f32_avx2(reinterpret_cast<const uint16_t*>(src), dst, count);
        return;
    }
#endif
    for (size_t i = 0U; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

std::vector<uint32_t> predict_les_router_topk_cpu(const cldnn::moe_les_router_desc& src_desc,
                                                  const cldnn::moe_les_router_desc& dst_desc,
                                                  const std::vector<float>& dst_gate_weights_f32,
                                                  size_t num_expert,
                                                  size_t hidden_size,
                                                  size_t max_k,
                                                  const std::vector<float>& u_src_f32,
                                                  size_t decision_top_k,
                                                  float min_norm_margin) {
    if (!dst_desc.is_valid() || num_expert == 0U || hidden_size == 0U || max_k == 0U) {
        return {};
    }
    if (u_src_f32.size() < hidden_size || dst_gate_weights_f32.size() < (num_expert * hidden_size)) {
        return {};
    }

    const bool use_avx2 = cpu_has_avx2_fma_f16c();
    std::vector<float> rescaled_u;
    const float* u_target_ptr = u_src_f32.data();

    if (src_desc.has_rms && dst_desc.has_rms && src_desc.rms_gamma.size() == hidden_size && dst_desc.rms_gamma.size() == hidden_size) {
        rescaled_u.resize(hidden_size);
#if defined(OV_GPU_LES_X86_AVX2_TARGET)
        if (use_avx2) {
            if (!rescale_rmsnorm_avx2(u_src_f32.data(),
                                      src_desc.rms_gamma.data(),
                                      dst_desc.rms_gamma.data(),
                                      hidden_size,
                                      dst_desc.rms_eps,
                                      rescaled_u.data())) {
                return {};
            }
            u_target_ptr = rescaled_u.data();
        } else
#endif
        {
            float sum_sq = 0.0F;
            for (size_t j = 0U; j < hidden_size; ++j) {
                const float g_src = src_desc.rms_gamma[j];
                float h_hat = 0.0F;
                if (std::abs(g_src) > 1e-3F) {
                    h_hat = u_src_f32[j] / g_src;
                }
                if (!std::isfinite(h_hat)) {
                    return {};
                }
                rescaled_u[j] = h_hat;
                sum_sq += (h_hat * h_hat);
            }
            if (!std::isfinite(sum_sq)) {
                return {};
            }
            const float mean_sq = sum_sq / static_cast<float>(hidden_size);
            const float safe_eps = std::max(dst_desc.rms_eps, 1e-12F);
            const float inv_rms = 1.0F / std::sqrt(mean_sq + safe_eps);
            for (size_t j = 0U; j < hidden_size; ++j) {
                rescaled_u[j] = rescaled_u[j] * inv_rms * dst_desc.rms_gamma[j];
            }
            u_target_ptr = rescaled_u.data();
        }
    }

    std::vector<float> logits(num_expert);
#if defined(OV_GPU_LES_X86_AVX2_TARGET)
    if (use_avx2) {
        compute_gate_logits_avx2(dst_gate_weights_f32.data(), u_target_ptr, dst_desc.gate_linear_bias, num_expert, hidden_size, logits.data());
    } else
#endif
    {
        for (size_t e = 0U; e < num_expert; ++e) {
            const float* w_row = dst_gate_weights_f32.data() + (e * hidden_size);
            float logit = (e < dst_desc.gate_linear_bias.size()) ? dst_desc.gate_linear_bias[e] : 0.0F;
            for (size_t j = 0U; j < hidden_size; ++j) {
                logit += (w_row[j] * u_target_ptr[j]);
            }
            logits[e] = logit;
        }
    }

    std::vector<float> scores(num_expert);
    size_t finite_count = 0U;
    const bool is_sigmoid_bias = (dst_desc.routing_type == cldnn::moe_les_routing_type::sigmoid_bias);

    for (size_t e = 0U; e < num_expert; ++e) {
        const float logit = logits[e];
        float raw_score = logit;
        if (is_sigmoid_bias) {
            if (std::isfinite(logit)) {
                const float clamped = std::clamp(logit, -80.0F, 80.0F);
                const float sig = 1.0F / (1.0F + std::exp(-clamped));
                const float r_bias = (e < dst_desc.routing_bias.size()) ? dst_desc.routing_bias[e] : 0.0F;
                raw_score = sig + r_bias;
            } else {
                raw_score = std::numeric_limits<float>::quiet_NaN();
            }
        }

        if (std::isfinite(raw_score)) {
            scores[e] = raw_score;
            ++finite_count;
        } else {
            scores[e] = -std::numeric_limits<float>::infinity();
        }
    }

    if (finite_count == 0U) {
        return {};
    }

    const size_t k = std::min(max_k, num_expert);
    const bool apply_margin_gate = (decision_top_k > 0U) && (min_norm_margin > 0.0F) && (num_expert > decision_top_k) && (finite_count > decision_top_k);
    const size_t sort_k = apply_margin_gate ? std::max(k, std::min(decision_top_k + 1U, num_expert)) : k;

    std::vector<uint32_t> indices(num_expert);
    for (size_t e = 0U; e < num_expert; ++e) {
        indices[e] = static_cast<uint32_t>(e);
    }

    std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(sort_k), indices.end(), [&scores](uint32_t a, uint32_t b) {
        if (scores[a] != scores[b]) {
            return scores[a] > scores[b];
        }
        return a < b;
    });

    size_t keep_k = k;
    if (apply_margin_gate && k > 1U) {
        const float best_score = scores[indices[0U]];
        const float boundary_score = scores[indices[decision_top_k]];
        if (std::isfinite(best_score) && std::isfinite(boundary_score)) {
            const float spread = std::max(best_score - boundary_score, 1e-6F);
            const float min_score = boundary_score + (min_norm_margin * spread);
            keep_k = 1U;
            while (keep_k < k && scores[indices[keep_k]] >= min_score) {
                ++keep_k;
            }
        }
    }

    indices.resize(keep_k);
    return indices;
}

LesCoordinator::LesCoordinator(cldnn::network& net) {
    const auto& config = net.get_config();
    _lookahead_depth = config.get_moe_offload_les_lookahead_depth();
    _max_prefetch_cfg = config.get_moe_offload_les_max_prefetch();

    const size_t cfg_threads = config.get_moe_offload_les_threads();
    if (cfg_threads == 0U) {
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t auto_threads = (hw > 0U) ? static_cast<size_t>(hw / 4U) : 2U;
        _num_workers = std::clamp<size_t>(auto_threads, 1U, 6U);
    } else {
        _num_workers = std::clamp<size_t>(cfg_threads, 1U, 32U);
    }

    auto prog = net.get_program();
    if (prog == nullptr) {
        return;
    }

    auto& engine = net.get_engine();
    size_t max_expert_weight_bytes = 0U;

    for (const auto* p_node : prog->get_processing_order()) {
        if (p_node == nullptr || p_node->can_be_optimized() || !p_node->is_in_data_flow()) {
            continue;
        }
        if (!p_node->is_type<cldnn::moe_3gemm_fused_compressed>()) {
            continue;
        }

        const auto& moe_node = p_node->as<cldnn::moe_3gemm_fused_compressed>();
        const auto desc = moe_node.get_primitive();
        if (desc->_otd.lru_expert_num == 0U) {
            continue;
        }

        auto base_wp = moe_node.get_or_create_weight_provider([&desc, p_node]() -> std::shared_ptr<cldnn::moe_weight_provider_base> {
            auto wp =
                std::make_shared<OffloadExpertWeightProvider>(desc->_otd.lru_expert_num, desc->_config, desc->_otd.weight_bin_offsets, desc->_otd.weights_path);
            const auto w_idx = static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0);
            if (p_node->get_dependencies().size() > w_idx && desc->_otd.lru_expert_num >= static_cast<size_t>(desc->_config.top_k)) {
                const auto w_dt = p_node->get_input_layout(w_idx).data_type;
                const bool gemv_dt = (w_dt == cldnn::data_types::u4 || w_dt == cldnn::data_types::i4 || w_dt == cldnn::data_types::u8 ||
                                      w_dt == cldnn::data_types::i8 || w_dt == cldnn::data_types::f16);
                wp->set_supports_les_decode(gemv_dt);
            }
            return wp;
        });
        auto provider = std::dynamic_pointer_cast<OffloadExpertWeightProvider>(base_wp);
        OPENVINO_ASSERT(provider != nullptr, "Failed to resolve OffloadExpertWeightProvider in LesCoordinator for ", p_node->id());

        provider->verify_or_bind_network(net.get_id(), p_node->id());

        auto inst = net.get_primitive(p_node->id());
        LayerContext ctx;
        ctx.node_id = p_node->id();
        ctx.provider = provider;
        ctx.num_expert = static_cast<size_t>(desc->_config.num_expert);
        ctx.top_k = static_cast<size_t>(desc->_config.top_k);
        ctx.hidden_size = static_cast<size_t>(desc->_config.hidden_size);
        ctx.router_desc = desc->_otd.les_router;

        if (ctx.router_desc.is_valid()) {
            ctx.gate_weights_f32.resize(ctx.router_desc.gate_weights_nk.size());
            for (size_t i = 0U; i < ctx.router_desc.gate_weights_nk.size(); ++i) {
                ctx.gate_weights_f32[i] = static_cast<float>(ctx.router_desc.gate_weights_nk[i]);
            }
        }

        RoutedWeightViews weight_only_views{};
        for (size_t i = 0U; i < 3U; ++i) {
            const size_t w_idx = static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0) + (3U * i);
            ctx.weight_slots[i] = inst->input_memory_ptr(w_idx);
            weight_only_views.weight[i] = ctx.weight_slots[i];
            if (ctx.weight_slots[i] && ctx.num_expert > 0U) {
                ctx.weight_slice_bytes[i] = ctx.weight_slots[i]->get_layout().bytes_count() / ctx.num_expert;
            }
            ctx.single_expert_weight_bytes += ctx.weight_slice_bytes[i];
        }
        provider->update_slot_handles(weight_only_views);

        max_expert_weight_bytes = std::max(max_expert_weight_bytes, ctx.single_expert_weight_bytes);
        const auto layer_idx = static_cast<int32_t>(_layers.size());
        provider->set_les_layer_idx(layer_idx);
        _layers.push_back(std::move(ctx));
    }

    // Detect cross-layer physical weight buffer sharing via engine.is_the_same_buffer.
    for (size_t a = 0U; a < _layers.size(); ++a) {
        for (size_t b = a + 1U; b < _layers.size(); ++b) {
            if (_layers[a].weight_slots[0] && _layers[b].weight_slots[0] &&
                engine.is_the_same_buffer(*_layers[a].weight_slots[0], *_layers[b].weight_slots[0])) {
                _layers[a].shares_weight_buffer = true;
                _layers[b].shares_weight_buffer = true;
            }
        }
    }

    if (_layers.empty() || max_expert_weight_bytes == 0U) {
        return;
    }

    auto async_copy = moe_otd::create_async_copy_stream(engine, config);
    _copy_stream = std::move(async_copy.stream);
    _stats.uses_bcs_dma.store(async_copy.uses_dedicated_copy_family, std::memory_order_relaxed);

    const size_t pool_count = moe_otd::UsmHostStagingPool::compute_pool_count(_num_workers, max_expert_weight_bytes);
    _staging_pool.init(engine, max_expert_weight_bytes, pool_count);

    _workers.reserve(_num_workers);
    for (size_t w = 0U; w < _num_workers; ++w) {
        _workers.emplace_back(&LesCoordinator::worker_loop, this);
    }

    GPU_DEBUG_INFO << "MOE LES initialized: layers=" << _layers.size() << ", workers=" << _num_workers << ", staging_slots=" << pool_count
                   << ", max_expert_bytes=" << max_expert_weight_bytes << ", dedicated_bcs=" << (async_copy.uses_dedicated_copy_family ? 1 : 0) << std::endl;
}

LesCoordinator::~LesCoordinator() {
    shutdown();
}

void LesCoordinator::shutdown() {
    _staging_pool.notify_shutdown();
    {
        LeafLockGuard lock(_queue_mutex);
        _shutdown = true;
        _predict_slot.reset();
        _prefetch_queue.clear();
    }
    _cv.notify_all();

    for (auto& th : _workers) {
        if (th.joinable()) {
            th.join();
        }
    }
    _workers.clear();

    if (_copy_stream != nullptr) {
        _copy_stream->finish();
    }

    _staging_pool.clear();

    for (auto& layer : _layers) {
        if (layer.provider) {
            layer.provider->cache().clear_events();
        }
    }

    _copy_stream.reset();
}

uint64_t LesCoordinator::quiesce_for_sync_exec() {
    const uint64_t sync_step = _current_step_id.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    _current_layer_idx.store(UINT32_MAX, std::memory_order_release);
    _last_decode_layer_idx = UINT32_MAX;

    size_t dropped = 0U;
    {
        LeafLockGuard lock(_queue_mutex);
        _predict_slot.reset();
        dropped = _prefetch_queue.size();
        _prefetch_queue.clear();
    }
    if (dropped > 0U) {
        _stats.stale_dropped.fetch_add(dropped, std::memory_order_relaxed);
        if (auto* perf = moe_otd::get_perf_counters()) {
            perf->les_stale_dropped.fetch_add(dropped, std::memory_order_relaxed);
        }
    }
    return sync_step;
}

uint64_t LesCoordinator::begin_decode_layer(uint32_t layer_idx) noexcept {
    uint64_t step_id = _current_step_id.load(std::memory_order_acquire);
    if (_last_decode_layer_idx == UINT32_MAX || layer_idx <= _last_decode_layer_idx || step_id == 0U) {
        step_id = _current_step_id.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    }
    _last_decode_layer_idx = layer_idx;
    _current_layer_idx.store(layer_idx, std::memory_order_release);
    return step_id;
}

std::optional<uint32_t> LesCoordinator::find_next_predictable_target(uint32_t src_layer_idx, uint32_t start_from_layer_idx) const noexcept {
    if (src_layer_idx >= _layers.size() || _lookahead_depth == 0U) {
        return std::nullopt;
    }
    const size_t src_hidden = _layers[src_layer_idx].hidden_size;
    const size_t max_bound = std::min(_layers.size(), static_cast<size_t>(src_layer_idx) + _lookahead_depth + 1U);
    for (size_t idx = start_from_layer_idx; idx < max_bound; ++idx) {
        if (_layers[idx].can_be_prefetch_target() && _layers[idx].hidden_size == src_hidden) {
            return static_cast<uint32_t>(idx);
        }
    }
    return std::nullopt;
}

bool LesCoordinator::has_predictable_target_after(uint32_t src_layer_idx) const noexcept {
    return find_next_predictable_target(src_layer_idx, src_layer_idx + 1U).has_value();
}

void LesCoordinator::submit_prediction(uint64_t step_id, uint32_t src_layer_idx, std::vector<float>&& u_src_f32) {
    if (_workers.empty() || src_layer_idx >= _layers.size()) {
        return;
    }
    {
        LeafLockGuard lock(_queue_mutex);
        if (_shutdown) {
            return;
        }
        _predict_slot = PredictJob{step_id, src_layer_idx, std::move(u_src_f32)};
    }
    _cv.notify_one();
}

std::optional<DecodeAcquireResult> LesCoordinator::acquire_for_decode_exec(uint32_t layer_idx,
                                                                           uint64_t step_id,
                                                                           const std::vector<uint32_t>& expert_ids,
                                                                           std::optional<std::vector<float>> next_u_src_f32) {
    OPENVINO_ASSERT(layer_idx < _layers.size(), "Invalid LES layer index ", layer_idx);
    auto& layer = _layers[layer_idx];
    auto& cache = layer.provider->cache();

    const auto wait_t0 = std::chrono::steady_clock::now();
    std::vector<size_t> slot_for_each_input;
    auto items_opt = cache.try_acquire_batch_for_exec(expert_ids, step_id, slot_for_each_input);
    if (!items_opt.has_value()) {
        return std::nullopt;
    }
    auto items = std::move(*items_opt);

    DecodeAcquireResult res;
    res.slot_for_each_input = std::move(slot_for_each_input);
    res.unique_slots.reserve(items.size());
    for (const auto& item : items) {
        res.unique_slots.push_back(item.slot);
    }

    struct RollbackGuard {
        LRUCache* cache_ptr = nullptr;
        const std::vector<ExecAcquireItem>* acq_items = nullptr;
        const std::vector<size_t>* pinned = nullptr;
        bool active = true;

        ~RollbackGuard() {
            if (active && cache_ptr != nullptr) {
                if (acq_items != nullptr) {
                    for (const auto& it : *acq_items) {
                        if (it.status == ExecAcquireStatus::NEED_URGENT_LOAD) {
                            cache_ptr->abort_loading(it.slot);
                        }
                    }
                }
                if (pinned != nullptr && !pinned->empty()) {
                    cache_ptr->release_pins(*pinned, nullptr);
                }
            }
        }
    } rollback{&cache, &items, &res.unique_slots, true};

    auto* perf = moe_otd::get_perf_counters();
    std::vector<size_t> urgent_item_indices;

    for (size_t i = 0U; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.status == ExecAcquireStatus::HIT_READY) {
            if (item.was_prefetched_for_step) {
                _stats.prefetch_hits.fetch_add(1U, std::memory_order_relaxed);
                if (perf != nullptr) {
                    perf->les_prefetch_hits.fetch_add(1U, std::memory_order_relaxed);
                }
            }
            if (item.was_inflight_wait) {
                _stats.inflight_hits.fetch_add(1U, std::memory_order_relaxed);
                if (perf != nullptr) {
                    perf->les_inflight_hits.fetch_add(1U, std::memory_order_relaxed);
                }
            }
            if (perf != nullptr) {
                perf->gpu_hits.fetch_add(1U, std::memory_order_relaxed);
            }
            if (item.write_ready_event != nullptr) {
                res.wait_write_events.push_back(item.write_ready_event);
            }
            if (item.need_params_sync) {
                res.params_to_sync.emplace_back(item.expert, item.slot);
            }
        } else {
            urgent_item_indices.push_back(i);
            res.params_to_sync.emplace_back(item.expert, item.slot);
        }
    }

    const size_t k_miss = urgent_item_indices.size();
    if (k_miss == 0U) {
        if (next_u_src_f32.has_value()) {
            submit_prediction(step_id, layer_idx, std::move(*next_u_src_f32));
        }
    } else {
        OPENVINO_ASSERT(_copy_stream != nullptr, "LES copy stream is not initialized");
        _stats.urgent_loads.fetch_add(k_miss, std::memory_order_relaxed);
        if (perf != nullptr) {
            perf->les_urgent_loads.fetch_add(k_miss, std::memory_order_relaxed);
            perf->gpu_misses.fetch_add(k_miss, std::memory_order_relaxed);
        }

        if (k_miss == 1U || _workers.empty()) {
            if (next_u_src_f32.has_value()) {
                submit_prediction(step_id, layer_idx, std::move(*next_u_src_f32));
            }
            for (const size_t idx : urgent_item_indices) {
                const auto& u_item = items[idx];
                auto write_ev = moe_otd::load_single_expert_weights_async(*_copy_stream,
                                                                          _bcs_enqueue_mutex,
                                                                          _staging_pool,
                                                                          layer.provider->weight_reader(),
                                                                          layer.weight_slots,
                                                                          layer.weight_slice_bytes,
                                                                          layer.provider->weight_bin_offsets(),
                                                                          u_item.expert,
                                                                          u_item.slot,
                                                                          u_item.evict_fences,
                                                                          cache,
                                                                          true);
                if (write_ev != nullptr) {
                    res.wait_write_events.push_back(std::move(write_ev));
                }
            }
        } else {
            const size_t worker_tasks = k_miss - 1U;
            auto batch_state = std::make_shared<UrgentBatchState>(k_miss, worker_tasks);
            {
                LeafLockGuard qlock(_queue_mutex);
                for (size_t t = 0U; t < worker_tasks; ++t) {
                    const auto& u_item = items[urgent_item_indices[t]];
                    _urgent_queue.push_back(UrgentJob{layer_idx, u_item.expert, u_item.slot, t, u_item.evict_fences, batch_state});
                }
                if (next_u_src_f32.has_value() && !_shutdown) {
                    _predict_slot = PredictJob{step_id, layer_idx, std::move(*next_u_src_f32)};
                }
            }
            _cv.notify_all();

            // Work-helping + dynamic work-stealing: Main thread loads the final missing expert immediately and then
            // steals any remaining queued urgent jobs in case background workers are finishing an in-progress pread.
            try {
                const auto& self_item = items[urgent_item_indices[k_miss - 1U]];
                batch_state->out_events[k_miss - 1U] = moe_otd::load_single_expert_weights_async(*_copy_stream,
                                                                                                 _bcs_enqueue_mutex,
                                                                                                 _staging_pool,
                                                                                                 layer.provider->weight_reader(),
                                                                                                 layer.weight_slots,
                                                                                                 layer.weight_slice_bytes,
                                                                                                 layer.provider->weight_bin_offsets(),
                                                                                                 self_item.expert,
                                                                                                 self_item.slot,
                                                                                                 self_item.evict_fences,
                                                                                                 cache,
                                                                                                 true);
            } catch (...) {
                if (!batch_state->has_error.exchange(true, std::memory_order_acq_rel)) {
                    batch_state->first_error = std::current_exception();
                }
            }

            for (;;) {
                std::optional<UrgentJob> stolen;
                {
                    LeafLockGuard qlock(_queue_mutex);
                    if (!_urgent_queue.empty() && _urgent_queue.back().batch_state.get() == batch_state.get()) {
                        stolen = std::move(_urgent_queue.back());
                        _urgent_queue.pop_back();
                    }
                }
                if (!stolen.has_value()) {
                    break;
                }
                execute_urgent_job(*stolen);
            }

            {
                LeafUniqueLock wait_lock(_queue_mutex);
                wait_lock.wait(_urgent_done_cv, [&batch_state] {
                    return batch_state->remaining.load(std::memory_order_acquire) == 0U;
                });
            }

            if (batch_state->has_error.load(std::memory_order_acquire)) {
                std::rethrow_exception(batch_state->first_error);
            }

            for (auto& ev : batch_state->out_events) {
                if (ev != nullptr) {
                    res.wait_write_events.push_back(std::move(ev));
                }
            }
        }
    }

    if (perf != nullptr) {
        const auto wait_t1 = std::chrono::steady_clock::now();
        perf->main_thread_wait_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(wait_t1 - wait_t0).count()),
                                            std::memory_order_relaxed);
    }

    rollback.active = false;
    return res;
}

void LesCoordinator::execute_urgent_job(const UrgentJob& job) {
    auto& layer = _layers[job.layer_idx];
    try {
        job.batch_state->out_events[job.task_idx] = moe_otd::load_single_expert_weights_async(*_copy_stream,
                                                                                              _bcs_enqueue_mutex,
                                                                                              _staging_pool,
                                                                                              layer.provider->weight_reader(),
                                                                                              layer.weight_slots,
                                                                                              layer.weight_slice_bytes,
                                                                                              layer.provider->weight_bin_offsets(),
                                                                                              job.expert,
                                                                                              job.slot,
                                                                                              job.evict_fences,
                                                                                              layer.provider->cache());
    } catch (...) {
        if (!job.batch_state->has_error.exchange(true, std::memory_order_acq_rel)) {
            job.batch_state->first_error = std::current_exception();
        }
    }

    bool all_done = false;
    {
        LeafLockGuard lock(_queue_mutex);
        if (job.batch_state->remaining.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
            all_done = true;
        }
    }
    if (all_done) {
        _urgent_done_cv.notify_one();
    }
}

void LesCoordinator::execute_predict_job(const PredictJob& job) {
    if (job.step_id != _current_step_id.load(std::memory_order_acquire)) {
        return;
    }

    const auto target_1_opt = find_next_predictable_target(job.src_layer_idx, job.src_layer_idx + 1U);
    if (!target_1_opt.has_value()) {
        return;
    }

    auto run_for_target = [&](uint32_t target_idx, size_t hop_idx, size_t& out_queue_depth_after) -> bool {
        if (job.step_id != _current_step_id.load(std::memory_order_acquire) || target_idx <= _current_layer_idx.load(std::memory_order_acquire)) {
            return false;
        }
        const auto& src_layer = _layers[job.src_layer_idx];
        auto& dst_layer = _layers[target_idx];
        const size_t cap = dst_layer.provider->resident_capacity();
        size_t max_k = dst_layer.top_k;
        size_t decision_k = 0U;
        float min_margin = 0.0F;
        if (_max_prefetch_cfg > 0U) {
            max_k = std::min(_max_prefetch_cfg, std::min(cap, dst_layer.num_expert));
            if (hop_idx >= 2U) {
                max_k = std::min<size_t>(max_k, 4U);
                decision_k = dst_layer.top_k;
                min_margin = 0.28F;
            }
        } else {
            // Auto precision-guided score-margin gating: suppress low-confidence tail false positives that pollute
            // the LRU cache and saturate PCIe bcs / NVMe bandwidth, while allowing confident layers full recall.
            decision_k = dst_layer.top_k;
            if (hop_idx == 1U) {
                max_k = std::min(dst_layer.top_k, cap);
                min_margin = 0.10F;
            } else {
                max_k = std::min<size_t>(std::min(dst_layer.top_k, cap), 4U);
                min_margin = 0.28F;
            }
        }
        const auto predicted = predict_les_router_topk_cpu(src_layer.router_desc,
                                                           dst_layer.router_desc,
                                                           dst_layer.gate_weights_f32,
                                                           dst_layer.num_expert,
                                                           dst_layer.hidden_size,
                                                           max_k,
                                                           job.u_src_f32,
                                                           decision_k,
                                                           min_margin);
        _stats.predictions.fetch_add(1U, std::memory_order_relaxed);
        if (auto* perf = moe_otd::get_perf_counters()) {
            perf->les_predictions.fetch_add(1U, std::memory_order_relaxed);
        }
        if (predicted.empty()) {
            return false;
        }

        const auto missing = dst_layer.provider->cache().filter_missing_and_touch_present(predicted, job.step_id);
        size_t submitted = 0U;
        {
            LeafLockGuard lock(_queue_mutex);
            if (_shutdown || job.step_id != _current_step_id.load(std::memory_order_relaxed)) {
                out_queue_depth_after = 0U;
                return false;
            }
            for (size_t r = 0U; r < missing.size(); ++r) {
                _prefetch_queue.push_back(PrefetchJob{job.step_id, target_idx, static_cast<uint32_t>(r), missing[r]});
                std::push_heap(_prefetch_queue.begin(), _prefetch_queue.end(), PrefetchMinHeapCompare{});
                ++submitted;
            }
            out_queue_depth_after = _prefetch_queue.size();
        }
        if (submitted > 0U) {
            _stats.prefetch_submitted.fetch_add(submitted, std::memory_order_relaxed);
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->les_prefetch_submitted.fetch_add(submitted, std::memory_order_relaxed);
            }
            _cv.notify_all();
        }
        return true;
    };

    size_t q_depth = 0U;
    if (!run_for_target(*target_1_opt, 1U, q_depth)) {
        return;
    }

    if (_lookahead_depth >= 2U && q_depth == 0U) {
        const auto target_2_opt = find_next_predictable_target(job.src_layer_idx, *target_1_opt + 1U);
        if (target_2_opt.has_value()) {
            size_t unused_depth = 0U;
            run_for_target(*target_2_opt, 2U, unused_depth);
        }
    }
}

void LesCoordinator::execute_prefetch_job(const PrefetchJob& job) {
    if (job.step_id != _current_step_id.load(std::memory_order_acquire) || job.target_layer_idx <= _current_layer_idx.load(std::memory_order_acquire)) {
        _stats.stale_dropped.fetch_add(1U, std::memory_order_relaxed);
        if (auto* perf = moe_otd::get_perf_counters()) {
            perf->les_stale_dropped.fetch_add(1U, std::memory_order_relaxed);
        }
        return;
    }

    auto& layer = _layers[job.target_layer_idx];
    auto& cache = layer.provider->cache();
    auto reserve = cache.try_reserve_for_prefetch(job.expert, job.step_id);
    if (!reserve.reserved) {
        if (!reserve.already_present &&
            (job.step_id != _current_step_id.load(std::memory_order_acquire) || job.target_layer_idx <= _current_layer_idx.load(std::memory_order_acquire))) {
            _stats.stale_dropped.fetch_add(1U, std::memory_order_relaxed);
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->les_stale_dropped.fetch_add(1U, std::memory_order_relaxed);
            }
        }
        return;
    }

    try {
        moe_otd::load_single_expert_weights_async(*_copy_stream,
                                                  _bcs_enqueue_mutex,
                                                  _staging_pool,
                                                  layer.provider->weight_reader(),
                                                  layer.weight_slots,
                                                  layer.weight_slice_bytes,
                                                  layer.provider->weight_bin_offsets(),
                                                  job.expert,
                                                  reserve.slot,
                                                  reserve.evict_fences,
                                                  cache,
                                                  false);
    } catch (...) {
        // load_single_expert_weights_async's AbortGuard already rolled back the slot; keep worker alive.
        GPU_DEBUG_INFO << "MOE LES background prefetch failed for layer " << layer.node_id << ", expert " << job.expert << std::endl;
    }
}

void LesCoordinator::worker_loop() {
    for (;;) {
        std::optional<UrgentJob> urgent;
        std::optional<PredictJob> predict;
        std::optional<PrefetchJob> prefetch;

        {
            LeafUniqueLock lock(_queue_mutex);
            lock.wait(_cv, [this] {
                return _shutdown || !_urgent_queue.empty() || _predict_slot.has_value() || !_prefetch_queue.empty();
            });

            if (_shutdown && _urgent_queue.empty()) {
                return;
            }

            if (!_urgent_queue.empty()) {
                urgent = std::move(_urgent_queue.front());
                _urgent_queue.pop_front();
            } else if (_predict_slot.has_value()) {
                predict = std::move(*_predict_slot);
                _predict_slot.reset();
            } else if (!_prefetch_queue.empty()) {
                std::pop_heap(_prefetch_queue.begin(), _prefetch_queue.end(), PrefetchMinHeapCompare{});
                prefetch = std::move(_prefetch_queue.back());
                _prefetch_queue.pop_back();
            }
        }

        if (urgent.has_value()) {
            execute_urgent_job(*urgent);
        } else if (predict.has_value()) {
            execute_predict_job(*predict);
        } else if (prefetch.has_value()) {
            execute_prefetch_job(*prefetch);
        }
    }
}

}  // namespace ov::intel_gpu::ocl::moe
