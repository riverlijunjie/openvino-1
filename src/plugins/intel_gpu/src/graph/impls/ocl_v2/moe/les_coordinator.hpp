// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "expert_weight_providers.hpp"
#include "intel_gpu/graph/moe_offload_coordinator.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "lru_cache.hpp"
#include "moe_otd_runtime.hpp"

namespace ov::intel_gpu::ocl::moe {

/// Fast CPU FP16 -> FP32 conversion (uses AVX2+F16C when supported at runtime).
void convert_f16_to_f32_cpu(const ov::float16* src, float* dst, size_t count);

/// Pure CPU cross-layer router Top-K predictor with RMSNorm rescaling (|gamma_src| > 1e-3F), NaN/Inf sanitization,
/// and optional normalized score-margin confidence gating against the (decision_top_k + 1)-th score boundary.
std::vector<uint32_t> predict_les_router_topk_cpu(const cldnn::moe_les_router_desc& src_desc,
                                                  const cldnn::moe_les_router_desc& dst_desc,
                                                  const std::vector<float>& dst_gate_weights_f32,
                                                  size_t num_expert,
                                                  size_t hidden_size,
                                                  size_t max_k,
                                                  const std::vector<float>& u_src_f32,
                                                  size_t decision_top_k = 0U,
                                                  float min_norm_margin = 0.0F);

struct DecodeAcquireResult {
    std::vector<size_t> slot_for_each_input;
    std::vector<size_t> unique_slots;
    std::vector<std::pair<uint32_t, size_t>> params_to_sync;
    std::vector<cldnn::event::ptr> wait_write_events;
};

class LesCoordinator final : public cldnn::IMoeOffloadCoordinator {
public:
    explicit LesCoordinator(cldnn::network& net);
    ~LesCoordinator() override;

    LesCoordinator(const LesCoordinator&) = delete;
    LesCoordinator& operator=(const LesCoordinator&) = delete;

    void shutdown() override;

    uint64_t quiesce_for_sync_exec() override;

    const cldnn::LesStats& stats() const noexcept override {
        return _stats;
    }

    size_t num_layers() const noexcept {
        return _layers.size();
    }

    uint64_t begin_decode_layer(uint32_t layer_idx) noexcept;

    bool has_predictable_target_after(uint32_t src_layer_idx) const noexcept;

    void submit_prediction(uint64_t step_id, uint32_t src_layer_idx, std::vector<float>&& u_src_f32);

    std::optional<DecodeAcquireResult> acquire_for_decode_exec(uint32_t layer_idx,
                                                               uint64_t step_id,
                                                               const std::vector<uint32_t>& expert_ids,
                                                               std::optional<std::vector<float>> next_u_src_f32 = std::nullopt);

private:
    struct LayerContext {
        cldnn::primitive_id node_id;
        std::shared_ptr<OffloadExpertWeightProvider> provider;
        std::array<cldnn::memory::ptr, 3> weight_slots{};
        std::array<size_t, 3> weight_slice_bytes{};
        size_t single_expert_weight_bytes = 0U;
        size_t num_expert = 0U;
        size_t top_k = 0U;
        size_t hidden_size = 0U;
        bool shares_weight_buffer = false;
        cldnn::moe_les_router_desc router_desc;
        std::vector<float> gate_weights_f32;

        bool can_be_prefetch_target() const noexcept {
            return provider != nullptr && provider->supports_les_decode() && !shares_weight_buffer && router_desc.is_valid() &&
                   gate_weights_f32.size() == (num_expert * hidden_size);
        }
    };

    struct UrgentBatchState {
        explicit UrgentBatchState(size_t total_count, size_t worker_count) : remaining(worker_count), out_events(total_count, nullptr) {}

        std::atomic<size_t> remaining;
        std::vector<cldnn::event::ptr> out_events;
        std::atomic<bool> has_error{false};
        std::exception_ptr first_error = nullptr;
    };

    struct UrgentJob {
        uint32_t layer_idx = 0U;
        uint32_t expert = 0U;
        size_t slot = 0U;
        size_t task_idx = 0U;
        std::vector<cldnn::event::ptr> evict_fences;
        std::shared_ptr<UrgentBatchState> batch_state;
    };

    struct PredictJob {
        uint64_t step_id = 0U;
        uint32_t src_layer_idx = 0U;
        std::vector<float> u_src_f32;
    };

    struct PrefetchJob {
        uint64_t step_id = 0U;
        uint32_t target_layer_idx = 0U;
        uint32_t rank = 0U;
        uint32_t expert = 0U;
    };

    struct PrefetchMinHeapCompare {
        bool operator()(const PrefetchJob& lhs, const PrefetchJob& rhs) const noexcept {
            if (lhs.target_layer_idx != rhs.target_layer_idx) {
                return lhs.target_layer_idx > rhs.target_layer_idx;
            }
            return lhs.rank > rhs.rank;
        }
    };

    void worker_loop();
    void execute_urgent_job(const UrgentJob& job);
    void execute_predict_job(const PredictJob& job);
    void execute_prefetch_job(const PrefetchJob& job);
    std::optional<uint32_t> find_next_predictable_target(uint32_t src_layer_idx, uint32_t start_from_layer_idx) const noexcept;

    size_t _num_workers = 0U;
    size_t _lookahead_depth = 2U;
    size_t _max_prefetch_cfg = 0U;

    std::vector<LayerContext> _layers;
    cldnn::stream::ptr _copy_stream = nullptr;
    std::mutex _bcs_enqueue_mutex;
    moe_otd::UsmHostStagingPool _staging_pool;

    std::mutex _queue_mutex;
    std::condition_variable _cv;
    std::condition_variable _urgent_done_cv;
    std::deque<UrgentJob> _urgent_queue;
    std::optional<PredictJob> _predict_slot;
    std::vector<PrefetchJob> _prefetch_queue;
    bool _shutdown = false;

    std::atomic<uint64_t> _current_step_id{0U};
    std::atomic<uint32_t> _current_layer_idx{UINT32_MAX};
    uint32_t _last_decode_layer_idx = UINT32_MAX;

    std::vector<std::thread> _workers;
    cldnn::LesStats _stats;
};

}  // namespace ov::intel_gpu::ocl::moe
