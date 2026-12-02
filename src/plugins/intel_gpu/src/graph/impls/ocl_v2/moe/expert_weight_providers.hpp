// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "expert_weight_provider.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "lru_cache.hpp"
#include "moe_otd_runtime.hpp"

namespace ov::intel_gpu::ocl::moe {

// Identity provider: every expert's weights are already resident in device memory
// for the network lifetime. This is the behaviour of the non-offloaded (ratio=0) path.
class ResidentExpertWeightProvider : public IExpertWeightProvider {
public:
    void release() override {}
    size_t resident_capacity() const override {
        return 0;
    }
    bool is_offloaded() const override {
        return false;
    }
    void bind(cldnn::moe_weights& /*resident*/) override {}
    bool is_bound() const override {
        return true;
    }

    std::optional<ExpertSlotLease> try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                            const RoutedWeightViews& inputs,
                                                            const RoutedWeightViews& slots,
                                                            cldnn::stream& stream) override;
    size_t acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) override;
};

// Offload (OTD) provider: expert weights live on disk and are streamed on demand
// into a bounded set of device-resident slots managed by a concurrent LRU cache.
class OffloadExpertWeightProvider : public IExpertWeightProvider {
public:
    OffloadExpertWeightProvider(size_t capacity,
                                const cldnn::MOECompressed::Config& config,
                                std::vector<size_t> weight_bin_offsets,
                                std::filesystem::path weights_path);

    size_t resident_capacity() const override {
        return _capacity;
    }
    bool is_offloaded() const override {
        return true;
    }

    void release() override {}
    void bind(cldnn::moe_weights& resident) override;
    bool is_bound() const override {
        return _bound.load(std::memory_order_acquire);
    }

    void verify_or_bind_network(uint32_t net_id, const cldnn::primitive_id& node_id);

    void update_slot_handles(const RoutedWeightViews& slots);

    void sync_params_for_slot(uint32_t expert,
                              size_t slot,
                              const RoutedWeightViews& inputs,
                              const RoutedWeightViews& slots,
                              cldnn::stream& stream,
                              bool blocking,
                              std::vector<cldnn::event::ptr>* out_events = nullptr);

    void release_decode_lease(const std::vector<size_t>& unique_slots, const cldnn::event::ptr& last_read_ev) {
        _cache->release_pins(unique_slots, last_read_ev);
    }

    std::optional<ExpertSlotLease> try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                            const RoutedWeightViews& inputs,
                                                            const RoutedWeightViews& slot_buffers,
                                                            cldnn::stream& stream) override;
    size_t acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) override;

    LRUCache& cache() {
        return *_cache;
    }

    const std::shared_ptr<LRUCache>& cache_ptr() const noexcept {
        return _cache;
    }

    moe_otd::ParallelWeightReader& weight_reader() {
        return _weight_reader;
    }

    const std::vector<size_t>& weight_bin_offsets() const noexcept {
        return _weight_bin_offsets;
    }

    const cldnn::MOECompressed::Config& config() const noexcept {
        return _config;
    }

    bool supports_les_decode() const noexcept {
        return _supports_les_decode.load(std::memory_order_acquire);
    }

    void set_supports_les_decode(bool supported) noexcept {
        _supports_les_decode.store(supported, std::memory_order_release);
    }

    int32_t les_layer_idx() const noexcept {
        return _les_layer_idx.load(std::memory_order_acquire);
    }

    void set_les_layer_idx(int32_t idx) noexcept {
        _les_layer_idx.store(idx, std::memory_order_release);
    }

    void set_sync_step_hint(uint64_t step_id) noexcept {
        _sync_step_hint.store(step_id, std::memory_order_release);
    }

private:
    void load(uint32_t expert, size_t slot, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream);

    size_t _capacity = 0;
    cldnn::MOECompressed::Config _config{};
    std::vector<size_t> _weight_bin_offsets;
    std::filesystem::path _weights_path;
    const std::shared_ptr<LRUCache> _cache;
    moe_otd::ParallelWeightReader _weight_reader;

    mutable std::mutex _bind_and_handles_mutex;
    std::optional<uint32_t> _bound_net_id;
    std::atomic<bool> _bound{false};
    bool _weight_handles_initialized = false;
    bool _param_handles_initialized = false;
    std::array<const void*, 3> _weight_handles{};
    std::array<const void*, 6> _param_handles{};

    std::atomic<bool> _supports_les_decode{false};
    std::atomic<int32_t> _les_layer_idx{-1};
    std::atomic<uint64_t> _sync_step_hint{0U};
};

}  // namespace ov::intel_gpu::ocl::moe
