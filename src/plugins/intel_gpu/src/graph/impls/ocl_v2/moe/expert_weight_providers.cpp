// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expert_weight_providers.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "moe_otd_runtime.hpp"

#if defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)
#    include "ocl/ocl_stream.hpp"
#endif

namespace ov::intel_gpu::ocl::moe {

bool is_per_expert(const cldnn::layout& layout, size_t num_expert) {
    return layout.is_static() && layout.count() > 1 && !layout.get_shape().empty() && layout.get_shape()[0] == num_expert;
}

bool has_contiguous_expert_slices(const cldnn::layout& layout, size_t num_expert) {
    return cldnn::format::is_simple_data_format(layout.format) && layout.format.order().front() == 'b' && layout.bytes_count() % num_expert == 0;
}

cldnn::layout get_slot_layout(const cldnn::layout& input, size_t capacity, size_t num_expert) {
    OPENVINO_ASSERT(has_contiguous_expert_slices(input, num_expert), "OTD: expert slices of ", input.to_short_string(), " are not contiguous");
    auto slots_shape = input.get_shape();
    slots_shape[0] = capacity;
    return cldnn::layout(slots_shape, input.data_type, input.format);
}

std::optional<ExpertSlotLease> ResidentExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                      const RoutedWeightViews& /*inputs*/,
                                                                                      const RoutedWeightViews& /*slots*/,
                                                                                      cldnn::stream& /*stream*/) {
    return std::vector<size_t>(experts.begin(), experts.end());
}

size_t ResidentExpertWeightProvider::acquire_one(uint32_t expert,
                                                 const RoutedWeightViews& /*inputs*/,
                                                 const RoutedWeightViews& /*slots*/,
                                                 cldnn::stream& /*stream*/) {
    return expert;
}

OffloadExpertWeightProvider::OffloadExpertWeightProvider(size_t capacity,
                                                         const cldnn::MOECompressed::Config& config,
                                                         std::vector<size_t> weight_bin_offsets,
                                                         std::filesystem::path weights_path)
    : _capacity(capacity),
      _config(config),
      _weight_bin_offsets(std::move(weight_bin_offsets)),
      _weights_path(std::move(weights_path)),
      _cache(std::make_shared<LRUCache>(capacity)),
      _weight_reader(_weights_path) {}

void OffloadExpertWeightProvider::bind(cldnn::moe_weights& /*resident*/) {
    _cache->set_initialized();
    _bound.store(true, std::memory_order_release);
    GPU_DEBUG_TRACE << "MOE OTD bind: resident_slots=" << _capacity << " total_experts=" << _config.num_expert
                    << " shared_expert=" << (_config.num_shared_expert > 0 ? 1 : 0) << std::endl;
}

void OffloadExpertWeightProvider::verify_or_bind_network(uint32_t net_id, const cldnn::primitive_id& node_id) {
    bool newly_bound = false;
    {
        LeafLockGuard lock(_bind_and_handles_mutex);
        if (!_bound_net_id.has_value()) {
            _bound_net_id = net_id;
            _bound.store(true, std::memory_order_release);
            newly_bound = true;
        } else if (*_bound_net_id != net_id) {
            OPENVINO_THROW("MoE offload (OFFLOAD_RATIO) supports a single stream only: the expert slots of ", node_id, " are bound to another network");
        }
    }
    if (newly_bound) {
        _cache->set_initialized();
    }
}

void OffloadExpertWeightProvider::update_slot_handles(const RoutedWeightViews& slots) {
    std::array<const void*, 3> cur_weights{};
    std::array<const void*, 6> cur_params{};
    bool any_weight = false;
    bool any_param = false;
    for (size_t i = 0U; i < 3U; ++i) {
        if (slots.weight[i]) {
            cur_weights[i] = slots.weight[i]->get_internal_params().mem;
            any_weight = true;
        }
        if (slots.scale[i]) {
            cur_params[i] = slots.scale[i]->get_internal_params().mem;
            any_param = true;
        }
        if (slots.zp[i]) {
            cur_params[3U + i] = slots.zp[i]->get_internal_params().mem;
            any_param = true;
        }
    }

    bool need_reset = false;
    bool need_invalidate_params = false;
    {
        LeafLockGuard lock(_bind_and_handles_mutex);
        if (any_weight) {
            if (!_weight_handles_initialized) {
                _weight_handles = cur_weights;
                _weight_handles_initialized = true;
            } else if (_weight_handles != cur_weights) {
                _weight_handles = cur_weights;
                need_reset = true;
            }
        }
        if (any_param) {
            if (!_param_handles_initialized) {
                _param_handles = cur_params;
                _param_handles_initialized = true;
            } else if (_param_handles != cur_params) {
                _param_handles = cur_params;
                need_invalidate_params = true;
            }
        }
    }

    // Release _bind_and_handles_mutex before touching _cache to uphold the 5-leaf-lock zero-nesting invariant.
    if (need_reset) {
        _cache->reset();
        _cache->set_initialized();
    } else if (need_invalidate_params) {
        _cache->invalidate_params_synced();
    }
}

void OffloadExpertWeightProvider::sync_params_for_slot(uint32_t expert,
                                                       size_t slot,
                                                       const RoutedWeightViews& inputs,
                                                       const RoutedWeightViews& slots,
                                                       cldnn::stream& stream,
                                                       bool blocking,
                                                       std::vector<cldnn::event::ptr>* out_events) {
    const size_t num_expert = _config.num_expert;
    if (num_expert > 0U) {
#if defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)
        auto* ocl_strm = (!blocking && out_events == nullptr) ? dynamic_cast<cldnn::ocl::ocl_stream*>(&stream) : nullptr;
#endif
        for (size_t i = 0U; i < 3U; ++i) {
            for (const auto& [slot_mem, source] : {std::pair{slots.scale[i], inputs.scale[i]}, std::pair{slots.zp[i], inputs.zp[i]}}) {
                if (slot_mem && source) {
                    const size_t slice_bytes = source->get_layout().bytes_count() / num_expert;
#if defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)
                    if (ocl_strm != nullptr && cldnn::memory_capabilities::is_usm_type(slot_mem->get_allocation_type()) &&
                        cldnn::memory_capabilities::is_usm_type(source->get_allocation_type())) {
                        const auto* src_ptr = static_cast<const uint8_t*>(source->buffer_ptr()) + (static_cast<size_t>(expert) * slice_bytes);
                        auto* dst_ptr = static_cast<uint8_t*>(slot_mem->buffer_ptr()) + (slot * slice_bytes);
                        ocl_strm->get_usm_helper().enqueue_memcpy(ocl_strm->get_cl_queue(), dst_ptr, src_ptr, slice_bytes, false, nullptr, nullptr);
                        continue;
                    }
#endif
                    auto ev = slot_mem->copy_from(stream, *source, expert * slice_bytes, slot * slice_bytes, slice_bytes, blocking);
                    if (out_events != nullptr && ev != nullptr) {
                        out_events->push_back(std::move(ev));
                    }
                }
            }
        }
    }
    _cache->mark_params_synced(slot);
}

void OffloadExpertWeightProvider::load(uint32_t expert, size_t slot, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    OPENVINO_ASSERT(_weight_bin_offsets.size() == cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count, "Unexpected number of MOE weight offsets");
    const size_t num_expert = _config.num_expert;
    // The weights are streamed as stored in the weights file, the scales and zero points are copied as converted by the pipeline
    std::vector<moe_otd::SlicedTensor> tensors;
    for (size_t i = 0U; i < 3U; ++i) {
        if (slots.weight[i]) {
            tensors.push_back({slots.weight[i], slots.weight[i]->get_layout().bytes_count() / num_expert, nullptr, _weight_bin_offsets[i]});
        }
        for (const auto& [slot_mem, source] : {std::pair{slots.scale[i], inputs.scale[i]}, std::pair{slots.zp[i], inputs.zp[i]}}) {
            if (slot_mem && source) {
                tensors.push_back({slot_mem, source->get_layout().bytes_count() / num_expert, source});
            }
        }
    }
    moe_otd::fill_weights_memory(stream, _weight_reader, tensors, expert, slot);
}

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                     const RoutedWeightViews& inputs,
                                                                                     const RoutedWeightViews& slot_buffers,
                                                                                     cldnn::stream& stream) {
    update_slot_handles(slot_buffers);

    // Pre-validate unique expert count against capacity before mutating cache state.
    std::vector<uint32_t> unique_experts;
    unique_experts.reserve(experts.size());
    for (const uint32_t e : experts) {
        if (std::find(unique_experts.begin(), unique_experts.end(), e) == unique_experts.end()) {
            unique_experts.push_back(e);
        }
    }
    if (unique_experts.size() > _capacity) {
        return std::nullopt;
    }

    struct SyncPinGuard {
        LRUCache* cache = nullptr;
        std::vector<size_t> pinned_slots;
        ~SyncPinGuard() {
            if (cache != nullptr && !pinned_slots.empty()) {
                cache->release_pins(pinned_slots, nullptr);
            }
        }
    } pin_guard{_cache.get(), {}};
    pin_guard.pinned_slots.reserve(unique_experts.size());

    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(unique_experts.size());
    auto* perf = moe_otd::get_perf_counters();
    const uint64_t sync_step = _sync_step_hint.load(std::memory_order_acquire);
    const bool blocking_param_copy = (stream.get_queue_type() != cldnn::QueueTypes::in_order);

    for (const uint32_t expert : unique_experts) {
        const auto res = _cache->acquire_for_sync_exec(expert, sync_step, true);
        pin_guard.pinned_slots.push_back(res.slot);

        // Prevent cross-queue RAW (on hit) and WAW (on miss evicting an unconsumed bcs prefetch slot).
        if (!res.wait_events.empty()) {
            stream.enqueue_barrier(res.wait_events);
        }

        if (res.is_hit) {
            if (perf != nullptr) {
                perf->gpu_hits.fetch_add(1U, std::memory_order_relaxed);
            }
            _cache->clear_write_ready_event(res.slot);
            if (res.need_params_sync) {
                sync_params_for_slot(expert, res.slot, inputs, slot_buffers, stream, blocking_param_copy);
            }
        } else {
            if (perf != nullptr) {
                perf->gpu_misses.fetch_add(1U, std::memory_order_relaxed);
            }
            struct AbortGuard {
                LRUCache* cache = nullptr;
                size_t slot = 0U;
                ~AbortGuard() {
                    if (cache != nullptr) {
                        cache->abort_loading(slot);
                    }
                }
            } abort_guard{_cache.get(), res.slot};

            load(expert, res.slot, inputs, slot_buffers, stream);
            _cache->complete_loading(res.slot, nullptr, true);
            abort_guard.cache = nullptr;
        }
        expert_to_slot.emplace(expert, res.slot);
    }

    std::vector<size_t> slots(experts.size());
    for (size_t i = 0U; i < experts.size(); ++i) {
        slots[i] = expert_to_slot.at(experts[i]);
    }
    return slots;
}

size_t OffloadExpertWeightProvider::acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    update_slot_handles(slots);
    auto* perf = moe_otd::get_perf_counters();
    const uint64_t sync_step = _sync_step_hint.load(std::memory_order_acquire);
    const bool blocking_param_copy = (stream.get_queue_type() != cldnn::QueueTypes::in_order);

    struct SyncPinGuard {
        LRUCache* cache = nullptr;
        size_t slot = 0U;
        bool active = false;
        ~SyncPinGuard() {
            if (active && cache != nullptr) {
                cache->release_pins({slot}, nullptr);
            }
        }
    } pin_guard{_cache.get(), 0U, false};

    const auto res = _cache->acquire_for_sync_exec(expert, sync_step, true);
    pin_guard.slot = res.slot;
    pin_guard.active = true;

    if (!res.wait_events.empty()) {
        stream.enqueue_barrier(res.wait_events);
    }

    if (res.is_hit) {
        if (perf != nullptr) {
            perf->gpu_hits.fetch_add(1U, std::memory_order_relaxed);
        }
        _cache->clear_write_ready_event(res.slot);
        if (res.need_params_sync) {
            sync_params_for_slot(expert, res.slot, inputs, slots, stream, blocking_param_copy);
        }
    } else {
        if (perf != nullptr) {
            perf->gpu_misses.fetch_add(1U, std::memory_order_relaxed);
        }
        struct AbortGuard {
            LRUCache* cache = nullptr;
            size_t slot = 0U;
            ~AbortGuard() {
                if (cache != nullptr) {
                    cache->abort_loading(slot);
                }
            }
        } abort_guard{_cache.get(), res.slot};

        load(expert, res.slot, inputs, slots, stream);
        _cache->complete_loading(res.slot, nullptr, true);
        abort_guard.cache = nullptr;
    }

    return res.slot;
}

}  // namespace ov::intel_gpu::ocl::moe
