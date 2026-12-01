// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <thread>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"

#if defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)
#    include "ocl/ocl_engine.hpp"
#    include "ocl/ocl_event.hpp"
#    include "ocl/ocl_stream.hpp"
#    ifndef CL_QUEUE_CAPABILITY_TRANSFER_BUFFER_INTEL
#        define CL_QUEUE_CAPABILITY_TRANSFER_BUFFER_INTEL (1U << 8U)
#    endif
#endif

namespace ov::intel_gpu::ocl::moe_otd {

void OtdPerfCounters::dump() const {
    const auto hits = gpu_hits.load(std::memory_order_relaxed);
    const auto misses = gpu_misses.load(std::memory_order_relaxed);
    const auto total = hits + misses;
    const auto loads = tensor_load_count.load(std::memory_order_relaxed);
    const double hit_rate = total > 0U ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
    const uint64_t avg_io_us = loads > 0U ? (disk_io_ns.load(std::memory_order_relaxed) / 1000U / loads) : 0U;
    const uint64_t avg_copy_us = loads > 0U ? (gpu_copy_ns.load(std::memory_order_relaxed) / 1000U / loads) : 0U;

    std::ostringstream oss;
    oss << "[OTD_PERF] gpu_hits=" << hits << ", gpu_misses=" << misses << ", gpu_hit_rate=" << hit_rate << "%"
        << ", tensor_loads=" << loads << ", avg_disk_io_us=" << avg_io_us << ", avg_gpu_copy_us=" << avg_copy_us
        << ", total_disk_io_ms=" << (disk_io_ns.load(std::memory_order_relaxed) / 1000000U)
        << ", total_gpu_copy_ms=" << (gpu_copy_ns.load(std::memory_order_relaxed) / 1000000U)
        << ", batched_fallbacks=" << batched_fallbacks.load(std::memory_order_relaxed)
        << ", grouped_fallbacks=" << grouped_fallbacks.load(std::memory_order_relaxed)
        << ", created_onednn_kernels=" << created_onednn_kernels.load(std::memory_order_relaxed)
        << ", les_predictions=" << les_predictions.load(std::memory_order_relaxed)
        << ", les_prefetch_submitted=" << les_prefetch_submitted.load(std::memory_order_relaxed)
        << ", les_prefetch_hits=" << les_prefetch_hits.load(std::memory_order_relaxed)
        << ", les_inflight_hits=" << les_inflight_hits.load(std::memory_order_relaxed)
        << ", les_urgent_loads=" << les_urgent_loads.load(std::memory_order_relaxed)
        << ", les_stale_dropped=" << les_stale_dropped.load(std::memory_order_relaxed)
        << ", main_thread_wait_ms=" << (main_thread_wait_ns.load(std::memory_order_relaxed) / 1000000U)
        << ", worker_pread_ms=" << (worker_pread_ns.load(std::memory_order_relaxed) / 1000000U)
        << ", worker_dma_submit_ms=" << (worker_dma_submit_ns.load(std::memory_order_relaxed) / 1000000U);
    std::cerr << oss.str() << std::endl;
    GPU_DEBUG_INFO << oss.str() << std::endl;
}

OtdPerfCounters* get_perf_counters() {
    static bool enabled = std::getenv("MOE_OTD_PERF_LOG") != nullptr;
    if (!enabled) {
        return nullptr;
    }

    static OtdPerfCounters counters;
    static bool registered = [] {
        std::atexit([] {
            counters.dump();
        });
        return true;
    }();
    (void)registered;
    return &counters;
}

size_t UsmHostStagingPool::compute_pool_count(size_t num_workers, size_t max_expert_weight_bytes) noexcept {
    // Reserve 2 dedicated urgent staging slots while bounding background in-flight bcs DMA backlog to prevent
    // Head-of-Line blocking on the single in-order bcs copy engine.
    const size_t desired = std::clamp<size_t>(num_workers + 4U, 8U, 12U);
    const size_t safe_bytes = std::max<size_t>(1U, max_expert_weight_bytes);
    const size_t budget_cap = static_cast<size_t>((64ULL * 1024ULL * 1024ULL) / safe_bytes);
    return std::max<size_t>(num_workers + 4U, std::min<size_t>(desired, budget_cap));
}

void UsmHostStagingPool::init(cldnn::engine& engine, size_t buffer_bytes, size_t pool_count) {
    OPENVINO_ASSERT(pool_count > 0U, "UsmHostStagingPool requires pool_count > 0");
    clear();

    const size_t alloc_bytes = std::max<size_t>(buffer_bytes, 64U);
    const auto alloc_type = engine.supports_allocation(cldnn::allocation_type::usm_host) ? cldnn::allocation_type::usm_host
                                                                                         : engine.get_lockable_preferred_memory_allocation_type(false);
    const cldnn::layout staging_layout(ov::PartialShape{static_cast<int64_t>(alloc_bytes)}, cldnn::data_types::u8, cldnn::format::bfyx);

    std::deque<Slot> allocated;
    for (size_t i = 0U; i < pool_count; ++i) {
        allocated.push_back(Slot{engine.allocate_memory(staging_layout, alloc_type, false), nullptr});
    }

    {
        moe::LeafLockGuard lock(_mutex);
        _shutdown = false;
        _total_capacity = pool_count;
        _reserved_urgent_slots = (pool_count > 6U) ? 2U : 0U;
        _slots = std::move(allocated);
    }
}

UsmHostStagingPool::StagingLease UsmHostStagingPool::acquire(bool is_urgent) {
    Slot s;
    {
        moe::LeafUniqueLock lock(_mutex);
        const size_t min_keep = is_urgent ? 0U : _reserved_urgent_slots;
        lock.wait(_cv, [this, min_keep] {
            return _shutdown || (_slots.size() > min_keep);
        });
        if (_shutdown) {
            return StagingLease{};
        }
        s = std::move(_slots.front());
        _slots.pop_front();
    }
    if (s.dma_read_done_ev != nullptr) {
        s.dma_read_done_ev->wait();
        s.dma_read_done_ev = nullptr;
    }
    return StagingLease(this, std::move(s));
}

void UsmHostStagingPool::return_slot(Slot s) noexcept {
    bool wake_all = false;
    {
        moe::LeafLockGuard lock(_mutex);
        if (!_shutdown) {
            _slots.push_back(std::move(s));
            wake_all = (_reserved_urgent_slots > 0U);
        }
    }
    if (wake_all) {
        _cv.notify_all();
    } else {
        _cv.notify_one();
    }
}

void UsmHostStagingPool::notify_shutdown() noexcept {
    {
        moe::LeafLockGuard lock(_mutex);
        _shutdown = true;
    }
    _cv.notify_all();
}

void UsmHostStagingPool::clear() {
    std::deque<Slot> to_free;
    {
        moe::LeafLockGuard lock(_mutex);
        _shutdown = true;
        _total_capacity = 0U;
        _reserved_urgent_slots = 0U;
        to_free.swap(_slots);
    }
    _cv.notify_all();
    to_free.clear();
}

AsyncCopyStream create_async_copy_stream(cldnn::engine& engine, const ExecutionConfig& config) {
    ExecutionConfig copy_cfg = config.clone();
    copy_cfg.set_property(ov::intel_gpu::queue_type(cldnn::QueueTypes::in_order));
    copy_cfg.finalize(engine);

#if (defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)) && CL_TARGET_OPENCL_VERSION >= 200
    if (engine.runtime_type() == cldnn::runtime_types::ocl) {
        const auto* ocl_eng = dynamic_cast<const cldnn::ocl::ocl_engine*>(&engine);
        if (ocl_eng != nullptr && ocl_eng->get_device_info().supports_queue_families) {
            try {
                const auto& device = ocl_eng->get_cl_device();
                const auto& context = ocl_eng->get_cl_context();
                std::vector<cl_queue_family_properties_intel> qfprops = device.getInfo<CL_DEVICE_QUEUE_FAMILY_PROPERTIES_INTEL>();
                std::optional<cl_uint> bcs_family;
                for (cl_uint q = 0U; q < static_cast<cl_uint>(qfprops.size()); ++q) {
                    const auto& qf = qfprops[q];
                    if (qf.count == 0U) {
                        continue;
                    }
                    const bool is_bcs_name = (std::strncmp(qf.name, "bcs", 3U) == 0);
                    const bool is_transfer_only =
                        ((qf.capabilities & CL_QUEUE_CAPABILITY_TRANSFER_BUFFER_INTEL) != 0U) && (qf.capabilities != CL_QUEUE_DEFAULT_CAPABILITIES_INTEL);
                    if (is_bcs_name || is_transfer_only) {
                        bcs_family = q;
                        break;
                    }
                }
                if (bcs_family.has_value()) {
                    const cl_command_queue_properties q_props = copy_cfg.get_enable_profiling() ? CL_QUEUE_PROFILING_ENABLE : 0U;
                    const cl_queue_properties props[] = {CL_QUEUE_FAMILY_INTEL, *bcs_family, CL_QUEUE_INDEX_INTEL, 0U, CL_QUEUE_PROPERTIES, q_props, 0U};
                    cl_int err = CL_SUCCESS;
                    cl_command_queue raw_q = clCreateCommandQueueWithProperties(context.get(), device.get(), props, &err);
                    if (err == CL_SUCCESS && raw_q != nullptr) {
                        auto strm = ocl_eng->create_stream(copy_cfg, raw_q);
                        clReleaseCommandQueue(raw_q);
                        return AsyncCopyStream{std::move(strm), true};
                    }
                    if (raw_q != nullptr) {
                        clReleaseCommandQueue(raw_q);
                    }
                }
            } catch (...) {
                // Fall back to default in-order stream below
            }
        }
    }
#endif
    return AsyncCopyStream{engine.create_stream(copy_cfg), false};
}

cldnn::event::ptr load_single_expert_weights_async(cldnn::stream& copy_stream,
                                                   std::mutex& copy_enqueue_mutex,
                                                   UsmHostStagingPool& staging_pool,
                                                   ParallelWeightReader& weight_reader,
                                                   const std::array<cldnn::memory::ptr, 3>& weight_slots,
                                                   const std::array<size_t, 3>& weight_slice_bytes,
                                                   const std::vector<size_t>& weight_bin_offsets,
                                                   size_t expert,
                                                   size_t slot,
                                                   const std::vector<cldnn::event::ptr>& evict_fences,
                                                   moe::LRUCache& cache,
                                                   bool is_urgent) {
    struct AbortGuard {
        moe::LRUCache* cache_ptr = nullptr;
        size_t slot_idx = 0U;
        ~AbortGuard() {
            if (cache_ptr != nullptr) {
                cache_ptr->abort_loading(slot_idx);
            }
        }
        void dismiss() noexcept {
            cache_ptr = nullptr;
        }
    } abort_guard{&cache, slot};

    OPENVINO_ASSERT(weight_bin_offsets.size() == cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count, "Unexpected number of MOE weight offsets");

    auto lease = staging_pool.acquire(is_urgent);
    if (!lease.mem()) {
        return nullptr;
    }

    struct ActiveSlice {
        cldnn::memory::ptr dst = nullptr;
        size_t bytes = 0U;
        size_t staging_offset = 0U;
        size_t file_offset = 0U;
    };
    std::array<ActiveSlice, 3> active_slices{};
    size_t active_count = 0U;
    size_t total_bytes = 0U;
    const size_t weight_file_size = weight_reader.file_size();

    for (size_t i = 0U; i < 3U; ++i) {
        if (!weight_slots[i] || weight_slice_bytes[i] == 0U) {
            continue;
        }
        const size_t slice_bytes = weight_slice_bytes[i];
        const size_t src_file_offset = weight_bin_offsets[i] + (expert * slice_bytes);
        OPENVINO_ASSERT(src_file_offset <= weight_file_size && slice_bytes <= weight_file_size - src_file_offset,
                        "Read range out of file: src_offset=",
                        src_file_offset,
                        ", slice_size=",
                        slice_bytes,
                        ", file_size=",
                        weight_file_size,
                        ", expert=",
                        expert);
        active_slices[active_count] = ActiveSlice{weight_slots[i], slice_bytes, total_bytes, src_file_offset};
        ++active_count;
        total_bytes += slice_bytes;
    }

    if (active_count == 0U) {
        lease.commit(nullptr);
        cache.complete_loading(slot, nullptr, false);
        abort_guard.dismiss();
        return nullptr;
    }

    OPENVINO_ASSERT(total_bytes <= lease.mem()->size(),
                    "Expert weight payload (",
                    total_bytes,
                    " bytes) exceeds staging slot size (",
                    lease.mem()->size(),
                    " bytes)");

    auto* perf = get_perf_counters();
    const bool host_is_usm = cldnn::memory_capabilities::is_usm_type(lease.mem()->get_allocation_type());
    std::vector<uint8_t> fallback_host_buf;

    const auto t0 = std::chrono::steady_clock::now();
    if (host_is_usm) {
        auto* base_ptr = static_cast<char*>(lease.mem()->buffer_ptr());
        OPENVINO_ASSERT(base_ptr != nullptr, "USM host staging buffer_ptr is null");
        for (size_t s = 0U; s < active_count; ++s) {
            weight_reader.read(base_ptr + active_slices[s].staging_offset, active_slices[s].bytes, active_slices[s].file_offset);
        }
    } else {
        fallback_host_buf.resize(total_bytes);
        for (size_t s = 0U; s < active_count; ++s) {
            weight_reader.read(reinterpret_cast<char*>(fallback_host_buf.data() + active_slices[s].staging_offset),
                               active_slices[s].bytes,
                               active_slices[s].file_offset);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    bool all_usm = host_is_usm;
    for (size_t s = 0U; s < active_count; ++s) {
        if (!cldnn::memory_capabilities::is_usm_type(active_slices[s].dst->get_allocation_type())) {
            all_usm = false;
            break;
        }
    }

    cldnn::event::ptr write_ev = nullptr;
    bool used_host_staging_dma = false;
    {
        moe::LeafLockGuard enqueue_lock(copy_enqueue_mutex);
#if defined(OV_GPU_WITH_OCL_RT) || defined(OV_GPU_WITH_ZE_RT)
        auto* ocl_strm = dynamic_cast<cldnn::ocl::ocl_stream*>(&copy_stream);
        if (ocl_strm != nullptr && all_usm) {
            std::vector<cl::Event> wait_list = cldnn::ocl::utils::get_cl_events(evict_fences);
            const std::vector<cl::Event>* wait_ptr = wait_list.empty() ? nullptr : &wait_list;
            const auto& bcs_q = ocl_strm->get_cl_queue();
            const auto& usm_helper = ocl_strm->get_usm_helper();
            const auto* src_base = static_cast<const uint8_t*>(lease.mem()->buffer_ptr());
            cl::Event ret_cl_ev;
            for (size_t s = 0U; s < active_count; ++s) {
                const bool is_first = (s == 0U);
                const bool is_last = ((s + 1U) == active_count);
                auto* dst_base = static_cast<uint8_t*>(active_slices[s].dst->buffer_ptr());
                OPENVINO_ASSERT(dst_base != nullptr, "USM device slot buffer_ptr is null");
                usm_helper.enqueue_memcpy(bcs_q,
                                          dst_base + (slot * active_slices[s].bytes),
                                          src_base + active_slices[s].staging_offset,
                                          active_slices[s].bytes,
                                          false,
                                          is_first ? wait_ptr : nullptr,
                                          is_last ? &ret_cl_ev : nullptr);
            }
            ocl_strm->flush();
            write_ev = std::make_shared<cldnn::ocl::ocl_event>(ret_cl_ev);
            used_host_staging_dma = true;
        } else
#endif
        {
            if (!evict_fences.empty()) {
                copy_stream.enqueue_barrier(evict_fences);
            }
            if (host_is_usm) {
                for (size_t s = 0U; s < active_count; ++s) {
                    write_ev = active_slices[s].dst->copy_from(copy_stream,
                                                               *lease.mem(),
                                                               active_slices[s].staging_offset,
                                                               slot * active_slices[s].bytes,
                                                               active_slices[s].bytes,
                                                               false);
                }
                copy_stream.flush();
                used_host_staging_dma = true;
            } else {
                for (size_t s = 0U; s < active_count; ++s) {
                    write_ev = active_slices[s].dst->copy_from(copy_stream,
                                                               fallback_host_buf.data(),
                                                               active_slices[s].staging_offset,
                                                               slot * active_slices[s].bytes,
                                                               active_slices[s].bytes,
                                                               true);
                }
                copy_stream.flush();
            }
        }
    }

    if (perf != nullptr) {
        const auto t2 = std::chrono::steady_clock::now();
        const auto io_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        const auto submit_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
        perf->worker_pread_ns.fetch_add(io_ns, std::memory_order_relaxed);
        perf->worker_dma_submit_ns.fetch_add(submit_ns, std::memory_order_relaxed);
        perf->disk_io_ns.fetch_add(io_ns, std::memory_order_relaxed);
        perf->gpu_copy_ns.fetch_add(submit_ns, std::memory_order_relaxed);
        perf->tensor_load_count.fetch_add(active_count, std::memory_order_relaxed);
    }

    lease.commit(used_host_staging_dma ? write_ev : nullptr);
    cache.complete_loading(slot, write_ev, false);
    abort_guard.dismiss();
    return write_ev;
}

void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot) {
    auto* perf = get_perf_counters();
    // Sources and slots outlive the device copies
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    std::vector<uint8_t> payload;

    for (const auto& tensor : tensors) {
        if (tensor.source) {
            tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
            continue;
        }
        const size_t weight_file_size = weight_reader.file_size();
        const size_t src_offset = tensor.file_offset + (index * tensor.slice_size);
        OPENVINO_ASSERT(src_offset <= weight_file_size && tensor.slice_size <= weight_file_size - src_offset,
                        "Read range out of file: src_offset=",
                        src_offset,
                        ", slice_size=",
                        tensor.slice_size,
                        ", file_size=",
                        weight_file_size,
                        ", index=",
                        index);
        payload.resize(tensor.slice_size);
        const auto t0 = std::chrono::steady_clock::now();
        weight_reader.read(reinterpret_cast<char*>(payload.data()), tensor.slice_size, src_offset);
        const auto t1 = std::chrono::steady_clock::now();
        tensor.slots->copy_from(exec_stream, payload.data(), 0, slot * tensor.slice_size, tensor.slice_size, true);
        if (perf != nullptr) {
            const auto t2 = std::chrono::steady_clock::now();
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                        std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

}  // namespace ov::intel_gpu::ocl::moe_otd
