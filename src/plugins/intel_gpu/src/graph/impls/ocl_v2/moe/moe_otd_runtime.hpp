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
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "lru_cache.hpp"
#include "openvino/util/parallel_io.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

// Lightweight perf counters for OTD profiling.
// Enabled by setting MOE_OTD_PERF_LOG=1 environment variable.
// Counters are printed to stderr on process exit.
struct OtdPerfCounters {
    std::atomic<uint64_t> gpu_hits{0};
    std::atomic<uint64_t> gpu_misses{0};
    std::atomic<uint64_t> disk_io_ns{0};
    std::atomic<uint64_t> gpu_copy_ns{0};
    std::atomic<uint64_t> tensor_load_count{0};
    std::atomic<uint64_t> batched_fallbacks{0};
    std::atomic<uint64_t> grouped_fallbacks{0};
    std::atomic<uint64_t> created_onednn_kernels{0};

    // LES pipeline telemetry
    std::atomic<uint64_t> les_predictions{0};
    std::atomic<uint64_t> les_prefetch_submitted{0};
    std::atomic<uint64_t> les_prefetch_hits{0};
    std::atomic<uint64_t> les_inflight_hits{0};
    std::atomic<uint64_t> les_urgent_loads{0};
    std::atomic<uint64_t> les_stale_dropped{0};
    std::atomic<uint64_t> main_thread_wait_ns{0};
    std::atomic<uint64_t> worker_pread_ns{0};
    std::atomic<uint64_t> worker_dma_submit_ns{0};

    void dump() const;
};

OtdPerfCounters* get_perf_counters();

class ParallelWeightReader {
public:
    explicit ParallelWeightReader(const std::filesystem::path& weights_path) : _weights_path(weights_path), _open_once(std::make_unique<std::once_flag>()) {}

    ~ParallelWeightReader() {
        if (_opened.load(std::memory_order_acquire)) {
            ov::util::close_file_handle(_shared_handle);
        }
    }

    ParallelWeightReader(const ParallelWeightReader&) = delete;
    ParallelWeightReader& operator=(const ParallelWeightReader&) = delete;

    const std::filesystem::path& path() const {
        return _weights_path;
    }

    size_t file_size() {
        ensure_open();
        return _file_size;
    }

    void read(char* dst, size_t size, size_t file_offset) {
        ensure_open();
        if (!ov::util::positional_read(_shared_handle, dst, size, file_offset)) {
            OPENVINO_THROW("Failed to read enough bytes from OTD weight file");
        }
    }

private:
    void ensure_open() {
        if (!_opened.load(std::memory_order_acquire)) {
            std::call_once(*_open_once, [this]() {
                std::streamoff sz = 0;
                ov::util::get_file_handle_and_size(_weights_path, 0, _shared_handle, sz);
                _file_size = static_cast<size_t>(sz);
                _opened.store(true, std::memory_order_release);
            });
        }
    }

    std::filesystem::path _weights_path;
    ov::FileHandle _shared_handle{};
    size_t _file_size = 0;
    std::unique_ptr<std::once_flag> _open_once;
    std::atomic<bool> _opened{false};
};

class UsmHostStagingPool {
public:
    struct Slot {
        cldnn::memory::ptr host_mem = nullptr;
        cldnn::event::ptr dma_read_done_ev = nullptr;
    };

    class StagingLease {
    public:
        StagingLease() = default;
        StagingLease(UsmHostStagingPool* pool, Slot slot) noexcept : _pool(pool), _slot(std::move(slot)) {}
        StagingLease(StagingLease&& other) noexcept : _pool(std::exchange(other._pool, nullptr)), _slot(std::move(other._slot)) {}

        StagingLease& operator=(StagingLease&& other) noexcept {
            if (this != &other) {
                release_uncommitted();
                _pool = std::exchange(other._pool, nullptr);
                _slot = std::move(other._slot);
            }
            return *this;
        }

        StagingLease(const StagingLease&) = delete;
        StagingLease& operator=(const StagingLease&) = delete;

        ~StagingLease() {
            release_uncommitted();
        }

        const cldnn::memory::ptr& mem() const noexcept {
            return _slot.host_mem;
        }

        void commit(cldnn::event::ptr dma_done_ev) noexcept {
            if (_pool != nullptr) {
                _slot.dma_read_done_ev = std::move(dma_done_ev);
                _pool->return_slot(std::move(_slot));
                _pool = nullptr;
            }
        }

    private:
        void release_uncommitted() noexcept {
            if (_pool != nullptr) {
                _slot.dma_read_done_ev = nullptr;
                _pool->return_slot(std::move(_slot));
                _pool = nullptr;
            }
        }

        UsmHostStagingPool* _pool = nullptr;
        Slot _slot{};
    };

    UsmHostStagingPool() = default;
    ~UsmHostStagingPool() {
        clear();
    }

    UsmHostStagingPool(const UsmHostStagingPool&) = delete;
    UsmHostStagingPool& operator=(const UsmHostStagingPool&) = delete;

    static size_t compute_pool_count(size_t num_workers, size_t max_expert_weight_bytes) noexcept;

    void init(cldnn::engine& engine, size_t buffer_bytes, size_t pool_count);

    StagingLease acquire(bool is_urgent = true);

    void notify_shutdown() noexcept;

    void clear();

    size_t total_capacity() const noexcept {
        return _total_capacity;
    }

    size_t available_count() const {
        moe::LeafLockGuard lock(_mutex);
        return _slots.size();
    }

private:
    void return_slot(Slot s) noexcept;

    mutable std::mutex _mutex;
    std::condition_variable _cv;
    std::deque<Slot> _slots;
    size_t _total_capacity = 0;
    size_t _reserved_urgent_slots = 0;
    bool _shutdown = false;
};

struct AsyncCopyStream {
    cldnn::stream::ptr stream = nullptr;
    bool uses_dedicated_copy_family = false;
};

AsyncCopyStream create_async_copy_stream(cldnn::engine& engine, const ExecutionConfig& config);

/// Asynchronously reads 1 expert's 3 weight projections from the weights file into a pinned USM host staging slot
/// and enqueues non-blocking DMA transfers onto `copy_stream` (waiting on `evict_fences` before overwriting `slot`).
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
                                                   bool is_urgent = true);

// A constant sliced along its outer dimension (e.g. one slice per expert) whose slices are loaded on demand into a slot buffer
struct SlicedTensor {
    cldnn::memory::ptr slots;   // slice `i` of the buffer holds the slice loaded into slot `i`
    size_t slice_size = 0;      // bytes
    cldnn::memory::ptr source;  // device-resident tensor with every slice; null: the slices are read from the weights file
    size_t file_offset = 0;     // of slice 0 in the weights file, used without `source`
};

/// Loads slice `index` of each tensor into slot `slot` of its slot buffer.
/// Slices are read from the weights file as stored, or copied on the device from `source`. The file reads are complete on return;
/// the device copies are not waited for on an in-order queue, where the kernels that read the slots are enqueued after them.
void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot);

}  // namespace ov::intel_gpu::ocl::moe_otd
