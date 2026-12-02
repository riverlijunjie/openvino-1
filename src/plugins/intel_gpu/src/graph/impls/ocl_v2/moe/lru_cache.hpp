// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "intel_gpu/runtime/event.hpp"
#include "openvino/core/except.hpp"

namespace ov::intel_gpu::ocl::moe {

#ifndef NDEBUG
inline uint32_t& debug_leaf_lock_depth() noexcept {
    thread_local uint32_t depth = 0U;
    return depth;
}
#endif

/// @brief RAII lock guard enforcing the 5-leaf-mutex zero-nesting hierarchy in debug builds.
class LeafLockGuard {
public:
    explicit LeafLockGuard(std::mutex& m) : _lock(m) {
#ifndef NDEBUG
        auto& d = debug_leaf_lock_depth();
        OPENVINO_ASSERT(d == 0U, "MoE LES leaf-lock hierarchy violation: nested lock acquisition detected");
        ++d;
#endif
    }

    ~LeafLockGuard() {
#ifndef NDEBUG
        --debug_leaf_lock_depth();
#endif
    }

    LeafLockGuard(const LeafLockGuard&) = delete;
    LeafLockGuard& operator=(const LeafLockGuard&) = delete;

private:
    std::lock_guard<std::mutex> _lock;
};

/// @brief Movable/waitable unique lock enforcing the 5-leaf-mutex zero-nesting hierarchy in debug builds.
class LeafUniqueLock {
public:
    explicit LeafUniqueLock(std::mutex& m) : _lock(m) {
#ifndef NDEBUG
        auto& d = debug_leaf_lock_depth();
        OPENVINO_ASSERT(d == 0U, "MoE LES leaf-lock hierarchy violation: nested lock acquisition detected");
        ++d;
        _counted = true;
#endif
    }

    ~LeafUniqueLock() {
#ifndef NDEBUG
        if (_counted) {
            --debug_leaf_lock_depth();
        }
#endif
    }

    LeafUniqueLock(const LeafUniqueLock&) = delete;
    LeafUniqueLock& operator=(const LeafUniqueLock&) = delete;

    void unlock() {
#ifndef NDEBUG
        if (_counted) {
            --debug_leaf_lock_depth();
            _counted = false;
        }
#endif
        _lock.unlock();
    }

    template <typename Predicate>
    void wait(std::condition_variable& cv, Predicate pred) {
        cv.wait(_lock, pred);
    }

private:
    std::unique_lock<std::mutex> _lock;
#ifndef NDEBUG
    bool _counted = false;
#endif
};

enum class SlotState : uint8_t { FREE = 0, LOADING = 1, READY = 2 };

struct PrefetchReserveResult {
    bool reserved = false;
    bool already_present = false;
    size_t slot = 0;
    std::vector<cldnn::event::ptr> evict_fences;
};

enum class ExecAcquireStatus : uint8_t { HIT_READY = 0, NEED_URGENT_LOAD = 1 };

struct ExecAcquireItem {
    uint32_t expert = 0;
    size_t slot = 0;
    ExecAcquireStatus status = ExecAcquireStatus::HIT_READY;
    bool was_inflight_wait = false;
    bool was_prefetched_for_step = false;
    bool need_params_sync = false;
    std::vector<cldnn::event::ptr> evict_fences;
    cldnn::event::ptr write_ready_event = nullptr;
};

struct SyncAcquireResult {
    size_t slot = 0;
    bool is_hit = false;
    bool need_params_sync = false;
    std::vector<cldnn::event::ptr> wait_events;
};

class LRUCache {
public:
    explicit LRUCache(size_t max_total_experts);

    std::pair<size_t, bool> get_lru_item(size_t expert);

    void evict_one();

    size_t size() const {
        LeafLockGuard lock(m_mutex);
        return m_total_experts;
    }

    size_t capacity() const noexcept {
        return m_max_total_experts;
    }

    void set_filled(size_t lru_expert_no);

    bool is_initialized() const noexcept {
        return m_initialized.load(std::memory_order_acquire);
    }

    void set_initialized() noexcept {
        m_initialized.store(true, std::memory_order_release);
    }

    std::vector<uint32_t> filter_missing_and_touch_present(const std::vector<uint32_t>& predicted_experts, uint64_t step_id);

    PrefetchReserveResult try_reserve_for_prefetch(size_t expert, uint64_t step_id);

    void complete_loading(size_t slot, cldnn::event::ptr write_ready_ev, bool params_already_synced);

    void abort_loading(size_t slot);

    std::optional<std::vector<ExecAcquireItem>> try_acquire_batch_for_exec(const std::vector<uint32_t>& experts,
                                                                           uint64_t step_id,
                                                                           std::vector<size_t>& out_slot_for_each_input);

    void release_pins(const std::vector<size_t>& slots, const cldnn::event::ptr& last_read_ev);

    SyncAcquireResult acquire_for_sync_exec(size_t expert, uint64_t sync_step_id, bool pin_slot);

    void mark_params_synced(size_t slot);

    void clear_write_ready_event(size_t slot);

    void invalidate_params_synced();

    void reset();

    void clear_events();

private:
    struct SlotEntry {
        SlotState state = SlotState::FREE;
        size_t expert = 0;
        uint32_t pin_count = 0;
        uint64_t prefetch_step_id = 0;
        bool params_synced = false;
        cldnn::event::ptr write_ready_event = nullptr;
        cldnn::event::ptr last_read_event = nullptr;
    };

    struct Key {
        size_t expert;
        bool operator==(const Key& other) const noexcept {
            return expert == other.expert;
        }
    };

    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<size_t>()(k.expert);
        }
    };

    struct Node {
        size_t expert;
        size_t lru_expert_no;
    };

    static std::vector<cldnn::event::ptr> collect_slot_fences_copy(const SlotEntry& entry);

    void init_free_slots_unlocked();
    void move_to_end(std::list<Node>::iterator it);
    bool evict_one_unlocked();
    size_t allocate_or_evict_for_exec_unlocked(LeafUniqueLock& lock, uint64_t step_id);

    std::atomic<bool> m_initialized{false};
    size_t m_max_total_experts;
    size_t m_total_experts = 0;
    size_t m_to_filled_lru_expert_no = 0;
    uint64_t m_last_exec_step = 0;

    std::list<Node> m_list;
    std::vector<bool> m_filled_list;
    std::vector<SlotEntry> m_slots;
    std::vector<size_t> m_free_slots;
    std::unordered_map<Key, std::list<Node>::iterator, KeyHash> m_map;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
};

}  // namespace ov::intel_gpu::ocl::moe
