// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lru_cache.hpp"

#include <algorithm>

namespace ov::intel_gpu::ocl::moe {

LRUCache::LRUCache(size_t max_total_experts) : m_max_total_experts(max_total_experts), m_filled_list(max_total_experts, false), m_slots(max_total_experts) {
    init_free_slots_unlocked();
}

void LRUCache::init_free_slots_unlocked() {
    m_free_slots.clear();
    m_free_slots.reserve(m_max_total_experts);
    for (size_t i = 0U; i < m_max_total_experts; ++i) {
        m_free_slots.push_back(m_max_total_experts - 1U - i);
    }
}

std::vector<cldnn::event::ptr> LRUCache::collect_slot_fences_copy(const SlotEntry& entry) {
    std::vector<cldnn::event::ptr> fences;
    if (entry.last_read_event != nullptr) {
        fences.push_back(entry.last_read_event);
    }
    if (entry.write_ready_event != nullptr) {
        fences.push_back(entry.write_ready_event);
    }
    return fences;
}

void LRUCache::move_to_end(std::list<Node>::iterator it) {
    if (std::next(it) == m_list.end()) {
        return;
    }
    m_list.splice(m_list.end(), m_list, it);
}

bool LRUCache::evict_one_unlocked() {
    for (auto it = m_list.begin(); it != m_list.end(); ++it) {
        const size_t slot = it->lru_expert_no;
        auto& se = m_slots[slot];
        if (se.pin_count == 0U && se.state != SlotState::LOADING) {
            m_filled_list[slot] = false;
            se.state = SlotState::FREE;
            se.params_synced = false;
            m_to_filled_lru_expert_no = slot;
            m_map.erase(Key{it->expert});
            m_list.erase(it);
            --m_total_experts;
            m_free_slots.push_back(slot);
            return true;
        }
    }
    return false;
}

void LRUCache::evict_one() {
    LeafLockGuard lock(m_mutex);
    evict_one_unlocked();
}

void LRUCache::set_filled(size_t lru_expert_no) {
    LeafLockGuard lock(m_mutex);
    if (lru_expert_no >= m_filled_list.size()) {
        return;
    }
    m_filled_list[lru_expert_no] = true;
    m_slots[lru_expert_no].state = SlotState::READY;
    m_slots[lru_expert_no].params_synced = true;
    m_cv.notify_all();
}

std::pair<size_t, bool> LRUCache::get_lru_item(size_t expert) {
    LeafUniqueLock lock(m_mutex);
    OPENVINO_ASSERT(m_max_total_experts > 0U, "LRUCache capacity must be > 0");

    for (;;) {
        const Key key{expert};
        auto it = m_map.find(key);
        if (it != m_map.end()) {
            const size_t slot = it->second->lru_expert_no;
            if (m_slots[slot].state == SlotState::LOADING) {
                lock.wait(m_cv, [&] {
                    return m_slots[slot].state != SlotState::LOADING;
                });
                continue;
            }
            move_to_end(it->second);
            return {slot, m_filled_list[slot]};
        }

        if (m_free_slots.empty() && !evict_one_unlocked()) {
            lock.wait(m_cv, [&] {
                if (!m_free_slots.empty()) {
                    return true;
                }
                return std::any_of(m_list.begin(), m_list.end(), [&](const Node& node) {
                    const auto& se = m_slots[node.lru_expert_no];
                    return se.pin_count == 0U && se.state != SlotState::LOADING;
                });
            });
            continue;
        }

        const size_t slot = m_free_slots.back();
        m_free_slots.pop_back();
        auto& se = m_slots[slot];
        se.state = SlotState::READY;
        se.expert = expert;
        se.params_synced = false;
        m_filled_list[slot] = false;
        m_list.push_back(Node{expert, slot});
        m_map[key] = std::prev(m_list.end());
        ++m_total_experts;
        return {slot, false};
    }
}

std::vector<uint32_t> LRUCache::filter_missing_and_touch_present(const std::vector<uint32_t>& predicted_experts, uint64_t step_id) {
    LeafLockGuard lock(m_mutex);
    if (step_id <= m_last_exec_step) {
        return {};
    }
    std::vector<uint32_t> missing;
    missing.reserve(predicted_experts.size());
    for (const uint32_t e : predicted_experts) {
        auto it = m_map.find(Key{static_cast<size_t>(e)});
        if (it != m_map.end()) {
            const size_t slot = it->second->lru_expert_no;
            move_to_end(it->second);
            m_slots[slot].prefetch_step_id = step_id;
        } else {
            missing.push_back(e);
        }
    }
    return missing;
}

PrefetchReserveResult LRUCache::try_reserve_for_prefetch(size_t expert, uint64_t step_id) {
    LeafLockGuard lock(m_mutex);
    if (step_id <= m_last_exec_step || m_max_total_experts == 0U) {
        return {};
    }

    const Key key{expert};
    auto it = m_map.find(key);
    if (it != m_map.end()) {
        const size_t slot = it->second->lru_expert_no;
        move_to_end(it->second);
        m_slots[slot].prefetch_step_id = step_id;
        return PrefetchReserveResult{false, true, slot, {}};
    }

    size_t slot = 0U;
    if (!m_free_slots.empty()) {
        slot = m_free_slots.back();
        m_free_slots.pop_back();
    } else {
        auto victim_it = m_list.end();
        for (auto node_it = m_list.begin(); node_it != m_list.end(); ++node_it) {
            const auto& se = m_slots[node_it->lru_expert_no];
            if (se.state == SlotState::READY && se.pin_count == 0U && se.prefetch_step_id != step_id) {
                victim_it = node_it;
                break;
            }
        }
        if (victim_it == m_list.end()) {
            return PrefetchReserveResult{false, false, 0U, {}};
        }
        slot = victim_it->lru_expert_no;
        m_map.erase(Key{victim_it->expert});
        m_list.erase(victim_it);
        --m_total_experts;
    }

    auto& se = m_slots[slot];
    auto fences = collect_slot_fences_copy(se);
    se.state = SlotState::LOADING;
    se.expert = expert;
    se.prefetch_step_id = step_id;
    se.params_synced = false;
    m_filled_list[slot] = false;
    m_list.push_back(Node{expert, slot});
    m_map[key] = std::prev(m_list.end());
    ++m_total_experts;
    return PrefetchReserveResult{true, false, slot, std::move(fences)};
}

void LRUCache::complete_loading(size_t slot, cldnn::event::ptr write_ready_ev, bool params_already_synced) {
    LeafLockGuard lock(m_mutex);
    OPENVINO_ASSERT(slot < m_slots.size(), "Invalid LRU slot index");
    auto& se = m_slots[slot];
    if (se.state == SlotState::LOADING) {
        se.state = SlotState::READY;
        se.write_ready_event = std::move(write_ready_ev);
        se.last_read_event = nullptr;
        se.params_synced = params_already_synced;
        m_filled_list[slot] = true;
        m_cv.notify_all();
    }
}

void LRUCache::abort_loading(size_t slot) {
    LeafLockGuard lock(m_mutex);
    if (slot >= m_slots.size()) {
        return;
    }
    auto& se = m_slots[slot];
    if (se.state == SlotState::LOADING) {
        const Key key{se.expert};
        auto it = m_map.find(key);
        if (it != m_map.end() && it->second->lru_expert_no == slot) {
            m_list.erase(it->second);
            m_map.erase(it);
            --m_total_experts;
        }
        se.state = SlotState::FREE;
        se.params_synced = false;
        m_filled_list[slot] = false;
        if (se.pin_count == 0U) {
            m_free_slots.push_back(slot);
        }
        m_cv.notify_all();
    }
}

size_t LRUCache::allocate_or_evict_for_exec_unlocked(LeafUniqueLock& lock, uint64_t step_id) {
    for (;;) {
        if (!m_free_slots.empty()) {
            const size_t slot = m_free_slots.back();
            m_free_slots.pop_back();
            return slot;
        }
        auto victim_it = m_list.end();
        for (auto it = m_list.begin(); it != m_list.end(); ++it) {
            const auto& se = m_slots[it->lru_expert_no];
            if (se.state == SlotState::READY && se.pin_count == 0U && se.prefetch_step_id != step_id) {
                victim_it = it;
                break;
            }
        }
        if (victim_it == m_list.end()) {
            for (auto it = m_list.begin(); it != m_list.end(); ++it) {
                const auto& se = m_slots[it->lru_expert_no];
                if (se.state == SlotState::READY && se.pin_count == 0U) {
                    victim_it = it;
                    break;
                }
            }
        }
        if (victim_it != m_list.end()) {
            const size_t slot = victim_it->lru_expert_no;
            m_map.erase(Key{victim_it->expert});
            m_list.erase(victim_it);
            --m_total_experts;
            return slot;
        }
        lock.wait(m_cv, [&] {
            if (!m_free_slots.empty()) {
                return true;
            }
            return std::any_of(m_list.begin(), m_list.end(), [&](const Node& node) {
                const auto& se = m_slots[node.lru_expert_no];
                return se.state == SlotState::READY && se.pin_count == 0U;
            });
        });
    }
}

std::optional<std::vector<ExecAcquireItem>> LRUCache::try_acquire_batch_for_exec(const std::vector<uint32_t>& experts,
                                                                                 uint64_t step_id,
                                                                                 std::vector<size_t>& out_slot_for_each_input) {
    LeafUniqueLock lock(m_mutex);

    std::vector<uint32_t> unique_experts;
    unique_experts.reserve(experts.size());
    for (const uint32_t e : experts) {
        if (std::find(unique_experts.begin(), unique_experts.end(), e) == unique_experts.end()) {
            unique_experts.push_back(e);
        }
    }
    if (unique_experts.size() > m_max_total_experts) {
        return std::nullopt;
    }

    m_last_exec_step = std::max(m_last_exec_step, step_id);

    // Pass 1: Pre-pin all already-mapped target experts atomically without releasing m_mutex.
    struct PendingExpert {
        uint32_t expert = 0U;
        bool pre_pinned = false;
        size_t slot = 0U;
        bool was_prefetched_for_step = false;
    };
    std::vector<PendingExpert> pending(unique_experts.size());
    for (size_t i = 0U; i < unique_experts.size(); ++i) {
        const uint32_t e = unique_experts[i];
        pending[i].expert = e;
        auto it = m_map.find(Key{static_cast<size_t>(e)});
        if (it != m_map.end()) {
            const size_t slot = it->second->lru_expert_no;
            m_slots[slot].pin_count += 1U;
            move_to_end(it->second);
            pending[i].pre_pinned = true;
            pending[i].slot = slot;
            pending[i].was_prefetched_for_step = (m_slots[slot].prefetch_step_id == step_id);
        }
    }

    auto resolve_pinned_slot = [&](uint32_t e, size_t slot, bool prefetched_for_step) -> ExecAcquireItem {
        bool waited = false;
        if (m_slots[slot].state == SlotState::LOADING) {
            waited = true;
            lock.wait(m_cv, [&] {
                return m_slots[slot].state != SlotState::LOADING;
            });
        }
        auto& se = m_slots[slot];
        if (se.state == SlotState::READY && m_filled_list[slot]) {
            ExecAcquireItem item;
            item.expert = e;
            item.slot = slot;
            item.status = ExecAcquireStatus::HIT_READY;
            item.was_inflight_wait = waited;
            item.was_prefetched_for_step = prefetched_for_step;
            item.need_params_sync = !se.params_synced;
            item.write_ready_event = se.write_ready_event;
            return item;
        }
        // In-place reclaim of aborted or unfilled slot while retaining pin_count and old evict_fences.
        auto fences = collect_slot_fences_copy(se);
        if (se.state == SlotState::FREE) {
            se.expert = static_cast<size_t>(e);
            m_list.push_back(Node{static_cast<size_t>(e), slot});
            m_map[Key{static_cast<size_t>(e)}] = std::prev(m_list.end());
            ++m_total_experts;
        }
        se.state = SlotState::LOADING;
        se.params_synced = false;
        m_filled_list[slot] = false;
        ExecAcquireItem item;
        item.expert = e;
        item.slot = slot;
        item.status = ExecAcquireStatus::NEED_URGENT_LOAD;
        item.was_inflight_wait = waited;
        item.need_params_sync = true;
        item.evict_fences = std::move(fences);
        return item;
    };

    // Pass 2a: Resolve all pre-pinned slots first.
    std::vector<ExecAcquireItem> items(unique_experts.size());
    for (size_t i = 0U; i < pending.size(); ++i) {
        if (pending[i].pre_pinned) {
            items[i] = resolve_pinned_slot(pending[i].expert, pending[i].slot, pending[i].was_prefetched_for_step);
        }
    }

    // Pass 2b: Allocate slots for misses.
    for (size_t i = 0U; i < pending.size(); ++i) {
        if (pending[i].pre_pinned) {
            continue;
        }
        const uint32_t e = pending[i].expert;
        const Key key{static_cast<size_t>(e)};
        auto late_it = m_map.find(key);
        if (late_it != m_map.end()) {
            const size_t slot = late_it->second->lru_expert_no;
            m_slots[slot].pin_count += 1U;
            move_to_end(late_it->second);
            const bool prefetched = (m_slots[slot].prefetch_step_id == step_id);
            items[i] = resolve_pinned_slot(e, slot, prefetched);
            continue;
        }

        size_t slot = 0U;
        for (;;) {
            if (!m_free_slots.empty()) {
                slot = m_free_slots.back();
                m_free_slots.pop_back();
                break;
            }
            auto victim_it = m_list.end();
            for (auto it = m_list.begin(); it != m_list.end(); ++it) {
                const auto& se = m_slots[it->lru_expert_no];
                if (se.state == SlotState::READY && se.pin_count == 0U && se.prefetch_step_id != step_id) {
                    victim_it = it;
                    break;
                }
            }
            if (victim_it == m_list.end()) {
                for (auto it = m_list.begin(); it != m_list.end(); ++it) {
                    const auto& se = m_slots[it->lru_expert_no];
                    if (se.state == SlotState::READY && se.pin_count == 0U) {
                        victim_it = it;
                        break;
                    }
                }
            }
            if (victim_it != m_list.end()) {
                slot = victim_it->lru_expert_no;
                m_map.erase(Key{victim_it->expert});
                m_list.erase(victim_it);
                --m_total_experts;
                break;
            }
            lock.wait(m_cv, [&] {
                if (!m_free_slots.empty() || m_map.find(key) != m_map.end()) {
                    return true;
                }
                return std::any_of(m_list.begin(), m_list.end(), [&](const Node& node) {
                    const auto& se = m_slots[node.lru_expert_no];
                    return se.state == SlotState::READY && se.pin_count == 0U;
                });
            });
            late_it = m_map.find(key);
            if (late_it != m_map.end()) {
                break;
            }
        }
        if (late_it != m_map.end()) {
            const size_t late_slot = late_it->second->lru_expert_no;
            m_slots[late_slot].pin_count += 1U;
            move_to_end(late_it->second);
            const bool prefetched = (m_slots[late_slot].prefetch_step_id == step_id);
            items[i] = resolve_pinned_slot(e, late_slot, prefetched);
            continue;
        }

        auto& se = m_slots[slot];
        auto fences = collect_slot_fences_copy(se);
        se.state = SlotState::LOADING;
        se.expert = static_cast<size_t>(e);
        se.pin_count = 1U;
        se.params_synced = false;
        m_filled_list[slot] = false;
        m_list.push_back(Node{static_cast<size_t>(e), slot});
        m_map[key] = std::prev(m_list.end());
        ++m_total_experts;

        ExecAcquireItem item;
        item.expert = e;
        item.slot = slot;
        item.status = ExecAcquireStatus::NEED_URGENT_LOAD;
        item.need_params_sync = true;
        item.evict_fences = std::move(fences);
        items[i] = std::move(item);
    }

    out_slot_for_each_input.resize(experts.size());
    for (size_t idx = 0U; idx < experts.size(); ++idx) {
        const uint32_t e = experts[idx];
        for (const auto& item : items) {
            if (item.expert == e) {
                out_slot_for_each_input[idx] = item.slot;
                break;
            }
        }
    }

    return items;
}

void LRUCache::release_pins(const std::vector<size_t>& slots, const cldnn::event::ptr& last_read_ev) {
    LeafLockGuard lock(m_mutex);
    for (const size_t slot : slots) {
        OPENVINO_ASSERT(slot < m_slots.size(), "Invalid LRU slot index");
        auto& se = m_slots[slot];
        OPENVINO_ASSERT(se.pin_count > 0U, "LRU slot pin_count underflow");
        se.pin_count -= 1U;
        if (last_read_ev != nullptr) {
            se.last_read_event = last_read_ev;
            se.write_ready_event = nullptr;
        }
    }
    m_cv.notify_all();
}

SyncAcquireResult LRUCache::acquire_for_sync_exec(size_t expert, uint64_t sync_step_id, bool pin_slot) {
    LeafUniqueLock lock(m_mutex);
    OPENVINO_ASSERT(m_max_total_experts > 0U, "LRUCache capacity must be > 0");
    m_last_exec_step = std::max(m_last_exec_step, sync_step_id);

    const Key key{expert};
    auto it = m_map.find(key);
    if (it != m_map.end()) {
        const size_t slot = it->second->lru_expert_no;
        if (pin_slot) {
            m_slots[slot].pin_count += 1U;
        }
        move_to_end(it->second);
        if (m_slots[slot].state == SlotState::LOADING) {
            if (!pin_slot) {
                m_slots[slot].pin_count += 1U;
            }
            lock.wait(m_cv, [&] {
                return m_slots[slot].state != SlotState::LOADING;
            });
            if (!pin_slot) {
                m_slots[slot].pin_count -= 1U;
                if (m_slots[slot].state == SlotState::FREE && m_slots[slot].pin_count == 0U) {
                    m_free_slots.push_back(slot);
                }
            }
        }
        auto& se = m_slots[slot];
        if (se.state == SlotState::READY && m_filled_list[slot]) {
            SyncAcquireResult res;
            res.slot = slot;
            res.is_hit = true;
            res.need_params_sync = !se.params_synced;
            if (se.write_ready_event != nullptr) {
                res.wait_events.push_back(se.write_ready_event);
            }
            return res;
        }
        if (pin_slot || se.state != SlotState::FREE) {
            auto fences = collect_slot_fences_copy(se);
            if (se.state == SlotState::FREE) {
                se.expert = expert;
                m_list.push_back(Node{expert, slot});
                m_map[key] = std::prev(m_list.end());
                ++m_total_experts;
            }
            se.state = SlotState::LOADING;
            se.params_synced = false;
            m_filled_list[slot] = false;
            return SyncAcquireResult{slot, false, true, std::move(fences)};
        }
    }

    const size_t slot = allocate_or_evict_for_exec_unlocked(lock, sync_step_id);
    auto& se = m_slots[slot];
    auto fences = collect_slot_fences_copy(se);
    se.state = SlotState::LOADING;
    se.expert = expert;
    se.pin_count = pin_slot ? 1U : 0U;
    se.params_synced = false;
    m_filled_list[slot] = false;
    m_list.push_back(Node{expert, slot});
    m_map[key] = std::prev(m_list.end());
    ++m_total_experts;
    return SyncAcquireResult{slot, false, true, std::move(fences)};
}

void LRUCache::mark_params_synced(size_t slot) {
    LeafLockGuard lock(m_mutex);
    if (slot < m_slots.size()) {
        m_slots[slot].params_synced = true;
    }
}

void LRUCache::clear_write_ready_event(size_t slot) {
    LeafLockGuard lock(m_mutex);
    if (slot < m_slots.size()) {
        m_slots[slot].write_ready_event = nullptr;
    }
}

void LRUCache::invalidate_params_synced() {
    LeafLockGuard lock(m_mutex);
    for (auto& se : m_slots) {
        se.params_synced = false;
    }
}

void LRUCache::reset() {
    std::vector<cldnn::event::ptr> old_events;
    {
        LeafLockGuard lock(m_mutex);
        m_list.clear();
        m_map.clear();
        m_total_experts = 0U;
        m_to_filled_lru_expert_no = 0U;
        std::fill(m_filled_list.begin(), m_filled_list.end(), false);
        for (auto& se : m_slots) {
            if (se.write_ready_event != nullptr) {
                old_events.push_back(std::move(se.write_ready_event));
            }
            if (se.last_read_event != nullptr) {
                old_events.push_back(std::move(se.last_read_event));
            }
            se = SlotEntry{};
        }
        init_free_slots_unlocked();
        m_cv.notify_all();
    }
    old_events.clear();
}

void LRUCache::clear_events() {
    std::vector<cldnn::event::ptr> old_events;
    {
        LeafLockGuard lock(m_mutex);
        for (auto& se : m_slots) {
            if (se.write_ready_event != nullptr) {
                old_events.push_back(std::move(se.write_ready_event));
            }
            if (se.last_read_event != nullptr) {
                old_events.push_back(std::move(se.last_read_event));
            }
        }
    }
    old_events.clear();
}

}  // namespace ov::intel_gpu::ocl::moe
