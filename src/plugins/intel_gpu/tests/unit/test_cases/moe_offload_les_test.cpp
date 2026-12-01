// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <intel_gpu/graph/moe_offload_coordinator.hpp>
#include <intel_gpu/graph/serialization/binary_buffer.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/moe_3gemm_fused_compressed.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/rms.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/internal_properties.hpp>
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../test_utils/test_utils.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "ocl_v2/moe/expert_weight_providers.hpp"
#include "ocl_v2/moe/les_coordinator.hpp"
#include "ocl_v2/moe/lru_cache.hpp"
#include "ocl_v2/moe/moe_otd_runtime.hpp"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::ocl::moe::ExecAcquireStatus;
using ov::intel_gpu::ocl::moe::LRUCache;
using ov::intel_gpu::ocl::moe_otd::create_async_copy_stream;
using ov::intel_gpu::ocl::moe_otd::load_single_expert_weights_async;
using ov::intel_gpu::ocl::moe_otd::ParallelWeightReader;
using ov::intel_gpu::ocl::moe_otd::UsmHostStagingPool;

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

}  // namespace

// 1. Verify Two-Pass pre-pinning prevents intra-batch self-eviction, active pin_count blocks
//    worker eviction, and step-id watermarks reject stale prefetches and protect same-step slots.
TEST(moe_offload_les_test, lru_two_pass_pinning_and_step_watermark_prevent_eviction) {
    auto& stream = get_test_stream();
    LRUCache cache(4U);

    std::vector<size_t> slot_map;
    auto batch1 = cache.try_acquire_batch_for_exec({0U, 1U, 2U, 3U}, 1ULL, slot_map);
    ASSERT_TRUE(batch1.has_value());
    ASSERT_EQ(batch1->size(), 4U);

    std::vector<size_t> pinned_slots;
    for (const auto& item : *batch1) {
        ASSERT_EQ(item.status, ExecAcquireStatus::NEED_URGENT_LOAD);
        auto write_ev = stream.create_user_event(true);
        cache.complete_loading(item.slot, write_ev, true);
        pinned_slots.push_back(item.slot);
    }

    // While all 4 slots are pinned (pin_count == 1), prefetch for step 2 cannot evict any slot.
    auto blocked_res = cache.try_reserve_for_prefetch(4U, 2ULL);
    EXPECT_FALSE(blocked_res.reserved);
    EXPECT_FALSE(blocked_res.already_present);

    // Release execution pins with a read fence.
    auto read_ev1 = stream.create_user_event(true);
    cache.release_pins(pinned_slots, read_ev1);

    // Stale prefetch (step_id <= m_last_exec_step) is immediately rejected.
    auto stale_res = cache.try_reserve_for_prefetch(4U, 1ULL);
    EXPECT_FALSE(stale_res.reserved);
    EXPECT_FALSE(stale_res.already_present);

    // Touch experts {0, 1, 2} for step 2 and reserve expert 4 into the remaining slot (evicting expert 3).
    const auto missing = cache.filter_missing_and_touch_present({0U, 1U, 2U, 4U}, 2ULL);
    ASSERT_EQ(missing, (std::vector<uint32_t>{4U}));
    auto pref_res = cache.try_reserve_for_prefetch(4U, 2ULL);
    ASSERT_TRUE(pref_res.reserved);
    EXPECT_FALSE(pref_res.evict_fences.empty());
    cache.complete_loading(pref_res.slot, stream.create_user_event(true), false);

    // Now all 4 slots have prefetch_step_id == 2, so another prefetch for step 2 cannot evict a sibling!
    auto protected_res = cache.try_reserve_for_prefetch(5U, 2ULL);
    EXPECT_FALSE(protected_res.reserved);
    EXPECT_FALSE(protected_res.already_present);

    // Verify Two-Pass anti-self-eviction on a 2-slot cache:
    // Cache holds {10 (LRU), 11 (MRU)}. Requesting {12 (Miss), 10 (Hit at LRU tail)} must pre-pin 10 first
    // and evict 11 for 12 rather than evicting 10!
    LRUCache small_cache(2U);
    std::vector<size_t> small_map;
    auto init_batch = small_cache.try_acquire_batch_for_exec({10U, 11U}, 1ULL, small_map);
    ASSERT_TRUE(init_batch.has_value());
    for (const auto& item : *init_batch) {
        small_cache.complete_loading(item.slot, nullptr, true);
    }
    small_cache.release_pins({(*init_batch)[0].slot, (*init_batch)[1].slot}, nullptr);

    const size_t slot_10 = (*init_batch)[0].slot;
    const size_t slot_11 = (*init_batch)[1].slot;
    auto anti_evict_batch = small_cache.try_acquire_batch_for_exec({12U, 10U}, 2ULL, small_map);
    ASSERT_TRUE(anti_evict_batch.has_value());
    ASSERT_EQ(anti_evict_batch->size(), 2U);
    // Item 0 is expert 12 (miss -> evicted 11's slot); Item 1 is expert 10 (hit on its original slot_10).
    EXPECT_EQ((*anti_evict_batch)[0].expert, 12U);
    EXPECT_EQ((*anti_evict_batch)[0].status, ExecAcquireStatus::NEED_URGENT_LOAD);
    EXPECT_EQ((*anti_evict_batch)[0].slot, slot_11);
    EXPECT_EQ((*anti_evict_batch)[1].expert, 10U);
    EXPECT_EQ((*anti_evict_batch)[1].status, ExecAcquireStatus::HIT_READY);
    EXPECT_EQ((*anti_evict_batch)[1].slot, slot_10);
    small_cache.complete_loading(slot_11, nullptr, true);
    small_cache.release_pins({slot_11, slot_10}, nullptr);
}

// 2. Verify in-flight LOADING deduplication and abort_loading in-place slot reclaim preserving
//    evicted slot fences (NOTE-R2-1).
TEST(moe_offload_les_test, lru_inflight_loading_dedup_and_abort_inplace_reclaim) {
    auto& stream = get_test_stream();
    LRUCache cache(2U);

    // Populate slots 0 and 1 with experts 0 and 1 and attach distinct write/read fences.
    auto write_ev0 = stream.create_user_event(true);
    auto write_ev1 = stream.create_user_event(true);
    auto read_ev_all = stream.create_user_event(true);
    std::vector<size_t> slot_map;
    auto b0 = cache.try_acquire_batch_for_exec({0U, 1U}, 1ULL, slot_map);
    ASSERT_TRUE(b0.has_value());
    const size_t slot0 = (*b0)[0].slot;
    const size_t slot1 = (*b0)[1].slot;
    cache.complete_loading(slot0, write_ev0, true);
    cache.complete_loading(slot1, write_ev1, true);
    cache.release_pins({slot0, slot1}, read_ev_all);

    // Reserve slot0 (LRU victim) for expert 2 at step 2 -> enters LOADING state.
    // Note: release_pins recorded `read_ev_all` (which happens-after `write_ev0`), so `evict_fences` holds `read_ev_all`.
    auto res_first = cache.try_reserve_for_prefetch(2U, 2ULL);
    ASSERT_TRUE(res_first.reserved);
    EXPECT_EQ(res_first.slot, slot0);
    ASSERT_EQ(res_first.evict_fences.size(), 1U);
    EXPECT_EQ(res_first.evict_fences[0], read_ev_all);

    // Duplicate reservation of expert 2 while LOADING must report already_present without reserving a second slot.
    auto res_dup = cache.try_reserve_for_prefetch(2U, 2ULL);
    EXPECT_FALSE(res_dup.reserved);
    EXPECT_TRUE(res_dup.already_present);
    EXPECT_EQ(res_dup.slot, slot0);

    // Spawn worker thread that aborts LOADING after main thread starts waiting in try_acquire_batch_for_exec.
    std::thread aborter([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        cache.abort_loading(slot0);
    });

    auto reclaimed_batch = cache.try_acquire_batch_for_exec({2U, 1U}, 2ULL, slot_map);
    aborter.join();

    ASSERT_TRUE(reclaimed_batch.has_value());
    ASSERT_EQ(reclaimed_batch->size(), 2U);
    // Expert 2 must have waited on in-flight LOADING, reclaimed slot0 in-place as NEED_URGENT_LOAD,
    // and retained the original `read_ev_all` evict_fence (NOTE-R2-1)!
    const auto& item_e2 = (*reclaimed_batch)[0];
    EXPECT_EQ(item_e2.expert, 2U);
    EXPECT_EQ(item_e2.slot, slot0);
    EXPECT_EQ(item_e2.status, ExecAcquireStatus::NEED_URGENT_LOAD);
    EXPECT_TRUE(item_e2.was_inflight_wait);
    ASSERT_EQ(item_e2.evict_fences.size(), 1U);
    EXPECT_EQ(item_e2.evict_fences[0], read_ev_all);

    auto unread_write_ev = stream.create_user_event(true);
    cache.complete_loading(slot0, unread_write_ev, true);
    cache.release_pins({slot0, slot1}, nullptr);

    // Touch expert 1 so slot0 (expert 2) becomes the LRU victim while unread (write_ready_event != nullptr, last_read_event == nullptr):
    cache.filter_missing_and_touch_present({1U}, 3ULL);
    auto res_unread = cache.try_reserve_for_prefetch(3U, 4ULL);
    ASSERT_TRUE(res_unread.reserved);
    EXPECT_EQ(res_unread.slot, slot0);
    ASSERT_EQ(res_unread.evict_fences.size(), 1U);
    EXPECT_EQ(res_unread.evict_fences[0], unread_write_ev);
    cache.abort_loading(slot0);

    auto res_after_abort = cache.try_reserve_for_prefetch(4U, 4ULL);
    ASSERT_TRUE(res_after_abort.reserved);
    EXPECT_EQ(res_after_abort.slot, slot0);
    ASSERT_EQ(res_after_abort.evict_fences.size(), 1U);
    EXPECT_EQ(res_after_abort.evict_fences[0], unread_write_ev);
    cache.complete_loading(slot0, nullptr, true);
}

// 3. Verify USM host staging pool backpressure under contention, RAII exception safety, and shutdown wakeup.
TEST(moe_offload_les_test, usm_staging_pool_concurrent_backpressure_and_exception_raii) {
    auto& engine = get_test_engine();
    auto& stream = get_test_stream();

    UsmHostStagingPool pool;
    pool.init(engine, 4096U, 2U);
    ASSERT_EQ(pool.total_capacity(), 2U);
    ASSERT_EQ(pool.available_count(), 2U);

    auto lease0 = pool.acquire();
    auto lease1 = pool.acquire();
    ASSERT_NE(lease0.mem(), nullptr);
    ASSERT_NE(lease1.mem(), nullptr);
    ASSERT_NE(lease0.mem(), lease1.mem());
    ASSERT_EQ(pool.available_count(), 0U);

    std::atomic<bool> waiter_acquired{false};
    std::thread waiter([&]() {
        auto lease2 = pool.acquire();
        if (lease2.mem() != nullptr) {
            waiter_acquired.store(true, std::memory_order_release);
            lease2.commit(stream.create_user_event(true));
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_FALSE(waiter_acquired.load(std::memory_order_acquire));

    // Simulate an exception while holding lease0: RAII destructor must return the slot uncommitted and wake waiter.
    try {
        auto throwing_scope = std::move(lease0);
        throw std::runtime_error("simulated pread failure");
    } catch (const std::runtime_error&) {
    }

    waiter.join();
    EXPECT_TRUE(waiter_acquired.load(std::memory_order_acquire));

    // Release lease1 so all 2 slots are back in the pool before testing shutdown wakeup.
    lease1.commit(nullptr);
    ASSERT_EQ(pool.available_count(), 2U);

    // Verify notify_shutdown unblocks waiting acquire() with an empty lease.
    auto hold_a = pool.acquire();
    auto hold_b = pool.acquire();
    ASSERT_EQ(pool.available_count(), 0U);

    std::atomic<bool> shutdown_unblocked{false};
    std::thread shutdown_waiter([&]() {
        auto empty_lease = pool.acquire();
        if (empty_lease.mem() == nullptr) {
            shutdown_unblocked.store(true, std::memory_order_release);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    pool.notify_shutdown();
    shutdown_waiter.join();
    EXPECT_TRUE(shutdown_unblocked.load(std::memory_order_acquire));
}

// 4. Stress test 4 background prefetch workers + 1 main execution thread across 1000 steps
//    interleaved with synchronous fallback acquisitions.
TEST(moe_offload_les_test, concurrent_stress_workers_and_main_thread) {
    constexpr size_t capacity = 8U;
    constexpr uint32_t total_experts = 32U;
    constexpr uint64_t num_steps = 1000ULL;
    constexpr size_t num_workers = 4U;

    LRUCache cache(capacity);
    std::atomic<uint64_t> current_step{1ULL};
    std::atomic<bool> stop{false};

    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    for (size_t w = 0U; w < num_workers; ++w) {
        workers.emplace_back([&, w]() {
            uint64_t iter = 0ULL;
            while (!stop.load(std::memory_order_acquire)) {
                const uint64_t s = current_step.load(std::memory_order_acquire);
                const size_t exp_id = static_cast<size_t>((s + (w * 3U) + iter) % total_experts);
                auto res = cache.try_reserve_for_prefetch(exp_id, s + 1ULL);
                if (res.reserved) {
                    if ((iter % 17ULL) == 0ULL) {
                        cache.abort_loading(res.slot);
                    } else {
                        cache.complete_loading(res.slot, nullptr, false);
                    }
                }
                ++iter;
            }
        });
    }

    std::vector<size_t> slot_map;
    for (uint64_t step = 1ULL; step <= num_steps; ++step) {
        current_step.store(step, std::memory_order_release);
        const uint32_t e0 = static_cast<uint32_t>((step * 3ULL) % total_experts);
        const uint32_t e1 = static_cast<uint32_t>(((step * 3ULL) + 1ULL) % total_experts);

        if ((step % 100ULL) == 0ULL) {
            auto sync0 = cache.acquire_for_sync_exec(e0, step, true);
            if (!sync0.is_hit) {
                cache.complete_loading(sync0.slot, nullptr, true);
            } else if (sync0.need_params_sync) {
                cache.mark_params_synced(sync0.slot);
            }
            auto sync1 = cache.acquire_for_sync_exec(e1, step, true);
            if (!sync1.is_hit) {
                cache.complete_loading(sync1.slot, nullptr, true);
            } else if (sync1.need_params_sync) {
                cache.mark_params_synced(sync1.slot);
            }
            ASSERT_LT(sync0.slot, capacity);
            ASSERT_LT(sync1.slot, capacity);
            ASSERT_NE(sync0.slot, sync1.slot);
            cache.release_pins({sync0.slot, sync1.slot}, nullptr);
        } else {
            auto batch = cache.try_acquire_batch_for_exec({e0, e1}, step, slot_map);
            ASSERT_TRUE(batch.has_value());
            ASSERT_EQ(batch->size(), 2U);
            const size_t s0 = (*batch)[0].slot;
            const size_t s1 = (*batch)[1].slot;
            ASSERT_LT(s0, capacity);
            ASSERT_LT(s1, capacity);
            ASSERT_NE(s0, s1);
            for (const auto& item : *batch) {
                if (item.status == ExecAcquireStatus::NEED_URGENT_LOAD) {
                    cache.complete_loading(item.slot, nullptr, true);
                } else if (item.need_params_sync) {
                    cache.mark_params_synced(item.slot);
                }
            }
            cache.release_pins({s0, s1}, nullptr);
        }
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : workers) {
        th.join();
    }
    EXPECT_LE(cache.size(), capacity);
}

// 5. Real GPU dual-queue stress test: 50 rounds of compute-stream kernel reads on slot 0 interleaved
//    with async copy-stream overwrites of slot 0 via bidirectional OpenCL events.
TEST(moe_offload_les_test, bcs_copy_stream_and_usm_staging_async_roundtrip) {
    auto& engine = get_test_engine();
    const auto cfg = get_test_default_config(engine);
    auto compute_stream = engine.create_stream(cfg);
    auto async_copy = create_async_copy_stream(engine, cfg);
    ASSERT_NE(async_copy.stream, nullptr);

    constexpr size_t num_experts = 4U;
    constexpr size_t elems_per_proj = 1024U;
    constexpr size_t bytes_per_proj = elems_per_proj * sizeof(ov::float16);
    constexpr size_t rounds = 50U;

    const auto bin_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_les_bcs_roundtrip.bin");
    TempFileGuard file_guard{bin_path};

    std::vector<size_t> offsets(3U, 0U);
    {
        std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        for (size_t proj = 0U; proj < 3U; ++proj) {
            offsets[proj] = static_cast<size_t>(ofs.tellp());
            for (size_t e = 0U; e < num_experts; ++e) {
                const ov::float16 val(static_cast<float>((e * 10U) + proj + 1U));
                std::vector<ov::float16> slice(elems_per_proj, val);
                ofs.write(reinterpret_cast<const char*>(slice.data()), static_cast<std::streamsize>(bytes_per_proj));
            }
        }
    }

    // Allocate 1-slot device buffers for the 3 projections and a small compute verification network
    // that adds the 3 projections together on `compute_stream`.
    const layout slot_layout{ov::PartialShape{1, 1, 1, static_cast<int64_t>(elems_per_proj)}, data_types::f16, format::bfyx};
    std::array<memory::ptr, 3> weight_slots{
        engine.allocate_memory(slot_layout, engine.get_preferred_memory_allocation_type(), false),
        engine.allocate_memory(slot_layout, engine.get_preferred_memory_allocation_type(), false),
        engine.allocate_memory(slot_layout, engine.get_preferred_memory_allocation_type(), false),
    };
    const std::array<size_t, 3> slice_bytes{bytes_per_proj, bytes_per_proj, bytes_per_proj};

    topology verify_topo;
    verify_topo.add(input_layout("p0", slot_layout));
    verify_topo.add(input_layout("p1", slot_layout));
    verify_topo.add(input_layout("p2", slot_layout));
    verify_topo.add(eltwise("sum01", input_info("p0"), input_info("p1"), eltwise_mode::sum));
    verify_topo.add(eltwise("sum012", input_info("sum01"), input_info("p2"), eltwise_mode::sum));
    auto verify_prog = program::build_program(engine, verify_topo, cfg);
    network verify_net(verify_prog, compute_stream, uint16_t{0});
    verify_net.set_input_data("p0", weight_slots[0]);
    verify_net.set_input_data("p1", weight_slots[1]);
    verify_net.set_input_data("p2", weight_slots[2]);

    ParallelWeightReader reader(bin_path);
    UsmHostStagingPool staging_pool;
    staging_pool.init(engine, 3U * bytes_per_proj, 2U);
    std::mutex copy_mutex;
    LRUCache cache(1U);

    event::ptr last_read_ev = nullptr;
    for (size_t r = 0U; r < rounds; ++r) {
        const size_t exp_id = r % num_experts;
        const uint64_t step = static_cast<uint64_t>(r + 1U);
        std::vector<size_t> slot_map;
        auto items = cache.try_acquire_batch_for_exec({static_cast<uint32_t>(exp_id)}, step, slot_map);
        ASSERT_TRUE(items.has_value());
        ASSERT_EQ(items->size(), 1U);

        std::vector<event::ptr> wait_evs;
        if ((*items)[0].status == ExecAcquireStatus::NEED_URGENT_LOAD) {
            auto write_ev = load_single_expert_weights_async(*async_copy.stream,
                                                             copy_mutex,
                                                             staging_pool,
                                                             reader,
                                                             weight_slots,
                                                             slice_bytes,
                                                             offsets,
                                                             exp_id,
                                                             0U,
                                                             (*items)[0].evict_fences,
                                                             cache);
            if (write_ev != nullptr) {
                wait_evs.push_back(write_ev);
            }
        } else if ((*items)[0].write_ready_event != nullptr) {
            wait_evs.push_back((*items)[0].write_ready_event);
        }

        if (!wait_evs.empty()) {
            compute_stream->enqueue_barrier(wait_evs);
        }

        auto outputs = verify_net.execute({});
        auto out_ev = outputs.at("sum012").get_event();
        auto out_mem = outputs.at("sum012").get_memory();
        if (out_ev == nullptr) {
            out_ev = compute_stream->enqueue_marker({});
        }
        last_read_ev = out_ev;
        cache.release_pins({0U}, last_read_ev);
        compute_stream->flush();

        // Check result asynchronously after scheduling next round's barriers, or read back on host:
        mem_lock<ov::float16, mem_lock_type::read> ptr(out_mem, *compute_stream);
        const float expected = static_cast<float>((exp_id * 10U) + 1U) + static_cast<float>((exp_id * 10U) + 2U) + static_cast<float>((exp_id * 10U) + 3U);
        ASSERT_EQ(static_cast<float>(ptr[0]), expected) << "Round " << r;
        ASSERT_EQ(static_cast<float>(ptr[elems_per_proj - 1U]), expected) << "Round " << r;
    }

    compute_stream->finish();
    async_copy.stream->finish();
    cache.clear_events();
    staging_pool.clear();
}

namespace {

struct ChainedMoeNetworkSpec {
    size_t num_layers = 3U;
    size_t hidden = 128U;
    size_t num_experts = 6U;
    size_t top_k = 2U;
    bool is_u4 = true;
    bool has_shared = false;
    bool has_rms = true;
    MoERouterFused::RoutingType routing_type = MoERouterFused::RoutingType::SOFTMAX;
};

struct ChainedMoeAssets {
    std::vector<std::filesystem::path> weight_files;
    ~ChainedMoeAssets() {
        for (const auto& p : weight_files) {
            if (!p.empty()) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    }
};

float test_routed_scale(size_t layer, size_t expert, bool has_rms) {
    const float base = has_rms ? 0.008F : 0.002F;
    return static_cast<float>(ov::float16(base * (1.0F + (0.15F * static_cast<float>(expert)) + (0.05F * static_cast<float>(layer)))));
}

uint8_t test_routed_zp(size_t expert) {
    return static_cast<uint8_t>(expert % 2U);
}

uint8_t test_routed_weight(size_t layer, size_t expert, size_t proj) {
    return static_cast<uint8_t>(((expert + proj + layer + 1U) % 7U) + 1U);
}

topology build_chained_moe_topology(engine& engine, stream& stream, const ChainedMoeNetworkSpec& spec, size_t capacity, ChainedMoeAssets& assets) {
    const auto weight_dt = spec.is_u4 ? data_types::u4 : data_types::u8;
    const auto pack_byte = [is_u4 = spec.is_u4](uint8_t val) -> uint8_t {
        if (is_u4) {
            return static_cast<uint8_t>((val & 0x0FU) | ((val & 0x0FU) << 4U));
        }
        return val;
    };

    topology topo;
    topo.add(input_layout("hidden_in", layout{ov::PartialShape{-1, -1, static_cast<int64_t>(spec.hidden)}, data_types::f16, format::bfyx}));

    std::string cur_act = "hidden_in";
    for (size_t l = 0U; l < spec.num_layers; ++l) {
        const std::string pfx = "l" + std::to_string(l) + "_";

        // 1. Optional RMS normalization
        std::string moe_in = cur_act;
        std::vector<float> gamma_f32(spec.hidden, 1.0F);
        if (spec.has_rms) {
            std::vector<ov::float16> gamma_f16(spec.hidden);
            for (size_t h = 0U; h < spec.hidden; ++h) {
                const float g = 0.9F + (0.02F * static_cast<float>((h + l) % 8U));
                gamma_f16[h] = ov::float16(g);
                gamma_f32[h] = static_cast<float>(gamma_f16[h]);
            }
            auto gamma_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, static_cast<int64_t>(spec.hidden)}, data_types::f16, format::bfyx});
            set_values(gamma_mem, gamma_f16);
            topo.add(data(pfx + "rms_gamma", gamma_mem));
            topo.add(rms(pfx + "rms", input_info(cur_act), input_info(pfx + "rms_gamma"), 1e-5F, -1));
            moe_in = pfx + "rms";
        }

        // 2. Router gate projection: assign each expert `e` strong positive weights on feature slice `[e*8 .. e*8+7]`
        //    so input activations with a peak at `target_e * 8` deterministically route to `{target_e, (target_e+1)%E}`
        //    across all layers while keeping cross-layer residual drift small (high LES prediction hit rate!).
        std::vector<ov::float16> gate_nk(spec.num_experts * spec.hidden, ov::float16(0.0F));
        for (size_t e = 0U; e < spec.num_experts; ++e) {
            const size_t base_h = ((e * 8U) + (l * 2U)) % (spec.hidden - 8U);
            for (size_t k = 0U; k < 6U; ++k) {
                gate_nk[(e * spec.hidden) + base_h + k] = ov::float16(1.5F);
            }
        }
        auto gate_mem = engine.allocate_memory(
            layout{ov::PartialShape{static_cast<int64_t>(spec.num_experts), static_cast<int64_t>(spec.hidden)}, data_types::f16, format::bfyx});
        set_values(gate_mem, gate_nk);
        topo.add(data(pfx + "gate_w", gate_mem));
        topo.add(fully_connected(pfx + "gate_fc", input_info(moe_in), pfx + "gate_w", "", data_types::f16, 3U, 2U, true));

        // 3. MoERouterFused
        MoERouterFused::Config router_cfg{};
        router_cfg.num_expert = spec.num_experts;
        router_cfg.top_k = spec.top_k;
        router_cfg.routing_type = spec.routing_type;
        std::vector<input_info> router_inputs{input_info(pfx + "gate_fc")};
        std::vector<float> bias_f32;
        if (spec.routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS) {
            std::vector<ov::float16> bias_f16(spec.num_experts);
            bias_f32.resize(spec.num_experts);
            for (size_t e = 0U; e < spec.num_experts; ++e) {
                bias_f16[e] = ov::float16(0.02F * static_cast<float>(e));
                bias_f32[e] = static_cast<float>(bias_f16[e]);
            }
            auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(spec.num_experts)}, data_types::f16, format::bfyx});
            set_values(bias_mem, bias_f16);
            auto eps_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, 1, 1}, data_types::f16, format::bfyx});
            set_values(eps_mem, {ov::float16(1e-6F)});
            topo.add(data(pfx + "r_bias", bias_mem));
            topo.add(data(pfx + "r_eps", eps_mem));
            router_inputs.emplace_back(pfx + "r_bias");
            router_inputs.emplace_back(pfx + "r_eps");
        }
        topo.add(moe_router_fused(pfx + "router", router_inputs, router_cfg));

        // 4. Routed & optional shared expert weights
        std::filesystem::path layer_bin_path;
        std::ofstream layer_ofs;
        if (capacity > 0U) {
            layer_bin_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_les_l" + std::to_string(l) + ".bin");
            assets.weight_files.push_back(layer_bin_path);
            layer_ofs.open(layer_bin_path, std::ios::binary | std::ios::trunc);
            OPENVINO_ASSERT(layer_ofs.is_open());
        }

        std::vector<size_t> offsets(moe_3gemm_fused_compressed::serialized_weight_offset_count, 0U);
        size_t file_offset = 0U;
        std::vector<input_info> moe_inputs{
            input_info(moe_in),
            input_info(pfx + "router", 0),
            input_info(pfx + "router", 1),
        };

        const size_t parts = spec.has_shared ? 2U : 1U;
        for (size_t part = 0U; part < parts; ++part) {
            const bool routed = (part == 0U);
            const size_t count = routed ? spec.num_experts : 1U;
            for (size_t proj = 0U; proj < 3U; ++proj) {
                for (size_t kind = 0U; kind < 3U; ++kind) {
                    const auto dt = (kind == 1U) ? data_types::f16 : weight_dt;
                    const ov::Shape shape = (kind == 0U) ? ov::Shape{count, spec.hidden, 1U, spec.hidden} : ov::Shape{count, spec.hidden, 1U};
                    const layout full_layout{shape, dt, format::bfyx};
                    auto full = engine.allocate_memory(full_layout);
                    if (kind == 1U) {
                        std::vector<ov::float16> scales(count * spec.hidden);
                        for (size_t e = 0U; e < count; ++e) {
                            const float sc = routed ? test_routed_scale(l, e, spec.has_rms) : 0.005F;
                            std::fill_n(scales.begin() + static_cast<std::ptrdiff_t>(e * spec.hidden), spec.hidden, ov::float16(sc));
                        }
                        set_values(full, scales);
                    } else {
                        std::vector<uint8_t> bytes(full_layout.bytes_count(), 0U);
                        const size_t expert_bytes = bytes.size() / count;
                        for (size_t e = 0U; e < count; ++e) {
                            uint8_t raw_val = 0U;
                            if (kind == 0U) {
                                raw_val = routed ? test_routed_weight(l, e, proj) : 2U;
                            } else {
                                raw_val = routed ? test_routed_zp(e) : 0U;
                            }
                            std::fill_n(bytes.begin() + static_cast<std::ptrdiff_t>(e * expert_bytes), expert_bytes, pack_byte(raw_val));
                        }
                        set_values(full, bytes);
                    }
                    stream.finish();

                    const std::string w_name = pfx + "w_" + std::to_string(part) + "_" + std::to_string(proj) + "_" + std::to_string(kind);
                    if (routed && kind == 0U && capacity > 0U) {
                        offsets[proj] = file_offset;
                        mem_lock<uint8_t, mem_lock_type::read> lock_bytes(full, stream);
                        layer_ofs.write(reinterpret_cast<const char*>(lock_bytes.data()), static_cast<std::streamsize>(full_layout.bytes_count()));
                        OPENVINO_ASSERT(layer_ofs.good());
                        file_offset += full_layout.bytes_count();

                        auto slot_shape = shape;
                        slot_shape[0] = capacity;
                        auto slot_mem = engine.allocate_memory(layout{slot_shape, dt, format::bfyx}, engine.get_preferred_memory_allocation_type(), false);
                        topo.add(data(w_name, engine.reinterpret_buffer(*slot_mem, full_layout), true));
                    } else {
                        topo.add(data(w_name, full));
                    }
                    moe_inputs.emplace_back(w_name);
                }
            }
        }
        if (capacity > 0U) {
            layer_ofs.close();
            OPENVINO_ASSERT(!layer_ofs.fail());
        }
        if (spec.has_shared) {
            auto s_gate = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(spec.hidden)}, data_types::f16, format::bfyx});
            set_values(s_gate, std::vector<ov::float16>(spec.hidden, ov::float16(0.0F)));
            topo.add(data(pfx + "shared_scalar", s_gate));
            moe_inputs.emplace_back(pfx + "shared_scalar");
        }

        MOECompressed::Config moe_cfg{};
        moe_cfg.hidden_size = spec.hidden;
        moe_cfg.inter_size = spec.hidden;
        moe_cfg.num_expert = spec.num_experts;
        moe_cfg.top_k = spec.top_k;
        moe_cfg.group_size = spec.hidden;
        moe_cfg.num_shared_expert = spec.has_shared ? 1U : 0U;
        moe_cfg.has_zp = true;
        moe_cfg.out_type = data_types::f16;

        moe_les_router_desc les_desc{};
        if (capacity > 0U) {
            les_desc.routing_type =
                (spec.routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS) ? moe_les_routing_type::sigmoid_bias : moe_les_routing_type::softmax;
            les_desc.has_rms = spec.has_rms;
            les_desc.rms_eps = 1e-5F;
            if (spec.has_rms) {
                les_desc.rms_gamma = gamma_f32;
            }
            les_desc.gate_weights_nk = gate_nk;
            les_desc.routing_bias = bias_f32;
        }

        topo.add(moe_3gemm_fused_compressed(pfx + "moe",
                                            moe_inputs,
                                            moe_cfg,
                                            capacity > 0U ? offsets : std::vector<size_t>{},
                                            capacity > 0U ? layer_bin_path : std::filesystem::path{},
                                            capacity,
                                            les_desc));
        topo.add(eltwise(pfx + "res_add", input_info(cur_act), input_info(pfx + "moe"), eltwise_mode::sum));
        cur_act = pfx + "res_add";
    }

    topo.add(reorder("final_out", input_info(cur_act), format::bfyx, data_types::f16));
    stream.finish();
    return topo;
}

memory::ptr make_peaked_hidden_input(engine& engine, stream& stream, size_t tokens, size_t hidden, size_t num_experts, size_t step_seed) {
    std::vector<ov::float16> vals(tokens * hidden, ov::float16(0.05F));
    for (size_t t = 0U; t < tokens; ++t) {
        const size_t e_a = (step_seed + t) % num_experts;
        const size_t e_b = (step_seed + t + 1U) % num_experts;
        const size_t base_a = (e_a * 8U) % (hidden - 8U);
        const size_t base_b = (e_b * 8U) % (hidden - 8U);
        for (size_t k = 0U; k < 8U; ++k) {
            vals[(t * hidden) + base_a + k] = ov::float16(1.2F);
            vals[(t * hidden) + base_b + k] = ov::float16(0.9F);
        }
    }
    auto mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(tokens), static_cast<int64_t>(hidden)}, data_types::f16, format::bfyx});
    set_values(mem, vals);
    stream.finish();
    return mem;
}

void run_step_and_compare(network& test_net, network& ref_net, const memory::ptr& input_mem, float tol) {
    test_net.set_input_data("hidden_in", input_mem);
    ref_net.set_input_data("hidden_in", input_mem);

    auto test_out = test_net.execute().at("final_out").get_memory();
    auto ref_out = ref_net.execute().at("final_out").get_memory();

    mem_lock<ov::float16, mem_lock_type::read> test_ptr(test_out, test_net.get_stream());
    mem_lock<ov::float16, mem_lock_type::read> ref_ptr(ref_out, ref_net.get_stream());
    ASSERT_EQ(test_out->count(), ref_out->count());
    for (size_t i = 0U; i < ref_out->count(); ++i) {
        const float actual = static_cast<float>(test_ptr[i]);
        const float expected = static_cast<float>(ref_ptr[i]);
        ASSERT_NEAR(actual, expected, (std::abs(expected) * 0.02F) + tol) << "Mismatch at index " << i;
    }
}

}  // namespace

// 6. Verify dynamic token-count transitions (tokens = 1 -> 4 -> 33 -> 1) and capacity < top_k
//    fallback synchronize scale/zp parameters and quiesce LES cleanly without corruption.
TEST(moe_offload_les_test, decode_to_chunked_gemv_and_prefill_transition_syncs_params) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    auto& stream = get_test_stream();

    ChainedMoeNetworkSpec spec;
    spec.num_layers = 2U;
    spec.hidden = 128U;
    spec.num_experts = 6U;
    spec.top_k = 2U;
    spec.is_u4 = true;
    spec.has_shared = true;
    spec.has_rms = true;

    ChainedMoeAssets assets;
    {
        auto cfg_les = get_test_default_config(engine);
        cfg_les.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_les.set_property(ov::intel_gpu::moe_offload_les(true));
        cfg_les.set_property(ov::intel_gpu::moe_offload_les_threads(2));

        auto cfg_ref = get_test_default_config(engine);
        cfg_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        network les_net(engine, build_chained_moe_topology(engine, stream, spec, /*capacity=*/3U, assets), cfg_les);
        network ref_net(engine, build_chained_moe_topology(engine, stream, spec, /*capacity=*/0U, assets), cfg_ref);
        // Coordinator is lazily initialized on first single-token decode step (zero overhead for pure prefill).
        EXPECT_EQ(les_net.get_moe_offload_coordinator(), nullptr);

        // Phase A: Single-token LES decode (5 steps rotating across all 6 experts)
        for (size_t step = 0U; step < 5U; ++step) {
            SCOPED_TRACE("decode_phase_a_step_" + std::to_string(step));
            auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, step * 2U);
            run_step_and_compare(les_net, ref_net, in_mem, 0.01F);
        }
        ASSERT_NE(les_net.get_moe_offload_coordinator(), nullptr);

        // Phase B: Multi-token batched GEMV (tokens = 4, exceeds capacity = 3 -> triggers sync quiesce + fallback)
        {
            SCOPED_TRACE("chunked_gemv_tokens_4");
            auto in_mem = make_peaked_hidden_input(engine, stream, 4U, spec.hidden, spec.num_experts, 1U);
            run_step_and_compare(les_net, ref_net, in_mem, 0.015F);
        }

        // Phase C: Prefill grouped GEMM (tokens = 33 -> triggers sync prefill path)
        {
            SCOPED_TRACE("prefill_tokens_33");
            auto in_mem = make_peaked_hidden_input(engine, stream, 33U, spec.hidden, spec.num_experts, 3U);
            run_step_and_compare(les_net, ref_net, in_mem, 0.02F);
        }

        // Phase D: Transition back to single-token LES decode (verifies invalidated params_synced are re-synced!)
        for (size_t step = 0U; step < 5U; ++step) {
            SCOPED_TRACE("decode_phase_d_step_" + std::to_string(step));
            auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, (step * 2U) + 1U);
            run_step_and_compare(les_net, ref_net, in_mem, 0.01F);
        }

        // Also verify capacity = 1 < top_k (2) gracefully degrades to per-expert loop and matches resident baseline.
        network tiny_cap_net(engine, build_chained_moe_topology(engine, stream, spec, /*capacity=*/1U, assets), cfg_les);
        for (size_t step = 0U; step < 3U; ++step) {
            SCOPED_TRACE("tiny_capacity_step_" + std::to_string(step));
            auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, step * 2U);
            run_step_and_compare(tiny_cap_net, ref_net, in_mem, 0.015F);
        }
    }
}

// 7. Verify multi-layer chained decode with LES matches resident baseline across u4/u8, SOFTMAX/SIGMOID_BIAS,
//    in-order & out-of-order queues, records les_prefetch_hits > 0 via C++ LesStats API, and survives
//    cldnn::program BinaryOutputBuffer/BinaryInputBuffer round-trip while enforcing single-stream execution.
TEST(moe_offload_les_test, multi_layer_decode_les_matches_resident_and_records_prefetch_hits) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    auto& stream = get_test_stream();

    // Case A: 4-layer u4 + SOFTMAX + RMS + shared_expert chained decode -> must record prefetch_hits > 0
    {
        ChainedMoeNetworkSpec spec;
        spec.num_layers = 4U;
        spec.hidden = 128U;
        spec.num_experts = 6U;
        spec.top_k = 2U;
        spec.is_u4 = true;
        spec.has_shared = true;
        spec.has_rms = true;
        spec.routing_type = MoERouterFused::RoutingType::SOFTMAX;

        ChainedMoeAssets assets;
        {
            auto cfg_les = get_test_default_config(engine);
            cfg_les.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg_les.set_property(ov::intel_gpu::moe_offload_les(true));
            cfg_les.set_property(ov::intel_gpu::moe_offload_les_threads(2));
            cfg_les.set_property(ov::intel_gpu::moe_offload_les_lookahead_depth(2));

            auto cfg_ref = get_test_default_config(engine);
            cfg_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

            auto les_topo = build_chained_moe_topology(engine, stream, spec, /*capacity=*/2U, assets);
            auto ref_topo = build_chained_moe_topology(engine, stream, spec, /*capacity=*/0U, assets);

            network les_net(engine, les_topo, cfg_les);
            network ref_net(engine, ref_topo, cfg_ref);
            EXPECT_EQ(les_net.get_moe_offload_coordinator(), nullptr);

            for (size_t step = 0U; step < 12U; ++step) {
                SCOPED_TRACE("case_a_step_" + std::to_string(step));
                auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, step * 2U);
                run_step_and_compare(les_net, ref_net, in_mem, 0.01F);
            }

            auto coord = les_net.get_moe_offload_coordinator();
            ASSERT_NE(coord, nullptr);
            EXPECT_GT(coord->stats().predictions.load(), 0U);
            EXPECT_GT(coord->stats().prefetch_submitted.load(), 0U);
            EXPECT_GT(coord->stats().prefetch_hits.load(), 0U);

            // Case B: Blob export/import round-trip of the 4-layer OTD program + single-stream enforcement
            auto blob_topo = build_chained_moe_topology(engine, stream, spec, /*capacity=*/2U, assets);
            membuf blob_buf;
            {
                std::ostream out_mem(&blob_buf);
                BinaryOutputBuffer ob(out_mem);
                ob.set_stream(&stream);
                program::build_program(engine, blob_topo, cfg_les)->save(ob);
            }
            std::shared_ptr<program> imported_prog;
            {
                std::istream in_mem(&blob_buf);
                BinaryInputBuffer ib(in_mem, engine);
                imported_prog = std::make_shared<program>(engine, cfg_les);
                imported_prog->load(ib);
            }

            network imported_net1(imported_prog, 0U);
            for (size_t step = 0U; step < 8U; ++step) {
                SCOPED_TRACE("imported_step_" + std::to_string(step));
                auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, step * 2U);
                run_step_and_compare(imported_net1, ref_net, in_mem, 0.01F);
            }
            ASSERT_NE(imported_net1.get_moe_offload_coordinator(), nullptr);
            EXPECT_GT(imported_net1.get_moe_offload_coordinator()->stats().predictions.load(), 0U);
            EXPECT_GT(imported_net1.get_moe_offload_coordinator()->stats().prefetch_hits.load(), 0U);

            // Second network constructed from the same imported program must be rejected cleanly.
            OV_EXPECT_THROW(
                {
                    network imported_net2(imported_prog, 1U);
                    auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, 0U);
                    imported_net2.set_input_data("hidden_in", in_mem);
                    imported_net2.execute();
                },
                ov::Exception,
                ::testing::HasSubstr("supports a single stream only"));
        }
    }

    // Case C: 3-layer u8 + SIGMOID_BIAS + out_of_order queue execution
    {
        ChainedMoeNetworkSpec spec;
        spec.num_layers = 3U;
        spec.hidden = 128U;
        spec.num_experts = 6U;
        spec.top_k = 2U;
        spec.is_u4 = false;
        spec.has_shared = false;
        spec.has_rms = false;
        spec.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;

        ChainedMoeAssets assets;
        {
            auto cfg_ooo = get_test_default_config(engine);
            cfg_ooo.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg_ooo.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
            cfg_ooo.set_property(ov::intel_gpu::moe_offload_les(true));
            cfg_ooo.set_property(ov::intel_gpu::moe_offload_les_threads(2));

            auto cfg_ref = get_test_default_config(engine);
            cfg_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

            network ooo_net(engine, build_chained_moe_topology(engine, stream, spec, /*capacity=*/2U, assets), cfg_ooo);
            network ref_net(engine, build_chained_moe_topology(engine, stream, spec, /*capacity=*/0U, assets), cfg_ref);

            for (size_t step = 0U; step < 8U; ++step) {
                SCOPED_TRACE("ooo_sigmoid_step_" + std::to_string(step));
                auto in_mem = make_peaked_hidden_input(engine, stream, 1U, spec.hidden, spec.num_experts, step * 2U);
                run_step_and_compare(ooo_net, ref_net, in_mem, 0.015F);
            }
            ASSERT_NE(ooo_net.get_moe_offload_coordinator(), nullptr);
            EXPECT_GT(ooo_net.get_moe_offload_coordinator()->stats().predictions.load(), 0U);
        }
    }
}
