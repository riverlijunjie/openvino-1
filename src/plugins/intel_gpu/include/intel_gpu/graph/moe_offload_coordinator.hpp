// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <cstdint>

namespace cldnn {

/// @brief Always-on lightweight atomic counters for MoE Lookahead Expert Scheduling (LES).
struct LesStats {
    std::atomic<uint64_t> predictions{0U};
    std::atomic<uint64_t> prefetch_submitted{0U};
    std::atomic<uint64_t> prefetch_hits{0U};
    std::atomic<uint64_t> inflight_hits{0U};
    std::atomic<uint64_t> urgent_loads{0U};
    std::atomic<uint64_t> stale_dropped{0U};
    std::atomic<bool> uses_bcs_dma{false};
};

/// @brief Backend-neutral lifecycle and synchronization interface for per-network MoE offload coordination.
struct IMoeOffloadCoordinator {
    virtual ~IMoeOffloadCoordinator() = default;
    virtual void shutdown() = 0;
    virtual uint64_t quiesce_for_sync_exec() = 0;
    virtual const LesStats& stats() const noexcept = 0;
};

}  // namespace cldnn
