// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Host-only SealKV shadow table: per PagedAttention layer it tracks, for every cache block id, whether the block holds
// dense rotated rows in a dense-pool slot or sealed codes in its cache page, and who owns it. Each step it derives from
// the PagedAttention inputs the write / seal / query-tile work and the slot table the kernels read, and detects the
// scheduling patterns the format cannot serve (E1..E9). No cldnn memory or stream dependency (unit-testable).

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "intel_gpu/op/sealkv_layout.hpp"

namespace ov::intel_gpu::ocl::sealkv {

enum class BlockState : uint8_t { UNKNOWN = 0, DENSE = 1, SEALED = 2 };

struct BlockEntry {
    BlockState st = BlockState::UNKNOWN;
    bool evicted = false;  ///< dropped by pool pressure (only for the E1 message)
    uint8_t rows = 0;      ///< rows [0, rows) hold data of the owner
    int32_t slot = -1;     ///< dense-pool slot of a DENSE block
    int32_t first = -1;    ///< owner: first block id of the sequence
    int32_t lbi = -1;      ///< owner: logical page index in the sequence
    uint32_t last_step = 0;
};

/// One step of PagedAttention inputs (all host pointers, int32 as the primitive inputs).
struct StepInput {
    const int32_t* past_lens = nullptr;
    const int32_t* subsequence_begins = nullptr;  ///< num_seqs + 1
    size_t num_seqs = 0;
    size_t num_tokens = 0;  ///< query rows of the step
    const int32_t* block_indices = nullptr;
    size_t block_indices_len = 0;
    const int32_t* block_indices_begins = nullptr;  ///< num_seqs + 1
    size_t num_blocks = 0;                          ///< key_cache dim 0
};

struct WriteTask {
    uint32_t seq;
    uint32_t page;
    int32_t slot;  ///< -1: no pool row (page sealed in this step)
};

struct SealTask {
    uint32_t seq;
    uint32_t page;
    int32_t blk;
    int32_t slot;  ///< source slot of rows [0, rows_from_slot)
    uint32_t rows_from_slot;
};

struct QTileTask {
    uint32_t seq;
    uint32_t q_start;
};

constexpr uint32_t kSealKVQueryTile = 16;
constexpr size_t kSealKVInitialSlots = 24;

struct StepPlan {
    uint32_t step = 0;
    bool generate = false;  ///< every sequence has exactly one query token
    size_t max_n = 0;       ///< longest context of the step (past + new)
    std::vector<WriteTask> writes;
    std::vector<SealTask> seals;
    std::vector<QTileTask> qtiles;
    std::vector<int32_t> target_slot_table;  ///< per block id: slot of DENSE blocks in the attention view, else -1
    size_t cap_slots = 0;                    ///< pool capacity the plan needs

    // Applied by SealKVShadow::commit
    std::unordered_map<int32_t, BlockEntry> mod;
    std::vector<int32_t> free_after;  ///< free slot list after the step
};

class SealKVShadow {
public:
    explicit SealKVShadow(std::string name = "", size_t initial_slots = kSealKVInitialSlots);

    /// Validates the step and plans it without changing the shadow; throws "[GPU][SealKV] <name>: E<n> ..." on
    /// unsupported scheduling.
    [[nodiscard]] StepPlan plan(const StepInput& in) const;
    /// Makes a plan the new state (call once all of its work is enqueued).
    void commit(StepPlan&& plan);

    [[nodiscard]] const BlockEntry& entry(int32_t blk) const;
    [[nodiscard]] size_t cap_slots() const {
        return m_cap_slots;
    }
    [[nodiscard]] size_t used_slots() const;
    [[nodiscard]] uint32_t step() const {
        return m_step;
    }

private:
    std::string m_name;
    std::vector<BlockEntry> m_blocks;
    std::vector<int32_t> m_free_slots;
    std::map<std::pair<int32_t, int32_t>, int32_t> m_owner;  ///< (first, lbi) -> block id of the live holder
    size_t m_cap_slots = 0;
    uint32_t m_step = 0;
};

}  // namespace ov::intel_gpu::ocl::sealkv
