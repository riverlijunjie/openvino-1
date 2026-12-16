// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sealkv_shadow.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "openvino/core/except.hpp"

namespace ov::intel_gpu::ocl::sealkv {

namespace {

using ov::intel_gpu::op::kSealKVPageTokens;
using ov::intel_gpu::op::kSealKVPoolMaxSlots;
using ov::intel_gpu::op::kSealKVSinkPages;
using ov::intel_gpu::op::sealkv_sealed_pages;

const BlockEntry kUnknown{};

size_t ceil_pages(size_t n) {
    return (n + kSealKVPageTokens - 1) / kSealKVPageTokens;
}

}  // namespace

SealKVShadow::SealKVShadow(std::string name, size_t initial_slots) : m_name(std::move(name)), m_cap_slots(initial_slots) {
    for (size_t i = initial_slots; i > 0; i--) {
        m_free_slots.push_back(static_cast<int32_t>(i - 1));
    }
}

const BlockEntry& SealKVShadow::entry(int32_t blk) const {
    return blk >= 0 && static_cast<size_t>(blk) < m_blocks.size() ? m_blocks[blk] : kUnknown;
}

size_t SealKVShadow::used_slots() const {
    return m_cap_slots - m_free_slots.size();
}

StepPlan SealKVShadow::plan(const StepInput& in) const {
    auto fail = [this](const char* id, const std::string& what, const char* hint) {
        std::stringstream ss;
        ss << "[GPU][SealKV] " << m_name << ": " << id << ": " << what;
        if (hint != nullptr && hint[0] != '\0') {
            ss << ". Hint: " << hint;
        }
        OPENVINO_THROW(ss.str());
    };
    const char* hint_prefix = "disable prefix caching (scheduler_config enable_prefix_caching=false) and drive the cache from a single InferRequest";
    const char* hint_cow = "beam search, n>1 sampling (copy-on-write) and prefix caching are not supported with SealKV";

    StepPlan plan;
    plan.step = m_step + 1;
    const size_t S = in.num_seqs;
    const auto* past = in.past_lens;
    const auto* sb = in.subsequence_begins;
    const auto* bi = in.block_indices;
    const auto* bib = in.block_indices_begins;

    // Stage 0: input consistency, before any block_indices element is read (E8 / E9).
    if (S == 0) {
        fail("E8", "no sequences in the step", "");
    }
    if (sb[0] != 0 || static_cast<size_t>(sb[S]) != in.num_tokens) {
        fail("E8", "subsequence_begins must start at 0 and end at the query token count " + std::to_string(in.num_tokens), "");
    }
    std::vector<size_t> n_of(S), np_of(S);
    for (size_t s = 0; s < S; s++) {
        if (past[s] < 0 || sb[s + 1] <= sb[s]) {
            fail("E8",
                 "sequence " + std::to_string(s) + " has past_lens " + std::to_string(past[s]) + " and " + std::to_string(sb[s + 1] - sb[s]) + " query tokens",
                 "");
        }
        n_of[s] = static_cast<size_t>(past[s]) + static_cast<size_t>(sb[s + 1] - sb[s]);
        np_of[s] = ceil_pages(n_of[s]);
        if (bib[s] < 0 || bib[s + 1] < bib[s] || static_cast<size_t>(bib[s + 1]) > in.block_indices_len ||
            static_cast<size_t>(bib[s + 1] - bib[s]) < np_of[s]) {
            fail("E8", "block table of sequence " + std::to_string(s) + " is shorter than its " + std::to_string(np_of[s]) + " pages", "");
        }
    }
    // mark[blk] != 0: blk is in a block table of this step (read or written by a sequence).
    std::vector<uint32_t> mark(in.num_blocks, 0);
    {
        for (size_t s = 0; s < S; s++) {
            for (size_t p = 0; p < np_of[s]; p++) {
                const int32_t blk = bi[bib[s] + p];
                if (blk < 0 || static_cast<size_t>(blk) >= in.num_blocks) {
                    fail("E8",
                         "block id " + std::to_string(blk) + " of sequence " + std::to_string(s) + " is out of [0, " + std::to_string(in.num_blocks) + ")",
                         "");
                }
                if (mark[blk] == s + 1) {
                    fail("E9", "block id " + std::to_string(blk) + " repeats in the table of sequence " + std::to_string(s), "");
                }
                mark[blk] = static_cast<uint32_t>(s + 1);
            }
        }
    }

    auto& mod = plan.mod;
    auto view = [&](int32_t blk) -> const BlockEntry& {
        const auto it = mod.find(blk);
        return it != mod.end() ? it->second : entry(blk);
    };
    auto referenced = [&](int32_t blk) {
        return blk >= 0 && static_cast<size_t>(blk) < mark.size() && mark[blk] != 0;
    };
    std::vector<int32_t> free_now;
    std::unordered_map<int32_t, size_t> written_by;
    std::vector<int32_t> need_slot;  // block ids waiting for a slot
    std::vector<size_t> need_slot_task;
    std::unordered_set<int32_t> sealed_now;
    plan.generate = true;

    auto drop = [&](int32_t blk) {
        BlockEntry e = view(blk);
        if (e.st == BlockState::DENSE && e.slot >= 0) {
            free_now.push_back(e.slot);
        }
        mod[blk] = BlockEntry{};
    };

    for (size_t s = 0; s < S; s++) {
        const auto P = static_cast<size_t>(past[s]);
        const size_t N = n_of[s];
        const size_t np = np_of[s];
        const int32_t* tbl = bi + bib[s];
        const int32_t f = tbl[0];
        plan.max_n = std::max(plan.max_n, N);
        plan.generate = plan.generate && (N - P == 1);

        // History pages must be dense or sealed data written by this very sequence.
        const size_t hist_pages = ceil_pages(P);
        for (size_t p = 0; p < hist_pages; p++) {
            const int32_t blk = tbl[p];
            const auto& e = view(blk);
            const size_t need = std::min(kSealKVPageTokens, P - (kSealKVPageTokens * p));
            const std::string where = "sequence " + std::to_string(s) + " page " + std::to_string(p) + " (block " + std::to_string(blk) + ")";
            if (e.st == BlockState::UNKNOWN) {
                fail("E1", where + " was never written by this layer" + std::string(e.evicted ? " or was evicted by pool pressure" : ""), hint_prefix);
            }
            if (e.first != f || e.lbi != static_cast<int32_t>(p)) {
                fail("E2", where + " belongs to another sequence (first block " + std::to_string(e.first) + ", page " + std::to_string(e.lbi) + ")", hint_cow);
            }
            if (static_cast<size_t>(e.rows) < need) {
                fail("E3", where + " holds " + std::to_string(e.rows) + " rows, " + std::to_string(need) + " expected", "");
            }
        }

        // Entries of this owner that GenAI released (page >= np) or replaced by another physical block: their data is
        // never read again, return their slots now. Blocks in a table of this step (e.g. a concurrent sequence that
        // shares the first block and diverges later) stay.
        for (auto it = m_owner.lower_bound({f, 0}); it != m_owner.end() && it->first.first == f; ++it) {
            const int32_t lbi = it->first.second;
            const int32_t blk = it->second;
            const auto& e = view(blk);
            if (e.st == BlockState::UNKNOWN || e.first != f || e.lbi != lbi || referenced(blk)) {
                continue;
            }
            if (static_cast<size_t>(lbi) >= np || tbl[lbi] != blk) {
                drop(blk);
            }
        }

        const size_t seal_lo = kSealKVSinkPages + sealkv_sealed_pages(P);
        const size_t seal_hi = kSealKVSinkPages + sealkv_sealed_pages(N);
        for (size_t p = P / kSealKVPageTokens; p <= (N - 1) / kSealKVPageTokens; p++) {
            const int32_t blk = tbl[p];
            const size_t r0 = std::max(P, kSealKVPageTokens * p) - (kSealKVPageTokens * p);
            if (written_by.count(blk) != 0) {
                fail("E6",
                     "block " + std::to_string(blk) + " is written by sequences " + std::to_string(written_by[blk]) + " and " + std::to_string(s) +
                         " in one step",
                     hint_cow);
            }
            written_by[blk] = s;
            const bool seal_now = p >= seal_lo && p < seal_hi;
            BlockEntry e = view(blk);
            if (r0 == 0) {
                const int32_t old_slot = e.st == BlockState::DENSE ? e.slot : -1;
                e = BlockEntry{};
                e.st = BlockState::DENSE;
                e.first = f;
                e.lbi = static_cast<int32_t>(p);
                if (old_slot >= 0) {
                    if (seal_now) {
                        free_now.push_back(old_slot);
                    } else {
                        e.slot = old_slot;
                    }
                }
            } else {
                // A history page validated above.
                if (e.st == BlockState::SEALED) {
                    fail("E4",
                         "sequence " + std::to_string(s) + " rewrites row " + std::to_string(r0) + " of sealed page " + std::to_string(p) + " (block " +
                             std::to_string(blk) + ")",
                         "rollback into sealed pages (deep partial preemption) is not supported; reduce concurrency or enlarge the KV cache budget");
                }
            }
            // Rows from r0 on (including stale rows of a rolled back dense page) are rewritten by this step.
            e.rows = static_cast<uint8_t>(std::min(kSealKVPageTokens, N - (kSealKVPageTokens * p)));
            e.last_step = plan.step;
            e.evicted = false;
            mod[blk] = e;
            plan.writes.push_back({static_cast<uint32_t>(s), static_cast<uint32_t>(p), seal_now ? -1 : e.slot});
            if (!seal_now && e.slot < 0) {
                need_slot.push_back(blk);
                need_slot_task.push_back(plan.writes.size() - 1);
            }
        }

        for (size_t p = seal_lo; p < std::min(seal_hi, np); p++) {
            const int32_t blk = tbl[p];
            const auto& e = view(blk);
            if (e.st == BlockState::SEALED || sealed_now.count(blk) != 0) {
                continue;
            }
            const size_t from_slot = std::min(kSealKVPageTokens, P > (kSealKVPageTokens * p) ? P - (kSealKVPageTokens * p) : size_t{0});
            OPENVINO_ASSERT(from_slot == 0 || (e.st == BlockState::DENSE && e.slot >= 0), "[GPU][SealKV] ", m_name, ": page to seal has no dense rows");
            plan.seals.push_back({static_cast<uint32_t>(s), static_cast<uint32_t>(p), blk, from_slot > 0 ? e.slot : -1, static_cast<uint32_t>(from_slot)});
            sealed_now.insert(blk);
            // A history page sealed in this step keeps its entry (owner, slot) in the attention view; commit seals it.
            if (mod.find(blk) == mod.end()) {
                mod[blk] = entry(blk);
            }
        }

        for (uint32_t q = 0; q < static_cast<uint32_t>(N - P); q += kSealKVQueryTile) {
            plan.qtiles.push_back({static_cast<uint32_t>(s), q});
        }
    }

    // Slot allocation: slots released in this step, the free list, dense blocks no table of the step references (LRU),
    // then growth.
    std::vector<int32_t> free_list = m_free_slots;
    size_t cap = m_cap_slots;
    std::vector<int32_t> avail = free_now;
    std::reverse(avail.begin(), avail.end());
    auto take = [&]() -> int32_t {
        if (!avail.empty()) {
            const int32_t v = avail.back();
            avail.pop_back();
            return v;
        }
        if (!free_list.empty()) {
            const int32_t v = free_list.back();
            free_list.pop_back();
            return v;
        }
        return -1;
    };
    const size_t have = avail.size() + free_list.size();
    if (need_slot.size() > have) {
        std::vector<std::pair<uint32_t, int32_t>> victims;
        const size_t nb = std::max(m_blocks.size(), in.num_blocks);
        for (size_t blk = 0; blk < nb; blk++) {
            const auto& e = view(static_cast<int32_t>(blk));
            if (e.st == BlockState::DENSE && e.slot >= 0 && !referenced(static_cast<int32_t>(blk))) {
                victims.emplace_back(e.last_step, static_cast<int32_t>(blk));
            }
        }
        std::sort(victims.begin(), victims.end());
        size_t deficit = need_slot.size() - have;
        for (size_t i = 0; i < victims.size() && deficit > 0; i++, deficit--) {
            const int32_t blk = victims[i].second;
            avail.insert(avail.begin(), view(blk).slot);
            BlockEntry e{};
            e.evicted = true;
            mod[blk] = e;
        }
        if (deficit > 0) {
            const size_t new_cap = (cap + deficit + 7) / 8 * 8;
            if (new_cap > kSealKVPoolMaxSlots) {
                fail("E7",
                     "the dense pool needs " + std::to_string(new_cap) + " slots, more than " + std::to_string(kSealKVPoolMaxSlots),
                     "reduce the number of concurrent sequences (max_num_seqs)");
            }
            for (size_t i = new_cap; i > cap; i--) {
                free_list.insert(free_list.begin(), static_cast<int32_t>(i - 1));
            }
            // fresh slots are handed out in increasing order
            std::sort(free_list.begin(), free_list.end(), std::greater<int32_t>());
            cap = new_cap;
        }
    }
    for (size_t i = 0; i < need_slot.size(); i++) {
        const int32_t slot = take();
        OPENVINO_ASSERT(slot >= 0, "[GPU][SealKV] ", m_name, ": slot allocation failed");
        mod[need_slot[i]].slot = slot;
        plan.writes[need_slot_task[i]].slot = slot;
    }
    plan.cap_slots = cap;
    // Slots of pages sealed in this step are read by this step's attention / seal kernels: reusable from the next step.
    for (const auto& st : plan.seals) {
        if (st.slot >= 0) {
            free_list.push_back(st.slot);
        }
    }
    for (int32_t v : avail) {
        free_list.push_back(v);
    }
    plan.free_after = std::move(free_list);

    plan.target_slot_table.assign(std::max(in.num_blocks, m_blocks.size()), -1);
    for (size_t blk = 0; blk < m_blocks.size(); blk++) {
        if (m_blocks[blk].st == BlockState::DENSE) {
            plan.target_slot_table[blk] = m_blocks[blk].slot;
        }
    }
    for (const auto& [blk, e] : mod) {
        plan.target_slot_table[blk] = e.st == BlockState::DENSE ? e.slot : -1;
    }
    return plan;
}

void SealKVShadow::commit(StepPlan&& plan) {
    for (const auto& st : plan.seals) {
        auto& e = plan.mod[st.blk];
        e.st = BlockState::SEALED;
        e.slot = -1;
        e.rows = static_cast<uint8_t>(kSealKVPageTokens);
    }
    size_t max_blk = m_blocks.size();
    for (const auto& kv : plan.mod) {
        max_blk = std::max(max_blk, static_cast<size_t>(kv.first) + 1);
    }
    m_blocks.resize(max_blk);
    for (const auto& kv : plan.mod) {
        const auto& old = m_blocks[kv.first];
        if (old.st != BlockState::UNKNOWN) {
            const auto it = m_owner.find({old.first, old.lbi});
            if (it != m_owner.end() && it->second == kv.first) {
                m_owner.erase(it);
            }
        }
    }
    for (const auto& kv : plan.mod) {
        m_blocks[kv.first] = kv.second;
        if (kv.second.st != BlockState::UNKNOWN) {
            m_owner[{kv.second.first, kv.second.lbi}] = kv.first;
        }
    }
    m_free_slots = std::move(plan.free_after);
    m_cap_slots = plan.cap_slots;
    m_step = plan.step;
}

}  // namespace ov::intel_gpu::ocl::sealkv
