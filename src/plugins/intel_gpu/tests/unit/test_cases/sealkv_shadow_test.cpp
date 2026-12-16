// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Host-only SealKV tests: format constants, CPU reference, and the shadow-table planner (E1..E9 detection, pool).

#include "impls/ocl_v2/sealkv/sealkv_shadow.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bitset>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "sealkv_reference.hpp"

namespace {

using namespace ov::intel_gpu::op;
using ov::intel_gpu::ocl::sealkv::BlockState;
using ov::intel_gpu::ocl::sealkv::SealKVShadow;
using ov::intel_gpu::ocl::sealkv::StepInput;
using ov::intel_gpu::ocl::sealkv::StepPlan;

// ------------------------------------------------------------------------------------------------ format / reference

TEST(sealkv_format, codec_parse) {
    EXPECT_FALSE(parse_kv_cache_codec("NONE").enabled());
    EXPECT_EQ(parse_kv_cache_codec("SEALKV_K4V4").k_bits, 4);
    EXPECT_EQ(parse_kv_cache_codec("SEALKV_K4V2").v_bits, 2);
    EXPECT_EQ(parse_kv_cache_codec("SEALKV_K2V2").k_bits, 2);
    EXPECT_THROW(parse_kv_cache_codec("SEALKV_K3V3"), std::invalid_argument);
    EXPECT_TRUE(is_valid_kv_cache_codec("SEALKV_K4V2"));
    EXPECT_FALSE(is_valid_kv_cache_codec("u4"));
}

TEST(sealkv_format, cptc_codebook_golden_and_fingerprint) {
    EXPECT_EQ(sealkv_ref::generate_cptc_v64(), kSealKVCptcV64);
    std::array<int, 127> count{};
    for (uint32_t w = 0; w < 1024; w++) {
        count[sealkv_cptc_hash(w)]++;
    }
    for (size_t h = 0; h < 127; h++) {
        EXPECT_GT(count[h], 0) << h;
        EXPECT_EQ(count[h], count[126 - h]) << h;
    }
    std::set<float> distinct;
    double sum = 0;
    double sq = 0;
    float lo = 1e9F;
    float hi = -1e9F;
    for (uint32_t w = 0; w < 1024; w++) {
        const float v = sealkv_c10(w);
        distinct.insert(v);
        sum += v;
        sq += static_cast<double>(v) * v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        // E2M5 values are exact in f16 and BF16
        EXPECT_EQ(sealkv_ref::f16_round(v), v);
        EXPECT_EQ(sealkv_ref::bf16_to_f32(sealkv_ref::bf16_rne(v)), v);
    }
    const double mean = sum / 1024;
    EXPECT_NEAR(std::sqrt(sq / 1024 - mean * mean), 2.00076422, 1e-6);
    EXPECT_EQ(distinct.size(), 127u);
    EXPECT_FLOAT_EQ(lo, -6.75F);
    EXPECT_FLOAT_EQ(hi, 6.75F);
    EXPECT_FLOAT_EQ(sealkv_c10(0), -6.75F);
    EXPECT_FLOAT_EQ(sealkv_c10(1), -2.125F);
    EXPECT_FLOAT_EQ(sealkv_c10(2), 0.3125F);
    EXPECT_FLOAT_EQ(sealkv_c10(3), 2.75F);
}

TEST(sealkv_format, e2m5_round_trip) {
    for (int code = 1; code < 127; code++) {
        EXPECT_EQ(sealkv_ref::round_e2m5(sealkv_decode_e2m5(static_cast<uint8_t>(code))), code);
        EXPECT_EQ(sealkv_ref::round_e2m5(-sealkv_decode_e2m5(static_cast<uint8_t>(code))), code | 0x80);
    }
    EXPECT_TRUE(std::isnan(sealkv_decode_e2m5(0x7f)));
    EXPECT_FLOAT_EQ(sealkv_decode_e2m5(sealkv_ref::round_e2m5(100.0)), 7.75F);
}

TEST(sealkv_format, sign_mask_regenerates_and_is_balanced) {
    uint64_t st = 0;
    auto next = [&st]() {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    std::array<int, 128> a{};
    std::fill(a.begin(), a.begin() + 64, 1);
    for (size_t i = 127; i > 0; i--) {
        std::swap(a[i], a[next() % (i + 1)]);
    }
    size_t pop = 0;
    for (size_t c = 0; c < 128; c++) {
        EXPECT_EQ(sealkv_sign(c) < 0, a[c] == 1) << c;
        pop += a[c];
    }
    EXPECT_EQ(pop, 64u);
}

TEST(sealkv_format, rotation_is_orthogonal_and_inverts) {
    std::vector<std::array<float, 128>> cols(128);
    for (size_t c = 0; c < 128; c++) {
        cols[c].fill(0.0F);
        cols[c][c] = 1.0F;
        sealkv_ref::rotate(cols[c].data());
    }
    float worst = 0;
    for (size_t i = 0; i < 128; i++) {
        for (size_t j = 0; j < 128; j++) {
            double s = 0;
            for (size_t c = 0; c < 128; c++) {
                s += static_cast<double>(cols[i][c]) * cols[j][c];
            }
            worst = std::max(worst, static_cast<float>(std::fabs(s - (i == j ? 1.0 : 0.0))));
        }
    }
    EXPECT_LT(worst, 1e-6F);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0, 1);
    std::array<float, 128> x{};
    for (auto& v : x) {
        v = nd(rng);
    }
    auto y = x;
    sealkv_ref::rotate(y.data());
    sealkv_ref::unrotate(y.data());
    for (size_t c = 0; c < 128; c++) {
        EXPECT_NEAR(y[c], x[c], 1e-5F);
    }
}

TEST(sealkv_format, geometry_and_seal_schedule) {
    EXPECT_EQ(sealkv_page_bytes(4), 1152u);
    EXPECT_EQ(sealkv_page_bytes(2), 640u);
    EXPECT_EQ(sealkv_cache_rows(4) * kSealKVCacheRowBytes, sealkv_page_bytes(4));
    EXPECT_EQ(sealkv_cache_rows(2) * kSealKVCacheRowBytes, sealkv_page_bytes(2));
    EXPECT_EQ(sealkv_row_bytes(4), 64u);
    EXPECT_EQ(sealkv_row_bytes(2), 32u);
    EXPECT_EQ(sealkv_scale_offset(4), 1024u);
    EXPECT_EQ(sealkv_mean_offset(4), 1056u);
    EXPECT_EQ(sealkv_mean_scale_offset(2), 608u);
    EXPECT_EQ(sealkv_slot_halfs(8) * 2, 65536u);
    const std::vector<std::pair<size_t, size_t>> table = {{0, 0}, {239, 0}, {383, 0}, {384, 1}, {385, 1}, {399, 1}, {400, 2}, {401, 2}, {4096, 233}};
    for (const auto& [n, sp] : table) {
        EXPECT_EQ(sealkv_sealed_pages(n), sp) << n;
    }
}

TEST(sealkv_reference, window_decode_matches_symbol_formula) {
    std::mt19937 rng(11);
    for (size_t b : {2u, 3u, 4u}) {
        uint8_t sym[128];
        for (auto& s : sym) {
            s = static_cast<uint8_t>(rng() & ((1u << b) - 1));
        }
        const auto row = sealkv_ref::pack(sym, b);
        for (size_t d = 0; d < 128; d++) {
            auto xi = [&](size_t k) {
                return static_cast<uint32_t>(sym[(d + k) % 128]);
            };
            uint32_t expect = 0;
            if (b == 4) {
                expect = xi(0) + 16 * xi(1) + 256 * (xi(2) & 3);
            } else if (b == 2) {
                for (size_t i = 0; i < 5; i++) {
                    expect |= xi(i) << (2 * i);
                }
            } else {
                expect = xi(0) + 8 * xi(1) + 64 * xi(2) + 512 * (xi(3) & 1);
            }
            ASSERT_EQ(sealkv_ref::window(row.data(), d, b), expect) << "b=" << b << " d=" << d;
        }
    }
}

TEST(sealkv_reference, two_pass_encoder_is_closed_and_near_exact) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0F, 2.0F);
    for (size_t b : {4u, 2u}) {
        std::vector<double> ratios;
        for (int r = 0; r < 6; r++) {
            float z[128];
            for (auto& v : z) {
                v = sealkv_ref::f16_round(nd(rng));
            }
            float c2 = 0;
            float ce = 0;
            const auto row = sealkv_ref::encode_two_pass(z, b, &c2);
            sealkv_ref::encode_exact(z, b, &ce);
            // closed loop: decoding the packed row reproduces the path cost
            EXPECT_NEAR(sealkv_ref::distortion(z, row.data(), b), c2, 1e-3F * (1.0F + c2));
            EXPECT_GE(c2, ce * (1.0F - 1e-6F));
            ratios.push_back(c2 / ce);
        }
        std::sort(ratios.begin(), ratios.end());
        std::cout << "[SEALKV-STATS] two_pass_vs_exact b=" << b << " median_ratio=" << ratios[ratios.size() / 2] << " max_ratio=" << ratios.back() << std::endl;
        EXPECT_LE(ratios[ratios.size() / 2], 1.001) << "b=" << b;
    }
}

TEST(sealkv_reference, seal_page_record_and_reconstruction) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    for (size_t b : {4u, 2u}) {
        std::array<std::array<float, 128>, 16> x{};
        std::array<float, 128> offset{};
        for (auto& o : offset) {
            o = 3.0F * nd(rng);
        }
        for (auto& row : x) {
            for (size_t c = 0; c < 128; c++) {
                row[c] = sealkv_ref::f16_round(offset[c] + nd(rng));
            }
        }
        const auto pg = sealkv_ref::seal_page(x, b);
        double err = 0;
        double ref = 0;
        for (size_t r = 0; r < 16; r++) {
            const auto y = sealkv_ref::decode_row(pg, r);
            for (size_t c = 0; c < 128; c++) {
                ASSERT_LE(pg.mean_code[c], 15);
                ASSERT_TRUE(std::isfinite(y[c]));
                err += (y[c] - x[r][c]) * (y[c] - x[r][c]);
                ref += x[r][c] * x[r][c];
            }
        }
        // ~MSE of a b-bit trellis quantizer on the residual (offset removed by the mean record)
        EXPECT_LT(std::sqrt(err / ref), b == 4 ? 0.05 : 0.2) << "b=" << b;
    }
    // zero page / constant rows: no NaN, exact reconstruction of zeros
    std::array<std::array<float, 128>, 16> zero{};
    const auto pz = sealkv_ref::seal_page(zero, 4);
    EXPECT_EQ(pz.mean_scale, 0);
    const auto yz = sealkv_ref::decode_row(pz, 3);
    for (float v : yz) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_LT(std::fabs(v), 1e-10F);
    }
}

// ------------------------------------------------------------------------------------------------ shadow planner

struct Seq {
    int32_t past;
    int32_t q_len;
    std::vector<int32_t> blocks;
};

struct Step {
    std::vector<int32_t> past, sb, bi, bib;
    size_t tokens = 0;
    StepInput in(size_t num_blocks) const {
        StepInput i;
        i.past_lens = past.data();
        i.subsequence_begins = sb.data();
        i.num_seqs = past.size();
        i.num_tokens = tokens;
        i.block_indices = bi.data();
        i.block_indices_len = bi.size();
        i.block_indices_begins = bib.data();
        i.num_blocks = num_blocks;
        return i;
    }
};

Step make_step(const std::vector<Seq>& seqs) {
    Step st;
    st.sb.push_back(0);
    st.bib.push_back(0);
    for (const auto& s : seqs) {
        st.past.push_back(s.past);
        st.sb.push_back(st.sb.back() + s.q_len);
        st.bi.insert(st.bi.end(), s.blocks.begin(), s.blocks.end());
        st.bib.push_back(static_cast<int32_t>(st.bi.size()));
    }
    st.tokens = static_cast<size_t>(st.sb.back());
    return st;
}

std::vector<int32_t> range_blocks(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), first);
    return v;
}

size_t pages(size_t n) {
    return (n + 15) / 16;
}

constexpr size_t kBlocks = 4096;

StepPlan run(SealKVShadow& sh, const std::vector<Seq>& seqs) {
    const auto st = make_step(seqs);
    auto plan = sh.plan(st.in(kBlocks));
    auto copy = plan;
    sh.commit(std::move(plan));
    return copy;
}

void expect_error(const SealKVShadow& sh, const std::vector<Seq>& seqs, const std::string& id, size_t num_blocks = kBlocks) {
    const auto st = make_step(seqs);
    try {
        (void)sh.plan(st.in(num_blocks));
        FAIL() << "expected " << id;
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find(id + ":"), std::string::npos) << e.what();
    }
}

TEST(sealkv_shadow, prefill_then_decode_dense_budget_and_seal_sets) {
    SealKVShadow sh("pa");
    auto blocks = range_blocks(0, 80);
    auto p = run(sh, {{0, 1000, std::vector<int32_t>(blocks.begin(), blocks.begin() + pages(1000))}});
    // pages 8..46 sealed in the prefill step, no slot for them
    ASSERT_EQ(p.seals.size(), 39u);
    EXPECT_EQ(p.seals.front().page, 8u);
    EXPECT_EQ(p.seals.back().page, 46u);
    for (const auto& w : p.writes) {
        EXPECT_EQ(w.slot < 0, w.page >= 8 && w.page < 47) << w.page;
    }
    EXPECT_FALSE(p.generate);
    EXPECT_EQ(sh.used_slots(), 24u);
    EXPECT_EQ(sh.entry(20).st, BlockState::SEALED);
    EXPECT_EQ(sh.entry(50).st, BlockState::DENSE);
    for (int32_t n = 1000; n < 1040; n++) {
        auto q = run(sh, {{n, 1, std::vector<int32_t>(blocks.begin(), blocks.begin() + pages(n + 1))}});
        EXPECT_TRUE(q.generate);
        const size_t lo = 8 + sealkv_sealed_pages(n);
        const size_t hi = 8 + sealkv_sealed_pages(n + 1);
        ASSERT_EQ(q.seals.size(), hi - lo) << n;
        for (const auto& s : q.seals) {
            EXPECT_EQ(s.rows_from_slot, 16u);
            EXPECT_GE(s.slot, 0);
        }
        EXPECT_LE(sh.used_slots(), 24u) << n;
        EXPECT_EQ(sh.cap_slots(), 24u);
    }
}

TEST(sealkv_shadow, attention_view_keeps_slot_of_pages_sealed_in_the_step) {
    SealKVShadow sh("pa");
    auto blocks = range_blocks(0, 30);
    run(sh, {{0, 383, std::vector<int32_t>(blocks.begin(), blocks.begin() + 24)}});
    const int32_t slot8 = sh.entry(8).slot;
    ASSERT_GE(slot8, 0);
    auto p = run(sh, {{383, 1, std::vector<int32_t>(blocks.begin(), blocks.begin() + 24)}});
    ASSERT_EQ(p.seals.size(), 1u);
    EXPECT_EQ(p.target_slot_table[8], slot8);  // still read dense in this step
    EXPECT_EQ(sh.entry(8).st, BlockState::SEALED);
    auto q = run(sh, {{384, 1, std::vector<int32_t>(blocks.begin(), blocks.begin() + 25)}});
    EXPECT_EQ(q.target_slot_table[8], -1);
}

TEST(sealkv_shadow, e1_unknown_history_block) {
    SealKVShadow sh("pa");
    expect_error(sh, {{32, 1, range_blocks(0, 3)}}, "E1");
}

TEST(sealkv_shadow, e1_after_eviction_of_absent_sequence) {
    SealKVShadow sh("pa");
    run(sh, {{0, 300, range_blocks(0, pages(300))}});
    run(sh, {{0, 383, range_blocks(100, pages(383))}});  // A absent: its slots are evicted
    const auto st = make_step({{300, 1, range_blocks(0, pages(301))}});
    try {
        (void)sh.plan(st.in(kBlocks));
        FAIL() << "expected E1";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("evicted by pool pressure"), std::string::npos) << e.what();
    }
}

TEST(sealkv_shadow, e2_foreign_block_and_copy_on_write) {
    SealKVShadow sh("pa");
    run(sh, {{0, 20, {0, 1}}, {0, 20, {10, 11}}});
    // B references A's page 1 block (CoW / prefix sharing)
    expect_error(sh, {{20, 1, {0, 1}}, {20, 1, {10, 1}}}, "E2");
}

TEST(sealkv_shadow, e3_missing_rows) {
    SealKVShadow sh("pa");
    run(sh, {{0, 20, {0, 1}}});
    expect_error(sh, {{30, 1, {0, 1}}}, "E3");
}

TEST(sealkv_shadow, e4_rollback_into_sealed_page_is_transactional) {
    SealKVShadow sh("pa");
    auto blocks = range_blocks(0, pages(1000));
    run(sh, {{0, 1000, blocks}});
    const auto used = sh.used_slots();
    const auto step = sh.step();
    expect_error(sh, {{700, 1, std::vector<int32_t>(blocks.begin(), blocks.begin() + pages(701))}}, "E4");
    EXPECT_EQ(sh.used_slots(), used);
    EXPECT_EQ(sh.step(), step);
    run(sh, {{1000, 1, range_blocks(0, pages(1001))}});
}

TEST(sealkv_shadow, rollback_within_dense_window_truncates_and_frees) {
    SealKVShadow sh("pa");
    run(sh, {{0, 1000, range_blocks(0, pages(1000))}});
    EXPECT_EQ(sh.used_slots(), 24u);
    auto p = run(sh, {{900, 1, range_blocks(0, pages(901))}});
    EXPECT_TRUE(p.seals.empty());
    EXPECT_EQ(sh.entry(57).st, BlockState::UNKNOWN);  // released tail block
    EXPECT_EQ(sh.entry(56).rows, 901 - 56 * 16);
    EXPECT_EQ(sh.used_slots(), 24u - (pages(1000) - pages(901)));
}

TEST(sealkv_shadow, c2_partial_preemption_with_new_physical_blocks_frees_old_slots) {
    SealKVShadow sh("pa");
    run(sh, {{0, 300, range_blocks(0, pages(300))}});
    EXPECT_EQ(sh.used_slots(), 19u);
    auto blocks = range_blocks(0, 16);
    for (int32_t b : {100, 101, 102}) {
        blocks.push_back(b);
    }
    run(sh, {{256, 44, blocks}});
    EXPECT_EQ(sh.entry(17).st, BlockState::UNKNOWN);
    EXPECT_EQ(sh.entry(101).st, BlockState::DENSE);
    EXPECT_EQ(sh.used_slots(), 19u);
}

TEST(sealkv_shadow, dr05_same_first_block_reuse_sweeps_old_owner) {
    SealKVShadow sh("pa");
    run(sh, {{0, 1000, range_blocks(0, pages(1000))}});
    // B starts with A's first block, later pages on other physical blocks
    auto blocks = range_blocks(0, 47);
    for (int32_t b = 0; b < 28; b++) {
        blocks.push_back(200 + b);
    }
    ASSERT_EQ(blocks.size(), pages(1200));
    run(sh, {{0, 1200, blocks}});
    for (int32_t b = 47; b < 63; b++) {
        EXPECT_EQ(sh.entry(b).st, BlockState::UNKNOWN) << b;
    }
    EXPECT_EQ(sh.used_slots(), 23u);
    EXPECT_EQ(sh.cap_slots(), 24u);
}

TEST(sealkv_shadow, reset_page_sealed_in_step_releases_old_slot) {
    SealKVShadow sh("pa");
    run(sh, {{0, 300, range_blocks(0, pages(300))}});
    ASSERT_GE(sh.entry(10).slot, 0);
    // B (A absent) writes A's block 10 at its page 20, which is sealed within this prefill step
    auto blocks = range_blocks(1000, pages(1000));
    blocks[20] = 10;
    auto p = run(sh, {{0, 1000, blocks}});
    EXPECT_EQ(p.target_slot_table[10], -1);
    EXPECT_EQ(sh.entry(10).st, BlockState::SEALED);
    EXPECT_EQ(sh.entry(10).first, 1000);
}

TEST(sealkv_shadow, pool_growth_with_same_batch_scheduling) {
    SealKVShadow sh("pa");
    run(sh, {{0, 400, range_blocks(0, pages(500))}});
    EXPECT_EQ(sh.used_slots(), 23u);
    run(sh, {{400, 1, range_blocks(0, pages(500))}, {0, 500, range_blocks(100, pages(600))}});
    EXPECT_EQ(sh.cap_slots(), 48u);
    run(sh, {{401, 1, range_blocks(0, pages(500))}, {500, 1, range_blocks(100, pages(600))}, {0, 600, range_blocks(200, pages(600))}});
    EXPECT_EQ(sh.cap_slots(), 72u);
    EXPECT_EQ(sh.used_slots(), 72u);
}

TEST(sealkv_shadow, block_reuse_after_sequence_end_keeps_pool_stable) {
    SealKVShadow sh("pa");
    for (int it = 0; it < 5; it++) {
        run(sh, {{0, 1000, range_blocks(0, pages(1000))}});
        for (int32_t n = 1000; n < 1010; n++) {
            run(sh, {{n, 1, range_blocks(0, pages(n + 1))}});
        }
        EXPECT_EQ(sh.cap_slots(), 24u);
        EXPECT_LE(sh.used_slots(), 24u);
    }
}

TEST(sealkv_shadow, e6_two_sequences_write_one_block) {
    SealKVShadow sh("pa");
    expect_error(sh, {{0, 20, {0, 1}}, {0, 20, {5, 1}}}, "E6");
}

TEST(sealkv_shadow, e7_pool_limit) {
    SealKVShadow sh("pa");
    std::vector<Seq> seqs;
    for (int32_t s = 0; s < 33; s++) {
        seqs.push_back({0, 383, range_blocks(s * 24, 24)});
    }
    expect_error(sh, seqs, "E7");
}

TEST(sealkv_shadow, e8_inconsistent_inputs_before_block_reads) {
    SealKVShadow sh("pa");
    expect_error(sh, {}, "E8");
    expect_error(sh, {{0, 40, {0, 1}}}, "E8");              // table shorter than 3 pages
    expect_error(sh, {{0, 20, {0, 9999}}}, "E8");           // block id out of range
    expect_error(sh, {{0, 20, {0, 1}}, {0, 0, {}}}, "E8");  // empty subsequence (q_len = 0)
    expect_error(sh, {{-1, 1, {0}}}, "E8");                 // negative past
    {
        auto st = make_step({{0, 20, {0, 1}}});
        st.tokens = 21;  // subsequence_begins does not end at the query rows
        EXPECT_THROW((void)sh.plan(st.in(kBlocks)), ov::Exception);
    }
    {
        auto st = make_step({{0, 20, {0, 1}}});
        st.bib[1] = 5;  // beyond block_indices
        EXPECT_THROW((void)sh.plan(st.in(kBlocks)), ov::Exception);
    }
}

TEST(sealkv_shadow, e9_repeated_block_in_a_table) {
    SealKVShadow sh("pa");
    expect_error(sh, {{0, 40, {3, 4, 3}}}, "E9");
}

// Two live sequences with a shared first block (prefix caching) whose tables diverge afterwards: the owner sweep must not
// release the blocks the other sequence reads and writes in the same step.
TEST(sealkv_shadow, concurrent_sequences_sharing_first_block_keep_their_blocks) {
    for (bool b_first : {false, true}) {
        SealKVShadow sh("pa");
        run(sh, {{0, 40, {0, 1, 2}}});
        const Seq a{40, 1, {0, 1, 2}};
        const Seq b{32, 8, {0, 1, 5}};
        const auto p = b_first ? run(sh, {b, a}) : run(sh, {a, b});
        for (int32_t blk : {0, 1, 2, 5}) {
            EXPECT_EQ(sh.entry(blk).st, BlockState::DENSE) << blk;
            EXPECT_GE(sh.entry(blk).slot, 0) << blk;
            EXPECT_GE(p.target_slot_table[blk], 0) << blk;
        }
        EXPECT_EQ(sh.entry(2).rows, 9u);
        EXPECT_EQ(sh.entry(5).rows, 8u);
        for (const auto& w : p.writes) {
            EXPECT_GE(w.slot, 0);
        }
        EXPECT_EQ(sh.used_slots(), 4u);
        // both keep decoding from their own blocks
        const auto q = b_first ? run(sh, {{40, 1, {0, 1, 5}}, {41, 1, {0, 1, 2}}}) : run(sh, {{41, 1, {0, 1, 2}}, {40, 1, {0, 1, 5}}});
        EXPECT_TRUE(q.generate);
        EXPECT_EQ(sh.entry(2).rows, 10u);
        EXPECT_EQ(sh.entry(5).rows, 9u);
    }
}

// Pool pressure evicts the dense blocks of a sequence absent from the step; a later prefix hit on such a block ends in
// E1, never in a read of the slot that now belongs to another block.
TEST(sealkv_shadow, evicted_block_is_never_read_again_and_its_slot_is_not_shared) {
    SealKVShadow sh("pa");
    run(sh, {{0, 1000, range_blocks(0, pages(1000))}});
    std::vector<int32_t> dense_of_a;
    for (int32_t blk = 0; blk < static_cast<int32_t>(pages(1000)); blk++) {
        if (sh.entry(blk).st == BlockState::DENSE) {
            dense_of_a.push_back(blk);
        }
    }
    ASSERT_EQ(dense_of_a.size(), 24u);
    run(sh, {{0, 383, range_blocks(500, pages(383))}});  // B reuses all 24 slots, A is absent
    std::set<int32_t> slots;
    for (int32_t blk : dense_of_a) {
        EXPECT_EQ(sh.entry(blk).st, BlockState::UNKNOWN) << blk;
        EXPECT_TRUE(sh.entry(blk).evicted) << blk;
    }
    for (int32_t blk = 500; blk < 500 + static_cast<int32_t>(pages(383)); blk++) {
        ASSERT_EQ(sh.entry(blk).st, BlockState::DENSE) << blk;
        EXPECT_TRUE(slots.insert(sh.entry(blk).slot).second) << "slot of block " << blk << " is shared";
    }
    // new sequence with A's prefix: the sealed pages stay valid, the evicted dense sink pages are reported
    EXPECT_EQ(sh.entry(20).st, BlockState::SEALED);
    expect_error(sh, {{1000, 1, range_blocks(0, pages(1001))}}, "E1");
    expect_error(sh, {{16, 1, range_blocks(0, 2)}}, "E1");
}

}  // namespace
