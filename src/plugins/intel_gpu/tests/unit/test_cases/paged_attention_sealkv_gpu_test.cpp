// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// GPU tests of the SealKV PagedAttention implementation (ocl::paged_attention::sealkv) over multi-step GenAI-like
// schedules. Dense pages (sink and tail windows) are compared with the rotated f16 rows; pages sealed by the GPU are read
// back from the caches, checked against the CPU seal of the same rows (mean record, scales, trellis cost) and decoded into
// the reference of the next steps (sealkv_reference.hpp).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_attention.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/core.hpp"
#include "primitive_inst.h"
#include "sealkv_reference.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

constexpr size_t kD = 128;

bool sealkv_device_supported() {
    const auto& info = get_test_engine().get_device_info();
    return info.arch >= gpu_arch::xe2 && info.supports_intel_subgroups && info.supports_intel_subgroups_short;
}

struct SeqStep {
    int id;
    int32_t q_len;
    int32_t past = -1;  ///< -1: continue from the sequence length
};

struct SeqState {
    std::vector<int32_t> blocks;
    std::vector<std::array<float, kD>> k_rot;  ///< [pos * hkv + h]; decoded values once the page is sealed
    std::vector<std::array<float, kD>> v_rot;
    size_t sealed = 0;        ///< pages [8, 8 + sealed) are sealed on the GPU
    size_t materialized = 0;  ///< sealed pages already decoded into k_rot / v_rot
};

struct SealStats {
    size_t pages = 0;
    size_t rows = 0;
    size_t rows_identical = 0;
    size_t mean_scale_diff = 0;
    size_t mean_code_diff = 0;
    size_t row_scale_diff = 0;
    size_t cost_fail = 0;
    double worst_cost_ratio = 1.0;

    std::string str() const {
        return "pages=" + std::to_string(pages) + " rows=" + std::to_string(rows) + " identical=" + std::to_string(rows_identical) +
               " mean_scale_diff=" + std::to_string(mean_scale_diff) + " mean_code_diff=" + std::to_string(mean_code_diff) +
               " row_scale_diff=" + std::to_string(row_scale_diff) + " cost_fail=" + std::to_string(cost_fail) +
               " worst_cost_ratio=" + std::to_string(worst_cost_ratio);
    }
};

class SealKVRunner {
public:
    SealKVRunner(size_t hq, size_t hkv, uint8_t kbits, uint8_t vbits, size_t num_blocks, bool padded = false, uint32_t seed = 1)
        : m_hq(hq),
          m_hkv(hkv),
          m_kbits(kbits),
          m_vbits(vbits),
          m_padded(padded),
          m_rng(seed) {
        build();
        resize_cache(num_blocks);
    }

    void resize_cache(size_t num_blocks) {
        auto& engine = get_test_engine();
        std::vector<int32_t> fresh;
        for (size_t b = m_num_blocks; b < num_blocks; b++) {
            fresh.push_back(static_cast<int32_t>(b));
        }
        std::shuffle(fresh.begin(), fresh.end(), m_rng);
        m_free.insert(m_free.end(), fresh.begin(), fresh.end());
        m_num_blocks = num_blocks;
        auto kc = engine.allocate_memory(
            layout{ov::PartialShape{static_cast<int64_t>(num_blocks), static_cast<int64_t>(m_hkv), static_cast<int64_t>(4 * m_kbits + 2), 64},
                   data_types::u8,
                   format::bfyx});
        auto vc = engine.allocate_memory(
            layout{ov::PartialShape{static_cast<int64_t>(num_blocks), static_cast<int64_t>(m_hkv), static_cast<int64_t>(4 * m_vbits + 2), 64},
                   data_types::u8,
                   format::bfyx});
        // GenAI copies the blocks into the grown cache
        for (const auto& [from, to] : {std::make_pair(m_kc, kc), std::make_pair(m_vc, vc)}) {
            if (from) {
                mem_lock<uint8_t, mem_lock_type::read> src(from, get_test_stream());
                mem_lock<uint8_t, mem_lock_type::write> dst(to, get_test_stream());
                std::copy(src.begin(), src.end(), dst.begin());
            }
        }
        m_kc = kc;
        m_vc = vc;
    }

    void end_sequence(int id) {
        auto it = m_seqs.find(id);
        ASSERT_NE(it, m_seqs.end());
        // freed blocks go to the back of the free list, as GenAI's block manager does
        m_free.insert(m_free.begin(), it->second.blocks.begin(), it->second.blocks.end());
        m_seqs.erase(it);
    }

    /// All K / V values of the next steps (nullopt: random data).
    void set_kv_override(std::optional<float> v) {
        m_override = v;
    }

    /// Sealed pages checked against the CPU seal: every n-th page of a sequence and its last one (0: none).
    void set_verify_every(size_t n) {
        m_verify_every = n;
    }

    const SealStats& stats() const {
        return m_stats;
    }

    /// Reads back and checks the pages sealed by the last step(s).
    void finish() {
        m_kbytes.clear();
        m_vbytes.clear();
        for (auto& [id, seq] : m_seqs) {
            materialize(seq);
        }
    }

    /// Runs one step; returns the max abs error vs the reference over the checked query rows (all rows of short
    /// steps, a sample of long prefills). check=false only enqueues the step (no read back, no reference).
    float step(const std::vector<SeqStep>& steps, std::vector<ov::float16>* out_copy = nullptr, bool check = true) {
        std::vector<int32_t> past, sb{0}, bi, bib{0};
        std::vector<std::vector<float>> q_rows, k_rows, v_rows;  // per token: H * 128
        std::uniform_real_distribution<float> ud(-1.0F, 1.0F);
        for (const auto& st : steps) {
            auto& seq = m_seqs[st.id];
            const int32_t p = st.past >= 0 ? st.past : static_cast<int32_t>(seq.k_rot.size() / m_hkv);
            if (p == 0) {
                seq.sealed = 0;
                seq.materialized = 0;
            }
            seq.k_rot.resize(static_cast<size_t>(p) * m_hkv);
            seq.v_rot.resize(static_cast<size_t>(p) * m_hkv);
            const size_t n = static_cast<size_t>(p + st.q_len);
            const size_t np = (n + 15) / 16;
            while (seq.blocks.size() < np) {
                seq.blocks.push_back(m_free.back());
                m_free.pop_back();
            }
            while (seq.blocks.size() > np) {
                m_free.insert(m_free.begin(), seq.blocks.back());
                seq.blocks.pop_back();
            }
            past.push_back(p);
            sb.push_back(sb.back() + st.q_len);
            bi.insert(bi.end(), seq.blocks.begin(), seq.blocks.end());
            bib.push_back(static_cast<int32_t>(bi.size()));
            for (int32_t t = 0; t < st.q_len; t++) {
                std::vector<float> q(m_hq * kD), k(m_hkv * kD), v(m_hkv * kD);
                for (auto& x : q) {
                    x = sealkv_ref::f16_round(ud(m_rng));
                }
                for (size_t i = 0; i < k.size(); i++) {
                    k[i] = m_override.has_value() ? *m_override : sealkv_ref::f16_round(ud(m_rng) + 0.5F * static_cast<float>(i % 7) - 1.0F);
                }
                for (auto& x : v) {
                    x = m_override.has_value() ? *m_override : sealkv_ref::f16_round(ud(m_rng));
                }
                for (size_t h = 0; h < m_hkv; h++) {
                    seq.k_rot.push_back(sealkv_ref::rotated_f16(k.data() + h * kD));
                    seq.v_rot.push_back(sealkv_ref::rotated_f16(v.data() + h * kD));
                }
                q_rows.push_back(std::move(q));
                k_rows.push_back(std::move(k));
                v_rows.push_back(std::move(v));
            }
        }
        const size_t tokens = q_rows.size();

        std::vector<memory::ptr> mems = {rows_memory(q_rows, m_hq * kD),
                                         rows_memory(k_rows, m_hkv * kD),
                                         rows_memory(v_rows, m_hkv * kD),
                                         vec_memory(past),
                                         vec_memory(sb),
                                         vec_memory(bi),
                                         vec_memory(bib)};
        set_input("query", mems[0]);
        set_input("key", mems[1]);
        set_input("value", mems[2]);
        m_net->set_input_data("key_cache", m_kc);
        m_net->set_input_data("value_cache", m_vc);
        m_net->set_input_data("past_lens", mems[3]);
        m_net->set_input_data("subsequence_begins", mems[4]);
        m_net->set_input_data("block_indices", mems[5]);
        m_net->set_input_data("block_indices_begins", mems[6]);
        auto outputs = m_net->execute();
        m_kbytes.clear();
        m_vbytes.clear();
        std::vector<size_t> sealed_after(steps.size());
        for (size_t s = 0; s < steps.size(); s++) {
            const size_t n = static_cast<size_t>(past[s] + steps[s].q_len);
            sealed_after[s] = std::max(m_seqs[steps[s].id].sealed, ov::intel_gpu::op::sealkv_sealed_pages(n));
        }
        if (!check) {
            // the step may still run: keep its inputs alive
            m_keep.insert(m_keep.end(), mems.begin(), mems.end());
            for (size_t s = 0; s < steps.size(); s++) {
                m_seqs[steps[s].id].sealed = sealed_after[s];
            }
            return 0.0F;
        }
        auto out = outputs.at("output_data").get_memory();
        mem_lock<ov::float16, mem_lock_type::read> lock(out, get_test_stream());
        EXPECT_EQ(lock.size(), tokens * m_hq * kD);
        if (out_copy) {
            out_copy->assign(lock.begin(), lock.end());
        }
        m_keep.clear();
        for (const auto& st : steps) {
            materialize(m_seqs[st.id]);
        }

        float worst = 0.0F;
        size_t tok = 0;
        const size_t g = m_hq / m_hkv;
        for (size_t s = 0; s < steps.size(); s++) {
            const auto& seq = m_seqs[steps[s].id];
            const int32_t q_len = steps[s].q_len;
            const int32_t stride = q_len > 64 ? q_len / 32 : 1;
            for (int32_t t = 0; t < q_len; t++, tok++) {
                if (t % stride != 0 && t < q_len - 4) {
                    continue;
                }
                const size_t pos = static_cast<size_t>(past[s] + t);
                for (size_t hq = 0; hq < m_hq; hq++) {
                    const size_t h = hq / g;
                    std::vector<const float*> kr, vr;
                    for (size_t j = 0; j <= pos; j++) {
                        kr.push_back(seq.k_rot[j * m_hkv + h].data());
                        vr.push_back(seq.v_rot[j * m_hkv + h].data());
                    }
                    const auto ref = sealkv_ref::attention(q_rows[tok].data() + hq * kD, kr, vr, m_scale);
                    for (size_t c = 0; c < kD; c++) {
                        const float got = static_cast<float>(lock[(tok * m_hq + hq) * kD + c]);
                        const float err = std::isfinite(got) ? std::fabs(got - ref[c]) : std::numeric_limits<float>::infinity();
                        worst = std::max(worst, err);
                    }
                }
            }
        }
        for (size_t s = 0; s < steps.size(); s++) {
            m_seqs[steps[s].id].sealed = sealed_after[s];
        }
        return worst;
    }

    network::ptr net() const {
        return m_net;
    }

private:
    const std::vector<uint8_t>& cache_bytes(bool key) {
        auto& bytes = key ? m_kbytes : m_vbytes;
        if (bytes.empty()) {
            mem_lock<uint8_t, mem_lock_type::read> lk(key ? m_kc : m_vc, get_test_stream());
            bytes.assign(lk.begin(), lk.end());
        }
        return bytes;
    }

    /// Checks the GPU page against the CPU seal of the same dense rows: mean record and row scales within one code /
    /// BF16 ulp, codes at most as costly as the CPU two-pass encoding of the same trellis input.
    void verify_page(const std::array<std::array<float, kD>, 16>& x, const sealkv_ref::SealedPage& gpu, size_t b, const std::string& where) {
        const auto cpu = sealkv_ref::page_mean(x, b);
        m_stats.pages++;
        m_stats.mean_scale_diff += cpu.mean_scale != gpu.mean_scale ? 1 : 0;
        EXPECT_LE(std::abs(static_cast<int>(cpu.mean_scale) - static_cast<int>(gpu.mean_scale)), 1) << where;
        std::array<float, kD> mu_hat{};
        for (size_t c = 0; c < kD; c++) {
            const int d = std::abs(static_cast<int>(cpu.mean_code[c]) - static_cast<int>(gpu.mean_code[c]));
            m_stats.mean_code_diff += d != 0 ? 1 : 0;
            EXPECT_LE(d, 1) << where << " channel " << c;
            mu_hat[c] = sealkv_ref::mean_hat(gpu, c);
        }
        for (size_t t = 0; t < 16; t++) {
            const auto res = sealkv_ref::row_residual(x[t].data(), mu_hat.data());
            const int ds = std::abs(static_cast<int>(res.a) - static_cast<int>(gpu.row_scale[t]));
            m_stats.row_scale_diff += ds != 0 ? 1 : 0;
            EXPECT_LE(ds, 1) << where << " row " << t;
            const auto row = sealkv_ref::encode_two_pass(res.z.data(), b, nullptr);
            const float cost_cpu = sealkv_ref::distortion(res.z.data(), row.data(), b);
            const float cost_gpu = sealkv_ref::distortion(res.z.data(), gpu.codes[t].data(), b);
            m_stats.rows++;
            m_stats.rows_identical += row == gpu.codes[t] ? 1 : 0;
            m_stats.worst_cost_ratio = std::max(m_stats.worst_cost_ratio, static_cast<double>(cost_gpu) / std::max(cost_cpu, 1e-20F));
            if (!(cost_gpu <= cost_cpu * (1.0F + 1e-5F) + 1e-6F)) {
                m_stats.cost_fail++;
                ADD_FAILURE() << where << " row " << t << ": trellis cost " << cost_gpu << " > CPU " << cost_cpu;
            }
        }
    }

    /// Decodes the pages sealed by earlier steps from the GPU caches into the reference rows.
    void materialize(SeqState& seq) {
        for (size_t j = seq.materialized; j < seq.sealed; j++) {
            const size_t p = ov::intel_gpu::op::kSealKVSinkPages + j;
            const int32_t blk = seq.blocks.at(p);
            const bool verify = m_verify_every != 0 && (j % m_verify_every == 0 || j + 1 == seq.sealed);
            for (bool key : {true, false}) {
                const size_t b = key ? m_kbits : m_vbits;
                const auto& bytes = cache_bytes(key);
                auto& rot = key ? seq.k_rot : seq.v_rot;
                for (size_t h = 0; h < m_hkv; h++) {
                    const auto gpu = sealkv_ref::parse_page(bytes.data() + (static_cast<size_t>(blk) * m_hkv + h) * ov::intel_gpu::op::sealkv_page_bytes(b), b);
                    if (verify) {
                        std::array<std::array<float, kD>, 16> x;
                        for (size_t t = 0; t < 16; t++) {
                            x[t] = rot.at((16 * p + t) * m_hkv + h);
                        }
                        verify_page(x, gpu, b, std::string(key ? "K" : "V") + " page " + std::to_string(p) + " head " + std::to_string(h));
                    }
                    for (size_t t = 0; t < 16; t++) {
                        rot[(16 * p + t) * m_hkv + h] = sealkv_ref::decode_row(gpu, t);
                    }
                }
            }
        }
        seq.materialized = seq.sealed;
    }
    void build() {
        auto dyn = [](int64_t width, ov::element::Type et) {
            return layout{width > 0 ? ov::PartialShape{-1, width} : ov::PartialShape{-1}, et, format::bfyx};
        };
        auto q_l = dyn(static_cast<int64_t>(m_hq * kD), data_types::f16);
        auto k_l = dyn(static_cast<int64_t>(m_hkv * kD), data_types::f16);
        auto v_l = dyn(static_cast<int64_t>(m_hkv * kD), data_types::f16);
        if (m_padded) {
            for (auto* l : {&q_l, &k_l, &v_l}) {
                l->data_padding._dynamic_dims_mask[1] = 1;
            }
        }
        layout kc_l{ov::PartialShape{-1, static_cast<int64_t>(m_hkv), static_cast<int64_t>(4 * m_kbits + 2), 64}, data_types::u8, format::bfyx};
        layout vc_l{ov::PartialShape{-1, static_cast<int64_t>(m_hkv), static_cast<int64_t>(4 * m_vbits + 2), 64}, data_types::u8, format::bfyx};

        const std::vector<std::string> names = {"query",
                                                "key",
                                                "value",
                                                "key_cache",
                                                "value_cache",
                                                "past_lens",
                                                "subsequence_begins",
                                                "block_indices",
                                                "block_indices_begins",
                                                "scale",
                                                "sliding_window",
                                                "alibi",
                                                "max_context_len",
                                                "score_aggregation_window",
                                                "rotated_block_indices",
                                                "rotation_deltas",
                                                "rotation_trig_lut",
                                                "xattention_threshold",
                                                "xattention_block_size",
                                                "xattention_stride",
                                                "sinks",
                                                "adaptive_rkv_start_size",
                                                "adaptive_rkv_evictable_sizes",
                                                "adaptive_rkv_diversity_block_set_indices",
                                                "adaptive_rkv_diversity_block_set_indices_begins",
                                                "token_type_ids",
                                                "qq_bias",
                                                "qq_bias_begins"};
        topology topo;
        topo.add(input_layout("query", q_l),
                 input_layout("key", k_l),
                 input_layout("value", v_l),
                 input_layout("key_cache", kc_l),
                 input_layout("value_cache", vc_l));
        for (const char* n : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"}) {
            topo.add(input_layout(n, dyn(0, data_types::i32)));
        }
        // inputs the SealKV path does not read: constant-size placeholders
        m_aux["scale"] = vec_memory(std::vector<ov::float16>{ov::float16(m_scale)});
        m_aux["sliding_window"] = vec_memory(std::vector<int32_t>{0});
        m_aux["alibi"] = vec_memory(std::vector<ov::float16>{});
        m_aux["max_context_len"] = vec_memory(std::vector<int32_t>{1});
        for (const char* n : {"score_aggregation_window",
                              "rotated_block_indices",
                              "rotation_deltas",
                              "xattention_block_size",
                              "xattention_stride",
                              "adaptive_rkv_start_size",
                              "adaptive_rkv_evictable_sizes",
                              "adaptive_rkv_diversity_block_set_indices",
                              "adaptive_rkv_diversity_block_set_indices_begins",
                              "qq_bias_begins"}) {
            m_aux[n] = vec_memory(std::vector<int32_t>{});
        }
        m_aux["token_type_ids"] = vec_memory(std::vector<int32_t>{0});
        for (const char* n : {"rotation_trig_lut", "xattention_threshold", "sinks"}) {
            m_aux[n] = vec_memory(std::vector<ov::float16>{});
        }
        m_aux["qq_bias"] = vec_memory(std::vector<uint8_t>{});
        for (const auto& [n, mem] : m_aux) {
            auto l = mem->get_layout();
            l.set_partial_shape(ov::PartialShape{-1});
            topo.add(input_layout(n, l));
        }

        std::vector<input_info> inputs;
        for (const auto& n : names) {
            inputs.emplace_back(n);
        }
        paged_attention pa("paged_attention", inputs);
        pa.k_head_size = kD;
        pa.v_head_size = kD;
        pa.heads_num = m_hq;
        pa.kv_heads_num = m_hkv;
        pa.scale_val = m_scale;
        pa.num_outputs = 1;
        pa.sealkv_k_bits = m_kbits;
        pa.sealkv_v_bits = m_vbits;
        topo.add(pa);
        topo.add(reorder("output_data", input_info("paged_attention", 0), format::bfyx, data_types::f16));

        auto config = get_test_default_config(get_test_engine());
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::kv_cache_codec(m_kbits == 4 ? (m_vbits == 4 ? "SEALKV_K4V4" : "SEALKV_K4V2") : "SEALKV_K2V2"));
        m_net = get_network(get_test_engine(), topo, config, get_test_stream_ptr(), false);
        for (const auto& [n, mem] : m_aux) {
            m_net->set_input_data(n, mem);
        }
    }

    template <typename T>
    memory::ptr vec_memory(const std::vector<T>& v) {
        auto& engine = get_test_engine();
        const auto et = ov::element::from<T>();
        auto mem = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(std::max<size_t>(1, v.size()))}, et, format::bfyx});
        if (v.empty()) {
            return engine.reinterpret_buffer(*mem, layout{ov::PartialShape{0}, et, format::bfyx});
        }
        mem_lock<T> lock(mem, get_test_stream());
        std::copy(v.begin(), v.end(), lock.begin());
        return mem;
    }

    memory::ptr rows_memory(const std::vector<std::vector<float>>& rows, size_t width) {
        auto& engine = get_test_engine();
        layout l{ov::PartialShape{static_cast<int64_t>(rows.size()), static_cast<int64_t>(width)}, data_types::f16, format::bfyx};
        const size_t pb = m_padded ? 3 * kD : 0;
        const size_t pa = m_padded ? 2 * kD + 8 : 0;
        if (m_padded) {
            l.data_padding._lower_size[1] = static_cast<int32_t>(pb);
            l.data_padding._upper_size[1] = static_cast<int32_t>(pa);
        }
        auto mem = engine.allocate_memory(l);
        mem_lock<ov::float16> lock(mem, get_test_stream());
        std::fill(lock.begin(), lock.end(), ov::float16(std::numeric_limits<float>::quiet_NaN()));
        const size_t pitch = pb + width + pa;
        for (size_t t = 0; t < rows.size(); t++) {
            for (size_t c = 0; c < width; c++) {
                lock[pb + t * pitch + c] = ov::float16(rows[t][c]);
            }
        }
        return mem;
    }

    void set_input(const std::string& name, memory::ptr mem) {
        m_net->set_input_data(name, mem);
    }

    size_t m_hq, m_hkv;
    uint8_t m_kbits, m_vbits;
    bool m_padded;
    float m_scale = 1.0F / std::sqrt(static_cast<float>(kD));
    std::mt19937 m_rng;
    size_t m_num_blocks = 0;
    std::vector<int32_t> m_free;
    std::map<int, SeqState> m_seqs;
    std::map<std::string, memory::ptr> m_aux;
    network::ptr m_net;
    memory::ptr m_kc, m_vc;
    std::optional<float> m_override;
    size_t m_verify_every = 4;
    SealStats m_stats;
    std::vector<uint8_t> m_kbytes, m_vbytes;
    std::vector<memory::ptr> m_keep;
};

constexpr float kTol = 4e-3F;

TEST(sealkv_gpu, impl_is_selected_and_prefill_decode_match_reference) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 64);
    EXPECT_LT(r.step({{0, 100}}), kTol);
    const auto impl = r.net()->get_primitive("paged_attention")->get_implementation_name();
    EXPECT_NE(impl.find("sealkv"), std::string::npos) << impl;
    for (int i = 0; i < 40; i++) {
        ASSERT_LT(r.step({{0, 1}}), kTol) << "decode step " << i;
    }
}

TEST(sealkv_gpu, chunked_prefill_mixed_batches_and_block_reuse_k2v2) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 2, 2, 96, false, 3);
    EXPECT_LT(r.step({{0, 37}}), kTol);
    EXPECT_LT(r.step({{0, 50}}), kTol);                  // chunked prefill, past 37
    EXPECT_LT(r.step({{0, 1}, {1, 70}}), kTol);          // decode + prefill
    EXPECT_LT(r.step({{0, 1}, {1, 20}, {2, 5}}), kTol);  // mixed: decode, chunk, prefill
    for (int i = 0; i < 5; i++) {
        EXPECT_LT(r.step({{0, 1}, {1, 1}, {2, 1}}), kTol);
    }
    r.end_sequence(0);
    // a new sequence reuses the released blocks from row 0
    EXPECT_LT(r.step({{3, 140}, {1, 1}, {2, 1}}), kTol);
    EXPECT_LT(r.step({{3, 1}, {1, 1}, {2, 3}}), kTol);
    // rollback within the dense window (partial preemption of sequence 1) and recompute
    EXPECT_LT(r.step({{1, 9, 85}, {3, 1}}), kTol);
}

TEST(sealkv_gpu, gqa_groups_and_ragged_tails) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    for (size_t hq : {8u, 24u, 32u, 64u}) {
        for (int32_t q : {1, 7, 9}) {
            SealKVRunner r(hq, 8, 4, 2, 32, false, static_cast<uint32_t>(hq + q));
            EXPECT_LT(r.step({{0, q}}), kTol) << "hq=" << hq << " q=" << q;
            EXPECT_LT(r.step({{0, 1}}), kTol) << "hq=" << hq << " q=" << q;
            EXPECT_LT(r.step({{0, 17}}), kTol) << "hq=" << hq << " q=" << q;
        }
    }
}

TEST(sealkv_gpu, stale_pool_rows_are_masked) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 128, false, 9);
    // sequence 0 fills all 24 pool slots with NaN keys / values
    r.set_kv_override(std::numeric_limits<float>::quiet_NaN());
    r.step({{0, 383}});
    r.set_kv_override(std::nullopt);
    r.end_sequence(0);
    // its slots are evicted and reused: rows past the ragged tail stay NaN
    EXPECT_LT(r.step({{1, 5}}), kTol);
    for (int i = 0; i < 20; i++) {
        ASSERT_LT(r.step({{1, 1}}), kTol) << i;
    }
    EXPECT_LT(r.step({{1, 7}}), kTol);
    // longer context over the reused NaN slots: sealed middle pages, ragged dense tail
    EXPECT_LT(r.step({{1, 1001}}), kTol);
    for (int i = 0; i < 5; i++) {
        ASSERT_LT(r.step({{1, 1}}), kTol) << i;
    }
    r.finish();
    EXPECT_EQ(r.stats().cost_fail, 0u) << r.stats().str();
}

TEST(sealkv_gpu, pool_and_slot_table_growth) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 200, false, 5);
    EXPECT_LT(r.step({{0, 300}}), kTol);
    r.resize_cache(600);  // GenAI cache growth: more block ids, the slot table grows past 256 entries
    EXPECT_LT(r.step({{0, 1}, {1, 300}}), kTol);
    EXPECT_LT(r.step({{0, 1}, {1, 1}, {2, 200}}), kTol);
    for (int i = 0; i < 3; i++) {
        EXPECT_LT(r.step({{0, 1}, {1, 1}, {2, 1}}), kTol);
    }
}

TEST(sealkv_gpu, padded_fused_qkv_views_match_compact_inputs) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner compact(32, 8, 4, 4, 32, false, 21);
    SealKVRunner padded(32, 8, 4, 4, 32, true, 21);
    for (const auto& st : std::vector<std::vector<SeqStep>>{{{0, 33}}, {{0, 1}}, {{0, 12}}, {{0, 400}}, {{0, 1}}}) {
        std::vector<ov::float16> a, b;
        EXPECT_LT(compact.step(st, &a), kTol);
        EXPECT_LT(padded.step(st, &b), kTol);
        ASSERT_EQ(a.size(), b.size());
        for (size_t i = 0; i < a.size(); i++) {
            ASSERT_EQ(static_cast<float>(a[i]), static_cast<float>(b[i])) << i;
        }
    }
}

TEST(sealkv_gpu, runtime_detection_unknown_history_block) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 32);
    try {
        r.step({{0, 1, 40}});  // history never written by this layer (e.g. prefix-cache hit)
        FAIL() << "expected E1";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("E1"), std::string::npos) << e.what();
    }
}

// ---- S1.b / S1.c: sealed pages ----

struct Codec {
    uint8_t k;
    uint8_t v;
    const char* name;
};
const std::vector<Codec> kCodecs = {{4, 4, "K4V4"}, {2, 2, "K2V2"}, {4, 2, "K4V2"}};

void report(const std::string& name, const SealKVRunner& r) {
    std::cout << "[SEALKV-STATS] " << name << " " << r.stats().str() << std::endl;
}

TEST(sealkv_gpu, seal_pages_match_cpu_reference) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    for (const auto& c : kCodecs) {
        SealKVRunner r(32, 8, c.k, c.v, 80, false, 31);
        r.set_verify_every(1);
        EXPECT_LT(r.step({{0, 405}}), kTol) << c.name;  // pages 8, 9 sealed from CUR_KV rows
        EXPECT_LT(r.step({{0, 400}}), kTol) << c.name;  // pages 10..24 from slots, 25 mixed (5 slot rows), 26..34 from CUR_KV
        for (int i = 0; i < 20; i++) {
            ASSERT_LT(r.step({{0, 1}}), kTol) << c.name << " decode " << i;  // page 35 sealed from its slot at N = 816
        }
        r.finish();
        report(std::string("seal_pages_match_cpu_reference ") + c.name, r);
        EXPECT_EQ(r.stats().pages, 28u * 8u * 2u) << c.name;
        EXPECT_EQ(r.stats().cost_fail, 0u) << c.name << " " << r.stats().str();
    }
}

TEST(sealkv_gpu, sealed_decode_and_multi_context_boundaries) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    struct Case {
        size_t hq;
        int32_t n;
        int decodes;
    };
    for (const auto& c : kCodecs) {
        const std::vector<Case> cases =
            {{32, 383, 20}, {32, 384, 3}, {32, 385, 3}, {32, 399, 3}, {32, 400, 3}, {32, 401, 3}, {32, 1000, 17}, {64, 401, 2}, {8, 1000, 2}, {32, 4096, 2}};
        for (const auto& cs : cases) {
            const std::string what = std::string(c.name) + " hq=" + std::to_string(cs.hq) + " N=" + std::to_string(cs.n);
            SealKVRunner r(cs.hq, 8, c.k, c.v, static_cast<size_t>(cs.n) / 16 + 8, false, static_cast<uint32_t>(cs.n + cs.hq));
            r.set_verify_every(8);
            EXPECT_LT(r.step({{0, cs.n}}), kTol) << what;
            for (int i = 0; i < cs.decodes; i++) {
                ASSERT_LT(r.step({{0, 1}}), kTol) << what << " decode " << i;
            }
            EXPECT_LT(r.step({{0, 33}}), kTol) << what << " chunk over sealed history";
            r.finish();
            EXPECT_EQ(r.stats().cost_fail, 0u) << what << " " << r.stats().str();
            report("boundaries " + what, r);
        }
    }
}

TEST(sealkv_gpu, multi_sequence_interleaved_same_batch) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    for (const auto& c : {kCodecs[0], kCodecs[1]}) {
        SealKVRunner r(32, 8, c.k, c.v, 256, false, 41);
        EXPECT_LT(r.step({{0, 300}}), kTol) << c.name;
        EXPECT_LT(r.step({{0, 1}, {1, 900}}), kTol) << c.name;
        for (int i = 0; i < 20; i++) {
            ASSERT_LT(r.step({{0, 1}, {1, 1}}), kTol) << c.name << " step " << i;
        }
        for (int i = 0; i < 3; i++) {
            ASSERT_LT(r.step({{0, 1}, {1, 1}, {2, 256}}), kTol) << c.name << " chunk " << i;  // chunked prefill of C
        }
        r.end_sequence(0);
        for (int i = 0; i < 3; i++) {
            ASSERT_LT(r.step({{1, 1}, {2, 1}}), kTol) << c.name << " after end " << i;
        }
        r.finish();
        EXPECT_EQ(r.stats().cost_fail, 0u) << c.name << " " << r.stats().str();
        report(std::string("multi_sequence ") + c.name, r);
    }
}

// C1: the pool grows in the steps that seal pages; the slot table grows with the cache; then decode.
TEST(sealkv_gpu, pool_growth_with_seal_and_slot_table_growth) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 120, false, 51);
    EXPECT_LT(r.step({{0, 400}}), kTol);
    r.resize_cache(700);
    EXPECT_LT(r.step({{0, 1}, {1, 500}}), kTol);
    EXPECT_LT(r.step({{0, 1}, {1, 1}, {2, 600}}), kTol);
    for (int i = 0; i < 20; i++) {
        ASSERT_LT(r.step({{0, 1}, {1, 1}, {2, 1}}), kTol) << i;
    }
    r.finish();
    EXPECT_EQ(r.stats().cost_fail, 0u) << r.stats().str();
}

// A sealed-in-step page reuses a dense block of an ended sequence: its old slot is released and the next steps read the
// block as sealed (slot table -1 uploaded by the mirror diff).
TEST(sealkv_gpu, block_reuse_by_sealed_page_releases_old_slot) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    SealKVRunner r(32, 8, 4, 4, 40, false, 61);
    EXPECT_LT(r.step({{0, 300}}), kTol);
    r.end_sequence(0);
    EXPECT_LT(r.step({{1, 600}}), kTol);  // pages 0..20 on fresh blocks, 21..37 on the blocks of sequence 0
    for (int i = 0; i < 10; i++) {
        ASSERT_LT(r.step({{1, 1}}), kTol) << i;
    }
    r.finish();
    EXPECT_EQ(r.stats().cost_fail, 0u) << r.stats().str();
}

// DR-02: steps enqueued back to back (pool growth, slot table growth, seals) give the results of synchronized steps.
TEST(sealkv_gpu, continuous_async_execution_matches_sync) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    std::vector<std::vector<SeqStep>> sched = {{{0, 400}}, {{0, 1}, {1, 420}}, {{0, 1}, {1, 1}, {2, 300}}};
    for (int i = 0; i < 18; i++) {
        sched.push_back({{0, 1}, {1, 1}, {2, 1}});
    }
    SealKVRunner sync_r(32, 8, 4, 4, 96, false, 71);
    SealKVRunner async_r(32, 8, 4, 4, 96, false, 71);
    std::vector<ov::float16> a, b;
    for (size_t i = 0; i < sched.size(); i++) {
        const bool last = i + 1 == sched.size();
        ASSERT_LT(sync_r.step(sched[i], &a), kTol) << i;
        const float err = async_r.step(sched[i], &b, last);
        if (last) {
            EXPECT_LT(err, kTol);
        }
        if (i == 1) {
            sync_r.resize_cache(400);
            async_r.resize_cache(400);
        }
    }
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); i++) {
        ASSERT_EQ(static_cast<float>(a[i]), static_cast<float>(b[i])) << i;
    }
}

TEST(sealkv_gpu, degenerate_pages_zero_and_constant) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    for (const auto& c : {kCodecs[0], kCodecs[1]}) {
        SealKVRunner r(32, 8, c.k, c.v, 48, false, 81);
        r.set_verify_every(1);
        r.set_kv_override(0.0F);
        EXPECT_LT(r.step({{0, 144}}), kTol) << c.name;  // pages 0..8: zero rows (zero mean scale, rho clamp)
        r.set_kv_override(0.5F);
        EXPECT_LT(r.step({{0, 16}}), kTol) << c.name;  // page 9: identical rows
        r.set_kv_override(std::nullopt);
        EXPECT_LT(r.step({{0, 300}}), kTol) << c.name;
        for (int i = 0; i < 4; i++) {
            ASSERT_LT(r.step({{0, 1}}), kTol) << c.name << " " << i;
        }
        r.finish();
        EXPECT_EQ(r.stats().cost_fail, 0u) << c.name << " " << r.stats().str();
    }
}

// ---- compile-level checks through ov::Core (codec from OV_GPU_KV_CACHE_CODEC) ----

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : m_name(name) {
        if (const char* old = std::getenv(name)) {
            m_old = old;
        }
        set(value);
    }
    ~ScopedEnv() {
        set(m_old.has_value() ? m_old->c_str() : nullptr);
    }

private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value != nullptr ? value : "");
#else
        if (value != nullptr) {
            setenv(m_name.c_str(), value, 1);
        } else {
            unsetenv(m_name.c_str());
        }
#endif
    }
    std::string m_name;
    std::optional<std::string> m_old;
};

std::shared_ptr<ov::op::PagedAttentionExtension> make_pa_op(const std::shared_ptr<ov::op::v0::Parameter>& key_cache,
                                                            const std::shared_ptr<ov::op::v0::Parameter>& value_cache,
                                                            ov::ParameterVector& params,
                                                            int32_t sliding_window) {
    namespace v0 = ov::op::v0;
    const auto dyn = ov::Dimension::dynamic();
    auto p = [&params](ov::element::Type t, const ov::PartialShape& s) {
        auto x = std::make_shared<v0::Parameter>(t, s);
        params.push_back(x);
        return x;
    };
    auto c = [](ov::element::Type t, const ov::Shape& s, int32_t v = 0) {
        return std::make_shared<v0::Constant>(t, s, v);
    };
    // optional features absent: empty constants, as SDPAToPagedAttention emits them
    ov::OutputVector in{p(ov::element::f16, {dyn, 32 * 128}),
                        p(ov::element::f16, {dyn, 8 * 128}),
                        p(ov::element::f16, {dyn, 8 * 128}),
                        key_cache,
                        value_cache,
                        p(ov::element::i32, {dyn}),
                        p(ov::element::i32, {dyn}),
                        p(ov::element::i32, {dyn}),
                        p(ov::element::i32, {dyn}),
                        std::make_shared<v0::Constant>(ov::element::f32, ov::Shape{}, 0.088F),
                        c(ov::element::i32, {}, sliding_window),
                        c(ov::element::f32, {0}),
                        p(ov::element::i32, {}),
                        c(ov::element::i32, {0}),
                        c(ov::element::i32, {0}),
                        c(ov::element::i32, {0}),
                        c(ov::element::f32, {0}),
                        c(ov::element::f32, {0}),
                        c(ov::element::i32, {}),
                        c(ov::element::i32, {}),
                        c(ov::element::f32, {0, 0, 0, 0}),
                        c(ov::element::i32, {}),
                        c(ov::element::i32, {0}),
                        c(ov::element::i32, {0}),
                        c(ov::element::i32, {0}),
                        c(ov::element::i32, {0}),
                        c(ov::element::u8, {0}),
                        c(ov::element::i32, {0})};
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(in);
    pa->get_rt_info()["num_k_heads"] = 8;
    pa->get_rt_info()["k_head_size"] = 128;
    pa->get_rt_info()["num_v_heads"] = 8;
    pa->get_rt_info()["v_head_size"] = 128;
    return pa;
}

std::shared_ptr<ov::Model> make_pa_model(bool shared_cache = false, int32_t sliding_window = 0) {
    ov::ParameterVector params;
    auto kc = std::make_shared<ov::op::v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto vc = std::make_shared<ov::op::v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
    params.push_back(kc);
    params.push_back(vc);
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(make_pa_op(kc, vc, params, sliding_window)->output(0))};
    if (shared_cache) {
        results.push_back(std::make_shared<ov::op::v0::Result>(make_pa_op(kc, vc, params, sliding_window)->output(0)));
    }
    return std::make_shared<ov::Model>(results, params);
}

std::shared_ptr<ov::Model> make_stateful_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16});
    auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, 16}, ov::element::f32, "kv"});
    auto rv = std::make_shared<ov::op::v6::ReadValue>(x, var);
    auto add = std::make_shared<ov::op::v1::Add>(rv, x);
    auto assign = std::make_shared<ov::op::v6::Assign>(add, var);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(add)}, ov::SinkVector{assign}, ov::ParameterVector{x});
}

std::shared_ptr<ov::Model> make_plain_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16});
    auto relu = std::make_shared<ov::op::v0::Relu>(x);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(relu)}, ov::ParameterVector{x});
}

void expect_codec_error(const std::function<void()>& f, const std::string& needle) {
    try {
        f();
        ADD_FAILURE() << "expected a GPU_KV_CACHE_CODEC error containing '" << needle << "'";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("GPU_KV_CACHE_CODEC"), std::string::npos) << msg;
        EXPECT_NE(msg.find(needle), std::string::npos) << msg;
    }
}

TEST(sealkv_compile, codec_compiles_pa_model_with_auto_kv_precision) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    ov::Core core;
    EXPECT_NO_THROW(core.compile_model(make_pa_model(), "GPU", ov::hint::inference_precision(ov::element::f16)));  // codec NONE
    ScopedEnv codec("OV_GPU_KV_CACHE_CODEC", "SEALKV_K4V4");
    EXPECT_NO_THROW(core.compile_model(make_pa_model(), "GPU", ov::hint::inference_precision(ov::element::f16)));
}

TEST(sealkv_compile, conflicts_with_explicit_cache_precision) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    ov::Core core;
    ScopedEnv codec("OV_GPU_KV_CACHE_CODEC", "SEALKV_K2V2");
    expect_codec_error(
        [&] {
            core.compile_model(make_pa_model(), "GPU", ov::hint::inference_precision(ov::element::f16), ov::hint::kv_cache_precision(ov::element::u8));
        },
        "(property)");
    {
        ScopedEnv prec("OV_KV_CACHE_PRECISION", "u8");
        expect_codec_error(
            [&] {
                core.compile_model(make_pa_model(), "GPU", ov::hint::inference_precision(ov::element::f16));
            },
            "OV_KV_CACHE_PRECISION");
    }
}

TEST(sealkv_compile, stateful_models_are_rejected_and_cacheless_models_ignore_the_codec) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    ov::Core core;
    ScopedEnv codec("OV_GPU_KV_CACHE_CODEC", "SEALKV_K4V4");
    expect_codec_error(
        [&] {
            core.compile_model(make_stateful_model(), "GPU");
        },
        "stateful");
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(make_plain_model(), "GPU"));
    auto req = compiled.create_infer_request();
    ov::Tensor in(ov::element::f32, ov::Shape{1, 16});
    for (size_t i = 0; i < 16; i++) {
        in.data<float>()[i] = static_cast<float>(i) - 8.0F;
    }
    req.set_input_tensor(in);
    req.infer();
    const auto out = req.get_output_tensor();
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out.data<float>()[i], std::max(0.0F, static_cast<float>(i) - 8.0F));
    }
}

TEST(sealkv_compile, shared_caches_and_unsupported_pa_features_are_rejected) {
    if (!sealkv_device_supported()) {
        GTEST_SKIP() << "SealKV requires an Xe2+ GPU with subgroups";
    }
    ov::Core core;
    ScopedEnv codec("OV_GPU_KV_CACHE_CODEC", "SEALKV_K4V2");
    EXPECT_THROW(core.compile_model(make_pa_model(true), "GPU", ov::hint::inference_precision(ov::element::f16)), ov::Exception);
    expect_codec_error(
        [&] {
            core.compile_model(make_pa_model(false, 64), "GPU", ov::hint::inference_precision(ov::element::f16));
        },
        "sliding window");
}

}  // namespace
