// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_attention_sealkv.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../primitive_ocl_base.hpp"
#include "../qsa_host_common.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/op/sealkv_layout.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "paged_attention_inst.h"
#include "sealkv_shadow.hpp"
#include "sealkv_state.hpp"

namespace ov::intel_gpu::ocl {

using namespace cldnn;
using PAIn = cldnn::paged_attention::PagedAttentionInputIdx;
namespace skop = ov::intel_gpu::op;

namespace {

// Internal buffers (fixed indices); the persistent POOL / SLOT_TABLE of the layer state follow as 9 / 10.
enum SealKVBuffer : uint32_t {
    WRITE_TASKS = 0,
    SEAL_TASKS = 1,
    QTILE_TASKS = 2,
    SEAL_REC = 3,
    SEAL_ROWS = 4,
    SEAL_CODES = 5,
    DECODE_ML = 6,
    DECODE_ACC = 7,
    CUR_KV = 8,
    POOL = 9,
    SLOT_TABLE = 10,
};
constexpr size_t kNumInternalBuffers = 9;
// Seal scratch bytes per (task, kv head, role): mean record; per row: f32 rho + BF16 a; per row: packed codes.
constexpr size_t kSealRecBytes = 68;
constexpr size_t kSealRowBytes = 8;
constexpr size_t kSealCodeBytes = 64;
// Subgroups of one sealkv_attn_reduce work-group (SK_RS in the kernel).
constexpr size_t kReduceSubgroups = 8;
// Subgroups (partitions) of one sealkv_attn_decode work-group sharing the SLM codebook (SK_DW in the kernel).
constexpr size_t kDecodeSubgroups = 16;

struct SealKVRuntimeParams : public ImplRuntimeParams {
    bool generate = false;
    size_t num_seqs = 0;
    size_t num_tokens = 0;
    size_t part_pages = 4;
    size_t p_max = 1;
    size_t n_wtasks = 0;
    size_t n_stasks = 0;
    size_t n_qtiles = 0;
};

size_t hw_threads(const device_info& info) {
    const size_t t = static_cast<size_t>(info.execution_units_count) * std::max<uint32_t>(info.num_threads_per_eu, 1);
    return t != 0 ? t : 1280;
}

size_t num_seqs_of(const kernel_impl_params& params) {
    return params.get_input_layout(PAIn::PAST_LENS).get_shape()[0];
}

size_t num_tokens_of(const kernel_impl_params& params) {
    return params.get_input_layout(PAIn::QUERY).get_shape()[0];
}

/// Upper bound of the decode partitions per (sequence, head): only depends on the shapes.
size_t p_max_ub(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<paged_attention>();
    const size_t s = std::max<size_t>(1, num_seqs_of(params));
    const size_t v = (2 * hw_threads(params.get_device_info()) + desc->kv_heads_num * s - 1) / (desc->kv_heads_num * s);
    return std::clamp<size_t>(v, 1, 256);
}

size_t write_tasks_ub(size_t tokens, size_t seqs) {
    return (tokens / skop::kSealKVPageTokens) + (2 * seqs);
}

/// Pages sealed by one step: per sequence at most new_tokens / 16 + 1.
size_t seal_tasks_ub(size_t tokens, size_t seqs) {
    return write_tasks_ub(tokens, seqs);
}

size_t qtiles_ub(size_t tokens, size_t seqs) {
    return (tokens / sealkv::kSealKVQueryTile) + seqs;
}

struct RowGeom {
    size_t pitch;
    size_t offset;
};

/// Token-major rank-2 f16 input/output rows: element (token, c) at offset + token * pitch + c, with the physical pitch
/// of a padded view (e.g. an in-place crop of a fused QKV projection).
RowGeom row_geom(const layout& l) {
    const auto pitches = l.get_pitches();
    OPENVINO_ASSERT(pitches.size() >= 2 && pitches[1] == 1, "[GPU][SealKV] expects token-major rows without inner padding, got ", l.to_short_string());
    return {static_cast<size_t>(pitches[0]), l.get_linear_offset()};
}

std::string hex_u32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08xu", v);
    return buf;
}

class SealKVGenerator : public qsa::QsaGenerator {
public:
    explicit SealKVGenerator(std::string_view name) : QsaGenerator(name, std::string(name)) {}
    SealKVGenerator(std::string_view template_name, std::string_view entry_name, bool large_grf)
        : QsaGenerator(template_name, std::string(entry_name), large_grf) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = QsaGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<paged_attention>();
        jit.make("SEALKV_KV_HEADS", desc->kv_heads_num);
        jit.make("SEALKV_GQA", desc->heads_num / desc->kv_heads_num);
        jit.make("SEALKV_K_BITS", static_cast<int>(desc->sealkv_k_bits));
        jit.make("SEALKV_V_BITS", static_cast<int>(desc->sealkv_v_bits));
        for (size_t i = 0; i < skop::kSealKVSignMask.size(); i++) {
            jit.add(JitConstant("SEALKV_SIGN" + std::to_string(i), hex_u32(skop::kSealKVSignMask[i])));
        }
        std::string v64;
        for (auto b : skop::kSealKVCptcV64) {
            v64 += (v64.empty() ? "" : ",") + std::to_string(static_cast<int>(b));
        }
        jit.add(JitConstant("SEALKV_V64_INIT", v64));
        jit.add(qsa::float_constant("SEALKV_SCALE", desc->scale_val.value_or(1.0F)));
        return jit;
    }
};

class KvWriteGenerator : public SealKVGenerator {
public:
    KvWriteGenerator() : SealKVGenerator("sealkv_kv_write") {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        for (auto idx : {PAIn::KEY, PAIn::VALUE, PAIn::PAST_LENS, PAIn::SUBSEQUENCE_BEGINS}) {
            args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(idx)});
        }
        for (auto idx : {WRITE_TASKS, POOL, CUR_KV}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        for (uint32_t i = 0; i < 5; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<paged_attention>();
            const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
            OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
            auto& wgs = kd.params.workGroups;
            wgs.global = {16, desc->kv_heads_num, std::max<size_t>(1, rtp->n_wtasks)};
            wgs.local = {16, 1, 1};
            const auto k = row_geom(params.get_input_layout(PAIn::KEY));
            const auto v = row_geom(params.get_input_layout(PAIn::VALUE));
            kd.params.scalars.clear();
            qsa::push_u32(kd, k.pitch);
            qsa::push_u32(kd, k.offset);
            qsa::push_u32(kd, v.pitch);
            qsa::push_u32(kd, v.offset);
            qsa::push_u32(kd, rtp->generate ? 0 : 1);
        }};
    }
};

class AttnDecodeGenerator : public SealKVGenerator {
public:
    AttnDecodeGenerator() : SealKVGenerator("sealkv_attn_decode", "sealkv_attn_decode", true) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = SealKVGenerator::get_jit_constants(params);
        std::string lut;
        char buf[32];
        for (uint32_t w = 0; w < 1024; w++) {
            std::snprintf(buf, sizeof(buf), "%s%.8ef", w == 0 ? "" : ",", skop::sealkv_c10(w));
            lut += buf;
        }
        jit.add(JitConstant("SEALKV_LUT_INIT", lut));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        for (auto idx :
             {PAIn::QUERY, PAIn::KEY_CACHE, PAIn::VALUE_CACHE, PAIn::PAST_LENS, PAIn::SUBSEQUENCE_BEGINS, PAIn::BLOCK_INDICES, PAIn::BLOCK_INDICES_BEGINS}) {
            args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(idx)});
        }
        for (auto idx : {SLOT_TABLE, POOL, DECODE_ML, DECODE_ACC}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        for (uint32_t i = 0; i < 4; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<paged_attention>();
            const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
            OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
            auto& wgs = kd.params.workGroups;
            wgs.global = {16,
                          (rtp->p_max + kDecodeSubgroups - 1) / kDecodeSubgroups * kDecodeSubgroups,
                          std::max<size_t>(1, rtp->num_seqs) * desc->kv_heads_num};
            wgs.local = {16, kDecodeSubgroups, 1};
            const auto q = row_geom(params.get_input_layout(PAIn::QUERY));
            kd.params.scalars.clear();
            qsa::push_u32(kd, q.pitch);
            qsa::push_u32(kd, q.offset);
            qsa::push_u32(kd, rtp->part_pages);
            qsa::push_u32(kd, rtp->p_max);
        }};
    }
};

class AttnReduceGenerator : public SealKVGenerator {
public:
    AttnReduceGenerator() : SealKVGenerator("sealkv_attn_reduce") {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::SUBSEQUENCE_BEGINS)});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, DECODE_ML});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, DECODE_ACC});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        for (uint32_t i = 0; i < 3; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<paged_attention>();
            const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
            OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
            auto& wgs = kd.params.workGroups;
            wgs.global = {16, desc->heads_num * kReduceSubgroups, std::max<size_t>(1, rtp->num_seqs)};
            wgs.local = {16, kReduceSubgroups, 1};
            const auto o = row_geom(params.get_output_layout(0));
            kd.params.scalars.clear();
            qsa::push_u32(kd, o.pitch);
            qsa::push_u32(kd, o.offset);
            qsa::push_u32(kd, rtp->p_max);
        }};
    }
};

class AttnMultiGenerator : public SealKVGenerator {
public:
    AttnMultiGenerator() : SealKVGenerator("sealkv_attn_multi", "sealkv_attn_multi", true) {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        for (auto idx :
             {PAIn::QUERY, PAIn::KEY_CACHE, PAIn::VALUE_CACHE, PAIn::PAST_LENS, PAIn::SUBSEQUENCE_BEGINS, PAIn::BLOCK_INDICES, PAIn::BLOCK_INDICES_BEGINS}) {
            args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(idx)});
        }
        for (auto idx : {SLOT_TABLE, POOL, CUR_KV, QTILE_TASKS}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        for (uint32_t i = 0; i < 4; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<paged_attention>();
            const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
            OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
            const size_t g = desc->heads_num / desc->kv_heads_num;
            auto& wgs = kd.params.workGroups;
            wgs.global = {32 * g, desc->kv_heads_num, std::max<size_t>(1, rtp->n_qtiles)};
            wgs.local = {32 * g, 1, 1};
            const auto q = row_geom(params.get_input_layout(PAIn::QUERY));
            const auto o = row_geom(params.get_output_layout(0));
            kd.params.scalars.clear();
            qsa::push_u32(kd, q.pitch);
            qsa::push_u32(kd, q.offset);
            qsa::push_u32(kd, o.pitch);
            qsa::push_u32(kd, o.offset);
        }};
    }
};

/// K2 / K3 / K4 of sealkv_seal.cl; the CPU reference is reproduced bit for bit, hence no contraction (pragma in the
/// kernel) and correctly rounded division / sqrt.
class SealGenerator : public SealKVGenerator {
public:
    SealGenerator(std::string_view entry, int stage, bool large_grf) : SealKVGenerator("sealkv_seal", entry, large_grf), m_stage(stage) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = SealKVGenerator::get_jit_constants(params);
        jit.make("SEALKV_SEAL_STAGE", m_stage);
        return jit;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        return SealKVGenerator::get_build_options(params) + " -cl-fp32-correctly-rounded-divide-sqrt";
    }

    static void task_dispatch(const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
        OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
        auto& wgs = kd.params.workGroups;
        wgs.global = {16, desc->kv_heads_num * 2, std::max<size_t>(1, rtp->n_stasks)};
        wgs.local = {16, 1, 1};
    }

    int m_stage;
};

class SealPrepGenerator : public SealGenerator {
public:
    SealPrepGenerator() : SealGenerator("sealkv_seal_prep", 1, false) {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::PAST_LENS)});
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::SUBSEQUENCE_BEGINS)});
        for (auto idx : {SEAL_TASKS, POOL, CUR_KV, SEAL_REC, SEAL_ROWS}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (!params.is_dynamic()) {
                task_dispatch(params, kd, rt);
            }
        }};
    }
};

/// role 0: K rows (both roles when bK == bV), role 1: V rows.
class SealViterbiGenerator : public SealGenerator {
public:
    explicit SealViterbiGenerator(int role) : SealGenerator(role == 0 ? "sealkv_seal_viterbi_k" : "sealkv_seal_viterbi_v", 2, true), m_role(role) {}

    static bool dual(const paged_attention& desc) {
        return desc.sealkv_k_bits == desc.sealkv_v_bits;
    }

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = SealGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<paged_attention>();
        const size_t vb = m_role == 0 ? desc->sealkv_k_bits : desc->sealkv_v_bits;
        jit.make("SEALKV_VB", static_cast<int>(vb));
        jit.make("SEALKV_ROLE", dual(*desc) ? -1 : m_role);
        jit.make("SEALKV_P1_BEGIN", static_cast<int>(skop::sealkv_pass1_begin(vb)));
        jit.make("SEALKV_P1_END", static_cast<int>(skop::sealkv_pass1_end(vb)));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::PAST_LENS)});
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::SUBSEQUENCE_BEGINS)});
        for (auto idx : {SEAL_TASKS, POOL, CUR_KV, SEAL_REC, SEAL_ROWS, SEAL_CODES}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<paged_attention>();
            const auto* rtp = static_cast<SealKVRuntimeParams*>(rt);
            OPENVINO_ASSERT(rtp != nullptr, "[GPU][SealKV] runtime params are not initialized");
            const size_t n_rows = rtp->n_stasks * desc->kv_heads_num * skop::kSealKVPageTokens * (dual(*desc) ? 2 : 1);
            auto& wgs = kd.params.workGroups;
            wgs.global = {16, 4, std::max<size_t>(1, (n_rows + 3) / 4)};
            wgs.local = {16, 4, 1};
            kd.params.scalars.clear();
            qsa::push_u32(kd, n_rows);
        }};
    }

    int m_role;
};

class SealCommitGenerator : public SealGenerator {
public:
    SealCommitGenerator() : SealGenerator("sealkv_seal_commit", 3, false) {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::KEY_CACHE)});
        args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(PAIn::VALUE_CACHE)});
        for (auto idx : {SEAL_TASKS, SEAL_REC, SEAL_ROWS, SEAL_CODES}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt) {
            if (!params.is_dynamic()) {
                task_dispatch(params, kd, rt);
            }
        }};
    }
};

template <typename T>
std::vector<T> read_input(const kernel_impl_params& params, size_t idx) {
    const auto mem = params.memory_deps.at(idx);
    mem_lock<T, mem_lock_type::read> lock(mem, *params.strm);
    const size_t n = mem->get_layout().count();
    return std::vector<T>(lock.data(), lock.data() + n);
}

class PagedAttentionSealKVImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedAttentionSealKVImpl)

    Stage::Ptr kv_write = make_stage<KvWriteGenerator>();
    Stage::Ptr attn_decode = make_stage<AttnDecodeGenerator>();
    Stage::Ptr attn_reduce = make_stage<AttnReduceGenerator>();
    Stage::Ptr attn_multi = make_stage<AttnMultiGenerator>();
    Stage::Ptr seal_prep = make_stage<SealPrepGenerator>();
    Stage::Ptr seal_viterbi_k = make_stage<SealViterbiGenerator>(0);
    Stage::Ptr seal_viterbi_v = make_stage<SealViterbiGenerator>(1);
    Stage::Ptr seal_commit = make_stage<SealCommitGenerator>();

    PagedAttentionSealKVImpl() : PrimitiveImplOCL(PagedAttentionSealKV::get_type_info_static()) {}

    explicit PagedAttentionSealKVImpl(const RuntimeParams& params) : PagedAttentionSealKVImpl() {
        add_stage(kv_write, params);
        add_stage(attn_decode, params);
        add_stage(attn_reduce, params);
        add_stage(attn_multi, params);
        add_stage(seal_prep, params);
        add_stage(seal_viterbi_k, params);
        if (!SealViterbiGenerator::dual(*params.typed_desc<paged_attention>())) {
            add_stage(seal_viterbi_v, params);
        }
        add_stage(seal_commit, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedAttentionSealKVImpl>(this);
    }

    [[nodiscard]] bool requires_update(primitive_inst& /*inst*/, const kernel_impl_params& /*impl_params*/) const override {
        return true;
    }

    void update(primitive_inst& inst, const RuntimeParams& impl_params) override {
        PrimitiveImplOCL::update(inst, impl_params);
        update_rt_params(inst);
    }

    SealKVRuntimeParams& rt() {
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<SealKVRuntimeParams>();
        }
        return *static_cast<SealKVRuntimeParams*>(m_rt_params.get());
    }

    void update_rt_params(const primitive_inst& instance) override {
        update_stages_flags(instance);
        // Work sizes and scalars depend on runtime input values (past_lens, the plan), not only on shapes.
        qsa::force_stages_refresh(*this);
        const auto& params = *instance.get_impl_params();
        if (params.is_dynamic()) {
            return;
        }
        auto& r = rt();
        r.num_seqs = num_seqs_of(params);
        r.num_tokens = num_tokens_of(params);
    }

    /// Only depends on the shapes: the sizes are upper bounds for any input values of these shapes.
    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        if (params.is_dynamic()) {
            return {};
        }
        const auto desc = params.typed_desc<paged_attention>();
        const size_t t = num_tokens_of(params);
        const size_t s = num_seqs_of(params);
        const size_t hkv = desc->kv_heads_num;
        const size_t pmax = p_max_ub(params);
        const size_t seal_roles = std::max<size_t>(1, seal_tasks_ub(t, s)) * hkv * 2;
        std::vector<BufferDescriptor> bufs;
        bufs.emplace_back(3 * std::max<size_t>(1, write_tasks_ub(t, s)), ov::element::u32, true, false);                            // WRITE_TASKS
        bufs.emplace_back(5 * std::max<size_t>(1, seal_tasks_ub(t, s)), ov::element::u32, true, false);                             // SEAL_TASKS
        bufs.emplace_back(2 * std::max<size_t>(1, qtiles_ub(t, s)), ov::element::u32, true, false);                                 // QTILE_TASKS
        bufs.emplace_back(seal_roles * kSealRecBytes, ov::element::u8, false, true);                                                // SEAL_REC
        bufs.emplace_back(seal_roles * skop::kSealKVPageTokens * kSealRowBytes, ov::element::u8, false, true);                      // SEAL_ROWS
        bufs.emplace_back(seal_roles * skop::kSealKVPageTokens * kSealCodeBytes, ov::element::u8, false, true);                     // SEAL_CODES
        bufs.emplace_back(std::max<size_t>(1, s) * desc->heads_num * pmax * 2, ov::element::f32, false, true);                      // DECODE_ML
        bufs.emplace_back(std::max<size_t>(1, s) * desc->heads_num * pmax * skop::kSealKVHeadSize, ov::element::f32, false, true);  // DECODE_ACC
        bufs.emplace_back((t == s ? 1 : std::max<size_t>(1, t)) * 2 * hkv * skop::kSealKVHeadSize, ov::element::f16, false, true);  // CUR_KV
        return bufs;
    }

    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        auto args = PrimitiveImplOCL::get_arguments(instance);
        OPENVINO_ASSERT(args.intermediates.size() == kNumInternalBuffers, "[GPU][SealKV] unexpected internal buffer count ", args.intermediates.size());
        const auto& state = static_cast<const paged_attention_inst&>(instance).sealkv_state();
        OPENVINO_ASSERT(state != nullptr, "[GPU][SealKV] layer state is not initialized");
        const auto& st = *std::static_pointer_cast<sealkv::SealKVState>(state);
        args.intermediates.push_back(st.pool);
        args.intermediates.push_back(st.slot_table);
        return args;
    }

    event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        kernel_dump_info.clear_entries();
        update_rt_params(instance);
        auto& inst = static_cast<paged_attention_inst&>(instance);
        const auto& params = *inst.get_impl_params();
        const auto desc = params.typed_desc<paged_attention>();
        auto& stream = inst.get_network().get_stream();
        auto& engine = inst.get_network().get_engine();
        const bool out_of_order = stream.get_queue_type() == QueueTypes::out_of_order;

        if (inst.sealkv_state() == nullptr) {
            inst.sealkv_state() = std::make_shared<sealkv::SealKVState>(inst.id());
        }
        auto& st = *std::static_pointer_cast<sealkv::SealKVState>(inst.sealkv_state());

        // The previous step of this layer may still read the staging / task buffers rewritten below and the buffers
        // retired by its growth (USM frees do not wait for the queue).
        if (st.step_end_ev && !st.step_end_ev->is_set()) {
            stream.flush();
            st.step_end_ev->wait();
        }
        if (!st.retired.empty()) {
            if (st.retire_ev) {
                st.retire_ev->wait();
            }
            st.retired.clear();
            st.retire_ev = nullptr;
        }

        const auto past_lens = read_input<int32_t>(params, PAIn::PAST_LENS);
        const auto subsequence_begins = read_input<int32_t>(params, PAIn::SUBSEQUENCE_BEGINS);
        const auto block_indices = read_input<int32_t>(params, PAIn::BLOCK_INDICES);
        const auto block_indices_begins = read_input<int32_t>(params, PAIn::BLOCK_INDICES_BEGINS);
        const auto& r_num_seqs = rt().num_seqs;
        OPENVINO_ASSERT(past_lens.size() == r_num_seqs && subsequence_begins.size() == r_num_seqs + 1 && block_indices_begins.size() == r_num_seqs + 1,
                        "[GPU][SealKV] ",
                        inst.id(),
                        ": E8: inconsistent past_lens / subsequence_begins / block_indices_begins sizes");
        sealkv::StepInput in;
        in.past_lens = past_lens.data();
        in.subsequence_begins = subsequence_begins.data();
        in.num_seqs = r_num_seqs;
        in.num_tokens = rt().num_tokens;
        in.block_indices = block_indices.data();
        in.block_indices_len = block_indices.size();
        in.block_indices_begins = block_indices_begins.data();
        in.num_blocks = params.get_input_layout(PAIn::KEY_CACHE).get_shape()[0];
        auto plan = st.shadow.plan(in);

        auto& r = rt();
        r.generate = plan.generate;
        r.n_wtasks = plan.writes.size();
        r.n_stasks = plan.seals.size();
        r.n_qtiles = plan.qtiles.size();
        OPENVINO_ASSERT(r.n_wtasks <= write_tasks_ub(r.num_tokens, r.num_seqs) && r.n_stasks <= seal_tasks_ub(r.num_tokens, r.num_seqs) &&
                            r.n_qtiles <= qtiles_ub(r.num_tokens, r.num_seqs),
                        "[GPU][SealKV] task count exceeds its buffer bound");
        if (r.generate) {
            const size_t np_max = (plan.max_n + skop::kSealKVPageTokens - 1) / skop::kSealKVPageTokens;
            const size_t hw = hw_threads(params.get_device_info());
            const size_t pub = p_max_ub(params);
            // About two waves of the 256-GRF decode subgroups (hw_threads / 2 resident), at least 2 pages each.
            const size_t balanced = std::clamp<size_t>((np_max * desc->kv_heads_num * r.num_seqs + hw - 1) / hw, 2, 64);
            r.part_pages = std::max({size_t{2}, balanced, (np_max + pub - 1) / pub});
            r.p_max = std::max<size_t>(1, (np_max + r.part_pages - 1) / r.part_pages);
            OPENVINO_ASSERT(r.p_max <= pub, "[GPU][SealKV] decode partitions exceed their buffer bound");
        }

        // Dense pool and slot table growth: new buffers, copy of the live part, old ones retired until this step ends.
        bool grew = false;
        const size_t slot_halfs = skop::sealkv_slot_halfs(desc->kv_heads_num);
        if (!st.pool || plan.cap_slots > st.cap_slots) {
            const size_t cap = std::max(plan.cap_slots, st.cap_slots);
            auto pool = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(cap * slot_halfs)}, ov::element::f16, format::bfyx},
                                               allocation_type::usm_device,
                                               false);
            if (st.pool) {
                pool->copy_from(stream, *st.pool, 0, 0, st.cap_slots * slot_halfs * sizeof(uint16_t), out_of_order);
                st.retired.push_back(st.pool);
                grew = true;
            }
            st.pool = pool;
            st.cap_slots = cap;
        }
        const size_t need = plan.target_slot_table.size();
        if (!st.slot_table || need > st.table_cap) {
            const size_t cap = (std::max<size_t>(need, 1) + 255) / 256 * 256;
            auto table =
                engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(cap)}, ov::element::i32, format::bfyx}, allocation_type::usm_device, false);
            auto stage =
                engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(cap)}, ov::element::i32, format::bfyx}, allocation_type::usm_host, false);
            if (st.slot_table) {
                table->copy_from(stream, *st.slot_table, 0, 0, st.table_cap * sizeof(int32_t), out_of_order);
                st.retired.push_back(st.slot_table);
                st.retired.push_back(st.slot_table_stage);
                grew = true;
            }
            // The new tail is uninitialized on the device; a mirror sentinel forces its upload below.
            st.slot_table_mirror.resize(cap, std::numeric_limits<int32_t>::min());
            st.slot_table = table;
            st.slot_table_stage = stage;
            st.table_cap = cap;
        }
        // Upload the entries whose target differs from what the device holds (covers the -1 of pages sealed or dropped
        // by previous steps).
        std::vector<std::pair<size_t, size_t>> dirty;
        {
            mem_lock<int32_t, mem_lock_type::write> stage(st.slot_table_stage, stream);
            for (size_t i = 0; i < st.table_cap; i++) {
                const int32_t target = i < need ? plan.target_slot_table[i] : -1;
                if (target != st.slot_table_mirror[i]) {
                    stage[i] = target;
                    if (!dirty.empty() && i - dirty.back().second <= 256) {
                        for (size_t j = dirty.back().second; j < i; j++) {
                            stage[j] = st.slot_table_mirror[j];
                        }
                        dirty.back().second = i + 1;
                    } else {
                        dirty.emplace_back(i, i + 1);
                    }
                }
            }
        }
        if (out_of_order) {
            stream.wait_for_events(events);
        }
        for (const auto& [lo, hi] : dirty) {
            st.slot_table->copy_from(stream, *st.slot_table_stage, lo * sizeof(int32_t), lo * sizeof(int32_t), (hi - lo) * sizeof(int32_t), out_of_order);
        }

        const auto& im = inst.get_intermediates_memories();
        OPENVINO_ASSERT(im.size() == kNumInternalBuffers, "[GPU][SealKV] internal buffers are not allocated");
        {
            mem_lock<uint32_t, mem_lock_type::write> w(im[WRITE_TASKS], stream);
            for (size_t i = 0; i < plan.writes.size(); i++) {
                w[3 * i] = plan.writes[i].seq;
                w[(3 * i) + 1] = plan.writes[i].page;
                w[(3 * i) + 2] = static_cast<uint32_t>(plan.writes[i].slot);
            }
        }
        if (!r.generate) {
            mem_lock<uint32_t, mem_lock_type::write> q(im[QTILE_TASKS], stream);
            for (size_t i = 0; i < plan.qtiles.size(); i++) {
                q[2 * i] = plan.qtiles[i].seq;
                q[(2 * i) + 1] = plan.qtiles[i].q_start;
            }
        }
        if (!plan.seals.empty()) {
            mem_lock<uint32_t, mem_lock_type::write> sl(im[SEAL_TASKS], stream);
            for (size_t i = 0; i < plan.seals.size(); i++) {
                const auto& t = plan.seals[i];
                sl[5 * i] = t.seq;
                sl[(5 * i) + 1] = t.page;
                sl[(5 * i) + 2] = static_cast<uint32_t>(t.blk);
                sl[(5 * i) + 3] = static_cast<uint32_t>(t.slot);
                sl[(5 * i) + 4] = t.rows_from_slot;
            }
        }

        auto ev = execute_stage(events, instance, kv_write);
        if (r.generate) {
            ev = execute_stage({ev}, instance, attn_decode);
            ev = execute_stage({ev}, instance, attn_reduce);
        } else {
            ev = execute_stage({ev}, instance, attn_multi);
        }
        // Pages leaving the dense window: they are read as dense rows by this step's attention, sealed afterwards.
        if (!plan.seals.empty()) {
            ev = execute_stage({ev}, instance, seal_prep);
            ev = execute_stage({ev}, instance, seal_viterbi_k);
            if (has_stage(seal_viterbi_v)) {
                ev = execute_stage({ev}, instance, seal_viterbi_v);
            }
            ev = execute_stage({ev}, instance, seal_commit);
        }

        st.step_end_ev = stream.enqueue_marker({});
        if (grew) {
            st.retire_ev = st.step_end_ev;
        }
        for (const auto& [lo, hi] : dirty) {
            for (size_t i = lo; i < hi; i++) {
                st.slot_table_mirror[i] = i < need ? plan.target_slot_table[i] : -1;
            }
        }
        st.shadow.commit(std::move(plan));
        return ev;
    }
};

}  // namespace

bool PagedAttentionSealKV::validate_impl(const program_node& node) const {
    assert(node.is_type<paged_attention>());
    const auto desc = node.as<paged_attention>().get_primitive();
    if (!desc->is_sealkv()) {
        return false;
    }
    const auto& info = node.get_program().get_engine().get_device_info();
    if (info.arch < gpu_arch::xe2 || !qsa::subgroups_available(info)) {
        return false;
    }
    if (desc->k_head_size != skop::kSealKVHeadSize || desc->v_head_size != skop::kSealKVHeadSize || desc->kv_heads_num == 0 ||
        desc->heads_num % desc->kv_heads_num != 0 || desc->heads_num / desc->kv_heads_num > 8) {
        return false;
    }
    if (desc->has_alibi || desc->has_rotated_blocks || desc->has_score_aggregation || desc->has_xattention || desc->has_sink_input || desc->has_adaptive_rkv ||
        desc->has_token_type_ids || desc->has_qq_bias || desc->sliding_window != 0 || !desc->write_kv_cache || !desc->scale_val.has_value() ||
        desc->has_scores_output()) {
        return false;
    }
    for (auto idx : {PAIn::QUERY, PAIn::KEY, PAIn::VALUE}) {
        const auto& l = node.get_input_layout(idx);
        if (l.data_type != ov::element::f16 || l.format != format::bfyx) {
            return false;
        }
    }
    if (node.get_output_layout(0).data_type != ov::element::f16 || node.get_output_layout(0).format != format::bfyx) {
        return false;
    }
    for (const auto& [idx, bits] : {std::make_pair(PAIn::KEY_CACHE, desc->sealkv_k_bits), std::make_pair(PAIn::VALUE_CACHE, desc->sealkv_v_bits)}) {
        const auto& l = node.get_input_layout(idx);
        const auto& ps = l.get_partial_shape();
        if (l.data_type != ov::element::u8 || ps.size() != 4 || ps[1] != static_cast<int64_t>(desc->kv_heads_num) ||
            ps[2] != static_cast<int64_t>(skop::sealkv_cache_rows(bits)) || ps[3] != static_cast<int64_t>(skop::kSealKVCacheRowBytes)) {
            return false;
        }
    }
    const std::initializer_list<PAIn> int_inputs = {PAIn::PAST_LENS, PAIn::SUBSEQUENCE_BEGINS, PAIn::BLOCK_INDICES, PAIn::BLOCK_INDICES_BEGINS};
    return std::all_of(int_inputs.begin(), int_inputs.end(), [&node](PAIn idx) {
        return node.get_input_layout(idx).data_type == ov::element::i32;
    });
}

std::unique_ptr<primitive_impl> PagedAttentionSealKV::create_impl(const program_node& node, const kernel_impl_params& params) const {
    OPENVINO_ASSERT(node.is_type<paged_attention>());
    OPENVINO_ASSERT(params.typed_desc<paged_attention>()->is_sealkv(), "[GPU] ocl::paged_attention::sealkv requires SealKV caches (GPU_KV_CACHE_CODEC)");
    return std::make_unique<PagedAttentionSealKVImpl>(params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::PagedAttentionSealKVImpl)
