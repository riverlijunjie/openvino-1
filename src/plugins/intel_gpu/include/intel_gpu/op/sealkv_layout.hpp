// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SealKV KV cache format (host-only, dependency free): codec selection, page / dense-pool geometry, the Hadamard sign
// mask, the CPTC L=10 codebook and the seal schedule. Shared by the transformation pass, the OpenCL implementation and
// the tests; the constants below are the on-device ABI of the format.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ov::intel_gpu::op {

struct SealKVCodec {
    uint8_t k_bits = 0;
    uint8_t v_bits = 0;
    [[nodiscard]] bool enabled() const {
        return k_bits != 0;
    }
};

/// Values of the GPU_KV_CACHE_CODEC option.
inline bool is_valid_kv_cache_codec(const std::string& v) {
    return v == "NONE" || v == "SEALKV_K4V4" || v == "SEALKV_K4V2" || v == "SEALKV_K2V2";
}

inline SealKVCodec parse_kv_cache_codec(const std::string& v) {
    if (v == "SEALKV_K4V4") {
        return {4, 4};
    }
    if (v == "SEALKV_K4V2") {
        return {4, 2};
    }
    if (v == "SEALKV_K2V2") {
        return {2, 2};
    }
    if (v == "NONE" || v.empty()) {
        return {0, 0};
    }
    throw std::invalid_argument("Unsupported GPU_KV_CACHE_CODEC value: " + v);
}

constexpr size_t kSealKVHeadSize = 128;
constexpr size_t kSealKVPageTokens = 16;
constexpr size_t kSealKVSinkPages = 8;
constexpr size_t kSealKVTailPages = 15;
/// Dense tokens kept at the end of a sequence before a full page is sealed (`N - 240` rule).
constexpr size_t kSealKVTailTokens = 240;
constexpr size_t kSealKVPoolMaxSlots = 768;
constexpr size_t kSealKVCacheRowBytes = 64;
/// Encoder pass 1 (finds the closed-loop boundary state) runs over steps [begin, end) of the row rotated by 64 and
/// backtracks to step 64 (= channel 0). b = 4 (64 states): 32 warm-up steps before the boundary and 32 after it
/// (design U5); b = 2 (256 states) keeps the full 128 steps (the 64-step window costs ~2% median distortion).
constexpr size_t sealkv_pass1_begin(size_t b) {
    return b == 4 ? 32 : 0;
}
constexpr size_t sealkv_pass1_end(size_t b) {
    return b == 4 ? 96 : 128;
}

/// u8 cache page of one (block, kv head, role): payload 16 rows x 16b bytes, 16 BF16 residual scales, 64 B mean codes,
/// BF16 mean scale, zero padding up to 64 B alignment. Port shape: [blocks, kv_heads, 4b + 2, 64].
constexpr size_t sealkv_cache_rows(size_t bits) {
    return (4 * bits) + 2;
}
constexpr size_t sealkv_page_bytes(size_t bits) {
    return (256 * bits) + 128;
}
constexpr size_t sealkv_row_bytes(size_t bits) {
    return kSealKVHeadSize * bits / 8;
}
constexpr size_t sealkv_scale_offset(size_t bits) {
    return 256 * bits;
}
constexpr size_t sealkv_mean_offset(size_t bits) {
    return (256 * bits) + 32;
}
constexpr size_t sealkv_mean_scale_offset(size_t bits) {
    return (256 * bits) + 96;
}

/// f16 halves of one dense-pool slot: [2 roles][kv_heads][16 rows][128].
constexpr size_t sealkv_slot_halfs(size_t kv_heads) {
    return 2 * kv_heads * kSealKVPageTokens * kSealKVHeadSize;
}

/// Sealed pages of a sequence of N tokens: page j >= 8 is sealed once 16 (j + 1) <= N - 240.
constexpr size_t sealkv_sealed_pages(size_t n) {
    if (n < kSealKVTailTokens) {
        return 0;
    }
    const size_t full = (n - kSealKVTailTokens) / kSealKVPageTokens;
    return full > kSealKVSinkPages ? full - kSealKVSinkPages : 0;
}

/// Balanced random sign vector s of the rotation x' = (x H / sqrt(128)) * s: bit c of word c / 32 set => s_c = -1.
/// Fisher-Yates over [1]*64 + [0]*64 driven by splitmix64(seed = 0), j = next() % (i + 1), i = 127..1.
constexpr std::array<uint32_t, 4> kSealKVSignMask = {0x478d6d5fU, 0xb1e42934U, 0xe68d43e5U, 0xadc9d804U};

inline float sealkv_sign(size_t c) {
    return ((kSealKVSignMask[c >> 5] >> (c & 31)) & 1U) != 0 ? -1.0F : 1.0F;
}

/// CPTC product hash of a 10-bit window: 0..126.
constexpr uint32_t sealkv_cptc_hash(uint32_t w) {
    return (((0x39C0U * w) & 0xFFFFU) >> 10) + (((0x4E00U * w) & 0xFFFFU) >> 10);
}

/// E2M5 bytes of the 64 low hash buckets (mirror: V[126 - h] ^ 0x80). Golden of the generator below.
constexpr std::array<uint8_t, 64> kSealKVCptcV64 = {0xf6, 0xf0, 0xed, 0xeb, 0xe9, 0xe7, 0xe6, 0xe5, 0xe4, 0xe3, 0xe2, 0xe1, 0xdf, 0xdd, 0xdc, 0xda,
                                                    0xd8, 0xd7, 0xd5, 0xd4, 0xd3, 0xd1, 0xd0, 0xce, 0xcd, 0xcc, 0xcb, 0xca, 0xc8, 0xc7, 0xc6, 0xc5,
                                                    0xc4, 0xc2, 0xc1, 0xc0, 0xbd, 0xbb, 0xb9, 0xb6, 0xb4, 0xb2, 0xaf, 0xad, 0xab, 0xa9, 0xa7, 0xa4,
                                                    0xa2, 0xa0, 0x9e, 0x9c, 0x99, 0x97, 0x95, 0x93, 0x90, 0x8e, 0x8c, 0x8a, 0x87, 0x85, 0x82, 0x00};

/// E2M5: sign 1 / exponent 2 (bias 1) / mantissa 5, subnormals, |x| bits all ones is NaN.
inline float sealkv_decode_e2m5(uint8_t v) {
    const int e = (v >> 5) & 3;
    const int m = v & 31;
    if (e == 3 && m == 31) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float a = e == 0 ? static_cast<float>(m) / 32.0F : (1.0F + static_cast<float>(m) / 32.0F) * static_cast<float>(1 << (e - 1));
    return (v & 0x80) != 0 ? -a : a;
}

/// Codebook value of a 10-bit window.
inline float sealkv_c10(uint32_t w) {
    const uint32_t h = sealkv_cptc_hash(w & 1023U);
    return h < 64 ? sealkv_decode_e2m5(kSealKVCptcV64[h]) : sealkv_decode_e2m5(kSealKVCptcV64[126 - h] ^ 0x80);
}

}  // namespace ov::intel_gpu::op
