// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// CPU reference of SealKV (format: intel_gpu/op/sealkv_layout.hpp): rotation with the GPU operation order, block mean
// record, residual scale, two-pass closed-loop Viterbi and its exact small-scale oracle, window decode, and attention in
// the rotated domain.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "intel_gpu/op/sealkv_layout.hpp"
#include "openvino/core/type/float16.hpp"

namespace sealkv_ref {

using namespace ov::intel_gpu::op;
constexpr size_t D = kSealKVHeadSize;

inline float f16_round(float x) {
    return static_cast<float>(ov::float16(x));
}

inline uint16_t bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x40);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// Orthonormal FWHT-128 with the operation order of sk_fwht (lane-internal stages, then cross-lane, then the scale).
inline void fwht128(float* x) {
    for (size_t h = 1; h < 8; h <<= 1) {
        for (size_t l = 0; l < 16; l++) {
            for (size_t i = 0; i < 8; i++) {
                if ((i & h) == 0) {
                    const float a = x[8 * l + i];
                    const float b = x[8 * l + i + h];
                    x[8 * l + i] = a + b;
                    x[8 * l + i + h] = a - b;
                }
            }
        }
    }
    for (size_t m = 1; m < 16; m <<= 1) {
        float y[D];
        std::memcpy(y, x, sizeof(y));
        for (size_t l = 0; l < 16; l++) {
            for (size_t i = 0; i < 8; i++) {
                const float p = y[8 * (l ^ m) + i];
                x[8 * l + i] = (l & m) ? p - y[8 * l + i] : y[8 * l + i] + p;
            }
        }
    }
    for (size_t c = 0; c < D; c++) {
        x[c] *= 0.08838834764831845f;
    }
}

inline void rotate(float* x) {
    fwht128(x);
    for (size_t c = 0; c < D; c++) {
        x[c] *= sealkv_sign(c);
    }
}

inline void unrotate(float* x) {
    for (size_t c = 0; c < D; c++) {
        x[c] *= sealkv_sign(c);
    }
    fwht128(x);
}

/// Rotated f16 row as the kernels store it.
inline std::array<float, D> rotated_f16(const float* x) {
    std::array<float, D> r;
    std::copy(x, x + D, r.begin());
    rotate(r.data());
    for (auto& v : r) {
        v = f16_round(v);
    }
    return r;
}

/// 10-bit window of channel d of a packed row of 128 b-bit symbols (LSB-first, cyclic within the row).
inline uint32_t window(const uint8_t* row, size_t d, size_t b) {
    uint32_t w = 0;
    for (size_t i = 0; i < 10; i++) {
        const size_t pos = (d * b + i) % (D * b);
        w |= ((row[pos >> 3] >> (pos & 7)) & 1u) << i;
    }
    return w;
}

struct PassResult {
    float cost;
    int state;
};

/// One trellis pass over steps [d_begin, d_end) of z (rotated by 64 when rot); init / fin < 0 = ANY; symbols of steps
/// >= keep_from in sym.
inline PassResult viterbi_pass(const float* z, size_t b, bool rot, int init, int fin, size_t d_begin, size_t d_end, size_t keep_from, uint8_t* sym) {
    const int S = 1 << (10 - b);
    std::vector<float> cc(S), cn(S);
    std::vector<uint8_t> pred(D * S);
    for (int k = 0; k < S; k++) {
        cc[k] = (init < 0 || k == init) ? 0.0F : std::numeric_limits<float>::infinity();
    }
    for (size_t d = d_begin; d < d_end; d++) {
        const float zd = z[rot ? ((d + 64) & (D - 1)) : d];
        for (int n = 0; n < S; n++) {
            float best = std::numeric_limits<float>::infinity();
            int arg = 0;
            for (int lo = 0; lo < (1 << b); lo++) {
                const uint32_t w = (static_cast<uint32_t>(n) << b) | static_cast<uint32_t>(lo);
                const float df = zd - sealkv_c10(w);
                const float cand = std::fma(df, df, cc[w & (S - 1)]);
                if (cand < best) {
                    best = cand;
                    arg = lo;
                }
            }
            cn[n] = best;
            pred[d * S + n] = static_cast<uint8_t>(arg);
        }
        std::swap(cc, cn);
    }
    int n = fin;
    if (fin < 0) {
        n = 0;
        for (int k = 1; k < S; k++) {
            if (cc[k] < cc[n]) {
                n = k;
            }
        }
    }
    const float total = cc[n];
    for (size_t d = d_end; d-- > keep_from;) {
        const int lo = pred[d * S + n];
        sym[d] = static_cast<uint8_t>(lo);
        n = ((n << b) | lo) & (S - 1);
    }
    return {total, n};
}

inline std::vector<uint8_t> pack(const uint8_t* sym, size_t b) {
    std::vector<uint8_t> row(D * b / 8, 0);
    for (size_t d = 0; d < D; d++) {
        for (size_t i = 0; i < b; i++) {
            const size_t pos = d * b + i;
            row[pos >> 3] |= static_cast<uint8_t>(((sym[d] >> i) & 1u) << (pos & 7));
        }
    }
    return row;
}

/// Production two-pass closed-loop encoder: returns the packed row and its cost.
inline std::vector<uint8_t> encode_two_pass(const float* z, size_t b, float* cost) {
    uint8_t sym[D] = {};
    const auto p1 = viterbi_pass(z, b, true, -1, -1, sealkv_pass1_begin(b), sealkv_pass1_end(b), 64, sym);
    const auto p2 = viterbi_pass(z, b, false, p1.state, p1.state, 0, D, 0, sym);
    if (cost) {
        *cost = p2.cost;
    }
    return pack(sym, b);
}

/// Exact oracle (small tests only): best closed path over all boundary states.
inline std::vector<uint8_t> encode_exact(const float* z, size_t b, float* cost) {
    const int S = 1 << (10 - b);
    float best = std::numeric_limits<float>::infinity();
    std::vector<uint8_t> best_row;
    for (int s = 0; s < S; s++) {
        uint8_t sym[D] = {};
        const auto p = viterbi_pass(z, b, false, s, s, 0, D, 0, sym);
        if (p.cost < best) {
            best = p.cost;
            best_row = pack(sym, b);
        }
    }
    if (cost) {
        *cost = best;
    }
    return best_row;
}

inline float distortion(const float* z, const uint8_t* row, size_t b) {
    double s = 0;
    for (size_t d = 0; d < D; d++) {
        const double df = z[d] - sealkv_c10(window(row, d, b));
        s += df * df;
    }
    return static_cast<float>(s);
}

/// Sealed representation of one role page (16 rotated rows).
struct SealedPage {
    size_t bits = 4;
    std::array<uint8_t, 128> mean_code{};  ///< u[c] in 0..15
    uint16_t mean_scale = 0;               ///< BF16 m
    std::array<uint16_t, 16> row_scale{};  ///< BF16 a = rho / 2
    std::array<std::vector<uint8_t>, 16> codes;
};

/// Sum over 128 channels in the order of the seal kernels: sequential partial sums of the 8 channels of each of the 16
/// lanes, then an xor butterfly over the lanes.
inline float lane_tree_sum(const float* v) {
    std::array<float, 16> p{};
    for (size_t l = 0; l < 16; l++) {
        p[l] = v[8 * l];
        for (size_t i = 1; i < 8; i++) {
            p[l] += v[8 * l + i];
        }
    }
    for (size_t m = 1; m < 16; m <<= 1) {
        std::array<float, 16> q{};
        for (size_t l = 0; l < 16; l++) {
            q[l] = p[l] + p[l ^ m];
        }
        p = q;
    }
    return p[0];
}

/// Residual of one row against the block mean: rho, the BF16 scale a = rho / 2 and the f16 trellis input z.
struct RowResidual {
    float rho = 0.0F;
    uint16_t a = 0;
    std::array<float, D> z{};
};

inline RowResidual row_residual(const float* x, const float* mu_hat) {
    RowResidual res;
    float e[D];
    float d2[D];
    for (size_t c = 0; c < D; c++) {
        e[c] = x[c] - mu_hat[c];
    }
    const float avg = lane_tree_sum(e) / static_cast<float>(D);
    for (size_t c = 0; c < D; c++) {
        d2[c] = (e[c] - avg) * (e[c] - avg);
    }
    res.rho = std::max(std::sqrt(lane_tree_sum(d2) / static_cast<float>(D)), 1e-12F);
    res.a = bf16_rne(res.rho / 2.0F);
    for (size_t c = 0; c < D; c++) {
        res.z[c] = f16_round(2.0F * e[c] / res.rho);
    }
    return res;
}

/// Block mean record of a page (codes, BF16 scale) without the trellis encoding.
inline SealedPage page_mean(const std::array<std::array<float, D>, 16>& x, size_t b) {
    SealedPage pg;
    pg.bits = b;
    std::array<float, D> mu{};
    float mabs = 0.0F;
    for (size_t c = 0; c < D; c++) {
        float t[16];
        for (size_t r = 0; r < 16; r++) {
            t[r] = x[r][c];
        }
        for (size_t w = 1; w < 16; w <<= 1) {
            for (size_t r = 0; r + w < 16; r += 2 * w) {
                t[r] = t[r] + t[r + w];
            }
        }
        mu[c] = t[0] * (1.0F / 16.0F);
        mabs = std::max(mabs, std::fabs(mu[c]));
    }
    pg.mean_scale = bf16_rne(mabs / 7.0F);
    const float mf = bf16_to_f32(pg.mean_scale);
    for (size_t c = 0; c < D; c++) {
        const int u = mf == 0.0F ? 8 : std::clamp(static_cast<int>(std::nearbyint(mu[c] / std::max(mf, 1e-30F))) + 8, 0, 15);
        pg.mean_code[c] = static_cast<uint8_t>(u);
    }
    return pg;
}

inline float mean_hat(const SealedPage& pg, size_t c);

inline SealedPage seal_page(const std::array<std::array<float, D>, 16>& x, size_t b) {
    SealedPage pg = page_mean(x, b);
    std::array<float, D> mu_hat{};
    for (size_t c = 0; c < D; c++) {
        mu_hat[c] = mean_hat(pg, c);
    }
    for (size_t r = 0; r < 16; r++) {
        const auto res = row_residual(x[r].data(), mu_hat.data());
        pg.row_scale[r] = res.a;
        pg.codes[r] = encode_two_pass(res.z.data(), b, nullptr);
    }
    return pg;
}

/// Parses one u8 cache page (layout of sealkv_layout.hpp).
inline SealedPage parse_page(const uint8_t* page, size_t b) {
    SealedPage pg;
    pg.bits = b;
    const size_t rb = sealkv_row_bytes(b);
    for (size_t r = 0; r < 16; r++) {
        pg.codes[r].assign(page + r * rb, page + (r + 1) * rb);
        pg.row_scale[r] = static_cast<uint16_t>(page[sealkv_scale_offset(b) + 2 * r] | (page[sealkv_scale_offset(b) + 2 * r + 1] << 8));
    }
    for (size_t c = 0; c < D; c++) {
        pg.mean_code[c] = static_cast<uint8_t>((page[sealkv_mean_offset(b) + c / 2] >> (4 * (c & 1))) & 15);
    }
    pg.mean_scale = static_cast<uint16_t>(page[sealkv_mean_scale_offset(b)] | (page[sealkv_mean_scale_offset(b) + 1] << 8));
    return pg;
}

inline float mean_hat(const SealedPage& pg, size_t c) {
    return bf16_to_f32(pg.mean_scale) * static_cast<float>(static_cast<int>(pg.mean_code[c]) - 8);
}

inline std::array<float, D> decode_row(const SealedPage& pg, size_t r) {
    std::array<float, D> out{};
    const float a = bf16_to_f32(pg.row_scale[r]);
    for (size_t c = 0; c < D; c++) {
        out[c] = a * sealkv_c10(window(pg.codes[r].data(), c, pg.bits)) + mean_hat(pg, c);
    }
    return out;
}

/// Attention of one query row over rows [0, n) in the rotated domain (keys / values given rotated), output rotated
/// back. q is the original (unrotated) query; scale applied after the rotation.
inline std::array<float, D> attention(const float* q, const std::vector<const float*>& k_rot, const std::vector<const float*>& v_rot, float scale) {
    float qr[D];
    std::copy(q, q + D, qr);
    rotate(qr);
    for (auto& v : qr) {
        v *= scale;
    }
    const size_t n = k_rot.size();
    std::vector<double> l(n);
    double mx = -std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < n; t++) {
        double s = 0;
        for (size_t c = 0; c < D; c++) {
            s += static_cast<double>(qr[c]) * k_rot[t][c];
        }
        l[t] = s;
        mx = std::max(mx, s);
    }
    double z = 0;
    std::array<double, D> o{};
    for (size_t t = 0; t < n; t++) {
        const double p = std::exp(l[t] - mx);
        z += p;
        for (size_t c = 0; c < D; c++) {
            o[c] += p * v_rot[t][c];
        }
    }
    std::array<float, D> out{};
    for (size_t c = 0; c < D; c++) {
        out[c] = static_cast<float>(o[c] / z);
    }
    unrotate(out.data());
    return out;
}

// Generator of the CPTC codebook golden (kSealKVCptcV64) from the truncated-normal bucket means.
constexpr double kPi = 3.14159265358979323846;

/// Nearest E2M5 value, ties to the even mantissa.
inline uint8_t round_e2m5(double x) {
    const uint8_t s = x < 0 ? 0x80 : 0;
    const double a = std::fabs(x);
    double best_d = std::numeric_limits<double>::infinity();
    uint8_t best = 0;
    for (int code = 0; code < 127; code++) {
        const double d = std::fabs(static_cast<double>(sealkv_decode_e2m5(static_cast<uint8_t>(code))) - a);
        if (d < best_d - 1e-15 || (std::fabs(d - best_d) <= 1e-15 && (code & 1) == 0 && (best & 1) == 1)) {
            best_d = d;
            best = static_cast<uint8_t>(code);
        }
    }
    return s | best;
}

/// Polynomial with coefficients k[0] (highest degree) .. k[N - 1] by Horner's rule.
template <size_t N>
constexpr double horner(const double (&k)[N], double v) {
    double r = k[0];
    for (size_t i = 1; i < N; i++) {
        r = (r * v) + k[i];
    }
    return r;
}

/// Standard normal quantile (Acklam's rational approximation refined by one Halley step).
inline double normal_quantile(double p) {
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    static constexpr double a[] =
        {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
    static constexpr double c[] =
        {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    double x = 0.0;
    if (p < 0.02425) {
        const double q = std::sqrt(-2 * std::log(p));
        x = horner(c, q) / ((horner(d, q) * q) + 1);
    } else if (p > 1 - 0.02425) {
        const double q = std::sqrt(-2 * std::log(1 - p));
        x = -horner(c, q) / ((horner(d, q) * q) + 1);
    } else {
        const double q = p - 0.5;
        const double r = q * q;
        x = (horner(a, r) * q) / ((horner(b, r) * r) + 1);
    }
    for (int i = 0; i < 2; i++) {
        const double e = (0.5 * std::erfc(-x / std::sqrt(2.0))) - p;
        const double u = e * std::sqrt(2 * kPi) * std::exp(x * x / 2);
        x = x - (u / (1 + (x * u / 2)));
    }
    return x;
}

/// Generator of kSealKVCptcV64: truncated-normal bucket means (x2) of the 127 hash buckets, rounded to E2M5.
inline std::array<uint8_t, 64> generate_cptc_v64() {
    std::array<int, 127> count{};
    for (uint32_t w = 0; w < 1024; w++) {
        count[sealkv_cptc_hash(w)]++;
    }
    auto pdf = [](double x) {
        return std::isinf(x) ? 0.0 : std::exp(-x * x / 2) / std::sqrt(2 * kPi);
    };
    std::array<uint8_t, 64> v{};
    double g = 0.0;
    for (size_t h = 0; h < 64; h++) {
        const double lo = g;
        const double hi = g + (count[h] / 1024.0);
        g = hi;
        v[h] = round_e2m5(2 * (pdf(normal_quantile(lo)) - pdf(normal_quantile(hi))) / (hi - lo));
    }
    return v;
}

}  // namespace sealkv_ref
