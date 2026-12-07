#pragma once
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace lens_qec {

// =============================================================================
// 1. REAL-TIME NORMALIZED MIN-SUM BP + OSD-0 DECODER (C++20)
//    Supports both uniform channel LLR and per-column error probabilities
//    (for direct integration with Stim Detector Error Models!).
// =============================================================================
struct BpOsdDecoder {
    int m = 0;
    int n = 0;
    int W = 0;       // (m + 63) / 64 bit-packed 64-bit words per column
    int rank_H = 0;  // exact GF(2) rank of H for early OSD-0 termination
    int max_iter = 30;
    float alpha = 0.625f;

    std::vector<std::vector<int>> chk_to_var;
    std::vector<std::vector<int>> var_to_chk;
    std::vector<std::vector<int>> v2c_pos;

    // Reusable working buffers (zero heap allocations during BP + bit-packed OSD-0!)
    std::vector<std::vector<float>> q_v2c;
    std::vector<std::vector<float>> r_c2v;
    std::vector<float> posterior;
    std::vector<int> order;
    std::vector<uint64_t> osd_basis; // m x W bit-packed column echelon basis
    std::vector<uint64_t> osd_comb;  // m x W bit-packed selected-column combinations
    std::vector<uint64_t> osd_cur;   // W words
    std::vector<uint64_t> osd_ccomb; // W words
    std::vector<uint8_t> osd_has_piv;
    std::vector<int> osd_sel_col;

    BpOsdDecoder(int num_checks, int num_vars, const uint8_t* H_rowmajor,
                 int iters = 30, float norm = 0.625f)
        : m(num_checks), n(num_vars), W((num_checks + 63) / 64),
          max_iter(iters), alpha(norm),
          chk_to_var(num_checks), var_to_chk(num_vars), v2c_pos(num_vars),
          q_v2c(num_checks), r_c2v(num_checks), posterior(num_vars),
          order(num_vars),
          osd_basis(size_t(num_checks) * size_t((num_checks + 63) / 64), 0ULL),
          osd_comb(size_t(num_checks) * size_t((num_checks + 63) / 64), 0ULL),
          osd_cur(size_t((num_checks + 63) / 64), 0ULL),
          osd_ccomb(size_t((num_checks + 63) / 64), 0ULL),
          osd_has_piv(num_checks, 0),
          osd_sel_col(num_checks, 0) {
        for (int c = 0; c < m; ++c) {
            const uint8_t* row = H_rowmajor + size_t(c) * n;
            for (int v = 0; v < n; ++v) {
                if (row[v] & 1u) {
                    int pos = int(chk_to_var[c].size());
                    chk_to_var[c].push_back(v);
                    var_to_chk[v].push_back(c);
                    v2c_pos[v].push_back(pos);
                }
            }
            q_v2c[c].assign(chk_to_var[c].size(), 0.0f);
            r_c2v[c].assign(chk_to_var[c].size(), 0.0f);
        }
        // Precompute exact GF(2) rank of H using bit-packed column reduction
        rank_H = 0;
        for (int v = 0; v < n && rank_H < m; ++v) {
            std::memset(osd_cur.data(), 0, size_t(W) * sizeof(uint64_t));
            for (int c : var_to_chk[v]) osd_cur[c >> 6] |= (1ULL << (c & 63));
            int ws = 0;
            while (ws < W) {
                uint64_t word = osd_cur[ws];
                if (!word) { ++ws; continue; }
                int p = (ws << 6) + std::countr_zero(word);
                if (osd_has_piv[p]) {
                    const uint64_t* bp = osd_basis.data() + size_t(p) * W;
                    for (int w = ws; w < W; ++w) osd_cur[w] ^= bp[w];
                } else {
                    std::memcpy(osd_basis.data() + size_t(p) * W, osd_cur.data(), size_t(W) * sizeof(uint64_t));
                    osd_has_piv[p] = 1;
                    ++rank_H;
                    break;
                }
            }
        }
    }

    inline bool check_syndrome(const uint8_t* e, const uint8_t* syn) const {
        for (int c = 0; c < m; ++c) {
            uint8_t s = 0;
            for (int v : chk_to_var[c]) s ^= (e[v] & 1u);
            if (s != (syn[c] & 1u)) return false;
        }
        return true;
    }

    // Decodes a single syndrome vector `syn[m]` into `e_hat[n]`.
    // If `llr_vec != nullptr`, uses per-variable LLR priors `llr_vec[v] = log((1-p_v)/p_v)`.
    // Otherwise uses scalar `llr_scalar` for all variables.
    // Returns true if converged via Min-Sum BP alone, false if OSD-0 fallback ran.
    bool decode_one(const uint8_t* syn, float llr_scalar, const float* llr_vec, uint8_t* e_hat) {
        std::memset(e_hat, 0, size_t(n));
        bool any_s = false;
        for (int c = 0; c < m; ++c) {
            if (syn[c] & 1u) { any_s = true; break; }
        }
        if (!any_s) return true; // Fast path: trivial zero syndrome (~0.1 us)

        // Initialize messages
        for (int c = 0; c < m; ++c) {
            const auto& vars = chk_to_var[c];
            auto& qv = q_v2c[c];
            auto& rc = r_c2v[c];
            for (size_t j = 0; j < vars.size(); ++j) {
                qv[j] = llr_vec ? llr_vec[vars[j]] : llr_scalar;
                rc[j] = 0.0f;
            }
        }

        // Normalized Min-Sum BP iterations
        for (int it = 0; it < max_iter; ++it) {
            for (int c = 0; c < m; ++c) {
                const int deg = int(chk_to_var[c].size());
                if (deg == 0) continue;
                int prod_sgn = (syn[c] & 1u) ? -1 : 1;
                float min1 = 1e30f, min2 = 1e30f;
                int idx1 = -1;
                const auto& qv = q_v2c[c];
                auto& rc = r_c2v[c];
                for (int j = 0; j < deg; ++j) {
                    float q = qv[j];
                    if (q < 0.0f) prod_sgn = -prod_sgn;
                    float aq = std::fabs(q);
                    if (aq < min1) { min2 = min1; min1 = aq; idx1 = j; }
                    else if (aq < min2) { min2 = aq; }
                }
                for (int j = 0; j < deg; ++j) {
                    int s = (qv[j] < 0.0f) ? -prod_sgn : prod_sgn;
                    float mag = (j == idx1) ? min2 : min1;
                    rc[j] = float(s) * alpha * mag;
                }
            }

            for (int v = 0; v < n; ++v) {
                float sum = llr_vec ? llr_vec[v] : llr_scalar;
                const auto& chks = var_to_chk[v];
                const auto& poss = v2c_pos[v];
                for (size_t k = 0; k < chks.size(); ++k) sum += r_c2v[chks[k]][poss[k]];
                posterior[v] = sum;
                e_hat[v] = (sum < 0.0f) ? 1u : 0u;
                for (size_t k = 0; k < chks.size(); ++k) {
                    q_v2c[chks[k]][poss[k]] = sum - r_c2v[chks[k]][poss[k]];
                }
            }
            if (check_syndrome(e_hat, syn)) return true;
        }

        // Bit-packed 64-bit OSD-0 Fallback:
        // Select the lexicographically first `rank_H` linearly independent columns of H
        // sorted by increasing posterior LLR (most error-prone first), and solve H_S * e_S = syn
        // using O(rank_H * W) 64-bit word XORs (orders of magnitude faster on large Stim DEMs!).
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return posterior[a] < posterior[b];
        });

        std::memset(osd_has_piv.data(), 0, size_t(m));
        int r = 0;
        for (int idx = 0; idx < n && r < rank_H; ++idx) {
            const int v = order[idx];
            const auto& chks = var_to_chk[v];
            if (chks.empty()) continue;

            std::memset(osd_cur.data(), 0, size_t(W) * sizeof(uint64_t));
            for (int c : chks) osd_cur[c >> 6] |= (1ULL << (c & 63));
            const int cw_lim = (r >> 6) + 1;
            std::memset(osd_ccomb.data(), 0, size_t(cw_lim) * sizeof(uint64_t));
            osd_ccomb[r >> 6] |= (1ULL << (r & 63));

            int ws = 0;
            while (ws < W) {
                uint64_t word = osd_cur[ws];
                if (!word) { ++ws; continue; }
                int p = (ws << 6) + std::countr_zero(word);
                if (osd_has_piv[p]) {
                    const uint64_t* bp = osd_basis.data() + size_t(p) * W;
                    const uint64_t* cp = osd_comb.data() + size_t(p) * W;
                    for (int w = ws; w < W; ++w) osd_cur[w] ^= bp[w];
                    for (int w = 0; w < cw_lim; ++w) osd_ccomb[w] ^= cp[w];
                } else {
                    std::memcpy(osd_basis.data() + size_t(p) * W, osd_cur.data(), size_t(W) * sizeof(uint64_t));
                    uint64_t* cp = osd_comb.data() + size_t(p) * W;
                    std::memcpy(cp, osd_ccomb.data(), size_t(cw_lim) * sizeof(uint64_t));
                    if (cw_lim < W) std::memset(cp + cw_lim, 0, size_t(W - cw_lim) * sizeof(uint64_t));
                    osd_has_piv[p] = 1;
                    osd_sel_col[r] = v;
                    ++r;
                    break;
                }
            }
        }

        // Solve H_S * x = syn in one O(rank_H * W) pass over the bit-packed echelon basis
        std::memset(osd_cur.data(), 0, size_t(W) * sizeof(uint64_t));
        for (int c = 0; c < m; ++c) {
            if (syn[c] & 1u) osd_cur[c >> 6] |= (1ULL << (c & 63));
        }
        const int sol_w = (r + 63) / 64;
        std::memset(osd_ccomb.data(), 0, size_t(W) * sizeof(uint64_t));
        int ws = 0;
        while (ws < W) {
            uint64_t word = osd_cur[ws];
            if (!word) { ++ws; continue; }
            int p = (ws << 6) + std::countr_zero(word);
            if (!osd_has_piv[p]) break;
            const uint64_t* bp = osd_basis.data() + size_t(p) * W;
            const uint64_t* cp = osd_comb.data() + size_t(p) * W;
            for (int w = ws; w < W; ++w) osd_cur[w] ^= bp[w];
            for (int w = 0; w < sol_w; ++w) osd_ccomb[w] ^= cp[w];
        }

        std::memset(e_hat, 0, size_t(n));
        for (int w = 0; w < sol_w; ++w) {
            uint64_t bits = osd_ccomb[w];
            while (bits) {
                int t = (w << 6) + std::countr_zero(bits);
                if (t < r) e_hat[osd_sel_col[t]] = 1u;
                bits &= (bits - 1);
            }
        }
        return false;
    }
};

// =============================================================================
// 2. EXACT ALGEBRAIC MINIMUM-DISTANCE CERTIFIER (BITMASK BRUTE-FORCE & MITM)
//    Supports m <= 64 checks and k <= 32 logicals (covers [[81,3,5]], [[153,3,6]],
//    [[96,8,8]], [[72,12,6]], etc. in milliseconds with ZERO ISD heuristics!).
// =============================================================================
inline void pack_columns_u64(int m, int n, int k, const uint8_t* H, const uint8_t* L,
                             std::vector<uint64_t>& col, std::vector<uint32_t>& lcol) {
    col.assign(n, 0ULL);
    lcol.assign(n, 0u);
    for (int i = 0; i < m; ++i) {
        const uint8_t* row = H + size_t(i) * n;
        for (int j = 0; j < n; ++j)
            if (row[j] & 1u) col[j] |= (1ULL << i);
    }
    for (int i = 0; i < k; ++i) {
        const uint8_t* row = L + size_t(i) * n;
        for (int j = 0; j < n; ++j)
            if (row[j] & 1u) lcol[j] |= (1u << i);
    }
}

// Exhaustive brute-force over ALL vectors in F_2^n of weight <= 4 (zero symmetry assumptions).
// Returns weight of smallest non-trivial logical found (1..4), 0 if PROVED d >= 5, or -1 on invalid params.
inline int exact_distance_bf_le4(int m, int n, int k, const uint8_t* H, const uint8_t* L,
                                 std::vector<int>& witness) {
    if (m <= 0 || m > 64 || k <= 0 || k > 32 || n <= 0) {
        return -1;
    }
    std::vector<uint64_t> col;
    std::vector<uint32_t> lcol;
    pack_columns_u64(m, n, k, H, L, col, lcol);
    witness.clear();

    for (int i = 0; i < n; ++i)
        if (col[i] == 0ULL && lcol[i] != 0u) { witness = {i}; return 1; }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if ((col[i] ^ col[j]) == 0ULL && (lcol[i] ^ lcol[j]) != 0u) { witness = {i, j}; return 2; }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            uint64_t s2 = col[i] ^ col[j];
            uint32_t l2 = lcol[i] ^ lcol[j];
            for (int t = j + 1; t < n; ++t)
                if ((s2 ^ col[t]) == 0ULL && (l2 ^ lcol[t]) != 0u) { witness = {i, j, t}; return 3; }
        }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            uint64_t s2 = col[i] ^ col[j];
            uint32_t l2 = lcol[i] ^ lcol[j];
            for (int t = j + 1; t < n; ++t) {
                uint64_t s3 = s2 ^ col[t];
                uint32_t l3 = l2 ^ lcol[t];
                for (int u = t + 1; u < n; ++u)
                    if ((s3 ^ col[u]) == 0ULL && (l3 ^ lcol[u]) != 0u) { witness = {i, j, t, u}; return 4; }
            }
        }
    return 0;
}

// Exact Meet-in-the-Middle distance certifier up to `max_w` (supports n <= 256, m <= 64, k <= 32,
// max_w <= 6 with no symmetry, or max_w <= 7 when `reps` contains one verified representative
// from every automorphism orbit!).
// Returns smallest non-trivial logical weight <= max_w, 0 if PROVED d >= max_w + 1, or -1 on invalid params.
inline int exact_distance_mitm(int m, int n, int k, const uint8_t* H, const uint8_t* L,
                               int max_w, const int* reps, int n_reps, std::vector<int>& witness) {
    const bool use_reps = (reps != nullptr && n_reps > 0);
    const int max_supported_w = use_reps ? 7 : 6;
    if (m <= 0 || m > 64 || k <= 0 || k > 32 || n <= 0 || n > 256 || max_w <= 0 || max_w > max_supported_w) {
        return -1;
    }
    if (use_reps) {
        for (int ri = 0; ri < n_reps; ++ri) {
            if (reps[ri] < 0 || reps[ri] >= n) return -1;
        }
    }
    std::vector<uint64_t> col;
    std::vector<uint32_t> lcol;
    pack_columns_u64(m, n, k, H, L, col, lcol);
    witness.clear();

    struct SubE { uint64_t syn; uint32_t lpar; uint32_t idx_pack; uint8_t w; };
    const int eff_w = use_reps ? (max_w - 1) : max_w;
    const int left_w = std::min(3, eff_w / 2);
    const int right_w = eff_w - left_w;

    std::vector<SubE> tbl;
    tbl.push_back({0ULL, 0u, 0u, 0});
    for (int i = 0; i < n; ++i)
        tbl.push_back({col[i], lcol[i], uint32_t(i), 1});
    if (left_w >= 2 || (use_reps && right_w >= 2)) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                tbl.push_back({col[i] ^ col[j], lcol[i] ^ lcol[j], uint32_t(i | (j << 8)), 2});
    }
    if (left_w >= 3 || (use_reps && right_w >= 3)) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                uint64_t s2 = col[i] ^ col[j];
                uint32_t l2 = lcol[i] ^ lcol[j];
                for (int t = j + 1; t < n; ++t)
                    tbl.push_back({s2 ^ col[t], l2 ^ lcol[t], uint32_t(i | (j << 8) | (t << 16)), 3});
            }
    }
    std::sort(tbl.begin(), tbl.end(), [](const SubE& a, const SubE& b) {
        if (a.syn != b.syn) return a.syn < b.syn;
        if (a.w != b.w) return a.w < b.w;
        return a.idx_pack < b.idx_pack;
    });

    int best_w = max_w + 1;

    auto xor_pack_into = [](std::vector<int>& comb, uint32_t pk, uint8_t w) {
        for (int t = 0; t < w; ++t) {
            int idx = int((pk >> (8 * t)) & 255u);
            auto f = std::find(comb.begin(), comb.end(), idx);
            if (f != comb.end()) comb.erase(f);
            else comb.push_back(idx);
        }
    };

    if (!use_reps) {
        auto query = [&](uint64_t qs, uint32_t ql, const std::vector<int>& qv) {
            auto it = std::lower_bound(tbl.begin(), tbl.end(), qs, [](const SubE& x, uint64_t s) { return x.syn < s; });
            while (it != tbl.end() && it->syn == qs) {
                if ((it->lpar ^ ql) != 0u) {
                    std::vector<int> comb = qv;
                    xor_pack_into(comb, it->idx_pack, it->w);
                    if (int(comb.size()) < best_w) {
                        best_w = int(comb.size());
                        std::sort(comb.begin(), comb.end());
                        witness = comb;
                    }
                }
                ++it;
            }
        };
        for (int i = 0; i < n; ++i) query(col[i], lcol[i], {i});
        if (right_w >= 2) {
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    query(col[i] ^ col[j], lcol[i] ^ lcol[j], {i, j});
        }
        if (right_w >= 3) {
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j) {
                    uint64_t s2 = col[i] ^ col[j];
                    uint32_t l2 = lcol[i] ^ lcol[j];
                    for (int t = j + 1; t < n; ++t)
                        query(s2 ^ col[t], l2 ^ lcol[t], {i, j, t});
                }
        }
    } else {
        for (int ri = 0; ri < n_reps; ++ri) {
            int rep = reps[ri];
            uint64_t cr = col[rep];
            uint32_t lr = lcol[rep];
            for (const auto& e : tbl) {
                if (e.w > eff_w) continue;
                uint64_t target = cr ^ e.syn;
                auto it = std::lower_bound(tbl.begin(), tbl.end(), target, [](const SubE& x, uint64_t s) { return x.syn < s; });
                while (it != tbl.end() && it->syn == target) {
                    if ((lr ^ e.lpar ^ it->lpar) != 0u) {
                        std::vector<int> comb = {rep};
                        xor_pack_into(comb, e.idx_pack, e.w);
                        xor_pack_into(comb, it->idx_pack, it->w);
                        if (int(comb.size()) < best_w) {
                            best_w = int(comb.size());
                            std::sort(comb.begin(), comb.end());
                            witness = comb;
                        }
                    }
                    ++it;
                }
            }
        }
    }
    return (best_w <= max_w) ? best_w : 0;
}

// =============================================================================
// 3. HIGH-SPEED CODE-CAPACITY MONTE CARLO BENCHMARK (IN-PROCESS C++20)
// =============================================================================
struct BenchResult {
    int logical_errors = 0;
    int bp_converged = 0;
    double mean_us_per_shot = 0.0;
};

inline BenchResult bench_code_capacity(
    BpOsdDecoder& dec, int k, const uint8_t* L_rowmajor,
    double p_phys, int shots, uint32_t seed
) {
    std::vector<std::vector<int>> L_rows(k);
    for (int l = 0; l < k; ++l) {
        const uint8_t* row = L_rowmajor + size_t(l) * dec.n;
        for (int v = 0; v < dec.n; ++v)
            if (row[v] & 1u) L_rows[l].push_back(v);
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const float llr = float(std::log((1.0 - p_phys) / p_phys));

    std::vector<uint8_t> err(dec.n), syn(dec.m), ehat(dec.n);
    int log_errs = 0, bp_ok = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < shots; ++s) {
        for (int v = 0; v < dec.n; ++v) err[v] = (u01(rng) < p_phys) ? 1u : 0u;
        for (int c = 0; c < dec.m; ++c) {
            uint8_t sv = 0;
            for (int v : dec.chk_to_var[c]) sv ^= err[v];
            syn[c] = sv;
        }
        if (dec.decode_one(syn.data(), llr, nullptr, ehat.data())) ++bp_ok;
        bool fail = false;
        for (int l = 0; l < k; ++l) {
            uint8_t par = 0;
            for (int v : L_rows[l]) par ^= (err[v] ^ ehat[v]);
            if (par) { fail = true; break; }
        }
        if (fail) ++log_errs;
    }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / std::max(shots, 1);
    return {log_errs, bp_ok, us};
}

} // namespace lens_qec
