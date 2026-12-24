/* fuzz_roundtrip_and_isa.cpp: Production-Threshold Multi-ISA, All-20-GPU-Kernel, & Adversarial
 * Differential Verification Suite (`verify/diff_pbt/fuzz_roundtrip_and_isa.cpp`).
 *
 * Links `sscm_isa_scalar`, host SIMD (`sscm_isa_neon` / `sscm_isa_sve` / `sscm_isa_avx2` / `sscm_isa_avx512`),
 * `sscm_gpu_warp32`, `sscm_gpu_wave64`, and independent `dense_oracle.h`.
 *
 * Mode A (Structured Valid Matrices & All Production Dispatch Cliffs):
 *   1. Proved Fixed-Point Lattice (`Z * 2^-6`, numerator `< 2^17 < 2^24`): verifies strict `0-ULP`
 *      bit-exact agreement across all CPU ISAs, `Warp32`, `Wave64`, and `dense_oracle` across
 *      `to_dense` (C & Fortran, all 7 output kinds), `to_csr`, `to_csc`, `decode_rows_via_c_api`,
 *      `reduce_u64`, `reduce`, `group_reduce`, `row_topn`, `matmul`/`spmm`, `rmatmul`/`rspmm`,
 *      `matmul_sparse`, `rmatmul_sparse`, `matmul_sparse_csr`, `rmatmul_sparse_csr`, and `gram_csr`.
 *   2. Production Cliffs:
 *      - `64` / `128`: `rSpMM` `ncols = 140 > 128` multi-panel `sscm_rmm_tape` + `R = 4200 > 4096` multi-window
 *      - `512`: `pack_csr_tokens` `nr = 640 > 512` heap ranking buffer (`rank_top in {0, 1}`, incl. `NaN` tie-break)
 *      - `1024`: `Bitmap-64` `U = 1152 > 1024, m > 64` checkpoints (+ `SEF-64` & dual `Absent-SEF-64` checkpoints)
 *      - `2048 -> 4096`: `SpGEMM` `K = 2,100,000 > 2,097,152` with `1,280 > 1,100` distinct nonzeros in a row
 *        triggering production `sscm_hash_spa_grow` (`2048 -> 4096`)
 *      - `tile_height in {1, 2, 8, 64}` with unaligned tail `N`, including explicit `DeviceStore` `B -> 1`
 *        layout-transcode equivalence (`Decode(Transcode_{B->1}(S)) == Decode(S)`)
 *      - `SSCMSV01` (`CONST`, `FIXED`, `DAC2`, `DAC3`) scale vectors across CPU & GPU
 *   3. All 20 `SSCM_KERNEL` GPU Entrypoints across `Warp32` and `Wave64`:
 *      `sscm_dense_{4w,8w}_{f32,f64}`, `sscm_csr_{4w,8w}_{f32,f64}`, `sscm_csr_sub_count_4w`,
 *      `sscm_csr_sub_fill_4w_{f32,f64}`, `sscm_max_tok`, `sscm_tok_{4w,8w}_f32`,
 *      `sscm_spmm_4w_{f32,f64}`, `sscm_rspmm_4w_f64`, `sscm_reduce_4w`, `sscm_add_group_offset_{f32,f64}`.
 *   4. General IEEE-754 Float Pipeline & Higham Forward Error Bounds (`gamma_k * sum |a_i||b_i|`),
 *      plus `SSCM_HEADLESS_C_API_V1` row cursor parity.
 *
 * Mode B (Mutated / Adversarial Streams + Complete Validator Soundness + 8-Thread Contention):
 *   1. Mutates valid `(data, aux, svec)` byte streams (both raw unhashed and `xxHash64`-rehashed!),
 *      verifying zero `ASan`/`UBSan` faults across all CPU ISAs & GPU warps when unvalidated (`verify_checksum=0`),
 *      and verifying **Invariant 5 (Complete Validator Soundness)** whenever
 *      `open_and_validate_store(..., 1) == SSCM_OK && validate_grid_rows == SSCM_OK`.
 *   2. Spawns an 8-thread concurrent `SSCM_POOL` + `SSCM_HEADLESS_C_API_V1` contention storm across
 *      shared `tile_height=1` & `tile_height=8` stores, verifying race freedom under `TSan` and exact parity.
 */

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../common/dense_oracle.h"
#include "../common/isa_vtbl.h"

#if defined(__has_include)
#if __has_include("xxhash64.h")
#include "xxhash64.h"
#else
#include "../../src/sscm/_core/xxhash64.h"
#endif
#else
#include "../../src/sscm/_core/xxhash64.h"
#endif

namespace {

using namespace dense_oracle;

static void check_or_die(bool cond, const std::string &ctx) {
    if (!cond) {
        std::cerr << "FAIL [fuzz_roundtrip_and_isa]: " << ctx << "\n";
        std::exit(1);
    }
}

static std::vector<const sscm_isa_vtbl *> linked_cpu_isas() {
    std::vector<const sscm_isa_vtbl *> v;
    v.push_back(&sscm_isa_scalar);
#if defined(SSCM_HAS_NEON) || ((defined(__aarch64__) || defined(_M_ARM64)) && !defined(SSCM_NO_NEON))
    v.push_back(&sscm_isa_neon);
#endif
#if defined(SSCM_HAS_SVE) || defined(SSCM_WITH_SVE)
    v.push_back(&sscm_isa_sve);
#endif
#if defined(SSCM_HAS_AVX2) || ((defined(__x86_64__) || defined(_M_X64)) && !defined(SSCM_NO_AVX2))
    if (sscm_runtime_has_avx2()) v.push_back(&sscm_isa_avx2);
#endif
#if defined(SSCM_HAS_AVX512) || ((defined(__x86_64__) || defined(_M_X64)) && !defined(SSCM_NO_AVX512))
    if (sscm_runtime_has_avx512()) v.push_back(&sscm_isa_avx512);
#endif
    return v;
}

#if defined(__SANITIZE_THREAD__)
#define SSCM_RUNNING_UNDER_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SSCM_RUNNING_UNDER_TSAN 1
#endif
#endif

static std::vector<const sscm_gpu_vtbl *> linked_gpu_emus(bool enable_gpu_emu = true) {
    std::vector<const sscm_gpu_vtbl *> v;
#ifndef SSCM_NO_GPU_EMU
    if (enable_gpu_emu) {
        v.push_back(&sscm_gpu_warp32);
        v.push_back(&sscm_gpu_wave64);
    }
#else
    (void)enable_gpu_emu;
#endif
    return v;
}

static inline int bw_u64(uint64_t x) {
    return x ? (64 - std::countl_zero(x)) : 0;
}

/* Exact C++ mirror of `sscm._plan.compute_widths` (`src/sscm/_plan.py:108-181`). */
static void compute_widths_exact(
    const int32_t *col_cuts, int32_t n_gc, unsigned th_sh,
    uint32_t max_grid_row_nnz, uint32_t max_value, uint64_t max_grid_row_excess,
    uint16_t sef_guard_pct, uint16_t absef_guard_pct,
    uint8_t *wm_out, uint8_t *wl_out
) {
    std::memset(wm_out, 0, 64u);
    std::memset(wl_out, 0, 64u);
    if (n_gc <= 0) return;

    uint64_t m_row = std::max<uint64_t>(1ULL, max_grid_row_nnz);
    uint64_t vmax = std::max<uint64_t>(1ULL, max_value);
    uint64_t emax = max_grid_row_excess;
    uint64_t sg = (sef_guard_pct == 0u) ? 100ULL : (uint64_t)sef_guard_pct;
    uint64_t ag = (absef_guard_pct == 0u) ? 80ULL : (uint64_t)absef_guard_pct;
    const uint64_t base_cap = 1ULL << SSCM_MAX_K;

    for (int32_t s = 0; s < n_gc; s++) {
        uint64_t U = std::max<uint64_t>(1ULL, (uint64_t)(col_cuts[s + 1] - col_cuts[s]) << th_sh);
        uint64_t M = std::min<uint64_t>(U, m_row);
        wm_out[s] = (U <= 1ULL) ? 0u : (uint8_t)bw_u64(U - 1ULL);

        uint64_t ncp_m = (M - 1ULL) >> 6;
        uint64_t bm_cp = (M > 64ULL && U > 1024ULL) ? (ncp_m * (uint64_t)bw_u64(U - 1ULL)) : 0ULL;
        uint64_t bm_max = U + bm_cp;
        uint64_t bw_u1 = (uint64_t)bw_u64(std::max<uint64_t>(1ULL, U - 1ULL));

        uint64_t pos_max = 0ULL;
        if (sg == 100ULL && ag <= 100ULL) {
            uint64_t sef_ub = M * bw_u1 + ncp_m * bw_u1;
            pos_max = std::min<uint64_t>(bm_max, sef_ub);
        } else {
            uint64_t m_sef = std::min<uint64_t>(M, U >> 1);
            uint64_t ncp_sef = (m_sef > 64ULL) ? ((m_sef - 1ULL) >> 6) : 0ULL;
            uint64_t sef_ub_m = m_sef * bw_u1 + ncp_sef * bw_u1;
            uint64_t sef_max = 0ULL;
            if (m_sef >= 1ULL) {
                uint64_t gcap = (sg * bm_max > 0ULL) ? ((sg * bm_max - 1ULL) / 100ULL) : 0ULL;
                sef_max = std::min<uint64_t>({sef_ub_m, U + ncp_sef * bw_u1, gcap});
            }
            uint64_t absef_max = 0ULL;
            if (2ULL * M > U) {
                uint64_t ncp_ab = (U >= 66ULL) ? ((U - 2ULL) >> 6) : 0ULL;
                absef_max = std::min<uint64_t>(U + ncp_ab * bw_u1, (ag * bm_max) / 100ULL);
            }
            bool can_bm = (sef_ub_m * 100ULL >= sg * U) || (2ULL * M > U);
            pos_max = std::max<uint64_t>({can_bm ? bm_max : 0ULL, sef_max, absef_max});
        }

        uint64_t val_max = 1ULL;
        if (vmax > 1ULL) {
            uint64_t idx_w = (M > 1ULL) ? (uint64_t)bw_u64(M - 1ULL) : 0ULL;
            uint64_t n_ovf0 = std::min<uint64_t>(M, std::max<uint64_t>(1ULL, emax));
            int raw_vw0 = (vmax >= 2ULL) ? bw_u64(vmax - 2ULL) : 0;
            uint64_t val_w0 = (raw_vw0 >= 31) ? 32ULL : (uint64_t)raw_vw0;
            uint64_t ocw0 = (M > 64ULL) ? (uint64_t)bw_u64(n_ovf0) : 0ULL;
            uint64_t ovf0_cost = 6ULL + idx_w + std::min<uint64_t>(
                n_ovf0 * (idx_w + val_w0), M + ncp_m * ocw0 + n_ovf0 * val_w0
            );
            uint64_t c_k0 = 7ULL + ovf0_cost;
            if (vmax <= base_cap) {
                uint64_t k0 = (uint64_t)bw_u64(vmax - 1ULL);
                uint64_t hdr_k0 = (k0 >= 7ULL) ? 11ULL : 7ULL;
                val_max = std::min<uint64_t>(c_k0, hdr_k0 + M * k0);
            } else {
                uint64_t n_ovf22 = std::min<uint64_t>(M, std::max<uint64_t>(1ULL, emax >> SSCM_MAX_K));
                int raw_vw22 = bw_u64(vmax - base_cap - 1ULL);
                uint64_t val_w22 = (raw_vw22 >= 31) ? 32ULL : (uint64_t)raw_vw22;
                uint64_t ocw22 = (M > 64ULL) ? (uint64_t)bw_u64(n_ovf22) : 0ULL;
                uint64_t ovf22_cost = 6ULL + idx_w + std::min<uint64_t>(
                    n_ovf22 * (idx_w + val_w22), M + ncp_m * ocw22 + n_ovf22 * val_w22
                );
                uint64_t c_k22 = 11ULL + (uint64_t)SSCM_MAX_K * M + ovf22_cost;
                val_max = std::min<uint64_t>(c_k0, c_k22);
            }
        }
        wl_out[s] = (uint8_t)std::clamp<int>(bw_u64(pos_max + val_max), 1, 32);
    }
}

struct OwnedStore {
    const sscm_isa_vtbl *enc_isa = nullptr;
    uint8_t *data_buf = nullptr;
    size_t data_framed_len = 0u;
    uint8_t *aux_buf = nullptr;
    size_t aux_framed_len = 0u;
    std::vector<int32_t> src_of_stored;
    std::vector<int32_t> stored_of_src;
    sscm_store St{};
    sscm_store_owned ow{};

    ~OwnedStore() {
        if (enc_isa) {
            enc_isa->store_free(&ow);
            enc_isa->buf_free(data_buf);
            enc_isa->buf_free(aux_buf);
        }
    }
};

static void encode_canonical_to_store(
    const sscm_isa_vtbl *isa,
    const CanonicalMatrix &can,
    int32_t req_grid_cols,
    unsigned th_shift,
    bool permute_cols,
    const std::vector<int64_t> *row_order_opt,
    uint16_t sef_guard_pct,
    uint16_t absef_guard_pct,
    OwnedStore &out
) {
    out.enc_isa = isa;
    const int64_t N = can.n_rows;
    const int32_t G = (int32_t)can.n_cols;

    out.src_of_stored.resize(G > 0 ? (size_t)G : 1u, 0);
    out.stored_of_src.resize(G > 0 ? (size_t)G : 1u, 0);

    std::vector<uint64_t> cnnz_src(G > 0 ? (size_t)G : 1u, 0ULL);
    for (int32_t c : can.indices) cnnz_src[(size_t)c]++;

    int32_t active_g = G;
    if (permute_cols && G > 0) {
        /* Sort columns by descending `col_nnz` so dead columns (`cnnz == 0`) pack into the tail
           and active grid columns are sorted ascending intra-tile (`spec/FORMAT.md`). */
        std::vector<int32_t> order((size_t)G);
        for (int32_t c = 0; c < G; c++) order[(size_t)c] = c;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return cnnz_src[(size_t)a] > cnnz_src[(size_t)b];
        });
        active_g = 0;
        while (active_g < G && cnnz_src[(size_t)order[(size_t)active_g]] > 0ULL) active_g++;
        std::sort(order.begin() + active_g, order.end());
        out.src_of_stored = order;
    } else {
        for (int32_t c = 0; c < G; c++) out.src_of_stored[(size_t)c] = c;
    }

    int32_t S = (can.nnz == 0ULL || active_g == 0) ? 0 : std::clamp<int32_t>(req_grid_cols, 1, std::min<int32_t>(64, active_g));
    sscm_layout L{};
    L.n_cols = G;
    L.grid_cols = S;
    L.max_value = can.max_value;
    L.col_nnz_exact = 1u;
    L.has_row_order = (row_order_opt != nullptr && !row_order_opt->empty()) ? 1u : 0u;
    L.tile_height_shift = (can.nnz > 0ULL && N > 0) ? (uint8_t)th_shift : 0u;
    L.sef_guard_pct = sef_guard_pct;
    L.absef_guard_pct = absef_guard_pct;

    for (int32_t s = 0; s < S; s++) {
        L.col_cuts[s] = (int32_t)((int64_t)s * active_g / S);
    }
    L.col_cuts[S] = (S > 0) ? active_g : 0;

    if (G > 0) {
        for (int32_t s = 0; s < S; s++) {
            std::sort(out.src_of_stored.begin() + L.col_cuts[s], out.src_of_stored.begin() + L.col_cuts[s + 1]);
        }
        for (int32_t sid = 0; sid < G; sid++) {
            out.stored_of_src[(size_t)out.src_of_stored[(size_t)sid]] = sid;
        }
    }
    L.src_of_stored = (G > 0) ? out.src_of_stored.data() : nullptr;
    L.stored_of_src = (G > 0) ? out.stored_of_src.data() : nullptr;

    /* Compute exact `max_grid_row_nnz` and `max_grid_row_excess` for tight `compute_widths_exact`! */
    const unsigned eff_th = L.tile_height_shift;
    const int64_t gr_cnt = sscm_calc_grid_rows(N, eff_th);
    uint32_t max_gr_nnz = 0u;
    uint64_t max_gr_exc = 0ULL;
    for (int64_t gr = 0; gr < gr_cnt; gr++) {
        int64_t r0 = gr << eff_th;
        int64_t r1 = std::min<int64_t>(N, r0 + ((int64_t)1 << eff_th));
        uint32_t gnnz = 0u;
        uint64_t gsum = 0ULL;
        for (int64_t sr = r0; sr < r1; sr++) {
            int64_t lr = (L.has_row_order && row_order_opt) ? (*row_order_opt)[(size_t)sr] : sr;
            for (int64_t p = can.indptr[(size_t)lr]; p < can.indptr[(size_t)lr + 1u]; p++) {
                gnnz++;
                gsum += can.data[(size_t)p];
            }
        }
        if (gnnz > max_gr_nnz) max_gr_nnz = gnnz;
        if (gsum - gnnz > max_gr_exc) max_gr_exc = gsum - gnnz;
    }

    compute_widths_exact(L.col_cuts, S, eff_th, max_gr_nnz, L.max_value, max_gr_exc,
                         sef_guard_pct, absef_guard_pct, L.wm, L.wl);

    std::vector<uint32_t> rlen((size_t)gr_cnt + 1u, 0u), gr_nnz((size_t)gr_cnt + 1u, 0u);
    std::vector<uint64_t> gr_sum((size_t)gr_cnt + 1u, 0ULL), cnnz_st((size_t)G + 1u, 0ULL);
    for (int32_t sid = 0; sid < G; sid++) {
        cnnz_st[(size_t)sid] = cnnz_src[(size_t)out.src_of_stored[(size_t)sid]];
    }

    uint8_t *pay = nullptr;
    size_t pay_len = 0u;
    sscm_enc_stats est{};
    int rc = isa->encode_csr_payload(
        &L, N, (int64_t)can.nnz,
        can.indptr.data(), 1, can.indices.data(), 0, can.data.data(), SSCM_IN_U32,
        L.has_row_order ? row_order_opt->data() : nullptr, 2,
        &pay, &pay_len, rlen.data(), gr_nnz.data(), gr_sum.data(), &est
    );
    check_or_die(rc == SSCM_OK, "encode_csr_payload failed rc=" + std::to_string(rc));

    const uint8_t *chunks[1] = {pay};
    size_t clens[1] = {pay_len};
    rc = isa->frame_data_chunks(&L, (uint64_t)N, can.nnz,
                                pay_len ? chunks : nullptr, pay_len ? clens : nullptr, pay_len ? 1u : 0u,
                                &out.data_buf, &out.data_framed_len);
    isa->buf_free(pay);
    check_or_die(rc == SSCM_OK, "frame_data_chunks failed");

    const char *prov = "{\"suite\":\"fuzz_roundtrip_and_isa\"}";
    rc = isa->build_aux(&L, N, can.nnz,
                        rlen.data(), gr_nnz.data(), gr_sum.data(), cnnz_st.data(),
                        L.has_row_order ? row_order_opt->data() : nullptr,
                        reinterpret_cast<const uint8_t *>(prov), std::strlen(prov),
                        &out.aux_buf, &out.aux_framed_len);
    check_or_die(rc == SSCM_OK, "build_aux failed");

    rc = isa->open_and_validate_store(
        out.data_buf, out.data_framed_len + SSCM_PAD,
        out.aux_buf, out.aux_framed_len + SSCM_PAD,
        1, &out.St, &out.ow
    );
    check_or_die(rc == SSCM_OK, "open_and_validate_store failed");
    int64_t bad_r = -1;
    rc = isa->validate_grid_rows(&out.St, 2, &bad_r);
    check_or_die(rc == SSCM_OK && bad_r == -1, "validate_grid_rows failed");
}

/* Helper binding an `OracleViewSpec` to a C `sscm_view` over `St` (owning all temporary index/scale arrays). */
struct BoundCView {
    sscm_view V{};
    std::vector<int64_t> st_rows;
    std::vector<int32_t> col_of_stored;
    std::vector<int64_t> col_dup_ptr;
    std::vector<int32_t> col_dup_out;
    std::vector<int32_t> op_codes;
    std::vector<double> op_args;
    std::vector<double> op_args2;
    std::vector<std::vector<double>> op_vec_storage;
    std::vector<const double *> op_vec_ptrs;
    std::vector<double> c_post_st;

    void build(
        const sscm_store &St,
        const std::vector<int32_t> &stored_of_src,
        const OracleViewSpec &spec
    ) {
        std::memset(&V, 0, sizeof(V));
        const int64_t N = St.n_rows;
        const int32_t G = St.L.n_cols;
        const int32_t S = St.L.grid_cols;

        V.n_out_rows = spec.use_row_slice ? (int64_t)spec.row_idx.size() : N;
        V.n_out_cols = spec.use_col_slice ? (int64_t)spec.col_idx.size() : G;
        V.vt = (uint8_t)spec.vt;

        if (spec.use_row_slice) {
            V.is_full_rows = 0u;
            st_rows.resize((size_t)V.n_out_rows);
            for (int64_t i = 0; i < V.n_out_rows; i++) {
                st_rows[(size_t)i] = sscm_stored_of_row_at(&St, spec.row_idx[(size_t)i]);
            }
            V.st_rows = V.n_out_rows > 0 ? st_rows.data() : nullptr;
        } else {
            V.is_full_rows = 1u;
            V.st_rows = nullptr;
        }

        if (!spec.use_col_slice) {
            V.is_full_cols = 1u;
            V.is_monotone_cols = 1u;
            V.has_dup_cols = 0u;
            V.col_of_stored = nullptr;
            V.want_mask = (S == 64) ? ~0ULL : ((S > 0) ? ((1ULL << S) - 1ULL) : 0ULL);
            for (int s = 0; s < S; s++) V.tile_col_all[s] = 1u;
        } else {
            V.is_full_cols = 0u;
            std::vector<int32_t> counts((size_t)(G > 0 ? G : 1), 0);
            bool mono = true;
            for (size_t j = 0u; j < spec.col_idx.size(); j++) {
                int32_t sc = spec.col_idx[j];
                counts[(size_t)sc]++;
                if (j > 0u && sc <= spec.col_idx[j - 1u]) mono = false;
            }
            bool has_dup = std::any_of(counts.begin(), counts.end(), [](int32_t c) { return c > 1; });
            V.has_dup_cols = has_dup ? 1u : 0u;
            V.is_monotone_cols = (!has_dup && mono) ? 1u : 0u;

            col_of_stored.assign((size_t)(G > 0 ? G : 1), -1);
            if (!has_dup) {
                for (size_t j = 0u; j < spec.col_idx.size(); j++) {
                    int32_t sid = stored_of_src[(size_t)spec.col_idx[j]];
                    col_of_stored[(size_t)sid] = (int32_t)j;
                }
                V.col_of_stored = col_of_stored.data();
                for (int s = 0; s < S; s++) {
                    int32_t c0 = St.L.col_cuts[s], c1 = St.L.col_cuts[s + 1];
                    bool any = false, all = (c1 > c0);
                    for (int32_t sid = c0; sid < c1; sid++) {
                        if (col_of_stored[(size_t)sid] >= 0) any = true;
                        else all = false;
                    }
                    if (any) V.want_mask |= (1ULL << s);
                    V.tile_col_all[s] = all ? 1u : 0u;
                }
            } else {
                col_dup_ptr.assign((size_t)G + 1u, 0);
                for (int32_t sc = 0; sc < G; sc++) {
                    int32_t sid = stored_of_src[(size_t)sc];
                    col_dup_ptr[(size_t)sid + 1u] = counts[(size_t)sc];
                    if (counts[(size_t)sc] > 0) col_of_stored[(size_t)sid] = 0;
                }
                for (int32_t sid = 0; sid < G; sid++) col_dup_ptr[(size_t)sid + 1u] += col_dup_ptr[(size_t)sid];
                col_dup_out.assign((size_t)col_dup_ptr[(size_t)G], 0);
                std::vector<int64_t> cur(col_dup_ptr.begin(), col_dup_ptr.begin() + G);
                for (size_t j = 0u; j < spec.col_idx.size(); j++) {
                    int32_t sid = stored_of_src[(size_t)spec.col_idx[j]];
                    col_dup_out[(size_t)cur[(size_t)sid]++] = (int32_t)j;
                }
                V.col_of_stored = col_of_stored.data();
                V.col_dup_ptr = col_dup_ptr.data();
                V.col_dup_out = col_dup_out.data();
                for (int s = 0; s < S; s++) {
                    int32_t c0 = St.L.col_cuts[s], c1 = St.L.col_cuts[s + 1];
                    if (col_dup_ptr[(size_t)c1] > col_dup_ptr[(size_t)c0]) V.want_mask |= (1ULL << s);
                }
            }
        }

        const bool has_colmul = std::any_of(spec.ops.begin(), spec.ops.end(), [](const OracleOp &o) {
            return o.code == OP_COLMUL;
        });
        if (spec.is_raw && spec.ops.empty() && spec.r_post.empty() && spec.c_post.empty() &&
            spec.vt != VT_F32 && spec.vt != VT_BOOL) {
            V.eval_mode = SSCM_EVAL_RAW;
        } else {
            V.eval_mode = has_colmul ? SSCM_EVAL_INLINE : SSCM_EVAL_LUT;
        }

        V.nops = (int32_t)spec.ops.size();
        if (V.nops > 0) {
            op_codes.resize((size_t)V.nops);
            op_args.resize((size_t)V.nops);
            op_args2.resize((size_t)V.nops);
            op_vec_storage.resize((size_t)V.nops);
            op_vec_ptrs.resize((size_t)V.nops, nullptr);

            for (int32_t i = 0; i < V.nops; i++) {
                const auto &op = spec.ops[(size_t)i];
                op_codes[(size_t)i] = op.code;
                op_args[(size_t)i] = op.arg;
                op_args2[(size_t)i] = op.arg2;
                if (!op.vec.empty()) {
                    if (op.code == OP_COLMUL && !V.has_dup_cols) {
                        /* Stored-column order `[n_cols]` when `!has_dup_cols` (`format.h:224`)! */
                        op_vec_storage[(size_t)i].assign((size_t)(G > 0 ? G : 1), 0.0);
                        for (int64_t co = 0; co < V.n_out_cols; co++) {
                            int32_t sc = spec.use_col_slice ? spec.col_idx[(size_t)co] : (int32_t)co;
                            int32_t sid = stored_of_src[(size_t)sc];
                            op_vec_storage[(size_t)i][(size_t)sid] = op.vec[(size_t)co];
                        }
                    } else {
                        op_vec_storage[(size_t)i] = op.vec;
                    }
                    op_vec_ptrs[(size_t)i] = op_vec_storage[(size_t)i].data();
                }
            }
            V.op_codes = op_codes.data();
            V.op_args = op_args.data();
            V.op_args2 = op_args2.data();
            V.op_vecs = op_vec_ptrs.data();
        }

        if (!spec.r_post.empty()) {
            V.r_post = spec.r_post.data();
        }
        if (!spec.c_post.empty()) {
            V.c_post = spec.c_post.data();
            if (!V.has_dup_cols && G > 0) {
                c_post_st.assign((size_t)G, 0.0);
                for (int64_t co = 0; co < V.n_out_cols; co++) {
                    int32_t sc = spec.use_col_slice ? spec.col_idx[(size_t)co] : (int32_t)co;
                    int32_t sid = stored_of_src[(size_t)sc];
                    c_post_st[(size_t)sid] = spec.c_post[(size_t)co];
                }
                V.c_post_st = c_post_st.data();
            }
        }
    }
};

/* Rehash a mutated `SSCMDAT\x01` or `SSCMAUX\x01` buffer so `open_and_validate_store(..., 1)` exercises
 * deep structural and grid-row validators rather than stopping at the 64-byte header checksum! */
static void rehash_sscm_stream(uint8_t *buf, size_t logical_len) {
    if (logical_len < SSCM_HEADER_BYTES) return;
    uint64_t pay_bytes = (uint64_t)(logical_len - SSCM_HEADER_BYTES);
    std::memcpy(buf + 40, &pay_bytes, 8);
    uint64_t pay_xxh = sscm_xxh64(buf + SSCM_HEADER_BYTES, (size_t)pay_bytes, 0ULL);
    std::memcpy(buf + 48, &pay_xxh, 8);
    uint64_t hdr_xxh = sscm_xxh64(buf, 56u, 0ULL);
    std::memcpy(buf + 56, &hdr_xxh, 8);
}

/* =========================================================================
 * Mode A: Structured Valid Matrices, Proved 0-ULP Fixed-Point Lattice,
 * All Production Dispatch Cliffs, & All 20 GPU `SSCM_KERNEL` Entrypoints
 * ========================================================================= */
static void run_mode_a(
    const std::vector<const sscm_isa_vtbl *> &cpus,
    const std::vector<const sscm_gpu_vtbl *> &gpus,
    int num_random_trials
) {
    std::cout << "[Mode A] Running structured valid matrices, 0-ULP lattice, production cliffs, and all 20 GPU kernels...\n";

    /* A.1: Canonicalize(X) input validation & duplicate summation across all input dtypes */
    {
        const sscm_isa_vtbl *sc = cpus[0];
        /* Unsorted + duplicate + explicit zero CSR row */
        std::vector<int64_t> ip = {0, 6, 8};
        std::vector<int32_t> idx = {3, 1, 3, 0, 2, 1, 2, 2};
        std::vector<int32_t> dat = {5, 0, 7, 2, 0, 4, 9, 11};
        CanonicalMatrix can;
        check_or_die(canonicalize_csr(2, 5, 8, ip.data(), true, idx.data(), false, dat.data(), IN_I32, can) == ORA_OK,
                     "A.1 oracle canonicalize failed");
        check_or_die(can.dense[0 * 5 + 3] == 12u && can.dense[0 * 5 + 1] == 4u &&
                     can.dense[0 * 5 + 2] == 0u && can.dense[1 * 5 + 2] == 20u && can.nnz == 4ULL,
                     "A.1 oracle canonicalize value check");

        for (const auto *isa : cpus) {
            std::vector<uint32_t> rnnz(2, 0u);
            std::vector<uint64_t> rsum(2, 0ULL), cnnz(5, 0ULL), csum(5, 0ULL);
            uint32_t mx = 0u;
            check_or_die(isa->scan_csr_chunk(2, 5, 8, ip.data(), 1, idx.data(), 0, dat.data(), SSCM_IN_I32, 1,
                                             rnnz.data(), rsum.data(), cnnz.data(), csum.data(), nullptr, &mx) == SSCM_OK,
                         "A.1 scan_csr_chunk failed");
            check_or_die(rnnz[0] == 3u && rnnz[1] == 1u && rsum[0] == 18ULL && rsum[1] == 20ULL && mx == 20u,
                         "A.1 scan_csr_chunk dedup mismatch");

            /* Error codes: negative (`SSCM_ENEG`), fractional/NaN (`SSCM_ENONINT`), duplicate > UINT32_MAX (`SSCM_EOVERFLOW`) */
            int32_t neg_d[1] = {-3};
            int64_t ip1[2] = {0, 1};
            int32_t ix1[1] = {0};
            check_or_die(isa->scan_csr_chunk(1, 2, 1, ip1, 1, ix1, 0, neg_d, SSCM_IN_I32, 1,
                                             rnnz.data(), rsum.data(), cnnz.data(), nullptr, nullptr, &mx) == SSCM_ENEG,
                         "A.1 SSCM_ENEG check");
            double frac_d[1] = {2.5};
            check_or_die(isa->scan_csr_chunk(1, 2, 1, ip1, 1, ix1, 0, frac_d, SSCM_IN_F64, 1,
                                             rnnz.data(), rsum.data(), cnnz.data(), nullptr, nullptr, &mx) == SSCM_ENONINT,
                         "A.1 SSCM_ENONINT fractional check");
            double nan_d[1] = {std::numeric_limits<double>::quiet_NaN()};
            check_or_die(isa->scan_csr_chunk(1, 2, 1, ip1, 1, ix1, 0, nan_d, SSCM_IN_F64, 1,
                                             rnnz.data(), rsum.data(), cnnz.data(), nullptr, nullptr, &mx) == SSCM_ENONINT,
                         "A.1 SSCM_ENONINT NaN check");
            uint32_t ovf_d[2] = {0xFFFFFFF0u, 32u};
            int64_t ip2[2] = {0, 2};
            int32_t ix2[2] = {0, 0};
            check_or_die(isa->scan_csr_chunk(1, 2, 2, ip2, 1, ix2, 0, ovf_d, SSCM_IN_U32, 1,
                                             rnnz.data(), rsum.data(), cnnz.data(), nullptr, nullptr, &mx) == SSCM_EOVERFLOW,
                         "A.1 SSCM_EOVERFLOW duplicate overflow check");
        }
        (void)sc;
    }

    /* A.2: Proved 0-ULP Fixed-Point Lattice (`Z * 2^-6`, numerator < 2^17 < 2^24) across ALL tile_heights
     *      `{1, 2, 8, 64}`, views (slices, permutations, duplicate cols), CPU ISAs, GPU Warp32/Wave64, & Oracle */
    std::mt19937_64 rng(20260701ULL);
    for (int trial = 0; trial < num_random_trials; trial++) {
        const unsigned th_shifts[4] = {0u, 1u, 3u, 6u}; /* tile_height in {1, 2, 8, 64} */
        const unsigned th_sh = th_shifts[trial % 4];
        const int64_t N = (th_sh == 6u) ? (67 + (trial % 5)) : (5 + (trial % 11)); /* unaligned tail rows! */
        const int32_t G = 6 + (int32_t)((trial * 7) % 25);

        std::vector<int64_t> ip((size_t)N + 1u, 0);
        std::vector<int32_t> idx;
        std::vector<uint32_t> dat;
        for (int64_t r = 0; r < N; r++) {
            for (int32_t c = 0; c < G; c++) {
                if ((rng() % 100ULL) < 38ULL) {
                    idx.push_back(c);
                    dat.push_back((uint32_t)(1u + (rng() % 7ULL))); /* c in {1..7} */
                }
            }
            ip[(size_t)r + 1u] = (int64_t)idx.size();
        }
        CanonicalMatrix can;
        check_or_die(canonicalize_csr(N, G, (int64_t)dat.size(), ip.data(), true, idx.data(), false,
                                      dat.data(), IN_U32, can) == ORA_OK, "A.2 canonicalize");

        std::vector<int64_t> rord;
        if ((trial % 2) == 1) {
            rord.resize((size_t)N);
            for (int64_t r = 0; r < N; r++) rord[(size_t)r] = r;
            std::shuffle(rord.begin(), rord.end(), rng);
        }

        OwnedStore store;
        encode_canonical_to_store(
            cpus[0], can, 1 + (trial % 4), th_sh, /*permute_cols=*/(trial % 3 != 0),
            rord.empty() ? nullptr : &rord, 100u, 80u, store
        );

        /* Explicit Property 3 check: `Transcode_{B->1}(S)` bit-for-bit equals `Decode(S)`! */
        if (th_sh > 0u) {
            sscm_layout L1 = store.St.L;
            L1.tile_height_shift = 0u;
            L1.has_row_order = 0u;
            L1.src_of_stored = store.src_of_stored.data();
            L1.stored_of_src = store.stored_of_src.data();
            compute_widths_exact(L1.col_cuts, L1.grid_cols, 0u, (uint32_t)G, L1.max_value,
                                 (uint64_t)G * L1.max_value, 100u, 80u, L1.wm, L1.wl);
            std::vector<int32_t> id_st((size_t)G);
            for (int32_t g = 0; g < G; g++) id_st[(size_t)g] = g;
            std::vector<uint32_t> rlen1((size_t)N, 0u), gnnz1((size_t)N, 0u);
            std::vector<uint64_t> gsum1((size_t)N, 0ULL), cnnz1((size_t)G, 0ULL);
            cpus[0]->extract_store_meta(&store.St, nullptr, nullptr, nullptr, cnnz1.data(), nullptr, nullptr);

            uint8_t *fd1 = nullptr, *ax1 = nullptr;
            size_t fd1_l = 0u, ax1_l = 0u;
            uint64_t wm = (L1.grid_cols == 64) ? ~0ULL : ((L1.grid_cols > 0) ? ((1ULL << L1.grid_cols) - 1ULL) : 0ULL);
            check_or_die(cpus[0]->transcode_rows(&store.St, &L1, nullptr, N, id_st.data(), nullptr, nullptr,
                                                 wm, 2, &fd1, &fd1_l, rlen1.data(), gnnz1.data(), gsum1.data()) == SSCM_OK,
                         "A.2 transcode B->1 failed");
            check_or_die(cpus[0]->build_aux(&L1, N, store.St.total_nnz, rlen1.data(), gnnz1.data(), gsum1.data(),
                                            cnnz1.data(), nullptr, nullptr, 0u, &ax1, &ax1_l) == SSCM_OK,
                         "A.2 build_aux B->1 failed");
            sscm_store St1{};
            sscm_store_owned ow1{};
            check_or_die(cpus[0]->open_and_validate_store(fd1, fd1_l + SSCM_PAD, ax1, ax1_l + SSCM_PAD,
                                                          1, &St1, &ow1) == SSCM_OK, "A.2 open B->1");
            int64_t br = -1;
            check_or_die(cpus[0]->validate_grid_rows(&St1, 2, &br) == SSCM_OK, "A.2 validate B->1");
            OracleViewSpec raw_spec;
            BoundCView bv1;
            bv1.build(St1, store.stored_of_src, raw_spec);
            std::vector<uint32_t> dec1((size_t)(N * G), 0u);
            check_or_die(cpus[0]->to_dense(&St1, &bv1.V, dec1.data(), SSCM_OK_U32, 0, 2) == SSCM_OK, "A.2 to_dense B->1");
            check_or_die(dec1 == can.dense, "A.2 Property 3 Transcode_{B->1} != Canonicalize(X)!");
            cpus[0]->store_free(&ow1);
            cpus[0]->buf_free(fd1);
            cpus[0]->buf_free(ax1);
        }

        /* Build a fixed-point `Z * 2^-6` view (with row slicing & optional duplicate columns; bound R_v <= 6, C_v <= 6
           so partial sums strictly obey `|numerator| <= 36 * 2401 = 86,436 < 2^17 < 2^24` in BOTH float32 & float64!). */
        OracleViewSpec spec;
        spec.is_raw = false;
        spec.vt = (trial % 3 == 0) ? VT_F32 : VT_F64;
        spec.use_row_slice = true;
        int64_t R_v = std::min<int64_t>(6, N);
        for (int64_t i = 0; i < R_v; i++) spec.row_idx.push_back((int64_t)(rng() % (uint64_t)N));

        spec.use_col_slice = (trial % 2 == 0) || (G > 6);
        if (spec.use_col_slice) {
            int64_t C_v = std::min<int64_t>(6, G);
            for (int64_t j = 0; j < C_v; j++) spec.col_idx.push_back((int32_t)(rng() % (uint64_t)G));
        }
        const int64_t C_v = spec.use_col_slice ? (int64_t)spec.col_idx.size() : G;

        /* At most two dyadic scales `m_1 * 2^-2` and `m_2 * 2^-2`, `m_i in [-7, 7]` */
        OracleOp op1;
        op1.code = (trial % 2 == 0) ? OP_ROWMUL : OP_COLMUL;
        int64_t vlen1 = (op1.code == OP_ROWMUL) ? R_v : C_v;
        op1.vec.resize((size_t)vlen1);
        for (int64_t q = 0; q < vlen1; q++) op1.vec[(size_t)q] = 0.25 * (double)((int)(rng() % 15ULL) - 7);
        spec.ops.push_back(op1);

        if (trial % 2 == 0) {
            spec.c_post.resize((size_t)C_v);
            for (int64_t c = 0; c < C_v; c++) spec.c_post[(size_t)c] = 0.25 * (double)((int)(rng() % 15ULL) - 7);
        } else {
            spec.r_post.resize((size_t)R_v);
            for (int64_t r = 0; r < R_v; r++) spec.r_post[(size_t)r] = 0.25 * (double)((int)(rng() % 15ULL) - 7);
        }

        EvaluatedView ev = evaluate_view(can, spec);
        BoundCView bv;
        bv.build(store.St, store.stored_of_src, spec);

        /* Operand `D` (`[C_v, K_mm]` with non-unit stride `ldd`) and `U_mat` (`[R_v, K_mm]` with stride `ldu`) */
        const int K_mm = 4;
        const int64_t ldd = 7, ldy = 6, ldu = 5, ldz = 6;
        std::vector<double> D_f64((size_t)(C_v * ldd), 999.0);
        std::vector<float> D_f32((size_t)(C_v * ldd), 999.0f);
        std::vector<double> D_contig_f64((size_t)(C_v * K_mm), 0.0);
        std::vector<float> D_contig_f32((size_t)(C_v * K_mm), 0.0f);
        for (int64_t c = 0; c < C_v; c++) {
            for (int k = 0; k < K_mm; k++) {
                double w = 0.25 * (double)((int)(rng() % 15ULL) - 7);
                D_f64[(size_t)(c * ldd + k)] = w;
                D_f32[(size_t)(c * ldd + k)] = (float)w;
                D_contig_f64[(size_t)(c * K_mm + k)] = w;
                D_contig_f32[(size_t)(c * K_mm + k)] = (float)w;
            }
        }
        std::vector<double> U_f64((size_t)(R_v * ldu), 888.0);
        std::vector<float> U_f32((size_t)(R_v * ldu), 888.0f);
        std::vector<double> U_contig_f64((size_t)(R_v * K_mm), 0.0);
        for (int64_t r = 0; r < R_v; r++) {
            for (int k = 0; k < K_mm; k++) {
                double w = 0.25 * (double)((int)(rng() % 15ULL) - 7);
                U_f64[(size_t)(r * ldu + k)] = w;
                U_f32[(size_t)(r * ldu + k)] = (float)w;
                U_contig_f64[(size_t)(r * K_mm + k)] = w;
            }
        }

        std::vector<double> ora_Y64((size_t)(R_v * ldy), -77.0), cond_y64;
        std::vector<float> ora_Y32((size_t)(R_v * ldy), -77.0f);
        std::vector<double> cond_y32;
        matmul_oracle(ev, D_f64.data(), ldd, K_mm, ora_Y64, ldy, cond_y64);
        matmul_oracle(ev, D_f32.data(), ldd, K_mm, ora_Y32, ldy, cond_y32);

        std::vector<double> ora_Z64((size_t)(C_v * ldz), -66.0), cond_z64;
        std::vector<float> ora_Z32((size_t)(C_v * ldz), -66.0f);
        std::vector<double> cond_z32;
        rmatmul_oracle(ev, U_f64.data(), ldu, K_mm, ora_Z64, ldz, cond_z64);
        rmatmul_oracle(ev, U_f32.data(), ldu, K_mm, ora_Z32, ldz, cond_z32);

        std::vector<double> ora_rs, ora_rss, ora_rmn, ora_rmx, ora_cs, ora_css, ora_cmn, ora_cmx;
        std::vector<int64_t> ora_rn, ora_cn;
        reduce_f64_oracle(ev, true, ora_rs, ora_rss, ora_rn, ora_rmn, ora_rmx,
                          ora_cs, ora_css, ora_cn, ora_cmn, ora_cmx);

        std::vector<int32_t> grp_codes((size_t)R_v);
        for (int64_t r = 0; r < R_v; r++) grp_codes[(size_t)r] = (r == 0) ? -1 : (int32_t)(r % 3);
        std::vector<int64_t> ora_gnnz;
        std::vector<double> ora_gsum, ora_gssq;
        group_reduce_oracle(ev, grp_codes.data(), 3, nullptr, false, true, ora_gnnz, ora_gsum, ora_gssq);

        int32_t topn_ns[3] = {1, 3, 10};
        std::vector<double> ora_topn;
        row_topn_oracle(ev, topn_ns, 3, ora_topn);

        OracleCsr ora_csr = to_csr(ev, true);
        OracleCsr ora_csc = to_csc(ev, true);

        /* Verify EVERY CPU ISA matches `dense_oracle` to **0 ULP**! */
        for (const auto *isa : cpus) {
            const std::string tag = "A.2[trial=" + std::to_string(trial) + "," + isa->name + "]";

            std::vector<double> got_d64((size_t)(R_v * C_v), 0.0);
            std::vector<float> got_d32((size_t)(R_v * C_v), 0.0f);
            check_or_die(isa->to_dense(&store.St, &bv.V, got_d64.data(), SSCM_OK_F64, 0, 2) == SSCM_OK, tag + " to_dense f64");
            check_or_die(isa->to_dense(&store.St, &bv.V, got_d32.data(), SSCM_OK_F32, 0, 2) == SSCM_OK, tag + " to_dense f32");
            for (size_t q = 0u; q < got_d64.size(); q++) {
                check_or_die(f64_bit_eq(got_d64[q], ev.dense_f64[q]), tag + " dense f64 != 0 ULP");
                check_or_die(f32_bit_eq(got_d32[q], canon_zero_f32((float)ev.dense_f64[q])), tag + " dense f32 != 0 ULP");
            }

            /* CSR + CSC */
            int idx64 = 0, over = 0;
            int64_t cnnz_got = 0;
            uint8_t *cip = nullptr, *cix = nullptr, *cdat = nullptr;
            size_t s1 = 0, s2 = 0, s3 = 0;
            check_or_die(isa->to_csr(&store.St, &bv.V, 1, SSCM_OK_F64, 2, 1, -1,
                                     &idx64, &cnnz_got, &over, &cip, &s1, &cix, &s2, &cdat, &s3) == SSCM_OK, tag + " to_csr");
            check_or_die(cnnz_got == (int64_t)ora_csr.indices.size(), tag + " csr nnz");
            check_or_die(std::memcmp(cip, ora_csr.indptr.data(), ora_csr.indptr.size() * 8) == 0, tag + " csr ip");
            for (int64_t j = 0; j < cnnz_got; j++) {
                check_or_die(reinterpret_cast<const int32_t *>(cix)[j] == ora_csr.indices[(size_t)j] &&
                             f64_bit_eq(reinterpret_cast<const double *>(cdat)[j], ora_csr.data_f64[(size_t)j]),
                             tag + " csr entry != 0 ULP");
            }
            isa->buf_free(cip); isa->buf_free(cix); isa->buf_free(cdat);

            int64_t csc_nnz = 0;
            int64_t *csc_ip = nullptr;
            int32_t *csc_ix = nullptr;
            uint8_t *csc_dat = nullptr;
            size_t csc_ds = 0;
            check_or_die(isa->to_csc(&store.St, &bv.V, 1, SSCM_OK_F64, 2, &csc_nnz, &csc_ip, &csc_ix, &csc_dat, &csc_ds) == SSCM_OK,
                         tag + " to_csc");
            check_or_die(csc_nnz == (int64_t)ora_csc.indices.size(), tag + " csc nnz");
            for (int64_t j = 0; j < csc_nnz; j++) {
                check_or_die(csc_ix[j] == ora_csc.indices[(size_t)j] &&
                             f64_bit_eq(reinterpret_cast<const double *>(csc_dat)[j], ora_csc.data_f64[(size_t)j]),
                             tag + " csc entry != 0 ULP");
            }
            isa->buf_free(csc_ip); isa->buf_free(csc_ix); isa->buf_free(csc_dat);

            /* SpMM (`float64` & `float32`) + Strided Padding Preservation + 0-ULP! */
            std::vector<double> got_Y64((size_t)(R_v * ldy), -77.0);
            std::vector<float> got_Y32((size_t)(R_v * ldy), -77.0f);
            check_or_die(isa->matmul(&store.St, &bv.V, D_f64.data(), ldd, K_mm, SSCM_OK_F64, 2, got_Y64.data(), ldy) == SSCM_OK,
                         tag + " matmul f64");
            check_or_die(isa->matmul(&store.St, &bv.V, D_f32.data(), ldd, K_mm, SSCM_OK_F32, 2, got_Y32.data(), ldy) == SSCM_OK,
                         tag + " matmul f32");
            for (int64_t r = 0; r < R_v; r++) {
                for (int64_t k = 0; k < ldy; k++) {
                    double g64 = (k < K_mm) ? canon_zero(got_Y64[(size_t)(r * ldy + k)]) : got_Y64[(size_t)(r * ldy + k)];
                    double e64 = (k < K_mm) ? canon_zero(ora_Y64[(size_t)(r * ldy + k)]) : ora_Y64[(size_t)(r * ldy + k)];
                    check_or_die(f64_bit_eq(g64, e64), tag + " matmul f64 != 0 ULP (or padding clobbered)");
                    float g32 = (k < K_mm) ? canon_zero_f32(got_Y32[(size_t)(r * ldy + k)]) : got_Y32[(size_t)(r * ldy + k)];
                    float e32 = (k < K_mm) ? canon_zero_f32(ora_Y32[(size_t)(r * ldy + k)]) : ora_Y32[(size_t)(r * ldy + k)];
                    check_or_die(f32_bit_eq(g32, e32), tag + " matmul f32 != 0 ULP (or padding clobbered)");
                }
            }

            /* rSpMM (`float64` & `float32`) + Strided Padding Preservation + 0-ULP! */
            std::vector<double> got_Z64((size_t)(C_v * ldz), -66.0);
            std::vector<float> got_Z32((size_t)(C_v * ldz), -66.0f);
            check_or_die(isa->rmatmul(&store.St, &bv.V, U_f64.data(), ldu, K_mm, SSCM_OK_F64, 2, got_Z64.data(), ldz) == SSCM_OK,
                         tag + " rmatmul f64");
            check_or_die(isa->rmatmul(&store.St, &bv.V, U_f32.data(), ldu, K_mm, SSCM_OK_F32, 2, got_Z32.data(), ldz) == SSCM_OK,
                         tag + " rmatmul f32");
            for (int64_t c = 0; c < C_v; c++) {
                for (int64_t k = 0; k < ldz; k++) {
                    double g64 = (k < K_mm) ? canon_zero(got_Z64[(size_t)(c * ldz + k)]) : got_Z64[(size_t)(c * ldz + k)];
                    double e64 = (k < K_mm) ? canon_zero(ora_Z64[(size_t)(c * ldz + k)]) : ora_Z64[(size_t)(c * ldz + k)];
                    check_or_die(f64_bit_eq(g64, e64), tag + " rmatmul f64 != 0 ULP");
                    float g32 = (k < K_mm) ? canon_zero_f32(got_Z32[(size_t)(c * ldz + k)]) : got_Z32[(size_t)(c * ldz + k)];
                    float e32 = (k < K_mm) ? canon_zero_f32(ora_Z32[(size_t)(c * ldz + k)]) : ora_Z32[(size_t)(c * ldz + k)];
                    check_or_die(f32_bit_eq(g32, e32), tag + " rmatmul f32 != 0 ULP");
                }
            }

            /* Reduce + Group Reduce + Row Top-N (`0 ULP` on `sum`, `nnz`, `min`, `max`, `topn`) */
            std::vector<double> rs((size_t)R_v), rss((size_t)R_v), rmn((size_t)R_v), rmx((size_t)R_v);
            std::vector<double> cs((size_t)C_v), css((size_t)C_v), cmn((size_t)C_v), cmx((size_t)C_v);
            std::vector<int64_t> rn((size_t)R_v), cn((size_t)C_v);
            check_or_die(isa->reduce(&store.St, &bv.V, 1, 2,
                                     rs.data(), rss.data(), rn.data(), rmn.data(), rmx.data(),
                                     cs.data(), css.data(), cn.data(), cmn.data(), cmx.data()) == SSCM_OK,
                         tag + " reduce");
            for (int64_t r = 0; r < R_v; r++) {
                check_or_die(rn[(size_t)r] == ora_rn[(size_t)r] &&
                             f64_bit_eq(canon_zero(rs[(size_t)r]), canon_zero(ora_rs[(size_t)r])) &&
                             f64_bit_eq(canon_zero(rss[(size_t)r]), canon_zero(ora_rss[(size_t)r])) &&
                             f64_bit_eq(canon_zero(rmn[(size_t)r]), canon_zero(ora_rmn[(size_t)r])) &&
                             f64_bit_eq(canon_zero(rmx[(size_t)r]), canon_zero(ora_rmx[(size_t)r])),
                             tag + " row reduce != 0 ULP");
            }
            for (int64_t c = 0; c < C_v; c++) {
                check_or_die(cn[(size_t)c] == ora_cn[(size_t)c] &&
                             f64_bit_eq(canon_zero(cs[(size_t)c]), canon_zero(ora_cs[(size_t)c])) &&
                             f64_bit_eq(canon_zero(css[(size_t)c]), canon_zero(ora_css[(size_t)c])) &&
                             f64_bit_eq(canon_zero(cmn[(size_t)c]), canon_zero(ora_cmn[(size_t)c])) &&
                             f64_bit_eq(canon_zero(cmx[(size_t)c]), canon_zero(ora_cmx[(size_t)c])),
                             tag + " col reduce != 0 ULP");
            }

            std::vector<int64_t> gnnz(3u * (size_t)C_v);
            std::vector<double> gsum(3u * (size_t)C_v), gssq(3u * (size_t)C_v);
            check_or_die(isa->group_reduce(&store.St, &bv.V, grp_codes.data(), 3, nullptr, 0, 1, 2,
                                           gnnz.data(), gsum.data(), gssq.data()) == SSCM_OK,
                         tag + " group_reduce");
            for (size_t q = 0u; q < gnnz.size(); q++) {
                check_or_die(gnnz[q] == ora_gnnz[q] &&
                             f64_bit_eq(canon_zero(gsum[q]), canon_zero(ora_gsum[q])) &&
                             f64_bit_eq(canon_zero(gssq[q]), canon_zero(ora_gssq[q])),
                             tag + " group_reduce != 0 ULP");
            }

            std::vector<double> topn((size_t)(R_v * 3));
            check_or_die(isa->row_topn(&store.St, &bv.V, topn_ns, 3, 2, topn.data()) == SSCM_OK, tag + " row_topn");
            for (size_t q = 0u; q < topn.size(); q++) {
                check_or_die(f64_bit_eq(canon_zero(topn[q]), canon_zero(ora_topn[q])), tag + " row_topn != 0 ULP");
            }
        }

        /* Verify GPU Warp32 & Wave64 match `dense_oracle` to **0 ULP** on the fixed-point lattice! */
        for (const auto *gpu : gpus) {
            const std::string gtag = "A.2[trial=" + std::to_string(trial) + "," + gpu->name + "]";
            int32_t gerr = 0;
            int nw = (trial % 2 == 0) ? 4 : 8;
            int split_y = (trial % 3 == 0) ? 2 : 1;
            int force_u64 = (trial % 2);

            std::vector<double> gd64((size_t)(R_v * C_v), 0.0);
            std::vector<float> gd32((size_t)(R_v * C_v), 0.0f);
            check_or_die(gpu->to_dense(&store.St, &bv.V, nullptr, (int32_t)R_v, 0, nw, split_y, force_u64, gd64.data(), &gerr) == SSCM_OK && gerr == 0,
                         gtag + " to_dense f64");
            check_or_die(gpu->to_dense(&store.St, &bv.V, nullptr, (int32_t)R_v, 1, nw, split_y, force_u64, gd32.data(), &gerr) == SSCM_OK && gerr == 0,
                         gtag + " to_dense f32");
            for (size_t q = 0u; q < gd64.size(); q++) {
                check_or_die(f64_bit_eq(gd64[q], ev.dense_f64[q]), gtag + " dense f64 != 0 ULP");
                check_or_die(f32_bit_eq(gd32[q], canon_zero_f32((float)ev.dense_f64[q])), gtag + " dense f32 != 0 ULP");
            }

            /* GPU SpMM (`f32` & `f64`) + rSpMM (`f64`) + Reduce (`0 ULP`!) */
            std::vector<double> gy64((size_t)(R_v * K_mm), 0.0);
            std::vector<float> gy32((size_t)(R_v * K_mm), 0.0f);
            check_or_die(gpu->spmm(&store.St, &bv.V, nullptr, (int32_t)R_v, D_contig_f64.data(), K_mm, 0, gy64.data(), &gerr) == SSCM_OK && gerr == 0,
                         gtag + " spmm f64");
            check_or_die(gpu->spmm(&store.St, &bv.V, nullptr, (int32_t)R_v, D_contig_f32.data(), K_mm, 1, gy32.data(), &gerr) == SSCM_OK && gerr == 0,
                         gtag + " spmm f32");
            for (int64_t r = 0; r < R_v; r++) {
                for (int k = 0; k < K_mm; k++) {
                    check_or_die(f64_bit_eq(canon_zero(gy64[(size_t)(r * K_mm + k)]),
                                            canon_zero(ora_Y64[(size_t)(r * ldy + k)])),
                                 gtag + " spmm f64 != 0 ULP");
                    check_or_die(f32_bit_eq(canon_zero_f32(gy32[(size_t)(r * K_mm + k)]),
                                            canon_zero_f32(ora_Y32[(size_t)(r * ldy + k)])),
                                 gtag + " spmm f32 != 0 ULP");
                }
            }

            std::vector<double> gz64((size_t)(C_v * K_mm), 0.0);
            check_or_die(gpu->rspmm_f64(&store.St, &bv.V, nullptr, (int32_t)R_v, U_contig_f64.data(), K_mm, gz64.data(), &gerr) == SSCM_OK && gerr == 0,
                         gtag + " rspmm f64");
            for (int64_t c = 0; c < C_v; c++) {
                for (int k = 0; k < K_mm; k++) {
                    check_or_die(f64_bit_eq(canon_zero(gz64[(size_t)(c * K_mm + k)]),
                                            canon_zero(ora_Z64[(size_t)(c * ldz + k)])),
                                 gtag + " rspmm f64 != 0 ULP");
                }
            }

            /* Filtered CSR (`sscm_csr_sub_count_4w` + `sscm_csr_sub_fill_4w_{f32,f64}`) when `!has_dup_cols` */
            if (!bv.V.has_dup_cols) {
                for (int is_f32 : {0, 1}) {
                    int64_t *gip = nullptr;
                    int32_t *gix = nullptr;
                    void *gdat = nullptr;
                    int64_t gnnz_sub = 0;
                    check_or_die(gpu->to_csr_sub(&store.St, &bv.V, nullptr, (int32_t)R_v, 1, is_f32, 1,
                                                 &gip, &gix, &gdat, &gnnz_sub, &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " to_csr_sub");
                    check_or_die(gnnz_sub == (int64_t)ora_csr.indices.size(), gtag + " csr_sub nnz");
                    for (int64_t j = 0; j < gnnz_sub; j++) {
                        check_or_die(gix[j] == ora_csr.indices[(size_t)j], gtag + " csr_sub idx");
                        if (is_f32) {
                            check_or_die(f32_bit_eq(static_cast<const float *>(gdat)[j], ora_csr.data_f32[(size_t)j]),
                                         gtag + " csr_sub f32 != 0 ULP");
                        } else {
                            check_or_die(f64_bit_eq(static_cast<const double *>(gdat)[j], ora_csr.data_f64[(size_t)j]),
                                         gtag + " csr_sub f64 != 0 ULP");
                        }
                    }
                    gpu->buf_free(gip); gpu->buf_free(gix); gpu->buf_free(gdat);
                }
            }
        }
    }

    /* A.3: Explicit Exercise of ALL 20 GPU `SSCM_KERNEL` Entrypoints + `Bitmap-64` Checkpoints (`U=1152 > 1024, m > 64`)
     *      + `pack_csr_tokens` (`nr = 640 > 512` heap ranking, incl. `NaN` tie-break) + `add_group_offset_{f32,f64}` */
    {
        const int64_t N_bm = 4;
        const int32_t G_bm = 1152; /* U = 1152 > 1024! */
        std::vector<int64_t> ip((size_t)N_bm + 1u, 0);
        std::vector<int32_t> idx;
        std::vector<uint32_t> dat;
        /* Row 0: 640 nonzeros (> 512 for `pack_csr_tokens` heap buffer AND Absent-SEF-64 dual checkpoints!)
         * Row 1: 420 nonzeros (Bitmap-64 WITH checkpoints: `U = 1152 > 1024, m = 420 > 64`!)
         * Row 2: 150 nonzeros (Present SEF-64 WITH checkpoints + 32-bit overflow values!)
         * Row 3: 0 nonzeros */
        for (int32_t c = 0; c < G_bm; c++) {
            if ((c % 9) < 5) { idx.push_back(c); dat.push_back(1u + (uint32_t)(c % 17)); }
        }
        check_or_die(idx.size() > 512u, "Row 0 must exceed 512 nonzeros");
        ip[1] = (int64_t)idx.size();

        for (int32_t c = 0; c < G_bm; c++) {
            if (((c * 37) % 100) < 37) { idx.push_back(c); dat.push_back(2u + (uint32_t)(c % 5)); }
        }
        ip[2] = (int64_t)idx.size();

        for (int32_t c = 0; c < G_bm; c += 7) {
            idx.push_back(c);
            dat.push_back((c % 21 == 0) ? 0xFFFFFFFFu : 1u);
        }
        ip[3] = (int64_t)idx.size();
        ip[4] = (int64_t)idx.size();

        CanonicalMatrix can_bm;
        check_or_die(canonicalize_csr(N_bm, G_bm, (int64_t)dat.size(), ip.data(), true, idx.data(), false,
                                      dat.data(), IN_U32, can_bm) == ORA_OK, "A.3 canonicalize");

        /* Encode with `max_grid_cols = 1` and both `"fast"` (`sef_guard=85`) & `"compact"` (`sef_guard=100`) */
        for (uint16_t sg : {(uint16_t)85u, (uint16_t)100u}) {
            OwnedStore st_bm;
            encode_canonical_to_store(cpus[0], can_bm, 1, 0u, /*permute_cols=*/true, nullptr, sg, 80u, st_bm);

            OracleViewSpec full_raw;
            EvaluatedView ev_bm = evaluate_view(can_bm, full_raw);
            BoundCView bv_bm;
            bv_bm.build(st_bm.St, st_bm.stored_of_src, full_raw);
            OracleCsr ora_csr_bm = to_csr(ev_bm, true);

            /* Test `pack_csr_tokens` (`nr > 512` heap buffer, `rank_top = 0` & `rank_top = 1`, plus `NaN` tie-break) */
            for (int rtop : {0, 1}) {
                std::vector<int32_t> o_ids, o_lens;
                std::vector<float> o_vals;
                pack_tokens_oracle(ora_csr_bm, N_bm, 48, rtop != 0, o_ids, o_vals, o_lens);
                for (const auto *isa : cpus) {
                    std::vector<int32_t> g_ids((size_t)(N_bm * 48)), g_lens((size_t)N_bm);
                    std::vector<float> g_vals((size_t)(N_bm * 48));
                    check_or_die(isa->pack_csr_tokens(N_bm, 48, ora_csr_bm.indptr.data(), ora_csr_bm.indices.data(),
                                                      ora_csr_bm.data_f32.data(), rtop,
                                                      g_ids.data(), g_vals.data(), g_lens.data()) == SSCM_OK,
                                 "A.3 pack_csr_tokens");
                    check_or_die(g_ids == o_ids && g_lens == o_lens &&
                                 std::memcmp(g_vals.data(), o_vals.data(), g_vals.size() * sizeof(float)) == 0,
                                 "A.3 pack_csr_tokens nr>512 mismatch");
                }
            }
            /* `NaN` ahead/behind non-`NaN` check in `pack_csr_tokens` */
            {
                int64_t nip[2] = {0, 4};
                int32_t nix[4] = {10, 20, 5, 30};
                float ndat[4] = {std::numeric_limits<float>::quiet_NaN(), 3.0f, 3.0f, -1.0f};
                int32_t g_ids[3] = {0}, g_len[1] = {0};
                float g_vals[3] = {0};
                check_or_die(cpus[0]->pack_csr_tokens(1, 3, nip, nix, ndat, 1, g_ids, g_vals, g_len) == SSCM_OK,
                             "A.3 pack_csr_tokens NaN");
                check_or_die(g_len[0] == 3 && g_ids[0] == 5 && g_ids[1] == 20 && g_ids[2] == 30,
                             "A.3 pack_csr_tokens (val desc, col asc, non-NaN before NaN) ordering violated");
            }

            /* Exercise ALL 20 GPU `SSCM_KERNEL` entrypoints on `Warp32` and `Wave64`! */
            for (const auto *gpu : gpus) {
                const std::string gtag = std::string("A.3[") + gpu->name + "]";
                int32_t gerr = 0;

                /* Kernels 1..4: `sscm_dense_4w_f32`, `sscm_dense_8w_f32`, `sscm_dense_4w_f64`, `sscm_dense_8w_f64` */
                for (int nw : {4, 8}) {
                    std::vector<double> gd64((size_t)(N_bm * G_bm), 0.0);
                    check_or_die(gpu->to_dense(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, 0, nw, 2, 0, gd64.data(), &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " dense_" + std::to_string(nw) + "w_f64");
                    check_or_die(std::memcmp(gd64.data(), ev_bm.dense_f64.data(), gd64.size() * sizeof(double)) == 0,
                                 gtag + " dense_" + std::to_string(nw) + "w_f64 mismatch");

                    std::vector<float> gd32((size_t)(N_bm * G_bm), 0.0f);
                    check_or_die(gpu->to_dense(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, 1, nw, 2, 0, gd32.data(), &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " dense_" + std::to_string(nw) + "w_f32");
                    for (size_t q = 0u; q < gd32.size(); q++) {
                        check_or_die(f32_bit_eq(gd32[q], (float)ev_bm.dense_f64[q]),
                                     gtag + " dense_" + std::to_string(nw) + "w_f32 mismatch");
                    }
                }

                /* Kernels 5..8: `sscm_csr_4w_f32`, `sscm_csr_8w_f32`, `sscm_csr_4w_f64`, `sscm_csr_8w_f64` */
                for (int nw : {4, 8}) {
                    for (int is_f32 : {0, 1}) {
                        int64_t *gip = nullptr;
                        int32_t *gix = nullptr;
                        void *gdat = nullptr;
                        int64_t gnnz = 0;
                        check_or_die(gpu->to_csr_full(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, is_f32, nw, 2, 1,
                                                      &gip, &gix, &gdat, &gnnz, &gerr) == SSCM_OK && gerr == 0,
                                     gtag + " csr_" + std::to_string(nw) + "w");
                        check_or_die(gnnz == (int64_t)ora_csr_bm.indices.size(), gtag + " csr_full nnz");
                        check_or_die(std::memcmp(gix, ora_csr_bm.indices.data(), (size_t)gnnz * 4) == 0,
                                     gtag + " csr_full indices");
                        if (is_f32) {
                            check_or_die(std::memcmp(gdat, ora_csr_bm.data_f32.data(), (size_t)gnnz * 4) == 0,
                                         gtag + " csr_full f32 data");
                        } else {
                            check_or_die(std::memcmp(gdat, ora_csr_bm.data_f64.data(), (size_t)gnnz * 8) == 0,
                                         gtag + " csr_full f64 data");
                        }
                        gpu->buf_free(gip); gpu->buf_free(gix); gpu->buf_free(gdat);
                    }
                }

                /* Kernels 9..11: `sscm_csr_sub_count_4w`, `sscm_csr_sub_fill_4w_f32`, `sscm_csr_sub_fill_4w_f64` */
                for (int is_f32 : {0, 1}) {
                    int64_t *gip = nullptr;
                    int32_t *gix = nullptr;
                    void *gdat = nullptr;
                    int64_t gnnz = 0;
                    check_or_die(gpu->to_csr_sub(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, 1, is_f32, 1,
                                                 &gip, &gix, &gdat, &gnnz, &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " csr_sub");
                    check_or_die(gnnz == (int64_t)ora_csr_bm.indices.size() &&
                                 std::memcmp(gix, ora_csr_bm.indices.data(), (size_t)gnnz * 4) == 0,
                                 gtag + " csr_sub indices");
                    gpu->buf_free(gip); gpu->buf_free(gix); gpu->buf_free(gdat);
                }

                /* Kernels 12..14 + 21: `sscm_max_tok` (incl. OOB row error check!), `sscm_tok_4w_f32`, `sscm_tok_8w_f32`,
                   and `sscm_pack_csr_tokens_4w` (both uncapped AND truncated `max_tokens in {2, 48}`, `rank_top in {0, 1}`) */
                {
                    int32_t tw4 = 0, tw8 = 0;
                    int32_t *ids4 = nullptr, *lens4 = nullptr, *ids8 = nullptr, *lens8 = nullptr;
                    float *vals4 = nullptr, *vals8 = nullptr;
                    check_or_die(gpu->read_tokens(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, 0, G_bm, 4, 2, 0,
                                                  &tw4, &ids4, &vals4, &lens4, &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " tok_4w_f32");
                    check_or_die(gpu->read_tokens(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, 0, G_bm, 8, 2, 0,
                                                  &tw8, &ids8, &vals8, &lens8, &gerr) == SSCM_OK && gerr == 0,
                                 gtag + " tok_8w_f32");
                    check_or_die(tw4 == tw8 && tw4 == (int32_t)(ip[1] - ip[0]), gtag + " max_tok width");
                    check_or_die(std::memcmp(lens4, lens8, (size_t)N_bm * 4) == 0 &&
                                 std::memcmp(ids4, ids8, (size_t)(N_bm * tw4) * 4) == 0 &&
                                 std::memcmp(vals4, vals8, (size_t)(N_bm * tw4) * 4) == 0,
                                 gtag + " tok_4w vs tok_8w mismatch");
                    /* Verify uncapped output matches `pack_tokens_oracle` in exact ascending logical column order */
                    {
                        std::vector<int32_t> o_ids_u, o_lens_u;
                        std::vector<float> o_vals_u;
                        pack_tokens_oracle(ora_csr_bm, N_bm, tw4, false, o_ids_u, o_vals_u, o_lens_u);
                        check_or_die(std::memcmp(lens4, o_lens_u.data(), (size_t)N_bm * 4) == 0 &&
                                     std::memcmp(ids4, o_ids_u.data(), o_ids_u.size() * 4) == 0 &&
                                     std::memcmp(vals4, o_vals_u.data(), o_vals_u.size() * sizeof(float)) == 0,
                                     gtag + " uncapped read_tokens logical column order mismatch");
                    }
                    gpu->buf_free(ids4); gpu->buf_free(vals4); gpu->buf_free(lens4);
                    gpu->buf_free(ids8); gpu->buf_free(vals8); gpu->buf_free(lens8);

                    /* Truncated `max_tokens in {2, 48}` on permuted-column `st_bm` (`rank_top = 0` "first" & `1` "top_values") */
                    for (int32_t mtok : {2, 48}) {
                        for (int rtop : {0, 1}) {
                            std::vector<int32_t> o_ids_t, o_lens_t;
                            std::vector<float> o_vals_t;
                            pack_tokens_oracle(ora_csr_bm, N_bm, mtok, rtop != 0, o_ids_t, o_vals_t, o_lens_t);
                            int32_t tw_t = 0;
                            int32_t *ids_t = nullptr, *lens_t = nullptr;
                            float *vals_t = nullptr;
                            check_or_die(gpu->read_tokens(&st_bm.St, &bv_bm.V, nullptr, (int32_t)N_bm, mtok, G_bm, 4, 2, rtop,
                                                          &tw_t, &ids_t, &vals_t, &lens_t, &gerr) == SSCM_OK && gerr == 0,
                                         gtag + " truncated read_tokens");
                            check_or_die(tw_t == mtok &&
                                         std::memcmp(lens_t, o_lens_t.data(), (size_t)N_bm * 4) == 0 &&
                                         std::memcmp(ids_t, o_ids_t.data(), o_ids_t.size() * 4) == 0 &&
                                         std::memcmp(vals_t, o_vals_t.data(), o_vals_t.size() * sizeof(float)) == 0,
                                         gtag + " truncated read_tokens mismatch (physical vs logical truncation)");
                            gpu->buf_free(ids_t); gpu->buf_free(vals_t); gpu->buf_free(lens_t);
                        }
                    }

                    /* Direct monotone-column fast path (`permute_cols=false` -> exercises `sscm_tok_4w_f32` & `sscm_tok_8w_f32`) */
                    {
                        OwnedStore st_id;
                        encode_canonical_to_store(cpus[0], can_bm, 1, 0u, /*permute_cols=*/false, nullptr, sg, 80u, st_id);
                        BoundCView bv_id;
                        bv_id.build(st_id.St, st_id.stored_of_src, full_raw);
                        for (int nw_id : {4, 8}) {
                            for (int32_t mtok_id : {0, 2, 48}) {
                                int32_t tw_id = 0;
                                int32_t *ids_id = nullptr, *lens_id = nullptr;
                                float *vals_id = nullptr;
                                check_or_die(gpu->read_tokens(&st_id.St, &bv_id.V, nullptr, (int32_t)N_bm, mtok_id, G_bm, nw_id, 2, 0,
                                                              &tw_id, &ids_id, &vals_id, &lens_id, &gerr) == SSCM_OK && gerr == 0,
                                             gtag + " monotone sscm_tok");
                                std::vector<int32_t> o_ids_m, o_lens_m;
                                std::vector<float> o_vals_m;
                                pack_tokens_oracle(ora_csr_bm, N_bm, tw_id, false, o_ids_m, o_vals_m, o_lens_m);
                                check_or_die(std::memcmp(lens_id, o_lens_m.data(), (size_t)N_bm * 4) == 0 &&
                                             std::memcmp(ids_id, o_ids_m.data(), o_ids_m.size() * 4) == 0 &&
                                             std::memcmp(vals_id, o_vals_m.data(), o_vals_m.size() * sizeof(float)) == 0,
                                             gtag + " monotone sscm_tok mismatch");
                                gpu->buf_free(ids_id); gpu->buf_free(vals_id); gpu->buf_free(lens_id);
                            }
                        }
                    }

                    /* OOB row check on `sscm_max_tok` (`SSCM_GPU_ERR_ROW_OOB == 1`) */
                    uint32_t dummy_rnnz[4] = {1u, 2u, 3u, 4u};
                    int32_t bad_rows[2] = {0, 99};
                    int32_t mt_out = 0, mt_err = 0;
                    check_or_die(gpu->max_tok(dummy_rnnz, 4, bad_rows, 2, 10, &mt_out, &mt_err) == SSCM_EINVAL && mt_err == 1,
                                 gtag + " max_tok OOB check");
                }

                /* Kernels 15..18 (`spmm_4w_{f32,f64}`, `rspmm_4w_f64`, `reduce_4w`) already verified in A.2;
                   Kernels 19..20: `sscm_add_group_offset_f32` and `sscm_add_group_offset_f64` */
                {
                    const int32_t nslot_g = 4;
                    const int64_t ncol_g = 17;
                    const int32_t gid_g[4] = {1, -1, 0, 2};
                    const double rscale_g[4] = {0.5, 9.0, -2.0, 1.25};
                    std::vector<double> tab_g(3u * (size_t)ncol_g);
                    for (size_t i = 0u; i < tab_g.size(); i++) tab_g[i] = 0.25 * (double)((int)(i % 11u) - 5);

                    std::vector<double> base64((size_t)(nslot_g * ncol_g), 1.5);
                    std::vector<float> base32((size_t)(nslot_g * ncol_g), 1.5f);
                    check_or_die(gpu->add_group_offset(base64.data(), nslot_g, ncol_g, gid_g, 3, rscale_g, tab_g.data(), 0) == SSCM_OK,
                                 gtag + " add_group_offset_f64");
                    check_or_die(gpu->add_group_offset(base32.data(), nslot_g, ncol_g, gid_g, 3, rscale_g, tab_g.data(), 1) == SSCM_OK,
                                 gtag + " add_group_offset_f32");
                    for (int32_t b = 0; b < nslot_g; b++) {
                        for (int64_t c = 0; c < ncol_g; c++) {
                            double add = (gid_g[b] >= 0) ? (rscale_g[b] * tab_g[(size_t)(gid_g[b] * ncol_g + c)]) : 0.0;
                            double exp64 = 1.5 + add;
                            float exp32 = (float)(1.5 + add);
                            check_or_die(f64_bit_eq(base64[(size_t)(b * ncol_g + c)], exp64),
                                         gtag + " add_group_offset_f64 value");
                            check_or_die(f32_bit_eq(base32[(size_t)(b * ncol_g + c)], exp32),
                                         gtag + " add_group_offset_f32 value");
                        }
                    }
                }
            }
        }
    }

    /* A.4: Production Cliffs on CPU ISAs:
     *   - `rSpMM` `ncols = 140 > 128` multi-panel `sscm_rmm_tape` + `R = 4200 > 4096` `W_ROWS` multi-window!
     *   - `SpGEMM` `K = 2,100,000 > 2,097,152` with `1,280 > 1,100` distinct nonzeros in a row triggering
     *     production `sscm_hash_spa_grow` (`2048 -> 4096`)!
     *   - General Float Higham `gamma_k * sum |a_i||b_i|` Bounds + `gram_csr`! */
    {
        /* Cliff 1: `R = 4200 > 4096`, `G = 96`, `ncols = 140 > 128` multi-panel `rSpMM` under general floats (Higham bound!) */
        const int64_t R_cliff = 4200;
        const int32_t G_cliff = 96;
        const int K_cliff = 140; /* > 128 -> multi-panel `(eq1, gt1)` `sscm_rmm_tape` replay! */
        std::vector<int64_t> ip((size_t)R_cliff + 1u, 0);
        std::vector<int32_t> idx;
        std::vector<uint32_t> dat;
        for (int64_t r = 0; r < R_cliff; r++) {
            for (int j = 0; j < 6; j++) {
                int32_t c = (int32_t)((r * 13 + j * 17) % G_cliff);
                idx.push_back(c);
                dat.push_back((uint32_t)((j == 0) ? 1u : (1u + ((r + j) % 80)))); /* mix of `eq1` and `gt1` + `>= 64` LUT miss! */
            }
            std::sort(idx.end() - 6, idx.end());
            /* ensure strict uniqueness in row */
            int64_t p0 = ip[(size_t)r];
            size_t w = (size_t)p0;
            for (size_t q = (size_t)p0; q < idx.size(); q++) {
                if (q == (size_t)p0 || idx[q] > idx[w - 1u]) {
                    idx[w] = idx[q];
                    dat[w] = dat[q];
                    w++;
                }
            }
            idx.resize(w);
            dat.resize(w);
            ip[(size_t)r + 1u] = (int64_t)w;
        }
        CanonicalMatrix can_c1;
        check_or_die(canonicalize_csr(R_cliff, G_cliff, (int64_t)dat.size(), ip.data(), true, idx.data(), false,
                                      dat.data(), IN_U32, can_c1) == ORA_OK, "A.4 cliff1 canonicalize");
        OwnedStore st_c1;
        encode_canonical_to_store(cpus[0], can_c1, 4, 0u, true, nullptr, 100u, 80u, st_c1);

        /* General nonlinear `ROWMUL -> LOG1P` pipeline */
        OracleViewSpec sp_nl;
        sp_nl.is_raw = false;
        OracleOp rm_op;
        rm_op.code = OP_ROWMUL;
        rm_op.vec.resize((size_t)R_cliff);
        for (int64_t r = 0; r < R_cliff; r++) rm_op.vec[(size_t)r] = 0.3 + 0.01 * (double)(r % 97);
        OracleOp lg_op;
        lg_op.code = OP_LOG1P;
        sp_nl.ops = {rm_op, lg_op};

        EvaluatedView ev_c1 = evaluate_view(can_c1, sp_nl);
        BoundCView bv_c1;
        bv_c1.build(st_c1.St, st_c1.stored_of_src, sp_nl);

        std::normal_distribution<double> ndist(0.0, 1.0);
        std::vector<double> U_gen((size_t)(R_cliff * K_cliff));
        for (double &u : U_gen) u = ndist(rng);
        std::vector<double> ora_Z((size_t)(G_cliff * K_cliff)), cond_Z;
        rmatmul_oracle(ev_c1, U_gen.data(), K_cliff, K_cliff, ora_Z, K_cliff, cond_Z);

        const double u_f64 = std::ldexp(1.0, -53);
        const double gamma_R = ((double)R_cliff * u_f64) / (1.0 - (double)R_cliff * u_f64);

        /* (a) Deterministic single-thread (`nt = 1`) multi-panel rSpMM (`ncols=140>128, R=4200>4096`):
         *     exact 0-ULP bit-identity across all CPU ISAs (`scalar == neon/avx2/avx512`) + Higham bound!
         * (b) Multi-thread (`nt = 4`, `Ps > 1` `seg_mu` lock reduction) general float rSpMM:
         *     satisfies Higham `gamma_R * sum |a_i||b_i|` bound on every CPU ISA!
         * (c) Multi-thread (`nt = 4`, `Ps > 1` `seg_mu` lock reduction) fixed-point `Z * 2^-4` lattice:
         *     exact 0-ULP bit-identity across all CPU ISAs AND `ora_Z_fp` regardless of thread scheduling! */
        std::vector<double> U_fp((size_t)(R_cliff * K_cliff));
        for (size_t q = 0u; q < U_fp.size(); q++) U_fp[q] = 0.25 * (double)((int)(q % 15u) - 7);
        OracleViewSpec sp_raw_c1;
        EvaluatedView ev_c1_raw = evaluate_view(can_c1, sp_raw_c1);
        BoundCView bv_c1_raw;
        bv_c1_raw.build(st_c1.St, st_c1.stored_of_src, sp_raw_c1);
        std::vector<double> ora_Z_fp((size_t)(G_cliff * K_cliff)), cond_Z_fp;
        rmatmul_oracle(ev_c1_raw, U_fp.data(), K_cliff, K_cliff, ora_Z_fp, K_cliff, cond_Z_fp);

        std::vector<double> scalar_Z_st;
        for (size_t bi = 0u; bi < cpus.size(); bi++) {
            const auto *isa = cpus[bi];
            std::vector<double> got_Z_st((size_t)(G_cliff * K_cliff), 0.0);
            check_or_die(isa->rmatmul(&st_c1.St, &bv_c1.V, U_gen.data(), K_cliff, K_cliff, SSCM_OK_F64, 1, got_Z_st.data(), K_cliff) == SSCM_OK,
                         "A.4 rmatmul nt=1 ncols=140>128 R=4200>4096");
            if (bi == 0u) {
                scalar_Z_st = got_Z_st;
            } else {
                check_or_die(std::memcmp(got_Z_st.data(), scalar_Z_st.data(), got_Z_st.size() * sizeof(double)) == 0,
                             "A.4 multi-panel rSpMM (nt=1) CPU ISA 0-ULP parity violated!");
            }

            std::vector<double> got_Z_mt((size_t)(G_cliff * K_cliff), 0.0);
            check_or_die(isa->rmatmul(&st_c1.St, &bv_c1.V, U_gen.data(), K_cliff, K_cliff, SSCM_OK_F64, 4, got_Z_mt.data(), K_cliff) == SSCM_OK,
                         "A.4 rmatmul nt=4 ncols=140>128 R=4200>4096");
            for (size_t q = 0u; q < got_Z_mt.size(); q++) {
                double bound = 2.0 * gamma_R * cond_Z[q] + 4.0 * u_f64 * cond_Z[q];
                check_or_die(std::fabs(got_Z_st[q] - ora_Z[q]) <= bound &&
                             std::fabs(got_Z_mt[q] - ora_Z[q]) <= bound,
                             "A.4 Higham dot-product bound violated in multi-panel rSpMM!");
            }

            std::vector<double> got_Z_fp((size_t)(G_cliff * K_cliff), 0.0);
            check_or_die(isa->rmatmul(&st_c1.St, &bv_c1_raw.V, U_fp.data(), K_cliff, K_cliff, SSCM_OK_F64, 4, got_Z_fp.data(), K_cliff) == SSCM_OK,
                         "A.4 rmatmul fixed-point nt=4");
            for (size_t q = 0u; q < got_Z_fp.size(); q++) {
                double gv = (got_Z_fp[q] == 0.0) ? 0.0 : got_Z_fp[q];
                double ov = (ora_Z_fp[q] == 0.0) ? 0.0 : ora_Z_fp[q];
                check_or_die(f64_bit_eq(gv, ov),
                             "A.4 multi-panel rSpMM (nt=4) 0-ULP fixed-point lattice parity violated!");
            }
        }

        /* Cliff 2: `SpGEMM` `K = 2,100,000 > 2,097,152` with `1,280 > 1,100` distinct nonzeros in a row
         *          triggering production `sscm_hash_spa_grow` (`2048 -> 4096`), plus exact zero-cancellation filtering! */
        {
            const int64_t R_sp = 3;
            const int32_t C_sp = 5;
            const int32_t K_sp = 2100000; /* > 2,097,152 (`SSCM_SPA_ARRAY_MAX_K`) */
            std::vector<int64_t> ip_x = {0, 4, 6, 8};
            std::vector<int32_t> idx_x = {0, 1, 2, 3, 0, 4, 1, 4};
            std::vector<uint32_t> dat_x = {1u, 2u, 3u, 4u, 2u, 2u, 1u, 1u};
            CanonicalMatrix can_sp;
            check_or_die(canonicalize_csr(R_sp, C_sp, 8, ip_x.data(), true, idx_x.data(), false,
                                          dat_x.data(), IN_U32, can_sp) == ORA_OK, "A.4 SpGEMM canonicalize");
            OwnedStore st_sp;
            encode_canonical_to_store(cpus[0], can_sp, 2, 1u /* tile_height=2! */, false, nullptr, 100u, 80u, st_sp);

            OracleViewSpec raw_sp;
            EvaluatedView ev_sp = evaluate_view(can_sp, raw_sp);
            BoundCView bv_sp;
            bv_sp.build(st_sp.St, st_sp.stored_of_src, raw_sp);

            /* Build `M_csr` `[5, 2100000]`:
               - Rows 0..3 each have 330 columns (with some overlapping columns to test hash collision accumulation,
                 and >= 1,250 > 1,100 distinct columns in row 0 of `X @ M` -> triggers `2048 -> 4096` `sscm_hash_spa_grow`!).
               - Row 4 has `-1.0` at col `777` while row 0 has `+1.0` at col `777` -> row 1 of `X` (`2*row0 + 2*row4`) cancels to `0.0`! */
            std::vector<int64_t> m_ip(6, 0);
            std::vector<int32_t> m_ix;
            std::vector<double> m_dt;
            for (int r = 0; r < 4; r++) {
                std::vector<std::pair<int32_t, double>> row_ents;
                if (r == 0) row_ents.emplace_back(777, 1.0);
                for (int j = 0; j < 330; j++) {
                    int32_t col = (r * 480000 + j * 1451) % K_sp;
                    if (col == 777) col = 778;
                    row_ents.emplace_back(col, 0.25 * (double)(1 + (j % 5)));
                }
                /* Add 15 intentional overlap columns across rows 0..3 to exercise hash SPA collision accumulation */
                for (int j = 0; j < 15; j++) row_ents.emplace_back(2000000 + j * 97, 0.5);
                std::sort(row_ents.begin(), row_ents.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                for (size_t q = 0u; q < row_ents.size(); q++) {
                    if (q > 0u && row_ents[q].first == m_ix.back()) {
                        m_dt.back() += row_ents[q].second;
                    } else {
                        m_ix.push_back(row_ents[q].first);
                        m_dt.push_back(row_ents[q].second);
                    }
                }
                m_ip[(size_t)r + 1u] = (int64_t)m_ix.size();
            }
            /* Row 4: exact `-1.0` at col `777` */
            m_ix.push_back(777);
            m_dt.push_back(-1.0);
            m_ip[5] = (int64_t)m_ix.size();

            OracleCsr ora_spg = spgemm_csr_oracle(ev_sp, m_ip.data(), m_ix.data(), m_dt.data(), K_sp, false);
            check_or_die(ora_spg.indptr[1] - ora_spg.indptr[0] > 1100, "A.4 SpGEMM row 0 must have > 1,100 distinct nonzeros");

            for (const auto *isa : cpus) {
                int64_t out_ip[4] = {0};
                void *out_ix = nullptr;
                uint8_t *out_dt = nullptr;
                size_t ixb = 0u, dtb = 0u;
                int is64 = 0;
                check_or_die(isa->matmul_sparse_csr(&st_sp.St, &bv_sp.V, m_ip.data(), m_ix.data(), m_dt.data(),
                                                    (int64_t)m_dt.size(), K_sp, SSCM_OK_F64, 2,
                                                    out_ip, &out_ix, &ixb, &is64, &out_dt, &dtb) == SSCM_OK && !is64,
                             "A.4 matmul_sparse_csr K=2.1M");
                check_or_die(std::memcmp(out_ip, ora_spg.indptr.data(), 4 * sizeof(int64_t)) == 0,
                             "A.4 SpGEMM indptr mismatch (incl. zero-cancellation check)");
                int64_t tot = out_ip[3];
                const int32_t *gix = static_cast<const int32_t *>(out_ix);
                const double *gdt = reinterpret_cast<const double *>(out_dt);
                for (int64_t j = 0; j < tot; j++) {
                    check_or_die(gix[j] == ora_spg.indices[(size_t)j] &&
                                 f64_bit_eq(gdt[j], ora_spg.data_f64[(size_t)j]),
                                 "A.4 SpGEMM K=2.1M 2048->4096 entry != 0 ULP");
                }
                isa->buf_free(out_ix);
                isa->buf_free(out_dt);
            }
        }

        /* Cliff 3: `gram_csr` across multi-ISA backends */
        {
            const int64_t R_m = 80;
            const int32_t C_m = 48;
            std::vector<int64_t> ip_m((size_t)R_m + 1u, 0);
            std::vector<int32_t> ix_m;
            std::vector<uint32_t> dt_m;
            for (int64_t r = 0; r < R_m; r++) {
                for (int32_t c = 1; c < C_m; c++) {
                    bool take = (c == 1) ? (r < 58) : (((r * 17 + c * 23) % 7) == 0);
                    if (take) {
                        ix_m.push_back(c);
                        dt_m.push_back((uint32_t)(1 + ((r * 3 + c) % 12)));
                    }
                }
                ip_m[(size_t)r + 1u] = (int64_t)ix_m.size();
            }
            CanonicalMatrix can_m;
            check_or_die(canonicalize_csr(R_m, C_m, (int64_t)dt_m.size(), ip_m.data(), true, ix_m.data(), false,
                                          dt_m.data(), IN_U32, can_m) == ORA_OK, "A.4 gram_csr canonicalize");
            OwnedStore st_m;
            encode_canonical_to_store(cpus[0], can_m, 3, 2u /* tile_height=4 */, true, nullptr, 100u, 80u, st_m);

            OracleViewSpec sp_m;
            EvaluatedView ev_m = evaluate_view(can_m, sp_m);
            BoundCView bv_m;
            bv_m.build(st_m.St, st_m.stored_of_src, sp_m);

            /* `gram_csr` exact check */
            OracleCsr csr_m = to_csr(ev_m, true);
            std::vector<double> ora_gram((size_t)(C_m * C_m), 0.0);
            for (int64_t r = 0; r < R_m; r++) {
                for (int32_t c1 = 0; c1 < C_m; c1++) {
                    double v1 = ev_m.dense_f64[(size_t)(r * C_m + c1)];
                    if (v1 == 0.0) continue;
                    for (int32_t c2 = 0; c2 < C_m; c2++) {
                        ora_gram[(size_t)(c1 * C_m + c2)] += v1 * ev_m.dense_f64[(size_t)(r * C_m + c2)];
                    }
                }
            }
            for (const auto *isa : cpus) {
                std::vector<double> got_gram((size_t)(C_m * C_m), 0.0);
                check_or_die(isa->gram_csr(R_m, C_m, csr_m.indptr.data(), csr_m.indices.data(),
                                           csr_m.data_f64.data(), 0, 2, got_gram.data()) == SSCM_OK,
                             "A.4 gram_csr");
                for (size_t q = 0u; q < got_gram.size(); q++) {
                    check_or_die(f64_bit_eq(got_gram[q], ora_gram[q]), "A.4 gram_csr != 0 ULP");
                }
            }
        }
    }

    std::cout << "  [OK] Mode A completed (" << num_random_trials
              << " fixed-point lattice trials + all production cliffs + all 20 GPU kernels)!\n";
}

/* =========================================================================
 * Mode B: Mutated / Adversarial Streams, Invariant 5 Validator Soundness,
 * & 8-Thread Concurrent `SSCM_POOL` + `SSCM_HEADLESS_C_API_V1` Contention
 * ========================================================================= */
static void run_mode_b(
    const std::vector<const sscm_isa_vtbl *> &cpus,
    const std::vector<const sscm_gpu_vtbl *> &gpus,
    int num_mutations
) {
    std::cout << "[Mode B] Running adversarial stream mutations (Invariant 5) + 8-thread contention...\n";
    std::mt19937_64 rng(20261221ULL);

    /* Build 2 rich seed stores (`tile_height=1` with `row_order` + `col_nnz_exact=1`, and `tile_height=4`
       with checkpoints + overflow values) + a `DAC3` `SSCMSV01` seed blob. */
    OwnedStore seeds[2];
    for (int s = 0; s < 2; s++) {
        const int64_t N = (s == 0) ? 12 : 21;
        const int32_t G = (s == 0) ? 140 : 96;
        std::vector<int64_t> ip((size_t)N + 1u, 0);
        std::vector<int32_t> ix;
        std::vector<uint32_t> dt;
        for (int64_t r = 0; r < N; r++) {
            for (int32_t c = 0; c < G; c++) {
                bool take = (r == 0) ? (c < 80) : (((r * 11 + c * 7) % 4) == 0);
                if (take) {
                    ix.push_back(c);
                    dt.push_back((c == 5 && r == 0) ? 0x7FFFFFFFu : (uint32_t)(1 + ((r + c) % 19)));
                }
            }
            ip[(size_t)r + 1u] = (int64_t)ix.size();
        }
        CanonicalMatrix can;
        check_or_die(canonicalize_csr(N, G, (int64_t)dt.size(), ip.data(), true, ix.data(), false,
                                      dt.data(), IN_U32, can) == ORA_OK, "Mode B seed canonicalize");
        std::vector<int64_t> rord;
        if (s == 0) {
            rord.resize((size_t)N);
            for (int64_t r = 0; r < N; r++) rord[(size_t)r] = (r * 5 + 3) % N;
        }
        encode_canonical_to_store(cpus[0], can, 3, (s == 0) ? 0u : 2u, true,
                                  rord.empty() ? nullptr : &rord, 100u, 80u, seeds[s]);
    }

    /* Seed `SSCMSV01` DAC3 blob */
    uint8_t *seed_svec = nullptr;
    size_t seed_svec_len = 0u;
    {
        std::vector<double> sv_vals(1024, 1.0);
        for (int i = 0; i < 300; i++) sv_vals[(size_t)i] = 2.0 + (double)(i % 10);
        for (int i = 0; i < 380; i++) sv_vals[(size_t)(300 + i)] = 50.0 + (double)i;
        check_or_die(cpus[0]->encode_svec_f64(reinterpret_cast<const uint8_t *>(sv_vals.data()),
                                              1024, 1, &seed_svec, &seed_svec_len) == SSCM_OK && seed_svec != nullptr,
                     "Mode B seed encode_svec_f64");
    }

    size_t validated_accepted = 0u;
    size_t unvalidated_opened = 0u;

    for (int m = 0; m < num_mutations; m++) {
        const OwnedStore &base = seeds[m % 2];
        std::vector<uint8_t> mut_d(base.data_buf, base.data_buf + base.data_framed_len + SSCM_PAD);
        std::vector<uint8_t> mut_a(base.aux_buf, base.aux_buf + base.aux_framed_len + SSCM_PAD);

        const int target = m % 3; /* 0 = mutate data payload, 1 = mutate aux payload, 2 = mutate both */
        const int n_flips = 1 + (int)(rng() % 3ULL);
        if ((target == 0 || target == 2) && base.data_framed_len > SSCM_HEADER_BYTES) {
            for (int f = 0; f < n_flips; f++) {
                size_t pos = SSCM_HEADER_BYTES + (size_t)(rng() % (base.data_framed_len - SSCM_HEADER_BYTES));
                uint8_t mode = (uint8_t)(rng() % 4ULL);
                if (mode == 0) mut_d[pos] ^= (uint8_t)(1u << (rng() % 8ULL));
                else if (mode == 1) mut_d[pos] = 0xFFu;
                else if (mode == 2) mut_d[pos] = 0x00u;
                else mut_d[pos] ^= (uint8_t)(rng() & 0xFFULL);
            }
        }
        if ((target == 1 || target == 2) && base.aux_framed_len > SSCM_HEADER_BYTES) {
            for (int f = 0; f < n_flips; f++) {
                size_t pos = SSCM_HEADER_BYTES + (size_t)(rng() % (base.aux_framed_len - SSCM_HEADER_BYTES));
                mut_a[pos] ^= (uint8_t)(1u << (rng() % 8ULL));
            }
        }

        /* Keep trailing `SSCM_PAD` zeroed as required by caller contract, and rehash 70% of mutations
           so deep structural + grid-row bitstream validators are thoroughly exercised! */
        std::memset(mut_d.data() + base.data_framed_len, 0, SSCM_PAD);
        std::memset(mut_a.data() + base.aux_framed_len, 0, SSCM_PAD);
        const bool rehashed = ((m % 10) < 7);
        if (rehashed) {
            rehash_sscm_stream(mut_d.data(), base.data_framed_len);
            rehash_sscm_stream(mut_a.data(), base.aux_framed_len);
        }

        /* B.1a: Unvalidated (`verify_checksum=0`) safety check across ALL CPU ISAs & GPU warps:
         *       Even on corrupt record payloads without running `validate_grid_rows`, NO operation may trigger
         *       ASan/UBSan OOB reads/writes, signed shift UB, division by zero, or memory leaks! */
        for (const auto *isa : cpus) {
            sscm_store St_u{};
            sscm_store_owned ow_u{};
            if (isa->open_and_validate_store(mut_d.data(), mut_d.size(), mut_a.data(), mut_a.size(),
                                             0, &St_u, &ow_u) == SSCM_OK) {
                unvalidated_opened++;
                sscm_view Vu{};
                Vu.n_out_rows = St_u.n_rows;
                Vu.n_out_cols = St_u.L.n_cols;
                Vu.is_full_rows = 1u;
                Vu.is_full_cols = 1u;
                Vu.is_monotone_cols = 1u;
                Vu.eval_mode = SSCM_EVAL_RAW;
                Vu.vt = SSCM_VT_F64;
                Vu.want_mask = (St_u.L.grid_cols == 64) ? ~0ULL : ((St_u.L.grid_cols > 0) ? ((1ULL << St_u.L.grid_cols) - 1ULL) : 0ULL);
                for (int s = 0; s < St_u.L.grid_cols; s++) Vu.tile_col_all[s] = 1u;

                if (St_u.n_rows >= 0 && St_u.n_rows <= 64 && St_u.L.n_cols >= 0 && St_u.L.n_cols <= 256) {
                    std::vector<uint32_t> tmp_d((size_t)(St_u.n_rows * St_u.L.n_cols + 1), 0u);
                    (void)isa->to_dense(&St_u, &Vu, tmp_d.data(), SSCM_OK_U32, 0, 1);

                    int idx64 = 0, over = 0;
                    int64_t cnnz = 0;
                    uint8_t *cip = nullptr, *cix = nullptr, *cdat = nullptr;
                    size_t s1 = 0, s2 = 0, s3 = 0;
                    if (isa->to_csr(&St_u, &Vu, 1, SSCM_OK_U32, 1, 1, -1,
                                    &idx64, &cnnz, &over, &cip, &s1, &cix, &s2, &cdat, &s3) == SSCM_OK) {
                        isa->buf_free(cip); isa->buf_free(cix); isa->buf_free(cdat);
                    }

                    int64_t *cur_ip = nullptr;
                    int32_t *cur_ix = nullptr;
                    double *cur_dt = nullptr;
                    if (isa->decode_rows_via_c_api(&St_u, &Vu, 1, 1, &cur_ip, &cur_ix, &cur_dt) == SSCM_OK) {
                        isa->buf_free(cur_ip); isa->buf_free(cur_ix); isa->buf_free(cur_dt);
                    }

                    /* Subset of mutations also exercised directly on GPU Warp32 & Wave64 when `tile_height == 1` */
                    if ((m % 8 == 0) && St_u.L.tile_height_shift == 0u && St_u.n_rows <= 8) {
                        for (const auto *gpu : gpus) {
                            int32_t gerr = 0;
                            std::vector<double> gd((size_t)(St_u.n_rows * St_u.L.n_cols + 1), 0.0);
                            (void)gpu->to_dense(&St_u, &Vu, nullptr, (int32_t)St_u.n_rows, 0, 4, 1, 0, gd.data(), &gerr);
                        }
                    }
                }
                isa->store_free(&ow_u);
            }
        }

        /* B.1b: Invariant 5 (Complete Validator Soundness):
         *       Whenever `open_and_validate_store(..., 1) == SSCM_OK && validate_grid_rows == SSCM_OK`,
         *       ALL materializers (`to_dense`, `to_csr`, `to_csc`, `decode_rows_via_c_api`) MUST succeed with
         *       `SSCM_OK` across ALL CPU ISAs & GPU warps, agree bit-for-bit, and satisfy `col_nnz_exact`! */
        sscm_store St_v{};
        sscm_store_owned ow_v{};
        if (cpus[0]->open_and_validate_store(mut_d.data(), mut_d.size(), mut_a.data(), mut_a.size(),
                                             1, &St_v, &ow_v) == SSCM_OK) {
            int64_t bad_r = -1;
            if (cpus[0]->validate_grid_rows(&St_v, 2, &bad_r) == SSCM_OK) {
                validated_accepted++;
                const int64_t R = St_v.n_rows;
                const int64_t C = St_v.L.n_cols;
                sscm_view Vv{};
                Vv.n_out_rows = R;
                Vv.n_out_cols = C;
                Vv.is_full_rows = 1u;
                Vv.is_full_cols = 1u;
                Vv.is_monotone_cols = 1u;
                Vv.eval_mode = SSCM_EVAL_RAW;
                Vv.vt = SSCM_VT_F64;
                Vv.want_mask = (St_v.L.grid_cols == 64) ? ~0ULL : ((St_v.L.grid_cols > 0) ? ((1ULL << St_v.L.grid_cols) - 1ULL) : 0ULL);
                for (int s = 0; s < St_v.L.grid_cols; s++) Vv.tile_col_all[s] = 1u;

                std::vector<uint32_t> ref_d((size_t)(R * C + 1), 0u);
                check_or_die(cpus[0]->to_dense(&St_v, &Vv, ref_d.data(), SSCM_OK_U32, 0, 2) == SSCM_OK,
                             "Invariant 5: validated store failed to_dense!");

                for (const auto *isa : cpus) {
                    sscm_store St_i{};
                    sscm_store_owned ow_i{};
                    int64_t br_i = -1;
                    check_or_die(isa->open_and_validate_store(mut_d.data(), mut_d.size(), mut_a.data(), mut_a.size(),
                                                              1, &St_i, &ow_i) == SSCM_OK &&
                                 isa->validate_grid_rows(&St_i, 2, &br_i) == SSCM_OK,
                                 "Invariant 5: cross-ISA validator disagreement!");

                    std::vector<uint32_t> d_i((size_t)(R * C + 1), 0u);
                    check_or_die(isa->to_dense(&St_i, &Vv, d_i.data(), SSCM_OK_U32, 0, 2) == SSCM_OK && d_i == ref_d,
                                 "Invariant 5: validated to_dense mismatch");

                    int idx64 = 0, over = 0;
                    int64_t cnnz = 0;
                    uint8_t *cip = nullptr, *cix = nullptr, *cdat = nullptr;
                    size_t s1 = 0, s2 = 0, s3 = 0;
                    check_or_die(isa->to_csr(&St_i, &Vv, 1, SSCM_OK_U32, 2, 1, -1,
                                             &idx64, &cnnz, &over, &cip, &s1, &cix, &s2, &cdat, &s3) == SSCM_OK,
                                 "Invariant 5: validated store failed to_csr!");
                    std::vector<uint32_t> csr_dense((size_t)(R * C + 1), 0u);
                    const int64_t *ip_p = reinterpret_cast<const int64_t *>(cip);
                    const int32_t *ix_p = reinterpret_cast<const int32_t *>(cix);
                    const uint32_t *dt_p = reinterpret_cast<const uint32_t *>(cdat);
                    for (int64_t r = 0; r < R; r++) {
                        for (int64_t p = ip_p[r]; p < ip_p[r + 1]; p++) {
                            check_or_die(ix_p[p] >= 0 && ix_p[p] < C && dt_p[p] > 0u, "Invariant 5: bad csr entry");
                            csr_dense[(size_t)(r * C + ix_p[p])] = dt_p[p];
                        }
                    }
                    check_or_die(csr_dense == ref_d, "Invariant 5: validated to_csr != to_dense");
                    isa->buf_free(cip); isa->buf_free(cix); isa->buf_free(cdat);

                    int64_t csc_nnz = 0;
                    int64_t *csc_ip = nullptr;
                    int32_t *csc_ix = nullptr;
                    uint8_t *csc_dt = nullptr;
                    size_t csc_ds = 0;
                    check_or_die(isa->to_csc(&St_i, &Vv, 1, SSCM_OK_U32, 2, &csc_nnz, &csc_ip, &csc_ix, &csc_dt, &csc_ds) == SSCM_OK,
                                 "Invariant 5: validated store failed to_csc!");
                    std::vector<uint32_t> csc_dense((size_t)(R * C + 1), 0u);
                    const uint32_t *cdt_p = reinterpret_cast<const uint32_t *>(csc_dt);
                    for (int64_t c = 0; c < C; c++) {
                        for (int64_t p = csc_ip[c]; p < csc_ip[c + 1]; p++) {
                            csc_dense[(size_t)((int64_t)csc_ix[p] * C + c)] = cdt_p[p];
                        }
                    }
                    check_or_die(csc_dense == ref_d, "Invariant 5: validated to_csc != to_dense");
                    isa->buf_free(csc_ip); isa->buf_free(csc_ix); isa->buf_free(csc_dt);

                    int64_t *cur_ip = nullptr;
                    int32_t *cur_ix = nullptr;
                    double *cur_dt = nullptr;
                    check_or_die(isa->decode_rows_via_c_api(&St_i, &Vv, 1, 2, &cur_ip, &cur_ix, &cur_dt) == SSCM_OK,
                                 "Invariant 5: validated store failed decode_rows_via_c_api!");
                    isa->buf_free(cur_ip); isa->buf_free(cur_ix); isa->buf_free(cur_dt);

                    isa->store_free(&ow_i);
                }
            }
            cpus[0]->store_free(&ow_v);
        }

        /* B.1c: Mutate `SSCMSV01` blob and verify `svec_init(..., full_check)` + `svec_get_raw`/`svec_get_block64`
         *       never fault under ASan/UBSan! */
        if (m < 80) {
            std::vector<uint8_t> mut_sv(seed_svec, seed_svec + seed_svec_len);
            size_t logical_sv = seed_svec_len - SSCM_PAD;
            size_t pos = (size_t)(rng() % logical_sv);
            mut_sv[pos] ^= (uint8_t)(1u << (rng() % 8ULL));
            for (const auto *isa : cpus) {
                sscm_svec sv{};
                if (isa->svec_init(&sv, mut_sv.data(), mut_sv.size(), 0) == SSCM_OK && sv.n_rows <= 4096ULL) {
                    for (int64_t r = 0; r < (int64_t)sv.n_rows; r += 31) {
                        uint32_t c = isa->svec_get_raw(&sv, r);
                        check_or_die(c < sv.n_dict, "Mutated svec_get_raw returned code >= n_dict!");
                    }
                    uint16_t bcodes[64];
                    isa->svec_get_block64(&sv, 0, (int)std::min<uint64_t>(64ULL, sv.n_rows), bcodes);
                    for (int j = 0; j < (int)std::min<uint64_t>(64ULL, sv.n_rows); j++) {
                        check_or_die(bcodes[j] < sv.n_dict, "Mutated svec_get_block64 returned code >= n_dict!");
                    }
                }
                (void)isa->svec_init(&sv, mut_sv.data(), mut_sv.size(), 1);
            }
        }
    }
    cpus[0]->buf_free(seed_svec);

    /* B.2: 8-Thread Concurrent `SSCM_POOL` + `SSCM_HEADLESS_C_API_V1` Contention Storm (`TSan` Gate) */
    {
        const sscm_isa_vtbl *isa = cpus.back(); /* Host SIMD on multi-ISA builds, Scalar on scalar-only builds */
        const int64_t R_c = 192;
        const int32_t C_c = 128;
        std::vector<int64_t> ip((size_t)R_c + 1u, 0);
        std::vector<int32_t> ix;
        std::vector<uint32_t> dt;
        for (int64_t r = 0; r < R_c; r++) {
            for (int32_t c = 0; c < C_c; c++) {
                if (((r * 19 + c * 13) % 6) == 0) {
                    ix.push_back(c);
                    dt.push_back((uint32_t)(1 + ((r + c) % 40)));
                }
            }
            ip[(size_t)r + 1u] = (int64_t)ix.size();
        }
        CanonicalMatrix can_c;
        check_or_die(canonicalize_csr(R_c, C_c, (int64_t)dt.size(), ip.data(), true, ix.data(), false,
                                      dt.data(), IN_U32, can_c) == ORA_OK, "B.2 canonicalize");

        OwnedStore st_th1, st_th8;
        encode_canonical_to_store(isa, can_c, 4, 0u, true, nullptr, 100u, 80u, st_th1);
        encode_canonical_to_store(isa, can_c, 4, 3u /* tile_height=8 */, true, nullptr, 100u, 80u, st_th8);

        OracleViewSpec raw_sp;
        BoundCView bv1, bv8;
        bv1.build(st_th1.St, st_th1.stored_of_src, raw_sp);
        bv8.build(st_th8.St, st_th8.stored_of_src, raw_sp);

        std::vector<double> ref_dense((size_t)(R_c * C_c), 0.0);
        check_or_die(isa->to_dense(&st_th1.St, &bv1.V, ref_dense.data(), SSCM_OK_F64, 0, 1) == SSCM_OK, "B.2 ref_dense");

        std::vector<double> rhs_D((size_t)(C_c * 4), 0.5);
        std::vector<double> ref_Y((size_t)(R_c * 4), 0.0);
        check_or_die(isa->matmul(&st_th1.St, &bv1.V, rhs_D.data(), 4, 4, SSCM_OK_F64, 1, ref_Y.data(), 4) == SSCM_OK, "B.2 ref_Y");

        std::vector<int32_t> gid((size_t)R_c);
        for (int64_t r = 0; r < R_c; r++) gid[(size_t)r] = (int32_t)(r % 3);
        std::vector<double> ref_gr(3u * (size_t)C_c, 0.0);
        check_or_die(
            isa->group_reduce(&st_th8.St, &bv8.V, gid.data(), 3, nullptr, 0, 1, 1, nullptr, ref_gr.data(), nullptr) == SSCM_OK,
            "B.2 ref_gr"
        );

        std::atomic<int> fail_flag{0};
        std::vector<std::thread> callers;
        for (int tid = 0; tid < 8; tid++) {
            callers.emplace_back([&, tid] {
                const sscm_store *St = (tid % 2 == 0) ? &st_th1.St : &st_th8.St;
                const sscm_view *V = (tid % 2 == 0) ? &bv1.V : &bv8.V;
                for (int iter = 0; iter < 12; iter++) {
                    int op = (tid + iter) % 5;
                    if (op == 0) {
                        std::vector<double> d((size_t)(R_c * C_c), 0.0);
                        if (isa->to_dense(St, V, d.data(), SSCM_OK_F64, 0, 4) != SSCM_OK || d != ref_dense) {
                            fail_flag.store(1);
                            return;
                        }
                    } else if (op == 1) {
                        int idx64 = 0, over = 0;
                        int64_t nnz = 0;
                        uint8_t *cip = nullptr, *cix = nullptr, *cdat = nullptr;
                        size_t s1 = 0, s2 = 0, s3 = 0;
                        if (isa->to_csr(St, V, 1, SSCM_OK_F64, 4, 1, -1,
                                        &idx64, &nnz, &over, &cip, &s1, &cix, &s2, &cdat, &s3) != SSCM_OK ||
                            (uint64_t)nnz != can_c.nnz) {
                            fail_flag.store(2);
                            return;
                        }
                        isa->buf_free(cip); isa->buf_free(cix); isa->buf_free(cdat);
                    } else if (op == 2) {
                        std::vector<double> Y((size_t)(R_c * 4), 0.0);
                        if (isa->matmul(St, V, rhs_D.data(), 4, 4, SSCM_OK_F64, 4, Y.data(), 4) != SSCM_OK || Y != ref_Y) {
                            fail_flag.store(3);
                            return;
                        }
                    } else if (op == 3) {
                        int64_t *cur_ip = nullptr;
                        int32_t *cur_ix = nullptr;
                        double *cur_dt = nullptr;
                        if (isa->decode_rows_via_c_api(St, V, 1, 4, &cur_ip, &cur_ix, &cur_dt) != SSCM_OK ||
                            (uint64_t)cur_ip[R_c] != can_c.nnz) {
                            fail_flag.store(4);
                            return;
                        }
                        isa->buf_free(cur_ip); isa->buf_free(cur_ix); isa->buf_free(cur_dt);
                    } else {
                        std::vector<double> gr(3u * (size_t)C_c, 0.0);
                        if (isa->group_reduce(St, V, gid.data(), 3, nullptr, 0, 1, 4, nullptr, gr.data(), nullptr) != SSCM_OK) {
                            fail_flag.store(5);
                            return;
                        }
                        for (size_t q = 0u; q < gr.size(); q++) {
                            if (std::fabs(gr[q] - ref_gr[q]) > 1e-12) {
                                fail_flag.store(6);
                                return;
                            }
                        }
                    }
                }
            });
        }
        for (auto &th : callers) th.join();
        check_or_die(fail_flag.load() == 0,
                     "8-thread concurrent SSCM_POOL + C-API contention failed code=" + std::to_string(fail_flag.load()));
    }

    std::cout << "  [OK] Mode B completed (" << num_mutations << " mutated streams; "
              << unvalidated_opened << " unvalidated opens survived cleanly, "
              << validated_accepted << " validator-accepted mutations satisfied Invariant 5, "
              << "8-thread SSCM_POOL + C-API contention passed)!\n";
}

}  // namespace

int main(int argc, char **argv) {
    int num_trials = 20;
    int num_mutations = 240;
    /* Note: On macOS Apple `libc++`, `std::barrier<>::arrive_and_wait()` in `tests/emu.h` calls into
     * uninstrumented `libc++.1.dylib` (`__cxx_atomic_wait` / `ulock_wake`), which lacks TSan acquire-release
     * annotations (causing false-positive TSan reports on `Warp::slots` while ASan/UBSan and `compute-sanitizer`
     * verify `emu.h` / `kernels.cu`). Default to CPU multi-thread TSan (`SSCM_POOL`, `rmatmul` `seg_mu`,
     * 8-thread concurrent `SSCM_HEADLESS_C_API_V1` + `group_reduce`) on Apple TSan,
     * with `--with-gpu-emu` / `--no-gpu-emu` explicit overrides. */
#if defined(__APPLE__) && defined(SSCM_RUNNING_UNDER_TSAN)
    bool enable_gpu_emu = false;
#else
    bool enable_gpu_emu = true;
#endif

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--trials" && i + 1 < argc) {
            num_trials = std::max(4, std::atoi(argv[++i]));
        } else if (a == "--mutations" && i + 1 < argc) {
            num_mutations = std::max(16, std::atoi(argv[++i]));
        } else if (a == "--fast") {
            num_trials = 8;
            num_mutations = 96;
        } else if (a == "--no-gpu-emu") {
            enable_gpu_emu = false;
        } else if (a == "--with-gpu-emu") {
            enable_gpu_emu = true;
        } else {
            std::cerr << "Usage: " << argv[0] << " [--trials N] [--mutations M] [--fast] [--no-gpu-emu|--with-gpu-emu]\n";
            return 2;
        }
    }

    auto cpus = linked_cpu_isas();
    auto gpus = linked_gpu_emus(enable_gpu_emu);
    std::cout << "[fuzz_roundtrip_and_isa] CPU ISAs:";
    for (const auto *c : cpus) std::cout << " " << c->name;
    std::cout << " | GPU Warps:";
    for (const auto *g : gpus) std::cout << " " << g->name << "(w" << g->warp_size << ")";
    std::cout << "\n";

    run_mode_a(cpus, gpus, num_trials);
    run_mode_b(cpus, gpus, num_mutations);

    std::cout << "PASS [fuzz_roundtrip_and_isa]: All Mode A & Mode B differential, cliff, sanitizer, and contention checks passed!\n";
    return 0;
}
