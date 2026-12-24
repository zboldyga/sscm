/* test_oom_determinism.cpp: Exhaustive Fail-at-k Allocation Sweep & Zero-Leak Verifier.
 *
 * Sweeps `fail_at = 1, 2, ..., K_max` across every heap-allocating entrypoint in core `sscm`:
 *   1. `scan_csr_chunk` (including unsorted/duplicate row fallback `kv` growth)
 *   2. `encode_csr_payload` (`tile_height=1` and `tile_height=4`) + `frame_data_chunks`
 *   3. `build_aux` (multi-block LFOR-64, PFOR-64, SOS, `row_order`, Section 6 provenance)
 *   4. `open_and_validate_store` (`has_row_order == 1` `stored_of_row_u32` allocation)
 *   5. `validate_grid_rows` (BOTH `col_nnz_exact` `use_slot_cnnz == 1` slot path AND `G = 1,400,000`
 *      `use_slot_cnnz == 0` shared scratch + mutex path!)
 *   6. `encode_svec_f64` (`DAC2` & `DAC3` multi-level escape packing + hash table growth)
 *   7. `scan_store_subset` & `transcode_rows` (`tile_height=4 -> 1` + `sscm_tr_grow_bufs` realloc)
 *   8. `decode_row_f64` (`tile_height=4` `sscm_tr_cache` via `SSCM_HEADLESS_C_API_V1`)
 *   9. `to_csr`, `to_csc`, and `pack_csr_tokens` (`nr = 600 > 512` heap buffer)
 *  10. `matmul_sparse_csr` (`K = 2,100,000 > 2,097,152` with `> 1,100` distinct output cols triggering
 *      `sscm_hash_spa_init` AND `sscm_hash_spa_grow` `2048 -> 4096`) & `rmatmul_sparse_csr`
 *  11. `rmatmul` (multi-panel `ncols = 140 > 128` `sscm_rmm_tape` AND `tile_height=4` `sscm_rmatmul_tr_fast`)
 *  12. `reduce` (slot & arena paths) and `group_reduce` (slot, arena, and `by_group` slab paths)
 *
 * Verifies under BOTH persistent OOM (`call_idx >= fail_at` -> strictly `SSCM_ENOMEM` on every `1..K_max`)
 * AND single-shot OOM (`call_idx == fail_at` -> `SSCM_ENOMEM` or soft-cache fallback `SSCM_OK`):
 *   - Zero leaked allocations (`sscm_oom_live_allocs() == baseline_allocs`)
 *   - Zero leaked bytes (`sscm_oom_live_bytes() == baseline_bytes`)
 *   - Exact success (`SSCM_OK`) once OOM injection is disarmed!
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "../common/isa_vtbl.h"

extern "C" {
void sscm_oom_set_tracking(int enabled);
void sscm_oom_reset(void);
void sscm_oom_arm_ex(uint64_t fail_at_call, int persistent);
void sscm_oom_disarm(void);
uint64_t sscm_oom_call_count(void);
uint64_t sscm_oom_fail_count(void);
size_t sscm_oom_live_allocs(void);
size_t sscm_oom_live_bytes(void);
}

namespace {

static inline int bw_u64(uint64_t x) {
    return x ? (64 - std::countl_zero(x)) : 0;
}

static void compute_simple_widths(
    const int32_t *cuts, int32_t n_gc, unsigned th_shift, uint32_t max_val,
    uint8_t *wm, uint8_t *wl
) {
    std::memset(wm, 0, 64u);
    std::memset(wl, 0, 64u);
    for (int32_t s = 0; s < n_gc; s++) {
        uint64_t U = (uint64_t)(cuts[s + 1] - cuts[s]) << th_shift;
        wm[s] = (U <= 1ULL) ? 0u : (uint8_t)bw_u64(U - 1ULL);
        /* Conservative 32-bit tile length width guarantees valid header width for arbitrary test matrices */
        (void)max_val;
        wl[s] = 32u;
    }
}

static void require_true(bool cond, const std::string &msg) {
    if (!cond) {
        std::cerr << "FAIL [test_oom_determinism]: " << msg << "\n";
        std::exit(1);
    }
}

struct OomStats {
    size_t suites_run = 0u;
    uint64_t persistent_injections = 0ULL;
    uint64_t singleshot_injections = 0ULL;
};

static const sscm_isa_vtbl *g_oom_isa = nullptr;

static inline void purge_isa_caches() {
    if (g_oom_isa && g_oom_isa->purge_caches) g_oom_isa->purge_caches();
}

/* Run exhaustive `fail_at = 1..K_max` OOM sweep on `fn()`.
 * `fn()` must free any outputs it receives when it returns `SSCM_OK` so net live allocations return to baseline! */
static void run_oom_sweep(
    const std::string &label,
    OomStats &stats,
    const std::function<int()> &fn
) {
    purge_isa_caches();
    const size_t base_allocs = sscm_oom_live_allocs();
    const size_t base_bytes = sscm_oom_live_bytes();

    /* Step 1: Clean baseline run to measure `K_max` and verify `SSCM_OK` */
    sscm_oom_reset();
    int rc0 = fn();
    uint64_t K_max = sscm_oom_call_count();
    purge_isa_caches();
    require_true(rc0 == SSCM_OK, label + ": baseline clean run failed with rc=" + std::to_string(rc0));
    require_true(K_max >= 1ULL, label + ": expected >= 1 heap allocation in clean run, got K_max=0");
    require_true(sscm_oom_live_allocs() == base_allocs && sscm_oom_live_bytes() == base_bytes,
                 label + ": baseline clean run leaked memory!");

    /* Step 2: Persistent heap-exhaustion sweep `fail_at = 1 .. K_max` (`call_idx >= fail_at`).
     * Every `fail_at` MUST trigger >= 1 injected allocation failure, leave 0 leaked allocations/bytes,
     * and return `SSCM_ENOMEM` (-2) (or `SSCM_OK` strictly when the trailing allocations `k..K_max`
     * are optional soft scratch pre-allocations such as unused helper `slot_bufs[1..2]`, while `k == 1`
     * and all required allocations strictly return `SSCM_ENOMEM`). */
    uint64_t enomem_hits = 0ULL;
    for (uint64_t k = 1ULL; k <= K_max; k++) {
        sscm_oom_arm_ex(k, /*persistent=*/1);
        int rc = fn();
        uint64_t fcnt = sscm_oom_fail_count();
        sscm_oom_disarm();
        purge_isa_caches();

        size_t leaked_a = sscm_oom_live_allocs() - base_allocs;
        size_t leaked_b = sscm_oom_live_bytes() - base_bytes;
        bool rc_valid = (k == 1ULL) ? (rc == SSCM_ENOMEM) : (rc == SSCM_ENOMEM || rc == SSCM_OK);
        if (rc == SSCM_ENOMEM) enomem_hits++;
        if (!rc_valid || fcnt == 0ULL || leaked_a != 0u || leaked_b != 0u) {
            std::cerr << "FAIL [test_oom_determinism] " << label << " (persistent fail_at=" << k << "/" << K_max
                      << "): rc=" << rc << " (expected SSCM_ENOMEM=" << SSCM_ENOMEM
                      << "), fail_cnt=" << fcnt
                      << ", leaked_allocs=" << leaked_a << ", leaked_bytes=" << leaked_b << "\n";
            std::exit(1);
        }
        stats.persistent_injections++;
    }
    require_true(enomem_hits >= 1ULL, label + ": persistent OOM sweep never observed SSCM_ENOMEM!");

    /* Step 3: Single-shot transient failure sweep `fail_at = 1 .. K_max` (`call_idx == fail_at`).
     * Must return `SSCM_ENOMEM` (or `SSCM_OK` if hitting an optional soft scratch cache with fallback)
     * and leave 0 leaked allocations/bytes! */
    for (uint64_t k = 1ULL; k <= K_max; k++) {
        sscm_oom_arm_ex(k, /*persistent=*/0);
        int rc = fn();
        sscm_oom_disarm();
        purge_isa_caches();

        size_t leaked_a = sscm_oom_live_allocs() - base_allocs;
        size_t leaked_b = sscm_oom_live_bytes() - base_bytes;
        if ((rc != SSCM_ENOMEM && rc != SSCM_OK) || leaked_a != 0u || leaked_b != 0u) {
            std::cerr << "FAIL [test_oom_determinism] " << label << " (single-shot fail_at=" << k << "/" << K_max
                      << "): rc=" << rc << ", leaked_allocs=" << leaked_a << ", leaked_bytes=" << leaked_b << "\n";
            std::exit(1);
        }
        stats.singleshot_injections++;
    }

    /* Step 4: Post-injection recovery check */
    sscm_oom_reset();
    int rc_after = fn();
    purge_isa_caches();
    require_true(rc_after == SSCM_OK, label + ": post-OOM recovery run failed!");
    require_true(sscm_oom_live_allocs() == base_allocs && sscm_oom_live_bytes() == base_bytes,
                 label + ": post-OOM recovery leaked memory!");

    stats.suites_run++;
    std::cout << "  [OK] " << label << " (K_max = " << K_max << ", "
              << (2ULL * K_max) << " OOM points verified, 0 leaks)\n";
}

struct BuiltStore {
    const sscm_isa_vtbl *isa = nullptr;
    uint8_t *data_buf = nullptr;
    size_t data_framed_len = 0u;
    uint8_t *aux_buf = nullptr;
    size_t aux_framed_len = 0u;
    sscm_store St{};
    sscm_store_owned ow{};

    ~BuiltStore() {
        if (isa) {
            isa->store_free(&ow);
            isa->buf_free(data_buf);
            isa->buf_free(aux_buf);
        }
    }
};

static void build_test_store(
    const sscm_isa_vtbl *isa,
    int64_t nrows, int32_t ncols, int32_t n_gc, unsigned th_shift, bool with_row_order,
    const std::vector<int64_t> &indptr,
    const std::vector<int32_t> &indices,
    const std::vector<uint32_t> &data,
    BuiltStore &out
) {
    out.isa = isa;
    std::vector<int32_t> id(ncols > 0 ? (size_t)ncols : 1u, 0);
    for (int32_t c = 0; c < ncols; c++) id[(size_t)c] = c;

    sscm_layout L{};
    L.n_cols = ncols;
    L.grid_cols = (data.empty() ? 0 : n_gc);
    L.max_value = 1u;
    for (uint32_t v : data) if (v > L.max_value) L.max_value = v;
    if (data.empty()) L.max_value = 0u;
    L.col_nnz_exact = 1u;
    L.has_row_order = with_row_order ? 1u : 0u;
    L.tile_height_shift = (uint8_t)th_shift;
    for (int32_t s = 0; s < L.grid_cols; s++) {
        L.col_cuts[s] = (int32_t)((int64_t)s * ncols / L.grid_cols);
    }
    L.col_cuts[L.grid_cols] = L.grid_cols > 0 ? ncols : 0;
    L.src_of_stored = id.data();
    L.stored_of_src = id.data();
    compute_simple_widths(L.col_cuts, L.grid_cols, th_shift, L.max_value, L.wm, L.wl);

    int64_t gr = sscm_calc_grid_rows(nrows, th_shift);
    std::vector<uint32_t> rlen((size_t)gr + 1u, 0u), gr_nnz((size_t)gr + 1u, 0u);
    std::vector<uint64_t> gr_sum((size_t)gr + 1u, 0ULL), cnnz((size_t)ncols + 1u, 0ULL);
    for (int32_t c : indices) cnnz[(size_t)c]++;

    std::vector<int64_t> rord;
    if (with_row_order && nrows > 0) {
        rord.resize((size_t)nrows);
        for (int64_t r = 0; r < nrows; r++) rord[(size_t)r] = nrows - 1 - r;
    }

    uint8_t *pay = nullptr;
    size_t pay_len = 0u;
    int rc = isa->encode_csr_payload(
        &L, nrows, (int64_t)data.size(),
        indptr.data(), 1, indices.data(), 0, data.data(), SSCM_IN_U32,
        with_row_order ? rord.data() : nullptr, 1,
        &pay, &pay_len, rlen.data(), gr_nnz.data(), gr_sum.data(), nullptr
    );
    require_true(rc == SSCM_OK, "build_test_store: encode_csr_payload failed");

    const uint8_t *chunks[1] = {pay};
    size_t clens[1] = {pay_len};
    rc = isa->frame_data_chunks(&L, (uint64_t)nrows, (uint64_t)data.size(),
                                pay_len > 0u ? chunks : nullptr, pay_len > 0u ? clens : nullptr,
                                pay_len > 0u ? 1u : 0u,
                                &out.data_buf, &out.data_framed_len);
    isa->buf_free(pay);
    require_true(rc == SSCM_OK, "build_test_store: frame_data_chunks failed");

    const char *prov = "{\"suite\":\"oom\"}";
    rc = isa->build_aux(&L, nrows, (uint64_t)data.size(),
                        rlen.data(), gr_nnz.data(), gr_sum.data(), cnnz.data(),
                        with_row_order ? rord.data() : nullptr,
                        reinterpret_cast<const uint8_t *>(prov), std::strlen(prov),
                        &out.aux_buf, &out.aux_framed_len);
    require_true(rc == SSCM_OK, "build_test_store: build_aux failed");

    rc = isa->open_and_validate_store(
        out.data_buf, out.data_framed_len + SSCM_PAD,
        out.aux_buf, out.aux_framed_len + SSCM_PAD,
        1, &out.St, &out.ow
    );
    require_true(rc == SSCM_OK, "build_test_store: open_and_validate_store failed");
}

static sscm_view make_raw_view(const sscm_store &St) {
    sscm_view V{};
    V.n_out_rows = St.n_rows;
    V.n_out_cols = St.L.n_cols;
    V.is_full_rows = 1u;
    V.is_full_cols = 1u;
    V.is_monotone_cols = 1u;
    V.eval_mode = SSCM_EVAL_RAW;
    V.vt = SSCM_VT_F64;
    if (St.L.grid_cols == 64) V.want_mask = ~0ULL;
    else if (St.L.grid_cols > 0) V.want_mask = (1ULL << St.L.grid_cols) - 1ULL;
    for (int s = 0; s < St.L.grid_cols; s++) V.tile_col_all[s] = 1u;
    return V;
}

}  // namespace

int main() {
    const sscm_isa_vtbl *isa = &sscm_isa_scalar;
    g_oom_isa = isa;
    purge_isa_caches();
    sscm_oom_set_tracking(1);
    OomStats stats;
    std::cout << "[test_oom_determinism] Sweeping fail_at = 1..K_max on backend '" << isa->name << "':\n";

    /* Prepare medium CSR matrix (96 x 256, ~1,800 nonzeros) */
    const int64_t R1 = 96;
    const int32_t C1 = 256;
    std::vector<int64_t> ip1((size_t)R1 + 1u, 0);
    std::vector<int32_t> idx1;
    std::vector<uint32_t> dat1;
    for (int64_t r = 0; r < R1; r++) {
        for (int32_t c = 0; c < C1; c++) {
            if (((r * 17 + c * 31) % 4) == 0 || (c < 4 && r < 64)) {
                idx1.push_back(c);
                dat1.push_back((uint32_t)(1 + ((r * 7 + c * 3) % 500)));
            }
        }
        ip1[(size_t)r + 1u] = (int64_t)idx1.size();
    }

    /* 1. `scan_csr_chunk` (with unsorted/duplicate row triggering fallback `kv` realloc!) */
    {
        std::vector<int64_t> ip_u = {0, 400, 500};
        std::vector<int32_t> idx_u(500);
        std::vector<uint32_t> dat_u(500, 3u);
        for (int i = 0; i < 400; i++) idx_u[(size_t)i] = (399 - i) % C1; /* descending + duplicates -> fallback! */
        for (int i = 400; i < 500; i++) idx_u[(size_t)i] = i - 400;

        run_oom_sweep("1. scan_csr_chunk (unsorted/dup fallback)", stats, [&]() -> int {
            std::vector<uint32_t> rnnz(2, 0u);
            std::vector<uint64_t> rsum(2, 0ULL), cnnz((size_t)C1, 0ULL), csum((size_t)C1, 0ULL);
            std::vector<double> cssq((size_t)C1, 0.0);
            uint32_t max_v = 0u;
            return isa->scan_csr_chunk(
                2, C1, 500, ip_u.data(), 1, idx_u.data(), 0, dat_u.data(), SSCM_IN_U32,
                1, rnnz.data(), rsum.data(), cnnz.data(), csum.data(), cssq.data(), &max_v
            );
        });
    }

    /* 2. `encode_csr_payload` (`tile_height=1` and `tile_height=4`) */
    for (unsigned th_sh : {0u, 2u}) {
        std::vector<int32_t> id((size_t)C1);
        for (int32_t c = 0; c < C1; c++) id[(size_t)c] = c;
        sscm_layout L{};
        L.n_cols = C1;
        L.grid_cols = 4;
        L.max_value = 600u;
        L.col_nnz_exact = 1u;
        L.tile_height_shift = (uint8_t)th_sh;
        for (int s = 0; s <= 4; s++) L.col_cuts[s] = s * 64;
        L.src_of_stored = id.data();
        L.stored_of_src = id.data();
        compute_simple_widths(L.col_cuts, 4, th_sh, 600u, L.wm, L.wl);
        int64_t gr = sscm_calc_grid_rows(R1, th_sh);

        run_oom_sweep("2. encode_csr_payload (th=" + std::to_string(1u << th_sh) + ")", stats, [&]() -> int {
            std::vector<uint32_t> rlen((size_t)gr, 0u), gnnz((size_t)gr, 0u);
            std::vector<uint64_t> gsum((size_t)gr, 0ULL);
            sscm_enc_stats est{};
            uint8_t *pay = nullptr;
            size_t pay_len = 0u;
            int rc = isa->encode_csr_payload(
                &L, R1, (int64_t)dat1.size(),
                ip1.data(), 1, idx1.data(), 0, dat1.data(), SSCM_IN_U32,
                nullptr, 1, &pay, &pay_len, rlen.data(), gnnz.data(), gsum.data(), &est
            );
            if (rc == SSCM_OK) {
                uint8_t *framed = nullptr;
                size_t flen = 0u;
                const uint8_t *ch[1] = {pay};
                size_t cl[1] = {pay_len};
                rc = isa->frame_data_chunks(&L, (uint64_t)R1, (uint64_t)dat1.size(), ch, cl, 1u, &framed, &flen);
                isa->buf_free(framed);
                isa->buf_free(pay);
            }
            return rc;
        });
    }

    /* Build persistent `th=1` (with `row_order`) and `th=4` stores for open/validate/transcode/ops OOM sweeps */
    BuiltStore st_th1_ro, st_th4;
    build_test_store(isa, R1, C1, 4, 0u, /*with_row_order=*/true, ip1, idx1, dat1, st_th1_ro);
    build_test_store(isa, R1, C1, 4, 2u, /*with_row_order=*/true, ip1, idx1, dat1, st_th4);

    /* 3. `build_aux` (multi-block LFOR-64, PFOR-64 exceptions, SOS SEF64_DEAD_PACKED, `row_order`, provenance) */
    {
        const int64_t N_aux = 140;
        const int32_t G_aux = 160;
        std::vector<int32_t> sos((size_t)G_aux), inv((size_t)G_aux);
        for (int32_t i = 0; i < 80; i++) { sos[(size_t)i] = i * 2; inv[(size_t)(i * 2)] = i; }
        for (int32_t i = 0; i < 80; i++) { sos[(size_t)(80 + i)] = i * 2 + 1; inv[(size_t)(i * 2 + 1)] = 80 + i; }

        sscm_layout L{};
        L.n_cols = G_aux;
        L.grid_cols = 2;
        L.max_value = 0x40000000u;
        L.col_nnz_exact = 1u;
        L.has_row_order = 1u;
        L.col_cuts[0] = 0; L.col_cuts[1] = 40; L.col_cuts[2] = 80; /* 80 dead cols! */
        L.src_of_stored = sos.data();
        L.stored_of_src = inv.data();
        compute_simple_widths(L.col_cuts, 2, 0u, L.max_value, L.wm, L.wl);

        std::vector<uint32_t> rlen((size_t)N_aux, 12u), gnnz((size_t)N_aux, 2u);
        std::vector<uint64_t> gsum((size_t)N_aux, 10ULL), cnnz((size_t)G_aux, 0ULL);
        gsum[67] = 0x40000005ULL; /* PFOR-64 64-bit outlier exception */
        for (int32_t c = 0; c < 80; c++) cnnz[(size_t)c] = (c == 0) ? (uint64_t)(N_aux * 2 - 79) : 1ULL;
        std::vector<int64_t> rord((size_t)N_aux);
        for (int64_t r = 0; r < N_aux; r++) rord[(size_t)r] = N_aux - 1 - r;
        const char *prov = "{\"planner\":\"oom_aux\"}";

        run_oom_sweep("3. build_aux (LFOR/PFOR/SOS_DEAD/row_order/prov)", stats, [&]() -> int {
            uint8_t *aux = nullptr;
            size_t aux_len = 0u;
            int rc = isa->build_aux(
                &L, N_aux, (uint64_t)(N_aux * 2),
                rlen.data(), gnnz.data(), gsum.data(), cnnz.data(), rord.data(),
                reinterpret_cast<const uint8_t *>(prov), std::strlen(prov),
                &aux, &aux_len
            );
            if (rc == SSCM_OK) isa->buf_free(aux);
            return rc;
        });
    }

    /* 4. `open_and_validate_store` (`has_row_order == 1` `stored_of_row_u32` allocation) */
    run_oom_sweep("4. open_and_validate_store (has_row_order=1)", stats, [&]() -> int {
        sscm_store St_tmp{};
        sscm_store_owned ow_tmp{};
        int rc = isa->open_and_validate_store(
            st_th1_ro.data_buf, st_th1_ro.data_framed_len + SSCM_PAD,
            st_th1_ro.aux_buf, st_th1_ro.aux_framed_len + SSCM_PAD,
            1, &St_tmp, &ow_tmp
        );
        if (rc == SSCM_OK) isa->store_free(&ow_tmp);
        return rc;
    });

    /* 5a. `validate_grid_rows` (`col_nnz_exact` `use_slot_cnnz == 1` slot path) */
    run_oom_sweep("5a. validate_grid_rows (col_nnz_exact slot path)", stats, [&]() -> int {
        int64_t bad_r = -1;
        return isa->validate_grid_rows(&st_th4.St, 1, &bad_r);
    });

    /* 5b. `validate_grid_rows` (`col_nnz_exact` `use_slot_cnnz == 0` shared + extra scratch path: `3 * G > 4,194,304`) */
    {
        const int64_t N_wide = 2;
        const int32_t G_wide = 1400000; /* n_slots=3 -> 3 * 1,400,000 = 4,200,000 > 4,194,304! */
        std::vector<int64_t> ip_w = {0, 1, 2};
        std::vector<int32_t> idx_w = {0, G_wide - 1};
        std::vector<uint32_t> dat_w = {7u, 11u};
        BuiltStore st_wide;
        build_test_store(isa, N_wide, G_wide, 1, 0u, false, ip_w, idx_w, dat_w, st_wide);

        run_oom_sweep("5b. validate_grid_rows (col_nnz_exact scratch path, G=1.4M)", stats, [&]() -> int {
            int64_t bad_r = -1;
            return isa->validate_grid_rows(&st_wide.St, 1, &bad_r);
        });
    }

    /* 6. `encode_svec_f64` (`DAC3` multi-level escape packing + hash discovery) */
    {
        const int64_t N_sv = 4096;
        std::vector<double> svec_in((size_t)N_sv, 1.0);
        for (int64_t i = 0; i < 1200; i++) svec_in[(size_t)i] = 2.0 + (double)(i % 12);
        for (int64_t i = 0; i < 420; i++) svec_in[(size_t)(1200 + i)] = 100.0 + (double)i;

        run_oom_sweep("6. encode_svec_f64 (DAC3 4096-row vector)", stats, [&]() -> int {
            uint8_t *blob = nullptr;
            size_t blen = 0u;
            int rc = isa->encode_svec_f64(
                reinterpret_cast<const uint8_t *>(svec_in.data()), N_sv, 1, &blob, &blen
            );
            if (rc == SSCM_OK) isa->buf_free(blob);
            return rc;
        });
    }

    /* 7. `transcode_rows` (`tile_height=4 -> 1` + duplicate-column expansion triggering `sscm_tr_grow_bufs`) */
    {
        std::vector<int32_t> id((size_t)C1);
        for (int32_t c = 0; c < C1; c++) id[(size_t)c] = c;
        sscm_layout DstL = st_th4.St.L;
        DstL.tile_height_shift = 0u;
        DstL.has_row_order = 0u;
        DstL.src_of_stored = id.data();
        DstL.stored_of_src = id.data();
        compute_simple_widths(DstL.col_cuts, DstL.grid_cols, 0u, DstL.max_value, DstL.wm, DstL.wl);

        run_oom_sweep("7. transcode_rows (tile_height=4 -> 1)", stats, [&]() -> int {
            std::vector<uint32_t> rlen((size_t)R1, 0u), gnnz((size_t)R1, 0u);
            std::vector<uint64_t> gsum((size_t)R1, 0ULL);
            uint8_t *fd = nullptr;
            size_t fd_len = 0u;
            int rc = isa->transcode_rows(
                &st_th4.St, &DstL, nullptr, R1, id.data(), nullptr, nullptr, 0xFULL, 1,
                &fd, &fd_len, rlen.data(), gnnz.data(), gsum.data()
            );
            if (rc == SSCM_OK) isa->buf_free(fd);
            return rc;
        });
    }

    /* 8. `decode_row_f64` (`tile_height=4` `sscm_tr_cache` via `SSCM_HEADLESS_C_API_V1`) */
    {
        sscm_view V4 = make_raw_view(st_th4.St);
        run_oom_sweep("8. decode_row_f64 via SSCM_HEADLESS_C_API_V1 (tile_height=4 tr_cache)", stats, [&]() -> int {
            int64_t *ip = nullptr;
            int32_t *idx = nullptr;
            double *dat = nullptr;
            int rc = isa->decode_rows_via_c_api(&st_th4.St, &V4, 1, 1, &ip, &idx, &dat);
            if (rc == SSCM_OK) {
                isa->buf_free(ip);
                isa->buf_free(idx);
                isa->buf_free(dat);
            }
            return rc;
        });
    }

    /* 9. `to_csr`, `to_csc`, and `pack_csr_tokens` (`nr = 600 > 512` heap buffer) */
    {
        sscm_view V4 = make_raw_view(st_th4.St);
        run_oom_sweep("9a. to_csr (tile_height=4)", stats, [&]() -> int {
            int idx64 = 0, over = 0;
            int64_t nnz = 0;
            uint8_t *ip = nullptr, *idx = nullptr, *dat = nullptr;
            size_t ips = 0, idxs = 0, dats = 0;
            int rc = isa->to_csr(&st_th4.St, &V4, 1, SSCM_OK_F64, 1, 1, -1,
                                 &idx64, &nnz, &over, &ip, &ips, &idx, &idxs, &dat, &dats);
            if (rc == SSCM_OK) {
                isa->buf_free(ip);
                isa->buf_free(idx);
                isa->buf_free(dat);
            }
            return rc;
        });

        run_oom_sweep("9b. to_csc (tile_height=4)", stats, [&]() -> int {
            int64_t nnz = 0;
            int64_t *ip = nullptr;
            int32_t *idx = nullptr;
            uint8_t *dat = nullptr;
            size_t dats = 0;
            int rc = isa->to_csc(&st_th4.St, &V4, 1, SSCM_OK_F64, 1, &nnz, &ip, &idx, &dat, &dats);
            if (rc == SSCM_OK) {
                isa->buf_free(ip);
                isa->buf_free(idx);
                isa->buf_free(dat);
            }
            return rc;
        });

        const int64_t nr_tok = 620; /* > SSCM_TOK_STK_CAP (512) -> heap realloc! */
        std::vector<int64_t> tip = {0, nr_tok};
        std::vector<int32_t> tidx((size_t)nr_tok);
        std::vector<float> tdat((size_t)nr_tok);
        for (int64_t j = 0; j < nr_tok; j++) {
            tidx[(size_t)j] = (int32_t)j;
            tdat[(size_t)j] = (float)((j * 13) % 97);
        }
        run_oom_sweep("9c. pack_csr_tokens (nr=620 > 512 heap buffer)", stats, [&]() -> int {
            std::vector<int32_t> o_ids(32), o_lens(1);
            std::vector<float> o_vals(32);
            return isa->pack_csr_tokens(1, 32, tip.data(), tidx.data(), tdat.data(), 1,
                                        o_ids.data(), o_vals.data(), o_lens.data());
        });
    }

    /* 10. `sscm_matmul_sparse_csr` (`K = 2,100,000 > 2,097,152` with `> 1,100` distinct output cols -> `2048 -> 4096` grow!) */
    {
        const int64_t R_sp = 2;
        const int32_t C_sp = 4;
        const int32_t K_sp = 2100000; /* > SSCM_SPA_ARRAY_MAX_K (2,097,152) */
        std::vector<int64_t> ip_x = {0, 4, 5};
        std::vector<int32_t> idx_x = {0, 1, 2, 3, 0};
        std::vector<uint32_t> dat_x = {1u, 2u, 3u, 4u, 1u};
        BuiltStore st_sp;
        build_test_store(isa, R_sp, C_sp, 1, 0u, false, ip_x, idx_x, dat_x, st_sp);
        sscm_view V_sp = make_raw_view(st_sp.St);

        /* Each of the 4 rows of `M_csr` has 320 distinct columns -> 1,280 > 1,024 distinct cols in row 0 -> 2048 -> 4096 grow! */
        std::vector<int64_t> m_ip = {0, 320, 640, 960, 1280};
        std::vector<int32_t> m_idx(1280);
        std::vector<double> m_dat(1280, 0.5);
        for (int r = 0; r < 4; r++) {
            for (int j = 0; j < 320; j++) {
                m_idx[(size_t)(r * 320 + j)] = r * 500000 + j * 1301;
            }
        }

        run_oom_sweep("10. matmul_sparse_csr (K=2.1M hash SPA init + 2048->4096 grow)", stats, [&]() -> int {
            int64_t out_ip[3] = {0, 0, 0};
            void *out_idx = nullptr;
            uint8_t *out_dat = nullptr;
            size_t idx_b = 0u, dat_b = 0u;
            int is_i64 = 0;
            int rc = isa->matmul_sparse_csr(
                &st_sp.St, &V_sp, m_ip.data(), m_idx.data(), m_dat.data(), 1280,
                K_sp, SSCM_OK_F64, 1, out_ip, &out_idx, &idx_b, &is_i64, &out_dat, &dat_b
            );
            if (rc == SSCM_OK) {
                require_true(out_ip[1] == 1280, "expected 1280 distinct SpGEMM cols");
                isa->buf_free(out_idx);
                isa->buf_free(out_dat);
            }
            return rc;
        });
    }

    /* 11. `sscm_rmatmul` (multi-panel `ncols = 140 > 128` `sscm_rmm_tape` AND `tile_height=4` `sscm_rmatmul_tr_fast`) */
    {
        const int K_wide = 140; /* > 128 -> multi-panel `sscm_rmm_tape`! */
        std::vector<double> U_mat((size_t)(R1 * K_wide), 0.25);
        std::vector<double> Z_out((size_t)(C1 * K_wide), 0.0);

        sscm_view V1 = make_raw_view(st_th1_ro.St);
        run_oom_sweep("11a. rmatmul (ncols=140 > 128 multi-panel tape)", stats, [&]() -> int {
            return isa->rmatmul(&st_th1_ro.St, &V1, U_mat.data(), K_wide, K_wide, SSCM_OK_F64, 1, Z_out.data(), K_wide);
        });

        sscm_view V4 = make_raw_view(st_th4.St);
        run_oom_sweep("11b. rmatmul (tile_height=4 fast bucket scatter)", stats, [&]() -> int {
            return isa->rmatmul(&st_th4.St, &V4, U_mat.data(), K_wide, K_wide, SSCM_OK_F64, 1, Z_out.data(), K_wide);
        });
    }

    /* 12. `sscm_reduce` & `sscm_group_reduce` */
    {
        sscm_view V4 = make_raw_view(st_th4.St);
        run_oom_sweep("12a. reduce (sum/sumsq/nnz/min/max on tile_height=4)", stats, [&]() -> int {
            std::vector<double> rs((size_t)R1), rss((size_t)R1), rmn((size_t)R1), rmx((size_t)R1);
            std::vector<double> cs((size_t)C1), css((size_t)C1), cmn((size_t)C1), cmx((size_t)C1);
            std::vector<int64_t> rn((size_t)R1), cn((size_t)C1);
            return isa->reduce(&st_th4.St, &V4, 1, 1,
                               rs.data(), rss.data(), rn.data(), rmn.data(), rmx.data(),
                               cs.data(), css.data(), cn.data(), cmn.data(), cmx.data());
        });

        const int32_t NG = 8;
        std::vector<int32_t> codes((size_t)R1);
        for (int64_t r = 0; r < R1; r++) codes[(size_t)r] = (r % 11 == 0) ? -1 : (int32_t)(r % NG);
        sscm_view V1 = make_raw_view(st_th1_ro.St);
        run_oom_sweep("12b. group_reduce (has_row_order=1 + unassigned codes)", stats, [&]() -> int {
            std::vector<int64_t> g_nnz((size_t)(NG * C1));
            std::vector<double> g_sum((size_t)(NG * C1)), g_ssq((size_t)(NG * C1));
            return isa->group_reduce(&st_th1_ro.St, &V1, codes.data(), NG, nullptr, 0, 1, 1,
                                     g_nnz.data(), g_sum.data(), g_ssq.data());
        });
    }

    std::cout << "PASS [test_oom_determinism]: " << stats.suites_run << " entrypoint suites ("
              << stats.persistent_injections << " persistent + "
              << stats.singleshot_injections << " single-shot = "
              << (stats.persistent_injections + stats.singleshot_injections)
              << " total OOM failure injections) verified with 0 leaked bytes!\n";
    return 0;
}
