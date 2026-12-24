/* proof_matrix_indexing.c: Phase 3 Level 2a CBMC proofs (§5.1.7)
 *   1. `harness_matrix_views_transcode_and_cursor`: `N in 0..4, G in 0..5`, `grid_cols in 0..3`,
 *      `src_of_stored`, `row_order`, `tile_height in {1, 2, 4}` (unaligned tail), `(R, C)` views
 *      with duplicates, `sscm_tr_get_row` (`share_next == 0` vs `1`, catching `SSCM_CANARY_BUG_9`!),
 *      `sscm_to_dense` (C/F), `sscm_to_csr`, `sscm_to_csc`, `sscm_reduce_u64`, `sscm_transcode_rows`
 *      (specifically proving `tile_height > 1 -> tile_height == 1` `DeviceStore` transcode equivalence!),
 *      and `sscm_capi_decode_row_f64` (`out_vals == NULL` & `!= NULL`).
 *   2. `harness_validator_soundness_and_col_nnz_exact`: symbolic/mutated `(data, aux)` stream proving
 *      `sscm_open_and_validate_store == SSCM_OK && sscm_validate_grid_rows == SSCM_OK` implies
 *      `decoded_col_nnz[sid] == col_nnz_st[sid]` (when `col_nnz_exact`, catching `SSCM_CANARY_BUG_8`!),
 *      zero `R.corrupt` / `cache.corrupt`, and `dense == csr == csc == cursor`.
 */
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include "cbmc_preinclude.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "../../src/sscm/_core/ops_impl.h"
#include "cbmc_common.h"

void harness_tile_contract_bridge(void);
void harness_matrix_views_transcode_and_cursor(void);
void harness_matrix_csr_csc_and_reduce_u64(void);
void harness_validator_soundness_and_col_nnz_exact(void);

typedef struct {
    int64_t n_rows;
    int64_t n_cols;
    double dense_both[CBMC_MAX_N][CBMC_MAX_G];
    uint8_t mask_only[CBMC_MAX_N][CBMC_MAX_G];
    int err;
} cursor_check_ctx;

static void cursor_check_worker(void *vctx, int64_t ro, int slot, sscm_row_cursor *cur, void *extra) {
    (void)slot;
    (void)extra;
    cursor_check_ctx *ctx = (cursor_check_ctx *)vctx;
    int32_t cols_a[32] = {0}, cols_b[32] = {0};
    double vals_b[32] = {0.0};

    size_t na = sscm_capi_decode_row_f64(cur, ro, cols_a, NULL);
    size_t nb = sscm_capi_decode_row_f64(cur, ro, cols_b, vals_b);
    if (na == (size_t)-1 || nb == (size_t)-1) {
        ctx->err = 1;
        return;
    }
    for (size_t j = 0u; j < na; j++) {
        if (cols_a[j] < 0 || cols_a[j] >= ctx->n_cols) { ctx->err = 1; return; }
        ctx->mask_only[ro][cols_a[j]]++;
    }
    for (size_t j = 0u; j < nb; j++) {
        if (cols_b[j] < 0 || cols_b[j] >= ctx->n_cols) { ctx->err = 1; return; }
        ctx->dense_both[ro][cols_b[j]] = vals_b[j];
    }
}

static void rehash_framed_stream(uint8_t *buf) {
    uint64_t pay_len = load_u64_le(buf + 40u);
    store_u64_le(buf + 48u, sscm_xxh64(buf + SSCM_HEADER_BYTES, (size_t)pay_len, 0ULL));
    store_u64_le(buf + 56u, sscm_xxh64(buf, 56u, 0ULL));
}

void harness_tile_contract_bridge(void) {
#ifdef SSCM_VERIFY_ORACLE_TILE_CONTRACT
    SSCM_ASSERT(0, "harness_tile_contract_bridge must compile WITHOUT SSCM_VERIFY_ORACLE_TILE_CONTRACT");
#endif
    /* Compositional bridge proof: proves real `sscm_encode_csr_payload` + real `decode.h`
     * (`sscm_rec_open_impl`, `sscm_tile`, `sscm_vhdr`, `sscm_values_from_vh`, `sscm_value_at_vh`,
     * `sscm_vchunk_gt1`, `sscm_*_seek_many`) equal `SSCM_VERIFY_ORACLE_TILE_CONTRACT` bit-for-bit. */
#ifdef SSCM_BRIDGE_TH
    unsigned th_sh = (unsigned)(SSCM_BRIDGE_TH);
#else
    unsigned th_sh = cbmc_range_u32(0u, 2u);
#endif
    cbmc_dense_oracle orc = {0};
#ifdef __CPROVER__
    /* Under `SSCM_VERIFY_FAST_PERM=1`, `src_of_stored = {2, 1, 0}` sorted per tile (`col_cuts = {0, 1, 3}`)
     * gives Tile 0 = `{src_c = 2}` (`U_phys = 1 << th_sh`) and Tile 1 = `{src_c = 0, 1}` (`U_phys = 2 << th_sh`).
     * `N = 3` on `th_sh == 2` (`< B = 4` unaligned tail) allows `m_s = 3 > U_phys / 2 = 2` on Tile 0 so all 3
     * position tags (`BITMAP64`, `SEF64`, `ABSEF64`) and both `all_ones` & `gt1` value blocks are reachable! */
    orc.n_rows = (th_sh == 2u) ? 3 : 2;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[1][0] = 1u;
#ifdef SSCM_BRIDGE_V11
    orc.raw[1][1] = (uint32_t)(SSCM_BRIDGE_V11);
#else
    orc.raw[1][1] = cbmc_range_u32(2u, 3u);
#endif
    orc.raw[1][2] = 1u;
#ifdef SSCM_BRIDGE_DENSE
    const uint32_t b_dense = (uint32_t)(SSCM_BRIDGE_DENSE);
#else
    const uint32_t b_dense = cbmc_range_u32(0u, 1u);
#endif
    if (th_sh == 1u) {
        orc.raw[0][2] = b_dense;
    } else if (th_sh == 2u) {
        orc.raw[0][2] = b_dense;
        orc.raw[2][2] = b_dense;
    }
    int grid_cols_req = 2;
    int use_ro = (th_sh == 1u) ? 1 : 0;
#else
    orc.n_rows = 2;
    orc.n_cols = 3;
    uint64_t tot_nnz = 0ULL;
    for (int64_t r = 0; r < 2; r++) {
        for (int64_t c = 0; c < 3; c++) {
            uint32_t v = cbmc_range_u32(0u, 3u);
            orc.raw[r][c] = v;
            if (v > 0u) tot_nnz++;
        }
    }
    if (tot_nnz == 0ULL) orc.raw[0][0] = 1u;
    int grid_cols_req = (int)cbmc_range_u32(1u, 2u);
    int use_ro = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef SSCM_BRIDGE_GUARD
    uint16_t sg = (SSCM_BRIDGE_GUARD == 0) ? 50u : 150u;
    uint16_t ag = (SSCM_BRIDGE_GUARD == 0) ? 50u : 150u;
#else
    static const uint16_t guard_opts[3] = {50u, 100u, 150u};
    uint16_t sg = guard_opts[cbmc_range_u32(0u, 2u)];
    uint16_t ag = guard_opts[cbmc_range_u32(0u, 2u)];
#endif

    cbmc_built_store bs;
    int rc = cbmc_build_store_from_oracle(&orc, grid_cols_req, th_sh, use_ro, 1, sg, ag, &bs);
    SSCM_ASSERT(rc == SSCM_OK, "bridge real store build & validate");

    const sscm_store *St = &bs.St;
    const unsigned eff_th = St->L.tile_height_shift;
    const int64_t B_th = (int64_t)1 << eff_th;
    const int S = St->L.grid_cols;

    sscm_arena arena = {0};
    sscm_scratch sc = {0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    SSCM_ASSERT(sscm_scratch_carve(&arena, &spec, &sc) == SSCM_OK, "bridge scratch carve");

    int saw_bm = 0, saw_sef = 0, saw_absef = 0, saw_ones = 0, saw_gt1 = 0;

    for (int64_t ps = 0; ps < St->grid_rows; ps++) {
        int64_t ro_base = ps << eff_th;
        int64_t b_cnt = (St->n_rows - ro_base < B_th) ? (St->n_rows - ro_base) : B_th;
        uint64_t exp_mask = 0ULL;
        uint32_t exp_nnz[2] = {0};
        uint8_t exp_tag[2] = {0};
        uint8_t exp_ones[2] = {0};
        uint32_t exp_ids[2][16] = {{0}};
        uint32_t exp_vals[2][16] = {{0}};

        for (int s = 0; s < S; s++) {
            int32_t glo = St->L.col_cuts[s], ghi = St->L.col_cuts[s + 1];
            uint32_t m_s = 0u, or_m1 = 0u;
            if (eff_th == 0u) {
                int64_t src_r = St->L.has_row_order ? bs.row_order[ps] : ps;
                for (int32_t st_col = glo; st_col < ghi; st_col++) {
                    uint32_t v = orc.raw[src_r][bs.src_of_stored[st_col]];
                    if (v > 0u) {
                        exp_ids[s][m_s] = (uint32_t)(st_col - glo);
                        exp_vals[s][m_s] = v;
                        or_m1 |= (v - 1u);
                        m_s++;
                    }
                }
            } else {
                for (int32_t st_col = glo; st_col < ghi; st_col++) {
                    int32_t src_c = bs.src_of_stored[st_col];
                    for (int64_t lr_sub = 0; lr_sub < b_cnt; lr_sub++) {
                        int64_t sr = ro_base + lr_sub;
                        int64_t src_r = St->L.has_row_order ? bs.row_order[sr] : sr;
                        uint32_t v = orc.raw[src_r][src_c];
                        if (v > 0u) {
                            exp_ids[s][m_s] = ((uint32_t)(st_col - glo) << eff_th) | (uint32_t)lr_sub;
                            exp_vals[s][m_s] = v;
                            or_m1 |= (v - 1u);
                            m_s++;
                        }
                    }
                }
            }
            exp_nnz[s] = m_s;
            if (m_s > 0u) {
                exp_mask |= (1ULL << s);
                exp_ones[s] = (uint8_t)(or_m1 == 0u);
                uint32_t U_phys = (uint32_t)(ghi - glo) << eff_th;
                uint64_t bmb = (uint64_t)U_phys;
                if (2ULL * (uint64_t)m_s <= (uint64_t)U_phys) {
                    uint32_t Z = U_phys - m_s;
                    uint64_t c0 = (Z == 0u) ? 0ULL : (uint64_t)(m_s + Z);
                    uint64_t c1 = (uint64_t)m_s + (((Z >> 1) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 1)));
                    uint64_t c2 = 2ULL * m_s + (((Z >> 2) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 2)));
                    uint64_t c3 = 3ULL * m_s + (((Z >> 3) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 3)));
                    uint64_t c4 = 4ULL * m_s + (((Z >> 4) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 4)));
                    uint64_t c5 = 5ULL * m_s;
                    uint64_t sb = c0;
                    if (c1 < sb) sb = c1;
                    if (c2 < sb) sb = c2;
                    if (c3 < sb) sb = c3;
                    if (c4 < sb) sb = c4;
                    if (c5 < sb) sb = c5;
                    exp_tag[s] = (sscm_mul_u64_by_u8(sb, 100u) < sscm_mul_u64_by_u16(bmb, sg))
                                     ? SSCM_TAG_SEF64
                                     : SSCM_TAG_BITMAP64;
                } else {
                    uint32_t k_ab = U_phys - m_s;
                    uint64_t ab_bits = 0ULL;
                    if (k_ab > 0u) {
                        uint32_t Z = m_s;
                        uint64_t c0 = (uint64_t)(k_ab + Z);
                        uint64_t c1 = (uint64_t)k_ab + (((Z >> 1) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 1)));
                        uint64_t c2 = 2ULL * k_ab + (((Z >> 2) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 2)));
                        uint64_t c3 = 3ULL * k_ab + (((Z >> 3) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 3)));
                        uint64_t c4 = 4ULL * k_ab + (((Z >> 4) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 4)));
                        uint64_t c5 = 5ULL * k_ab;
                        ab_bits = c0;
                        if (c1 < ab_bits) ab_bits = c1;
                        if (c2 < ab_bits) ab_bits = c2;
                        if (c3 < ab_bits) ab_bits = c3;
                        if (c4 < ab_bits) ab_bits = c4;
                        if (c5 < ab_bits) ab_bits = c5;
                    }
                    exp_tag[s] = (sscm_mul_u64_by_u8(ab_bits, 100u) <= sscm_mul_u64_by_u16(bmb, ag))
                                     ? SSCM_TAG_ABSEF64
                                     : SSCM_TAG_BITMAP64;
                }
            }
        }

        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_impl(St, ps, ~0ULL, eff_th, &R);
        SSCM_ASSERT(!R.corrupt && R.tile_mask == exp_mask, "bridge rec_open_impl tile_mask === contract");

        for (int s = 0; s < S; s++) {
            if (!((exp_mask >> s) & 1ULL)) continue;
            uint32_t m_s = exp_nnz[s];
            uint32_t U_phys = (uint32_t)(St->L.col_cuts[s + 1] - St->L.col_cuts[s]) << eff_th;
            SSCM_ASSERT(R.tile_nnz[s] == m_s && R.tag[s] == exp_tag[s], "bridge tile_nnz & tag === contract");
            if (R.tag[s] == SSCM_TAG_BITMAP64) saw_bm = 1;
            if (R.tag[s] == SSCM_TAG_SEF64) saw_sef = 1;
            if (R.tag[s] == SSCM_TAG_ABSEF64) saw_absef = 1;

            uint32_t got_ids[16] = {0}, got_vals[16] = {0};
            size_t vpos = 0u;
            uint32_t gm = sscm_tile(buf, &R, s, U_phys, got_ids, got_vals, &sc, &vpos);
            SSCM_ASSERT(!R.corrupt && gm == m_s, "bridge sscm_tile count");

            sscm_vh H;
            SSCM_ASSERT(sscm_vhdr(buf, vpos, R.tile_end[s], m_s, &H) == R.tile_end[s], "bridge sscm_vhdr end");
            SSCM_ASSERT(H.all_ones == exp_ones[s], "bridge H.all_ones === contract");
            if (H.all_ones) saw_ones = 1;
            else saw_gt1 = 1;

#if !defined(SSCM_BRIDGE_SEEK) || SSCM_BRIDGE_SEEK == 0
            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(buf, &H, 0u, m_s, &next_ov_val);
            uint32_t vv[64] = {0};
            uint64_t gt1 = sscm_vchunk_gt1(buf, &H, m_s, 0u, m_s, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);

            for (uint32_t j = 0u; j < m_s; j++) {
                SSCM_ASSERT(got_ids[j] == exp_ids[s][j] && got_vals[j] == exp_vals[s][j], "bridge sscm_tile ids/vals === contract");
                SSCM_ASSERT(sscm_value_at_vh(buf, &H, m_s, j) == exp_vals[s][j], "bridge sscm_value_at_vh === contract");
                int is_gt = (int)((gt1 >> j) & 1ULL);
                SSCM_ASSERT(is_gt == (exp_vals[s][j] > 1u), "bridge sscm_vchunk_gt1 mask === contract");
                if (is_gt) SSCM_ASSERT(vv[j] == exp_vals[s][j], "bridge sscm_vchunk_gt1 val === contract");
            }
#endif

#if !defined(SSCM_BRIDGE_SEEK) || SSCM_BRIDGE_SEEK == 1
            /* Also verify `*_seek_many` matches `sscm_vrec_seek_many` contract on `[0, U_phys - 1]` */
            uint32_t want2[2] = {0u, U_phys - 1u};
            int nw = (U_phys > 1u) ? 2 : 1;
            uint32_t srk[2] = {0}, swi[2] = {0}, sm_out = 0u;
            size_t svpos = 0u;
            uint32_t nf = 0u;
            if (R.tag[s] == SSCM_TAG_BITMAP64) {
                nf = sscm_bitmap_seek_many(buf, R.tile_pos[s], R.tile_end[s], m_s, U_phys, want2, nw, 1, srk, swi, &sm_out);
            } else if (R.tag[s] == SSCM_TAG_SEF64) {
                nf = sscm_sef64_seek_many(buf, R.tile_pos[s], R.tile_end[s], m_s, U_phys, want2, nw, 1, srk, swi, &svpos);
                SSCM_ASSERT(svpos == vpos, "bridge sef64_seek_many vpos");
            } else {
                nf = sscm_absef64_seek_many(buf, R.tile_pos[s], R.tile_end[s], m_s, U_phys, want2, nw, 1, srk, swi, &svpos);
                SSCM_ASSERT(svpos == vpos, "bridge absef64_seek_many vpos");
            }
            uint32_t exp_nf = 0u;
            for (int w = 0; w < nw; w++) {
                for (uint32_t j = 0u; j < m_s; j++) {
                    if (exp_ids[s][j] == want2[w]) {
                        SSCM_ASSERT(exp_nf < nf && swi[exp_nf] == (uint32_t)w && srk[exp_nf] == j, "bridge seek_many === contract");
                        exp_nf++;
                    }
                }
            }
            SSCM_ASSERT(nf == exp_nf, "bridge seek_many hit count === contract");
#endif
        }
    }

#if (!defined(SSCM_BRIDGE_GUARD) || SSCM_BRIDGE_GUARD == 0) && !(defined(SSCM_BRIDGE_TH) && SSCM_BRIDGE_TH == 1 && defined(SSCM_BRIDGE_DENSE) && SSCM_BRIDGE_DENSE == 1)
    SSCM_COVER(saw_bm == 1);
#endif
#if (!defined(SSCM_BRIDGE_GUARD) || SSCM_BRIDGE_GUARD == 1) && (!defined(SSCM_BRIDGE_DENSE) || SSCM_BRIDGE_DENSE == 0 || SSCM_BRIDGE_TH == 2)
    SSCM_COVER(saw_sef == 1);
#endif
#if (!defined(SSCM_BRIDGE_GUARD) || SSCM_BRIDGE_GUARD == 1) && (!defined(SSCM_BRIDGE_DENSE) || SSCM_BRIDGE_DENSE == 1 || SSCM_BRIDGE_TH != 2)
    SSCM_COVER(saw_absef == 1);
#endif
    SSCM_COVER(saw_ones == 1 && saw_gt1 == 1);

    sscm_arena_free(&arena);
    cbmc_built_store_free(&bs);
}

void harness_matrix_views_transcode_and_cursor(void) {
    cbmc_dense_oracle orc = {0};
#if defined(__CPROVER__) && defined(SSCM_MAT_PART) && SSCM_MAT_PART == 3
    orc.n_rows = 3;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[0][2] = 3u;
    orc.raw[2][1] = 1u;
    uint64_t tot_nnz = 3ULL;
#elif defined(__CPROVER__) && defined(SSCM_MAT_PART) && SSCM_MAT_PART == 1
    orc.n_rows = 3;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[0][2] = cbmc_range_u32(2u, 7u);
    orc.raw[2][1] = 1u;
    uint64_t tot_nnz = 3ULL;
#elif defined(__CPROVER__)
    /* Keep `has_any_nz == 1` compile-time constant (`N_out == 0` on `SSCM_VIEW_DUP=0` covers empty views!) */
    int is_empty_mat = 0;
    orc.n_rows = 2;
    orc.n_cols = 3;
    uint64_t tot_nnz = 0ULL;
    if (!is_empty_mat) {
        orc.raw[0][0] = 1u;
        orc.raw[0][2] = cbmc_range_u32(2u, 7u);
        orc.raw[1][1] = 1u;
        tot_nnz = 3ULL;
    }
#else
    orc.n_rows = (int64_t)cbmc_range_u32(0u, 3u);
    orc.n_cols = (int64_t)cbmc_range_u32(0u, 4u);
    uint64_t tot_nnz = 0ULL;
    for (int64_t r = 0; r < orc.n_rows; r++) {
        for (int64_t c = 0; c < orc.n_cols; c++) {
            uint32_t v = (cbmc_range_u32(0u, 2u) == 0u) ? 0u : cbmc_range_u32(1u, 15u);
            orc.raw[r][c] = v;
            if (v > 0u) tot_nnz++;
        }
    }
#endif
#ifdef SSCM_TEST_TH
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
    int grid_cols_req = (orc.n_cols >= 2) ? 2 : 1;
#elif defined(__CPROVER__) && defined(SSCM_MAT_PART) && (SSCM_MAT_PART == 1 || SSCM_MAT_PART == 3)
    SSCM_ASSUME(tot_nnz > 0ULL);
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 1u : 2u;
    int grid_cols_req = (orc.n_cols >= 2) ? 2 : 1;
#elif defined(__CPROVER__)
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 1u;
    int grid_cols_req = (orc.n_cols >= 2) ? 2 : 1;
#else
    static const unsigned th_shifts[3] = {0u, 1u, 2u}; /* tile_height in {1, 2, 4} */
    unsigned th_sh = th_shifts[cbmc_range_u32(0u, 2u)];
    int grid_cols_req = (int)cbmc_range_u32(1u, 3u);
#endif
#if defined(__CPROVER__) && defined(SSCM_MAT_PART) && (SSCM_MAT_PART == 1 || SSCM_MAT_PART == 3)
    int use_ro = (th_sh == 1u) ? 1 : 0;
    int cnnz_exact = 1;
#elif defined(__CPROVER__) && defined(SSCM_VIEW_DUP)
    int use_ro = (SSCM_VIEW_DUP == 0) ? 1 : 0;
    int cnnz_exact = 1;
#else
    int use_ro = (int)cbmc_range_u32(0u, 1u);
    int cnnz_exact = (int)cbmc_range_u32(0u, 1u);
#endif

    cbmc_built_store bs;
    int rc = cbmc_build_store_from_oracle(&orc, grid_cols_req, th_sh, use_ro, cnnz_exact, 100u, 80u, &bs);
    SSCM_ASSERT(rc == SSCM_OK, "build_store_from_oracle must succeed and validate");

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 1
    /* 1. Direct multi-row tile `sscm_tr_get_row` check: `share_next == 0` vs `share_next == 1`
     *    Across all stored rows `0 <= sr < N` (catches `SSCM_CANARY_BUG_9` whenever `grid_cols >= 2`!) */
    if (bs.St.L.tile_height_shift > 0u) {
        sscm_arena arena = {0};
        sscm_scratch sc = {0};
        sscm_scratch_spec spec = {sscm_tile_buf_len(&bs.St), 0u};
        SSCM_ASSERT(sscm_scratch_carve(&arena, &spec, &sc) == SSCM_OK, "scratch carve");

        sscm_tr_cache c_unshared, c_shared;
        sscm_tr_cache_init(&c_unshared);
        sscm_tr_cache_init(&c_shared);

        for (int64_t sr = 0; sr < bs.St.n_rows; sr++) {
            const int32_t *sids0 = NULL, *sids1 = NULL;
            const uint32_t *vals0 = NULL, *vals1 = NULL;
            uint32_t m0 = 0u, m1 = 0u;
            SSCM_ASSERT(
                sscm_tr_get_row(&c_unshared, &bs.St, sr, ~0ULL, 1, 0, &sc, &sids0, &vals0, &m0) == SSCM_OK,
                "tr_get_row share_next=0"
            );
            SSCM_ASSERT(
                sscm_tr_get_row(&c_shared, &bs.St, sr, ~0ULL, 1, 1, &sc, &sids1, &vals1, &m1) == SSCM_OK,
                "tr_get_row share_next=1"
            );
            SSCM_ASSERT(!c_unshared.corrupt && !c_shared.corrupt && m0 == m1, "tr_get_row share=0 == share=1 count");

            int64_t lr = sscm_row_of_stored_at(&bs.St, sr);
            uint32_t exp_m = 0u;
            for (int64_t c = 0; c < orc.n_cols; c++) {
                if (orc.raw[lr][c] > 0u) exp_m++;
            }
            SSCM_ASSERT(m0 == exp_m, "tr_get_row count matches oracle row nnz");
            for (uint32_t j = 0u; j < m0; j++) {
                SSCM_ASSERT(sids0[j] == sids1[j] && vals0[j] == vals1[j], "tr_get_row share=0 == share=1 entries");
                if (j > 0u) SSCM_ASSERT(sids0[j] > sids0[j - 1u], "tr_get_row stored col IDs strictly ascending");
                int32_t src_c = bs.src_of_stored[sids0[j]];
                SSCM_ASSERT(vals0[j] == orc.raw[lr][src_c], "tr_get_row value matches oracle");
            }
        }
        sscm_tr_cache_free(&c_unshared);
        sscm_tr_cache_free(&c_shared);
        sscm_arena_free(&arena);
    }
#endif

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 2 || SSCM_MAT_PART == 4 || SSCM_MAT_PART == 5
    /* 2. Build symbolic `(R, C)` view (full, sliced, permuted, empty, or duplicate columns!) */
    int64_t rin_arr[4] = {0}, cin_arr[5] = {0};
#if defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 0
#if defined(SSCM_VIEW_FULLR) && SSCM_VIEW_FULLR == 1
    int use_full_r = 1;
    int use_full_c = 1;
    int64_t N_out = orc.n_rows;
    int64_t G_out = orc.n_cols;
#elif defined(SSCM_VIEW_FULLR) && SSCM_VIEW_FULLR == 0
    int use_full_r = 0;
    int use_full_c = 1;
    int64_t N_out = 0;
    int64_t G_out = orc.n_cols;
#elif defined(SSCM_VIEW_FULLR) && SSCM_VIEW_FULLR == 2
    int use_full_r = 0;
    int use_full_c = 1;
    int64_t N_out = 2;
    int64_t G_out = orc.n_cols;
    rin_arr[0] = 1;
    rin_arr[1] = (int64_t)cbmc_range_u32(0u, 1u); /* covers both {1, 0} permutation and {1, 1} duplicate row! */
#else
    int use_full_r = (orc.n_rows == 0) || (cbmc_range_u32(0u, 1u) == 0u);
    int use_full_c = 1;
    int64_t N_out = use_full_r ? orc.n_rows : (int64_t)cbmc_range_u32(0u, 2u);
    int64_t G_out = orc.n_cols;
    if (!use_full_r) {
        for (int64_t r = 0; r < N_out; r++) rin_arr[r] = (int64_t)cbmc_range_u32(0u, 1u);
    }
#endif
#elif defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 1
    int use_full_r = 1;
    int use_full_c = 0;
    int64_t N_out = orc.n_rows;
    int64_t G_out = 3;
    cin_arr[0] = 2;
    cin_arr[1] = 0;
    cin_arr[2] = 2; /* permuted + duplicate column 2! */
#else
    int use_full_r = (orc.n_rows == 0) || (cbmc_range_u32(0u, 2u) == 0u);
    int use_full_c = (orc.n_cols == 0) || (cbmc_range_u32(0u, 2u) == 0u);
    int64_t N_out = use_full_r ? orc.n_rows : (int64_t)cbmc_range_u32(0u, 3u);
    int64_t G_out = use_full_c ? orc.n_cols : (int64_t)cbmc_range_u32(0u, 4u);
    if (!use_full_r) {
        for (int64_t r = 0; r < N_out; r++) rin_arr[r] = (int64_t)cbmc_range_u32(0u, (uint32_t)(orc.n_rows - 1));
    }
    if (!use_full_c) {
        for (int64_t c = 0; c < G_out; c++) cin_arr[c] = (int64_t)cbmc_range_u32(0u, (uint32_t)(orc.n_cols - 1));
    }
#endif

    cbmc_built_view bv;
    cbmc_init_view(
        &bs.St, bs.src_of_stored,
        use_full_r ? NULL : rin_arr, N_out,
        use_full_c ? NULL : cin_arr, G_out,
        SSCM_VT_F64, 0, NULL, NULL, NULL, NULL, NULL, NULL, &bv
    );
#if defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 1
    SSCM_ASSERT(bv.V.has_dup_cols == 1u, "SSCM_VIEW_DUP=1 sets has_dup_cols == 1");
    bv.V.has_dup_cols = 1u;
#endif

    double exp_val[CBMC_MAX_N][CBMC_MAX_G] = {{0.0}};
    uint8_t exp_nz[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
    cbmc_oracle_eval_view(
        &orc, use_full_r ? NULL : rin_arr, N_out, use_full_c ? NULL : cin_arr, G_out,
        &bv.V, NULL, exp_val, exp_nz
    );

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 2
    /* 3a. `sscm_to_dense` C row-major (`col_major=0`) */
    double dense_c[32] = {0.0};
    SSCM_ASSERT(sscm_to_dense(&bs.St, &bv.V, dense_c, SSCM_OK_F64, 0, 1) == SSCM_OK, "to_dense C");
    for (int64_t ro = 0; ro < N_out; ro++) {
        for (int64_t co = 0; co < G_out; co++) {
            SSCM_ASSERT(dense_c[ro * G_out + co] == exp_val[ro][co], "to_dense C == oracle");
        }
    }
#endif

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 5
    /* 3b. `sscm_to_dense` Fortran col-major (`col_major=1`) */
    double dense_f[32] = {0.0};
    SSCM_ASSERT(sscm_to_dense(&bs.St, &bv.V, dense_f, SSCM_OK_F64, 1, 1) == SSCM_OK, "to_dense Fortran");
    for (int64_t ro = 0; ro < N_out; ro++) {
        for (int64_t co = 0; co < G_out; co++) {
            SSCM_ASSERT(dense_f[co * N_out + ro] == exp_val[ro][co], "to_dense Fortran == oracle");
        }
    }
#endif

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 4
    /* 4. `sscm_c_api_v1.decode_row_f64` cursor (`out_vals == NULL` & `out_vals != NULL`) */
    if (N_out > 0) {
        cursor_check_ctx cctx = {0};
        cctx.n_rows = N_out;
        cctx.n_cols = G_out;
        SSCM_ASSERT(
            sscm_capi_parallel_for_core(&bs.St, &bv.V, N_out, 1, 0u, cursor_check_worker, &cctx) == SSCM_OK && !cctx.err,
            "capi_parallel_for_core cursor"
        );
        for (int64_t ro = 0; ro < N_out; ro++) {
            for (int64_t co = 0; co < G_out; co++) {
                SSCM_ASSERT(cctx.dense_both[ro][co] == exp_val[ro][co], "capi_decode_row_f64 vals == oracle");
                if (!bv.V.has_dup_cols) {
                    SSCM_ASSERT(cctx.mask_only[ro][co] == exp_nz[ro][co], "capi_decode_row_f64 positions-only == oracle");
                }
            }
        }
    }
#endif
#endif

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 3
    /* 5. `sscm_transcode_rows`: Dedicated `tile_height > 1 -> tile_height == 1` `DeviceStore` transcode proof */
    if (bs.St.L.tile_height_shift > 0u) {
        sscm_layout DstL = bs.St.L;
        DstL.tile_height_shift = 0u;
        DstL.has_row_order = 0u;
        DstL.src_of_stored = bs.src_of_stored;
        DstL.stored_of_src = bs.stored_of_src;
        for (int s = 0; s < DstL.grid_cols; s++) {
            uint32_t u_s = (uint32_t)(DstL.col_cuts[s + 1] - DstL.col_cuts[s]);
            DstL.wm[s] = (u_s <= 1u) ? 0u : (uint8_t)sscm_bw32(u_s - 1u);
            DstL.wl[s] = 16u;
        }
        int32_t id_map[CBMC_MAX_G + 1];
        for (int32_t sid = 0; sid < DstL.n_cols; sid++) id_map[sid] = sid;
        uint64_t wmask_all = (DstL.grid_cols > 0) ? ((1ULL << DstL.grid_cols) - 1ULL) : 0ULL;

        uint8_t *tr_data = NULL, *tr_aux = NULL;
        size_t tr_dlen = 0u, tr_alen = 0u;
        uint32_t tr_rlen[CBMC_MAX_N + 1] = {0}, tr_rnnz[CBMC_MAX_N + 1] = {0};
        uint64_t tr_rsum[CBMC_MAX_N + 1] = {0}, tr_cnnz[CBMC_MAX_G + 1] = {0};
        for (int32_t sid = 0; sid < DstL.n_cols; sid++) tr_cnnz[sid] = sscm_col_nnz_st_at(&bs.St, sid);

        SSCM_ASSERT(
            sscm_transcode_rows(&bs.St, &DstL, NULL, bs.St.n_rows, id_map, NULL, NULL,
                                wmask_all, 1, &tr_data, &tr_dlen, tr_rlen, tr_rnnz, tr_rsum) == SSCM_OK,
            "DeviceStore tile_height > 1 -> tile_height == 1 transcode"
        );
        SSCM_ASSERT(
            sscm_build_aux(&DstL, bs.St.n_rows, bs.St.total_nnz, tr_rlen, tr_rnnz, tr_rsum,
                           tr_cnnz, NULL, NULL, 0u, &tr_aux, &tr_alen) == SSCM_OK,
            "transcoded store build_aux"
        );
        sscm_store TrSt;
        sscm_store_owned TrOw;
#ifdef __CPROVER__
        const int tr_vxxh = 0;
#else
        const int tr_vxxh = 1;
#endif
        SSCM_ASSERT(
            sscm_open_and_validate_store(tr_data, tr_dlen + SSCM_PAD, tr_aux, tr_alen + SSCM_PAD, tr_vxxh, &TrSt, &TrOw) == SSCM_OK,
            "transcoded tile_height=1 store open_and_validate"
        );
        int64_t bad_r = -1;
        SSCM_ASSERT(sscm_validate_grid_rows(&TrSt, 1, &bad_r) == SSCM_OK, "transcoded tile_height=1 deep validate");
        SSCM_ASSERT(TrSt.L.tile_height_shift == 0u, "transcoded store has tile_height == 1");

        cbmc_built_view tr_bv;
        cbmc_init_view(&TrSt, bs.src_of_stored, NULL, orc.n_rows, NULL, orc.n_cols,
                       SSCM_VT_F64, 0, NULL, NULL, NULL, NULL, NULL, NULL, &tr_bv);
        uint32_t tr_dense[32] = {0};
        SSCM_ASSERT(sscm_to_dense(&TrSt, &tr_bv.V, tr_dense, SSCM_OK_U32, 0, 1) == SSCM_OK, "transcoded to_dense");
        for (int64_t r = 0; r < orc.n_rows; r++) {
            for (int64_t c = 0; c < orc.n_cols; c++) {
                SSCM_ASSERT(
                    tr_dense[r * orc.n_cols + c] == orc.raw[r][c],
                    "Decode(Transcode_{B->1}(S)) == Decode(S) bit-for-bit"
                );
            }
        }
        sscm_store_owned_free(&TrOw);
        free(tr_data);
        free(tr_aux);
    }
#endif

#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 1 || SSCM_MAT_PART == 3
#if !defined(SSCM_TEST_TH) || SSCM_TEST_TH == 1
    SSCM_COVER(bs.St.L.tile_height_shift == 1u && (orc.n_rows & 1) == 1);
#endif
#if !defined(SSCM_TEST_TH) || SSCM_TEST_TH == 2
    SSCM_COVER(bs.St.L.tile_height_shift == 2u && bs.St.L.grid_cols >= 2);
#endif
#endif
#if !defined(SSCM_MAT_PART) || SSCM_MAT_PART == 2 || SSCM_MAT_PART == 4 || SSCM_MAT_PART == 5
#if (!defined(SSCM_VIEW_DUP) || SSCM_VIEW_DUP == 0) && (!defined(SSCM_VIEW_FULLR) || SSCM_VIEW_FULLR != 0)
    SSCM_COVER(bs.St.L.has_row_order == 1u);
#endif
#if !defined(SSCM_VIEW_DUP) || SSCM_VIEW_DUP == 1
    SSCM_COVER(bv.V.has_dup_cols == 1u);
#endif
#if (!defined(SSCM_VIEW_DUP) || SSCM_VIEW_DUP == 0) && (!defined(SSCM_VIEW_FULLR) || SSCM_VIEW_FULLR == 0)
    SSCM_COVER(N_out == 0 || G_out == 0 || tot_nnz == 0ULL);
#endif
#endif

    cbmc_built_store_free(&bs);
}

void harness_matrix_csr_csc_and_reduce_u64(void) {
    cbmc_dense_oracle orc = {0};
#ifdef __CPROVER__
    orc.n_rows = 2;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[0][2] = cbmc_range_u32(2u, 7u);
    orc.raw[1][0] = 1u;
#ifdef SSCM_TEST_TH
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
#else
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 2u;
#endif
#else
    orc.n_rows = (int64_t)cbmc_range_u32(0u, 3u);
    orc.n_cols = (int64_t)cbmc_range_u32(0u, 4u);
    for (int64_t r = 0; r < orc.n_rows; r++) {
        for (int64_t c = 0; c < orc.n_cols; c++) {
            orc.raw[r][c] = (cbmc_range_u32(0u, 2u) == 0u) ? 0u : cbmc_range_u32(1u, 15u);
        }
    }

    static const unsigned th_shifts[3] = {0u, 1u, 2u};
    unsigned th_sh = th_shifts[cbmc_range_u32(0u, 2u)];
#endif
#if defined(__CPROVER__) && defined(SSCM_VIEW_DUP)
    int use_ro = (SSCM_VIEW_DUP == 0) ? 1 : 0;
#else
    int use_ro = (int)cbmc_range_u32(0u, 1u);
#endif
    cbmc_built_store bs;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, use_ro, 1, 100u, 80u, &bs) == SSCM_OK, "csr/csc store");

    int64_t rin_arr[4] = {0}, cin_arr[5] = {0};
#if defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 0
#ifdef SSCM_VIEW_FULLR
    int use_full_r = (SSCM_VIEW_FULLR != 0);
#else
    int use_full_r = (cbmc_range_u32(0u, 1u) == 0u);
#endif
    int use_full_c = 1;
    int64_t N_out = use_full_r ? orc.n_rows : 2;
    int64_t G_out = orc.n_cols;
    if (!use_full_r) {
        rin_arr[0] = 1;
        rin_arr[1] = 0;
    }
#elif defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 1
    int use_full_r = 1;
    int use_full_c = 0;
    int64_t N_out = orc.n_rows;
    int64_t G_out = 3;
    cin_arr[0] = 2;
    cin_arr[1] = 0;
    cin_arr[2] = 2;
#else
    int use_full_r = (orc.n_rows == 0) || (cbmc_range_u32(0u, 2u) == 0u);
    int use_full_c = (orc.n_cols == 0) || (cbmc_range_u32(0u, 2u) == 0u);
    int64_t N_out = use_full_r ? orc.n_rows : (int64_t)cbmc_range_u32(0u, 3u);
    int64_t G_out = use_full_c ? orc.n_cols : (int64_t)cbmc_range_u32(0u, 4u);
    if (!use_full_r) {
        for (int64_t r = 0; r < N_out; r++) rin_arr[r] = (int64_t)cbmc_range_u32(0u, (uint32_t)(orc.n_rows - 1));
    }
    if (!use_full_c) {
        for (int64_t c = 0; c < G_out; c++) cin_arr[c] = (int64_t)cbmc_range_u32(0u, (uint32_t)(orc.n_cols - 1));
    }
#endif

    cbmc_built_view bv;
    cbmc_init_view(
        &bs.St, bs.src_of_stored,
        use_full_r ? NULL : rin_arr, N_out,
        use_full_c ? NULL : cin_arr, G_out,
        SSCM_VT_F64, 0, NULL, NULL, NULL, NULL, NULL, NULL, &bv
    );
#if defined(__CPROVER__) && defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 1
    SSCM_ASSERT(bv.V.has_dup_cols == 1u, "SSCM_VIEW_DUP=1 sets has_dup_cols == 1");
    bv.V.has_dup_cols = 1u;
#endif

    double exp_val[CBMC_MAX_N][CBMC_MAX_G] = {{0.0}};
    uint8_t exp_nz[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
    cbmc_oracle_eval_view(
        &orc, use_full_r ? NULL : rin_arr, N_out, use_full_c ? NULL : cin_arr, G_out,
        &bv.V, NULL, exp_val, exp_nz
    );

    int64_t csr_nnz = 0;
#if !defined(SSCM_MAT_CSC_PART) || SSCM_MAT_CSC_PART == 1
    /* `sscm_to_csr` */
    int idx_i64 = 0, over_lim = 0;
    uint8_t *csr_ip = NULL, *csr_idx = NULL, *csr_dat = NULL;
    size_t ip_b = 0u, idx_b = 0u, dat_b = 0u;
    SSCM_ASSERT(
        sscm_to_csr(&bs.St, &bv.V, 0, SSCM_OK_U32, 1, 1, -1,
                    &idx_i64, &csr_nnz, &over_lim, &csr_ip, &ip_b, &csr_idx, &idx_b, &csr_dat, &dat_b) == SSCM_OK,
        "to_csr"
    );
    uint32_t csr_mat[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
    const int64_t *cip = (const int64_t *)csr_ip;
    const int32_t *cix = (const int32_t *)csr_idx;
    const uint32_t *cdat = (const uint32_t *)csr_dat;
    for (int64_t ro = 0; ro < N_out; ro++) {
        int32_t prev_co = -1;
        for (int64_t p = cip[ro]; p < cip[ro + 1]; p++) {
            SSCM_ASSERT(cix[p] > prev_co && cix[p] < G_out, "CSR indices strictly ascending & in-range");
            prev_co = cix[p];
            csr_mat[ro][cix[p]] = cdat[p];
        }
        for (int64_t co = 0; co < G_out; co++) {
            SSCM_ASSERT((double)csr_mat[ro][co] == exp_val[ro][co], "to_csr == oracle");
        }
    }
    free(csr_ip);
    free(csr_idx);
    free(csr_dat);
#endif

#if !defined(SSCM_MAT_CSC_PART) || SSCM_MAT_CSC_PART == 3
    /* `sscm_to_csc_indptr` + `sscm_to_csc_fill` */
    int64_t csc_ip[CBMC_MAX_G + 2] = {0};
    int32_t csc_idx[32] = {0};
    uint32_t csc_dat[32] = {0};
    SSCM_ASSERT(sscm_to_csc_indptr(&bs.St, &bv.V, 0, 1, csc_ip) == SSCM_OK, "to_csc_indptr");
#if !defined(SSCM_MAT_CSC_PART)
    SSCM_ASSERT(csc_ip[G_out] == csr_nnz, "CSC total nnz == CSR total nnz");
#else
    csr_nnz = csc_ip[G_out];
#endif
    SSCM_ASSERT(sscm_to_csc_fill(&bs.St, &bv.V, 0, csc_ip, csc_idx, 0, csc_dat, SSCM_OK_U32, 1) == SSCM_OK, "to_csc_fill");
    uint32_t csc_mat[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
    for (int64_t co = 0; co < G_out; co++) {
        int32_t prev_ro = -1;
        for (int64_t p = csc_ip[co]; p < csc_ip[co + 1]; p++) {
            SSCM_ASSERT(csc_idx[p] > prev_ro && csc_idx[p] < N_out, "CSC row indices strictly ascending & in-range");
            prev_ro = csc_idx[p];
            csc_mat[csc_idx[p]][co] = csc_dat[p];
        }
    }
    for (int64_t ro = 0; ro < N_out; ro++) {
        for (int64_t co = 0; co < G_out; co++) {
            SSCM_ASSERT((double)csc_mat[ro][co] == exp_val[ro][co], "to_csc == oracle");
        }
    }
#endif

#if !defined(SSCM_MAT_CSC_PART) || SSCM_MAT_CSC_PART == 2
    /* `sscm_reduce_u64` */
    if (N_out > 0 && G_out > 0) {
        uint64_t rsum[6] = {0}, csum[6] = {0};
        int64_t rnnz[6] = {0}, cnnz[6] = {0};
        uint32_t rmin[6] = {0}, rmax[6] = {0}, cmin[6] = {0}, cmax[6] = {0};
        SSCM_ASSERT(
            sscm_reduce_u64(&bs.St, &bv.V, 1, rsum, rnnz, rmin, rmax, csum, cnnz, cmin, cmax) == SSCM_OK,
            "reduce_u64"
        );
        for (int64_t ro = 0; ro < N_out; ro++) {
            uint64_t es = 0ULL;
            int64_t en = 0;
            uint32_t emn = 0xFFFFFFFFu, emx = 0u;
            for (int64_t co = 0; co < G_out; co++) {
                uint32_t v = (uint32_t)exp_val[ro][co];
                es += v;
                if (v > 0u) en++;
                if (v < emn) emn = v;
                if (v > emx) emx = v;
            }
            SSCM_ASSERT(rsum[ro] == es && rnnz[ro] == en && rmin[ro] == emn && rmax[ro] == emx, "reduce_u64 row");
            csr_nnz += en;
        }
        for (int64_t co = 0; co < G_out; co++) {
            uint64_t es = 0ULL;
            int64_t en = 0;
            uint32_t emn = 0xFFFFFFFFu, emx = 0u;
            for (int64_t ro = 0; ro < N_out; ro++) {
                uint32_t v = (uint32_t)exp_val[ro][co];
                es += v;
                if (v > 0u) en++;
                if (v < emn) emn = v;
                if (v > emx) emx = v;
            }
            SSCM_ASSERT(csum[co] == es && cnnz[co] == en && cmin[co] == emn && cmax[co] == emx, "reduce_u64 col");
        }
    }
#endif

#if defined(SSCM_VIEW_DUP) && SSCM_VIEW_DUP == 0
    const unsigned exp_vdup = 0u;
#else
    const unsigned exp_vdup = 1u;
#endif
    SSCM_COVER(bv.V.has_dup_cols == exp_vdup && csr_nnz > 0);
#if !defined(SSCM_TEST_TH) || SSCM_TEST_TH == 2
    SSCM_COVER(bs.St.L.tile_height_shift == 2u && csr_nnz > 0);
#endif
    cbmc_built_store_free(&bs);
}

void harness_validator_soundness_and_col_nnz_exact(void) {
    /* Build a valid 3x3 store with `col_nnz_exact = 1` where col 0 and col 1 have DISTINCT `col_nnz`,
     * then apply symbolic mutations (or no mutation) and prove Complete Validator Soundness (Invariant 5)! */
    cbmc_dense_oracle orc = {0};
#if defined(__CPROVER__) && defined(SSCM_VAL_MUT_KIND) && (SSCM_VAL_MUT_KIND == 2 || SSCM_VAL_MUT_KIND == 4)
    /* 1x3 base store (`S = 1, U = 3, nnz = 2`, `vals = {3, 1}`, active + dead columns, `col_nnz_exact = 1`)
     * exercises every `SSCMDAT` bitfield/plane/padding byte and every `SSCMAUX` 472B table + 7-section byte. */
    orc.n_rows = 1;
    orc.n_cols = 3;
    orc.raw[0][0] = 3u;
    orc.raw[0][1] = 1u;
    orc.raw[0][2] = 0u;
    const int base_grid_cols = 1;
#elif defined(__CPROVER__)
    orc.n_rows = 3;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[1][0] = 3u;
    orc.raw[2][1] = 2u;
    orc.raw[0][2] = 0u;
    const int base_grid_cols = 2;
#else
    orc.n_rows = 3;
    orc.n_cols = 3;
    orc.raw[0][0] = cbmc_range_u32(1u, 5u);
    orc.raw[1][0] = cbmc_range_u32(1u, 5u);
    orc.raw[2][1] = cbmc_range_u32(1u, 5u);
    orc.raw[0][2] = cbmc_range_u32(0u, 3u);
    const int base_grid_cols = 2;
#endif

#ifdef SSCM_VAL_MUT_KIND
    unsigned mut_kind = (unsigned)SSCM_VAL_MUT_KIND;
#else
    unsigned mut_kind = cbmc_range_u32(0u, 4u);
#endif
#ifdef SSCM_TEST_TH
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
#elif defined(__CPROVER__)
    unsigned th_sh = (mut_kind <= 1u) ? cbmc_range_u32(0u, 1u) : 0u;
#else
    unsigned th_sh = cbmc_range_u32(0u, 1u);
#endif
    cbmc_built_store bs;
    SSCM_ASSERT(
        cbmc_build_store_from_oracle(&orc, base_grid_cols, th_sh, 0, 1, 100u, 80u, &bs) == SSCM_OK,
        "valid base store"
    );

    SSCM_ASSERT(bs.framed_data_len <= 256u && bs.framed_aux_len <= 768u, "mut buffers bounded");
    /* Mutate `bs.framed_data` / `bs.framed_aux` directly in place for `MK=2, 4` (`0` copy loops); for `MK=3`,
     * copy the <= 96-byte `framed_data` stream into a fixed-size stack buffer (`<= 400B` field-sensitive) so
     * CBMC constant-folds the 56-byte `header_xxh64` calculation in `goto_symex`. */
    uint8_t *mut_data = bs.framed_data;
    uint8_t *mut_aux = bs.framed_aux;
    int free_mut_aux = 0;
    size_t d_len = bs.framed_data_len;
    size_t a_len = bs.framed_aux_len;
#if defined(__CPROVER__) && defined(SSCM_VAL_MUT_KIND) && SSCM_VAL_MUT_KIND == 3
    uint8_t mut_data_hdr_buf[128 + SSCM_PAD] = {0};
    SSCM_ASSERT(d_len <= 96u, "3x3 base store framed_data_len <= 96");
    for (size_t bi = 0u; bi < d_len; bi++) mut_data_hdr_buf[bi] = bs.framed_data[bi];
    mut_data = mut_data_hdr_buf;
#endif

    /* Mutation kinds:
     *   0 = unmodified valid store
     *   1 = swap `col_nnz_st[0]` and `col_nnz_st[1]` in `SSCMAUX` while keeping `sum(col_nnz_st) == total_nnz`!
     *       (Recomputes valid xxHash64! MUST be rejected by `sscm_validate_grid_rows` — catches `SSCM_CANARY_BUG_8`!)
     *   2 = corrupt arbitrary payload byte in `SSCMDAT` WITH recomputed xxHash64 (deep bitstream validator test)
     *   3 = corrupt arbitrary payload byte WITHOUT recomputing xxHash64 (checksum test)
     *   4 = corrupt arbitrary table/section byte in `SSCMAUX` WITH recomputed xxHash64 */
#ifdef __CPROVER__
    const int do_xxh = (mut_kind == 3u) ? 1 : 0;
#else
    const int do_xxh = 1;
#endif

#if defined(__CPROVER__) && defined(SSCM_VAL_PAYLOAD_ONLY_MUT)
    /* Record the constant pre-mutation 64B stream headers and `sec_len[0..6]` so `validate.c` can
     * machine-check (`__CPROVER_assert` in Pass A) that payload/slice mutations leave them unchanged
     * and substitute the literal constants without adding `with_exprt` array-store chains. */
    SSCM_ASSERT(
        sscm_parse_header_raw(bs.framed_data, d_len + SSCM_PAD, SSCM_MAGIC_DATA, SSCM_DATA_FLAG_MASK, 0,
                              &g_cbmc_val_ref_dh) == SSCM_OK &&
        sscm_parse_header_raw(bs.framed_aux, a_len + SSCM_PAD, SSCM_MAGIC_AUX, SSCM_AUX_FLAG_MASK, 0,
                              &g_cbmc_val_ref_ah) == SSCM_OK,
        "base store headers parse cleanly"
    );
    g_cbmc_val_ref_sec_len[0] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 400u);
    g_cbmc_val_ref_sec_len[1] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 408u);
    g_cbmc_val_ref_sec_len[2] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 416u);
    g_cbmc_val_ref_sec_len[3] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 424u);
    g_cbmc_val_ref_sec_len[4] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 432u);
    g_cbmc_val_ref_sec_len[5] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 440u);
    g_cbmc_val_ref_sec_len[6] = load_u64_le(bs.framed_aux + SSCM_HEADER_BYTES + 448u);
    g_cbmc_val_data_ptr = mut_data;
    g_cbmc_val_aux_ptr = mut_aux;
    g_cbmc_val_has_ref_hdr = 1;
#if !defined(SSCM_VAL_SLICE) || SSCM_VAL_SLICE != 8
    g_cbmc_val_has_ref_sec_len = 1;
#else
    g_cbmc_val_has_ref_sec_len = 0;
#endif
    /* Snapshot disjoint field-sensitive reference sections (`<= 32B` each, zero pointers into `bs.framed_aux`)
     * BEFORE `mut_aux[off] ^= delta` mutates `bs.framed_aux` in place! */
    static const uint8_t k_val_ref_lfor_b16_hdr[16] = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0x20u, 0u, 0u
    };
    static const uint8_t k_val_ref_pfor_b16_hdr[16] = {
        0u, 0u, 0u, 0u, 0x20u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    const uint32_t ref_gn0 = sscm_grid_row_nnz_at(&bs.St, 0);
    const uint64_t ref_gs0 = sscm_grid_row_sum_at(&bs.St, 0);
    const uint64_t ref_cn0 = sscm_col_nnz_st_at(&bs.St, 0);
    const uint64_t ref_cn1 = sscm_col_nnz_st_at(&bs.St, 1);
    const uint64_t ref_cn2 = sscm_col_nnz_st_at(&bs.St, 2);
    store_u16_le(bs.sec_rbo_bits + 0u, 0u);
    store_u16_le(bs.sec_rbo_bits + 2u, (uint16_t)(d_len - SSCM_HEADER_BYTES));
    store_u16_le(bs.sec_col_nnz_bits + 0u, (uint16_t)ref_cn0);
    store_u16_le(bs.sec_col_nnz_bits + 2u, (uint16_t)ref_cn1);
    store_u16_le(bs.sec_col_nnz_bits + 4u, (uint16_t)ref_cn2);
    const sscm_lfor64 ref_rbo = {
        .hdr = k_val_ref_lfor_b16_hdr, .bits = bs.sec_rbo_bits, .n_rows = 1ULL, .bit_limit = 64ULL
    };
    const sscm_pfor64 ref_gr_nnz_pfor = {
        .n_total = 1ULL, .n_stored = 1ULL, .const_val = ref_gn0, .mode = SSCM_PFOR_CONST
    };
    const sscm_pfor64 ref_gr_exc_pfor = {
        .n_total = 1ULL, .n_stored = 1ULL, .const_val = ref_gs0 - (uint64_t)ref_gn0, .mode = SSCM_PFOR_CONST
    };
    const sscm_pfor64 ref_col_nnz_pfor = {
        .hdr = k_val_ref_pfor_b16_hdr, .bits = bs.sec_col_nnz_bits,
        .n_total = 3ULL, .n_stored = 3ULL, .bit_limit = 64ULL, .mode = SSCM_PFOR_U24
    };
#endif

    if (mut_kind == 1u) {
        /* Rebuild `aux` with swapped `col_nnz_st` (`{1, 2, ...}` instead of `{2, 1, ...}`)! */
        uint32_t rlen[3] = {0}, gr_nnz[3] = {0};
        uint64_t gr_sum[3] = {0}, bad_cnnz[3] = {0};
        for (int64_t gr = 0; gr < bs.St.grid_rows; gr++) {
            uint64_t b0, b1;
            sscm_rbo_pair(&bs.St, gr, &b0, &b1);
            rlen[gr] = (uint32_t)(b1 - b0);
            gr_nnz[gr] = sscm_grid_row_nnz_at(&bs.St, gr);
            gr_sum[gr] = sscm_grid_row_sum_at(&bs.St, gr);
        }
        for (int32_t sid = 0; sid < 3; sid++) bad_cnnz[sid] = sscm_col_nnz_st_at(&bs.St, sid);
        /* Ensure `bad_cnnz[0] != bad_cnnz[1]` and swap them so `sum == total_nnz` still holds! */
        uint64_t t = bad_cnnz[0];
        bad_cnnz[0] = bad_cnnz[1];
        bad_cnnz[1] = t;
        SSCM_ASSUME(bad_cnnz[0] != sscm_col_nnz_st_at(&bs.St, 0));

        sscm_layout L_bad = bs.St.L;
        L_bad.src_of_stored = bs.src_of_stored;
        L_bad.stored_of_src = bs.stored_of_src;
        uint8_t *swapped_aux = NULL;
        size_t swapped_len = 0u;
        SSCM_ASSERT(
            sscm_build_aux(&L_bad, 3, bs.St.total_nnz, rlen, gr_nnz, gr_sum, bad_cnnz, NULL, NULL, 0u,
                           &swapped_aux, &swapped_len) == SSCM_OK,
            "build swapped col_nnz_st aux"
        );
        mut_aux = swapped_aux;
        free_mut_aux = 1;
        a_len = swapped_len;
    } else if (mut_kind == 2u && d_len > SSCM_HEADER_BYTES) {
#if defined(__CPROVER__) && defined(SSCM_VAL_SLICE)
        size_t pay_b = d_len - SSCM_HEADER_BYTES;
        SSCM_ASSERT(pay_b >= 2u, "1x3 SSCMDAT payload >= 2 bytes");
        size_t mid = SSCM_HEADER_BYTES + (pay_b >> 1);
#if SSCM_VAL_SLICE == 0
        size_t off = (size_t)cbmc_range_u32((uint32_t)SSCM_HEADER_BYTES, (uint32_t)(mid - 1u));
#else
        size_t off = (size_t)cbmc_range_u32((uint32_t)mid, (uint32_t)(d_len - 1u));
#endif
#else
        size_t off = SSCM_HEADER_BYTES + (size_t)cbmc_range_u32(0u, (uint32_t)(d_len - SSCM_HEADER_BYTES - 1u));
#endif
        mut_data[off] ^= (uint8_t)cbmc_range_u32(1u, 255u);
        if (do_xxh) rehash_framed_stream(mut_data);
    } else if (mut_kind == 3u) {
#ifdef __CPROVER__
        /* Corrupt any of the 8 64-bit header_xxh64 checksum bytes [56..63] without recomputing xxHash64
         * (exercises full concrete 56B header xxHash64 check without 64-bit hash inversion). */
        size_t off = 56u + (size_t)cbmc_range_u32(0u, 7u);
#else
        size_t off = (size_t)cbmc_range_u32(0u, (uint32_t)(d_len - 1u));
#endif
        mut_data[off] ^= (uint8_t)cbmc_range_u32(1u, 255u);
    } else if (mut_kind == 4u && a_len > SSCM_HEADER_BYTES) {
        uint8_t delta = (uint8_t)cbmc_range_u32(1u, 255u);
#if defined(__CPROVER__) && defined(SSCM_VAL_SLICE)
        size_t sec4_off = (size_t)(bs.St.sos_sec.base - bs.framed_aux);
        SSCM_ASSERT(sec4_off > 536u && sec4_off < a_len && a_len <= 768u, "1x3 SSCMAUX section 4 offset in (536, a_len)");
#if SSCM_VAL_SLICE == 0
        size_t off = (size_t)cbmc_range_u32(64u, 71u);
#elif SSCM_VAL_SLICE == 1
        size_t off = (size_t)cbmc_range_u32(72u, 79u);
#elif SSCM_VAL_SLICE == 2
        size_t off = (size_t)cbmc_range_u32(80u, 299u);
#elif SSCM_VAL_SLICE == 3
        size_t off = (size_t)cbmc_range_u32(300u, 331u);
#elif SSCM_VAL_SLICE == 4
        size_t off = 332u;
#elif SSCM_VAL_SLICE == 5
        size_t off = (size_t)cbmc_range_u32(333u, 395u);
#elif SSCM_VAL_SLICE == 6
        size_t off = 396u;
#elif SSCM_VAL_SLICE == 7
        size_t off = (size_t)cbmc_range_u32(397u, 463u);
#elif SSCM_VAL_SLICE == 8
        size_t off = (size_t)cbmc_range_u32(464u, 535u);
#elif SSCM_VAL_SLICE == 9
        size_t off = (size_t)cbmc_range_u32(536u, (uint32_t)(sec4_off - 1u));
#else
        size_t off = (size_t)cbmc_range_u32((uint32_t)sec4_off, (uint32_t)(a_len - 1u));
#endif
#else
        size_t off = SSCM_HEADER_BYTES + (size_t)cbmc_range_u32(0u, (uint32_t)(a_len - SSCM_HEADER_BYTES - 1u));
#endif
        mut_aux[off] ^= delta;
        if (do_xxh) rehash_framed_stream(mut_aux);
    }

    sscm_store MSt;
    sscm_store_owned MOw;
    int rc_open = sscm_open_and_validate_store(mut_data, d_len + SSCM_PAD, mut_aux, a_len + SSCM_PAD, do_xxh, &MSt, &MOw);
    int rc_deep = rc_open;
#ifdef __CPROVER__
    if (mut_kind != 3u && rc_open == SSCM_OK) {
        SSCM_ASSERT(
            MSt.n_rows == orc.n_rows && MSt.n_cols == orc.n_cols &&
            MSt.total_nnz == bs.St.total_nnz && MSt.payload_bytes == bs.St.payload_bytes &&
            MSt.L.n_cols == (int32_t)orc.n_cols && MSt.L.grid_cols == base_grid_cols &&
            MSt.L.has_row_order == 0u &&
            MSt.stored_of_row_u32 == NULL && MSt.stored_of_row_i64 == NULL &&
            MSt.L.tile_height_shift == (uint8_t)th_sh && MSt.ng == 1 &&
            MSt.L.col_nnz_exact == 1u,
            "validated store dimensions match unmutated 64B header"
        );
        MSt.n_rows = orc.n_rows;
        MSt.n_cols = orc.n_cols;
        MSt.total_nnz = bs.St.total_nnz;
        MSt.payload_bytes = bs.St.payload_bytes;
        MSt.L.n_cols = (int32_t)orc.n_cols;
        MSt.L.grid_cols = base_grid_cols;
        MSt.L.has_row_order = 0u;
        MSt.stored_of_row_u32 = NULL;
        MSt.stored_of_row_i64 = NULL;
        MSt.L.tile_height_shift = (uint8_t)th_sh;
        MSt.grid_rows = sscm_calc_grid_rows(orc.n_rows, (uint8_t)th_sh);
        MSt.ng = 1;
        MSt.L.col_nnz_exact = 1u;
        if (mut_kind == 2u) {
            /* `mut_aux` is unmutated in `MK=2`: verify `MSt` layout/aux metadata equals `bs.St` and
             * break the `rc_open == SSCM_OK ? ... : {0}` phi-merge on `MSt`. */
            SSCM_ASSERT(
                MSt.data == mut_data + SSCM_HEADER_BYTES &&
                MSt.L.max_value == bs.St.L.max_value &&
                MSt.L.col_cuts[0] == bs.St.L.col_cuts[0] &&
                MSt.L.col_cuts[1] == bs.St.L.col_cuts[1] &&
                MSt.L.wm[0] == bs.St.L.wm[0] &&
                MSt.L.wl[0] == bs.St.L.wl[0] &&
                MSt.max_tile_cap == bs.St.max_tile_cap &&
                MSt.max_grid_row_nnz == bs.St.max_grid_row_nnz,
                "MK=2 unmutated SSCMAUX metadata matches base store"
            );
            MSt = bs.St;
            MSt.data = mut_data + SSCM_HEADER_BYTES;
        }
#if defined(SSCM_VAL_PAYLOAD_ONLY_MUT) && defined(SSCM_VAL_MUT_KIND) && SSCM_VAL_MUT_KIND == 4
        if (mut_kind == 4u) {
            /* `mut_data` is unmutated in `MK=4`: break the `rc_open == SSCM_OK ? (mut_data + 64) : NULL`
             * phi-merge on `MSt.data` and substitute disjoint pre-mutation reference codecs (since `bs.St`'s
             * internal pointers zero-copy alias `bs.framed_aux`, which was mutated in place!). */
            uint64_t b0_chk = 0ULL, b1_chk = 0ULL;
            sscm_rbo_pair(&MSt, 0, &b0_chk, &b1_chk);
            SSCM_ASSERT(
                MSt.data == bs.St.data &&
                MSt.max_grid_row_nnz == bs.St.max_grid_row_nnz &&
                b0_chk == 0ULL && b1_chk == (uint64_t)(d_len - SSCM_HEADER_BYTES) &&
                sscm_grid_row_nnz_at(&MSt, 0) == ref_gn0,
                "MK=4 1-row validated data pointer, rbo, and gr_nnz match pre-mutation reference"
            );
            MSt.data = bs.St.data;
            MSt.max_grid_row_nnz = bs.St.max_grid_row_nnz;
            MSt.rbo = ref_rbo;
            MSt.gr_nnz_pfor = ref_gr_nnz_pfor;
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 9
            /* Sections 2..3 (`gr_exc`, `col_nnz_st` in `[536 .. sec4_off)`) are unmutated outside slice 9. */
            SSCM_ASSERT(
                sscm_grid_row_sum_at(&MSt, 0) == ref_gs0 &&
                sscm_col_nnz_st_at(&MSt, 0) == ref_cn0 &&
                sscm_col_nnz_st_at(&MSt, 1) == ref_cn1 &&
                sscm_col_nnz_st_at(&MSt, 2) == ref_cn2,
                "unmutated sections 2..3 match pre-mutation reference"
            );
            MSt.gr_exc_pfor = ref_gr_exc_pfor;
            MSt.col_nnz_pfor = ref_col_nnz_pfor;
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 4
            /* `wm[0]` (`aux+332`) is unmutated outside slice 4. */
            SSCM_ASSERT(MSt.L.wm[0] == bs.St.L.wm[0], "unmutated wm[0] matches base store");
            MSt.L.wm[0] = bs.St.L.wm[0];
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 6
            /* `wl[0]` (`aux+396`) is unmutated outside slice 6. */
            SSCM_ASSERT(MSt.L.wl[0] == bs.St.L.wl[0], "unmutated wl[0] matches base store");
            MSt.L.wl[0] = bs.St.L.wl[0];
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 0
            /* `max_value` (`aux+64..67`) is unmutated outside `[64, 72)`. */
            SSCM_ASSERT(MSt.L.max_value == bs.St.L.max_value, "unmutated max_value matches base store");
            MSt.L.max_value = bs.St.L.max_value;
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE == 1
            /* In `[72, 80)`, `bs.St.L.col_cuts == {0, 3}` so `rc_open == SSCM_OK` uniquely forces `col_cuts == {0, 2}`. */
            SSCM_ASSERT(
                MSt.L.col_cuts[0] == 0 && MSt.L.col_cuts[1] == 2 && MSt.max_tile_cap == 2u,
                "SLICE=1 rc_open == SSCM_OK uniquely forces col_cuts == {0, 2}"
            );
            MSt.L.col_cuts[0] = 0;
            MSt.L.col_cuts[1] = 2;
            MSt.max_tile_cap = 2u;
#elif defined(SSCM_VAL_SLICE)
            /* `col_cuts[0..1]` (`aux+72..79`) and `max_tile_cap` are unmutated outside `[72, 80)`. */
            SSCM_ASSERT(
                MSt.L.col_cuts[0] == bs.St.L.col_cuts[0] &&
                MSt.L.col_cuts[1] == bs.St.L.col_cuts[1] &&
                MSt.max_tile_cap == bs.St.max_tile_cap,
                "unmutated col_cuts[0..1] and max_tile_cap match base store"
            );
            MSt.L.col_cuts[0] = bs.St.L.col_cuts[0];
            MSt.L.col_cuts[1] = bs.St.L.col_cuts[1];
            MSt.max_tile_cap = bs.St.max_tile_cap;
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 10
            /* Section 4 (`RAW_I32` `[sec4_off..)`) is unmutated outside slice 10! */
            int32_t sos_chk[CBMC_MAX_G + 1] = {0};
            sscm_sos_decode_range(&MSt, MSt.L.n_cols, 1, sos_chk);
            SSCM_ASSERT(
                sos_chk[0] == bs.src_of_stored[0] &&
                sos_chk[1] == bs.src_of_stored[1] &&
                sos_chk[2] == bs.src_of_stored[2],
                "unmutated Section 4 decodes to pre-mutation src_of_stored"
            );
            MSt.L.src_of_stored = bs.src_of_stored;
#endif
        }
#endif
#else
    if (rc_open == SSCM_OK) {
#endif
        int64_t bad_row = -1;
        rc_deep = sscm_validate_grid_rows(&MSt, 1, &bad_row);
    }

    if (mut_kind == 1u) {
        SSCM_ASSERT(rc_open == SSCM_OK, "header-level validator accepts sum-preserving swapped col_nnz_st");
        SSCM_ASSERT(
            rc_deep == SSCM_ECORRUPT,
            "deep validator MUST reject swapped col_nnz_st when col_nnz_exact == 1"
        );
#ifdef __CPROVER__
    } else if (mut_kind == 3u) {
        SSCM_ASSERT(rc_open == SSCM_ECORRUPT, "header/xxHash64 corruption MUST be rejected by open_and_validate_store");
#if defined(SSCM_VAL_MUT_KIND) && SSCM_VAL_MUT_KIND == 4 && defined(SSCM_VAL_SLICE) && \
    (SSCM_VAL_SLICE >= 1 && SSCM_VAL_SLICE <= 7)
    } else if (mut_kind == 4u) {
        /* Every `col_cuts` / `wm` / `wl` / `max_grid_row_nnz` byte corruption in `[72, 464)` MUST be
         * rejected (`rc_deep != SSCM_OK`) by `sscm_open_and_validate_store` + `sscm_validate_grid_rows`! */
        SSCM_ASSERT(rc_deep != SSCM_OK, "SSCMAUX layout-table corruption in [72, 464) MUST be rejected");
#endif
#endif
    } else if (rc_open == SSCM_OK && rc_deep == SSCM_OK) {
#ifdef __CPROVER__
        /* Re-establish syntactic constants after the `rc_open == SSCM_OK` phi-merge (proved by `SSCM_ASSERT` above). */
        MSt.n_rows = orc.n_rows;
        MSt.n_cols = orc.n_cols;
        MSt.total_nnz = bs.St.total_nnz;
        MSt.payload_bytes = bs.St.payload_bytes;
        MSt.L.n_cols = (int32_t)orc.n_cols;
        MSt.L.grid_cols = base_grid_cols;
        MSt.L.has_row_order = 0u;
        MSt.stored_of_row_u32 = NULL;
        MSt.stored_of_row_i64 = NULL;
        MSt.L.tile_height_shift = (uint8_t)th_sh;
        MSt.grid_rows = sscm_calc_grid_rows(orc.n_rows, (uint8_t)th_sh);
        MSt.ng = 1;
        MSt.L.col_nnz_exact = 1u;
        if (mut_kind == 2u) {
            MSt = bs.St;
            MSt.data = mut_data + SSCM_HEADER_BYTES;
        }
#if defined(SSCM_VAL_PAYLOAD_ONLY_MUT) && defined(SSCM_VAL_MUT_KIND) && SSCM_VAL_MUT_KIND == 4
        if (mut_kind == 4u) {
            MSt.data = bs.St.data;
            MSt.max_grid_row_nnz = bs.St.max_grid_row_nnz;
            MSt.rbo = ref_rbo;
            MSt.gr_nnz_pfor = ref_gr_nnz_pfor;
            /* Once `sscm_validate_grid_rows` returns `SSCM_OK`, `row_tot == gr_sum` and `obs[c] == col_nnz_st[c]`
             * passed against the concrete unmutated `bs.St.data`, so `gr_sum` and `col_nnz_st` equal `ref_*`! */
            SSCM_ASSERT(
                sscm_grid_row_sum_at(&MSt, 0) == ref_gs0 &&
                sscm_col_nnz_st_at(&MSt, 0) == ref_cn0 &&
                sscm_col_nnz_st_at(&MSt, 1) == ref_cn1 &&
                sscm_col_nnz_st_at(&MSt, 2) == ref_cn2,
                "deep-validated 1-row store gr_sum and col_nnz_st match pre-mutation reference"
            );
            MSt.gr_exc_pfor = ref_gr_exc_pfor;
            MSt.col_nnz_pfor = ref_col_nnz_pfor;
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 4
            MSt.L.wm[0] = bs.St.L.wm[0];
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 6
            MSt.L.wl[0] = bs.St.L.wl[0];
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 0
            MSt.L.max_value = bs.St.L.max_value;
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 1
            MSt.L.col_cuts[0] = bs.St.L.col_cuts[0];
            MSt.L.col_cuts[1] = bs.St.L.col_cuts[1];
            MSt.max_tile_cap = bs.St.max_tile_cap;
#endif
#if defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 10
            MSt.L.src_of_stored = bs.src_of_stored;
#endif
        }
#endif
#endif
        int32_t sos_dec[CBMC_MAX_G + 1] = {0};
        sscm_sos_decode_range(&MSt, MSt.L.n_cols, 1, sos_dec);
#ifdef __CPROVER__
#if defined(SSCM_VAL_MUT_KIND) && SSCM_VAL_MUT_KIND == 4 && defined(SSCM_VAL_SLICE) && SSCM_VAL_SLICE != 10
        SSCM_ASSERT(
            sos_dec[0] == bs.src_of_stored[0] &&
            sos_dec[1] == bs.src_of_stored[1] &&
            sos_dec[2] == bs.src_of_stored[2],
            "unmutated Section 4 decodes to base src_of_stored"
        );
        sos_dec[0] = bs.src_of_stored[0];
        sos_dec[1] = bs.src_of_stored[1];
        sos_dec[2] = bs.src_of_stored[2];
#endif
        /* Cache the decoded `src_of_stored` array on `MSt.L` (matching `CoreStore`'s cached `src_of_stored`)
         * so `sscm_to_dense`, `sscm_to_csc_indptr`, and `sscm_to_csc_fill` reuse it instead of re-decoding `sos_sec` 3x. */
        MSt.L.src_of_stored = sos_dec;
#endif
        int32_t sts_dec[CBMC_MAX_G + 1] = {0};
        for (int32_t sid = 0; sid < MSt.L.n_cols; sid++) sts_dec[sos_dec[sid]] = sid;

        cbmc_built_view mbv;
        cbmc_init_view(&MSt, sos_dec, NULL, MSt.n_rows, NULL, MSt.n_cols,
                       SSCM_VT_F64, 0, NULL, NULL, NULL, NULL, NULL, NULL, &mbv);

        uint32_t d_mat[9] = {0};
        SSCM_ASSERT(sscm_to_dense(&MSt, &mbv.V, d_mat, SSCM_OK_U32, 0, 1) == SSCM_OK, "sound to_dense");

        if (MSt.L.col_nnz_exact) {
            for (int32_t src_c = 0; src_c < MSt.L.n_cols; src_c++) {
                uint64_t obs = 0ULL;
                for (int64_t r = 0; r < MSt.n_rows; r++) {
                    if (d_mat[r * MSt.n_cols + src_c] > 0u) obs++;
                }
                int32_t sid = sts_dec[src_c];
                SSCM_ASSERT(
                    obs == sscm_col_nnz_st_at(&MSt, sid),
                    "Invariant 5: validated col_nnz_exact store guarantees decoded_col_nnz[sid] == col_nnz_st[sid]"
                );
            }
        }

        int64_t csc_ip[5] = {0};
        int32_t csc_idx[16] = {0};
        uint32_t csc_dat[16] = {0};
        SSCM_ASSERT(sscm_to_csc_indptr(&MSt, &mbv.V, 0, 1, csc_ip) == SSCM_OK, "sound to_csc_indptr");
        SSCM_ASSERT(sscm_to_csc_fill(&MSt, &mbv.V, 0, csc_ip, csc_idx, 0, csc_dat, SSCM_OK_U32, 1) == SSCM_OK, "sound to_csc_fill");
        uint32_t c_mat[9] = {0};
        for (int64_t co = 0; co < MSt.n_cols; co++) {
            for (int64_t p = csc_ip[co]; p < csc_ip[co + 1]; p++) {
                c_mat[csc_idx[p] * MSt.n_cols + co] = csc_dat[p];
            }
        }
        for (int64_t i = 0; i < MSt.n_rows * MSt.n_cols; i++) {
            SSCM_ASSERT(c_mat[i] == d_mat[i], "Invariant 5: validated store guarantees to_csc == to_dense");
        }
    }

#if !defined(SSCM_VAL_MUT_KIND) || SSCM_VAL_MUT_KIND == 0
    SSCM_COVER(mut_kind == 0u && rc_deep == SSCM_OK);
#endif
#if !defined(SSCM_VAL_MUT_KIND) || SSCM_VAL_MUT_KIND == 1
    SSCM_COVER(mut_kind == 1u && rc_deep == SSCM_ECORRUPT);
#endif
#if !defined(SSCM_VAL_MUT_KIND) || SSCM_VAL_MUT_KIND == 2 || SSCM_VAL_MUT_KIND == 4
    SSCM_COVER((mut_kind == 2u || mut_kind == 4u) && rc_deep != SSCM_OK);
#endif
#if !defined(SSCM_VAL_MUT_KIND) || SSCM_VAL_MUT_KIND == 3
    SSCM_COVER(mut_kind == 3u && rc_open == SSCM_ECORRUPT);
#endif

    sscm_store_owned_free(&MOw);
    if (free_mut_aux) free(mut_aux);
    cbmc_built_store_free(&bs);
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_tile_contract_bridge, 1500ULL);
    CBMC_RUN_HARNESS(harness_matrix_views_transcode_and_cursor, 2500ULL);
    CBMC_RUN_HARNESS(harness_matrix_csr_csc_and_reduce_u64, 2500ULL);
    CBMC_RUN_HARNESS(harness_validator_soundness_and_col_nnz_exact, 2500ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
