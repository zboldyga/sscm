/* proof_aux_and_svec.c: Phase 3 Level 1c CBMC proofs (§5.1.5)
 *   1. `harness_lfor64`: single-block (`Np in 0..5`) + 2-block seam (`Np == 65`) with `b == 29`
 *      and `(pos & 7) == 7` (`7 + 2*29 = 65 > 64`, catching `SSCM_CANARY_BUG_5`!).
 *   2. `harness_pfor64`: `CONST`, `U24`, `U64`, implicit zero tail, and `has_exc == 1` patched outliers.
 *   3. `harness_sos_modes_and_invert`: `SSCMAUX` Sec 4 modes `0 (SEF64)`, `1 (SEF64_DEAD_PACKED)`,
 *      `2 (RAW_I32)` via `sscm_sos_encode_with_mode` and `narrow == wide` subset inversion via
 *      `sscm_sos_invert_subset_with_mode`.
 *   4. `harness_aux_framing_and_provenance`: `472 + sum(sec_len[0..6]) == aux.payload_bytes`,
 *      `reserved2 == {0,0}`, `sec_len[6]` alignment / max / canonical `0..7` trailing NULs,
 *      and `col_nnz_exact` `cn <= N` overflow-free sum.
 *   5. `harness_svec_modes_and_chunked`: `SSCMSV01` `CONST`, `FIXED`, `DAC2` crossing 4-word `rk0`
 *      superblocks (catching `SSCM_CANARY_BUG_6`!), `DAC3` (with `-0.0` vs `+0.0`),
 *      `sscm_encode_svec_f64_ex` single == chunked `add_lo` patching, and
 *      `sscm_svec_reencode_or_f64_from_codes_ex` hash == array equivalence.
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
#include "../../src/sscm/_core/svec.h"
#include "cbmc_common.h"

void harness_lfor64(void);
void harness_pfor64(void);
void harness_sos_modes_and_invert(void);
void harness_aux_framing_and_provenance(void);
void harness_svec_modes_and_canary6(void);
void harness_svec_chunked_and_reencode(void);

static void rehash_aux_stream(uint8_t *aux_buf) {
    uint64_t pay_bytes = load_u64_le(aux_buf + 40u);
    uint64_t p_xxh = sscm_xxh64(aux_buf + SSCM_HEADER_BYTES, (size_t)pay_bytes, 0ULL);
    store_u64_le(aux_buf + 48u, p_xxh);
    uint64_t h_xxh = sscm_xxh64(aux_buf, 56u, 0ULL);
    store_u64_le(aux_buf + 56u, h_xxh);
}

void harness_lfor64(void) {
#if !defined(SSCM_LFOR_PART) || SSCM_LFOR_PART == 1
    /* Part A: Symbolic single-block `Np in 0..5` */
    {
#ifdef SSCM_LFOR_NP
        int64_t Np = (int64_t)(SSCM_LFOR_NP);
#else
        int64_t Np = (int64_t)cbmc_range_u32(0u, 5u);
#endif
        uint32_t rlen[5] = {0};
        uint64_t exp_off[6] = {0};
        for (int64_t i = 0; i < Np; i++) {
#if defined(__CPROVER__) && defined(SSCM_LFOR_NP) && SSCM_LFOR_NP >= 5
            rlen[i] = cbmc_range_u32(0u, 31u);
#elif defined(__CPROVER__) && defined(SSCM_LFOR_NP) && SSCM_LFOR_NP >= 3
            rlen[i] = cbmc_range_u32(0u, 255u);
#else
            rlen[i] = cbmc_range_u32(0u, 1000000u);
#endif
            exp_off[i + 1] = exp_off[i] + (uint64_t)rlen[i];
        }
        uint8_t *sec_raw = NULL;
        size_t sec_len = 0u;
        int rc = sscm_lfor64_encode(rlen, Np, &sec_raw, &sec_len);
        SSCM_ASSERT(rc == SSCM_OK && (sec_len & 7u) == 0u && sec_len <= 128u, "lfor64 encode 8B-aligned");

        uint8_t sec[128 + SSCM_PAD] = {0};
        if (sec_len > 0u) memcpy(sec, sec_raw, sec_len);
        free(sec_raw);

        sscm_store St = {0};
        St.payload_bytes = exp_off[Np];
        rc = sscm_lfor64_init(&St.rbo, sec, sec_len, Np, exp_off[Np], 1);
        SSCM_ASSERT(rc == SSCM_OK, "lfor64 init full_check == SSCM_OK");

        uint64_t unp[6] = {0};
        sscm_rbo_unpack_all(&St, unp);
        SSCM_ASSERT(unp[0] == 0ULL, "rbo[0] == 0");
#ifdef __CPROVER__
        if (Np > 0) {
            int64_t r = cbmc_range_i64(0, Np - 1);
            uint64_t b0 = 0ULL, b1 = 0ULL;
            sscm_rbo_pair(&St, r, &b0, &b1);
            SSCM_ASSERT(b0 == exp_off[r] && b1 == exp_off[r + 1], "sscm_rbo_pair matches prefix sums");
            SSCM_ASSERT(unp[r + 1] == exp_off[r + 1], "sscm_rbo_unpack_all matches prefix sums");
        }
#else
        for (int64_t r = 0; r < Np; r++) {
            uint64_t b0 = 0ULL, b1 = 0ULL;
            sscm_rbo_pair(&St, r, &b0, &b1);
            SSCM_ASSERT(b0 == exp_off[r] && b1 == exp_off[r + 1], "sscm_rbo_pair matches prefix sums");
            SSCM_ASSERT(unp[r + 1] == exp_off[r + 1], "sscm_rbo_unpack_all matches prefix sums");
        }
#endif

#if !defined(SSCM_LFOR_NP) || SSCM_LFOR_NP == 0
        SSCM_COVER(Np == 0);
#endif
#if !defined(SSCM_LFOR_NP) || SSCM_LFOR_NP >= 1
        SSCM_COVER(Np >= 1 && exp_off[Np] > 0ULL);
#endif
    }
#endif

#if !defined(SSCM_LFOR_PART) || SSCM_LFOR_PART == 2
    /* Part B: 2-block seam (`Np == 65`) AND `b == 29` at `r == 3` (`(pos & 7) == 7`, `7 + 2*29 = 65 > 64`!),
     * which deterministically catches `SSCM_CANARY_BUG_5` (`b <= 29u` single-load fast path bug)! */
    {
        const int64_t Np = 65;
        uint32_t rlen[65] = {0};
        /* `rlen[3]` in `[300_000_000, 320_000_000]` guarantees `max_d = d_4 in [2^28, 2^29)` -> `b == 29`
         * and bit 28 of `d1` at `r == 3` (`pos = 3 * 29 = 87`, `pos & 7 == 7`) is strictly `1`! */
        rlen[3] = cbmc_range_u32(300000000u, 320000000u);
        rlen[63] = cbmc_range_u32(0u, 1024u);
        rlen[64] = cbmc_range_u32(1u, 4096u);

        uint64_t exp_off[66] = {0};
        for (int64_t r = 0; r < Np; r++) exp_off[r + 1] = exp_off[r] + (uint64_t)rlen[r];

        uint8_t *sec_raw = NULL;
        size_t sec_len = 0u;
        int rc = sscm_lfor64_encode(rlen, Np, &sec_raw, &sec_len);
        SSCM_ASSERT(rc == SSCM_OK && sec_len <= 320u, "lfor64 Np=65 encode");

        uint8_t sec[320 + SSCM_PAD] = {0};
        memcpy(sec, sec_raw, sec_len);
        free(sec_raw);

        sscm_store St = {0};
        St.payload_bytes = exp_off[Np];
        rc = sscm_lfor64_init(&St.rbo, sec, sec_len, Np, exp_off[Np], 1);
        SSCM_ASSERT(rc == SSCM_OK, "lfor64 Np=65 init");

        unsigned b_blk0 = (unsigned)((load_u64_le(St.rbo.hdr + 8u) >> 41) & 0x7Fu);
        SSCM_ASSERT(b_blk0 == 29u, "block 0 residual bit-width is exactly b == 29");

        uint64_t b0 = 0ULL, b1 = 0ULL;
        sscm_rbo_pair(&St, 3, &b0, &b1);
        SSCM_ASSERT(b0 == exp_off[3] && b1 == exp_off[4], "sscm_rbo_pair at b==29, (pos&7)==7 must not drop bit 28");

        /* Check 2-block seam across rows 63 and 64 */
        sscm_rbo_pair(&St, 63, &b0, &b1);
        SSCM_ASSERT(b0 == exp_off[63] && b1 == exp_off[64], "sscm_rbo_pair at block-0 end r=63");
        sscm_rbo_pair(&St, 64, &b0, &b1);
        SSCM_ASSERT(b0 == exp_off[64] && b1 == exp_off[65], "sscm_rbo_pair at block-1 seam r=64");

        SSCM_COVER(b_blk0 == 29u);
    }
#endif
}

void harness_pfor64(void) {
#if !defined(SSCM_PFOR_PART) || SSCM_PFOR_PART == 1
    /* Sub-case 1: Symbolic `n in 1..6` covering `CONST`, `U24`, `U64`, and implicit zero tail (`n_stored < n_total`) */
    {
        int64_t n = (int64_t)cbmc_range_u32(1u, 6u);
        uint64_t arr[6] = {0};
#ifdef SSCM_PFOR_MODE
        unsigned mode_target = (unsigned)SSCM_PFOR_MODE;
#else
        unsigned mode_target = cbmc_range_u32(0u, 2u);
#endif
        if (mode_target == 0u) {
            uint64_t cv = cbmc_range_u64(0ULL, (1ULL << 40));
            for (int64_t i = 0; i < 6; i++) arr[i] = cv;
        } else if (mode_target == 1u) {
            n = (int64_t)cbmc_range_u32(3u, 6u);
            arr[0] = (uint64_t)cbmc_range_u32(1u, 100u);
            arr[1] = arr[0] + (uint64_t)cbmc_range_u32(1u, 50u);
            /* Leave trailing `arr[2..n-1] == 0` so `n_stored < n_total`! */
        } else {
            n = (int64_t)cbmc_range_u32(2u, 6u);
            arr[0] = (1ULL << 34) + (uint64_t)cbmc_range_u32(0u, 1024u);
            for (int64_t i = 1; i < n; i++) arr[i] = arr[0] + (uint64_t)i * (1ULL << 33);
        }

        uint8_t *sec_raw = NULL;
        size_t sec_len = 0u;
        int rc = sscm_pfor64_encode_u64(arr, n, &sec_raw, &sec_len);
        SSCM_ASSERT(rc == SSCM_OK && (sec_len & 7u) == 0u && sec_len <= 160u, "pfor64 encode");

        uint8_t sec[160 + SSCM_PAD] = {0};
        if (sec_len > 0u) memcpy(sec, sec_raw, sec_len);
        free(sec_raw);

#ifdef __CPROVER__
        uint8_t exp_pf_mode = (mode_target == 0u) ? SSCM_PFOR_CONST : ((mode_target == 1u) ? SSCM_PFOR_U24 : SSCM_PFOR_U64);
        SSCM_ASSERT(sec[24] == exp_pf_mode, "pfor64 encoded mode byte matches target regime");
        sec[24] = exp_pf_mode;
#endif
        sscm_pfor64 pf;
        rc = sscm_pfor64_init(&pf, sec, sec_len, n, ~0ULL, 1);
        SSCM_ASSERT(rc == SSCM_OK, "pfor64 init full_check == SSCM_OK");
#ifdef __CPROVER__
        SSCM_ASSERT(pf.mode == exp_pf_mode, "pfor64 mode matches target regime");
        SSCM_ASSUME(pf.mode == exp_pf_mode);
#endif

        uint64_t unp[6] = {0};
        sscm_pfor64_unpack_u64(&pf, unp);
#ifdef __CPROVER__
        int64_t chk_i = cbmc_range_i64(0, n - 1);
        SSCM_ASSERT(sscm_pfor64_get(&pf, chk_i) == arr[chk_i], "sscm_pfor64_get == arr[i]");
        SSCM_ASSERT(unp[chk_i] == arr[chk_i], "sscm_pfor64_unpack_u64 == arr[i]");
#else
        for (int64_t i = 0; i < n; i++) {
            SSCM_ASSERT(sscm_pfor64_get(&pf, i) == arr[i], "sscm_pfor64_get == arr[i]");
            SSCM_ASSERT(unp[i] == arr[i], "sscm_pfor64_unpack_u64 == arr[i]");
        }
#endif
        SSCM_ASSERT(sscm_pfor64_get(&pf, n) == 0ULL, "out-of-range pfor64_get returns 0");
        uint8_t pf_mode = pf.mode;
        int64_t pf_nstored = pf.n_stored;
        int64_t pf_ntotal = pf.n_total;

#if !defined(SSCM_PFOR_MODE) || SSCM_PFOR_MODE == 0
        SSCM_COVER(pf_mode == SSCM_PFOR_CONST);
#endif
#if !defined(SSCM_PFOR_MODE) || SSCM_PFOR_MODE == 1
        SSCM_COVER(pf_mode == SSCM_PFOR_U24 && pf_nstored < pf_ntotal);
#endif
#if !defined(SSCM_PFOR_MODE) || SSCM_PFOR_MODE == 2
        SSCM_COVER(pf_mode == SSCM_PFOR_U64);
#endif
    }
#endif

#if !defined(SSCM_PFOR_PART) || SSCM_PFOR_PART == 2
    /* Sub-case 2: `has_exc == 1` patched exception block (`cnt = 16`, 15 small base entries + 1 huge outlier) */
    {
        const int64_t n = 16;
        uint64_t arr[16] = {0};
        uint64_t base_v = (uint64_t)cbmc_range_u32(10u, 100u);
        for (int64_t i = 0; i < n; i++) arr[i] = base_v + (uint64_t)(i & 1);
#ifdef __CPROVER__
        uint32_t exc_idx = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 15u;
        arr[exc_idx] = base_v + 128ULL + (uint64_t)cbmc_range_u32(1u, 127u); /* fb = 8: 15*8 = 120 >= 118 -> has_exc = 1 */
#else
        uint32_t exc_idx = cbmc_range_u32(0u, 15u);
        arr[exc_idx] = base_v + (1ULL << 20) + (uint64_t)cbmc_range_u32(1u, 1023u);
#endif

        uint8_t *sec_raw = NULL;
        size_t sec_len = 0u;
        int rc = sscm_pfor64_encode_u64(arr, n, &sec_raw, &sec_len);
        SSCM_ASSERT(rc == SSCM_OK && sec_len <= 64u, "pfor64 exc encode");

        uint8_t sec[64 + SSCM_PAD] = {0};
        memcpy(sec, sec_raw, sec_len);
        free(sec_raw);

#ifdef __CPROVER__
        SSCM_ASSERT(sec_len == 56u && sec[24] == SSCM_PFOR_U24, "pfor64 exc mode byte is U24 (56B)");
        sec_len = 56u;
        sec[24] = SSCM_PFOR_U24;
#endif
        sscm_pfor64 pf;
        rc = sscm_pfor64_init(&pf, sec, sec_len, n, ~0ULL, 1);
        SSCM_ASSERT(rc == SSCM_OK && pf.mode == SSCM_PFOR_U24 && pf.n_stored == 16ULL, "pfor64 exc init");
        unsigned has_exc = (unsigned)((load_u64_le(pf.hdr) >> 39) & 1ULL);
        SSCM_ASSERT(has_exc == 1u, "pfor64 block chose patched exception encoding");
#ifdef __CPROVER__
        uint64_t exp_hdr = ((uint64_t)base_v << 40) | (1ULL << 39) | (1ULL << 33);
        SSCM_ASSERT(load_u64_le(pf.hdr) == exp_hdr, "pfor64 exc U24 header b_base=1, has_exc=1, bit_off=0");
        store_u64_le(sec + 32u, exp_hdr);
        pf.hdr = sec + 32u;
        pf.bits = sec + 40u;
        pf.bit_limit = 128ULL;
        pf.mode = SSCM_PFOR_U24;
        pf.n_stored = 16ULL;
        pf.n_total = 16ULL;
#endif

        uint64_t unp[16] = {0};
        sscm_pfor64_unpack_u64(&pf, unp);
#ifdef __CPROVER__
        int64_t chk_i = (int64_t)cbmc_range_u32(0u, 15u);
        SSCM_ASSERT(sscm_pfor64_get(&pf, chk_i) == arr[chk_i], "pfor64 exc get");
        SSCM_ASSERT(unp[chk_i] == arr[chk_i], "pfor64 exc unpack");
#else
        for (int64_t i = 0; i < n; i++) {
            SSCM_ASSERT(sscm_pfor64_get(&pf, i) == arr[i], "pfor64 exc get");
            SSCM_ASSERT(unp[i] == arr[i], "pfor64 exc unpack");
        }
#endif
        SSCM_COVER(has_exc == 1u);
    }
#endif
}

void harness_sos_modes_and_invert(void) {
#ifdef __CPROVER__
    int32_t G = 4;
    int S = 2;
    int32_t gnz = 3;
#else
    int32_t G = (int32_t)cbmc_range_u32(3u, 6u);
    int S = (int)cbmc_range_u32(1u, 2u);
    int32_t gnz = (int32_t)cbmc_range_u32((uint32_t)S, (uint32_t)G);
#endif

    int32_t perm[6], inv_perm[6];
    cbmc_gen_perm_i32(G, perm, inv_perm);

    sscm_layout L = {0};
    L.n_cols = G;
    L.grid_cols = S;
    L.col_cuts[0] = 0;
    if (S == 1) {
        L.col_cuts[1] = gnz;
    } else {
        L.col_cuts[1] = gnz / 2;
        if (L.col_cuts[1] < 1) L.col_cuts[1] = 1;
        L.col_cuts[2] = gnz;
    }
#ifdef __CPROVER__
    for (int s = 0; s < S; s++) {
        for (int32_t g = L.col_cuts[s] + 1; g < L.col_cuts[s + 1]; g++) {
            SSCM_ASSUME(perm[g] > perm[g - 1]);
        }
    }
#else
    for (int s = 0; s < S; s++) {
        cbmc_sort_range_i32(perm, L.col_cuts[s], L.col_cuts[s + 1]);
    }
#endif
    int dead_sorted = 1;
    for (int32_t g = gnz + 1; g < G; g++) {
        if (perm[g] <= perm[g - 1]) dead_sorted = 0;
    }
    L.src_of_stored = perm;
    L.stored_of_src = inv_perm;

    /*Symbolic subset query `cin[0..G_out)` (including duplicates!) */
#ifdef __CPROVER__
    int64_t G_out = (int64_t)cbmc_range_u32(0u, 2u);
#else
    int64_t G_out = (int64_t)cbmc_range_u32(0u, 5u);
#endif
    int64_t cin[5] = {0};
    for (int64_t co = 0; co < G_out; co++) {
        cin[co] = (int64_t)cbmc_range_u32(0u, (uint32_t)(G - 1));
    }

#ifdef SSCM_SOS_MODE
    for (int mode_ov = SSCM_SOS_MODE; mode_ov <= SSCM_SOS_MODE; mode_ov++) {
        if (mode_ov == SSCM_SOS_SEF64) SSCM_ASSUME(dead_sorted);
        if (mode_ov == SSCM_SOS_SEF64_DEAD_PACKED) SSCM_ASSUME(G > gnz);
#else
    for (int mode_ov = 0; mode_ov <= 2; mode_ov++) {
        if (mode_ov == SSCM_SOS_SEF64 && !dead_sorted) continue;
        if (mode_ov == SSCM_SOS_SEF64_DEAD_PACKED && G <= gnz) continue;
#endif

        uint8_t *sec_raw = NULL;
        size_t sec_len = 0u;
        int rc = sscm_sos_encode_with_mode(&L, &sec_raw, &sec_len, mode_ov);
        SSCM_ASSERT(rc == SSCM_OK && (sec_len & 7u) == 0u && sec_len <= 96u, "sos encode_with_mode");

        uint8_t sec[96 + SSCM_PAD] = {0};
        if (sec_len > 0u) memcpy(sec, sec_raw, sec_len);
        free(sec_raw);

#ifdef __CPROVER__
        SSCM_ASSERT(sec[0] == (uint8_t)mode_ov, "sos encoded mode byte matches mode_ov");
        sec[0] = (uint8_t)mode_ov;
#endif
        sscm_store St = {0};
        St.L = L;
        St.L.src_of_stored = NULL;
        St.L.stored_of_src = NULL;
        rc = sscm_sos_init(&St.sos_sec, sec, sec_len, G, S, L.col_cuts, 1);
        SSCM_ASSERT(rc == SSCM_OK && St.sos_sec.mode == (uint8_t)mode_ov, "sos init mode check");
#ifdef __CPROVER__
        St.sos_sec.mode = (uint8_t)mode_ov;
        if (mode_ov == SSCM_SOS_SEF64) {
            SSCM_ASSERT(St.sos_sec.n_runs == 3u && St.sos_sec.sef_base == sec + 48u, "sos SEF64 runs & sef_base");
            St.sos_sec.n_runs = 3u;
            St.sos_sec.sef_base = sec + 48u;
        } else if (mode_ov == SSCM_SOS_SEF64_DEAD_PACKED) {
            SSCM_ASSERT(St.sos_sec.n_runs == 2u && St.sos_sec.dead_bw == 2u && St.sos_sec.sef_base == sec + 40u,
                        "sos DEAD_PACKED runs & sef_base");
            St.sos_sec.n_runs = 2u;
            St.sos_sec.dead_bw = 2u;
            St.sos_sec.sef_base = sec + 40u;
        }
#endif

#if !defined(SSCM_SOS_SUB) || SSCM_SOS_SUB == 1
        /* Verify `sscm_sos_decode_range` recovers `perm[0..G)` identically */
        int32_t dec_range[6] = {0};
        sscm_sos_decode_range(&St, G, 1, dec_range);
        for (int32_t g = 0; g < G; g++) {
            SSCM_ASSERT(dec_range[g] == perm[g], "sos decode_range == perm");
        }
#endif

#if !defined(SSCM_SOS_SUB) || SSCM_SOS_SUB == 3
        /* Verify `sscm_sos_iter_next` recovers `perm[0..G)` identically */
        int32_t dec_iter[6] = {0};
        sscm_sos_iter it;
        sscm_sos_iter_init(&it, &St, G);
        const int32_t *chunk = NULL;
        int32_t sid0 = 0, cnt = 0, seen_tot = 0;
#ifdef __CPROVER__
        for (int step = 0; step < 3 && sscm_sos_iter_next(&it, &chunk, &sid0, &cnt); step++) {
            for (int32_t i = 0; i < cnt; i++) dec_iter[sid0 + i] = chunk[i];
            seen_tot += cnt;
        }
        SSCM_ASSERT(!sscm_sos_iter_next(&it, &chunk, &sid0, &cnt), "sos_iter exhausted in <= 3 chunks on G=4 S=2");
#else
        while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
            for (int32_t i = 0; i < cnt; i++) dec_iter[sid0 + i] = chunk[i];
            seen_tot += cnt;
        }
#endif
        sscm_sos_iter_free(&it);
        SSCM_ASSERT(seen_tot == G, "sos_iter total count");
        for (int32_t g = 0; g < G; g++) {
            SSCM_ASSERT(dec_iter[g] == perm[g], "sos iter == perm");
        }
#endif

#if !defined(SSCM_SOS_SUB) || SSCM_SOS_SUB == 2
        /* Compare `narrow` (`mode_override=0`) vs `wide` (`mode_override=1`) subset inversion */
        int32_t cos_w[6], cos_n[6];
        int dup_w = 0, dup_n = 0;
        int64_t *dptr_w = NULL, *dptr_n = NULL;
        int32_t *dout_w = NULL, *dout_n = NULL;

        SSCM_ASSERT(
            sscm_sos_invert_subset_with_mode(&St, cin, G_out, cos_w, &dup_w, &dptr_w, &dout_w, 1) == SSCM_OK,
            "sos invert wide"
        );
        if (mode_ov != SSCM_SOS_SEF64_DEAD_PACKED) {
            SSCM_ASSERT(
                sscm_sos_invert_subset_with_mode(&St, cin, G_out, cos_n, &dup_n, &dptr_n, &dout_n, 0) == SSCM_OK,
                "sos invert narrow"
            );
            SSCM_ASSERT(dup_n == dup_w, "sos invert narrow == wide has_dup");
            for (int32_t sid = 0; sid < G; sid++) {
                SSCM_ASSERT(cos_n[sid] == cos_w[sid], "sos invert narrow == wide col_of_stored");
            }
            if (dup_w) {
                for (int32_t sid = 0; sid <= G; sid++) {
                    SSCM_ASSERT(dptr_n[sid] == dptr_w[sid], "sos invert narrow == wide dup_ptr");
                }
                for (int64_t k = 0; k < G_out; k++) {
                    SSCM_ASSERT(dout_n[k] == dout_w[k], "sos invert narrow == wide dup_out");
                }
            }
        }

        free(dptr_w);
        free(dout_w);
        free(dptr_n);
        free(dout_n);
#endif

#if !defined(SSCM_SOS_MODE) || SSCM_SOS_MODE == 0
        SSCM_COVER(mode_ov == SSCM_SOS_SEF64);
#endif
#if !defined(SSCM_SOS_MODE) || SSCM_SOS_MODE == 1
        SSCM_COVER(mode_ov == SSCM_SOS_SEF64_DEAD_PACKED);
#endif
#if !defined(SSCM_SOS_MODE) || SSCM_SOS_MODE == 2
#if !defined(SSCM_SOS_SUB) || SSCM_SOS_SUB == 2
        const int need_g2_cov = 1;
#else
        const int need_g2_cov = 0;
#endif
        SSCM_COVER(mode_ov == SSCM_SOS_RAW_I32 && (!need_g2_cov || G_out >= 2));
#endif
    }
}

void harness_aux_framing_and_provenance(void) {
    const int64_t N = 3;
    const int32_t G = 4;
    int32_t id_perm[4] = {0, 1, 2, 3};

    sscm_layout L = {0};
    L.n_cols = G;
    L.grid_cols = 1;
    L.max_value = 5u;
    L.col_nnz_exact = 1u;
    L.col_cuts[0] = 0;
    L.col_cuts[1] = 3; /* stored col 3 is dead! */
    L.wm[0] = 2u;
    L.wl[0] = 10u;
    L.src_of_stored = id_perm;
    L.stored_of_src = id_perm;

    uint32_t rlen[3] = {8u, 0u, 8u};
    uint32_t gr_nnz[3] = {2u, 0u, 1u};
    uint64_t gr_sum[3] = {6ULL, 0ULL, 3ULL};
    uint64_t cnnz_st[4] = {2ULL, 1ULL, 0ULL, 0ULL};

#if defined(__CPROVER__) && defined(SSCM_AUX_MUT) && (SSCM_AUX_MUT == 0 || SSCM_AUX_MUT == 3 || SSCM_AUX_MUT == 4)
    size_t prov_len = 0u;
#elif defined(__CPROVER__) && defined(SSCM_AUX_MUT) && (SSCM_AUX_MUT == 1 || SSCM_AUX_MUT == 2)
    size_t prov_len = 5u;
#else
    size_t prov_len = (size_t)cbmc_range_u32(0u, 17u);
#endif
    uint8_t prov[17] = {0};
#ifdef __CPROVER__
    if (prov_len == 5u) {
        /* Build `aux` with concrete UTF-8 bytes so `memcpy(aux + cur_off, ...)` never taints `aux[0..751]`
         * with symbolic-offset array writes, then inject arbitrary symbolic non-NUL `prov_ch in 1..255` at line 590! */
        prov[0] = (uint8_t)'!';
        prov[1] = (uint8_t)'s';
        prov[2] = (uint8_t)'s';
        prov[3] = (uint8_t)'c';
        prov[4] = (uint8_t)'m';
    }
#else
    for (size_t i = 0u; i < prov_len; i++) {
        prov[i] = (uint8_t)cbmc_range_u32(32u, 126u); /* non-NUL printable UTF-8 */
    }
#endif

    uint8_t *aux = NULL;
    size_t aux_len = 0u;
    int rc = sscm_build_aux(
        &L, N, 3ULL, rlen, gr_nnz, gr_sum, cnnz_st, NULL,
        prov_len > 0u ? prov : NULL, prov_len, &aux, &aux_len
    );
    SSCM_ASSERT(rc == SSCM_OK, "sscm_build_aux valid");
    cbmc_assert_zero_pad(aux, aux_len);

    /* Verify 472-byte table invariant: `472 + sum(sec_len[0..6]) == aux.payload_bytes` and `reserved2 == {0,0}` */
    uint64_t pay_bytes = load_u64_le(aux + 40u);
    const uint8_t *atab = aux + SSCM_HEADER_BYTES;
    uint64_t sum_sec = SSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 7; i++) {
        uint64_t sl = load_u64_le(atab + 400u + (size_t)i * 8u);
        SSCM_ASSERT((sl & 7ULL) == 0ULL, "every section length 8B-aligned");
        sum_sec += sl;
    }
    SSCM_ASSERT(sum_sec == pay_bytes, "472 + sum(sec_len[0..6]) == aux.payload_bytes");
    SSCM_ASSERT(load_u64_le(atab + 456u) == 0ULL && load_u64_le(atab + 464u) == 0ULL, "reserved2 == {0,0}");
    uint64_t exp_sec6 = (prov_len > 0u) ? (((uint64_t)prov_len + 7ULL) & ~7ULL) : 0ULL;
    SSCM_ASSERT(load_u64_le(atab + 448u) == exp_sec6, "canonical Section 6 padded byte length");

    sscm_parsed_hdr ah;
    sscm_store St;
    sscm_store_owned ow = {0};
#if !defined(__CPROVER__) || !defined(SSCM_AUX_MUT) || SSCM_AUX_MUT == 0
#ifdef __CPROVER__
    const int init_vxxh = 0;
#else
    const int init_vxxh = 1;
#endif
    rc = sscm_init_aux_store(aux, aux_len + SSCM_PAD, init_vxxh, 16ULL, 1, &ah, &St, &ow);
    SSCM_ASSERT(rc == SSCM_OK, "sscm_init_aux_store accepts valid stream");
    sscm_store_owned_free(&ow);
#endif

    /* Test structural corruption rejections (with recomputed valid xxHash64 checksums concretely, or `verify_xxh=0` structurally under CBMC!) */
#ifdef SSCM_AUX_MUT
    unsigned mut = (unsigned)SSCM_AUX_MUT;
#else
    unsigned mut = cbmc_range_u32(0u, 3u);
#endif
#ifdef __CPROVER__
    const int mut_vxxh = 0;
#else
    const int mut_vxxh = 1;
#endif
    if (mut == 0u) {
#if !defined(__CPROVER__) || !defined(SSCM_AUX_MUT)
        /* Non-zero `reserved2` in 472B layout table */
        store_u64_le(aux + SSCM_HEADER_BYTES + 456u, 1ULL);
        if (mut_vxxh) rehash_aux_stream(aux);
        SSCM_ASSERT(
            sscm_init_aux_store(aux, aux_len + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
            "non-zero reserved2 must return SSCM_ECORRUPT"
        );
#endif
    } else if (mut == 4u) {
        /* Dedicated CBMC partition for non-zero `reserved2` in 472B layout table */
        store_u64_le(aux + SSCM_HEADER_BYTES + 456u, 1ULL);
        SSCM_ASSERT(
            sscm_init_aux_store(aux, aux_len + SSCM_PAD, 0, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
            "non-zero reserved2 must return SSCM_ECORRUPT"
        );
    } else if (mut == 1u) {
        /* Over-padded Section 6 provenance (8 trailing NUL bytes!) */
        if (prov_len > 0u) {
#ifdef __CPROVER__
            SSCM_ASSERT(aux_len == 760u && pay_bytes == 696ULL && exp_sec6 == 8ULL, "cbmc exact aux_len=760");
            /* Mutate `aux` in place (`+ SSCM_PAD + 8u` zero-initialized trailing bytes under `__CPROVER__`)
             * and inject universal symbolic non-NUL byte `1..255` in Section 6 `[752..759)`! */
            aux[753u] = (uint8_t)cbmc_range_u32(1u, 255u);
            store_u64_le(aux + 40u, 696ULL + 8ULL);
            store_u64_le(aux + SSCM_HEADER_BYTES + 448u, 8ULL + 8ULL);
            SSCM_ASSERT(
                sscm_init_aux_store(aux, 768u + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
                ">= 8 trailing NULs in Section 6 provenance must return SSCM_ECORRUPT"
            );
#else
            size_t bad_len = aux_len + 8u;
            SSCM_ASSERT(bad_len <= 896u, "bad_aux len bounded");
            uint8_t bad_aux[896 + SSCM_PAD] = {0};
            memcpy(bad_aux, aux, aux_len);
            store_u64_le(bad_aux + 40u, pay_bytes + 8ULL);
            store_u64_le(bad_aux + SSCM_HEADER_BYTES + 448u, exp_sec6 + 8ULL);
            if (mut_vxxh) rehash_aux_stream(bad_aux);
            SSCM_ASSERT(
                sscm_init_aux_store(bad_aux, bad_len + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
                ">= 8 trailing NULs in Section 6 provenance must return SSCM_ECORRUPT"
            );
#endif
        }
    } else if (mut == 2u) {
        /* Leading NUL in non-empty Section 6 provenance */
        if (prov_len > 0u) {
#ifdef __CPROVER__
            SSCM_ASSERT(aux_len == 760u && pay_bytes == 696ULL && exp_sec6 == 8ULL, "cbmc exact aux_len=760");
            aux[752u] = 0u;
            aux[753u] = (uint8_t)cbmc_range_u32(1u, 255u);
            SSCM_ASSERT(
                sscm_init_aux_store(aux, 760u + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
                "leading NUL in Section 6 must return SSCM_ECORRUPT"
            );
#else
            aux[aux_len - (size_t)exp_sec6] = 0u;
            if (mut_vxxh) rehash_aux_stream(aux);
            SSCM_ASSERT(
                sscm_init_aux_store(aux, aux_len + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
                "leading NUL in Section 6 must return SSCM_ECORRUPT"
            );
#endif
        }
    } else {
        /* `col_nnz_exact` violation (`cn > N`: col 0 has nnz = 4 > N = 3, or non-zero dead col 3) */
        free(aux);
        aux = NULL;
        uint64_t bad_cnnz[4] = {4ULL, 0ULL, 0ULL, 0ULL};
        SSCM_ASSERT(
            sscm_build_aux(&L, N, 3ULL, rlen, gr_nnz, gr_sum, bad_cnnz, NULL, NULL, 0u, &aux, &aux_len) == SSCM_OK,
            "build raw aux with cn > N"
        );
        SSCM_ASSERT(
            sscm_init_aux_store(aux, aux_len + SSCM_PAD, mut_vxxh, 16ULL, 1, &ah, &St, &ow) == SSCM_ECORRUPT,
            "col_nnz_st[g] > N under col_nnz_exact must return SSCM_ECORRUPT"
        );
    }
    sscm_store_owned_free(&ow);
    free(aux);

#if !defined(SSCM_AUX_MUT) || SSCM_AUX_MUT == 0 || SSCM_AUX_MUT == 4
    SSCM_COVER(prov_len == 0u);
#endif
#if !defined(SSCM_AUX_MUT) || SSCM_AUX_MUT == 2
    SSCM_COVER(prov_len > 0u && (prov_len & 7u) != 0u);
#endif
#if !defined(SSCM_AUX_MUT) || SSCM_AUX_MUT == 1
    SSCM_COVER(mut == 1u && prov_len > 0u);
#endif
#if !defined(SSCM_AUX_MUT) || SSCM_AUX_MUT == 3
    SSCM_COVER(mut == 3u);
#endif
}

void harness_svec_modes_and_canary6(void) {
    /* Explicit `SSCMSV01` mode verification (`CONST`, `FIXED`, `DAC2` crossing 4-word superblock
     * catching `SSCM_CANARY_BUG_6`!, and `DAC3` with `-0.0` vs `+0.0` IEEE-754 bit preservation). */
#ifdef SSCM_SVEC_MODE
    unsigned mode = (unsigned)SSCM_SVEC_MODE;
#else
    unsigned mode = cbmc_range_u32(0u, 3u);
#endif
    uint64_t dict_bits[10] = {0};
    /* Include both `-0.0` and `+0.0` as distinct 64-bit IEEE-754 dictionary patterns! */
    dict_bits[0] = 0x0000000000000000ULL; /* +0.0 */
    dict_bits[1] = 0x8000000000000000ULL; /* -0.0 */
    for (uint32_t u = 2u; u < 10u; u++) {
        double dv = (double)u * 0.5;
        memcpy(&dict_bits[u], &dv, 8u);
    }

    uint64_t n_rows = 40ULL;
    uint32_t U = 1u;
    uint16_t codes[40] = {0};
    sscm_svec_plan P = {0};

    if (mode == SSCM_SVEC_CONST) {
        U = 1u;
        P.mode = SSCM_SVEC_CONST;
        SSCM_ASSERT(
            sscm_svec_compute_layout(n_rows, 1u, SSCM_SVEC_CONST, 0u, 0u, 0u, 0ULL, 0ULL, &P.lay) == SSCM_OK,
            "CONST layout"
        );
    } else if (mode == SSCM_SVEC_FIXED) {
        U = 4u;
        for (uint64_t r = 0ULL; r < n_rows; r++) codes[r] = (uint16_t)(r & 3ULL);
        codes[0] = (uint16_t)cbmc_range_u32(0u, 3u);
        P.mode = SSCM_SVEC_FIXED;
        P.b0 = 2u;
        SSCM_ASSERT(
            sscm_svec_compute_layout(n_rows, U, SSCM_SVEC_FIXED, 2u, 0u, 0u, 0ULL, 0ULL, &P.lay) == SSCM_OK,
            "FIXED layout"
        );
    } else if (mode == SSCM_SVEC_DAC2) {
        U = 8u;
    }

    if (mode == SSCM_SVEC_DAC2 || mode == SSCM_SVEC_DAC3) {
        uint64_t dict18[18];
        dict18[0] = 0x0000000000000000ULL;
        dict18[1] = 0x8000000000000000ULL;
        for (uint32_t u = 2u; u < 18u; u++) {
            double dv = (double)u * 0.25;
            memcpy(&dict18[u], &dv, 8u);
        }
        uint16_t codes80[80];
        for (uint64_t r = 0ULL; r < 80ULL; r++) codes80[r] = (uint16_t)(r & 1ULL);
        if (mode == SSCM_SVEC_DAC2) {
            /* b0 = 4 (16 lanes/word, esc0 = 15), 5 words (80 rows), escapes in words 0, 1, 2, 4 */
#ifdef __CPROVER__
            uint32_t e_choose = cbmc_range_u32(0u, 1u);
            codes80[0] = 15u;
            codes80[16] = e_choose ? 17u : 0u; /* word 1 (`wi0 = 1`, `(wi0 & 3) == 1`): catches SSCM_CANARY_BUG_6! */
            codes80[31] = e_choose ? 1u : 17u; /* word 1 last lane (`wi0 = 1`), constant-indexed to avoid array taint */
#else
            uint32_t e_pos1 = cbmc_range_u32(16u, 31u);
            codes80[0] = 15u;
            codes80[e_pos1] = 17u; /* word 1 (`wi0 = 1`, `(wi0 & 3) == 1`): catches SSCM_CANARY_BUG_6! */
#endif
            codes80[33] = 16u;     /* word 2 (`wi0 = 2`) */
            codes80[65] = 17u;     /* word 4 (`wi0 = 4`, superblock 1!) */
            P.mode = SSCM_SVEC_DAC2;
            P.b0 = 4u;
            P.b1 = 2u;
            P.n1 = 4ULL;
            SSCM_ASSERT(
                sscm_svec_compute_layout(80ULL, 18u, SSCM_SVEC_DAC2, 4u, 2u, 0u, 4ULL, 0ULL, &P.lay) == SSCM_OK,
                "DAC2 layout"
            );
        } else {
            /* DAC3: b0 = 1 (esc0 = 1), b1 = 1 (esc1 = 1), b2 = 4 -> esc0 + esc1 = 2, U = 10 */
            codes80[0] = 1u;  /* L1 non-escaped (`c - esc0 = 0 < 1`) */
            codes80[2] = 5u;  /* L2 escaped (`c >= 2`) */
            codes80[65] = 9u; /* word 1 (`wi0 = 1` for b0=1, 64 lanes/word), L2 escaped */
            P.mode = SSCM_SVEC_DAC3;
            P.b0 = 1u;
            P.b1 = 1u;
            P.b2 = 4u;
            P.n1 = 3ULL;
            P.n2 = 2ULL;
            for (uint64_t r = 0ULL; r < 80ULL; r++) {
                if (r != 0ULL && r != 2ULL && r != 65ULL) codes80[r] = 0u;
            }
            SSCM_ASSERT(
                sscm_svec_compute_layout(80ULL, 10u, SSCM_SVEC_DAC3, 1u, 1u, 4u, 3ULL, 2ULL, &P.lay) == SSCM_OK,
                "DAC3 layout"
            );
        }
        uint32_t u_cur = (mode == SSCM_SVEC_DAC2) ? 18u : 10u;
        uint8_t *blob = NULL;
        size_t blob_len = 0u;
        SSCM_ASSERT(
            sscm_svec_pack_from_u16_codes(dict18, u_cur, codes80, 80ULL, &P, &blob, &blob_len) == SSCM_OK,
            "svec pack DAC2/DAC3"
        );
#ifdef __CPROVER__
        SSCM_ASSERT(blob[20u] == mode && blob[21u] == P.b0 && blob[22u] == P.b1 && blob[23u] == P.b2, "svec DAC raw hdr");
        blob[20u] = (uint8_t)mode;
        blob[21u] = P.b0;
        blob[22u] = P.b1;
        blob[23u] = P.b2;
#endif
        sscm_svec sv;
        SSCM_ASSERT(sscm_svec_init(&sv, blob, blob_len, 1) == SSCM_OK, "svec init full_check DAC2/DAC3");
        SSCM_ASSERT(sv.mode == mode && sv.b0 == P.b0 && sv.b1 == P.b1 && sv.b2 == P.b2, "svec DAC header fields");
#ifdef __CPROVER__
        SSCM_ASSUME(sv.mode == mode && sv.b0 == P.b0 && sv.b1 == P.b1 && sv.b2 == P.b2 && sv.n_rows == 80ULL);
#endif
#ifdef __CPROVER__
        int64_t r_chk = (int64_t)cbmc_range_u32(0u, 79u);
        uint32_t got_c = sscm_svec_get_raw(&sv, r_chk);
        SSCM_ASSERT(got_c == codes80[r_chk], "sscm_svec_get_raw exact code lookup across superblocks");

        uint16_t blk_c[64];
        sscm_svec_get_block64(&sv, 0, 64, blk_c);
        int i_chk0 = (int)cbmc_range_u32(0u, 63u);
        SSCM_ASSERT(blk_c[i_chk0] == codes80[i_chk0], "svec_get_block64 [0..64)");
        sscm_svec_get_block64(&sv, 64, 16, blk_c);
        int i_chk1 = (int)cbmc_range_u32(0u, 15u);
        SSCM_ASSERT(blk_c[i_chk1] == codes80[64 + i_chk1], "svec_get_block64 [64..80)");

        double mat[80];
        SSCM_ASSERT(sscm_svec_to_f64(&sv, 1, mat) == SSCM_OK, "svec_to_f64");
        SSCM_ASSERT(cbmc_f64_bits(mat[r_chk]) == dict18[codes80[r_chk]], "svec preserves exact IEEE-754 bits (-0.0 vs +0.0)");
#else
        for (int64_t r = 0; r < 80; r++) {
            uint32_t got_c = sscm_svec_get_raw(&sv, r);
            SSCM_ASSERT(got_c == codes80[r], "sscm_svec_get_raw exact code lookup across superblocks");
        }
        uint16_t blk_c[64];
        sscm_svec_get_block64(&sv, 0, 64, blk_c);
        for (int i = 0; i < 64; i++) SSCM_ASSERT(blk_c[i] == codes80[i], "svec_get_block64 [0..64)");
        sscm_svec_get_block64(&sv, 64, 16, blk_c);
        for (int i = 0; i < 16; i++) SSCM_ASSERT(blk_c[i] == codes80[64 + i], "svec_get_block64 [64..80)");

        double mat[80];
        SSCM_ASSERT(sscm_svec_to_f64(&sv, 1, mat) == SSCM_OK, "svec_to_f64");
        for (int i = 0; i < 80; i++) {
            SSCM_ASSERT(cbmc_f64_bits(mat[i]) == dict18[codes80[i]], "svec preserves exact IEEE-754 bits (-0.0 vs +0.0)");
        }
#endif
        free(blob);
    } else {
        uint8_t *blob = NULL;
        size_t blob_len = 0u;
        SSCM_ASSERT(
            sscm_svec_pack_from_u16_codes(dict_bits, U, codes, n_rows, &P, &blob, &blob_len) == SSCM_OK,
            "svec pack CONST/FIXED"
        );
#ifdef __CPROVER__
        SSCM_ASSERT(blob[20u] == mode && blob[21u] == P.b0, "svec CONST/FIXED raw hdr");
        blob[20u] = (uint8_t)mode;
        blob[21u] = P.b0;
#endif
        sscm_svec sv;
        SSCM_ASSERT(sscm_svec_init(&sv, blob, blob_len, 1) == SSCM_OK, "svec init CONST/FIXED");
        SSCM_ASSERT(sv.mode == mode && sv.b0 == P.b0, "svec CONST/FIXED header fields");
#ifdef __CPROVER__
        SSCM_ASSUME(sv.mode == mode && sv.b0 == P.b0 && sv.n_rows == n_rows);
#endif
#ifdef __CPROVER__
        int64_t r_chk = (int64_t)cbmc_range_u32(0u, (uint32_t)(n_rows - 1ULL));
        SSCM_ASSERT(sscm_svec_get_raw(&sv, r_chk) == codes[r_chk], "svec_get_raw CONST/FIXED");
#else
        for (int64_t r = 0; r < (int64_t)n_rows; r++) {
            SSCM_ASSERT(sscm_svec_get_raw(&sv, r) == codes[r], "svec_get_raw CONST/FIXED");
        }
#endif
        free(blob);
    }

#if !defined(SSCM_SVEC_MODE) || SSCM_SVEC_MODE == 0
    SSCM_COVER(mode == SSCM_SVEC_CONST);
#endif
#if !defined(SSCM_SVEC_MODE) || SSCM_SVEC_MODE == 1
    SSCM_COVER(mode == SSCM_SVEC_FIXED);
#endif
#if !defined(SSCM_SVEC_MODE) || SSCM_SVEC_MODE == 2
    SSCM_COVER(mode == SSCM_SVEC_DAC2);
#endif
#if !defined(SSCM_SVEC_MODE) || SSCM_SVEC_MODE == 3
    SSCM_COVER(mode == SSCM_SVEC_DAC3);
#endif
}

void harness_svec_chunked_and_reencode(void) {
    /* `sscm_encode_svec_f64_ex` single-pass == multi-chunk `add_lo` patching (`svec.h:1297`),
     * plus `sscm_svec_reencode_or_f64_from_codes_ex` hash (`mode_override=0`) == array (`mode_override=1`)!
     * With `N = 256` and `U = 6` (`252` rows in `{0,1,2}` + `4` rare outliers in `{3,4,5}` across both
     * 128-row `b0=2` superblocks), `DAC2` (`64 + 16 + 8 = 88B`) strictly beats `FIXED` `k=3` (`96B`),
     * genuinely exercising multi-chunk `cum1 > 0` `add_lo` superblock rank patching! */
    double pal[6] = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    uint32_t rare_off = 0u;
#if !defined(SSCM_SVEC_CHUNK_PART) || SSCM_SVEC_CHUNK_PART == 1
    uint64_t pal_bits[6];
    for (int u = 0; u < 6; u++) {
        pal_bits[u] = 0ULL;
        memcpy(&pal_bits[u], &pal[u], 8u);
    }
    /* Store as `uint8_t[256 * 8]` via `store_u64_le` so `load_u64_le` reads `uint8_t` elements directly
     * without `double -> uint8_t` `byte_extract_little_endian` type-punning under CBMC symex! */
    uint8_t in_bytes[256 * 8];
    for (int i = 0; i < 256; i++) store_u64_le(in_bytes + (size_t)i * 8u, pal_bits[i % 3]);
#ifdef __CPROVER__
#if defined(SSCM_SVEC_CHOOSE) && SSCM_SVEC_CHOOSE == 1
    /* Asymmetric cross-worker outlier partition B: `cum1 = 2` (`add_lo = 2`) + two escapes in superblock 1 (`hi_b[2] > 0`)! */
    store_u64_le(in_bytes + 3u * 8u, pal_bits[3]);
    store_u64_le(in_bytes + 125u * 8u, pal_bits[4]);
    store_u64_le(in_bytes + 132u * 8u, pal_bits[5]);
    store_u64_le(in_bytes + 198u * 8u, pal_bits[3]);
    rare_off = 125u;
#else
    /* Asymmetric cross-worker outlier partition A: `ht_grow` `8 -> 32` at `r = 4` + `cum1 = 3` (`add_lo = 3`)! */
    store_u64_le(in_bytes + 3u * 8u, pal_bits[3]);
    store_u64_le(in_bytes + 4u * 8u, pal_bits[4]);
    store_u64_le(in_bytes + 122u * 8u, pal_bits[3]);
    store_u64_le(in_bytes + 132u * 8u, pal_bits[5]);
    rare_off = 122u;
#endif
#else
    rare_off = cbmc_range_u32(0u, 7u);
    store_u64_le(in_bytes + (size_t)rare_off * 8u, pal_bits[3]);
    store_u64_le(in_bytes + (size_t)(64u + rare_off) * 8u, pal_bits[4]);
    store_u64_le(in_bytes + (size_t)(128u + rare_off) * 8u, pal_bits[5]);
    store_u64_le(in_bytes + (size_t)(192u + rare_off) * 8u, pal_bits[3]);
#endif

    uint8_t *blob_1t = NULL, *blob_mt = NULL;
    size_t len_1t = 0u, len_mt = 0u;
    SSCM_ASSERT(
        sscm_encode_svec_f64_ex(in_bytes, 256, 1, 0, 8, 1, &blob_1t, &len_1t) == SSCM_OK,
        "svec encode single-pass"
    );
    SSCM_ASSERT(
        sscm_encode_svec_f64_ex(in_bytes, 256, 2, 64, 8, 1, &blob_mt, &len_mt) == SSCM_OK,
        "svec encode multi-chunk add_lo"
    );
    SSCM_ASSERT(blob_1t != NULL && blob_mt != NULL && len_1t == len_mt, "single == chunked blob length");
    SSCM_ASSERT(memcmp(blob_1t, blob_mt, len_1t) == 0, "single == chunked SSCMSV01 byte-for-byte identity");

#ifdef __CPROVER__
    SSCM_ASSERT(blob_mt[20u] == SSCM_SVEC_DAC2 && blob_mt[21u] == 2u && blob_mt[22u] == 2u, "chunked DAC2 raw hdr");
    blob_mt[20u] = SSCM_SVEC_DAC2;
    blob_mt[21u] = 2u;
    blob_mt[22u] = 2u;
#endif
    sscm_svec sv;
    SSCM_ASSERT(sscm_svec_init(&sv, blob_mt, len_mt, 1) == SSCM_OK, "chunked svec validates");
    SSCM_ASSERT(sv.mode == SSCM_SVEC_DAC2, "N=256 U=6 must choose DAC2 (88B < FIXED 96B) and exercise add_lo");
#ifdef __CPROVER__
    SSCM_ASSERT(sv.b0 == 2u && sv.b1 == 2u && sv.n_rows == 256ULL, "N=256 U=6 DAC2 parameters");
    SSCM_ASSUME(sv.mode == SSCM_SVEC_DAC2 && sv.b0 == 2u && sv.b1 == 2u && sv.n_rows == 256ULL);
#endif
    double out_f64[256];
    SSCM_ASSERT(sscm_svec_to_f64(&sv, 1, out_f64) == SSCM_OK, "chunked svec_to_f64");
#ifdef __CPROVER__
    int chk_i = (int)cbmc_range_u32(0u, 255u);
    SSCM_ASSERT(cbmc_f64_bits(out_f64[chk_i]) == load_u64_le(in_bytes + (size_t)chk_i * 8u), "chunked svec exact round-trip");
#else
    for (int i = 0; i < 256; i++) {
        SSCM_ASSERT(cbmc_f64_bits(out_f64[i]) == load_u64_le(in_bytes + (size_t)i * 8u), "chunked svec exact round-trip");
    }
#endif
    SSCM_COVER((rare_off == 6u || rare_off == 122u || rare_off == 125u) && blob_mt[20u] == SSCM_SVEC_DAC2);
#ifndef SSCM_SVEC_CHUNK_PART
    /* Re-encode subset of 16 codes via hash (`mode_override=0`) vs array (`mode_override=1`) */
    uint16_t sub_c0[16], sub_c1[16];
    for (int i = 0; i < 16; i++) {
        uint16_t c = (uint16_t)sscm_svec_get_raw(&sv, (int64_t)(i * 16));
        sub_c0[i] = c;
        sub_c1[i] = c;
    }
    int is_sv0 = 0, is_sv1 = 0;
    uint8_t *rb0 = NULL, *rb1 = NULL;
    size_t rl0 = 0u, rl1 = 0u;
    SSCM_ASSERT(
        sscm_svec_reencode_or_f64_from_codes_ex(sv.dict_bytes, sv.n_dict, sub_c0, 16, &is_sv0, &rb0, &rl0, 0) == SSCM_OK,
        "svec reencode hash"
    );
    SSCM_ASSERT(
        sscm_svec_reencode_or_f64_from_codes_ex(sv.dict_bytes, sv.n_dict, sub_c1, 16, &is_sv1, &rb1, &rl1, 1) == SSCM_OK,
        "svec reencode array"
    );
    SSCM_ASSERT(is_sv0 == 1 && is_sv1 == 1 && rl0 == rl1, "reencode hash == array length");
    SSCM_ASSERT(memcmp(rb0, rb1, rl0) == 0, "reencode hash == array byte-for-byte identity");
    free(rb0);
    free(rb1);
#endif
    free(blob_1t);
    free(blob_mt);
#endif

#if defined(SSCM_SVEC_CHUNK_PART) && SSCM_SVEC_CHUNK_PART == 2
    /* Universal symbolic code re-encoder equivalence: `hash (mode_override=0) === array (mode_override=1)`
     * across arbitrary symbolic code selections in `0..6` (including unused palette codes, tie-breaking, & out-of-range fallback)! */
    uint8_t dict_bytes[48];
    for (int u = 0; u < 6; u++) {
        uint64_t bits = 0ULL;
        memcpy(&bits, &pal[u], 8u);
        store_u64_le(dict_bytes + (size_t)u * 8u, bits);
    }
#ifdef __CPROVER__
    const int64_t m_re = 4;
#else
    const int64_t m_re = 16;
#endif
    uint16_t sub_c0[16], sub_c1[16];
    for (int64_t i = 0; i < m_re; i++) {
        uint16_t c = (uint16_t)cbmc_range_u32(0u, 6u); /* 6u tests `c >= U` fallback to 0! */
        sub_c0[i] = c;
        sub_c1[i] = c;
    }
    int is_sv0 = 0, is_sv1 = 0;
    uint8_t *rb0 = NULL, *rb1 = NULL;
    size_t rl0 = 0u, rl1 = 0u;
    SSCM_ASSERT(
        sscm_svec_reencode_or_f64_from_codes_ex(dict_bytes, 6u, sub_c0, m_re, &is_sv0, &rb0, &rl0, 0) == SSCM_OK,
        "svec reencode hash"
    );
    SSCM_ASSERT(
        sscm_svec_reencode_or_f64_from_codes_ex(dict_bytes, 6u, sub_c1, m_re, &is_sv1, &rb1, &rl1, 1) == SSCM_OK,
        "svec reencode array"
    );
    SSCM_ASSERT(is_sv0 == 1 && is_sv1 == 1 && rl0 == rl1, "reencode hash == array length");
    SSCM_ASSERT(memcmp(rb0, rb1, rl0) == 0, "reencode hash == array byte-for-byte identity");
    rare_off = sub_c0[0];
    free(rb0);
    free(rb1);
#endif
#if !defined(SSCM_SVEC_CHUNK_PART) || SSCM_SVEC_CHUNK_PART == 2
    SSCM_COVER(rare_off == 0u);
#endif
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_lfor64, 2000ULL);
    CBMC_RUN_HARNESS(harness_pfor64, 2000ULL);
    CBMC_RUN_HARNESS(harness_sos_modes_and_invert, 2000ULL);
    CBMC_RUN_HARNESS(harness_aux_framing_and_provenance, 2000ULL);
    CBMC_RUN_HARNESS(harness_svec_modes_and_canary6, 2000ULL);
    CBMC_RUN_HARNESS(harness_svec_chunked_and_reencode, 1000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
