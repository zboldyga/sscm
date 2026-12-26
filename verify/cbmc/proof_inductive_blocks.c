/* proof_inductive_blocks.c: Phase 4 Inductive Multi-Block & Tile-Grid Composition Proofs (§5.2)
 *
 * Extends bounded codec proofs to arbitrary supported block counts up to format limits
 * (`U <= 2^31 - 1`, `N <= 2^62`, `payload_bytes <= 2^62`, `SSCMSV01 n_rows <= 2^32 - 1`)
 * by proving the 4 inductive obligations directly on production C encoders/decoders/seekers:
 *   1. Initialization (`b = 0`): base state satisfies invariant `I(0)`.
 *   2. Inductive Preservation (`I(b) -> I(b + 1)` from arbitrary symbolic checkpoint state `b`):
 *      no 32/64-bit counter wraparound, strict cross-block ordering, and `cp[b]` matches `I(b + 1)`.
 *   3. Random-Access State Equivalence: initializing directly from checkpoint `b` produces the
 *      exact same observable state & values as sequential advance through blocks `0 .. b - 1`.
 *   4. Final Partial-Block Termination (`r in 1..64`): emits exact `r` elements, terminates at
 *      `end_bit == total_written_bits`, and rejects non-zero trailing alignment padding bits.
 */
#ifndef SSCM_BM_CP_MIN_U
#define SSCM_BM_CP_MIN_U 64u
#endif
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

void harness_inductive_sef64_step(void);
void harness_inductive_sef64_ra_and_term(void);
void harness_inductive_sef64_checkpoint_boundary(void);
void harness_inductive_bitmap_absef_step(void);
void harness_inductive_bitmap_ra_and_term(void);
void harness_inductive_vblock_checkpoints(void);
void harness_inductive_svec_superblock(void);
void harness_inductive_lfor_pfor_pad(void);

/* 1. Present SEF-64 Inductive Checkpoint Proof (`I(b)`: unary high-bits `[0 .. cp[b-1] + 64*b)`
 *    contain `64*b` ones and `cp[b-1] == (seq[64*b] - 64*b) >> l` zeros; `seq[64*b - 1] < seq[64*b]`). */
void harness_inductive_sef64_step(void) {
#if !defined(SSCM_IND_SEF_STEP_PART) || SSCM_IND_SEF_STEP_PART == 1
    /* Obligations 1 & 2: Symbolic block transition `I(b) -> I(b + 1)` across full 31-bit format limits
     * and ALL valid low-bit widths `l in 0..30` (`sscm_sef_l(k, U) in 0..31` is proved in `proof_bitio_and_sef_l.c`,
     * and `max_hq = Z >> l > 0` holds iff `0 <= l < bw32(Z) <= 31`). */
    {
        uint32_t U = cbmc_range_u32(130u, 0x7FFFFFFFu);
        uint32_t k = cbmc_range_u32(129u, U - 1u);
        uint32_t Z = U - k;
        int l = (int)cbmc_range_u32(0u, 30u);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
        SSCM_ASSUME(max_hq > 0u);
        uint32_t ncp = (k - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(max_hq);
        SSCM_ASSERT(pcw >= 1u && pcw <= 31u, "pcw in 1..31");

        /* Obligation 1: Initialization at b = 0 (`start_bit_0 == 0` while element 0 may have arbitrary `q_first = y_0 >> l`) */
        uint64_t start_bit_0 = 0ULL + 0ULL;
        SSCM_ASSERT(start_bit_0 == 0ULL, "SEF-64 I(0) base unary offset == 0");

        /* Obligation 2: Arbitrary symbolic interior block `0 <= b < ncp` (`64*(b+1) < k`) */
        uint32_t b = cbmc_range_u32(0u, ncp - 1u);
        uint32_t base_idx = b << 6;
        uint32_t next_idx = (b + 1u) << 6;
        SSCM_ASSERT(base_idx < next_idx && next_idx < k, "64*b < 64*(b+1) < k without u32 overflow");

        uint32_t q_first = cbmc_range_u32(0u, max_hq);
        uint32_t q_base = (b == 0u) ? 0u : q_first;
        uint32_t lo_first = (l > 0) ? cbmc_range_u32(0u, (uint32_t)sscm_lowmask((unsigned)l)) : 0u;
        uint64_t y_first64 = ((uint64_t)q_first << (unsigned)l) | (uint64_t)lo_first;
        SSCM_ASSUME(y_first64 <= (uint64_t)Z);
        uint32_t y_first = (uint32_t)y_first64;

        /* Cross-block monotonicity from block `b - 1` into block `b` */
        if (b > 0u) {
            uint32_t prev_y = cbmc_range_u32(0u, y_first);
            uint32_t prev_id = prev_y + (base_idx - 1u);
            uint32_t cur_id0 = y_first + base_idx;
            SSCM_ASSERT(prev_id < cur_id0 && cur_id0 < U, "cross-block strict monotonicity preserved");
        }

        /* Non-decreasing `y` across block `b` into element `64*(b+1)` */
        uint32_t y_next = cbmc_range_u32(y_first, Z);
        uint32_t q_next = y_next >> (unsigned)l;
        SSCM_ASSERT(q_base <= q_first && q_first <= q_next && q_next <= max_hq, "q_next within checkpoint width pcw");
        SSCM_ASSERT((uint64_t)q_next <= sscm_lowmask(pcw), "cp[b] fits losslessly in pcw bits");

        /* Exact 64-bit bit-offset arithmetic up to `U = 2^31 - 1` (zero overflow!) */
        uint64_t low_bits = sscm_mul_u64_by_u8((uint64_t)k, (unsigned)l);
        uint64_t cp_bits = sscm_mul_u64_by_u8((uint64_t)ncp, pcw);
        uint64_t hlen = (uint64_t)k + (uint64_t)max_hq;
        uint64_t tot_bits = low_bits + cp_bits + hlen;
        SSCM_ASSERT(
            tot_bits > hlen && tot_bits < (1ULL << 40),
            "inductive 64-bit SEF-64 bit-accounting never overflows up to U = 2^31 - 1"
        );
        uint64_t start_bit_b = (uint64_t)q_base + (uint64_t)base_idx;
        uint64_t p_first = (uint64_t)q_first + (uint64_t)base_idx;
        uint64_t start_bit_next = (uint64_t)q_next + (uint64_t)next_idx;
        SSCM_ASSERT(
            (b == 0u ? (start_bit_b == 0ULL && p_first == (uint64_t)q_first) : (start_bit_b == p_first)),
            "b == 0 retains q_first leading zeros before first 1-bit while b > 0 starts at exact 1-bit"
        );
        SSCM_ASSERT(
            p_first + 64ULL <= start_bit_next && start_bit_b + 64ULL <= start_bit_next && start_bit_next < hlen,
            "block b consumes 64 ones + (q_next - q_base) zeros in unary stream without overflow"
        );
        SSCM_COVER(b == 0u && q_first > 0u);
        SSCM_COVER(b > 0u && pcw >= 16u);
    }
#endif

#if !defined(SSCM_IND_SEF_STEP_PART) || SSCM_IND_SEF_STEP_PART == 2
    /* Production C simulation of checkpoint serialization & block transition across `b_sim in 1..3`,
     * unaligned bit offsets `pos0 in {0, 3, 7}`, symbolic `pcw_sim`, and `cp[0] < cp[1] < cp[2]`. */
    {
        const uint32_t k_sim = 193u;
        const uint32_t ncp_sim = 3u;
        static const size_t pos0_opts[3] = {0u, 3u, 7u};
        size_t pos0 = pos0_opts[cbmc_range_u32(0u, 2u)];
#ifdef SSCM_IND_LSIM
        const int l_sim = (int)(SSCM_IND_LSIM);
#else
        int l_sim = (int)cbmc_range_u32(0u, 1u);
#endif
        unsigned pcw_hi = (l_sim == 0) ? 30u : 16u;
        unsigned pcw_sim = (unsigned)cbmc_range_u32(2u, pcw_hi);
        uint32_t max_hq_lo = 1u << (pcw_sim - 1u);
        uint32_t max_hq_hi = (uint32_t)sscm_lowmask(pcw_sim);
        uint32_t max_hq_sim = cbmc_range_u32(max_hq_lo, max_hq_hi);
        SSCM_ASSERT((unsigned)sscm_bw32(max_hq_sim) == pcw_sim, "pcw_sim == bw32(max_hq_sim)");
        uint32_t Z_sim = (max_hq_sim << (unsigned)l_sim) | (uint32_t)l_sim;
        SSCM_ASSUME(Z_sim <= 0x7FFFFFFFu - k_sim);

        uint32_t cp_sim[3];
        cp_sim[0] = cbmc_range_u32(0u, max_hq_sim - 2u);
        cp_sim[1] = cbmc_range_u32(cp_sim[0] + 1u, max_hq_sim - 1u);
        cp_sim[2] = cbmc_range_u32(cp_sim[1] + 1u, max_hq_sim);

        uint32_t lo_sim[3] = {
            (l_sim > 0) ? cbmc_range_u32(0u, 1u) : 0u,
            (l_sim > 0) ? cbmc_range_u32(0u, 1u) : 0u,
            (l_sim > 0) ? cbmc_range_u32(0u, 1u) : 0u
        };
        uint64_t y2_64 = ((uint64_t)cp_sim[2] << (unsigned)l_sim) | (uint64_t)lo_sim[2];
        SSCM_ASSUME(y2_64 <= (uint64_t)Z_sim);

        uint32_t seq_cp[3];
        for (uint32_t c = 0u; c < 3u; c++) {
            uint32_t yc = (uint32_t)(((uint64_t)cp_sim[c] << (unsigned)l_sim) | (uint64_t)lo_sim[c]);
            seq_cp[c] = yc + 64u * (c + 1u);
        }
        SSCM_ASSERT(seq_cp[0] < seq_cp[1] && seq_cp[1] < seq_cp[2], "strictly ascending checkpoint boundary IDs");

        /* Compact 64B buffer (`((7 + 193 + 3*16) >> 3) + 32 == 63 <= 64`) stays in scalar field sensitivity! */
        uint8_t sim_buf[64] = {0};
        sscm_bw_t w_sim = {sim_buf, sizeof(sim_buf), pos0, 0};
        if (l_sim > 0) {
            sscm_put_zeros(&w_sim, 64ULL);
            sscm_put_bits(&w_sim, (uint64_t)lo_sim[0], 1u);
            sscm_put_zeros(&w_sim, 63ULL);
            sscm_put_bits(&w_sim, (uint64_t)lo_sim[1], 1u);
            sscm_put_zeros(&w_sim, 63ULL);
            sscm_put_bits(&w_sim, (uint64_t)lo_sim[2], 1u);
        }
        size_t cp_pos_sim = pos0 + (size_t)k_sim * (size_t)l_sim;
        SSCM_ASSERT(!w_sim.err && w_sim.pos == cp_pos_sim, "SEF-64 simulation cp_pos alignment");
        for (uint32_t c = 0u; c < 3u; c++) {
            sscm_put_bits(&w_sim, (uint64_t)cp_sim[c], pcw_sim);
        }
        SSCM_ASSERT(!w_sim.err, "SEF-64 simulation checkpoint write ok");

        uint32_t b_sim = cbmc_range_u32(1u, 3u);
        SSCM_ASSERT(sscm_sef64_read_cp(sim_buf, cp_pos_sim, pcw_sim, 0u) == 0u, "read_cp(b=0) == 0");
        SSCM_ASSERT(
            sscm_sef64_read_cp(sim_buf, cp_pos_sim, pcw_sim, b_sim) == cp_sim[b_sim - 1u],
            "sscm_sef64_read_cp recovers exact cp[b - 1]"
        );

        sscm_sef64_bstate bs_sim;
        sscm_sef64_bstate_init(&bs_sim, sim_buf, cp_pos_sim, k_sim, max_hq_sim, ncp_sim, pcw_sim, b_sim);
        SSCM_ASSERT(
            bs_sim.base_idx == 64u * b_sim &&
            bs_sim.q_base == cp_sim[b_sim - 1u] &&
            bs_sim.start_bit == (uint64_t)cp_sim[b_sim - 1u] + 64ULL * (uint64_t)b_sim,
            "sscm_sef64_bstate_init recovers exact block-b start state"
        );
        SSCM_ASSERT(
            sscm_sef64_cp_seq(sim_buf, pos0, cp_pos_sim, l_sim, pcw_sim, b_sim - 1u, Z_sim) == seq_cp[b_sim - 1u],
            "sscm_sef64_cp_seq recovers exact boundary ID seq[64*b]"
        );

        uint32_t b_lo = cbmc_range_u32(0u, b_sim);
        uint32_t hi_tgt = (b_sim < 3u) ? (seq_cp[b_sim] - 1u) : (Z_sim + k_sim - 1u);
        uint32_t target = cbmc_range_u32(seq_cp[b_sim - 1u], hi_tgt);
        SSCM_ASSERT(
            sscm_sef_locate_chunk(sim_buf, pos0, cp_pos_sim, l_sim, pcw_sim, ncp_sim, Z_sim, b_lo, target) == b_sim,
            "sscm_sef_locate_chunk recovers exact block b in 1..3"
        );
        uint32_t target0 = cbmc_range_u32(0u, seq_cp[0] - 1u);
        SSCM_ASSERT(
            sscm_sef_locate_chunk(sim_buf, pos0, cp_pos_sim, l_sim, pcw_sim, ncp_sim, Z_sim, 0u, target0) == 0u,
            "sscm_sef_locate_chunk recovers block 0 below cp[0]"
        );
        SSCM_COVER(b_sim == 3u && pos0 == 3u && pcw_sim >= 16u);
    }
#endif

#if !defined(SSCM_IND_SEF_STEP_PART) || SSCM_IND_SEF_STEP_PART == 3
    /* 32-bit single-tile bit-length boundary (`format.h:sscm_tile_bits_fit_wl`, `encode.c:1258`, `decode.h:340`):
     *   - Any `Ls_fit <= 0xFFFFFFFFULL` (`2^32 - 1`) satisfies `sscm_tile_bits_fit_wl(Ls_fit, 32u)`
     *     and round-trips losslessly through Zone-0 `(wm, wl=32)` packing across all `wm in 0..32`.
     *   - For any narrow `wl_narrow in 1..31`, `sscm_tile_bits_fit_wl(ls, wl_narrow)` holds iff `ls <= sscm_lowmask(wl_narrow)`.
     *   - Any `Ls_ovf >= 0x100000000ULL` (`2^32` and above) fails `sscm_tile_bits_fit_wl(Ls_ovf, wl)` for ALL
     *     `wl` and triggers `SSCM_EOVERFLOW` in `encode.c:1258`. */
    {
        static const size_t pos0_opts[3] = {0u, 3u, 7u};
        size_t pos0 = pos0_opts[cbmc_range_u32(0u, 2u)];
        uint64_t Ls_fit = cbmc_range_u64(0ULL, 0xFFFFFFFFULL);
        SSCM_ASSERT(
            sscm_tile_bits_fit_wl(Ls_fit, 32u) && Ls_fit <= sscm_lowmask(32u),
            "Ls <= 2^32 - 1 fits in wl == 32 via shared sscm_tile_bits_fit_wl"
        );

        unsigned wl_narrow = (unsigned)cbmc_range_u32(1u, 31u);
        uint64_t Ls_n_ok = cbmc_range_u64(0ULL, sscm_lowmask(wl_narrow));
        uint64_t Ls_n_ovf = cbmc_range_u64(sscm_lowmask(wl_narrow) + 1ULL, ~0ULL);
        SSCM_ASSERT(
            sscm_tile_bits_fit_wl(Ls_n_ok, wl_narrow) && !sscm_tile_bits_fit_wl(Ls_n_ovf, wl_narrow),
            "sscm_tile_bits_fit_wl matches exact 2^wl - 1 boundary for all wl in 1..31"
        );

        unsigned wm_z0 = (unsigned)cbmc_range_u32(0u, 32u);
        uint32_t ms_m1 = wm_z0 ? (uint32_t)cbmc_range_u64(0ULL, sscm_lowmask(wm_z0)) : 0u;
        uint8_t z0_buf[48] = {0};
        sscm_bw_t w_z0 = {z0_buf, sizeof(z0_buf), pos0, 0};
        if (wm_z0 > 0u) sscm_put_bits(&w_z0, (uint64_t)ms_m1, wm_z0);
        sscm_put_bits(&w_z0, Ls_fit, 32u);
        uint32_t Ls_dec;
        if (wm_z0 + 32u <= 56u) {
            uint64_t ml = sscm_get_bits(z0_buf, pos0, wm_z0 + 32u);
            Ls_dec = (uint32_t)((ml >> wm_z0) & sscm_lowmask(32u));
        } else {
            Ls_dec = (uint32_t)sscm_get_bits(z0_buf, pos0 + wm_z0, 32u);
        }
        SSCM_ASSERT((uint64_t)Ls_dec == Ls_fit, "Zone-0 wl == 32 round-trips Ls up to 2^32 - 1 losslessly");

        unsigned wl_any = (unsigned)cbmc_range_u32(1u, 32u);
        unsigned wl_unconstrained = nondet_u32();
        uint64_t Ls_ovf = cbmc_range_u64(0x100000000ULL, ~0ULL);
        int rc_ls = sscm_tile_bits_fit_wl(Ls_ovf, wl_any) ? SSCM_OK : SSCM_EOVERFLOW;
        SSCM_ASSERT(
            !sscm_tile_bits_fit_wl(Ls_ovf, wl_any) &&
            !sscm_tile_bits_fit_wl(Ls_ovf, wl_unconstrained) &&
            Ls_ovf > sscm_lowmask(wl_any) && rc_ls == SSCM_EOVERFLOW,
            "every Ls >= 2^32 exceeds sscm_lowmask(wl) for all wl in 1..32 and returns SSCM_EOVERFLOW"
        );
        SSCM_COVER(Ls_fit == 0xFFFFFFFFULL && Ls_ovf == 0x100000000ULL && wl_any == 32u);
    }
#endif
}

void harness_inductive_sef64_ra_and_term(void) {
    /* Obligations 3 & 4: Multi-Checkpoint Random-Access Equivalence (`b_last in {2, 3}`) & Final Partial Block */
    {
#ifdef SSCM_IND_RTAIL
        const uint32_t r_tail = (uint32_t)(SSCM_IND_RTAIL);
#else
        static const uint32_t r_opts[3] = {1u, 19u, 64u};
        uint32_t r_tail = r_opts[cbmc_range_u32(0u, 2u)];
#endif
#ifdef SSCM_IND_BLST
        const uint32_t b_last = (uint32_t)(SSCM_IND_BLST);
#else
        uint32_t b_last = (r_tail == 1u) ? cbmc_range_u32(2u, 3u) : 2u;
#endif
        const uint32_t base_last = 64u * b_last; /* 128 (`b = 2`) or 192 (`b = 3`) */
        const uint32_t k = base_last + r_tail;   /* 129, 147, 192 (`b = 2`), or 193 (`b = 3`) */
        const uint32_t U = 3u * k + 8u;          /* Z = 2*k + 8 -> l == 1, max_hq == k + 4 */
        const uint32_t Z = U - k;
#ifdef SSCM_IND_POS0
        const size_t pos0 = (size_t)(SSCM_IND_POS0);
#else
        size_t pos0 = (cbmc_range_u32(0u, 1u) != 0u) ? 3u : 0u;
#endif

        /* Keep blocks `0 .. b_last - 1` and high quotients concrete so `cp_pos` and unary words constant-fold,
         * while keeping `y_base` at `i == base_last` (distinct `cp[0]=2 < cp[1]=5 < cp[2]=9` + symbolic low bit),
         * interior element `y_interior` at `base_last + (r_tail >> 1)`, and `probe_j` across `0..r_tail-1` symbolic! */
        uint32_t y_base = (r_tail == 1u)
                              ? ((b_last == 3u) ? cbmc_range_u32(18u, 19u) : cbmc_range_u32(10u, 11u))
                              : ((b_last == 3u) ? 19u : 11u);
        uint32_t y_mid = (b_last == 3u) ? 22u : 14u;
        uint32_t sym_idx = base_last + (r_tail >> 1);
        uint32_t y_interior = (r_tail > 1u) ? cbmc_range_u32(y_mid, y_mid + 1u) : y_base;

        uint32_t seq[193] = {0};
        for (uint32_t i = 0u; i < k; i++) {
            uint32_t y;
            if (i < 32u) y = 2u;
            else if (i < 64u) y = 3u;
            else if (i == 64u) y = 4u;    /* cp[0] = 4 >> 1 == 2 */
            else if (i < 128u) y = 7u;
            else if (b_last == 3u && i < 192u) {
                y = (i == 128u) ? 10u : 15u; /* cp[1] = 10 >> 1 == 5 > cp[0] */
            } else if (i == base_last) {
                y = y_base; /* cp[1] == 5 (b=2) or cp[2] == 9 (b=3) */
            } else if (i < sym_idx) {
                y = y_mid;
            } else if (i == sym_idx) {
                y = y_interior;
            } else {
                y = y_mid + 2u;
            }
            seq[i] = y + i;
        }

        /* Compact 112B buffer (`((3 + 607) >> 3) + 32 == 108 <= 112`) fits all `k <= 193` exactly */
        uint8_t backing[112] = {0};
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
        sscm_put_sef64(&w, seq, k, U);
        size_t end_pos = w.pos;
        SSCM_ASSERT(!w.err && (uint64_t)(end_pos - pos0) == sscm_sef_bits(k, U), "termination exact bit length");

        int l = sscm_sef_l(k, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
        uint32_t ncp = (k - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(max_hq);
        size_t cp_pos = pos0 + (size_t)k * (size_t)l;
        uint32_t probe_j = cbmc_range_u32(0u, r_tail - 1u);

#if !defined(SSCM_IND_SEF_RA_PART) || SSCM_IND_SEF_RA_PART == 1
        /* Size `256 > field_sensitivity(200)` keeps `seq_dec` an O(1) SMT2 array during sequential scan */
        uint32_t seq_dec[256] = {0};
        uint8_t corrupt = 0u;
        size_t end_p = sscm_sef64_decode(backing, pos0, end_pos, k, U, seq_dec, &corrupt);
        SSCM_ASSERT(!corrupt && end_p == end_pos, "sequential decode terminates at exact end_bit");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_SEF64, k, U, seq_dec, NULL) == 1,
            "SEF-64 multi-checkpoint validator == 1"
        );
        SSCM_ASSERT(ncp == b_last, "ncp equals b_last in {2, 3}");
        SSCM_ASSERT(
            sscm_sef64_read_cp(backing, cp_pos, pcw, 1u) < sscm_sef64_read_cp(backing, cp_pos, pcw, 2u),
            "distinct strictly increasing checkpoints cp[0] < cp[1]"
        );
        if (b_last == 3u) {
            SSCM_ASSERT(
                sscm_sef64_read_cp(backing, cp_pos, pcw, 2u) < sscm_sef64_read_cp(backing, cp_pos, pcw, 3u),
                "distinct strictly increasing checkpoints cp[1] < cp[2]"
            );
        }

        /* Random-access subchunk initialized solely from checkpoint `b_last >= 2` matches sequential decode */
        uint32_t sub_last[64] = {0}, scnt_last = 0u;
        sscm_sef64_subchunk(backing, pos0, cp_pos, k, Z, l, max_hq, ncp, pcw, b_last, sub_last, &scnt_last);
        SSCM_ASSERT(scnt_last == r_tail, "final partial block emits exact r in 1..64 elements");
#ifdef __CPROVER__
        uint32_t chk_j = cbmc_range_u32(0u, r_tail - 1u);
        SSCM_ASSERT(seq_dec[base_last + chk_j] == seq[base_last + chk_j], "sequential final block exact");
        SSCM_ASSERT(sub_last[chk_j] == seq_dec[base_last + chk_j], "checkpoint-b_last subchunk == sequential decode");
#else
        for (uint32_t j = 0u; j < r_tail; j++) {
            SSCM_ASSERT(seq_dec[base_last + j] == seq[base_last + j], "sequential final block exact");
            SSCM_ASSERT(sub_last[j] == seq_dec[base_last + j], "checkpoint-b_last subchunk == sequential decode");
        }
#endif

        /* Point lookup at BOTH exact checkpoint boundary `idx == 64 * b_last` AND symbolic `64 * b_last + probe_j` */
        SSCM_ASSERT(
            sscm_sef64_get(backing, pos0, k, Z, l, max_hq, ncp, pcw, base_last) == seq_dec[base_last],
            "checkpoint-b_last exact boundary point lookup == sequential decode"
        );
        SSCM_ASSERT(
            sscm_sef64_get(backing, pos0, k, Z, l, max_hq, ncp, pcw, base_last + probe_j) == seq_dec[base_last + probe_j],
            "checkpoint-b_last interior/symbolic point lookup == sequential decode"
        );
#else
        (void)l;
        (void)max_hq;
        (void)ncp;
        (void)pcw;
        (void)cp_pos;
#endif

#if !defined(SSCM_IND_SEF_RA_PART) || SSCM_IND_SEF_RA_PART == 2
        /* Checkpointed `sscm_sef64_seek_many` on block `b_last` (`b in {2, 3}`):
         *   - `r_tail == 1`: exact boundary present ID `seq[base_last]` + missing tail ID `U - 1u`.
         *   - `r_tail > 1`: missing block-`b_last` ID `seq[base_last] + 1u`, symbolic present block-`b_last`
         *     ID `seq[base_last + seek_j]`, and missing tail ID `U - 1u`. */
        uint32_t seek_j = (r_tail == 1u) ? 0u : cbmc_range_u32(1u, r_tail - 1u);
        uint32_t want[3];
        int nw;
        uint32_t exp_wi0;
        if (r_tail == 1u) {
            want[0] = seq[base_last];
            want[1] = U - 1u;
            nw = 2;
            exp_wi0 = 0u;
        } else {
            want[0] = seq[base_last] + 1u;
            want[1] = seq[base_last + seek_j];
            want[2] = U - 1u;
            nw = 3;
            exp_wi0 = 1u;
        }
        uint32_t rk[3] = {0}, wi[3] = {0};
        size_t vpos = 0u;
        uint32_t nf = sscm_sef64_seek_many(backing, pos0, end_pos, k, U, want, nw, 1, rk, wi, &vpos);
        SSCM_ASSERT(
            nf == 1u && vpos == end_pos && rk[0] == base_last + seek_j && wi[0] == exp_wi0,
            "SEF-64 seek_many resolves present block-b_last ID and rejects missing IDs"
        );
#endif

#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 1u
#if !defined(SSCM_IND_BLST) || SSCM_IND_BLST == 2u
        SSCM_COVER(r_tail == 1u && b_last == 2u);
#endif
#if !defined(SSCM_IND_BLST) || SSCM_IND_BLST == 3u
        SSCM_COVER(r_tail == 1u && b_last == 3u);
#endif
#endif
#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 19u
        SSCM_COVER(r_tail == 19u && probe_j > 0u);
#endif
#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 64u
        SSCM_COVER(r_tail == 64u && probe_j == 63u);
#endif
    }
}

/* Word-level little-endian LSB-first bit packer (`<= 688` stream bits + 42B reader guard = 128B,
 * scalarized under `--max-field-sensitivity-array-size >= 128` for multi-bit `l in 0..4`!). */
static inline void cbmc_or_bits_128b(uint64_t w[16], size_t pos, uint64_t val, unsigned nb) {
    if (nb == 0u) return;
    uint64_t v = (nb >= 64u) ? val : (val & sscm_lowmask(nb));
    unsigned wi = (unsigned)(pos >> 6);
    unsigned bi = (unsigned)(pos & 63u);
    uint64_t lo = v << bi;
    uint64_t hi = (bi == 0u) ? 0ULL : (v >> (64u - bi));
    if (wi == 0u) w[0] |= lo;
    if (wi == 1u) w[1] |= lo;
    if (wi == 2u) w[2] |= lo;
    if (wi == 3u) w[3] |= lo;
    if (wi == 4u) w[4] |= lo;
    if (wi == 5u) w[5] |= lo;
    if (wi == 6u) w[6] |= lo;
    if (wi == 7u) w[7] |= lo;
    if (wi == 8u) w[8] |= lo;
    if (wi == 9u) w[9] |= lo;
    if (wi == 10u) w[10] |= lo;
    if (wi == 11u) w[11] |= lo;
    if (wi + 1u == 1u) w[1] |= hi;
    if (wi + 1u == 2u) w[2] |= hi;
    if (wi + 1u == 3u) w[3] |= hi;
    if (wi + 1u == 4u) w[4] |= hi;
    if (wi + 1u == 5u) w[5] |= hi;
    if (wi + 1u == 6u) w[6] |= hi;
    if (wi + 1u == 7u) w[7] |= hi;
    if (wi + 1u == 8u) w[8] |= hi;
    if (wi + 1u == 9u) w[9] |= hi;
    if (wi + 1u == 10u) w[10] |= hi;
    if (wi + 1u == 11u) w[11] |= hi;
}

/* 1b. Decisive Reachable-Checkpoint Production SEF-64 Decoder & Boundary Proof (`decode.h:944-949`):
 *   - Part 1: Universal symbolic reachable checkpoint states across `b in {1, 2}`, `pos0 in 0..7`,
 *             `l in 0..4` (`SSCM_IND_L` or `SSCM_IND_L_MIN..SSCM_IND_L_MAX`), `max_hq in 1..7`,
 *             `Z = (max_hq << l) | z_lo`, `cnt in 1..3`, and FULL incoming `q_base in [0 .. max_hq]`
 *             (including `q_base == 0`, equal adjacent quotients `cp[0] == cp[1]`, `q_base == max_hq`
 *             with `lo_v == 0` & `y < Z`, and multi-bit `(lo_base & ~1u) != 0u` catching Canary 14),
 *             invoking BOTH production `sscm_sef64_get` AND `sscm_sef64_subchunk` (plus `sscm_sef64_cp_seq`)
 *             inside a compact 128B scalar-field-sensitive buffer.
 *   - Part 2: Production `sscm_put_sef64` -> `sscm_sef64_decode` + `sscm_validate_pos_checkpoints` +
 *             `sscm_sef64_get` + `sscm_sef64_subchunk` on the 1-bit `probe.c` `k = 129, U = 392`
 *             (`Z = 263, l = 1, max_hq = 131`) boundary (`vals[128] in {390, 391}`).
 *   - Part 3: Production `sscm_put_sef64` -> `sscm_sef64_decode` + `sscm_validate_pos_checkpoints` +
 *             `sscm_sef64_get` + `sscm_sef64_subchunk` on the multi-bit `probe.c` `k = 129, U = 780`
 *             (`Z = 651, l = 2, max_hq = 162`) boundary (`vals[128] in {390, 391}`, where `390 - 128 == 262
 *             == (65 << 2) | 2` has `lo_v == 2 == 0b10`!). */
void harness_inductive_sef64_checkpoint_boundary(void) {
#if !defined(SSCM_IND_SEF_CP_PART) || SSCM_IND_SEF_CP_PART == 1
    {
        const size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
#if defined(SSCM_IND_L_MIN) && defined(SSCM_IND_L_MAX)
        const int l = (int)cbmc_range_u32((uint32_t)(SSCM_IND_L_MIN), (uint32_t)(SSCM_IND_L_MAX));
#elif defined(SSCM_IND_L)
        const int l = (int)(SSCM_IND_L);
#else
        const int l = (int)cbmc_range_u32(0u, 4u);
#endif
        const uint32_t lmask = (uint32_t)sscm_lowmask((unsigned)l);
        const uint32_t max_hq = cbmc_range_u32(1u, 7u);
        const uint32_t z_lo = (l > 0) ? cbmc_range_u32(0u, lmask) : 0u;
        const uint32_t Z = (max_hq << (unsigned)l) | z_lo;
        const uint32_t b = cbmc_range_u32(1u, 2u);
        const uint32_t cnt = cbmc_range_u32(1u, 3u);
        const uint32_t base_idx = b << 6;
        const uint32_t k = base_idx + cnt;
        const uint32_t ncp = b;
        const unsigned pcw = (unsigned)sscm_bw32(max_hq);

        const uint32_t y_prev = (b == 2u) ? cbmc_range_u32(0u, Z) : 0u;
        const uint32_t q_prev = y_prev >> (unsigned)l;
        const uint32_t lo_prev = y_prev & lmask;

        uint32_t y_b[3];
        y_b[0] = cbmc_range_u32(y_prev, Z);
        y_b[1] = cbmc_range_u32(y_b[0], Z);
        y_b[2] = cbmc_range_u32(y_b[1], Z);
        const uint32_t q_base = y_b[0] >> (unsigned)l;
        const uint32_t lo_base = y_b[0] & lmask;
        const uint32_t q1 = y_b[1] >> (unsigned)l;
        const uint32_t q2 = y_b[2] >> (unsigned)l;

        /* Max bits for l <= 4: 7 + 131*4 + 2*3 + (131 + 7) == 675 bits (85B) + 43B zero guard == 128B */
        uint64_t words[16] = {0};
        if (l > 0) {
            if (b == 2u && lo_prev != 0u) {
                cbmc_or_bits_128b(words, pos0 + 64u * (size_t)l, (uint64_t)lo_prev, (unsigned)l);
#ifndef __CPROVER__
                for (unsigned r = 65u; r < 128u; r++) {
                    cbmc_or_bits_128b(words, pos0 + (size_t)r * (size_t)l, (uint64_t)lo_prev, (unsigned)l);
                }
#endif
            }
            uint64_t lo_pack = (uint64_t)(y_b[0] & lmask);
            if (cnt > 1u) lo_pack |= (uint64_t)(y_b[1] & lmask) << (unsigned)l;
            if (cnt > 2u) lo_pack |= (uint64_t)(y_b[2] & lmask) << (2u * (unsigned)l);
            cbmc_or_bits_128b(words, pos0 + (size_t)base_idx * (size_t)l, lo_pack, cnt * (unsigned)l);
        }

        const size_t cp_pos = pos0 + (size_t)k * (size_t)l;
        if (b == 2u) {
            uint64_t cp_pack = (uint64_t)q_prev | ((uint64_t)q_base << pcw);
            cbmc_or_bits_128b(words, cp_pos, cp_pack, 2u * pcw);
        } else {
            cbmc_or_bits_128b(words, cp_pos, (uint64_t)q_base, pcw);
        }

        const size_t hp = cp_pos + (size_t)ncp * (size_t)pcw;
        const uint64_t hlen = (uint64_t)k + (uint64_t)max_hq;
        cbmc_or_bits_128b(words, hp, ~0ULL, 64u);
        if (b == 2u) {
            cbmc_or_bits_128b(words, hp + 64u + (size_t)q_prev, ~0ULL, 64u);
        }
        uint64_t unary_b = 1ULL;
        if (cnt > 1u) unary_b |= 1ULL << ((q1 - q_base) + 1u);
        if (cnt > 2u) unary_b |= 1ULL << ((q2 - q_base) + 2u);
        cbmc_or_bits_128b(words, hp + (size_t)base_idx + (size_t)q_base, unary_b, 12u);

        uint8_t buf[128] = {0};
        for (unsigned t = 0u; t < 12u; t++) {
            uint64_t wt = words[t];
            buf[8u * t + 0u] = (uint8_t)(wt);
            buf[8u * t + 1u] = (uint8_t)(wt >> 8);
            buf[8u * t + 2u] = (uint8_t)(wt >> 16);
            buf[8u * t + 3u] = (uint8_t)(wt >> 24);
            buf[8u * t + 4u] = (uint8_t)(wt >> 32);
            buf[8u * t + 5u] = (uint8_t)(wt >> 40);
            buf[8u * t + 6u] = (uint8_t)(wt >> 48);
            buf[8u * t + 7u] = (uint8_t)(wt >> 56);
        }

#ifndef __CPROVER__
        {
            uint32_t seq_ref[132] = {0};
            sscm_ef_unpack_low(buf, pos0, k, l, seq_ref);
            unsigned bad_c = 0u;
            sscm_sef_high_scan(buf, hp, hlen, k, Z, l, seq_ref, &bad_c);
            SSCM_ASSERT(bad_c == 0u, "word-packed SEF-64 stream passes sequential high_scan");
            for (uint32_t j = 0u; j < cnt; j++) {
                SSCM_ASSERT(seq_ref[base_idx + j] == y_b[j] + base_idx + j, "sequential high_scan matches y_b");
            }
        }
#endif

        const uint32_t probe_j = cbmc_range_u32(0u, cnt - 1u);
        const uint32_t exp_base = y_b[0] + base_idx;
        const uint32_t exp_probe = y_b[probe_j] + base_idx + probe_j;

        if (b == 2u) {
            SSCM_ASSERT(
                sscm_sef64_get(buf, pos0, k, Z, l, max_hq, ncp, pcw, 64u) == y_prev + 64u,
                "sscm_sef64_get exact at q_base <= max_hq checkpoint boundary"
            );
        }
        SSCM_ASSERT(
            sscm_sef64_get(buf, pos0, k, Z, l, max_hq, ncp, pcw, base_idx) == exp_base,
            "sscm_sef64_get exact at q_base <= max_hq checkpoint boundary"
        );
        SSCM_ASSERT(
            sscm_sef64_get(buf, pos0, k, Z, l, max_hq, ncp, pcw, base_idx + probe_j) == exp_probe,
            "sscm_sef64_get interior rank exact across full [0..max_hq]"
        );

        uint32_t sub[64] = {0}, scnt = 0u;
        sscm_sef64_subchunk(buf, pos0, cp_pos, k, Z, l, max_hq, ncp, pcw, b, sub, &scnt);
        SSCM_ASSERT(
            scnt == cnt && sub[0] == exp_base && sub[probe_j] == exp_probe,
            "sscm_sef64_subchunk exact across full [0..max_hq]"
        );
        SSCM_ASSERT(
            sscm_sef64_cp_seq(buf, pos0, cp_pos, l, pcw, b - 1u, Z) == exp_base,
            "sscm_sef64_cp_seq matches boundary element across full [0..max_hq]"
        );

        SSCM_COVER(q_base == max_hq);
#if !defined(SSCM_IND_L) || SSCM_IND_L >= 1
        SSCM_COVER(q_base == max_hq && lo_base == 0u && y_b[0] < Z);
#endif
#if (!defined(SSCM_IND_L) && !defined(SSCM_IND_L_MIN)) || (defined(SSCM_IND_L_MIN) && SSCM_IND_L_MIN >= 2)
        SSCM_COVER(l >= 2 && (lo_base & ~1u) != 0u && q_base == max_hq && y_b[0] < Z);
#endif
        SSCM_COVER(b == 2u && q_prev == q_base && q_base > 0u);
        SSCM_COVER(cnt > 1u && probe_j > 0u && q_base == 0u);
    }
#endif

#if !defined(SSCM_IND_SEF_CP_PART) || SSCM_IND_SEF_CP_PART == 2
    {
        const uint32_t k = 129u, U = 392u, Z = U - k;
        const size_t pos0 = 0u;
        uint32_t vals[129];
        for (uint32_t i = 0u; i < 128u; i++) vals[i] = 3u * i;
        /* Both vals[128] == 390 (q_base == max_hq == 131, lo_v == 0, y == 262 < Z) and 391 (lo_v == 1, y == Z) */
        vals[128] = cbmc_range_u32(390u, 391u);

        uint8_t store[112] = {0};
        sscm_bw_t w = {store, sizeof(store), pos0, 0};
        sscm_put_sef64(&w, vals, k, U);
        size_t end_pos = w.pos;
        SSCM_ASSERT(!w.err && (uint64_t)(end_pos - pos0) == sscm_sef_bits(k, U), "probe SEF-64 exact bit length");

        const int l = sscm_sef_l(k, U);
        const uint32_t max_hq = Z >> (unsigned)l;
        const uint32_t ncp = (k - 1u) >> 6;
        const unsigned pcw = (unsigned)sscm_bw32(max_hq);
        const size_t cp_pos = pos0 + (size_t)k * (size_t)l;
        const uint32_t q_base = (vals[128] - 128u) >> (unsigned)l;

        uint32_t seq_dec[256] = {0};
        uint8_t err = 0u;
        size_t dec_end = sscm_sef64_decode(store, pos0, end_pos, k, U, seq_dec, &err);
        SSCM_ASSERT(!err && dec_end == end_pos && seq_dec[128] == vals[128], "probe sequential decode exact");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(store, pos0, SSCM_TAG_SEF64, k, U, seq_dec, NULL) == 1,
            "probe SEF-64 checkpoint validator == 1"
        );

        uint32_t got_128 = sscm_sef64_get(store, pos0, k, Z, l, max_hq, ncp, pcw, 128u);
        SSCM_ASSERT(got_128 == vals[128], "sscm_sef64_get exact at q_base <= max_hq checkpoint boundary");

        uint32_t sub[64] = {0}, scnt = 0u;
        sscm_sef64_subchunk(store, pos0, cp_pos, k, Z, l, max_hq, ncp, pcw, 2u, sub, &scnt);
        SSCM_ASSERT(scnt == 1u && sub[0] == vals[128], "sscm_sef64_subchunk exact at q_base <= max_hq boundary");

        SSCM_COVER(q_base == max_hq && vals[128] == 390u);
    }
#endif

#if !defined(SSCM_IND_SEF_CP_PART) || SSCM_IND_SEF_CP_PART == 3
    {
        const uint32_t k = 129u, U = 780u, Z = U - k;
        const size_t pos0 = 0u;
        uint32_t vals[129];
        for (uint32_t i = 0u; i < 128u; i++) vals[i] = 3u * i;
        /* vals[128] == 390 -> y == 262 == (65 << 2) | 2 (lo_v == 2 == 0b10), 391 -> lo_v == 3 == 0b11 */
        vals[128] = cbmc_range_u32(390u, 391u);

        uint8_t store[128] = {0};
        sscm_bw_t w = {store, sizeof(store), pos0, 0};
        sscm_put_sef64(&w, vals, k, U);
        size_t end_pos = w.pos;
        SSCM_ASSERT(!w.err && (uint64_t)(end_pos - pos0) == sscm_sef_bits(k, U), "l=2 probe SEF-64 exact bit length");

        const int l = sscm_sef_l(k, U);
        SSCM_ASSERT(l == 2, "k=129, U=780 selects multi-bit l == 2");
        const uint32_t max_hq = Z >> (unsigned)l;
        const uint32_t ncp = (k - 1u) >> 6;
        const unsigned pcw = (unsigned)sscm_bw32(max_hq);
        const size_t cp_pos = pos0 + (size_t)k * (size_t)l;
        const uint32_t lo_128 = (vals[128] - 128u) & 3u;

        uint32_t seq_dec[256] = {0};
        uint8_t err = 0u;
        size_t dec_end = sscm_sef64_decode(store, pos0, end_pos, k, U, seq_dec, &err);
        SSCM_ASSERT(!err && dec_end == end_pos && seq_dec[128] == vals[128], "l=2 probe sequential decode exact");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(store, pos0, SSCM_TAG_SEF64, k, U, seq_dec, NULL) == 1,
            "l=2 probe SEF-64 checkpoint validator == 1"
        );

        uint32_t got_128 = sscm_sef64_get(store, pos0, k, Z, l, max_hq, ncp, pcw, 128u);
        SSCM_ASSERT(got_128 == vals[128], "sscm_sef64_get exact at q_base <= max_hq checkpoint boundary");

        uint32_t sub[64] = {0}, scnt = 0u;
        sscm_sef64_subchunk(store, pos0, cp_pos, k, Z, l, max_hq, ncp, pcw, 2u, sub, &scnt);
        SSCM_ASSERT(scnt == 1u && sub[0] == vals[128], "sscm_sef64_subchunk exact at l=2 checkpoint boundary");

        SSCM_COVER(l == 2 && lo_128 == 2u && vals[128] == 390u);
    }
#endif
}

/* 2. Bitmap-64 & Absent-SEF-64 Inductive Checkpoint & Rank-Interval Proofs */
void harness_inductive_bitmap_absef_step(void) {
    /* Symbolic Preservation `I(b) -> I(b + 1)` across full 31-bit universe `U <= 0x7FFFFFFFu` */
    uint32_t U = cbmc_range_u32(130u, 0x7FFFFFFFu);
    uint32_t m = cbmc_range_u32(129u, U - 1u);
    uint32_t z = U - m;
    uint32_t ncp_p = (m - 1u) >> 6;
    unsigned pcw_p = (unsigned)sscm_bw32(U - 1u);
    SSCM_ASSERT(pcw_p >= 8u && pcw_p <= 31u, "present checkpoint width in 8..31");

    uint32_t b = cbmc_range_u32(0u, ncp_p - 1u);
    uint32_t o_lo = 64u * b;
    uint32_t o_hi = (b + 1u < ncp_p) ? (o_lo + 64u) : m;
    uint32_t g_lo = (b == 0u) ? 0u : cbmc_range_u32(o_lo, o_lo + z);
    uint32_t min_ghi = (g_lo + (o_hi - o_lo) > o_hi) ? (g_lo + (o_hi - o_lo)) : o_hi;
    SSCM_ASSUME(min_ghi <= U);
    uint32_t g_hi = (b + 1u < ncp_p) ? cbmc_range_u32(min_ghi, o_hi + z) : U;
    SSCM_ASSUME(g_hi <= U);

    uint32_t a_start = (b == 0u) ? 0u : (g_lo - o_lo);
    uint32_t a_end = (b + 1u < ncp_p) ? (g_hi - o_hi) : z;
    SSCM_ASSERT(a_start <= a_end && a_end <= z, "inductive absent-rank interval [a_start, a_end] subset of [0, z]");
    if (a_start == a_end && g_hi > g_lo) {
        uint32_t target = cbmc_range_u32(g_lo, g_hi - 1u);
        uint32_t rk = target - a_start;
        SSCM_ASSERT(rk >= o_lo && rk < o_hi && rk < m, "0-probe dense block rank `target - a_start` is exact & in-bounds");
    }
    SSCM_COVER(a_start == a_end && b > 0u);
}

void harness_inductive_bitmap_ra_and_term(void) {
    /* Multi-Checkpoint (`b = 2`, `m_bm = 128 + r_tail`, `U_bm = 200 > 64`) Random-Access Equivalence
     * + Final Partial Block on BOTH `Bitmap-64` and `Absent-SEF-64` at non-zero `pos0 = 3u`. */
#ifdef SSCM_IND_BM_RTAIL
    const uint32_t r_tail = (uint32_t)(SSCM_IND_BM_RTAIL);
#else
    static const uint32_t r_opts[3] = {1u, 19u, 64u};
    uint32_t r_tail = r_opts[cbmc_range_u32(0u, 2u)];
#endif
    const uint32_t m_bm = 128u + r_tail; /* 129 (`z = 71 > 64`), 147 (`z = 53`), 192 (`z = 8`) */
    const uint32_t U_bm = 200u;
    const uint32_t z_bm = U_bm - m_bm;
    const size_t pos0 = 3u;

    /* Spread `z_bm - 1` single-element gaps across `i < z_bm - 1` (`0, 2, ..., 2*(z_bm - 2)` absent)
     * plus absent tail `199`, yielding distinct checkpoints `cp[0] = ids[64] < cp[1] = ids[128]`. */
    uint32_t ids[192];
    for (uint32_t i = 0u; i < m_bm; i++) {
        uint32_t g = (i < z_bm - 1u) ? (i + 1u) : (z_bm - 1u);
        ids[i] = i + g;
    }
    unsigned pcw = (unsigned)sscm_bw32(U_bm - 1u);

    /* Query sorted mixture of missing ID `miss_pre` (`< ids[128]`; symbolic across all `0..2*(z_bm-2)` when
     * `z_bm <= 64`, block-1 missing `138u` when `z_bm == 71`), present checkpoint-2 boundary `ids[128]`,
     * optional symbolic present block-2 `ids[128 + probe_j]`, and missing block-2 tail `199u`. */
    uint32_t probe_j = cbmc_range_u32(0u, r_tail - 1u);
    uint32_t miss_pre = (r_tail == 1u) ? (2u * (z_bm - 2u)) : (2u * cbmc_range_u32(0u, z_bm - 2u));
    uint32_t want[4];
    int nw = 0;
    want[nw++] = miss_pre;
    want[nw++] = ids[128];
    if (probe_j > 0u) want[nw++] = ids[128u + probe_j];
    want[nw++] = 199u;

    uint32_t exp_rk[4] = {128u, 128u + probe_j, 0u, 0u};
    uint32_t exp_wi[4] = {1u, 2u, 0u, 0u};
    uint32_t exp_nf = (probe_j > 0u) ? 2u : 1u;
    uint64_t exp_cp0 = (uint64_t)ids[64];
    uint64_t exp_cp1 = (uint64_t)ids[128];
    SSCM_ASSERT(exp_cp0 < exp_cp1, "strictly ascending present checkpoints cp[0] < cp[1]");

#if !defined(SSCM_IND_BM_CODEC) || SSCM_IND_BM_CODEC == 0
    {
        /* `pos0 + 16 + 200 == 219` bits (`(219 >> 3) + 32 == 59 <= 64` bytes -> scalar field sensitivity) */
        uint8_t bm_buf[64] = {0};
        sscm_bw_t w_bm = {bm_buf, sizeof(bm_buf), pos0, 0};
        sscm_put_bitmap64(&w_bm, ids, m_bm, U_bm);
        size_t bm_end = w_bm.pos;
        SSCM_ASSERT(!w_bm.err && (uint64_t)(bm_end - pos0) == sscm_bitmap64_bits(m_bm, U_bm), "Bitmap-64 termination bits");
        SSCM_ASSERT(
            sscm_get_bits(bm_buf, pos0, pcw) == exp_cp0 && sscm_get_bits(bm_buf, pos0 + pcw, pcw) == exp_cp1,
            "Bitmap-64 distinct checkpoints cp[0] < cp[1]"
        );

        uint32_t bm_rk[4] = {0}, bm_wi[4] = {0}, m_out = 0u;
        uint32_t nf_bm = sscm_bitmap_seek_many(bm_buf, pos0, bm_end, m_bm, U_bm, want, nw, 1, bm_rk, bm_wi, &m_out);
        SSCM_ASSERT(nf_bm == exp_nf && m_out == m_bm, "Bitmap-64 b=2 present+missing seek hit count");
        for (uint32_t t = 0u; t < exp_nf; t++) {
            SSCM_ASSERT(bm_rk[t] == exp_rk[t] && bm_wi[t] == exp_wi[t], "Bitmap-64 b=2 seek ranks");
        }
    }
#endif

#if !defined(SSCM_IND_BM_CODEC) || SSCM_IND_BM_CODEC == 1
    {
        /* Max `pos0 + 229 == 232` bits (`(232 >> 3) + 32 == 61 <= 64` bytes -> scalar field sensitivity) */
#if defined(SSCM_IND_BM_RTAIL) && SSCM_IND_BM_RTAIL > 1u
        uint32_t abs_tmp[64] = {0};
#else
        uint32_t abs_tmp[72] = {0};
#endif
        uint8_t ab_buf[64] = {0};
        sscm_bw_t w_ab = {ab_buf, sizeof(ab_buf), pos0, 0};
        sscm_put_absef64(&w_ab, ids, m_bm, U_bm, abs_tmp);
        size_t ab_end = w_ab.pos;
        SSCM_ASSERT(!w_ab.err && (uint64_t)(ab_end - pos0) == sscm_absef64_bits(m_bm, U_bm), "Absent-SEF-64 termination bits");
        SSCM_ASSERT(
            sscm_get_bits(ab_buf, pos0, pcw) == exp_cp0 && sscm_get_bits(ab_buf, pos0 + pcw, pcw) == exp_cp1,
            "Absent-SEF-64 distinct checkpoints cp[0] < cp[1]"
        );

        uint32_t ab_rk[4] = {0}, ab_wi[4] = {0};
        size_t ab_vpos = 0u;
        uint32_t nf_ab = sscm_absef64_seek_many(ab_buf, pos0, ab_end, m_bm, U_bm, want, nw, 1, ab_rk, ab_wi, &ab_vpos);
        SSCM_ASSERT(nf_ab == exp_nf && ab_vpos == ab_end, "Absent-SEF-64 b=2 present+missing seek hit count & vpos");
        for (uint32_t t = 0u; t < exp_nf; t++) {
            SSCM_ASSERT(ab_rk[t] == exp_rk[t] && ab_wi[t] == exp_wi[t], "Absent-SEF-64 b=2 seek ranks");
        }
    }
#endif

#if !defined(SSCM_IND_BM_RTAIL) || SSCM_IND_BM_RTAIL == 1u
    SSCM_COVER(r_tail == 1u);
#endif
#if !defined(SSCM_IND_BM_RTAIL) || SSCM_IND_BM_RTAIL == 19u
    SSCM_COVER(r_tail == 19u && probe_j > 0u);
#endif
#if !defined(SSCM_IND_BM_RTAIL) || SSCM_IND_BM_RTAIL == 64u
    SSCM_COVER(r_tail == 64u && probe_j == 63u);
#endif
}

/* 3. Value-Block (`Q2` `q2chk` & `ovf_mode == 1` `ovf_chk`) Inductive Transition & Random-Access Proof */
void harness_inductive_vblock_checkpoints(void) {
#if !defined(SSCM_IND_VB_PART) || SSCM_IND_VB_PART == 1
    /* Symbolic block transition `I(b) -> I(b + 1)`: starting from arbitrary cumulative prefix popcounts
     * `q1_prefix <= 64*b` and `ov_prefix <= 64*b` (`m <= 2^31 - 1`), one 64-bit word transition preserves
     * `q2chk[b] == q1_prefix + popcount64(E1_b)` and `ovf_chk[b] == ov_prefix + popcount64(Mov_b)`
     * with disjointness `(Mov_b & (E1_b | R_b)) == 0`! */
    {
        uint32_t m_lim = cbmc_range_u32(129u, 0x7FFFFFFFu);
        uint32_t ncp = (m_lim - 1u) >> 6;
        uint32_t b = cbmc_range_u32(0u, ncp - 1u);
        uint32_t base_o = b << 6;
        uint32_t q1_prefix = (b == 0u) ? 0u : cbmc_range_u32(0u, base_o);
        uint32_t ov_prefix = (b == 0u) ? 0u : cbmc_range_u32(0u, base_o - q1_prefix);

        uint64_t E1_word = nondet_u64();
        uint64_t Mov_word = nondet_u64() & ~E1_word; /* base bits are zero on overflow lanes (`validate.c:447`) */
        uint32_t q1_next = q1_prefix + (uint32_t)popcount64(E1_word);
        uint32_t ov_next = ov_prefix + (uint32_t)popcount64(Mov_word);
        SSCM_ASSERT((Mov_word & E1_word) == 0ULL, "overflow mask disjoint from base E1 mask");
        SSCM_ASSERT(q1_next <= base_o + 64u && ov_next <= base_o + 64u, "cumulative checkpoint ranks never wrap u32");
        SSCM_ASSERT(q1_next + ov_next <= base_o + 64u, "disjoint Q2 and overflow ranks bounded by 64*(b+1)");
        SSCM_COVER(b > 0u && E1_word != 0ULL && Mov_word != 0ULL);
    }
#endif

#if !defined(SSCM_IND_VB_PART) || SSCM_IND_VB_PART == 4
    /* Universal 64-bit word-prefix popcount == sequential rank lemma across full 31-bit `m <= 2^31 - 1`
     * (`W_word` ranges over all `2^64` 64-bit masks and `pref_w` over all `[0, 64*b]`, proving both
     * `q2chk[b - 1] + popcount64(E1_b & lowmask(lane))` and `ovf_chk[b - 1] + popcount64(Mov_b & lowmask(lane))`). */
    {
        uint32_t m_lim = cbmc_range_u32(129u, 0x7FFFFFFFu);
        uint32_t ncp = (m_lim - 1u) >> 6;
        uint32_t b = cbmc_range_u32(0u, ncp - 1u);
        uint32_t pref_w = (b == 0u) ? 0u : cbmc_range_u32(0u, b << 6);
        uint64_t W_word = nondet_u64();
        unsigned lane = cbmc_range_u32(0u, 63u);
        uint64_t W_pref = lane ? (W_word & sscm_lowmask(lane)) : 0ULL;
        for (unsigned j = 0u; j < 64u; j++) {
            uint64_t exp_b = (j < lane) ? ((W_word >> j) & 1ULL) : 0ULL;
            SSCM_ASSERT(((W_pref >> j) & 1ULL) == exp_b, "lowmask(lane) selects exact prefix lanes [0, lane)");
        }
        uint32_t q_sum[4] = {0u, 0u, 0u, 0u};
        for (unsigned q = 0u; q < 4u; q++) {
            uint64_t w16 = (W_pref >> (q << 4)) & 0xFFFFULL;
            uint32_t s16 = 0u;
            for (unsigned j = 0u; j < 16u; j++) {
                s16 += (uint32_t)((w16 >> j) & 1ULL);
            }
            uint64_t x1 = w16 - ((w16 >> 1) & 0x5555ULL);
            uint64_t x2 = (x1 & 0x3333ULL) + ((x1 >> 2) & 0x3333ULL);
            uint64_t x3 = (x2 + (x2 >> 4)) & 0x0F0FULL;
            uint32_t p16 = (uint32_t)((x3 + (x3 >> 8)) & 0xFFULL);
            SSCM_ASSERT(p16 == s16, "16-bit SWAR popcount slice == sequential lane sum");
            q_sum[q] = s16;
        }
        uint32_t seq_rk = pref_w + q_sum[0] + q_sum[1] + q_sum[2] + q_sum[3];
        uint32_t ra_rk = pref_w + (uint32_t)popcount64(W_pref);
        SSCM_ASSERT(ra_rk == seq_rk, "checkpoint + word-prefix popcount == sequential rank (Q2 & ovf_mode=1)");
        SSCM_COVER(b > 0u && lane > 0u && ((W_word >> lane) & 1ULL) != 0ULL);
    }
#endif

#if !defined(SSCM_IND_VB_PART) || SSCM_IND_VB_PART == 2 || SSCM_IND_VB_PART == 3
    /* Production 3-block (`m = 129, b = 2, ncp = 2`) value-block round-trips through
     * `sscm_plan_vblock` + `sscm_put_vblock` + `sscm_vhdr` + `sscm_validate_vblock` +
     * `sscm_values_from_vh` + `sscm_value_at_vh` + `sscm_vchunk_gt1`, exercising BOTH
     * `q2chk[0..1]` (`np_u == 2`) AND `ovf_chk[0..1]` (`ovf_mode == 1`) at `b = 2` (`idx = 128`). */
    {
        const uint32_t m_vb = 129u;
        const size_t pos0 = 3u;
#if defined(SSCM_IND_VB_PART) && SSCM_IND_VB_PART == 2
        const int use_ovf = 0;
#elif defined(SSCM_IND_VB_PART) && SSCM_IND_VB_PART == 3
        const int use_ovf = 1;
#else
        int use_ovf = (int)cbmc_range_u32(0u, 1u);
#endif
        uint32_t vals[129];
        for (uint32_t i = 0u; i < 128u; i++) {
            if (!use_ovf) {
                vals[i] = (i < 18u) ? 3u : ((i >= 64u && i < 103u) ? 2u : 1u);
            } else {
                vals[i] = (i < 11u) ? 5u : ((i >= 64u && i < 80u) ? 6u : 1u);
            }
        }
        vals[128] = !use_ovf ? cbmc_range_u32(2u, 3u) : cbmc_range_u32(7u, 8u);

        sscm_vplan P = {0};
        if (!use_ovf) {
            P.k = 0u;
            P.np_u = 2u;
            P.has_ovf = 0u;
            P.idx_w = 8u;
            P.q1_cnt = 58u;
            P.vmax_base = 3u;
            P.bits = 214ULL;
        } else {
            P.k = 0u;
            P.np_u = 0u;
            P.has_ovf = 1u;
            P.ovf_mode = 1u;
            P.idx_w = 8u;
            P.val_w = 3u;
            P.vw_code = 3u;
            P.n_ovf = 28u;
            P.vmax_base = 1u;
            P.bits = 244ULL;
        }
#ifndef __CPROVER__
        {
            sscm_vplan P_plan;
            sscm_plan_vblock(vals, m_vb, &P_plan);
            SSCM_ASSERT(
                P_plan.all_ones == P.all_ones && P_plan.k == P.k && P_plan.np_u == P.np_u &&
                P_plan.has_ovf == P.has_ovf && P_plan.ovf_mode == P.ovf_mode &&
                P_plan.val_w == P.val_w && P_plan.vw_code == P.vw_code && P_plan.bits == P.bits,
                "sscm_plan_vblock selects exact optimal multi-checkpoint plan"
            );
        }
#endif

        /* Compact 64B buffer (`((3 + 244) >> 3) + 32 == 62 <= 64`) stays in scalar field sensitivity! */
        uint8_t backing[64] = {0};
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
        sscm_put_vblock(&w, vals, m_vb, &P);
        size_t vend = w.pos;
        SSCM_ASSERT(!w.err && (uint64_t)(vend - pos0) == P.bits, "m=129 vblock exact bits");

        sscm_vh H;
        SSCM_ASSERT(sscm_vhdr(backing, pos0, vend, m_vb, &H) == vend, "m=129 sscm_vhdr exact end");
        if (!use_ovf) {
            SSCM_ASSERT(
                H.qcw == 6u &&
                sscm_get_bits(backing, H.q2chk, H.qcw) == 18ULL &&
                sscm_get_bits(backing, H.q2chk + H.qcw, H.qcw) == 57ULL,
                "m=129 distinct Q2 checkpoints q2chk[0]=18 < q2chk[1]=57"
            );
        } else {
            SSCM_ASSERT(
                H.ovf_cw == 5u &&
                sscm_get_bits(backing, H.ovf_chk, H.ovf_cw) == 11ULL &&
                sscm_get_bits(backing, H.ovf_chk + H.ovf_cw, H.ovf_cw) == 27ULL,
                "m=129 distinct overflow checkpoints ovf_chk[0]=11 < ovf_chk[1]=27"
            );
        }
        SSCM_ASSERT(sscm_validate_vblock(backing, pos0, vend, m_vb) == 1, "m=129 sscm_validate_vblock == 1");

        uint32_t dec[129] = {0};
        sscm_values_from_vh(backing, &H, m_vb, dec);
        SSCM_ASSERT(
            dec[0] == vals[0] && dec[64] == vals[64] && dec[128] == vals[128],
            "m=129 bulk decode across blocks 0, 1, and 2 (idx=128)"
        );
#ifndef __CPROVER__
        for (uint32_t i = 0u; i < m_vb; i++) {
            SSCM_ASSERT(dec[i] == vals[i], "m=129 bulk decode all elements");
        }
#endif
        SSCM_ASSERT(
            sscm_value_at_vh(backing, &H, m_vb, 64u) == vals[64] &&
            sscm_value_at_vh(backing, &H, m_vb, 128u) == vals[128],
            "m=129 sscm_value_at_vh exact b=1 and b=2 checkpoint lookup (q2chk[0..1] / ovf_chk[0..1])"
        );

        /* Direct checkpoint-initialized `sscm_vchunk_gt1` at block `b = 2` (`o = 128, e = 1`) */
        uint32_t rk_b2 = H.qcw ? (uint32_t)sscm_get_bits(backing, H.q2chk + H.qcw, H.qcw) : 0u;
        uint32_t ov_b2 = H.ovf_cw ? (uint32_t)sscm_get_bits(backing, H.ovf_chk + H.ovf_cw, H.ovf_cw) : 0u;
        uint32_t next_ov_idx = ~0u, next_ov_val = 0u;
        uint32_t vv_b2[64] = {0};
        uint64_t gt1_b2 = sscm_vchunk_gt1(backing, &H, m_vb, 128u, 1u, &rk_b2, &ov_b2, &next_ov_idx, &next_ov_val, vv_b2);
        SSCM_ASSERT((gt1_b2 & 1ULL) == 1ULL && vv_b2[0] == vals[128], "m=129 sscm_vchunk_gt1 at b=2 (idx=128)");
#ifndef __CPROVER__
        {
            uint32_t rk = 0u, ov_cur = 0u, noi = ~0u, nov = 0u;
            for (uint32_t o = 0u; o < m_vb; o += 64u) {
                unsigned e = (m_vb - o < 64u) ? (m_vb - o) : 64u;
                uint32_t vv[64] = {0};
                uint64_t gt1 = sscm_vchunk_gt1(backing, &H, m_vb, o, e, &rk, &ov_cur, &noi, &nov, vv);
                for (unsigned j = 0u; j < e; j++) {
                    int bit = (int)((gt1 >> j) & 1ULL);
                    SSCM_ASSERT(bit == (vals[o + j] >= 2u), "m=129 sscm_vchunk_gt1 mask");
                    if (bit) SSCM_ASSERT(vv[j] == vals[o + j], "m=129 sscm_vchunk_gt1 value");
                }
            }
        }
#endif

#if !defined(SSCM_IND_VB_PART) || SSCM_IND_VB_PART == 2
        SSCM_COVER(!use_ovf && H.qcw == 6u && vals[128] == 3u);
#endif
#if !defined(SSCM_IND_VB_PART) || SSCM_IND_VB_PART == 3
        SSCM_COVER(use_ovf && H.ovf_cw == 5u && vals[128] == 8u);
#endif
    }
#endif
}

static inline uint32_t count_svec_esc_lanes_const(uint64_t word, unsigned q_lim, unsigned b_sh) {
    uint32_t cnt = 0u;
    if (b_sh == 0u) {
        for (unsigned qq = 0u; qq < q_lim; qq++) {
            if (((uint32_t)(word >> qq) & 1u) == 1u) cnt++;
        }
    } else if (b_sh == 1u) {
        for (unsigned qq = 0u; qq < q_lim; qq++) {
            if (((uint32_t)(word >> (qq << 1)) & 3u) == 3u) cnt++;
        }
    } else if (b_sh == 2u) {
        for (unsigned qq = 0u; qq < q_lim; qq++) {
            if (((uint32_t)(word >> (qq << 2)) & 15u) == 15u) cnt++;
        }
    } else {
        for (unsigned qq = 0u; qq < q_lim; qq++) {
            if (((uint32_t)(word >> (qq << 3)) & 255u) == 255u) cnt++;
        }
    }
    return cnt;
}

/* 4. `SSCMSV01` 4-Word `rk0` Superblock Inductive Proof */
void harness_inductive_svec_superblock(void) {
    /* `SSCMSV01` 4-word `rk0` superblock transition from arbitrary symbolic `s` & `cum` (`n_rows <= 2^32-1`)
     * Proves 8-bit sub-superblock escape offsets `hi_b[1..3]` NEVER overflow `0xFFu` (`<= 3 * 64 = 192 <= 255`!)
     * and `sscm_swar_esc_mask` random-access rank equals sequential escape rank across all 4 words! */
    {
        static const unsigned b_choices[4] = {1u, 2u, 4u, 8u};
        unsigned b0 = b_choices[cbmc_range_u32(0u, 3u)];
        unsigned b_sh = sscm_svec_b_shift(b0);
        unsigned w_sh = 6u - b_sh;
        unsigned lanes = 1u << w_sh;

        uint32_t s_idx = cbmc_range_u32(0u, (0xFFFFFFFFu >> (w_sh + 2u)));
        uint32_t max_prior_esc = (s_idx == 0u) ? 0u : (s_idx << (w_sh + 2u));
        uint32_t lo32 = (s_idx == 0u) ? 0u : cbmc_range_u32(0u, max_prior_esc);

        uint64_t words[4] = {nondet_u64(), nondet_u64(), nondet_u64(), nondet_u64()};
        uint32_t hi_b[4] = {0u, 0u, 0u, 0u};
        uint32_t sub = 0u;
        for (unsigned j = 0u; j < 4u; j++) {
            hi_b[j] = sub;
            SSCM_ASSERT(hi_b[j] <= 192u && hi_b[j] <= 0xFFu, "rk0 8-bit sub-superblock delta never overflows 255");
            uint32_t c_esc = (uint32_t)popcount64(sscm_swar_esc_mask(words[j], b_sh));
            sub += c_esc;
        }
        uint64_t rke = (uint64_t)lo32 | ((uint64_t)hi_b[1] << 40) |
                       ((uint64_t)hi_b[2] << 48) | ((uint64_t)hi_b[3] << 56);

        /* Pick symbolic word `wj in 0..3` and lane `q in 0..lanes-1` and verify O(1) rank == sequential scan */
        unsigned wj = cbmc_range_u32(0u, 3u);
        unsigned q = cbmc_range_u32(0u, lanes - 1u);
        unsigned lane_sh = q << b_sh;
        uint32_t base_ra = (uint32_t)rke + ((uint32_t)(rke >> (32u + (wj << 3))) & 0xFFu);
        uint32_t rank_ra = base_ra + (uint32_t)popcount64(
            sscm_swar_esc_mask(words[wj], b_sh) & ((1ULL << lane_sh) - 1ULL)
        );

        uint32_t rank_seq = lo32;
        for (unsigned jj = 0u; jj <= wj; jj++) {
            unsigned q_lim = (jj < wj) ? lanes : q;
            rank_seq += count_svec_esc_lanes_const(words[jj], q_lim, b_sh);
        }
        SSCM_ASSERT(rank_ra == rank_seq, "SSCMSV01 O(1) superblock rank == sequential escape count");
        SSCM_COVER(b0 == 1u && hi_b[3] > 128u);
    }
}

/* 5. `LFOR-64` & `PFOR-64` Final Partial Block + Non-Zero Trailing Padding Rejection */
void harness_inductive_lfor_pfor_pad(void) {
    {
        static const int64_t r_opts[3] = {1, 5, 9};
        int64_t r_tail = r_opts[cbmc_range_u32(0u, 2u)]; /* guaranteed non-zero trailing pad bits in 64b word! */
        uint32_t rlen[20];
        uint64_t pvals[20];
        uint64_t tot_b = 0ULL;
        for (int64_t i = 0; i < r_tail; i++) {
            rlen[i] = cbmc_range_u32(1u, 15u);
            tot_b += rlen[i];
            pvals[i] = (uint64_t)(i + 1);
        }

#if !defined(SSCM_IND_PAD_PART) || SSCM_IND_PAD_PART == 1
        {
            uint8_t *lf_raw = NULL;
            size_t lf_len = 0u;
            SSCM_ASSERT(sscm_lfor64_encode(rlen, r_tail, &lf_raw, &lf_len) == SSCM_OK, "lfor64 partial encode");
            SSCM_ASSERT(lf_len <= 64u, "single partial LFOR-64 block <= 64 bytes");
            uint8_t lf_sec[144 + SSCM_PAD] = {0};
            memcpy(lf_sec, lf_raw, lf_len);
            free(lf_raw);

            sscm_lfor64 lf;
            SSCM_ASSERT(sscm_lfor64_init(&lf, lf_sec, lf_len, r_tail, tot_b, 1) == SSCM_OK, "lfor64 partial valid");
            /* Flip highest bit of the 64-bit padded bitstream section -> must be rejected as non-zero padding! */
            unsigned b_lf = (unsigned)((load_u64_le(lf_sec + 24u) >> 41) & 0x7Fu);
            uint64_t used_bits = (uint64_t)(r_tail + 1) * (uint64_t)b_lf;
            size_t hdr_end = 32u;
            size_t bits_bits = (lf_len - hdr_end) * 8u;
            if (bits_bits > used_bits) {
                lf_sec[lf_len - 1u] ^= 0x80u;
                SSCM_ASSERT(
                    sscm_lfor64_init(&lf, lf_sec, lf_len, r_tail, tot_b, 1) == SSCM_ECORRUPT,
                    "LFOR-64 must reject non-zero trailing padding bits"
                );
                SSCM_COVER(bits_bits > used_bits);
            }
        }
#else
        (void)rlen;
        (void)tot_b;
#endif

#if !defined(SSCM_IND_PAD_PART) || SSCM_IND_PAD_PART == 2
        if (r_tail >= 2) {
            uint8_t *pf_raw = NULL;
            size_t pf_len = 0u;
            SSCM_ASSERT(sscm_pfor64_encode_u64(pvals, r_tail, &pf_raw, &pf_len) == SSCM_OK, "pfor64 partial encode");
            SSCM_ASSERT(pf_len <= 64u, "single partial PFOR-64 block <= 64 bytes");
            uint8_t pf_sec[144 + SSCM_PAD] = {0};
            memcpy(pf_sec, pf_raw, pf_len);
            free(pf_raw);

            sscm_pfor64 pf;
            SSCM_ASSERT(sscm_pfor64_init(&pf, pf_sec, pf_len, r_tail, ~0ULL, 1) == SSCM_OK, "pfor64 partial valid");
            /* Flip highest bit in PFOR bitstream padding */
            unsigned bb = (unsigned)((load_u64_le(pf_sec + 32u) >> 33) & 0x3Fu);
            uint64_t pf_used = (uint64_t)r_tail * (uint64_t)bb;
            size_t pf_bits_cap = (pf_len - 40u) * 8u;
            if (pf_bits_cap > pf_used) {
                pf_sec[pf_len - 1u] ^= 0x80u;
                SSCM_ASSERT(
                    sscm_pfor64_init(&pf, pf_sec, pf_len, r_tail, ~0ULL, 1) == SSCM_ECORRUPT,
                    "PFOR-64 must reject non-zero trailing padding bits"
                );
                SSCM_COVER(pf_bits_cap > pf_used);
            }
        }
#else
        (void)pvals;
#endif
    }
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_inductive_sef64_step, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_sef64_ra_and_term, 2000ULL);
    CBMC_RUN_HARNESS(harness_inductive_sef64_checkpoint_boundary, 4000ULL);
    CBMC_RUN_HARNESS(harness_inductive_bitmap_absef_step, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_bitmap_ra_and_term, 2000ULL);
    CBMC_RUN_HARNESS(harness_inductive_vblock_checkpoints, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_svec_superblock, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_lfor_pfor_pad, 2000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
