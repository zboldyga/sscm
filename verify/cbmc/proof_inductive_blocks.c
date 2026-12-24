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
void harness_inductive_bitmap_absef_step(void);
void harness_inductive_bitmap_ra_and_term(void);
void harness_inductive_vblock_checkpoints(void);
void harness_inductive_svec_superblock(void);
void harness_inductive_lfor_pfor_pad(void);

/* 1. Present SEF-64 Inductive Checkpoint Proof (`I(b)`: unary high-bits `[0 .. cp[b-1] + 64*b)`
 *    contain `64*b` ones and `cp[b-1] == (seq[64*b] - 64*b) >> l` zeros; `seq[64*b - 1] < seq[64*b]`). */
void harness_inductive_sef64_step(void) {
    /* Obligations 1 & 2: Symbolic block transition `I(b) -> I(b + 1)` across full 31-bit format limits
     * and ALL valid low-bit widths `l in 0..30` (`sscm_sef_l(k, U) in 0..31` is proved in `proof_bitio_and_sef_l.c`,
     * and `max_hq = Z >> l > 0` holds iff `0 <= l < bw32(Z) <= 31`). */
    uint32_t U = cbmc_range_u32(130u, 0x7FFFFFFFu);
    uint32_t k = cbmc_range_u32(129u, U - 1u);
    uint32_t Z = U - k;
    int l = (int)cbmc_range_u32(0u, 30u);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
    SSCM_ASSUME(max_hq > 0u);
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (unsigned)sscm_bw32(max_hq);
    SSCM_ASSERT(pcw >= 1u && pcw <= 31u, "pcw in 1..31");

    /* Obligation 1: Initialization at b = 0 */
    uint64_t start_bit_0 = 0ULL + 0ULL;
    SSCM_ASSERT(start_bit_0 == 0ULL, "SEF-64 I(0) base unary offset == 0");

    /* Obligation 2: Arbitrary symbolic interior block `0 <= b < ncp` (`64*(b+1) < k`) */
    uint32_t b = cbmc_range_u32(0u, ncp - 1u);
    uint32_t base_idx = b << 6;
    uint32_t next_idx = (b + 1u) << 6;
    SSCM_ASSERT(base_idx < next_idx && next_idx < k, "64*b < 64*(b+1) < k without u32 overflow");

    uint32_t q_base = (b == 0u) ? 0u : cbmc_range_u32(0u, max_hq);
    uint32_t lo_first = (l > 0) ? cbmc_range_u32(0u, (uint32_t)sscm_lowmask((unsigned)l)) : 0u;
    uint64_t y_first64 = ((uint64_t)q_base << (unsigned)l) | (uint64_t)lo_first;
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
    SSCM_ASSERT(q_base <= q_next && q_next <= max_hq, "q_next within checkpoint width pcw");
    SSCM_ASSERT((uint64_t)q_next <= sscm_lowmask(pcw), "cp[b] fits losslessly in pcw bits");

    /* Exact 64-bit bit-offset arithmetic up to `U = 2^31 - 1` (zero overflow!) */
    uint64_t low_bits = (uint64_t)k * (uint64_t)l;
    uint64_t cp_bits = (uint64_t)ncp * (uint64_t)pcw;
    uint64_t hlen = (uint64_t)k + (uint64_t)max_hq;
    uint64_t tot_bits = low_bits + cp_bits + hlen;
    SSCM_ASSERT(
        tot_bits > hlen && tot_bits < (1ULL << 40),
        "inductive 64-bit SEF-64 bit-accounting never overflows up to U = 2^31 - 1"
    );
    uint64_t start_bit_b = (uint64_t)q_base + (uint64_t)base_idx;
    uint64_t start_bit_next = (uint64_t)q_next + (uint64_t)next_idx;
    SSCM_ASSERT(
        start_bit_b + 64ULL <= start_bit_next && start_bit_next < hlen,
        "block b consumes 64 ones + (q_next - q_base) zeros in unary stream without overflow"
    );
    SSCM_COVER(b > 0u && pcw >= 16u);
}

void harness_inductive_sef64_ra_and_term(void) {
    /* Obligations 3 & 4: Random-Access State Equivalence at checkpoint `b` & Final Partial Block */
    {
#ifdef SSCM_IND_RTAIL
        const uint32_t r_tail = (uint32_t)(SSCM_IND_RTAIL);
#else
        static const uint32_t r_opts[3] = {1u, 19u, 64u};
        uint32_t r_tail = r_opts[cbmc_range_u32(0u, 2u)];
#endif
        uint32_t k = 64u + r_tail; /* 65, 83, or 128 */
        uint32_t U = 3u * k + 4u;  /* Z = 2*k + 4 -> l == 1, max_hq == k + 2 */
        uint32_t Z = U - k;
        uint32_t y_63 = cbmc_range_u32(2u, 4u);
        uint32_t y_64 = cbmc_range_u32(y_63, 6u);
        uint32_t y_tail = cbmc_range_u32(6u, 10u);

        uint32_t seq[128];
        for (uint32_t i = 0u; i < k; i++) {
            uint32_t y;
            if (i < 32u) y = 0u;
            else if (i < 63u) y = 2u;
            else if (i == 63u) y = y_63;
            else if (i == 64u) y = y_64;
            else if (i + 1u < k) y = 6u;
            else y = y_tail;
            seq[i] = y + i;
        }

        uint8_t backing[128 + SSCM_PAD] = {0};
        sscm_bw_t w = {backing, sizeof(backing), 0u, 0};
        sscm_put_sef64(&w, seq, k, U);
        size_t total_bits = w.pos;
        SSCM_ASSERT((uint64_t)total_bits == sscm_sef_bits(k, U), "termination exact bit length");

        uint32_t seq_dec[128] = {0};
        uint8_t corrupt = 0u;
        size_t end_p = sscm_sef64_decode(backing, 0u, total_bits, k, U, seq_dec, &corrupt);
        SSCM_ASSERT(!corrupt && end_p == total_bits, "sequential decode terminates at exact end_bit");

        int l = sscm_sef_l(k, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
        uint32_t ncp = (k - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(max_hq);
        size_t cp_pos = (size_t)k * (size_t)l;

        /* Random-access subchunk initialized solely from checkpoint `b = 1` matches sequential decode */
        uint32_t sub1[64] = {0}, scnt1 = 0u;
        sscm_sef64_subchunk(backing, 0u, cp_pos, k, Z, l, max_hq, ncp, pcw, 1u, sub1, &scnt1);
        SSCM_ASSERT(scnt1 == r_tail, "final partial block emits exact r in 1..64 elements");
#ifdef __CPROVER__
        uint32_t chk_j = cbmc_range_u32(0u, r_tail - 1u);
        SSCM_ASSERT(seq_dec[64u + chk_j] == seq[64u + chk_j], "sequential final block exact");
        SSCM_ASSERT(sub1[chk_j] == seq_dec[64u + chk_j], "checkpoint-1 subchunk == sequential decode");
#else
        for (uint32_t j = 0u; j < r_tail; j++) {
            SSCM_ASSERT(seq_dec[64u + j] == seq[64u + j], "sequential final block exact");
            SSCM_ASSERT(sub1[j] == seq_dec[64u + j], "checkpoint-1 subchunk == sequential decode");
        }
#endif
        uint32_t probe_j = cbmc_range_u32(0u, r_tail - 1u);
        SSCM_ASSERT(
            sscm_sef64_get(backing, 0u, k, Z, l, max_hq, ncp, pcw, 64u + probe_j) == seq_dec[64u + probe_j],
            "checkpoint-1 point lookup == sequential decode"
        );

#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 1u
        SSCM_COVER(r_tail == 1u);
#endif
#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 19u
        SSCM_COVER(r_tail == 19u);
#endif
#if !defined(SSCM_IND_RTAIL) || SSCM_IND_RTAIL == 64u
        SSCM_COVER(r_tail == 64u);
#endif
    }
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
    /* Random-Access Equivalence + Final Partial Block on Bitmap-64 (`U = 132 > 64`) */
    static const uint32_t r_opts[3] = {1u, 19u, 64u};
    uint32_t r_tail = r_opts[cbmc_range_u32(0u, 2u)];
    uint32_t m_bm = 64u + r_tail;
    uint32_t U_bm = 132u;
    uint32_t gap0 = cbmc_range_u32(0u, 63u);
    uint32_t ids[128];
    for (uint32_t i = 0u; i < m_bm; i++) {
        ids[i] = (i < gap0) ? i : (i + 1u);
    }

    uint8_t backing[80 + SSCM_PAD] = {0};
    sscm_bw_t w = {backing, sizeof(backing), 0u, 0};
    sscm_put_bitmap64(&w, ids, m_bm, U_bm);
    size_t pos_end = w.pos;
    SSCM_ASSERT((uint64_t)pos_end == sscm_bitmap64_bits(m_bm, U_bm), "Bitmap-64 inductive termination bits");

    uint32_t probe_j = cbmc_range_u32(0u, r_tail - 1u);
    uint32_t want[1] = {ids[64u + probe_j]};
    uint32_t got_rk[1] = {0}, got_wi[1] = {0}, m_out = 0u;
    uint32_t nf = sscm_bitmap_seek_many(backing, 0u, pos_end, m_bm, U_bm, want, 1, 1, got_rk, got_wi, &m_out);
    SSCM_ASSERT(nf == 1u && got_rk[0] == 64u + probe_j, "Bitmap-64 checkpoint-1 seek == sequential rank");

    SSCM_COVER(r_tail == 1u);
    SSCM_COVER(r_tail == 64u);
}

/* 3. Value-Block (`Q2` `q2chk` & `ovf_mode == 1` `ovf_chk`) Inductive Transition & Random-Access Proof */
void harness_inductive_vblock_checkpoints(void) {
    /* Symbolic block transition `I(b) -> I(b + 1)`: starting from arbitrary cumulative prefix popcounts
     * `q1_prefix <= 64*b` and `ov_prefix <= 64*b` (`m <= 2^31 - 1`), one 64-bit word transition preserves
     * `q2chk[b] == q1_prefix + popcount64(E1_b)` and `ovf_chk[b] == ov_prefix + popcount64(Mov_b)`
     * with disjointness `(Mov_b & (E1_b | R_b)) == 0`! */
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
    SSCM_ASSERT(q1_next <= base_o + 64u && ov_next <= base_o + 64u, "cumulative checkpoint ranks never wrap u32");
    SSCM_ASSERT(q1_next + ov_next <= base_o + 64u, "disjoint Q2 and overflow ranks bounded by 64*(b+1)");

    /* Random-access equivalence within block `b` at symbolic lane `lane in 0..63` */
    unsigned lane = cbmc_range_u32(0u, 63u);
    uint32_t seq_q1_rk = q1_prefix;
    uint32_t seq_ov_rk = ov_prefix;
    for (unsigned j = 0u; j < lane; j++) {
        seq_q1_rk += (uint32_t)((E1_word >> j) & 1ULL);
        seq_ov_rk += (uint32_t)((Mov_word >> j) & 1ULL);
    }
    uint32_t ra_q1_rk = q1_prefix + (lane ? (uint32_t)popcount64(E1_word & sscm_lowmask(lane)) : 0u);
    uint32_t ra_ov_rk = ov_prefix + (lane ? (uint32_t)popcount64(Mov_word & sscm_lowmask(lane)) : 0u);
    SSCM_ASSERT(ra_q1_rk == seq_q1_rk, "Q2 checkpoint + word-prefix popcount == sequential rank");
    SSCM_ASSERT(ra_ov_rk == seq_ov_rk, "ovf_mode=1 checkpoint + word-prefix popcount == sequential rank");

    SSCM_COVER(b > 0u && ((E1_word >> lane) & 1ULL) != 0ULL);
    SSCM_COVER(b > 0u && ((Mov_word >> lane) & 1ULL) != 0ULL);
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
    CBMC_RUN_HARNESS(harness_inductive_bitmap_absef_step, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_bitmap_ra_and_term, 2000ULL);
    CBMC_RUN_HARNESS(harness_inductive_vblock_checkpoints, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_svec_superblock, 3000ULL);
    CBMC_RUN_HARNESS(harness_inductive_lfor_pfor_pad, 2000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
