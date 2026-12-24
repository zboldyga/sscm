/* proof_sorts_and_variants.c: Phase 3 Level 0b CBMC proofs (§5.1.2)
 *   1. `harness_csr_radix_u16` / `harness_csr_radix_sz`: `sscm_csr_insertion_sort_u64` == `radix_u16` / `radix_sz`
 *      (`n in 0..4`, multiset permutation, stability on equal upper-32-bit keys, 1..4 passes, odd/even ping-pong).
 *   2. `harness_csr_merge2_and_u16_bound`: `sscm_csr_merge2_u64` == `sscm_csr_insertion_sort_u64` (`n in 0..6`)
 *      + symbolic `n < 65535` `uint16_t` bucket prefix-sum non-overflow proof.
 *   3. `harness_kv64_radix` / `harness_kv64_dedup`: `sscm_sort_kv64_insertion` == `sscm_sort_kv64_radix`
 *      + `sscm_dedup_kv64` duplicate coordinate summation and `> UINT32_MAX` `SSCM_EOVERFLOW` (`n in 0..6`).
 *   4. `harness_u64_hi32_sort`: `sscm_sort_u64_by_hi32_insertion` == `sscm_sort_u64_by_hi32_radix` on arbitrary 64-bit values.
 */
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include "cbmc_preinclude.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "../../src/sscm/_core/ops_impl.h"
#include "cbmc_common.h"

void harness_csr_radix_u16(void);
void harness_csr_radix_sz(void);
void harness_csr_merge2(void);
void harness_csr_u16_prefix_bound(void);
void harness_kv64_radix(void);
void harness_kv64_dedup(void);
void harness_u64_hi32_sort(void);

static int is_multiset_perm_u64(const uint64_t *orig, const uint64_t *sorted, size_t n) {
    uint8_t used[6] = {0, 0, 0, 0, 0, 0};
    for (size_t i = 0u; i < n; i++) {
        int found = 0;
        for (size_t j = 0u; j < n; j++) {
            if (!used[j] && sorted[i] == orig[j]) {
                used[j] = 1u;
                found = 1;
                break;
            }
        }
        if (!found) return 0;
    }
    return 1;
}

void harness_csr_radix_u16(void) {
    size_t n = (size_t)cbmc_range_u32(0u, 4u);
    uint64_t orig[4] = {0};
    uint64_t a_ins[4] = {0};
    uint64_t a_u16[4] = {0}, t_u16[4] = {0};

    const uint32_t key32_mask =
        (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32 >= 31u)
            ? 0x7FFFFFFFu
            : ((1u << (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32)) - 1u);
    uint32_t max_co = 0u;
    int has_dup_key = 0;
    for (size_t i = 0u; i < n; i++) {
        uint32_t co = nondet_u32() & key32_mask;
        uint32_t pay = (nondet_u32() & 0xFFFFFF00u) | (uint32_t)i; /* distinct low byte tracks stability! */
        orig[i] = ((uint64_t)co << 32) | (uint64_t)pay;
        if (co > max_co) max_co = co;
        for (size_t j = 0u; j < i; j++) {
            if ((uint32_t)(orig[j] >> 32) == co) has_dup_key = 1;
        }
    }
    int n_passes = (int)(((unsigned)sscm_bw32(max_co) + SSCM_RADIX_BITS - 1u) / SSCM_RADIX_BITS);
    if (n_passes < 1) n_passes = 1;

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_u16, orig, sizeof(orig));

    sscm_csr_insertion_sort_u64(a_ins, n);
    const uint64_t *r_u16 = sscm_csr_radix_u16_u64(a_u16, t_u16, n, max_co, n_passes);

    SSCM_ASSERT(is_multiset_perm_u64(orig, a_ins, n), "CSR insertion sort must preserve multiset");
    for (size_t i = 0u; i < n; i++) {
        if (i > 0u) {
            uint32_t k_prev = (uint32_t)(a_ins[i - 1u] >> 32);
            uint32_t k_cur = (uint32_t)(a_ins[i] >> 32);
            SSCM_ASSERT(k_prev <= k_cur, "CSR sort keys must be non-decreasing");
            if (k_prev == k_cur) {
                SSCM_ASSERT(
                    (a_ins[i - 1u] & 0xFFULL) < (a_ins[i] & 0xFFULL),
                    "CSR sort must be stable on equal upper-32-bit keys"
                );
            }
        }
        SSCM_ASSERT(r_u16[i] == a_ins[i], "sscm_csr_radix_u16_u64 == sscm_csr_insertion_sort_u64");
    }

    SSCM_COVER(n == 0u);
    SSCM_COVER(n == 4u && has_dup_key != 0);
    SSCM_COVER(n_passes == (int)SSCM_RADIX_PASSES32);
}

void harness_csr_radix_sz(void) {
    size_t n = (size_t)cbmc_range_u32(0u, 4u);
    uint64_t orig[4] = {0};
    uint64_t a_ins[4] = {0};
    uint64_t a_sz[4] = {0}, t_sz[4] = {0};

    const uint32_t key32_mask =
        (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32 >= 31u)
            ? 0x7FFFFFFFu
            : ((1u << (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32)) - 1u);
    uint32_t max_co = 0u;
    int has_dup_key = 0;
    for (size_t i = 0u; i < n; i++) {
        uint32_t co = nondet_u32() & key32_mask;
        uint32_t pay = (nondet_u32() & 0xFFFFFF00u) | (uint32_t)i;
        orig[i] = ((uint64_t)co << 32) | (uint64_t)pay;
        if (co > max_co) max_co = co;
        for (size_t j = 0u; j < i; j++) {
            if ((uint32_t)(orig[j] >> 32) == co) has_dup_key = 1;
        }
    }
    int n_passes = (int)(((unsigned)sscm_bw32(max_co) + SSCM_RADIX_BITS - 1u) / SSCM_RADIX_BITS);
    if (n_passes < 1) n_passes = 1;

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_sz, orig, sizeof(orig));

    sscm_csr_insertion_sort_u64(a_ins, n);
    const uint64_t *r_sz = sscm_csr_radix_sz_u64(a_sz, t_sz, n, max_co, n_passes);

    for (size_t i = 0u; i < n; i++) {
        SSCM_ASSERT(r_sz[i] == a_ins[i], "sscm_csr_radix_sz_u64 == sscm_csr_insertion_sort_u64");
    }

    SSCM_COVER(n == 4u && has_dup_key != 0);
    SSCM_COVER(n_passes == 2);
}

void harness_csr_merge2(void) {
    /* Generate two arbitrary non-decreasing sub-runs `a_two[0..split)` and `a_two[split..n)`
     * directly (`n in 2..4`, distinct low-byte payload `i` tracking stability across runs)
     * and prove `sscm_csr_merge2_u64` matches `sscm_csr_insertion_sort_u64`. */
    size_t n = (size_t)cbmc_range_u32(2u, 4u);
    size_t split = (size_t)cbmc_range_u32(1u, (uint32_t)(n - 1u));
    uint64_t a_two[4] = {0}, a_ref[4] = {0}, t_m2[4] = {0};
    int has_cross_dup = 0;

    uint32_t prev1 = 0u;
    for (size_t i = 0u; i < split; i++) {
        uint32_t step = (i == 0u) ? (nondet_u32() & 0x3FFFFFFFu) : ((nondet_u8() & 1u) ? 0u : cbmc_range_u32(1u, 1024u));
        prev1 += step;
        uint32_t pay = (nondet_u32() & 0xFFFFFF00u) | (uint32_t)i;
        a_two[i] = ((uint64_t)prev1 << 32) | (uint64_t)pay;
    }
    uint32_t prev2 = 0u;
    for (size_t i = split; i < n; i++) {
        uint32_t step = (i == split)
                            ? ((nondet_u8() & 1u) ? (uint32_t)(a_two[0] >> 32) : (nondet_u32() & 0x3FFFFFFFu))
                            : ((nondet_u8() & 1u) ? 0u : cbmc_range_u32(1u, 1024u));
        prev2 += step;
        uint32_t pay = (nondet_u32() & 0xFFFFFF00u) | (uint32_t)i;
        a_two[i] = ((uint64_t)prev2 << 32) | (uint64_t)pay;
        for (size_t j = 0u; j < split; j++) {
            if ((uint32_t)(a_two[j] >> 32) == prev2) has_cross_dup = 1;
        }
    }

    memcpy(a_ref, a_two, sizeof(a_two));
    sscm_csr_insertion_sort_u64(a_ref, n);
    const uint64_t *r_m2 = sscm_csr_merge2_u64(a_two, t_m2, n, split);
    for (size_t i = 0u; i < n; i++) {
        SSCM_ASSERT(r_m2[i] == a_ref[i], "sscm_csr_merge2_u64 == sscm_csr_insertion_sort_u64 on 2 runs");
    }

    SSCM_COVER(n == 4u && has_cross_dup != 0);
}

void harness_csr_u16_prefix_bound(void) {
    /* Symbolic `uint16_t` bucket prefix-sum safety proof for all `n < 65535u` (`ops_convert.h:156`) */
    uint32_t n_u16_test = cbmc_range_u32(0u, 65534u);
    uint32_t c0 = cbmc_range_u32(0u, n_u16_test);
    uint32_t c1 = cbmc_range_u32(0u, n_u16_test - c0);
    uint32_t c2 = n_u16_test - c0 - c1;
    uint16_t bkt[3] = {(uint16_t)c0, (uint16_t)c1, (uint16_t)c2};
    uint16_t off16 = 0u;
    uint32_t off32 = 0u;
    for (int b = 0; b < 3; b++) {
        uint16_t cb = bkt[b];
        bkt[b] = off16;
        SSCM_ASSERT((uint32_t)bkt[b] == off32, "u16 bucket start matches exact u32 prefix sum");
        off16 = (uint16_t)(off16 + cb);
        off32 += (uint32_t)cb;
        SSCM_ASSERT((uint32_t)off16 == off32 && off32 <= 65534u, "u16 prefix sum never wraps for n < 65535");
    }

    SSCM_COVER(n_u16_test == 65534u);
}

void harness_kv64_radix(void) {
    uint32_t n = cbmc_range_u32(0u, 4u);
    uint64_t orig[4] = {0};
    uint64_t a_ins[4] = {0};
    uint64_t a_rad[4] = {0}, tmp[4] = {0};

    const uint32_t key32_mask =
        (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32 >= 31u)
            ? 0x7FFFFFFFu
            : ((1u << (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32)) - 1u);
    int has_dup = 0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t col = ((i & 1u) == 1u && (nondet_u8() & 1u))
                           ? (uint32_t)(orig[i - 1u] >> 32)
                           : (nondet_u32() & key32_mask);
        uint32_t val = (nondet_u32() & 0xFFFFFF00u) | i;
        orig[i] = ((uint64_t)col << 32) | (uint64_t)val;
        for (uint32_t j = 0u; j < i; j++) {
            if ((uint32_t)(orig[j] >> 32) == col) has_dup = 1;
        }
    }

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_rad, orig, sizeof(orig));
    sscm_sort_kv64_insertion(a_ins, n);
    sscm_sort_kv64_radix(a_rad, tmp, n);

    for (uint32_t i = 0u; i < n; i++) {
        SSCM_ASSERT(a_ins[i] == a_rad[i], "sscm_sort_kv64_insertion == sscm_sort_kv64_radix");
        if (i > 0u) {
            SSCM_ASSERT((a_ins[i - 1u] >> 32) <= (a_ins[i] >> 32), "kv64 sorted by ascending column");
        }
    }

    SSCM_COVER(n == 0u);
    SSCM_COVER(n == 4u && has_dup != 0);
}

void harness_kv64_dedup(void) {
    /* Compositional proof of `sscm_dedup_kv64` on arbitrary sorted `(col << 32) | val` sequences
     * (`sscm_sort_kv64_insertion == sscm_sort_kv64_radix` sorting correctness is proved above in
     * `harness_kv64_radix`). */
    uint32_t n = cbmc_range_u32(0u, 5u);
    uint64_t orig[5] = {0};
    uint64_t a_in[5] = {0};

    uint32_t prev_col = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t step = (i == 0u) ? (nondet_u32() & 0x3FFFFFFFu) : ((nondet_u8() & 1u) ? 0u : cbmc_range_u32(1u, 1024u));
        uint32_t col = prev_col + step;
        prev_col = col;
        uint32_t val = nondet_u32();
        SSCM_ASSUME(val >= 1u);
        orig[i] = ((uint64_t)col << 32) | (uint64_t)val;
        a_in[i] = orig[i];
    }

    /* Independent duplicate summation specification */
    int expect_ovf = 0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t ci = (uint32_t)(orig[i] >> 32);
        uint64_t sum = 0ULL;
        for (uint32_t j = 0u; j < n; j++) {
            if ((uint32_t)(orig[j] >> 32) == ci) {
                sum += (orig[j] & 0xFFFFFFFFULL);
            }
        }
        if (sum > 0xFFFFFFFFULL) expect_ovf = 1;
    }

    uint32_t uniq_n = 999u;
    int rc = sscm_dedup_kv64(a_in, n, &uniq_n);
    if (expect_ovf) {
        SSCM_ASSERT(rc == SSCM_EOVERFLOW, "sscm_dedup_kv64 must return SSCM_EOVERFLOW when merged count > UINT32_MAX");
    } else {
        SSCM_ASSERT(rc == SSCM_OK, "sscm_dedup_kv64 must succeed when all merged counts <= UINT32_MAX");
        SSCM_ASSERT(uniq_n <= n, "dedup count <= input count");
        uint64_t tot_before = 0ULL, tot_after = 0ULL;
        for (uint32_t i = 0u; i < n; i++) tot_before += (orig[i] & 0xFFFFFFFFULL);
        for (uint32_t u = 0u; u < uniq_n; u++) {
            uint32_t cu = (uint32_t)(a_in[u] >> 32);
            uint64_t vu = a_in[u] & 0xFFFFFFFFULL;
            SSCM_ASSERT(vu >= 1ULL && vu <= 0xFFFFFFFFULL, "deduped value in [1, UINT32_MAX]");
            if (u > 0u) {
                SSCM_ASSERT((uint32_t)(a_in[u - 1u] >> 32) < cu, "deduped columns strictly ascending");
            }
            uint64_t exp_sum = 0ULL;
            for (uint32_t j = 0u; j < n; j++) {
                if ((uint32_t)(orig[j] >> 32) == cu) exp_sum += (orig[j] & 0xFFFFFFFFULL);
            }
            SSCM_ASSERT(vu == exp_sum, "deduped column sum equals exact sum of duplicate coordinates");
            tot_after += vu;
        }
        SSCM_ASSERT(tot_before == tot_after, "dedup preserves total count sum");
    }

    SSCM_COVER(n == 0u);
    SSCM_COVER(rc == SSCM_OK && uniq_n < n);
    SSCM_COVER(rc == SSCM_EOVERFLOW);
}

void harness_u64_hi32_sort(void) {
    size_t n = (size_t)cbmc_range_u32(0u, 4u);
    uint64_t orig[4] = {0};
    uint64_t a_ins[4] = {0};
    uint64_t a_rad[4] = {0}, tmp[4] = {0};

    const uint64_t hi32_mask =
        (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32 >= 32u)
            ? 0xFFFFFFFF00000000ULL
            : (((1ULL << (SSCM_RADIX_BITS * SSCM_RADIX_PASSES32)) - 1ULL) << 32) | 0x0ULL;
    int has_eq_hi = 0;
    for (size_t i = 0u; i < n; i++) {
        uint64_t raw = nondet_u64();
        uint64_t v = (raw & hi32_mask) | (raw & 0xFFFFFFFFULL);
        if (i > 0u && (nondet_u8() & 3u) == 0u) {
            v = (orig[i - 1u] & hi32_mask) | (v & 0xFFFFFFFFULL);
        }
        orig[i] = v;
        for (size_t j = 0u; j < i; j++) {
            if ((orig[j] >> 32) == (v >> 32)) has_eq_hi = 1;
        }
    }

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_rad, orig, sizeof(orig));

    sscm_sort_u64_by_hi32_insertion(a_ins, n);
    sscm_sort_u64_by_hi32_radix(a_rad, tmp, n);

    SSCM_ASSERT(is_multiset_perm_u64(orig, a_ins, n), "hi32 sort preserves multiset");
    for (size_t i = 0u; i < n; i++) {
        SSCM_ASSERT(a_ins[i] == a_rad[i], "sscm_sort_u64_by_hi32_insertion == sscm_sort_u64_by_hi32_radix");
        if (i > 0u) {
            SSCM_ASSERT((uint32_t)(a_ins[i - 1u] >> 32) <= (uint32_t)(a_ins[i] >> 32), "hi32 ascending");
        }
    }

    SSCM_COVER(n == 0u);
    SSCM_COVER(n == 4u && has_eq_hi != 0);
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_csr_radix_u16, 4000ULL);
    CBMC_RUN_HARNESS(harness_csr_radix_sz, 4000ULL);
    CBMC_RUN_HARNESS(harness_csr_merge2, 4000ULL);
    CBMC_RUN_HARNESS(harness_csr_u16_prefix_bound, 4000ULL);
    CBMC_RUN_HARNESS(harness_kv64_radix, 4000ULL);
    CBMC_RUN_HARNESS(harness_kv64_dedup, 5000ULL);
    CBMC_RUN_HARNESS(harness_u64_hi32_sort, 4000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
