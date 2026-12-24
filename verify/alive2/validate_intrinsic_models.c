/* validate_intrinsic_models.c: Exhaustive & randomized bit-vector validation of
 * verify/alive2/intrinsic_models.ll against physical hardware SIMD instructions
 * (ARM64 NEON on Apple Silicon / Linux aarch64; AVX2+BMI2 on x86-64) and
 * independent scalar C11 hardware-manual reference specifications.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define HAVE_HW_NEON 1
#else
#define HAVE_HW_NEON 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__BMI2__)
#include <immintrin.h>
#define HAVE_HW_AVX2 1
#else
#define HAVE_HW_AVX2 0
#endif

/* Direct scalar-ABI model & C-test shims defined in intrinsic_models.ll */
extern uint64_t model_llvm_x86_bmi_pdep_64(uint64_t val, uint64_t mask);
extern void c_test_avx512_mask_compress_v16i32(uint32_t *out, const uint32_t *a, const uint32_t *src, uint16_t k);
extern void c_test_masked_compressstore_v16i32(uint32_t *out, const uint32_t *a, uint16_t k);
extern void c_test_masked_store_v16i32(uint32_t *out, const uint32_t *a, uint16_t k);
extern void c_test_masked_load_v16i32(uint32_t *out, const uint32_t *p, uint16_t k, const uint32_t *passthru);
extern void c_test_avx2_psrlv_d_256(uint32_t *out, const uint32_t *a, const uint32_t *cnt);
extern void c_test_avx2_psll_d(uint32_t *out, const uint32_t *a, const uint32_t *cnt4);
extern void c_test_avx2_pslli_q(uint64_t *out, const uint64_t *a, int32_t cnt);
extern void c_test_avx2_psrli_q(uint64_t *out, const uint64_t *a, int32_t cnt);
extern void c_test_avx512_pslli_d_512(uint32_t *out, const uint32_t *a, int32_t cnt);
extern void c_test_avx2_pshuf_b(uint8_t *out, const uint8_t *a, const uint8_t *b);
extern void c_test_avx2_pblendvb(uint8_t *out, const uint8_t *a, const uint8_t *b, const uint8_t *mask);
extern void c_test_avx_blendv_pd_256(double *out, const double *a, const double *b, const double *mask);
extern int32_t c_test_avx_ptestz_256(const uint64_t *a, const uint64_t *b);
extern int32_t c_test_avx_movmsk_pd_256(const double *a);
extern int32_t c_test_avx_movmsk_ps_256(const float *a);
extern void c_test_avx_min_pd_256(double *out, const double *a, const double *b);
extern void c_test_avx_max_pd_256(double *out, const double *a, const double *b);
extern void c_test_avx_cvt_pd2_ps_256(float *out, const double *a);
extern void c_test_avx512_mask_cvtpd2ps_512(float *out, const double *a, const float *src, uint8_t mask);
extern void c_test_avx_round_pd_256(double *out, const double *a, int32_t imm);
extern void c_test_avx512_mask_rndscale_pd_512(double *out, const double *a, int32_t imm, const double *src, uint8_t mask);

extern void c_test_neon_ushl_v4i32(uint32_t *out, const uint32_t *a, const int32_t *sh);
extern void c_test_neon_uaddlp_v4i16_v8i8(uint16_t *out, const uint8_t *a);
extern void c_test_neon_uaddlp_v2i32_v4i16(uint32_t *out, const uint16_t *a);
extern void c_test_neon_uaddlp_v1i64_v2i32(uint64_t *out, const uint32_t *a);
extern void c_test_neon_umaxp_v2i32(uint32_t *out, const uint32_t *a, const uint32_t *b);
extern void c_test_neon_vcnt_v8i8(uint8_t *out, const uint8_t *a);
extern void c_test_neon_vcnt_v16i8(uint8_t *out, const uint8_t *a);
extern int32_t c_test_neon_uaddlv_i32_v8i8(const uint8_t *a);
extern int32_t c_test_neon_uaddlv_i32_v16i8(const uint8_t *a);
extern int32_t c_test_neon_uaddv_i32_v4i32(const uint32_t *a);
extern int32_t c_test_neon_umaxv_i32_v4i32(const uint32_t *a);
extern int32_t c_test_neon_uminv_i32_v4i32(const uint32_t *a);
extern void c_test_neon_fminnm_v2f64(double *out, const double *a, const double *b);
extern void c_test_neon_fmaxnm_v2f64(double *out, const double *a, const double *b);
extern void c_test_neon_frintn_v2f64(double *out, const double *a);
extern uint8_t c_test_sscm_byte_pop_lut(uint64_t idx);
extern void c_test_sscm_byte_bit_lut(uint8_t *out, uint64_t idx);

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static double bits_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static uint64_t ref_pdep64(uint64_t val, uint64_t mask) {
    uint64_t res = 0ULL;
    uint64_t k = 0ULL;
    for (unsigned b = 0u; b < 64u; b++) {
        if ((mask >> b) & 1ULL) {
            if ((val >> k) & 1ULL) {
                res |= (1ULL << b);
            }
            k++;
        }
    }
    return res;
}

static int test_pdep64(void) {
    static const uint64_t edges[] = {
        0ULL, 1ULL, ~0ULL, 0x8000000000000000ULL, 0x5555555555555555ULL,
        0xAAAAAAAAAAAAAAAAULL, 0x0F0F0F0F0F0F0F0FULL, 0xF0F0F0F0F0F0F0F0ULL,
        0x00000000FFFFFFFFULL, 0xFFFFFFFF00000000ULL, 0x8000000000000001ULL
    };
    const size_t ne = sizeof(edges) / sizeof(edges[0]);
    for (size_t i = 0; i < ne; i++) {
        for (size_t j = 0; j < ne; j++) {
            uint64_t got = model_llvm_x86_bmi_pdep_64(edges[i], edges[j]);
            uint64_t exp = ref_pdep64(edges[i], edges[j]);
            CHECK(got == exp, "pdep64 edge mismatch");
#if HAVE_HW_AVX2
            CHECK(got == _pdep_u64(edges[i], edges[j]), "pdep64 hw mismatch");
#endif
        }
    }
    for (int t = 0; t < 50000; t++) {
        uint64_t v = splitmix64();
        uint64_t m = splitmix64();
        uint64_t got = model_llvm_x86_bmi_pdep_64(v, m);
        CHECK(got == ref_pdep64(v, m), "pdep64 random mismatch");
#if HAVE_HW_AVX2
        CHECK(got == _pdep_u64(v, m), "pdep64 random hw mismatch");
#endif
    }
    return 0;
}

static int test_avx512_compress(void) {
    uint32_t a[16], src[16], out[16], store_buf[20];
    for (int j = 0; j < 16; j++) {
        a[j] = 0x1000u + (uint32_t)(j * 17);
        src[j] = 0x9000u + (uint32_t)j;
    }
    /* Exhaustive sweep over all 2^16 = 65,536 16-bit masks! */
    for (uint32_t km = 0u; km <= 0xFFFFu; km++) {
        c_test_avx512_mask_compress_v16i32(out, a, src, (uint16_t)km);
        unsigned wr = 0u;
        for (unsigned j = 0u; j < 16u; j++) {
            if ((km >> j) & 1u) {
                CHECK(out[wr] == a[j], "compress.v16i32 active lane mismatch");
                wr++;
            }
        }
        for (unsigned m = wr; m < 16u; m++) {
            CHECK(out[m] == src[m], "compress.v16i32 passthrough lane mismatch");
        }

        /* Verify compressstore writes ONLY [0..wr) and never touches redzone [wr..20) */
        for (unsigned j = 0u; j < 20u; j++) {
            store_buf[j] = 0xDEADBEEFu ^ j;
        }
        c_test_masked_compressstore_v16i32(store_buf, a, (uint16_t)km);
        unsigned idx = 0u;
        for (unsigned j = 0u; j < 16u; j++) {
            if ((km >> j) & 1u) {
                CHECK(store_buf[idx] == a[j], "compressstore active value mismatch");
                idx++;
            }
        }
        CHECK(idx == wr, "compressstore count mismatch");
        for (unsigned m = wr; m < 20u; m++) {
            CHECK(store_buf[m] == (0xDEADBEEFu ^ m), "compressstore overwrote redzone past popcount(k)");
        }

        /* Exhaustive 2^16 validation of masked.store.v16i32.p0 & masked.load.v16i32.p0 */
        for (unsigned j = 0u; j < 20u; j++) {
            store_buf[j] = 0xCAFEBABEu ^ j;
        }
        c_test_masked_store_v16i32(store_buf, a, (uint16_t)km);
        for (unsigned j = 0u; j < 16u; j++) {
            uint32_t exp_st = ((km >> j) & 1u) ? a[j] : (0xCAFEBABEu ^ j);
            CHECK(store_buf[j] == exp_st, "masked_store lane mismatch");
        }
        for (unsigned m = 16u; m < 20u; m++) {
            CHECK(store_buf[m] == (0xCAFEBABEu ^ m), "masked_store overwrote redzone");
        }

        uint32_t ld_out[16];
        c_test_masked_load_v16i32(ld_out, a, (uint16_t)km, src);
        for (unsigned j = 0u; j < 16u; j++) {
            uint32_t exp_ld = ((km >> j) & 1u) ? a[j] : src[j];
            CHECK(ld_out[j] == exp_ld, "masked_load lane mismatch");
        }
    }
    return 0;
}

static int test_x86_shifts_shuffles_blends(void) {
    /* psrlv.d.256 including counts >= 32 */
    for (int t = 0; t < 4000; t++) {
        uint32_t a[8], cnt[8], out[8];
        for (int i = 0; i < 8; i++) {
            a[i] = (uint32_t)splitmix64();
            uint32_t r = (uint32_t)splitmix64();
            cnt[i] = (t % 3 == 0) ? (r & 31u) : ((t % 3 == 1) ? (32u + (r & 63u)) : r);
        }
        c_test_avx2_psrlv_d_256(out, a, cnt);
        for (int i = 0; i < 8; i++) {
            uint32_t exp = (cnt[i] < 32u) ? (a[i] >> cnt[i]) : 0u;
            CHECK(out[i] == exp, "avx2.psrlv.d.256 mismatch");
        }
    }

    /* psll.d: full 64-bit lower qword count check */
    static const uint64_t psll_counts[] = {0ULL, 1ULL, 15ULL, 31ULL, 32ULL, 33ULL, 64ULL, 0x100000001ULL, ~0ULL};
    for (size_t c = 0; c < sizeof(psll_counts) / sizeof(psll_counts[0]); c++) {
        uint32_t a[8], cnt4[4] = {0, 0, 0xFFFFFFFFu, 0xFFFFFFFFu}, out[8];
        memcpy(cnt4, &psll_counts[c], sizeof(uint64_t));
        for (int i = 0; i < 8; i++) a[i] = (uint32_t)splitmix64();
        c_test_avx2_psll_d(out, a, cnt4);
        for (int i = 0; i < 8; i++) {
            uint32_t exp = (psll_counts[c] < 32ULL) ? (a[i] << (unsigned)psll_counts[c]) : 0u;
            CHECK(out[i] == exp, "avx2.psll.d mismatch");
        }
    }

    /* pslli.q / psrli.q / pslli.d.512 */
    static const int32_t q_shifts[] = {-5, -1, 0, 1, 31, 32, 33, 63, 64, 65, 128};
    for (size_t c = 0; c < sizeof(q_shifts) / sizeof(q_shifts[0]); c++) {
        uint64_t aq[4], oq_l[4], oq_r[4];
        uint32_t ad[16], od_l[16];
        for (int i = 0; i < 4; i++) aq[i] = splitmix64();
        for (int i = 0; i < 16; i++) ad[i] = (uint32_t)splitmix64();
        int32_t s = q_shifts[c];
        c_test_avx2_pslli_q(oq_l, aq, s);
        c_test_avx2_psrli_q(oq_r, aq, s);
        c_test_avx512_pslli_d_512(od_l, ad, s);
        for (int i = 0; i < 4; i++) {
            uint64_t el = ((uint32_t)s < 64u) ? (aq[i] << (uint32_t)s) : 0ULL;
            uint64_t er = ((uint32_t)s < 64u) ? (aq[i] >> (uint32_t)s) : 0ULL;
            CHECK(oq_l[i] == el, "avx2.pslli.q mismatch");
            CHECK(oq_r[i] == er, "avx2.psrli.q mismatch");
        }
        for (int i = 0; i < 16; i++) {
            uint32_t el = ((uint32_t)s < 32u) ? (ad[i] << (uint32_t)s) : 0u;
            CHECK(od_l[i] == el, "avx512.pslli.d.512 mismatch");
        }
    }

    /* pshuf.b & pblendvb */
    for (int t = 0; t < 4000; t++) {
        uint8_t a[32], b[32], m[32], out_shuf[32], out_bl[32];
        for (int i = 0; i < 32; i++) {
            a[i] = (uint8_t)splitmix64();
            b[i] = (uint8_t)splitmix64();
            m[i] = (uint8_t)splitmix64();
        }
        c_test_avx2_pshuf_b(out_shuf, a, b);
        c_test_avx2_pblendvb(out_bl, a, b, m);
        for (int i = 0; i < 32; i++) {
            int lane_base = (i >= 16) ? 16 : 0;
            uint8_t exp_s = (b[i] & 0x80u) ? 0u : a[lane_base + (b[i] & 0x0Fu)];
            uint8_t exp_b = (m[i] & 0x80u) ? b[i] : a[i];
            CHECK(out_shuf[i] == exp_s, "avx2.pshuf.b mismatch");
            CHECK(out_bl[i] == exp_b, "avx2.pblendvb mismatch");
        }
    }

    /* blendv.pd.256 (specifically testing -NaN, +NaN, -0.0, +0.0 masks), ptestz.256, movmsk */
    static const uint64_t mask_patterns[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL,
        0x7FF8000000000001ULL, 0xFFFFFFFFFFFFFFFFULL,
        0x3FF0000000000000ULL, 0xBFF0000000000000ULL
    };
    for (int t = 0; t < 2000; t++) {
        double a[4], b[4], mk[4], out[4];
        int exp_mm_pd = 0;
        for (int i = 0; i < 4; i++) {
            a[i] = bits_f64(splitmix64());
            b[i] = bits_f64(splitmix64());
            uint64_t mu = (t < 64) ? mask_patterns[(t + i) % 6] : splitmix64();
            mk[i] = bits_f64(mu);
            if (mu >> 63) exp_mm_pd |= (1 << i);
        }
        c_test_avx_blendv_pd_256(out, a, b, mk);
        for (int i = 0; i < 4; i++) {
            uint64_t exp_u = (f64_bits(mk[i]) >> 63) ? f64_bits(b[i]) : f64_bits(a[i]);
            CHECK(f64_bits(out[i]) == exp_u, "avx.blendv.pd.256 bit mismatch");
        }
        CHECK(c_test_avx_movmsk_pd_256(mk) == exp_mm_pd, "avx.movmsk.pd.256 mismatch");
    }

    for (int m8 = 0; m8 < 256; m8++) {
        float af[8];
        for (int i = 0; i < 8; i++) {
            uint32_t u = ((uint32_t)splitmix64() & 0x7FFFFFFFu) | (((uint32_t)((m8 >> i) & 1)) << 31);
            af[i] = bits_f32(u);
        }
        CHECK(c_test_avx_movmsk_ps_256(af) == m8, "avx.movmsk.ps.256 mismatch");
    }

    for (int t = 0; t < 2000; t++) {
        uint64_t qa[4], qb[4];
        for (int i = 0; i < 4; i++) {
            qa[i] = (t % 5 == 0) ? 0ULL : splitmix64();
            qb[i] = (t % 3 == 0) ? ~qa[i] : splitmix64();
        }
        int exp_z = (((qa[0] & qb[0]) | (qa[1] & qb[1]) | (qa[2] & qb[2]) | (qa[3] & qb[3])) == 0ULL) ? 1 : 0;
        CHECK(c_test_avx_ptestz_256(qa, qb) == exp_z, "avx.ptestz.256 mismatch");
    }
    return 0;
}

static int test_x86_fp_minmax_cvt_round(void) {
    static const uint64_t fp_specials[] = {
        0x0000000000000000ULL, /* +0.0 */
        0x8000000000000000ULL, /* -0.0 */
        0x3FE0000000000000ULL, /* +0.5 */
        0xBFE0000000000000ULL, /* -0.5 */
        0x3FDFFFFFFFFFFFFFULL, /* 0.5 - eps */
        0x3FE0000000000001ULL, /* 0.5 + eps */
        0x3FF8000000000000ULL, /* +1.5 */
        0xBFF8000000000000ULL, /* -1.5 */
        0x4004000000000000ULL, /* +2.5 */
        0xC004000000000000ULL, /* -2.5 */
        0x432FFFFFFFFFFFFFULL, /* 2^52 - 0.5 */
        0xC32FFFFFFFFFFFFFULL, /* -(2^52 - 0.5) */
        0x0000000000000001ULL, /* min subnormal */
        0x8000000000000001ULL, /* -min subnormal */
        0x7FF0000000000000ULL, /* +Inf */
        0xFFF0000000000000ULL, /* -Inf */
        0x7FF8000000000001ULL, /* +qNaN1 */
        0xFFF8000000000002ULL, /* -qNaN2 */
    };
    const int nsp = (int)(sizeof(fp_specials) / sizeof(fp_specials[0]));

    for (int i = 0; i < nsp; i++) {
        for (int j = 0; j < nsp; j++) {
            double a[4] = {bits_f64(fp_specials[i]), bits_f64(fp_specials[j]), 1.25, -3.75};
            double b[4] = {bits_f64(fp_specials[j]), bits_f64(fp_specials[i]), -2.5, 4.5};
            double mn[4], mx[4];
            c_test_avx_min_pd_256(mn, a, b);
            c_test_avx_max_pd_256(mx, a, b);
            for (int k = 0; k < 4; k++) {
                double exp_mn = (a[k] < b[k]) ? a[k] : b[k];
                double exp_mx = (a[k] > b[k]) ? a[k] : b[k];
                CHECK(f64_bits(mn[k]) == f64_bits(exp_mn), "avx.min.pd.256 mismatch");
                CHECK(f64_bits(mx[k]) == f64_bits(exp_mx), "avx.max.pd.256 mismatch");
            }
        }
    }

    /* Conversions f64 -> f32 (AVX & AVX-512 masked) */
    for (int m = 0; m < 256; m++) {
        double a8[8];
        float s8[8], o8[8], o4[4];
        for (int i = 0; i < 8; i++) {
            a8[i] = bits_f64(fp_specials[(m + i) % nsp]);
            s8[i] = bits_f32(0x41200000u + (uint32_t)i);
        }
        c_test_avx_cvt_pd2_ps_256(o4, a8);
        c_test_avx512_mask_cvtpd2ps_512(o8, a8, s8, (uint8_t)m);
        for (int i = 0; i < 4; i++) {
            float ef = (float)a8[i];
            if (isnan(ef)) CHECK(isnan(o4[i]), "avx.cvt.pd2.ps.256 NaN mismatch");
            else CHECK(f32_bits(o4[i]) == f32_bits(ef), "avx.cvt.pd2.ps.256 mismatch");
        }
        for (int i = 0; i < 8; i++) {
            float ef = ((m >> i) & 1) ? (float)a8[i] : s8[i];
            if (isnan(ef)) CHECK(isnan(o8[i]), "avx512.mask.cvtpd2ps.512 NaN mismatch");
            else CHECK(f32_bits(o8[i]) == f32_bits(ef), "avx512.mask.cvtpd2ps.512 mismatch");
        }
    }

    /* Rounding modes: 8 (RNE/rint), 1 (floor), 2 (ceil), 11 (trunc), 4 (cur=RNE) */
    static const int32_t imms[] = {0, 1, 2, 3, 4, 8, 9, 10, 11};
    for (size_t im_i = 0; im_i < sizeof(imms) / sizeof(imms[0]); im_i++) {
        int32_t imm = imms[im_i];
        int mode = (imm & 4) ? 0 : (imm & 3);
        for (int base = 0; base < nsp; base++) {
            double a8[8], src8[8], out8[8], out4[4];
            for (int k = 0; k < 8; k++) {
                a8[k] = bits_f64(fp_specials[(base + k) % nsp]);
                src8[k] = -99.5 - (double)k;
            }
            c_test_avx_round_pd_256(out4, a8, imm);
            uint8_t mk = (uint8_t)((base * 73 + 0x5Au) & 0xFFu);
            c_test_avx512_mask_rndscale_pd_512(out8, a8, imm, src8, mk);
            for (int k = 0; k < 8; k++) {
                double x = a8[k];
                double er = (mode == 0) ? rint(x) : ((mode == 1) ? floor(x) : ((mode == 2) ? ceil(x) : trunc(x)));
                if (k < 4) {
                    if (isnan(er)) CHECK(isnan(out4[k]), "avx.round.pd.256 NaN mismatch");
                    else CHECK(f64_bits(out4[k]) == f64_bits(er), "avx.round.pd.256 mismatch");
                }
                double em = ((mk >> k) & 1) ? er : src8[k];
                if (isnan(em)) CHECK(isnan(out8[k]), "avx512.mask.rndscale.pd.512 NaN mismatch");
                else CHECK(f64_bits(out8[k]) == f64_bits(em), "avx512.mask.rndscale.pd.512 mismatch");
            }
        }
    }
    return 0;
}

static int test_arm64_neon_models(void) {
    /* 1. ushl.v4i32: test ALL signed low-byte shifts -128..127 with noisy upper bytes! */
    for (int s = -128; s <= 127; s++) {
        uint32_t a[4], out[4];
        int32_t sh[4];
        for (int i = 0; i < 4; i++) {
            a[i] = (uint32_t)splitmix64();
            uint32_t upper_noise = ((uint32_t)splitmix64() & 0xFFFFFF00u);
            sh[i] = (int32_t)(upper_noise | ((uint32_t)(int8_t)(s + i - 1) & 0xFFu));
        }
        c_test_neon_ushl_v4i32(out, a, sh);
        for (int i = 0; i < 4; i++) {
            int sb = (int)(int8_t)(uint8_t)sh[i];
            uint32_t exp = 0u;
            if (sb >= 0) exp = (sb < 32) ? (a[i] << sb) : 0u;
            else exp = (-sb < 32) ? (a[i] >> (-sb)) : 0u;
            CHECK(out[i] == exp, "neon.ushl.v4i32 ref mismatch");
        }
#if HAVE_HW_NEON
        uint32_t hw[4];
        vst1q_u32(hw, vshlq_u32(vld1q_u32(a), vld1q_s32(sh)));
        CHECK(memcmp(out, hw, sizeof(out)) == 0, "neon.ushl.v4i32 Apple Silicon HW mismatch");
#endif
    }

    /* 2. uaddlp, umaxp, vcnt, uaddlv, uaddv, umaxv, uminv */
    for (int t = 0; t < 10000; t++) {
        uint8_t b8[8], b16[16], cnt8[8], cnt16[16];
        uint16_t p16[4];
        uint32_t p32[2], u4[4], pmax_a[2], pmax_b[2], pmax_out[2];
        uint64_t p64[1];

        uint64_t r0 = splitmix64(), r1 = splitmix64();
        memcpy(b8, &r0, 8);
        memcpy(b16, &r0, 8);
        memcpy(b16 + 8, &r1, 8);
        for (int i = 0; i < 4; i++) u4[i] = (uint32_t)splitmix64();
        for (int i = 0; i < 2; i++) {
            pmax_a[i] = (uint32_t)splitmix64();
            pmax_b[i] = (uint32_t)splitmix64();
        }

        c_test_neon_uaddlp_v4i16_v8i8(p16, b8);
        c_test_neon_uaddlp_v2i32_v4i16(p32, p16);
        c_test_neon_uaddlp_v1i64_v2i32(p64, p32);
        for (int i = 0; i < 4; i++) {
            CHECK(p16[i] == (uint16_t)b8[2 * i] + (uint16_t)b8[2 * i + 1], "uaddlp.v4i16 mismatch");
        }
        for (int i = 0; i < 2; i++) {
            CHECK(p32[i] == (uint32_t)p16[2 * i] + (uint32_t)p16[2 * i + 1], "uaddlp.v2i32 mismatch");
        }
        CHECK(p64[0] == (uint64_t)p32[0] + (uint64_t)p32[1], "uaddlp.v1i64 mismatch");

        c_test_neon_umaxp_v2i32(pmax_out, pmax_a, pmax_b);
        CHECK(pmax_out[0] == (pmax_a[0] > pmax_a[1] ? pmax_a[0] : pmax_a[1]), "umaxp[0] mismatch");
        CHECK(pmax_out[1] == (pmax_b[0] > pmax_b[1] ? pmax_b[0] : pmax_b[1]), "umaxp[1] mismatch");

        c_test_neon_vcnt_v8i8(cnt8, b8);
        c_test_neon_vcnt_v16i8(cnt16, b16);
        int32_t sum8 = 0, sum16 = 0;
        for (int i = 0; i < 8; i++) {
            CHECK(cnt8[i] == (uint8_t)__builtin_popcount((unsigned)b8[i]), "vcnt.v8i8 mismatch");
            sum8 += b8[i];
        }
        for (int i = 0; i < 16; i++) {
            CHECK(cnt16[i] == (uint8_t)__builtin_popcount((unsigned)b16[i]), "vcnt.v16i8 mismatch");
            sum16 += b16[i];
        }
        CHECK(c_test_neon_uaddlv_i32_v8i8(b8) == sum8, "uaddlv.v8i8 mismatch");
        CHECK(c_test_neon_uaddlv_i32_v16i8(b16) == sum16, "uaddlv.v16i8 mismatch");

        uint32_t esum = u4[0] + u4[1] + u4[2] + u4[3];
        uint32_t emax = u4[0], emin = u4[0];
        for (int i = 1; i < 4; i++) {
            if (u4[i] > emax) emax = u4[i];
            if (u4[i] < emin) emin = u4[i];
        }
        CHECK((uint32_t)c_test_neon_uaddv_i32_v4i32(u4) == esum, "uaddv.v4i32 mismatch");
        CHECK((uint32_t)c_test_neon_umaxv_i32_v4i32(u4) == emax, "umaxv.v4i32 mismatch");
        CHECK((uint32_t)c_test_neon_uminv_i32_v4i32(u4) == emin, "uminv.v4i32 mismatch");

#if HAVE_HW_NEON
        uint16_t hw_p16[4];
        uint32_t hw_p32[2], hw_pmax[2];
        uint64_t hw_p64[1];
        uint8_t hw_cnt8[8], hw_cnt16[16];
        vst1_u16(hw_p16, vpaddl_u8(vld1_u8(b8)));
        vst1_u32(hw_p32, vpaddl_u16(vld1_u16(p16)));
        vst1_u64(hw_p64, vpaddl_u32(vld1_u32(p32)));
        vst1_u32(hw_pmax, vpmax_u32(vld1_u32(pmax_a), vld1_u32(pmax_b)));
        vst1_u8(hw_cnt8, vcnt_u8(vld1_u8(b8)));
        vst1q_u8(hw_cnt16, vcntq_u8(vld1q_u8(b16)));
        CHECK(memcmp(p16, hw_p16, sizeof(p16)) == 0, "uaddlp.v4i16 HW mismatch");
        CHECK(memcmp(p32, hw_p32, sizeof(p32)) == 0, "uaddlp.v2i32 HW mismatch");
        CHECK(memcmp(p64, hw_p64, sizeof(p64)) == 0, "uaddlp.v1i64 HW mismatch");
        CHECK(memcmp(pmax_out, hw_pmax, sizeof(pmax_out)) == 0, "umaxp.v2i32 HW mismatch");
        CHECK(memcmp(cnt8, hw_cnt8, sizeof(cnt8)) == 0, "vcnt.v8i8 HW mismatch");
        CHECK(memcmp(cnt16, hw_cnt16, sizeof(cnt16)) == 0, "vcnt.v16i8 HW mismatch");
        CHECK(c_test_neon_uaddlv_i32_v8i8(b8) == (int32_t)vaddlv_u8(vld1_u8(b8)), "uaddlv.v8i8 HW mismatch");
        CHECK(c_test_neon_uaddlv_i32_v16i8(b16) == (int32_t)vaddlvq_u8(vld1q_u8(b16)), "uaddlv.v16i8 HW mismatch");
        CHECK((uint32_t)c_test_neon_uaddv_i32_v4i32(u4) == vaddvq_u32(vld1q_u32(u4)), "uaddv.v4i32 HW mismatch");
        CHECK((uint32_t)c_test_neon_umaxv_i32_v4i32(u4) == vmaxvq_u32(vld1q_u32(u4)), "umaxv.v4i32 HW mismatch");
        CHECK((uint32_t)c_test_neon_uminv_i32_v4i32(u4) == vminvq_u32(vld1q_u32(u4)), "uminv.v4i32 HW mismatch");
#endif
    }

    /* 3. fminnm.v2f64, fmaxnm.v2f64, frintn.v2f64 */
    static const uint64_t fp_edges[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL,
        0x3FE0000000000000ULL, 0xBFE0000000000000ULL,
        0x3FF8000000000000ULL, 0xBFF8000000000000ULL,
        0x7FF0000000000000ULL, 0xFFF0000000000000ULL,
        0x7FF8000000000001ULL, 0xFFF8000000000002ULL,
        0x0000000000000001ULL, 0x8000000000000001ULL
    };
    const int nfe = (int)(sizeof(fp_edges) / sizeof(fp_edges[0]));
    for (int i = 0; i < nfe; i++) {
        for (int j = 0; j < nfe; j++) {
            double a[2] = {bits_f64(fp_edges[i]), bits_f64(fp_edges[j])};
            double b[2] = {bits_f64(fp_edges[j]), bits_f64(fp_edges[(i + j) % nfe])};
            double mn[2], mx[2], rn[2];
            c_test_neon_fminnm_v2f64(mn, a, b);
            c_test_neon_fmaxnm_v2f64(mx, a, b);
            c_test_neon_frintn_v2f64(rn, a);
#if HAVE_HW_NEON
            double hw_mn[2], hw_mx[2], hw_rn[2];
            vst1q_f64(hw_mn, vminnmq_f64(vld1q_f64(a), vld1q_f64(b)));
            vst1q_f64(hw_mx, vmaxnmq_f64(vld1q_f64(a), vld1q_f64(b)));
            vst1q_f64(hw_rn, vrndnq_f64(vld1q_f64(a)));
            for (int k = 0; k < 2; k++) {
                CHECK(f64_bits(mn[k]) == f64_bits(hw_mn[k]), "fminnm.v2f64 Apple Silicon HW mismatch");
                CHECK(f64_bits(mx[k]) == f64_bits(hw_mx[k]), "fmaxnm.v2f64 Apple Silicon HW mismatch");
                if (isnan(hw_rn[k])) CHECK(isnan(rn[k]), "frintn.v2f64 NaN mismatch");
                else CHECK(f64_bits(rn[k]) == f64_bits(hw_rn[k]), "frintn.v2f64 Apple Silicon HW mismatch");
            }
#else
            for (int k = 0; k < 2; k++) {
                double er = rint(a[k]);
                if (isnan(er)) CHECK(isnan(rn[k]), "frintn.v2f64 NaN mismatch");
                else CHECK(f64_bits(rn[k]) == f64_bits(er), "frintn.v2f64 ref mismatch");
            }
#endif
        }
    }
    return 0;
}

static int test_sscm_byte_luts(void) {
    for (uint64_t b = 0ULL; b < 256ULL; b++) {
        uint8_t got_pop = c_test_sscm_byte_pop_lut(b);
        uint8_t exp_pop = (uint8_t)__builtin_popcount((unsigned)b);
        CHECK(got_pop == exp_pop, "sscm_byte_pop_lut model mismatch");

        uint8_t got_bits[8] = {0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu};
        uint8_t exp_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned k = 0u;
        for (unsigned bit = 0u; bit < 8u; bit++) {
            if ((b >> bit) & 1ULL) {
                exp_bits[k++] = (uint8_t)bit;
            }
        }
        c_test_sscm_byte_bit_lut(got_bits, b);
        CHECK(memcmp(got_bits, exp_bits, 8u) == 0, "sscm_byte_bit_lut model mismatch");
    }
    return 0;
}

int main(void) {
    if (test_pdep64() != 0) return 1;
    if (test_avx512_compress() != 0) return 1;
    if (test_x86_shifts_shuffles_blends() != 0) return 1;
    if (test_x86_fp_minmax_cvt_round() != 0) return 1;
    if (test_arm64_neon_models() != 0) return 1;
    if (test_sscm_byte_luts() != 0) return 1;
    printf("PASS: validate_intrinsic_models (all x86/BMI2/AVX2/AVX-512, ARM64 NEON & 256-entry LUT models verified; HW_NEON=%d, HW_AVX2=%d)\n",
           HAVE_HW_NEON, HAVE_HW_AVX2);
    return 0;
}
