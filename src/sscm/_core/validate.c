/* validate.c: Framed stream validator (`xxHash64` + header/layout/bijection checks)
   and parallel deep grid-row chunk bitstream verifier (`spec/FORMAT.md`). */
#ifndef SSCM_VALIDATE_C
#define SSCM_VALIDATE_C

#include <stdlib.h>
#include <string.h>
#include "xxhash64.h"
#include "decode.h"

typedef struct {
    uint16_t vmaj;
    uint16_t vmin;
    uint8_t endian;
    uint8_t grid_cols;
    uint8_t flags;
    uint64_t n_rows;
    uint64_t n_cols;
    uint64_t total_nnz;
    uint64_t payload_bytes;
} sscm_parsed_hdr;

#if defined(__CPROVER__) && defined(SSCM_VAL_PAYLOAD_ONLY_MUT)
static int g_cbmc_val_has_ref_hdr = 0;
static const uint8_t *g_cbmc_val_data_ptr = NULL;
static const uint8_t *g_cbmc_val_aux_ptr = NULL;
static sscm_parsed_hdr g_cbmc_val_ref_dh;
static sscm_parsed_hdr g_cbmc_val_ref_ah;
static int g_cbmc_val_has_ref_sec_len = 0;
static uint64_t g_cbmc_val_ref_sec_len[7];
#endif

static int sscm_parse_header_raw(const uint8_t *buf, size_t len, const uint8_t magic[8], uint8_t flag_mask,
                                 int verify_checksum, sscm_parsed_hdr *out) {
    if (len < SSCM_HEADER_BYTES) return SSCM_ECORRUPT;
    if (memcmp(buf, magic, 8) != 0) return SSCM_ECORRUPT;

    /* Check `header_xxh64` unconditionally in production (`56` bytes = `< 5 ns`) so corrupt header bytes raise ECORRUPT! */
#ifdef __CPROVER__
    if (verify_checksum) {
        uint64_t header_xxh = load_u64_le(buf + 56);
        if (sscm_xxh64(buf, 56u, 0ULL) != header_xxh) return SSCM_ECORRUPT;
    }
#else
    uint64_t header_xxh = load_u64_le(buf + 56);
    if (sscm_xxh64(buf, 56u, 0ULL) != header_xxh) return SSCM_ECORRUPT;
#endif

    uint16_t vmaj = (uint16_t)(buf[8] | ((uint16_t)buf[9] << 8));
    uint16_t vmin = (uint16_t)(buf[10] | ((uint16_t)buf[11] << 8));
    uint8_t end = buf[12];
    uint8_t S = buf[13];
    uint8_t reserved0 = buf[14];
    uint8_t flags = buf[15];
    if (end != 1u) return SSCM_ECORRUPT;
    if (vmaj != SSCM_VERSION_MAJOR || vmin > SSCM_VERSION_MINOR) return SSCM_EVERSION;
    if (reserved0 != 0u) return SSCM_ECORRUPT;
    if ((flags & ~flag_mask) != 0u) return SSCM_ECORRUPT;
    if (S > SSCM_MAX_GRID_COLS) return SSCM_ECORRUPT;

    uint64_t n_rows = load_u64_le(buf + 16);
    uint64_t n_cols = load_u64_le(buf + 24);
    uint64_t total_nnz = load_u64_le(buf + 32);
    uint64_t payload_bytes = load_u64_le(buf + 40);
    uint64_t payload_xxh = load_u64_le(buf + 48);

    if (n_rows > ((uint64_t)1 << 62) || n_cols > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
    if (payload_bytes > len - SSCM_HEADER_BYTES) return SSCM_ECORRUPT;

    if (verify_checksum) {
        if (sscm_xxh64(buf + SSCM_HEADER_BYTES, (size_t)payload_bytes, 0ULL) != payload_xxh) return SSCM_ECORRUPT;
    }

    out->vmaj = vmaj;
    out->vmin = vmin;
    out->endian = end;
    out->grid_cols = S;
    out->flags = flags;
    out->n_rows = n_rows;
    out->n_cols = n_cols;
    out->total_nnz = total_nnz;
    out->payload_bytes = payload_bytes;
    return SSCM_OK;
}

static int sscm_parse_header(const uint8_t *buf, size_t len, const uint8_t magic[8], uint8_t flag_mask,
                             int verify_checksum, sscm_parsed_hdr *out) {
    int rc = sscm_parse_header_raw(buf, len, magic, flag_mask, verify_checksum, out);
#if defined(__CPROVER__) && defined(SSCM_VAL_PAYLOAD_ONLY_MUT)
    if (g_cbmc_val_has_ref_hdr && (buf == g_cbmc_val_data_ptr || buf == g_cbmc_val_aux_ptr)) {
        const sscm_parsed_hdr *ref = (buf == g_cbmc_val_data_ptr) ? &g_cbmc_val_ref_dh : &g_cbmc_val_ref_ah;
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(
            rc == SSCM_OK &&
            out->vmaj == ref->vmaj && out->vmin == ref->vmin &&
            out->endian == ref->endian && out->grid_cols == ref->grid_cols &&
            out->flags == ref->flags && out->n_rows == ref->n_rows &&
            out->n_cols == ref->n_cols && out->total_nnz == ref->total_nnz &&
            out->payload_bytes == ref->payload_bytes,
            "payload-only mutation (off >= 64) preserves 64B stream header bit-identically"
        );
#else
        (void)rc;
#endif
        *out = *ref;
        return SSCM_OK;
    }
#endif
    return rc;
}

/* Optional heap buffers owned by a loaded `CoreStoreObject` (0 bytes unless `has_row_order == 1`!) */
typedef struct {
    uint32_t *stored_of_row_u32;  /* [N] only when has_row_order == 1 && N <= 0xFFFFFFFF, else NULL */
    int64_t *stored_of_row_i64;   /* [N] only when has_row_order == 1 && N > 0xFFFFFFFF, else NULL */
    size_t heap_bytes;
} sscm_store_owned;

static void sscm_store_owned_free(sscm_store_owned *ow) {
    free(ow->stored_of_row_u32);
    free(ow->stored_of_row_i64);
    *ow = (sscm_store_owned){0};
}

/* Validate Unified Succinct `SSCMAUX\x01` (`aux_buf` padded by >= SSCM_PAD zero bytes), initialize all 6
   succinct metadata sections zero-copy, verify structural & bijection invariants, and populate `St` + `ow`. */
static int sscm_init_aux_store(const uint8_t *aux_buf, size_t aux_len, int verify_checksum,
                               uint64_t expected_data_payload, int has_expected_data_payload,
                               sscm_parsed_hdr *ah_out, sscm_store *St, sscm_store_owned *ow) {
    *St = (sscm_store){0};
    *ow = (sscm_store_owned){0};

    sscm_parsed_hdr ah;
    int rc = sscm_parse_header(aux_buf, aux_len, SSCM_MAGIC_AUX, SSCM_AUX_FLAG_MASK, verify_checksum, &ah);
    if (rc != SSCM_OK) return rc;

    if (ah.payload_bytes < SSCM_AUX_TABLE_BYTES || (ah.payload_bytes & 7ULL) != 0ULL) return SSCM_ECORRUPT;
    if (aux_len < SSCM_HEADER_BYTES + (size_t)ah.payload_bytes + SSCM_PAD) return SSCM_EINVAL;

    if (verify_checksum) {
        const uint8_t *atail = aux_buf + SSCM_HEADER_BYTES + (size_t)ah.payload_bytes;
#ifdef __CPROVER__
        int atail_ok = 1;
        for (size_t k = 0u; k < SSCM_PAD; k += 8u) {
            if (load_u64_le(atail + k) != 0ULL) atail_ok = 0;
        }
        if (!atail_ok) return SSCM_ECORRUPT;
#else
        for (size_t k = 0u; k < SSCM_PAD; k += 8u) {
            if (load_u64_le(atail + k) != 0ULL) return SSCM_ECORRUPT;
        }
#endif
    }

    const int64_t N = (int64_t)ah.n_rows;
    const int32_t G = (int32_t)ah.n_cols;
    const int S = (int)ah.grid_cols;
    const uint64_t total_nnz = ah.total_nnz;
    const int has_multirow_tiles = (ah.flags & SSCM_FLAG_MULTIROW_TILES) != 0u;

    if (total_nnz == 0ULL && S != 0) return SSCM_ECORRUPT;
    if (total_nnz > 0ULL && S == 0) return SSCM_ECORRUPT;
    if (N == 0 || G == 0) {
        if (total_nnz != 0ULL) return SSCM_ECORRUPT;
#ifdef __CPROVER__
    } else if ((uint64_t)N <= 0xFFFFFFFFULL
                   ? (total_nnz > (uint64_t)N * (uint64_t)G)
                   : (total_nnz / (uint64_t)G > (uint64_t)N ||
                      (total_nnz / (uint64_t)G == (uint64_t)N && (total_nnz % (uint64_t)G) != 0ULL))) {
#else
    } else if (total_nnz / (uint64_t)G > (uint64_t)N ||
               (total_nnz / (uint64_t)G == (uint64_t)N && (total_nnz % (uint64_t)G) != 0ULL)) {
#endif
        return SSCM_ECORRUPT;
    }

    /* Parse 472-byte fixed layout table (`aux_buf[64 .. 536]`) */
    const uint8_t *atab = aux_buf + SSCM_HEADER_BYTES;
    uint32_t max_value = load_u32_le(atab + 0);
    uint32_t rsv0 = load_u32_le(atab + 4);
    uint8_t th_shift = 0u;
    if (has_multirow_tiles) {
        if (rsv0 < 1u || rsv0 > SSCM_MAX_TILE_HEIGHT_SHIFT) return SSCM_ECORRUPT;
        if (N == 0 || G == 0 || total_nnz == 0ULL) return SSCM_ECORRUPT;
        if (((uint64_t)(uint32_t)G << rsv0) > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
        th_shift = (uint8_t)rsv0;
    } else {
        if (rsv0 != 0u) return SSCM_ECORRUPT;
    }
    const int64_t grid_rows = sscm_calc_grid_rows(N, th_shift);
    if ((total_nnz == 0ULL && max_value != 0u) || (total_nnz > 0ULL && max_value == 0u)) return SSCM_ECORRUPT;

    int32_t col_cuts_all[65];
    for (int i = 0; i < 65; i++) col_cuts_all[i] = (int32_t)load_u32_le(atab + 8 + 4 * i);
    const uint8_t *wm_all = atab + 268;
    const uint8_t *wl_all = atab + 332;
    uint32_t max_grid_row_nnz = load_u32_le(atab + 396);
    uint64_t sec_len[7];
    uint64_t sec_sum = SSCM_AUX_TABLE_BYTES;
#ifdef __CPROVER__
    int tab_ok = 1;
    for (int i = 0; i < 7; i++) {
        sec_len[i] = load_u64_le(atab + 400 + 8 * i);
#if defined(SSCM_VAL_PAYLOAD_ONLY_MUT)
        if (g_cbmc_val_has_ref_sec_len && aux_buf == g_cbmc_val_aux_ptr) {
#ifndef SSCM_CBMC_COVER_PASS
            __CPROVER_assert(
                sec_len[i] == g_cbmc_val_ref_sec_len[i],
                "mutation outside [464, 520) preserves SSCMAUX sec_len[0..6] bit-identically"
            );
#endif
            sec_len[i] = g_cbmc_val_ref_sec_len[i];
        }
#endif
        if ((sec_len[i] & 7ULL) != 0ULL) tab_ok = 0;
        if (sec_sum > ah.payload_bytes || sec_len[i] > ah.payload_bytes - sec_sum) {
            tab_ok = 0;
        } else {
            sec_sum += sec_len[i];
        }
    }
    if (sec_sum != ah.payload_bytes || sec_len[6] > SSCM_AUX_MAX_PROV_BYTES) tab_ok = 0;
    if (!tab_ok) return SSCM_ECORRUPT;
    for (int i = 0; i < 2; i++) {
        if (load_u64_le(atab + 456 + 8 * i) != 0ULL) tab_ok = 0;
    }
    if (col_cuts_all[0] != 0 || col_cuts_all[S] > G) tab_ok = 0;
    if (!tab_ok) return SSCM_ECORRUPT;
    uint32_t max_u = 0u;
    for (int s = 0; s < S; s++) {
        if (col_cuts_all[s + 1] <= col_cuts_all[s]) {
            tab_ok = 0;
        } else {
            uint64_t u64 = (uint64_t)(uint32_t)(col_cuts_all[s + 1] - col_cuts_all[s]) << th_shift;
            if (u64 > 0x7FFFFFFFULL) tab_ok = 0;
            uint32_t u = (uint32_t)u64;
            if (u > max_u) max_u = u;
            if (wm_all[s] > 32u || wl_all[s] < 1u || wl_all[s] > 32u) {
                tab_ok = 0;
            } else if (has_multirow_tiles) {
                uint64_t max_m = (wm_all[s] == 32u) ? 0xFFFFFFFFULL : (1ULL << wm_all[s]);
                if ((uint64_t)u > max_m) tab_ok = 0;
            }
        }
    }
    for (int s = S + 1; s < 65; s++) if (col_cuts_all[s] != 0) tab_ok = 0;
    for (int s = S; s < 64; s++) if (wm_all[s] != 0u || wl_all[s] != 0u) tab_ok = 0;
    if (!tab_ok) return SSCM_ECORRUPT;
#else
    for (int i = 0; i < 7; i++) {
        sec_len[i] = load_u64_le(atab + 400 + 8 * i);
        if ((sec_len[i] & 7ULL) != 0ULL) return SSCM_ECORRUPT;
        if (sec_len[i] > ah.payload_bytes - sec_sum) return SSCM_ECORRUPT;
        sec_sum += sec_len[i];
    }
    if (sec_sum != ah.payload_bytes) return SSCM_ECORRUPT;
    if (sec_len[6] > SSCM_AUX_MAX_PROV_BYTES) return SSCM_ECORRUPT;
    for (int i = 0; i < 2; i++) {
        if (load_u64_le(atab + 456 + 8 * i) != 0ULL) return SSCM_ECORRUPT;
    }

    if (col_cuts_all[0] != 0 || col_cuts_all[S] > G) return SSCM_ECORRUPT;
    uint32_t max_u = 0u;
    for (int s = 0; s < S; s++) {
        if (col_cuts_all[s + 1] <= col_cuts_all[s]) return SSCM_ECORRUPT;
        uint64_t u64 = (uint64_t)(uint32_t)(col_cuts_all[s + 1] - col_cuts_all[s]) << th_shift;
        if (u64 > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
        uint32_t u = (uint32_t)u64;
        if (u > max_u) max_u = u;
        if (wm_all[s] > 32u || wl_all[s] < 1u || wl_all[s] > 32u) return SSCM_ECORRUPT;
        if (has_multirow_tiles) {
            uint64_t max_m = (wm_all[s] == 32u) ? 0xFFFFFFFFULL : (1ULL << wm_all[s]);
            if ((uint64_t)u > max_m) return SSCM_ECORRUPT;
        }
    }
    for (int s = S + 1; s < 65; s++) if (col_cuts_all[s] != 0) return SSCM_ECORRUPT;
    for (int s = S; s < 64; s++) if (wm_all[s] != 0u || wl_all[s] != 0u) return SSCM_ECORRUPT;
#endif

    const uint32_t active_g = (uint32_t)col_cuts_all[S];
    const uint64_t max_possible_gr_nnz = (uint64_t)active_g << th_shift;
    if (total_nnz == 0ULL) {
        if (max_grid_row_nnz != 0u) return SSCM_ECORRUPT;
    } else {
        if (max_grid_row_nnz < 1u || (uint64_t)max_grid_row_nnz > max_possible_gr_nnz ||
            (uint64_t)max_grid_row_nnz > total_nnz) {
            return SSCM_ECORRUPT;
        }
#ifdef __CPROVER__
        if ((uint64_t)grid_rows <= 0xFFFFFFFFULL) {
            if ((uint64_t)max_grid_row_nnz * (uint64_t)grid_rows < total_nnz) return SSCM_ECORRUPT;
        } else {
            uint64_t min_max_nnz = (total_nnz - 1ULL) / (uint64_t)grid_rows + 1ULL;
            if ((uint64_t)max_grid_row_nnz < min_max_nnz) return SSCM_ECORRUPT;
        }
#else
        uint64_t min_max_nnz = (total_nnz - 1ULL) / (uint64_t)grid_rows + 1ULL;
        if ((uint64_t)max_grid_row_nnz < min_max_nnz) return SSCM_ECORRUPT;
#endif
    }

    const int has_row_order = (ah.flags & SSCM_FLAG_HAS_ROW_ORDER) != 0u;
    const uint8_t *sec_ptr[7];
    size_t off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 7; i++) {
        sec_ptr[i] = aux_buf + off;
        off += (size_t)sec_len[i];
    }
    if (sec_len[6] > 0ULL) {
        const uint8_t *sec6 = sec_ptr[6];
        size_t n6 = (size_t)sec_len[6];
        if (sec6[0] == 0u) return SSCM_ECORRUPT;
        const uint8_t *first_nul = (const uint8_t *)memchr(sec6, 0, n6);
        if (first_nul != NULL) {
            size_t nul_off = (size_t)(first_nul - sec6);
            if (n6 - nul_off > 7u) return SSCM_ECORRUPT;
#ifdef __CPROVER__
            int nul_ok = 1;
            for (size_t k = nul_off; k < n6; k++) {
                if (sec6[k] != 0u) nul_ok = 0;
            }
            if (!nul_ok) return SSCM_ECORRUPT;
#else
            for (size_t k = nul_off; k < n6; k++) {
                if (sec6[k] != 0u) return SSCM_ECORRUPT;
            }
#endif
        }
    }

    uint64_t data_payload = has_expected_data_payload
                                ? expected_data_payload
                                : ((grid_rows > 0 && sec_len[0] >= 16u) ? load_u64_le(sec_ptr[0] + 8u) : 0ULL);
    if ((total_nnz == 0ULL && data_payload != 0ULL) || (total_nnz > 0ULL && data_payload == 0ULL)) {
        return SSCM_ECORRUPT;
    }

    const int fc = 1;

    /* Section 0: LFOR-64 `grid_row_byte_off[0..grid_rows]` */
    rc = sscm_lfor64_init(&St->rbo, sec_ptr[0], (size_t)sec_len[0], grid_rows, data_payload, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 1: PFOR-64 `grid_row_nnz[grid_rows]` */
    rc = sscm_pfor64_init(&St->gr_nnz_pfor, sec_ptr[1], (size_t)sec_len[1], grid_rows,
                          max_possible_gr_nnz > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : max_possible_gr_nnz, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 2: PFOR-64 `grid_row_excess[grid_rows]` */
    rc = sscm_pfor64_init(&St->gr_exc_pfor, sec_ptr[2], (size_t)sec_len[2], grid_rows, ~0ULL, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 3: PFOR-64 `col_nnz_st[G]` */
    uint64_t max_cnnz = ((ah.flags & SSCM_FLAG_COL_NNZ_EXACT) != 0u) ? (uint64_t)N : ~0ULL;
    rc = sscm_pfor64_init(&St->col_nnz_pfor, sec_ptr[3], (size_t)sec_len[3], G, max_cnnz, fc);
    if (rc != SSCM_OK) goto fail;
    if ((ah.flags & SSCM_FLAG_COL_NNZ_EXACT) != 0u && St->col_nnz_pfor.n_stored > (uint64_t)active_g) {
        if (St->col_nnz_pfor.mode != SSCM_PFOR_CONST || St->col_nnz_pfor.const_val != 0ULL) {
            rc = SSCM_ECORRUPT;
            goto fail;
        }
    }

    /* Section 4: Tile-SEF-64 / RAW_I32 `src_of_stored[G]` */
    rc = sscm_sos_init(&St->sos_sec, sec_ptr[4], (size_t)sec_len[4], G, S, col_cuts_all, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 5: optional PFOR-64 `row_order[N]` */
    if (has_row_order) {
        uint64_t max_ro = (N > 0) ? (uint64_t)(N - 1) : 0ULL;
        rc = sscm_pfor64_init(&St->rord_pfor, sec_ptr[5], (size_t)sec_len[5], N, max_ro, fc);
        if (rc != SSCM_OK) goto fail;
        if (N > 0) {
            if ((uint64_t)N <= 0xFFFFFFFFULL) {
                size_t sz = (size_t)N * sizeof(uint32_t);
                ow->stored_of_row_u32 = (uint32_t *)malloc(sz);
                if (!ow->stored_of_row_u32) { rc = SSCM_ENOMEM; goto fail; }
                ow->heap_bytes += sz;
                memset(ow->stored_of_row_u32, 0xFF, sz);
#ifdef __CPROVER__
                int ro_ok = 1;
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_u32[lr] != 0xFFFFFFFFu) {
                        ro_ok = 0;
                    } else {
                        ow->stored_of_row_u32[lr] = (uint32_t)r;
                    }
                }
                if (!ro_ok) { rc = SSCM_ECORRUPT; goto fail; }
#else
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_u32[lr] != 0xFFFFFFFFu) {
                        rc = SSCM_ECORRUPT;
                        goto fail;
                    }
                    ow->stored_of_row_u32[lr] = (uint32_t)r;
                }
#endif
            } else {
                size_t sz = (size_t)N * sizeof(int64_t);
                ow->stored_of_row_i64 = (int64_t *)malloc(sz);
                if (!ow->stored_of_row_i64) { rc = SSCM_ENOMEM; goto fail; }
                ow->heap_bytes += sz;
                for (int64_t r = 0; r < N; r++) ow->stored_of_row_i64[r] = -1;
#ifdef __CPROVER__
                int ro_ok = 1;
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_i64[lr] != -1) {
                        ro_ok = 0;
                    } else {
                        ow->stored_of_row_i64[lr] = r;
                    }
                }
                if (!ro_ok) { rc = SSCM_ECORRUPT; goto fail; }
#else
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_i64[lr] != -1) {
                        rc = SSCM_ECORRUPT;
                        goto fail;
                    }
                    ow->stored_of_row_i64[lr] = r;
                }
#endif
            }
        }
    } else if (sec_len[5] != 0ULL) {
        rc = SSCM_ECORRUPT;
        goto fail;
    }

    /* Populate `sscm_store` before cross-section checks so `sscm_rbo_pair` can read `St->payload_bytes` */
    St->L.n_cols = G;
    St->L.grid_cols = S;
    St->L.max_value = max_value;
    St->L.col_nnz_exact = (uint8_t)((ah.flags & SSCM_FLAG_COL_NNZ_EXACT) != 0u);
    St->L.has_row_order = (uint8_t)has_row_order;
    St->L.tile_height_shift = th_shift;
    memcpy(St->L.col_cuts, col_cuts_all, sizeof(col_cuts_all));
    memcpy(St->L.wm, wm_all, 64u);
    memcpy(St->L.wl, wl_all, 64u);
    St->L.stored_of_src = NULL;

    St->n_rows = N;
    St->grid_rows = grid_rows;
    St->n_cols = G;
    St->total_nnz = total_nnz;
    St->payload_bytes = data_payload;
    St->ng = (grid_rows + SSCM_ROW_GROUP - 1) / SSCM_ROW_GROUP;
    St->max_tile_cap = max_u;
    St->max_grid_row_nnz = max_grid_row_nnz;
    St->data = NULL;
    St->aux = aux_buf;
    St->stored_of_row_u32 = ow->stored_of_row_u32;
    St->stored_of_row_i64 = ow->stored_of_row_i64;

    if (St->sos_sec.mode == SSCM_SOS_RAW_I32 && G > 0) {
        /* Zero-copy `RAW_I32`: `sec_ptr[4] + 16` is guaranteed 8-byte aligned! */
        St->L.src_of_stored = (const int32_t *)(sec_ptr[4] + 16u);
    } else {
        St->L.src_of_stored = NULL;
    }

    if (fc) {
#ifdef __CPROVER__
        int fc_ok = 1;
        uint64_t sum_gr_nnz = 0ULL;
        uint32_t obs_max_gr_nnz = 0u;
        const int64_t B_span = (int64_t)1 << th_shift;
        for (int64_t gr = 0; gr < grid_rows; gr++) {
            uint32_t gn = sscm_grid_row_nnz_at(St, gr);
            int64_t rem = N - (gr << th_shift);
            int64_t b_rows = rem < B_span ? rem : B_span;
            if ((uint64_t)gn > (uint64_t)active_g * (uint64_t)b_rows) fc_ok = 0;
            uint64_t b0, b1;
            sscm_rbo_pair(St, gr, &b0, &b1);
            uint64_t rlen = b1 - b0;
            if ((gn == 0u && rlen != 0ULL) || (gn > 0u && rlen == 0ULL)) fc_ok = 0;
            uint64_t ex = sscm_pfor64_get(&St->gr_exc_pfor, gr);
            if (gn == 0u && ex != 0ULL) fc_ok = 0;
            if (ex > (~0ULL) - (uint64_t)gn) fc_ok = 0;
            if (gn > obs_max_gr_nnz) obs_max_gr_nnz = gn;
            sum_gr_nnz += gn;
        }
        if (!fc_ok || sum_gr_nnz != total_nnz || obs_max_gr_nnz != max_grid_row_nnz) {
            rc = SSCM_ECORRUPT;
            goto fail;
        }
        if ((ah.flags & SSCM_FLAG_COL_NNZ_EXACT) != 0u) {
            uint64_t sum_cnnz = 0ULL;
            for (int32_t g = 0; g < G; g++) {
                uint64_t cn = sscm_col_nnz_st_at(St, g);
                if (g >= (int32_t)active_g && cn != 0ULL) fc_ok = 0;
                if (cn > (uint64_t)N || cn > total_nnz - sum_cnnz) {
                    fc_ok = 0;
                } else {
                    sum_cnnz += cn;
                }
            }
            if (!fc_ok || sum_cnnz != total_nnz) { rc = SSCM_ECORRUPT; goto fail; }
        }
#else
        uint64_t sum_gr_nnz = 0ULL;
        uint32_t obs_max_gr_nnz = 0u;
        const int64_t B_span = (int64_t)1 << th_shift;
        for (int64_t gr = 0; gr < grid_rows; gr++) {
            uint32_t gn = sscm_grid_row_nnz_at(St, gr);
            int64_t rem = N - (gr << th_shift);
            int64_t b_rows = rem < B_span ? rem : B_span;
            if ((uint64_t)gn > (uint64_t)active_g * (uint64_t)b_rows) { rc = SSCM_ECORRUPT; goto fail; }
            uint64_t b0, b1;
            sscm_rbo_pair(St, gr, &b0, &b1);
            uint64_t rlen = b1 - b0;
            if ((gn == 0u && rlen != 0ULL) || (gn > 0u && rlen == 0ULL)) { rc = SSCM_ECORRUPT; goto fail; }
            uint64_t ex = sscm_pfor64_get(&St->gr_exc_pfor, gr);
            if (gn == 0u && ex != 0ULL) { rc = SSCM_ECORRUPT; goto fail; }
            if (ex > (~0ULL) - (uint64_t)gn) { rc = SSCM_ECORRUPT; goto fail; }
            if (gn > obs_max_gr_nnz) obs_max_gr_nnz = gn;
            sum_gr_nnz += gn;
        }
        if (sum_gr_nnz != total_nnz || obs_max_gr_nnz != max_grid_row_nnz) {
            rc = SSCM_ECORRUPT;
            goto fail;
        }
        if ((ah.flags & SSCM_FLAG_COL_NNZ_EXACT) != 0u) {
            uint64_t sum_cnnz = 0ULL;
            for (int32_t g = 0; g < G; g++) {
                uint64_t cn = sscm_col_nnz_st_at(St, g);
                if (g >= (int32_t)active_g && cn != 0ULL) { rc = SSCM_ECORRUPT; goto fail; }
                if (cn > (uint64_t)N || cn > total_nnz - sum_cnnz) { rc = SSCM_ECORRUPT; goto fail; }
                sum_cnnz += cn;
            }
            if (sum_cnnz != total_nnz) { rc = SSCM_ECORRUPT; goto fail; }
        }
#endif
    }

    if (ah_out) *ah_out = ah;
    return SSCM_OK;

fail:
    *St = (sscm_store){0};
    sscm_store_owned_free(ow);
    return rc;
}

/* Validate `data_buf` and `aux_buf` against Unified Succinct `SSCMAUX\x01`, initialize all 6 succinct
   metadata sections zero-copy in O(1), and populate `St` + `ow`. Caller guarantees both `data_buf` and
   `aux_buf` have `>= 64 + payload_bytes + SSCM_PAD` readable bytes with zeroed trailing `SSCM_PAD` bytes. */
SSCM_UNUSED static int sscm_open_and_validate_store(const uint8_t *data_buf, size_t data_len, const uint8_t *aux_buf,
                                        size_t aux_len, int verify_checksum, sscm_store *St, sscm_store_owned *ow) {
    *St = (sscm_store){0};
    *ow = (sscm_store_owned){0};

    sscm_parsed_hdr dh, ah;
    int rc = sscm_parse_header(data_buf, data_len, SSCM_MAGIC_DATA, SSCM_DATA_FLAG_MASK, verify_checksum, &dh);
    if (rc != SSCM_OK) return rc;
    if (data_len < SSCM_HEADER_BYTES + (size_t)dh.payload_bytes + SSCM_PAD) return SSCM_EINVAL;
    if (verify_checksum) {
        const uint8_t *dtail = data_buf + SSCM_HEADER_BYTES + (size_t)dh.payload_bytes;
#ifdef __CPROVER__
        int dtail_ok = 1;
        for (size_t k = 0u; k < SSCM_PAD; k += 8u) {
            if (load_u64_le(dtail + k) != 0ULL) dtail_ok = 0;
        }
        if (!dtail_ok) return SSCM_ECORRUPT;
#else
        for (size_t k = 0u; k < SSCM_PAD; k += 8u) {
            if (load_u64_le(dtail + k) != 0ULL) return SSCM_ECORRUPT;
        }
#endif
    }

#if defined(__CPROVER__) && defined(SSCM_SKIP_AUX_XXH)
    rc = sscm_init_aux_store(aux_buf, aux_len, 0, dh.payload_bytes, 1, &ah, St, ow);
#else
    rc = sscm_init_aux_store(aux_buf, aux_len, verify_checksum, dh.payload_bytes, 1, &ah, St, ow);
#endif
    if (rc != SSCM_OK) return rc;

    if (dh.grid_cols != ah.grid_cols || dh.n_rows != ah.n_rows || dh.n_cols != ah.n_cols ||
        dh.total_nnz != ah.total_nnz || dh.vmin != ah.vmin ||
        (dh.flags & SSCM_FLAG_MULTIROW_TILES) != (ah.flags & SSCM_FLAG_MULTIROW_TILES)) {
        *St = (sscm_store){0};
        sscm_store_owned_free(ow);
        return SSCM_ECORRUPT;
    }

    St->data = data_buf + SSCM_HEADER_BYTES;
    return SSCM_OK;
}

/* Parallel deep grid-row chunk bitstream validator: verifies every grid-row chunk's `tile_mask`, tile
   headers, container monotonicity/bounds, checkpoints, value block bit-lengths, padding bits == 0,
   and exact agreement with `grid_row_nnz` and `grid_row_sum`. */
typedef struct {
    const sscm_store *St;
    uint64_t *slot_cnnz;
    uint64_t *shared_cnnz;
    int n_slots;
    int use_slot_cnnz;
    int has_col_mu;
    sscm_mutex col_mu;
    atomic_i32 err;
    atomic_i64 bad_row;
} sscm_deep_val_ctx;

/* Verify internal value-block structural invariants (`Q2` popcount/checkpoints, `ovf_mode == 0` strict
   ascending indices & zero base bits, `ovf_mode == 1` mask popcount, checkpoints, & zero base bits,
   and no `uint32` overflow on `vmax_base + 1 + extra`). */
static int sscm_validate_vblock(const uint8_t *buf, size_t vpos, size_t limit, uint32_t m) {
    sscm_vh H;
    size_t vend = sscm_vhdr(buf, vpos, limit, m, &H);
    if (vend != limit) return 0;
    if (H.all_ones) return 1;

#ifdef __CPROVER__
    /* Straight-line boolean accumulation (100% semantically identical to early-return loop below;
     * prevents exponential GOTO-symex DNF path-guard blowup across 22*m nested early returns). */
    int ok = 1;
    const uint32_t ncp_c = (m - 1u) >> 6;
    if (H.np_u == 2u) {
        uint32_t running_q1 = 0u;
        for (uint32_t c = 0; c <= ncp_c; c++) {
            uint32_t o = 64u * c;
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            running_q1 += (uint32_t)popcount64(sscm_get_bits(buf, H.q1pos + o, e));
            if (m > 64u && c < ncp_c) {
                uint32_t cp_v = H.qcw ? (uint32_t)sscm_get_bits(buf, H.q2chk + (size_t)c * H.qcw, H.qcw) : 0u;
                if (cp_v != running_q1) ok = 0;
            }
        }
        if (running_q1 != H.q1_cnt) ok = 0;
    }
    if (ok && H.n_ovf > 0u) {
        if (H.ovf_mode == 1u) {
            uint32_t running_ov = 0u;
            for (uint32_t c = 0; c <= ncp_c; c++) {
                uint32_t o = 64u * c;
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                uint64_t mov = sscm_get_bits(buf, H.pbase + o, e);
                if (mov) {
                    uint64_t base_or = (H.np_u >= 1u) ? sscm_get_bits(buf, H.q1pos + o, e) : 0ULL;
#ifdef SSCM_VERIFY_DIRECT_PLANES
                    if (m <= 5u && o == 0u) {
                        base_or |= sscm_read_planes_col_or_small_m(buf, H.rpos, m, (unsigned)H.k);
                    } else
#endif
                    for (int b = 0; b < (int)H.k; b++) {
                        base_or |= sscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + o, e);
                    }
                    if ((mov & base_or) != 0ULL) ok = 0;
                }
                running_ov += (uint32_t)popcount64(mov);
                if (m > 64u && c < ncp_c) {
                    uint32_t cp_v = H.ovf_cw ? (uint32_t)sscm_get_bits(buf, H.ovf_chk + (size_t)c * H.ovf_cw, H.ovf_cw) : 0u;
                    if (cp_v != running_ov) ok = 0;
                }
            }
            if (running_ov != H.n_ovf) ok = 0;
            if (ok && H.val_w == 32u) {
                for (uint32_t p = 0; p < H.n_ovf; p++) {
                    uint64_t ex = sscm_get_bits(buf, H.ovf_vals + (size_t)p * 32u, 32u);
                    if ((uint64_t)H.vmax_base + 1ULL + ex > 0xFFFFFFFFULL) ok = 0;
                }
            }
        } else {
            unsigned iw = H.idx_w, vw = H.val_w;
            unsigned pe = iw + vw;
            uint32_t prev_oi = 0u;
#ifdef SSCM_VERIFY_DIRECT_PLANES
            uint64_t r_col_or = 0ULL;
            int have_r_col_or = 0;
            if (m <= 5u) {
                r_col_or = sscm_read_planes_col_or_small_m(buf, H.rpos, m, (unsigned)H.k);
                have_r_col_or = 1;
            }
#endif
            for (uint32_t p = 0; p < H.n_ovf; p++) {
                size_t bit_p = H.pbase + (size_t)p * (size_t)pe;
                uint32_t oi;
                uint64_t ex;
                if (pe <= 56u) {
                    uint64_t raw = pe ? sscm_get_bits(buf, bit_p, pe) : 0ULL;
                    oi = iw ? (uint32_t)(raw & sscm_lowmask(iw)) : 0u;
                    ex = vw ? ((raw >> iw) & sscm_lowmask(vw)) : 0ULL;
                } else {
                    oi = iw ? (uint32_t)sscm_get_bits(buf, bit_p, iw) : 0u;
                    ex = vw ? sscm_get_bits(buf, bit_p + iw, vw) : 0ULL;
                }
                if (oi >= m || (p > 0u && oi <= prev_oi)) {
                    ok = 0;
                } else {
                    if ((uint64_t)H.vmax_base + 1ULL + ex > 0xFFFFFFFFULL) ok = 0;
                    uint64_t r_any = (H.np_u >= 1u) ? sscm_get_bits(buf, H.q1pos + oi, 1u) : 0ULL;
#ifdef SSCM_VERIFY_DIRECT_PLANES
                    if (have_r_col_or) {
                        r_any |= (r_col_or >> oi) & 1ULL;
                    } else
#endif
                    for (int b = 0; b < (int)H.k; b++) {
                        r_any |= sscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + oi, 1u);
                    }
                    if (r_any != 0ULL) ok = 0;
                }
                prev_oi = oi;
            }
        }
    }
    return ok;
#else

    const uint32_t ncp = (m - 1u) >> 6;
    if (H.np_u == 2u) {
        uint32_t running_q1 = 0u;
        for (uint32_t c = 0; c <= ncp; c++) {
            uint32_t o = 64u * c;
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            running_q1 += (uint32_t)popcount64(sscm_get_bits(buf, H.q1pos + o, e));
            if (m > 64u && c < ncp) {
                uint32_t cp_v = H.qcw ? (uint32_t)sscm_get_bits(buf, H.q2chk + (size_t)c * H.qcw, H.qcw) : 0u;
                if (cp_v != running_q1) return 0;
            }
        }
        if (running_q1 != H.q1_cnt) return 0;
    }

    if (H.n_ovf > 0u) {
        if (H.ovf_mode == 1u) {
            uint32_t running_ov = 0u;
            for (uint32_t c = 0; c <= ncp; c++) {
                uint32_t o = 64u * c;
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                uint64_t mov = sscm_get_bits(buf, H.pbase + o, e);
                if (mov) {
                    uint64_t base_or = (H.np_u >= 1u) ? sscm_get_bits(buf, H.q1pos + o, e) : 0ULL;
                    for (int b = 0; b < (int)H.k; b++) {
                        base_or |= sscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + o, e);
                    }
                    if ((mov & base_or) != 0ULL) return 0;
                }
                running_ov += (uint32_t)popcount64(mov);
                if (m > 64u && c < ncp) {
                    uint32_t cp_v = H.ovf_cw ? (uint32_t)sscm_get_bits(buf, H.ovf_chk + (size_t)c * H.ovf_cw, H.ovf_cw) : 0u;
                    if (cp_v != running_ov) return 0;
                }
            }
            if (running_ov != H.n_ovf) return 0;
            if (H.val_w == 32u) {
                for (uint32_t p = 0; p < H.n_ovf; p++) {
                    uint64_t ex = sscm_get_bits(buf, H.ovf_vals + (size_t)p * 32u, 32u);
                    if ((uint64_t)H.vmax_base + 1ULL + ex > 0xFFFFFFFFULL) return 0;
                }
            }
        } else {
            unsigned iw = H.idx_w, vw = H.val_w;
            unsigned pe = iw + vw;
            uint32_t prev_oi = 0u;
            for (uint32_t p = 0; p < H.n_ovf; p++) {
                size_t bit_p = H.pbase + (size_t)p * (size_t)pe;
                uint32_t oi;
                uint64_t ex;
                if (pe <= 56u) {
                    uint64_t raw = pe ? sscm_get_bits(buf, bit_p, pe) : 0ULL;
                    oi = iw ? (uint32_t)(raw & sscm_lowmask(iw)) : 0u;
                    ex = vw ? ((raw >> iw) & sscm_lowmask(vw)) : 0ULL;
                } else {
                    oi = iw ? (uint32_t)sscm_get_bits(buf, bit_p, iw) : 0u;
                    ex = vw ? sscm_get_bits(buf, bit_p + iw, vw) : 0ULL;
                }
                if (oi >= m || (p > 0u && oi <= prev_oi)) return 0;
                if ((uint64_t)H.vmax_base + 1ULL + ex > 0xFFFFFFFFULL) return 0;
                if (H.np_u >= 1u && sscm_get_bits(buf, H.q1pos + oi, 1u)) return 0;
                for (int b = 0; b < (int)H.k; b++) {
                    if (sscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + oi, 1u)) return 0;
                }
                prev_oi = oi;
            }
        }
    }
    return 1;
#endif
}

static int sscm_validate_pos_checkpoints(const uint8_t *buf, size_t tile_pos, int tag, uint32_t m, uint32_t U,
                                         const uint32_t *ids, const uint32_t *abs_ids) {
    if (tag == SSCM_TAG_BITMAP64) {
        size_t bpos = sscm_bitmap_bpos(tile_pos, m, U);
        if (sscm_bitmap_pop_range(buf, bpos, 0u, U) != m) return 0;
        if (m > 64u && U > SSCM_BM_CP_MIN_U) {
            uint32_t ncp = (m - 1u) >> 6;
            unsigned pcw = (unsigned)sscm_bw32(U - 1u);
            for (uint32_t c = 0; c < ncp; c++) {
                if ((uint32_t)sscm_get_bits(buf, tile_pos + (size_t)c * pcw, pcw) != ids[64u * (c + 1u)]) return 0;
            }
        }
        return 1;
    }
    if (tag == SSCM_TAG_SEF64) {
        if (m >= U || m <= 64u) return 1;
        uint32_t Z = U - m;
        int l = sscm_sef_l(m, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
        if (max_hq == 0u) return 1;
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(max_hq);
        size_t cp_pos = tile_pos + (size_t)m * (size_t)l;
        for (uint32_t c = 0; c < ncp; c++) {
            uint32_t idx = 64u * (c + 1u);
            uint32_t exp_cp = (ids[idx] - idx) >> l;
            if ((uint32_t)sscm_get_bits(buf, cp_pos + (size_t)c * pcw, pcw) != exp_cp) return 0;
        }
        return 1;
    }
    if (tag == SSCM_TAG_ABSEF64) {
        if (m >= U) return 1;
        if (m > 64u) {
            uint32_t ncp_p = (m - 1u) >> 6;
            unsigned pcw_p = (unsigned)sscm_bw32(U - 1u);
            for (uint32_t c = 0; c < ncp_p; c++) {
                if ((uint32_t)sscm_get_bits(buf, tile_pos + (size_t)c * pcw_p, pcw_p) != ids[64u * (c + 1u)]) return 0;
            }
        }
        uint32_t z = U - m;
        if (z > 64u) {
            int l_a = sscm_sef_l(z, U);
            uint32_t max_hq_a = (uint32_t)((uint64_t)m >> l_a);
            if (max_hq_a > 0u) {
                uint32_t ncp_a = (z - 1u) >> 6;
                unsigned pcw_a = (unsigned)sscm_bw32(max_hq_a);
                size_t cp_a = sscm_absef_sefpos(tile_pos, m, U) + (size_t)z * (size_t)l_a;
                for (uint32_t c = 0; c < ncp_a; c++) {
                    uint32_t idx = 64u * (c + 1u);
                    uint32_t exp_cp = (abs_ids[idx] - idx) >> l_a;
                    if ((uint32_t)sscm_get_bits(buf, cp_a + (size_t)c * pcw_a, pcw_a) != exp_cp) return 0;
                }
            }
        }
        return 1;
    }
    return 0;
}

static void sscm_deep_val_item(void *vctx, int64_t g, sscm_scratch *sc) {
    sscm_deep_val_ctx *ctx = (sscm_deep_val_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_layout *L = &St->L;
    const unsigned th_shift = L->tile_height_shift;
    const uint32_t th_mask = (1u << th_shift) - 1u;
    const int64_t n_gr = St->grid_rows;
    const int32_t G = L->n_cols;
    uint64_t *l_cnnz = NULL;
    int merge_extra = 0;
    if (ctx->use_slot_cnnz && sc->slot >= 0 && sc->slot < ctx->n_slots) {
        l_cnnz = ctx->slot_cnnz + (size_t)sc->slot * (size_t)G;
    } else if (ctx->shared_cnnz && sc->extra && G > 0) {
        l_cnnz = (uint64_t *)sc->extra;
        memset(l_cnnz, 0, (size_t)G * sizeof(uint64_t));
        merge_extra = 1;
    }
    int64_t r0 = g * SSCM_ROW_GROUP;
    int64_t r1 = r0 + SSCM_ROW_GROUP < n_gr ? r0 + SSCM_ROW_GROUP : n_gr;
#ifdef __CPROVER__
    for (int64_t gr = r0; gr < r1; gr++) {
        if (!atomic_get32(&ctx->err)) {
            int row_ok = 1;
            uint64_t b0, b1;
            sscm_rbo_pair(St, gr, &b0, &b1);
            uint32_t gr_nnz = sscm_grid_row_nnz_at(St, gr);
            uint64_t gr_sum = sscm_grid_row_sum_at(St, gr);
            if (gr_nnz == 0u) {
                if (b0 != b1 || gr_sum != 0ULL) row_ok = 0;
            } else if (b0 >= b1) {
                row_ok = 0;
            } else {
                sscm_rec R;
                const uint8_t *buf = th_shift ? sscm_rec_open_tr(St, gr, ~0ULL, &R) : sscm_rec_open(St, gr, &R);
                if (R.corrupt || R.tile_mask == 0ULL) row_ok = 0;
                if (row_ok) {
                    unsigned pad = (unsigned)((8u - (R.end_bit & 7u)) & 7u);
                    if (((size_t)(R.end_bit + pad) >> 3) != (size_t)(b1 - b0)) row_ok = 0;
                    if (row_ok && pad && sscm_get_bits(buf, R.end_bit, pad) != 0ULL) row_ok = 0;
                }
                int64_t rem_rows = St->n_rows - (gr << th_shift);
                uint32_t valid_b = (rem_rows < ((int64_t)1 << th_shift)) ? (uint32_t)rem_rows : (1u << th_shift);

                uint32_t row_nnz = 0u;
                uint64_t row_tot = 0ULL;
                uint64_t scan_mk = row_ok ? R.tile_mask : 0ULL;
                for (uint64_t mk = scan_mk; mk; mk &= mk - 1ULL) {
                    if (row_ok) {
                        int s = ctz64(mk);
                        uint32_t glo = (uint32_t)L->col_cuts[s];
                        uint32_t U = sscm_tile_width(St, s) << th_shift;
                        int tag = R.tag[s];
                        if (tag == SSCM_TAG_SEF64 && 2ULL * (uint64_t)R.tile_nnz[s] > (uint64_t)U) row_ok = 0;
                        if (tag == SSCM_TAG_ABSEF64 && 2ULL * (uint64_t)R.tile_nnz[s] <= (uint64_t)U) row_ok = 0;
                        if (row_ok) {
                            size_t vpos = 0u;
                            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, &vpos);
                            if (R.corrupt || m != R.tile_nnz[s]) row_ok = 0;
                            if (row_ok && !sscm_validate_pos_checkpoints(buf, R.tile_pos[s], tag, m, U, sc->ids, sc->x)) row_ok = 0;
                            if (row_ok && !sscm_validate_vblock(buf, vpos, R.tile_end[s], m)) row_ok = 0;
                            if (row_ok) {
                                for (uint32_t j = 0; j < m; j++) {
                                    if (sc->ids[j] >= U || (j > 0u && sc->ids[j] <= sc->ids[j - 1u])) {
                                        row_ok = 0;
                                    } else {
                                        if (th_shift && (sc->ids[j] & th_mask) >= valid_b) row_ok = 0;
                                        if (sc->vals[j] == 0u || sc->vals[j] > L->max_value) row_ok = 0;
                                        row_tot += sc->vals[j];
                                        if (row_ok && l_cnnz) l_cnnz[glo + (sc->ids[j] >> th_shift)]++;
                                    }
                                }
                                row_nnz += m;
                            }
                        }
                    }
                }
                if (row_ok && (row_nnz != gr_nnz || row_tot != gr_sum)) row_ok = 0;
            }
            if (!row_ok) {
                atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                atomic_set64(&ctx->bad_row, gr);
            }
        }
    }
#else
    for (int64_t gr = r0; gr < r1; gr++) {
        if (atomic_get32(&ctx->err)) return;
        uint64_t b0, b1;
        sscm_rbo_pair(St, gr, &b0, &b1);
        uint32_t gr_nnz = sscm_grid_row_nnz_at(St, gr);
        uint64_t gr_sum = sscm_grid_row_sum_at(St, gr);
        if (gr_nnz == 0u) {
            if (b0 != b1 || gr_sum != 0ULL) goto bad;
            continue;
        }
        if (b0 >= b1) goto bad;
        sscm_rec R;
        const uint8_t *buf = th_shift ? sscm_rec_open_tr(St, gr, ~0ULL, &R) : sscm_rec_open(St, gr, &R);
        if (R.corrupt || R.tile_mask == 0ULL) goto bad;
        unsigned pad = (unsigned)((8u - (R.end_bit & 7u)) & 7u);
        if (((size_t)(R.end_bit + pad) >> 3) != (size_t)(b1 - b0)) goto bad;
        if (pad && sscm_get_bits(buf, R.end_bit, pad) != 0ULL) goto bad;

        int64_t rem_rows = St->n_rows - (gr << th_shift);
        uint32_t valid_b = (rem_rows < ((int64_t)1 << th_shift)) ? (uint32_t)rem_rows : (1u << th_shift);

        uint32_t row_nnz = 0u;
        uint64_t row_tot = 0ULL;
        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)L->col_cuts[s];
            uint32_t U = sscm_tile_width(St, s) << th_shift;
            int tag = R.tag[s];
            if (tag == SSCM_TAG_SEF64 && 2ULL * (uint64_t)R.tile_nnz[s] > (uint64_t)U) goto bad;
            if (tag == SSCM_TAG_ABSEF64 && 2ULL * (uint64_t)R.tile_nnz[s] <= (uint64_t)U) goto bad;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, &vpos);
            if (R.corrupt || m != R.tile_nnz[s]) goto bad;
            if (!sscm_validate_pos_checkpoints(buf, R.tile_pos[s], tag, m, U, sc->ids, sc->x)) goto bad;
            if (!sscm_validate_vblock(buf, vpos, R.tile_end[s], m)) goto bad;
            for (uint32_t j = 0; j < m; j++) {
                if (sc->ids[j] >= U || (j > 0u && sc->ids[j] <= sc->ids[j - 1u])) goto bad;
                if (th_shift && (sc->ids[j] & th_mask) >= valid_b) goto bad;
                if (sc->vals[j] == 0u || sc->vals[j] > L->max_value) goto bad;
                row_tot += sc->vals[j];
                if (l_cnnz) l_cnnz[glo + (sc->ids[j] >> th_shift)]++;
            }
            row_nnz += m;
        }
        if (row_nnz != gr_nnz || row_tot != gr_sum) goto bad;
        if (sscm_job_stop_often(sc)) return;
        continue;
    bad:
        atomic_claim32(&ctx->err, SSCM_ECORRUPT);
        atomic_set64(&ctx->bad_row, gr);
        return;
    }
#endif
    if (merge_extra && ctx->has_col_mu && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->col_mu);
        for (int32_t c = 0; c < G; c++) ctx->shared_cnnz[c] += l_cnnz[c];
        mutex_unlock(&ctx->col_mu);
    }
}

SSCM_UNUSED static int sscm_validate_grid_rows(const sscm_store *St, int nthreads, int64_t *bad_row_out) {
    if (bad_row_out) *bad_row_out = -1;
    if (St->n_rows == 0 || St->total_nnz == 0ULL) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    if ((int64_t)nt > St->ng) nt = (int)(St->ng > 0 ? St->ng : 1);
    const int32_t G = St->L.n_cols;
    const int check_cnnz = (St->L.col_nnz_exact != 0u && G > 0);
    const int n_slots = nt + 2;

    sscm_deep_val_ctx ctx = {0};
    ctx.St = St;
    ctx.n_slots = n_slots;
    ctx.err = 0;
    ctx.bad_row = -1;

    size_t extra_bytes = 0u;
    if (check_cnnz) {
        size_t slot_elems = (size_t)n_slots * (size_t)G;
        if (slot_elems <= ((size_t)32 << 20) / sizeof(uint64_t)) {
            ctx.slot_cnnz = (uint64_t *)calloc(slot_elems, sizeof(uint64_t));
            if (!ctx.slot_cnnz) return SSCM_ENOMEM;
            ctx.use_slot_cnnz = 1;
        } else {
            ctx.shared_cnnz = (uint64_t *)calloc((size_t)G, sizeof(uint64_t));
            if (!ctx.shared_cnnz) return SSCM_ENOMEM;
            mutex_init(&ctx.col_mu);
            ctx.has_col_mu = 1;
            extra_bytes = (size_t)G * sizeof(uint64_t);
        }
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), extra_bytes};
    int rc = sscm_parallel_for(St->ng, nt, sscm_deep_val_item, &ctx, &spec);
    if (rc == 0 && !atomic_get32(&ctx.err) && check_cnnz) {
        uint64_t *obs = ctx.use_slot_cnnz ? ctx.slot_cnnz : ctx.shared_cnnz;
        if (ctx.use_slot_cnnz) {
            for (int s = 1; s < n_slots; s++) {
                const uint64_t *src = ctx.slot_cnnz + (size_t)s * (size_t)G;
                for (int32_t c = 0; c < G; c++) obs[c] += src[c];
            }
        }
#ifdef SSCM_CANARY_BUG_8
        (void)obs;
#else
        for (int32_t c = 0; c < G; c++) {
            if (obs[c] != sscm_col_nnz_st_at(St, c)) {
                rc = SSCM_ECORRUPT;
                break;
            }
        }
#endif
    }

    if (ctx.has_col_mu) mutex_destroy(&ctx.col_mu);
    free(ctx.slot_cnnz);
    free(ctx.shared_cnnz);

    if (atomic_get32(&ctx.err)) {
        if (bad_row_out) *bad_row_out = atomic_get64(&ctx.bad_row);
        return SSCM_ECORRUPT;
    }
    return rc;
}

#endif /* SSCM_VALIDATE_C */
