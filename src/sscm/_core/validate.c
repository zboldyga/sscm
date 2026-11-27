/* validate.c: Bounds-checked `FOR-256`/Rice metadata unpacker, framed stream validator (`xxHash64` +
   header/layout/bijection checks), and parallel deep cell-record verifier (`spec/FORMAT.md`). */
#ifndef SSCM_VALIDATE_C
#define SSCM_VALIDATE_C

#include <stdlib.h>
#include <string.h>
#include "xxhash64.h"
#include "decode.h"

/* Bounds-checked `FOR-256`/Rice unpacker (`spec/FORMAT.md` §2).
   Verifies exact byte consumption, padding bits == 0, valid modes `0..55`, and no `uint32` overflow. */
static int sscm_unpack_u32_checked(const uint8_t *buf, size_t buf_len, int64_t n, uint32_t *out) {
    if (n < 0) return SSCM_EINVAL;
    if (n == 0) return (buf_len == 0u) ? SSCM_OK : SSCM_ECORRUPT;
    const size_t bit_limit = buf_len * 8u;
    size_t pos = 0u;
    uint64_t raw = 0ULL;

    for (int64_t i0 = 0; i0 < n; i0 += 256) {
        int cnt = (int)(n - i0 < 256 ? n - i0 : 256);
        if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, 1u, &raw) != 0) return SSCM_ECORRUPT;
        pos += 1u;
        uint32_t mn = 0u;
        if (raw) {
            if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, 5u, &raw) != 0) return SSCM_ECORRUPT;
            pos += 5u;
            unsigned bmn = (unsigned)raw + 1u;
            if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, bmn, &raw) != 0) return SSCM_ECORRUPT;
            pos += bmn;
            mn = (uint32_t)raw;
        }
        if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, 6u, &raw) != 0) return SSCM_ECORRUPT;
        pos += 6u;
        unsigned mode = (unsigned)raw;
        if (mode == 0u) {
            for (int i = 0; i < cnt; i++) out[i0 + i] = mn;
        } else if (mode <= 32u) {
            unsigned b = mode;
            if ((size_t)cnt * (size_t)b > bit_limit - pos) return SSCM_ECORRUPT;
            for (int i = 0; i < cnt; i++) {
                if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, b, &raw) != 0) return SSCM_ECORRUPT;
                pos += b;
                uint64_t v = (uint64_t)mn + raw;
                if (v > 0xFFFFFFFFULL) return SSCM_ECORRUPT;
                out[i0 + i] = (uint32_t)v;
            }
        } else if (mode <= 55u) {
            unsigned k = mode - 33u;
            uint32_t rems[256];
            if (k > 0u) {
                if ((size_t)cnt * (size_t)k > bit_limit - pos) return SSCM_ECORRUPT;
                for (int i = 0; i < cnt; i++) {
                    if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, k, &raw) != 0) return SSCM_ECORRUPT;
                    pos += k;
                    rems[i] = (uint32_t)raw;
                }
            } else {
                memset(rems, 0, sizeof(uint32_t) * (size_t)cnt);
            }
            for (int i = 0; i < cnt; i++) {
                uint64_t q = 0ULL;
                for (;;) {
                    if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, 1u, &raw) != 0) return SSCM_ECORRUPT;
                    pos += 1u;
                    if (raw == 1ULL) break;
                    if (++q > 65536ULL) return SSCM_ECORRUPT;
                }
                uint64_t v = (uint64_t)mn + (uint64_t)rems[i] + (q << k);
                if (v > 0xFFFFFFFFULL) return SSCM_ECORRUPT;
                out[i0 + i] = (uint32_t)v;
            }
        } else {
            return SSCM_ECORRUPT;
        }
    }

    unsigned pad = (unsigned)((8u - (pos & 7u)) & 7u);
    if (pad) {
        if (sscm_get_bits_safe(buf, buf_len, bit_limit, pos, pad, &raw) != 0) return SSCM_ECORRUPT;
        if (raw != 0ULL) return SSCM_ECORRUPT;
        pos += pad;
    }
    if ((pos >> 3) != buf_len) return SSCM_ECORRUPT;
    return SSCM_OK;
}

typedef struct {
    uint16_t vmaj;
    uint16_t vmin;
    uint8_t endian;
    uint8_t n_tile_cols;
    uint8_t ndense;
    uint8_t flags;
    uint64_t n_rows;
    uint64_t n_cols;
    uint64_t total_nnz;
    uint64_t payload_bytes;
} sscm_parsed_hdr;

static int sscm_parse_header(const uint8_t *buf, size_t len, const uint8_t magic[8], uint8_t flag_mask,
                             int verify_checksum, sscm_parsed_hdr *out) {
    if (len < SSCM_HEADER_BYTES) return SSCM_ECORRUPT;
    if (memcmp(buf, magic, 8) != 0) return SSCM_ECORRUPT;
    uint16_t vmaj = (uint16_t)(buf[8] | ((uint16_t)buf[9] << 8));
    uint16_t vmin = (uint16_t)(buf[10] | ((uint16_t)buf[11] << 8));
    uint8_t end = buf[12];
    uint8_t S = buf[13];
    uint8_t ndense = buf[14];
    uint8_t flags = buf[15];
    if (vmaj != SSCM_VERSION_MAJOR || end != 1u) return SSCM_ECORRUPT;
    if ((flags & ~flag_mask) != 0u) return SSCM_ECORRUPT;
    if (S > SSCM_MAX_TILE_COLS || ndense > S) return SSCM_ECORRUPT;

    uint64_t n_rows = load_u64_le(buf + 16);
    uint64_t n_cols = load_u64_le(buf + 24);
    uint64_t total_nnz = load_u64_le(buf + 32);
    uint64_t payload_bytes = load_u64_le(buf + 40);
    uint64_t payload_xxh = load_u64_le(buf + 48);
    uint64_t header_xxh = load_u64_le(buf + 56);

    if (n_rows > ((uint64_t)1 << 62) || n_cols > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
    if (payload_bytes > len - SSCM_HEADER_BYTES) return SSCM_ECORRUPT;

    /* Check `header_xxh64` unconditionally (`56` bytes = `< 5 ns`)! */
    if (sscm_xxh64(buf, 56u, 0ULL) != header_xxh) return SSCM_ECORRUPT;
    if (verify_checksum) {
        if (sscm_xxh64(buf + SSCM_HEADER_BYTES, (size_t)payload_bytes, 0ULL) != payload_xxh) return SSCM_ECORRUPT;
    }

    out->vmaj = vmaj;
    out->vmin = vmin;
    out->endian = end;
    out->n_tile_cols = S;
    out->ndense = ndense;
    out->flags = flags;
    out->n_rows = n_rows;
    out->n_cols = n_cols;
    out->total_nnz = total_nnz;
    out->payload_bytes = payload_bytes;
    return SSCM_OK;
}

/* Optional heap buffers owned by a loaded `CoreStoreObject` (0 bytes in default Pure mode!) */
typedef struct {
    int32_t *src_of_stored;       /* [G] only when SSCM_AUX_LAZY_SOS=1, else NULL */
    uint32_t *stored_of_row_u32;  /* [N] only when has_row_order == 1 && N <= 0xFFFFFFFF, else NULL */
    int64_t *stored_of_row_i64;   /* [N] only when has_row_order == 1 && N > 0xFFFFFFFF, else NULL */
    size_t heap_bytes;
} sscm_store_owned;

static void sscm_store_owned_free(sscm_store_owned *ow) {
    free(ow->src_of_stored);
    free(ow->stored_of_row_u32);
    free(ow->stored_of_row_i64);
    memset(ow, 0, sizeof(*ow));
}

/* Validate `data_buf` and `aux_buf` against Unified Succinct `SSCMAUX\x01`, initialize all 6 succinct
   metadata sections zero-copy in O(1) (plus full structural & bitset bijection checks when `verify_checksum != 0`),
   and populate `St` + `ow`. Caller guarantees both `data_buf` and `aux_buf` have `>= 64 + payload_bytes + SSCM_PAD`
   readable bytes with zeroed trailing `SSCM_PAD` bytes. */
static int sscm_open_and_validate_store(const uint8_t *data_buf, size_t data_len, const uint8_t *aux_buf,
                                        size_t aux_len, int verify_checksum, sscm_store *St, sscm_store_owned *ow) {
    memset(St, 0, sizeof(*St));
    memset(ow, 0, sizeof(*ow));

    sscm_parsed_hdr dh, ah;
    int rc = sscm_parse_header(data_buf, data_len, SSCM_MAGIC_DATA, SSCM_DATA_FLAG_MASK, verify_checksum, &dh);
    if (rc != SSCM_OK) return rc;
    rc = sscm_parse_header(aux_buf, aux_len, SSCM_MAGIC_AUX, SSCM_AUX_FLAG_MASK, verify_checksum, &ah);
    if (rc != SSCM_OK) return rc;

    if (dh.n_tile_cols != ah.n_tile_cols || dh.ndense != ah.ndense || dh.n_rows != ah.n_rows || dh.n_cols != ah.n_cols ||
        dh.total_nnz != ah.total_nnz || dh.vmin != ah.vmin) {
        return SSCM_ECORRUPT;
    }
    if ((dh.flags & SSCM_FLAG_POS_MODE) != (ah.flags & SSCM_FLAG_POS_MODE)) return SSCM_ECORRUPT;
    if ((dh.flags & SSCM_FLAG_ROW_TILES) != (ah.flags & SSCM_FLAG_ROW_TILES)) return SSCM_ECORRUPT;
    if (ah.payload_bytes < SSCM_AUX_TABLE_BYTES || (ah.payload_bytes & 7ULL) != 0ULL) return SSCM_ECORRUPT;
    if (data_len < SSCM_HEADER_BYTES + (size_t)dh.payload_bytes + SSCM_PAD) return SSCM_EINVAL;
    if (aux_len < SSCM_HEADER_BYTES + (size_t)ah.payload_bytes + SSCM_PAD) return SSCM_EINVAL;

    if (verify_checksum) {
        const uint8_t *dtail = data_buf + SSCM_HEADER_BYTES + (size_t)dh.payload_bytes;
        const uint8_t *atail = aux_buf + SSCM_HEADER_BYTES + (size_t)ah.payload_bytes;
        for (size_t k = 0u; k < SSCM_PAD; k += 8u) {
            if (load_u64_le(dtail + k) != 0ULL || load_u64_le(atail + k) != 0ULL) return SSCM_ECORRUPT;
        }
    }

    const int64_t N = (int64_t)dh.n_rows;
    const int32_t G = (int32_t)dh.n_cols;
    const int S = (int)dh.n_tile_cols;
    const int ndense = (int)dh.ndense;
    const uint64_t total_nnz = dh.total_nnz;
    const int has_row_tiles = (ah.flags & SSCM_FLAG_ROW_TILES) != 0u;

    if (total_nnz == 0ULL && (S != 0 || ndense != 0 || dh.payload_bytes != 0ULL)) return SSCM_ECORRUPT;
    if (total_nnz > 0ULL && S == 0) return SSCM_ECORRUPT;
    if (N == 0 || G == 0) {
        if (total_nnz != 0ULL) return SSCM_ECORRUPT;
    } else if (total_nnz / (uint64_t)G > (uint64_t)N ||
               (total_nnz / (uint64_t)G == (uint64_t)N && (total_nnz % (uint64_t)G) != 0ULL)) {
        return SSCM_ECORRUPT;
    }
    if (total_nnz > 0ULL && dh.payload_bytes == 0ULL) return SSCM_ECORRUPT;

    /* Parse 480-byte fixed layout table (`aux_buf[64 .. 544]`) */
    const uint8_t *atab = aux_buf + SSCM_HEADER_BYTES;
    uint32_t RG = load_u32_le(atab + 0);
    uint32_t band = load_u32_le(atab + 4);
    uint32_t max_value = load_u32_le(atab + 8);
    uint32_t rsv0 = load_u32_le(atab + 12);
    if (RG < 1u || RG > 0x7FFFFFFFu || band < 1u || band > 0x7FFFFFFFu) return SSCM_ECORRUPT;
    uint8_t tr_shift = 0u;
    if (has_row_tiles) {
        if (rsv0 < 1u || rsv0 > SSCM_MAX_TILE_ROW_SHIFT) return SSCM_ECORRUPT;
        if (N == 0 || G == 0 || total_nnz == 0ULL) return SSCM_ECORRUPT;
        if (((uint64_t)(uint32_t)G << rsv0) > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
        tr_shift = (uint8_t)rsv0;
    } else {
        if (rsv0 != 0u) return SSCM_ECORRUPT;
    }
    const int64_t n_tile_rows = sscm_calc_n_tile_rows(N, tr_shift);
    if ((total_nnz == 0ULL && max_value != 0u) || (total_nnz > 0ULL && max_value == 0u)) return SSCM_ECORRUPT;

    int32_t tile_col_cuts_all[65];
    for (int i = 0; i < 65; i++) tile_col_cuts_all[i] = (int32_t)load_u32_le(atab + 16 + 4 * i);
    const uint8_t *wm_all = atab + 276;
    const uint8_t *wl_all = atab + 340;
    uint32_t max_tile_row_nnz = load_u32_le(atab + 404);
    uint64_t sec_len[6];
    uint64_t sec_sum = SSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 6; i++) {
        sec_len[i] = load_u64_le(atab + 408 + 8 * i);
        if ((sec_len[i] & 7ULL) != 0ULL) return SSCM_ECORRUPT;
        if (sec_len[i] > ah.payload_bytes - sec_sum) return SSCM_ECORRUPT;
        sec_sum += sec_len[i];
    }
    if (sec_sum != ah.payload_bytes) return SSCM_ECORRUPT;
    for (int i = 0; i < 3; i++) {
        if (load_u64_le(atab + 456 + 8 * i) != 0ULL) return SSCM_ECORRUPT;
    }

    if (tile_col_cuts_all[0] != 0 || tile_col_cuts_all[S] > G) return SSCM_ECORRUPT;
    uint32_t max_u = 0u;
    for (int s = 0; s < S; s++) {
        if (tile_col_cuts_all[s + 1] <= tile_col_cuts_all[s]) return SSCM_ECORRUPT;
        uint64_t u64 = (uint64_t)(uint32_t)(tile_col_cuts_all[s + 1] - tile_col_cuts_all[s]) << tr_shift;
        if (u64 > 0x7FFFFFFFULL) return SSCM_ECORRUPT;
        uint32_t u = (uint32_t)u64;
        if (u > max_u) max_u = u;
        if (wm_all[s] > 32u || wl_all[s] < 1u || wl_all[s] > 32u) return SSCM_ECORRUPT;
        if (has_row_tiles) {
            uint64_t max_m = (wm_all[s] == 32u) ? 0xFFFFFFFFULL : (1ULL << wm_all[s]);
            if ((uint64_t)u > max_m) return SSCM_ECORRUPT;
        }
    }
    for (int s = S + 1; s < 65; s++) if (tile_col_cuts_all[s] != 0) return SSCM_ECORRUPT;
    for (int s = S; s < 64; s++) if (wm_all[s] != 0u || wl_all[s] != 0u) return SSCM_ECORRUPT;

    const uint32_t active_g = (uint32_t)tile_col_cuts_all[S];
    const uint64_t max_possible_tr_nnz = (uint64_t)active_g << tr_shift;
    if (total_nnz == 0ULL) {
        if (max_tile_row_nnz != 0u) return SSCM_ECORRUPT;
    } else {
        if (max_tile_row_nnz < 1u || (uint64_t)max_tile_row_nnz > max_possible_tr_nnz ||
            (uint64_t)max_tile_row_nnz > total_nnz) {
            return SSCM_ECORRUPT;
        }
        uint64_t min_max_nnz = (total_nnz - 1ULL) / (uint64_t)n_tile_rows + 1ULL;
        if ((uint64_t)max_tile_row_nnz < min_max_nnz) return SSCM_ECORRUPT;
    }

    const int has_row_order = (ah.flags & SSCM_FLAG_HAS_ROW_ORDER) != 0u;
    const uint8_t *sec_ptr[6];
    size_t off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        sec_ptr[i] = aux_buf + off;
        off += (size_t)sec_len[i];
    }

    /* Always validate SSCMAUX\x01 section headers, block offsets, bounds, bijections, and strict
       intra-tile `src_of_stored` monotonicity even when `verify_checksum == 0` (which skips only
       the O(data_bytes) payload xxHash64 & 64B tail scan on warm opens). */
    const int fc = 1;

    /* Section 0: LFOR-64 `tile_row_byte_off[0..n_tile_rows]` */
    rc = sscm_lfor64_init(&St->rbo, sec_ptr[0], (size_t)sec_len[0], n_tile_rows, dh.payload_bytes, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 1: PFOR-64 `cell_nnz[n_tile_rows]` */
    rc = sscm_pfor64_init(&St->cnnz_pfor, sec_ptr[1], (size_t)sec_len[1], n_tile_rows,
                          max_possible_tr_nnz > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : max_possible_tr_nnz, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 2: PFOR-64 `cell_excess[n_tile_rows]` */
    rc = sscm_pfor64_init(&St->cexc_pfor, sec_ptr[2], (size_t)sec_len[2], n_tile_rows, ~0ULL, fc);
    if (rc != SSCM_OK) goto fail;

    /* Section 3: PFOR-64 `gene_nnz_st[G]` */
    uint64_t max_gnnz = ((ah.flags & SSCM_FLAG_GENE_NNZ_EXACT) != 0u) ? (uint64_t)N : ~0ULL;
    rc = sscm_pfor64_init(&St->gnnz_pfor, sec_ptr[3], (size_t)sec_len[3], G, max_gnnz, fc);
    if (rc != SSCM_OK) goto fail;
    if ((ah.flags & SSCM_FLAG_GENE_NNZ_EXACT) != 0u && St->gnnz_pfor.n_stored > (uint64_t)active_g) {
        if (St->gnnz_pfor.mode != SSCM_PFOR_CONST || St->gnnz_pfor.const_val != 0ULL) {
            rc = SSCM_ECORRUPT;
            goto fail;
        }
    }

    /* Section 4: Tile-SEF-64 / RAW_I32 `src_of_stored[G]` */
    rc = sscm_sos_init(&St->sos_sec, sec_ptr[4], (size_t)sec_len[4], G, S, tile_col_cuts_all, fc);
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
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_u32[lr] != 0xFFFFFFFFu) {
                        rc = SSCM_ECORRUPT;
                        goto fail;
                    }
                    ow->stored_of_row_u32[lr] = (uint32_t)r;
                }
            } else {
                size_t sz = (size_t)N * sizeof(int64_t);
                ow->stored_of_row_i64 = (int64_t *)malloc(sz);
                if (!ow->stored_of_row_i64) { rc = SSCM_ENOMEM; goto fail; }
                ow->heap_bytes += sz;
                for (int64_t r = 0; r < N; r++) ow->stored_of_row_i64[r] = -1;
                for (int64_t r = 0; r < N; r++) {
                    uint64_t lr = sscm_pfor64_get(&St->rord_pfor, r);
                    if (lr >= (uint64_t)N || ow->stored_of_row_i64[lr] != -1) {
                        rc = SSCM_ECORRUPT;
                        goto fail;
                    }
                    ow->stored_of_row_i64[lr] = r;
                }
            }
        }
    } else if (sec_len[5] != 0ULL) {
        rc = SSCM_ECORRUPT;
        goto fail;
    }

    /* Populate `sscm_store` before cross-section checks so `sscm_rbo_pair` can read `St->payload_bytes` */
    St->L.G = G;
    St->L.n_tile_cols = S;
    St->L.ndense = ndense;
    St->L.RG = (int32_t)RG;
    St->L.band = (int32_t)band;
    St->L.max_value = max_value;
    St->L.pos_mode = (uint8_t)((ah.flags & SSCM_FLAG_POS_MODE) != 0u);
    St->L.gene_nnz_exact = (uint8_t)((ah.flags & SSCM_FLAG_GENE_NNZ_EXACT) != 0u);
    St->L.has_row_order = (uint8_t)has_row_order;
    St->L.tile_row_shift = tr_shift;
    memcpy(St->L.tile_col_cuts, tile_col_cuts_all, sizeof(tile_col_cuts_all));
    memcpy(St->L.wm, wm_all, 64u);
    memcpy(St->L.wl, wl_all, 64u);
    St->L.stored_of_src = NULL;

    St->n_rows = N;
    St->n_tile_rows = n_tile_rows;
    St->n_cols = G;
    St->total_nnz = total_nnz;
    St->payload_bytes = dh.payload_bytes;
    St->ng = (n_tile_rows + (int64_t)RG - 1) / (int64_t)RG;
    St->max_tile_u = max_u;
    St->max_tile_row_nnz = max_tile_row_nnz;
    St->data = data_buf + SSCM_HEADER_BYTES;
    St->aux = aux_buf;
    St->stored_of_row_u32 = ow->stored_of_row_u32;
    St->stored_of_row_i64 = ow->stored_of_row_i64;

    if (St->sos_sec.mode == SSCM_SOS_RAW_I32 && G > 0) {
        /* Zero-copy `RAW_I32`: `sec_ptr[4] + 16` is guaranteed 8-byte aligned! */
        St->L.src_of_stored = (const int32_t *)(sec_ptr[4] + 16u);
    } else if (sscm_env_lazy_sos() && G > 0) {
        size_t sz = (size_t)G * sizeof(int32_t);
        ow->src_of_stored = (int32_t *)malloc(sz);
        if (!ow->src_of_stored) { rc = SSCM_ENOMEM; goto fail; }
        ow->heap_bytes += sz;
        sscm_sos_decode_range(St, G, 1, ow->src_of_stored);
        St->L.src_of_stored = ow->src_of_stored;
    } else {
        St->L.src_of_stored = NULL;
    }

    if (fc) {
        uint64_t sum_cnnz = 0ULL;
        uint32_t obs_max_cnnz = 0u;
        const int64_t B_span = (int64_t)1 << tr_shift;
        for (int64_t r = 0; r < n_tile_rows; r++) {
            uint32_t cn = sscm_cell_nnz_at(St, r);
            int64_t rem = N - (r << tr_shift);
            int64_t b_rows = rem < B_span ? rem : B_span;
            if ((uint64_t)cn > (uint64_t)active_g * (uint64_t)b_rows) { rc = SSCM_ECORRUPT; goto fail; }
            uint64_t b0, b1;
            sscm_rbo_pair(St, r, &b0, &b1);
            uint64_t rlen = b1 - b0;
            if ((cn == 0u && rlen != 0ULL) || (cn > 0u && rlen == 0ULL)) { rc = SSCM_ECORRUPT; goto fail; }
            uint64_t ex = sscm_pfor64_get(&St->cexc_pfor, r);
            if (cn == 0u && ex != 0ULL) { rc = SSCM_ECORRUPT; goto fail; }
            if (ex > (~0ULL) - (uint64_t)cn) { rc = SSCM_ECORRUPT; goto fail; }
            if (cn > obs_max_cnnz) obs_max_cnnz = cn;
            sum_cnnz += cn;
        }
        if (sum_cnnz != total_nnz || obs_max_cnnz != max_tile_row_nnz) {
            rc = SSCM_ECORRUPT;
            goto fail;
        }
        if ((ah.flags & SSCM_FLAG_GENE_NNZ_EXACT) != 0u) {
            uint64_t sum_gnnz = 0ULL;
            for (int32_t g = 0; g < G; g++) {
                uint64_t gn = sscm_gene_nnz_st_at(St, g);
                if (g >= (int32_t)active_g && gn != 0ULL) { rc = SSCM_ECORRUPT; goto fail; }
                sum_gnnz += gn;
            }
            if (sum_gnnz != total_nnz) { rc = SSCM_ECORRUPT; goto fail; }
        }
    }

    return SSCM_OK;

fail:
    memset(St, 0, sizeof(*St));
    sscm_store_owned_free(ow);
    return rc;
}

/* Parallel deep cell-record bitstream validator: verifies every cell record's `tile_mask`, tile
   headers, container monotonicity/bounds, checkpoints, value block bit-lengths, padding bits == 0,
   and exact agreement with `cell_nnz` and `cell_total`. */
typedef struct {
    const sscm_store *S;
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
}

static int sscm_validate_pos_checkpoints(const uint8_t *buf, size_t seg_pos, int tag, uint32_t m, uint32_t U,
                                         const uint32_t *ids, const uint32_t *abs_ids) {
    if (tag == SSCM_TAG_BITMAP64) {
        size_t bpos = sscm_bitmap_bpos(seg_pos, m, U);
        if (sscm_bitmap_pop_range(buf, bpos, 0u, U) != m) return 0;
        if (m > 64u && U > 1024u) {
            uint32_t ncp = (m - 1u) >> 6;
            unsigned pcw = (unsigned)sscm_bw32(U - 1u);
            for (uint32_t c = 0; c < ncp; c++) {
                if ((uint32_t)sscm_get_bits(buf, seg_pos + (size_t)c * pcw, pcw) != ids[64u * (c + 1u)]) return 0;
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
        size_t cp_pos = seg_pos + (size_t)m * (size_t)l;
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
                if ((uint32_t)sscm_get_bits(buf, seg_pos + (size_t)c * pcw_p, pcw_p) != ids[64u * (c + 1u)]) return 0;
            }
        }
        uint32_t z = U - m;
        if (z > 64u) {
            int l_a = sscm_sef_l(z, U);
            uint32_t max_hq_a = (uint32_t)((uint64_t)m >> l_a);
            if (max_hq_a > 0u) {
                uint32_t ncp_a = (z - 1u) >> 6;
                unsigned pcw_a = (unsigned)sscm_bw32(max_hq_a);
                size_t cp_a = sscm_absef_sefpos(seg_pos, m, U) + (size_t)z * (size_t)l_a;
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
    const sscm_store *St = ctx->S;
    const sscm_layout *L = &St->L;
    const unsigned tr_shift = L->tile_row_shift;
    const uint32_t tr_mask = (1u << tr_shift) - 1u;
    const int64_t n_rec = St->n_tile_rows;
    int64_t r0 = g * L->RG;
    int64_t r1 = r0 + L->RG < n_rec ? r0 + L->RG : n_rec;
    for (int64_t r = r0; r < r1; r++) {
        if (atomic_get32(&ctx->err)) return;
        uint64_t b0, b1;
        sscm_rbo_pair(St, r, &b0, &b1);
        uint32_t cnnz_r = sscm_cell_nnz_at(St, r);
        uint64_t ctot_r = sscm_cell_total_at(St, r);
        if (cnnz_r == 0u) {
            if (b0 != b1 || ctot_r != 0ULL) goto bad;
            continue;
        }
        if (b0 >= b1) goto bad;
        sscm_rec R;
        const uint8_t *buf = tr_shift ? sscm_rec_open_tr(St, r, ~0ULL, &R) : sscm_rec_open(St, r, &R);
        if (R.corrupt || R.tile_mask == 0ULL) goto bad;
        unsigned pad = (unsigned)((8u - (R.end_bit & 7u)) & 7u);
        if (((size_t)(R.end_bit + pad) >> 3) != (size_t)(b1 - b0)) goto bad;
        if (pad && sscm_get_bits(buf, R.end_bit, pad) != 0ULL) goto bad;

        int64_t rem_rows = St->n_rows - (r << tr_shift);
        uint32_t valid_b = (rem_rows < ((int64_t)1 << tr_shift)) ? (uint32_t)rem_rows : (1u << tr_shift);

        uint32_t row_nnz = 0u;
        uint64_t row_tot = 0ULL;
        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t U = sscm_tile_cols(St, s) << tr_shift;
            int tag = R.tag[s];
            if (s < L->ndense && tag != SSCM_TAG_BITMAP64) goto bad;
            if (tag == SSCM_TAG_SEF64 && 2ULL * (uint64_t)R.m[s] > (uint64_t)U) goto bad;
            if (tag == SSCM_TAG_ABSEF64 && 2ULL * (uint64_t)R.m[s] <= (uint64_t)U) goto bad;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, &vpos);
            if (R.corrupt || m != R.m[s]) goto bad;
            if (!sscm_validate_pos_checkpoints(buf, R.tile_off[s], tag, m, U, sc->ids, sc->x)) goto bad;
            if (!sscm_validate_vblock(buf, vpos, R.tile_end[s], m)) goto bad;
            for (uint32_t j = 0; j < m; j++) {
                if (sc->ids[j] >= U || (j > 0u && sc->ids[j] <= sc->ids[j - 1u])) goto bad;
                if (tr_shift && (sc->ids[j] & tr_mask) >= valid_b) goto bad;
                if (sc->vals[j] == 0u || sc->vals[j] > L->max_value) goto bad;
                row_tot += sc->vals[j];
            }
            row_nnz += m;
        }
        if (row_nnz != cnnz_r || row_tot != ctot_r) goto bad;
        if (sscm_job_stop_often(sc)) return;
        continue;
    bad:
        atomic_claim32(&ctx->err, SSCM_ECORRUPT);
        atomic_set64(&ctx->bad_row, r);
        return;
    }
}

static int sscm_validate_records(const sscm_store *St, int nthreads, int64_t *bad_row_out) {
    if (bad_row_out) *bad_row_out = -1;
    if (St->n_rows == 0 || St->total_nnz == 0ULL) return SSCM_OK;
    sscm_deep_val_ctx ctx;
    ctx.S = St;
    ctx.err = 0;
    ctx.bad_row = -1;
    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = sscm_parallel_for(St->ng, nthreads, sscm_deep_val_item, &ctx, &spec);
    if (rc != 0) return rc;
    if (atomic_get32(&ctx.err)) {
        if (bad_row_out) *bad_row_out = atomic_get64(&ctx.bad_row);
        return SSCM_ECORRUPT;
    }
    return SSCM_OK;
}

#endif /* SSCM_VALIDATE_C */
