/* validate.c: Bounds-checked `FOR-256`/Rice metadata unpacker, framed stream validator (`xxHash64` +
   header/layout/bijection checks), and parallel deep cell-record verifier (`spec/FORMAT.md`). */
#ifndef CSCM_VALIDATE_C
#define CSCM_VALIDATE_C

#include <stdlib.h>
#include <string.h>
#include "xxhash64.h"
#include "decode.h"

/* Bounds-checked `FOR-256`/Rice unpacker (`spec/FORMAT.md` §2).
   Verifies exact byte consumption, padding bits == 0, valid modes `0..55`, and no `uint32` overflow. */
static int cscm_unpack_u32_checked(const uint8_t *buf, size_t buf_len, int64_t n, uint32_t *out) {
    if (n < 0) return CSCM_EINVAL;
    if (n == 0) return (buf_len == 0u) ? CSCM_OK : CSCM_ECORRUPT;
    const size_t bit_limit = buf_len * 8u;
    size_t pos = 0u;
    uint64_t raw = 0ULL;

    for (int64_t i0 = 0; i0 < n; i0 += 256) {
        int cnt = (int)(n - i0 < 256 ? n - i0 : 256);
        if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, 1u, &raw) != 0) return CSCM_ECORRUPT;
        pos += 1u;
        uint32_t mn = 0u;
        if (raw) {
            if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, 5u, &raw) != 0) return CSCM_ECORRUPT;
            pos += 5u;
            unsigned bmn = (unsigned)raw + 1u;
            if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, bmn, &raw) != 0) return CSCM_ECORRUPT;
            pos += bmn;
            mn = (uint32_t)raw;
        }
        if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, 6u, &raw) != 0) return CSCM_ECORRUPT;
        pos += 6u;
        unsigned mode = (unsigned)raw;
        if (mode == 0u) {
            for (int i = 0; i < cnt; i++) out[i0 + i] = mn;
        } else if (mode <= 32u) {
            unsigned b = mode;
            if ((size_t)cnt * (size_t)b > bit_limit - pos) return CSCM_ECORRUPT;
            for (int i = 0; i < cnt; i++) {
                if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, b, &raw) != 0) return CSCM_ECORRUPT;
                pos += b;
                uint64_t v = (uint64_t)mn + raw;
                if (v > 0xFFFFFFFFULL) return CSCM_ECORRUPT;
                out[i0 + i] = (uint32_t)v;
            }
        } else if (mode <= 55u) {
            unsigned k = mode - 33u;
            uint32_t rems[256];
            if (k > 0u) {
                if ((size_t)cnt * (size_t)k > bit_limit - pos) return CSCM_ECORRUPT;
                for (int i = 0; i < cnt; i++) {
                    if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, k, &raw) != 0) return CSCM_ECORRUPT;
                    pos += k;
                    rems[i] = (uint32_t)raw;
                }
            } else {
                memset(rems, 0, sizeof(uint32_t) * (size_t)cnt);
            }
            for (int i = 0; i < cnt; i++) {
                uint64_t q = 0ULL;
                for (;;) {
                    if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, 1u, &raw) != 0) return CSCM_ECORRUPT;
                    pos += 1u;
                    if (raw == 1ULL) break;
                    if (++q > 65536ULL) return CSCM_ECORRUPT;
                }
                uint64_t v = (uint64_t)mn + (uint64_t)rems[i] + (q << k);
                if (v > 0xFFFFFFFFULL) return CSCM_ECORRUPT;
                out[i0 + i] = (uint32_t)v;
            }
        } else {
            return CSCM_ECORRUPT;
        }
    }

    unsigned pad = (unsigned)((8u - (pos & 7u)) & 7u);
    if (pad) {
        if (cscm_get_bits_safe(buf, buf_len, bit_limit, pos, pad, &raw) != 0) return CSCM_ECORRUPT;
        if (raw != 0ULL) return CSCM_ECORRUPT;
        pos += pad;
    }
    if ((pos >> 3) != buf_len) return CSCM_ECORRUPT;
    return CSCM_OK;
}

typedef struct {
    uint16_t vmaj;
    uint16_t vmin;
    uint8_t endian;
    uint8_t S;
    uint8_t ndense;
    uint8_t flags;
    uint64_t n_rows;
    uint64_t n_cols;
    uint64_t total_nnz;
    uint64_t payload_bytes;
} cscm_parsed_hdr;

static int cscm_parse_header(const uint8_t *buf, size_t len, const uint8_t magic[8], uint8_t flag_mask,
                             int verify_checksum, cscm_parsed_hdr *out) {
    if (len < CSCM_HEADER_BYTES) return CSCM_ECORRUPT;
    if (memcmp(buf, magic, 8) != 0) return CSCM_ECORRUPT;
    uint16_t vmaj = (uint16_t)(buf[8] | ((uint16_t)buf[9] << 8));
    uint16_t vmin = (uint16_t)(buf[10] | ((uint16_t)buf[11] << 8));
    uint8_t end = buf[12];
    uint8_t S = buf[13];
    uint8_t ndense = buf[14];
    uint8_t flags = buf[15];
    if (vmaj != CSCM_VERSION_MAJOR || end != 1u) return CSCM_ECORRUPT;
    if ((flags & ~flag_mask) != 0u) return CSCM_ECORRUPT;
    if (S > CSCM_MAX_SEG || ndense > S) return CSCM_ECORRUPT;

    uint64_t n_rows = load_u64_le(buf + 16);
    uint64_t n_cols = load_u64_le(buf + 24);
    uint64_t total_nnz = load_u64_le(buf + 32);
    uint64_t payload_bytes = load_u64_le(buf + 40);
    uint64_t payload_xxh = load_u64_le(buf + 48);
    uint64_t header_xxh = load_u64_le(buf + 56);

    if (n_rows > ((uint64_t)1 << 62) || n_cols > 0x7FFFFFFFULL) return CSCM_ECORRUPT;
    if (payload_bytes > len - CSCM_HEADER_BYTES) return CSCM_ECORRUPT;

    /* Check `header_xxh64` unconditionally (`56` bytes = `< 5 ns`)! */
    if (cscm_xxh64(buf, 56u, 0ULL) != header_xxh) return CSCM_ECORRUPT;
    if (verify_checksum) {
        if (cscm_xxh64(buf + CSCM_HEADER_BYTES, (size_t)payload_bytes, 0ULL) != payload_xxh) return CSCM_ECORRUPT;
    }

    out->vmaj = vmaj;
    out->vmin = vmin;
    out->endian = end;
    out->S = S;
    out->ndense = ndense;
    out->flags = flags;
    out->n_rows = n_rows;
    out->n_cols = n_cols;
    out->total_nnz = total_nnz;
    out->payload_bytes = payload_bytes;
    return CSCM_OK;
}

/* Allocated metadata buffers owned by a loaded `StoreObject` */
typedef struct {
    int32_t *src_of_stored;  /* [G] */
    int32_t *stored_of_src;  /* [G] */
    uint64_t *row_byte_off;  /* [N + 1] */
    uint32_t *cell_nnz;      /* [N] */
    uint64_t *cell_total;    /* [N] */
    uint64_t *gene_nnz_st;   /* [G] */
    int64_t *row_of_stored;  /* [N] or NULL */
    int64_t *stored_of_row;  /* [N] or NULL */
} cscm_store_owned;

static void cscm_store_owned_free(cscm_store_owned *ow) {
    free(ow->src_of_stored);
    free(ow->stored_of_src);
    free(ow->row_byte_off);
    free(ow->cell_nnz);
    free(ow->cell_total);
    free(ow->gene_nnz_st);
    free(ow->row_of_stored);
    free(ow->stored_of_row);
    memset(ow, 0, sizeof(*ow));
}

/* Validate `data_buf` and `aux_buf` against `spec/FORMAT.md`, unpack all 6 metadata sections,
   and populate `St` + `ow`. Caller guarantees `data_buf` has `>= 64 + data_payload_bytes + CSCM_PAD`
   readable bytes with zeroed trailing `CSCM_PAD` bytes. */
static int cscm_open_and_validate_store(const uint8_t *data_buf, size_t data_len, const uint8_t *aux_buf,
                                        size_t aux_len, int verify_checksum, cscm_store *St, cscm_store_owned *ow) {
    memset(St, 0, sizeof(*St));
    memset(ow, 0, sizeof(*ow));

    cscm_parsed_hdr dh, ah;
    int rc = cscm_parse_header(data_buf, data_len, CSCM_MAGIC_DATA, CSCM_DATA_FLAG_MASK, verify_checksum, &dh);
    if (rc != CSCM_OK) return rc;
    rc = cscm_parse_header(aux_buf, aux_len, CSCM_MAGIC_AUX, CSCM_AUX_FLAG_MASK, verify_checksum, &ah);
    if (rc != CSCM_OK) return rc;

    if (dh.S != ah.S || dh.ndense != ah.ndense || dh.n_rows != ah.n_rows || dh.n_cols != ah.n_cols ||
        dh.total_nnz != ah.total_nnz) {
        return CSCM_ECORRUPT;
    }
    if ((dh.flags & CSCM_FLAG_POS_MODE) != (ah.flags & CSCM_FLAG_POS_MODE)) return CSCM_ECORRUPT;
    if (ah.payload_bytes < CSCM_AUX_TABLE_BYTES) return CSCM_ECORRUPT;
    if (data_len < CSCM_HEADER_BYTES + (size_t)dh.payload_bytes + CSCM_PAD) return CSCM_EINVAL;

    const int64_t N = (int64_t)dh.n_rows;
    const int32_t G = (int32_t)dh.n_cols;
    const int S = (int)dh.S;
    const int ndense = (int)dh.ndense;
    const uint64_t total_nnz = dh.total_nnz;

    if (total_nnz == 0ULL && (S != 0 || ndense != 0 || dh.payload_bytes != 0ULL)) return CSCM_ECORRUPT;
    if (total_nnz > 0ULL && S == 0) return CSCM_ECORRUPT;
    if (N == 0 || G == 0) {
        if (total_nnz != 0ULL) return CSCM_ECORRUPT;
    } else if (total_nnz / (uint64_t)G > (uint64_t)N ||
               (total_nnz / (uint64_t)G == (uint64_t)N && (total_nnz % (uint64_t)G) != 0ULL)) {
        return CSCM_ECORRUPT;
    }
    if (total_nnz > 0ULL && dh.payload_bytes == 0ULL) return CSCM_ECORRUPT;

    /* Parse 480-byte fixed layout table (`aux_buf[64 .. 544]`) */
    const uint8_t *atab = aux_buf + CSCM_HEADER_BYTES;
    uint32_t RG = load_u32_le(atab + 0);
    uint32_t band = load_u32_le(atab + 4);
    uint32_t max_value = load_u32_le(atab + 8);
    uint32_t rsv0 = load_u32_le(atab + 12);
    if (RG < 1u || RG > 0x7FFFFFFFu || band < 1u || band > 0x7FFFFFFFu || rsv0 != 0u) return CSCM_ECORRUPT;
    if ((total_nnz == 0ULL && max_value != 0u) || (total_nnz > 0ULL && max_value == 0u)) return CSCM_ECORRUPT;

    int32_t seg_lo_all[65];
    for (int i = 0; i < 65; i++) seg_lo_all[i] = (int32_t)load_u32_le(atab + 16 + 4 * i);
    const uint8_t *wm_all = atab + 276;
    const uint8_t *wl_all = atab + 340;
    uint32_t rsv1 = load_u32_le(atab + 404);
    if (rsv1 != 0u) return CSCM_ECORRUPT;
    uint64_t sec_len[6];
    uint64_t sec_sum = CSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 6; i++) {
        sec_len[i] = load_u64_le(atab + 408 + 8 * i);
        if (sec_len[i] > ah.payload_bytes - sec_sum) return CSCM_ECORRUPT;
        sec_sum += sec_len[i];
    }
    if (sec_sum != ah.payload_bytes) return CSCM_ECORRUPT;
    for (int i = 0; i < 3; i++) {
        if (load_u64_le(atab + 456 + 8 * i) != 0ULL) return CSCM_ECORRUPT;
    }

    if (seg_lo_all[0] != 0 || seg_lo_all[S] > G) return CSCM_ECORRUPT;
    uint32_t max_u = 0u;
    for (int s = 0; s < S; s++) {
        if (seg_lo_all[s + 1] <= seg_lo_all[s]) return CSCM_ECORRUPT;
        uint32_t u = (uint32_t)(seg_lo_all[s + 1] - seg_lo_all[s]);
        if (u > max_u) max_u = u;
        if (wm_all[s] > 32u || wl_all[s] < 1u || wl_all[s] > 32u) return CSCM_ECORRUPT;
    }
    for (int s = S + 1; s < 65; s++) if (seg_lo_all[s] != 0) return CSCM_ECORRUPT;
    for (int s = S; s < 64; s++) if (wm_all[s] != 0u || wl_all[s] != 0u) return CSCM_ECORRUPT;

    const int has_row_order = (ah.flags & CSCM_FLAG_HAS_ROW_ORDER) != 0u;
    const int row_order_u64 = (ah.flags & CSCM_FLAG_ROW_ORDER_U64) != 0u;
    const int cell_exc_u64 = (ah.flags & CSCM_FLAG_CELL_EXC_U64) != 0u;
    const int gene_nnz_u64 = (ah.flags & CSCM_FLAG_GENE_NNZ_U64) != 0u;

    /* Pre-malloc decompression-bomb guard: every FOR-256 block of <= 256 elements consumes >= 7 bits. */
    if (N > 0) {
        uint64_t nblk = ((uint64_t)(N - 1) >> 8) + 1ULL;
        uint64_t min_bytes = (nblk * 7ULL + 7ULL) >> 3;
        if (sec_len[0] < min_bytes || sec_len[1] < min_bytes) return CSCM_ECORRUPT;
    }
    if (G > 0) {
        uint64_t gblk = ((uint64_t)(G - 1) >> 8) + 1ULL;
        uint64_t min_bytes = (gblk * 7ULL + 7ULL) >> 3;
        if (sec_len[4] < min_bytes) return CSCM_ECORRUPT;
    }

    /* Allocate metadata arrays */
    size_t n_alloc = (size_t)(N > 0 ? N : 1);
    size_t g_alloc = (size_t)(G > 0 ? G : 1);
    ow->row_byte_off = (uint64_t *)malloc(sizeof(uint64_t) * ((size_t)N + 1u));
    ow->cell_nnz = (uint32_t *)malloc(sizeof(uint32_t) * n_alloc);
    ow->cell_total = (uint64_t *)malloc(sizeof(uint64_t) * n_alloc);
    ow->gene_nnz_st = (uint64_t *)malloc(sizeof(uint64_t) * g_alloc);
    ow->src_of_stored = (int32_t *)malloc(sizeof(int32_t) * g_alloc);
    ow->stored_of_src = (int32_t *)malloc(sizeof(int32_t) * g_alloc);
    uint32_t *tmp_u32 = (uint32_t *)malloc(sizeof(uint32_t) * (n_alloc > g_alloc ? n_alloc : g_alloc));
    if (!ow->row_byte_off || !ow->cell_nnz || !ow->cell_total || !ow->gene_nnz_st || !ow->src_of_stored ||
        !ow->stored_of_src || !tmp_u32) {
        free(tmp_u32);
        cscm_store_owned_free(ow);
        return CSCM_ENOMEM;
    }

    const uint8_t *sec_ptr[6];
    size_t off = CSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        sec_ptr[i] = aux_buf + off;
        off += (size_t)sec_len[i];
    }

    /* Section 0: `row_byte_len` -> `row_byte_off` */
    rc = cscm_unpack_u32_checked(sec_ptr[0], (size_t)sec_len[0], N, tmp_u32);
    if (rc != CSCM_OK) goto fail;
    ow->row_byte_off[0] = 0ULL;
    for (int64_t r = 0; r < N; r++) {
        ow->row_byte_off[r + 1] = ow->row_byte_off[r] + (uint64_t)tmp_u32[r];
    }
    if (ow->row_byte_off[N] != dh.payload_bytes) {
        rc = CSCM_ECORRUPT;
        goto fail;
    }

    /* Section 1: `cell_nnz` */
    rc = cscm_unpack_u32_checked(sec_ptr[1], (size_t)sec_len[1], N, ow->cell_nnz);
    if (rc != CSCM_OK) goto fail;
    uint64_t sum_cnnz = 0ULL;
    uint32_t active_g = (uint32_t)seg_lo_all[S];
    for (int64_t r = 0; r < N; r++) {
        uint32_t cn = ow->cell_nnz[r];
        if (cn > active_g) { rc = CSCM_ECORRUPT; goto fail; }
        uint64_t rlen = ow->row_byte_off[r + 1] - ow->row_byte_off[r];
        if ((cn == 0u && rlen != 0ULL) || (cn > 0u && rlen == 0ULL)) { rc = CSCM_ECORRUPT; goto fail; }
        sum_cnnz += cn;
    }
    if (sum_cnnz != total_nnz) { rc = CSCM_ECORRUPT; goto fail; }

    /* Section 2: `cell_excess` -> `cell_total` */
    if (cell_exc_u64) {
        if (sec_len[2] != (uint64_t)N * 8ULL) { rc = CSCM_ECORRUPT; goto fail; }
        for (int64_t r = 0; r < N; r++) {
            uint64_t ex = load_u64_le(sec_ptr[2] + (size_t)r * 8u);
            if (ow->cell_nnz[r] == 0u && ex != 0ULL) { rc = CSCM_ECORRUPT; goto fail; }
            if (ex > (~0ULL) - (uint64_t)ow->cell_nnz[r]) { rc = CSCM_ECORRUPT; goto fail; }
            ow->cell_total[r] = (uint64_t)ow->cell_nnz[r] + ex;
        }
    } else {
        rc = cscm_unpack_u32_checked(sec_ptr[2], (size_t)sec_len[2], N, tmp_u32);
        if (rc != CSCM_OK) goto fail;
        for (int64_t r = 0; r < N; r++) {
            if (ow->cell_nnz[r] == 0u && tmp_u32[r] != 0u) { rc = CSCM_ECORRUPT; goto fail; }
            ow->cell_total[r] = (uint64_t)ow->cell_nnz[r] + (uint64_t)tmp_u32[r];
        }
    }

    /* Section 3: `gene_nnz_st` */
    if (gene_nnz_u64) {
        if (sec_len[3] != (uint64_t)G * 8ULL) { rc = CSCM_ECORRUPT; goto fail; }
        for (int32_t g = 0; g < G; g++) {
            uint64_t gn = load_u64_le(sec_ptr[3] + (size_t)g * 8u);
            if (gn > (uint64_t)N) { rc = CSCM_ECORRUPT; goto fail; }
            ow->gene_nnz_st[g] = gn;
        }
    } else {
        rc = cscm_unpack_u32_checked(sec_ptr[3], (size_t)sec_len[3], G, tmp_u32);
        if (rc != CSCM_OK) goto fail;
        for (int32_t g = 0; g < G; g++) {
            if ((uint64_t)tmp_u32[g] > (uint64_t)N) { rc = CSCM_ECORRUPT; goto fail; }
            ow->gene_nnz_st[g] = (uint64_t)tmp_u32[g];
        }
    }
    if ((ah.flags & CSCM_FLAG_GENE_NNZ_EXACT) != 0u) {
        uint64_t sum_gnnz = 0ULL;
        for (int32_t g = 0; g < G; g++) {
            if (g >= seg_lo_all[S] && ow->gene_nnz_st[g] != 0ULL) { rc = CSCM_ECORRUPT; goto fail; }
            sum_gnnz += ow->gene_nnz_st[g];
        }
        if (sum_gnnz != total_nnz) { rc = CSCM_ECORRUPT; goto fail; }
    }

    /* Section 4: `src_of_stored` -> verify bijection & intra-segment ascending order -> invert to `stored_of_src` */
    rc = cscm_unpack_u32_checked(sec_ptr[4], (size_t)sec_len[4], G, tmp_u32);
    if (rc != CSCM_OK) goto fail;
    for (int32_t g = 0; g < G; g++) ow->stored_of_src[g] = -1;
    for (int32_t g = 0; g < G; g++) {
        uint32_t sg = tmp_u32[g];
        if (sg >= (uint32_t)G || ow->stored_of_src[sg] != -1) { rc = CSCM_ECORRUPT; goto fail; }
        ow->src_of_stored[g] = (int32_t)sg;
        ow->stored_of_src[sg] = g;
    }
    for (int s = 0; s < S; s++) {
        for (int32_t g = seg_lo_all[s] + 1; g < seg_lo_all[s + 1]; g++) {
            if (ow->src_of_stored[g] <= ow->src_of_stored[g - 1]) { rc = CSCM_ECORRUPT; goto fail; }
        }
    }

    /* Section 5: optional `row_order` */
    if (has_row_order) {
        ow->row_of_stored = (int64_t *)malloc(sizeof(int64_t) * n_alloc);
        ow->stored_of_row = (int64_t *)malloc(sizeof(int64_t) * n_alloc);
        if (!ow->row_of_stored || !ow->stored_of_row) { rc = CSCM_ENOMEM; goto fail; }
        for (int64_t r = 0; r < N; r++) ow->stored_of_row[r] = -1;
        if (row_order_u64) {
            if (sec_len[5] != (uint64_t)N * 8ULL) { rc = CSCM_ECORRUPT; goto fail; }
            for (int64_t r = 0; r < N; r++) {
                uint64_t lr = load_u64_le(sec_ptr[5] + (size_t)r * 8u);
                if (lr >= (uint64_t)N || ow->stored_of_row[lr] != -1) { rc = CSCM_ECORRUPT; goto fail; }
                ow->row_of_stored[r] = (int64_t)lr;
                ow->stored_of_row[lr] = r;
            }
        } else {
            rc = cscm_unpack_u32_checked(sec_ptr[5], (size_t)sec_len[5], N, tmp_u32);
            if (rc != CSCM_OK) goto fail;
            for (int64_t r = 0; r < N; r++) {
                uint32_t lr = tmp_u32[r];
                if ((uint64_t)lr >= (uint64_t)N || ow->stored_of_row[lr] != -1) { rc = CSCM_ECORRUPT; goto fail; }
                ow->row_of_stored[r] = (int64_t)lr;
                ow->stored_of_row[lr] = r;
            }
        }
    } else if (sec_len[5] != 0ULL) {
        rc = CSCM_ECORRUPT;
        goto fail;
    }

    free(tmp_u32);

    /* Populate `cscm_store` */
    St->L.G = G;
    St->L.S = S;
    St->L.ndense = ndense;
    St->L.RG = (int32_t)RG;
    St->L.band = (int32_t)band;
    St->L.max_value = max_value;
    St->L.pos_mode = (uint8_t)((ah.flags & CSCM_FLAG_POS_MODE) != 0u);
    St->L.gene_nnz_exact = (uint8_t)((ah.flags & CSCM_FLAG_GENE_NNZ_EXACT) != 0u);
    St->L.has_row_order = (uint8_t)has_row_order;
    memcpy(St->L.seg_lo, seg_lo_all, sizeof(seg_lo_all));
    memcpy(St->L.wm, wm_all, 64u);
    memcpy(St->L.wl, wl_all, 64u);
    St->L.src_of_stored = ow->src_of_stored;
    St->L.stored_of_src = ow->stored_of_src;

    St->n_rows = N;
    St->n_cols = G;
    St->total_nnz = total_nnz;
    St->payload_bytes = dh.payload_bytes;
    St->ng = (N + (int64_t)RG - 1) / (int64_t)RG;
    St->max_seg_u = max_u;
    St->data = data_buf + CSCM_HEADER_BYTES;
    St->row_byte_off = ow->row_byte_off;
    St->cell_nnz = ow->cell_nnz;
    St->cell_total = ow->cell_total;
    St->gene_nnz_st = ow->gene_nnz_st;
    St->row_of_stored = ow->row_of_stored;
    St->stored_of_row = ow->stored_of_row;
    return CSCM_OK;

fail:
    free(tmp_u32);
    cscm_store_owned_free(ow);
    return rc;
}

/* Parallel deep cell-record bitstream validator: verifies every cell record's `seg_mask`, segment
   headers, container monotonicity/bounds, checkpoints, value block bit-lengths, padding bits == 0,
   and exact agreement with `cell_nnz` and `cell_total`. */
typedef struct {
    const cscm_store *S;
    atomic_i32 err;
    atomic_i64 bad_row;
} cscm_deep_val_ctx;

/* Verify internal value-block structural invariants (`Q2` popcount/checkpoints, `ovf_mode == 0` strict
   ascending indices & zero base bits, `ovf_mode == 1` mask popcount, checkpoints, & zero base bits,
   and no `uint32` overflow on `vmax_base + 1 + extra`). */
static int cscm_validate_vblock(const uint8_t *buf, size_t vpos, size_t limit, uint32_t m) {
    cscm_vh H;
    size_t vend = cscm_vhdr(buf, vpos, limit, m, &H);
    if (vend != limit) return 0;
    if (H.all_ones) return 1;

    const uint32_t ncp = (m - 1u) >> 6;
    if (H.np_u == 2u) {
        uint32_t running_q1 = 0u;
        for (uint32_t c = 0; c <= ncp; c++) {
            uint32_t o = 64u * c;
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            running_q1 += (uint32_t)popcount64(cscm_get_bits(buf, H.q1pos + o, e));
            if (m > 64u && c < ncp) {
                uint32_t cp_v = H.qcw ? (uint32_t)cscm_get_bits(buf, H.q2chk + (size_t)c * H.qcw, H.qcw) : 0u;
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
                uint64_t mov = cscm_get_bits(buf, H.pbase + o, e);
                if (mov) {
                    uint64_t base_or = (H.np_u >= 1u) ? cscm_get_bits(buf, H.q1pos + o, e) : 0ULL;
                    for (int b = 0; b < (int)H.k; b++) {
                        base_or |= cscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + o, e);
                    }
                    if ((mov & base_or) != 0ULL) return 0;
                }
                running_ov += (uint32_t)popcount64(mov);
                if (m > 64u && c < ncp) {
                    uint32_t cp_v = H.ovf_cw ? (uint32_t)cscm_get_bits(buf, H.ovf_chk + (size_t)c * H.ovf_cw, H.ovf_cw) : 0u;
                    if (cp_v != running_ov) return 0;
                }
            }
            if (running_ov != H.n_ovf) return 0;
            if (H.val_w == 32u) {
                for (uint32_t p = 0; p < H.n_ovf; p++) {
                    uint64_t ex = cscm_get_bits(buf, H.ovf_vals + (size_t)p * 32u, 32u);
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
                    uint64_t raw = pe ? cscm_get_bits(buf, bit_p, pe) : 0ULL;
                    oi = iw ? (uint32_t)(raw & cscm_lowmask(iw)) : 0u;
                    ex = vw ? ((raw >> iw) & cscm_lowmask(vw)) : 0ULL;
                } else {
                    oi = iw ? (uint32_t)cscm_get_bits(buf, bit_p, iw) : 0u;
                    ex = vw ? cscm_get_bits(buf, bit_p + iw, vw) : 0ULL;
                }
                if (oi >= m || (p > 0u && oi <= prev_oi)) return 0;
                if ((uint64_t)H.vmax_base + 1ULL + ex > 0xFFFFFFFFULL) return 0;
                if (H.np_u >= 1u && cscm_get_bits(buf, H.q1pos + oi, 1u)) return 0;
                for (int b = 0; b < (int)H.k; b++) {
                    if (cscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + oi, 1u)) return 0;
                }
                prev_oi = oi;
            }
        }
    }
    return 1;
}

static int cscm_validate_pos_checkpoints(const uint8_t *buf, size_t seg_pos, int tag, uint32_t m, uint32_t U,
                                         const uint32_t *ids, const uint32_t *abs_ids) {
    if (tag == CSCM_TAG_BITMAP64) {
        size_t bpos = cscm_bitmap_bpos(seg_pos, m, U);
        if (cscm_bitmap_pop_range(buf, bpos, 0u, U) != m) return 0;
        if (m > 64u && U > 1024u) {
            uint32_t ncp = (m - 1u) >> 6;
            unsigned pcw = (unsigned)cscm_bw32(U - 1u);
            for (uint32_t c = 0; c < ncp; c++) {
                if ((uint32_t)cscm_get_bits(buf, seg_pos + (size_t)c * pcw, pcw) != ids[64u * (c + 1u)]) return 0;
            }
        }
        return 1;
    }
    if (tag == CSCM_TAG_SEF64) {
        if (m >= U || m <= 64u) return 1;
        uint32_t Z = U - m;
        int l = cscm_sef_l(m, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
        if (max_hq == 0u) return 1;
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (unsigned)cscm_bw32(max_hq);
        size_t cp_pos = seg_pos + (size_t)m * (size_t)l;
        for (uint32_t c = 0; c < ncp; c++) {
            uint32_t idx = 64u * (c + 1u);
            uint32_t exp_cp = (ids[idx] - idx) >> l;
            if ((uint32_t)cscm_get_bits(buf, cp_pos + (size_t)c * pcw, pcw) != exp_cp) return 0;
        }
        return 1;
    }
    if (tag == CSCM_TAG_ABSEF64) {
        if (m >= U) return 1;
        if (m > 64u) {
            uint32_t ncp_p = (m - 1u) >> 6;
            unsigned pcw_p = (unsigned)cscm_bw32(U - 1u);
            for (uint32_t c = 0; c < ncp_p; c++) {
                if ((uint32_t)cscm_get_bits(buf, seg_pos + (size_t)c * pcw_p, pcw_p) != ids[64u * (c + 1u)]) return 0;
            }
        }
        uint32_t z = U - m;
        if (z > 64u) {
            int l_a = cscm_sef_l(z, U);
            uint32_t max_hq_a = (uint32_t)((uint64_t)m >> l_a);
            if (max_hq_a > 0u) {
                uint32_t ncp_a = (z - 1u) >> 6;
                unsigned pcw_a = (unsigned)cscm_bw32(max_hq_a);
                size_t cp_a = cscm_absef_sefpos(seg_pos, m, U) + (size_t)z * (size_t)l_a;
                for (uint32_t c = 0; c < ncp_a; c++) {
                    uint32_t idx = 64u * (c + 1u);
                    uint32_t exp_cp = (abs_ids[idx] - idx) >> l_a;
                    if ((uint32_t)cscm_get_bits(buf, cp_a + (size_t)c * pcw_a, pcw_a) != exp_cp) return 0;
                }
            }
        }
        return 1;
    }
    return 0;
}

static void cscm_deep_val_item(void *vctx, int64_t g, cscm_scratch *sc) {
    cscm_deep_val_ctx *ctx = (cscm_deep_val_ctx *)vctx;
    const cscm_store *St = ctx->S;
    const cscm_layout *L = &St->L;
    int64_t r0 = g * L->RG;
    int64_t r1 = r0 + L->RG < St->n_rows ? r0 + L->RG : St->n_rows;
    for (int64_t r = r0; r < r1; r++) {
        if (atomic_get32(&ctx->err)) return;
        uint64_t b0 = St->row_byte_off[r], b1 = St->row_byte_off[r + 1];
        if (St->cell_nnz[r] == 0u) {
            if (b0 != b1 || St->cell_total[r] != 0ULL) goto bad;
            continue;
        }
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open(St, r, &R);
        if (R.corrupt || R.seg_mask == 0ULL) goto bad;
        unsigned pad = (unsigned)((8u - (R.end_bit & 7u)) & 7u);
        if (((size_t)(R.end_bit + pad) >> 3) != (size_t)(b1 - b0)) goto bad;
        if (pad && cscm_get_bits(buf, R.end_bit, pad) != 0ULL) goto bad;

        uint32_t row_nnz = 0u;
        uint64_t row_tot = 0ULL;
        for (uint64_t mk = R.seg_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t U = cscm_seg_u(St, s);
            int tag = R.tag[s];
            if (s < L->ndense && tag != CSCM_TAG_BITMAP64) goto bad;
            if (tag == CSCM_TAG_SEF64 && 2ULL * (uint64_t)R.m[s] > (uint64_t)U) goto bad;
            if (tag == CSCM_TAG_ABSEF64 && 2ULL * (uint64_t)R.m[s] <= (uint64_t)U) goto bad;
            size_t vpos = 0u;
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, &vpos);
            if (R.corrupt || m != R.m[s]) goto bad;
            if (!cscm_validate_pos_checkpoints(buf, R.seg[s], tag, m, U, sc->ids, sc->x)) goto bad;
            if (!cscm_validate_vblock(buf, vpos, R.seg_end[s], m)) goto bad;
            for (uint32_t j = 0; j < m; j++) {
                if (sc->ids[j] >= U || (j > 0u && sc->ids[j] <= sc->ids[j - 1u])) goto bad;
                if (sc->vals[j] == 0u || sc->vals[j] > L->max_value) goto bad;
                row_tot += sc->vals[j];
            }
            row_nnz += m;
        }
        if (row_nnz != St->cell_nnz[r] || row_tot != St->cell_total[r]) goto bad;
        if (cscm_job_stop_often(sc)) return;
        continue;
    bad:
        atomic_claim32(&ctx->err, CSCM_ECORRUPT);
        atomic_set64(&ctx->bad_row, r);
        return;
    }
}

static int cscm_validate_records(const cscm_store *St, int nthreads, int64_t *bad_row_out) {
    if (bad_row_out) *bad_row_out = -1;
    if (St->n_rows == 0 || St->total_nnz == 0ULL) return CSCM_OK;
    cscm_deep_val_ctx ctx;
    ctx.S = St;
    ctx.err = 0;
    ctx.bad_row = -1;
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(St->ng, nthreads, cscm_deep_val_item, &ctx, &spec);
    if (rc != 0) return rc;
    if (atomic_get32(&ctx.err)) {
        if (bad_row_out) *bad_row_out = atomic_get64(&ctx.bad_row);
        return CSCM_ECORRUPT;
    }
    return CSCM_OK;
}

#endif /* CSCM_VALIDATE_C */
