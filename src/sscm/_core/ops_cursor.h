/* ops_cursor.h: Headless pure-C11 row-cursor implementation & C-API v1 helpers (`c_api.h`).
 * Zero `<Python.h>` dependencies; usable both from `module.c` (`PyCapsule` `sscm._C_API`)
 * and from standalone C11 verification / differential harnesses (`SSCM_HEADLESS_C_API_V1`).
 */
#ifndef SSCM_OPS_CURSOR_H
#define SSCM_OPS_CURSOR_H

#include "c_api.h"

struct sscm_row_cursor {
    const sscm_store *St;
    const sscm_view *V;
    const sscm_mono_info *mono;
    sscm_tr_cache *tr_cache;
    sscm_scratch *sc;
    atomic_i32 *err_ptr;
    size_t row_cap;
    int row_const_one;
    sscm_row_lut lut;
};

SSCM_UNUSED static size_t sscm_capi_row_buf_cap(const sscm_store *St, const sscm_view *V) {
    if (!St || !V) return 1u;
    if (V->n_out_cols <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return 1u;
    size_t out_cols = (size_t)V->n_out_cols;
    size_t gr_cap = (size_t)St->max_grid_row_nnz;
    if (!V->has_dup_cols) {
#ifdef __CPROVER__
        if (out_cols <= 16u) return 16u;
#endif
        size_t cap = (out_cols < gr_cap) ? out_cols : gr_cap;
        return cap > 0u ? cap : 1u;
    }
    size_t max_dup = sscm_csr_max_dup(St, V);
    size_t cap = (max_dup > 0u && gr_cap <= out_cols / max_dup) ? (gr_cap * max_dup) : out_cols;
    return cap > 0u ? cap : 1u;
}

SSCM_UNUSED static int sscm_capi_should_stop(sscm_row_cursor *c) {
    if (!c) return 1;
    if (c->err_ptr && atomic_get32(c->err_ptr) != 0) return 1;
    return c->sc ? sscm_job_stop_often(c->sc) : 0;
}

SSCM_UNUSED static void sscm_capi_set_error(sscm_row_cursor *c, int err_code) {
    if (c && c->err_ptr && err_code != 0) {
        atomic_claim32(c->err_ptr, err_code);
    }
}

typedef struct {
    int has_handle;
    sscm_store St_loc;
    const sscm_view *V;
    sscm_mono_info mono;
    size_t row_cap;
    int row_const_one;
    int has_tr;
    sscm_tr_cache caches[SSCM_MAXT + 2];
    sscm_c_api_item_fn fn;
    void *user_ctx;
    atomic_i32 err;
} sscm_capi_pf_ctx;

static void sscm_capi_pf_worker(void *vpctx, int64_t item, sscm_scratch *sc) {
    sscm_capi_pf_ctx *pctx = (sscm_capi_pf_ctx *)vpctx;
    if (atomic_get32(&pctx->err) != 0) return;

    sscm_row_cursor cur;
    sscm_tr_cache fallback_cache;
    int use_fallback_cache = 0;

    cur.sc = sc;
    cur.err_ptr = &pctx->err;
    cur.lut.valid_mask = 0ULL;
    cur.lut.w1 = 0.0;
    cur.lut.w1_f32 = 0.0f;

    if (pctx->has_handle) {
        cur.St = &pctx->St_loc;
        cur.V = pctx->V;
        cur.mono = &pctx->mono;
        cur.row_cap = pctx->row_cap;
        cur.row_const_one = pctx->row_const_one;
        if (pctx->has_tr) {
            if (sc->slot >= 0 && sc->slot < SSCM_MAXT + 2) {
                cur.tr_cache = &pctx->caches[sc->slot];
            } else {
                sscm_tr_cache_init(&fallback_cache);
                cur.tr_cache = &fallback_cache;
                use_fallback_cache = 1;
            }
        } else {
            cur.tr_cache = NULL;
        }
    } else {
        cur.St = NULL;
        cur.V = NULL;
        cur.mono = NULL;
        cur.tr_cache = NULL;
        cur.row_cap = 0u;
        cur.row_const_one = 0;
    }

    pctx->fn(pctx->user_ctx, item, sc->slot, &cur, sc->extra);

    if (use_fallback_cache) {
        sscm_tr_cache_free(&fallback_cache);
    }
}

SSCM_UNUSED static int sscm_capi_parallel_for_core(
    const sscm_store *St,
    const sscm_view *V,
    int64_t n_items,
    int nthreads,
    size_t extra_scratch,
    sscm_c_api_item_fn fn,
    void *user_ctx
) {
    if (!fn || n_items < 0 || ((St != NULL) != (V != NULL))) return SSCM_EINVAL;
    if (n_items == 0) return SSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    if ((int64_t)nt > n_items) nt = (int)n_items;

    sscm_capi_pf_ctx pctx = {0};
    pctx.has_handle = (St != NULL && V != NULL);
    pctx.fn = fn;
    pctx.user_ctx = user_ctx;
    pctx.err = 0;
    pctx.has_tr = 0;

    int32_t *tmp_sos = NULL;
    sscm_scratch_spec spec = {0u, extra_scratch};

    if (pctx.has_handle) {
        int rc_sos = sscm_store_with_sos(
            St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &pctx.St_loc, &tmp_sos
        );
        if (rc_sos != SSCM_OK) return SSCM_ENOMEM;
        pctx.V = V;
        sscm_build_mono_info(&pctx.St_loc, V, &pctx.mono);
        pctx.row_cap = sscm_capi_row_buf_cap(St, V);
        pctx.row_const_one = (!V->c_post && (V->eval_mode == SSCM_EVAL_RAW || V->eval_mode == SSCM_EVAL_LUT));
        pctx.has_tr = (pctx.St_loc.L.tile_height_shift > 0u);
        if (pctx.has_tr) {
            for (int i = 0; i < SSCM_MAXT + 2; i++) sscm_tr_cache_init(&pctx.caches[i]);
        }
        spec.tile_buf = sscm_tile_buf_len(&pctx.St_loc);
    }

    int rc = sscm_parallel_for(n_items, nt, sscm_capi_pf_worker, &pctx, &spec);

    if (pctx.has_tr) {
        for (int i = 0; i < SSCM_MAXT + 2; i++) sscm_tr_cache_free(&pctx.caches[i]);
    }
    free(tmp_sos);

    int err = atomic_get32(&pctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;
    if (rc == SSCM_OK || rc == SSCM_EINVAL || rc == SSCM_ENOMEM || rc == SSCM_ECORRUPT || rc == SSCM_EINTR) {
        return rc;
    }
    return SSCM_EINVAL;
}

SSCM_UNUSED static size_t sscm_capi_decode_row_f64(
    sscm_row_cursor *c,
    int64_t ro,
    int32_t *out_cols,
    double *out_vals
) {
    if (SSCM_UNLIKELY(!c || !c->St || !c->V || (uint64_t)ro >= (uint64_t)c->V->n_out_rows)) {
        sscm_capi_set_error(c, SSCM_EINVAL);
        return (size_t)-1;
    }
    const sscm_store *St = c->St;
    const sscm_view *V = c->V;
    if (St->total_nnz == 0ULL || V->want_mask == 0ULL || V->n_out_cols <= 0) return 0u;
    if (SSCM_UNLIKELY(!out_cols)) {
        sscm_capi_set_error(c, SSCM_EINVAL);
        return (size_t)-1;
    }

    sscm_scratch *sc = c->sc;
    const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;

    /* ---------------- Case 1: `tile_height == 1` (`tile_height_shift == 0`) ---------------- */
    if (St->L.tile_height_shift == 0u) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        if (SSCM_UNLIKELY(R.corrupt)) {
            sscm_capi_set_error(c, SSCM_ECORRUPT);
            return (size_t)-1;
        }
        uint64_t mk = R.tile_mask & V->want_mask;
        if (!mk) return 0u;

        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&c->lut, V, ro);

        size_t cnt = 0u;
        uint64_t raw_seen = 0ULL;

        /* Fast path 1: positions-only decode without reading value blocks */
        if (out_vals == NULL && !V->has_dup_cols &&
            sscm_row_is_strictly_nonzero_ex(V, c->mono, &c->lut, ro)) {
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, NULL);
                raw_seen += m;
                if (SSCM_UNLIKELY(R.corrupt || raw_seen > (uint64_t)St->max_grid_row_nnz)) {
                    sscm_capi_set_error(c, SSCM_ECORRUPT);
                    return (size_t)-1;
                }
                if (!V->col_of_stored || V->tile_col_all[s]) {
                    for (uint32_t j = 0; j < m; j++) out_cols[cnt++] = cmap[glo + sc->ids[j]];
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cmap[glo + sc->ids[j]];
                        if (co >= 0) out_cols[cnt++] = co;
                    }
                }
            }
            return cnt;
        }

        if (!V->has_dup_cols) {
            double y1 = 0.0;
            if (c->row_const_one) {
                y1 = (V->eval_mode == SSCM_EVAL_RAW)
                         ? sscm_finish_vt(V, 1.0)
                         : sscm_lut_eval_row(&c->lut, V, 1u);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                raw_seen += m;
                if (SSCM_UNLIKELY(R.corrupt || raw_seen > (uint64_t)St->max_grid_row_nnz)) {
                    sscm_capi_set_error(c, SSCM_ECORRUPT);
                    return (size_t)-1;
                }
                if (!m) continue;
                sscm_vh H;
                if (SSCM_UNLIKELY(sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s])) {
                    sscm_capi_set_error(c, SSCM_ECORRUPT);
                    return (size_t)-1;
                }
                const int full_seg = (!V->col_of_stored || V->tile_col_all[s]);

                /* Fast path 2: `H.all_ones && row_const_one` without unpacking value planes */
                if (H.all_ones && c->row_const_one) {
                    if (y1 == 0.0) continue;
                    if (out_vals) {
                        if (full_seg) {
                            for (uint32_t j = 0; j < m; j++) {
                                out_cols[cnt] = cmap[glo + sc->ids[j]];
                                out_vals[cnt] = y1;
                                cnt++;
                            }
                        } else {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cmap[glo + sc->ids[j]];
                                if (co >= 0) {
                                    out_cols[cnt] = co;
                                    out_vals[cnt] = y1;
                                    cnt++;
                                }
                            }
                        }
                    } else if (full_seg) {
                        for (uint32_t j = 0; j < m; j++) out_cols[cnt++] = cmap[glo + sc->ids[j]];
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = cmap[glo + sc->ids[j]];
                            if (co >= 0) out_cols[cnt++] = co;
                        }
                    }
                    continue;
                }

                /* Fast path 3: chunked `sscm_eval_seg_chunk_f64` (full SIMD + 64-entry LUT + selective filter) */
                const uint32_t *eval_ids = sc->ids;
                uint32_t hits = m;
                if (!full_seg) {
                    hits = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        if (cmap[glo + sc->ids[j]] >= 0) {
                            sc->x[hits] = sc->ids[j];
                            sc->aux[hits] = j;
                            hits++;
                        }
                    }
                    if (!hits) continue;
                    eval_ids = sc->x;
                    if (!H.all_ones) {
                        if (hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m) {
                            for (uint32_t h = 0; h < hits; h++) {
                                sc->vals[h] = sscm_value_at_vh(buf, &H, m, sc->aux[h]);
                            }
                        } else {
                            sscm_values_from_vh(buf, &H, m, sc->vals);
                            if (hits < m) {
                                for (uint32_t h = 0; h < hits; h++) sc->vals[h] = sc->vals[sc->aux[h]];
                            }
                        }
                    }
                } else if (!H.all_ones) {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                }

                double vchunk[64];
                for (uint32_t o = 0; o < hits; o += 64u) {
                    unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
                    const uint32_t *vsrc = H.all_ones ? NULL : (sc->vals + o);
                    sscm_eval_seg_chunk_f64(V, &c->lut, ro, glo, eval_ids + o, vsrc, e, 1, vchunk);
                    if (out_vals) {
                        for (unsigned u = 0; u < e; u++) {
                            double y = vchunk[u];
                            if (y != 0.0) {
                                out_cols[cnt] = cmap[glo + eval_ids[o + u]];
                                out_vals[cnt] = y;
                                cnt++;
                            }
                        }
                    } else {
                        for (unsigned u = 0; u < e; u++) {
                            if (vchunk[u] != 0.0) out_cols[cnt++] = cmap[glo + eval_ids[o + u]];
                        }
                    }
                }
            }
            return cnt;
        }

        /* `tile_height == 1` with `V->has_dup_cols` */
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            raw_seen += m;
            if (SSCM_UNLIKELY(R.corrupt || raw_seen > (uint64_t)St->max_grid_row_nnz)) {
                sscm_capi_set_error(c, SSCM_ECORRUPT);
                return (size_t)-1;
            }
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    int32_t co = V->col_dup_out[d];
                    double y = sscm_eval_entry(V, &c->lut, ro, co, sid, rx);
                    if (y != 0.0) {
                        out_cols[cnt] = co;
                        if (out_vals) out_vals[cnt] = y;
                        cnt++;
                    }
                }
            }
        }
        return cnt;
    }

    /* ---------------- Case 2: `tile_height > 1` (`tile_height_shift > 0`) ---------------- */
    if (SSCM_UNLIKELY(!c->tr_cache)) {
        sscm_capi_set_error(c, SSCM_EINVAL);
        return (size_t)-1;
    }
    int64_t sr = sscm_view_stored_row(St, V, ro);
    int lut_inited = 0;
    int pos_only = 0;
    if (out_vals == NULL && !V->has_dup_cols && c->mono && c->mono->active) {
        if (V->eval_mode == SSCM_EVAL_LUT) {
            sscm_lut_init(&c->lut, V, ro);
            lut_inited = 1;
        }
        pos_only = sscm_row_is_strictly_nonzero_ex(V, c->mono, &c->lut, ro);
    }

    int share = sscm_tr_share_next(St, V, ro, V->n_out_rows, sr);
    const int32_t *sids = NULL;
    const uint32_t *vals = NULL;
    uint32_t m = 0u;
    int grc = sscm_tr_get_row(c->tr_cache, St, sr, V->want_mask, !pos_only, share, sc, &sids, &vals, &m);
    if (SSCM_UNLIKELY(grc != SSCM_OK)) {
        sscm_capi_set_error(c, grc);
        return (size_t)-1;
    }
    if (SSCM_UNLIKELY(c->tr_cache->corrupt || (uint64_t)m > (uint64_t)St->max_grid_row_nnz)) {
        sscm_capi_set_error(c, SSCM_ECORRUPT);
        return (size_t)-1;
    }
    if (!m) return 0u;

    size_t cnt = 0u;
    if (pos_only) {
        if (!V->col_of_stored) {
            for (uint32_t j = 0; j < m; j++) out_cols[cnt++] = cmap[sids[j]];
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = cmap[sids[j]];
                if (co >= 0) out_cols[cnt++] = co;
            }
        }
        return cnt;
    }

    if (!lut_inited && V->eval_mode == SSCM_EVAL_LUT) {
        sscm_lut_init(&c->lut, V, ro);
    }

    if (!V->has_dup_cols) {
        int32_t sel_sid[64], sel_co[64];
        uint32_t sel_v[64];
        double vchunk[64];
        if (!V->col_of_stored) {
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                sscm_eval_sids_chunk_f64(V, &c->lut, ro, sids + o, vals + o, e, 1, vchunk);
                for (unsigned u = 0; u < e; u++) {
                    double y = vchunk[u];
                    if (y != 0.0) {
                        out_cols[cnt] = cmap[sids[o + u]];
                        if (out_vals) out_vals[cnt] = y;
                        cnt++;
                    }
                }
            }
        } else {
            unsigned ns = 0u;
            for (uint32_t j = 0; j <= m; j++) {
                if (j < m) {
                    int32_t sid = sids[j];
                    int32_t co = cmap[sid];
                    if (co < 0) continue;
                    sel_sid[ns] = sid;
                    sel_co[ns] = co;
                    sel_v[ns] = vals[j];
                    if (++ns < 64u) continue;
                } else if (ns == 0u) {
                    break;
                }
                sscm_eval_sids_chunk_f64(V, &c->lut, ro, sel_sid, sel_v, ns, 1, vchunk);
                for (unsigned u = 0; u < ns; u++) {
                    double y = vchunk[u];
                    if (y != 0.0) {
                        out_cols[cnt] = sel_co[u];
                        if (out_vals) out_vals[cnt] = y;
                        cnt++;
                    }
                }
                ns = 0u;
            }
        }
        return cnt;
    }

    for (uint32_t j = 0; j < m; j++) {
        int32_t sid = sids[j];
        uint32_t rx = vals[j];
        for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
            int32_t co = V->col_dup_out[d];
            double y = sscm_eval_entry(V, &c->lut, ro, co, sid, rx);
            if (y != 0.0) {
                out_cols[cnt] = co;
                if (out_vals) out_vals[cnt] = y;
                cnt++;
            }
        }
    }
    return cnt;
}

/* ---------------------------------------------------------------- Headless Pure-C11 `sscm_c_api_v1` Table */

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
} sscm_headless_view_pair;

static int sscm_headless_unwrap_view(
    PyObject *view_obj,
    const sscm_view_handle **out_handle,
    int64_t *out_n_rows,
    int64_t *out_n_cols,
    int *out_max_slots,
    int *out_has_dup_cols
) {
    if (!view_obj) return -1;
    const sscm_headless_view_pair *pair = (const sscm_headless_view_pair *)view_obj;
    if (!pair->St || !pair->V) return -1;
    if (out_handle) *out_handle = (const sscm_view_handle *)pair;
    if (out_n_rows) *out_n_rows = pair->V->n_out_rows;
    if (out_n_cols) *out_n_cols = pair->V->n_out_cols;
    if (out_max_slots) *out_max_slots = SSCM_MAXT + 2;
    if (out_has_dup_cols) *out_has_dup_cols = (int)pair->V->has_dup_cols;
    return 0;
}

static size_t sscm_headless_row_buf_cap(const sscm_view_handle *handle) {
    if (!handle) return 1u;
    const sscm_headless_view_pair *pair = (const sscm_headless_view_pair *)handle;
    return sscm_capi_row_buf_cap(pair->St, pair->V);
}

static int sscm_headless_parallel_for(
    const sscm_view_handle *handle,
    int64_t n_items,
    int nthreads,
    size_t extra_scratch_bytes,
    sscm_ext_item_fn fn,
    void *ctx
) {
    const sscm_headless_view_pair *pair = (const sscm_headless_view_pair *)handle;
    return sscm_capi_parallel_for_core(
        pair ? pair->St : NULL,
        pair ? pair->V : NULL,
        n_items,
        nthreads,
        extra_scratch_bytes,
        fn,
        ctx
    );
}

SSCM_UNUSED static const sscm_c_api_v1 SSCM_HEADLESS_C_API_V1 = {
    SSCM_C_API_VERSION,
    sscm_headless_unwrap_view,
    sscm_headless_parallel_for,
    sscm_capi_should_stop,
    sscm_capi_set_error,
    sscm_capi_decode_row_f64,
    sscm_headless_row_buf_cap
};

static inline sscm_c_api_v1 sscm_make_headless_c_api_v1(void) {
    return SSCM_HEADLESS_C_API_V1;
}

#endif /* SSCM_OPS_CURSOR_H */
