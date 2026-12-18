/* module.c: Python 3.11+ Stable ABI (`Py_LIMITED_API = 0x030B0000`) C extension bindings
   for `sscm._sscm`, `sscm._sscm_v3`, and `sscm._sscm_v4`. */
#ifndef SSCM_MODULE_C
#define SSCM_MODULE_C

/* `<Python.h>` is included at the very top of the unity translation unit before system headers. */

#ifndef SSCM_MOD_NAME
#define SSCM_MOD_NAME "_sscm"
#endif
#ifndef SSCM_INIT_FN
#define SSCM_INIT_FN PyInit__sscm
#endif

static unsigned long sscm_main_tid = 0;
static PyObject *SscmCorruptError = NULL;
static PyObject *SscmBytesType = NULL;
static PyObject *FrameBuilderType = NULL;
static PyObject *CoreStoreType = NULL;
static PyObject *CoreViewType = NULL;

/* ---------------------------------------------------------------- GIL release + SIGINT polling */

static int sscm_py_sigint_hook(void *arg) {
    PyThreadState **saved = (PyThreadState **)arg;
    PyEval_RestoreThread(*saved);
    int r = PyErr_CheckSignals();
    *saved = PyEval_SaveThread();
    return r != 0;
}

#define SSCM_BEGIN_NOGIL(tstate_var)                                           \
    PyThreadState *tstate_var = NULL;                                          \
    do {                                                                       \
        int _is_main = (PyThread_get_thread_ident() == sscm_main_tid);         \
        if (_is_main) sscm_set_interrupt_hook(sscm_py_sigint_hook, &tstate_var); \
        else sscm_set_interrupt_hook(NULL, NULL);                              \
        tstate_var = PyEval_SaveThread();                                      \
    } while (0)

#define SSCM_END_NOGIL(tstate_var)                                             \
    do {                                                                       \
        PyEval_RestoreThread(tstate_var);                                      \
        sscm_set_interrupt_hook(NULL, NULL);                                   \
    } while (0)

static PyObject *sscm_raise_rc(int rc, const char *detail) {
    if (rc == SSCM_EINTR) {
        if (!PyErr_Occurred()) PyErr_SetInterrupt();
        PyErr_CheckSignals();
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_KeyboardInterrupt, "interrupted");
        return NULL;
    }
    if (rc == SSCM_ENOMEM) return PyErr_NoMemory();
    if (rc == SSCM_ECORRUPT) {
        PyErr_SetString(SscmCorruptError ? SscmCorruptError : PyExc_ValueError,
                        detail ? detail : "Corrupt or invalid SSCM stream");
        return NULL;
    }
    if (rc == SSCM_EOVERFLOW) {
        PyErr_SetString(PyExc_OverflowError,
                        detail ? detail : "Count exceeds uint32 maximum (4294967295) or tile bit-length limit");
        return NULL;
    }
    if (rc == SSCM_ENEG) {
        PyErr_SetString(PyExc_ValueError,
                        detail ? detail : "SSCM stores non-negative integer counts; negative value encountered");
        return NULL;
    }
    if (rc == SSCM_ENONINT) {
        PyErr_SetString(PyExc_ValueError,
                        detail ? detail : "SSCM stores exact integer counts; non-integer or NaN/Inf float encountered");
        return NULL;
    }
    PyErr_SetString(PyExc_ValueError, detail ? detail : "Invalid argument to SSCM kernel");
    return NULL;
}

/* ---------------------------------------------------------------- Buffer helpers (Stable ABI) */

static int sscm_get_ro_buf(PyObject *obj, Py_buffer *view, size_t min_bytes, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) return -1;
    if ((size_t)view->len < min_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Buffer '%s' is smaller than required (%zu bytes)", name, min_bytes);
        return -1;
    }
    return 0;
}

static int sscm_get_matrix_ro_buf(
    PyObject *obj, Py_buffer *view, int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    if (rows <= 0 || cols <= 0) return sscm_get_ro_buf(obj, view, 0u, name);
    if (PyObject_GetBuffer(obj, view, PyBUF_STRIDES) == 0) {
        if (view->ndim == 2 && (size_t)view->itemsize == esz && view->shape && view->strides &&
            view->shape[0] >= (Py_ssize_t)rows && view->shape[1] >= (Py_ssize_t)cols &&
            view->strides[1] == (Py_ssize_t)esz && view->strides[0] == (Py_ssize_t)((size_t)ld * esz)) {
            return 0;
        }
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
    } else {
        PyErr_Clear();
    }
    size_t min_bytes = ((size_t)(rows - 1) * (size_t)ld + (size_t)cols) * esz;
    return sscm_get_ro_buf(obj, view, min_bytes, name);
}

static int sscm_get_opt_ro_buf(PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, const char *name) {
    memset(view, 0, sizeof(*view));
    if (obj == NULL || obj == Py_None) {
        *has_out = 0;
        return 0;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) return -1;
    if ((size_t)view->len != expected_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Buffer '%s' byte length (%zd) != expected (%zu)",
                     name, view->len, expected_bytes);
        return -1;
    }
    *has_out = 1;
    return 0;
}

static int sscm_get_opt_rw_buf(PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, const char *name) {
    memset(view, 0, sizeof(*view));
    if (obj == NULL || obj == Py_None) {
        *has_out = 0;
        return 0;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE) != 0) return -1;
    if ((size_t)view->len != expected_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Writable buffer '%s' byte length (%zd) != expected (%zu)",
                     name, view->len, expected_bytes);
        return -1;
    }
    *has_out = 1;
    return 0;
}

static void sscm_rel_buf(Py_buffer *view, int has) {
    if (has) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
    }
}

/* ---------------------------------------------------------------- 1. `SscmBytes` zero-copy owner */

typedef struct {
    PyObject_HEAD
    uint8_t *ptr;
    Py_ssize_t len;       /* logical byte length exposed via buffer protocol */
    Py_ssize_t alloc_len; /* allocated bytes (`>= len + SSCM_PAD` when `has_pad == 1`) */
    int has_pad;
    int writable;
} SscmBytesObject;

static void SscmBytes_dealloc(PyObject *self) {
    SscmBytesObject *cb = (SscmBytesObject *)self;
    free(cb->ptr);
    cb->ptr = NULL;
    PyTypeObject *tp = Py_TYPE(self);
    freefunc tp_free = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    tp_free(self);
    Py_DECREF(tp);
}

static int SscmBytes_getbuffer(PyObject *exporter, Py_buffer *view, int flags) {
    SscmBytesObject *cb = (SscmBytesObject *)exporter;
    if (!cb->writable && (flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError, "SscmBytes is read-only");
        return -1;
    }
    static char fmt_B[] = "B";
    static const uint8_t empty_byte = 0;
    view->obj = exporter;
    Py_INCREF(exporter);
    view->buf = cb->ptr ? (void *)cb->ptr : (void *)&empty_byte;
    view->len = cb->len;
    view->readonly = cb->writable ? 0 : 1;
    view->itemsize = 1;
    view->format = (flags & PyBUF_FORMAT) ? fmt_B : NULL;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? &cb->len : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? &view->itemsize : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static Py_ssize_t SscmBytes_len(PyObject *self) {
    return ((SscmBytesObject *)self)->len;
}

static PyObject *SscmBytes_to_bytes(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    SscmBytesObject *cb = (SscmBytesObject *)self;
    return PyBytes_FromStringAndSize(cb->ptr ? (const char *)cb->ptr : "", cb->len);
}

static PyMethodDef SscmBytes_methods[] = {
    {"tobytes", SscmBytes_to_bytes, METH_NOARGS, "Copy logical bytes into a Python bytes object."},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot SscmBytes_slots[] = {
    {Py_tp_dealloc, (void *)SscmBytes_dealloc},
    {Py_bf_getbuffer, (void *)SscmBytes_getbuffer},
    {Py_sq_length, (void *)SscmBytes_len},
    {Py_tp_methods, (void *)SscmBytes_methods},
    {0, NULL}
};

static PyType_Spec SscmBytes_spec = {
    .name = "sscm." SSCM_MOD_NAME ".SscmBytes",
    .basicsize = sizeof(SscmBytesObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = SscmBytes_slots,
};

static PyObject *SscmBytes_Wrap(uint8_t *ptr, size_t len, size_t alloc_len, int has_pad) {
    allocfunc tp_alloc = (allocfunc)PyType_GetSlot((PyTypeObject *)SscmBytesType, Py_tp_alloc);
    SscmBytesObject *cb = (SscmBytesObject *)tp_alloc((PyTypeObject *)SscmBytesType, 0);
    if (!cb) {
        free(ptr);
        return NULL;
    }
    cb->ptr = ptr;
    cb->len = (Py_ssize_t)len;
    cb->alloc_len = (Py_ssize_t)alloc_len;
    cb->has_pad = has_pad;
    cb->writable = 0;
    return (PyObject *)cb;
}

static PyObject *SscmBytes_WrapWritable(uint8_t *ptr, size_t len) {
    allocfunc tp_alloc = (allocfunc)PyType_GetSlot((PyTypeObject *)SscmBytesType, Py_tp_alloc);
    SscmBytesObject *cb = (SscmBytesObject *)tp_alloc((PyTypeObject *)SscmBytesType, 0);
    if (!cb) {
        free(ptr);
        return NULL;
    }
    cb->ptr = ptr;
    cb->len = (Py_ssize_t)len;
    cb->alloc_len = (Py_ssize_t)(len > 0u ? len : 1u);
    cb->has_pad = 0;
    cb->writable = 1;
    return (PyObject *)cb;
}

/* ---------------------------------------------------------------- 2. `CoreStore` immutable handle & C `sscm_col_map` memo */

#define SSCM_COL_CACHE_SLOTS 4
#define SSCM_COL_VEC_SLOTS   4
#define SSCM_COL_CACHE_MAX_G 524288
#define SSCM_COL_CACHE_MAX_K 131072

/* Thread-safe, refcounted C column-projection descriptor cached directly inside `CoreStoreObject`
   (eliminating per-batch `O(G)` rebuilds across `X_hvg[b]`, `X[b, hvg]`, and `AnnData[:, hvg][b]`
   with zero Python global caches or refcount cycles). */
typedef struct {
    atomic_i32 refs;
    uint64_t key_hash;
    int64_t n_out_cols;
    uint8_t is_full_cols;
    uint8_t has_dup_cols;
    uint8_t is_monotone_cols;
    uint64_t want_mask;
    uint8_t tile_col_all[SSCM_MAX_TILE_COLS];
    int64_t *col_idx_copy;   /* [n_out_cols] when !is_full_cols */
    int32_t *col_of_stored;  /* [G] when !is_full_cols */
    int32_t *sid_of_out;     /* [n_out_cols] when !is_full_cols && !has_dup_cols */
    int64_t *col_dup_ptr;    /* [G + 1] when has_dup_cols */
    int32_t *col_dup_out;    /* [n_out_cols] when has_dup_cols */
    sscm_mutex vec_mu;
    int n_vec_memo;
    uint64_t vec_hash[SSCM_COL_VEC_SLOTS];
    double *vec_key_copy[SSCM_COL_VEC_SLOTS]; /* [n_out_cols] */
    double *vec_st[SSCM_COL_VEC_SLOTS];       /* [G] write-once stored-order vector */
} sscm_col_map;

static void sscm_col_map_decref(sscm_col_map *cm) {
    if (!cm) return;
    if (atomic_add32(&cm->refs, -1) != 1) return;
    for (int i = 0; i < cm->n_vec_memo; i++) {
        free(cm->vec_key_copy[i]);
        free(cm->vec_st[i]);
    }
    mutex_destroy(&cm->vec_mu);
    free(cm->col_idx_copy);
    free(cm->col_of_stored);
    free(cm->sid_of_out);
    free(cm->col_dup_ptr);
    free(cm->col_dup_out);
    free(cm);
}

static const double *sscm_col_map_get_st_vec(
    sscm_col_map *cm, const sscm_store *St, const double *vin, int64_t G_out, double **out_owned
) {
    const int32_t G = St->L.G;
    size_t g_alloc = (size_t)(G > 0 ? G : 1);
    size_t k_bytes = (size_t)G_out * sizeof(double);

    if (cm && G <= SSCM_COL_CACHE_MAX_G && G_out > 0 && G_out <= SSCM_COL_CACHE_MAX_K && vin) {
        uint64_t vh = sscm_xxh64(vin, k_bytes, 0ULL);
        mutex_lock(&cm->vec_mu);
        for (int s = 0; s < cm->n_vec_memo; s++) {
            if (cm->vec_hash[s] == vh && memcmp(cm->vec_key_copy[s], vin, k_bytes) == 0) {
                const double *hit = cm->vec_st[s];
                mutex_unlock(&cm->vec_mu);
                return hit;
            }
        }
        if (cm->n_vec_memo < SSCM_COL_VEC_SLOTS) {
            double *kcopy = (double *)malloc(k_bytes);
            double *vst = (double *)calloc(g_alloc, sizeof(double));
            if (kcopy && vst) {
                memcpy(kcopy, vin, k_bytes);
                if (cm->is_full_cols) {
                    sscm_sos_iter it;
                    sscm_sos_iter_init(&it, St, G);
                    const int32_t *chunk;
                    int32_t sid0, cnt;
                    while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                        for (int32_t k = 0; k < cnt; k++) vst[sid0 + k] = vin[chunk[k]];
                    }
                } else {
                    for (int64_t co = 0; co < G_out; co++) vst[cm->sid_of_out[co]] = vin[co];
                }
                int slot = cm->n_vec_memo++;
                cm->vec_hash[slot] = vh;
                cm->vec_key_copy[slot] = kcopy;
                cm->vec_st[slot] = vst;
                mutex_unlock(&cm->vec_mu);
                return vst;
            }
            free(kcopy);
            free(vst);
        }
        mutex_unlock(&cm->vec_mu);
    }

    double *vst = (double *)calloc(g_alloc, sizeof(double));
    if (!vst) return NULL;
    if (G > 0 && G_out > 0 && vin) {
        if (!cm || cm->is_full_cols) {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t k = 0; k < cnt; k++) vst[sid0 + k] = vin[chunk[k]];
            }
        } else {
            for (int64_t co = 0; co < G_out; co++) vst[cm->sid_of_out[co]] = vin[co];
        }
    }
    *out_owned = vst;
    return vst;
}

typedef struct {
    PyObject_HEAD
    sscm_store St;
    sscm_store_owned ow;
    PyObject *pinned_data_obj; /* SscmBytes or caller buffer when zero-copy padded */
    Py_buffer pinned_buf;
    int has_pinned_buf;
    uint8_t *owned_data;       /* fallback malloc copy with +SSCM_PAD zero tail */
    size_t owned_data_cap;
    size_t framed_data_len;
    PyObject *pinned_aux_obj;  /* SscmBytes zero-copy pin for SSCMAUX\x01 */
    Py_buffer pinned_aux_buf;  /* general padded buffer zero-copy pin for SSCMAUX\x01 */
    int has_pinned_aux_buf;
    uint8_t *owned_aux;        /* fallback malloc copy with +SSCM_PAD zero tail */
    size_t owned_aux_cap;
    size_t framed_aux_len;
    sscm_mutex col_mu;
    int has_col_mu;
    sscm_col_map *full_col_map;
    sscm_col_map *col_cache[SSCM_COL_CACHE_SLOTS];
    int n_col_cache;
} CoreStoreObject;

static void CoreStore_dealloc(PyObject *self) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    sscm_col_map_decref(so->full_col_map);
    for (int i = 0; i < so->n_col_cache; i++) sscm_col_map_decref(so->col_cache[i]);
    if (so->has_col_mu) mutex_destroy(&so->col_mu);
    sscm_store_owned_free(&so->ow);
    if (so->has_pinned_buf) PyBuffer_Release(&so->pinned_buf);
    if (so->has_pinned_aux_buf) PyBuffer_Release(&so->pinned_aux_buf);
    Py_XDECREF(so->pinned_data_obj);
    Py_XDECREF(so->pinned_aux_obj);
    free(so->owned_data);
    free(so->owned_aux);
    so->owned_data = NULL;
    so->owned_aux = NULL;
    PyTypeObject *tp = Py_TYPE(self);
    freefunc tp_free = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    tp_free(self);
    Py_DECREF(tp);
}

static PyObject *CoreStore_new(PyTypeObject *subtype, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"data_buf", "data_logical_len", "aux_buf", "verify_checksum", "aux_logical_len", NULL};
    PyObject *data_obj = NULL, *aux_obj = NULL;
    long long data_logical_ll = -1;
    int verify_checksum = 1;
    long long aux_logical_ll = -1;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OLOp|L", kwlist,
                                     &data_obj, &data_logical_ll, &aux_obj, &verify_checksum, &aux_logical_ll)) {
        return NULL;
    }
    if (data_logical_ll < SSCM_HEADER_BYTES) {
        return sscm_raise_rc(SSCM_ECORRUPT, "SSCM data stream shorter than 64-byte header");
    }
    if (aux_logical_ll >= 0 && aux_logical_ll < SSCM_HEADER_BYTES) {
        return sscm_raise_rc(SSCM_ECORRUPT, "SSCM aux stream shorter than 64-byte header");
    }
    size_t logical_len = (size_t)data_logical_ll;

    allocfunc tp_alloc = (allocfunc)PyType_GetSlot(subtype, Py_tp_alloc);
    CoreStoreObject *so = (CoreStoreObject *)tp_alloc(subtype, 0);
    if (!so) return NULL;
    memset(&so->St, 0, sizeof(so->St));
    memset(&so->ow, 0, sizeof(so->ow));
    so->pinned_data_obj = NULL;
    so->has_pinned_buf = 0;
    so->owned_data = NULL;
    so->owned_data_cap = 0u;
    so->framed_data_len = logical_len;
    so->pinned_aux_obj = NULL;
    so->has_pinned_aux_buf = 0;
    so->owned_aux = NULL;
    so->owned_aux_cap = 0u;
    so->framed_aux_len = 0u;
    mutex_init(&so->col_mu);
    so->has_col_mu = 1;
    so->full_col_map = NULL;
    so->n_col_cache = 0;

    const uint8_t *data_ptr = NULL;
    size_t data_cap = 0u;

    /* Data Tier 1: `SscmBytes` created by C encoder with `has_pad == 1` */
    if (Py_TYPE(data_obj) == (PyTypeObject *)SscmBytesType) {
        SscmBytesObject *cb = (SscmBytesObject *)data_obj;
        if (cb->has_pad && (size_t)cb->len >= logical_len && (size_t)cb->alloc_len >= logical_len + SSCM_PAD) {
            Py_INCREF(data_obj);
            so->pinned_data_obj = data_obj;
            data_ptr = cb->ptr;
            data_cap = (size_t)cb->alloc_len;
        }
    }

    /* Data Tier 2 & 3: Caller buffer with zeroed 64B tail, else fallback malloc + pad */
    if (!data_ptr) {
        Py_buffer dv;
        if (sscm_get_ro_buf(data_obj, &dv, 0u, "data_buf") != 0) {
            Py_DECREF(so);
            return NULL;
        }
        if ((size_t)dv.len < logical_len) {
            PyBuffer_Release(&dv);
            Py_DECREF(so);
            return sscm_raise_rc(SSCM_ECORRUPT, "data_buf shorter than data_logical_len");
        }
        int tail_zero = 0;
        if ((size_t)dv.len >= logical_len + SSCM_PAD) {
            const uint8_t *t = (const uint8_t *)dv.buf + logical_len;
            tail_zero = 1;
            for (size_t k = 0; k < SSCM_PAD; k++) {
                if (t[k] != 0u) { tail_zero = 0; break; }
            }
        }
        if (tail_zero) {
            so->pinned_buf = dv;
            so->has_pinned_buf = 1;
            data_ptr = (const uint8_t *)dv.buf;
            data_cap = (size_t)dv.len;
        } else {
            data_cap = logical_len + SSCM_PAD;
            so->owned_data = (uint8_t *)malloc(data_cap);
            if (!so->owned_data) {
                PyBuffer_Release(&dv);
                Py_DECREF(so);
                return PyErr_NoMemory();
            }
            so->owned_data_cap = data_cap;
            memcpy(so->owned_data, dv.buf, logical_len);
            memset(so->owned_data + logical_len, 0, SSCM_PAD);
            PyBuffer_Release(&dv);
            data_ptr = so->owned_data;
        }
    }

    const uint8_t *aux_ptr = NULL;
    size_t aux_cap = 0u;

    /* Aux Tier 1: `SscmBytes` created by `py_build_aux` with `has_pad == 1` */
    if (Py_TYPE(aux_obj) == (PyTypeObject *)SscmBytesType) {
        SscmBytesObject *cb = (SscmBytesObject *)aux_obj;
        size_t lim = (aux_logical_ll >= 0) ? (size_t)aux_logical_ll : (size_t)cb->len;
        if ((size_t)cb->len < lim || lim < SSCM_HEADER_BYTES) {
            Py_DECREF(so);
            return sscm_raise_rc(SSCM_ECORRUPT, "SSCM aux stream shorter than expected length");
        }
        uint64_t pay = load_u64_le(cb->ptr + 40u);
        if (pay > lim - SSCM_HEADER_BYTES || (aux_logical_ll >= 0 && SSCM_HEADER_BYTES + (size_t)pay != lim)) {
            Py_DECREF(so);
            return sscm_raise_rc(SSCM_ECORRUPT, "SSCM aux stream truncated before payload_bytes");
        }
        size_t aux_logical = SSCM_HEADER_BYTES + (size_t)pay;
        if (cb->has_pad && (((uintptr_t)cb->ptr) & 7u) == 0u &&
            (size_t)cb->alloc_len >= aux_logical + SSCM_PAD && (size_t)cb->len == aux_logical) {
            Py_INCREF(aux_obj);
            so->pinned_aux_obj = aux_obj;
            so->framed_aux_len = aux_logical;
            aux_ptr = cb->ptr;
            aux_cap = (size_t)cb->alloc_len;
        }
    }

    /* Aux Tier 2 & 3: Caller buffer (e.g. `_read_h5_store` / `_read_zarr_store` `uint8[aux_len + 64]`) or malloc + pad */
    if (!aux_ptr) {
        Py_buffer av;
        if (sscm_get_ro_buf(aux_obj, &av, 0u, "aux_buf") != 0) {
            Py_DECREF(so);
            return NULL;
        }
        size_t lim = (aux_logical_ll >= 0) ? (size_t)aux_logical_ll : (size_t)av.len;
        if ((size_t)av.len < lim || lim < SSCM_HEADER_BYTES) {
            PyBuffer_Release(&av);
            Py_DECREF(so);
            return sscm_raise_rc(SSCM_ECORRUPT, "SSCM aux stream shorter than 64-byte header");
        }
        uint64_t pay = load_u64_le((const uint8_t *)av.buf + 40u);
        if (pay > lim - SSCM_HEADER_BYTES || (aux_logical_ll >= 0 && SSCM_HEADER_BYTES + (size_t)pay != lim)) {
            PyBuffer_Release(&av);
            Py_DECREF(so);
            return sscm_raise_rc(SSCM_ECORRUPT, "SSCM aux stream truncated before payload_bytes");
        }
        size_t aux_logical = SSCM_HEADER_BYTES + (size_t)pay;
        so->framed_aux_len = aux_logical;

        int tail_zero = 0;
        if ((((uintptr_t)av.buf) & 7u) == 0u && (size_t)av.len >= aux_logical + SSCM_PAD) {
            const uint8_t *t = (const uint8_t *)av.buf + aux_logical;
            tail_zero = 1;
            for (size_t k = 0; k < SSCM_PAD; k++) {
                if (t[k] != 0u) { tail_zero = 0; break; }
            }
        }
        if (tail_zero) {
            so->pinned_aux_buf = av;
            so->has_pinned_aux_buf = 1;
            aux_ptr = (const uint8_t *)av.buf;
            aux_cap = (size_t)av.len;
        } else {
            aux_cap = aux_logical + SSCM_PAD;
            so->owned_aux = (uint8_t *)malloc(aux_cap);
            if (!so->owned_aux) {
                PyBuffer_Release(&av);
                Py_DECREF(so);
                return PyErr_NoMemory();
            }
            so->owned_aux_cap = aux_cap;
            memcpy(so->owned_aux, av.buf, aux_logical);
            memset(so->owned_aux + aux_logical, 0, SSCM_PAD);
            PyBuffer_Release(&av);
            aux_ptr = so->owned_aux;
        }
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_open_and_validate_store(data_ptr, data_cap, aux_ptr, aux_cap,
                                      verify_checksum, &so->St, &so->ow);
    SSCM_END_NOGIL(ts);

    if (rc != SSCM_OK) {
        Py_DECREF(so);
        return sscm_raise_rc(rc, NULL);
    }
    return (PyObject *)so;
}

static PyObject *CoreStore_info(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    const sscm_store *St = &so->St;
    const sscm_layout *L = &St->L;

    PyObject *d = PyDict_New();
    if (!d) return NULL;

    PyObject *tile_col_cuts = PyTuple_New(L->n_tile_cols + 1);
    PyObject *wm = PyTuple_New(L->n_tile_cols);
    PyObject *wl = PyTuple_New(L->n_tile_cols);
    if (!tile_col_cuts || !wm || !wl) {
        Py_XDECREF(tile_col_cuts); Py_XDECREF(wm); Py_XDECREF(wl); Py_DECREF(d);
        return NULL;
    }
    for (int i = 0; i <= L->n_tile_cols; i++) PyTuple_SetItem(tile_col_cuts, i, PyLong_FromLong(L->tile_col_cuts[i]));
    for (int s = 0; s < L->n_tile_cols; s++) {
        PyTuple_SetItem(wm, s, PyLong_FromLong(L->wm[s]));
        PyTuple_SetItem(wl, s, PyLong_FromLong(L->wl[s]));
    }

    #define SET_LL(k, val) do { \
        PyObject *_o = PyLong_FromLongLong((long long)(val)); \
        if (!_o || PyDict_SetItemString(d, k, _o) < 0) { Py_XDECREF(_o); goto fail; } \
        Py_DECREF(_o); \
    } while (0)
    #define SET_ULL(k, val) do { \
        PyObject *_o = PyLong_FromUnsignedLongLong((unsigned long long)(val)); \
        if (!_o || PyDict_SetItemString(d, k, _o) < 0) { Py_XDECREF(_o); goto fail; } \
        Py_DECREF(_o); \
    } while (0)

    SET_LL("n_rows", St->n_rows);
    SET_LL("n_cols", St->n_cols);
    SET_ULL("nnz", St->total_nnz);
    SET_ULL("payload_bytes", St->payload_bytes);
    SET_LL("n_tile_cols", L->n_tile_cols);
    SET_LL("ndense", L->ndense);
    SET_LL("RG", L->RG);
    SET_LL("band", L->band);
    SET_ULL("max_value", L->max_value);
    SET_LL("pos_mode", L->pos_mode);
    SET_LL("gene_nnz_exact", L->gene_nnz_exact);
    SET_LL("has_row_order", L->has_row_order);
    SET_ULL("max_tile_u", St->max_tile_u);
    SET_ULL("max_tile_row_nnz", St->max_tile_row_nnz);
    SET_LL("tile_rows", 1 << L->tile_row_shift);
    SET_LL("tile_row_shift", L->tile_row_shift);
    SET_LL("n_tile_rows", St->n_tile_rows);
    SET_ULL("aux_bytes", so->framed_aux_len);
    SET_ULL("c_heap_bytes", so->owned_data_cap + so->owned_aux_cap + so->ow.heap_bytes);
    SET_LL("sos_mode", St->sos_sec.mode);

    #undef SET_LL
    #undef SET_ULL

    if (PyDict_SetItemString(d, "tile_col_cuts", tile_col_cuts) < 0 ||
        PyDict_SetItemString(d, "wm", wm) < 0 ||
        PyDict_SetItemString(d, "wl", wl) < 0) {
        goto fail;
    }
    Py_DECREF(tile_col_cuts);
    Py_DECREF(wm);
    Py_DECREF(wl);
    return d;

fail:
    Py_XDECREF(tile_col_cuts);
    Py_XDECREF(wm);
    Py_XDECREF(wl);
    Py_DECREF(d);
    return NULL;
}

static PyObject *CoreStore_fill_metadata(PyObject *self, PyObject *args) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    const sscm_store *St = &so->St;
    PyObject *o_rbo = Py_None, *o_cnnz = Py_None, *o_ctot = Py_None;
    PyObject *o_gnnz = Py_None, *o_src = Py_None, *o_st = Py_None;
    PyObject *o_ros = Py_None, *o_sor = Py_None;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOOO|i",
                          &o_rbo, &o_cnnz, &o_ctot, &o_gnnz, &o_src, &o_st, &o_ros, &o_sor, &nthreads)) {
        return NULL;
    }
    Py_buffer b_rbo, b_cnnz, b_ctot, b_gnnz, b_src, b_st, b_ros, b_sor;
    memset(&b_rbo, 0, sizeof(b_rbo)); memset(&b_cnnz, 0, sizeof(b_cnnz));
    memset(&b_ctot, 0, sizeof(b_ctot)); memset(&b_gnnz, 0, sizeof(b_gnnz));
    memset(&b_src, 0, sizeof(b_src)); memset(&b_st, 0, sizeof(b_st));
    memset(&b_ros, 0, sizeof(b_ros)); memset(&b_sor, 0, sizeof(b_sor));
    int h_rbo = 0, h_cnnz = 0, h_ctot = 0, h_gnnz = 0, h_src = 0, h_st = 0, h_ros = 0, h_sor = 0;
    int want_log_cnnz = 0, want_log_ctot = 0;
    int rc = SSCM_OK;
    size_t N = (size_t)St->n_rows, Np = (size_t)St->n_tile_rows, G = (size_t)St->n_cols;

    if (sscm_get_opt_rw_buf(o_rbo, &b_rbo, &h_rbo, (Np + 1u) * 8u, "tile_row_byte_off") != 0) goto done;
    if (!St->L.tile_row_shift) {
        if (sscm_get_opt_rw_buf(o_cnnz, &b_cnnz, &h_cnnz, N * 4u, "cell_nnz") != 0) goto done;
        if (sscm_get_opt_rw_buf(o_ctot, &b_ctot, &h_ctot, N * 8u, "cell_total") != 0) goto done;
    } else {
        if (o_cnnz != NULL && o_cnnz != Py_None) {
            if (PyObject_GetBuffer(o_cnnz, &b_cnnz, PyBUF_WRITABLE) != 0) goto done;
            h_cnnz = 1;
            if ((size_t)b_cnnz.len == Np * 4u) {
                want_log_cnnz = 0;
            } else if ((size_t)b_cnnz.len == N * 4u) {
                want_log_cnnz = 1;
            } else {
                PyErr_Format(PyExc_ValueError, "Writable buffer 'cell_nnz' byte length (%zd) != expected (%zu or %zu)",
                             b_cnnz.len, N * 4u, Np * 4u);
                goto done;
            }
        }
        if (o_ctot != NULL && o_ctot != Py_None) {
            if (PyObject_GetBuffer(o_ctot, &b_ctot, PyBUF_WRITABLE) != 0) goto done;
            h_ctot = 1;
            if ((size_t)b_ctot.len == Np * 8u) {
                want_log_ctot = 0;
            } else if ((size_t)b_ctot.len == N * 8u) {
                want_log_ctot = 1;
            } else {
                PyErr_Format(PyExc_ValueError, "Writable buffer 'cell_total' byte length (%zd) != expected (%zu or %zu)",
                             b_ctot.len, N * 8u, Np * 8u);
                goto done;
            }
        }
    }
    if (sscm_get_opt_rw_buf(o_gnnz, &b_gnnz, &h_gnnz, G * 8u, "gene_nnz_st") != 0) goto done;
    if (sscm_get_opt_rw_buf(o_src, &b_src, &h_src, G * 4u, "src_of_stored") != 0) goto done;
    if (sscm_get_opt_rw_buf(o_st, &b_st, &h_st, G * 4u, "stored_of_src") != 0) goto done;
    if (sscm_get_opt_rw_buf(o_ros, &b_ros, &h_ros, N * 8u, "row_of_stored") != 0) goto done;
    if (sscm_get_opt_rw_buf(o_sor, &b_sor, &h_sor, N * 8u, "stored_of_row") != 0) goto done;

    if (h_rbo) sscm_rbo_unpack_all(St, (uint64_t *)b_rbo.buf);
    if (h_cnnz && !want_log_cnnz && Np > 0u) sscm_pfor64_unpack_u32(&St->cnnz_pfor, (uint32_t *)b_cnnz.buf);
    if (h_ctot && !want_log_ctot && Np > 0u) {
        uint64_t *ct = (uint64_t *)b_ctot.buf;
        sscm_pfor64_unpack_u64(&St->cexc_pfor, ct);
        if (h_cnnz && !want_log_cnnz) {
            const uint32_t *cn = (const uint32_t *)b_cnnz.buf;
            for (size_t r = 0; r < Np; r++) ct[r] += (uint64_t)cn[r];
        } else {
            for (size_t r = 0; r < Np; r++) ct[r] += (uint64_t)sscm_cell_nnz_at(St, (int64_t)r);
        }
    }
    if (want_log_cnnz || want_log_ctot) {
        SSCM_BEGIN_NOGIL(ts);
        rc = sscm_fill_row_stats_tr(St, nthreads,
                                    want_log_cnnz ? (uint32_t *)b_cnnz.buf : NULL,
                                    want_log_ctot ? (uint64_t *)b_ctot.buf : NULL);
        SSCM_END_NOGIL(ts);
        if (rc != SSCM_OK) goto done;
    }
    if (h_gnnz && G > 0u) sscm_pfor64_unpack_u64(&St->gnnz_pfor, (uint64_t *)b_gnnz.buf);
    if ((h_src || h_st) && G > 0u) {
        if (h_src) {
            int32_t *src_out = (int32_t *)b_src.buf;
            sscm_sos_decode_range(St, (int32_t)G, nthreads, src_out);
            if (h_st) {
                int32_t *st_out = (int32_t *)b_st.buf;
                for (size_t sid = 0; sid < G; sid++) st_out[src_out[sid]] = (int32_t)sid;
            }
        } else {
            int32_t *st_out = (int32_t *)b_st.buf;
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, (int32_t)G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) st_out[chunk[i]] = sid0 + i;
            }
        }
    }
    if (h_ros && N > 0u) {
        if (St->L.has_row_order) sscm_pfor64_unpack_u64(&St->rord_pfor, (uint64_t *)b_ros.buf);
        else for (size_t i = 0; i < N; i++) ((int64_t *)b_ros.buf)[i] = (int64_t)i;
    }
    if (h_sor && N > 0u) {
        int64_t *sor_out = (int64_t *)b_sor.buf;
        if (St->stored_of_row_u32) {
            for (size_t i = 0; i < N; i++) sor_out[i] = (int64_t)St->stored_of_row_u32[i];
        } else if (St->stored_of_row_i64) {
            memcpy(sor_out, St->stored_of_row_i64, N * 8u);
        } else {
            for (size_t i = 0; i < N; i++) sor_out[i] = (int64_t)i;
        }
    }

done:
    sscm_rel_buf(&b_rbo, h_rbo);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    sscm_rel_buf(&b_ros, h_ros);
    sscm_rel_buf(&b_sor, h_sor);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *CoreStore_framed_data_bytes(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    if (so->pinned_data_obj && Py_TYPE(so->pinned_data_obj) == (PyTypeObject *)SscmBytesType) {
        Py_INCREF(so->pinned_data_obj);
        return so->pinned_data_obj;
    }
    const uint8_t *base = so->St.data - SSCM_HEADER_BYTES;
    return PyBytes_FromStringAndSize((const char *)base, (Py_ssize_t)so->framed_data_len);
}

static PyObject *CoreStore_framed_aux_bytes(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    if (so->pinned_aux_obj && Py_TYPE(so->pinned_aux_obj) == (PyTypeObject *)SscmBytesType) {
        Py_INCREF(so->pinned_aux_obj);
        return so->pinned_aux_obj;
    }
    return PyBytes_FromStringAndSize((const char *)so->St.aux, (Py_ssize_t)so->framed_aux_len);
}

static PyObject *CoreStore_validate_records(PyObject *self, PyObject *args) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "|i", &nthreads)) return NULL;
    int64_t bad_row = -1;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_validate_records(&so->St, nthreads, &bad_row);
    SSCM_END_NOGIL(ts);
    if (rc != SSCM_OK) {
        if (rc == SSCM_ECORRUPT && bad_row >= 0) {
            PyErr_Format(SscmCorruptError, "Corrupt cell record bitstream at stored row %lld", (long long)bad_row);
            return NULL;
        }
        return sscm_raise_rc(rc, NULL);
    }
    Py_RETURN_NONE;
}

static PyMethodDef CoreStore_methods[] = {
    {"info", CoreStore_info, METH_NOARGS, "Return layout and summary dictionary."},
    {"fill_metadata", CoreStore_fill_metadata, METH_VARARGS, "Copy requested metadata arrays into writable buffers."},
    {"framed_data_bytes", CoreStore_framed_data_bytes, METH_NOARGS, "Return framed SSCMDAT\\x01 bytes."},
    {"framed_aux_bytes", CoreStore_framed_aux_bytes, METH_NOARGS, "Return framed SSCMAUX\\x01 bytes."},
    {"validate_records", CoreStore_validate_records, METH_VARARGS, "Parallel deep bitstream verification of all cell records."},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot CoreStore_slots[] = {
    {Py_tp_new, (void *)CoreStore_new},
    {Py_tp_dealloc, (void *)CoreStore_dealloc},
    {Py_tp_methods, (void *)CoreStore_methods},
    {0, NULL}
};

static PyType_Spec CoreStore_spec = {
    .name = "sscm." SSCM_MOD_NAME ".CoreStore",
    .basicsize = sizeof(CoreStoreObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = CoreStore_slots,
};

/* ---------------------------------------------------------------- 3. `CoreView` zero-preserving slice/transform handle */

typedef struct {
    PyObject_HEAD
    CoreStoreObject *store;
    sscm_col_map *col_map;
    sscm_view V;
    int64_t *owned_st_rows;
    int32_t *owned_col_of_stored;
    int64_t *owned_col_dup_ptr;
    int32_t *owned_col_dup_out;
    int32_t *owned_op_codes;
    double *owned_op_args;
    double *owned_op_args2;
    const double **owned_op_vec_ptrs;
    double **owned_op_vecs_alloc;
    const void **owned_op_vec_codes;
    uint8_t *owned_op_vec_kinds;
    sscm_svec *owned_op_svecs;
    sscm_svec owned_r_post_svec;
    double *owned_r_post_dict;
    double *owned_w1_dict;
    double *owned_w1_row;
    double *owned_c_post_st;
    Py_buffer *pinned_bufs;
    int32_t n_pinned_bufs;
    int32_t cap_pinned_bufs;
} CoreViewObject;

static int CoreView_pin_buf(CoreViewObject *vo, Py_buffer *src) {
    if (vo->n_pinned_bufs == vo->cap_pinned_bufs) {
        int32_t new_cap = vo->cap_pinned_bufs ? (vo->cap_pinned_bufs * 2) : 8;
        Py_buffer *nb = (Py_buffer *)realloc(vo->pinned_bufs, sizeof(Py_buffer) * (size_t)new_cap);
        if (!nb) {
            PyErr_NoMemory();
            return -1;
        }
        vo->pinned_bufs = nb;
        vo->cap_pinned_bufs = new_cap;
    }
    vo->pinned_bufs[vo->n_pinned_bufs++] = *src;
    memset(src, 0, sizeof(*src));
    return 0;
}

static int CoreView_parse_row_vec(
    CoreViewObject *vo, PyObject *obj, int64_t N_out, sscm_svec *sv_slot, double **aligned_dict_slot,
    const double **out_ptr, const void **out_codes, uint8_t *out_kind, uint32_t *out_dict_len, const char *name
) {
    static const double zero_f64 = 0.0;
    if (out_dict_len) *out_dict_len = 0u;

    if (PyTuple_Check(obj) && (PyTuple_Size(obj) == 1 || PyTuple_Size(obj) == 4)) {
        Py_ssize_t tsz = PyTuple_Size(obj);
        PyObject *blob_obj = PyTuple_GetItem(obj, 0);
        PyObject *dict_obj = (tsz == 4) ? PyTuple_GetItem(obj, 1) : Py_None;
        PyObject *roff_obj = (tsz == 4) ? PyTuple_GetItem(obj, 2) : NULL;
        PyObject *ridx_obj = (tsz == 4) ? PyTuple_GetItem(obj, 3) : Py_None;

        Py_buffer bb;
        if (sscm_get_ro_buf(blob_obj, &bb, 136u, "svec_blob") != 0) return -1;
        if (sscm_svec_init(sv_slot, (const uint8_t *)bb.buf, (size_t)bb.len, 0) != SSCM_OK) {
            PyBuffer_Release(&bb);
            PyErr_SetString(PyExc_ValueError, "Invalid or corrupt SSCMSV01 blob in CoreView");
            return -1;
        }

        if (tsz == 1) {
            if ((int64_t)sv_slot->n_rows != N_out) {
                PyBuffer_Release(&bb);
                PyErr_Format(PyExc_ValueError, "%s length mismatch (%llu != %lld)",
                             name, (unsigned long long)sv_slot->n_rows, (long long)N_out);
                return -1;
            }
        } else {
            long long roff_ll = PyLong_AsLongLong(roff_obj);
            if (roff_ll == -1 && PyErr_Occurred()) {
                PyBuffer_Release(&bb);
                return -1;
            }
            if (ridx_obj == Py_None) {
                if (roff_ll < 0 || (N_out > 0 && ((uint64_t)roff_ll > sv_slot->n_rows ||
                    (uint64_t)N_out > sv_slot->n_rows - (uint64_t)roff_ll))) {
                    PyBuffer_Release(&bb);
                    PyErr_Format(PyExc_IndexError, "%s contiguous view [%lld, %lld) out of bounds for %llu rows",
                                 name, roff_ll, roff_ll + (long long)N_out, (unsigned long long)sv_slot->n_rows);
                    return -1;
                }
                sv_slot->row_off = (int64_t)roff_ll;
                sv_slot->row_idx = NULL;
            } else {
                Py_buffer bri;
                int hri = 0;
                if (sscm_get_opt_ro_buf(ridx_obj, &bri, &hri, (size_t)N_out * sizeof(int64_t), "svec_row_idx") != 0) {
                    PyBuffer_Release(&bb);
                    return -1;
                }
                if (N_out > 0) {
                    const int64_t *ri = (const int64_t *)bri.buf;
                    const int64_t max_r = (int64_t)sv_slot->n_rows;
                    for (int64_t k = 0; k < N_out; k++) {
                        if (SSCM_UNLIKELY(ri[k] < 0 || ri[k] >= max_r)) {
                            sscm_rel_buf(&bri, hri);
                            PyBuffer_Release(&bb);
                            PyErr_Format(PyExc_IndexError, "%s row_idx %lld out of bounds for %lld rows",
                                         name, (long long)ri[k], (long long)max_r);
                            return -1;
                        }
                    }
                    sv_slot->row_idx = ri;
                }
                sv_slot->row_off = 0;
                if (hri && CoreView_pin_buf(vo, &bri) != 0) {
                    sscm_rel_buf(&bri, hri);
                    PyBuffer_Release(&bb);
                    return -1;
                }
            }
        }

        const uint8_t *raw_dict_bytes = sv_slot->dict_bytes;
        if (dict_obj != Py_None) {
            Py_buffer bdv;
            int hdv = 0;
            if (sscm_get_opt_ro_buf(dict_obj, &bdv, &hdv, (size_t)sv_slot->n_dict * 8u, "svec_dict_vals") != 0) {
                PyBuffer_Release(&bb);
                return -1;
            }
            raw_dict_bytes = (const uint8_t *)bdv.buf;
            sv_slot->dict_bytes = raw_dict_bytes;
            if (hdv && CoreView_pin_buf(vo, &bdv) != 0) {
                sscm_rel_buf(&bdv, hdv);
                PyBuffer_Release(&bb);
                return -1;
            }
        }

        /* For small minibatches (`N_out <= 4096`) sliced from a high-cardinality `DictVec` (`n_dict > N_out`),
           materialize `N_out` float64 values into L1D (`<= 32 KB`) once so multi-pass kernels (`tocsr`, `to_dense`)
           read sequential `p[ro]` with zero random DAC probes into large parent blobs! */
        if (tsz == 4 && N_out > 0 && N_out <= 4096 && sv_slot->n_dict > (uint32_t)N_out) {
            double *vcopy = (double *)malloc((size_t)N_out * sizeof(double));
            if (!vcopy) {
                PyBuffer_Release(&bb);
                PyErr_NoMemory();
                return -1;
            }
            sscm_svec_view_to_f64(sv_slot, raw_dict_bytes, N_out, 1, vcopy);
            PyBuffer_Release(&bb);
            *aligned_dict_slot = vcopy;
            *out_ptr = vcopy;
            *out_codes = NULL;
            *out_kind = SSCM_VEC_RAW;
            if (out_dict_len) *out_dict_len = 0u;
            return 0;
        }

        const double *dptr = NULL;
        if (SSCM_LIKELY(((uintptr_t)raw_dict_bytes & 7u) == 0u)) {
            dptr = (const double *)raw_dict_bytes;
        } else {
            double *dcopy = (double *)malloc(sizeof(double) * (size_t)sv_slot->n_dict);
            if (!dcopy) {
                PyBuffer_Release(&bb);
                PyErr_NoMemory();
                return -1;
            }
            memcpy(dcopy, raw_dict_bytes, sizeof(double) * (size_t)sv_slot->n_dict);
            *aligned_dict_slot = dcopy;
            dptr = dcopy;
        }
        if (CoreView_pin_buf(vo, &bb) != 0) {
            PyBuffer_Release(&bb);
            return -1;
        }
        *out_ptr = dptr;
        *out_codes = (const void *)sv_slot;
        *out_kind = SSCM_VEC_SVEC;
        if (out_dict_len) *out_dict_len = sv_slot->n_dict;
        return 0;
    }

    Py_buffer bv;
    int hv = 0;
    if (sscm_get_opt_ro_buf(obj, &bv, &hv, (size_t)N_out * 8u, name) != 0) return -1;
    const double *vptr = &zero_f64;
    if (N_out > 0 && bv.buf) {
        if (SSCM_LIKELY(((uintptr_t)bv.buf & 7u) == 0u)) {
            vptr = (const double *)bv.buf;
        } else {
            double *vcopy = (double *)malloc((size_t)N_out * 8u);
            if (!vcopy) {
                sscm_rel_buf(&bv, hv);
                PyErr_NoMemory();
                return -1;
            }
            memcpy(vcopy, bv.buf, (size_t)N_out * 8u);
            sscm_rel_buf(&bv, hv);
            *aligned_dict_slot = vcopy;
            *out_ptr = vcopy;
            *out_codes = NULL;
            *out_kind = SSCM_VEC_RAW;
            return 0;
        }
    }
    if (hv && CoreView_pin_buf(vo, &bv) != 0) {
        sscm_rel_buf(&bv, hv);
        return -1;
    }
    *out_ptr = vptr;
    *out_codes = NULL;
    *out_kind = SSCM_VEC_RAW;
    return 0;
}

static void CoreView_dealloc(PyObject *self) {
    CoreViewObject *vo = (CoreViewObject *)self;
    for (int32_t i = 0; i < vo->n_pinned_bufs; i++) {
        PyBuffer_Release(&vo->pinned_bufs[i]);
    }
    free(vo->pinned_bufs);
    free(vo->owned_st_rows);
    free(vo->owned_col_of_stored);
    free(vo->owned_col_dup_ptr);
    free(vo->owned_col_dup_out);
    if (vo->owned_op_vecs_alloc) {
        for (int32_t i = 0; i < vo->V.nops; i++) free(vo->owned_op_vecs_alloc[i]);
        free(vo->owned_op_vecs_alloc);
    }
    free((void *)vo->owned_op_vec_ptrs);
    free((void *)vo->owned_op_vec_codes);
    free(vo->owned_op_vec_kinds);
    free(vo->owned_op_svecs);
    free(vo->owned_r_post_dict);
    free(vo->owned_w1_dict);
    free(vo->owned_w1_row);
    free(vo->owned_op_codes);
    free(vo->owned_op_args);
    free(vo->owned_op_args2);
    free(vo->owned_c_post_st);
    sscm_col_map_decref(vo->col_map);
    Py_XDECREF((PyObject *)vo->store);
    PyTypeObject *tp = Py_TYPE(self);
    freefunc tp_free = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    tp_free(self);
    Py_DECREF(tp);
}

static sscm_col_map *CoreStore_get_or_build_col_map(
    CoreStoreObject *so, const int64_t *cin, int64_t G_out, int *out_err
) {
    const sscm_store *St = &so->St;
    const int32_t G = St->L.G;
    const int S = St->L.n_tile_cols;
    *out_err = 0;

    if (!cin) {
        mutex_lock(&so->col_mu);
        if (so->full_col_map) {
            sscm_col_map *cm = so->full_col_map;
            atomic_add32(&cm->refs, 1);
            mutex_unlock(&so->col_mu);
            return cm;
        }
        sscm_col_map *cm = (sscm_col_map *)calloc(1, sizeof(sscm_col_map));
        if (!cm) { mutex_unlock(&so->col_mu); PyErr_NoMemory(); *out_err = -1; return NULL; }
        mutex_init(&cm->vec_mu);
        cm->refs = 2; /* 1 for CoreStore, 1 for caller */
        cm->n_out_cols = G;
        cm->is_full_cols = 1;
        cm->is_monotone_cols = 1;
        cm->want_mask = (S == 64) ? ~0ULL : ((S > 0) ? ((1ULL << S) - 1ULL) : 0ULL);
        for (int s = 0; s < S; s++) cm->tile_col_all[s] = 1;
        so->full_col_map = cm;
        mutex_unlock(&so->col_mu);
        return cm;
    }

    const int cacheable = (G <= SSCM_COL_CACHE_MAX_G && G_out <= SSCM_COL_CACHE_MAX_K);
    const size_t key_bytes = (size_t)G_out * sizeof(int64_t);
    uint64_t kh = 0ULL;
    if (cacheable) {
        kh = sscm_xxh64(cin, key_bytes, 0ULL);
        mutex_lock(&so->col_mu);
        for (int i = 0; i < so->n_col_cache; i++) {
            sscm_col_map *cand = so->col_cache[i];
            if (cand->n_out_cols == G_out && cand->key_hash == kh &&
                (G_out == 0 || memcmp(cand->col_idx_copy, cin, key_bytes) == 0)) {
                if (i > 0) {
                    for (int k = i; k > 0; k--) so->col_cache[k] = so->col_cache[k - 1];
                    so->col_cache[0] = cand;
                }
                atomic_add32(&cand->refs, 1);
                mutex_unlock(&so->col_mu);
                return cand;
            }
        }
        mutex_unlock(&so->col_mu);
    }

    int is_identity = (G_out == G);
    int is_monotone = 1;
    int64_t prev_src = -1;
    for (int64_t co = 0; co < G_out; co++) {
        int64_t src_c = cin[co];
        if (src_c < 0 || src_c >= G) {
            PyErr_Format(PyExc_IndexError, "Column index %lld out of bounds for %d columns", (long long)src_c, G);
            *out_err = -1;
            return NULL;
        }
        if (src_c != co) is_identity = 0;
        if (src_c <= prev_src) is_monotone = 0;
        prev_src = src_c;
    }
    if (is_identity) return CoreStore_get_or_build_col_map(so, NULL, G, out_err);

    sscm_col_map *cm = (sscm_col_map *)calloc(1, sizeof(sscm_col_map));
    if (!cm) { PyErr_NoMemory(); *out_err = -1; return NULL; }
    mutex_init(&cm->vec_mu);
    cm->refs = 1;
    cm->key_hash = kh;
    cm->n_out_cols = G_out;
    cm->is_full_cols = 0;
    cm->is_monotone_cols = (uint8_t)is_monotone;

    size_t g_alloc = (size_t)(G > 0 ? G : 1);
    size_t k_alloc = (size_t)(G_out > 0 ? G_out : 1);
    cm->col_of_stored = (int32_t *)malloc(sizeof(int32_t) * g_alloc);
    if (cacheable && G_out > 0) {
        cm->col_idx_copy = (int64_t *)malloc(key_bytes);
        if (!cm->col_idx_copy) { sscm_col_map_decref(cm); PyErr_NoMemory(); *out_err = -1; return NULL; }
        memcpy(cm->col_idx_copy, cin, key_bytes);
    }
    if (!cm->col_of_stored) { sscm_col_map_decref(cm); PyErr_NoMemory(); *out_err = -1; return NULL; }

    int has_dup = 0;
    int inv_rc = sscm_sos_invert_subset(
        St, cin, G_out, cm->col_of_stored, &has_dup, &cm->col_dup_ptr, &cm->col_dup_out
    );
    if (inv_rc != SSCM_OK) {
        sscm_col_map_decref(cm);
        PyErr_NoMemory();
        *out_err = -1;
        return NULL;
    }
    if (has_dup) {
        cm->is_monotone_cols = 0;
        cm->has_dup_cols = 1;
    } else {
        cm->sid_of_out = (int32_t *)calloc(k_alloc, sizeof(int32_t));
        if (!cm->sid_of_out) { sscm_col_map_decref(cm); PyErr_NoMemory(); *out_err = -1; return NULL; }
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t co = cm->col_of_stored[sid];
            if (co >= 0) cm->sid_of_out[co] = sid;
        }
    }

    uint64_t wmask = 0ULL;
    for (int s = 0; s < S; s++) {
        int32_t glo = St->L.tile_col_cuts[s], ghi = St->L.tile_col_cuts[s + 1];
        int any = 0, all = !has_dup;
        for (int32_t sid = glo; sid < ghi; sid++) {
            if (cm->col_of_stored[sid] >= 0) any = 1;
            else all = 0;
        }
        if (any) wmask |= 1ULL << s;
        cm->tile_col_all[s] = (uint8_t)(any && all);
    }
    cm->want_mask = wmask;

    if (cacheable) {
        mutex_lock(&so->col_mu);
        atomic_add32(&cm->refs, 1);
        sscm_col_map *evicted = NULL;
        if (so->n_col_cache == SSCM_COL_CACHE_SLOTS) {
            evicted = so->col_cache[SSCM_COL_CACHE_SLOTS - 1];
        } else {
            so->n_col_cache++;
        }
        for (int k = so->n_col_cache - 1; k > 0; k--) so->col_cache[k] = so->col_cache[k - 1];
        so->col_cache[0] = cm;
        mutex_unlock(&so->col_mu);
        sscm_col_map_decref(evicted);
    }
    return cm;
}

static PyObject *CoreView_new(PyTypeObject *subtype, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {
        "store", "n_out_rows", "n_out_cols", "row_idx", "col_idx", "vt",
        "op_codes", "op_args", "op_args2", "op_vecs", "r_post", "c_post", NULL
    };
    PyObject *store_obj = NULL;
    long long n_out_rows_ll = 0, n_out_cols_ll = 0;
    PyObject *row_idx_obj = Py_None, *col_idx_obj = Py_None;
    int vt = SSCM_VT_F64;
    PyObject *op_codes_obj = Py_None, *op_args_obj = Py_None, *op_args2_obj = Py_None, *op_vecs_obj = Py_None;
    PyObject *r_post_obj = Py_None, *c_post_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OLL|OOiOOOOOO", kwlist,
            &store_obj, &n_out_rows_ll, &n_out_cols_ll,
            &row_idx_obj, &col_idx_obj, &vt,
            &op_codes_obj, &op_args_obj, &op_args2_obj, &op_vecs_obj,
            &r_post_obj, &c_post_obj)) {
        return NULL;
    }
    if (Py_TYPE(store_obj) != (PyTypeObject *)CoreStoreType) {
        PyErr_SetString(PyExc_TypeError, "store must be a CoreStore");
        return NULL;
    }
    if (n_out_rows_ll < 0 || n_out_cols_ll < 0 || n_out_cols_ll > 0x7FFFFFFFLL) {
        PyErr_SetString(PyExc_ValueError, "Invalid view output dimensions");
        return NULL;
    }

    CoreStoreObject *so = (CoreStoreObject *)store_obj;
    const sscm_store *St = &so->St;
    const int64_t N = St->n_rows;
    const int32_t G = St->L.G;
    const int64_t N_out = (int64_t)n_out_rows_ll;
    const int64_t G_out = (int64_t)n_out_cols_ll;

    allocfunc tp_alloc = (allocfunc)PyType_GetSlot(subtype, Py_tp_alloc);
    CoreViewObject *vo = (CoreViewObject *)tp_alloc(subtype, 0);
    if (!vo) return NULL;
    memset(&vo->V, 0, sizeof(vo->V));
    Py_INCREF((PyObject *)so);
    vo->store = so;
    vo->V.n_out_rows = N_out;
    vo->V.n_out_cols = G_out;
    vo->V.vt = (uint8_t)vt;

    /* 1. Row index mapping (`logical_row -> stored_row`) */
    if (row_idx_obj == Py_None) {
        if (N_out != N) {
            Py_DECREF(vo);
            PyErr_SetString(PyExc_ValueError, "n_out_rows != store.n_rows when row_idx is None");
            return NULL;
        }
        vo->V.is_full_rows = 1;
        vo->V.st_rows = NULL;
    } else {
        Py_buffer rb;
        int hr = 0;
        if (sscm_get_opt_ro_buf(row_idx_obj, &rb, &hr, (size_t)N_out * sizeof(int64_t), "row_idx") != 0) {
            Py_DECREF(vo);
            return NULL;
        }
        vo->owned_st_rows = (int64_t *)malloc(sizeof(int64_t) * (size_t)(N_out > 0 ? N_out : 1));
        if (!vo->owned_st_rows) {
            sscm_rel_buf(&rb, hr);
            Py_DECREF(vo);
            return PyErr_NoMemory();
        }
        const int64_t *rin = (const int64_t *)rb.buf;
        for (int64_t i = 0; i < N_out; i++) {
            int64_t lr = rin[i];
            if (lr < 0 || lr >= N) {
                sscm_rel_buf(&rb, hr);
                Py_DECREF(vo);
                PyErr_Format(PyExc_IndexError, "Row index %lld out of bounds for %lld rows", (long long)lr, (long long)N);
                return NULL;
            }
            vo->owned_st_rows[i] = sscm_stored_of_row_at(St, lr);
        }
        sscm_rel_buf(&rb, hr);
        vo->V.is_full_rows = 0;
        vo->V.st_rows = vo->owned_st_rows;
    }

    /* 2. Column index mapping (`stored_col -> output_col(s)`, `want_mask`, `tile_col_all`, `is_monotone_cols`) */
    const int S = St->L.n_tile_cols;
    if (col_idx_obj == Py_None) {
        if (G_out != G) {
            Py_DECREF(vo);
            PyErr_SetString(PyExc_ValueError, "n_out_cols != store.n_cols when col_idx is None");
            return NULL;
        }
        vo->V.is_full_cols = 1;
        vo->V.has_dup_cols = 0;
        vo->V.is_monotone_cols = 1;
        vo->V.col_of_stored = NULL;
        vo->V.want_mask = (S == 64) ? ~0ULL : ((S > 0) ? ((1ULL << S) - 1ULL) : 0ULL);
        for (int s = 0; s < S; s++) vo->V.tile_col_all[s] = 1;
        if (op_codes_obj != Py_None || c_post_obj != Py_None) {
            int cm_err = 0;
            vo->col_map = CoreStore_get_or_build_col_map(so, NULL, G, &cm_err);
            if (cm_err != 0) { Py_DECREF(vo); return NULL; }
        }
    } else {
        Py_buffer cb;
        int hc = 0;
        if (sscm_get_opt_ro_buf(col_idx_obj, &cb, &hc, (size_t)G_out * sizeof(int64_t), "col_idx") != 0) {
            Py_DECREF(vo);
            return NULL;
        }
        int cm_err = 0;
        sscm_col_map *cm = CoreStore_get_or_build_col_map(so, (const int64_t *)cb.buf, G_out, &cm_err);
        sscm_rel_buf(&cb, hc);
        if (cm_err != 0) {
            Py_DECREF(vo);
            return NULL;
        }
        vo->col_map = cm;
        vo->V.is_full_cols = cm->is_full_cols;
        vo->V.has_dup_cols = cm->has_dup_cols;
        vo->V.is_monotone_cols = cm->is_monotone_cols;
        vo->V.col_of_stored = cm->col_of_stored;
        vo->V.col_dup_ptr = cm->col_dup_ptr;
        vo->V.col_dup_out = cm->col_dup_out;
        vo->V.want_mask = cm->want_mask;
        memcpy(vo->V.tile_col_all, cm->tile_col_all, sizeof(vo->V.tile_col_all));
    }

    uint32_t op0_dict_len = 0u;
    /* 3. Zero-preserving `phi_core` pipeline (`op_codes`, `op_args`, `op_args2`, `op_vecs`) */
    if (op_codes_obj != Py_None) {
        Py_buffer bc, ba1, ba2;
        int hc = 0, ha1 = 0, ha2 = 0;
        if (sscm_get_ro_buf(op_codes_obj, &bc, 0u, "op_codes") != 0) { Py_DECREF(vo); return NULL; }
        hc = 1;
        if ((bc.len % 4) != 0 || bc.len / 4 > SSCM_MAX_OPS) {
            sscm_rel_buf(&bc, hc);
            Py_DECREF(vo);
            PyErr_SetString(PyExc_ValueError, "Invalid op_codes length (exceeds SSCM_MAX_OPS=32)");
            return NULL;
        }
        int32_t nops = (int32_t)(bc.len / 4);
        if (nops > 0) {
            if (sscm_get_opt_ro_buf(op_args_obj, &ba1, &ha1, (size_t)nops * 8u, "op_args") != 0 ||
                sscm_get_opt_ro_buf(op_args2_obj, &ba2, &ha2, (size_t)nops * 8u, "op_args2") != 0) {
                sscm_rel_buf(&bc, hc);
                sscm_rel_buf(&ba1, ha1);
                sscm_rel_buf(&ba2, ha2);
                Py_DECREF(vo);
                return NULL;
            }
            PyObject *vecs_tup = PySequence_Tuple(op_vecs_obj);
            if (!vecs_tup || PyTuple_Size(vecs_tup) != nops) {
                Py_XDECREF(vecs_tup);
                sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                Py_DECREF(vo);
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "op_vecs must have length == nops");
                return NULL;
            }

            vo->owned_op_codes = (int32_t *)malloc((size_t)nops * 4u);
            vo->owned_op_args = (double *)calloc((size_t)nops, 8u);
            vo->owned_op_args2 = (double *)calloc((size_t)nops, 8u);
            vo->owned_op_vec_ptrs = (const double **)calloc((size_t)nops, sizeof(const double *));
            vo->owned_op_vecs_alloc = (double **)calloc((size_t)nops, sizeof(double *));
            vo->owned_op_vec_codes = (const void **)calloc((size_t)nops, sizeof(const void *));
            vo->owned_op_vec_kinds = (uint8_t *)calloc((size_t)nops, sizeof(uint8_t));
            vo->owned_op_svecs = (sscm_svec *)calloc((size_t)nops, sizeof(sscm_svec));
            if (!vo->owned_op_codes || !vo->owned_op_args || !vo->owned_op_args2 ||
                !vo->owned_op_vec_ptrs || !vo->owned_op_vecs_alloc ||
                !vo->owned_op_vec_codes || !vo->owned_op_vec_kinds || !vo->owned_op_svecs) {
                Py_DECREF(vecs_tup);
                sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                Py_DECREF(vo);
                return PyErr_NoMemory();
            }
            memcpy(vo->owned_op_codes, bc.buf, (size_t)nops * 4u);
            if (ha1) memcpy(vo->owned_op_args, ba1.buf, (size_t)nops * 8u);
            if (ha2) memcpy(vo->owned_op_args2, ba2.buf, (size_t)nops * 8u);
            vo->V.nops = nops;

            for (int32_t i = 0; i < nops; i++) {
                PyObject *vitem = PyTuple_GetItem(vecs_tup, i);
                int32_t code = vo->owned_op_codes[i];
                if (vitem == Py_None) {
                    if (code == SSCM_OP_ROWMUL || code == SSCM_OP_COLMUL) {
                        Py_DECREF(vecs_tup);
                        sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                        Py_DECREF(vo);
                        PyErr_SetString(PyExc_ValueError, "ROWMUL/COLMUL requires a non-None vector");
                        return NULL;
                    }
                    continue;
                }
                if (code == SSCM_OP_COLMUL) {
                    Py_buffer bv;
                    int hv = 0;
                    size_t exp_len = (size_t)G_out * 8u;
                    if (sscm_get_opt_ro_buf(vitem, &bv, &hv, exp_len, "op_vec") != 0) {
                        Py_DECREF(vecs_tup);
                        sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                        Py_DECREF(vo);
                        return NULL;
                    }
                    const double *vin = (const double *)bv.buf;
                    if (!vo->V.has_dup_cols) {
                        const double *vst = sscm_col_map_get_st_vec(
                            vo->col_map, St, vin, G_out, &vo->owned_op_vecs_alloc[i]
                        );
                        sscm_rel_buf(&bv, hv);
                        if (!vst) {
                            Py_DECREF(vecs_tup);
                            sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                            Py_DECREF(vo);
                            return PyErr_NoMemory();
                        }
                        vo->owned_op_vec_ptrs[i] = vst;
                    } else {
                        static const double zero_col_f64 = 0.0;
                        const double *cptr = (G_out > 0 && bv.buf) ? vin : &zero_col_f64;
                        if (hv && CoreView_pin_buf(vo, &bv) != 0) {
                            sscm_rel_buf(&bv, hv); Py_DECREF(vecs_tup);
                            sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                            Py_DECREF(vo);
                            return NULL;
                        }
                        vo->owned_op_vec_ptrs[i] = cptr;
                    }
                } else {
                    if (CoreView_parse_row_vec(
                            vo, vitem, N_out, &vo->owned_op_svecs[i], &vo->owned_op_vecs_alloc[i],
                            &vo->owned_op_vec_ptrs[i],
                            &vo->owned_op_vec_codes[i],
                            &vo->owned_op_vec_kinds[i],
                            (i == 0) ? &op0_dict_len : NULL,
                            "op_vec") != 0) {
                        Py_DECREF(vecs_tup);
                        sscm_rel_buf(&bc, hc); sscm_rel_buf(&ba1, ha1); sscm_rel_buf(&ba2, ha2);
                        Py_DECREF(vo);
                        return NULL;
                    }
                }
            }
            Py_DECREF(vecs_tup);
            vo->V.op_codes = vo->owned_op_codes;
            vo->V.op_args = vo->owned_op_args;
            vo->V.op_args2 = vo->owned_op_args2;
            vo->V.op_vecs = vo->owned_op_vec_ptrs;
            vo->V.op_vec_codes = vo->owned_op_vec_codes;
            vo->V.op_vec_kinds = vo->owned_op_vec_kinds;
        }
        sscm_rel_buf(&bc, hc);
        sscm_rel_buf(&ba1, ha1);
        sscm_rel_buf(&ba2, ha2);
    }

    /* 4. Post-core outer scales (`r_post`, `c_post` + pre-permuted `c_post_st`) */
    if (r_post_obj != Py_None) {
        if (CoreView_parse_row_vec(
                vo, r_post_obj, N_out, &vo->owned_r_post_svec, &vo->owned_r_post_dict,
                &vo->V.r_post,
                &vo->V.r_post_codes,
                &vo->V.r_post_kind,
                NULL,
                "r_post") != 0) {
            Py_DECREF(vo);
            return NULL;
        }
    }

    if (c_post_obj != Py_None) {
        static const double zero_cpost_f64 = 0.0;
        Py_buffer bc;
        int hc = 0;
        if (sscm_get_opt_ro_buf(c_post_obj, &bc, &hc, (size_t)G_out * 8u, "c_post") != 0) {
            Py_DECREF(vo);
            return NULL;
        }
        const double *cptr = (G_out > 0 && bc.buf) ? (const double *)bc.buf : &zero_cpost_f64;
        if (hc && CoreView_pin_buf(vo, &bc) != 0) {
            sscm_rel_buf(&bc, hc);
            Py_DECREF(vo);
            return NULL;
        }
        vo->V.c_post = cptr;

        if (!vo->V.has_dup_cols) {
            const double *cp_st = sscm_col_map_get_st_vec(
                vo->col_map, St, vo->V.c_post, G_out, &vo->owned_c_post_st
            );
            if (!cp_st) { Py_DECREF(vo); return PyErr_NoMemory(); }
            vo->V.c_post_st = cp_st;
        }
    }

    sscm_init_view_eval(&vo->V);

    /* Precompute 0-ULP `w1_dict[0..U)` for LUT16 views with a single dict-coded `op_vecs[0]`,
       eliminating per-row scalar `log1p`/`phi(1)` calls across all LUT16 kernels! */
    if (vo->V.eval_mode == SSCM_EVAL_LUT16 && !vo->V.r_post && !vo->V.c_post &&
        vo->V.nops >= 1 && vo->V.op_vec_kinds && vo->V.op_vec_kinds[0] != SSCM_VEC_RAW &&
        op0_dict_len > 0u && N_out >= (int64_t)op0_dict_len) {
        int other_rvec = 0;
        for (int32_t i = 1; i < vo->V.nops; i++) {
            if (vo->V.op_vecs[i] != NULL) { other_rvec = 1; break; }
        }
        if (!other_rvec) {
            vo->owned_w1_dict = (double *)malloc(sizeof(double) * (size_t)op0_dict_len);
            if (!vo->owned_w1_dict) {
                Py_DECREF(vo);
                return PyErr_NoMemory();
            }
            sscm_view tmpV = vo->V;
            tmpV.op_vec_kinds = NULL;
            tmpV.op_vec_codes = NULL;
            tmpV.w1_dict = NULL;
            sscm_row_lut tmpL;
            int all_nz = sscm_is_pos_monotone_chain(&vo->V);
            for (uint32_t c = 0u; c < op0_dict_len; c++) {
                sscm_lut_setup_params(&tmpL, &tmpV, (int64_t)c);
                double w1c = sscm_lut_compute_miss(&tmpL, &tmpV, 1u);
                vo->owned_w1_dict[c] = w1c;
                if (all_nz && (!(vo->V.op_vecs[0][c] > 0.0) || !(w1c != 0.0 && isfinite(w1c)))) all_nz = 0;
            }
            vo->V.w1_dict = vo->owned_w1_dict;
            vo->V.all_rows_strictly_nz = (uint8_t)all_nz;
        }
    } else if (vo->V.eval_mode == SSCM_EVAL_LUT16 && !vo->V.r_post && !vo->V.c_post &&
               N_out > 0 && N_out <= 4096) {
        vo->owned_w1_row = (double *)malloc(sizeof(double) * (size_t)N_out);
        if (!vo->owned_w1_row) {
            Py_DECREF(vo);
            return PyErr_NoMemory();
        }
        int all_nz = sscm_is_pos_monotone_chain(&vo->V);
        if (vo->V.is_scale_log1p && vo->V.scale_s1_mode == 1u &&
            (!vo->V.op_vec_kinds || vo->V.op_vec_kinds[0] == SSCM_VEC_RAW) && !vo->V.scale_s2_mode) {
            const double *rs = vo->V.op_vecs[0];
            vmath_log1p_f64(rs, vo->owned_w1_row, (size_t)N_out);
            double lmul = (vo->V.log_base_mode == 0u) ? 1.0 : ((vo->V.log_base_mode == 1u) ? SSCM_INV_LN2 : SSCM_INV_LN10);
            if (lmul != 1.0) vmath_scale_f64(vo->owned_w1_row, lmul, (size_t)N_out);
            vmath_finish_vt_f64(vo->owned_w1_row, sscm_vt_mode(&vo->V), (size_t)N_out);
            if (all_nz) {
                for (int64_t ro = 0; ro < N_out; ro++) {
                    double w1r = vo->owned_w1_row[ro];
                    if (!(rs[ro] > 0.0) || !(w1r != 0.0 && isfinite(w1r))) { all_nz = 0; break; }
                }
            }
        } else {
            sscm_row_lut tmpL;
            for (int64_t ro = 0; ro < N_out; ro++) {
                sscm_lut_setup_params(&tmpL, &vo->V, ro);
                double w1r = sscm_lut_compute_miss(&tmpL, &vo->V, 1u);
                vo->owned_w1_row[ro] = w1r;
                if (all_nz) {
                    for (int32_t i = 0; i < vo->V.nops; i++) {
                        if (vo->V.op_codes[i] == SSCM_OP_ROWMUL && !(sscm_op_rvec_at(&vo->V, i, ro) > 0.0)) {
                            all_nz = 0;
                            break;
                        }
                    }
                    if (!(w1r != 0.0 && isfinite(w1r))) all_nz = 0;
                }
            }
        }
        vo->V.w1_row = vo->owned_w1_row;
        vo->V.all_rows_strictly_nz = (uint8_t)all_nz;
    }

    return (PyObject *)vo;
}

static PyObject *CoreView_info(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    CoreViewObject *vo = (CoreViewObject *)self;
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    #define VSET(k, v) do { \
        PyObject *_o = PyLong_FromLongLong((long long)(v)); \
        if (!_o || PyDict_SetItemString(d, k, _o) < 0) { Py_XDECREF(_o); Py_DECREF(d); return NULL; } \
        Py_DECREF(_o); \
    } while (0)
    VSET("n_out_rows", vo->V.n_out_rows);
    VSET("n_out_cols", vo->V.n_out_cols);
    VSET("eval_mode", vo->V.eval_mode);
    VSET("vt", vo->V.vt);
    VSET("is_full_rows", vo->V.is_full_rows);
    VSET("is_full_cols", vo->V.is_full_cols);
    VSET("has_dup_cols", vo->V.has_dup_cols);
    VSET("nops", vo->V.nops);
    PyObject *wm = PyLong_FromUnsignedLongLong((unsigned long long)vo->V.want_mask);
    if (!wm || PyDict_SetItemString(d, "want_mask", wm) < 0) { Py_XDECREF(wm); Py_DECREF(d); return NULL; }
    Py_DECREF(wm);
    #undef VSET
    return d;
}

static PyMethodDef CoreView_methods[] = {
    {"info", CoreView_info, METH_NOARGS, "Return view execution metadata dictionary."},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot CoreView_slots[] = {
    {Py_tp_new, (void *)CoreView_new},
    {Py_tp_dealloc, (void *)CoreView_dealloc},
    {Py_tp_methods, (void *)CoreView_methods},
    {0, NULL}
};

static PyType_Spec CoreView_spec = {
    .name = "sscm." SSCM_MOD_NAME ".CoreView",
    .basicsize = sizeof(CoreViewObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = CoreView_slots,
};


/* ---------------------------------------------------------------- 4. Layout & type validation helpers */

static int sscm_check_store(PyObject *obj, CoreStoreObject **out_so) {
    if (Py_TYPE(obj) != (PyTypeObject *)CoreStoreType) {
        PyErr_SetString(PyExc_TypeError, "Expected CoreStore instance");
        return -1;
    }
    *out_so = (CoreStoreObject *)obj;
    return 0;
}

static int sscm_check_view(PyObject *obj, CoreViewObject **out_vo) {
    if (Py_TYPE(obj) != (PyTypeObject *)CoreViewType) {
        PyErr_SetString(PyExc_TypeError, "Expected CoreView instance");
        return -1;
    }
    *out_vo = (CoreViewObject *)obj;
    return 0;
}

static size_t sscm_in_elem_size(int kind) {
    switch (kind) {
    case SSCM_IN_I32:
    case SSCM_IN_U32:
    case SSCM_IN_F32:
        return 4u;
    case SSCM_IN_I64:
    case SSCM_IN_U64:
    case SSCM_IN_F64:
        return 8u;
    case SSCM_IN_I16:
    case SSCM_IN_U16:
        return 2u;
    case SSCM_IN_I8:
    case SSCM_IN_U8:
    case SSCM_IN_BOOL:
        return 1u;
    default:
        return 0u;
    }
}

static size_t sscm_out_elem_size(int kind) {
    switch (kind) {
    case SSCM_OK_F64:
    case SSCM_OK_I64:
    case SSCM_OK_U64:
        return 8u;
    case SSCM_OK_F32:
    case SSCM_OK_I32:
    case SSCM_OK_U32:
        return 4u;
    case SSCM_OK_BOOL:
        return 1u;
    default:
        return 0u;
    }
}

static int sscm_getattr_i32(PyObject *obj, const char *name, int *out) {
    PyObject *o = PyObject_GetAttrString(obj, name);
    if (!o) return -1;
    long v = PyLong_AsLong(o);
    Py_DECREF(o);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (v < -2147483647L - 1L || v > 2147483647L) {
        PyErr_Format(PyExc_ValueError, "Layout.%s out of int32 range", name);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int sscm_getattr_u32(PyObject *obj, const char *name, unsigned long long *out) {
    PyObject *o = PyObject_GetAttrString(obj, name);
    if (!o) return -1;
    long long v = PyLong_AsLongLong(o);
    Py_DECREF(o);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (v < 0 || v > 0xFFFFFFFFLL) {
        PyErr_Format(PyExc_ValueError, "Layout.%s out of uint32 range", name);
        return -1;
    }
    *out = (unsigned long long)v;
    return 0;
}

static int sscm_getattr_bool_int(PyObject *obj, const char *name, int *out) {
    PyObject *o = PyObject_GetAttrString(obj, name);
    if (!o) return -1;
    int t = PyObject_IsTrue(o);
    Py_DECREF(o);
    if (t < 0) return -1;
    *out = t;
    return 0;
}

static int sscm_parse_layout(
    PyObject *layout_obj, PyObject *src_obj, PyObject *st_obj,
    sscm_layout *L, Py_buffer *b_src, int *h_src, Py_buffer *b_st, int *h_st
) {
    memset(L, 0, sizeof(*L));
    memset(b_src, 0, sizeof(*b_src));
    memset(b_st, 0, sizeof(*b_st));
    *h_src = 0;
    *h_st = 0;

    int G = 0, S = 0, ndense = 0, RG = 0, band = 0;
    unsigned long long max_val_ull = 0ULL;
    int pos_mode = 0, gene_nnz_exact = 0, has_row_order = 0, tr_shift = 0;
    int sef_pct = 100, absef_pct = 80;
    PyObject *cuts_seq = NULL, *wm_seq = NULL, *wl_seq = NULL;
    PyObject *owned_cuts = NULL, *owned_wm = NULL, *owned_wl = NULL;
    PyObject *owned_src = NULL, *owned_st = NULL;

    if (PyTuple_Check(layout_obj)) {
        if (!PyArg_ParseTuple(layout_obj, "iiiiiKiiiOOO|iii",
                              &G, &S, &ndense, &RG, &band, &max_val_ull,
                              &pos_mode, &gene_nnz_exact, &has_row_order,
                              &cuts_seq, &wm_seq, &wl_seq, &tr_shift, &sef_pct, &absef_pct)) {
            return -1;
        }
    } else {
        if (sscm_getattr_i32(layout_obj, "G", &G) != 0 ||
            sscm_getattr_i32(layout_obj, "n_tile_cols", &S) != 0 ||
            sscm_getattr_i32(layout_obj, "ndense", &ndense) != 0 ||
            sscm_getattr_i32(layout_obj, "RG", &RG) != 0 ||
            sscm_getattr_i32(layout_obj, "band", &band) != 0 ||
            sscm_getattr_u32(layout_obj, "max_value", &max_val_ull) != 0 ||
            sscm_getattr_i32(layout_obj, "pos_mode", &pos_mode) != 0 ||
            sscm_getattr_bool_int(layout_obj, "gene_nnz_exact", &gene_nnz_exact) != 0 ||
            sscm_getattr_bool_int(layout_obj, "has_row_order", &has_row_order) != 0) {
            return -1;
        }
        if (PyObject_HasAttrString(layout_obj, "tile_row_shift")) {
            if (sscm_getattr_i32(layout_obj, "tile_row_shift", &tr_shift) != 0) return -1;
        }
        if (PyObject_HasAttrString(layout_obj, "sef_guard_pct") &&
            sscm_getattr_i32(layout_obj, "sef_guard_pct", &sef_pct) != 0) {
            return -1;
        }
        if (PyObject_HasAttrString(layout_obj, "absef_guard_pct") &&
            sscm_getattr_i32(layout_obj, "absef_guard_pct", &absef_pct) != 0) {
            return -1;
        }
        owned_cuts = PyObject_GetAttrString(layout_obj, "tile_col_cuts");
        owned_wm = PyObject_GetAttrString(layout_obj, "wm");
        owned_wl = PyObject_GetAttrString(layout_obj, "wl");
        if (!owned_cuts || !owned_wm || !owned_wl) {
            Py_XDECREF(owned_cuts); Py_XDECREF(owned_wm); Py_XDECREF(owned_wl);
            return -1;
        }
        cuts_seq = owned_cuts;
        wm_seq = owned_wm;
        wl_seq = owned_wl;
        if (src_obj == NULL || src_obj == Py_None) {
            owned_src = PyObject_GetAttrString(layout_obj, "src_of_stored");
            if (!owned_src) {
                Py_DECREF(owned_cuts); Py_DECREF(owned_wm); Py_DECREF(owned_wl);
                return -1;
            }
            src_obj = owned_src;
        }
        if (st_obj == NULL || st_obj == Py_None) {
            owned_st = PyObject_GetAttrString(layout_obj, "stored_of_src");
            if (!owned_st) {
                Py_XDECREF(owned_src);
                Py_DECREF(owned_cuts); Py_DECREF(owned_wm); Py_DECREF(owned_wl);
                return -1;
            }
            st_obj = owned_st;
        }
    }

    if (G < 0 || S < 0 || S > SSCM_MAX_TILE_COLS || ndense < 0 || ndense > S ||
        RG <= 0 || band <= 0 || max_val_ull > 0xFFFFFFFFULL ||
        tr_shift < 0 || tr_shift > (int)SSCM_MAX_TILE_ROW_SHIFT ||
        sef_pct < 1 || sef_pct > 10000 || absef_pct < 1 || absef_pct > 10000 ||
        ((uint64_t)(uint32_t)G << tr_shift) > 0x7FFFFFFFULL ||
        (G == 0 && S != 0)) {
        Py_XDECREF(owned_cuts); Py_XDECREF(owned_wm); Py_XDECREF(owned_wl);
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        PyErr_SetString(PyExc_ValueError, "Invalid sscm_layout parameters");
        return -1;
    }

    PyObject *t_seg = PySequence_Tuple(cuts_seq);
    PyObject *t_wm = PySequence_Tuple(wm_seq);
    PyObject *t_wl = PySequence_Tuple(wl_seq);
    Py_XDECREF(owned_cuts);
    Py_XDECREF(owned_wm);
    Py_XDECREF(owned_wl);
    if (!t_seg || !t_wm || !t_wl) {
        Py_XDECREF(t_seg); Py_XDECREF(t_wm); Py_XDECREF(t_wl);
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        return -1;
    }
    if (PyTuple_Size(t_seg) != (Py_ssize_t)(S + 1) ||
        PyTuple_Size(t_wm) != (Py_ssize_t)S ||
        PyTuple_Size(t_wl) != (Py_ssize_t)S) {
        Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        PyErr_SetString(PyExc_ValueError, "Layout tile tuple lengths do not match S");
        return -1;
    }

    for (int i = 0; i <= S; i++) {
        long v = PyLong_AsLong(PyTuple_GetItem(t_seg, i));
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            Py_XDECREF(owned_src); Py_XDECREF(owned_st);
            return -1;
        }
        L->tile_col_cuts[i] = (int32_t)v;
    }
    for (int s = 0; s < S; s++) {
        long wm = PyLong_AsLong(PyTuple_GetItem(t_wm, s));
        long wl = PyLong_AsLong(PyTuple_GetItem(t_wl, s));
        if ((wm == -1 || wl == -1) && PyErr_Occurred()) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            Py_XDECREF(owned_src); Py_XDECREF(owned_st);
            return -1;
        }
        if (wm < 0 || wm > 32 || wl < 1 || wl > 32) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            Py_XDECREF(owned_src); Py_XDECREF(owned_st);
            PyErr_SetString(PyExc_ValueError, "Invalid tile bit width wm/wl");
            return -1;
        }
        L->wm[s] = (uint8_t)wm;
        L->wl[s] = (uint8_t)wl;
        int32_t U = L->tile_col_cuts[s + 1] - L->tile_col_cuts[s];
        uint64_t max_m = (wm == 32) ? 0xFFFFFFFFULL : (1ULL << wm);
        if (U <= 0 || ((uint64_t)(uint32_t)U << tr_shift) > max_m) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            Py_XDECREF(owned_src); Py_XDECREF(owned_st);
            PyErr_SetString(PyExc_ValueError, "Invalid tile boundaries tile_col_cuts vs wm");
            return -1;
        }
    }
    Py_DECREF(t_seg);
    Py_DECREF(t_wm);
    Py_DECREF(t_wl);

    if (L->tile_col_cuts[0] != 0 || L->tile_col_cuts[S] > G) {
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        PyErr_SetString(PyExc_ValueError, "tile_col_cuts[0] != 0 or tile_col_cuts[S] > G");
        return -1;
    }

    if (sscm_get_opt_ro_buf(src_obj, b_src, h_src, (size_t)G * 4u, "src_of_stored") != 0) {
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        return -1;
    }
    if (sscm_get_opt_ro_buf(st_obj, b_st, h_st, (size_t)G * 4u, "stored_of_src") != 0) {
        sscm_rel_buf(b_src, *h_src);
        *h_src = 0;
        Py_XDECREF(owned_src); Py_XDECREF(owned_st);
        return -1;
    }
    Py_XDECREF(owned_src);
    Py_XDECREF(owned_st);

    if ((G > 0) && (!*h_src || !*h_st)) {
        sscm_rel_buf(b_src, *h_src);
        sscm_rel_buf(b_st, *h_st);
        *h_src = *h_st = 0;
        PyErr_SetString(PyExc_ValueError, "src_of_stored and stored_of_src buffers required when G > 0");
        return -1;
    }

    L->G = G;
    L->n_tile_cols = S;
    L->ndense = ndense;
    L->RG = RG;
    L->band = band;
    L->max_value = (uint32_t)max_val_ull;
    L->pos_mode = (uint8_t)(pos_mode != 0);
    L->gene_nnz_exact = (uint8_t)(gene_nnz_exact != 0);
    L->has_row_order = (uint8_t)(has_row_order != 0);
    L->tile_row_shift = (uint8_t)tr_shift;
    L->src_of_stored = *h_src ? (const int32_t *)b_src->buf : NULL;
    L->stored_of_src = *h_st ? (const int32_t *)b_st->buf : NULL;
    L->sef_guard_pct = (uint16_t)sef_pct;
    L->absef_guard_pct = (uint16_t)absef_pct;
    return 0;
}

static PyObject *sscm_enc_stats_to_dict(const sscm_enc_stats *st, int S) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    uint64_t tab_m_sum = 0, tab_tag_sum = 0, tab_L_sum = 0;
    uint64_t pos_sum = 0, val_sum = 0, nnz_sum = 0;
    uint64_t n_tag_tot[3] = {0, 0, 0};
    for (int s = 0; s < S; s++) {
        tab_m_sum += st->tab_m[s];
        tab_tag_sum += st->tab_tag[s];
        tab_L_sum += st->tab_L[s];
        pos_sum += st->pos_bits[s];
        val_sum += st->val_bits[s];
        nnz_sum += st->tile_col_nnz[s];
        for (int t = 0; t < 3; t++) n_tag_tot[t] += st->n_tag[s][t];
    }
    #define ST_SET(k, v) do { \
        PyObject *_o = PyLong_FromUnsignedLongLong((unsigned long long)(v)); \
        if (!_o || PyDict_SetItemString(d, k, _o) < 0) { Py_XDECREF(_o); Py_DECREF(d); return NULL; } \
        Py_DECREF(_o); \
    } while (0)
    ST_SET("tab_mask_bits", st->tab_mask);
    ST_SET("tab_m_bits", tab_m_sum);
    ST_SET("tab_tag_bits", tab_tag_sum);
    ST_SET("tab_L_bits", tab_L_sum);
    ST_SET("pos_bits", pos_sum);
    ST_SET("val_bits", val_sum);
    ST_SET("pad_bits", st->pad_bits);
    ST_SET("tile_col_nnz", nnz_sum);
    ST_SET("n_vblocks", st->n_vblocks);
    ST_SET("n_all_ones", st->n_all_ones);
    ST_SET("n_k_ext", st->n_k_ext);
    ST_SET("n_ovf_mode0", st->n_ovf_mode0);
    ST_SET("n_ovf_mode1", st->n_ovf_mode1);
    ST_SET("n_ovf_entries", st->n_ovf_entries);
    ST_SET("n_bitmap64", n_tag_tot[0]);
    ST_SET("n_sef64", n_tag_tot[1]);
    ST_SET("n_absef64", n_tag_tot[2]);
    #undef ST_SET
    return d;
}

/* ---------------------------------------------------------------- 5. System & Runtime Functions */

static PyObject *py_cpu_features(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(ignored)) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    const char *arch =
#if defined(__aarch64__) || defined(_M_ARM64)
        "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
        "x86_64";
#else
        "other";
#endif
    const char *compiled_isa =
#if defined(__AVX512F__)
        "v4";
#elif defined(__AVX2__)
        "v3";
#elif defined(__ARM_FEATURE_SVE) || defined(SSCM_BUILD_SVE)
        "sve";
#elif SSCM_ARM64_NEON
        "neon";
#else
        "portable";
#endif

    PyObject *o_arch = PyUnicode_FromString(arch);
    PyObject *o_isa = PyUnicode_FromString(compiled_isa);
    PyObject *o_neon = PyBool_FromLong(cpu_has_neon());
    PyObject *o_sve = PyBool_FromLong(cpu_runs_sve());
    PyObject *o_v3 = PyBool_FromLong(cpu_runs_v3());
    PyObject *o_v4 = PyBool_FromLong(cpu_runs_v4());
    PyObject *o_abi = PyLong_FromLong(SSCM_ABI_VERSION);
    if (!o_arch || !o_isa || !o_neon || !o_sve || !o_v3 || !o_v4 || !o_abi ||
        PyDict_SetItemString(d, "arch", o_arch) < 0 ||
        PyDict_SetItemString(d, "compiled_isa", o_isa) < 0 ||
        PyDict_SetItemString(d, "neon", o_neon) < 0 ||
        PyDict_SetItemString(d, "sve", o_sve) < 0 ||
        PyDict_SetItemString(d, "v3", o_v3) < 0 ||
        PyDict_SetItemString(d, "v4", o_v4) < 0 ||
        PyDict_SetItemString(d, "abi_version", o_abi) < 0) {
        Py_XDECREF(o_arch); Py_XDECREF(o_isa); Py_XDECREF(o_neon); Py_XDECREF(o_sve);
        Py_XDECREF(o_v3); Py_XDECREF(o_v4); Py_XDECREF(o_abi);
        Py_DECREF(d);
        return NULL;
    }
    Py_DECREF(o_arch); Py_DECREF(o_isa); Py_DECREF(o_neon); Py_DECREF(o_sve);
    Py_DECREF(o_v3); Py_DECREF(o_v4); Py_DECREF(o_abi);
    return d;
}

static PyObject *py_set_thread_budget(PyObject *Py_UNUSED(self), PyObject *args) {
    int n = 0;
    if (!PyArg_ParseTuple(args, "i", &n)) return NULL;
    sscm_set_thread_budget(n);
    Py_RETURN_NONE;
}

static PyObject *py_pool_stats(PyObject *Py_UNUSED(self), PyObject *args) {
    int reset = 0;
    if (!PyArg_ParseTuple(args, "|p", &reset)) return NULL;
    int64_t st[4] = {0, 0, 0, 0};
    sscm_pool_stats(st, reset);
    return Py_BuildValue("(LLLL)", (long long)st[0], (long long)st[1], (long long)st[2], (long long)st[3]);
}

static PyObject *py_pool_arena_bytes(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(ignored)) {
    return PyLong_FromUnsignedLongLong((unsigned long long)sscm_pool_arena_bytes());
}

static PyObject *py_bucket_rows_by_pipe(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_por = NULL, *o_ri = NULL, *o_off = NULL, *o_gr = NULL, *o_op = NULL;
    int n_pipes = 0;
    if (!PyArg_ParseTuple(args, "OOiOOO", &o_por, &o_ri, &n_pipes, &o_off, &o_gr, &o_op)) return NULL;
    if (n_pipes < 1) {
        PyErr_SetString(PyExc_ValueError, "n_pipes must be >= 1");
        return NULL;
    }
    Py_buffer b_por, b_ri, b_off, b_gr, b_op;
    int h_por = 0, h_ri = 0, h_off = 0, h_gr = 0, h_op = 0;
    if (sscm_get_ro_buf(o_por, &b_por, 0u, "pipe_of_row") != 0) return NULL;
    h_por = 1;
    if (sscm_get_ro_buf(o_ri, &b_ri, 0u, "row_idx") != 0) { sscm_rel_buf(&b_por, h_por); return NULL; }
    h_ri = 1;
    if ((b_por.len % 4) != 0 || (b_ri.len % 8) != 0) {
        sscm_rel_buf(&b_por, h_por); sscm_rel_buf(&b_ri, h_ri);
        PyErr_SetString(PyExc_ValueError, "pipe_of_row must be int32 and row_idx must be int64");
        return NULL;
    }
    int64_t total_rows = (int64_t)(b_por.len / 4);
    int64_t n = (int64_t)(b_ri.len / 8);

    if (sscm_get_opt_rw_buf(o_off, &b_off, &h_off, (size_t)(n_pipes + 1) * 8u, "offsets_out") != 0 ||
        sscm_get_opt_rw_buf(o_gr, &b_gr, &h_gr, (size_t)n * 8u, "grouped_rows_out") != 0 ||
        sscm_get_opt_rw_buf(o_op, &b_op, &h_op, (size_t)n * 8u, "orig_pos_out") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    if (n >= 65536) {
        SSCM_BEGIN_NOGIL(ts);
        rc = sscm_bucket_rows_by_pipe((const int32_t *)b_por.buf, total_rows, n_pipes,
                                      (const int64_t *)b_ri.buf, n,
                                      (int64_t *)b_off.buf, (int64_t *)b_gr.buf, (int64_t *)b_op.buf);
        SSCM_END_NOGIL(ts);
    } else {
        rc = sscm_bucket_rows_by_pipe((const int32_t *)b_por.buf, total_rows, n_pipes,
                                      (const int64_t *)b_ri.buf, n,
                                      (int64_t *)b_off.buf, (int64_t *)b_gr.buf, (int64_t *)b_op.buf);
    }

done:
    sscm_rel_buf(&b_por, h_por);
    sscm_rel_buf(&b_ri, h_ri);
    sscm_rel_buf(&b_off, h_off);
    sscm_rel_buf(&b_gr, h_gr);
    sscm_rel_buf(&b_op, h_op);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, "Row index or pipeline ID out of bounds in bucket_rows_by_pipe");
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- 6. Codec & Transcoding Functions */

static PyObject *py_pack_u32(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_in = NULL;
    if (!PyArg_ParseTuple(args, "O", &o_in)) return NULL;
    Py_buffer b_in;
    if (sscm_get_ro_buf(o_in, &b_in, 0u, "arr_u32") != 0) return NULL;
    if ((b_in.len % 4) != 0) {
        PyBuffer_Release(&b_in);
        PyErr_SetString(PyExc_ValueError, "arr_u32 byte length must be a multiple of 4");
        return NULL;
    }
    int64_t n = (int64_t)(b_in.len / 4);
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_pack_u32((const uint32_t *)b_in.buf, n, &out_buf, &out_len);
    SSCM_END_NOGIL(ts);
    PyBuffer_Release(&b_in);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return SscmBytes_Wrap(out_buf, out_len, out_len, 0);
}

static PyObject *py_unpack_u32(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_in = NULL, *o_out = NULL;
    long long n_ll = 0;
    if (!PyArg_ParseTuple(args, "OLO", &o_in, &n_ll, &o_out)) return NULL;
    if (n_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    Py_buffer b_in, b_out;
    int h_in = 0, h_out = 0;
    if (sscm_get_ro_buf(o_in, &b_in, 0u, "packed_buf") != 0) return NULL;
    h_in = 1;
    if (sscm_get_opt_rw_buf(o_out, &b_out, &h_out, (size_t)n_ll * 4u, "out_u32") != 0) {
        sscm_rel_buf(&b_in, h_in);
        return NULL;
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_unpack_u32_checked((const uint8_t *)b_in.buf, (size_t)b_in.len, (int64_t)n_ll, (uint32_t *)b_out.buf);
    SSCM_END_NOGIL(ts);
    sscm_rel_buf(&b_in, h_in);
    sscm_rel_buf(&b_out, h_out);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, "Corrupt FOR-256 metadata section");
    Py_RETURN_NONE;
}

/* ---------------- Unified Succinct Scale Vector (`SSCMSV01`) Python Bindings ---------------- */

static PyObject *py_encode_dict_f64(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_in = NULL;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "O|i", &o_in, &nthreads)) return NULL;

    Py_buffer b_in;
    if (sscm_get_ro_buf(o_in, &b_in, 0u, "arr_f64") != 0) return NULL;
    if ((b_in.len % 8) != 0) {
        PyBuffer_Release(&b_in);
        PyErr_SetString(PyExc_ValueError, "arr_f64 byte length must be a multiple of 8");
        return NULL;
    }
    int64_t N = (int64_t)(b_in.len / 8);
    if (N < 512) {
        PyBuffer_Release(&b_in);
        Py_RETURN_NONE;
    }

    uint8_t *blob = NULL;
    size_t blob_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_encode_svec_f64((const uint8_t *)b_in.buf, N, nthreads, &blob, &blob_len);
    SSCM_END_NOGIL(ts);
    PyBuffer_Release(&b_in);

    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    if (!blob) Py_RETURN_NONE;
    return SscmBytes_Wrap(blob, blob_len, blob_len, 0);
}

static PyObject *py_svec_validate(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL;
    if (!PyArg_ParseTuple(args, "O", &o_blob)) return NULL;
    Py_buffer bb;
    if (sscm_get_ro_buf(o_blob, &bb, 0u, "svec_blob") != 0) return NULL;
    sscm_svec sv;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 1);
    SSCM_END_NOGIL(ts);
    PyBuffer_Release(&bb);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, "Corrupt SSCMSV01 succinct scale vector");
    return Py_BuildValue("(KII)", (unsigned long long)sv.n_rows, (unsigned int)sv.n_dict, (unsigned int)sv.mode);
}

static PyObject *py_svec_to_f64(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None, *o_ridx = Py_None;
    int nthreads = 1;
    long long roff_ll = 0, len_ll = -1;
    if (!PyArg_ParseTuple(args, "O|iOLOL", &o_blob, &nthreads, &o_dict, &roff_ll, &o_ridx, &len_ll)) return NULL;
    Py_buffer bb, bdv, bri;
    int hdv = 0, hri = 0;
    if (sscm_get_ro_buf(o_blob, &bb, 136u, "svec_blob") != 0) return NULL;
    sscm_svec sv;
    if (sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 0) != SSCM_OK) {
        PyBuffer_Release(&bb);
        return sscm_raise_rc(SSCM_ECORRUPT, "Corrupt SSCMSV01 succinct scale vector");
    }
    const uint8_t *dict_bytes = sv.dict_bytes;
    if (o_dict != Py_None) {
        if (sscm_get_opt_ro_buf(o_dict, &bdv, &hdv, (size_t)sv.n_dict * 8u, "dict_vals") != 0) {
            PyBuffer_Release(&bb);
            return NULL;
        }
        dict_bytes = (const uint8_t *)bdv.buf;
    }
    int64_t view_len = (len_ll >= 0) ? (int64_t)len_ll : (int64_t)sv.n_rows;
    if (o_ridx != Py_None) {
        if (sscm_get_ro_buf(o_ridx, &bri, 0u, "row_idx") != 0) {
            sscm_rel_buf(&bdv, hdv);
            PyBuffer_Release(&bb);
            return NULL;
        }
        hri = 1;
        if ((bri.len % 8) != 0) {
            sscm_rel_buf(&bri, hri);
            sscm_rel_buf(&bdv, hdv);
            PyBuffer_Release(&bb);
            PyErr_SetString(PyExc_ValueError, "row_idx must be int64");
            return NULL;
        }
        int64_t ri_len = (int64_t)(bri.len / 8);
        if (len_ll < 0) view_len = ri_len;
        else if (view_len != ri_len) {
            sscm_rel_buf(&bri, hri);
            sscm_rel_buf(&bdv, hdv);
            PyBuffer_Release(&bb);
            PyErr_SetString(PyExc_ValueError, "row_idx length mismatch");
            return NULL;
        }
        const int64_t *ri = (const int64_t *)bri.buf;
        int64_t max_r = (int64_t)sv.n_rows;
        for (int64_t i = 0; i < view_len; i++) {
            if (SSCM_UNLIKELY(ri[i] < 0 || ri[i] >= max_r)) {
                sscm_rel_buf(&bri, hri);
                sscm_rel_buf(&bdv, hdv);
                PyBuffer_Release(&bb);
                PyErr_SetString(PyExc_IndexError, "svec row_idx out of bounds");
                return NULL;
            }
        }
        sv.row_idx = ri;
        sv.row_off = 0;
    } else {
        if (roff_ll < 0 || (view_len > 0 && ((uint64_t)roff_ll > sv.n_rows ||
            (uint64_t)view_len > sv.n_rows - (uint64_t)roff_ll))) {
            sscm_rel_buf(&bdv, hdv);
            PyBuffer_Release(&bb);
            PyErr_SetString(PyExc_IndexError, "svec view slice out of bounds");
            return NULL;
        }
        sv.row_off = (int64_t)roff_ll;
        sv.row_idx = NULL;
    }

    size_t out_bytes = (size_t)view_len * 8u;
    uint8_t *out = (uint8_t *)malloc(out_bytes > 0u ? out_bytes : 1u);
    if (!out) {
        sscm_rel_buf(&bri, hri);
        sscm_rel_buf(&bdv, hdv);
        PyBuffer_Release(&bb);
        return PyErr_NoMemory();
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_view_to_f64(&sv, dict_bytes, view_len, nthreads, (double *)out);
    SSCM_END_NOGIL(ts);
    sscm_rel_buf(&bri, hri);
    sscm_rel_buf(&bdv, hdv);
    PyBuffer_Release(&bb);
    if (rc != SSCM_OK) {
        free(out);
        return sscm_raise_rc(rc, NULL);
    }
    return SscmBytes_Wrap(out, out_bytes, out_bytes > 0u ? out_bytes : 1u, 0);
}

static PyObject *py_svec_at(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None;
    long long idx_ll = 0;
    if (!PyArg_ParseTuple(args, "OL|O", &o_blob, &idx_ll, &o_dict)) return NULL;
    Py_buffer bb, bdv;
    int hdv = 0;
    if (sscm_get_ro_buf(o_blob, &bb, 136u, "svec_blob") != 0) return NULL;
    sscm_svec sv;
    if (sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 0) != SSCM_OK) {
        PyBuffer_Release(&bb);
        return sscm_raise_rc(SSCM_ECORRUPT, "Corrupt SSCMSV01 succinct scale vector");
    }
    if (o_dict != Py_None) {
        if (sscm_get_opt_ro_buf(o_dict, &bdv, &hdv, (size_t)sv.n_dict * 8u, "dict_vals") != 0) {
            PyBuffer_Release(&bb);
            return NULL;
        }
        sv.dict_bytes = (const uint8_t *)bdv.buf;
    }
    if (idx_ll < 0 || (uint64_t)idx_ll >= sv.n_rows) {
        sscm_rel_buf(&bdv, hdv);
        PyBuffer_Release(&bb);
        PyErr_SetString(PyExc_IndexError, "svec index out of bounds");
        return NULL;
    }
    double val = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, (int64_t)idx_ll));
    sscm_rel_buf(&bdv, hdv);
    PyBuffer_Release(&bb);
    return PyFloat_FromDouble(val);
}

static PyObject *py_svec_slice_contig(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None;
    long long a_ll = 0, b_ll = 0;
    if (!PyArg_ParseTuple(args, "OLL|O", &o_blob, &a_ll, &b_ll, &o_dict)) return NULL;
    Py_buffer bb, bdv;
    int hdv = 0;
    if (sscm_get_ro_buf(o_blob, &bb, 136u, "svec_blob") != 0) return NULL;
    sscm_svec sv;
    if (sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 0) != SSCM_OK) {
        PyBuffer_Release(&bb);
        return sscm_raise_rc(SSCM_ECORRUPT, "Corrupt SSCMSV01 succinct scale vector");
    }
    const uint8_t *dict_bytes = sv.dict_bytes;
    if (o_dict != Py_None) {
        if (sscm_get_opt_ro_buf(o_dict, &bdv, &hdv, (size_t)sv.n_dict * 8u, "dict_vals") != 0) {
            PyBuffer_Release(&bb);
            return NULL;
        }
        dict_bytes = (const uint8_t *)bdv.buf;
        sv.dict_bytes = dict_bytes;
    }
    if (a_ll < 0 || b_ll < a_ll || (uint64_t)b_ll > sv.n_rows) {
        sscm_rel_buf(&bdv, hdv);
        PyBuffer_Release(&bb);
        PyErr_SetString(PyExc_IndexError, "svec slice out of bounds");
        return NULL;
    }
    int64_t a = (int64_t)a_ll, b = (int64_t)b_ll;
    int64_t m = b - a;
    if (m < 512) {
        size_t nb = (size_t)m * 8u;
        double *out = (double *)malloc(nb > 0u ? nb : 1u);
        if (!out) { sscm_rel_buf(&bdv, hdv); PyBuffer_Release(&bb); return PyErr_NoMemory(); }
        for (int64_t i = 0; i < m; i++) {
            out[i] = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, a + i));
        }
        sscm_rel_buf(&bdv, hdv);
        PyBuffer_Release(&bb);
        PyObject *sb = SscmBytes_Wrap((uint8_t *)out, nb, nb > 0u ? nb : 1u, 0);
        if (!sb) return NULL;
        return Py_BuildValue("(iN)", 0, sb);
    }

    uint16_t *codes = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)m);
    if (!codes) { sscm_rel_buf(&bdv, hdv); PyBuffer_Release(&bb); return PyErr_NoMemory(); }
    int is_svec = 0;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    int64_t pos = 0;
    int64_t cur = a;
    while (cur < b && (cur & 63) != 0) {
        codes[pos++] = (uint16_t)sscm_svec_get_raw(&sv, cur++);
    }
    while (b - cur >= 64) {
        sscm_svec_get_block64(&sv, cur, 64, codes + pos);
        cur += 64;
        pos += 64;
    }
    if (cur < b) {
        sscm_svec_get_block64(&sv, cur, (int)(b - cur), codes + pos);
    }
    rc = sscm_svec_reencode_or_f64_from_codes(
        dict_bytes, sv.n_dict, codes, m, &is_svec, &out_buf, &out_len
    );
    SSCM_END_NOGIL(ts);
    free(codes);
    sscm_rel_buf(&bdv, hdv);
    PyBuffer_Release(&bb);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    if (!sb) return NULL;
    return Py_BuildValue("(iN)", is_svec, sb);
}

static PyObject *py_svec_gather(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_idx = NULL, *o_dict = Py_None;
    if (!PyArg_ParseTuple(args, "OO|O", &o_blob, &o_idx, &o_dict)) return NULL;
    Py_buffer bb, bi, bdv;
    int hdv = 0;
    if (sscm_get_ro_buf(o_blob, &bb, 136u, "svec_blob") != 0) return NULL;
    if (sscm_get_ro_buf(o_idx, &bi, 0u, "row_idx") != 0) {
        PyBuffer_Release(&bb);
        return NULL;
    }
    if ((bi.len % 8) != 0) {
        PyBuffer_Release(&bi);
        PyBuffer_Release(&bb);
        PyErr_SetString(PyExc_ValueError, "row_idx must be int64");
        return NULL;
    }
    sscm_svec sv;
    if (sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 0) != SSCM_OK) {
        PyBuffer_Release(&bi);
        PyBuffer_Release(&bb);
        return sscm_raise_rc(SSCM_ECORRUPT, "Corrupt SSCMSV01 succinct scale vector");
    }
    const uint8_t *dict_bytes = sv.dict_bytes;
    if (o_dict != Py_None) {
        if (sscm_get_opt_ro_buf(o_dict, &bdv, &hdv, (size_t)sv.n_dict * 8u, "dict_vals") != 0) {
            PyBuffer_Release(&bi);
            PyBuffer_Release(&bb);
            return NULL;
        }
        dict_bytes = (const uint8_t *)bdv.buf;
        sv.dict_bytes = dict_bytes;
    }
    int64_t m = (int64_t)(bi.len / 8);
    const int64_t *idx = (const int64_t *)bi.buf;
    int64_t n_rows = (int64_t)sv.n_rows;

    if (m < 512) {
        size_t nb = (size_t)m * 8u;
        double *out = (double *)malloc(nb > 0u ? nb : 1u);
        if (!out) { sscm_rel_buf(&bdv, hdv); PyBuffer_Release(&bi); PyBuffer_Release(&bb); return PyErr_NoMemory(); }
        for (int64_t i = 0; i < m; i++) {
            int64_t r = idx[i];
            if (r < 0) r += n_rows;
            if (SSCM_UNLIKELY(r < 0 || r >= n_rows)) {
                free(out);
                sscm_rel_buf(&bdv, hdv);
                PyBuffer_Release(&bi);
                PyBuffer_Release(&bb);
                PyErr_SetString(PyExc_IndexError, "svec gather index out of bounds");
                return NULL;
            }
            out[i] = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, r));
        }
        sscm_rel_buf(&bdv, hdv);
        PyBuffer_Release(&bi);
        PyBuffer_Release(&bb);
        PyObject *sb = SscmBytes_Wrap((uint8_t *)out, nb, nb > 0u ? nb : 1u, 0);
        if (!sb) return NULL;
        return Py_BuildValue("(iN)", 0, sb);
    }

    uint16_t *codes = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)m);
    if (!codes) { sscm_rel_buf(&bdv, hdv); PyBuffer_Release(&bi); PyBuffer_Release(&bb); return PyErr_NoMemory(); }
    int oob = 0;
    int is_svec = 0;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    for (int64_t i = 0; i < m; i++) {
        int64_t r = idx[i];
        if (r < 0) r += n_rows;
        if (SSCM_UNLIKELY(r < 0 || r >= n_rows)) { oob = 1; break; }
        codes[i] = (uint16_t)sscm_svec_get_raw(&sv, r);
    }
    if (!oob) {
        rc = sscm_svec_reencode_or_f64_from_codes(
            dict_bytes, sv.n_dict, codes, m, &is_svec, &out_buf, &out_len
        );
    }
    SSCM_END_NOGIL(ts);
    free(codes);
    sscm_rel_buf(&bdv, hdv);
    PyBuffer_Release(&bi);
    PyBuffer_Release(&bb);
    if (oob) {
        PyErr_SetString(PyExc_IndexError, "svec gather index out of bounds");
        return NULL;
    }
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    if (!sb) return NULL;
    return Py_BuildValue("(iN)", is_svec, sb);
}

static PyObject *py_svec_wrap_codes(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_dict = NULL, *o_codes = NULL;
    unsigned int U = 0u;
    if (!PyArg_ParseTuple(args, "OIO", &o_dict, &U, &o_codes)) return NULL;
    if (U < 1u || U > 65536u) {
        PyErr_SetString(PyExc_ValueError, "Invalid dictionary size U");
        return NULL;
    }
    Py_buffer bd, bc;
    if (sscm_get_ro_buf(o_dict, &bd, (size_t)U * 8u, "dict_bytes") != 0) return NULL;
    if (sscm_get_ro_buf(o_codes, &bc, 0u, "codes_u16") != 0) {
        PyBuffer_Release(&bd);
        return NULL;
    }
    if ((bc.len % 2) != 0) {
        PyBuffer_Release(&bc);
        PyBuffer_Release(&bd);
        PyErr_SetString(PyExc_ValueError, "codes_u16 byte length must be even");
        return NULL;
    }
    int64_t m = (int64_t)(bc.len / 2);
    uint16_t *codes_copy = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(m > 0 ? m : 1));
    if (!codes_copy) {
        PyBuffer_Release(&bc);
        PyBuffer_Release(&bd);
        return PyErr_NoMemory();
    }
    if (m > 0) memcpy(codes_copy, bc.buf, (size_t)m * 2u);
    int is_svec = 0;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_reencode_or_f64_from_codes(
        (const uint8_t *)bd.buf, U, codes_copy, m, &is_svec, &out_buf, &out_len
    );
    SSCM_END_NOGIL(ts);
    free(codes_copy);
    PyBuffer_Release(&bc);
    PyBuffer_Release(&bd);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    if (!sb) return NULL;
    return Py_BuildValue("(iN)", is_svec, sb);
}

static PyObject *py_scan_csr_chunk(PyObject *Py_UNUSED(self), PyObject *args) {
    long long nrows_ll = 0;
    int G = 0, indptr_i64 = 0, indices_i64 = 0, data_kind = 0, nthreads = 1;
    PyObject *o_ip = NULL, *o_idx = NULL, *o_dat = NULL;
    PyObject *o_rnnz = NULL, *o_ctot = NULL, *o_gnnz = NULL, *o_gsum = NULL, *o_gsumsq = Py_None;

    if (!PyArg_ParseTuple(args, "LiOiOiOiiOOOO|O",
                          &nrows_ll, &G,
                          &o_ip, &indptr_i64, &o_idx, &indices_i64, &o_dat, &data_kind,
                          &nthreads, &o_rnnz, &o_ctot, &o_gnnz, &o_gsum, &o_gsumsq)) {
        return NULL;
    }
    if (nrows_ll < 0 || G < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid nrows or G");
        return NULL;
    }
    size_t ip_esz = indptr_i64 ? 8u : 4u;
    size_t idx_esz = indices_i64 ? 8u : 4u;
    size_t dat_esz = sscm_in_elem_size(data_kind);
    if (dat_esz == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid input data_kind");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat, b_rnnz, b_ctot, b_gnnz, b_gsum, b_gsumsq;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_rnnz = 0, h_ctot = 0, h_gnnz = 0, h_gsum = 0, h_gsumsq = 0;

    if (sscm_get_ro_buf(o_ip, &b_ip, ((size_t)nrows_ll + 1u) * ip_esz, "indptr") != 0) goto done;
    h_ip = 1;
    if (sscm_get_ro_buf(o_idx, &b_idx, 0u, "indices") != 0) goto done;
    h_idx = 1;
    if (((size_t)b_idx.len % idx_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indices buffer misaligned");
        goto done;
    }
    int64_t nnz_cap = (int64_t)((size_t)b_idx.len / idx_esz);
    if (sscm_get_ro_buf(o_dat, &b_dat, (size_t)nnz_cap * dat_esz, "data") != 0) goto done;
    h_dat = 1;

    if (sscm_get_opt_rw_buf(o_rnnz, &b_rnnz, &h_rnnz, (size_t)nrows_ll * 4u, "out_row_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_ctot, &b_ctot, &h_ctot, (size_t)nrows_ll * 8u, "out_cell_tot") != 0 ||
        sscm_get_opt_rw_buf(o_gnnz, &b_gnnz, &h_gnnz, (size_t)G * 8u, "accum_gene_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_gsum, &b_gsum, &h_gsum, (size_t)G * 8u, "accum_gene_sum") != 0 ||
        sscm_get_opt_rw_buf(o_gsumsq, &b_gsumsq, &h_gsumsq, (size_t)G * 8u, "accum_gene_sumsq") != 0) {
        goto done;
    }

    uint32_t max_val = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_csr_chunk((int64_t)nrows_ll, G, nnz_cap,
                             b_ip.buf, indptr_i64 ? 1 : 0,
                             b_idx.buf, indices_i64 ? 1 : 0,
                             b_dat.buf, data_kind, nthreads,
                             (uint32_t *)b_rnnz.buf, (uint64_t *)b_ctot.buf,
                             (uint64_t *)b_gnnz.buf, (uint64_t *)b_gsum.buf,
                             h_gsumsq ? (double *)b_gsumsq.buf : NULL,
                             &max_val);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_rnnz, h_rnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_gsum, h_gsum);
    sscm_rel_buf(&b_gsumsq, h_gsumsq);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromUnsignedLong((unsigned long)max_val);
}

static PyObject *py_encode_csr_payload(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *layout_obj = NULL, *o_src = NULL, *o_st = NULL;
    long long nrows_ll = 0;
    PyObject *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_srows = Py_None;
    int indptr_i64 = 0, indices_i64 = 0, data_kind = 0, nthreads = 1, want_stats = 0;
    PyObject *o_rlen = NULL, *o_cnnz = NULL, *o_ctot = NULL;

    if (!PyArg_ParseTuple(args, "OOOLOiOiOiOiOOO|p",
                          &layout_obj, &o_src, &o_st, &nrows_ll,
                          &o_ip, &indptr_i64, &o_idx, &indices_i64, &o_dat, &data_kind,
                          &o_srows, &nthreads, &o_rlen, &o_cnnz, &o_ctot, &want_stats)) {
        return NULL;
    }
    if (nrows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "nrows must be >= 0");
        return NULL;
    }

    sscm_layout L;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &L, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;

    size_t ip_esz = indptr_i64 ? 8u : 4u;
    size_t idx_esz = indices_i64 ? 8u : 4u;
    size_t dat_esz = sscm_in_elem_size(data_kind);
    if (dat_esz == 0u) {
        sscm_rel_buf(&b_src, h_src); sscm_rel_buf(&b_st, h_st);
        PyErr_SetString(PyExc_ValueError, "Invalid input data_kind");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat, b_srows, b_rlen, b_cnnz, b_ctot;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_srows = 0, h_rlen = 0, h_cnnz = 0, h_ctot = 0;
    uint8_t *out_payload = NULL;
    size_t out_len = 0u;
    sscm_enc_stats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = SSCM_OK;

    if (sscm_get_ro_buf(o_ip, &b_ip, ip_esz, "indptr") != 0) goto done;
    h_ip = 1;
    if (((size_t)b_ip.len % ip_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indptr misaligned");
        goto done;
    }
    int64_t n_csr_rows = (int64_t)((size_t)b_ip.len / ip_esz) - 1;

    if (sscm_get_opt_ro_buf(o_srows, &b_srows, &h_srows, (size_t)nrows_ll * 8u, "src_rows") != 0) goto done;
    if (h_srows) {
        const int64_t *sr = (const int64_t *)b_srows.buf;
        for (int64_t i = 0; i < (int64_t)nrows_ll; i++) {
            if (sr[i] < 0 || sr[i] >= n_csr_rows) {
                PyErr_SetString(PyExc_IndexError, "src_rows index out of bounds for indptr");
                goto done;
            }
        }
    } else if (n_csr_rows < (int64_t)nrows_ll) {
        PyErr_SetString(PyExc_ValueError, "indptr shorter than nrows + 1");
        goto done;
    }

    if (sscm_get_ro_buf(o_idx, &b_idx, 0u, "indices") != 0) goto done;
    h_idx = 1;
    if (((size_t)b_idx.len % idx_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indices misaligned");
        goto done;
    }
    int64_t nnz_cap = (int64_t)((size_t)b_idx.len / idx_esz);
    if (sscm_get_ro_buf(o_dat, &b_dat, (size_t)nnz_cap * dat_esz, "data") != 0) goto done;
    h_dat = 1;

    size_t n_meta = (size_t)sscm_calc_n_tile_rows((int64_t)nrows_ll, L.tile_row_shift);
    if (sscm_get_opt_rw_buf(o_rlen, &b_rlen, &h_rlen, n_meta * 4u, "out_row_len") != 0 ||
        sscm_get_opt_rw_buf(o_cnnz, &b_cnnz, &h_cnnz, n_meta * 4u, "out_cell_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_ctot, &b_ctot, &h_ctot, n_meta * 8u, "out_cell_tot") != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_encode_csr_payload(&L, (int64_t)nrows_ll, nnz_cap,
                                 b_ip.buf, indptr_i64 ? 1 : 0,
                                 b_idx.buf, indices_i64 ? 1 : 0,
                                 b_dat.buf, data_kind,
                                 h_srows ? (const int64_t *)b_srows.buf : NULL,
                                 nthreads,
                                 &out_payload, &out_len,
                                 (uint32_t *)b_rlen.buf, (uint32_t *)b_cnnz.buf, (uint64_t *)b_ctot.buf,
                                 want_stats ? &stats : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_srows, h_srows);
    sscm_rel_buf(&b_rlen, h_rlen);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    if (PyErr_Occurred()) {
        free(out_payload);
        return NULL;
    }
    if (rc != SSCM_OK) {
        free(out_payload);
        return sscm_raise_rc(rc, NULL);
    }
    PyObject *cb = SscmBytes_Wrap(out_payload, out_len, out_len, 0);
    if (!cb || !want_stats) return cb;
    PyObject *sd = sscm_enc_stats_to_dict(&stats, L.n_tile_cols);
    if (!sd) { Py_DECREF(cb); return NULL; }
    PyObject *ret = PyTuple_New(2);
    if (!ret) { Py_DECREF(cb); Py_DECREF(sd); return NULL; }
    PyTuple_SetItem(ret, 0, cb);
    PyTuple_SetItem(ret, 1, sd);
    return ret;
}

static PyObject *py_frame_data_chunks(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *layout_obj = NULL, *o_src = NULL, *o_st = NULL, *chunks_seq = NULL;
    unsigned long long n_rows_ull = 0ULL, total_nnz_ull = 0ULL;
    if (!PyArg_ParseTuple(args, "OOOKKO", &layout_obj, &o_src, &o_st, &n_rows_ull, &total_nnz_ull, &chunks_seq)) {
        return NULL;
    }

    sscm_layout L;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &L, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;

    PyObject *tup = PySequence_Tuple(chunks_seq);
    if (!tup) {
        sscm_rel_buf(&b_src, h_src); sscm_rel_buf(&b_st, h_st);
        return NULL;
    }
    size_t n_chunks = (size_t)PyTuple_Size(tup);
    Py_buffer *views = (Py_buffer *)calloc(n_chunks > 0u ? n_chunks : 1u, sizeof(Py_buffer));
    const uint8_t **ptrs = (const uint8_t **)calloc(n_chunks > 0u ? n_chunks : 1u, sizeof(const uint8_t *));
    size_t *lens = (size_t *)calloc(n_chunks > 0u ? n_chunks : 1u, sizeof(size_t));
    size_t opened = 0u;
    if (!views || !ptrs || !lens) {
        free(views); free(ptrs); free(lens);
        Py_DECREF(tup);
        sscm_rel_buf(&b_src, h_src); sscm_rel_buf(&b_st, h_st);
        return PyErr_NoMemory();
    }

    for (size_t i = 0; i < n_chunks; i++) {
        if (sscm_get_ro_buf(PyTuple_GetItem(tup, (Py_ssize_t)i), &views[i], 0u, "chunk") != 0) {
            for (size_t k = 0; k < opened; k++) PyBuffer_Release(&views[k]);
            free(views); free(ptrs); free(lens);
            Py_DECREF(tup);
            sscm_rel_buf(&b_src, h_src); sscm_rel_buf(&b_st, h_st);
            return NULL;
        }
        opened++;
        ptrs[i] = (const uint8_t *)views[i].buf;
        lens[i] = (size_t)views[i].len;
    }

    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_frame_data_chunks(&L, (uint64_t)n_rows_ull, (uint64_t)total_nnz_ull,
                                ptrs, lens, n_chunks, &out_buf, &out_len);
    SSCM_END_NOGIL(ts);

    for (size_t k = 0; k < opened; k++) PyBuffer_Release(&views[k]);
    free(views); free(ptrs); free(lens);
    Py_DECREF(tup);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);

    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return SscmBytes_Wrap(out_buf, out_len, out_len + SSCM_PAD, 1);
}

/* ---------------------------------------------------------------- Incremental `FrameBuilder` (`1x` RAM & Disk Header Streamer) */

typedef struct {
    PyObject_HEAD
    uint8_t *buf;
    size_t payload_len;
    size_t alloc_cap;
    sscm_xxh64_state xxh;
    int hash_only;
    int finished;
} FrameBuilderObject;

static void FrameBuilder_dealloc(PyObject *self) {
    FrameBuilderObject *fb = (FrameBuilderObject *)self;
    free(fb->buf);
    fb->buf = NULL;
    PyTypeObject *tp = Py_TYPE(self);
    freefunc tp_free = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    tp_free(self);
    Py_DECREF(tp);
}

static PyObject *FrameBuilder_new(PyTypeObject *subtype, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"reserve_bytes", "hash_only", NULL};
    unsigned long long reserve_ull = 0ULL;
    int hash_only = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|Kp", kwlist, &reserve_ull, &hash_only)) {
        return NULL;
    }
    allocfunc tp_alloc = (allocfunc)PyType_GetSlot(subtype, Py_tp_alloc);
    FrameBuilderObject *fb = (FrameBuilderObject *)tp_alloc(subtype, 0);
    if (!fb) return NULL;
    fb->buf = NULL;
    fb->payload_len = 0u;
    fb->alloc_cap = 0u;
    fb->hash_only = hash_only ? 1 : 0;
    fb->finished = 0;
    sscm_xxh64_init(&fb->xxh, 0ULL);
    if (!fb->hash_only && reserve_ull > 0ULL) {
        if (reserve_ull > (unsigned long long)((~(size_t)0) - SSCM_HEADER_BYTES - SSCM_PAD)) {
            Py_DECREF(fb);
            return PyErr_NoMemory();
        }
        size_t need = SSCM_HEADER_BYTES + (size_t)reserve_ull + SSCM_PAD;
        fb->buf = (uint8_t *)malloc(need);
        if (!fb->buf) {
            Py_DECREF(fb);
            return PyErr_NoMemory();
        }
        fb->alloc_cap = need;
    }
    return (PyObject *)fb;
}

static Py_ssize_t FrameBuilder_len(PyObject *self) {
    return (Py_ssize_t)((FrameBuilderObject *)self)->payload_len;
}

static PyObject *FrameBuilder_reserve(PyObject *self, PyObject *args) {
    FrameBuilderObject *fb = (FrameBuilderObject *)self;
    unsigned long long reserve_ull = 0ULL;
    if (!PyArg_ParseTuple(args, "K", &reserve_ull)) return NULL;
    if (fb->finished) {
        PyErr_SetString(PyExc_RuntimeError, "FrameBuilder is already finished");
        return NULL;
    }
    if (fb->hash_only || reserve_ull == 0ULL) Py_RETURN_NONE;
    if (reserve_ull > (unsigned long long)((~(size_t)0) - SSCM_HEADER_BYTES - SSCM_PAD)) {
        return PyErr_NoMemory();
    }
    size_t need = SSCM_HEADER_BYTES + (size_t)reserve_ull + SSCM_PAD;
    if (need > fb->alloc_cap) {
        uint8_t *nb = (uint8_t *)realloc(fb->buf, need);
        if (!nb) return PyErr_NoMemory();
        fb->buf = nb;
        fb->alloc_cap = need;
    }
    Py_RETURN_NONE;
}

static PyObject *FrameBuilder_append(PyObject *self, PyObject *args) {
    FrameBuilderObject *fb = (FrameBuilderObject *)self;
    PyObject *chunk_obj = NULL;
    if (!PyArg_ParseTuple(args, "O", &chunk_obj)) return NULL;
    if (fb->finished) {
        PyErr_SetString(PyExc_RuntimeError, "FrameBuilder is already finished");
        return NULL;
    }
    Py_buffer view;
    if (sscm_get_ro_buf(chunk_obj, &view, 0u, "chunk") != 0) return NULL;
    size_t clen = (size_t)view.len;
    if (clen == 0u) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    if (clen > (~(size_t)0) - fb->payload_len - SSCM_HEADER_BYTES - SSCM_PAD) {
        PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    if (!fb->hash_only) {
        size_t need = SSCM_HEADER_BYTES + fb->payload_len + clen + SSCM_PAD;
        if (need > fb->alloc_cap) {
            size_t grow = fb->alloc_cap + (fb->alloc_cap >> 2) + 65536u;
            if (grow < need) grow = need;
            uint8_t *nb = (uint8_t *)realloc(fb->buf, grow);
            if (!nb) {
                PyBuffer_Release(&view);
                return PyErr_NoMemory();
            }
            fb->buf = nb;
            fb->alloc_cap = grow;
        }
    }
    const uint8_t *src_p = (const uint8_t *)view.buf;
    if (clen >= 65536u) {
        SSCM_BEGIN_NOGIL(ts);
        if (!fb->hash_only) {
            memcpy(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, src_p, clen);
        }
        sscm_xxh64_update(&fb->xxh, src_p, clen);
        SSCM_END_NOGIL(ts);
    } else {
        if (!fb->hash_only) {
            memcpy(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, src_p, clen);
        }
        sscm_xxh64_update(&fb->xxh, src_p, clen);
    }
    fb->payload_len += clen;
    PyBuffer_Release(&view);
    Py_RETURN_NONE;
}

static PyObject *FrameBuilder_finish(PyObject *self, PyObject *args) {
    FrameBuilderObject *fb = (FrameBuilderObject *)self;
    PyObject *layout_obj = NULL, *o_src = NULL, *o_st = NULL;
    unsigned long long n_rows_ull = 0ULL, total_nnz_ull = 0ULL;
    if (!PyArg_ParseTuple(args, "OOOKK", &layout_obj, &o_src, &o_st, &n_rows_ull, &total_nnz_ull)) {
        return NULL;
    }
    if (fb->finished) {
        PyErr_SetString(PyExc_RuntimeError, "FrameBuilder is already finished");
        return NULL;
    }
    sscm_layout L;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &L, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);

    uint8_t flags = L.pos_mode ? SSCM_FLAG_POS_MODE : 0u;
    if (L.tile_row_shift > 0u && n_rows_ull > 0ULL && total_nnz_ull > 0ULL) flags |= SSCM_FLAG_ROW_TILES;
    uint64_t p_xxh = sscm_xxh64_digest(&fb->xxh);

    if (fb->hash_only) {
        uint8_t *hdr = (uint8_t *)malloc(SSCM_HEADER_BYTES);
        if (!hdr) return PyErr_NoMemory();
        sscm_write_stream_header_prehashed(
            hdr, SSCM_MAGIC_DATA, (uint8_t)L.n_tile_cols, (uint8_t)L.ndense, flags,
            (uint64_t)n_rows_ull, (uint64_t)L.G, (uint64_t)total_nnz_ull,
            (uint64_t)fb->payload_len, p_xxh
        );
        fb->finished = 1;
        return SscmBytes_Wrap(hdr, SSCM_HEADER_BYTES, SSCM_HEADER_BYTES, 0);
    }

    size_t exact_alloc = SSCM_HEADER_BYTES + fb->payload_len + SSCM_PAD;
    if (!fb->buf) {
        fb->buf = (uint8_t *)malloc(exact_alloc);
        if (!fb->buf) return PyErr_NoMemory();
        fb->alloc_cap = exact_alloc;
    } else if (fb->alloc_cap > exact_alloc + (1u << 20) || fb->alloc_cap > exact_alloc + (exact_alloc >> 3)) {
        uint8_t *shrunk = (uint8_t *)realloc(fb->buf, exact_alloc);
        if (shrunk) {
            fb->buf = shrunk;
            fb->alloc_cap = exact_alloc;
        }
    }
    memset(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, 0, SSCM_PAD);
    sscm_write_stream_header_prehashed(
        fb->buf, SSCM_MAGIC_DATA, (uint8_t)L.n_tile_cols, (uint8_t)L.ndense, flags,
        (uint64_t)n_rows_ull, (uint64_t)L.G, (uint64_t)total_nnz_ull,
        (uint64_t)fb->payload_len, p_xxh
    );
    uint8_t *out_ptr = fb->buf;
    size_t out_cap = fb->alloc_cap;
    size_t out_len = SSCM_HEADER_BYTES + fb->payload_len;
    fb->buf = NULL;
    fb->alloc_cap = 0u;
    fb->finished = 1;
    return SscmBytes_Wrap(out_ptr, out_len, out_cap, 1);
}

static PyMethodDef FrameBuilder_methods[] = {
    {"reserve", FrameBuilder_reserve, METH_VARARGS, "Pre-reserve payload capacity in bytes."},
    {"append", FrameBuilder_append, METH_VARARGS, "Append a payload chunk and update streaming xxHash64."},
    {"finish", FrameBuilder_finish, METH_VARARGS, "Finalize SSCMDAT\\x01 header (and return padded stream or 64B header)."},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot FrameBuilder_slots[] = {
    {Py_tp_new, (void *)FrameBuilder_new},
    {Py_tp_dealloc, (void *)FrameBuilder_dealloc},
    {Py_sq_length, (void *)FrameBuilder_len},
    {Py_tp_methods, (void *)FrameBuilder_methods},
    {0, NULL}
};

static PyType_Spec FrameBuilder_spec = {
    .name = "sscm." SSCM_MOD_NAME ".FrameBuilder",
    .basicsize = sizeof(FrameBuilderObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = FrameBuilder_slots,
};

static PyObject *py_build_aux(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *layout_obj = NULL, *o_src = NULL, *o_st = NULL;
    long long n_rows_ll = 0;
    unsigned long long total_nnz_ull = 0ULL;
    PyObject *o_rlen = NULL, *o_cnnz = NULL, *o_ctot = NULL, *o_gnnz = NULL, *o_rord = Py_None;

    if (!PyArg_ParseTuple(args, "OOOLKOOOOO",
                          &layout_obj, &o_src, &o_st, &n_rows_ll, &total_nnz_ull,
                          &o_rlen, &o_cnnz, &o_ctot, &o_gnnz, &o_rord)) {
        return NULL;
    }
    if (n_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows must be >= 0");
        return NULL;
    }

    sscm_layout L;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &L, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;

    Py_buffer b_rlen, b_cnnz, b_ctot, b_gnnz, b_rord;
    int h_rlen = 0, h_cnnz = 0, h_ctot = 0, h_gnnz = 0, h_rord = 0;
    size_t N = (size_t)n_rows_ll, Np = (size_t)sscm_calc_n_tile_rows((int64_t)n_rows_ll, L.tile_row_shift), G = (size_t)L.G;

    if (sscm_get_opt_ro_buf(o_rlen, &b_rlen, &h_rlen, Np * 4u, "row_byte_len") != 0 ||
        sscm_get_opt_ro_buf(o_cnnz, &b_cnnz, &h_cnnz, Np * 4u, "cell_nnz") != 0 ||
        sscm_get_opt_ro_buf(o_ctot, &b_ctot, &h_ctot, Np * 8u, "cell_total") != 0 ||
        sscm_get_opt_ro_buf(o_gnnz, &b_gnnz, &h_gnnz, G * 8u, "gene_nnz_st") != 0 ||
        sscm_get_opt_ro_buf(o_rord, &b_rord, &h_rord, N * 8u, "row_order") != 0) {
        goto done;
    }
    if ((Np > 0u && (!h_rlen || !h_cnnz || !h_ctot)) || (G > 0u && !h_gnnz)) {
        PyErr_SetString(PyExc_ValueError, "build_aux metadata buffers cannot be None when N > 0 or G > 0");
        goto done;
    }

    uint8_t *out_aux = NULL;
    size_t out_aux_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_build_aux(&L, (int64_t)n_rows_ll, (uint64_t)total_nnz_ull,
                        h_rlen ? (const uint32_t *)b_rlen.buf : NULL,
                        h_cnnz ? (const uint32_t *)b_cnnz.buf : NULL,
                        h_ctot ? (const uint64_t *)b_ctot.buf : NULL,
                        h_gnnz ? (const uint64_t *)b_gnnz.buf : NULL,
                        h_rord ? (const int64_t *)b_rord.buf : NULL,
                        &out_aux, &out_aux_len);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_rlen, h_rlen);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_rord, h_rord);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return SscmBytes_Wrap(out_aux, out_aux_len, out_aux_len + SSCM_PAD, 1);
}

static PyObject *py_unpack_aux_sections(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *aux_obj = NULL;
    PyObject *o_rbo = NULL, *o_cnnz = NULL, *o_ctot = NULL, *o_gnnz = NULL;
    PyObject *o_src = NULL, *o_st = NULL, *o_sor = Py_None;
    if (!PyArg_ParseTuple(args, "OOOOOOOO",
                          &aux_obj, &o_rbo, &o_cnnz, &o_ctot, &o_gnnz, &o_src, &o_st, &o_sor)) {
        return NULL;
    }

    Py_buffer av;
    if (sscm_get_ro_buf(aux_obj, &av, 0u, "aux_buf") != 0) return NULL;
    sscm_parsed_hdr ah;
    int rc = sscm_parse_header((const uint8_t *)av.buf, (size_t)av.len, SSCM_MAGIC_AUX, SSCM_AUX_FLAG_MASK, 1, &ah);
    if (rc != SSCM_OK || ah.payload_bytes < SSCM_AUX_TABLE_BYTES || (ah.payload_bytes & 7ULL) != 0ULL) {
        PyBuffer_Release(&av);
        return sscm_raise_rc(SSCM_ECORRUPT, "Invalid SSCMAUX\\x01 stream in read_rows");
    }

    size_t aux_logical = SSCM_HEADER_BYTES + (size_t)ah.payload_bytes;
    uint8_t *owned_pad = (uint8_t *)calloc(aux_logical + SSCM_PAD, 1u);
    if (!owned_pad) {
        PyBuffer_Release(&av);
        return PyErr_NoMemory();
    }
    memcpy(owned_pad, av.buf, aux_logical);
    PyBuffer_Release(&av);

    const uint8_t *atab = owned_pad + SSCM_HEADER_BYTES;
    uint32_t RG = load_u32_le(atab + 0u);
    uint32_t band = load_u32_le(atab + 4u);
    uint32_t max_value = load_u32_le(atab + 8u);
    uint32_t rsv0 = load_u32_le(atab + 12u);
    int has_row_tiles = (ah.flags & SSCM_FLAG_ROW_TILES) != 0u;
    int has_row_order = (ah.flags & SSCM_FLAG_HAS_ROW_ORDER) != 0u;
    if (RG < 1u || band < 1u) {
        free(owned_pad);
        return sscm_raise_rc(SSCM_ECORRUPT, NULL);
    }
    uint8_t tr_shift = 0u;
    if (has_row_tiles) {
        if (rsv0 < 1u || rsv0 > SSCM_MAX_TILE_ROW_SHIFT || ah.n_rows == 0ULL || ah.total_nnz == 0ULL) {
            free(owned_pad);
            return sscm_raise_rc(SSCM_ECORRUPT, NULL);
        }
        tr_shift = (uint8_t)rsv0;
    } else if (rsv0 != 0u) {
        free(owned_pad);
        return sscm_raise_rc(SSCM_ECORRUPT, NULL);
    }

    int64_t N = (int64_t)ah.n_rows;
    int32_t G = (int32_t)ah.n_cols;
    int S = (int)ah.n_tile_cols;
    int64_t Np = sscm_calc_n_tile_rows(N, tr_shift);

    int32_t cuts_all[65];
    for (int i = 0; i < 65; i++) cuts_all[i] = (int32_t)load_u32_le(atab + 16u + 4u * (size_t)i);
    if (cuts_all[0] != 0 || cuts_all[S] > G) {
        free(owned_pad);
        return sscm_raise_rc(SSCM_ECORRUPT, NULL);
    }
    for (int s = 0; s < S; s++) {
        if (cuts_all[s + 1] <= cuts_all[s]) { free(owned_pad); return sscm_raise_rc(SSCM_ECORRUPT, NULL); }
    }

    uint64_t sec_len[6];
    uint64_t sec_sum = SSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 6; i++) {
        sec_len[i] = load_u64_le(atab + 408u + 8u * (size_t)i);
        if ((sec_len[i] & 7ULL) != 0ULL || sec_len[i] > ah.payload_bytes - sec_sum) {
            free(owned_pad);
            return sscm_raise_rc(SSCM_ECORRUPT, NULL);
        }
        sec_sum += sec_len[i];
    }
    if (sec_sum != ah.payload_bytes) {
        free(owned_pad);
        return sscm_raise_rc(SSCM_ECORRUPT, NULL);
    }

    const uint8_t *sec_ptr[6];
    size_t off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        sec_ptr[i] = owned_pad + off;
        off += (size_t)sec_len[i];
    }

    sscm_store St;
    memset(&St, 0, sizeof(St));
    St.L.G = G;
    St.L.n_tile_cols = S;
    St.L.ndense = (int)ah.ndense;
    St.L.RG = (int32_t)RG;
    St.L.band = (int32_t)band;
    St.L.max_value = max_value;
    St.L.has_row_order = (uint8_t)has_row_order;
    St.L.tile_row_shift = tr_shift;
    memcpy(St.L.tile_col_cuts, cuts_all, sizeof(cuts_all));
    St.n_rows = N;
    St.n_tile_rows = Np;
    St.n_cols = G;
    St.total_nnz = ah.total_nnz;

    uint64_t exp_pay = (Np > 0 && sec_len[0] >= 16u) ? load_u64_le(sec_ptr[0] + 8u) : 0ULL;
    St.payload_bytes = exp_pay;
    uint64_t max_possible_tr_nnz = ((uint64_t)(uint32_t)cuts_all[S]) << tr_shift;

    if (sscm_lfor64_init(&St.rbo, sec_ptr[0], (size_t)sec_len[0], Np, exp_pay, 1) != SSCM_OK ||
        sscm_pfor64_init(&St.cnnz_pfor, sec_ptr[1], (size_t)sec_len[1], Np,
                         max_possible_tr_nnz > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : max_possible_tr_nnz, 1) != SSCM_OK ||
        sscm_pfor64_init(&St.cexc_pfor, sec_ptr[2], (size_t)sec_len[2], Np, ~0ULL, 1) != SSCM_OK ||
        sscm_pfor64_init(&St.gnnz_pfor, sec_ptr[3], (size_t)sec_len[3], G,
                         ((ah.flags & SSCM_FLAG_GENE_NNZ_EXACT) != 0u) ? (uint64_t)N : ~0ULL, 1) != SSCM_OK ||
        sscm_sos_init(&St.sos_sec, sec_ptr[4], (size_t)sec_len[4], G, S, cuts_all, 1) != SSCM_OK ||
        (has_row_order
             ? (sscm_pfor64_init(&St.rord_pfor, sec_ptr[5], (size_t)sec_len[5], N, N > 0 ? (uint64_t)(N - 1) : 0ULL, 1) != SSCM_OK)
             : (sec_len[5] != 0ULL))) {
        free(owned_pad);
        return sscm_raise_rc(SSCM_ECORRUPT, NULL);
    }

    Py_buffer b_rbo, b_cnnz, b_ctot, b_gnnz, b_src, b_st, b_sor;
    int h_rbo = 0, h_cnnz = 0, h_ctot = 0, h_gnnz = 0, h_src = 0, h_st = 0, h_sor = 0;
    if (sscm_get_opt_rw_buf(o_rbo, &b_rbo, &h_rbo, ((size_t)Np + 1u) * 8u, "rbo") != 0 ||
        sscm_get_opt_rw_buf(o_cnnz, &b_cnnz, &h_cnnz, (size_t)Np * 4u, "cnnz") != 0 ||
        sscm_get_opt_rw_buf(o_ctot, &b_ctot, &h_ctot, (size_t)Np * 8u, "ctot") != 0 ||
        sscm_get_opt_rw_buf(o_gnnz, &b_gnnz, &h_gnnz, (size_t)G * 8u, "gnnz") != 0 ||
        sscm_get_opt_rw_buf(o_src, &b_src, &h_src, (size_t)G * 4u, "src_of_stored") != 0 ||
        sscm_get_opt_rw_buf(o_st, &b_st, &h_st, (size_t)G * 4u, "stored_of_src") != 0 ||
        sscm_get_opt_rw_buf(o_sor, &b_sor, &h_sor, (size_t)N * 8u, "stored_of_row") != 0) {
        goto unpack_done;
    }

    if (h_rbo) sscm_rbo_unpack_all(&St, (uint64_t *)b_rbo.buf);
    if (h_cnnz && Np > 0) sscm_pfor64_unpack_u32(&St.cnnz_pfor, (uint32_t *)b_cnnz.buf);
    if (h_ctot && Np > 0) {
        uint64_t *ct = (uint64_t *)b_ctot.buf;
        sscm_pfor64_unpack_u64(&St.cexc_pfor, ct);
        for (int64_t r = 0; r < Np; r++) {
            uint32_t cn = h_cnnz ? ((const uint32_t *)b_cnnz.buf)[r] : sscm_cell_nnz_at(&St, r);
            ct[r] += (uint64_t)cn;
        }
    }
    if (h_gnnz && G > 0) sscm_pfor64_unpack_u64(&St.gnnz_pfor, (uint64_t *)b_gnnz.buf);
    if (h_src && G > 0) {
        int32_t *src_out = (int32_t *)b_src.buf;
        sscm_sos_decode_range(&St, G, 1, src_out);
        if (h_st) {
            int32_t *st_out = (int32_t *)b_st.buf;
            for (int32_t sid = 0; sid < G; sid++) st_out[src_out[sid]] = sid;
        }
    }
    if (h_sor && has_row_order && N > 0) {
        int64_t *sor = (int64_t *)b_sor.buf;
        for (int64_t r = 0; r < N; r++) sor[r] = -1;
        for (int64_t r = 0; r < N; r++) {
            uint64_t lr = sscm_pfor64_get(&St.rord_pfor, r);
            if (lr >= (uint64_t)N || sor[lr] != -1) {
                rc = SSCM_ECORRUPT;
                goto unpack_done;
            }
            sor[lr] = r;
        }
    }

unpack_done:
    sscm_rel_buf(&b_rbo, h_rbo);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    sscm_rel_buf(&b_sor, h_sor);
    free(owned_pad);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_shuffle_frame_rows(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *layout_obj = NULL, *o_src = NULL, *o_st = NULL;
    unsigned long long total_nnz_ull = 0ULL;
    PyObject *src_obj = NULL, *src_off_obj = Py_None, *src_rows_obj = NULL, *dst_off_obj = NULL;
    int nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOOKOOOOi",
                          &layout_obj, &o_src, &o_st, &total_nnz_ull,
                          &src_obj, &src_off_obj, &src_rows_obj, &dst_off_obj, &nthreads)) {
        return NULL;
    }

    sscm_layout L;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &L, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;
    if (L.tile_row_shift > 0u) {
        sscm_rel_buf(&b_src, h_src);
        sscm_rel_buf(&b_st, h_st);
        PyErr_SetString(PyExc_ValueError, "shuffle_frame_rows requires tr_shift == 0");
        return NULL;
    }

    Py_buffer b_spay, b_soff, b_srows, b_doff;
    int h_spay = 0, h_soff = 0, h_srows = 0, h_doff = 0;
    const sscm_store *src_St = NULL;
    const uint8_t *src_data = NULL;
    const uint64_t *src_off = NULL;
    uint64_t src_pay_len = 0ULL;
    int64_t n_src_rows = 0;

    if (Py_TYPE(src_obj) == (PyTypeObject *)CoreStoreType) {
        CoreStoreObject *so = (CoreStoreObject *)src_obj;
        if (so->St.L.tile_row_shift > 0u) {
            PyErr_SetString(PyExc_ValueError, "shuffle_frame_rows requires a tr_shift == 0 source store");
            goto done;
        }
        src_St = &so->St;
        src_data = so->St.data;
        src_pay_len = so->St.payload_bytes;
        n_src_rows = so->St.n_rows;
    } else {
        if (sscm_get_ro_buf(src_obj, &b_spay, 0u, "src_payload") != 0) goto done;
        h_spay = 1;
        if (sscm_get_ro_buf(src_off_obj, &b_soff, 8u, "src_off") != 0) goto done;
        h_soff = 1;
        if ((b_soff.len % 8) != 0) {
            PyErr_SetString(PyExc_ValueError, "src_off must be uint64");
            goto done;
        }
        src_data = (const uint8_t *)b_spay.buf;
        src_off = (const uint64_t *)b_soff.buf;
        src_pay_len = (uint64_t)b_spay.len;
        n_src_rows = (int64_t)(b_soff.len / 8) - 1;
    }

    if (sscm_get_ro_buf(src_rows_obj, &b_srows, 0u, "src_rows") != 0) goto done;
    h_srows = 1;
    if ((b_srows.len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "src_rows must be int64");
        goto done;
    }
    int64_t n_out = (int64_t)(b_srows.len / 8);
    if (sscm_get_opt_ro_buf(dst_off_obj, &b_doff, &h_doff, ((size_t)n_out + 1u) * 8u, "dst_off") != 0) goto done;

    const int64_t *srows = (const int64_t *)b_srows.buf;
    const uint64_t *doff = (const uint64_t *)b_doff.buf;
    if (doff[0] != 0ULL) {
        PyErr_SetString(PyExc_ValueError, "dst_off[0] must be 0");
        goto done;
    }
    for (int64_t ro = 0; ro < n_out; ro++) {
        int64_t sr = srows[ro];
        if (sr < 0 || sr >= n_src_rows) {
            PyErr_SetString(PyExc_IndexError, "src_rows out of bounds");
            goto done;
        }
        uint64_t sb0, sb1;
        if (src_St) {
            sscm_rbo_pair(src_St, sr, &sb0, &sb1);
        } else {
            sb0 = src_off[sr];
            sb1 = src_off[sr + 1];
        }
        uint64_t db0 = doff[ro], db1 = doff[ro + 1];
        if (sb1 < sb0 || sb1 > src_pay_len || db1 < db0 || (db1 - db0) != (sb1 - sb0)) {
            PyErr_SetString(PyExc_ValueError, "Inconsistent src_off / dst_off in shuffle_frame_rows");
            goto done;
        }
    }

    size_t payload_bytes = (size_t)doff[n_out];
    if (payload_bytes > (~(size_t)0) - SSCM_HEADER_BYTES - SSCM_PAD) {
        PyErr_NoMemory();
        goto done;
    }
    size_t alloc_bytes = SSCM_HEADER_BYTES + payload_bytes + SSCM_PAD;
    uint8_t *buf = (uint8_t *)malloc(alloc_bytes);
    if (!buf) {
        PyErr_NoMemory();
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_shuffle_copy(src_St, src_data, src_off, srows, n_out, buf + SSCM_HEADER_BYTES, doff, nthreads);
    if (rc == SSCM_OK) {
        memset(buf + SSCM_HEADER_BYTES + payload_bytes, 0, SSCM_PAD);
        uint8_t flags = L.pos_mode ? SSCM_FLAG_POS_MODE : 0u;
        sscm_write_stream_header(buf, SSCM_MAGIC_DATA, (uint8_t)L.n_tile_cols, (uint8_t)L.ndense, flags,
                                 (uint64_t)n_out, (uint64_t)L.G, (uint64_t)total_nnz_ull,
                                 buf + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);
    }
    SSCM_END_NOGIL(ts);

    sscm_rel_buf(&b_spay, h_spay);
    sscm_rel_buf(&b_soff, h_soff);
    sscm_rel_buf(&b_srows, h_srows);
    sscm_rel_buf(&b_doff, h_doff);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    if (rc != SSCM_OK) {
        free(buf);
        return sscm_raise_rc(rc, NULL);
    }
    return SscmBytes_Wrap(buf, SSCM_HEADER_BYTES + payload_bytes, alloc_bytes, 1);

done:
    sscm_rel_buf(&b_spay, h_spay);
    sscm_rel_buf(&b_soff, h_soff);
    sscm_rel_buf(&b_srows, h_srows);
    sscm_rel_buf(&b_doff, h_doff);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    return NULL;
}

static PyObject *py_scan_store_subset(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *store_obj = NULL, *o_srows = Py_None, *o_keep = Py_None;
    long long n_out_rows_ll = 0;
    unsigned long long want_mask_ull = 0ULL;
    int nthreads = 1;
    PyObject *o_gnnz = NULL, *o_gsum = NULL, *o_gssq = Py_None;

    if (!PyArg_ParseTuple(args, "OOLOKiOO|O",
                          &store_obj, &o_srows, &n_out_rows_ll, &o_keep, &want_mask_ull,
                          &nthreads, &o_gnnz, &o_gsum, &o_gssq)) {
        return NULL;
    }
    CoreStoreObject *so = NULL;
    if (sscm_check_store(store_obj, &so) != 0) return NULL;
    const sscm_store *St = &so->St;
    int64_t N = St->n_rows;
    int32_t OldG = St->L.G;
    if (n_out_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows must be >= 0");
        return NULL;
    }

    Py_buffer b_srows, b_keep, b_gnnz, b_gsum, b_gssq;
    int h_srows = 0, h_keep = 0, h_gnnz = 0, h_gsum = 0, h_gssq = 0;

    if (sscm_get_opt_ro_buf(o_srows, &b_srows, &h_srows, (size_t)n_out_rows_ll * 8u, "st_rows") != 0 ||
        sscm_get_opt_ro_buf(o_keep, &b_keep, &h_keep, (size_t)OldG, "keep_col") != 0 ||
        sscm_get_opt_rw_buf(o_gnnz, &b_gnnz, &h_gnnz, (size_t)OldG * 8u, "out_gnnz_st") != 0 ||
        sscm_get_opt_rw_buf(o_gsum, &b_gsum, &h_gsum, (size_t)OldG * 8u, "out_gsum_st") != 0 ||
        sscm_get_opt_rw_buf(o_gssq, &b_gssq, &h_gssq, (size_t)OldG * 8u, "out_gsumsq_st") != 0) {
        goto done;
    }
    if (!h_srows && n_out_rows_ll != N) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows != store.n_rows when st_rows is None");
        goto done;
    }
    if (h_srows) {
        const int64_t *sr = (const int64_t *)b_srows.buf;
        for (int64_t i = 0; i < (int64_t)n_out_rows_ll; i++) {
            if (sr[i] < 0 || sr[i] >= N) {
                PyErr_SetString(PyExc_IndexError, "st_rows out of bounds");
                goto done;
            }
        }
    }

    uint32_t max_val = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_store_subset(St,
                                h_srows ? (const int64_t *)b_srows.buf : NULL,
                                (int64_t)n_out_rows_ll,
                                h_keep ? (const uint8_t *)b_keep.buf : NULL,
                                (uint64_t)want_mask_ull, nthreads,
                                (uint64_t *)b_gnnz.buf, (uint64_t *)b_gsum.buf,
                                h_gssq ? (double *)b_gssq.buf : NULL,
                                &max_val);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_srows, h_srows);
    sscm_rel_buf(&b_keep, h_keep);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_gsum, h_gsum);
    sscm_rel_buf(&b_gssq, h_gssq);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromUnsignedLong((unsigned long)max_val);
}

static PyObject *py_transcode_rows(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *store_obj = NULL, *layout_obj = NULL, *o_src = NULL, *o_st = NULL;
    PyObject *o_srows = Py_None, *o_newst = NULL, *o_dptr = Py_None, *o_dnst = Py_None;
    long long n_out_rows_ll = 0;
    unsigned long long want_mask_ull = 0ULL;
    int nthreads = 1;
    PyObject *o_rlen = NULL, *o_cnnz = NULL, *o_ctot = NULL;

    if (!PyArg_ParseTuple(args, "OOOOOLOOOKiOOO",
                          &store_obj, &layout_obj, &o_src, &o_st,
                          &o_srows, &n_out_rows_ll, &o_newst, &o_dptr, &o_dnst,
                          &want_mask_ull, &nthreads, &o_rlen, &o_cnnz, &o_ctot)) {
        return NULL;
    }
    CoreStoreObject *so = NULL;
    if (sscm_check_store(store_obj, &so) != 0) return NULL;
    const sscm_store *St = &so->St;
    int64_t N = St->n_rows;
    int32_t OldG = St->L.G;
    if (n_out_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows must be >= 0");
        return NULL;
    }

    sscm_layout DstL;
    Py_buffer b_src, b_st;
    int h_src = 0, h_st = 0;
    if (sscm_parse_layout(layout_obj, o_src, o_st, &DstL, &b_src, &h_src, &b_st, &h_st) != 0) return NULL;

    Py_buffer b_srows, b_newst, b_dptr, b_dnst, b_rlen, b_cnnz, b_ctot;
    int h_srows = 0, h_newst = 0, h_dptr = 0, h_dnst = 0, h_rlen = 0, h_cnnz = 0, h_ctot = 0;
    uint8_t *out_framed = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;

    size_t n_dst_meta = (size_t)sscm_calc_n_tile_rows((int64_t)n_out_rows_ll, DstL.tile_row_shift);
    if (sscm_get_opt_ro_buf(o_srows, &b_srows, &h_srows, (size_t)n_out_rows_ll * 8u, "st_rows") != 0 ||
        sscm_get_opt_ro_buf(o_newst, &b_newst, &h_newst, (size_t)OldG * 4u, "new_st_of_old") != 0 ||
        sscm_get_opt_rw_buf(o_rlen, &b_rlen, &h_rlen, n_dst_meta * 4u, "out_row_len") != 0 ||
        sscm_get_opt_rw_buf(o_cnnz, &b_cnnz, &h_cnnz, n_dst_meta * 4u, "out_cell_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_ctot, &b_ctot, &h_ctot, n_dst_meta * 8u, "out_cell_tot") != 0) {
        goto done;
    }
    if (!h_srows && n_out_rows_ll != N) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows != store.n_rows when st_rows is None");
        goto done;
    }
    if (h_srows) {
        const int64_t *sr = (const int64_t *)b_srows.buf;
        for (int64_t i = 0; i < (int64_t)n_out_rows_ll; i++) {
            if (sr[i] < 0 || sr[i] >= N) {
                PyErr_SetString(PyExc_IndexError, "st_rows out of bounds");
                goto done;
            }
        }
    }
    if (OldG > 0 && !h_newst) {
        PyErr_SetString(PyExc_ValueError, "new_st_of_old required when OldG > 0");
        goto done;
    }
    if (h_newst) {
        const int32_t *nst = (const int32_t *)b_newst.buf;
        for (int32_t sid = 0; sid < OldG; sid++) {
            if (nst[sid] < -1 || nst[sid] >= DstL.G) {
                PyErr_SetString(PyExc_ValueError, "new_st_of_old entry out of bounds");
                goto done;
            }
        }
    }

    if (o_dptr != Py_None) {
        if (sscm_get_opt_ro_buf(o_dptr, &b_dptr, &h_dptr, ((size_t)OldG + 1u) * 8u, "dup_ptr") != 0) goto done;
        if (sscm_get_ro_buf(o_dnst, &b_dnst, 0u, "dup_new_st") != 0) goto done;
        h_dnst = 1;
        if ((b_dnst.len % 4) != 0) {
            PyErr_SetString(PyExc_ValueError, "dup_new_st must be int32");
            goto done;
        }
        int64_t n_dup = (int64_t)(b_dnst.len / 4);
        const int64_t *dp = (const int64_t *)b_dptr.buf;
        const int32_t *dn = (const int32_t *)b_dnst.buf;
        if (dp[0] != 0 || dp[OldG] != n_dup) {
            PyErr_SetString(PyExc_ValueError, "Invalid dup_ptr endpoints");
            goto done;
        }
        for (int32_t sid = 0; sid < OldG; sid++) {
            if (dp[sid + 1] < dp[sid]) {
                PyErr_SetString(PyExc_ValueError, "Non-monotonic dup_ptr");
                goto done;
            }
        }
        for (int64_t k = 0; k < n_dup; k++) {
            if (dn[k] < 0 || dn[k] >= DstL.G) {
                PyErr_SetString(PyExc_ValueError, "dup_new_st out of bounds");
                goto done;
            }
        }
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_transcode_rows(St, &DstL,
                             h_srows ? (const int64_t *)b_srows.buf : NULL,
                             (int64_t)n_out_rows_ll,
                             h_newst ? (const int32_t *)b_newst.buf : NULL,
                             h_dptr ? (const int64_t *)b_dptr.buf : NULL,
                             h_dnst ? (const int32_t *)b_dnst.buf : NULL,
                             (uint64_t)want_mask_ull, nthreads,
                             &out_framed, &out_len,
                             (uint32_t *)b_rlen.buf, (uint32_t *)b_cnnz.buf, (uint64_t *)b_ctot.buf);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_srows, h_srows);
    sscm_rel_buf(&b_newst, h_newst);
    sscm_rel_buf(&b_dptr, h_dptr);
    sscm_rel_buf(&b_dnst, h_dnst);
    sscm_rel_buf(&b_rlen, h_rlen);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    sscm_rel_buf(&b_ctot, h_ctot);
    sscm_rel_buf(&b_src, h_src);
    sscm_rel_buf(&b_st, h_st);
    if (PyErr_Occurred()) {
        free(out_framed);
        return NULL;
    }
    if (rc != SSCM_OK) {
        free(out_framed);
        return sscm_raise_rc(rc, NULL);
    }
    return SscmBytes_Wrap(out_framed, out_len, out_len + SSCM_PAD, 1);
}

/* ---------------------------------------------------------------- 7. Compute Kernels (`ops_impl.h`) */

static PyObject *py_scan_raw(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *store_obj = NULL, *o_mask = Py_None;
    int nthreads = 1;
    PyObject *o_gnnz = Py_None, *o_gsum = Py_None, *o_gsumsq = Py_None, *o_rmsum = Py_None;
    if (!PyArg_ParseTuple(args, "OOiOOOO", &store_obj, &o_mask, &nthreads, &o_gnnz, &o_gsum, &o_gsumsq, &o_rmsum)) {
        return NULL;
    }
    CoreStoreObject *so = NULL;
    if (sscm_check_store(store_obj, &so) != 0) return NULL;
    const sscm_store *St = &so->St;
    size_t N = (size_t)St->n_rows, G = (size_t)St->L.G;

    Py_buffer tr_mask, b_gnnz, b_gsum, b_gsumsq, b_rmsum;
    int h_mask = 0, h_gnnz = 0, h_gsum = 0, h_gsumsq = 0, h_rmsum = 0;

    if (sscm_get_opt_ro_buf(o_mask, &tr_mask, &h_mask, G, "col_mask_src") != 0 ||
        sscm_get_opt_rw_buf(o_gnnz, &b_gnnz, &h_gnnz, G * 8u, "out_gnnz_src") != 0 ||
        sscm_get_opt_rw_buf(o_gsum, &b_gsum, &h_gsum, G * 8u, "out_gsum_src") != 0 ||
        sscm_get_opt_rw_buf(o_gsumsq, &b_gsumsq, &h_gsumsq, G * 8u, "out_gsumsq_src") != 0 ||
        sscm_get_opt_rw_buf(o_rmsum, &b_rmsum, &h_rmsum, N * 8u, "out_row_mask_sum") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_raw(St,
                       h_mask ? (const uint8_t *)tr_mask.buf : NULL,
                       nthreads,
                       h_gnnz ? (uint64_t *)b_gnnz.buf : NULL,
                       h_gsum ? (uint64_t *)b_gsum.buf : NULL,
                       h_gsumsq ? (double *)b_gsumsq.buf : NULL,
                       h_rmsum ? (uint64_t *)b_rmsum.buf : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&tr_mask, h_mask);
    sscm_rel_buf(&b_gnnz, h_gnnz);
    sscm_rel_buf(&b_gsum, h_gsum);
    sscm_rel_buf(&b_gsumsq, h_gsumsq);
    sscm_rel_buf(&b_rmsum, h_rmsum);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_reduce(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {
        "view", "nz_only", "nthreads",
        "row_sum", "row_sumsq", "row_nnz", "row_min", "row_max",
        "col_sum", "col_sumsq", "col_nnz", "col_min", "col_max",
        NULL
    };
    PyObject *view_obj = NULL;
    int nz_only = 0, nthreads = 1;
    PyObject *o_rs = Py_None, *o_rss = Py_None, *o_rn = Py_None, *o_rmin = Py_None, *o_rmax = Py_None;
    PyObject *o_cs = Py_None, *o_css = Py_None, *o_cn = Py_None, *o_cmin = Py_None, *o_cmax = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|piOOOOOOOOOO", kwlist,
                                     &view_obj, &nz_only, &nthreads,
                                     &o_rs, &o_rss, &o_rn, &o_rmin, &o_rmax,
                                     &o_cs, &o_css, &o_cn, &o_cmin, &o_cmax)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t M = (size_t)vo->V.n_out_rows, K = (size_t)vo->V.n_out_cols;

    Py_buffer b_rs, b_rss, b_rn, b_rmin, b_rmax, b_cs, b_css, b_cn, b_cmin, b_cmax;
    int h_rs = 0, h_rss = 0, h_rn = 0, h_rmin = 0, h_rmax = 0;
    int h_cs = 0, h_css = 0, h_cn = 0, h_cmin = 0, h_cmax = 0;

    if (sscm_get_opt_rw_buf(o_rs, &b_rs, &h_rs, M * 8u, "row_sum") != 0 ||
        sscm_get_opt_rw_buf(o_rss, &b_rss, &h_rss, M * 8u, "row_sumsq") != 0 ||
        sscm_get_opt_rw_buf(o_rn, &b_rn, &h_rn, M * 8u, "row_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_rmin, &b_rmin, &h_rmin, M * 8u, "row_min") != 0 ||
        sscm_get_opt_rw_buf(o_rmax, &b_rmax, &h_rmax, M * 8u, "row_max") != 0 ||
        sscm_get_opt_rw_buf(o_cs, &b_cs, &h_cs, K * 8u, "col_sum") != 0 ||
        sscm_get_opt_rw_buf(o_css, &b_css, &h_css, K * 8u, "col_sumsq") != 0 ||
        sscm_get_opt_rw_buf(o_cn, &b_cn, &h_cn, K * 8u, "col_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_cmin, &b_cmin, &h_cmin, K * 8u, "col_min") != 0 ||
        sscm_get_opt_rw_buf(o_cmax, &b_cmax, &h_cmax, K * 8u, "col_max") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_reduce(&vo->store->St, &vo->V, nz_only, nthreads,
                     h_rs ? (double *)b_rs.buf : NULL,
                     h_rss ? (double *)b_rss.buf : NULL,
                     h_rn ? (int64_t *)b_rn.buf : NULL,
                     h_rmin ? (double *)b_rmin.buf : NULL,
                     h_rmax ? (double *)b_rmax.buf : NULL,
                     h_cs ? (double *)b_cs.buf : NULL,
                     h_css ? (double *)b_css.buf : NULL,
                     h_cn ? (int64_t *)b_cn.buf : NULL,
                     h_cmin ? (double *)b_cmin.buf : NULL,
                     h_cmax ? (double *)b_cmax.buf : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_rs, h_rs); sscm_rel_buf(&b_rss, h_rss); sscm_rel_buf(&b_rn, h_rn);
    sscm_rel_buf(&b_rmin, h_rmin); sscm_rel_buf(&b_rmax, h_rmax);
    sscm_rel_buf(&b_cs, h_cs); sscm_rel_buf(&b_css, h_css); sscm_rel_buf(&b_cn, h_cn);
    sscm_rel_buf(&b_cmin, h_cmin); sscm_rel_buf(&b_cmax, h_cmax);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_reduce_u64(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {
        "view", "nthreads",
        "row_sum", "row_nnz", "row_min", "row_max",
        "col_sum", "col_nnz", "col_min", "col_max",
        NULL
    };
    PyObject *view_obj = NULL;
    int nthreads = 1;
    PyObject *o_rs = Py_None, *o_rn = Py_None, *o_rmin = Py_None, *o_rmax = Py_None;
    PyObject *o_cs = Py_None, *o_cn = Py_None, *o_cmin = Py_None, *o_cmax = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|iOOOOOOOO", kwlist,
                                     &view_obj, &nthreads,
                                     &o_rs, &o_rn, &o_rmin, &o_rmax,
                                     &o_cs, &o_cn, &o_cmin, &o_cmax)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (vo->V.eval_mode != SSCM_EVAL_RAW) {
        PyErr_SetString(PyExc_ValueError, "reduce_u64 requires an untransformed RAW view");
        return NULL;
    }
    size_t M = (size_t)vo->V.n_out_rows, K = (size_t)vo->V.n_out_cols;

    Py_buffer b_rs, b_rn, b_rmin, b_rmax, b_cs, b_cn, b_cmin, b_cmax;
    int h_rs = 0, h_rn = 0, h_rmin = 0, h_rmax = 0, h_cs = 0, h_cn = 0, h_cmin = 0, h_cmax = 0;

    if (sscm_get_opt_rw_buf(o_rs, &b_rs, &h_rs, M * 8u, "row_sum") != 0 ||
        sscm_get_opt_rw_buf(o_rn, &b_rn, &h_rn, M * 8u, "row_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_rmin, &b_rmin, &h_rmin, M * 4u, "row_min") != 0 ||
        sscm_get_opt_rw_buf(o_rmax, &b_rmax, &h_rmax, M * 4u, "row_max") != 0 ||
        sscm_get_opt_rw_buf(o_cs, &b_cs, &h_cs, K * 8u, "col_sum") != 0 ||
        sscm_get_opt_rw_buf(o_cn, &b_cn, &h_cn, K * 8u, "col_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_cmin, &b_cmin, &h_cmin, K * 4u, "col_min") != 0 ||
        sscm_get_opt_rw_buf(o_cmax, &b_cmax, &h_cmax, K * 4u, "col_max") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_reduce_u64(&vo->store->St, &vo->V, nthreads,
                         h_rs ? (uint64_t *)b_rs.buf : NULL,
                         h_rn ? (int64_t *)b_rn.buf : NULL,
                         h_rmin ? (uint32_t *)b_rmin.buf : NULL,
                         h_rmax ? (uint32_t *)b_rmax.buf : NULL,
                         h_cs ? (uint64_t *)b_cs.buf : NULL,
                         h_cn ? (int64_t *)b_cn.buf : NULL,
                         h_cmin ? (uint32_t *)b_cmin.buf : NULL,
                         h_cmax ? (uint32_t *)b_cmax.buf : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_rs, h_rs); sscm_rel_buf(&b_rn, h_rn);
    sscm_rel_buf(&b_rmin, h_rmin); sscm_rel_buf(&b_rmax, h_rmax);
    sscm_rel_buf(&b_cs, h_cs); sscm_rel_buf(&b_cn, h_cn);
    sscm_rel_buf(&b_cmin, h_cmin); sscm_rel_buf(&b_cmax, h_cmax);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_row_topn(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ns = NULL, *o_out = NULL;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOiO", &view_obj, &o_ns, &nthreads, &o_out)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;

    Py_buffer b_ns, b_out;
    int h_ns = 0, h_out = 0;
    if (sscm_get_ro_buf(o_ns, &b_ns, 0u, "ns") != 0) return NULL;
    h_ns = 1;
    if ((b_ns.len % 4) != 0 || b_ns.len / 4 > 1000000) {
        sscm_rel_buf(&b_ns, h_ns);
        PyErr_SetString(PyExc_ValueError, "ns must be int32 array");
        return NULL;
    }
    int32_t nn = (int32_t)(b_ns.len / 4);
    size_t out_bytes = (size_t)vo->V.n_out_rows * (size_t)nn * 8u;
    if (sscm_get_opt_rw_buf(o_out, &b_out, &h_out, out_bytes, "out") != 0) {
        sscm_rel_buf(&b_ns, h_ns);
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_row_topn(&vo->store->St, &vo->V, (const int32_t *)b_ns.buf, nn, nthreads, (double *)b_out.buf);
    SSCM_END_NOGIL(ts);

    sscm_rel_buf(&b_ns, h_ns);
    sscm_rel_buf(&b_out, h_out);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_group_reduce(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_codes = NULL, *o_clip = Py_None;
    int n_groups = 0, clip_per_group = 0, nz_only = 0, nthreads = 1;
    PyObject *o_nnz = Py_None, *o_sum = Py_None, *o_sumsq = Py_None;

    if (!PyArg_ParseTuple(args, "OOiOppiOOO",
                          &view_obj, &o_codes, &n_groups, &o_clip, &clip_per_group, &nz_only, &nthreads,
                          &o_nnz, &o_sum, &o_sumsq)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (n_groups < 0) {
        PyErr_SetString(PyExc_ValueError, "n_groups must be >= 0");
        return NULL;
    }
    size_t M = (size_t)vo->V.n_out_rows, G_out = (size_t)vo->V.n_out_cols;
    size_t KG_bytes = (size_t)n_groups * G_out * 8u;
    size_t clip_bytes = (clip_per_group ? ((size_t)n_groups * G_out) : G_out) * 8u;

    Py_buffer b_codes, b_clip, b_nnz, b_sum, b_sumsq;
    int h_codes = 0, h_clip = 0, h_nnz = 0, h_sum = 0, h_sumsq = 0;

    if (sscm_get_opt_ro_buf(o_codes, &b_codes, &h_codes, M * 4u, "codes") != 0 ||
        sscm_get_opt_ro_buf(o_clip, &b_clip, &h_clip, clip_bytes, "clip_hi") != 0 ||
        sscm_get_opt_rw_buf(o_nnz, &b_nnz, &h_nnz, KG_bytes, "out_nnz") != 0 ||
        sscm_get_opt_rw_buf(o_sum, &b_sum, &h_sum, KG_bytes, "out_sum") != 0 ||
        sscm_get_opt_rw_buf(o_sumsq, &b_sumsq, &h_sumsq, KG_bytes, "out_sumsq") != 0) {
        goto done;
    }
    if (M > 0u && !h_codes) {
        PyErr_SetString(PyExc_ValueError, "codes buffer required when n_out_rows > 0");
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_group_reduce(&vo->store->St, &vo->V,
                           h_codes ? (const int32_t *)b_codes.buf : NULL, n_groups,
                           h_clip ? (const double *)b_clip.buf : NULL, clip_per_group, nz_only, nthreads,
                           h_nnz ? (int64_t *)b_nnz.buf : NULL,
                           h_sum ? (double *)b_sum.buf : NULL,
                           h_sumsq ? (double *)b_sumsq.buf : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_codes, h_codes);
    sscm_rel_buf(&b_clip, h_clip);
    sscm_rel_buf(&b_nnz, h_nnz);
    sscm_rel_buf(&b_sum, h_sum);
    sscm_rel_buf(&b_sumsq, h_sumsq);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_matmul(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_D = NULL, *o_Y = NULL;
    long long ldd_ll = 0, ldy_ll = 0;
    int ncols = 0, dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOLiiiOL", &view_obj, &o_D, &ldd_ll, &ncols, &dtype_tag, &nthreads, &o_Y, &ldy_ll)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (ncols < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32) ||
        ldd_ll < ncols || ldy_ll < ncols) {
        PyErr_SetString(PyExc_ValueError, "Invalid matmul dimensions, strides, or dtype_tag");
        return NULL;
    }
    size_t esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    int64_t M = vo->V.n_out_rows, K = vo->V.n_out_cols;
    size_t min_y = (M > 0 && ncols > 0) ? (((size_t)(M - 1) * (size_t)ldy_ll + (size_t)ncols) * esz) : 0u;

    Py_buffer b_D, b_Y;
    if (sscm_get_matrix_ro_buf(o_D, &b_D, K, ncols, (int64_t)ldd_ll, esz, "D") != 0) return NULL;
    if (PyObject_GetBuffer(o_Y, &b_Y, PyBUF_WRITABLE) != 0) {
        PyBuffer_Release(&b_D);
        return NULL;
    }
    if ((size_t)b_Y.len < min_y) {
        PyBuffer_Release(&b_Y);
        PyBuffer_Release(&b_D);
        PyErr_SetString(PyExc_ValueError, "Output buffer Y is smaller than required");
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul(&vo->store->St, &vo->V, b_D.buf, (int64_t)ldd_ll, ncols, dtype_tag, nthreads,
                     b_Y.buf, (int64_t)ldy_ll);
    SSCM_END_NOGIL(ts);

    PyBuffer_Release(&b_Y);
    PyBuffer_Release(&b_D);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_matmul_sparse(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_Y = NULL;
    long long w_nnz_ll = 0, ldy_ll = 0;
    int ncols = 0, dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOOOLiiiOL",
                          &view_obj, &o_ip, &o_idx, &o_dat, &w_nnz_ll,
                          &ncols, &dtype_tag, &nthreads, &o_Y, &ldy_ll)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (ncols < 0 || w_nnz_ll < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32) || ldy_ll < ncols) {
        PyErr_SetString(PyExc_ValueError, "Invalid matmul_sparse dimensions or dtype_tag");
        return NULL;
    }
    size_t esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    int64_t M = vo->V.n_out_rows, K = vo->V.n_out_cols;
    size_t min_ip = (size_t)(K + 1) * sizeof(int64_t);
    size_t min_idx = (size_t)w_nnz_ll * sizeof(int32_t);
    size_t min_dat = (size_t)w_nnz_ll * sizeof(double);
    size_t min_y = (M > 0 && ncols > 0) ? (((size_t)(M - 1) * (size_t)ldy_ll + (size_t)ncols) * esz) : 0u;

    Py_buffer b_ip, b_idx, b_dat, b_Y;
    if (sscm_get_ro_buf(o_ip, &b_ip, min_ip, "w_indptr") != 0) return NULL;
    if (sscm_get_ro_buf(o_idx, &b_idx, min_idx, "w_indices") != 0) {
        PyBuffer_Release(&b_ip);
        return NULL;
    }
    if (sscm_get_ro_buf(o_dat, &b_dat, min_dat, "w_data") != 0) {
        PyBuffer_Release(&b_idx);
        PyBuffer_Release(&b_ip);
        return NULL;
    }
    if (PyObject_GetBuffer(o_Y, &b_Y, PyBUF_WRITABLE) != 0) {
        PyBuffer_Release(&b_dat);
        PyBuffer_Release(&b_idx);
        PyBuffer_Release(&b_ip);
        return NULL;
    }
    if ((size_t)b_Y.len < min_y) {
        PyBuffer_Release(&b_Y);
        PyBuffer_Release(&b_dat);
        PyBuffer_Release(&b_idx);
        PyBuffer_Release(&b_ip);
        PyErr_SetString(PyExc_ValueError, "Output buffer Y is smaller than required");
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul_sparse(&vo->store->St, &vo->V,
                            (const int64_t *)b_ip.buf, (const int32_t *)b_idx.buf, (const double *)b_dat.buf,
                            (int64_t)w_nnz_ll, ncols, dtype_tag, nthreads,
                            b_Y.buf, (int64_t)ldy_ll);
    SSCM_END_NOGIL(ts);

    PyBuffer_Release(&b_Y);
    PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_idx);
    PyBuffer_Release(&b_ip);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_matmul_sparse_csr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_out_ip = NULL;
    long long m_nnz_ll = 0;
    int ncols = 0, dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOOOLiiiO",
                          &view_obj, &o_ip, &o_idx, &o_dat, &m_nnz_ll,
                          &ncols, &dtype_tag, &nthreads, &o_out_ip)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (ncols < 0 || m_nnz_ll < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32)) {
        PyErr_SetString(PyExc_ValueError, "Invalid matmul_sparse_csr dimensions or dtype_tag");
        return NULL;
    }
    int64_t M = vo->V.n_out_rows, K = vo->V.n_out_cols;
    Py_buffer b_ip, b_idx, b_dat, b_out_ip;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_out_ip = 0;

    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(K + 1) * sizeof(int64_t), "m_indptr") != 0 ||
        sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)m_nnz_ll * sizeof(int32_t), "m_indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)m_nnz_ll * sizeof(double), "m_data") != 0 ||
        sscm_get_opt_rw_buf(o_out_ip, &b_out_ip, &h_out_ip, (size_t)(M + 1) * sizeof(int64_t), "out_indptr") != 0) {
        goto done;
    }

    void *idx_buf = NULL;
    uint8_t *dat_buf = NULL;
    size_t idx_bytes = 0u, dat_bytes = 0u;
    int is_i64 = 0;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul_sparse_csr(&vo->store->St, &vo->V,
                                (const int64_t *)b_ip.buf,
                                m_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
                                m_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
                                (int64_t)m_nnz_ll, (int32_t)ncols, dtype_tag, nthreads,
                                (int64_t *)b_out_ip.buf,
                                &idx_buf, &idx_bytes, &is_i64,
                                &dat_buf, &dat_bytes);
    SSCM_END_NOGIL(ts);

    sscm_rel_buf(&b_out_ip, h_out_ip);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    if (rc != SSCM_OK) {
        free(idx_buf);
        free(dat_buf);
        return sscm_raise_rc(rc, NULL);
    }
    PyObject *sb_idx = SscmBytes_Wrap((uint8_t *)idx_buf, idx_bytes, idx_bytes > 0u ? idx_bytes : 1u, 0);
    if (!sb_idx) {
        free(dat_buf);
        return NULL;
    }
    PyObject *sb_dat = SscmBytes_Wrap(dat_buf, dat_bytes, dat_bytes > 0u ? dat_bytes : 1u, 0);
    if (!sb_dat) {
        Py_DECREF(sb_idx);
        return NULL;
    }
    return Py_BuildValue("(NNi)", sb_idx, sb_dat, is_i64);

done:
    sscm_rel_buf(&b_out_ip, h_out_ip);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    return NULL;
}

static PyObject *py_rmatmul_sparse(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_Y = NULL;
    long long m_rows_ll = 0, w_nnz_ll = 0, ldy_ll = 0;
    int dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OLOOOLiiOL",
                          &view_obj, &m_rows_ll, &o_ip, &o_idx, &o_dat, &w_nnz_ll,
                          &dtype_tag, &nthreads, &o_Y, &ldy_ll)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    int64_t C = vo->V.n_out_cols;
    if (m_rows_ll < 0 || w_nnz_ll < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32) || ldy_ll < C) {
        PyErr_SetString(PyExc_ValueError, "Invalid rmatmul_sparse dimensions or dtype_tag");
        return NULL;
    }
    size_t esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    size_t min_y = (m_rows_ll > 0 && C > 0) ? (((size_t)(m_rows_ll - 1) * (size_t)ldy_ll + (size_t)C) * esz) : 0u;

    Py_buffer b_ip, b_idx, b_dat, b_Y;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_y = 0;
    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(m_rows_ll + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0) {
        goto done;
    }
    if (PyObject_GetBuffer(o_Y, &b_Y, PyBUF_WRITABLE) != 0) goto done;
    h_y = 1;
    if ((size_t)b_Y.len < min_y) {
        PyErr_SetString(PyExc_ValueError, "Output buffer Y is smaller than required");
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rspgemm_item_dispatch(
        &vo->store->St, &vo->V,
        (int64_t)m_rows_ll,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll, dtype_tag, 0, nthreads,
        b_Y.buf, (int64_t)ldy_ll,
        NULL, NULL, NULL, NULL, NULL, NULL
    );
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_Y, h_y);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_rmatmul_sparse_csr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_out_ip = NULL;
    long long m_rows_ll = 0, w_nnz_ll = 0;
    int dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OLOOOLiiO",
                          &view_obj, &m_rows_ll, &o_ip, &o_idx, &o_dat, &w_nnz_ll,
                          &dtype_tag, &nthreads, &o_out_ip)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (m_rows_ll < 0 || w_nnz_ll < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32)) {
        PyErr_SetString(PyExc_ValueError, "Invalid rmatmul_sparse_csr dimensions or dtype_tag");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat, b_out_ip;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_out_ip = 0;
    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(m_rows_ll + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0 ||
        sscm_get_opt_rw_buf(o_out_ip, &b_out_ip, &h_out_ip, (size_t)(m_rows_ll + 1) * sizeof(int64_t), "out_indptr") != 0) {
        goto done;
    }

    void *idx_buf = NULL;
    uint8_t *dat_buf = NULL;
    size_t idx_bytes = 0u, dat_bytes = 0u;
    int is_i64 = 0;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rspgemm_item_dispatch(
        &vo->store->St, &vo->V,
        (int64_t)m_rows_ll,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll, dtype_tag, 1, nthreads,
        NULL, 0,
        (int64_t *)b_out_ip.buf,
        &idx_buf, &idx_bytes, &is_i64,
        &dat_buf, &dat_bytes
    );
    SSCM_END_NOGIL(ts);

    sscm_rel_buf(&b_out_ip, h_out_ip);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    if (rc != SSCM_OK) {
        free(idx_buf);
        free(dat_buf);
        return sscm_raise_rc(rc, NULL);
    }
    PyObject *sb_idx = SscmBytes_Wrap((uint8_t *)idx_buf, idx_bytes, idx_bytes > 0u ? idx_bytes : 1u, 0);
    if (!sb_idx) { free(dat_buf); return NULL; }
    PyObject *sb_dat = SscmBytes_Wrap(dat_buf, dat_bytes, dat_bytes > 0u ? dat_bytes : 1u, 0);
    if (!sb_dat) { Py_DECREF(sb_idx); return NULL; }
    return Py_BuildValue("(NNi)", sb_idx, sb_dat, is_i64);

done:
    sscm_rel_buf(&b_out_ip, h_out_ip);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    return NULL;
}

static PyObject *py_csr_morans_slab(PyObject *Py_UNUSED(self), PyObject *args) {
    long long n_ll = 0, w_nnz_ll = 0;
    int b_cols = 0, is_f32 = 0, nthreads = 1;
    PyObject *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_slab = NULL, *o_num = NULL, *o_den = NULL;

    if (!PyArg_ParseTuple(args, "LiOOOLOpiOO",
                          &n_ll, &b_cols, &o_ip, &o_idx, &o_dat, &w_nnz_ll,
                          &o_slab, &is_f32, &nthreads, &o_num, &o_den)) {
        return NULL;
    }
    if (n_ll < 0 || b_cols < 0 || w_nnz_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid dimensions in csr_morans_slab");
        return NULL;
    }
    size_t esz = is_f32 ? 4u : 8u;
    Py_buffer b_ip, b_idx, b_dat, b_slab, b_num, b_den;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_slab = 0, h_num = 0, h_den = 0;

    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(n_ll + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0 ||
        sscm_get_opt_rw_buf(o_slab, &b_slab, &h_slab, (size_t)n_ll * (size_t)b_cols * esz, "slab") != 0 ||
        sscm_get_opt_rw_buf(o_num, &b_num, &h_num, (size_t)b_cols * sizeof(double), "out_num") != 0 ||
        sscm_get_opt_rw_buf(o_den, &b_den, &h_den, (size_t)b_cols * sizeof(double), "out_den") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_csr_morans_slab(
        (int64_t)n_ll, (int32_t)b_cols,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll,
        b_slab.buf, is_f32 ? 1 : 0, nthreads,
        (double *)b_num.buf, (double *)b_den.buf
    );
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_den, h_den);
    sscm_rel_buf(&b_num, h_num);
    sscm_rel_buf(&b_slab, h_slab);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_morans_i_sparse(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_rc = NULL, *o_num = NULL, *o_den = NULL;
    long long w_nnz_ll = 0;
    double s0 = 0.0;
    int is_f32 = 0, nthreads = 1, w_checked = 0;

    if (!PyArg_ParseTuple(args, "OOOOLOdpiOO|p",
                          &view_obj, &o_ip, &o_idx, &o_dat, &w_nnz_ll,
                          &o_rc, &s0, &is_f32, &nthreads, &o_num, &o_den, &w_checked)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    const int64_t N = vo->V.n_out_rows;
    const int64_t B = vo->V.n_out_cols;
    if (w_nnz_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid w_nnz in morans_i_sparse");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat, b_rc, b_num, b_den;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_rc = 0, h_num = 0, h_den = 0;

    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(N + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0 ||
        sscm_get_opt_ro_buf(o_rc, &b_rc, &h_rc, (size_t)N * sizeof(double), "rc_sum") != 0 ||
        sscm_get_opt_rw_buf(o_num, &b_num, &h_num, (size_t)B * sizeof(double), "out_num") != 0 ||
        sscm_get_opt_rw_buf(o_den, &b_den, &h_den, (size_t)B * sizeof(double), "out_den") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_morans_i_sparse(
        &vo->store->St, &vo->V,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll,
        (const double *)b_rc.buf, s0,
        is_f32 ? 1 : 0, w_checked ? 1 : 0, nthreads,
        (double *)b_num.buf, (double *)b_den.buf
    );
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_den, h_den);
    sscm_rel_buf(&b_num, h_num);
    sscm_rel_buf(&b_rc, h_rc);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_ip, h_ip);
    if (PyErr_Occurred()) return NULL;
    if (rc == SSCM_MORAN_FALLBACK_DENSE) Py_RETURN_FALSE;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_TRUE;
}

static PyObject *py_rmatmul(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_U = NULL, *o_Z = NULL;
    long long ldu_ll = 0, ldz_ll = 0;
    int ncols = 0, dtype_tag = SSCM_OK_F64, nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOLiiiOL", &view_obj, &o_U, &ldu_ll, &ncols, &dtype_tag, &nthreads, &o_Z, &ldz_ll)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (ncols < 0 || (dtype_tag != SSCM_OK_F64 && dtype_tag != SSCM_OK_F32) ||
        ldu_ll < ncols || ldz_ll < ncols) {
        PyErr_SetString(PyExc_ValueError, "Invalid rmatmul dimensions, strides, or dtype_tag");
        return NULL;
    }
    size_t esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    int64_t M = vo->V.n_out_rows, K = vo->V.n_out_cols;
    size_t min_z = (K > 0 && ncols > 0) ? (((size_t)(K - 1) * (size_t)ldz_ll + (size_t)ncols) * esz) : 0u;

    Py_buffer b_U, b_Z;
    if (sscm_get_matrix_ro_buf(o_U, &b_U, M, ncols, (int64_t)ldu_ll, esz, "U") != 0) return NULL;
    if (PyObject_GetBuffer(o_Z, &b_Z, PyBUF_WRITABLE) != 0) {
        PyBuffer_Release(&b_U);
        return NULL;
    }
    if ((size_t)b_Z.len < min_z) {
        PyBuffer_Release(&b_Z);
        PyBuffer_Release(&b_U);
        PyErr_SetString(PyExc_ValueError, "Output buffer Z is smaller than required");
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rmatmul(&vo->store->St, &vo->V, b_U.buf, (int64_t)ldu_ll, ncols, dtype_tag, nthreads,
                      b_Z.buf, (int64_t)ldz_ll);
    SSCM_END_NOGIL(ts);

    PyBuffer_Release(&b_Z);
    PyBuffer_Release(&b_U);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_to_csr_indptr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL;
    int nz_only = 0, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpiO", &view_obj, &nz_only, &nthreads, &o_ip)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;

    Py_buffer b_ip;
    int h_ip = 0;
    if (sscm_get_opt_rw_buf(o_ip, &b_ip, &h_ip, ((size_t)vo->V.n_out_rows + 1u) * 8u, "out_indptr") != 0) {
        return NULL;
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csr_indptr(&vo->store->St, &vo->V, nz_only, nthreads, (int64_t *)b_ip.buf);
    SSCM_END_NOGIL(ts);
    int64_t total_nnz = ((const int64_t *)b_ip.buf)[vo->V.n_out_rows];
    sscm_rel_buf(&b_ip, h_ip);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromLongLong((long long)total_nnz);
}

static PyObject *py_to_csr_fill(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL;
    int nz_only = 0, idx_i64 = 0, out_kind = SSCM_OK_F64, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpOOiOii", &view_obj, &nz_only, &o_ip, &o_idx, &idx_i64, &o_dat, &out_kind, &nthreads)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t esz = sscm_out_elem_size(out_kind);
    if (esz == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid out_kind");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat;
    int h_ip = 0, h_idx = 0, h_dat = 0;
    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, ((size_t)vo->V.n_out_rows + 1u) * 8u, "indptr") != 0) return NULL;
    const int64_t *ip = (const int64_t *)b_ip.buf;
    int64_t nnz = ip[vo->V.n_out_rows];
    if (nnz < 0) {
        sscm_rel_buf(&b_ip, h_ip);
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        return NULL;
    }
    size_t idx_esz = idx_i64 ? 8u : 4u;
    if (sscm_get_opt_rw_buf(o_idx, &b_idx, &h_idx, (size_t)nnz * idx_esz, "out_indices") != 0 ||
        sscm_get_opt_rw_buf(o_dat, &b_dat, &h_dat, (size_t)nnz * esz, "out_data") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csr_fill(&vo->store->St, &vo->V, nz_only, ip, b_idx.buf, idx_i64 ? 1 : 0, b_dat.buf, out_kind, nthreads);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_to_csr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL;
    int nz_only = 0, out_kind = SSCM_OK_F64, nthreads = 1, want_ip64 = 0;
    long long max_bytes_ll = -1;
    if (!PyArg_ParseTuple(args, "Opii|pL", &view_obj, &nz_only, &out_kind, &nthreads, &want_ip64, &max_bytes_ll)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (sscm_out_elem_size(out_kind) == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid out_kind");
        return NULL;
    }

    int idx_i64 = 0, over_limit = 0;
    int64_t total_nnz = 0;
    uint8_t *ip_buf = NULL, *idx_buf = NULL, *dat_buf = NULL;
    size_t ip_bytes = 0u, idx_bytes = 0u, dat_bytes = 0u;
    int rc = SSCM_OK;

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csr(&vo->store->St, &vo->V, nz_only, out_kind, nthreads, want_ip64, (int64_t)max_bytes_ll,
                     &idx_i64, &total_nnz, &over_limit,
                     &ip_buf, &ip_bytes, &idx_buf, &idx_bytes, &dat_buf, &dat_bytes);
    SSCM_END_NOGIL(ts);

    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    if (over_limit) {
        Py_INCREF(Py_None);
        Py_INCREF(Py_None);
        Py_INCREF(Py_None);
        return Py_BuildValue("(iLNNN)", idx_i64, (long long)total_nnz, Py_None, Py_None, Py_None);
    }

    PyObject *sb_ip = SscmBytes_WrapWritable(ip_buf, ip_bytes);
    PyObject *sb_idx = SscmBytes_WrapWritable(idx_buf, idx_bytes);
    PyObject *sb_dat = SscmBytes_WrapWritable(dat_buf, dat_bytes);
    if (!sb_ip || !sb_idx || !sb_dat) {
        Py_XDECREF(sb_ip);
        Py_XDECREF(sb_idx);
        Py_XDECREF(sb_dat);
        return NULL;
    }
    return Py_BuildValue("(iLNNN)", idx_i64, (long long)total_nnz, sb_ip, sb_idx, sb_dat);
}

static PyObject *py_pack_csr_tokens(PyObject *Py_UNUSED(self), PyObject *args) {
    long long B_ll = 0, width_ll = 0;
    PyObject *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_tids = NULL, *o_tvals = NULL, *o_tlens = NULL;
    int rank_top = 1;
    if (!PyArg_ParseTuple(args, "LLOOOOOO|p", &B_ll, &width_ll, &o_ip, &o_idx, &o_dat, &o_tids, &o_tvals, &o_tlens, &rank_top)) {
        return NULL;
    }
    if (B_ll < 0 || width_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid token batch dimensions");
        return NULL;
    }
    size_t B = (size_t)B_ll, W = (size_t)width_ll;
    Py_buffer b_ip, b_idx, b_dat, b_tids, b_tvals, b_tlens;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_tids = 0, h_tvals = 0, h_tlens = 0;
    int rc = SSCM_OK;

    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, (B + 1u) * 8u, "indptr") != 0) goto done;
    int64_t nnz = ((const int64_t *)b_ip.buf)[B];
    if (nnz < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        goto done;
    }
    if (sscm_get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)nnz * 4u, "indices") != 0 ||
        sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)nnz * 4u, "data_f32") != 0 ||
        sscm_get_opt_rw_buf(o_tids, &b_tids, &h_tids, B * W * 4u, "tok_ids") != 0 ||
        sscm_get_opt_rw_buf(o_tvals, &b_tvals, &h_tvals, B * W * 4u, "tok_vals") != 0 ||
        sscm_get_opt_rw_buf(o_tlens, &b_tlens, &h_tlens, B * 4u, "lengths") != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_pack_csr_tokens((int64_t)B, (int64_t)W, (const int64_t *)b_ip.buf,
                              (const int32_t *)b_idx.buf, (const float *)b_dat.buf, rank_top,
                              (int32_t *)b_tids.buf, (float *)b_tvals.buf, (int32_t *)b_tlens.buf);
    SSCM_END_NOGIL(ts);
    if (rc != SSCM_OK) (void)sscm_raise_rc(rc, "pack_csr_tokens");

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_tids, h_tids);
    sscm_rel_buf(&b_tvals, h_tvals);
    sscm_rel_buf(&b_tlens, h_tlens);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject *py_to_csc_indptr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL;
    int nz_only = 0, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpiO", &view_obj, &nz_only, &nthreads, &o_ip)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;

    Py_buffer b_ip;
    int h_ip = 0;
    if (sscm_get_opt_rw_buf(o_ip, &b_ip, &h_ip, ((size_t)vo->V.n_out_cols + 1u) * 8u, "out_indptr") != 0) {
        return NULL;
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csc_indptr(&vo->store->St, &vo->V, nz_only, nthreads, (int64_t *)b_ip.buf);
    SSCM_END_NOGIL(ts);
    int64_t total_nnz = ((const int64_t *)b_ip.buf)[vo->V.n_out_cols];
    sscm_rel_buf(&b_ip, h_ip);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromLongLong((long long)total_nnz);
}

static PyObject *py_to_csc_fill(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL, *o_idx = NULL, *o_dat = NULL;
    int nz_only = 0, idx_i64 = 0, out_kind = SSCM_OK_F64, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpOOiOii", &view_obj, &nz_only, &o_ip, &o_idx, &idx_i64, &o_dat, &out_kind, &nthreads)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t esz = sscm_out_elem_size(out_kind);
    if (esz == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid out_kind");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat;
    int h_ip = 0, h_idx = 0, h_dat = 0;
    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, ((size_t)vo->V.n_out_cols + 1u) * 8u, "indptr") != 0) return NULL;
    const int64_t *ip = (const int64_t *)b_ip.buf;
    int64_t nnz = ip[vo->V.n_out_cols];
    if (nnz < 0) {
        sscm_rel_buf(&b_ip, h_ip);
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        return NULL;
    }
    size_t idx_esz = idx_i64 ? 8u : 4u;
    if (sscm_get_opt_rw_buf(o_idx, &b_idx, &h_idx, (size_t)nnz * idx_esz, "out_indices") != 0 ||
        sscm_get_opt_rw_buf(o_dat, &b_dat, &h_dat, (size_t)nnz * esz, "out_data") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csc_fill(&vo->store->St, &vo->V, nz_only, ip, b_idx.buf, idx_i64 ? 1 : 0, b_dat.buf, out_kind, nthreads);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_to_dense(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_out = NULL;
    int out_kind = SSCM_OK_F64, col_major = 0, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOipi", &view_obj, &o_out, &out_kind, &col_major, &nthreads)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t esz = sscm_out_elem_size(out_kind);
    if (esz == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid out_kind");
        return NULL;
    }
    size_t total_bytes = (size_t)vo->V.n_out_rows * (size_t)vo->V.n_out_cols * esz;
    Py_buffer b_out;
    int h_out = 0;
    if (sscm_get_opt_rw_buf(o_out, &b_out, &h_out, total_bytes, "out") != 0) return NULL;

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_dense(&vo->store->St, &vo->V, b_out.buf, out_kind, col_major, nthreads);
    SSCM_END_NOGIL(ts);

    sscm_rel_buf(&b_out, h_out);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_dense_f32_shifted(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_shift = Py_None, *o_out = NULL, *o_accum = Py_None;
    long long r0_ll = 0, r1_ll = 0;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OLLOiOO", &view_obj, &r0_ll, &r1_ll, &o_shift, &nthreads, &o_out, &o_accum)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (r0_ll < 0 || r1_ll < r0_ll || r1_ll > vo->V.n_out_rows) {
        PyErr_SetString(PyExc_ValueError, "Invalid row slice [r_start, r_end) in dense_f32_shifted");
        return NULL;
    }
    size_t nrows = (size_t)(r1_ll - r0_ll);
    size_t G_out = (size_t)vo->V.n_out_cols;

    Py_buffer tr_shift, b_out, b_accum;
    int h_shift = 0, h_out = 0, h_accum = 0;
    if (sscm_get_opt_ro_buf(o_shift, &tr_shift, &h_shift, G_out * 8u, "shift") != 0 ||
        sscm_get_opt_rw_buf(o_out, &b_out, &h_out, nrows * G_out * 4u, "out_f32") != 0 ||
        sscm_get_opt_rw_buf(o_accum, &b_accum, &h_accum, G_out * 8u, "accum_col_sum") != 0) {
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_dense_f32_shifted(&vo->store->St, &vo->V, (int64_t)r0_ll, (int64_t)r1_ll,
                                h_shift ? (const double *)tr_shift.buf : NULL,
                                nthreads,
                                (float *)b_out.buf,
                                h_accum ? (double *)b_accum.buf : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&tr_shift, h_shift);
    sscm_rel_buf(&b_out, h_out);
    sscm_rel_buf(&b_accum, h_accum);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_gram_csr(PyObject *Py_UNUSED(self), PyObject *args) {
    long long nrows_ll = 0;
    int ncols = 0, is_f32 = 0, nthreads = 1;
    PyObject *o_ip = NULL, *o_idx = NULL, *o_dat = NULL, *o_gram = NULL;
    if (!PyArg_ParseTuple(args, "LiOOOpiO",
                          &nrows_ll, &ncols, &o_ip, &o_idx, &o_dat, &is_f32, &nthreads, &o_gram)) {
        return NULL;
    }
    if (nrows_ll < 0 || ncols < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid nrows or ncols in gram_csr");
        return NULL;
    }
    Py_buffer b_ip, b_idx, b_dat, b_gram;
    int h_ip = 0, h_idx = 0, h_dat = 0, h_gram = 0;

    if (sscm_get_opt_ro_buf(o_ip, &b_ip, &h_ip, ((size_t)nrows_ll + 1u) * 8u, "indptr") != 0) goto done;
    if (sscm_get_ro_buf(o_idx, &b_idx, 0u, "indices") != 0) goto done;
    h_idx = 1;
    if ((b_idx.len % 4) != 0) {
        PyErr_SetString(PyExc_ValueError, "indices must be int32");
        goto done;
    }
    int64_t nnz = (int64_t)(b_idx.len / 4);
    size_t esz = is_f32 ? 4u : 8u;
    if (sscm_get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)nnz * esz, "data") != 0 ||
        sscm_get_opt_rw_buf(o_gram, &b_gram, &h_gram, (size_t)ncols * (size_t)ncols * 8u, "accum_gram") != 0) {
        goto done;
    }

    const int64_t *ip = (const int64_t *)b_ip.buf;
    if (ip[0] < 0 || ip[nrows_ll] > nnz) {
        PyErr_SetString(PyExc_ValueError, "indptr out of bounds for indices");
        goto done;
    }
    for (int64_t r = 0; r < (int64_t)nrows_ll; r++) {
        if (ip[r + 1] < ip[r]) {
            PyErr_SetString(PyExc_ValueError, "Non-monotonic indptr in gram_csr");
            goto done;
        }
    }
    const int32_t *idx = (const int32_t *)b_idx.buf;
    for (int64_t p = ip[0]; p < ip[nrows_ll]; p++) {
        if (idx[p] < 0 || idx[p] >= ncols) {
            PyErr_SetString(PyExc_IndexError, "CSR column index out of bounds in gram_csr");
            goto done;
        }
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_gram_csr((int64_t)nrows_ll, ncols, ip, idx, b_dat.buf, is_f32 ? 1 : 0, nthreads, (double *)b_gram.buf);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_ip, h_ip);
    sscm_rel_buf(&b_idx, h_idx);
    sscm_rel_buf(&b_dat, h_dat);
    sscm_rel_buf(&b_gram, h_gram);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_wilcoxon(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_gid = NULL, *o_z = NULL;
    int K = 0, ref_group = -1, tie_correct = 1, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOiipiO", &view_obj, &o_gid, &K, &ref_group, &tie_correct, &nthreads, &o_z)) {
        return NULL;
    }
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    if (K <= 0 || ref_group >= K || ref_group < -1) {
        PyErr_SetString(PyExc_ValueError, "Invalid K or ref_group in wilcoxon");
        return NULL;
    }
    size_t M = (size_t)vo->V.n_out_rows, G_out = (size_t)vo->V.n_out_cols;

    Py_buffer b_gid, b_z;
    int h_gid = 0, h_z = 0;
    if (sscm_get_opt_ro_buf(o_gid, &b_gid, &h_gid, M * 4u, "group_id") != 0 ||
        sscm_get_opt_rw_buf(o_z, &b_z, &h_z, (size_t)K * G_out * 8u, "out_z") != 0) {
        goto done;
    }
    if (M > 0u && !h_gid) {
        PyErr_SetString(PyExc_ValueError, "group_id buffer required when n_out_rows > 0");
        goto done;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_wilcoxon(&vo->store->St, &vo->V,
                       h_gid ? (const int32_t *)b_gid.buf : NULL,
                       K, ref_group, tie_correct ? 1 : 0, nthreads,
                       (double *)b_z.buf);
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_gid, h_gid);
    sscm_rel_buf(&b_z, h_z);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

typedef struct {
    const sscm_store *St;
    const int64_t *rows;
    const uint64_t *dst_off;
    uint8_t *dst;
    int64_t n;
    int64_t block;
} sscm_pack_batch_ctx;

static void sscm_pack_batch_item(void *vctx, int64_t blk, sscm_scratch *Py_UNUSED(sc)) {
    const sscm_pack_batch_ctx *ctx = (const sscm_pack_batch_ctx *)vctx;
    const sscm_store *St = ctx->St;
    int64_t i0 = blk * ctx->block;
    int64_t i1 = i0 + ctx->block < ctx->n ? (i0 + ctx->block) : ctx->n;
    for (int64_t i = i0; i < i1; i++) {
        int64_t r = ctx->rows[i];
        int64_t sr = sscm_stored_of_row_at(St, r);
        uint64_t s0, s1;
        sscm_rbo_pair(St, sr, &s0, &s1);
        if (s1 > s0) {
            memcpy(ctx->dst + ctx->dst_off[i], St->data + s0, (size_t)(s1 - s0));
        }
    }
}

static PyObject *py_pack_batch_records(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *store_obj = NULL, *o_rows = NULL, *o_out = NULL, *o_rbo = NULL, *o_cnnz = NULL;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOi", &store_obj, &o_rows, &o_out, &o_rbo, &o_cnnz, &nthreads)) {
        return NULL;
    }
    CoreStoreObject *so = NULL;
    if (sscm_check_store(store_obj, &so) != 0) return NULL;
    const sscm_store *St = &so->St;
    if (St->L.tile_row_shift > 0u) {
        PyErr_SetString(PyExc_ValueError, "pack_batch_records requires tile_rows == 1; compact with tile_rows=1 first");
        return NULL;
    }
    const int64_t N = St->n_rows;

    Py_buffer b_rows, b_out, b_rbo, b_cnnz;
    int h_rows = 0, h_out = 0, h_rbo = 0, h_cnnz = 0;
    if (sscm_get_ro_buf(o_rows, &b_rows, 0u, "rows") != 0) goto done;
    h_rows = 1;
    if ((b_rows.len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "rows must be a C-contiguous int64 buffer");
        goto done;
    }
    size_t B = (size_t)(b_rows.len / 8);

    if (sscm_get_opt_rw_buf(o_rbo, &b_rbo, &h_rbo, (B + 1u) * 8u, "out_rbo") != 0 ||
        sscm_get_opt_rw_buf(o_cnnz, &b_cnnz, &h_cnnz, B * 4u, "out_cnnz") != 0) {
        goto done;
    }
    if (!h_rbo || (B > 0u && !h_cnnz)) {
        PyErr_SetString(PyExc_ValueError, "out_rbo and out_cnnz buffers are required");
        goto done;
    }
    if (PyObject_GetBuffer(o_out, &b_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) goto done;
    h_out = 1;

    const int64_t *rows = (const int64_t *)b_rows.buf;
    uint64_t *rbo = (uint64_t *)b_rbo.buf;
    uint32_t *cnnz = B > 0u ? (uint32_t *)b_cnnz.buf : NULL;
    uint64_t cur = 0ULL;
    rbo[0] = 0ULL;
    for (size_t i = 0; i < B; i++) {
        int64_t r = rows[i];
        if (r < 0 || r >= N) {
            PyErr_Format(PyExc_IndexError, "Row index %lld out of bounds for %lld rows", (long long)r, (long long)N);
            goto done;
        }
        int64_t sr = sscm_stored_of_row_at(St, r);
        uint64_t s0, s1;
        sscm_rbo_pair(St, sr, &s0, &s1);
        cur += (s1 - s0);
        rbo[i + 1u] = cur;
        cnnz[i] = sscm_cell_nnz_at(St, sr);
    }

    uint64_t aligned = (cur + 7ULL) & ~7ULL;
    uint64_t padded = aligned + 256ULL;
    if ((uint64_t)b_out.len < padded) {
        sscm_rel_buf(&b_rows, h_rows);
        sscm_rel_buf(&b_out, h_out);
        sscm_rel_buf(&b_rbo, h_rbo);
        sscm_rel_buf(&b_cnnz, h_cnnz);
        return PyLong_FromLongLong(-(long long)padded);
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    uint8_t *dst = (uint8_t *)b_out.buf;
    if (B > 0u && cur > 0ULL) {
        if (nthreads <= 1 || B < 256u || cur < (256ULL << 10)) {
            sscm_pack_batch_ctx ctx = {St, rows, rbo, dst, (int64_t)B, (int64_t)B};
            sscm_pack_batch_item(&ctx, 0, NULL);
        } else {
            int nt = nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads;
            int64_t block = ((int64_t)B + (int64_t)nt * 4 - 1) / ((int64_t)nt * 4);
            if (block < 64) block = 64;
            int64_t nblk = ((int64_t)B + block - 1) / block;
            sscm_pack_batch_ctx ctx = {St, rows, rbo, dst, (int64_t)B, block};
            sscm_scratch_spec spec = {0u, 0u};
            rc = sscm_parallel_for(nblk, nt, sscm_pack_batch_item, &ctx, &spec);
        }
    }
    memset(dst + cur, 0, (size_t)(padded - cur));
    SSCM_END_NOGIL(ts);

done:
    sscm_rel_buf(&b_rows, h_rows);
    sscm_rel_buf(&b_out, h_out);
    sscm_rel_buf(&b_rbo, h_rbo);
    sscm_rel_buf(&b_cnnz, h_cnnz);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromLongLong((long long)padded);
}

/* ---------------------------------------------------------------- 8. Module Definition & Initialization */

static PyMethodDef sscm_module_methods[] = {
    {"cpu_features", py_cpu_features, METH_NOARGS, "Return runtime CPU ISA feature flags and compiled backend name."},
    {"set_thread_budget", py_set_thread_budget, METH_VARARGS, "Set global worker thread pool concurrency budget."},
    {"pool_stats", py_pool_stats, METH_VARARGS, "Return (workers, active, peak, calls) thread pool stats."},
    {"pool_arena_bytes", py_pool_arena_bytes, METH_NOARGS, "Return total resident byte capacity across worker and spare thread-pool arenas."},
    {"bucket_rows_by_pipe", py_bucket_rows_by_pipe, METH_VARARGS, "O(n) counting-bucket row splitter by pipeline ID."},
    {"pack_u32", py_pack_u32, METH_VARARGS, "Pack uint32 array into FOR-256 bitstream."},
    {"unpack_u32", py_unpack_u32, METH_VARARGS, "Unpack FOR-256 bitstream into uint32 buffer."},
    {"encode_dict_f64", py_encode_dict_f64, METH_VARARGS, "Encode low-cardinality float64 vector into unified SSCMSV01 succinct buffer."},
    {"svec_validate", py_svec_validate, METH_VARARGS, "Validate SSCMSV01 buffer and return (n_rows, n_dict, mode)."},
    {"svec_to_f64", py_svec_to_f64, METH_VARARGS, "Materialize SSCMSV01 buffer into float64 array."},
    {"svec_at", py_svec_at, METH_VARARGS, "O(1) single-element float64 lookup in SSCMSV01 buffer."},
    {"svec_slice_contig", py_svec_slice_contig, METH_VARARGS, "Contiguous slice of SSCMSV01 buffer."},
    {"svec_gather", py_svec_gather, METH_VARARGS, "Random-access gather on SSCMSV01 buffer."},
    {"svec_wrap_codes", py_svec_wrap_codes, METH_VARARGS, "Re-encode or materialize uint16 codes + dict_bytes."},
    {"scan_csr_chunk", py_scan_csr_chunk, METH_VARARGS, "Validate CSR counts and accumulate per-cell/per-gene statistics."},
    {"encode_csr_payload", py_encode_csr_payload, METH_VARARGS, "Encode CSR rows into SSCM record payload bytes."},
    {"frame_data_chunks", py_frame_data_chunks, METH_VARARGS, "Frame payload chunk(s) into a padded SSCMDAT\\x01 stream."},
    {"build_aux", py_build_aux, METH_VARARGS, "Build complete SSCMAUX\\x01 metadata stream."},
    {"unpack_aux_sections", py_unpack_aux_sections, METH_VARARGS, "Validate and unpack SSCMAUX\\x01 sections for selective row reads."},
    {"shuffle_frame_rows", py_shuffle_frame_rows, METH_VARARGS, "Gather compressed rows in parallel into a framed SSCMDAT\\x01 stream."},
    {"scan_store_subset", py_scan_store_subset, METH_VARARGS, "Scan compressed Store subset for column stats and max_value."},
    {"transcode_rows", py_transcode_rows, METH_VARARGS, "Transcode compressed rows/cols directly into a new framed SSCMDAT\\x01 stream."},
    {"scan_raw", py_scan_raw, METH_VARARGS, "Single-pass raw store scanner for QC metrics and gene moments."},
    {"reduce", (PyCFunction)(void (*)(void))py_reduce, METH_VARARGS | METH_KEYWORDS, "Fused row/column sum, sumsq, nnz, min, and max over a CoreView."},
    {"reduce_u64", (PyCFunction)(void (*)(void))py_reduce_u64, METH_VARARGS | METH_KEYWORDS, "Exact uint64/uint32 reductions over an untransformed CoreView."},
    {"row_topn", py_row_topn, METH_VARARGS, "Top-N values per row (exact 64-bin L1 histogram on raw counts)."},
    {"group_reduce", py_group_reduce, METH_VARARGS, "Grouped per-column nnz, sum, and sumsq with automatic RAM cap."},
    {"matmul", py_matmul, METH_VARARGS, "SpMM / SpMV: Y = View @ D."},
    {"matmul_sparse", py_matmul_sparse, METH_VARARGS, "Sparse-RHS SpMM: Y_dense = View @ W_csr."},
    {"matmul_sparse_csr", py_matmul_sparse_csr, METH_VARARGS, "Sparse x Sparse SpGEMM: Y_csr = View @ M_csr."},
    {"rmatmul_sparse", py_rmatmul_sparse, METH_VARARGS, "Left Sparse SpMM: Y_dense = W_csr @ View."},
    {"rmatmul_sparse_csr", py_rmatmul_sparse_csr, METH_VARARGS, "Left Sparse x Sparse SpGEMM: Y_csr = W_csr @ View."},
    {"csr_morans_slab", py_csr_morans_slab, METH_VARARGS, "Multi-threaded centered spatial Moran's I slab kernel."},
    {"morans_i_sparse", py_morans_i_sparse, METH_VARARGS, "Multi-threaded Tile-Column sparse spatial Moran's I kernel."},
    {"rmatmul", py_rmatmul, METH_VARARGS, "Transposed SpMM / SpMV: Z = View.T @ U."},
    {"to_csr", py_to_csr, METH_VARARGS, "Unified single-pass canonical CSR materializer."},
    {"to_csr_indptr", py_to_csr_indptr, METH_VARARGS, "Compute exact CSR indptr for a CoreView."},
    {"to_csr_fill", py_to_csr_fill, METH_VARARGS, "Populate canonical sorted CSR indices and data."},
    {"pack_csr_tokens", py_pack_csr_tokens, METH_VARARGS, "Pack CSR batch arrays into padded [B, width] token arrays."},
    {"to_csc_indptr", py_to_csc_indptr, METH_VARARGS, "Compute exact CSC indptr for a CoreView."},
    {"to_csc_fill", py_to_csc_fill, METH_VARARGS, "Populate canonical sorted CSC indices and data."},
    {"to_dense", py_to_dense, METH_VARARGS, "Materialize dense row-major or col-major array."},
    {"dense_f32_shifted", py_dense_f32_shifted, METH_VARARGS, "Fused row-panel float32 materialization with shift and col_sum."},
    {"gram_csr", py_gram_csr, METH_VARARGS, "Accumulate symmetric CSR Gram matrix X.T @ X."},
    {"wilcoxon", py_wilcoxon, METH_VARARGS, "Exact tie-corrected Mann-Whitney-Wilcoxon z-scores (vs-rest & vs-ref)."},
    {"pack_batch_records", py_pack_batch_records, METH_VARARGS, "Zero-decode parallel gather of cell records into a preallocated host/pinned buffer."},
    {NULL, NULL, 0, NULL}
};

static int sscm_mod_exec(PyObject *m) {
    if (sscm_main_tid == 0) {
        sscm_main_tid = PyThread_get_thread_ident();
    }
    if (!SscmCorruptError) {
        SscmCorruptError = PyErr_NewException("sscm." SSCM_MOD_NAME ".CorruptFormatError", PyExc_ValueError, NULL);
        if (!SscmCorruptError) return -1;
    }
    if (!SscmBytesType) {
        SscmBytesType = PyType_FromSpec(&SscmBytes_spec);
        if (!SscmBytesType) return -1;
    }
    if (!FrameBuilderType) {
        FrameBuilderType = PyType_FromSpec(&FrameBuilder_spec);
        if (!FrameBuilderType) return -1;
    }
    if (!CoreStoreType) {
        CoreStoreType = PyType_FromSpec(&CoreStore_spec);
        if (!CoreStoreType) return -1;
    }
    if (!CoreViewType) {
        CoreViewType = PyType_FromSpec(&CoreView_spec);
        if (!CoreViewType) return -1;
    }

    if (PyModule_AddObjectRef(m, "CorruptFormatError", SscmCorruptError) < 0 ||
        PyModule_AddObjectRef(m, "SscmBytes", SscmBytesType) < 0 ||
        PyModule_AddObjectRef(m, "FrameBuilder", FrameBuilderType) < 0 ||
        PyModule_AddObjectRef(m, "CoreStore", CoreStoreType) < 0 ||
        PyModule_AddObjectRef(m, "CoreView", CoreViewType) < 0) {
        return -1;
    }

    #define MCONST(name, val) if (PyModule_AddIntConstant(m, name, (long)(val)) < 0) return -1
    MCONST("ABI_VERSION", SSCM_ABI_VERSION);
    MCONST("HEADER_BYTES", SSCM_HEADER_BYTES);
    MCONST("PAD_BYTES", SSCM_PAD);
    MCONST("MAX_TILE_COLS", SSCM_MAX_TILE_COLS);
    MCONST("MAX_K", SSCM_MAX_K);
    MCONST("ABSEF_GUARD_NUM", SSCM_ABSEF_GUARD_NUM);
    MCONST("ABSEF_GUARD_DEN", SSCM_ABSEF_GUARD_DEN);
    MCONST("MAX_OPS", SSCM_MAX_OPS);
    MCONST("MAX_TILE_ROW_SHIFT", SSCM_MAX_TILE_ROW_SHIFT);
    MCONST("MAX_TILE_ROWS", SSCM_MAX_TILE_ROWS);
    MCONST("FLAG_ROW_TILES", SSCM_FLAG_ROW_TILES);

    MCONST("IN_I32", SSCM_IN_I32);
    MCONST("IN_U32", SSCM_IN_U32);
    MCONST("IN_I64", SSCM_IN_I64);
    MCONST("IN_U64", SSCM_IN_U64);
    MCONST("IN_F32", SSCM_IN_F32);
    MCONST("IN_F64", SSCM_IN_F64);
    MCONST("IN_I16", SSCM_IN_I16);
    MCONST("IN_U16", SSCM_IN_U16);
    MCONST("IN_I8", SSCM_IN_I8);
    MCONST("IN_U8", SSCM_IN_U8);
    MCONST("IN_BOOL", SSCM_IN_BOOL);

    MCONST("OK_F64", SSCM_OK_F64);
    MCONST("OK_F32", SSCM_OK_F32);
    MCONST("OK_I64", SSCM_OK_I64);
    MCONST("OK_U64", SSCM_OK_U64);
    MCONST("OK_I32", SSCM_OK_I32);
    MCONST("OK_U32", SSCM_OK_U32);
    MCONST("OK_BOOL", SSCM_OK_BOOL);

    MCONST("VT_F64", SSCM_VT_F64);
    MCONST("VT_F32", SSCM_VT_F32);
    MCONST("VT_INT", SSCM_VT_INT);
    MCONST("VT_BOOL", SSCM_VT_BOOL);

    MCONST("OP_ROWMUL", SSCM_OP_ROWMUL);
    MCONST("OP_COLMUL", SSCM_OP_COLMUL);
    MCONST("OP_MUL", SSCM_OP_MUL);
    MCONST("OP_LOG1P", SSCM_OP_LOG1P);
    MCONST("OP_EXPM1", SSCM_OP_EXPM1);
    MCONST("OP_SQRT", SSCM_OP_SQRT);
    MCONST("OP_ASINH", SSCM_OP_ASINH);
    MCONST("OP_POW", SSCM_OP_POW);
    MCONST("OP_CLIP", SSCM_OP_CLIP);
    MCONST("OP_GT", SSCM_OP_GT);
    MCONST("OP_ABS", SSCM_OP_ABS);
    MCONST("OP_SIGN", SSCM_OP_SIGN);
    MCONST("OP_FLOOR", SSCM_OP_FLOOR);
    MCONST("OP_CEIL", SSCM_OP_CEIL);
    MCONST("OP_RINT", SSCM_OP_RINT);
    MCONST("OP_TRUNC", SSCM_OP_TRUNC);
    MCONST("OP_BOOL", SSCM_OP_BOOL);
    MCONST("OP_INT_CAST", SSCM_OP_INT_CAST);

    MCONST("EVAL_RAW", SSCM_EVAL_RAW);
    MCONST("EVAL_LUT16", SSCM_EVAL_LUT16);
    MCONST("EVAL_INLINE", SSCM_EVAL_INLINE);
    #undef MCONST

    return 0;
}

static PyModuleDef_Slot sscm_module_slots[] = {
    {Py_mod_exec, (void *)sscm_mod_exec},
#ifdef Py_MOD_GIL_NOT_USED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

static struct PyModuleDef sscm_module_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "sscm." SSCM_MOD_NAME,
    .m_doc = "SSCM v1.0 C11 compressed sparse count codec & compute runtime.",
    .m_size = 0,
    .m_methods = sscm_module_methods,
    .m_slots = sscm_module_slots,
};

EXPORT PyMODINIT_FUNC SSCM_INIT_FN(void) {
    return PyModuleDef_Init(&sscm_module_def);
}

#endif /* SSCM_MODULE_C */
