/* module.c: Python 3.11+ Stable ABI (`Py_LIMITED_API = 0x030B0000`) C extension bindings
   and public `PyCapsule` row-cursor C-API (`c_api.h`) for `sscm._sscm*`. */
#ifndef SSCM_MODULE_C
#define SSCM_MODULE_C

/* `<Python.h>` is included at the very top of the unity translation unit before system headers. */
#include "c_api.h"

#ifndef SSCM_MOD_NAME
#define SSCM_MOD_NAME "_sscm"
#endif
#ifndef SSCM_INIT_FN
#define SSCM_INIT_FN PyInit__sscm
#endif

static unsigned long sscm_main_tid = 0;
static PyObject *SscmCorruptError = NULL;
static PyObject *SscmUnsupportedVersionError = NULL;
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
    if (rc == SSCM_EVERSION) {
        PyErr_SetString(SscmUnsupportedVersionError ? SscmUnsupportedVersionError : PyExc_ValueError,
                        detail ? detail : "Unsupported SSCM stream version");
        return NULL;
    }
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

/* ---------------------------------------------------------------- Checked Sizes, Alignment, & `sscm_buf_scope` */

static inline int sscm_checked_mul_sz(size_t a, size_t b, size_t *out) {
#if SSCM_MSVC
    if (a != 0u && b > (~(size_t)0) / a) {
        PyErr_SetString(PyExc_OverflowError, "Buffer size multiplication overflow");
        return -1;
    }
    *out = a * b;
    return 0;
#else
    if (__builtin_mul_overflow(a, b, out)) {
        PyErr_SetString(PyExc_OverflowError, "Buffer size multiplication overflow");
        return -1;
    }
    return 0;
#endif
}

static inline int sscm_checked_mul3_sz(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    if (sscm_checked_mul_sz(a, b, &ab) != 0) return -1;
    return sscm_checked_mul_sz(ab, c, out);
}

static inline int sscm_checked_add1_mul_sz(size_t n, size_t esz, size_t *out) {
    if (n == ~(size_t)0) {
        PyErr_SetString(PyExc_OverflowError, "Buffer size addition overflow");
        return -1;
    }
    return sscm_checked_mul_sz(n + 1u, esz, out);
}

static inline int sscm_checked_mat_bytes(int64_t rows, int64_t cols, int64_t ld, size_t esz, size_t *out) {
    if (rows <= 0 || cols <= 0) {
        *out = 0u;
        return 0;
    }
    size_t row_off = 0u;
    if (sscm_checked_mul_sz((size_t)(rows - 1), (size_t)ld, &row_off) != 0) return -1;
    if (row_off > (~(size_t)0) - (size_t)cols) {
        PyErr_SetString(PyExc_OverflowError, "Matrix buffer size overflow");
        return -1;
    }
    return sscm_checked_mul_sz(row_off + (size_t)cols, esz, out);
}

static inline int sscm_check_buf_align(Py_buffer *view, size_t align, const char *name) {
    if (view->len > 0 && align > 1u && (((uintptr_t)view->buf & (align - 1u)) != 0u)) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Buffer '%s' is not %zu-byte aligned", name, align);
        return -1;
    }
    return 0;
}

static int sscm_get_ro_buf(PyObject *obj, Py_buffer *view, size_t min_bytes, size_t align, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) return -1;
    if ((size_t)view->len < min_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Buffer '%s' is smaller than required (%zu bytes)", name, min_bytes);
        return -1;
    }
    return sscm_check_buf_align(view, align, name);
}

static int sscm_get_rw_min_buf(PyObject *obj, Py_buffer *view, size_t min_bytes, size_t align, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE) != 0) return -1;
    if ((size_t)view->len < min_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(PyExc_ValueError, "Writable buffer '%s' is smaller than required (%zu bytes)", name, min_bytes);
        return -1;
    }
    return sscm_check_buf_align(view, align, name);
}

static int sscm_get_matrix_buf(
    PyObject *obj, Py_buffer *view, int writable,
    int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    if (rows <= 0 || cols <= 0) {
        return writable ? sscm_get_rw_min_buf(obj, view, 0u, esz, name)
                        : sscm_get_ro_buf(obj, view, 0u, esz, name);
    }
    size_t row_stride = 0u, min_bytes = 0u;
    if (sscm_checked_mul_sz((size_t)ld, esz, &row_stride) != 0 ||
        sscm_checked_mat_bytes(rows, cols, ld, esz, &min_bytes) != 0) {
        return -1;
    }
    int strided_flags = PyBUF_STRIDES | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, strided_flags) == 0) {
        if (view->ndim == 2 && (size_t)view->itemsize == esz && view->shape && view->strides) {
            if (view->shape[0] >= (Py_ssize_t)rows && view->shape[1] >= (Py_ssize_t)cols &&
                (cols == 1 || view->strides[1] == (Py_ssize_t)esz) &&
                (rows == 1 || view->strides[0] == (Py_ssize_t)row_stride)) {
                return sscm_check_buf_align(view, esz, name);
            }
            PyBuffer_Release(view);
            memset(view, 0, sizeof(*view));
            PyErr_Format(PyExc_ValueError, "Matrix buffer '%s' has incompatible 2D shape or strides", name);
            return -1;
        }
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
    } else {
        if (writable && PyErr_ExceptionMatches(PyExc_BufferError)) {
            /* Exporter may reject PyBUF_STRIDES or PyBUF_WRITABLE; let PyBUF_WRITABLE set canonical error if read-only */
        }
        PyErr_Clear();
    }
    return writable ? sscm_get_rw_min_buf(obj, view, min_bytes, esz, name)
                    : sscm_get_ro_buf(obj, view, min_bytes, esz, name);
}

static int sscm_get_matrix_ro_buf(
    PyObject *obj, Py_buffer *view, int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    return sscm_get_matrix_buf(obj, view, 0, rows, cols, ld, esz, name);
}

static int sscm_get_matrix_rw_buf(
    PyObject *obj, Py_buffer *view, int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    return sscm_get_matrix_buf(obj, view, 1, rows, cols, ld, esz, name);
}

static int sscm_get_opt_ro_buf(
    PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, size_t align, const char *name
) {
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
    if (sscm_check_buf_align(view, align, name) != 0) return -1;
    *has_out = 1;
    return 0;
}

static int sscm_get_opt_rw_buf(
    PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, size_t align, const char *name
) {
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
    if (sscm_check_buf_align(view, align, name) != 0) return -1;
    *has_out = 1;
    return 0;
}

static void sscm_rel_buf(Py_buffer *view, int has) {
    if (has) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
    }
}

#define SSCM_SCOPE_MAX_BUFS 12

typedef struct {
    Py_buffer bufs[SSCM_SCOPE_MAX_BUFS];
    uint16_t mask;
    uint8_t n;
} sscm_buf_scope;

static uint64_t sscm_empty_aligned_word = 0ULL;

static inline void sscm_scope_init(sscm_buf_scope *sc) {
    sc->mask = 0u;
    sc->n = 0u;
}

static inline void sscm_scope_release(sscm_buf_scope *sc) {
    for (uint8_t i = 0; i < sc->n; i++) {
        if ((sc->mask >> i) & 1u) PyBuffer_Release(&sc->bufs[i]);
    }
    sc->mask = 0u;
    sc->n = 0u;
}

static Py_buffer *sscm_scope_ro(
    sscm_buf_scope *sc, PyObject *obj, size_t min_bytes, size_t align, const char *name
) {
    if (sc->n >= SSCM_SCOPE_MAX_BUFS) {
        PyErr_SetString(PyExc_RuntimeError, "sscm_buf_scope capacity exceeded");
        return NULL;
    }
    Py_buffer *v = &sc->bufs[sc->n];
    memset(v, 0, sizeof(*v));
    if (sscm_get_ro_buf(obj, v, min_bytes, align, name) != 0) return NULL;
    sc->mask |= (uint16_t)(1u << sc->n);
    sc->n++;
    return v;
}

static int sscm_scope_opt_ro(
    sscm_buf_scope *sc, PyObject *obj, size_t expected_bytes, size_t align, const char *name, const void **out_ptr
) {
    *out_ptr = NULL;
    if (obj == NULL || obj == Py_None) return 0;
    if (sc->n >= SSCM_SCOPE_MAX_BUFS) {
        PyErr_SetString(PyExc_RuntimeError, "sscm_buf_scope capacity exceeded");
        return -1;
    }
    int has = 0;
    Py_buffer *v = &sc->bufs[sc->n];
    if (sscm_get_opt_ro_buf(obj, v, &has, expected_bytes, align, name) != 0) return -1;
    if (has) {
        sc->mask |= (uint16_t)(1u << sc->n);
        sc->n++;
        *out_ptr = v->buf ? v->buf : (const void *)&sscm_empty_aligned_word;
    }
    return 0;
}

static int sscm_scope_opt_rw(
    sscm_buf_scope *sc, PyObject *obj, size_t expected_bytes, size_t align, const char *name, void **out_ptr
) {
    *out_ptr = NULL;
    if (obj == NULL || obj == Py_None) return 0;
    if (sc->n >= SSCM_SCOPE_MAX_BUFS) {
        PyErr_SetString(PyExc_RuntimeError, "sscm_buf_scope capacity exceeded");
        return -1;
    }
    int has = 0;
    Py_buffer *v = &sc->bufs[sc->n];
    if (sscm_get_opt_rw_buf(obj, v, &has, expected_bytes, align, name) != 0) return -1;
    if (has) {
        sc->mask |= (uint16_t)(1u << sc->n);
        sc->n++;
        *out_ptr = v->buf ? v->buf : (void *)&sscm_empty_aligned_word;
    }
    return 0;
}

static Py_buffer *sscm_scope_matrix_ro(
    sscm_buf_scope *sc, PyObject *obj, int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    if (sc->n >= SSCM_SCOPE_MAX_BUFS) {
        PyErr_SetString(PyExc_RuntimeError, "sscm_buf_scope capacity exceeded");
        return NULL;
    }
    Py_buffer *v = &sc->bufs[sc->n];
    memset(v, 0, sizeof(*v));
    if (sscm_get_matrix_ro_buf(obj, v, rows, cols, ld, esz, name) != 0) return NULL;
    sc->mask |= (uint16_t)(1u << sc->n);
    sc->n++;
    return v;
}

static Py_buffer *sscm_scope_matrix_rw(
    sscm_buf_scope *sc, PyObject *obj, int64_t rows, int64_t cols, int64_t ld, size_t esz, const char *name
) {
    if (sc->n >= SSCM_SCOPE_MAX_BUFS) {
        PyErr_SetString(PyExc_RuntimeError, "sscm_buf_scope capacity exceeded");
        return NULL;
    }
    Py_buffer *v = &sc->bufs[sc->n];
    memset(v, 0, sizeof(*v));
    if (sscm_get_matrix_rw_buf(obj, v, rows, cols, ld, esz, name) != 0) return NULL;
    sc->mask |= (uint16_t)(1u << sc->n);
    sc->n++;
    return v;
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
    static const Py_ssize_t s_one = 1;
    view->obj = exporter;
    Py_INCREF(exporter);
    view->buf = cb->ptr ? (void *)cb->ptr : (void *)&empty_byte;
    view->len = cb->len;
    view->readonly = cb->writable ? 0 : 1;
    view->itemsize = 1;
    view->format = (flags & PyBUF_FORMAT) ? fmt_B : NULL;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? &cb->len : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? (Py_ssize_t *)&s_one : NULL;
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

typedef struct {
    atomic_i32 refs;
    uint64_t key_hash;
    int64_t n_out_cols;
    uint8_t is_full_cols;
    uint8_t has_dup_cols;
    uint8_t is_monotone_cols;
    uint64_t want_mask;
    uint8_t tile_col_all[SSCM_MAX_GRID_COLS];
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
    const int32_t G = St->L.n_cols;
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
                    sscm_sos_iter_free(&it);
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
            sscm_sos_iter_free(&it);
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
    PyObject *pinned_data_obj;
    Py_buffer pinned_buf;
    int has_pinned_buf;
    uint8_t *owned_data;
    size_t owned_data_cap;
    size_t framed_data_len;
    PyObject *pinned_aux_obj;
    Py_buffer pinned_aux_buf;
    int has_pinned_aux_buf;
    uint8_t *owned_aux;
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

/* Unified 3-tier stream pinner (`SscmBytes` zero-copy -> padded caller buffer zero-copy -> aligned malloc + 64B zero tail) */
static int sscm_pin_padded_stream(
    PyObject *obj, long long logical_ll, int parse_hdr_payload, uintptr_t align_mask, const char *name,
    PyObject **out_pinned_obj, Py_buffer *out_pinned_buf, int *out_has_buf,
    uint8_t **out_owned, size_t *out_owned_cap, size_t *out_framed_len,
    const uint8_t **out_ptr, size_t *out_cap
) {
    if (logical_ll >= 0 && logical_ll < SSCM_HEADER_BYTES) {
        (void)sscm_raise_rc(SSCM_ECORRUPT, "SSCM stream shorter than 64-byte header");
        return -1;
    }

    if (Py_TYPE(obj) == (PyTypeObject *)SscmBytesType) {
        SscmBytesObject *cb = (SscmBytesObject *)obj;
        size_t lim = (logical_ll >= 0) ? (size_t)logical_ll : (size_t)cb->len;
        if ((size_t)cb->len < lim || lim < SSCM_HEADER_BYTES) {
            (void)sscm_raise_rc(SSCM_ECORRUPT, "SSCM stream shorter than expected length");
            return -1;
        }
        size_t logical = lim;
        if (parse_hdr_payload) {
            uint64_t pay = load_u64_le(cb->ptr + 40u);
            if (pay > lim - SSCM_HEADER_BYTES || (logical_ll >= 0 && SSCM_HEADER_BYTES + (size_t)pay != lim)) {
                (void)sscm_raise_rc(SSCM_ECORRUPT, "SSCM stream truncated before payload_bytes");
                return -1;
            }
            logical = SSCM_HEADER_BYTES + (size_t)pay;
        }
        if (cb->has_pad && (((uintptr_t)cb->ptr) & align_mask) == 0u &&
            (size_t)cb->alloc_len >= logical + SSCM_PAD &&
            (!parse_hdr_payload || (size_t)cb->len == logical)) {
            Py_INCREF(obj);
            *out_pinned_obj = obj;
            *out_framed_len = logical;
            *out_ptr = cb->ptr;
            *out_cap = (size_t)cb->alloc_len;
            return 0;
        }
    }

    Py_buffer v;
    if (sscm_get_ro_buf(obj, &v, 0u, 1u, name) != 0) return -1;
    size_t lim = (logical_ll >= 0) ? (size_t)logical_ll : (size_t)v.len;
    if ((size_t)v.len < lim || lim < SSCM_HEADER_BYTES) {
        PyBuffer_Release(&v);
        (void)sscm_raise_rc(SSCM_ECORRUPT, "SSCM stream shorter than expected length");
        return -1;
    }
    size_t logical = lim;
    if (parse_hdr_payload) {
        uint64_t pay = load_u64_le((const uint8_t *)v.buf + 40u);
        if (pay > lim - SSCM_HEADER_BYTES || (logical_ll >= 0 && SSCM_HEADER_BYTES + (size_t)pay != lim)) {
            PyBuffer_Release(&v);
            (void)sscm_raise_rc(SSCM_ECORRUPT, "SSCM stream truncated before payload_bytes");
            return -1;
        }
        logical = SSCM_HEADER_BYTES + (size_t)pay;
    }
    *out_framed_len = logical;

    int tail_zero = 0;
    if ((((uintptr_t)v.buf) & align_mask) == 0u && (size_t)v.len >= logical + SSCM_PAD) {
        const uint8_t *t = (const uint8_t *)v.buf + logical;
        tail_zero = 1;
        for (size_t k = 0; k < SSCM_PAD; k++) {
            if (t[k] != 0u) { tail_zero = 0; break; }
        }
    }
    if (tail_zero) {
        *out_pinned_buf = v;
        *out_has_buf = 1;
        *out_ptr = (const uint8_t *)v.buf;
        *out_cap = (size_t)v.len;
        return 0;
    }

    if (logical > (~(size_t)0) - SSCM_PAD) {
        PyBuffer_Release(&v);
        PyErr_NoMemory();
        return -1;
    }
    size_t cap = logical + SSCM_PAD;
    uint8_t *copy = (uint8_t *)malloc(cap);
    if (!copy) {
        PyBuffer_Release(&v);
        PyErr_NoMemory();
        return -1;
    }
    memcpy(copy, v.buf, logical);
    memset(copy + logical, 0, SSCM_PAD);
    PyBuffer_Release(&v);
    *out_owned = copy;
    *out_owned_cap = cap;
    *out_ptr = copy;
    *out_cap = cap;
    return 0;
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

    allocfunc tp_alloc = (allocfunc)PyType_GetSlot(subtype, Py_tp_alloc);
    CoreStoreObject *so = (CoreStoreObject *)tp_alloc(subtype, 0);
    if (!so) return NULL;
    mutex_init(&so->col_mu);
    so->has_col_mu = 1;

    const uint8_t *data_ptr = NULL, *aux_ptr = NULL;
    size_t data_cap = 0u, aux_cap = 0u;
    if (sscm_pin_padded_stream(data_obj, data_logical_ll, 0, 0u, "data_buf",
                               &so->pinned_data_obj, &so->pinned_buf, &so->has_pinned_buf,
                               &so->owned_data, &so->owned_data_cap, &so->framed_data_len,
                               &data_ptr, &data_cap) != 0 ||
        sscm_pin_padded_stream(aux_obj, aux_logical_ll, 1, 7u, "aux_buf",
                               &so->pinned_aux_obj, &so->pinned_aux_buf, &so->has_pinned_aux_buf,
                               &so->owned_aux, &so->owned_aux_cap, &so->framed_aux_len,
                               &aux_ptr, &aux_cap) != 0) {
        Py_DECREF(so);
        return NULL;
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

    PyObject *col_cuts = PyTuple_New(L->grid_cols + 1);
    PyObject *wm = PyTuple_New(L->grid_cols);
    PyObject *wl = PyTuple_New(L->grid_cols);
    if (!col_cuts || !wm || !wl) {
        Py_XDECREF(col_cuts); Py_XDECREF(wm); Py_XDECREF(wl); Py_DECREF(d);
        return NULL;
    }
    for (int i = 0; i <= L->grid_cols; i++) PyTuple_SetItem(col_cuts, i, PyLong_FromLong(L->col_cuts[i]));
    for (int s = 0; s < L->grid_cols; s++) {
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
    SET_LL("grid_cols", L->grid_cols);
    SET_ULL("max_value", L->max_value);
    SET_LL("col_nnz_exact", L->col_nnz_exact);
    SET_LL("has_row_order", L->has_row_order);
    SET_ULL("max_tile_cap", St->max_tile_cap);
    SET_ULL("max_grid_row_nnz", St->max_grid_row_nnz);
    SET_LL("tile_height", 1 << L->tile_height_shift);
    SET_LL("tile_height_shift", L->tile_height_shift);
    SET_LL("grid_rows", St->grid_rows);
    SET_ULL("aux_bytes", so->framed_aux_len);
    SET_ULL("c_heap_bytes", so->owned_data_cap + so->owned_aux_cap + so->ow.heap_bytes);
    SET_LL("sos_mode", St->sos_sec.mode);

    #undef SET_LL
    #undef SET_ULL

    if (PyDict_SetItemString(d, "col_cuts", col_cuts) < 0 ||
        PyDict_SetItemString(d, "wm", wm) < 0 ||
        PyDict_SetItemString(d, "wl", wl) < 0) {
        goto fail;
    }
    Py_DECREF(col_cuts);
    Py_DECREF(wm);
    Py_DECREF(wl);
    return d;

fail:
    Py_XDECREF(col_cuts);
    Py_XDECREF(wm);
    Py_XDECREF(wl);
    Py_DECREF(d);
    return NULL;
}

static PyObject *sscm_unpack_store_metadata(
    const sscm_store *St,
    PyObject *o_rbo, PyObject *o_cnnz, PyObject *o_ctot, PyObject *o_gnnz,
    PyObject *o_src, PyObject *o_st, PyObject *o_ros, PyObject *o_sor,
    int allow_logical_tr_stats, int nthreads
) {
    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer b_cnnz_var, b_ctot_var;
    memset(&b_cnnz_var, 0, sizeof(b_cnnz_var));
    memset(&b_ctot_var, 0, sizeof(b_ctot_var));
    int h_cnnz_var = 0, h_ctot_var = 0;
    int want_log_cnnz = 0, want_log_ctot = 0;
    int rc = SSCM_OK;
    size_t N = (size_t)St->n_rows, Np = (size_t)St->grid_rows, G = (size_t)St->n_cols;
    size_t rbo_sz = 0u, np4 = 0u, np8 = 0u, n4 = 0u, n8 = 0u, g4 = 0u, g8 = 0u;
    if (sscm_checked_add1_mul_sz(Np, 8u, &rbo_sz) != 0 ||
        sscm_checked_mul_sz(Np, 4u, &np4) != 0 ||
        sscm_checked_mul_sz(Np, 8u, &np8) != 0 ||
        sscm_checked_mul_sz(N, 4u, &n4) != 0 ||
        sscm_checked_mul_sz(N, 8u, &n8) != 0 ||
        sscm_checked_mul_sz(G, 4u, &g4) != 0 ||
        sscm_checked_mul_sz(G, 8u, &g8) != 0) {
        return NULL;
    }

    uint64_t *p_rbo = NULL, *p_ctot = NULL, *p_gnnz = NULL, *p_ros = NULL;
    uint32_t *p_cnnz = NULL;
    int32_t *p_src = NULL, *p_st = NULL;
    int64_t *p_sor = NULL;

    if (sscm_scope_opt_rw(&sc, o_rbo, rbo_sz, 8u, "grid_row_byte_off", (void **)&p_rbo) != 0) goto done;
    if (!St->L.tile_height_shift || !allow_logical_tr_stats) {
        if (sscm_scope_opt_rw(&sc, o_cnnz, np4, 4u, "grid_row_nnz", (void **)&p_cnnz) != 0 ||
            sscm_scope_opt_rw(&sc, o_ctot, np8, 8u, "grid_row_sum", (void **)&p_ctot) != 0) {
            goto done;
        }
    } else {
        if (o_cnnz != NULL && o_cnnz != Py_None) {
            if (PyObject_GetBuffer(o_cnnz, &b_cnnz_var, PyBUF_WRITABLE) != 0) goto done;
            if (sscm_check_buf_align(&b_cnnz_var, 4u, "grid_row_nnz") != 0) goto done;
            h_cnnz_var = 1;
            if ((size_t)b_cnnz_var.len == np4) want_log_cnnz = 0;
            else if ((size_t)b_cnnz_var.len == n4) want_log_cnnz = 1;
            else {
                PyErr_Format(PyExc_ValueError, "Writable buffer 'grid_row_nnz' byte length (%zd) != expected (%zu or %zu)",
                             b_cnnz_var.len, n4, np4);
                goto done;
            }
            p_cnnz = (uint32_t *)(b_cnnz_var.buf ? b_cnnz_var.buf : &sscm_empty_aligned_word);
        }
        if (o_ctot != NULL && o_ctot != Py_None) {
            if (PyObject_GetBuffer(o_ctot, &b_ctot_var, PyBUF_WRITABLE) != 0) goto done;
            if (sscm_check_buf_align(&b_ctot_var, 8u, "grid_row_sum") != 0) goto done;
            h_ctot_var = 1;
            if ((size_t)b_ctot_var.len == np8) want_log_ctot = 0;
            else if ((size_t)b_ctot_var.len == n8) want_log_ctot = 1;
            else {
                PyErr_Format(PyExc_ValueError, "Writable buffer 'grid_row_sum' byte length (%zd) != expected (%zu or %zu)",
                             b_ctot_var.len, n8, np8);
                goto done;
            }
            p_ctot = (uint64_t *)(b_ctot_var.buf ? b_ctot_var.buf : &sscm_empty_aligned_word);
        }
    }
    if (sscm_scope_opt_rw(&sc, o_gnnz, g8, 8u, "col_nnz_st", (void **)&p_gnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_src, g4, 4u, "src_of_stored", (void **)&p_src) != 0 ||
        sscm_scope_opt_rw(&sc, o_st, g4, 4u, "stored_of_src", (void **)&p_st) != 0 ||
        sscm_scope_opt_rw(&sc, o_ros, n8, 8u, "row_of_stored", (void **)&p_ros) != 0 ||
        sscm_scope_opt_rw(&sc, o_sor, n8, 8u, "stored_of_row", (void **)&p_sor) != 0) {
        goto done;
    }

    if (p_rbo) sscm_rbo_unpack_all(St, p_rbo);
    if (p_cnnz && !want_log_cnnz && Np > 0u) sscm_pfor64_unpack_u32(&St->gr_nnz_pfor, p_cnnz);
    if (p_ctot && !want_log_ctot && Np > 0u) {
        sscm_pfor64_unpack_u64(&St->gr_exc_pfor, p_ctot);
        if (p_cnnz && !want_log_cnnz) {
            for (size_t r = 0; r < Np; r++) p_ctot[r] += (uint64_t)p_cnnz[r];
        } else {
            for (size_t r = 0; r < Np; r++) p_ctot[r] += (uint64_t)sscm_grid_row_nnz_at(St, (int64_t)r);
        }
    }
    if (want_log_cnnz || want_log_ctot) {
        SSCM_BEGIN_NOGIL(ts);
        rc = sscm_fill_row_stats_tr(St, nthreads,
                                    want_log_cnnz ? p_cnnz : NULL,
                                    want_log_ctot ? p_ctot : NULL);
        SSCM_END_NOGIL(ts);
        if (rc != SSCM_OK) goto done;
    }
    if (p_gnnz && G > 0u) sscm_pfor64_unpack_u64(&St->col_nnz_pfor, p_gnnz);
    if ((p_src || p_st) && G > 0u) {
        if (p_src) {
            sscm_sos_decode_range(St, (int32_t)G, nthreads, p_src);
            if (p_st) {
                for (size_t sid = 0; sid < G; sid++) p_st[p_src[sid]] = (int32_t)sid;
            }
        } else {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, (int32_t)G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) p_st[chunk[i]] = sid0 + i;
            }
            sscm_sos_iter_free(&it);
        }
    }
    if (p_ros && N > 0u) {
        if (St->L.has_row_order) sscm_pfor64_unpack_u64(&St->rord_pfor, p_ros);
        else for (size_t i = 0; i < N; i++) ((int64_t *)p_ros)[i] = (int64_t)i;
    }
    if (p_sor && N > 0u) {
        if (St->stored_of_row_u32) {
            for (size_t i = 0; i < N; i++) p_sor[i] = (int64_t)St->stored_of_row_u32[i];
        } else if (St->stored_of_row_i64) {
            memcpy(p_sor, St->stored_of_row_i64, n8);
        } else {
            for (size_t i = 0; i < N; i++) p_sor[i] = (int64_t)i;
        }
    }

done:
    sscm_rel_buf(&b_cnnz_var, h_cnnz_var);
    sscm_rel_buf(&b_ctot_var, h_ctot_var);
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *CoreStore_fill_metadata(PyObject *self, PyObject *args) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    PyObject *o_rbo = Py_None, *o_cnnz = Py_None, *o_ctot = Py_None;
    PyObject *o_gnnz = Py_None, *o_src = Py_None, *o_st = Py_None;
    PyObject *o_ros = Py_None, *o_sor = Py_None;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOOO|i",
                          &o_rbo, &o_cnnz, &o_ctot, &o_gnnz, &o_src, &o_st, &o_ros, &o_sor, &nthreads)) {
        return NULL;
    }
    return sscm_unpack_store_metadata(&so->St, o_rbo, o_cnnz, o_ctot, o_gnnz, o_src, o_st, o_ros, o_sor, 1, nthreads);
}

static PyObject *CoreStore_validate(PyObject *self, PyObject *args) {
    CoreStoreObject *so = (CoreStoreObject *)self;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "|i", &nthreads)) return NULL;
    int64_t bad_row = -1;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_validate_grid_rows(&so->St, nthreads, &bad_row);
    SSCM_END_NOGIL(ts);
    if (rc != SSCM_OK) {
        if (rc == SSCM_ECORRUPT && bad_row >= 0) {
            PyErr_Format(SscmCorruptError, "Corrupt grid-row chunk bitstream at grid row %lld", (long long)bad_row);
            return NULL;
        }
        return sscm_raise_rc(rc, NULL);
    }
    Py_RETURN_NONE;
}

static PyMethodDef CoreStore_methods[] = {
    {"info", CoreStore_info, METH_NOARGS, "Return layout and summary dictionary."},
    {"fill_metadata", CoreStore_fill_metadata, METH_VARARGS, "Copy requested metadata arrays into writable buffers."},
    {"validate", CoreStore_validate, METH_VARARGS, "Parallel deep bitstream verification of all grid-row chunks."},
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
    double *owned_col_w1;
    double *owned_c_post_st;
    Py_buffer **pinned_bufs; /* heap-allocated `Py_buffer *` nodes so `realloc` never moves active `Py_buffer` structs */
    int32_t n_pinned_bufs;
    int32_t cap_pinned_bufs;
} CoreViewObject;

static int CoreView_pin_buf(CoreViewObject *vo, Py_buffer *src) {
    Py_buffer *node = (Py_buffer *)malloc(sizeof(Py_buffer));
    if (!node) {
        PyErr_NoMemory();
        return -1;
    }
    if (vo->n_pinned_bufs == vo->cap_pinned_bufs) {
        int32_t new_cap = vo->cap_pinned_bufs ? (vo->cap_pinned_bufs * 2) : 8;
        Py_buffer **nb = (Py_buffer **)realloc(vo->pinned_bufs, sizeof(Py_buffer *) * (size_t)new_cap);
        if (!nb) {
            free(node);
            PyErr_NoMemory();
            return -1;
        }
        vo->pinned_bufs = nb;
        vo->cap_pinned_bufs = new_cap;
    }
    *node = *src;
    vo->pinned_bufs[vo->n_pinned_bufs++] = node;
    memset(src, 0, sizeof(*src));
    return 0;
}

static int CoreView_parse_row_vec(
    CoreViewObject *vo, PyObject *obj, int64_t N_out, sscm_svec *sv_slot, double **aligned_dict_slot,
    const double **out_ptr, const void **out_codes, uint8_t *out_kind, uint32_t *out_dict_len, const char *name
) {
    static const double zero_f64 = 0.0;
    if (out_dict_len) *out_dict_len = 0u;

    size_t n_out_8 = 0u;
    if (sscm_checked_mul_sz((size_t)N_out, 8u, &n_out_8) != 0) return -1;

    if (PyTuple_Check(obj) && (PyTuple_Size(obj) == 1 || PyTuple_Size(obj) == 4)) {
        Py_ssize_t tsz = PyTuple_Size(obj);
        PyObject *blob_obj = PyTuple_GetItem(obj, 0);
        PyObject *dict_obj = (tsz == 4) ? PyTuple_GetItem(obj, 1) : Py_None;
        PyObject *roff_obj = (tsz == 4) ? PyTuple_GetItem(obj, 2) : NULL;
        PyObject *ridx_obj = (tsz == 4) ? PyTuple_GetItem(obj, 3) : Py_None;

        Py_buffer bb;
        if (sscm_get_ro_buf(blob_obj, &bb, 136u, 1u, "svec_blob") != 0) return -1;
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
                if (sscm_get_opt_ro_buf(ridx_obj, &bri, &hri, n_out_8, 8u, "svec_row_idx") != 0) {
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
            if (sscm_get_opt_ro_buf(dict_obj, &bdv, &hdv, (size_t)sv_slot->n_dict * 8u, 1u, "svec_dict_vals") != 0) {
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

        if (tsz == 4 && N_out > 0 && N_out <= 4096 && sv_slot->n_dict > (uint32_t)N_out) {
            double *vcopy = (double *)malloc(n_out_8);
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
    if (sscm_get_opt_ro_buf(obj, &bv, &hv, n_out_8, 8u, name) != 0) return -1;
    const double *vptr = (N_out > 0 && bv.buf) ? (const double *)bv.buf : &zero_f64;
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
        PyBuffer_Release(vo->pinned_bufs[i]);
        free(vo->pinned_bufs[i]);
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
    free(vo->owned_col_w1);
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
    const int32_t G = St->L.n_cols;
    const int S = St->L.grid_cols;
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
        int32_t glo = St->L.col_cuts[s], ghi = St->L.col_cuts[s + 1];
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
    const int32_t G = St->L.n_cols;
    const int64_t N_out = (int64_t)n_out_rows_ll;
    const int64_t G_out = (int64_t)n_out_cols_ll;
    size_t n_out_8 = 0u, g_out_8 = 0u;
    if (sscm_checked_mul_sz((size_t)N_out, 8u, &n_out_8) != 0 ||
        sscm_checked_mul_sz((size_t)G_out, 8u, &g_out_8) != 0) {
        return NULL;
    }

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
        sscm_buf_scope rsc;
        sscm_scope_init(&rsc);
        const int64_t *rin = NULL;
        if (sscm_scope_opt_ro(&rsc, row_idx_obj, n_out_8, 8u, "row_idx", (const void **)&rin) != 0) {
            sscm_scope_release(&rsc);
            Py_DECREF(vo);
            return NULL;
        }
        vo->owned_st_rows = (int64_t *)malloc(N_out > 0 ? n_out_8 : 8u);
        if (!vo->owned_st_rows) {
            sscm_scope_release(&rsc);
            Py_DECREF(vo);
            return PyErr_NoMemory();
        }
        for (int64_t i = 0; i < N_out; i++) {
            int64_t lr = rin[i];
            if (lr < 0 || lr >= N) {
                sscm_scope_release(&rsc);
                Py_DECREF(vo);
                PyErr_Format(PyExc_IndexError, "Row index %lld out of bounds for %lld rows", (long long)lr, (long long)N);
                return NULL;
            }
            vo->owned_st_rows[i] = sscm_stored_of_row_at(St, lr);
        }
        sscm_scope_release(&rsc);
        vo->V.is_full_rows = 0;
        vo->V.st_rows = vo->owned_st_rows;
    }

    /* 2. Column index mapping (`stored_col -> output_col(s)`, `want_mask`, `tile_col_all`, `is_monotone_cols`) */
    const int S = St->L.grid_cols;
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
        sscm_buf_scope csc;
        sscm_scope_init(&csc);
        const int64_t *cin = NULL;
        if (sscm_scope_opt_ro(&csc, col_idx_obj, g_out_8, 8u, "col_idx", (const void **)&cin) != 0) {
            sscm_scope_release(&csc);
            Py_DECREF(vo);
            return NULL;
        }
        int cm_err = 0;
        sscm_col_map *cm = CoreStore_get_or_build_col_map(so, cin, G_out, &cm_err);
        sscm_scope_release(&csc);
        if (cm_err != 0) { Py_DECREF(vo); return NULL; }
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
        sscm_buf_scope osc;
        sscm_scope_init(&osc);
        Py_buffer *bc = sscm_scope_ro(&osc, op_codes_obj, 0u, 4u, "op_codes");
        if (!bc) { sscm_scope_release(&osc); Py_DECREF(vo); return NULL; }
        if ((bc->len % 4) != 0 || bc->len / 4 > SSCM_MAX_OPS) {
            sscm_scope_release(&osc);
            Py_DECREF(vo);
            PyErr_SetString(PyExc_ValueError, "Invalid op_codes length (exceeds SSCM_MAX_OPS=32)");
            return NULL;
        }
        int32_t nops = (int32_t)(bc->len / 4);
        if (nops > 0) {
            const void *pa1 = NULL, *pa2 = NULL;
            if (sscm_scope_opt_ro(&osc, op_args_obj, (size_t)nops * 8u, 8u, "op_args", &pa1) != 0 ||
                sscm_scope_opt_ro(&osc, op_args2_obj, (size_t)nops * 8u, 8u, "op_args2", &pa2) != 0) {
                sscm_scope_release(&osc);
                Py_DECREF(vo);
                return NULL;
            }
            PyObject *vecs_tup = PySequence_Tuple(op_vecs_obj);
            if (!vecs_tup || PyTuple_Size(vecs_tup) != nops) {
                Py_XDECREF(vecs_tup);
                sscm_scope_release(&osc);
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
                sscm_scope_release(&osc);
                Py_DECREF(vo);
                return PyErr_NoMemory();
            }
            memcpy(vo->owned_op_codes, bc->buf, (size_t)nops * 4u);
            if (pa1) memcpy(vo->owned_op_args, pa1, (size_t)nops * 8u);
            if (pa2) memcpy(vo->owned_op_args2, pa2, (size_t)nops * 8u);
            vo->V.nops = nops;

            for (int32_t i = 0; i < nops; i++) {
                PyObject *vitem = PyTuple_GetItem(vecs_tup, i);
                int32_t code = vo->owned_op_codes[i];
                if (vitem == Py_None) {
                    if (code == SSCM_OP_ROWMUL || code == SSCM_OP_COLMUL) {
                        Py_DECREF(vecs_tup);
                        sscm_scope_release(&osc);
                        Py_DECREF(vo);
                        PyErr_SetString(PyExc_ValueError, "ROWMUL/COLMUL requires a non-None vector");
                        return NULL;
                    }
                    continue;
                }
                if (code == SSCM_OP_COLMUL) {
                    Py_buffer bv;
                    int hv = 0;
                    if (sscm_get_opt_ro_buf(vitem, &bv, &hv, g_out_8, 8u, "op_vec") != 0) {
                        Py_DECREF(vecs_tup);
                        sscm_scope_release(&osc);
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
                            sscm_scope_release(&osc);
                            Py_DECREF(vo);
                            return PyErr_NoMemory();
                        }
                        vo->owned_op_vec_ptrs[i] = vst;
                    } else {
                        static const double zero_col_f64 = 0.0;
                        const double *cptr = (G_out > 0 && bv.buf) ? vin : &zero_col_f64;
                        if (hv && CoreView_pin_buf(vo, &bv) != 0) {
                            sscm_rel_buf(&bv, hv);
                            Py_DECREF(vecs_tup);
                            sscm_scope_release(&osc);
                            Py_DECREF(vo);
                            return NULL;
                        }
                        vo->owned_op_vec_ptrs[i] = cptr;
                    }
                } else {
                    if (CoreView_parse_row_vec(
                            vo, vitem, N_out, &vo->owned_op_svecs[i], &vo->owned_op_vecs_alloc[i],
                            &vo->owned_op_vec_ptrs[i], &vo->owned_op_vec_codes[i], &vo->owned_op_vec_kinds[i],
                            (i == 0) ? &op0_dict_len : NULL, "op_vec") != 0) {
                        Py_DECREF(vecs_tup);
                        sscm_scope_release(&osc);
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
        sscm_scope_release(&osc);
    }

    /* 4. Post-core outer scales (`r_post`, `c_post` + pre-permuted `c_post_st`) */
    if (r_post_obj != Py_None) {
        if (CoreView_parse_row_vec(
                vo, r_post_obj, N_out, &vo->owned_r_post_svec, &vo->owned_r_post_dict,
                &vo->V.r_post, &vo->V.r_post_codes, &vo->V.r_post_kind, NULL, "r_post") != 0) {
            Py_DECREF(vo);
            return NULL;
        }
    }

    if (c_post_obj != Py_None) {
        static const double zero_cpost_f64 = 0.0;
        Py_buffer bc;
        int hc = 0;
        if (sscm_get_opt_ro_buf(c_post_obj, &bc, &hc, g_out_8, 8u, "c_post") != 0) {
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

    if (vo->V.eval_mode == SSCM_EVAL_LUT && !vo->V.r_post && !vo->V.c_post &&
        vo->V.nops >= 1 && vo->V.op_vec_kinds && vo->V.op_vec_kinds[0] != SSCM_VEC_RAW &&
        op0_dict_len > 0u && N_out >= (int64_t)op0_dict_len) {
        int other_rvec = 0;
        for (int32_t i = 1; i < vo->V.nops; i++) {
            if (vo->V.op_vecs[i] != NULL) { other_rvec = 1; break; }
        }
        if (!other_rvec) {
            vo->owned_w1_dict = (double *)malloc(sizeof(double) * (size_t)op0_dict_len);
            if (!vo->owned_w1_dict) { Py_DECREF(vo); return PyErr_NoMemory(); }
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
    } else if (vo->V.eval_mode == SSCM_EVAL_LUT && !vo->V.r_post && !vo->V.c_post &&
               N_out > 0 && N_out <= 4096) {
        vo->owned_w1_row = (double *)malloc(n_out_8);
        if (!vo->owned_w1_row) { Py_DECREF(vo); return PyErr_NoMemory(); }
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
    } else if (sscm_can_use_col_w1(St, &vo->V)) {
        vo->owned_col_w1 = (double *)calloc((size_t)G, sizeof(double));
        if (!vo->owned_col_w1) { Py_DECREF(vo); return PyErr_NoMemory(); }
        sscm_populate_col_w1(St, &vo->V, vo->owned_col_w1);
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

/* ---------------------------------------------------------------- 4. Layout & Type Validation Helpers */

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

static int sscm_parse_layout(
    sscm_buf_scope *sc, PyObject *layout_obj, PyObject *src_obj, PyObject *st_obj, sscm_layout *L
) {
    memset(L, 0, sizeof(*L));
    if (!PyTuple_Check(layout_obj)) {
        PyErr_SetString(PyExc_TypeError, "layout must be a canonical tuple");
        return -1;
    }

    int n_cols = 0, grid_cols = 0;
    unsigned long long max_val_ull = 0ULL;
    int col_nnz_exact = 0, has_row_order = 0, th_shift = 0;
    int sef_pct = 100, absef_pct = 80;
    PyObject *cuts_seq = NULL, *wm_seq = NULL, *wl_seq = NULL;

    if (!PyArg_ParseTuple(layout_obj, "iiKiiOOO|iii",
                          &n_cols, &grid_cols, &max_val_ull,
                          &col_nnz_exact, &has_row_order,
                          &cuts_seq, &wm_seq, &wl_seq, &th_shift, &sef_pct, &absef_pct)) {
        return -1;
    }

    if (n_cols < 0 || grid_cols < 0 || grid_cols > SSCM_MAX_GRID_COLS || max_val_ull > 0xFFFFFFFFULL ||
        th_shift < 0 || th_shift > (int)SSCM_MAX_TILE_HEIGHT_SHIFT ||
        sef_pct < 1 || sef_pct > 10000 || absef_pct < 1 || absef_pct > 10000 ||
        ((uint64_t)(uint32_t)n_cols << th_shift) > 0x7FFFFFFFULL ||
        (n_cols == 0 && grid_cols != 0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid sscm_layout parameters");
        return -1;
    }

    PyObject *t_seg = PySequence_Tuple(cuts_seq);
    PyObject *t_wm = PySequence_Tuple(wm_seq);
    PyObject *t_wl = PySequence_Tuple(wl_seq);
    if (!t_seg || !t_wm || !t_wl) {
        Py_XDECREF(t_seg); Py_XDECREF(t_wm); Py_XDECREF(t_wl);
        return -1;
    }
    if (PyTuple_Size(t_seg) != (Py_ssize_t)(grid_cols + 1) ||
        PyTuple_Size(t_wm) != (Py_ssize_t)grid_cols ||
        PyTuple_Size(t_wl) != (Py_ssize_t)grid_cols) {
        Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
        PyErr_SetString(PyExc_ValueError, "Layout tile tuple lengths do not match grid_cols");
        return -1;
    }

    for (int i = 0; i <= grid_cols; i++) {
        long v = PyLong_AsLong(PyTuple_GetItem(t_seg, i));
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            return -1;
        }
        L->col_cuts[i] = (int32_t)v;
    }
    for (int s = 0; s < grid_cols; s++) {
        long wm = PyLong_AsLong(PyTuple_GetItem(t_wm, s));
        long wl = PyLong_AsLong(PyTuple_GetItem(t_wl, s));
        if ((wm == -1 || wl == -1) && PyErr_Occurred()) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            return -1;
        }
        if (wm < 0 || wm > 32 || wl < 1 || wl > 32) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            PyErr_SetString(PyExc_ValueError, "Invalid tile bit width wm/wl");
            return -1;
        }
        L->wm[s] = (uint8_t)wm;
        L->wl[s] = (uint8_t)wl;
        int32_t U = L->col_cuts[s + 1] - L->col_cuts[s];
        uint64_t max_m = (wm == 32) ? 0xFFFFFFFFULL : (1ULL << wm);
        if (U <= 0 || ((uint64_t)(uint32_t)U << th_shift) > max_m) {
            Py_DECREF(t_seg); Py_DECREF(t_wm); Py_DECREF(t_wl);
            PyErr_SetString(PyExc_ValueError, "Invalid tile boundaries col_cuts vs wm");
            return -1;
        }
    }
    Py_DECREF(t_seg);
    Py_DECREF(t_wm);
    Py_DECREF(t_wl);

    if (L->col_cuts[0] != 0 || L->col_cuts[grid_cols] > n_cols) {
        PyErr_SetString(PyExc_ValueError, "col_cuts[0] != 0 or col_cuts[grid_cols] > n_cols");
        return -1;
    }

    size_t col4 = 0u;
    if (sscm_checked_mul_sz((size_t)n_cols, 4u, &col4) != 0) return -1;
    const int32_t *p_src = NULL, *p_st = NULL;
    if (sscm_scope_opt_ro(sc, src_obj, col4, 4u, "src_of_stored", (const void **)&p_src) != 0 ||
        sscm_scope_opt_ro(sc, st_obj, col4, 4u, "stored_of_src", (const void **)&p_st) != 0) {
        return -1;
    }
    if ((n_cols > 0) && (!p_src || !p_st)) {
        PyErr_SetString(PyExc_ValueError, "src_of_stored and stored_of_src buffers required when n_cols > 0");
        return -1;
    }

    L->n_cols = n_cols;
    L->grid_cols = grid_cols;
    L->max_value = (uint32_t)max_val_ull;
    L->col_nnz_exact = (uint8_t)(col_nnz_exact != 0);
    L->has_row_order = (uint8_t)(has_row_order != 0);
    L->tile_height_shift = (uint8_t)th_shift;
    L->src_of_stored = (n_cols > 0) ? p_src : NULL;
    L->stored_of_src = (n_cols > 0) ? p_st : NULL;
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
        nnz_sum += st->grid_col_nnz[s];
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
    ST_SET("grid_col_nnz", nnz_sum);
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

/* ---------------------------------------------------------------- 5. Public `PyCapsule` Row-Cursor C-API (`sscm_c_api_v1`) */

static int capi_unwrap_view(
    PyObject *view_obj,
    const sscm_view_handle **out_handle,
    int64_t *out_n_rows,
    int64_t *out_n_cols,
    int *out_max_slots,
    int *out_has_dup_cols
) {
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return -1;
    if (out_handle) *out_handle = (const sscm_view_handle *)vo;
    if (out_n_rows) *out_n_rows = vo->V.n_out_rows;
    if (out_n_cols) *out_n_cols = vo->V.n_out_cols;
    if (out_max_slots) *out_max_slots = SSCM_MAXT + 2;
    if (out_has_dup_cols) *out_has_dup_cols = (int)vo->V.has_dup_cols;
    return 0;
}

static size_t capi_row_buf_cap(const sscm_view_handle *handle) {
    if (!handle) return 1u;
    const CoreViewObject *vo = (const CoreViewObject *)handle;
    return sscm_capi_row_buf_cap(&vo->store->St, &vo->V);
}

static int capi_parallel_for(
    const sscm_view_handle *handle,
    int64_t n_items,
    int nthreads,
    size_t extra_scratch_bytes,
    sscm_ext_item_fn fn,
    void *ctx
) {
    const CoreViewObject *vo = (const CoreViewObject *)handle;
    return sscm_capi_parallel_for_core(
        vo ? &vo->store->St : NULL,
        vo ? &vo->V : NULL,
        n_items,
        nthreads,
        extra_scratch_bytes,
        fn,
        ctx
    );
}

static const sscm_c_api_v1 SSCM_C_API_V1 = {
    SSCM_C_API_VERSION,
    capi_unwrap_view,
    capi_parallel_for,
    sscm_capi_should_stop,
    sscm_capi_set_error,
    sscm_capi_decode_row_f64,
    capi_row_buf_cap
};

/* ---------------------------------------------------------------- 6. System & Runtime Functions */

static PyObject *py_set_exception_types(PyObject *self, PyObject *args) {
    PyObject *corrupt_cls = NULL, *unsup_cls = NULL;
    if (!PyArg_ParseTuple(args, "OO", &corrupt_cls, &unsup_cls)) return NULL;
    if (!PyExceptionClass_Check(corrupt_cls) || !PyExceptionClass_Check(unsup_cls)) {
        PyErr_SetString(PyExc_TypeError, "set_exception_types requires two BaseException subclasses");
        return NULL;
    }
    if (PyObject_SetAttrString(self, "CorruptFormatError", corrupt_cls) < 0) return NULL;
    if (PyObject_SetAttrString(self, "UnsupportedVersionError", unsup_cls) < 0) return NULL;
    Py_INCREF(corrupt_cls);
    Py_XDECREF(SscmCorruptError);
    SscmCorruptError = corrupt_cls;
    Py_INCREF(unsup_cls);
    Py_XDECREF(SscmUnsupportedVersionError);
    SscmUnsupportedVersionError = unsup_cls;
    Py_RETURN_NONE;
}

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
#if defined(__AVX512F__) || defined(SSCM_BUILD_AVX512)
        "avx512";
#elif defined(__AVX2__) || defined(SSCM_BUILD_AVX2)
        "avx2";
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
    PyObject *o_avx2 = PyBool_FromLong(cpu_runs_avx2());
    PyObject *o_avx512 = PyBool_FromLong(cpu_runs_avx512());
    PyObject *o_abi = PyLong_FromLong(SSCM_ABI_VERSION);
    if (!o_arch || !o_isa || !o_neon || !o_sve || !o_avx2 || !o_avx512 || !o_abi ||
        PyDict_SetItemString(d, "arch", o_arch) < 0 ||
        PyDict_SetItemString(d, "compiled_isa", o_isa) < 0 ||
        PyDict_SetItemString(d, "neon", o_neon) < 0 ||
        PyDict_SetItemString(d, "sve", o_sve) < 0 ||
        PyDict_SetItemString(d, "avx2", o_avx2) < 0 ||
        PyDict_SetItemString(d, "avx512", o_avx512) < 0 ||
        PyDict_SetItemString(d, "abi_version", o_abi) < 0) {
        Py_XDECREF(o_arch); Py_XDECREF(o_isa); Py_XDECREF(o_neon); Py_XDECREF(o_sve);
        Py_XDECREF(o_avx2); Py_XDECREF(o_avx512); Py_XDECREF(o_abi);
        Py_DECREF(d);
        return NULL;
    }
    Py_DECREF(o_arch); Py_DECREF(o_isa); Py_DECREF(o_neon); Py_DECREF(o_sve);
    Py_DECREF(o_avx2); Py_DECREF(o_avx512); Py_DECREF(o_abi);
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    Py_buffer *b_por = sscm_scope_ro(&sc, o_por, 0u, 4u, "pipe_of_row");
    Py_buffer *b_ri = b_por ? sscm_scope_ro(&sc, o_ri, 0u, 8u, "row_idx") : NULL;
    if (!b_por || !b_ri) goto done;
    if ((b_por->len % 4) != 0 || (b_ri->len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "pipe_of_row must be int32 and row_idx must be int64");
        goto done;
    }
    int64_t total_rows = (int64_t)(b_por->len / 4);
    int64_t n = (int64_t)(b_ri->len / 8);
    size_t off_sz = 0u, n8 = 0u;
    if (sscm_checked_add1_mul_sz((size_t)n_pipes, 8u, &off_sz) != 0 ||
        sscm_checked_mul_sz((size_t)n, 8u, &n8) != 0) {
        goto done;
    }

    int64_t *p_off = NULL, *p_gr = NULL, *p_op = NULL;
    if (sscm_scope_opt_rw(&sc, o_off, off_sz, 8u, "offsets_out", (void **)&p_off) != 0 ||
        sscm_scope_opt_rw(&sc, o_gr, n8, 8u, "grouped_rows_out", (void **)&p_gr) != 0 ||
        sscm_scope_opt_rw(&sc, o_op, n8, 8u, "orig_pos_out", (void **)&p_op) != 0) {
        goto done;
    }

    if (n >= 65536) {
        SSCM_BEGIN_NOGIL(ts);
        rc = sscm_bucket_rows_by_pipe((const int32_t *)b_por->buf, total_rows, n_pipes,
                                      (const int64_t *)b_ri->buf, n, p_off, p_gr, p_op);
        SSCM_END_NOGIL(ts);
    } else {
        rc = sscm_bucket_rows_by_pipe((const int32_t *)b_por->buf, total_rows, n_pipes,
                                      (const int64_t *)b_ri->buf, n, p_off, p_gr, p_op);
    }

done:
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, "Row index or pipeline ID out of bounds in bucket_rows_by_pipe");
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- 7. Codec & Transcoding Functions */

static PyObject *py_encode_dict_f64(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_in = NULL;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "O|i", &o_in, &nthreads)) return NULL;

    Py_buffer b_in;
    if (sscm_get_ro_buf(o_in, &b_in, 0u, 1u, "arr_f64") != 0) return NULL;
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
    if (sscm_get_ro_buf(o_blob, &bb, 0u, 1u, "svec_blob") != 0) return NULL;
    sscm_svec sv;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_init(&sv, (const uint8_t *)bb.buf, (size_t)bb.len, 1);
    SSCM_END_NOGIL(ts);
    PyBuffer_Release(&bb);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, "Corrupt SSCMSV01 succinct scale vector");
    return Py_BuildValue("(KII)", (unsigned long long)sv.n_rows, (unsigned int)sv.n_dict, (unsigned int)sv.mode);
}

static int sscm_open_svec_with_dict(
    sscm_buf_scope *sc, PyObject *o_blob, PyObject *o_dict, sscm_svec *sv, const uint8_t **out_dict_bytes
) {
    Py_buffer *bb = sscm_scope_ro(sc, o_blob, 136u, 1u, "svec_blob");
    if (!bb) return -1;
    if (sscm_svec_init(sv, (const uint8_t *)bb->buf, (size_t)bb->len, 0) != SSCM_OK) {
        (void)sscm_raise_rc(SSCM_ECORRUPT, "Corrupt SSCMSV01 succinct scale vector");
        return -1;
    }
    const uint8_t *dict_bytes = sv->dict_bytes;
    if (o_dict != Py_None) {
        const void *pd = NULL;
        if (sscm_scope_opt_ro(sc, o_dict, (size_t)sv->n_dict * 8u, 1u, "dict_vals", &pd) != 0) return -1;
        dict_bytes = (const uint8_t *)pd;
        sv->dict_bytes = dict_bytes;
    }
    *out_dict_bytes = dict_bytes;
    return 0;
}

static PyObject *py_svec_to_f64(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None, *o_ridx = Py_None;
    int nthreads = 1;
    long long roff_ll = 0, len_ll = -1;
    if (!PyArg_ParseTuple(args, "O|iOLOL", &o_blob, &nthreads, &o_dict, &roff_ll, &o_ridx, &len_ll)) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_svec sv;
    const uint8_t *dict_bytes = NULL;
    if (sscm_open_svec_with_dict(&sc, o_blob, o_dict, &sv, &dict_bytes) != 0) goto err;

    int64_t view_len = (len_ll >= 0) ? (int64_t)len_ll : (int64_t)sv.n_rows;
    if (o_ridx != Py_None) {
        Py_buffer *bri = sscm_scope_ro(&sc, o_ridx, 0u, 8u, "row_idx");
        if (!bri) goto err;
        if ((bri->len % 8) != 0) {
            PyErr_SetString(PyExc_ValueError, "row_idx must be int64");
            goto err;
        }
        int64_t ri_len = (int64_t)(bri->len / 8);
        if (len_ll < 0) view_len = ri_len;
        else if (view_len != ri_len) {
            PyErr_SetString(PyExc_ValueError, "row_idx length mismatch");
            goto err;
        }
        const int64_t *ri = (const int64_t *)bri->buf;
        int64_t max_r = (int64_t)sv.n_rows;
        for (int64_t i = 0; i < view_len; i++) {
            if (SSCM_UNLIKELY(ri[i] < 0 || ri[i] >= max_r)) {
                PyErr_SetString(PyExc_IndexError, "svec row_idx out of bounds");
                goto err;
            }
        }
        sv.row_idx = ri;
        sv.row_off = 0;
    } else {
        if (roff_ll < 0 || (view_len > 0 && ((uint64_t)roff_ll > sv.n_rows ||
            (uint64_t)view_len > sv.n_rows - (uint64_t)roff_ll))) {
            PyErr_SetString(PyExc_IndexError, "svec view slice out of bounds");
            goto err;
        }
        sv.row_off = (int64_t)roff_ll;
        sv.row_idx = NULL;
    }

    size_t out_bytes = 0u;
    if (view_len < 0 || sscm_checked_mul_sz((size_t)view_len, 8u, &out_bytes) != 0) goto err;
    uint8_t *out = (uint8_t *)malloc(out_bytes > 0u ? out_bytes : 1u);
    if (!out) { PyErr_NoMemory(); goto err; }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_view_to_f64(&sv, dict_bytes, view_len, nthreads, (double *)out);
    SSCM_END_NOGIL(ts);
    sscm_scope_release(&sc);
    if (rc != SSCM_OK) {
        free(out);
        return sscm_raise_rc(rc, NULL);
    }
    return SscmBytes_Wrap(out, out_bytes, out_bytes > 0u ? out_bytes : 1u, 0);

err:
    sscm_scope_release(&sc);
    return NULL;
}

static PyObject *py_svec_at(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None;
    long long idx_ll = 0;
    if (!PyArg_ParseTuple(args, "OL|O", &o_blob, &idx_ll, &o_dict)) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_svec sv;
    const uint8_t *dict_bytes = NULL;
    if (sscm_open_svec_with_dict(&sc, o_blob, o_dict, &sv, &dict_bytes) != 0) {
        sscm_scope_release(&sc);
        return NULL;
    }
    if (idx_ll < 0 || (uint64_t)idx_ll >= sv.n_rows) {
        sscm_scope_release(&sc);
        PyErr_SetString(PyExc_IndexError, "svec index out of bounds");
        return NULL;
    }
    double val = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, (int64_t)idx_ll));
    sscm_scope_release(&sc);
    return PyFloat_FromDouble(val);
}

static PyObject *py_svec_slice_contig(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_dict = Py_None;
    long long a_ll = 0, b_ll = 0;
    if (!PyArg_ParseTuple(args, "OLL|O", &o_blob, &a_ll, &b_ll, &o_dict)) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_svec sv;
    const uint8_t *dict_bytes = NULL;
    if (sscm_open_svec_with_dict(&sc, o_blob, o_dict, &sv, &dict_bytes) != 0) goto err;
    if (a_ll < 0 || b_ll < a_ll || (uint64_t)b_ll > sv.n_rows) {
        PyErr_SetString(PyExc_IndexError, "svec slice out of bounds");
        goto err;
    }
    int64_t a = (int64_t)a_ll, b = (int64_t)b_ll, m = b - a;
    if (m < 512) {
        size_t nb = (size_t)m * 8u;
        double *out = (double *)malloc(nb > 0u ? nb : 1u);
        if (!out) { PyErr_NoMemory(); goto err; }
        for (int64_t i = 0; i < m; i++) out[i] = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, a + i));
        sscm_scope_release(&sc);
        PyObject *sb = SscmBytes_Wrap((uint8_t *)out, nb, nb > 0u ? nb : 1u, 0);
        return sb ? Py_BuildValue("(iN)", 0, sb) : NULL;
    }

    size_t codes_sz = 0u;
    if (sscm_checked_mul_sz((size_t)m, sizeof(uint16_t), &codes_sz) != 0) goto err;
    uint16_t *codes = (uint16_t *)malloc(codes_sz);
    if (!codes) { PyErr_NoMemory(); goto err; }
    int is_svec = 0;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    int64_t pos = 0, cur = a;
    while (cur < b && (cur & 63) != 0) codes[pos++] = (uint16_t)sscm_svec_get_raw(&sv, cur++);
    while (b - cur >= 64) { sscm_svec_get_block64(&sv, cur, 64, codes + pos); cur += 64; pos += 64; }
    if (cur < b) sscm_svec_get_block64(&sv, cur, (int)(b - cur), codes + pos);
    rc = sscm_svec_reencode_or_f64_from_codes(dict_bytes, sv.n_dict, codes, m, &is_svec, &out_buf, &out_len);
    SSCM_END_NOGIL(ts);
    free(codes);
    sscm_scope_release(&sc);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    return sb ? Py_BuildValue("(iN)", is_svec, sb) : NULL;

err:
    sscm_scope_release(&sc);
    return NULL;
}

static PyObject *py_svec_gather(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_blob = NULL, *o_idx = NULL, *o_dict = Py_None;
    if (!PyArg_ParseTuple(args, "OO|O", &o_blob, &o_idx, &o_dict)) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_svec sv;
    const uint8_t *dict_bytes = NULL;
    if (sscm_open_svec_with_dict(&sc, o_blob, o_dict, &sv, &dict_bytes) != 0) goto err;
    Py_buffer *bi = sscm_scope_ro(&sc, o_idx, 0u, 8u, "row_idx");
    if (!bi) goto err;
    if ((bi->len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "row_idx must be int64");
        goto err;
    }
    int64_t m = (int64_t)(bi->len / 8);
    const int64_t *idx = (const int64_t *)bi->buf;
    int64_t n_rows = (int64_t)sv.n_rows;

    if (m < 512) {
        size_t nb = (size_t)m * 8u;
        double *out = (double *)malloc(nb > 0u ? nb : 1u);
        if (!out) { PyErr_NoMemory(); goto err; }
        for (int64_t i = 0; i < m; i++) {
            int64_t r = idx[i];
            if (r < 0) r += n_rows;
            if (SSCM_UNLIKELY(r < 0 || r >= n_rows)) {
                free(out);
                PyErr_SetString(PyExc_IndexError, "svec gather index out of bounds");
                goto err;
            }
            out[i] = sscm_svec_dict_at(&sv, sscm_svec_get_raw(&sv, r));
        }
        sscm_scope_release(&sc);
        PyObject *sb = SscmBytes_Wrap((uint8_t *)out, nb, nb > 0u ? nb : 1u, 0);
        return sb ? Py_BuildValue("(iN)", 0, sb) : NULL;
    }

    size_t codes_sz = 0u;
    if (sscm_checked_mul_sz((size_t)m, sizeof(uint16_t), &codes_sz) != 0) goto err;
    uint16_t *codes = (uint16_t *)malloc(codes_sz);
    if (!codes) { PyErr_NoMemory(); goto err; }
    int oob = 0, is_svec = 0, rc = SSCM_OK;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    SSCM_BEGIN_NOGIL(ts);
    for (int64_t i = 0; i < m; i++) {
        int64_t r = idx[i];
        if (r < 0) r += n_rows;
        if (SSCM_UNLIKELY(r < 0 || r >= n_rows)) { oob = 1; break; }
        codes[i] = (uint16_t)sscm_svec_get_raw(&sv, r);
    }
    if (!oob) {
        rc = sscm_svec_reencode_or_f64_from_codes(dict_bytes, sv.n_dict, codes, m, &is_svec, &out_buf, &out_len);
    }
    SSCM_END_NOGIL(ts);
    free(codes);
    sscm_scope_release(&sc);
    if (oob) {
        PyErr_SetString(PyExc_IndexError, "svec gather index out of bounds");
        return NULL;
    }
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    return sb ? Py_BuildValue("(iN)", is_svec, sb) : NULL;

err:
    sscm_scope_release(&sc);
    return NULL;
}

static PyObject *py_svec_wrap_codes(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *o_dict = NULL, *o_codes = NULL;
    unsigned int U = 0u;
    if (!PyArg_ParseTuple(args, "OIO", &o_dict, &U, &o_codes)) return NULL;
    if (U < 1u || U > 65536u) {
        PyErr_SetString(PyExc_ValueError, "Invalid dictionary size U");
        return NULL;
    }
    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer *bd = sscm_scope_ro(&sc, o_dict, (size_t)U * 8u, 1u, "dict_bytes");
    Py_buffer *bc = bd ? sscm_scope_ro(&sc, o_codes, 0u, 2u, "codes_u16") : NULL;
    if (!bd || !bc) { sscm_scope_release(&sc); return NULL; }
    if ((bc->len % 2) != 0) {
        sscm_scope_release(&sc);
        PyErr_SetString(PyExc_ValueError, "codes_u16 byte length must be even");
        return NULL;
    }
    int64_t m = (int64_t)(bc->len / 2);
    uint16_t *codes_copy = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(m > 0 ? m : 1));
    if (!codes_copy) { sscm_scope_release(&sc); return PyErr_NoMemory(); }
    if (m > 0) memcpy(codes_copy, bc->buf, (size_t)m * 2u);

    int is_svec = 0, rc = SSCM_OK;
    uint8_t *out_buf = NULL;
    size_t out_len = 0u;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_svec_reencode_or_f64_from_codes((const uint8_t *)bd->buf, U, codes_copy, m, &is_svec, &out_buf, &out_len);
    SSCM_END_NOGIL(ts);
    free(codes_copy);
    sscm_scope_release(&sc);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    PyObject *sb = SscmBytes_Wrap(out_buf, out_len, out_len > 0u ? out_len : 1u, 0);
    return sb ? Py_BuildValue("(iN)", is_svec, sb) : NULL;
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    uint32_t max_val = 0u;
    int rc = SSCM_OK;
    size_t ip_min = 0u, dat_min = 0u, nr4 = 0u, nr8 = 0u, g8 = 0u;
    if (sscm_checked_add1_mul_sz((size_t)nrows_ll, ip_esz, &ip_min) != 0 ||
        sscm_checked_mul_sz((size_t)nrows_ll, 4u, &nr4) != 0 ||
        sscm_checked_mul_sz((size_t)nrows_ll, 8u, &nr8) != 0 ||
        sscm_checked_mul_sz((size_t)G, 8u, &g8) != 0) {
        goto done;
    }

    Py_buffer *b_ip = sscm_scope_ro(&sc, o_ip, ip_min, ip_esz, "indptr");
    Py_buffer *b_idx = b_ip ? sscm_scope_ro(&sc, o_idx, 0u, idx_esz, "indices") : NULL;
    if (!b_ip || !b_idx) goto done;
    if (((size_t)b_idx->len % idx_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indices buffer misaligned");
        goto done;
    }
    int64_t nnz_cap = (int64_t)((size_t)b_idx->len / idx_esz);
    if (sscm_checked_mul_sz((size_t)nnz_cap, dat_esz, &dat_min) != 0) goto done;
    Py_buffer *b_dat = sscm_scope_ro(&sc, o_dat, dat_min, dat_esz, "data");
    if (!b_dat) goto done;

    uint32_t *p_rnnz = NULL;
    uint64_t *p_ctot = NULL, *p_gnnz = NULL, *p_gsum = NULL;
    double *p_gsumsq = NULL;
    if (sscm_scope_opt_rw(&sc, o_rnnz, nr4, 4u, "row_nnz", (void **)&p_rnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_ctot, nr8, 8u, "row_sum", (void **)&p_ctot) != 0 ||
        sscm_scope_opt_rw(&sc, o_gnnz, g8, 8u, "col_nnz", (void **)&p_gnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_gsum, g8, 8u, "col_sum", (void **)&p_gsum) != 0 ||
        sscm_scope_opt_rw(&sc, o_gsumsq, g8, 8u, "col_sumsq", (void **)&p_gsumsq) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_csr_chunk((int64_t)nrows_ll, G, nnz_cap,
                             b_ip->buf, indptr_i64 ? 1 : 0,
                             b_idx->buf, indices_i64 ? 1 : 0,
                             b_dat->buf, data_kind, nthreads,
                             p_rnnz, p_ctot, p_gnnz, p_gsum, p_gsumsq, &max_val);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    uint8_t *out_payload = NULL;
    size_t out_len = 0u;
    sscm_enc_stats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = SSCM_OK;

    sscm_layout L;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &L) != 0) goto done;

    size_t ip_esz = indptr_i64 ? 8u : 4u;
    size_t idx_esz = indices_i64 ? 8u : 4u;
    size_t dat_esz = sscm_in_elem_size(data_kind);
    if (dat_esz == 0u) {
        PyErr_SetString(PyExc_ValueError, "Invalid input data_kind");
        goto done;
    }

    Py_buffer *b_ip = sscm_scope_ro(&sc, o_ip, ip_esz, ip_esz, "indptr");
    if (!b_ip) goto done;
    if (((size_t)b_ip->len % ip_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indptr misaligned");
        goto done;
    }
    int64_t n_csr_rows = (int64_t)((size_t)b_ip->len / ip_esz) - 1;

    size_t srows_sz = 0u, dat_min = 0u, m4 = 0u, m8 = 0u;
    if (sscm_checked_mul_sz((size_t)nrows_ll, 8u, &srows_sz) != 0) goto done;
    const int64_t *p_srows = NULL;
    if (sscm_scope_opt_ro(&sc, o_srows, srows_sz, 8u, "src_rows", (const void **)&p_srows) != 0) goto done;
    if (p_srows) {
        for (int64_t i = 0; i < (int64_t)nrows_ll; i++) {
            if (p_srows[i] < 0 || p_srows[i] >= n_csr_rows) {
                PyErr_SetString(PyExc_IndexError, "src_rows index out of bounds for indptr");
                goto done;
            }
        }
    } else if (n_csr_rows < (int64_t)nrows_ll) {
        PyErr_SetString(PyExc_ValueError, "indptr shorter than nrows + 1");
        goto done;
    }

    Py_buffer *b_idx = sscm_scope_ro(&sc, o_idx, 0u, idx_esz, "indices");
    if (!b_idx) goto done;
    if (((size_t)b_idx->len % idx_esz) != 0u) {
        PyErr_SetString(PyExc_ValueError, "indices misaligned");
        goto done;
    }
    int64_t nnz_cap = (int64_t)((size_t)b_idx->len / idx_esz);
    if (sscm_checked_mul_sz((size_t)nnz_cap, dat_esz, &dat_min) != 0) goto done;
    Py_buffer *b_dat = sscm_scope_ro(&sc, o_dat, dat_min, dat_esz, "data");
    if (!b_dat) goto done;

    size_t n_meta = (size_t)sscm_calc_grid_rows((int64_t)nrows_ll, L.tile_height_shift);
    if (sscm_checked_mul_sz(n_meta, 4u, &m4) != 0 || sscm_checked_mul_sz(n_meta, 8u, &m8) != 0) goto done;
    uint32_t *p_rlen = NULL, *p_cnnz = NULL;
    uint64_t *p_ctot = NULL;
    if (sscm_scope_opt_rw(&sc, o_rlen, m4, 4u, "grid_row_len", (void **)&p_rlen) != 0 ||
        sscm_scope_opt_rw(&sc, o_cnnz, m4, 4u, "grid_row_nnz", (void **)&p_cnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_ctot, m8, 8u, "grid_row_sum", (void **)&p_ctot) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_encode_csr_payload(&L, (int64_t)nrows_ll, nnz_cap,
                                 b_ip->buf, indptr_i64 ? 1 : 0,
                                 b_idx->buf, indices_i64 ? 1 : 0,
                                 b_dat->buf, data_kind,
                                 (o_srows != Py_None) ? p_srows : NULL,
                                 nthreads, &out_payload, &out_len,
                                 p_rlen, p_cnnz, p_ctot,
                                 want_stats ? &stats : NULL);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    PyObject *sd = sscm_enc_stats_to_dict(&stats, L.grid_cols);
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_layout L;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &L) != 0) {
        sscm_scope_release(&sc);
        return NULL;
    }

    PyObject *tup = PySequence_Tuple(chunks_seq);
    if (!tup) {
        sscm_scope_release(&sc);
        return NULL;
    }
    size_t n_chunks = (size_t)PyTuple_Size(tup);
    size_t alloc_n = n_chunks > 0u ? n_chunks : 1u;
    Py_buffer *views = (Py_buffer *)calloc(alloc_n, sizeof(Py_buffer));
    const uint8_t **ptrs = (const uint8_t **)calloc(alloc_n, sizeof(const uint8_t *));
    size_t *lens = (size_t *)calloc(alloc_n, sizeof(size_t));
    size_t opened = 0u;
    if (!views || !ptrs || !lens) {
        free(views); free(ptrs); free(lens);
        Py_DECREF(tup);
        sscm_scope_release(&sc);
        return PyErr_NoMemory();
    }

    for (size_t i = 0; i < n_chunks; i++) {
        if (sscm_get_ro_buf(PyTuple_GetItem(tup, (Py_ssize_t)i), &views[i], 0u, 1u, "chunk") != 0) {
            for (size_t k = 0; k < opened; k++) PyBuffer_Release(&views[k]);
            free(views); free(ptrs); free(lens);
            Py_DECREF(tup);
            sscm_scope_release(&sc);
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
    sscm_scope_release(&sc);

    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return SscmBytes_Wrap(out_buf, out_len, out_len + SSCM_PAD, 1);
}

/* ---------------------------------------------------------------- Incremental `FrameBuilder` */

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
    fb->hash_only = hash_only ? 1 : 0;
    sscm_xxh64_init(&fb->xxh, 0ULL);
    if (!fb->hash_only && reserve_ull > 0ULL) {
        if (reserve_ull > (unsigned long long)((~(size_t)0) - SSCM_HEADER_BYTES - SSCM_PAD)) {
            Py_DECREF(fb);
            return PyErr_NoMemory();
        }
        size_t need = SSCM_HEADER_BYTES + (size_t)reserve_ull + SSCM_PAD;
        fb->buf = (uint8_t *)malloc(need);
        if (!fb->buf) { Py_DECREF(fb); return PyErr_NoMemory(); }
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
    if (sscm_get_ro_buf(chunk_obj, &view, 0u, 1u, "chunk") != 0) return NULL;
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
            if (!nb) { PyBuffer_Release(&view); return PyErr_NoMemory(); }
            fb->buf = nb;
            fb->alloc_cap = grow;
        }
    }
    const uint8_t *src_p = (const uint8_t *)view.buf;
    if (clen >= 65536u) {
        SSCM_BEGIN_NOGIL(ts);
        if (!fb->hash_only) memcpy(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, src_p, clen);
        sscm_xxh64_update(&fb->xxh, src_p, clen);
        SSCM_END_NOGIL(ts);
    } else {
        if (!fb->hash_only) memcpy(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, src_p, clen);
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
    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_layout L;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &L) != 0) {
        sscm_scope_release(&sc);
        return NULL;
    }
    sscm_scope_release(&sc);

    uint8_t flags = (L.tile_height_shift > 0u && n_rows_ull > 0ULL && total_nnz_ull > 0ULL) ? SSCM_FLAG_MULTIROW_TILES : 0u;
    uint64_t p_xxh = sscm_xxh64_digest(&fb->xxh);

    if (fb->hash_only) {
        uint8_t *hdr = (uint8_t *)malloc(SSCM_HEADER_BYTES);
        if (!hdr) return PyErr_NoMemory();
        sscm_write_stream_header_prehashed(
            hdr, SSCM_MAGIC_DATA, (uint8_t)L.grid_cols, flags,
            (uint64_t)n_rows_ull, (uint64_t)L.n_cols, (uint64_t)total_nnz_ull,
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
        if (shrunk) { fb->buf = shrunk; fb->alloc_cap = exact_alloc; }
    }
    memset(fb->buf + SSCM_HEADER_BYTES + fb->payload_len, 0, SSCM_PAD);
    sscm_write_stream_header_prehashed(
        fb->buf, SSCM_MAGIC_DATA, (uint8_t)L.grid_cols, flags,
        (uint64_t)n_rows_ull, (uint64_t)L.n_cols, (uint64_t)total_nnz_ull,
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
    PyObject *o_rlen = NULL, *o_cnnz = NULL, *o_ctot = NULL, *o_gnnz = NULL;
    PyObject *o_rord = Py_None, *o_prov = Py_None;

    if (!PyArg_ParseTuple(args, "OOOLKOOOOO|O",
                          &layout_obj, &o_src, &o_st, &n_rows_ll, &total_nnz_ull,
                          &o_rlen, &o_cnnz, &o_ctot, &o_gnnz, &o_rord, &o_prov)) {
        return NULL;
    }
    if (n_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows must be >= 0");
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    uint8_t *out_aux = NULL;
    size_t out_aux_len = 0u;
    int rc = SSCM_OK;

    sscm_layout L;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &L) != 0) goto done;

    size_t N = (size_t)n_rows_ll;
    size_t Np = (size_t)sscm_calc_grid_rows((int64_t)n_rows_ll, L.tile_height_shift);
    size_t G = (size_t)L.n_cols;
    size_t np4 = 0u, np8 = 0u, g8 = 0u, n8 = 0u;
    if (sscm_checked_mul_sz(Np, 4u, &np4) != 0 ||
        sscm_checked_mul_sz(Np, 8u, &np8) != 0 ||
        sscm_checked_mul_sz(G, 8u, &g8) != 0 ||
        sscm_checked_mul_sz(N, 8u, &n8) != 0) {
        goto done;
    }

    const uint32_t *p_rlen = NULL, *p_cnnz = NULL;
    const uint64_t *p_ctot = NULL, *p_gnnz = NULL;
    const int64_t *p_rord = NULL;
    const uint8_t *prov_ptr = NULL;
    size_t prov_len = 0u;

    if (sscm_scope_opt_ro(&sc, o_rlen, np4, 4u, "grid_row_byte_len", (const void **)&p_rlen) != 0 ||
        sscm_scope_opt_ro(&sc, o_cnnz, np4, 4u, "grid_row_nnz", (const void **)&p_cnnz) != 0 ||
        sscm_scope_opt_ro(&sc, o_ctot, np8, 8u, "grid_row_sum", (const void **)&p_ctot) != 0 ||
        sscm_scope_opt_ro(&sc, o_gnnz, g8, 8u, "col_nnz_st", (const void **)&p_gnnz) != 0 ||
        sscm_scope_opt_ro(&sc, o_rord, n8, 8u, "row_order", (const void **)&p_rord) != 0) {
        goto done;
    }
    if (o_prov != Py_None) {
        Py_buffer *b_prov = sscm_scope_ro(&sc, o_prov, 0u, 1u, "provenance");
        if (!b_prov) goto done;
        prov_len = (size_t)b_prov->len;
        prov_ptr = (prov_len > 0u) ? (const uint8_t *)b_prov->buf : NULL;
    }
    if ((Np > 0u && (!p_rlen || !p_cnnz || !p_ctot)) || (G > 0u && !p_gnnz)) {
        PyErr_SetString(PyExc_ValueError, "build_aux metadata buffers cannot be None when N > 0 or G > 0");
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_build_aux(&L, (int64_t)n_rows_ll, (uint64_t)total_nnz_ull,
                        p_rlen, p_cnnz, p_ctot, p_gnnz,
                        (o_rord != Py_None) ? p_rord : NULL,
                        prov_ptr, prov_len,
                        &out_aux, &out_aux_len);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    if (sscm_get_ro_buf(aux_obj, &av, 0u, 1u, "aux_buf") != 0) return NULL;
    size_t raw_len = (size_t)av.len;
    if (raw_len < SSCM_HEADER_BYTES) {
        PyBuffer_Release(&av);
        return sscm_raise_rc(SSCM_ECORRUPT, "Invalid SSCMAUX\\x01 stream in read_rows");
    }
    if (raw_len > (~(size_t)0) - SSCM_PAD) {
        PyBuffer_Release(&av);
        return PyErr_NoMemory();
    }
    uint8_t *owned_pad = (uint8_t *)calloc(raw_len + SSCM_PAD, 1u);
    if (!owned_pad) {
        PyBuffer_Release(&av);
        return PyErr_NoMemory();
    }
    memcpy(owned_pad, av.buf, raw_len);
    PyBuffer_Release(&av);

    sscm_store St;
    sscm_store_owned ow;
    int rc = sscm_init_aux_store(owned_pad, raw_len + SSCM_PAD, 1, 0ULL, 0, NULL, &St, &ow);
    if (rc != SSCM_OK) {
        free(owned_pad);
        return sscm_raise_rc(rc, rc == SSCM_EVERSION ? NULL : "Invalid SSCMAUX\\x01 stream in read_rows");
    }

    PyObject *res = sscm_unpack_store_metadata(&St, o_rbo, o_cnnz, o_ctot, o_gnnz, o_src, o_st, Py_None, o_sor, 0, 1);
    sscm_store_owned_free(&ow);
    free(owned_pad);
    return res;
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    sscm_layout L;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &L) != 0) goto err;
    if (L.tile_height_shift > 0u) {
        PyErr_SetString(PyExc_ValueError, "shuffle_frame_rows requires tile_height_shift == 0");
        goto err;
    }

    const sscm_store *src_St = NULL;
    const uint8_t *src_data = NULL;
    const uint64_t *src_off = NULL;
    uint64_t src_pay_len = 0ULL;
    int64_t n_src_rows = 0;

    if (Py_TYPE(src_obj) == (PyTypeObject *)CoreStoreType) {
        CoreStoreObject *so = (CoreStoreObject *)src_obj;
        if (so->St.L.tile_height_shift > 0u) {
            PyErr_SetString(PyExc_ValueError, "shuffle_frame_rows requires a tile_height_shift == 0 source store");
            goto err;
        }
        src_St = &so->St;
        src_data = so->St.data;
        src_pay_len = so->St.payload_bytes;
        n_src_rows = so->St.n_rows;
    } else {
        Py_buffer *b_spay = sscm_scope_ro(&sc, src_obj, 0u, 1u, "src_payload");
        Py_buffer *b_soff = b_spay ? sscm_scope_ro(&sc, src_off_obj, 8u, 8u, "src_off") : NULL;
        if (!b_spay || !b_soff) goto err;
        if ((b_soff->len % 8) != 0) {
            PyErr_SetString(PyExc_ValueError, "src_off must be uint64");
            goto err;
        }
        src_data = (const uint8_t *)b_spay->buf;
        src_off = (const uint64_t *)b_soff->buf;
        src_pay_len = (uint64_t)b_spay->len;
        n_src_rows = (int64_t)(b_soff->len / 8) - 1;
    }

    Py_buffer *b_srows = sscm_scope_ro(&sc, src_rows_obj, 0u, 8u, "src_rows");
    if (!b_srows) goto err;
    if ((b_srows->len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "src_rows must be int64");
        goto err;
    }
    int64_t n_out = (int64_t)(b_srows->len / 8);
    size_t doff_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)n_out, 8u, &doff_sz) != 0) goto err;
    const uint64_t *doff = NULL;
    if (sscm_scope_opt_ro(&sc, dst_off_obj, doff_sz, 8u, "dst_off", (const void **)&doff) != 0 || !doff) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "dst_off cannot be None");
        goto err;
    }

    const int64_t *srows = (const int64_t *)b_srows->buf;
    if (doff[0] != 0ULL) {
        PyErr_SetString(PyExc_ValueError, "dst_off[0] must be 0");
        goto err;
    }
    for (int64_t ro = 0; ro < n_out; ro++) {
        int64_t sr = srows[ro];
        if (sr < 0 || sr >= n_src_rows) {
            PyErr_SetString(PyExc_IndexError, "src_rows out of bounds");
            goto err;
        }
        uint64_t sb0, sb1;
        if (src_St) sscm_rbo_pair(src_St, sr, &sb0, &sb1);
        else { sb0 = src_off[sr]; sb1 = src_off[sr + 1]; }
        uint64_t db0 = doff[ro], db1 = doff[ro + 1];
        if (sb1 < sb0 || sb1 > src_pay_len || db1 < db0 || (db1 - db0) != (sb1 - sb0)) {
            PyErr_SetString(PyExc_ValueError, "Inconsistent src_off / dst_off in shuffle_frame_rows");
            goto err;
        }
    }

    size_t payload_bytes = (size_t)doff[n_out];
    if (payload_bytes > (~(size_t)0) - SSCM_HEADER_BYTES - SSCM_PAD) {
        PyErr_NoMemory();
        goto err;
    }
    size_t alloc_bytes = SSCM_HEADER_BYTES + payload_bytes + SSCM_PAD;
    uint8_t *buf = (uint8_t *)malloc(alloc_bytes);
    if (!buf) { PyErr_NoMemory(); goto err; }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_shuffle_copy(src_St, src_data, src_off, srows, n_out, buf + SSCM_HEADER_BYTES, doff, nthreads);
    if (rc == SSCM_OK) {
        memset(buf + SSCM_HEADER_BYTES + payload_bytes, 0, SSCM_PAD);
        sscm_write_stream_header(buf, SSCM_MAGIC_DATA, (uint8_t)L.grid_cols, 0u,
                                 (uint64_t)n_out, (uint64_t)L.n_cols, (uint64_t)total_nnz_ull,
                                 buf + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);
    }
    SSCM_END_NOGIL(ts);
    sscm_scope_release(&sc);

    if (rc != SSCM_OK) {
        free(buf);
        return sscm_raise_rc(rc, NULL);
    }
    return SscmBytes_Wrap(buf, SSCM_HEADER_BYTES + payload_bytes, alloc_bytes, 1);

err:
    sscm_scope_release(&sc);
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
    int32_t OldG = St->L.n_cols;
    if (n_out_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows must be >= 0");
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    uint32_t max_val = 0u;
    int rc = SSCM_OK;
    size_t srows_sz = 0u, og8 = 0u;
    if (sscm_checked_mul_sz((size_t)n_out_rows_ll, 8u, &srows_sz) != 0 ||
        sscm_checked_mul_sz((size_t)OldG, 8u, &og8) != 0) {
        goto done;
    }

    const int64_t *p_srows = NULL;
    const uint8_t *p_keep = NULL;
    uint64_t *p_gnnz = NULL, *p_gsum = NULL;
    double *p_gssq = NULL;

    if (sscm_scope_opt_ro(&sc, o_srows, srows_sz, 8u, "st_rows", (const void **)&p_srows) != 0 ||
        sscm_scope_opt_ro(&sc, o_keep, (size_t)OldG, 1u, "keep_col", (const void **)&p_keep) != 0 ||
        sscm_scope_opt_rw(&sc, o_gnnz, og8, 8u, "col_nnz_st", (void **)&p_gnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_gsum, og8, 8u, "col_sum_st", (void **)&p_gsum) != 0 ||
        sscm_scope_opt_rw(&sc, o_gssq, og8, 8u, "col_sumsq_st", (void **)&p_gssq) != 0) {
        goto done;
    }
    if (o_srows == Py_None && n_out_rows_ll != N) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows != store.n_rows when st_rows is None");
        goto done;
    }
    if (o_srows != Py_None) {
        for (int64_t i = 0; i < (int64_t)n_out_rows_ll; i++) {
            if (p_srows[i] < 0 || p_srows[i] >= N) {
                PyErr_SetString(PyExc_IndexError, "st_rows out of bounds");
                goto done;
            }
        }
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_store_subset(St,
                                (o_srows != Py_None) ? p_srows : NULL,
                                (int64_t)n_out_rows_ll,
                                (o_keep != Py_None) ? p_keep : NULL,
                                (uint64_t)want_mask_ull, nthreads,
                                p_gnnz, p_gsum, p_gssq, &max_val);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    int32_t OldG = St->L.n_cols;
    if (n_out_rows_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows must be >= 0");
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    uint8_t *out_framed = NULL;
    size_t out_len = 0u;
    int rc = SSCM_OK;

    sscm_layout DstL;
    if (sscm_parse_layout(&sc, layout_obj, o_src, o_st, &DstL) != 0) goto done;

    size_t n_dst_meta = (size_t)sscm_calc_grid_rows((int64_t)n_out_rows_ll, DstL.tile_height_shift);
    size_t srows_sz = 0u, og4 = 0u, m4 = 0u, m8 = 0u, dptr_sz = 0u;
    if (sscm_checked_mul_sz((size_t)n_out_rows_ll, 8u, &srows_sz) != 0 ||
        sscm_checked_mul_sz((size_t)OldG, 4u, &og4) != 0 ||
        sscm_checked_mul_sz(n_dst_meta, 4u, &m4) != 0 ||
        sscm_checked_mul_sz(n_dst_meta, 8u, &m8) != 0 ||
        sscm_checked_add1_mul_sz((size_t)OldG, 8u, &dptr_sz) != 0) {
        goto done;
    }

    const int64_t *p_srows = NULL, *p_dptr = NULL;
    const int32_t *p_newst = NULL, *p_dnst = NULL;
    uint32_t *p_rlen = NULL, *p_cnnz = NULL;
    uint64_t *p_ctot = NULL;

    if (sscm_scope_opt_ro(&sc, o_srows, srows_sz, 8u, "st_rows", (const void **)&p_srows) != 0 ||
        sscm_scope_opt_ro(&sc, o_newst, og4, 4u, "new_st_of_old", (const void **)&p_newst) != 0 ||
        sscm_scope_opt_rw(&sc, o_rlen, m4, 4u, "grid_row_len", (void **)&p_rlen) != 0 ||
        sscm_scope_opt_rw(&sc, o_cnnz, m4, 4u, "grid_row_nnz", (void **)&p_cnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_ctot, m8, 8u, "grid_row_sum", (void **)&p_ctot) != 0) {
        goto done;
    }
    if (o_srows == Py_None && n_out_rows_ll != N) {
        PyErr_SetString(PyExc_ValueError, "n_out_rows != store.n_rows when st_rows is None");
        goto done;
    }
    if (o_srows != Py_None) {
        for (int64_t i = 0; i < (int64_t)n_out_rows_ll; i++) {
            if (p_srows[i] < 0 || p_srows[i] >= N) {
                PyErr_SetString(PyExc_IndexError, "st_rows out of bounds");
                goto done;
            }
        }
    }
    if (OldG > 0 && !p_newst) {
        PyErr_SetString(PyExc_ValueError, "new_st_of_old required when OldG > 0");
        goto done;
    }
    if (p_newst) {
        for (int32_t sid = 0; sid < OldG; sid++) {
            if (p_newst[sid] < -1 || p_newst[sid] >= DstL.n_cols) {
                PyErr_SetString(PyExc_ValueError, "new_st_of_old entry out of bounds");
                goto done;
            }
        }
    }

    if (o_dptr != Py_None) {
        if (sscm_scope_opt_ro(&sc, o_dptr, dptr_sz, 8u, "dup_ptr", (const void **)&p_dptr) != 0) goto done;
        Py_buffer *b_dnst = sscm_scope_ro(&sc, o_dnst, 0u, 4u, "dup_new_st");
        if (!b_dnst) goto done;
        if ((b_dnst->len % 4) != 0) {
            PyErr_SetString(PyExc_ValueError, "dup_new_st must be int32");
            goto done;
        }
        int64_t n_dup = (int64_t)(b_dnst->len / 4);
        p_dnst = (const int32_t *)b_dnst->buf;
        if (p_dptr[0] != 0 || p_dptr[OldG] != n_dup) {
            PyErr_SetString(PyExc_ValueError, "Invalid dup_ptr endpoints");
            goto done;
        }
        for (int32_t sid = 0; sid < OldG; sid++) {
            if (p_dptr[sid + 1] < p_dptr[sid]) {
                PyErr_SetString(PyExc_ValueError, "Non-monotonic dup_ptr");
                goto done;
            }
        }
        for (int64_t k = 0; k < n_dup; k++) {
            if (p_dnst[k] < 0 || p_dnst[k] >= DstL.n_cols) {
                PyErr_SetString(PyExc_ValueError, "dup_new_st out of bounds");
                goto done;
            }
        }
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_transcode_rows(St, &DstL,
                             (o_srows != Py_None) ? p_srows : NULL,
                             (int64_t)n_out_rows_ll,
                             (OldG > 0) ? p_newst : NULL,
                             (o_dptr != Py_None) ? p_dptr : NULL,
                             (o_dptr != Py_None) ? p_dnst : NULL,
                             (uint64_t)want_mask_ull, nthreads,
                             &out_framed, &out_len, p_rlen, p_cnnz, p_ctot);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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

/* ---------------------------------------------------------------- 8. Compute Kernels (`ops_impl.h`) */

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
    size_t N = (size_t)St->n_rows, G = (size_t)St->L.n_cols;
    size_t g8 = 0u, n8 = 0u;
    if (sscm_checked_mul_sz(G, 8u, &g8) != 0 || sscm_checked_mul_sz(N, 8u, &n8) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const uint8_t *p_mask = NULL;
    uint64_t *p_gnnz = NULL, *p_gsum = NULL, *p_rmsum = NULL;
    double *p_gsumsq = NULL;

    if (sscm_scope_opt_ro(&sc, o_mask, G, 1u, "col_mask", (const void **)&p_mask) != 0 ||
        sscm_scope_opt_rw(&sc, o_gnnz, g8, 8u, "col_nnz", (void **)&p_gnnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_gsum, g8, 8u, "col_sum", (void **)&p_gsum) != 0 ||
        sscm_scope_opt_rw(&sc, o_gsumsq, g8, 8u, "col_sumsq", (void **)&p_gsumsq) != 0 ||
        sscm_scope_opt_rw(&sc, o_rmsum, n8, 8u, "row_mask_sum", (void **)&p_rmsum) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_scan_raw(St, (o_mask != Py_None) ? p_mask : NULL, nthreads, p_gnnz, p_gsum, p_gsumsq, p_rmsum);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    size_t m8 = 0u, k8 = 0u;
    if (sscm_checked_mul_sz(M, 8u, &m8) != 0 || sscm_checked_mul_sz(K, 8u, &k8) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    double *p_rs = NULL, *p_rss = NULL, *p_rmin = NULL, *p_rmax = NULL;
    double *p_cs = NULL, *p_css = NULL, *p_cmin = NULL, *p_cmax = NULL;
    int64_t *p_rn = NULL, *p_cn = NULL;

    if (sscm_scope_opt_rw(&sc, o_rs, m8, 8u, "row_sum", (void **)&p_rs) != 0 ||
        sscm_scope_opt_rw(&sc, o_rss, m8, 8u, "row_sumsq", (void **)&p_rss) != 0 ||
        sscm_scope_opt_rw(&sc, o_rn, m8, 8u, "row_nnz", (void **)&p_rn) != 0 ||
        sscm_scope_opt_rw(&sc, o_rmin, m8, 8u, "row_min", (void **)&p_rmin) != 0 ||
        sscm_scope_opt_rw(&sc, o_rmax, m8, 8u, "row_max", (void **)&p_rmax) != 0 ||
        sscm_scope_opt_rw(&sc, o_cs, k8, 8u, "col_sum", (void **)&p_cs) != 0 ||
        sscm_scope_opt_rw(&sc, o_css, k8, 8u, "col_sumsq", (void **)&p_css) != 0 ||
        sscm_scope_opt_rw(&sc, o_cn, k8, 8u, "col_nnz", (void **)&p_cn) != 0 ||
        sscm_scope_opt_rw(&sc, o_cmin, k8, 8u, "col_min", (void **)&p_cmin) != 0 ||
        sscm_scope_opt_rw(&sc, o_cmax, k8, 8u, "col_max", (void **)&p_cmax) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_reduce(&vo->store->St, &vo->V, nz_only, nthreads,
                     p_rs, p_rss, p_rn, p_rmin, p_rmax,
                     p_cs, p_css, p_cn, p_cmin, p_cmax);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    size_t m8 = 0u, m4 = 0u, k8 = 0u, k4 = 0u;
    if (sscm_checked_mul_sz(M, 8u, &m8) != 0 || sscm_checked_mul_sz(M, 4u, &m4) != 0 ||
        sscm_checked_mul_sz(K, 8u, &k8) != 0 || sscm_checked_mul_sz(K, 4u, &k4) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    uint64_t *p_rs = NULL, *p_cs = NULL;
    int64_t *p_rn = NULL, *p_cn = NULL;
    uint32_t *p_rmin = NULL, *p_rmax = NULL, *p_cmin = NULL, *p_cmax = NULL;

    if (sscm_scope_opt_rw(&sc, o_rs, m8, 8u, "row_sum", (void **)&p_rs) != 0 ||
        sscm_scope_opt_rw(&sc, o_rn, m8, 8u, "row_nnz", (void **)&p_rn) != 0 ||
        sscm_scope_opt_rw(&sc, o_rmin, m4, 4u, "row_min", (void **)&p_rmin) != 0 ||
        sscm_scope_opt_rw(&sc, o_rmax, m4, 4u, "row_max", (void **)&p_rmax) != 0 ||
        sscm_scope_opt_rw(&sc, o_cs, k8, 8u, "col_sum", (void **)&p_cs) != 0 ||
        sscm_scope_opt_rw(&sc, o_cn, k8, 8u, "col_nnz", (void **)&p_cn) != 0 ||
        sscm_scope_opt_rw(&sc, o_cmin, k4, 4u, "col_min", (void **)&p_cmin) != 0 ||
        sscm_scope_opt_rw(&sc, o_cmax, k4, 4u, "col_max", (void **)&p_cmax) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_reduce_u64(&vo->store->St, &vo->V, nthreads, p_rs, p_rn, p_rmin, p_rmax, p_cs, p_cn, p_cmin, p_cmax);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    Py_buffer *b_ns = sscm_scope_ro(&sc, o_ns, 0u, 4u, "ns");
    if (!b_ns) goto done;
    if ((b_ns->len % 4) != 0 || b_ns->len / 4 > 1000000) {
        PyErr_SetString(PyExc_ValueError, "ns must be int32 array");
        goto done;
    }
    int32_t nn = (int32_t)(b_ns->len / 4);
    size_t out_bytes = 0u;
    if (sscm_checked_mul3_sz((size_t)vo->V.n_out_rows, (size_t)nn, 8u, &out_bytes) != 0) goto done;
    double *p_out = NULL;
    if (sscm_scope_opt_rw(&sc, o_out, out_bytes, 8u, "out", (void **)&p_out) != 0 || !p_out) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out buffer cannot be None");
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_row_topn(&vo->store->St, &vo->V, (const int32_t *)b_ns->buf, nn, nthreads, p_out);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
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
    size_t m4 = 0u, KG_bytes = 0u, clip_bytes = 0u;
    if (sscm_checked_mul_sz(M, 4u, &m4) != 0 ||
        sscm_checked_mul3_sz((size_t)n_groups, G_out, 8u, &KG_bytes) != 0 ||
        (clip_per_group ? sscm_checked_mul3_sz((size_t)n_groups, G_out, 8u, &clip_bytes)
                        : sscm_checked_mul_sz(G_out, 8u, &clip_bytes)) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int32_t *p_codes = NULL;
    const double *p_clip = NULL;
    int64_t *p_nnz = NULL;
    double *p_sum = NULL, *p_sumsq = NULL;

    if (sscm_scope_opt_ro(&sc, o_codes, m4, 4u, "codes", (const void **)&p_codes) != 0 ||
        sscm_scope_opt_ro(&sc, o_clip, clip_bytes, 8u, "clip_hi", (const void **)&p_clip) != 0 ||
        sscm_scope_opt_rw(&sc, o_nnz, KG_bytes, 8u, "out_nnz", (void **)&p_nnz) != 0 ||
        sscm_scope_opt_rw(&sc, o_sum, KG_bytes, 8u, "out_sum", (void **)&p_sum) != 0 ||
        sscm_scope_opt_rw(&sc, o_sumsq, KG_bytes, 8u, "out_sumsq", (void **)&p_sumsq) != 0) {
        goto done;
    }
    if (M > 0u && !p_codes) {
        PyErr_SetString(PyExc_ValueError, "codes buffer required when n_out_rows > 0");
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_group_reduce(&vo->store->St, &vo->V,
                           (M > 0u) ? p_codes : NULL, n_groups,
                           (o_clip != Py_None) ? p_clip : NULL, clip_per_group, nz_only, nthreads,
                           p_nnz, p_sum, p_sumsq);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer *b_D = sscm_scope_matrix_ro(&sc, o_D, K, ncols, (int64_t)ldd_ll, esz, "D");
    Py_buffer *b_Y = b_D ? sscm_scope_matrix_rw(&sc, o_Y, M, ncols, (int64_t)ldy_ll, esz, "Y") : NULL;
    if (!b_D || !b_Y) {
        sscm_scope_release(&sc);
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul(&vo->store->St, &vo->V, b_D->buf, (int64_t)ldd_ll, ncols, dtype_tag, nthreads,
                     b_Y->buf, (int64_t)ldy_ll);
    SSCM_END_NOGIL(ts);

    sscm_scope_release(&sc);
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
    size_t min_ip = 0u, min_idx = 0u, min_dat = 0u;
    if (sscm_checked_add1_mul_sz((size_t)K, sizeof(int64_t), &min_ip) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, sizeof(int32_t), &min_idx) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, sizeof(double), &min_dat) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer *b_ip = sscm_scope_ro(&sc, o_ip, min_ip, 8u, "w_indptr");
    Py_buffer *b_idx = b_ip ? sscm_scope_ro(&sc, o_idx, min_idx, 4u, "w_indices") : NULL;
    Py_buffer *b_dat = b_idx ? sscm_scope_ro(&sc, o_dat, min_dat, 8u, "w_data") : NULL;
    Py_buffer *b_Y = b_dat ? sscm_scope_matrix_rw(&sc, o_Y, M, ncols, (int64_t)ldy_ll, esz, "Y") : NULL;
    if (!b_Y) {
        sscm_scope_release(&sc);
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul_sparse(&vo->store->St, &vo->V,
                            (const int64_t *)b_ip->buf, (const int32_t *)b_idx->buf, (const double *)b_dat->buf,
                            (int64_t)w_nnz_ll, ncols, dtype_tag, nthreads,
                            b_Y->buf, (int64_t)ldy_ll);
    SSCM_END_NOGIL(ts);

    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u, out_ip_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)K, 8u, &ip_sz) != 0 ||
        sscm_checked_mul_sz((size_t)m_nnz_ll, 4u, &idx_sz) != 0 ||
        sscm_checked_mul_sz((size_t)m_nnz_ll, 8u, &dat_sz) != 0 ||
        sscm_checked_add1_mul_sz((size_t)M, 8u, &out_ip_sz) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    const int64_t *p_ip = NULL;
    const int32_t *p_idx = NULL;
    const double *p_dat = NULL;
    int64_t *p_out_ip = NULL;

    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "m_indptr", (const void **)&p_ip) != 0 ||
        sscm_scope_opt_ro(&sc, o_idx, idx_sz, 4u, "m_indices", (const void **)&p_idx) != 0 ||
        sscm_scope_opt_ro(&sc, o_dat, dat_sz, 8u, "m_data", (const void **)&p_dat) != 0 ||
        sscm_scope_opt_rw(&sc, o_out_ip, out_ip_sz, 8u, "out_indptr", (void **)&p_out_ip) != 0 ||
        !p_ip || !p_out_ip || (m_nnz_ll > 0 && (!p_idx || !p_dat))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "matmul_sparse_csr buffers cannot be None");
        sscm_scope_release(&sc);
        return NULL;
    }

    void *idx_buf = NULL;
    uint8_t *dat_buf = NULL;
    size_t idx_bytes = 0u, dat_bytes = 0u;
    int is_i64 = 0, rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_matmul_sparse_csr(&vo->store->St, &vo->V,
                                p_ip, m_nnz_ll > 0 ? p_idx : NULL, m_nnz_ll > 0 ? p_dat : NULL,
                                (int64_t)m_nnz_ll, (int32_t)ncols, dtype_tag, nthreads,
                                p_out_ip, &idx_buf, &idx_bytes, &is_i64, &dat_buf, &dat_bytes);
    SSCM_END_NOGIL(ts);
    sscm_scope_release(&sc);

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
    size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)m_rows_ll, 8u, &ip_sz) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, 4u, &idx_sz) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, 8u, &dat_sz) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int64_t *p_ip = NULL;
    const int32_t *p_idx = NULL;
    const double *p_dat = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "w_indptr", (const void **)&p_ip) != 0 ||
        sscm_scope_opt_ro(&sc, o_idx, idx_sz, 4u, "w_indices", (const void **)&p_idx) != 0 ||
        sscm_scope_opt_ro(&sc, o_dat, dat_sz, 8u, "w_data", (const void **)&p_dat) != 0 ||
        !p_ip || (w_nnz_ll > 0 && (!p_idx || !p_dat))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "rmatmul_sparse buffers cannot be None");
        goto done;
    }
    Py_buffer *b_Y = sscm_scope_matrix_rw(&sc, o_Y, (int64_t)m_rows_ll, C, (int64_t)ldy_ll, esz, "Y");
    if (!b_Y) goto done;

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rspgemm_item_dispatch(
        &vo->store->St, &vo->V, (int64_t)m_rows_ll,
        p_ip, w_nnz_ll > 0 ? p_idx : NULL, w_nnz_ll > 0 ? p_dat : NULL,
        (int64_t)w_nnz_ll, dtype_tag, 0, nthreads,
        b_Y->buf, (int64_t)ldy_ll,
        NULL, NULL, NULL, NULL, NULL, NULL
    );
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)m_rows_ll, 8u, &ip_sz) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, 4u, &idx_sz) != 0 ||
        sscm_checked_mul_sz((size_t)w_nnz_ll, 8u, &dat_sz) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    const int64_t *p_ip = NULL;
    const int32_t *p_idx = NULL;
    const double *p_dat = NULL;
    int64_t *p_out_ip = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "w_indptr", (const void **)&p_ip) != 0 ||
        sscm_scope_opt_ro(&sc, o_idx, idx_sz, 4u, "w_indices", (const void **)&p_idx) != 0 ||
        sscm_scope_opt_ro(&sc, o_dat, dat_sz, 8u, "w_data", (const void **)&p_dat) != 0 ||
        sscm_scope_opt_rw(&sc, o_out_ip, ip_sz, 8u, "out_indptr", (void **)&p_out_ip) != 0 ||
        !p_ip || !p_out_ip || (w_nnz_ll > 0 && (!p_idx || !p_dat))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "rmatmul_sparse_csr buffers cannot be None");
        sscm_scope_release(&sc);
        return NULL;
    }

    void *idx_buf = NULL;
    uint8_t *dat_buf = NULL;
    size_t idx_bytes = 0u, dat_bytes = 0u;
    int is_i64 = 0, rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rspgemm_item_dispatch(
        &vo->store->St, &vo->V, (int64_t)m_rows_ll,
        p_ip, w_nnz_ll > 0 ? p_idx : NULL, w_nnz_ll > 0 ? p_dat : NULL,
        (int64_t)w_nnz_ll, dtype_tag, 1, nthreads,
        NULL, 0, p_out_ip, &idx_buf, &idx_bytes, &is_i64, &dat_buf, &dat_bytes
    );
    SSCM_END_NOGIL(ts);
    sscm_scope_release(&sc);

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

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer *b_U = sscm_scope_matrix_ro(&sc, o_U, M, ncols, (int64_t)ldu_ll, esz, "U");
    Py_buffer *b_Z = b_U ? sscm_scope_matrix_rw(&sc, o_Z, K, ncols, (int64_t)ldz_ll, esz, "Z") : NULL;
    if (!b_U || !b_Z) {
        sscm_scope_release(&sc);
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_rmatmul(&vo->store->St, &vo->V, b_U->buf, (int64_t)ldu_ll, ncols, dtype_tag, nthreads,
                      b_Z->buf, (int64_t)ldz_ll);
    SSCM_END_NOGIL(ts);

    sscm_scope_release(&sc);
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_to_csr_indptr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL;
    int nz_only = 0, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpiO", &view_obj, &nz_only, &nthreads, &o_ip)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t ip_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)vo->V.n_out_rows, 8u, &ip_sz) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int64_t *p_ip = NULL;
    if (sscm_scope_opt_rw(&sc, o_ip, ip_sz, 8u, "out_indptr", (void **)&p_ip) != 0 || !p_ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out_indptr cannot be None");
        sscm_scope_release(&sc);
        return NULL;
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csr_indptr(&vo->store->St, &vo->V, nz_only, nthreads, p_ip);
    SSCM_END_NOGIL(ts);
    int64_t total_nnz = p_ip[vo->V.n_out_rows];
    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)vo->V.n_out_rows, 8u, &ip_sz) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int64_t *ip = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "indptr", (const void **)&ip) != 0 || !ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "indptr cannot be None");
        goto done;
    }
    int64_t nnz = ip[vo->V.n_out_rows];
    if (nnz < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        goto done;
    }
    size_t idx_esz = idx_i64 ? 8u : 4u;
    if (sscm_checked_mul_sz((size_t)nnz, idx_esz, &idx_sz) != 0 ||
        sscm_checked_mul_sz((size_t)nnz, esz, &dat_sz) != 0) {
        goto done;
    }
    void *p_idx = NULL, *p_dat = NULL;
    if (sscm_scope_opt_rw(&sc, o_idx, idx_sz, idx_esz, "out_indices", &p_idx) != 0 ||
        sscm_scope_opt_rw(&sc, o_dat, dat_sz, esz, "out_data", &p_dat) != 0 ||
        (nnz > 0 && (!p_idx || !p_dat))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out_indices/out_data cannot be None");
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csr_fill(&vo->store->St, &vo->V, nz_only, ip, p_idx, idx_i64 ? 1 : 0, p_dat, out_kind, nthreads);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, nnz4 = 0u, bw4 = 0u, b4 = 0u;
    if (sscm_checked_add1_mul_sz(B, 8u, &ip_sz) != 0 ||
        sscm_checked_mul3_sz(B, W, 4u, &bw4) != 0 ||
        sscm_checked_mul_sz(B, 4u, &b4) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int64_t *p_ip = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "indptr", (const void **)&p_ip) != 0 || !p_ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "indptr cannot be None");
        goto done;
    }
    int64_t nnz = p_ip[B];
    if (nnz < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        goto done;
    }
    if (sscm_checked_mul_sz((size_t)nnz, 4u, &nnz4) != 0) goto done;

    const int32_t *p_idx = NULL;
    const float *p_dat = NULL;
    int32_t *p_tids = NULL, *p_tlens = NULL;
    float *p_tvals = NULL;
    if (sscm_scope_opt_ro(&sc, o_idx, nnz4, 4u, "indices", (const void **)&p_idx) != 0 ||
        sscm_scope_opt_ro(&sc, o_dat, nnz4, 4u, "data_f32", (const void **)&p_dat) != 0 ||
        sscm_scope_opt_rw(&sc, o_tids, bw4, 4u, "tok_ids", (void **)&p_tids) != 0 ||
        sscm_scope_opt_rw(&sc, o_tvals, bw4, 4u, "tok_vals", (void **)&p_tvals) != 0 ||
        sscm_scope_opt_rw(&sc, o_tlens, b4, 4u, "lengths", (void **)&p_tlens) != 0) {
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_pack_csr_tokens((int64_t)B, (int64_t)W, p_ip, p_idx, p_dat, rank_top, p_tids, p_tvals, p_tlens);
    SSCM_END_NOGIL(ts);
    if (rc != SSCM_OK) (void)sscm_raise_rc(rc, "pack_csr_tokens");

done:
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject *py_to_csc_indptr(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *view_obj = NULL, *o_ip = NULL;
    int nz_only = 0, nthreads = 1;
    if (!PyArg_ParseTuple(args, "OpiO", &view_obj, &nz_only, &nthreads, &o_ip)) return NULL;
    CoreViewObject *vo = NULL;
    if (sscm_check_view(view_obj, &vo) != 0) return NULL;
    size_t ip_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)vo->V.n_out_cols, 8u, &ip_sz) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int64_t *p_ip = NULL;
    if (sscm_scope_opt_rw(&sc, o_ip, ip_sz, 8u, "out_indptr", (void **)&p_ip) != 0 || !p_ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out_indptr cannot be None");
        sscm_scope_release(&sc);
        return NULL;
    }
    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csc_indptr(&vo->store->St, &vo->V, nz_only, nthreads, p_ip);
    SSCM_END_NOGIL(ts);
    int64_t total_nnz = p_ip[vo->V.n_out_cols];
    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u;
    if (sscm_checked_add1_mul_sz((size_t)vo->V.n_out_cols, 8u, &ip_sz) != 0) return NULL;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int64_t *ip = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "indptr", (const void **)&ip) != 0 || !ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "indptr cannot be None");
        goto done;
    }
    int64_t nnz = ip[vo->V.n_out_cols];
    if (nnz < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative nnz in indptr");
        goto done;
    }
    size_t idx_esz = idx_i64 ? 8u : 4u;
    if (sscm_checked_mul_sz((size_t)nnz, idx_esz, &idx_sz) != 0 ||
        sscm_checked_mul_sz((size_t)nnz, esz, &dat_sz) != 0) {
        goto done;
    }
    void *p_idx = NULL, *p_dat = NULL;
    if (sscm_scope_opt_rw(&sc, o_idx, idx_sz, idx_esz, "out_indices", &p_idx) != 0 ||
        sscm_scope_opt_rw(&sc, o_dat, dat_sz, esz, "out_data", &p_dat) != 0 ||
        (nnz > 0 && (!p_idx || !p_dat))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out_indices/out_data cannot be None");
        goto done;
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_csc_fill(&vo->store->St, &vo->V, nz_only, ip, p_idx, idx_i64 ? 1 : 0, p_dat, out_kind, nthreads);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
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
    size_t total_bytes = 0u;
    if (sscm_checked_mul3_sz((size_t)vo->V.n_out_rows, (size_t)vo->V.n_out_cols, esz, &total_bytes) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    void *p_out = NULL;
    if (sscm_scope_opt_rw(&sc, o_out, total_bytes, esz, "out", &p_out) != 0 || (total_bytes > 0u && !p_out)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "out buffer cannot be None");
        sscm_scope_release(&sc);
        return NULL;
    }

    int rc = SSCM_OK;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_to_dense(&vo->store->St, &vo->V, p_out, out_kind, col_major, nthreads);
    SSCM_END_NOGIL(ts);

    sscm_scope_release(&sc);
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
    size_t ip_sz = 0u, dat_sz = 0u, gram_sz = 0u;
    size_t esz = is_f32 ? 4u : 8u;
    if (sscm_checked_add1_mul_sz((size_t)nrows_ll, 8u, &ip_sz) != 0 ||
        sscm_checked_mul3_sz((size_t)ncols, (size_t)ncols, 8u, &gram_sz) != 0) {
        return NULL;
    }

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    int rc = SSCM_OK;
    const int64_t *ip = NULL;
    if (sscm_scope_opt_ro(&sc, o_ip, ip_sz, 8u, "indptr", (const void **)&ip) != 0 || !ip) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "indptr cannot be None");
        goto done;
    }
    Py_buffer *b_idx = sscm_scope_ro(&sc, o_idx, 0u, 4u, "indices");
    if (!b_idx) goto done;
    if ((b_idx->len % 4) != 0) {
        PyErr_SetString(PyExc_ValueError, "indices must be int32");
        goto done;
    }
    int64_t nnz = (int64_t)(b_idx->len / 4);
    if (sscm_checked_mul_sz((size_t)nnz, esz, &dat_sz) != 0) goto done;

    const void *p_dat = NULL;
    double *p_gram = NULL;
    if (sscm_scope_opt_ro(&sc, o_dat, dat_sz, esz, "data", &p_dat) != 0 ||
        sscm_scope_opt_rw(&sc, o_gram, gram_sz, 8u, "accum_gram", (void **)&p_gram) != 0 ||
        (nnz > 0 && !p_dat) || (ncols > 0 && !p_gram)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "gram_csr buffers cannot be None");
        goto done;
    }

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
    const int32_t *idx = (const int32_t *)b_idx->buf;
    for (int64_t p = ip[0]; p < ip[nrows_ll]; p++) {
        if (idx[p] < 0 || idx[p] >= ncols) {
            PyErr_SetString(PyExc_IndexError, "CSR column index out of bounds in gram_csr");
            goto done;
        }
    }

    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_gram_csr((int64_t)nrows_ll, ncols, ip, idx, p_dat, is_f32 ? 1 : 0, nthreads, p_gram);
    SSCM_END_NOGIL(ts);

done:
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_pack_grid_rows(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *store_obj = NULL, *o_rows = NULL, *o_out = NULL, *o_rbo = NULL, *o_cnnz = NULL;
    int nthreads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOi", &store_obj, &o_rows, &o_out, &o_rbo, &o_cnnz, &nthreads)) {
        return NULL;
    }
    CoreStoreObject *so = NULL;
    if (sscm_check_store(store_obj, &so) != 0) return NULL;
    const sscm_store *St = &so->St;
    if (St->L.tile_height_shift > 0u) {
        PyErr_SetString(PyExc_ValueError, "pack_grid_rows requires tile_height == 1; compact with tile_height=1 first");
        return NULL;
    }
    const int64_t N = St->n_rows;

    sscm_buf_scope sc;
    sscm_scope_init(&sc);
    Py_buffer b_out;
    memset(&b_out, 0, sizeof(b_out));
    int h_out = 0, rc = SSCM_OK;
    int64_t out_bytes = 0;

    Py_buffer *b_rows = sscm_scope_ro(&sc, o_rows, 0u, 8u, "rows");
    if (!b_rows) goto done;
    if ((b_rows->len % 8) != 0) {
        PyErr_SetString(PyExc_ValueError, "rows must be a C-contiguous int64 buffer");
        goto done;
    }
    size_t B = (size_t)(b_rows->len / 8);
    size_t rbo_sz = 0u, cnnz_sz = 0u;
    if (sscm_checked_add1_mul_sz(B, 8u, &rbo_sz) != 0 || sscm_checked_mul_sz(B, 4u, &cnnz_sz) != 0) goto done;

    uint64_t *rbo = NULL;
    uint32_t *cnnz = NULL;
    if (sscm_scope_opt_rw(&sc, o_rbo, rbo_sz, 8u, "out_rbo", (void **)&rbo) != 0 ||
        sscm_scope_opt_rw(&sc, o_cnnz, cnnz_sz, 4u, "out_gr_nnz", (void **)&cnnz) != 0) {
        goto done;
    }
    if (!rbo || (B > 0u && !cnnz)) {
        PyErr_SetString(PyExc_ValueError, "out_rbo and out_gr_nnz buffers are required");
        goto done;
    }
    if (PyObject_GetBuffer(o_out, &b_out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) goto done;
    h_out = 1;

    const int64_t *rows = (const int64_t *)b_rows->buf;
    SSCM_BEGIN_NOGIL(ts);
    rc = sscm_pack_grid_rows_core(
        St, rows, B, (uint8_t *)b_out.buf, (size_t)b_out.len, rbo, cnnz, nthreads, &out_bytes
    );
    SSCM_END_NOGIL(ts);
    if (rc == SSCM_EINVAL) {
        for (size_t i = 0; i < B; i++) {
            int64_t r = rows[i];
            if (r < 0 || r >= N) {
                PyErr_Format(PyExc_IndexError, "Row index %lld out of bounds for %lld rows", (long long)r, (long long)N);
                break;
            }
        }
    }

done:
    sscm_rel_buf(&b_out, h_out);
    sscm_scope_release(&sc);
    if (PyErr_Occurred()) return NULL;
    if (rc != SSCM_OK) return sscm_raise_rc(rc, NULL);
    return PyLong_FromLongLong((long long)out_bytes);
}

/* ---------------------------------------------------------------- 9. Module Definition & Initialization */

static PyMethodDef sscm_module_methods[] = {
    {"set_exception_types", py_set_exception_types, METH_VARARGS, "Inject canonical Python exception classes into this C backend."},
    {"cpu_features", py_cpu_features, METH_NOARGS, "Return runtime CPU ISA feature flags and compiled backend name."},
    {"set_thread_budget", py_set_thread_budget, METH_VARARGS, "Set global worker thread pool concurrency budget."},
    {"pool_stats", py_pool_stats, METH_VARARGS, "Return (workers, active, peak, calls) thread pool stats."},
    {"pool_arena_bytes", py_pool_arena_bytes, METH_NOARGS, "Return total resident byte capacity across worker and spare thread-pool arenas."},
    {"bucket_rows_by_pipe", py_bucket_rows_by_pipe, METH_VARARGS, "O(n) counting-bucket row splitter by pipeline ID."},
    {"encode_dict_f64", py_encode_dict_f64, METH_VARARGS, "Encode low-cardinality float64 vector into unified SSCMSV01 succinct buffer."},
    {"svec_validate", py_svec_validate, METH_VARARGS, "Validate SSCMSV01 buffer and return (n_rows, n_dict, mode)."},
    {"svec_to_f64", py_svec_to_f64, METH_VARARGS, "Materialize SSCMSV01 buffer into float64 array."},
    {"svec_at", py_svec_at, METH_VARARGS, "O(1) single-element float64 lookup in SSCMSV01 buffer."},
    {"svec_slice_contig", py_svec_slice_contig, METH_VARARGS, "Contiguous slice of SSCMSV01 buffer."},
    {"svec_gather", py_svec_gather, METH_VARARGS, "Random-access gather on SSCMSV01 buffer."},
    {"svec_wrap_codes", py_svec_wrap_codes, METH_VARARGS, "Re-encode or materialize uint16 codes + dict_bytes."},
    {"scan_csr_chunk", py_scan_csr_chunk, METH_VARARGS, "Validate CSR counts and accumulate per-row/per-column statistics."},
    {"encode_csr_payload", py_encode_csr_payload, METH_VARARGS, "Encode CSR rows into SSCM compressed grid-row payload bytes."},
    {"frame_data_chunks", py_frame_data_chunks, METH_VARARGS, "Frame payload chunk(s) into a padded SSCMDAT\\x01 stream."},
    {"build_aux", py_build_aux, METH_VARARGS, "Build complete SSCMAUX\\x01 metadata stream."},
    {"unpack_aux_sections", py_unpack_aux_sections, METH_VARARGS, "Validate and unpack SSCMAUX\\x01 sections for selective row reads."},
    {"shuffle_frame_rows", py_shuffle_frame_rows, METH_VARARGS, "Gather compressed rows in parallel into a framed SSCMDAT\\x01 stream."},
    {"scan_store_subset", py_scan_store_subset, METH_VARARGS, "Scan compressed Store subset for column stats and max_value."},
    {"transcode_rows", py_transcode_rows, METH_VARARGS, "Transcode compressed rows/cols directly into a new framed SSCMDAT\\x01 stream."},
    {"scan_raw", py_scan_raw, METH_VARARGS, "Single-pass raw store scanner for row/column totals and moments."},
    {"reduce", (PyCFunction)(void (*)(void))py_reduce, METH_VARARGS | METH_KEYWORDS, "Fused row/column sum, sumsq, nnz, min, and max over a CoreView."},
    {"reduce_u64", (PyCFunction)(void (*)(void))py_reduce_u64, METH_VARARGS | METH_KEYWORDS, "Exact uint64/uint32 reductions over an untransformed CoreView."},
    {"row_topn", py_row_topn, METH_VARARGS, "Top-N values per row (exact 64-bin L1 histogram on raw counts)."},
    {"group_reduce", py_group_reduce, METH_VARARGS, "Grouped per-column nnz, sum, and sumsq with automatic RAM cap."},
    {"matmul", py_matmul, METH_VARARGS, "SpMM / SpMV: Y = View @ D."},
    {"matmul_sparse", py_matmul_sparse, METH_VARARGS, "Sparse-RHS SpMM: Y_dense = View @ W_csr."},
    {"matmul_sparse_csr", py_matmul_sparse_csr, METH_VARARGS, "Sparse x Sparse SpGEMM: Y_csr = View @ M_csr."},
    {"rmatmul_sparse", py_rmatmul_sparse, METH_VARARGS, "Left Sparse SpMM: Y_dense = W_csr @ View."},
    {"rmatmul_sparse_csr", py_rmatmul_sparse_csr, METH_VARARGS, "Left Sparse x Sparse SpGEMM: Y_csr = W_csr @ View."},
    {"rmatmul", py_rmatmul, METH_VARARGS, "Transposed SpMM / SpMV: Z = View.T @ U."},
    {"to_csr", py_to_csr, METH_VARARGS, "Unified single-pass canonical CSR materializer."},
    {"to_csr_indptr", py_to_csr_indptr, METH_VARARGS, "Compute exact CSR indptr for a CoreView."},
    {"to_csr_fill", py_to_csr_fill, METH_VARARGS, "Populate canonical sorted CSR indices and data."},
    {"pack_csr_tokens", py_pack_csr_tokens, METH_VARARGS, "Pack CSR batch arrays into padded [B, width] token arrays."},
    {"to_csc_indptr", py_to_csc_indptr, METH_VARARGS, "Compute exact CSC indptr for a CoreView."},
    {"to_csc_fill", py_to_csc_fill, METH_VARARGS, "Populate canonical sorted CSC indices and data."},
    {"to_dense", py_to_dense, METH_VARARGS, "Materialize dense row-major or col-major array."},
    {"gram_csr", py_gram_csr, METH_VARARGS, "Accumulate symmetric CSR Gram matrix X.T @ X."},
    {"pack_grid_rows", py_pack_grid_rows, METH_VARARGS, "Zero-decode parallel gather of grid-row chunks into a preallocated host/pinned buffer."},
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
    if (!SscmUnsupportedVersionError) {
        SscmUnsupportedVersionError = PyErr_NewException(
            "sscm." SSCM_MOD_NAME ".UnsupportedVersionError", PyExc_ValueError, NULL
        );
        if (!SscmUnsupportedVersionError) return -1;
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
        PyModule_AddObjectRef(m, "UnsupportedVersionError", SscmUnsupportedVersionError) < 0 ||
        PyModule_AddObjectRef(m, "SscmBytes", SscmBytesType) < 0 ||
        PyModule_AddObjectRef(m, "FrameBuilder", FrameBuilderType) < 0 ||
        PyModule_AddObjectRef(m, "CoreStore", CoreStoreType) < 0 ||
        PyModule_AddObjectRef(m, "CoreView", CoreViewType) < 0) {
        return -1;
    }

    PyObject *c_api_cap = PyCapsule_New((void *)&SSCM_C_API_V1, SSCM_C_API_CAPSULE_NAME, NULL);
    if (!c_api_cap) return -1;
    int cap_rc = PyModule_AddObjectRef(m, "_C_API", c_api_cap);
    Py_DECREF(c_api_cap);
    if (cap_rc < 0) return -1;

    #define MCONST(name, val) if (PyModule_AddIntConstant(m, name, (long)(val)) < 0) return -1
    MCONST("ABI_VERSION", SSCM_ABI_VERSION);
    MCONST("HEADER_BYTES", SSCM_HEADER_BYTES);
    MCONST("PAD_BYTES", SSCM_PAD);
    MCONST("MAX_GRID_COLS", SSCM_MAX_GRID_COLS);
    MCONST("MAX_K", SSCM_MAX_K);
    MCONST("MAX_OPS", SSCM_MAX_OPS);
    MCONST("MAX_TILE_HEIGHT_SHIFT", SSCM_MAX_TILE_HEIGHT_SHIFT);
    MCONST("MAX_TILE_HEIGHT", SSCM_MAX_TILE_HEIGHT);
    MCONST("FLAG_COL_NNZ_EXACT", SSCM_FLAG_COL_NNZ_EXACT);
    MCONST("FLAG_HAS_ROW_ORDER", SSCM_FLAG_HAS_ROW_ORDER);
    MCONST("FLAG_MULTIROW_TILES", SSCM_FLAG_MULTIROW_TILES);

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
    MCONST("EVAL_LUT", SSCM_EVAL_LUT);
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
