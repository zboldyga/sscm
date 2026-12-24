# Downstream C Extension ABI (`c_api.h`)

SSCM exposes a versioned, zero-link-dependency C function-pointer table (`sscm_c_api_v1`) through a Python `PyCapsule` named `"sscm._C_API"` (`SSCM_C_API_CAPSULE_NAME`), paired with a single standalone C11/C++ header (`c_api.h`) discoverable via [`sscm.get_include()`](../python/runtime.md#sscm.get_include).

Downstream compiled packages (such as statistical testing, spatial autocorrelation, or custom graph/kernel extensions) can stream decoded `float64` sparse rows across SSCM's persistent fork-safe C11 thread pool without materializing a `scipy.sparse.csr_matrix` or linking against `_sscm.abi3.so`.

---

## Build Configuration (`sscm.get_include()`)

Add `sscm.get_include()` to `include_dirs` in `setup.py` (or Meson / CMake) and `#include <c_api.h>`:

```python
from setuptools import Extension, setup
import sscm

ext = Extension(
    "my_pkg._ext",
    sources=["src/my_ext.c"],
    include_dirs=[sscm.get_include()],
    py_limited_api=True,
    define_macros=[("Py_LIMITED_API", "0x030B0000")],
)
setup(name="my_pkg", ext_modules=[ext])
```

`c_api.h` uses only `<stddef.h>`, `<stdint.h>`, and an opaque `PyObject` forward declaration when `<Python.h>` has not been included, so it compiles cleanly in both Python C-API translation units (`Py_LIMITED_API`) and pure headless C11 worker modules.

---

## Loading the Capsule & Decoding Rows in Parallel

1. **Obtain a Python `CoreView`** on the caller side via `view = X.core_view(force_f64=True)` (returns `None` if `X` is transposed, multi-pipeline, or carries a non-strippable dense additive `Offset`; pass `strip_constant_col_offset=True` if your kernel handles constant column shifts separately).
2. **Import `sscm_c_api_v1`** in C via `PyCapsule_Import(SSCM_C_API_CAPSULE_NAME, 0)` (falling back to `sscm._lib.C_API` via `PyCapsule_GetPointer` if needed) and verify `api->api_version == SSCM_C_API_VERSION`.
3. **Unwrap the `CoreView` while holding the GIL** with `api->unwrap_view(view_obj, &handle, &n_rows, &n_cols, &max_slots, &has_dup_cols)` and query `row_cap = api->row_buf_cap(handle)`.
4. **Release the GIL (`Py_BEGIN_ALLOW_THREADS`) and dispatch `api->parallel_for`**, requesting `extra_scratch_bytes` per worker thread so `out_cols` and `out_vals` are carved in `O(1)` from SSCM's persistent 64-byte-aligned worker arenas with zero `malloc`/`free` inside your loop.

```c
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <c_api.h>

static const sscm_c_api_v1 *load_sscm_c_api(void) {
    const sscm_c_api_v1 *api =
        (const sscm_c_api_v1 *)PyCapsule_Import("sscm._C_API", 0);
    if (!api) {
        PyErr_Clear();
        PyObject *lib = PyImport_ImportModule("sscm._lib");
        if (!lib) return NULL;
        PyObject *cap = PyObject_GetAttrString(lib, "C_API");
        Py_DECREF(lib);
        if (!cap) return NULL;
        api = (const sscm_c_api_v1 *)PyCapsule_GetPointer(cap, SSCM_C_API_CAPSULE_NAME);
        Py_DECREF(cap);
        if (!api) return NULL;
    }
    if (api->api_version != SSCM_C_API_VERSION) {
        PyErr_SetString(PyExc_RuntimeError, "SSCM C-API version mismatch");
        return NULL;
    }
    return api;
}

typedef struct {
    const sscm_c_api_v1 *api;
    size_t row_cap;
    double *row_sums;
} row_sum_ctx;

static void row_sum_worker(
    void *vctx,
    int64_t row,
    int slot,
    sscm_row_cursor *cursor,
    void *extra_scratch
) {
    (void)slot;
    row_sum_ctx *ctx = (row_sum_ctx *)vctx;
    if (ctx->api->should_stop(cursor)) return;

    double *vals = (double *)extra_scratch;
    int32_t *cols = (int32_t *)(vals + ctx->row_cap);

    size_t nnz = ctx->api->decode_row_f64(cursor, row, cols, vals);
    if (nnz == (size_t)-1) return; /* error already recorded on cursor */

    double acc = 0.0;
    for (size_t j = 0; j < nnz; j++) {
        acc += vals[j];
    }
    ctx->row_sums[row] = acc;
}
```

---

## Thread-Safety, Lifetime & Error-Code Contract

- **GIL & Lifetime:** `unwrap_view` must be called with the GIL held, and the caller must keep a strong reference to `view_obj` until `parallel_for` returns. `parallel_for`, `row_buf_cap`, `decode_row_f64`, `should_stop`, and `set_error` require zero Python C-API calls and execute safely with the GIL released.
- **Cursor Scope:** Each `sscm_row_cursor *` and `extra_scratch` pointer passed to `sscm_ext_item_fn` is private to that worker thread for the duration of the callback. Never share a cursor across threads or retain its pointer after `parallel_for` finishes.
- **Duplicate Columns (`has_dup_cols`):** When `out_has_dup_cols == 0`, `decode_row_f64` emits distinct logical output column indices `0 <= out_cols[j] < n_cols` (strictly ascending when the view's column selection is monotone). When `out_has_dup_cols != 0` (e.g. `X[:, [2, 0, 2]]`), a stored entry may emit multiple output column entries bounded by `row_buf_cap(handle)`.
- **Status Codes Returned by `parallel_for`:**
    - `0` (`SSCM_OK`): All `n_items` completed cleanly.
    - `-1` (`SSCM_EINVAL`): Invalid argument or out-of-range row index passed to `decode_row_f64`.
    - `-2` (`SSCM_ENOMEM`): Scratch arena or metadata allocation failed.
    - `-3` (`SSCM_ECORRUPT`): Corrupt compressed bitstream encountered during row decode.
    - `-4` (`SSCM_EINTR`): Interrupted by `SIGINT` (`KeyboardInterrupt`).

---

<!-- AUTO_C_API_REFERENCE -->
