/**
 * @file c_api.h
 * @brief Public ABI-stable row-cursor C-API (`v1`) for downstream C/C++ extensions.
 *
 * Exposes thread-parallel row decoding (`decode_row_f64`) and arena-backed worker dispatch
 * (`parallel_for`) over an `SSCMMatrix.core_view(...)` handle without linking against
 * SSCM's internal C extension binary or requiring `<Python.h>` in headless translation units.
 * Locate this header at build time via `sscm.get_include()`.
 */
#ifndef SSCM_C_API_H
#define SSCM_C_API_H

#ifndef Py_PYTHON_H
struct _object;
typedef struct _object PyObject;
#endif
#include <stddef.h>
#include <stdint.h>

/**
 * Canonical `PyCapsule` name identifying `sscm_c_api_v1` function-table pointers
 * (`"sscm._C_API"`). Pass to `PyCapsule_Import(SSCM_C_API_CAPSULE_NAME, 0)` or
 * `PyCapsule_GetPointer(capsule_obj, SSCM_C_API_CAPSULE_NAME)`.
 */
#define SSCM_C_API_CAPSULE_NAME "sscm._C_API"

/**
 * Public C-API struct layout version (`1u`). Always verify
 * `api->api_version == SSCM_C_API_VERSION` before invoking function pointers.
 */
#define SSCM_C_API_VERSION      1u

/**
 * Opaque handle representing a validated C `CoreView` (`sscm_store` + Layer-1 `sscm_view`).
 * Obtained via `sscm_c_api_v1.unwrap_view` and valid for the lifetime of the Python `CoreView` object.
 */
typedef struct sscm_view_handle sscm_view_handle;

/**
 * Opaque per-worker row-decoding cursor owning thread-local tile buffers, multi-row tile
 * caches (`tile_height > 1`), per-row `< 64` transform lookup tables, and atomic cancellation state.
 * Valid only within the invocation of an `sscm_ext_item_fn` worker callback on its assigned thread.
 */
typedef struct sscm_row_cursor  sscm_row_cursor;

/**
 * Worker callback invoked by `sscm_c_api_v1.parallel_for` for each work item `0 <= item < n_items`.
 *
 * @param ctx           Caller-supplied opaque context pointer passed to `parallel_for`.
 * @param item          Work-item index in `[0, n_items)`.
 * @param slot          Worker slot index in `[0, max_slots)` suitable for indexing per-thread accumulators.
 * @param cursor        Thread-local row cursor for `decode_row_f64`, `should_stop`, and `set_error`.
 * @param extra_scratch 64-byte-aligned per-worker scratch buffer of at least `extra_scratch_bytes` bytes
 *                      (or `NULL` when `extra_scratch_bytes == 0`).
 */
typedef void (*sscm_ext_item_fn)(
    void *ctx,
    int64_t item,
    int slot,
    sscm_row_cursor *cursor,
    void *extra_scratch
);

/**
 * Alias for `sscm_ext_item_fn` retained for C11 core and C-API source compatibility.
 */
typedef sscm_ext_item_fn sscm_c_api_item_fn;

/**
 * ABI-stable v1 dispatch table exported inside the `"sscm._C_API"` `PyCapsule`.
 */
typedef struct {
    /** Struct ABI version; guaranteed to equal `SSCM_C_API_VERSION` (`1u`) for v1 providers. */
    uint32_t api_version; /* SSCM_C_API_VERSION == 1 */

    /**
     * Validate a Python `CoreView` object (from `X.core_view(force_f64=True)`) and extract its
     * opaque C handle and view geometry. Must be called while holding the Python GIL.
     *
     * Returns `0` on success, or `-1` with a Python `TypeError` set if `view_obj` is not a `CoreView`
     * from the same ISA backend. Any `out_*` metadata pointer may be `NULL` if not needed.
     */
    int (*unwrap_view)(
        PyObject *view_obj,
        const sscm_view_handle **out_handle,
        int64_t *out_n_rows,
        int64_t *out_n_cols,
        int *out_max_slots,
        int *out_has_dup_cols
    );

    /**
     * Execute `fn(ctx, item, slot, cursor, extra_scratch)` across `item in [0, n_items)` on SSCM's
     * persistent fork-safe C11 worker pool using up to `nthreads` threads.
     *
     * May be called with the Python GIL released (`Py_BEGIN_ALLOW_THREADS`). Pass `handle == NULL`
     * for pure parallel compute jobs without row decoding. Returns `0` (`SSCM_OK`) on success or a
     * negative `SSCM_E*` status code (`-1` `EINVAL`, `-2` `ENOMEM`, `-3` `ECORRUPT`, `-4` `EINTR`).
     */
    int (*parallel_for)(
        const sscm_view_handle *handle,
        int64_t n_items,
        int nthreads,
        size_t extra_scratch_bytes,
        sscm_ext_item_fn fn,
        void *ctx
    );

    /**
     * Poll whether the active `parallel_for` job has been cancelled due to `SIGINT` (`20 ms` hook)
     * or a worker error reported via `set_error`. Returns non-zero when the worker should abort early.
     */
    int (*should_stop)(sscm_row_cursor *cursor);

    /**
     * Atomically record a non-zero negative error code (`-1` `EINVAL`, `-2` `ENOMEM`, `-3` `ECORRUPT`)
     * on the enclosing `parallel_for` job (first writer wins) and signal sibling workers to stop.
     */
    void (*set_error)(sscm_row_cursor *cursor, int err_code);

    /**
     * Decode logical view row `ro` (`0 <= ro < n_rows`) into caller buffers `out_cols` and `out_vals`.
     *
     * Both `out_cols` (required) and `out_vals` (optional; pass `NULL` when values are constant `1.0`
     * or only column indices are needed) must have capacity `>= row_buf_cap(handle)`. Applies row/column
     * subsetting, `phi_core`, `r_post`, `c_post`, and target view rounding (`vt`).
     *
     * Returns the number of emitted entries `nnz_row` (`0 <= nnz_row <= row_buf_cap(handle)`), or
     * `(size_t)-1` on bounds/corruption error (recording the error code on `cursor`).
     */
    size_t (*decode_row_f64)(
        sscm_row_cursor *cursor,
        int64_t ro,
        int32_t *out_cols,
        double *out_vals
    );

    /**
     * Return the tight upper bound (`>= 1`) on the number of `(col, val)` entries that `decode_row_f64`
     * can emit for any single row of `handle` (accounting for `max_grid_row_nnz` and duplicate columns).
     */
    size_t (*row_buf_cap)(const sscm_view_handle *handle);
} sscm_c_api_v1;

#endif /* SSCM_C_API_H */
