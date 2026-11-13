# `cscm` — Compressed Sparse Count Matrix (`v1.0`)

`cscm` (`CSCMMatrix`) is a general-purpose compressed sparse non-negative integer count matrix format (`S2c`) and compute runtime for Python, `AnnData`, and `Scanpy`.

## Core Capabilities

- **Row-addressable `S2c` compression (`~4.7–6.2 bits/nnz`):** Combines frequency-ordered dense bitmap segments (`Bitmap-64`) with adaptive sparse segments (`EF-64`, `Absent-EF-64`, `Rice-64`), `c == 1` singleton elision, and `64`-byte tail-padded `xxh64`-checksummed streams (`CSCMDAT\x01` + `CSCMAUX\x01`).
- **Canonicalizing two-layer lazy transformations:** Evaluates zero-preserving pipelines (`Diag(r_post) * phi_core(X) * Diag(c_post)`) on the fly via per-row 16-entry lookup tables (`TIER_FAST_LUT16`) and handles structured additive offsets (`LowRankOffset`, `GroupOffset`) algebraically via BLAS and exact cross-term identities without densifying `N x G`.
- **Self-contained RAM & proactive OOM guards:** Owns validated buffers independently of HDF5/Zarr lifetimes, compacts slice views on `.copy()` without CSR intermediates, and checks materializations against `decode_limit`.
- **Three introspection surfaces:**
  - `repr(X)` — concise 2-line summary for interactive exploration.
  - `X.check_performance()` — structured report strictly separating value-preserving actions (`[SAME OUTPUT]`) from order-sensitive mathematical explanations (`[INFO — ORDER MATTERS]`).
  - `X.diagnostics()` — privacy-safe technical bug-report telemetry containing zero feature names, cell IDs, paths, or values.
