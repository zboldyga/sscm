# Unified & Backed I/O

High-level [`sscm.read`](#sscm.read) and [`sscm.write`](#sscm.write) entrypoints, zero-payload-read [`BackedSSCMMatrix`](#sscm.BackedSSCMMatrix) and [`BackedAnnData`](#sscm.BackedAnnData) views, and low-level HDF5 / Zarr / `.sscm` container element functions in [`sscm.io`](#sscm.io).

- **Unified container support:** Works seamlessly across `.h5ad` (HDF5), `.zarr` (Zarr v2 and v3), standalone `.sscm` store directories (`data.bin` + `aux.bin`), and open `h5py` / `zarr` groups.
- **Zero-inflation streaming & crash safety:** `sscm.write` streams CSR/CSC/dense/SSCM sources in bounded `O(1 chunk)` RAM via atomic sibling temporary files + `os.replace`, preserving lazy pipelines on single-source `SSCMMatrix` writes and normalizing raw external count conversions or multi-source concatenations to `uint32` (see [**Dtypes & Numerical Semantics**](../../concepts/dtypes-and-numerics.md#4-disk-io-sscmread-sscmwrite)).

---

## Unified Entrypoints & Backed Views

::: sscm.read

---

::: sscm.write

---

::: sscm.BackedSSCMMatrix

---

::: sscm.BackedAnnData

---

## Container Element Helpers (`sscm.io`)

::: sscm.io
    options:
      members: false

---

::: sscm.io.read_elem

---

::: sscm.io.read_rows

---

::: sscm.io.write_elem

---

::: sscm.io.convert_h5ad

---

::: sscm.io.clear_read_cache

---

::: sscm.io.ENCODING_TYPE

---

::: sscm.io.ENCODING_VERSION
