# Headless C11 Core Modules (`src/sscm/_core/`)

All compression, validation, two-layer lazy transformation, reduction, `SpMM`/`rSpMM`/`SpGEMM`, and CSR/CSC/dense materialization kernels in SSCM are implemented as a **self-contained, headless C11 engine** under `src/sscm/_core/`.

Only `module.c` and the thin ISA unity entrypoints (`sscm_portable.c`, `sscm_avx2.c`, `sscm_avx512.c`, `sscm_sve.c`) include `<Python.h>`. Every core header and `.c` module compiles standalone under standard C11/C17 across GCC, Clang, MSVC, `clang-cl`, and CBMC bounded model checking (`__CPROVER__`).

---

## Architectural Design Principles

```mermaid
flowchart TD
    PY["Python Layer (SSCMMatrix, Store, read/write)"] --> MOD["module.c (Py_LIMITED_API abi3 + PyCapsule _C_API)"]
    EXT["Downstream C Extensions (#include <c_api.h>)"] --> CUR["ops_cursor.h (sscm_c_api_v1 / sscm_row_cursor)"]
    MOD --> CUR
    MOD --> ENC["encode.c & validate.c (xxHash64 + Tile Grid Encoder/Verifier)"]
    MOD --> OPS["ops_impl.h (ops_reduce.h, ops_spmm*.h, ops_convert.h, ops_row_tiles.h)"]
    CUR --> OPS
    OPS --> EVAL["val_eval.h & vmath.h (0-ULP Cross-ISA SIMD Math & <64 Row LUT)"]
    OPS --> DEC["decode.h (Bitmap-64, Present SEF-64, Absent SEF-64, 0..22 Bit-Planes)"]
    ENC --> DEC
    DEC --> FMT["format.h, aux_codec.h, svec.h (Zero-Copy Store, LFOR-64, PFOR-64, SSCMSV01)"]
    FMT --> BASE["port.h, bitio.h, xxhash64.h, pool.h (Atomics, Bitstreams, Persistent 64 MiB Arena Pool)"]
```

### 1. Zero-Copy `Disk == RAM` Representation & 64-Byte SIMD Tail Padding

An [`sscm_store`](#sscm_store) holds read-only pointers directly into the framed `SSCMDAT\x01` (`data`) and `SSCMAUX\x01` (`aux`) byte buffers (`0 B` unpacked C heap on open when `has_row_order == 0`). Both buffers are guaranteed to be followed in memory by at least `SSCM_PAD = 64` zero bytes so branchless 64-bit SWAR, 128-bit NEON, 256-bit AVX2, and 512-bit AVX-512 bit-readers (`bitio.h`, `aux_codec.h`, `svec.h`, `decode.h`) never read past heap or `mmap` bounds.

### 2. Multi-ISA Unity Compilation & `-ffp-contract=off` Determinism

`setup.py` compiles the exact same headless C11 headers into per-ISA unity translation units:

- `sscm_portable.c` (`sscm._sscm`): Portable C11 everywhere, plus baseline `ARM64 NEON` on `aarch64` / Apple Silicon.
- `sscm_avx2.c` (`sscm._sscm_avx2`): `x86-64-v3` (`AVX2 + BMI1/BMI2 + POPCNT + LZCNT`).
- `sscm_avx512.c` (`sscm._sscm_avx512`): `x86-64-v4` (`AVX-512F/BW/VL/DQ`).
- `sscm_sve.c` (`sscm._sscm_sve`): `ARM64 SVE / SVE2` on Linux `aarch64` servers (`AT_HWCAP & HWCAP_SVE`).

All units compile with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC) so FMA contraction never diverges between scalar and vector execution (`0 ULP` cross-ISA determinism in `vmath.h`; see [**Dtypes & Numerical Semantics**](../../concepts/dtypes-and-numerics.md)).

### 3. Persistent Fork-Safe Worker Pool & Arena Scratch (`pool.h`)

`sscm_parallel_for` dispatches work items across persistent OS threads (`SSCM_MAXT = 256`) that each retain up to `SSCM_ARENA_KEEP = 64 MiB` of 64-byte-aligned scratch memory (`sscm_arena`), carving `sscm_scratch` tile buffers (`ids`, `vals`, `aux`, `x`, `qbm`, `kr`, and kernel-specific `extra`) in `O(1)` without per-call heap churn. Main-thread jobs poll `PyErr_CheckSignals` every `20 ms` (`SSCM_POLL_MS`) for responsive `Ctrl-C` cancellation (`SSCM_EINTR`), and `pthread_atfork` resets pool state cleanly in forked child processes.

### 4. Multi-Row Tile Specialization (`tile_height == 1` vs `tile_height in {2..64}`)

Single-row tile kernels (`tile_height_shift == 0`) run with zero multi-row branches inside hot inner loops, while `ops_row_tiles.h` provides dedicated grid-row streaming kernels for ultra-sparse matrices (`tile_height in {2, 4, 8, 16, 32, 64}`).

---

<!-- AUTO_CORE_MODULES_REFERENCE -->
