# SSCM Binary Format Specification (`v1.0`)

Status: **Finalized `SSCM v1.0` Wire Specification** (`version_major = 1`, `version_minor = 0`).

A Succinct Sparse Count Matrix (`SSCM`) store represents an immutable `N x G` 2D non-negative integer count matrix (`0 <= count <= 2^32 - 1`) partitioned into a 2D grid of **Tiles** across two self-contained little-endian byte streams:

- **Tile Columns (`0 <= s < n_tile_cols <= 64`):** Variable-width stored-column partitions `[tile_col_cuts[s], tile_col_cuts[s + 1])` of width `tile_cols[s] = tile_col_cuts[s + 1] - tile_col_cuts[s]`. The leading `[0, ndense)` Tile Columns use dense `Bitmap-64` encoding; the remaining `[ndense, n_tile_cols)` sparse Tile Columns adaptively select `Bitmap-64`, `Present SEF-64`, or `Absent SEF-64` per Tile.
- **Tile Rows (`0 <= tr < n_tile_rows`):** Uniform-height blocks of `tile_rows = 1 << tile_row_shift` (`tile_row_shift in 0..6`, so `tile_rows in {1, 2, 4, 8, 16, 32, 64}`) consecutive stored rows `[tr << tile_row_shift, min(N, (tr + 1) << tile_row_shift))`, with `n_tile_rows = 0` when `N == 0` else `((N - 1) >> tile_row_shift) + 1`.

1. **`data` (`SSCMDAT\x01`)**: 64-byte framed header followed by `n_tile_rows` concatenated, byte-aligned compressed Tile Row records.
2. **`aux` (`SSCMAUX\x01`)**: 64-byte framed header, 480-byte fixed layout table, and 6 `FOR-256`/Rice-compressed metadata sections (`tile_row_byte_len`, `tile_row_nnz`, `tile_row_excess`, `gene_nnz_st`, `src_of_stored`, and optional `row_order`).

All multi-byte integers are unsigned or two's-complement signed **little-endian**. All bitstreams are **LSB-first** within bytes (`bit_pos` resides at byte `bit_pos >> 3`, bit `bit_pos & 7`).

---

## 1. Stream Framing & Integrity (`xxHash64`)

### 1.1 `data` Header (`64` bytes, offsets `0..64`)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `0..8` | `char[8]` | `magic` | Exact ASCII + version tag `"SSCMDAT\x01"` (`53 53 43 4D 44 41 54 01`). |
| `8..10` | `uint16` | `version_major` | `1` (readers MUST reject `version_major != 1`). |
| `10..12` | `uint16` | `version_minor` | `0` (readers MUST accept `>= 0` when `flags` has no unknown bits). |
| `12..13` | `uint8` | `endianness` | `1` = little-endian (readers MUST reject `!= 1`). |
| `13..14` | `uint8` | `n_tile_cols` | Active Tile Columns (`0 <= n_tile_cols <= 64`; `n_tile_cols == 0` iff `total_nnz == 0`). |
| `14..15` | `uint8` | `ndense` | Dense bitmap Tile Columns `[0, ndense)` (`0 <= ndense <= n_tile_cols`). |
| `15..16` | `uint8` | `flags` | Bit `0` (`0x01`): `pos_mode`; Bit `6` (`0x40`, `SSCM_FLAG_ROW_TILES`): `1` iff `tile_row_shift > 0` (`tile_rows > 1`). Bits `1..5, 7` MUST be `0`. |
| `16..24` | `uint64` | `n_rows` | Logical row count `N` (`0 <= N <= 2^62`). |
| `24..32` | `uint64` | `n_cols` | Logical column count `G` (`0 <= G <= 2^31 - 1`). |
| `32..40` | `uint64` | `total_nnz` | Total stored nonzeros across all `N` rows (`0 <= total_nnz <= N * G`). |
| `40..48` | `uint64` | `payload_bytes` | Exact byte length of record payload (`data[64 : 64 + payload_bytes]`). |
| `48..56` | `uint64` | `payload_xxh64` | `XXH64(data[64 : 64 + payload_bytes], seed=0)`. |
| `56..64` | `uint64` | `header_xxh64` | `XXH64(data[0 : 56], seed=0)`. |

**In-Memory Tail Padding (`SSCM_PAD = 64`):**
When loaded into RAM, implementations MUST allocate at least **`64` trailing zero bytes** immediately after `data[64 + payload_bytes]` so branchless 64-bit, 128-bit NEON, 256-bit AVX2, and 512-bit AVX-512 bit-readers never read past heap bounds on the final record.

---

### 1.2 `aux` Header (`64` bytes, offsets `0..64`) & Fixed Layout Table (`480` bytes, offsets `64..544`)

#### `aux` Header (`0..64`)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `0..8` | `char[8]` | `magic` | Exact tag `"SSCMAUX\x01"` (`53 53 43 4D 41 55 58 01`). |
| `8..10` | `uint16` | `version_major` | `1`. |
| `10..12` | `uint16` | `version_minor` | Must equal `data.version_minor`. |
| `12..13` | `uint8` | `endianness` | `1` (little-endian). |
| `13..14` | `uint8` | `n_tile_cols` | Must equal `data.n_tile_cols`. |
| `14..15` | `uint8` | `ndense` | Must equal `data.ndense`. |
| `15..16` | `uint8` | `flags` | Bit `0`: `pos_mode` (must match `data.flags`); Bit `1`: `gene_nnz_exact`; Bit `2`: `has_row_order`; Bit `3`: `row_order_u64`; Bit `4`: `cell_excess_u64`; Bit `5`: `gene_nnz_u64`; Bit `6`: `row_tiles` (must match `data.flags`); Bit `7` = `0`. |
| `16..24` | `uint64` | `n_rows` | Must equal `data.n_rows` (`N`). |
| `24..32` | `uint64` | `n_cols` | Must equal `data.n_cols` (`G`). |
| `32..40` | `uint64` | `total_nnz` | Must equal `data.total_nnz`. |
| `40..48` | `uint64` | `payload_bytes` | Exact byte length of `aux[64 : 64 + payload_bytes]` (`>= 480`). |
| `48..56` | `uint64` | `payload_xxh64` | `XXH64(aux[64 : 64 + payload_bytes], seed=0)`. |
| `56..64` | `uint64` | `header_xxh64` | `XXH64(aux[0 : 56], seed=0)`. |

#### Fixed Layout Table (`64..544`, `480` bytes)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `64..68` | `uint32` | `RG` | Tile-Row group stride (`>= 1`, default `2048`). |
| `68..72` | `uint32` | `band` | Target dense Tile Column width (`>= 1`, default `256`). |
| `72..76` | `uint32` | `max_value` | Maximum integer count in store (`0` iff `total_nnz == 0`). |
| `76..80` | `uint32` | `tile_row_shift` | `log2(tile_rows)` (`0` when `(flags & 0x40) == 0`; `1..6` when `(flags & 0x40) != 0`, requiring `N >= 1`, `total_nnz >= 1`, and `(G << tile_row_shift) <= 2^31 - 1`). |
| `80..340` | `int32[65]` | `tile_col_cuts` | `0 == tile_col_cuts[0] < tile_col_cuts[1] < ... < tile_col_cuts[n_tile_cols] <= G`; trailing entries `0`. |
| `340..404` | `uint8[64]` | `wm` | Bit width (`0..32`) of `(m_s - 1)` in active Tile `(tr, s)` header (`0 <= s < n_tile_cols`). |
| `404..468` | `uint8[64]` | `wl` | Bit width (`1..32`) of payload bit-length `L_s` in active Tile `(tr, s)` header (`0 <= s < n_tile_cols`). |
| `468..472` | `uint32` | `reserved1` | Must be `0`. |
| `472..520` | `uint64[6]` | `sec_len` | Byte lengths of the 6 metadata sections packed consecutively starting at byte `544`. |
| `520..544` | `uint64[3]` | `reserved2` | Must be `{0, 0, 0}`. |

`480 + sum(sec_len[0..5])` MUST equal `aux.payload_bytes`.

#### Metadata Sections (`544 .. 64 + payload_bytes`)

1. **Section 0 (`tile_row_byte_len`, `n_tile_rows` `uint32` elements, `FOR-256`/Rice):** Byte length of each Tile Row record `tr` in `data` payload. Cumulative `uint64` sum yields `tile_row_byte_off[0..n_tile_rows]` with `tile_row_byte_off[0] = 0` and `tile_row_byte_off[n_tile_rows] == data.payload_bytes`.
2. **Section 1 (`tile_row_nnz`, `n_tile_rows` `uint32` elements, `FOR-256`/Rice):** Exact nonzero count of each Tile Row record (`0 <= tile_row_nnz[tr] <= tile_col_cuts[n_tile_cols] << tile_row_shift`); `sum(tile_row_nnz) == total_nnz`.
3. **Section 2 (`tile_row_excess`, `n_tile_rows` elements):** Per-Tile-Row `tile_row_total[tr] - tile_row_nnz[tr]`. Encoded via `FOR-256`/Rice (`uint32`) when `cell_excess_u64 == 0`, or raw little-endian `uint64[n_tile_rows]` when `cell_excess_u64 == 1`.
4. **Section 3 (`gene_nnz_st`, `G` elements):** Per-stored-column nonzero count (`gene_nnz[src_of_stored[g]]`). Encoded via `FOR-256`/Rice (`uint32`) when `gene_nnz_u64 == 0`, or raw little-endian `uint64[G]` when `gene_nnz_u64 == 1`.
5. **Section 4 (`src_of_stored`, `G` `uint32` elements, `FOR-256`/Rice):** Bijective permutation of `0 .. G-1` mapping stored column ID -> logical source column ID. Within every active Tile Column `[tile_col_cuts[s], tile_col_cuts[s+1])`, `src_of_stored` is strictly ascending.
6. **Section 5 (`row_order`, `0` bytes when `has_row_order == 0`, else `N` elements):** Bijective permutation of `0 .. N-1` mapping stored row `r` -> logical source row `row_order[r]`. Encoded via `FOR-256`/Rice (`uint32`) when `row_order_u64 == 0`, or raw little-endian `uint64[N]` when `row_order_u64 == 1`.

---

## 2. `FOR-256` / Rice Metadata Codec (`pack_u32` / `unpack_u32`)

Given `n` `uint32` integers (`0` bytes when `n == 0`), values are partitioned into blocks of `cnt = min(256, n - i0)` elements (`i0 = 0, 256, ...`):

1. **Block Minimum `mn`:**
   - Bit `0` == `0`: `mn = 0` (`1` bit).
   - Bit `0` == `1`: `5`-bit `(bmn - 1)` (`bmn in 1..32`), followed by `bmn`-bit unsigned `mn`.
2. **6-bit Block `mode`:**
   - `mode == 0`: All `cnt` elements equal `mn` (`0` payload bits).
   - `1 <= mode <= 32` (`FOR-b`, `b = mode`): `cnt` consecutive `b`-bit unsigned deltas `d[i]`, reconstructed as `mn + d[i]` (`uint32` modular or exact non-overflowing `mn + d[i] < 2^32`).
   - `33 <= mode <= 55` (`Rice-k`, `k = mode - 33 in 0..22`):
     - If `k > 0`: `cnt` consecutive `k`-bit low remainders `r[i]`.
     - `cnt` unary quotients `q[i]`: `q[i]` zero bits terminated by a `1` bit, reconstructed as `mn + r[i] + (q[i] << k)`.
   - `mode > 55`: Invalid (MUST be rejected as `SSCM_ECORRUPT`).
3. **Byte Alignment:** `(8 - (bit_pos & 7)) & 7` zero bits pad the end of the array to an exact byte boundary.

---

## 3. Tile Row Record Bitstream (`data[64 + tile_row_byte_off[tr] : 64 + tile_row_byte_off[tr+1]]`)

Let `b0 = tile_row_byte_off[tr]`, `b1 = tile_row_byte_off[tr+1]`, `rec_bytes = b1 - b0`, and `tile_rows = 1 << tile_row_shift`:

- **Empty Tile Row (`tile_row_nnz[tr] == 0`):** `rec_bytes == 0` (`0` bits).
- **Non-Empty Tile Row (`tile_row_nnz[tr] >= 1`):** `rec_bytes >= 1`, starting at bit `0` of `rec = data + 64 + b0`:
  1. **Zone 0 — Tile Mask, Packed 1-Bit Sparse Tags, & Active Tile Directory:**
     - **`tile_mask` (`n_tile_cols` bits):** Bit `s` (`0 <= s < n_tile_cols`) is `1` iff Tile `(tr, s)` has `m_s >= 1` nonzeros (`tile_mask != 0`).
     - **`tag_bits` (`n_sp` bits, where `n_sp = popcount(tile_mask & ~((1 << ndense) - 1)) <= 64`):** A single contiguous `n_sp`-bit word (`0` bits when `n_sp == 0`). Bit `j` (`0 <= j < n_sp`) corresponds to the `j`-th active sparse Tile Column `s >= ndense` in ascending order:
       - `tbit == 0`: **`Bitmap-64`** (`SSCM_TAG_BITMAP64 = 0`).
       - `tbit == 1`: **`Minority-SEF-64`**, whose polarity is implied by `(m_s, U_s)` with `0` extra bits:
         - `2 * m_s <= U_s`: **`Present SEF-64`** (`SSCM_TAG_SEF64 = 1`).
         - `2 * m_s > U_s`: **`Absent SEF-64`** (`SSCM_TAG_ABSEF64 = 2`).
       - Dense Tile Columns (`s < ndense`) store `0` tag bits and always use **`Bitmap-64`** (`0`).
     - **Active Tile `(m_s, L_s)` Entries** (for each set bit `s` of `tile_mask` in ascending order, where `U_s = (tile_col_cuts[s+1] - tile_col_cuts[s]) << tile_row_shift`):
       - `(m_s - 1)` in `wm[s]` bits (`m_s = 1` when `wm[s] == 0`). Readers MUST verify `1 <= m_s <= U_s` and `m_s <= max_tile_row_nnz`.
       - `L_s` in `wl[s]` bits: exact bit length of Tile `(tr, s)`'s payload in Zone 1.

  2. **Strict Elias-Fano Primitive (`SEF-64(seq, k, U)` for strictly ascending `0 <= seq[0] < ... < seq[k-1] < U`):**
     - If `k == 0` or `k == U`: **`0` bits** (`seq[i] = i` when `k == U`).
     - If `0 < k < U`: transform to non-decreasing `y[i] = seq[i] - i` in `[0, Z]` where `Z = U - k`:
       - Deterministic low-bit width `l in 0 .. bit_length(Z)` (`0` header bits): let `max_l = bit_length(Z)`, `d = max_l - bit_length(k)`, `lo = max(0, d - 1)`, `hi = min(max_l - 1, max(0, d + 1))`; choose the smallest `l in lo .. hi` minimizing `k * (l + 1) + (Z >> l)`, or `max_l` if `k * max_l` is strictly smaller.
       - Let `max_hq = Z >> l`.
       - `k` consecutive `l`-bit low parts `y[i] & ((1 << l) - 1)` (`0` bits when `l == 0`).
       - If `max_hq > 0`:
         - Let `ncp = (k - 1) >> 6` and `pcw = bit_length(max_hq)` if `k > 64` else `0`.
         - `ncp` consecutive `pcw`-bit checkpoints storing `y[64 * (c + 1)] >> l` (`0 <= c < ncp`).
         - `(k + max_hq)`-bit unary high bit-array with `1` bits at `(y[i] >> l) + i` for `i = 0 .. k - 1` (`0`s elsewhere).

  3. **Zone 1 — Active Tile Payloads** (for each set bit `s` of `tile_mask` in ascending order, `L_s` bits total; let `m = m_s`, `U = U_s`, `ncp = (m - 1) >> 6`):
     - **Column-Major Intra-Tile Coordinates (`0 <= ids[0] < ... < ids[m-1] < U`):**
       - Each local coordinate `ids[i] in [0, U)` encodes stored column `st_col = tile_col_cuts[s] + (ids[i] >> tile_row_shift)` and intra-tile row offset `r_sub = ids[i] & (tile_rows - 1)`, mapping to stored row `(tr << tile_row_shift) + r_sub`. On the final Tile Row `tr = n_tile_rows - 1`, readers MUST reject any `r_sub >= N - (tr << tile_row_shift)`.
       - **`Bitmap-64`** (`tag == 0`):
         - If `m > 64 && U > 1024`: `ncp` checkpoints of `bit_length(U - 1)` bits storing `ids[64 * (c + 1)]`.
         - `U`-bit presence bitmap (`bit g == 1` iff `g` is present; `popcount == m`).
       - **`Present SEF-64`** (`tag == 1`, `s >= ndense && 2 * m <= U`):
         - `SEF-64(ids, m, U)`.
       - **`Absent SEF-64`** (`tag == 2`, `s >= ndense && 2 * m > U`):
         - If `m == U`: **`0` bits** (`ids[i] = i`).
         - If `m < U` (`z = U - m`):
           - If `m > 64`: `ncp` present-coordinate checkpoints of `bit_length(U - 1)` bits storing `ids[64 * (c + 1)]`.
           - `SEF-64(abs_ids, z, U)` over the `z` strictly ascending absent local IDs `[0, U) \ ids` (encoder selects `Absent SEF-64` iff `ab_bits * 5 <= bm_bits * 4`).
     - **Value Block (`1 <= vals[0..m-1] <= max_value`):**
       - Bit `0` == `1`: **All-ones fast path** (`vals[0..m-1] = 1`, `1` bit total).
       - Bit `0` == `0`: **7-bit base header `vhdr`** (`k_hdr = (vhdr >> 1) & 7`, `np_u = (vhdr >> 4) & 3`, `has_ovf = (vhdr >> 6) & 1`):
         - Readers MUST reject `np_u > 2` as `SSCM_ECORRUPT`.
         - **Escape-uncapped `k in 0..22`:** if `k_hdr < 7`, `k = k_hdr` (`0` extra bits); if `k_hdr == 7`, read `4`-bit `k_ext` (`0..15`) immediately after `vhdr` and set `k = 7 + k_ext` (`7..22`).
         - Let `vmax_base = (np_u + 1) << k` and `idx_w = bit_length(m - 1)` if `m > 1` else `0`.
         - `k` transposed remainder bit-planes `R[0..k-1]` of `m` bits each (overflow positions MUST store `0` across all base remainder and quotient planes).
         - Quotient planes:
           - `np_u == 0`: `0` bits (`q[i] = 0`).
           - `np_u == 1`: `E1` bitmap (`m` bits, `q[i] = E1[i]`).
           - `np_u == 2`: `(q1_cnt - 1)` in `idx_w` bits (`1 <= q1_cnt <= m`), `E1` (`m` bits, `popcount(E1) == q1_cnt`), `ncp` checkpoints of `bit_length(q1_cnt)` bits (if `m > 64`), and `X2` (`q1_cnt` bits). Base values are `1 + r[i] + (q[i] << k)`.
         - **Dual-Mode Overflow Table** (iff `has_ovf == 1`):
           - `ovf_mode` (`1` bit), `(n_ovf - 1)` (`idx_w` bits, `1 <= n_ovf <= m`), and `vw_code` (`5` bits, `val_w = 32` if `vw_code == 31` else `vw_code`).
           - `ovf_mode == 0` (**Sparse `(idx_w, val_w)` pairs**): `n_ovf` strictly ascending `(ov_idx, ov_ext)` pairs of `idx_w + val_w` bits each, setting `vals[ov_idx] = vmax_base + 1 + ov_ext` (`< 2^32`).
           - `ovf_mode == 1` (**Dense bitmask + checkpoints + packed excesses**):
             - `ovf_mask` (`m` bits, `popcount(ovf_mask) == n_ovf`).
             - If `m > 64`: `ncp` checkpoints of `bit_length(n_ovf)` bits storing cumulative `popcount(ovf_mask[0 : 64 * (c + 1)])`.
             - `n_ovf` consecutive `val_w`-bit unsigned `ov_ext` values (`0` bits when `val_w == 0`), setting `vals[i] = vmax_base + 1 + ov_ext[rank]` (`< 2^32`) at each set bit `i` of `ovf_mask`.
  4. **Record Padding:** `(8 - (end_bit & 7)) & 7` zero bits; `((end_bit + 7) >> 3)` MUST equal `rec_bytes`, `sum_s m_s` MUST equal `tile_row_nnz[tr]`, and `sum_{s, j} vals_{s, j}` MUST equal `tile_row_total[tr]`.

---

## 4. `.h5ad` and `.zarr` Container Encoding (`IOSpec("sscm_matrix", "1.0.0")`)

Inside an HDF5 group (`.h5ad`) or Zarr v2/v3 group (`.zarr`):

- Group attributes:
  - `encoding-type`: `"sscm_matrix"`
  - `encoding-version`: `"1.0.0"`
  - `shape`: `[N, G]` (`int64[2]`)
  - `logical_dtype`: NumPy dtype string (e.g., `"int32"`, `"int64"`, `"uint32"`, `"float32"`, `"float64"`)
  - Optional `store_ref`: string group path inside the same `.h5ad`/`.zarr` container when multiple `AnnData` layers share one immutable backing `Store` (HDF5 hard-links `data` and `aux` datasets; Zarr references `store_ref`).
- Datasets / Arrays:
  - `data`: `uint8[64 + data_payload_bytes]` — written **contiguous and unfiltered** in HDF5 (`chunks=None, compression=None`) for parallel `pread`, and in `16–64 MiB` uncompressed byte chunks in Zarr.
  - `aux`: `uint8[64 + aux_payload_bytes]` — contiguous unfiltered `uint8`.
- Optional `transform` subgroup (present iff the matrix carries a lazy 2-layer count transformation `Diag(r_post) * phi_core(X) * Diag(c_post) + Offset`):
  - `ops_codes` (`int32[n_ops]`), `ops_scalars` (`float64[n_ops]`), and `op_vec_<i>` (`float64` 1D vectors for `ROWMUL`/`COLMUL`).
  - Optional `r_post` (`float64[N]`), `c_post` (`float64[G]`).
  - Optional `offset` subgroup:
    - `kind == "low_rank"`: `u` (`float64[N, r]`), `v` (`float64[G, r]`).
    - `kind == "group"`: `group_id` (`int32[N]`), `table` (`float64[B, G]`).
