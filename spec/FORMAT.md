# SSCM Binary Format Specification (`v1.0`)

Status: **Finalized `SSCM v1.0` Wire Specification** (`version_major = 1`, `version_minor = 0`).

A Succinct Sparse Count Matrix (`SSCM`) store represents an immutable **Matrix** (`shape = (n_rows, n_cols)`, `N x G`) of non-negative integer counts (`0 <= count <= 2^32 - 1`) partitioned into **Tiles** arranged on a 2D **Tile Grid** of shape **`(grid_rows, grid_cols)`** (`0 <= grid_cols <= 64`; `grid_cols == 0` iff `total_nnz == 0`) across two self-contained little-endian byte streams:

- **Vertical Grid Splits (`0 <= gc < grid_cols <= 64`):** Active matrix columns are sorted by density/scale and split at **`col_cuts[0 .. grid_cols]`** (`0 == col_cuts[0] < ... < col_cuts[grid_cols] <= n_cols`).
- **Horizontal Grid Tiers (`0 <= gr < grid_rows`):** Matrix rows are sliced every **`tile_height = 1 << tile_height_shift`** rows (`tile_height_shift in 0..6`, so `tile_height in {1, 2, 4, 8, 16, 32, 64}`) into `grid_rows` horizontal tiers (`0` when `N == 0`, else `((N - 1) >> tile_height_shift) + 1`), covering consecutive stored rows `[gr << tile_height_shift, min(N, (gr + 1) << tile_height_shift))`.
- **2D Tiles (`Tile(gr, gc)`):** Each **`Tile(gr, gc)`** (`0 <= gr < grid_rows`, `0 <= gc < grid_cols`) has **height `tile_height`** (in rows) and **width `tile_widths[gc] = col_cuts[gc + 1] - col_cuts[gc]`** (in columns), spanning `U_gc = tile_widths[gc] << tile_height_shift` coordinate slots. Each active `Tile(gr, gc)` adaptively selects `Bitmap-64`, `Present SEF-64`, or `Absent SEF-64`.

1. **`data` (`SSCMDAT\x01`)**: 64-byte framed header followed by `grid_rows` concatenated, byte-aligned compressed grid-row chunks (`Tile(gr, 0) .. Tile(gr, grid_cols - 1)` at `data[64 + grid_row_byte_off[gr] : 64 + grid_row_byte_off[gr + 1]]`).
2. **`aux` (`SSCMAUX\x01`)**: 64-byte framed header, 472-byte fixed layout table, and 7 8-byte-aligned metadata sections (`LFOR-64` `grid_row_byte_off`, `PFOR-64` `grid_row_nnz`, `PFOR-64` `grid_row_excess`, `PFOR-64` `col_nnz_st`, `Tile-SEF-64` / `RAW_I32` `src_of_stored`, optional `PFOR-64` `row_order`, and optional UTF-8 JSON `provenance`), directly addressable zero-copy in RAM (`Disk == RAM`, `0 B` unpacked C heap).

All multi-byte integers are unsigned or two's-complement signed **little-endian**. All bitstreams are **LSB-first** within bytes (`bit_pos` resides at byte `bit_pos >> 3`, bit `bit_pos & 7`).

---

## 1. Stream Framing & Integrity (`xxHash64`)

### 1.1 `data` Header (`64` bytes, offsets `0..64`)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `0..8` | `char[8]` | `magic` | Exact ASCII + version tag `"SSCMDAT\x01"` (`53 53 43 4D 44 41 54 01`). |
| `8..10` | `uint16` | `version_major` | `1` (readers MUST reject `version_major != 1` with `UnsupportedVersionError`). |
| `10..12` | `uint16` | `version_minor` | `0` (readers MUST reject `version_minor > 0` with `UnsupportedVersionError`). |
| `12..13` | `uint8` | `endianness` | `1` = little-endian (readers MUST reject `!= 1`). |
| `13..14` | `uint8` | `grid_cols` | Active grid columns (`0 <= grid_cols <= 64`; `grid_cols == 0` iff `total_nnz == 0`). |
| `14..15` | `uint8` | `reserved0` | Reserved (`MUST be 0`). |
| `15..16` | `uint8` | `flags` | Bit `6` (`0x40`, `SSCM_FLAG_MULTIROW_TILES`): `1` iff `tile_height_shift > 0` (`tile_height > 1`). Bits `0..5, 7` MUST be `0` (`flags & ~0x40 == 0`). |
| `16..24` | `uint64` | `n_rows` | Logical row count `N` (`0 <= N <= 2^62`). |
| `24..32` | `uint64` | `n_cols` | Logical column count `G` (`0 <= G <= 2^31 - 1`). |
| `32..40` | `uint64` | `total_nnz` | Total stored nonzeros across all `N` rows (`0 <= total_nnz <= N * G`). |
| `40..48` | `uint64` | `payload_bytes` | Exact byte length of compressed tile-grid payload (`data[64 : 64 + payload_bytes]`). |
| `48..56` | `uint64` | `payload_xxh64` | `XXH64(data[64 : 64 + payload_bytes], seed=0)`. |
| `56..64` | `uint64` | `header_xxh64` | `XXH64(data[0 : 56], seed=0)`. |

**In-Memory Tail Padding (`SSCM_PAD = 64`):**
When loaded into RAM, implementations MUST allocate at least **`64` trailing zero bytes** immediately after `data[64 + payload_bytes]` so branchless 64-bit, 128-bit NEON, 256-bit AVX2, and 512-bit AVX-512 bit-readers never read past heap bounds on the final grid-row chunk.

---

### 1.2 `aux` Header (`64` bytes, offsets `0..64`) & Fixed Layout Table (`472` bytes, offsets `64..536`)

#### `aux` Header (`0..64`)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `0..8` | `char[8]` | `magic` | Exact tag `"SSCMAUX\x01"` (`53 53 43 4D 41 55 58 01`). |
| `8..10` | `uint16` | `version_major` | `1` (readers MUST reject `version_major != 1` with `UnsupportedVersionError`). |
| `10..12` | `uint16` | `version_minor` | Must equal `data.version_minor` (`<= 0`). |
| `12..13` | `uint8` | `endianness` | `1` (little-endian). |
| `13..14` | `uint8` | `grid_cols` | Must equal `data.grid_cols`. |
| `14..15` | `uint8` | `reserved0` | Reserved (`MUST be 0`). |
| `15..16` | `uint8` | `flags` | Bit `1` (`0x02`): `col_nnz_exact`; Bit `2` (`0x04`): `has_row_order`; Bit `6` (`0x40`): `multirow_tiles` (must match `data.flags`); Bits `0, 3..5, 7` MUST be `0` (`flags & ~0x46 == 0`). |
| `16..24` | `uint64` | `n_rows` | Must equal `data.n_rows` (`N`). |
| `24..32` | `uint64` | `n_cols` | Must equal `data.n_cols` (`G`). |
| `32..40` | `uint64` | `total_nnz` | Must equal `data.total_nnz`. |
| `40..48` | `uint64` | `payload_bytes` | Exact byte length of `aux[64 : 64 + payload_bytes]` (`>= 472`, 8-byte aligned). |
| `48..56` | `uint64` | `payload_xxh64` | `XXH64(aux[64 : 64 + payload_bytes], seed=0)`. |
| `56..64` | `uint64` | `header_xxh64` | `XXH64(aux[0 : 56], seed=0)`. |

**In-Memory Tail Padding (`SSCM_PAD = 64`):**
Just like `data`, when `aux` is pinned zero-copy in RAM, implementations MUST ensure `aux` is 8-byte address-aligned and followed by at least **`64` trailing zero bytes** immediately after `aux[64 + payload_bytes]`.

#### Fixed Layout Table (`64..536`, `472` bytes)

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `64..68` | `uint32` | `max_value` | Maximum integer count in store (`0` iff `total_nnz == 0`). |
| `68..72` | `uint32` | `tile_height_shift` | `log2(tile_height)` (`0` when `(flags & 0x40) == 0`; `1..6` when `(flags & 0x40) != 0`, requiring `N >= 1`, `total_nnz >= 1`, and `(G << tile_height_shift) <= 2^31 - 1`). |
| `72..332` | `int32[65]` | `col_cuts` | `0 == col_cuts[0] < col_cuts[1] < ... < col_cuts[grid_cols] <= G`; trailing entries `0`. |
| `332..396` | `uint8[64]` | `wm` | Bit width (`0..32`) of `(m_gc - 1)` in active `Tile(gr, gc)` header (`0 <= gc < grid_cols`). |
| `396..460` | `uint8[64]` | `wl` | Bit width (`1..32`) of payload bit-length `L_gc` in active `Tile(gr, gc)` header (`0 <= gc < grid_cols`). |
| `460..464` | `uint32` | `max_grid_row_nnz` | Exact `max_{0 <= gr < grid_rows} grid_row_nnz[gr]` (`0` iff `total_nnz == 0`), bounding per-worker decode scratch without scanning `grid_row_nnz` on open. |
| `464..520` | `uint64[7]` | `sec_len` | 8-byte-aligned byte lengths (`sec_len[i] % 8 == 0`, `0` when empty) of the 7 metadata sections (`0..6`) packed consecutively starting at byte `536`. |
| `520..536` | `uint64[2]` | `reserved2` | Must be `{0, 0}`. |

`472 + sum(sec_len[0..6])` MUST equal `aux.payload_bytes`.

#### Metadata Sections (`536 .. 64 + payload_bytes`)

1. **Section 0 (`grid_row_byte_off`, `grid_rows + 1` `uint64` offsets, `LFOR-64`):** `0` bytes when `grid_rows == 0` (yielding `[0]`); otherwise directly addressable `grid_row_byte_off[0..grid_rows]` with `grid_row_byte_off[0] == 0`, `grid_row_byte_off[gr] <= grid_row_byte_off[gr + 1]`, and `grid_row_byte_off[grid_rows] == data.payload_bytes`.
2. **Section 1 (`grid_row_nnz`, `grid_rows` elements, `PFOR-64`):** Exact nonzero count of each horizontal grid row (`0 <= grid_row_nnz[gr] <= max_grid_row_nnz <= col_cuts[grid_cols] << tile_height_shift`); `sum(grid_row_nnz) == total_nnz`.
3. **Section 2 (`grid_row_excess`, `grid_rows` elements, `PFOR-64`):** Per-grid-row `grid_row_sum[gr] - grid_row_nnz[gr]` (`uint64`).
4. **Section 3 (`col_nnz_st`, `G` elements, `PFOR-64`):** Per-stored-column nonzero count (`col_nnz[src_of_stored[g]]`, `0 <= col_nnz_st[g] <= N`; `col_nnz_st[col_cuts[grid_cols] .. G) == 0`).
5. **Section 4 (`src_of_stored`, `G` elements, `Tile-SEF-64` / `RAW_I32`):** Bijective permutation of `0 .. G-1` mapping stored column ID -> logical source column ID, strictly ascending inside each `[col_cuts[gc], col_cuts[gc + 1])`.
6. **Section 5 (`row_order`, `0` bytes when `has_row_order == 0`, else `N` elements, `PFOR-64`):** Bijective permutation of `0 .. N-1` mapping stored row `r` -> logical source row `row_order[r]`.
7. **Section 6 (`provenance`, `0` bytes when omitted, else `sec_len[6]` bytes, `sec_len[6] % 8 == 0`, `sec_len[6] <= 65536`):** Optional UTF-8 JSON object zero-padded (`0..7` NUL `0x00` bytes) to an 8-byte boundary (all bytes from the first `0x00` to `sec_len[6]` MUST be `0x00`; ignored by C/CUDA compute kernels).

---

## 2. Unified Succinct `SSCMAUX\x01` Codecs (`src/sscm/_core/aux_codec.h`)

Every non-empty metadata section has `sec_len % 8 == 0`, and every section bitstream is padded with zero bits to an 8-byte boundary (`((total_bits + 63) >> 6) * 8` bytes; all padding bits MUST be `0`).

### 2.1 `LFOR-64` Linear Frame-of-Reference (`Section 0`: `grid_row_byte_off[0..grid_rows]`)

- Empty when `grid_rows == 0` (`sec_len == 0`). For `grid_rows >= 1`, `n_blk = (grid_rows + 63) >> 6`:
  - **Header (`0..16`):** `n_rows` (`uint64`, must equal `grid_rows`), `total_bytes` (`uint64`, must equal `data.payload_bytes`).
  - **Block Directory (`16 .. 16 + 16 * n_blk`):** For block `blk` (`i0 = 64 * blk`, `cnt = min(64, grid_rows - i0)`):
    - `B_blk` (`uint64`): unsigned 64-bit block base (`uint64` wraparound addition).
    - `meta` (`uint64`): `bit_off = meta & ((1 << 41) - 1)`, `b = (meta >> 41) & 0x7F` (`0..64`), `sc = (meta >> 48) & 0xFFFF` with `step = (sc & 0x7FF) << (sc >> 11)`.
  - **Bitstream (`16 + 16 * n_blk .. sec_len`):** For each block `blk`, `cnt + 1` consecutive `b`-bit unsigned residuals `d[0..cnt]` at `bit_off`, reconstructing `off[i0 + j] = (B_blk + j * step + d[j]) mod 2^64`. Adjacent blocks overlap at seam `off[i0]` (which MUST match the previous block's `off[i0]`), enabling single-block `O(1)` pair reads `(off[gr], off[gr + 1])`.

### 2.2 `PFOR-64` Patched Frame-of-Reference (`Sections 1, 2, 3, 5`)

- Empty when `n == 0` (`sec_len == 0`). For `n >= 1`:
  - **Header (`0..32`):** `n_total` (`uint64`, must equal `n`), `n_stored` (`uint64`, non-zero prefix length `1 <= n_stored <= n_total`, with implicit trailing zeros `[n_stored .. n_total)`), `val_or_bits_off` (`uint64`), `mode` (`uint8` at byte `24`), and `7` zero bytes (`25..32`).
  - **`mode == 0` (`CONST`):** `sec_len == 32`, `n_stored == n_total`, and all `n` elements equal `val_or_bits_off`.
  - **`mode in {1 (U24), 2 (U64)}`:** `n_blk = (n_stored + 63) >> 6`, header entry size `hsz = 8` (`U24`) or `16` (`U64`), and `val_or_bits_off == 32 + n_blk * hsz`:
    - `mode == 1` (`U24`, 8-byte block header `h`): `bit_off = h & ((1 << 33) - 1)`, `b_base = (h >> 33) & 0x3F` (`<= 32`), `has_exc = (h >> 39) & 1`, `mn = h >> 40`.
    - `mode == 2` (`U64`, 16-byte block header `(mn, w1)`): `bit_off = w1 & ((1 << 48) - 1)`, `b_base = (w1 >> 48) & 0x7F` (`<= 64`), `has_exc = (w1 >> 55) & 1`, `(w1 >> 56) == 0`.
    - For block `blk` (`cnt = min(64, n_stored - 64 * blk)`):
      - `has_exc == 0`: `cnt` consecutive `b_base`-bit deltas `d[j]`, yielding `mn + d[j]`.
      - `has_exc == 1`: `64`-bit `exc_mask` (`!= 0`, bits `>= cnt` zero), `6`-bit `(b_exc - 1)` (`b_base < b_exc`; `b_exc <= 32` in `U24`), `cnt` `b_base`-bit base slots (`0` at exception lanes), and `popcount(exc_mask)` consecutive `b_exc`-bit exception deltas `>= (1 << b_base)` ordered by lane index.

### 2.3 `Tile-SEF-64` / `RAW_I32` Column Permutation (`Section 4`: `src_of_stored[0..G)`)

- Empty when `G == 0` (`sec_len == 0`). For `G >= 1`, byte `0` selects `mode`:
  - **`mode == 2` (`RAW_I32`):** Bytes `1..16` are `0`, followed by `int32[G]` (`0 <= v < G`), padded with `4` zero bytes when `G` is odd (`sec_len == 16 + (((4 * G) + 7) & ~7)`).
  - **`mode in {0 (SEF64), 1 (SEF64_DEAD_PACKED)}`:** Let `gnz = col_cuts[grid_cols]`.
    - `mode == 0`: `n_runs = grid_cols + (1 if G > gnz else 0)`, `dead_bw = 0` (the dead tail `[gnz, G)`, if non-empty, is also strictly ascending and encoded as run `grid_cols`).
    - `mode == 1`: requires `G > gnz`, `n_runs = grid_cols`, `dead_bw = bit_length(G - 1)` (`0` if `G <= 1`).
    - Header (`0..16`): `mode` (`uint8`), `n_runs` (`uint8`), `dead_bw` (`uint8`), `5` zero bytes (`3..8`), `total_bits` (`uint64` at `8..16`), followed by `uint64[n_runs + 1]` `run_bit_off` at `16 .. roff_end` (`roff_end = 16 + 8 * (n_runs + 1)`, `run_bit_off[0] == 0`).
    - Bitstream (`roff_end .. sec_len`): `n_runs` concatenated `SEF-64(src_of_stored[rlo:rhi], rhi - rlo, G)` runs (§3.2) at `run_bit_off[r] .. run_bit_off[r + 1]`, followed (when `mode == 1`) by `G - gnz` consecutive `dead_bw`-bit unsigned column IDs for `src_of_stored[gnz .. G)`.

---

## 3. Grid-Row Chunk Bitstream (`data[64 + grid_row_byte_off[gr] : 64 + grid_row_byte_off[gr + 1]]`)

Each horizontal row `gr` of the tile grid (`Tile(gr, 0) .. Tile(gr, grid_cols - 1)`) is serialized as one byte-aligned compressed chunk at `data[64 + grid_row_byte_off[gr] : 64 + grid_row_byte_off[gr + 1]]`. Let `b0 = grid_row_byte_off[gr]`, `b1 = grid_row_byte_off[gr + 1]`, `chunk_bytes = b1 - b0`, `tile_height = 1 << tile_height_shift`, and `tile_widths[gc] = col_cuts[gc + 1] - col_cuts[gc]`:

- **Empty Grid Row (`grid_row_nnz[gr] == 0`):** `chunk_bytes == 0` (`0` bits).
- **Non-Empty Grid Row (`grid_row_nnz[gr] >= 1`):** `chunk_bytes >= 1`, starting at bit `0` of `chunk = data + 64 + b0`:
  1. **Zone 0 — Tile Mask, Packed 1-Bit Position Tags, & Active Tile Directory:**
     - **`tile_mask` (`grid_cols` bits):** Bit `gc` (`0 <= gc < grid_cols`) is `1` iff `Tile(gr, gc)` has `m_gc >= 1` nonzeros (`tile_mask != 0`).
     - **`tag_bits` (`n_active` bits, where `n_active = popcount(tile_mask) <= 64`):** A single contiguous `n_active`-bit word. Bit `j` (`0 <= j < n_active`) corresponds to the `j`-th active grid column `gc` in ascending order:
       - `tbit == 0`: **`Bitmap-64`** (`SSCM_TAG_BITMAP64 = 0`).
       - `tbit == 1`: **`Minority-SEF-64`**, whose polarity is implied by `(m_gc, U_gc)` with `0` extra bits:
         - `2 * m_gc <= U_gc`: **`Present SEF-64`** (`SSCM_TAG_SEF64 = 1`).
         - `2 * m_gc > U_gc`: **`Absent SEF-64`** (`SSCM_TAG_ABSEF64 = 2`).
     - **Active Tile `(m_gc, L_gc)` Entries** (for each set bit `gc` of `tile_mask` in ascending order, where `U_gc = tile_widths[gc] << tile_height_shift`):
       - `(m_gc - 1)` in `wm[gc]` bits (`m_gc = 1` when `wm[gc] == 0`). Readers MUST verify `1 <= m_gc <= U_gc` and `m_gc <= max_grid_row_nnz`.
       - `L_gc` in `wl[gc]` bits: exact bit length of `Tile(gr, gc)`'s payload in Zone 1.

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

  3. **Zone 1 — Active Tile Payloads** (for each set bit `gc` of `tile_mask` in ascending order, `L_gc` bits total; let `m = m_gc`, `U = U_gc`, `ncp = (m - 1) >> 6`):
     - **Column-Major Intra-Tile Coordinates (`0 <= ids[0] < ... < ids[m-1] < U`):**
       - Each local coordinate `ids[i] in [0, U)` encodes stored column `st_col = col_cuts[gc] + (ids[i] >> tile_height_shift)` and row offset within the tile `r_sub = ids[i] & (tile_height - 1)`, mapping to stored row `(gr << tile_height_shift) + r_sub`. On the final horizontal grid tier `gr = grid_rows - 1`, readers MUST reject any `r_sub >= N - (gr << tile_height_shift)`.
       - **`Bitmap-64`** (`tag == 0`):
         - If `m > 64 && U > 1024`: `ncp` checkpoints of `bit_length(U - 1)` bits storing `ids[64 * (c + 1)]`.
         - `U`-bit presence bitmap (`bit g == 1` iff `g` is present; `popcount == m`).
       - **`Present SEF-64`** (`tag == 1`, `2 * m <= U`):
         - `SEF-64(ids, m, U)`.
       - **`Absent SEF-64`** (`tag == 2`, `2 * m > U`):
         - If `m == U`: **`0` bits** (`ids[i] = i`).
         - If `m < U` (`z = U - m`):
           - If `m > 64`: `ncp` present-coordinate checkpoints of `bit_length(U - 1)` bits storing `ids[64 * (c + 1)]`.
           - `SEF-64(abs_ids, z, U)` over the `z` strictly ascending absent local IDs `[0, U) \ ids` (preset-configurable encoder crossover `ab_bits * 100 <= bm_bits * absef_guard_pct`; `"balanced"` default `absef_guard_pct = 80`, `"compact"` `100`, `"fast"` `50`).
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
  4. **Chunk Padding:** `(8 - (end_bit & 7)) & 7` zero bits; `((end_bit + 7) >> 3)` MUST equal `chunk_bytes`, `sum_gc m_gc` MUST equal `grid_row_nnz[gr]`, and `sum_{gc, j} vals_{gc, j}` MUST equal `grid_row_sum[gr]`.

---

## 4. `.h5ad` and `.zarr` Container Encoding (`IOSpec("sscm_matrix", "1.0.0")`)

Inside an HDF5 group (`.h5ad`) or Zarr v2/v3 group (`.zarr`):

### 4.1 Group Attributes & Shared-`Store` Deduplication

- Required group attributes:
  - `encoding-type`: `"sscm_matrix"`
  - `encoding-version`: `"1.0.0"`
  - `shape`: `[N_out, G_out]` (`int64[2]`, logical matrix shape after optional `transposed`)
  - `dtype`: NumPy dtype string (e.g., `"int32"`, `"int64"`, `"uint32"`, `"float32"`, `"float64"`, `"bool"`)
  - `transposed`: `bool` (`false` for canonical row-oriented `N x G`; `true` for a zero-copy `.T` view of logical shape `G x N` backed by an `N x G` `Store`)
- Shared-`Store` deduplication across sibling groups (e.g., `adata.X` and `adata.layers["counts"]` sharing one immutable `Store`):
  - **HDF5 (`.h5ad`):** Sibling groups hard-link the `data` and `aux` datasets (`grp["data"] = f[prev_data_path]`, `grp["aux"] = f[prev_aux_path]`), storing `1x` bytes on disk and resolving back to `1x` shared `Store` in RAM via `(file_id, dataset_offset)`.
  - **Zarr (`.zarr`):** Every group carries `sscm_store_uid` (`32`-character hex UUID). The primary group stores `data` and `aux`; sibling groups referencing the same `Store` omit `data` and `aux` and set `sscm_store_ref` to the container-relative path of the primary group (e.g., `"X"` or `"layers/counts"`), resolving to `1x` shared `Store` in RAM via `(store_id, sscm_store_uid)`.

### 4.2 Core Stream Datasets (`data` and `aux`)

- `data`: `uint8[64 + data.payload_bytes]` (`SSCMDAT\x01`, §1.1 & §3) — written **contiguous and unfiltered** in HDF5 (`chunks=None, compression=None`) and in balanced uncompressed 1D `uint8` chunks (`<= 32 MiB`, `ceil(L_data / ceil(L_data / 32 MiB))` aligned to `4 KiB`, `compressors=()` in Zarr v3 / `compressor=None, filters=None` in Zarr v2) for multithreaded zero-copy local `pread` without multi-megabyte tail-chunk padding.
- `aux`: `uint8[64 + aux.payload_bytes]` (`SSCMAUX\x01`, §1.2 & §2) — unfiltered 1D `uint8` (balanced chunks `<= 32 MiB` in Zarr).

### 4.3 `pipeline` Subgroup (`Diag(r_post) * phi_core(X) * Diag(c_post) + Offset`)

Present on `grp["pipeline"]` to represent the lazy two-layer count transformation (if omitted, defaults to raw identity `TransformPipeline(dtype=grp.attrs["dtype"])`):

1. **Single-pipeline schema (`n_pipes == 1` attribute on `pipeline`):**
   - Attributes:
     - `n_pipes`: `1` (`int`)
     - `dtype`: output NumPy dtype string
     - `n_ops`: integer count of Layer-1 zero-preserving nonzero operations (`0 <= n_ops <= 32`)
     - `op_names` (present iff `n_ops > 0`): `list[str]` of length `n_ops`, each in `{"rowmul", "colmul", "mul", "log1p", "expm1", "sqrt", "asinh", "pow", "clip", "gt", "abs", "sign", "floor", "ceil", "rint", "trunc"}`
     - `has_r_post`: `bool`
     - `has_c_post`: `bool`
     - `has_offset`: `bool`
   - Datasets (when present):
     - `op_args` (`float64[n_ops]`) and `op_args2` (`float64[n_ops]`), present iff `n_ops > 0`.
     - `op_vec_<i>` (`0 <= i < n_ops`, present when op `i` carries a 1D scale vector): `float64[G]` when `op_names[i] == "colmul"`, or a row-vector (`SSCMSV01` `uint8` blob or raw `float64[N]`, §4.4) for row-wise ops (`"rowmul"`).
     - `r_post` (iff `has_r_post == true`): row-vector (`SSCMSV01` `uint8` blob or raw `float64[N]`, §4.4).
     - `c_post` (iff `has_c_post == true`): `float64[G]`.
   - Optional `offset` subgroup (iff `has_offset == true`), dispatched by string attribute `offset_kind`:
     - `offset_kind == "low_rank"`: datasets `u` (`float64[N, r]`) and `v` (`float64[G, r]`), representing `u @ v.T`.
     - `offset_kind == "group"`: datasets `group_id` (`int32[N]`, `-1` for ungrouped rows) and `table` (`float64[B, G]`), attribute `has_row_scale` (`bool`), and optional row-vector `row_scale` (`SSCMSV01` or `float64[N]`, iff `has_row_scale == true`).
     - `offset_kind == "composite"`: integer attribute `n_terms` and child subgroups `term_0 .. term_{n_terms - 1}`, each recursively following this `offset` schema.

2. **Multi-pipeline row-concatenation schema (`n_pipes > 1` attribute on `pipeline`):**
   - Dataset `pipe_of_row`: `int32[N]` mapping each row `0 <= r < N` to pipeline ID `0 <= pid < n_pipes`.
   - Subgroups `pipe_0 .. pipe_{n_pipes - 1}`: each follows the single-pipeline schema scoped to the `N_pid` rows of pipeline `pid`, plus dataset `formula_rows` (`int64[N_pid]`, strictly ascending global row indices assigned to `pid`).

### 4.4 Succinct Row-Vector Encoding (`SSCMSV01` / `sscm_vec_encoding = "svec_dac_v1"`)

Any per-row scale vector (`op_vec_<i>` for `"rowmul"`, `r_post`, or `offset/row_scale`) is stored either as raw `float64[N]` (when dataset attribute `sscm_vec_encoding` is absent) or as an unfiltered 1D `uint8` dataset with attribute `sscm_vec_encoding = "svec_dac_v1"` containing an `SSCMSV01` Multi-Level SWAR-Popcount Direct-Addressable Code (`DAC`) blob (`src/sscm/_core/svec.h`). All multi-byte fields are little-endian and all section offsets are 8-byte aligned:

| Byte Offset | Type | Field | Description |
|---|---|---|---|
| `0..8` | `char[8]` | `magic` | Exact ASCII tag `"SSCMSV01"` (`53 53 43 4D 53 56 30 31`). |
| `8..16` | `uint64` | `n_rows` | Vector length `N` (`0 <= N <= 2^48`; `N <= 2^32 - 1` when `mode in {2, 3}`). |
| `16..20` | `uint32` | `n_dict` | Dictionary cardinality `U` (`1 <= U <= 65536`). |
| `20..21` | `uint8` | `mode` | `0 = CONST`, `1 = FIXED`, `2 = DAC2`, `3 = DAC3`. |
| `21..22` | `uint8` | `b0` | `0` (`CONST`), `1..16` (`FIXED`), `{1, 2, 4, 8}` (`DAC2`), `{1, 2, 4}` (`DAC3`). |
| `22..23` | `uint8` | `b1` | `0` (`CONST`/`FIXED`), `1..16` (`DAC2`), `{1, 2, 4, 8}` (`DAC3`). |
| `23..24` | `uint8` | `b2` | `0` (`CONST`/`FIXED`/`DAC2`), `1..16` (`DAC3`). |
| `24..32` | `uint64` | `n1` | Level-0 escaped element count (`n1 <= N`; `0` for `CONST`/`FIXED`). |
| `32..40` | `uint64` | `n2` | Level-1 escaped element count (`n2 <= n1`; `0` unless `mode == 3`). |
| `40..48` | `uint64` | `l0_off` | Byte offset of `l0` (`MUST` equal `64 + U * 8`). |
| `48..56` | `uint64` | `rk0_off` | Byte offset of `rk0` (`MUST` equal `l0_off + bw0 * 8`). |
| `56..64` | `uint64` | `l1_off` | Byte offset of `l1` (`MUST` equal `rk0_off + rkw0 * 8`). |

Let `bw(n, b) = 0` when `n == 0` or `b == 0` else `(n * b + 63) >> 6`, and `rkw(bw) = (bw + 3) >> 2`:

1. **Dictionary (`64 .. l0_off`):** `float64[U]` IEEE-754 little-endian palette (`U * 8` bytes). Out-of-range codes `>= U` clamp to dictionary index `0`.
2. **Word-Aligned Code & Rank Sections (`l0_off .. total_len - 64`):**
   - `mode == 0` (`CONST`, `U == 1`): `0` code words (`rk0_off == l1_off == l0_off`); every row `0 <= r < N` evaluates to `dict[0]`.
   - `mode == 1` (`FIXED`): `l0` stores `bw0 = bw(N, b0)` `uint64` words of LSB-first `b0`-bit codes (`rk0_off == l1_off == l0_off + bw0 * 8`, `total_len == l1_off + 64`).
   - `mode == 2` (`DAC2`, `esc0 = (1 << b0) - 1`):
     - `l0` (`bw0 = bw(N, b0)` `uint64` words at `l0_off`): `N` packed `b0`-bit lanes; lane `< esc0` yields `code = lane`, while `lane == esc0` escapes to `l1`.
     - `rk0` (`rkw0 = rkw(bw0)` `uint64` words at `rk0_off`): 4-word superblock popcount rank directory; entry `wi >> 2` packs the `uint32` cumulative escape count before `wi & ~3` in bits `0..31` and four `uint8` intra-superblock prefix counts for `wi & 3 in 0..3` in bits `32..63`.
     - `l1` (`bw1 = bw(n1, b1)` `uint64` words at `l1_off`): `n1` LSB-first `b1`-bit codes storing `code - esc0` (`total_len == l1_off + bw1 * 8 + 64`).
   - `mode == 3` (`DAC3`, `esc0 = (1 << b0) - 1`, `esc1 = (1 << b1) - 1`):
     - `l0` (`bw0` words at `l0_off`), `rk0` (`rkw0` words at `rk0_off`), `l1` (`bw1 = bw(n1, b1)` `uint64` words of `b1`-bit lanes at `l1_off`), `rk1` (`rkw1 = rkw(bw1)` `uint64` superblock rank words at `rk1_off = l1_off + bw1 * 8`), and `l2` (`bw2 = bw(n2, b2)` `uint64` words at `l2_off = rk1_off + rkw1 * 8` storing `code - esc0 - esc1`, with `total_len == l2_off + bw2 * 8 + 64`).
3. **Serialized Tail Padding (`total_len - 64 .. total_len`):** Exactly **`64` trailing zero bytes** are stored inside the serialized blob so branchless 32-bit, 64-bit, and SIMD bit-extract loads never read past buffer bounds.
