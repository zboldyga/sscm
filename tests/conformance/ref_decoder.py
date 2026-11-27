"""Clean-room pure-Python reference decoder & validator for SSCM (`2codec-lean`, `spec/FORMAT.md`).

Implemented strictly from `spec/FORMAT.md` using only the Python standard library, NumPy, and SciPy
(zero imports from `sscm._core` or any C/CUDA extension) to serve as an independent differential
oracle for conformance and unit testing.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

MAGIC_DATA = b"SSCMDAT\x01"
MAGIC_AUX = b"SSCMAUX\x01"
HEADER_BYTES = 64
AUX_TABLE_BYTES = 480

_P1 = 11400714785074694791
_P2 = 14029467366897019727
_P3 = 1609587929392839161
_P4 = 9650029242287828579
_P5 = 2870177450012600261
_M64 = 0xFFFFFFFFFFFFFFFF


class CorruptFormatError(ValueError):
    """Raised by the reference decoder when any `spec/FORMAT.md` invariant is violated."""


def _rotl64(x: int, r: int) -> int:
    x &= _M64
    return ((x << r) | (x >> (64 - r))) & _M64


def _xxh_round(acc: int, inp: int) -> int:
    acc = (acc + (inp * _P2)) & _M64
    acc = _rotl64(acc, 31)
    return (acc * _P1) & _M64


def _xxh_merge(acc: int, val: int) -> int:
    val = _xxh_round(0, val)
    acc ^= val
    return (acc * _P1 + _P4) & _M64


def xxh64_ref(buf: bytes | memoryview, seed: int = 0) -> int:
    """Pure-Python XXH64 reference implementation."""
    mv = memoryview(buf).cast("B")
    n = len(mv)
    pos = 0
    if n >= 32:
        v1 = (seed + _P1 + _P2) & _M64
        v2 = (seed + _P2) & _M64
        v3 = seed & _M64
        v4 = (seed - _P1) & _M64
        limit = n - 32
        while pos <= limit:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", mv, pos)
            v1 = _xxh_round(v1, k1)
            v2 = _xxh_round(v2, k2)
            v3 = _xxh_round(v3, k3)
            v4 = _xxh_round(v4, k4)
            pos += 32
        h64 = (_rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)) & _M64
        h64 = _xxh_merge(h64, v1)
        h64 = _xxh_merge(h64, v2)
        h64 = _xxh_merge(h64, v3)
        h64 = _xxh_merge(h64, v4)
    else:
        h64 = (seed + _P5) & _M64

    h64 = (h64 + n) & _M64
    while pos + 8 <= n:
        (k1,) = struct.unpack_from("<Q", mv, pos)
        h64 ^= _xxh_round(0, k1)
        h64 = (_rotl64(h64, 27) * _P1 + _P4) & _M64
        pos += 8
    if pos + 4 <= n:
        (k32,) = struct.unpack_from("<I", mv, pos)
        h64 ^= (k32 * _P1) & _M64
        h64 = (_rotl64(h64, 23) * _P2 + _P3) & _M64
        pos += 4
    while pos < n:
        h64 ^= (mv[pos] * _P5) & _M64
        h64 = (_rotl64(h64, 11) * _P1) & _M64
        pos += 1

    h64 ^= h64 >> 33
    h64 = (h64 * _P2) & _M64
    h64 ^= h64 >> 29
    h64 = (h64 * _P3) & _M64
    h64 ^= h64 >> 32
    return h64


class BitReader:
    """Bounds-checked LSB-first bit reader over an exact byte slice."""

    def __init__(self, data: bytes | memoryview, max_bits: int | None = None):
        self.mv = memoryview(data).cast("B")
        self.bit_len = len(self.mv) * 8 if max_bits is None else max_bits
        if self.bit_len > len(self.mv) * 8:
            raise CorruptFormatError("BitReader max_bits exceeds backing byte slice")

    def get(self, pos: int, n: int) -> int:
        if n == 0:
            return 0
        if n < 0 or n > 64 or pos < 0 or pos + n > self.bit_len:
            raise CorruptFormatError(f"Out-of-bounds bit read: pos={pos}, n={n}, bit_len={self.bit_len}")
        b0 = pos >> 3
        b1 = (pos + n + 7) >> 3
        val = int.from_bytes(self.mv[b0:b1], "little")
        return (val >> (pos & 7)) & ((1 << n) - 1)


def _bw(x: int) -> int:
    return int(x).bit_length()


def _sef_l(k: int, U: int) -> int:
    """Deterministic `SEF-64` low-bit width `l in 0..bw(U - k)` (`spec/FORMAT.md` §3.2)."""
    if k <= 0 or k >= U:
        return 0
    Z = U - k
    max_l = _bw(Z)
    d = max_l - _bw(k)
    lo = (d - 1) if d > 1 else 0
    hi = min(max_l - 1, max(0, d + 1))
    best_l = lo
    best_cost: int | None = None
    for l in range(lo, hi + 1):
        cost = k * (l + 1) + (Z >> l)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_l = l
    if best_cost is None or k * max_l < best_cost:
        best_l = max_l
    return best_l


def unpack_u32_ref(buf: bytes | memoryview, n: int) -> np.ndarray:
    """Reference decoder for `FOR-256`/Rice packed `uint32` arrays (`spec/FORMAT.md` §2)."""
    mv = memoryview(buf).cast("B")
    if n < 0:
        raise CorruptFormatError("negative count")
    if n == 0:
        if len(mv) != 0:
            raise CorruptFormatError("non-empty section for n == 0")
        return np.zeros(0, dtype=np.uint32)

    br = BitReader(mv)
    out = np.empty(n, dtype=np.uint32)
    pos = 0
    for i0 in range(0, n, 256):
        cnt = min(256, n - i0)
        has_mn = br.get(pos, 1)
        pos += 1
        if has_mn:
            bmn = br.get(pos, 5) + 1
            pos += 5
            mn = br.get(pos, bmn)
            pos += bmn
        else:
            mn = 0
        mode = br.get(pos, 6)
        pos += 6
        if mode == 0:
            out[i0 : i0 + cnt] = mn
        elif 1 <= mode <= 32:
            b = mode
            for i in range(cnt):
                d = br.get(pos, b)
                pos += b
                if mn + d >= (1 << 32):
                    raise CorruptFormatError("FOR-256 uint32 overflow")
                out[i0 + i] = mn + d
        elif 33 <= mode <= 55:
            k = mode - 33
            rems = [0] * cnt
            if k > 0:
                for i in range(cnt):
                    rems[i] = br.get(pos, k)
                    pos += k
            for i in range(cnt):
                q = 0
                while True:
                    bit = br.get(pos, 1)
                    pos += 1
                    if bit == 1:
                        break
                    q += 1
                    if q > 65536:
                        raise CorruptFormatError("Rice quotient exceeds sane bound")
                v = mn + rems[i] + (q << k)
                if v >= (1 << 32):
                    raise CorruptFormatError("Rice-256 uint32 overflow")
                out[i0 + i] = v
        else:
            raise CorruptFormatError(f"Invalid pack_u32 mode {mode}")

    pad = (8 - (pos & 7)) & 7
    if pad and br.get(pos, pad) != 0:
        raise CorruptFormatError("Non-zero padding bits in pack_u32")
    pos += pad
    if (pos >> 3) != len(mv):
        raise CorruptFormatError(f"pack_u32 trailing bytes: consumed {pos >> 3} != {len(mv)}")
    return out


def _check_zero_tail_bits(br: BitReader, cur_bit: int, total_byte_len: int, label: str) -> None:
    if (((cur_bit + 63) >> 6) * 8) != total_byte_len:
        raise CorruptFormatError(f"{label}: bit length {cur_bit} does not match 8B-aligned byte length {total_byte_len}")
    rem = total_byte_len * 8 - cur_bit
    if rem > 0 and br.get(cur_bit, rem) != 0:
        raise CorruptFormatError(f"{label}: non-zero trailing padding bits")


def unpack_lfor64_ref(buf: bytes | memoryview, expected_Np: int, expected_total_bytes: int) -> np.ndarray:
    """Clean-room reference decoder & validator for Section 0 `LFOR-64` (`tile_row_byte_off[0..Np]`)."""
    mv = memoryview(buf).cast("B")
    if expected_Np < 0 or (len(mv) & 7) != 0:
        raise CorruptFormatError("LFOR-64 section length not 8-byte aligned")
    if expected_Np == 0:
        if len(mv) != 0 or expected_total_bytes != 0:
            raise CorruptFormatError("Non-empty LFOR-64 section for Np == 0")
        return np.zeros(1, dtype=np.uint64)
    if len(mv) < 32:
        raise CorruptFormatError("LFOR-64 section shorter than 32 bytes")

    n_rows, tot_bytes = struct.unpack_from("<2Q", mv, 0)
    if n_rows != expected_Np or tot_bytes != expected_total_bytes:
        raise CorruptFormatError("LFOR-64 header n_rows or total_bytes mismatch")

    n_blk = (n_rows + 63) >> 6
    hdr_end = 16 + 16 * n_blk
    if len(mv) < hdr_end:
        raise CorruptFormatError("LFOR-64 section truncated inside block headers")

    bits_mv = mv[hdr_end:]
    br = BitReader(bits_mv)
    out = np.zeros(n_rows + 1, dtype=np.uint64)
    cur_bit = 0
    prev_seam = 0

    for blk in range(n_blk):
        i0 = blk << 6
        cnt = min(64, n_rows - i0)
        B_blk, m = struct.unpack_from("<2Q", mv, 16 + 16 * blk)
        bit_off = m & ((1 << 41) - 1)
        b = (m >> 41) & 0x7F
        sc = (m >> 48) & 0xFFFF
        step = (sc & 0x7FF) << (sc >> 11)
        if b > 64 or bit_off != cur_bit:
            raise CorruptFormatError("LFOR-64 invalid b > 64 or discontinuous bit_off")
        need_bits = (cnt + 1) * b
        if cur_bit + need_bits > br.bit_len:
            raise CorruptFormatError("LFOR-64 bitstream truncated")
        prev_off = 0
        for j in range(cnt + 1):
            dj = br.get(cur_bit + j * b, b) if b > 0 else 0
            oj = (B_blk + j * step + dj) & _M64
            if j == 0:
                if oj != prev_seam:
                    raise CorruptFormatError("LFOR-64 block seam discontinuity")
            elif oj < prev_off:
                raise CorruptFormatError("LFOR-64 non-monotonic offsets")
            out[i0 + j] = oj
            prev_off = oj
        prev_seam = prev_off
        cur_bit += need_bits

    if prev_seam != tot_bytes:
        raise CorruptFormatError("LFOR-64 final offset != total_bytes")
    _check_zero_tail_bits(br, cur_bit, len(bits_mv), "LFOR-64")
    return out


def unpack_pfor64_ref(
    buf: bytes | memoryview, expected_n: int, max_allowed_val: int = _M64
) -> tuple[np.ndarray, int, int]:
    """Clean-room reference decoder & validator for Sections 1/2/3/5 `PFOR-64`."""
    mv = memoryview(buf).cast("B")
    if expected_n < 0 or (len(mv) & 7) != 0:
        raise CorruptFormatError("PFOR-64 section length not 8-byte aligned")
    if expected_n == 0:
        if len(mv) != 0:
            raise CorruptFormatError("Non-empty PFOR-64 section for n == 0")
        return np.zeros(0, dtype=np.uint64), 0, 0
    if len(mv) < 32:
        raise CorruptFormatError("PFOR-64 section shorter than 32-byte header")

    n_tot, n_st, v_or_off = struct.unpack_from("<3Q", mv, 0)
    mode = mv[24]
    if any(b != 0 for b in mv[25:32]):
        raise CorruptFormatError("Non-zero reserved header bytes in PFOR-64")
    if n_tot != expected_n:
        raise CorruptFormatError("PFOR-64 n_total mismatch")

    if mode == 0:
        if len(mv) != 32 or n_st != n_tot or v_or_off > max_allowed_val:
            raise CorruptFormatError("Invalid PFOR-64 MODE_CONST header or value")
        return np.full(expected_n, v_or_off, dtype=np.uint64), 0, int(n_st)

    if mode not in (1, 2) or n_st == 0 or n_st > n_tot:
        raise CorruptFormatError("Invalid PFOR-64 mode or n_stored")

    n_blk = (n_st + 63) >> 6
    hsz = 8 if mode == 1 else 16
    exp_bits_off = 32 + n_blk * hsz
    if v_or_off != exp_bits_off or len(mv) < exp_bits_off:
        raise CorruptFormatError("PFOR-64 bits_byte_off mismatch")

    bits_mv = mv[exp_bits_off:]
    br = BitReader(bits_mv)
    out = np.zeros(expected_n, dtype=np.uint64)
    cur_bit = 0

    for blk in range(n_blk):
        i0 = blk << 6
        cnt = min(64, n_st - i0)
        if mode == 1:
            (h,) = struct.unpack_from("<Q", mv, 32 + 8 * blk)
            bit_off = h & ((1 << 33) - 1)
            b_base = (h >> 33) & 0x3F
            has_exc = (h >> 39) & 1
            mn = h >> 40
            if b_base > 32:
                raise CorruptFormatError("PFOR-64 U24 b_base > 32")
        else:
            mn, w1 = struct.unpack_from("<2Q", mv, 32 + 16 * blk)
            if (w1 >> 56) != 0:
                raise CorruptFormatError("PFOR-64 U64 non-zero high header byte")
            bit_off = w1 & ((1 << 48) - 1)
            b_base = (w1 >> 48) & 0x7F
            has_exc = (w1 >> 55) & 1
            if b_base > 64:
                raise CorruptFormatError("PFOR-64 U64 b_base > 64")

        if bit_off != cur_bit or mn > max_allowed_val:
            raise CorruptFormatError("PFOR-64 discontinuous bit_off or mn > max_allowed_val")
        max_d = max_allowed_val - mn

        if not has_exc:
            need_bits = cnt * b_base
            if cur_bit + need_bits > br.bit_len:
                raise CorruptFormatError("PFOR-64 unpatched block truncated")
            for j in range(cnt):
                dj = br.get(cur_bit + j * b_base, b_base) if b_base > 0 else 0
                if dj > max_d:
                    raise CorruptFormatError("PFOR-64 value exceeds max_allowed_val")
                out[i0 + j] = mn + dj
            cur_bit += need_bits
        else:
            if cur_bit + 70 > br.bit_len:
                raise CorruptFormatError("PFOR-64 exception header truncated")
            emask = br.get(cur_bit, 64)
            if (cnt < 64 and (emask >> cnt) != 0) or emask == 0:
                raise CorruptFormatError("PFOR-64 invalid exc_mask")
            b_exc = br.get(cur_bit + 64, 6) + 1
            if b_base >= b_exc or (mode == 1 and b_exc > 32):
                raise CorruptFormatError("PFOR-64 invalid b_exc")
            n_exc = emask.bit_count()
            need_bits = 70 + cnt * b_base + n_exc * b_exc
            if cur_bit + need_bits > br.bit_len:
                raise CorruptFormatError("PFOR-64 patched block truncated")
            bpos = cur_bit + 70
            for j in range(cnt):
                dj = br.get(bpos + j * b_base, b_base) if b_base > 0 else 0
                if (emask >> j) & 1:
                    if dj != 0:
                        raise CorruptFormatError("PFOR-64 non-zero base slot at exception lane")
                else:
                    if dj > max_d:
                        raise CorruptFormatError("PFOR-64 base value exceeds max_allowed_val")
                    out[i0 + j] = mn + dj
            epos = bpos + cnt * b_base
            min_exc_d = 1 << b_base
            rank = 0
            for j in range(cnt):
                if (emask >> j) & 1:
                    de = br.get(epos + rank * b_exc, b_exc)
                    if de < min_exc_d or de > max_d:
                        raise CorruptFormatError("PFOR-64 exception delta out of bounds")
                    out[i0 + j] = mn + de
                    rank += 1
            cur_bit += need_bits

    _check_zero_tail_bits(br, cur_bit, len(bits_mv), "PFOR-64")
    return out, int(mode), int(n_st)


def unpack_sos_ref(buf: bytes | memoryview, G: int, n_tile_cols: int, tile_col_cuts: np.ndarray) -> np.ndarray:
    """Clean-room reference decoder & bijection validator for Section 4 (`src_of_stored[G]`)."""
    mv = memoryview(buf).cast("B")
    if G < 0 or (len(mv) & 7) != 0:
        raise CorruptFormatError("SOS section length not 8-byte aligned")
    if G == 0:
        if len(mv) != 0:
            raise CorruptFormatError("Non-empty SOS section for G == 0")
        return np.zeros(0, dtype=np.int64)
    if len(mv) < 16:
        raise CorruptFormatError("SOS section shorter than 16-byte header")

    mode = mv[0]
    if mode == 2:
        if any(b != 0 for b in mv[1:16]):
            raise CorruptFormatError("Non-zero reserved bytes in SOS RAW_I32 header")
        exp_len = 16 + (((G * 4) + 7) & ~7)
        if len(mv) != exp_len:
            raise CorruptFormatError("SOS RAW_I32 byte length mismatch")
        if (G & 1) and bytes(mv[16 + 4 * G : exp_len]) != b"\x00\x00\x00\x00":
            raise CorruptFormatError("Non-zero padding word in SOS RAW_I32")
        out = np.frombuffer(mv[16 : 16 + 4 * G], dtype="<i4").astype(np.int64)
    elif mode in (0, 1):
        gnz = int(tile_col_cuts[n_tile_cols])
        exp_runs = (n_tile_cols + (1 if G > gnz else 0)) if mode == 0 else n_tile_cols
        if mode == 1:
            if G <= gnz:
                raise CorruptFormatError("SOS DEAD_PACKED invalid when G == cuts[S]")
            exp_bw = _bw(G - 1) if G > 1 else 0
        else:
            exp_bw = 0
        if mv[1] != exp_runs or mv[2] != exp_bw or any(b != 0 for b in mv[3:8]):
            raise CorruptFormatError("Invalid SOS SEF64 header fields")
        (total_bits,) = struct.unpack_from("<Q", mv, 8)
        roff_end = 16 + 8 * (exp_runs + 1)
        if len(mv) < roff_end:
            raise CorruptFormatError("SOS SEF64 truncated inside run_bit_off")
        bits_mv = mv[roff_end:]
        if (((total_bits + 63) >> 6) * 8) != len(bits_mv):
            raise CorruptFormatError("SOS SEF64 byte length mismatch")
        roff = struct.unpack_from(f"<{exp_runs + 1}Q", mv, 16)
        if roff[0] != 0:
            raise CorruptFormatError("SOS SEF64 run_bit_off[0] != 0")
        br = BitReader(bits_mv)
        out = np.empty(G, dtype=np.int64)
        for r in range(exp_runs):
            rlo = int(tile_col_cuts[r]) if r < n_tile_cols else gnz
            rhi = int(tile_col_cuts[r + 1]) if r < n_tile_cols else G
            if roff[r + 1] < roff[r]:
                raise CorruptFormatError("SOS SEF64 non-monotonic run_bit_off")
            seq, end_p = _decode_sef64(br, int(roff[r]), rhi - rlo, G)
            if end_p != int(roff[r + 1]):
                raise CorruptFormatError("SOS SEF64 run bit end mismatch")
            out[rlo:rhi] = seq
        cur_bit = int(roff[exp_runs])
        if mode == 1:
            for g in range(gnz, G):
                out[g] = br.get(cur_bit, exp_bw) if exp_bw > 0 else 0
                cur_bit += exp_bw
        if cur_bit != total_bits:
            raise CorruptFormatError("SOS SEF64 total_bits mismatch")
        _check_zero_tail_bits(br, cur_bit, len(bits_mv), "SOS-SEF64")
    else:
        raise CorruptFormatError(f"Unknown SOS mode {mode}")

    if int(out.min()) < 0 or int(out.max()) >= G:
        raise CorruptFormatError("src_of_stored out of [0, G)")
    seen = np.zeros(G, dtype=np.uint8)
    seen[out] = 1
    if int(seen.sum()) != G:
        raise CorruptFormatError("src_of_stored is not a bijection")
    for s in range(n_tile_cols):
        sub = out[tile_col_cuts[s] : tile_col_cuts[s + 1]]
        if len(sub) > 1 and np.any(sub[1:] <= sub[:-1]):
            raise CorruptFormatError(f"src_of_stored not strictly ascending inside tile {s}")
    return out


@dataclass
class DecodedStoreRef:
    n_rows: int
    n_cols: int
    total_nnz: int
    n_tile_cols: int
    ndense: int
    pos_mode: int
    gene_nnz_exact: bool
    RG: int
    band: int
    max_value: int
    tile_col_cuts: np.ndarray
    wm: np.ndarray
    wl: np.ndarray
    tile_row_byte_off: np.ndarray
    cell_nnz: np.ndarray
    cell_total: np.ndarray
    gene_nnz: np.ndarray
    src_of_stored: np.ndarray
    row_order: np.ndarray | None
    csr: sp.csr_array


def _parse_header(mv: memoryview, expected_magic: bytes, max_flag_mask: int) -> tuple:
    if len(mv) < HEADER_BYTES:
        raise CorruptFormatError(f"Stream shorter than 64B header ({len(mv)}B)")
    magic = bytes(mv[:8])
    if magic != expected_magic:
        raise CorruptFormatError(f"Bad magic {magic!r} != {expected_magic!r}")
    vmaj, vmin, end, n_tile_cols, ndense, flags = struct.unpack_from("<HHBBBB", mv, 8)
    if vmaj != 1:
        raise CorruptFormatError(f"Unsupported major version {vmaj}")
    if end != 1:
        raise CorruptFormatError(f"Unsupported endianness {end}")
    if flags & ~max_flag_mask:
        raise CorruptFormatError(f"Unknown header flags 0x{flags:02x}")
    n_rows, n_cols, total_nnz, payload_bytes, payload_xxh, header_xxh = struct.unpack_from("<6Q", mv, 16)
    if xxh64_ref(mv[:56]) != header_xxh:
        raise CorruptFormatError("Header xxHash64 mismatch")
    if len(mv) < HEADER_BYTES + payload_bytes:
        raise CorruptFormatError("Stream truncated before payload_bytes")
    payload = mv[HEADER_BYTES : HEADER_BYTES + payload_bytes]
    if xxh64_ref(payload) != payload_xxh:
        raise CorruptFormatError("Payload xxHash64 mismatch")
    if n_tile_cols > 64 or ndense > n_tile_cols:
        raise CorruptFormatError(f"Invalid n_tile_cols={n_tile_cols}, ndense={ndense}")
    if n_cols > 0x7FFFFFFF:
        raise CorruptFormatError(f"n_cols={n_cols} exceeds int32 max")
    return vmaj, vmin, n_tile_cols, ndense, flags, n_rows, n_cols, total_nnz, payload_bytes, payload


def _decode_sef64(br: BitReader, pos: int, k: int, U: int) -> tuple[list[int], int]:
    """Reference decoder & checkpoint validator for `SEF-64(seq, k, U)` (`spec/FORMAT.md` §3.2)."""
    if k == 0:
        return [], pos
    if k == U:
        return list(range(U)), pos
    if k < 0 or k > U:
        raise CorruptFormatError(f"Invalid SEF-64 k={k}, U={U}")

    Z = U - k
    l = _sef_l(k, U)
    max_hq = Z >> l
    lows = [br.get(pos + i * l, l) if l > 0 else 0 for i in range(k)]
    cp_pos = pos + k * l

    if max_hq == 0:
        seq: list[int] = []
        for i, y in enumerate(lows):
            if y > Z:
                raise CorruptFormatError("SEF-64 low part exceeds Z")
            val = y + i
            if seq and val <= seq[-1]:
                raise CorruptFormatError("SEF-64 non-monotonic sequence")
            seq.append(val)
        return seq, cp_pos

    ncp = (k - 1) >> 6
    pcw = _bw(max_hq) if k > 64 else 0
    cps = [br.get(cp_pos + c * pcw, pcw) if pcw > 0 else 0 for c in range(ncp)]
    hp = cp_pos + ncp * pcw
    hlen = k + max_hq
    seq = []
    for p in range(hlen):
        if br.get(hp + p, 1):
            idx = len(seq)
            if idx >= k:
                raise CorruptFormatError("SEF-64 high bits contain > k set bits")
            if p < idx:
                raise CorruptFormatError("SEF-64 high bit position < idx")
            hq = p - idx
            if hq > max_hq:
                raise CorruptFormatError("SEF-64 high quotient > max_hq")
            y = (hq << l) | lows[idx]
            if y > Z:
                raise CorruptFormatError("SEF-64 y > Z")
            val = y + idx
            if seq and val <= seq[-1]:
                raise CorruptFormatError("SEF-64 non-monotonic sequence")
            seq.append(val)
    if len(seq) != k:
        raise CorruptFormatError(f"SEF-64 decoded {len(seq)} != {k} items")
    for c, cp_hq in enumerate(cps):
        idx = 64 * (c + 1)
        if ((seq[idx] - idx) >> l) != cp_hq:
            raise CorruptFormatError("SEF-64 checkpoint mismatch")
    return seq, hp + hlen


def _decode_positions(
    br: BitReader, pos: int, tag: int, m: int, U: int, s: int, ndense: int
) -> tuple[list[int], int]:
    ncp = (m - 1) >> 6
    if tag == 0:
        cur = pos
        cps_bm = []
        if m > 64 and U > 1024:
            pcw = _bw(U - 1)
            for _ in range(ncp):
                cps_bm.append(br.get(cur, pcw))
                cur += pcw
        ids = [g for g in range(U) if br.get(cur + g, 1)]
        if len(ids) != m:
            raise CorruptFormatError(f"Bitmap-64 popcount {len(ids)} != m={m}")
        for c, cp_g in enumerate(cps_bm):
            if ids[64 * (c + 1)] != cp_g:
                raise CorruptFormatError("Bitmap-64 checkpoint mismatch")
        return ids, cur + U

    if tag == 1:
        if s < ndense or 2 * m > U:
            raise CorruptFormatError("Present SEF-64 disallowed in dense band or when 2*m > U")
        return _decode_sef64(br, pos, m, U)

    if tag == 2:
        if s < ndense or 2 * m <= U:
            raise CorruptFormatError("Absent SEF-64 disallowed in dense band or when 2*m <= U")
        z = U - m
        if z == 0:
            return list(range(U)), pos
        cur = pos
        cps_aef = []
        if m > 64:
            pcw = _bw(U - 1)
            for _ in range(ncp):
                cps_aef.append(br.get(cur, pcw))
                cur += pcw
        abs_ids, vpos = _decode_sef64(br, cur, z, U)
        abs_set = set(abs_ids)
        ids = [g for g in range(U) if g not in abs_set]
        if len(ids) != m:
            raise CorruptFormatError("Absent-SEF-64 complement count mismatch")
        for c, cp_g in enumerate(cps_aef):
            if ids[64 * (c + 1)] != cp_g:
                raise CorruptFormatError("Absent-SEF-64 present checkpoint mismatch")
        return ids, vpos

    raise CorruptFormatError(f"Unknown position tag {tag}")


def _decode_values(br: BitReader, pos: int, m: int, max_value: int) -> tuple[list[int], int]:
    if br.get(pos, 1) == 1:
        if max_value < 1:
            raise CorruptFormatError("all_ones value > max_value=0")
        return [1] * m, pos + 1
    vhdr = br.get(pos, 7)
    cur = pos + 7
    k_hdr = (vhdr >> 1) & 7
    np_u = (vhdr >> 4) & 3
    has_ovf = (vhdr >> 6) & 1
    if np_u > 2:
        raise CorruptFormatError(f"Invalid np_u={np_u} > 2")
    if k_hdr == 7:
        k = 7 + br.get(cur, 4)
        cur += 4
    else:
        k = k_hdr
    vmax_base = (np_u + 1) << k
    idx_w = _bw(m - 1) if m > 1 else 0
    ncp = (m - 1) >> 6

    rems = [0] * m
    for b in range(k):
        for i in range(m):
            if br.get(cur + b * m + i, 1):
                rems[i] |= 1 << b
    cur += k * m

    quots = [0] * m
    if np_u == 1:
        for i in range(m):
            quots[i] = br.get(cur + i, 1)
        cur += m
    elif np_u == 2:
        q1_cnt = (br.get(cur, idx_w) if idx_w > 0 else 0) + 1
        cur += idx_w
        if q1_cnt > m:
            raise CorruptFormatError("q1_cnt > m")
        e1 = [br.get(cur + i, 1) for i in range(m)]
        cur += m
        if sum(e1) != q1_cnt:
            raise CorruptFormatError(f"popcount(E1)={sum(e1)} != q1_cnt={q1_cnt}")
        if m > 64:
            qcw = _bw(q1_cnt)
            running = 0
            for c in range(ncp):
                running += sum(e1[64 * c : 64 * (c + 1)])
                cp_val = br.get(cur, qcw) if qcw > 0 else 0
                cur += qcw
                if cp_val != running:
                    raise CorruptFormatError("Q2 checkpoint mismatch")
        rk = 0
        for i in range(m):
            if e1[i]:
                q2 = br.get(cur + rk, 1)
                rk += 1
                quots[i] = 1 + q2
        cur += q1_cnt

    vals = [1 + rems[i] + (quots[i] << k) for i in range(m)]

    if has_ovf:
        ovf_mode = br.get(cur, 1)
        cur += 1
        n_ovf = (br.get(cur, idx_w) if idx_w > 0 else 0) + 1
        cur += idx_w
        if n_ovf > m:
            raise CorruptFormatError("n_ovf > m")
        vw_code = br.get(cur, 5)
        cur += 5
        val_w = 32 if vw_code == 31 else vw_code
        if ovf_mode == 0:
            prev_idx = -1
            for _ in range(n_ovf):
                oi = br.get(cur, idx_w) if idx_w > 0 else 0
                cur += idx_w
                ex = br.get(cur, val_w) if val_w > 0 else 0
                cur += val_w
                if oi <= prev_idx or oi >= m:
                    raise CorruptFormatError("Overflow index non-ascending or >= m")
                if rems[oi] != 0 or quots[oi] != 0:
                    raise CorruptFormatError("Overflow entry had non-zero base plane bits")
                patched = vmax_base + 1 + ex
                if patched >= (1 << 32):
                    raise CorruptFormatError("Overflow value >= 2^32")
                vals[oi] = patched
                prev_idx = oi
        else:
            ovf_mask = [br.get(cur + i, 1) for i in range(m)]
            cur += m
            if sum(ovf_mask) != n_ovf:
                raise CorruptFormatError(f"popcount(ovf_mask)={sum(ovf_mask)} != n_ovf={n_ovf}")
            if m > 64:
                ovf_cw = _bw(n_ovf)
                running = 0
                for c in range(ncp):
                    running += sum(ovf_mask[64 * c : 64 * (c + 1)])
                    cp_val = br.get(cur, ovf_cw) if ovf_cw > 0 else 0
                    cur += ovf_cw
                    if cp_val != running:
                        raise CorruptFormatError("ovf_chk checkpoint mismatch")
            for oi in range(m):
                if ovf_mask[oi]:
                    if rems[oi] != 0 or quots[oi] != 0:
                        raise CorruptFormatError("Overflow entry had non-zero base plane bits")
                    ex = br.get(cur, val_w) if val_w > 0 else 0
                    cur += val_w
                    patched = vmax_base + 1 + ex
                    if patched >= (1 << 32):
                        raise CorruptFormatError("Overflow value >= 2^32")
                    vals[oi] = patched

    if any(v < 1 or v > max_value for v in vals):
        raise CorruptFormatError("Decoded value exceeds store max_value")
    return vals, cur


def decode_store_ref(data_bytes: bytes | memoryview, aux_bytes: bytes | memoryview) -> DecodedStoreRef:
    """Validate and decode `(data_bytes, aux_bytes)` from scratch into a canonical `scipy.sparse.csr_array`."""
    dmv = memoryview(data_bytes).cast("B")
    amv = memoryview(aux_bytes).cast("B")

    d_vmaj, d_vmin, d_ntc, d_nd, d_flags, N, G, total_nnz, d_pay_len, d_pay = _parse_header(dmv, MAGIC_DATA, 0x41)
    a_vmaj, a_vmin, a_ntc, a_nd, a_flags, a_N, a_G, a_nnz, a_pay_len, a_pay = _parse_header(amv, MAGIC_AUX, 0x47)
    _ = (d_vmaj, a_vmaj)

    if (d_ntc, d_nd, N, G, total_nnz) != (a_ntc, a_nd, a_N, a_G, a_nnz):
        raise CorruptFormatError("Header mismatch between data and aux")
    if d_vmin != a_vmin:
        raise CorruptFormatError("vmin mismatch between data and aux")
    if (d_flags & 0x41) != (a_flags & 0x41):
        raise CorruptFormatError("pos_mode or row_tiles flag mismatch between data and aux")
    if a_pay_len < AUX_TABLE_BYTES or (a_pay_len & 7) != 0:
        raise CorruptFormatError("aux payload shorter than 480B layout table or not 8B-aligned")

    n_tile_cols = d_ntc
    ndense = d_nd
    pos_mode = d_flags & 1
    has_row_tiles = bool((d_flags & 0x40) != 0)
    gene_nnz_exact = bool((a_flags >> 1) & 1)
    has_row_order = bool((a_flags >> 2) & 1)

    if total_nnz == 0 and (n_tile_cols != 0 or ndense != 0 or d_pay_len != 0 or has_row_tiles):
        raise CorruptFormatError("total_nnz == 0 requires n_tile_cols == 0, ndense == 0, payload_bytes == 0, !has_row_tiles")
    if total_nnz > 0 and (n_tile_cols == 0 or d_pay_len == 0):
        raise CorruptFormatError("total_nnz > 0 requires n_tile_cols >= 1 and payload_bytes > 0")
    if total_nnz > N * G:
        raise CorruptFormatError("total_nnz > N * G")

    RG, band, max_value, rsv0 = struct.unpack_from("<4I", a_pay, 0)
    if RG < 1 or RG > 0x7FFFFFFF or band < 1 or band > 0x7FFFFFFF:
        raise CorruptFormatError("Invalid RG/band in aux table")
    if not has_row_tiles:
        if rsv0 != 0:
            raise CorruptFormatError("Non-zero reserved0 in v1.0 aux table")
        tr_shift = 0
    else:
        if rsv0 < 1 or rsv0 > 6 or N == 0 or G == 0 or total_nnz == 0 or (G << rsv0) > 0x7FFFFFFF:
            raise CorruptFormatError("Invalid tile_row_shift in aux table")
        tr_shift = int(rsv0)
    B = 1 << tr_shift
    Np = 0 if N == 0 else (((N - 1) >> tr_shift) + 1)

    if (total_nnz == 0 and max_value != 0) or (total_nnz > 0 and max_value == 0):
        raise CorruptFormatError("Inconsistent total_nnz vs max_value")
    tile_col_cuts_all = np.frombuffer(a_pay[16:276], dtype="<i4").copy()
    wm_all = np.frombuffer(a_pay[276:340], dtype=np.uint8).copy()
    wl_all = np.frombuffer(a_pay[340:404], dtype=np.uint8).copy()
    (max_tile_row_nnz,) = struct.unpack_from("<I", a_pay, 404)
    sec_len = struct.unpack_from("<6Q", a_pay, 408)
    rsv2 = struct.unpack_from("<3Q", a_pay, 456)
    if any(x != 0 for x in rsv2):
        raise CorruptFormatError("Non-zero reserved fields in aux layout table")
    if any((ln & 7) != 0 for ln in sec_len):
        raise CorruptFormatError("Unaligned section length in aux layout table")
    if AUX_TABLE_BYTES + sum(sec_len) != a_pay_len:
        raise CorruptFormatError("Section lengths do not sum to aux.payload_bytes")

    tile_col_cuts = tile_col_cuts_all[: n_tile_cols + 1]
    if tile_col_cuts[0] != 0 or tile_col_cuts[n_tile_cols] > G:
        raise CorruptFormatError("Invalid tile_col_cuts endpoints")
    for s in range(n_tile_cols):
        if tile_col_cuts[s + 1] <= tile_col_cuts[s]:
            raise CorruptFormatError("Non-monotonic tile_col_cuts")
        u_s = int(tile_col_cuts[s + 1] - tile_col_cuts[s]) << tr_shift
        if u_s > 0x7FFFFFFF:
            raise CorruptFormatError("Tile universe overflows int32")
        if wm_all[s] > 32 or wl_all[s] < 1 or wl_all[s] > 32:
            raise CorruptFormatError("Invalid wm/wl bit widths")
        if has_row_tiles:
            max_m = 0xFFFFFFFF if wm_all[s] == 32 else (1 << int(wm_all[s]))
            if u_s > max_m:
                raise CorruptFormatError("wm[s] too narrow for row-tiled universe")
    if np.any(tile_col_cuts_all[n_tile_cols + 1 :] != 0) or np.any(wm_all[n_tile_cols:] != 0) or np.any(wl_all[n_tile_cols:] != 0):
        raise CorruptFormatError("Non-zero trailing entries in tile_col_cuts/wm/wl")

    active_g = int(tile_col_cuts[n_tile_cols])
    max_possible_tr_nnz = active_g << tr_shift
    if total_nnz == 0:
        if max_tile_row_nnz != 0:
            raise CorruptFormatError("max_tile_row_nnz != 0 when total_nnz == 0")
    else:
        min_max_nnz = (total_nnz - 1) // Np + 1
        if max_tile_row_nnz < min_max_nnz or max_tile_row_nnz > max_possible_tr_nnz or max_tile_row_nnz > total_nnz:
            raise CorruptFormatError("Invalid max_tile_row_nnz in aux layout table")

    wm = wm_all[:n_tile_cols]
    wl = wl_all[:n_tile_cols]

    # Unpack the 6 succinct sections
    off = AUX_TABLE_BYTES
    slices = []
    for ln in sec_len:
        slices.append(a_pay[off : off + ln])
        off += ln

    tile_row_byte_off = unpack_lfor64_ref(slices[0], Np, d_pay_len)

    cnnz_u64, _, _ = unpack_pfor64_ref(slices[1], Np, min(0xFFFFFFFF, max_possible_tr_nnz))
    cell_nnz = cnnz_u64.astype(np.uint32)
    if int(cnnz_u64.sum(dtype=np.uint64)) != total_nnz:
        raise CorruptFormatError("sum(cell_nnz) != total_nnz")
    obs_max_cnnz = int(cell_nnz.max()) if Np > 0 else 0
    if obs_max_cnnz != max_tile_row_nnz:
        raise CorruptFormatError("max(cell_nnz) != max_tile_row_nnz")
    for ps in range(Np):
        b_rows = min(B, N - (ps << tr_shift))
        if int(cell_nnz[ps]) > active_g * b_rows:
            raise CorruptFormatError("cell_nnz[ps] exceeds active_g * valid_subrows")

    cell_exc, _, _ = unpack_pfor64_ref(slices[2], Np, _M64)
    if Np > 0 and np.any(cell_exc > (_M64 - cnnz_u64)):
        raise CorruptFormatError("cell_total uint64 overflow")
    cell_total = cnnz_u64 + cell_exc

    gene_nnz_st, gnnz_mode, gnnz_nst = unpack_pfor64_ref(slices[3], G, N if gene_nnz_exact else _M64)
    if gene_nnz_exact:
        if gnnz_nst > active_g and not (gnnz_mode == 0 and (G == 0 or int(gene_nnz_st[0]) == 0)):
            raise CorruptFormatError("Non-zero dead column gene_nnz_st")
        if G > active_g and np.any(gene_nnz_st[active_g:] != 0):
            raise CorruptFormatError("Non-zero dead column gene_nnz_st")
        if int(gene_nnz_st.sum(dtype=np.uint64)) != total_nnz:
            raise CorruptFormatError("sum(gene_nnz_st) != total_nnz")

    src_of_stored = unpack_sos_ref(slices[4], G, n_tile_cols, tile_col_cuts)

    gene_nnz = np.zeros(G, dtype=np.uint64)
    if G > 0:
        gene_nnz[src_of_stored] = gene_nnz_st

    row_order: np.ndarray | None = None
    if has_row_order:
        ro_u64, _, _ = unpack_pfor64_ref(slices[5], N, max(0, N - 1))
        row_order = ro_u64.astype(np.int64)
        if N > 0:
            if int(row_order.min()) < 0 or int(row_order.max()) >= N:
                raise CorruptFormatError("row_order out of [0, N)")
            rseen = np.zeros(N, dtype=np.uint8)
            rseen[row_order] = 1
            if int(rseen.sum()) != N:
                raise CorruptFormatError("row_order is not a bijection")
    elif len(slices[5]) != 0:
        raise CorruptFormatError("Unexpected bytes in row_order section when has_row_order == 0")

    # Decode all Np stored records into N logical source rows
    rows_cols: list[np.ndarray] = [np.zeros(0, dtype=np.int32) for _ in range(N)]
    rows_vals: list[np.ndarray] = [np.zeros(0, dtype=np.uint32) for _ in range(N)]
    b_mask = B - 1

    for ps in range(Np):
        b0 = int(tile_row_byte_off[ps])
        b1 = int(tile_row_byte_off[ps + 1])
        rec_bytes = b1 - b0
        if cell_nnz[ps] == 0:
            if rec_bytes != 0 or cell_total[ps] != 0:
                raise CorruptFormatError(f"Empty record {ps} has non-zero bytes or cell_total")
            continue
        if rec_bytes == 0:
            raise CorruptFormatError(f"Non-empty record {ps} has 0 bytes")
        rec_br = BitReader(d_pay[b0:b1], rec_bytes * 8)
        tile_mask = rec_br.get(0, n_tile_cols)
        if tile_mask == 0:
            raise CorruptFormatError(f"Non-empty record {ps} has tile_mask == 0")

        sp_mask = tile_mask & ~((1 << ndense) - 1)
        n_sp = sp_mask.bit_count()
        tag_bits = rec_br.get(n_tile_cols, n_sp) if n_sp > 0 else 0
        p = n_tile_cols + n_sp
        sp_idx = 0

        active_segs = []
        for s in range(n_tile_cols):
            if (tile_mask >> s) & 1:
                U_s = int(tile_col_cuts[s + 1] - tile_col_cuts[s]) << tr_shift
                m_s = (rec_br.get(p, int(wm[s])) + 1) if wm[s] > 0 else 1
                p += int(wm[s])
                if m_s < 1 or m_s > U_s:
                    raise CorruptFormatError(f"Record {ps} seg {s}: m_s={m_s} out of [1, {U_s}]")
                if s >= ndense:
                    tbit = (tag_bits >> sp_idx) & 1
                    sp_idx += 1
                    tag = 0 if tbit == 0 else (1 if 2 * m_s <= U_s else 2)
                else:
                    tag = 0
                L_s = rec_br.get(p, int(wl[s]))
                p += int(wl[s])
                active_segs.append((s, U_s, m_s, tag, L_s))

        tr_base = ps << tr_shift
        valid_b = min(B, N - tr_base)
        sub_cols: list[list[int]] = [[] for _ in range(valid_b)]
        sub_vals: list[list[int]] = [[] for _ in range(valid_b)]
        rec_nnz = 0
        rec_tot = 0

        for s, U_s, m_s, tag, L_s in active_segs:
            seg_start = p
            seg_end = seg_start + L_s
            if seg_end > rec_bytes * 8:
                raise CorruptFormatError(f"Record {ps} seg {s} L_s overflows record")
            seg_br = BitReader(d_pay[b0:b1], seg_end)
            ids, vpos = _decode_positions(seg_br, seg_start, tag, m_s, U_s, s, ndense)
            vals, end_pos = _decode_values(seg_br, vpos, m_s, max_value)
            if end_pos != seg_end:
                raise CorruptFormatError(f"Record {ps} seg {s}: decoded bit end {end_pos} != {seg_end}")
            lo = int(tile_col_cuts[s])
            for loc_id, val in zip(ids, vals):
                sub_r = loc_id & b_mask
                if sub_r >= valid_b:
                    raise CorruptFormatError(f"Record {ps} seg {s}: tail sub-row {sub_r} >= {valid_b}")
                st_c = lo + (loc_id >> tr_shift)
                sub_cols[sub_r].append(int(src_of_stored[st_c]))
                sub_vals[sub_r].append(val)
                rec_nnz += 1
                rec_tot += val
            p = seg_end

        pad = (8 - (p & 7)) & 7
        if pad and rec_br.get(p, pad) != 0:
            raise CorruptFormatError(f"Record {ps}: non-zero record padding bits")
        if ((p + pad) >> 3) != rec_bytes:
            raise CorruptFormatError(f"Record {ps}: record length mismatch {(p + pad) >> 3} != {rec_bytes}")
        if rec_nnz != int(cell_nnz[ps]):
            raise CorruptFormatError(f"Record {ps}: decoded nnz {rec_nnz} != cell_nnz {cell_nnz[ps]}")
        if rec_tot != int(cell_total[ps]):
            raise CorruptFormatError(f"Record {ps}: decoded sum {rec_tot} != cell_total {cell_total[ps]}")

        for lr in range(valid_b):
            if not sub_cols[lr]:
                continue
            r = tr_base + lr
            dst_r = int(row_order[r]) if row_order is not None else r
            c_arr = np.asarray(sub_cols[lr], dtype=np.int32)
            v_arr = np.asarray(sub_vals[lr], dtype=np.uint32)
            ord_c = np.argsort(c_arr, kind="mergesort")
            rows_cols[dst_r] = c_arr[ord_c]
            rows_vals[dst_r] = v_arr[ord_c]

    indptr = np.zeros(N + 1, dtype=np.int64)
    for r in range(N):
        indptr[r + 1] = indptr[r] + len(rows_cols[r])
    indices = np.concatenate(rows_cols) if total_nnz > 0 else np.zeros(0, dtype=np.int32)
    data = np.concatenate(rows_vals) if total_nnz > 0 else np.zeros(0, dtype=np.uint32)
    csr = sp.csr_array((data, indices, indptr), shape=(N, G))

    if gene_nnz_exact and G > 0:
        actual_gnnz = np.bincount(indices, minlength=G).astype(np.uint64)
        if not np.array_equal(actual_gnnz, gene_nnz):
            raise CorruptFormatError("gene_nnz mismatch when gene_nnz_exact == True")

    return DecodedStoreRef(
        n_rows=N,
        n_cols=G,
        total_nnz=total_nnz,
        n_tile_cols=n_tile_cols,
        ndense=ndense,
        pos_mode=pos_mode,
        gene_nnz_exact=gene_nnz_exact,
        RG=RG,
        band=band,
        max_value=max_value,
        tile_col_cuts=tile_col_cuts,
        wm=wm,
        wl=wl,
        tile_row_byte_off=tile_row_byte_off,
        cell_nnz=cell_nnz,
        cell_total=cell_total,
        gene_nnz=gene_nnz,
        src_of_stored=src_of_stored,
        row_order=row_order,
        csr=csr,
    )
