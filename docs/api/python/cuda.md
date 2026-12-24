# GPU & CUDA Runtime (`sscm.cuda`)

Hardware CUDA / ROCm HIP execution backend ([`CupyBackend`](#sscm.cuda.CupyBackend) with persistent on-disk NVRTC `.cubin` caching), deterministic C++20 CPU warp emulator ([`EmuBackend`](#sscm.cuda.EmuBackend), `X.to("emu")`), VRAM-resident compressed stores ([`DeviceStore`](#sscm.cuda.DeviceStore) and [`DeviceSSCMMatrix`](#sscm.cuda.DeviceSSCMMatrix)), and packed mini-batch record streaming ([`build_stream_decode_meta`](#sscm.cuda.build_stream_decode_meta) + [`decode_packed_batch`](#sscm.cuda.decode_packed_batch)).

- `DeviceSSCMMatrix` decodes the exact same `SSCMDAT\x01` / `SSCMAUX\x01` bytes as CPU [`SSCMMatrix`](./matrix.md), preserving two-layer lazy pipelines, DLPack zero-copy tensor export, and exact `uint64` integer reduction fallback whenever raw count totals could exceed `float64`'s `2^53` exact integer range (see [**Dtypes & Numerical Semantics**](../../concepts/dtypes-and-numerics.md#exact-integer-totals-on-gpu-devicesscmmatrixsum)).

---

::: sscm.cuda
    options:
      members: false

---

::: sscm.cuda.is_available

---

::: sscm.cuda.get_backend

---

::: sscm.cuda.DeviceSSCMMatrix

---

::: sscm.cuda.DeviceStore

---

::: sscm.cuda.CupyBackend

---

::: sscm.cuda.EmuBackend

---

::: sscm.cuda.StreamDecodeMeta

---

::: sscm.cuda.build_stream_decode_meta

---

::: sscm.cuda.decode_packed_batch
