/* gpu_emu_vtbl.cpp: C++20 CPU Warp/Wavefront emulator wrapper for `src/sscm/cuda/kernels.cu`.
 *
 * Compiles `kernels.cu` + `tests/emu.h` under `-std=c++20 -ffp-contract=off`:
 *   - Default (`!defined(SSCM_EMU_WAVE64)`): 32-lane warps -> exports `sscm_gpu_warp32`
 *   - With `-DSSCM_EMU_WAVE64=1`           : 64-lane wavefronts -> exports `sscm_gpu_wave64`
 *
 * Both `emu.h` and `kernels.cu` are enclosed inside an anonymous namespace with
 * `#define SSCM_KERNEL static void` so `gpu_warp32.o` and `gpu_wave64.o` link cleanly into the
 * same binary with zero symbol collisions and zero C++ ODR violations on `sscm_emu::Warp`.
 */

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stddef.h>
#include <thread>
#include <utility>
#include <vector>

#include "isa_vtbl.h"

namespace {

#if defined(__has_include)
#if __has_include("emu.h")
#include "emu.h"
#else
#include "../../tests/emu.h"
#endif
#else
#include "../../tests/emu.h"
#endif

#undef SSCM_KERNEL
#define SSCM_KERNEL static void

using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

#if defined(__has_include)
#if __has_include("kernels.cu")
#include "kernels.cu"
#else
#include "../../src/sscm/cuda/kernels.cu"
#endif
#else
#include "../../src/sscm/cuda/kernels.cu"
#endif

static std::mutex g_emu_launch_mu;

static inline int host_bw_u64(uint64_t x) {
    if (x == 0ULL) return 0;
    return 64 - std::countl_zero(x);
}

/* Exact C++ mirror of `sscm._plan.compute_widths` (`src/sscm/_plan.py:108-181`) for `tile_height=1` transcode. */
static void compute_widths_th1(
    const int32_t *col_cuts, int32_t n_gc,
    uint32_t max_grid_row_nnz, uint32_t max_value, uint64_t max_grid_row_excess,
    uint8_t *wm_out, uint8_t *wl_out
) {
    memset(wm_out, 0, 64u);
    memset(wl_out, 0, 64u);
    if (n_gc <= 0) return;

    uint64_t m_row = (max_grid_row_nnz > 0u) ? max_grid_row_nnz : 1ULL;
    uint64_t vmax = (max_value > 0u) ? max_value : 1ULL;
    uint64_t emax = max_grid_row_excess;
    const uint64_t base_cap = 1ULL << SSCM_MAX_K;

    for (int32_t s = 0; s < n_gc; s++) {
        uint64_t U = (col_cuts[s + 1] > col_cuts[s]) ? (uint64_t)(col_cuts[s + 1] - col_cuts[s]) : 1ULL;
        uint64_t M = (U < m_row) ? U : m_row;
        wm_out[s] = (U <= 1ULL) ? 0u : (uint8_t)host_bw_u64(U - 1ULL);

        uint64_t ncp_m = (M - 1ULL) >> 6;
        uint64_t bm_cp = (M > 64ULL && U > 1024ULL) ? (ncp_m * (uint64_t)host_bw_u64(U - 1ULL)) : 0ULL;
        uint64_t bm_max = U + bm_cp;
        uint64_t bw_u1 = (uint64_t)host_bw_u64(U > 1ULL ? (U - 1ULL) : 1ULL);
        uint64_t sef_ub = M * bw_u1 + ncp_m * bw_u1;
        uint64_t pos_max = (bm_max < sef_ub) ? bm_max : sef_ub;

        uint64_t val_max = 1ULL;
        if (vmax > 1ULL) {
            uint64_t idx_w = (M > 1ULL) ? (uint64_t)host_bw_u64(M - 1ULL) : 0ULL;
            uint64_t n_ovf0 = (M < (emax > 1ULL ? emax : 1ULL)) ? M : (emax > 1ULL ? emax : 1ULL);
            int raw_vw0 = (vmax >= 2ULL) ? host_bw_u64(vmax - 2ULL) : 0;
            uint64_t val_w0 = (raw_vw0 >= 31) ? 32ULL : (uint64_t)raw_vw0;
            uint64_t ocw0 = (M > 64ULL) ? (uint64_t)host_bw_u64(n_ovf0) : 0ULL;
            uint64_t o0_a = n_ovf0 * (idx_w + val_w0);
            uint64_t o0_b = M + ncp_m * ocw0 + n_ovf0 * val_w0;
            uint64_t ovf0_cost = 6ULL + idx_w + (o0_a < o0_b ? o0_a : o0_b);
            uint64_t c_k0 = 7ULL + ovf0_cost;

            if (vmax <= base_cap) {
                uint64_t k0 = (uint64_t)host_bw_u64(vmax - 1ULL);
                uint64_t hdr_k0 = (k0 >= 7ULL) ? 11ULL : 7ULL;
                uint64_t ck_p = hdr_k0 + M * k0;
                val_max = (c_k0 < ck_p) ? c_k0 : ck_p;
            } else {
                uint64_t em_sh = emax >> SSCM_MAX_K;
                uint64_t n_ovf22 = (M < (em_sh > 1ULL ? em_sh : 1ULL)) ? M : (em_sh > 1ULL ? em_sh : 1ULL);
                int raw_vw22 = host_bw_u64(vmax - base_cap - 1ULL);
                uint64_t val_w22 = (raw_vw22 >= 31) ? 32ULL : (uint64_t)raw_vw22;
                uint64_t ocw22 = (M > 64ULL) ? (uint64_t)host_bw_u64(n_ovf22) : 0ULL;
                uint64_t o22_a = n_ovf22 * (idx_w + val_w22);
                uint64_t o22_b = M + ncp_m * ocw22 + n_ovf22 * val_w22;
                uint64_t ovf22_cost = 6ULL + idx_w + (o22_a < o22_b ? o22_a : o22_b);
                uint64_t c_k22 = 11ULL + (uint64_t)SSCM_MAX_K * M + ovf22_cost;
                val_max = (c_k0 < c_k22) ? c_k0 : c_k22;
            }
        }

        int bw_tot = host_bw_u64(pos_max + val_max);
        if (bw_tot < 1) bw_tot = 1;
        if (bw_tot > 32) bw_tot = 32;
        wl_out[s] = (uint8_t)bw_tot;
    }
}

/* Prepared `DeviceStore`-equivalent host buffers for `emu.h` kernel execution, including transparent
 * CPU `tile_height > 1 -> 1` transcode via `sscm_isa_scalar.transcode_rows` (`_device_matrix.py:904-905`). */
struct PreparedGpuCall {
    sscm_store St_owned{};
    sscm_store_owned ow_owned{};
    uint8_t *transcoded_data = nullptr;
    uint8_t *transcoded_aux = nullptr;
    bool has_transcoded = false;

    const sscm_store *St = nullptr;
    std::vector<u64> W;
    u64 nwords = 0;
    std::vector<u64> rg_base;
    std::vector<u32> rec_off_u32;
    std::vector<u64> rec_off_u64;
    bool use_rg_base = true;

    std::vector<i32> stored_of_row_buf;
    const i32 *stored_of_row_ptr = nullptr;

    std::vector<u8> wm_arr;
    std::vector<u8> wl_arr;
    std::vector<i32> col_cuts;
    std::vector<i32> src_of_stored;
    std::vector<u32> row_nnz;

    std::vector<i32> rows_buf;
    const i32 *rows_ptr = nullptr;
    i32 nslot = 0;
    int per_slot_row = 0;

    std::vector<i32> colmap;
    std::vector<i32> tile_keep;
    const i64 *dup_ptr = nullptr;
    const i32 *dup_cols = nullptr;
    i64 ncol = 0;

    SSCMGpuPipe pipe{};
    bool has_pipe = false;
    std::vector<double> c_post_mapped;

    ~PreparedGpuCall() {
        if (has_transcoded) {
            sscm_isa_scalar.store_free(&ow_owned);
            sscm_isa_scalar.buf_free(transcoded_data);
            sscm_isa_scalar.buf_free(transcoded_aux);
        }
    }
};

static int prepare_gpu_call(
    const sscm_store *St_in,
    const sscm_view *V,
    const int32_t *rows_sel,
    int32_t nslot_in,
    int force_u64_rbo,
    int force_f64_vt,
    PreparedGpuCall &P
) {
    if (!St_in || !V) return SSCM_EINVAL;
    P.St = St_in;

    /* 1. Match `DeviceStore.__init__` (`_device_matrix.py:904-905`): transcode `tile_height > 1 -> 1` on CPU!
     * Preserving stored column order `0..G-1` and physical stored row order `0..N-1` (+ `row_order`) ensures
     * every view pointer (`V->st_rows`, `V->col_of_stored`, `V->col_dup_*`, `V->op_vecs`, `V->c_post_st`)
     * remains directly valid on the transcoded `tile_height = 1` store. */
    if (St_in->L.tile_height_shift > 0u) {
        const int64_t N = St_in->n_rows;
        const int32_t G = St_in->L.n_cols;
        const int32_t S = St_in->L.grid_cols;

        std::vector<int32_t> sos(G > 0 ? (size_t)G : 1u, 0);
        std::vector<int32_t> inv_sos(G > 0 ? (size_t)G : 1u, 0);
        std::vector<uint64_t> cnnz_st(G > 0 ? (size_t)G : 1u, 0ULL);
        std::vector<uint32_t> old_gr_nnz(St_in->grid_rows > 0 ? (size_t)St_in->grid_rows : 1u, 0u);
        std::vector<uint64_t> old_gr_sum(St_in->grid_rows > 0 ? (size_t)St_in->grid_rows : 1u, 0ULL);
        std::vector<int64_t> rord(St_in->L.has_row_order && N > 0 ? (size_t)N : 1u, 0);

        int mrc = sscm_isa_scalar.extract_store_meta(
            St_in, nullptr, old_gr_nnz.data(), old_gr_sum.data(), cnnz_st.data(), sos.data(),
            St_in->L.has_row_order ? rord.data() : nullptr
        );
        if (mrc != SSCM_OK) return mrc;
        for (int32_t g = 0; g < G; g++) {
            if (sos[g] >= 0 && sos[g] < G) inv_sos[sos[g]] = g;
        }

        uint64_t max_exc = 0ULL;
        for (int64_t gr = 0; gr < St_in->grid_rows; gr++) {
            uint64_t exc = (old_gr_sum[gr] >= old_gr_nnz[gr]) ? (old_gr_sum[gr] - old_gr_nnz[gr]) : 0ULL;
            if (exc > max_exc) max_exc = exc;
        }
        uint32_t max_r_nnz = (St_in->max_grid_row_nnz < (uint32_t)G) ? St_in->max_grid_row_nnz : (uint32_t)G;

        sscm_layout DstL = St_in->L;
        DstL.tile_height_shift = 0u;
        DstL.src_of_stored = (G > 0) ? sos.data() : nullptr;
        DstL.stored_of_src = (G > 0) ? inv_sos.data() : nullptr;
        DstL.sef_guard_pct = 100u;
        DstL.absef_guard_pct = 80u;
        compute_widths_th1(DstL.col_cuts, S, max_r_nnz, DstL.max_value, max_exc, DstL.wm, DstL.wl);

        std::vector<int64_t> phys_rows(N > 0 ? (size_t)N : 1u, 0);
        for (int64_t r = 0; r < N; r++) phys_rows[r] = r;
        std::vector<int32_t> id_st(G > 0 ? (size_t)G : 1u, 0);
        for (int32_t g = 0; g < G; g++) id_st[g] = g;

        std::vector<uint32_t> rlen(N > 0 ? (size_t)N : 1u, 0u);
        std::vector<uint32_t> rnnz(N > 0 ? (size_t)N : 1u, 0u);
        std::vector<uint64_t> rsum(N > 0 ? (size_t)N : 1u, 0ULL);
        size_t fd_len = 0u, ax_len = 0u;
        uint64_t wmask = (S == 64) ? ~0ULL : ((S > 0) ? ((1ULL << S) - 1ULL) : 0ULL);

        int trc = sscm_isa_scalar.transcode_rows(
            St_in, &DstL, (N > 0) ? phys_rows.data() : nullptr, N,
            (G > 0) ? id_st.data() : nullptr, nullptr, nullptr, wmask, 1,
            &P.transcoded_data, &fd_len, rlen.data(), rnnz.data(), rsum.data()
        );
        if (trc != SSCM_OK) return trc;

        int brc = sscm_isa_scalar.build_aux(
            &DstL, N, St_in->total_nnz, rlen.data(), rnnz.data(), rsum.data(), cnnz_st.data(),
            (St_in->L.has_row_order && N > 0) ? rord.data() : nullptr,
            nullptr, 0u, &P.transcoded_aux, &ax_len
        );
        if (brc != SSCM_OK) {
            sscm_isa_scalar.buf_free(P.transcoded_data);
            P.transcoded_data = nullptr;
            return brc;
        }

        int orc = sscm_isa_scalar.open_and_validate_store(
            P.transcoded_data, fd_len + SSCM_PAD,
            P.transcoded_aux, ax_len + SSCM_PAD,
            1, &P.St_owned, &P.ow_owned
        );
        if (orc != SSCM_OK) {
            sscm_isa_scalar.buf_free(P.transcoded_data);
            sscm_isa_scalar.buf_free(P.transcoded_aux);
            P.transcoded_data = nullptr;
            P.transcoded_aux = nullptr;
            return orc;
        }
        P.has_transcoded = true;
        P.St = &P.St_owned;
    }

    const sscm_store *St = P.St;
    const int64_t N = St->n_rows;
    const int32_t G = St->L.n_cols;
    const int32_t S = St->L.grid_cols;

    /* 2. Upload 64-bit word payload `W` with +32 zero `uint64` tail words (+256 zero bytes). */
    size_t pay_len = (size_t)St->payload_bytes;
    size_t aligned_words = (pay_len + 7u) / 8u;
    size_t total_words = (aligned_words + 32u > 32u) ? (aligned_words + 32u) : 32u;
    P.nwords = (u64)total_words;
    P.W.assign(total_words, 0ULL);
    if (pay_len > 0u && St->data) {
        std::memcpy(P.W.data(), St->data, pay_len);
    }

    /* 3. Extract succinct store metadata (`rbo`, `row_nnz`, `src_of_stored`). */
    P.rec_off_u64.assign((size_t)N + 1u, 0ULL);
    P.row_nnz.assign(N > 0 ? (size_t)N : 1u, 0u);
    P.src_of_stored.assign(G > 0 ? (size_t)G : 1u, 0);
    {
        std::vector<uint64_t> rbo_tmp((size_t)N + 1u, 0ULL);
        int mrc = sscm_isa_scalar.extract_store_meta(
            St, rbo_tmp.data(), (N > 0) ? P.row_nnz.data() : nullptr, nullptr, nullptr,
            (G > 0) ? P.src_of_stored.data() : nullptr, nullptr
        );
        if (mrc != SSCM_OK) return mrc;
        for (size_t i = 0u; i <= (size_t)N; i++) P.rec_off_u64[i] = (u64)rbo_tmp[i];
    }

    if (!force_u64_rbo) {
        size_t n_base = ((size_t)N >> SSCM_GPU_RG_SHIFT) + 1u;
        P.rg_base.assign(n_base, 0ULL);
        for (size_t g = 0u; g < n_base; g++) {
            size_t idx = g << SSCM_GPU_RG_SHIFT;
            P.rg_base[g] = P.rec_off_u64[idx <= (size_t)N ? idx : (size_t)N];
        }
        P.rec_off_u32.assign((size_t)N + 1u, 0u);
        bool fits32 = true;
        for (size_t r = 0u; r <= (size_t)N; r++) {
            u64 rel = P.rec_off_u64[r] - P.rg_base[r >> SSCM_GPU_RG_SHIFT];
            if (rel > 0xFFFFFFFFULL) {
                fits32 = false;
                break;
            }
            P.rec_off_u32[r] = (u32)rel;
        }
        P.use_rg_base = fits32;
    } else {
        P.use_rg_base = false;
    }

    P.wm_arr.assign(St->L.wm, St->L.wm + 64);
    P.wl_arr.assign(St->L.wl, St->L.wl + 64);
    P.col_cuts.assign(St->L.col_cuts, St->L.col_cuts + 65);

    /* 4. Resolve `rows` and `stored_of_row` carefully avoiding double-indirection when `V->st_rows != NULL`. */
    if (V->st_rows != nullptr) {
        /* `V->st_rows` already stores physical stored row IDs (`0..N-1`), and `V`'s row vectors are indexed by view row. */
        P.stored_of_row_ptr = nullptr;
        if (rows_sel == nullptr) {
            P.nslot = (i32)V->n_out_rows;
            P.rows_buf.resize(P.nslot > 0 ? (size_t)P.nslot : 1u);
            for (i32 i = 0; i < P.nslot; i++) P.rows_buf[i] = (i32)V->st_rows[i];
            P.rows_ptr = (P.nslot > 0) ? P.rows_buf.data() : nullptr;
            P.per_slot_row = 1;
        } else {
            P.nslot = nslot_in;
            P.rows_buf.resize(P.nslot > 0 ? (size_t)P.nslot : 1u);
            for (i32 i = 0; i < P.nslot; i++) {
                i32 vr = rows_sel[i];
                P.rows_buf[i] = (vr >= 0 && vr < V->n_out_rows) ? (i32)V->st_rows[vr] : vr;
            }
            P.rows_ptr = (P.nslot > 0) ? P.rows_buf.data() : nullptr;
            /* Note: if subsetting a `V->st_rows` view via `rows_sel`, remap row vectors via `per_slot_row` only when `rows_sel == 0..nslot-1` */
            P.per_slot_row = 1;
        }
    } else {
        if (St->L.has_row_order && N > 0) {
            P.stored_of_row_buf.resize((size_t)N);
            for (int64_t r = 0; r < N; r++) {
                P.stored_of_row_buf[r] = (i32)sscm_stored_of_row_at(St, r);
            }
            P.stored_of_row_ptr = P.stored_of_row_buf.data();
        } else {
            P.stored_of_row_ptr = nullptr;
        }
        if (rows_sel == nullptr) {
            P.nslot = (i32)V->n_out_rows;
            P.rows_ptr = nullptr;
            P.per_slot_row = 0;
        } else {
            P.nslot = nslot_in;
            P.rows_ptr = rows_sel;
            P.per_slot_row = 0;
        }
    }

    /* 5. Build `colmap`, `tile_keep`, `dup_ptr`, `dup_cols`. */
    P.ncol = (i64)V->n_out_cols;
    P.colmap.assign(G > 0 ? (size_t)G : 1u, -1);
    P.tile_keep.assign(S > 0 ? (size_t)S : 1u, 0);
    if (V->has_dup_cols) {
        P.dup_ptr = reinterpret_cast<const i64 *>(V->col_dup_ptr);
        P.dup_cols = reinterpret_cast<const i32 *>(V->col_dup_out);
        for (int32_t sid = 0; sid < G; sid++) {
            P.colmap[sid] = (V->col_dup_ptr[sid + 1] > V->col_dup_ptr[sid]) ? 0 : -1;
        }
        for (int32_t s = 0; s < S; s++) {
            int32_t c0 = St->L.col_cuts[s], c1 = St->L.col_cuts[s + 1];
            P.tile_keep[s] = (V->col_dup_ptr[c1] > V->col_dup_ptr[c0]) ? 1 : 0;
        }
    } else {
        P.dup_ptr = nullptr;
        P.dup_cols = nullptr;
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) P.colmap[sid] = V->col_of_stored[sid];
        } else {
            for (int32_t sid = 0; sid < G; sid++) P.colmap[sid] = P.src_of_stored[sid];
        }
        for (int32_t s = 0; s < S; s++) {
            int32_t c0 = St->L.col_cuts[s], c1 = St->L.col_cuts[s + 1];
            int keep = 0;
            for (int32_t sid = c0; sid < c1; sid++) {
                if (P.colmap[sid] >= 0) { keep = 1; break; }
            }
            P.tile_keep[s] = keep;
        }
    }

    /* 6. Pack 1760-byte `SSCMGpuPipe` struct from `sscm_view`. */
    std::memset(&P.pipe, 0, sizeof(P.pipe));
    int32_t vt = (int32_t)V->vt;
    if (force_f64_vt && vt == SSCM_VT_F32) vt = SSCM_VT_F64;
    bool is_no_ops = (V->nops == 0 && V->r_post == nullptr && V->c_post == nullptr && V->c_post_st == nullptr);
    if (is_no_ops && V->eval_mode == SSCM_EVAL_RAW && vt != SSCM_VT_BOOL && vt != SSCM_VT_F32) {
        P.has_pipe = false;
    } else {
        P.has_pipe = true;
        P.pipe.nops = V->nops;
        P.pipe.eval_mode = (V->eval_mode == SSCM_EVAL_RAW) ? SSCM_EVAL_LUT : (i32)V->eval_mode;
        P.pipe.vt = vt;
        P.pipe.per_slot_row = P.per_slot_row;

        for (int32_t i = 0; i < V->nops && i < SSCM_GPU_MAX_OPS; i++) {
            P.pipe.op_codes[i] = V->op_codes[i];
            P.pipe.op_args[i] = V->op_args ? V->op_args[i] : 0.0;
            P.pipe.op_args2[i] = V->op_args2 ? V->op_args2[i] : 0.0;
            const double *vp = (V->op_vecs != nullptr) ? V->op_vecs[i] : nullptr;
            P.pipe.op_vecs[i] = reinterpret_cast<u64>(vp);
            uint8_t kind = (V->op_vec_kinds != nullptr) ? V->op_vec_kinds[i] : 0u;
            P.pipe.op_vec_kinds[i] = kind;
            if (kind == SSCM_VEC_SVEC && V->op_vec_codes != nullptr && V->op_vec_codes[i] != nullptr) {
                const sscm_svec *sv = static_cast<const sscm_svec *>(V->op_vec_codes[i]);
                /* `sv->dict_bytes` is always `blob + 64u` (`svec.h:425`). */
                P.pipe.op_vec_codes[i] = reinterpret_cast<u64>(sv->dict_bytes - 64u);
                P.pipe.op_vec_row_offs[i] = (i64)sv->row_off;
                P.pipe.op_vec_row_idxs[i] = reinterpret_cast<u64>(sv->row_idx);
            }
        }

        if (V->r_post != nullptr) {
            P.pipe.r_post = reinterpret_cast<u64>(V->r_post);
            P.pipe.r_post_kind = V->r_post_kind;
            if (V->r_post_kind == SSCM_VEC_SVEC && V->r_post_codes != nullptr) {
                const sscm_svec *sv = static_cast<const sscm_svec *>(V->r_post_codes);
                P.pipe.r_post_codes = reinterpret_cast<u64>(sv->dict_bytes - 64u);
                P.pipe.r_post_row_off = (i64)sv->row_off;
                P.pipe.r_post_row_idx = reinterpret_cast<u64>(sv->row_idx);
            }
        }

        if (V->has_dup_cols) {
            if (V->c_post != nullptr) {
                P.pipe.c_post_st = reinterpret_cast<u64>(V->c_post);
            }
        } else if (V->c_post_st != nullptr) {
            P.pipe.c_post_st = reinterpret_cast<u64>(V->c_post_st);
        } else if (V->c_post != nullptr && G > 0) {
            P.c_post_mapped.assign((size_t)G, 0.0);
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = P.colmap[sid];
                if (co >= 0 && co < V->n_out_cols) P.c_post_mapped[sid] = V->c_post[co];
            }
            P.pipe.c_post_st = reinterpret_cast<u64>(P.c_post_mapped.data());
        }
    }

    return SSCM_OK;
}

template <typename ValT>
static void sort_csr_rows_inplace(const i64 *indptr, i32 *indices, ValT *data, i32 nrows) {
    std::vector<std::pair<i32, ValT>> row_buf;
    for (i32 r = 0; r < nrows; r++) {
        i64 p0 = indptr[r], p1 = indptr[r + 1];
        if (p1 - p0 <= 1) continue;
        bool sorted = true;
        for (i64 p = p0 + 1; p < p1; p++) {
            if (indices[p] < indices[p - 1]) { sorted = false; break; }
        }
        if (sorted) continue;
        size_t len = (size_t)(p1 - p0);
        row_buf.resize(len);
        for (size_t j = 0u; j < len; j++) {
            row_buf[j] = {indices[p0 + (i64)j], data[p0 + (i64)j]};
        }
        std::stable_sort(row_buf.begin(), row_buf.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        for (size_t j = 0u; j < len; j++) {
            indices[p0 + (i64)j] = row_buf[j].first;
            data[p0 + (i64)j] = row_buf[j].second;
        }
    }
}

static void gpu_buf_free(void *ptr) {
    std::free(ptr);
}

static int gpu_to_dense(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    int is_f32, int nwarps, int split_y, int force_u64_rbo,
    void *out_dense, int32_t *out_gpu_err
) {
    if (out_gpu_err) *out_gpu_err = 0;
    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, force_u64_rbo, !is_f32, P);
    if (rc != SSCM_OK) return rc;

    size_t esz = is_f32 ? sizeof(float) : sizeof(double);
    if (P.nslot <= 0 || P.ncol <= 0) return SSCM_OK;
    std::memset(out_dense, 0, (size_t)P.nslot * (size_t)P.ncol * esz);
    if (P.St->n_rows == 0 || (P.St->total_nnz == 0ULL && rows_sel == nullptr)) return SSCM_OK;

    int nw = (nwarps == 8) ? 8 : 4;
    unsigned gy = (split_y > 1) ? (unsigned)split_y : 1u;
    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(nw * SSCM_EMU_WARP_SIZE);

    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
    i32 err = 0;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (is_f32) {
            float *out_f = static_cast<float *>(out_dense);
            if (nw == 8) {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_dense_8w_f32(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                        P.dup_ptr, P.dup_cols, pipe_p, out_f, P.ncol, &err
                    );
                });
            } else {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_dense_4w_f32(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                        P.dup_ptr, P.dup_cols, pipe_p, out_f, P.ncol, &err
                    );
                });
            }
        } else {
            double *out_d = static_cast<double *>(out_dense);
            if (nw == 8) {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_dense_8w_f64(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                        P.dup_ptr, P.dup_cols, pipe_p, out_d, P.ncol, &err
                    );
                });
            } else {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_dense_4w_f64(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                        P.dup_ptr, P.dup_cols, pipe_p, out_d, P.ncol, &err
                    );
                });
            }
        }
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err == SSCM_GPU_ERR_ROW_OOB) return SSCM_EINVAL;
    if (err != 0) return SSCM_ECORRUPT;
    return SSCM_OK;
}

static int gpu_to_csr_full(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    int is_f32, int nwarps, int split_y, int sort_cols,
    int64_t **out_indptr, int32_t **out_indices, void **out_data, int64_t *out_nnz,
    int32_t *out_gpu_err
) {
    if (!out_indptr || !out_indices || !out_data || !out_nnz) return SSCM_EINVAL;
    *out_indptr = nullptr;
    *out_indices = nullptr;
    *out_data = nullptr;
    *out_nnz = 0;
    if (out_gpu_err) *out_gpu_err = 0;

    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, !is_f32, P);
    if (rc != SSCM_OK) return rc;

    size_t esz = is_f32 ? sizeof(float) : sizeof(double);
    int64_t *ip = static_cast<int64_t *>(std::calloc((size_t)(P.nslot >= 0 ? P.nslot : 0) + 1u, sizeof(int64_t)));
    if (!ip) return SSCM_ENOMEM;
    if (P.nslot <= 0 || P.ncol <= 0 || P.St->n_rows == 0) {
        *out_indptr = ip;
        *out_indices = static_cast<int32_t *>(std::malloc(sizeof(int32_t)));
        *out_data = std::malloc(esz);
        return SSCM_OK;
    }

    int64_t acc = 0;
    for (i32 i = 0; i < P.nslot; i++) {
        i32 r = P.rows_ptr ? P.rows_ptr[i] : i;
        if (r < 0 || r >= (i32)P.St->n_rows) {
            if (out_gpu_err) *out_gpu_err = SSCM_GPU_ERR_ROW_OOB;
            std::free(ip);
            return SSCM_EINVAL;
        }
        i32 sr = P.stored_of_row_ptr ? P.stored_of_row_ptr[r] : r;
        uint32_t rn = (sr >= 0 && sr < (i32)P.St->n_rows) ? P.row_nnz[sr] : 0u;
        acc += (int64_t)rn;
        ip[i + 1] = acc;
    }

    int32_t *idx = static_cast<int32_t *>(std::malloc((acc > 0 ? (size_t)acc : 1u) * sizeof(int32_t)));
    void *dat = std::malloc((acc > 0 ? (size_t)acc : 1u) * esz);
    if (!idx || !dat) {
        std::free(idx);
        std::free(dat);
        std::free(ip);
        return SSCM_ENOMEM;
    }

    i32 err = 0;
    if (acc > 0) {
        int nw = (nwarps == 8) ? 8 : 4;
        unsigned gy = (split_y > 1) ? (unsigned)split_y : 1u;
        unsigned gx = (unsigned)P.nslot;
        unsigned bx = (unsigned)(nw * SSCM_EMU_WARP_SIZE);
        const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
        const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                         : static_cast<const void *>(P.rec_off_u64.data());
        const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
        const i64 *ip_k = reinterpret_cast<const i64 *>(ip);

        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (is_f32) {
            float *dat_f = static_cast<float *>(dat);
            if (nw == 8) {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_csr_8w_f32(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.src_of_stored.data(),
                        pipe_p, ip_k, idx, dat_f, &err
                    );
                });
            } else {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_csr_4w_f32(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.src_of_stored.data(),
                        pipe_p, ip_k, idx, dat_f, &err
                    );
                });
            }
            if (err == 0 && sort_cols) sort_csr_rows_inplace(ip_k, idx, dat_f, P.nslot);
        } else {
            double *dat_d = static_cast<double *>(dat);
            if (nw == 8) {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_csr_8w_f64(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.src_of_stored.data(),
                        pipe_p, ip_k, idx, dat_d, &err
                    );
                });
            } else {
                sscm_emu::launch(gx, gy, bx, [&] {
                    sscm_csr_4w_f64(
                        P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                        P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                        (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                        P.rows_ptr, P.nslot, P.src_of_stored.data(),
                        pipe_p, ip_k, idx, dat_d, &err
                    );
                });
            }
            if (err == 0 && sort_cols) sort_csr_rows_inplace(ip_k, idx, dat_d, P.nslot);
        }
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err != 0) {
        std::free(idx);
        std::free(dat);
        std::free(ip);
        return (err == SSCM_GPU_ERR_ROW_OOB) ? SSCM_EINVAL : SSCM_ECORRUPT;
    }

    *out_indptr = ip;
    *out_indices = idx;
    *out_data = dat;
    *out_nnz = acc;
    return SSCM_OK;
}

static int gpu_to_csr_sub(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    int nz_only, int is_f32, int sort_cols,
    int64_t **out_indptr, int32_t **out_indices, void **out_data, int64_t *out_nnz,
    int32_t *out_gpu_err
) {
    if (!out_indptr || !out_indices || !out_data || !out_nnz) return SSCM_EINVAL;
    *out_indptr = nullptr;
    *out_indices = nullptr;
    *out_data = nullptr;
    *out_nnz = 0;
    if (out_gpu_err) *out_gpu_err = 0;

    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, !is_f32, P);
    if (rc != SSCM_OK) return rc;

    size_t esz = is_f32 ? sizeof(float) : sizeof(double);
    int64_t *ip = static_cast<int64_t *>(std::calloc((size_t)(P.nslot >= 0 ? P.nslot : 0) + 1u, sizeof(int64_t)));
    if (!ip) return SSCM_ENOMEM;
    if (P.nslot <= 0 || P.ncol <= 0 || P.St->n_rows == 0) {
        *out_indptr = ip;
        *out_indices = static_cast<int32_t *>(std::malloc(sizeof(int32_t)));
        *out_data = std::malloc(esz);
        return SSCM_OK;
    }

    std::vector<i64> row_counts((size_t)P.nslot, 0LL);
    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
    i32 err = 0;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        sscm_emu::launch(gx, 1u, bx, [&] {
            sscm_csr_sub_count_4w(
                P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                P.dup_ptr, P.dup_cols, pipe_p, (i32)nz_only,
                row_counts.data(), &err
            );
        });
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err != 0) {
        std::free(ip);
        return (err == SSCM_GPU_ERR_ROW_OOB) ? SSCM_EINVAL : SSCM_ECORRUPT;
    }

    int64_t acc = 0;
    for (i32 i = 0; i < P.nslot; i++) {
        acc += (int64_t)row_counts[i];
        ip[i + 1] = acc;
    }

    int32_t *idx = static_cast<int32_t *>(std::malloc((acc > 0 ? (size_t)acc : 1u) * sizeof(int32_t)));
    void *dat = std::malloc((acc > 0 ? (size_t)acc : 1u) * esz);
    if (!idx || !dat) {
        std::free(idx);
        std::free(dat);
        std::free(ip);
        return SSCM_ENOMEM;
    }

    if (acc > 0) {
        const i64 *ip_k = reinterpret_cast<const i64 *>(ip);
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (is_f32) {
            float *dat_f = static_cast<float *>(dat);
            sscm_emu::launch(gx, 1u, bx, [&] {
                sscm_csr_sub_fill_4w_f32(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                    P.dup_ptr, P.dup_cols, pipe_p, (i32)nz_only,
                    ip_k, idx, dat_f, &err
                );
            });
            if (err == 0 && sort_cols) sort_csr_rows_inplace(ip_k, idx, dat_f, P.nslot);
        } else {
            double *dat_d = static_cast<double *>(dat);
            sscm_emu::launch(gx, 1u, bx, [&] {
                sscm_csr_sub_fill_4w_f64(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                    P.dup_ptr, P.dup_cols, pipe_p, (i32)nz_only,
                    ip_k, idx, dat_d, &err
                );
            });
            if (err == 0 && sort_cols) sort_csr_rows_inplace(ip_k, idx, dat_d, P.nslot);
        }
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err != 0) {
        std::free(idx);
        std::free(dat);
        std::free(ip);
        return (err == SSCM_GPU_ERR_ROW_OOB) ? SSCM_EINVAL : SSCM_ECORRUPT;
    }

    *out_indptr = ip;
    *out_indices = idx;
    *out_data = dat;
    *out_nnz = acc;
    return SSCM_OK;
}

static int gpu_max_tok(
    const uint32_t *row_nnz, int32_t n_store_rows,
    const int32_t *rows_sel, int32_t nslot, int32_t cap_tok,
    int32_t *out_max_tok, int32_t *out_gpu_err
) {
    if (!out_max_tok) return SSCM_EINVAL;
    *out_max_tok = 0;
    if (out_gpu_err) *out_gpu_err = 0;
    if (nslot <= 0) return SSCM_OK;

    i32 d_max = 0;
    i32 err = 0;
    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    unsigned gx = (unsigned)((nslot + (int32_t)bx - 1) / (int32_t)bx);
    if (gx < 1u) gx = 1u;
    if (gx > 1024u) gx = 1024u;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        sscm_emu::launch(gx, 1u, bx, [&] {
            sscm_max_tok(row_nnz, n_store_rows, rows_sel, nslot, cap_tok, &d_max, &err);
        });
    }

    *out_max_tok = d_max;
    if (out_gpu_err) *out_gpu_err = err;
    if (err == SSCM_GPU_ERR_ROW_OOB) return SSCM_EINVAL;
    if (err != 0) return SSCM_ECORRUPT;
    return SSCM_OK;
}

static int gpu_read_tokens(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    int32_t max_tokens, int32_t cap_tok, int nwarps, int split_y, int rank_top,
    int32_t *out_width, int32_t **out_ids, float **out_vals, int32_t **out_lengths,
    int32_t *out_gpu_err
) {
    if (!out_width || !out_ids || !out_vals || !out_lengths) return SSCM_EINVAL;
    *out_width = 0;
    *out_ids = nullptr;
    *out_vals = nullptr;
    *out_lengths = nullptr;
    if (out_gpu_err) *out_gpu_err = 0;

    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, 0, P);
    if (rc != SSCM_OK) return rc;

    if (P.nslot <= 0) {
        *out_width = (max_tokens > 0) ? max_tokens : 0;
        *out_ids = static_cast<int32_t *>(std::malloc(sizeof(int32_t)));
        *out_vals = static_cast<float *>(std::malloc(sizeof(float)));
        *out_lengths = static_cast<int32_t *>(std::malloc(sizeof(int32_t)));
        return SSCM_OK;
    }

    const bool has_col_view = (V->col_of_stored != nullptr || V->has_dup_cols != 0);
    const bool has_zero_filter = (V->nops > 0 || V->r_post != nullptr || V->c_post != nullptr || V->c_post_st != nullptr);
    bool is_monotone_cols = !has_col_view;
    if (is_monotone_cols) {
        const int32_t G_st = P.St->L.n_cols;
        for (int32_t g = 1; g < G_st; g++) {
            if (P.src_of_stored[(size_t)g] <= P.src_of_stored[(size_t)g - 1u]) {
                is_monotone_cols = false;
                break;
            }
        }
    }

    const bool can_fast_tok = (is_monotone_cols && !has_zero_filter && (rank_top == 0 || max_tokens <= 0));
    if (!can_fast_tok) {
        int64_t *ip = nullptr;
        int32_t *idx = nullptr;
        void *dat_v = nullptr;
        int64_t nnz = 0;
        int32_t csr_err = 0;
        int crc = (!has_col_view && !has_zero_filter)
                      ? gpu_to_csr_full(St, V, rows_sel, nslot_in, /*is_f32=*/1, nwarps, split_y, /*sort_cols=*/0,
                                        &ip, &idx, &dat_v, &nnz, &csr_err)
                      : gpu_to_csr_sub(St, V, rows_sel, nslot_in, /*nz_only=*/1, /*is_f32=*/1, /*sort_cols=*/0,
                                       &ip, &idx, &dat_v, &nnz, &csr_err);
        if (out_gpu_err) *out_gpu_err = csr_err;
        if (crc != SSCM_OK) return crc;

        i32 width = max_tokens;
        if (width <= 0) {
            i32 max_raw = 0;
            for (i32 b = 0; b < P.nslot; b++) {
                i64 rl = ip[b + 1] - ip[b];
                if ((i32)rl > max_raw) max_raw = (i32)rl;
            }
            if (!has_col_view && !has_zero_filter && P.St->n_rows > 0) {
                std::vector<i32> st_rows_for_max((size_t)P.nslot, 0);
                for (i32 i = 0; i < P.nslot; i++) {
                    i32 r = P.rows_ptr ? P.rows_ptr[i] : i;
                    st_rows_for_max[(size_t)i] = (P.stored_of_row_ptr && r >= 0 && r < (i32)P.St->n_rows)
                                                     ? P.stored_of_row_ptr[r]
                                                     : r;
                }
                i32 k_width = 0, k_err = 0;
                int mrc = gpu_max_tok(
                    P.row_nnz.data(), (i32)P.St->n_rows, st_rows_for_max.data(), P.nslot,
                    cap_tok > 0 ? cap_tok : 1, &k_width, &k_err
                );
                if (out_gpu_err) *out_gpu_err = k_err;
                if (mrc != SSCM_OK) {
                    std::free(ip); std::free(idx); std::free(dat_v);
                    return mrc;
                }
                max_raw = k_width;
            }
            width = (max_raw > 1) ? max_raw : 1;
        }

        size_t tot = (size_t)P.nslot * (size_t)width;
        int32_t *t_ids = static_cast<int32_t *>(std::malloc((tot > 0u ? tot : 1u) * sizeof(int32_t)));
        float *t_vals = static_cast<float *>(std::malloc((tot > 0u ? tot : 1u) * sizeof(float)));
        int32_t *t_lens = static_cast<int32_t *>(std::calloc((size_t)P.nslot, sizeof(int32_t)));
        if (!t_ids || !t_vals || !t_lens) {
            std::free(t_ids); std::free(t_vals); std::free(t_lens);
            std::free(ip); std::free(idx); std::free(dat_v);
            return SSCM_ENOMEM;
        }

        {
            std::lock_guard<std::mutex> lk(g_emu_launch_mu);
            const i64 *ip_k = reinterpret_cast<const i64 *>(ip);
            float *dat_f = static_cast<float *>(dat_v);
            unsigned gx = (unsigned)P.nslot;
            unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
            sscm_emu::launch(gx, 1u, bx, [&] {
                sscm_pack_csr_tokens_4w(ip_k, idx, dat_f, P.nslot, width, rank_top, t_ids, t_vals, t_lens);
            });
        }

        std::free(ip);
        std::free(idx);
        std::free(dat_v);
        *out_width = width;
        *out_ids = t_ids;
        *out_vals = t_vals;
        *out_lengths = t_lens;
        return SSCM_OK;
    }

    i32 width = max_tokens;
    i32 err = 0;
    if (width <= 0) {
        /* Map logical row selection to physical store rows for `sscm_max_tok` on `row_nnz[st_row]`. */
        std::vector<i32> st_rows_for_max((size_t)P.nslot, 0);
        for (i32 i = 0; i < P.nslot; i++) {
            i32 r = P.rows_ptr ? P.rows_ptr[i] : i;
            st_rows_for_max[i] = (P.stored_of_row_ptr && r >= 0 && r < (i32)P.St->n_rows)
                                     ? P.stored_of_row_ptr[r]
                                     : r;
        }
        int mrc = gpu_max_tok(
            P.row_nnz.data(), (i32)P.St->n_rows, st_rows_for_max.data(), P.nslot,
            cap_tok > 0 ? cap_tok : 1, &width, &err
        );
        if (out_gpu_err) *out_gpu_err = err;
        if (mrc != SSCM_OK) return mrc;
        if (width < 1) width = 1;
    }

    size_t tot = (size_t)P.nslot * (size_t)width;
    int32_t *t_ids = static_cast<int32_t *>(std::malloc((tot > 0u ? tot : 1u) * sizeof(int32_t)));
    float *t_vals = static_cast<float *>(std::malloc((tot > 0u ? tot : 1u) * sizeof(float)));
    int32_t *t_lens = static_cast<int32_t *>(std::calloc((size_t)P.nslot, sizeof(int32_t)));
    if (!t_ids || !t_vals || !t_lens) {
        std::free(t_ids);
        std::free(t_vals);
        std::free(t_lens);
        return SSCM_ENOMEM;
    }

    if (P.St->n_rows == 0) {
        for (size_t k = 0u; k < tot; k++) { t_ids[k] = -1; t_vals[k] = 0.0f; }
        *out_width = width;
        *out_ids = t_ids;
        *out_vals = t_vals;
        *out_lengths = t_lens;
        return SSCM_OK;
    }

    int nw = (nwarps == 8) ? 8 : 4;
    unsigned gy = (split_y > 1) ? (unsigned)split_y : 1u;
    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(nw * SSCM_EMU_WARP_SIZE);
    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (nw == 8) {
            sscm_emu::launch(gx, gy, bx, [&] {
                sscm_tok_8w_f32(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.src_of_stored.data(),
                    pipe_p, &width, t_ids, t_vals, t_lens, &err
                );
            });
        } else {
            sscm_emu::launch(gx, gy, bx, [&] {
                sscm_tok_4w_f32(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.src_of_stored.data(),
                    pipe_p, &width, t_ids, t_vals, t_lens, &err
                );
            });
        }
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err != 0) {
        std::free(t_ids);
        std::free(t_vals);
        std::free(t_lens);
        return (err == SSCM_GPU_ERR_ROW_OOB) ? SSCM_EINVAL : SSCM_ECORRUPT;
    }

    *out_width = width;
    *out_ids = t_ids;
    *out_vals = t_vals;
    *out_lengths = t_lens;
    return SSCM_OK;
}

static int gpu_spmm(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    const void *rhs, int32_t K, int is_f32,
    void *out_y, int32_t *out_gpu_err
) {
    if (out_gpu_err) *out_gpu_err = 0;
    if (K < 0) return SSCM_EINVAL;
    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, !is_f32, P);
    if (rc != SSCM_OK) return rc;

    size_t esz = is_f32 ? sizeof(float) : sizeof(double);
    if (P.nslot <= 0 || K == 0) return SSCM_OK;
    std::memset(out_y, 0, (size_t)P.nslot * (size_t)K * esz);
    if (P.ncol <= 0 || P.St->n_rows == 0) return SSCM_OK;

    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
    i32 err = 0;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (is_f32) {
            sscm_emu::launch(gx, 1u, bx, [&] {
                sscm_spmm_4w_f32(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                    P.dup_ptr, P.dup_cols, pipe_p,
                    static_cast<const float *>(rhs), K,
                    static_cast<float *>(out_y), &err
                );
            });
        } else {
            sscm_emu::launch(gx, 1u, bx, [&] {
                sscm_spmm_4w_f64(
                    P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                    P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                    (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                    P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                    P.dup_ptr, P.dup_cols, pipe_p,
                    static_cast<const double *>(rhs), K,
                    static_cast<double *>(out_y), &err
                );
            });
        }
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err == SSCM_GPU_ERR_ROW_OOB) return SSCM_EINVAL;
    if (err != 0) return SSCM_ECORRUPT;
    return SSCM_OK;
}

static int gpu_rspmm_f64(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in,
    const double *lhs_u, int32_t K,
    double *out_z, int32_t *out_gpu_err
) {
    if (out_gpu_err) *out_gpu_err = 0;
    if (K < 0) return SSCM_EINVAL;
    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, 1, P);
    if (rc != SSCM_OK) return rc;

    if (P.ncol <= 0 || K == 0) return SSCM_OK;
    std::memset(out_z, 0, (size_t)P.ncol * (size_t)K * sizeof(double));
    if (P.nslot <= 0 || P.St->n_rows == 0) return SSCM_OK;

    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
    i32 err = 0;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        sscm_emu::launch(gx, 1u, bx, [&] {
            sscm_rspmm_4w_f64(
                P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                P.dup_ptr, P.dup_cols, pipe_p,
                lhs_u, K, out_z, &err
            );
        });
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err == SSCM_GPU_ERR_ROW_OOB) return SSCM_EINVAL;
    if (err != 0) return SSCM_ECORRUPT;
    return SSCM_OK;
}

static int gpu_reduce(
    const sscm_store *St, const sscm_view *V,
    const int32_t *rows_sel, int32_t nslot_in, int nz_only,
    double *row_sum, double *row_sumsq, int64_t *row_nnz,
    double *col_sum, double *col_sumsq, int64_t *col_nnz,
    int32_t *out_gpu_err
) {
    if (out_gpu_err) *out_gpu_err = 0;
    PreparedGpuCall P;
    int rc = prepare_gpu_call(St, V, rows_sel, nslot_in, 0, 1, P);
    if (rc != SSCM_OK) return rc;

    if (P.ncol > 0) {
        if (col_sum) std::memset(col_sum, 0, (size_t)P.ncol * sizeof(double));
        if (col_sumsq) std::memset(col_sumsq, 0, (size_t)P.ncol * sizeof(double));
        if (col_nnz) std::memset(col_nnz, 0, (size_t)P.ncol * sizeof(int64_t));
    }
    if (P.nslot > 0) {
        if (row_sum) std::memset(row_sum, 0, (size_t)P.nslot * sizeof(double));
        if (row_sumsq) std::memset(row_sumsq, 0, (size_t)P.nslot * sizeof(double));
        if (row_nnz) std::memset(row_nnz, 0, (size_t)P.nslot * sizeof(int64_t));
    }
    if (P.nslot <= 0 || P.ncol <= 0 || P.St->n_rows == 0) return SSCM_OK;

    unsigned gx = (unsigned)P.nslot;
    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    const u64 *rg_p = P.use_rg_base ? P.rg_base.data() : nullptr;
    const void *ro_p = P.use_rg_base ? static_cast<const void *>(P.rec_off_u32.data())
                                     : static_cast<const void *>(P.rec_off_u64.data());
    const SSCMGpuPipe *pipe_p = P.has_pipe ? &P.pipe : nullptr;
    i32 err = 0;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        sscm_emu::launch(gx, 1u, bx, [&] {
            sscm_reduce_4w(
                P.W.data(), P.nwords, rg_p, ro_p, P.stored_of_row_ptr,
                P.wm_arr.data(), P.wl_arr.data(), P.col_cuts.data(),
                (i32)P.St->n_rows, (i32)P.St->L.grid_cols,
                P.rows_ptr, P.nslot, P.colmap.data(), P.tile_keep.data(),
                P.dup_ptr, P.dup_cols, pipe_p, (i32)nz_only,
                row_sum, row_sumsq, reinterpret_cast<i64 *>(row_nnz),
                col_sum, col_sumsq, reinterpret_cast<i64 *>(col_nnz),
                &err
            );
        });
    }

    if (out_gpu_err) *out_gpu_err = err;
    if (err == SSCM_GPU_ERR_ROW_OOB) return SSCM_EINVAL;
    if (err != 0) return SSCM_ECORRUPT;
    return SSCM_OK;
}

static int gpu_add_group_offset(
    void *io_dense, int32_t nslot, int64_t ncol,
    const int32_t *group_id, int32_t n_groups,
    const double *row_scale, const double *table,
    int is_f32
) {
    if (!io_dense || !group_id || !table) return SSCM_EINVAL;
    if (nslot <= 0 || ncol <= 0 || n_groups <= 0) return SSCM_OK;

    unsigned bx = (unsigned)(4 * SSCM_EMU_WARP_SIZE);
    int64_t total = (int64_t)nslot * ncol;
    int64_t gx64 = (total + (int64_t)bx - 1) / (int64_t)bx;
    if (gx64 < 1) gx64 = 1;
    if (gx64 > 64) gx64 = 64;

    {
        std::lock_guard<std::mutex> lk(g_emu_launch_mu);
        if (is_f32) {
            sscm_emu::launch((unsigned)gx64, 1u, bx, [&] {
                sscm_add_group_offset_f32(
                    static_cast<float *>(io_dense), nslot, (i64)ncol,
                    group_id, n_groups, row_scale, table
                );
            });
        } else {
            sscm_emu::launch((unsigned)gx64, 1u, bx, [&] {
                sscm_add_group_offset_f64(
                    static_cast<double *>(io_dense), nslot, (i64)ncol,
                    group_id, n_groups, row_scale, table
                );
            });
        }
    }
    return SSCM_OK;
}

}  // namespace

#ifndef SSCM_GPU_VTBL_SYM
#ifdef SSCM_EMU_WAVE64
#define SSCM_GPU_VTBL_SYM  sscm_gpu_wave64
#define SSCM_GPU_VTBL_NAME "gpu_wave64"
#else
#define SSCM_GPU_VTBL_SYM  sscm_gpu_warp32
#define SSCM_GPU_VTBL_NAME "gpu_warp32"
#endif
#endif

#ifndef SSCM_GPU_VTBL_NAME
#ifdef SSCM_EMU_WAVE64
#define SSCM_GPU_VTBL_NAME "gpu_wave64"
#else
#define SSCM_GPU_VTBL_NAME "gpu_warp32"
#endif
#endif

extern "C" EXPORT const sscm_gpu_vtbl SSCM_GPU_VTBL_SYM = {
    SSCM_GPU_VTBL_NAME,
    SSCM_EMU_WARP_SIZE,
    gpu_buf_free,
    gpu_to_dense,
    gpu_to_csr_full,
    gpu_to_csr_sub,
    gpu_max_tok,
    gpu_read_tokens,
    gpu_spmm,
    gpu_rspmm_f64,
    gpu_reduce,
    gpu_add_group_offset
};
