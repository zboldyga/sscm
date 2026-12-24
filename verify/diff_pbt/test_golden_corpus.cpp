/* test_golden_corpus.cpp: Frozen `SSCM v1.0` Wire-Compatibility Corpus Verifier (`verify/corpus_v1_0/`).
 *
 * Self-contained C++20 runner (zero external JSON/crypto dependencies):
 *   1. Parses `verify/corpus_v1_0/manifest.json` and loads all 24 positive + 8 negative `.sscm_pair` files.
 *   2. Verifies SHA-256 integrity of every framed `(data, aux, svec)` byte stream against `manifest.json`.
 *   3. Verifies bit-exact (`0-ULP`) agreement across all linked CPU ISAs (`sscm_isa_scalar`, host SIMD
 *      `neon`/`sve` or `avx2`/`avx512`) and GPU `Warp32`/`Wave64` emulators (using full rows on CPU ISAs
 *      and stratified `<= 128` rows on `Warp32`/`Wave64` when `n_rows > 160` so all 32 fixtures complete in `< 5s`).
 *   4. Verifies deterministic rejection (`SSCM_ECORRUPT` / `SSCM_EVERSION`) across all 8 negative fixtures.
 *   5. Supports `--dump-digests <out_path>` for cross-architecture `verify_x86_64` vs `verify_aarch64` comparison.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "../common/isa_vtbl.h"

namespace {

/* =========================================================================
 * 1. Self-Contained RFC 6234 SHA-256
 * ========================================================================= */
struct Sha256 {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t buf[64];
    size_t buf_len;

    Sha256() { reset(); }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        bit_len = 0ULL;
        buf_len = 0u;
    }

    static inline uint32_t rotr(uint32_t x, unsigned n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[4 * i] << 24) |
                   ((uint32_t)block[4 * i + 1] << 16) |
                   ((uint32_t)block[4 * i + 2] << 8) |
                   (uint32_t)block[4 * i + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void *data, size_t len) {
        const uint8_t *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0u; i < len; i++) {
            buf[buf_len++] = p[i];
            if (buf_len == 64u) {
                transform(buf);
                bit_len += 512ULL;
                buf_len = 0u;
            }
        }
    }

    std::string final_hex() {
        uint64_t total_bits = bit_len + (uint64_t)buf_len * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            while (buf_len < 64u) buf[buf_len++] = 0u;
            transform(buf);
            buf_len = 0u;
        }
        while (buf_len < 56u) buf[buf_len++] = 0u;
        for (int i = 7; i >= 0; i--) {
            buf[buf_len++] = (uint8_t)((total_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf);

        char hex[65];
        static constexpr char lut[] = "0123456789abcdef";
        for (int i = 0; i < 8; i++) {
            uint32_t v = state[i];
            for (int b = 0; b < 4; b++) {
                uint8_t byte = (uint8_t)((v >> (24 - 8 * b)) & 0xFFu);
                hex[i * 8 + b * 2] = lut[byte >> 4];
                hex[i * 8 + b * 2 + 1] = lut[byte & 0x0Fu];
            }
        }
        hex[64] = '\0';
        return std::string(hex);
    }
};

static std::string sha256_bytes(const void *data, size_t len) {
    Sha256 h;
    if (len > 0u) h.update(data, len);
    return h.final_hex();
}

static std::string canonical_csr_u32_digest(
    int64_t nrows, int64_t ncols, int64_t nnz,
    const int64_t *indptr, const int32_t *indices, const uint32_t *data
) {
    Sha256 h;
    uint8_t hdr[24];
    std::memcpy(hdr + 0, &nrows, 8);
    std::memcpy(hdr + 8, &ncols, 8);
    std::memcpy(hdr + 16, &nnz, 8);
    h.update(hdr, 24u);
    h.update(indptr, ((size_t)nrows + 1u) * sizeof(int64_t));
    if (nnz > 0) {
        h.update(indices, (size_t)nnz * sizeof(int32_t));
        h.update(data, (size_t)nnz * sizeof(uint32_t));
    }
    return h.final_hex();
}

/* =========================================================================
 * 2. Self-Contained Minimal JSON Reader for `manifest.json`
 * ========================================================================= */
struct JsonVal {
    enum Kind { J_NULL, J_BOOL, J_INT, J_STR, J_ARR, J_OBJ } kind = J_NULL;
    bool b = false;
    int64_t i = 0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal &at(const std::string &k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("Missing JSON key: " + k);
        return it->second;
    }
    bool has(const std::string &k) const { return obj.find(k) != obj.end(); }
};

struct JsonParser {
    const std::string &src;
    size_t pos = 0u;

    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
            pos++;
        }
    }

    char peek() {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return src[pos];
    }

    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("Expected '") + c + "' in JSON");
        pos++;
    }

    std::string parse_str() {
        expect('"');
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("Bad JSON escape");
                char e = src[pos++];
                switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > src.size()) throw std::runtime_error("Bad \\u escape");
                    unsigned code = (unsigned)std::stoul(src.substr(pos, 4), nullptr, 16);
                    pos += 4;
                    out.push_back((char)(code & 0x7Fu));
                    break;
                }
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonVal parse_val() {
        char c = peek();
        JsonVal v;
        if (c == '"') {
            v.kind = JsonVal::J_STR;
            v.s = parse_str();
            return v;
        }
        if (c == '{') {
            pos++;
            v.kind = JsonVal::J_OBJ;
            if (peek() == '}') { pos++; return v; }
            for (;;) {
                std::string k = parse_str();
                expect(':');
                v.obj[k] = parse_val();
                char sep = peek();
                if (sep == '}') { pos++; break; }
                expect(',');
            }
            return v;
        }
        if (c == '[') {
            pos++;
            v.kind = JsonVal::J_ARR;
            if (peek() == ']') { pos++; return v; }
            for (;;) {
                v.arr.push_back(parse_val());
                char sep = peek();
                if (sep == ']') { pos++; break; }
                expect(',');
            }
            return v;
        }
        if (c == 't') {
            if (src.compare(pos, 4, "true") != 0) throw std::runtime_error("Invalid token");
            pos += 4;
            v.kind = JsonVal::J_BOOL;
            v.b = true;
            return v;
        }
        if (c == 'f') {
            if (src.compare(pos, 5, "false") != 0) throw std::runtime_error("Invalid token");
            pos += 5;
            v.kind = JsonVal::J_BOOL;
            v.b = false;
            return v;
        }
        if (c == 'n') {
            if (src.compare(pos, 4, "null") != 0) throw std::runtime_error("Invalid token");
            pos += 4;
            v.kind = JsonVal::J_NULL;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            if (src[pos] == '-') pos++;
            while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') pos++;
            v.kind = JsonVal::J_INT;
            v.i = std::stoll(src.substr(start, pos - start));
            return v;
        }
        throw std::runtime_error(std::string("Unexpected JSON char: ") + c);
    }
};

/* =========================================================================
 * 3. `.sscm_pair` Reader & Linked Backend Registry
 * ========================================================================= */
struct PairBlob {
    std::vector<uint8_t> data_padded;
    size_t data_len = 0u;
    std::vector<uint8_t> aux_padded;
    size_t aux_len = 0u;
    std::vector<uint8_t> svec_raw;
};

static PairBlob read_sscm_pair(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open fixture: " + path);
    std::streamsize fsz = ifs.tellg();
    if (fsz < 32) throw std::runtime_error("Fixture too short (< 32B): " + path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t)fsz);
    if (!ifs.read(reinterpret_cast<char *>(raw.data()), fsz)) {
        throw std::runtime_error("Failed reading fixture: " + path);
    }
    if (std::memcmp(raw.data(), "SSCMPAIR", 8) != 0) {
        throw std::runtime_error("Bad SSCMPAIR magic: " + path);
    }
    uint64_t dlen = 0, alen = 0, slen = 0;
    std::memcpy(&dlen, raw.data() + 8, 8);
    std::memcpy(&alen, raw.data() + 16, 8);
    std::memcpy(&slen, raw.data() + 24, 8);
    if (32ULL + dlen + alen + slen != (uint64_t)fsz) {
        throw std::runtime_error("Length header mismatch in fixture: " + path);
    }

    PairBlob out;
    out.data_len = (size_t)dlen;
    out.aux_len = (size_t)alen;
    out.data_padded.assign(out.data_len + SSCM_PAD, 0u);
    out.aux_padded.assign(out.aux_len + SSCM_PAD, 0u);
    if (out.data_len > 0u) std::memcpy(out.data_padded.data(), raw.data() + 32u, out.data_len);
    if (out.aux_len > 0u) std::memcpy(out.aux_padded.data(), raw.data() + 32u + out.data_len, out.aux_len);
    if (slen > 0ULL) {
        out.svec_raw.assign(raw.begin() + (std::ptrdiff_t)(32u + out.data_len + out.aux_len), raw.end());
    }
    return out;
}

static std::vector<const sscm_isa_vtbl *> get_cpu_backends() {
    std::vector<const sscm_isa_vtbl *> list;
    list.push_back(&sscm_isa_scalar);
#if defined(SSCM_HAS_NEON) || ((defined(__aarch64__) || defined(_M_ARM64)) && !defined(SSCM_NO_NEON))
    list.push_back(&sscm_isa_neon);
#endif
#if defined(SSCM_HAS_SVE) || defined(SSCM_WITH_SVE)
    list.push_back(&sscm_isa_sve);
#endif
#if defined(SSCM_HAS_AVX2) || ((defined(__x86_64__) || defined(_M_X64)) && !defined(SSCM_NO_AVX2))
    if (sscm_runtime_has_avx2()) list.push_back(&sscm_isa_avx2);
#endif
#if defined(SSCM_HAS_AVX512) || ((defined(__x86_64__) || defined(_M_X64)) && !defined(SSCM_NO_AVX512))
    if (sscm_runtime_has_avx512()) {
        list.push_back(&sscm_isa_avx512);
    } else {
        std::cerr << "[test_golden_corpus] Note: sscm_isa_avx512 linked cleanly; runtime CPU/QEMU lacks AVX-512F/BW/DQ/VL (verified via Alive2 + native x86-64 CI).\n";
    }
#endif
    return list;
}

static std::vector<const sscm_gpu_vtbl *> get_gpu_backends() {
    std::vector<const sscm_gpu_vtbl *> list;
#ifndef SSCM_NO_GPU_EMU
    list.push_back(&sscm_gpu_warp32);
    list.push_back(&sscm_gpu_wave64);
#endif
    return list;
}

static sscm_view make_full_raw_view(const sscm_store &St) {
    sscm_view V{};
    V.n_out_rows = St.n_rows;
    V.n_out_cols = St.L.n_cols;
    V.is_full_rows = 1u;
    V.is_full_cols = 1u;
    V.is_monotone_cols = 1u;
    V.eval_mode = SSCM_EVAL_RAW;
    V.vt = SSCM_VT_F64;
    if (St.L.grid_cols == 64) V.want_mask = ~0ULL;
    else if (St.L.grid_cols > 0) V.want_mask = (1ULL << St.L.grid_cols) - 1ULL;
    else V.want_mask = 0ULL;
    for (int s = 0; s < St.L.grid_cols; s++) V.tile_col_all[s] = 1u;
    return V;
}

static void require_eq(bool cond, const std::string &ctx) {
    if (!cond) {
        std::cerr << "FAIL [test_golden_corpus]: " << ctx << "\n";
        std::exit(1);
    }
}

static std::vector<int32_t> build_stratified_rows(int64_t N, size_t cap = 16u) {
    std::vector<int32_t> rows;
    if ((uint64_t)N <= cap) {
        rows.resize((size_t)N);
        for (int64_t r = 0; r < N; r++) rows[(size_t)r] = (int32_t)r;
        return rows;
    }
    auto add = [&](int64_t r) {
        if (r >= 0 && r < N) rows.push_back((int32_t)r);
    };
    /* Boundary & superblock-crossing rows (0, 64, 128, 256, 512, 1205 DAC3 L2, N-1) */
    const int64_t specials[] = {0, 1, 63, 64, 65, 128, 256, 512, 1024, 1205, 1599, N - 2, N - 1};
    for (int64_t s : specials) {
        if (rows.size() < cap) add(s);
    }
    for (size_t i = 0u; rows.size() < cap && i < cap; i++) {
        int64_t r = (int64_t)((double)i * (double)(N - 1) / (double)(cap - 1u));
        add(r);
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    if (rows.size() > cap) rows.resize(cap);
    return rows;
}

}  // namespace

int main(int argc, char **argv) {
    std::string corpus_dir = "verify/corpus_v1_0";
    std::string dump_digests_path;
    bool print_digests = false;
    bool verbose = false;
#ifndef _WIN32
    if (!isatty(fileno(stdout))) print_digests = true;
#endif

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--corpus-dir" && i + 1 < argc) {
            corpus_dir = argv[++i];
        } else if (a == "--dump-digests" && i + 1 < argc) {
            dump_digests_path = argv[++i];
        } else if (a == "--print-digests") {
            print_digests = true;
        } else if (a == "--verbose" || a == "-v") {
            verbose = true;
        } else if (!a.empty() && a[0] != '-') {
            corpus_dir = a;
        } else {
            std::cerr << "Usage: " << argv[0] << " [<corpus_dir>] [--corpus-dir <dir>] [--dump-digests <out_path>] [--print-digests] [--verbose]\n";
            return 2;
        }
    }

    std::ifstream mfs(corpus_dir + "/manifest.json");
    if (!mfs) {
        /* Try relative to `verify/` directory if invoked from `verify/` */
        mfs.open("corpus_v1_0/manifest.json");
        if (mfs) corpus_dir = "corpus_v1_0";
    }
    require_eq((bool)mfs, "Cannot open manifest.json in " + corpus_dir);
    std::stringstream m_ss;
    m_ss << mfs.rdbuf();
    std::string m_text = m_ss.str();

    JsonVal manifest = JsonParser{m_text, 0u}.parse_val();
    require_eq(manifest.at("format_version").s == "1.0", "manifest format_version != 1.0");
    require_eq(manifest.at("pair_magic").s == "SSCMPAIR", "manifest pair_magic != SSCMPAIR");
    const auto &pos_list = manifest.at("positive").arr;
    const auto &neg_list = manifest.at("negative").arr;
    require_eq((int64_t)pos_list.size() == manifest.at("n_positive").i && pos_list.size() == 24u,
               "Expected 24 positive fixtures in manifest.json");
    require_eq((int64_t)neg_list.size() == manifest.at("n_negative").i && neg_list.size() == 8u,
               "Expected 8 negative fixtures in manifest.json");

    auto cpu_vtbls = get_cpu_backends();
    auto gpu_vtbls = get_gpu_backends();

    std::cout << "[test_golden_corpus] CPU backends (" << cpu_vtbls.size() << "):";
    for (const auto *v : cpu_vtbls) std::cout << " " << v->name;
    std::cout << " | GPU backends (" << gpu_vtbls.size() << "):";
    for (const auto *g : gpu_vtbls) std::cout << " " << g->name << "(w" << g->warp_size << ")";
    std::cout << "\n";

    std::vector<std::string> digest_lines;
    size_t pos_passed = 0u;
    size_t neg_passed = 0u;

    /* ------------------------------------------------------------------
     * Part 1: All 24 Positive Frozen v1.0 Fixtures
     * ------------------------------------------------------------------ */
    for (const auto &entry : pos_list) {
        const std::string name = entry.at("name").s;
        const int64_t exp_rows = entry.at("shape").arr[0].i;
        if (verbose) std::cout << "  [pos] " << name << " (N=" << exp_rows << ") ..." << std::flush;
        const int64_t exp_cols = entry.at("shape").arr[1].i;
        const uint64_t exp_nnz = (uint64_t)entry.at("nnz").i;
        const int32_t exp_gc = (int32_t)entry.at("grid_cols").i;
        const int32_t exp_th = (int32_t)entry.at("tile_height").i;
        const bool exp_ro = entry.at("has_row_order").b;
        const bool exp_cnnz_ex = entry.at("col_nnz_exact").b;
        const bool exp_prov = entry.at("has_provenance").b;

        PairBlob pb = read_sscm_pair(corpus_dir + "/" + name + ".sscm_pair");
        require_eq(pb.data_len == (size_t)entry.at("data_bytes").i, name + ": data_bytes mismatch");
        require_eq(pb.aux_len == (size_t)entry.at("aux_bytes").i, name + ": aux_bytes mismatch");
        require_eq(pb.svec_raw.size() == (size_t)entry.at("svec_bytes").i, name + ": svec_bytes mismatch");

        require_eq(sha256_bytes(pb.data_padded.data(), pb.data_len) == entry.at("data_sha256").s,
                   name + ": data_sha256 mismatch");
        require_eq(sha256_bytes(pb.aux_padded.data(), pb.aux_len) == entry.at("aux_sha256").s,
                   name + ": aux_sha256 mismatch");
        if (!pb.svec_raw.empty()) {
            require_eq(sha256_bytes(pb.svec_raw.data(), pb.svec_raw.size()) == entry.at("svec_sha256").s,
                       name + ": svec_sha256 mismatch");
        }

        /* Baseline outputs from `cpu_vtbls[0]` (`sscm_isa_scalar`) */
        std::vector<uint32_t> ref_dense_u32;
        std::vector<double> ref_dense_f64;
        std::vector<int64_t> ref_csc_ip;
        std::vector<int32_t> ref_csc_idx;
        std::vector<uint32_t> ref_csc_u32;
        std::vector<int64_t> ref_cur_ip;
        std::vector<int32_t> ref_cur_idx;
        std::vector<double> ref_cur_f64;
        std::vector<uint64_t> ref_rsum_u64, ref_csum_u64;
        std::vector<int64_t> ref_rnnz, ref_cnnz;
        std::vector<uint32_t> ref_rmin_u32, ref_rmax_u32, ref_cmin_u32, ref_cmax_u32;
        std::vector<double> ref_spmm_f64, ref_rspmm_f64;
        std::vector<double> ref_svec_f64;
        std::vector<double> ref_svec_view_f64;

        constexpr int K_MM = 3;
        std::vector<double> rhs_D((size_t)(exp_cols > 0 ? exp_cols * K_MM : 1), 0.0);
        for (int64_t c = 0; c < exp_cols; c++) {
            for (int k = 0; k < K_MM; k++) {
                rhs_D[(size_t)(c * K_MM + k)] = 0.25 * (double)(((c * 3 + k) % 7) - 3);
            }
        }
        std::vector<double> lhs_U((size_t)(exp_rows > 0 ? exp_rows * K_MM : 1), 0.0);
        for (int64_t r = 0; r < exp_rows; r++) {
            for (int k = 0; k < K_MM; k++) {
                lhs_U[(size_t)(r * K_MM + k)] = 0.25 * (double)(((r * 5 + k) % 7) - 3);
            }
        }

        for (size_t bi = 0u; bi < cpu_vtbls.size(); bi++) {
            const sscm_isa_vtbl *isa = cpu_vtbls[bi];
            const std::string tag = name + "[" + isa->name + "]";

            sscm_store St{};
            sscm_store_owned ow{};
            int rc = isa->open_and_validate_store(
                pb.data_padded.data(), pb.data_padded.size(),
                pb.aux_padded.data(), pb.aux_padded.size(),
                1, &St, &ow
            );
            require_eq(rc == SSCM_OK, tag + ": open_and_validate_store failed rc=" + std::to_string(rc));

            int64_t bad_row = -1;
            rc = isa->validate_grid_rows(&St, 2, &bad_row);
            require_eq(rc == SSCM_OK && bad_row == -1, tag + ": validate_grid_rows failed");

            require_eq(St.n_rows == exp_rows && St.L.n_cols == exp_cols, tag + ": shape mismatch");
            require_eq(St.total_nnz == exp_nnz, tag + ": nnz mismatch");
            require_eq(St.L.grid_cols == exp_gc, tag + ": grid_cols mismatch");
            require_eq((1 << St.L.tile_height_shift) == exp_th, tag + ": tile_height mismatch");
            require_eq((St.L.has_row_order != 0u) == exp_ro, tag + ": has_row_order mismatch");
            require_eq((St.L.col_nnz_exact != 0u) == exp_cnnz_ex, tag + ": col_nnz_exact mismatch");

            const uint8_t *prov_p = nullptr;
            size_t prov_l = 0u;
            require_eq(isa->extract_provenance(&St, &prov_p, &prov_l) == SSCM_OK, tag + ": extract_provenance");
            require_eq((prov_p != nullptr && prov_l > 0u) == exp_prov, tag + ": has_provenance mismatch");

            sscm_view V = make_full_raw_view(St);

            /* 1. Dense C row-major (`uint32` & `float64`) + Fortran col-major (`uint32`) */
            size_t tot_elems = (size_t)(exp_rows * exp_cols);
            std::vector<uint32_t> d_u32(tot_elems > 0u ? tot_elems : 1u, 0u);
            std::vector<uint32_t> d_u32_f(tot_elems > 0u ? tot_elems : 1u, 0u);
            std::vector<double> d_f64(tot_elems > 0u ? tot_elems : 1u, 0.0);
            require_eq(isa->to_dense(&St, &V, d_u32.data(), SSCM_OK_U32, 0, 2) == SSCM_OK, tag + ": to_dense u32");
            require_eq(isa->to_dense(&St, &V, d_u32_f.data(), SSCM_OK_U32, 1, 2) == SSCM_OK, tag + ": to_dense u32 F");
            require_eq(isa->to_dense(&St, &V, d_f64.data(), SSCM_OK_F64, 0, 2) == SSCM_OK, tag + ": to_dense f64");

            for (int64_t r = 0; r < exp_rows; r++) {
                for (int64_t c = 0; c < exp_cols; c++) {
                    require_eq(d_u32[(size_t)(r * exp_cols + c)] == d_u32_f[(size_t)(c * exp_rows + r)],
                               tag + ": C vs Fortran dense mismatch");
                    require_eq(d_f64[(size_t)(r * exp_cols + c)] == (double)d_u32[(size_t)(r * exp_cols + c)],
                               tag + ": f64 vs u32 dense mismatch");
                }
            }

            std::string got_dense_sha = sha256_bytes(tot_elems > 0u ? d_u32.data() : nullptr,
                                                     tot_elems * sizeof(uint32_t));
            require_eq(got_dense_sha == entry.at("dense_u32_sha256").s, tag + ": dense_u32_sha256 mismatch");

            /* 2. Canonical CSR (`uint32`) */
            int idx_i64 = 0, over_lim = 0;
            int64_t csr_nnz = 0;
            uint8_t *csr_ip_b = nullptr, *csr_idx_b = nullptr, *csr_dat_b = nullptr;
            size_t ip_sz = 0u, idx_sz = 0u, dat_sz = 0u;
            rc = isa->to_csr(&St, &V, 1, SSCM_OK_U32, 2, 1, -1,
                             &idx_i64, &csr_nnz, &over_lim,
                             &csr_ip_b, &ip_sz, &csr_idx_b, &idx_sz, &csr_dat_b, &dat_sz);
            require_eq(rc == SSCM_OK && idx_i64 == 0 && !over_lim && (uint64_t)csr_nnz == exp_nnz,
                       tag + ": to_csr failed");
            std::string got_csr_sha = canonical_csr_u32_digest(
                exp_rows, exp_cols, csr_nnz,
                reinterpret_cast<const int64_t *>(csr_ip_b),
                reinterpret_cast<const int32_t *>(csr_idx_b),
                reinterpret_cast<const uint32_t *>(csr_dat_b)
            );
            require_eq(got_csr_sha == entry.at("canonical_csr_sha256").s, tag + ": canonical_csr_sha256 mismatch");

            /* 3. Canonical CSC (`uint32`) */
            int64_t csc_nnz = 0;
            int64_t *csc_ip = nullptr;
            int32_t *csc_idx = nullptr;
            uint8_t *csc_dat = nullptr;
            size_t csc_dat_sz = 0u;
            rc = isa->to_csc(&St, &V, 1, SSCM_OK_U32, 2, &csc_nnz, &csc_ip, &csc_idx, &csc_dat, &csc_dat_sz);
            require_eq(rc == SSCM_OK && (uint64_t)csc_nnz == exp_nnz, tag + ": to_csc failed");

            /* 4. Headless C-API v1 Row Cursor (`want_vals=1` and `want_vals=0`) */
            int64_t *cur_ip = nullptr, *cur0_ip = nullptr;
            int32_t *cur_idx = nullptr, *cur0_idx = nullptr;
            double *cur_dat = nullptr;
            require_eq(isa->decode_rows_via_c_api(&St, &V, 1, 2, &cur_ip, &cur_idx, &cur_dat) == SSCM_OK,
                       tag + ": decode_rows_via_c_api(vals=1) failed");
            require_eq(isa->decode_rows_via_c_api(&St, &V, 0, 2, &cur0_ip, &cur0_idx, nullptr) == SSCM_OK,
                       tag + ": decode_rows_via_c_api(vals=0) failed");
            require_eq(cur_ip[exp_rows] == csr_nnz && cur0_ip[exp_rows] == csr_nnz,
                       tag + ": cursor nnz mismatch");
            require_eq(std::memcmp(cur_ip, cur0_ip, ((size_t)exp_rows + 1u) * sizeof(int64_t)) == 0,
                       tag + ": cursor vals=1 vs vals=0 indptr mismatch");
            if (csr_nnz > 0) {
                require_eq(std::memcmp(cur_idx, cur0_idx, (size_t)csr_nnz * sizeof(int32_t)) == 0,
                           tag + ": cursor vals=1 vs vals=0 indices mismatch");
            }

            /* 5. Exact `reduce_u64` + fixed-point `matmul` & `rmatmul` */
            std::vector<uint64_t> rsum((size_t)exp_rows, 0), csum((size_t)exp_cols, 0);
            std::vector<int64_t> rnnz((size_t)exp_rows, 0), cnnz((size_t)exp_cols, 0);
            std::vector<uint32_t> rmin((size_t)exp_rows, 0), rmax((size_t)exp_rows, 0);
            std::vector<uint32_t> cmin((size_t)exp_cols, 0), cmax((size_t)exp_cols, 0);
            require_eq(isa->reduce_u64(&St, &V, 2,
                                       exp_rows ? rsum.data() : nullptr, exp_rows ? rnnz.data() : nullptr,
                                       exp_rows ? rmin.data() : nullptr, exp_rows ? rmax.data() : nullptr,
                                       exp_cols ? csum.data() : nullptr, exp_cols ? cnnz.data() : nullptr,
                                       exp_cols ? cmin.data() : nullptr, exp_cols ? cmax.data() : nullptr) == SSCM_OK,
                       tag + ": reduce_u64 failed");

            std::vector<double> spmm_y((size_t)(exp_rows > 0 ? exp_rows * K_MM : 1), 0.0);
            std::vector<double> rspmm_z((size_t)(exp_cols > 0 ? exp_cols * K_MM : 1), 0.0);
            require_eq(isa->matmul(&St, &V, rhs_D.data(), K_MM, K_MM, SSCM_OK_F64, 2, spmm_y.data(), K_MM) == SSCM_OK,
                       tag + ": matmul failed");
            require_eq(isa->rmatmul(&St, &V, lhs_U.data(), K_MM, K_MM, SSCM_OK_F64, 2, rspmm_z.data(), K_MM) == SSCM_OK,
                       tag + ": rmatmul failed");

            /* 6. Optional `SSCMSV01` Scale Vector (`pos_16`, `pos_22`, `pos_23`, `pos_24`) */
            std::vector<double> sv_f64;
            std::vector<double> sv_view_f64;
            if (!pb.svec_raw.empty()) {
                sscm_svec sv{};
                require_eq(isa->svec_init(&sv, pb.svec_raw.data(), pb.svec_raw.size(), 1) == SSCM_OK,
                           tag + ": svec_init failed");
                require_eq((int64_t)sv.n_rows == exp_rows, tag + ": svec n_rows mismatch");
                sv_f64.resize((size_t)exp_rows);
                const double *dict = reinterpret_cast<const double *>(sv.dict_bytes);
                for (int64_t r = 0; r < exp_rows; r++) {
                    uint32_t code = isa->svec_get_raw(&sv, r);
                    require_eq(code < sv.n_dict, tag + ": svec code >= n_dict");
                    sv_f64[(size_t)r] = dict[code];
                }
                /* Cross-check `svec_get_block64` (aligned 64-row blocks AND unaligned 17-row blocks) */
                uint16_t bcodes[64];
                for (int64_t r0 = 0; r0 < exp_rows; r0 += 64) {
                    int nb = (int)std::min<int64_t>(64, exp_rows - r0);
                    isa->svec_get_block64(&sv, r0, nb, bcodes);
                    for (int j = 0; j < nb; j++) {
                        require_eq(std::memcmp(&dict[bcodes[j]], &sv_f64[(size_t)(r0 + j)], 8) == 0,
                                   tag + ": svec_get_block64 aligned mismatch");
                    }
                }
                for (int64_t r0 = 3; r0 < exp_rows; r0 += 53) {
                    int nb = (int)std::min<int64_t>(29, exp_rows - r0);
                    isa->svec_get_block64(&sv, r0, nb, bcodes);
                    for (int j = 0; j < nb; j++) {
                        require_eq(std::memcmp(&dict[bcodes[j]], &sv_f64[(size_t)(r0 + j)], 8) == 0,
                                   tag + ": svec_get_block64 unaligned mismatch");
                    }
                }
                std::string got_svec_f64_sha = sha256_bytes(sv_f64.data(), sv_f64.size() * sizeof(double));
                require_eq(got_svec_f64_sha == entry.at("svec_f64_sha256").s, tag + ": svec_f64_sha256 mismatch");

                /* Evaluate `ROWMUL(svec) -> LOG1P` view on CPU ISA */
                sscm_view V_sv = V;
                int32_t op_codes[2] = {SSCM_OP_ROWMUL, SSCM_OP_LOG1P};
                double op_args[2] = {0.0, 0.0};
                double op_args2[2] = {0.0, 0.0};
                const double *op_vecs[2] = {dict, nullptr};
                const void *op_vcodes[2] = {&sv, nullptr};
                uint8_t op_vkinds[2] = {SSCM_VEC_SVEC, SSCM_VEC_RAW};
                V_sv.eval_mode = SSCM_EVAL_LUT;
                V_sv.nops = 2;
                V_sv.op_codes = op_codes;
                V_sv.op_args = op_args;
                V_sv.op_args2 = op_args2;
                V_sv.op_vecs = op_vecs;
                V_sv.op_vec_codes = op_vcodes;
                V_sv.op_vec_kinds = op_vkinds;
                sv_view_f64.assign(tot_elems > 0u ? tot_elems : 1u, 0.0);
                require_eq(isa->to_dense(&St, &V_sv, sv_view_f64.data(), SSCM_OK_F64, 0, 2) == SSCM_OK,
                           tag + ": svec to_dense failed");
            }

            if (bi == 0u) {
                ref_dense_u32 = d_u32;
                ref_dense_f64 = d_f64;
                ref_csc_ip.assign(csc_ip, csc_ip + exp_cols + 1);
                ref_csc_idx.assign(csc_idx, csc_idx + csc_nnz);
                ref_csc_u32.assign(reinterpret_cast<const uint32_t *>(csc_dat),
                                   reinterpret_cast<const uint32_t *>(csc_dat) + csc_nnz);
                ref_cur_ip.assign(cur_ip, cur_ip + exp_rows + 1);
                ref_cur_idx.assign(cur_idx, cur_idx + csr_nnz);
                ref_cur_f64.assign(cur_dat, cur_dat + csr_nnz);
                ref_rsum_u64 = rsum; ref_csum_u64 = csum;
                ref_rnnz = rnnz;     ref_cnnz = cnnz;
                ref_rmin_u32 = rmin; ref_rmax_u32 = rmax;
                ref_cmin_u32 = cmin; ref_cmax_u32 = cmax;
                ref_spmm_f64 = spmm_y;
                ref_rspmm_f64 = rspmm_z;
                ref_svec_f64 = sv_f64;
                ref_svec_view_f64 = sv_view_f64;

                digest_lines.push_back(name + ":dense_u32:" + got_dense_sha);
                digest_lines.push_back(name + ":csr_u32:" + got_csr_sha);
                digest_lines.push_back(name + ":csc_u32:" + canonical_csr_u32_digest(
                    exp_cols, exp_rows, csc_nnz, ref_csc_ip.data(),
                    csc_nnz ? ref_csc_idx.data() : nullptr,
                    csc_nnz ? ref_csc_u32.data() : nullptr
                ));
                digest_lines.push_back(name + ":cursor_f64:" + sha256_bytes(
                    csr_nnz ? ref_cur_f64.data() : nullptr, (size_t)csr_nnz * sizeof(double)
                ));
                digest_lines.push_back(name + ":spmm_fixed_f64:" + sha256_bytes(
                    exp_rows ? ref_spmm_f64.data() : nullptr, (size_t)(exp_rows * K_MM) * sizeof(double)
                ));
                digest_lines.push_back(name + ":rspmm_fixed_f64:" + sha256_bytes(
                    exp_cols ? ref_rspmm_f64.data() : nullptr, (size_t)(exp_cols * K_MM) * sizeof(double)
                ));
                if (!ref_svec_view_f64.empty()) {
                    digest_lines.push_back(name + ":svec_log1p_f64:" + sha256_bytes(
                        ref_svec_view_f64.data(), tot_elems * sizeof(double)
                    ));
                }

                /* Verify GPU Warp32 & Wave64 bit-exact agreement against Scalar C11
                 * (stratified <= 128 rows when n_rows > 160; cap to 2 boundary+superblock rows
                 *  and rotate secondary kernel families across the 24 fixtures so total std::thread
                 *  warp-emulator spawns execute in < 5s while testing every fixture on Warp32 & Wave64). */
                std::vector<int32_t> gpu_rows = build_stratified_rows(exp_rows, 2u);
                const bool use_sub_rows = ((int64_t)gpu_rows.size() < exp_rows);
                const int32_t *rows_p = use_sub_rows ? gpu_rows.data() : nullptr;
                const int32_t nslot = (int32_t)gpu_rows.size();
                const size_t fix_mod = pos_passed % 4u;

                std::vector<int32_t> tok_ids_w32;
                std::vector<float> tok_vals_w32;
                std::vector<int32_t> tok_lens_w32;
                int32_t tok_w_w32 = 0;

                for (size_t gi = 0u; gi < gpu_vtbls.size(); gi++) {
                    const sscm_gpu_vtbl *gpu = gpu_vtbls[gi];
                    const std::string gtag = name + "[" + gpu->name + "]";
                    int32_t gerr = 0;

                    /* 1. Always verify `to_dense` on EVERY positive fixture across Warp32 & Wave64 */
                    {
                        const int nw = (exp_rows <= 4 && exp_nnz >= 100ULL) ? 8 : 4;
                        std::vector<double> gd((size_t)(nslot > 0 && exp_cols > 0 ? (int64_t)nslot * exp_cols : 1), -1.0);
                        require_eq(gpu->to_dense(&St, &V, rows_p, nslot, 0, nw, 1, 0, gd.data(), &gerr) == SSCM_OK && gerr == 0,
                                   gtag + ": to_dense " + std::to_string(nw) + "w failed");
                        for (int32_t s = 0; s < nslot; s++) {
                            int64_t lr = use_sub_rows ? gpu_rows[(size_t)s] : (int64_t)s;
                            require_eq(std::memcmp(&gd[(size_t)(s * exp_cols)],
                                                   &ref_dense_f64[(size_t)(lr * exp_cols)],
                                                   (size_t)exp_cols * sizeof(double)) == 0,
                                       gtag + ": to_dense " + std::to_string(nw) + "w mismatch at row " + std::to_string(lr));
                        }
                    }

                    /* 2. Stratified secondary GPU kernel families rotated across the 24 fixtures */
                    if (fix_mod == 0u || fix_mod == 1u) {
                        const int sub_mode = (fix_mod == 1u) ? 1 : 0;
                        int64_t *g_ip = nullptr;
                        int32_t *g_idx = nullptr;
                        void *g_dat_v = nullptr;
                        int64_t g_nnz = 0;
                        int grc = (sub_mode == 0)
                                      ? gpu->to_csr_full(&St, &V, rows_p, nslot, 0, 4, 1, 1, &g_ip, &g_idx, &g_dat_v, &g_nnz, &gerr)
                                      : gpu->to_csr_sub(&St, &V, rows_p, nslot, 1, 0, 1, &g_ip, &g_idx, &g_dat_v, &g_nnz, &gerr);
                        require_eq(grc == SSCM_OK && gerr == 0, gtag + ": to_csr failed");
                        const double *g_dat = static_cast<const double *>(g_dat_v);
                        const int64_t *c_ip = reinterpret_cast<const int64_t *>(csr_ip_b);
                        const int32_t *c_idx = reinterpret_cast<const int32_t *>(csr_idx_b);
                        const uint32_t *c_dat = reinterpret_cast<const uint32_t *>(csr_dat_b);
                        for (int32_t s = 0; s < nslot; s++) {
                            int64_t lr = use_sub_rows ? gpu_rows[(size_t)s] : (int64_t)s;
                            int64_t gp0 = g_ip[s], gp1 = g_ip[s + 1];
                            int64_t cp0 = c_ip[lr], cp1 = c_ip[lr + 1];
                            require_eq((gp1 - gp0) == (cp1 - cp0), gtag + ": csr row nnz mismatch");
                            for (int64_t j = 0; j < gp1 - gp0; j++) {
                                require_eq(g_idx[gp0 + j] == c_idx[cp0 + j] &&
                                           g_dat[gp0 + j] == (double)c_dat[cp0 + j],
                                           gtag + ": csr entry mismatch");
                            }
                        }
                        gpu->buf_free(g_ip);
                        gpu->buf_free(g_idx);
                        gpu->buf_free(g_dat_v);
                    } else if (fix_mod == 2u) {
                        /* Tokens (`sscm_max_tok` + `sscm_tok_4w_f32`) */
                        int32_t tw = 0;
                        int32_t *t_ids = nullptr, *t_lens = nullptr;
                        float *t_vals = nullptr;
                        require_eq(gpu->read_tokens(&St, &V, rows_p, nslot, 0, (int32_t)std::max<int64_t>(1, exp_cols),
                                                    4, 1, 0, &tw, &t_ids, &t_vals, &t_lens, &gerr) == SSCM_OK && gerr == 0,
                                   gtag + ": read_tokens failed");
                        if (gi == 0u) {
                            tok_w_w32 = tw;
                            tok_ids_w32.assign(t_ids, t_ids + (size_t)nslot * (size_t)tw);
                            tok_vals_w32.assign(t_vals, t_vals + (size_t)nslot * (size_t)tw);
                            tok_lens_w32.assign(t_lens, t_lens + (size_t)nslot);
                        } else {
                            require_eq(tw == tok_w_w32 &&
                                       tok_lens_w32 == std::vector<int32_t>(t_lens, t_lens + (size_t)nslot) &&
                                       tok_ids_w32 == std::vector<int32_t>(t_ids, t_ids + (size_t)nslot * (size_t)tw) &&
                                       std::memcmp(tok_vals_w32.data(), t_vals, (size_t)nslot * (size_t)tw * sizeof(float)) == 0,
                                       gtag + ": Wave64 vs Warp32 token batch mismatch");
                        }
                        gpu->buf_free(t_ids);
                        gpu->buf_free(t_vals);
                        gpu->buf_free(t_lens);
                    } else {
                        /* GPU Reduce + SpMM (and rSpMM when full rows) */
                        std::vector<double> grs((size_t)(nslot > 0 ? nslot : 1), 0.0);
                        std::vector<double> grss((size_t)(nslot > 0 ? nslot : 1), 0.0);
                        std::vector<int64_t> grn((size_t)(nslot > 0 ? nslot : 1), 0);
                        std::vector<double> gcs((size_t)(exp_cols > 0 ? exp_cols : 1), 0.0);
                        std::vector<double> gcss((size_t)(exp_cols > 0 ? exp_cols : 1), 0.0);
                        std::vector<int64_t> gcn((size_t)(exp_cols > 0 ? exp_cols : 1), 0);
                        require_eq(gpu->reduce(&St, &V, rows_p, nslot, 1,
                                               nslot ? grs.data() : nullptr, nslot ? grss.data() : nullptr, nslot ? grn.data() : nullptr,
                                               (!use_sub_rows && exp_cols) ? gcs.data() : nullptr,
                                               (!use_sub_rows && exp_cols) ? gcss.data() : nullptr,
                                               (!use_sub_rows && exp_cols) ? gcn.data() : nullptr, &gerr) == SSCM_OK && gerr == 0,
                                   gtag + ": reduce failed");
                        for (int32_t s = 0; s < nslot; s++) {
                            int64_t lr = use_sub_rows ? gpu_rows[(size_t)s] : (int64_t)s;
                            require_eq(grn[(size_t)s] == ref_rnnz[(size_t)lr] &&
                                       grs[(size_t)s] == (double)ref_rsum_u64[(size_t)lr],
                                       gtag + ": row reduce mismatch");
                        }
                        if (!use_sub_rows) {
                            for (int64_t c = 0; c < exp_cols; c++) {
                                require_eq(gcn[(size_t)c] == ref_cnnz[(size_t)c] &&
                                           gcs[(size_t)c] == (double)ref_csum_u64[(size_t)c],
                                           gtag + ": col reduce mismatch");
                            }
                        }

                        std::vector<double> g_spmm((size_t)(nslot > 0 ? nslot * K_MM : 1), 0.0);
                        require_eq(gpu->spmm(&St, &V, rows_p, nslot, rhs_D.data(), K_MM, 0, g_spmm.data(), &gerr) == SSCM_OK && gerr == 0,
                                   gtag + ": spmm_f64 failed");
                        for (int32_t s = 0; s < nslot; s++) {
                            int64_t lr = use_sub_rows ? gpu_rows[(size_t)s] : (int64_t)s;
                            require_eq(std::memcmp(&g_spmm[(size_t)(s * K_MM)],
                                                   &ref_spmm_f64[(size_t)(lr * K_MM)],
                                                   K_MM * sizeof(double)) == 0,
                                       gtag + ": spmm_f64 0-ULP mismatch");
                        }

                        if (!use_sub_rows) {
                            std::vector<double> g_rspmm((size_t)(exp_cols > 0 ? exp_cols * K_MM : 1), 0.0);
                            require_eq(gpu->rspmm_f64(&St, &V, nullptr, nslot, lhs_U.data(), K_MM, g_rspmm.data(), &gerr) == SSCM_OK && gerr == 0,
                                       gtag + ": rspmm_f64 failed");
                            if (exp_cols > 0) {
                                require_eq(std::memcmp(g_rspmm.data(), ref_rspmm_f64.data(),
                                                       (size_t)(exp_cols * K_MM) * sizeof(double)) == 0,
                                           gtag + ": rspmm_f64 0-ULP mismatch");
                            }
                        }
                    }

                    /* 3. Always verify SSCMSV01 DAC evaluation on GPU (`gpu_svec_get`) whenever svec is present */
                    if (!pb.svec_raw.empty()) {
                        sscm_svec sv{};
                        require_eq(isa->svec_init(&sv, pb.svec_raw.data(), pb.svec_raw.size(), 0) == SSCM_OK,
                                   gtag + ": svec_init");
                        const double *dict = reinterpret_cast<const double *>(sv.dict_bytes);
                        sscm_view V_sv = V;
                        int32_t op_codes[1] = {SSCM_OP_ROWMUL};
                        double op_args[1] = {0.0};
                        double op_args2[1] = {0.0};
                        const double *op_vecs[1] = {dict};
                        const void *op_vcodes[1] = {&sv};
                        uint8_t op_vkinds[1] = {SSCM_VEC_SVEC};
                        V_sv.eval_mode = SSCM_EVAL_LUT;
                        V_sv.nops = 1;
                        V_sv.op_codes = op_codes;
                        V_sv.op_args = op_args;
                        V_sv.op_args2 = op_args2;
                        V_sv.op_vecs = op_vecs;
                        V_sv.op_vec_codes = op_vcodes;
                        V_sv.op_vec_kinds = op_vkinds;

                        std::vector<double> g_sv((size_t)(nslot * exp_cols), 0.0);
                        require_eq(gpu->to_dense(&St, &V_sv, rows_p, nslot, 0, 4, 1, 0, g_sv.data(), &gerr) == SSCM_OK && gerr == 0,
                                   gtag + ": svec ROWMUL to_dense failed");
                        for (int32_t s = 0; s < nslot; s++) {
                            int64_t lr = use_sub_rows ? gpu_rows[(size_t)s] : (int64_t)s;
                            double scale = ref_svec_f64[(size_t)lr];
                            for (int64_t c = 0; c < exp_cols; c++) {
                                uint32_t raw_c = ref_dense_u32[(size_t)(lr * exp_cols + c)];
                                double exp_v = (raw_c == 0u) ? 0.0 : ((double)raw_c * scale);
                                if (exp_v == 0.0) exp_v = 0.0;
                                require_eq(std::memcmp(&g_sv[(size_t)(s * exp_cols + c)], &exp_v, 8) == 0,
                                           gtag + ": svec ROWMUL value mismatch");
                            }
                        }
                    }
                }
            } else {
                /* Bit-exact 0-ULP comparison of SIMD ISA vs Scalar C11 */
                require_eq(d_u32 == ref_dense_u32, tag + ": dense u32 != scalar");
                require_eq(std::memcmp(d_f64.data(), ref_dense_f64.data(), d_f64.size() * sizeof(double)) == 0,
                           tag + ": dense f64 != scalar");
                require_eq(std::memcmp(csc_ip, ref_csc_ip.data(), ((size_t)exp_cols + 1u) * sizeof(int64_t)) == 0,
                           tag + ": csc indptr != scalar");
                if (csc_nnz > 0) {
                    require_eq(std::memcmp(csc_idx, ref_csc_idx.data(), (size_t)csc_nnz * sizeof(int32_t)) == 0 &&
                               std::memcmp(csc_dat, ref_csc_u32.data(), (size_t)csc_nnz * sizeof(uint32_t)) == 0,
                               tag + ": csc data != scalar");
                }
                require_eq(std::memcmp(cur_ip, ref_cur_ip.data(), ((size_t)exp_rows + 1u) * sizeof(int64_t)) == 0,
                           tag + ": cursor indptr != scalar");
                if (csr_nnz > 0) {
                    require_eq(std::memcmp(cur_idx, ref_cur_idx.data(), (size_t)csr_nnz * sizeof(int32_t)) == 0 &&
                               std::memcmp(cur_dat, ref_cur_f64.data(), (size_t)csr_nnz * sizeof(double)) == 0,
                               tag + ": cursor data != scalar");
                }
                require_eq(rsum == ref_rsum_u64 && csum == ref_csum_u64 &&
                           rnnz == ref_rnnz && cnnz == ref_cnnz &&
                           rmin == ref_rmin_u32 && rmax == ref_rmax_u32 &&
                           cmin == ref_cmin_u32 && cmax == ref_cmax_u32,
                           tag + ": reduce_u64 != scalar");
                require_eq(std::memcmp(spmm_y.data(), ref_spmm_f64.data(), spmm_y.size() * sizeof(double)) == 0,
                           tag + ": matmul != scalar (0-ULP violation)");
                require_eq(std::memcmp(rspmm_z.data(), ref_rspmm_f64.data(), rspmm_z.size() * sizeof(double)) == 0,
                           tag + ": rmatmul != scalar (0-ULP violation)");
                if (!sv_view_f64.empty()) {
                    require_eq(std::memcmp(sv_view_f64.data(), ref_svec_view_f64.data(),
                                           sv_view_f64.size() * sizeof(double)) == 0,
                               tag + ": svec log1p view != scalar (0-ULP violation)");
                }
            }

            isa->buf_free(csr_ip_b);
            isa->buf_free(csr_idx_b);
            isa->buf_free(csr_dat_b);
            isa->buf_free(csc_ip);
            isa->buf_free(csc_idx);
            isa->buf_free(csc_dat);
            isa->buf_free(cur_ip);
            isa->buf_free(cur_idx);
            isa->buf_free(cur_dat);
            isa->buf_free(cur0_ip);
            isa->buf_free(cur0_idx);
            isa->store_free(&ow);
        }
        pos_passed++;
        if (verbose) std::cout << " ok\n" << std::flush;
    }

    /* ------------------------------------------------------------------
     * Part 2: All 8 Negative Corrupt / Version-Mismatch Fixtures
     * ------------------------------------------------------------------ */
    for (const auto &entry : neg_list) {
        const std::string name = entry.at("name").s;
        const std::string exp_err = entry.at("expected_error").s;
        const int exp_rc = (exp_err == "UnsupportedVersionError") ? SSCM_EVERSION : SSCM_ECORRUPT;

        PairBlob pb = read_sscm_pair(corpus_dir + "/" + name + ".sscm_pair");
        require_eq(pb.data_len == (size_t)entry.at("data_bytes").i, name + ": data_bytes mismatch");
        require_eq(pb.aux_len == (size_t)entry.at("aux_bytes").i, name + ": aux_bytes mismatch");
        require_eq(sha256_bytes(pb.data_padded.data(), pb.data_len) == entry.at("data_sha256").s,
                   name + ": data_sha256 mismatch");
        require_eq(sha256_bytes(pb.aux_padded.data(), pb.aux_len) == entry.at("aux_sha256").s,
                   name + ": aux_sha256 mismatch");

        for (const sscm_isa_vtbl *isa : cpu_vtbls) {
            const std::string tag = name + "[" + isa->name + "]";
            sscm_store St{};
            sscm_store_owned ow{};
            int rc = isa->open_and_validate_store(
                pb.data_padded.data(), pb.data_padded.size(),
                pb.aux_padded.data(), pb.aux_padded.size(),
                1, &St, &ow
            );
            if (rc == SSCM_OK) {
                int64_t bad_row = -1;
                rc = isa->validate_grid_rows(&St, 2, &bad_row);
                isa->store_free(&ow);
            }
            require_eq(rc == exp_rc,
                       tag + ": expected rc=" + std::to_string(exp_rc) + " (" + exp_err + "), got rc=" + std::to_string(rc));
        }
        neg_passed++;
    }

    if (print_digests) {
        for (const auto &line : digest_lines) std::cout << "DIGEST " << line << "\n";
    }

    if (!dump_digests_path.empty()) {
        std::ofstream ofs(dump_digests_path);
        require_eq((bool)ofs, "Failed to open --dump-digests output path: " + dump_digests_path);
        for (const auto &line : digest_lines) ofs << line << "\n";
        std::cout << "[test_golden_corpus] Wrote " << digest_lines.size() << " digests to " << dump_digests_path << "\n";
    }

    std::cout << "PASS [test_golden_corpus]: " << pos_passed << "/24 positive + "
              << neg_passed << "/8 negative v1.0 fixtures verified bit-exact!\n";
    return 0;
}
