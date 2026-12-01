// Native twin of gsimg/ac.py: same adaptive arithmetic coder, bit for bit.
// Build (GCC, WinLibs):  g++ -O2 -shared -static -o gsimg/ac_native.dll gsimg/ac_native.cpp
// ac.py loads it through ctypes when present and falls back to Python otherwise.
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr uint64_t FULL = 1ull << 32, HALF = 1ull << 31, QUARTER = 1ull << 30, MASK = FULL - 1;
constexpr uint64_t INC = 24;

struct Model {
    int64_t n, top;
    std::vector<uint64_t> t;
    uint64_t total;
    explicit Model(int64_t n_) : n(n_), t(n_ + 1), total(n_) {
        for (int64_t i = 1; i <= n; ++i) t[i] = uint64_t(i & -i);
        top = 1;
        while (top <= n) top <<= 1;   // 1 << n.bit_length()
    }
    void add(int64_t i) {
        total += INC;
        for (++i; i <= n; i += i & -i) t[i] += INC;
    }
    uint64_t prefix(int64_t i) const {
        uint64_t s = 0;
        for (; i > 0; i -= i & -i) s += t[i];
        return s;
    }
    int64_t find(uint64_t v) const {
        int64_t pos = 0;
        for (int64_t step = top; step; step >>= 1) {
            int64_t nx = pos + step;
            if (nx <= n && t[nx] <= v) { pos = nx; v -= t[nx]; }
        }
        return pos;
    }
};

struct Enc {
    uint64_t low = 0, high = MASK, under = 0;
    std::vector<uint8_t> bytes;
    uint64_t nbits = 0;
    void bit(unsigned b) {
        if ((nbits & 7) == 0) bytes.push_back(0);
        if (b) bytes.back() |= uint8_t(0x80 >> (nbits & 7));
        ++nbits;
    }
    void code(uint64_t lo, uint64_t hi, uint64_t total) {
        uint64_t rng = high - low + 1;
        high = low + (unsigned __int128)hi * rng / total - 1;
        low = low + (unsigned __int128)lo * rng / total;
        while (((low ^ high) & HALF) == 0) {
            unsigned b = unsigned(low >> 31);
            bit(b);
            for (; under; --under) bit(b ^ 1);
            low = (low << 1) & MASK;
            high = ((high << 1) & MASK) | 1;
        }
        while (low & ~high & QUARTER) {
            ++under;
            low = (low << 1) ^ HALF;
            high = ((high ^ HALF) << 1) | HALF | 1;
        }
    }
    void sym(Model& m, int64_t s) {
        uint64_t lo = m.prefix(s);
        code(lo, m.prefix(s + 1), m.total);
        m.add(s);
    }
    void raw(uint64_t v, int k) {
        for (int j = k - 1; j >= 0; --j) {
            uint64_t b = (v >> j) & 1;
            code(b, b + 1, 2);
        }
    }
    void put_mode(const int64_t* u, int64_t n, int mode, int64_t a) {
        Model m(a);
        if (mode == 0) {
            for (int64_t i = 0; i < n; ++i) sym(m, u[i]);
        } else if (mode == 1) {
            for (int64_t i = 0; i < n; ++i) {
                uint64_t v = uint64_t(u[i]);
                int k = 0;
                while ((v >> k) != 0) ++k;
                sym(m, k);
                if (k > 1) raw(v & ((1ull << (k - 1)) - 1), k - 1);
            }
        } else {
            int sh = mode - 2;
            for (int64_t i = 0; i < n; ++i) {
                sym(m, u[i] >> sh);
                raw(uint64_t(u[i]) & ((1ull << sh) - 1), sh);
            }
        }
    }
    size_t finished_size() const { return size_t((nbits + 1 + 7) / 8); }
};

struct Dec {
    const uint8_t* data;
    uint64_t nbits, pos = 0, low = 0, high = MASK, code_ = 0;
    Dec(const uint8_t* d, uint64_t n) : data(d), nbits(n * 8) {
        for (int i = 0; i < 32; ++i) code_ = (code_ << 1) | rb();
    }
    uint64_t rb() {
        uint64_t p = pos++;
        return p < nbits ? (data[p >> 3] >> (7 - (p & 7))) & 1 : 0;
    }
    void narrow(uint64_t lo, uint64_t hi, uint64_t total) {
        uint64_t rng = high - low + 1;
        high = low + (unsigned __int128)hi * rng / total - 1;
        low = low + (unsigned __int128)lo * rng / total;
        while (((low ^ high) & HALF) == 0) {
            code_ = ((code_ << 1) & MASK) | rb();
            low = (low << 1) & MASK;
            high = ((high << 1) & MASK) | 1;
        }
        while (low & ~high & QUARTER) {
            code_ = (code_ & HALF) | ((code_ << 1) & (MASK >> 1)) | rb();
            low = (low << 1) ^ HALF;
            high = ((high ^ HALF) << 1) | HALF | 1;
        }
    }
    uint64_t value(uint64_t total) {
        uint64_t rng = high - low + 1;
        return uint64_t(((unsigned __int128)(code_ - low + 1) * total - 1) / rng);
    }
    int64_t sym(Model& m) {
        int64_t s = m.find(value(m.total));
        narrow(m.prefix(s), m.prefix(s + 1), m.total);
        m.add(s);
        return s;
    }
    uint64_t raw(int k) {
        uint64_t v = 0;
        for (int i = 0; i < k; ++i) {
            uint64_t b = value(2) >= 1 ? 1 : 0;
            narrow(b, b + 1, 2);
            v = (v << 1) | b;
        }
        return v;
    }
};
}  // namespace

extern "C" {
__declspec(dllexport) void* ac_enc_new() { return new Enc(); }
__declspec(dllexport) void ac_enc_free(void* e) { delete static_cast<Enc*>(e); }
__declspec(dllexport) void ac_enc_put(void* e, const int64_t* u, int64_t n, int mode, int64_t a) {
    static_cast<Enc*>(e)->put_mode(u, n, mode, a);
}
__declspec(dllexport) void ac_enc_raw(void* e, uint64_t v, int k) { static_cast<Enc*>(e)->raw(v, k); }
__declspec(dllexport) void ac_enc_raw_many(void* e, const int64_t* v, const int64_t* k, int64_t n) {
    Enc* p = static_cast<Enc*>(e);
    for (int64_t i = 0; i < n; ++i) p->raw(uint64_t(v[i]), int(k[i]));
}
// Size the stream would have after finish(), without changing the encoder.
__declspec(dllexport) int64_t ac_trial_size(const int64_t* u, int64_t n, int mode, int64_t a) {
    Enc t;
    t.put_mode(u, n, mode, a);
    return int64_t(t.finished_size());
}
// Appends the final 1 bit and returns the byte count; ac_enc_copy then copies the bytes.
__declspec(dllexport) int64_t ac_enc_finish(void* e) {
    Enc* p = static_cast<Enc*>(e);
    p->bit(1);
    return int64_t(p->bytes.size());
}
__declspec(dllexport) void ac_enc_copy(void* e, uint8_t* out) {
    Enc* p = static_cast<Enc*>(e);
    std::memcpy(out, p->bytes.data(), p->bytes.size());
}
__declspec(dllexport) void* ac_dec_new(const uint8_t* d, int64_t n) {
    uint8_t* copy = new uint8_t[n > 0 ? n : 1];
    std::memcpy(copy, d, size_t(n));
    return new Dec(copy, uint64_t(n));
}
__declspec(dllexport) void ac_dec_free(void* d) {
    Dec* p = static_cast<Dec*>(d);
    delete[] p->data;
    delete p;
}
__declspec(dllexport) void ac_dec_get(void* d, int64_t* out, int64_t n, int mode, int64_t a, int64_t lo) {
    Dec* p = static_cast<Dec*>(d);
    Model m(a);
    if (mode == 0) {
        for (int64_t i = 0; i < n; ++i) out[i] = p->sym(m) + lo;
    } else if (mode >= 2) {
        int sh = mode - 2;
        for (int64_t i = 0; i < n; ++i) {
            int64_t b = p->sym(m);
            out[i] = int64_t((uint64_t(b) << sh) | p->raw(sh)) + lo;
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            int64_t k = p->sym(m);
            int64_t v = k == 0 ? 0 : int64_t((1ull << (k - 1)) | (k > 1 ? p->raw(int(k - 1)) : 0));
            out[i] = v + lo;
        }
    }
}
__declspec(dllexport) uint64_t ac_dec_raw(void* d, int k) { return static_cast<Dec*>(d)->raw(k); }
__declspec(dllexport) void ac_dec_raw_many(void* d, const int64_t* k, int64_t* out, int64_t n) {
    Dec* p = static_cast<Dec*>(d);
    for (int64_t i = 0; i < n; ++i) out[i] = int64_t(p->raw(int(k[i])));
}
}

// ---- residual DCT coefficients (gsimg/resid.py, GSR2) -----------------------
// q: nb blocks x 64 coefficients, each block in zigzag order, blocks in raster
// order (bw per row). act: per-block base-activity bucket 0..5. Each
// coefficient's magnitude (0..14, 15 = escape) is coded with an adaptive model
// chosen by band (4) x activity (6) x nonzeros already coded in the block
// (0, 1, 2+) x |same coefficient| in the left + upper blocks (0, 1, 2+); the
// escape remainder is Exp-Golomb in raw bits, the sign a raw bit.
namespace {
constexpr int RC_ALPHA = 16, RC_NCTX = 4 * 6 * 3 * 3;
inline int rc_ctx(int band, int act, int nzb, int64_t nbr) {
    return ((band * 6 + act) * 3 + nzb) * 3 + int(nbr < 2 ? nbr : 2);
}
inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
}

extern "C" {
__declspec(dllexport) void rc_put(void* e, const int64_t* q, int64_t nb, int64_t bw, const int32_t* act, const int32_t* band) {
    Enc* p = static_cast<Enc*>(e);
    std::vector<Model> m;
    m.reserve(RC_NCTX);
    for (int i = 0; i < RC_NCTX; ++i) m.emplace_back(RC_ALPHA);
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t* blk = q + b * 64;
        int nz = 0;
        for (int k = 0; k < 64; ++k) {
            int64_t nbr = (b % bw ? iabs(q[(b - 1) * 64 + k]) : 0) + (b >= bw ? iabs(q[(b - bw) * 64 + k]) : 0);
            int64_t v = blk[k], a = iabs(v);
            p->sym(m[size_t(rc_ctx(band[k], act[b], nz < 2 ? nz : 2, nbr))], a < 15 ? a : 15);
            if (a >= 15) {          // Exp-Golomb of a - 15
                uint64_t x = uint64_t(a - 15) + 1;
                int n = 0;
                while ((x >> (n + 1)) != 0) ++n;
                p->raw(0, n);
                p->raw(x, n + 1);
            }
            if (a) { p->raw(v < 0 ? 1 : 0, 1); ++nz; }
        }
    }
}
__declspec(dllexport) void rc_get(void* d, int64_t* q, int64_t nb, int64_t bw, const int32_t* act, const int32_t* band) {
    Dec* p = static_cast<Dec*>(d);
    std::vector<Model> m;
    m.reserve(RC_NCTX);
    for (int i = 0; i < RC_NCTX; ++i) m.emplace_back(RC_ALPHA);
    for (int64_t b = 0; b < nb; ++b) {
        int64_t* blk = q + b * 64;
        int nz = 0;
        for (int k = 0; k < 64; ++k) {
            int64_t nbr = (b % bw ? iabs(q[(b - 1) * 64 + k]) : 0) + (b >= bw ? iabs(q[(b - bw) * 64 + k]) : 0);
            int64_t a = p->sym(m[size_t(rc_ctx(band[k], act[b], nz < 2 ? nz : 2, nbr))]);
            if (a == 15) {
                int n = 0;
                while (p->raw(1) == 0) ++n;
                uint64_t x = (1ull << n) | (n ? p->raw(n) : 0);
                a = 15 + int64_t(x) - 1;
            }
            int64_t v = a;
            if (a) { if (p->raw(1)) v = -a; ++nz; }
            blk[k] = v;
        }
    }
}
}
