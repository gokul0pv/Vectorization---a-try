// Native twin of gsimg/ac.py: same adaptive arithmetic coder, bit for bit.
// Build (GCC, WinLibs):  g++ -O2 -shared -static -o gsimg/ac_native.dll gsimg/ac_native.cpp
// ac.py loads it through ctypes when present and falls back to Python otherwise.
#include <cmath>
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

// ---- residual DCT coefficients (gsimg/resid.py, GSR2 / GSR3) ----------------
// q: nb blocks x 64 coefficients, each block in zigzag order, blocks in raster
// order (bw per row). act: per-block base-activity bucket 0..5. band: band of
// each zigzag position. Each coefficient's magnitude (0..14, 15 = escape) is
// coded with an adaptive model; the escape remainder is Exp-Golomb in raw
// bits, the sign a raw bit.
//   scheme 0 (GSR2): band x activity x nonzeros so far in the block (0,1,2+)
//                    x |same coefficient| in left + upper blocks (0,1,2+)
//   scheme 1 (GSR3): band x activity x bucket(t), t = |(u-1,v)| + |(u,v-1)|
//                    + |(u-1,v-1)| in this block + |same coefficient| in the
//                    left and upper blocks; buckets 0,1,2,3,4-5,6-8,9+
//   scheme 2 (GSR4): GSR3, but each block's DC level is coded as the
//                    difference from a MED (LOCO-I) prediction from the left,
//                    upper and upper-left DC levels (first row: left, first
//                    column: upper); its context uses the neighbours'
//                    differences instead of their levels
namespace {
constexpr int RC_ALPHA = 16;
inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }

struct RcTables {
    int nb[64][3];   // zigzag positions of the in-block neighbours (-1 = none)
    RcTables(const int32_t* zz) {
        int pos[8][8];
        for (int k = 0; k < 64; ++k) pos[zz[k] / 8][zz[k] % 8] = k;
        for (int k = 0; k < 64; ++k) {
            int u = zz[k] % 8, v = zz[k] / 8, j = 0;
            const int d[3][2] = {{1, 0}, {0, 1}, {1, 1}};
            for (auto& dd : d) nb[k][j++] = (u - dd[0] >= 0 && v - dd[1] >= 0) ? pos[v - dd[1]][u - dd[0]] : -1;
        }
    }
};
inline int bucket7(int64_t t) { return t <= 3 ? int(t) : t <= 5 ? 4 : t <= 8 ? 5 : 6; }

// One template drives both directions so encoder and decoder use the same contexts.
// code(model, value, offset): value is the symbol to code (encoder) or decoded
// (decoder); offset is the prediction it is relative to (0 except the GSR4 DC).
inline int64_t med(int64_t l, int64_t u, int64_t ul) {
    int64_t lo = l < u ? l : u, hi = l < u ? u : l;
    return ul >= hi ? lo : ul <= lo ? hi : l + u - ul;
}
template <class Code>
void rc_walk(int scheme, int64_t* q, int64_t nb, int64_t bw, const int32_t* act, const int32_t* band,
             const int32_t* zz, Code code) {
    const int nctx = scheme == 0 ? 4 * 6 * 3 * 3 : 4 * 6 * 7;
    std::vector<Model> m;
    m.reserve(size_t(nctx));
    for (int i = 0; i < nctx; ++i) m.emplace_back(RC_ALPHA);
    std::vector<int64_t> dres(scheme == 2 ? size_t(nb) : 0);   // GSR4: coded DC differences
    RcTables t(zz);
    for (int64_t b = 0; b < nb; ++b) {
        int64_t* blk = q + b * 64;
        const bool hl = b % bw != 0, hu = b >= bw;
        int nz = 0;
        for (int k = 0; k < 64; ++k) {
            if (scheme == 2 && k == 0) {
                int64_t pred = hl && hu ? med(q[(b - 1) * 64], q[(b - bw) * 64], q[(b - bw - 1) * 64])
                             : hl ? q[(b - 1) * 64] : hu ? q[(b - bw) * 64] : 0;
                int64_t s = (hl ? iabs(dres[size_t(b - 1)]) : 0) + (hu ? iabs(dres[size_t(b - bw)]) : 0);
                int64_t d = blk[0] - pred;
                code(m[size_t((band[0] * 6 + act[b]) * 7 + bucket7(s))], d, pred);
                blk[0] = d + pred;
                dres[size_t(b)] = d;
                if (blk[0]) ++nz;
                continue;
            }
            int64_t nbr = (hl ? iabs(q[(b - 1) * 64 + k]) : 0) + (hu ? iabs(q[(b - bw) * 64 + k]) : 0);
            int ctx;
            if (scheme == 0) {
                ctx = ((band[k] * 6 + act[b]) * 3 + (nz < 2 ? nz : 2)) * 3 + int(nbr < 2 ? nbr : 2);
            } else {
                int64_t s = nbr;
                for (int j = 0; j < 3; ++j)
                    if (t.nb[k][j] >= 0) s += iabs(blk[t.nb[k][j]]);
                ctx = (band[k] * 6 + act[b]) * 7 + bucket7(s);
            }
            code(m[size_t(ctx)], blk[k], int64_t(0));
            if (blk[k]) ++nz;
        }
    }
}
}

extern "C" {
__declspec(dllexport) void rc_put2(void* e, int scheme, const int64_t* q, int64_t nb, int64_t bw, const int32_t* act,
                                   const int32_t* band, const int32_t* zz) {
    Enc* p = static_cast<Enc*>(e);
    rc_walk(scheme, const_cast<int64_t*>(q), nb, bw, act, band, zz, [p](Model& m, int64_t& v, int64_t) {
        int64_t a = iabs(v);
        p->sym(m, a < 15 ? a : 15);
        if (a >= 15) {          // Exp-Golomb of a - 15
            uint64_t x = uint64_t(a - 15) + 1;
            int n = 0;
            while ((x >> (n + 1)) != 0) ++n;
            p->raw(0, n);
            p->raw(x, n + 1);
        }
        if (a) p->raw(v < 0 ? 1 : 0, 1);
    });
}
__declspec(dllexport) void rc_get2(void* d, int scheme, int64_t* q, int64_t nb, int64_t bw, const int32_t* act,
                                   const int32_t* band, const int32_t* zz) {
    Dec* p = static_cast<Dec*>(d);
    std::memset(q, 0, size_t(nb) * 64 * sizeof(int64_t));
    rc_walk(scheme, q, nb, bw, act, band, zz, [p](Model& m, int64_t& v, int64_t) {
        int64_t a = p->sym(m);
        if (a == 15) {
            int n = 0;
            while (p->raw(1) == 0) ++n;
            uint64_t x = (1ull << n) | (n ? p->raw(n) : 0);
            a = 15 + int64_t(x) - 1;
        }
        v = (a && p->raw(1)) ? -a : a;
    });
}
}

// ---- rate-distortion quantisation for rc_put2 (encoder only) ----------------
// x: coefficients / step (zigzag order, raster blocks). For each coefficient,
// in coding order, choose between r = round-to-nearest |x| and r - 1 (toward
// zero) by distortion (|x| - level)^2 + lam * bits, where bits come from the
// live adaptive model of its context (plus sign and escape bits). The chosen
// levels are written to q_out and coded, so the decoder is unchanged.
namespace {
inline double sym_bits(const Model& m, int64_t s) {
    double f = double(m.prefix(s + 1) - m.prefix(s));
    return -std::log2(f / double(m.total));
}
inline double level_bits(const Model& m, int64_t a) {
    double b = sym_bits(m, a < 15 ? a : 15) + (a ? 1.0 : 0.0);
    if (a >= 15) {
        uint64_t x = uint64_t(a - 15) + 1;
        int n = 0;
        while ((x >> (n + 1)) != 0) ++n;
        b += 2 * n + 1;
    }
    return b;
}
}

extern "C" __declspec(dllexport) void rc_put2_rdo(void* e, int scheme, const double* x, int64_t* q, int64_t nb, int64_t bw,
                                                  const int32_t* act, const int32_t* band, const int32_t* zz, double lam) {
    Enc* p = static_cast<Enc*>(e);
    int64_t k = 0;   // running coefficient index (rc_walk visits blocks and positions in order)
    rc_walk(scheme, q, nb, bw, act, band, zz, [&](Model& m, int64_t& v, int64_t off) {
        double xv = x[k] - double(off);   // GSR4 DC: the level is coded relative to its prediction
        double ax = std::fabs(xv);
        int64_t r = int64_t(std::floor(ax + 0.5));
        int64_t best = r;
        if (r > 0) {
            double c0 = (ax - double(r)) * (ax - double(r)) + lam * level_bits(m, r);
            double c1 = (ax - double(r - 1)) * (ax - double(r - 1)) + lam * level_bits(m, r - 1);
            if (c1 < c0) best = r - 1;
        }
        v = xv < 0 ? -best : best;
        ++k;
        int64_t a = best;
        p->sym(m, a < 15 ? a : 15);
        if (a >= 15) {
            uint64_t xx = uint64_t(a - 15) + 1;
            int n = 0;
            while ((xx >> (n + 1)) != 0) ++n;
            p->raw(0, n);
            p->raw(xx, n + 1);
        }
        if (a) p->raw(v < 0 ? 1 : 0, 1);
    });
}
