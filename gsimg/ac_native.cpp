// Native twin of gsimg/ac.py: same adaptive arithmetic coder, bit for bit.
// Build (GCC, WinLibs):  g++ -O2 -shared -static -o gsimg/ac_native.dll gsimg/ac_native.cpp
// ac.py loads it through ctypes when present and falls back to Python otherwise.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>

#include "../gsq_cpp/mix.hpp"   // GSR9 / GSRA coefficient coder (shared with the C++ decoder)
#include "../gsq_cpp/pal.hpp"   // GSP1 colour-index coder (shared with the C++ decoder)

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

// ---- GSR5 / GSR6: 8x8, 16x16 and 32x32 transforms (quadtree per 32x32 area) ----
// sizes: leaf size (8, 16 or 32) of every 8x8 cell, bh x bw cells, a valid
// quadtree on each 32x32 area. Leaves are coded area by area (raster) and in
// Z order inside an area; q holds each leaf's n*n coefficients in its zigzag
// order (key (u+v)*n*n + v), in that order. Contexts: size x band x activity
// (max of the leaf's cells) x bucket7(in-block neighbours + the same
// coefficient of the left/upper leaf when it has the same size). GSR6: the DC
// level is predicted (MED) from the left, upper and upper-left cells' DC in
// 32x32 units (level * 32 / n) and coded as the difference.
namespace {
struct Rc5Size {
    int n;
    std::vector<int> band;
    std::vector<std::array<int, 3>> nb;
    explicit Rc5Size(int n_) : n(n_), band(size_t(n_ * n_)), nb(size_t(n_ * n_)) {
        std::vector<int> zz(size_t(n * n));
        for (int i = 0; i < n * n; ++i) zz[size_t(i)] = i;
        std::stable_sort(zz.begin(), zz.end(), [&](int a, int b) {
            return ((a % n + a / n) * n * n + a / n) < ((b % n + b / n) * n * n + b / n);
        });
        std::vector<int> pos(size_t(n * n));
        for (int k = 0; k < n * n; ++k) pos[size_t(zz[size_t(k)])] = k;
        for (int k = 0; k < n * n; ++k) {
            int u = zz[size_t(k)] % n, v = zz[size_t(k)] / n, s = (u + v) * 8;
            band[size_t(k)] = s == 0 ? 0 : s <= 2 * n ? 1 : s <= 6 * n ? 2 : 3;
            const int d[3][2] = {{1, 0}, {0, 1}, {1, 1}};
            for (int j = 0; j < 3; ++j)
                nb[size_t(k)][size_t(j)] = (u - d[j][0] >= 0 && v - d[j][1] >= 0) ? pos[size_t((v - d[j][1]) * n + u - d[j][0])] : -1;
        }
    }
};
const Rc5Size& rc5_size(int i) {
    static const Rc5Size s8(8), s16(16), s32(32);
    return i == 0 ? s8 : i == 1 ? s16 : s32;
}
inline int64_t rdiv(int64_t a, int64_t d) { return a >= 0 ? (a + d / 2) / d : -((-a + d / 2) / d); }

// Causal activity (amode 1/2, GSR7/GSR8): instead of the base's activity,
// 2 buckets (< 3 or not) of the mean AC magnitude (per 8x8 cell,
// sum|AC| * 64 / n^2) of the cells along the leaf's left and upper edges, same
// channel; amode 2 also averages in the luma magnitude of the leaf's own cells
// (lmag, for chroma). mag (out, per cell) receives this channel's magnitudes.
// More buckets dilute the models: 6 buckets were +0.2..+1.6% on kodim05.
inline int bucket_act(int64_t t) { return t < 3 ? 0 : 1; }

template <class Code>
void rc5_walk(int dcpred, int64_t* q, const int32_t* sizes, int64_t bh, int64_t bw, const int32_t* act, Code code,
              int amode = 0, int32_t* mag = nullptr, const int32_t* lmag = nullptr) {
    std::vector<Model> m;
    m.reserve(3 * 4 * 6 * 7);
    for (int i = 0; i < 3 * 4 * 6 * 7; ++i) m.emplace_back(RC_ALPHA);
    const size_t nc = size_t(bh * bw);
    std::vector<int64_t> start(nc, 0), map32(nc, 0), dres(nc, 0);
    std::vector<int32_t> own(nc, 0);
    if (!mag) mag = own.data();
    int64_t pos = 0;
    auto leaf = [&](int64_t cy, int64_t cx, int n) {
        const int si = n == 8 ? 0 : n == 16 ? 1 : 2;
        const Rc5Size& T = rc5_size(si);
        const int64_t c = n / 8, cell = cy * bw + cx;
        int a = 0;
        if (amode == 0) {
            for (int64_t y = 0; y < c; ++y)
                for (int64_t x = 0; x < c; ++x) a = std::max(a, int(act[(cy + y) * bw + cx + x]));
        } else {
            int64_t s = 0, k = 0;
            if (cx > 0) for (int64_t y = 0; y < c; ++y, ++k) s += mag[(cy + y) * bw + cx - 1];
            if (cy > 0) for (int64_t x = 0; x < c; ++x, ++k) s += mag[(cy - 1) * bw + cx + x];
            if (amode == 2 && lmag) {
                int64_t l = 0;
                for (int64_t y = 0; y < c; ++y)
                    for (int64_t x = 0; x < c; ++x) l += lmag[(cy + y) * bw + cx + x];
                l /= c * c;
                a = bucket_act(k ? ((s + k / 2) / k + l + 1) / 2 : l);
            } else {
                a = bucket_act(k ? (s + k / 2) / k : 0);
            }
        }
        const bool hl = cx > 0, hu = cy > 0;
        const bool sl = hl && sizes[cell - 1] == n, su = hu && sizes[cell - bw] == n;
        int64_t* blk = q + pos;
        const int64_t* lq = sl ? q + start[size_t(cell - 1)] : nullptr;
        const int64_t* uq = su ? q + start[size_t(cell - bw)] : nullptr;
        for (int k = 0; k < n * n; ++k) {
            if (dcpred && k == 0) {
                int64_t p32 = hl && hu ? med(map32[size_t(cell - 1)], map32[size_t(cell - bw)], map32[size_t(cell - bw - 1)])
                            : hl ? map32[size_t(cell - 1)] : hu ? map32[size_t(cell - bw)] : 0;
                int64_t pred = rdiv(p32, 32 / n);
                int64_t s = (hl ? iabs(dres[size_t(cell - 1)]) : 0) + (hu ? iabs(dres[size_t(cell - bw)]) : 0);
                int64_t d = blk[0] - pred;
                code(m[size_t(((si * 4 + T.band[0]) * 6 + a) * 7 + bucket7(s))], d, pred);
                blk[0] = d + pred;
                for (int64_t y = 0; y < c; ++y)
                    for (int64_t x = 0; x < c; ++x) {
                        dres[size_t(cell + y * bw + x)] = d;
                        map32[size_t(cell + y * bw + x)] = blk[0] * (32 / n);
                    }
                continue;
            }
            int64_t s = (lq ? iabs(lq[k]) : 0) + (uq ? iabs(uq[k]) : 0);
            for (int j = 0; j < 3; ++j)
                if (T.nb[size_t(k)][size_t(j)] >= 0) s += iabs(blk[T.nb[size_t(k)][size_t(j)]]);
            code(m[size_t(((si * 4 + T.band[size_t(k)]) * 6 + a) * 7 + bucket7(s))], blk[k], int64_t(0));
        }
        int64_t sa = 0;
        for (int k = 1; k < n * n; ++k) sa += iabs(blk[k]);
        const int32_t cm = int32_t(std::min<int64_t>(sa * 64 / (int64_t(n) * n), 1 << 30));
        for (int64_t y = 0; y < c; ++y)
            for (int64_t x = 0; x < c; ++x) {
                start[size_t(cell + y * bw + x)] = pos;
                mag[cell + y * bw + x] = cm;
            }
        pos += int64_t(n) * n;
    };
    for (int64_t ay = 0; ay < bh; ay += 4)
        for (int64_t ax = 0; ax < bw; ax += 4) {
            if (sizes[ay * bw + ax] == 32) { leaf(ay, ax, 32); continue; }
            for (int qd = 0; qd < 4; ++qd) {
                int64_t y = ay + (qd / 2) * 2, x = ax + (qd % 2) * 2;
                if (sizes[y * bw + x] == 16) { leaf(y, x, 16); continue; }
                for (int e = 0; e < 4; ++e) leaf(y + e / 2, x + e % 2, 8);
            }
        }
}

// The partition: per area "split 32" and per quadrant "split 16", binary
// models by how many of the left/upper neighbours are split at that level.
template <class Bit>
void rc5_part_walk(int32_t* sizes, int64_t bh, int64_t bw, bool decode, Bit bit) {
    std::vector<Model> m;
    for (int i = 0; i < 6; ++i) m.emplace_back(2);
    for (int64_t ay = 0; ay < bh; ay += 4)
        for (int64_t ax = 0; ax < bw; ax += 4) {
            int64_t cell = ay * bw + ax;
            int ctx = (ax > 0 && sizes[cell - 1] != 32) + (ay > 0 && sizes[cell - bw] != 32);
            int64_t b = sizes[cell] != 32;
            bit(m[size_t(ctx)], b);
            if (!b) {
                if (decode)
                    for (int64_t y = 0; y < 4; ++y)
                        for (int64_t x = 0; x < 4; ++x) sizes[cell + y * bw + x] = 32;
                continue;
            }
            for (int qd = 0; qd < 4; ++qd) {
                int64_t y = ay + (qd / 2) * 2, x = ax + (qd % 2) * 2, c = y * bw + x;
                int ctx2 = 3 + (x > 0 && sizes[c - 1] == 8) + (y > 0 && sizes[c - bw] == 8);
                int64_t b2 = sizes[c] == 8;
                bit(m[size_t(ctx2)], b2);
                if (decode)
                    for (int64_t yy = 0; yy < 2; ++yy)
                        for (int64_t xx = 0; xx < 2; ++xx) sizes[c + yy * bw + xx] = b2 ? 8 : 16;
            }
        }
}

inline void put_level(Enc* p, Model& m, int64_t v) {
    int64_t a = iabs(v);
    p->sym(m, a < 15 ? a : 15);
    if (a >= 15) {
        uint64_t x = uint64_t(a - 15) + 1;
        int n = 0;
        while ((x >> (n + 1)) != 0) ++n;
        p->raw(0, n);
        p->raw(x, n + 1);
    }
    if (a) p->raw(v < 0 ? 1 : 0, 1);
}
}

extern "C" {
__declspec(dllexport) void rc5_part_put(void* e, const int32_t* sizes, int64_t bh, int64_t bw) {
    Enc* p = static_cast<Enc*>(e);
    rc5_part_walk(const_cast<int32_t*>(sizes), bh, bw, false, [p](Model& m, int64_t& b) { p->sym(m, b); });
}
__declspec(dllexport) void rc5_part_get(void* d, int32_t* sizes, int64_t bh, int64_t bw) {
    Dec* p = static_cast<Dec*>(d);
    std::memset(sizes, 0, size_t(bh * bw) * sizeof(int32_t));
    rc5_part_walk(sizes, bh, bw, true, [p](Model& m, int64_t& b) { b = p->sym(m); });
}
__declspec(dllexport) void rc5_put_x(void* e, int dcpred, const int64_t* q, const int32_t* sizes, int64_t bh, int64_t bw,
                                     const int32_t* act, int amode, int32_t* mag, const int32_t* lmag) {
    Enc* p = static_cast<Enc*>(e);
    rc5_walk(dcpred, const_cast<int64_t*>(q), sizes, bh, bw, act, [p](Model& m, int64_t& v, int64_t) { put_level(p, m, v); },
             amode, mag, lmag);
}
__declspec(dllexport) void rc5_put(void* e, int dcpred, const int64_t* q, const int32_t* sizes, int64_t bh, int64_t bw,
                                   const int32_t* act) {
    rc5_put_x(e, dcpred, q, sizes, bh, bw, act, 0, nullptr, nullptr);
}
__declspec(dllexport) void rc5_get_x(void* d, int dcpred, int64_t* q, const int32_t* sizes, int64_t bh, int64_t bw,
                                     const int32_t* act, int amode, int32_t* mag, const int32_t* lmag) {
    Dec* p = static_cast<Dec*>(d);
    std::memset(q, 0, size_t(bh * bw) * 64 * sizeof(int64_t));
    rc5_walk(dcpred, q, sizes, bh, bw, act, [p](Model& m, int64_t& v, int64_t) {
        int64_t a = p->sym(m);
        if (a == 15) {
            int n = 0;
            while (p->raw(1) == 0) ++n;
            uint64_t x = (1ull << n) | (n ? p->raw(n) : 0);
            a = 15 + int64_t(x) - 1;
        }
        v = (a && p->raw(1)) ? -a : a;
    }, amode, mag, lmag);
}
__declspec(dllexport) void rc5_get(void* d, int dcpred, int64_t* q, const int32_t* sizes, int64_t bh, int64_t bw,
                                   const int32_t* act) {
    rc5_get_x(d, dcpred, q, sizes, bh, bw, act, 0, nullptr, nullptr);
}
__declspec(dllexport) void rc5_put_rdo_x(void* e, int dcpred, const double* x, int64_t* q, const int32_t* sizes, int64_t bh,
                                         int64_t bw, const int32_t* act, double lam, int amode, int32_t* mag,
                                         const int32_t* lmag);
__declspec(dllexport) void rc5_put_rdo(void* e, int dcpred, const double* x, int64_t* q, const int32_t* sizes, int64_t bh,
                                       int64_t bw, const int32_t* act, double lam) {
    rc5_put_rdo_x(e, dcpred, x, q, sizes, bh, bw, act, lam, 0, nullptr, nullptr);
}
__declspec(dllexport) void rc5_put_rdo_x(void* e, int dcpred, const double* x, int64_t* q, const int32_t* sizes, int64_t bh,
                                         int64_t bw, const int32_t* act, double lam, int amode, int32_t* mag,
                                         const int32_t* lmag) {
    Enc* p = static_cast<Enc*>(e);
    int64_t k = 0;
    rc5_walk(dcpred, q, sizes, bh, bw, act, [&](Model& m, int64_t& v, int64_t off) {
        double xv = x[k++] - double(off);
        double ax = std::fabs(xv);
        int64_t r = int64_t(std::floor(ax + 0.5)), best = r;
        if (r > 0) {
            double c0 = (ax - double(r)) * (ax - double(r)) + lam * level_bits(m, r);
            double c1 = (ax - double(r - 1)) * (ax - double(r - 1)) + lam * level_bits(m, r - 1);
            if (c1 < c0) best = r - 1;
        }
        v = xv < 0 ? -best : best;
        put_level(p, m, v);
    }, amode, mag, lmag);
}
}

// ---- GSR9 / GSRA: binarised levels with logistic mixing (gsq_cpp/mix.hpp) ----
// One call per channel; q is in/out (coding order). qy / qco: the luma / Co
// levels already coded (nullptr for luma / for Co). mag (out) / lmag as rc5_*.
namespace {
struct EncIO {
    Enc* e;
    static constexpr bool DEC = false;
    int bit(int p1, int y) {
        if (y) e->code(0, uint64_t(p1), 4096);
        else e->code(uint64_t(p1), 4096, 4096);
        return y;
    }
    uint64_t raw(uint64_t v, int k) { e->raw(v, k); return v; }
};
struct DecIO {
    Dec* d;
    static constexpr bool DEC = true;
    int bit(int p1, int) {
        const int y = d->value(4096) < uint64_t(p1) ? 1 : 0;
        if (y) d->narrow(0, uint64_t(p1), 4096);
        else d->narrow(uint64_t(p1), 4096, 4096);
        return y;
    }
    uint64_t raw(uint64_t, int k) { return d->raw(k); }
};
}

extern "C" {
__declspec(dllexport) void rc9_put(void* e, int dcpred, int ch, int64_t* q, const int64_t* qy, const int64_t* qco,
                                   const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag, const int32_t* lmag) {
    EncIO io{static_cast<Enc*>(e)};
    gsmix::Model M;
    std::vector<int64_t> src(q, q + bh * bw * 64);
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [&](const gsmix::Feat&, int64_t idx, int64_t off) { return src[size_t(idx)] - off; });
}
__declspec(dllexport) void rc9_get(void* d, int dcpred, int ch, int64_t* q, const int64_t* qy, const int64_t* qco,
                                   const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag, const int32_t* lmag) {
    DecIO io{static_cast<Dec*>(d)};
    gsmix::Model M;
    std::memset(q, 0, size_t(bh * bw) * 64 * sizeof(int64_t));
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [](const gsmix::Feat&, int64_t, int64_t) { return int64_t(0); });
}
// Rate-distortion quantisation: x = coefficients / step (coding order); for
// each level choose round(|x|) or one less by (|x| - level)^2 + lam * bits,
// bits estimated from the live mixing model. Chosen levels go to q.
__declspec(dllexport) void rc9_put_rdo(void* e, int dcpred, int ch, const double* x, int64_t* q, const int64_t* qy,
                                       const int64_t* qco, const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag,
                                       const int32_t* lmag, double lam) {
    EncIO io{static_cast<Enc*>(e)};
    gsmix::Model M;
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [&](const gsmix::Feat& f, int64_t idx, int64_t off) -> int64_t {
                    const double xv = x[idx] - double(off), ax = std::fabs(xv);
                    const int64_t r = int64_t(std::floor(ax + 0.5));
                    int64_t best = r;
                    if (r > 0) {
                        double cr, cr1;
                        gsmix::level_costs(M, f, r, xv < 0, cr, cr1);
                        const double c0 = (ax - double(r)) * (ax - double(r)) + lam * cr;
                        const double c1 = (ax - double(r - 1)) * (ax - double(r - 1)) + lam * cr1;
                        if (c1 < c0) best = r - 1;
                    }
                    return xv < 0 ? -best : best;
                });
}
}

// ---- GSRB / GSRC: as GSR9 / GSRA with 4x4 leaves (cell size cs = 4) ----
extern "C" {
__declspec(dllexport) void rcB_part_put(void* e, const int32_t* sizes, int64_t bh, int64_t bw, int cs) {
    EncIO io{static_cast<Enc*>(e)};
    gsmix::part_walk(io, const_cast<int32_t*>(sizes), bh, bw, cs);
}
__declspec(dllexport) void rcB_part_get(void* d, int32_t* sizes, int64_t bh, int64_t bw, int cs) {
    DecIO io{static_cast<Dec*>(d)};
    std::memset(sizes, 0, size_t(bh * bw) * sizeof(int32_t));
    gsmix::part_walk(io, sizes, bh, bw, cs);
}
__declspec(dllexport) void rcB_get(void* d, int dcpred, int ch, int64_t* q, const int64_t* qy, const int64_t* qco,
                                   const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag, const int32_t* lmag, int cs) {
    DecIO io{static_cast<Dec*>(d)};
    gsmix::Model M;
    std::memset(q, 0, size_t(bh * bw) * size_t(cs * cs) * sizeof(int64_t));
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [](const gsmix::Feat&, int64_t, int64_t) { return int64_t(0); }, cs);
}
__declspec(dllexport) void rcB_put_rdo(void* e, int dcpred, int ch, const double* x, int64_t* q, const int64_t* qy,
                                       const int64_t* qco, const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag,
                                       const int32_t* lmag, double lam, int cs) {
    EncIO io{static_cast<Enc*>(e)};
    gsmix::Model M;
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [&](const gsmix::Feat& f, int64_t idx, int64_t off) -> int64_t {
                    const double xv = x[idx] - double(off), ax = std::fabs(xv);
                    const int64_t r = int64_t(std::floor(ax + 0.5));
                    int64_t best = r;
                    if (r > 0) {
                        double cr, cr1;
                        gsmix::level_costs(M, f, r, xv < 0, cr, cr1);
                        const double c0 = (ax - double(r)) * (ax - double(r)) + lam * cr;
                        const double c1 = (ax - double(r - 1)) * (ax - double(r - 1)) + lam * cr1;
                        if (c1 < c0) best = r - 1;
                    }
                    return xv < 0 ? -best : best;
                }, cs);
}
}

// ---- GSP1: colour-index coder (gsq_cpp/pal.hpp) ----
extern "C" {
// rgb: H x W x 3 picture in, the decoded picture out. Returns the number of colours.
__declspec(dllexport) int64_t pal_put(void* e, int64_t H, int64_t W, uint8_t* rgb, int32_t* id, double lam, int ver,
                                        const uint8_t* skip, float* cost) {
    EncIO io{static_cast<Enc*>(e)};
    return gspal::walk(io, H, W, rgb, id, lam, ver, skip, cost);
}
__declspec(dllexport) int64_t pal_get(void* d, int64_t H, int64_t W, uint8_t* rgb, int32_t* id, int ver,
                                        const uint8_t* skip) {
    DecIO io{static_cast<Dec*>(d)};
    return gspal::walk(io, H, W, rgb, id, 0.0, ver, skip);
}
}

// ---- per-coefficient bit costs (encoder only, GSH1's tile choice) ----
extern "C" {
// As rcB_put_rdo; bits (out, coding order) gets the bits spent on each
// coefficient: everything coded between one level() call and the next.
__declspec(dllexport) void rcB_put_rdo_cost(void* e, int dcpred, int ch, const double* x, int64_t* q, const int64_t* qy,
                                            const int64_t* qco, const int32_t* sizes, int64_t bh, int64_t bw, int32_t* mag,
                                            const int32_t* lmag, double lam, int cs, double* bits) {
    EncIO base{static_cast<Enc*>(e)};
    gspal::Track<EncIO> io{base};
    gsmix::Model M;
    int64_t last = -1;
    double mark = 0;
    gsmix::walk(M, io, dcpred, ch, q, qy, qco, sizes, bh, bw, mag, lmag,
                [&](const gsmix::Feat& f, int64_t idx, int64_t off) -> int64_t {
                    if (last >= 0) bits[last] += io.bits - mark;
                    last = idx;
                    mark = io.bits;
                    const double xv = x[idx] - double(off), ax = std::fabs(xv);
                    const int64_t r = int64_t(std::floor(ax + 0.5));
                    int64_t best = r;
                    if (r > 0) {
                        double cr, cr1;
                        gsmix::level_costs(M, f, r, xv < 0, cr, cr1);
                        const double c0 = (ax - double(r)) * (ax - double(r)) + lam * cr;
                        const double c1 = (ax - double(r - 1)) * (ax - double(r - 1)) + lam * cr1;
                        if (c1 < c0) best = r - 1;
                    }
                    return xv < 0 ? -best : best;
                }, cs);
    if (last >= 0) bits[last] += io.bits - mark;
}
}
