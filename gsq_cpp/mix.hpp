// mix.hpp - the GSR9 / GSRA coefficient coder (gsimg/tree.py amode 3), shared
// by the encoder (gsimg/ac_native.cpp) and the decoder (gsr.hpp), so both run
// the very same integer code.
//
// Each level is binarised: a > 0, a > 1, ... a > 14 (then Exp-Golomb of
// a - 15 in raw bits), then the sign. Every binary decision is coded with a
// probability that mixes (logistic mixing, as in PAQ-family coders) the
// predictions of 9 adaptive counters, each looked up under a different
// context, with two weight sets (selected by frequency band and by distance
// past the neighbours' last nonzero) averaged, then an APM stage. Contexts use what
// the decoder already has: the leaf size, frequency, in-block neighbours, the
// same coefficient in the left/upper leaves, the causal activity of GSR7/8,
// how far this frequency is past the last nonzero of the neighbours, the
// same frequency in a left/upper leaf of another size, and,
// for chroma, the same coefficient (and sign) in the luma leaf and, for Cg,
// in the Co leaf: Y, Co and Cg share the partition and the coding order.
// Signs mix 6 counters (neighbour, luma/Co and in-block signs). Everything is
// integer arithmetic; models start fresh for each channel.
// exp_mixcoder.py measured the design (ideal code lengths): -5.6% whole-file
// against GSR8 on 6 Kodak pictures.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gsmix {
inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
inline int capi(int64_t v, int c) { return int(v < c ? v : c); }
inline int bucket7(int64_t t) { return t <= 3 ? int(t) : t <= 5 ? 4 : t <= 8 ? 5 : 6; }
inline int64_t med(int64_t l, int64_t u, int64_t ul) {
    int64_t lo = l < u ? l : u, hi = l < u ? u : l;
    return ul >= hi ? lo : ul <= lo ? hi : l + u - ul;
}
inline int64_t rdiv(int64_t a, int64_t d) { return a >= 0 ? (a + d / 2) / d : -((-a + d / 2) / d); }

// squash(d) = 4096 / (1 + e^(-d/256)), d in [-2047, 2047]; stretch is its inverse.
inline int squash(int d) {
    static const int t[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
                              2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
    if (d > 2047) return 4095;
    if (d < -2047) return 1;
    const int w = d & 127;
    const int i = (d + 2048) >> 7;   // floor(d / 128) + 16
    return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
}
struct Tabs {
    int16_t st[4096];
    int32_t rate[256];
    Tabs() {
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            const int v = squash(x);
            for (int j = pi; j <= v; ++j) st[j] = int16_t(x);
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) st[j] = 2047;
        for (int n = 0; n < 256; ++n) rate[n] = int32_t(65536 * 2 / (2 * n + 3));
    }
};
inline const Tabs& tabs() { static const Tabs t; return t; }

constexpr int NIN = 9;          // magnitude inputs (signs use the first 6)
constexpr int LIMIT = 127;      // counter adaptation: rate 1 / (n + 1.5), n up to LIMIT
constexpr int LR = 25;          // mixer learning rate (w += err12 * st * LR >> 16)
constexpr int W0 = 13107;       // initial weight 0.2 (16.16)
constexpr int BIAS = 77;        // bias input 0.3 nats
constexpr int TBITS = 22;       // counter table: 2^22 entries
constexpr int MIX2 = 306;       // second magnitude weight sets start here
constexpr int NMIX_OLD = 288 + 18 + 1728;  // weight sets for 8/16/32 leaves: magnitude 288, sign 18, magnitude (second) 1728
constexpr int MIX4 = NMIX_OLD;             // 4x4 leaves (GSRB / GSRC): magnitude 96, sign 6, magnitude (second) 576
constexpr int NMIX = NMIX_OLD + 96 + 6 + 576;
constexpr int NAPM = 288 + 96;
inline int apm_of(int mix) { return mix < MIX4 ? mix : mix - MIX4 + 288; }

struct Model {
    std::vector<uint32_t> t;    // counter: p16 (probability of 1) | n << 16
    std::vector<std::array<int32_t, NIN + 1>> w;
    std::vector<uint16_t> apm;  // NAPM x 33
    Model() { reset(); }
    void reset() {
        t.assign(size_t(1) << TBITS, 32768u);
        w.assign(NMIX, {});
        for (auto& x : w) x.fill(W0);
        apm.assign(size_t(NAPM) * 33, 0);
        for (size_t i = 0; i < apm.size(); ++i) apm[i] = uint16_t(squash((int(i % 33) - 16) * 128) * 16);
    }
    static uint64_t hash(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return x;
    }
    // One binary prediction; state kept for update().
    struct Pred {
        uint32_t* c[NIN];
        int st[NIN + 1];
        int nin, mix, mix2, dot1, dot2, pm, ai, aw, p1;   // p1: 12-bit probability of a 1 (1..4095)
    };
    static int clampd(int64_t d) { return int(std::min<int64_t>(std::max<int64_t>(d, -2047), 2047)); }
    void predict(Pred& P, const uint64_t* ctx, int nin, int mix, int actx, int mix2 = -1) {
        const Tabs& T = tabs();
        P.nin = nin;
        P.mix = mix;
        P.mix2 = mix2;
        for (int i = 0; i < nin; ++i) {
            P.c[i] = &t[hash(ctx[i] * 0x9E3779B97F4A7C15ULL + uint64_t(i)) >> (64 - TBITS)];
            const int p12 = std::min(std::max(int(*P.c[i] & 0xffff) >> 4, 1), 4095);
            P.st[i] = T.st[p12];
        }
        P.st[nin] = BIAS;
        auto dotw = [&](int m) {
            const auto& ww = w[size_t(m)];
            int64_t d = int64_t(ww[size_t(NIN)]) * BIAS;
            for (int i = 0; i < nin; ++i) d += int64_t(ww[size_t(i)]) * P.st[i];
            return d >> 16;
        };
        const int64_t d1 = dotw(mix);
        P.dot1 = clampd(d1);
        int dot = P.dot1;
        if (mix2 >= 0) {
            const int64_t d2 = dotw(mix2);
            P.dot2 = clampd(d2);
            dot = clampd((d1 + d2) >> 1);
        }
        P.pm = squash(dot);
        if (actx >= 0) {
            const int x = dot + 2048;
            P.ai = actx * 33 + (x >> 7);
            P.aw = x & 127;
            const int pa = (int(apm[size_t(P.ai)]) * (128 - P.aw) + int(apm[size_t(P.ai) + 1]) * P.aw) >> 7;
            P.p1 = std::min(std::max(((P.pm << 4) + pa) >> 5, 1), 4095);
        } else {
            P.ai = -1;
            P.p1 = std::min(std::max(P.pm, 1), 4095);
        }
    }
    void update(const Pred& P, int y) {
        const Tabs& T = tabs();
        auto train = [&](int m, int dot) {
            const int err = (y << 12) - squash(dot);
            auto& ww = w[size_t(m)];
            auto upd = [&](int32_t& x, int st) {
                const int64_t v = int64_t(x) + ((int64_t(err) * st * LR) >> 16);
                x = int32_t(std::min<int64_t>(std::max<int64_t>(v, -(int64_t(1) << 24)), int64_t(1) << 24));
            };
            for (int i = 0; i < P.nin; ++i) upd(ww[size_t(i)], P.st[i]);
            upd(ww[size_t(NIN)], BIAS);
        };
        train(P.mix, P.dot1);
        if (P.mix2 >= 0) train(P.mix2, P.dot2);
        if (P.ai >= 0) {
            const int tgt = y ? 65535 : 0;
            uint16_t& a0 = apm[size_t(P.ai)];
            uint16_t& a1 = apm[size_t(P.ai) + 1];
            a0 = uint16_t(int(a0) + (((tgt - int(a0)) * (128 - P.aw)) >> 13));
            a1 = uint16_t(int(a1) + (((tgt - int(a1)) * P.aw) >> 13));
        }
        for (int i = 0; i < P.nin; ++i) {
            uint32_t& c = *P.c[i];
            int p = int(c & 0xffff), n = int(c >> 16);
            p += int((int64_t((y ? 65535 : 0) - p) * T.rate[n]) >> 16);
            if (n < LIMIT) ++n;
            c = uint32_t(p) | uint32_t(n) << 16;
        }
    }
};

// What the decoder knows when it reaches one coefficient.
struct Feat {
    int ch, si, k, u, v, band, dc, a, nz, rnb, rl;
    int sgl, sgu, sgy, sgc, sgil, sgiu;
    int64_t araw, s, sin, nbr, l1, u1, luma, co, nbx;
};

inline void mag_ctx(const Feat& f, int j, uint64_t* ctx, int& mix, int& mix2) {
    const int sx = f.si < 3 ? f.ch * 3 + f.si : 9 + f.ch;   // size 4 (si 3) after the 9 old classes
    const uint64_t base = uint64_t(sx) * 2 + uint64_t(f.dc);
    const int lb = f.luma < 0 ? 7 : capi(f.luma, 3) * 2 + (f.co < 0 ? 0 : capi(f.co, 1));
    const uint64_t diag = uint64_t(capi(f.u + f.v, 15));
    const uint64_t jc = uint64_t(j), j3 = uint64_t(capi(j, 3)), band = uint64_t(f.band);
    ctx[0] = ((((base * 16 + jc) * 4 + band) * 6 + uint64_t(f.a)) * 7 + uint64_t(bucket7(f.s))) * 8 + 0;
    ctx[1] = (((base * 16 + j3) * 16 + diag) * 8 + uint64_t(capi(f.sin, 7))) * 8 + 1;
    ctx[2] = ((((base * 16 + j3) * 8 + uint64_t(capi(f.u, 7))) * 8 + uint64_t(capi(f.v, 7))) * 4 + uint64_t(capi(f.nbr, 3))) * 8 + 2;
    ctx[3] = ((((base * 16 + j3) * 4 + band) * 8 + uint64_t(lb)) * 4 + uint64_t(capi(f.sin, 3))) * 8 + 3;
    ctx[4] = ((((base * 16 + j3) * 4 + band) * 16 + uint64_t(capi(f.araw, 15))) * 8 + uint64_t(capi(f.nz, 7))) * 8 + 4;
    ctx[5] = ((((base * 16 + j3) * 4 + uint64_t(capi(f.l1, 3))) * 4 + uint64_t(capi(f.u1, 3))) * 16 + diag) * 8 + 5;
    ctx[6] = ((((base * 16 + j3) * 4 + band) * 12 + uint64_t(f.rnb)) * 12 + uint64_t(f.rl)) * 8 + 6;
    ctx[7] = ((((base * 16 + j3) * 12 + uint64_t(f.rnb)) * 8 + uint64_t(capi(f.nz, 7))) * 4 + uint64_t(capi(f.nbr, 3))) * 8 + 8;
    ctx[8] = ((((base * 16 + j3) * 16 + diag) * 6 + uint64_t(capi(f.nbx, 5))) * 4 + uint64_t(capi(f.sin, 3))) * 8 + 7;
    if (f.si < 3) {
        mix = int(((f.ch * 3 + f.si) * 4 + int(j3)) * 4 + f.band) * 2 + f.dc;
        mix2 = MIX2 + (((f.ch * 3 + f.si) * 12 + f.rnb) * 4 + capi(f.nz, 3)) * 4 + int(j3);
    } else {
        mix = MIX4 + ((f.ch * 4 + int(j3)) * 4 + f.band) * 2 + f.dc;
        mix2 = MIX4 + 102 + ((f.ch * 12 + f.rnb) * 4 + capi(f.nz, 3)) * 4 + int(j3);
    }
}
inline void sign_ctx(const Feat& f, uint64_t* ctx, int& mix) {
    const uint64_t sb = 1000003 + uint64_t(f.si < 3 ? f.ch * 3 + f.si : 9 + f.ch) * 2 + uint64_t(f.dc);
    const uint64_t kk = uint64_t(f.si == 0 ? f.k : capi(f.u, 7) * 8 + capi(f.v, 7));
    const uint64_t diag = uint64_t(capi(f.u + f.v, 15));
    ctx[0] = (((sb * 64 + kk) * 3 + uint64_t(f.sgl)) * 3 + uint64_t(f.sgu)) * 16 + 0;
    ctx[1] = (((sb * 4 + uint64_t(f.band)) * 3 + uint64_t(f.sgy)) * 3 + uint64_t(f.sgc)) * 16 + 1;
    ctx[2] = (((sb * 64 + kk) * 3 + uint64_t(f.sgy)) * 3 + uint64_t(f.sgc)) * 16 + 2;
    ctx[3] = (((sb * 16 + diag) * 3 + uint64_t(f.sgil)) * 3 + uint64_t(f.sgiu)) * 16 + 3;
    ctx[4] = (((sb * 64 + kk) * 3 + uint64_t(f.sgil)) * 3 + uint64_t(f.sgiu)) * 16 + 4;
    ctx[5] = (sb * 64 + kk) * 16 + 5;
    mix = f.si < 3 ? 288 + (f.ch * 3 + f.si) * 2 + f.dc : MIX4 + 96 + f.ch * 2 + f.dc;
}

// -log2(p / 4096) for p = 1..4096 (encoder-side estimates only).
inline const std::vector<double>& cost_tab() {
    static std::vector<double> c = [] {
        std::vector<double> v(4097, 0.0);
        for (int p = 1; p <= 4096; ++p) v[size_t(p)] = -std::log2(double(p) / 4096.0);
        return v;
    }();
    return c;
}

// Estimated bits of magnitude r and of r - 1 (with sign) under the current
// model state (no update); for rate-distortion quantisation.
inline void level_costs(Model& M, const Feat& f, int64_t r, bool neg, double& cr, double& cr1) {
    const auto& L = cost_tab();
    uint64_t ctx[NIN];
    int mix, mix2;
    Model::Pred P;
    double pre = 0;   // bits of "a > j" for j < current
    cr = cr1 = 0;
    const int64_t top = std::min<int64_t>(r, 14);
    for (int j = 0; j <= top; ++j) {
        mag_ctx(f, j, ctx, mix, mix2);
        M.predict(P, ctx, NIN, mix, apm_of(mix), mix2);
        const double one = L[size_t(P.p1)], zero = L[size_t(4096 - P.p1)];
        if (j == r - 1) cr1 = pre + zero;
        if (j == r) cr = pre + zero;
        pre += one;
    }
    auto esc = [](int64_t a) {
        uint64_t x = uint64_t(a - 15) + 1;
        int n = 0;
        while ((x >> (n + 1)) != 0) ++n;
        return double(2 * n + 1);
    };
    if (r >= 15) cr = pre + esc(r);
    if (r - 1 >= 15) cr1 = pre + esc(r - 1);
    sign_ctx(f, ctx, mix);
    M.predict(P, ctx, 6, mix, -1);
    const double sb = neg ? L[size_t(P.p1)] : L[size_t(4096 - P.p1)];
    cr += sb;
    if (r - 1 > 0) cr1 += sb;
}

// Code (encoder) or decode (decoder) one level v through IO:
//   int io.bit(int p1, int y)          codes y / returns the decoded bit
//   uint64_t io.raw(uint64_t v, int k) codes k raw bits / returns them
template <class IO>
int64_t code_level(Model& M, IO& io, const Feat& f, int64_t v) {
    uint64_t ctx[NIN];
    int mix, mix2;
    Model::Pred P;
    const int64_t a_in = iabs(v);
    int64_t a = 0;
    for (int j = 0; j < 15; ++j) {
        mag_ctx(f, j, ctx, mix, mix2);
        M.predict(P, ctx, NIN, mix, apm_of(mix), mix2);
        const int y = io.bit(P.p1, IO::DEC ? 0 : int(a_in > j));
        M.update(P, y);
        if (!y) break;
        a = j + 1;
    }
    if (a == 15) {   // Exp-Golomb of a - 15
        if (IO::DEC) {
            int n = 0;
            while (io.raw(0, 1) == 0) ++n;
            const uint64_t x = (uint64_t(1) << n) | (n ? io.raw(0, n) : 0);
            a = 15 + int64_t(x) - 1;
        } else {
            const uint64_t x = uint64_t(a_in - 15) + 1;
            int n = 0;
            while ((x >> (n + 1)) != 0) ++n;
            io.raw(0, n);
            io.raw(x, n + 1);
            a = a_in;
        }
    }
    if (!a) return 0;
    sign_ctx(f, ctx, mix);
    M.predict(P, ctx, 6, mix, -1);
    const int neg = io.bit(P.p1, IO::DEC ? 0 : int(v < 0));
    M.update(P, neg);
    return neg ? -a : a;
}

struct SizeTab {
    int n;
    std::vector<int> band, u, v, zpos;   // zpos: zigzag index of (u, v) at v * n + u
    std::vector<std::array<int, 3>> nb;
    explicit SizeTab(int n_) : n(n_), band(size_t(n_ * n_)), u(size_t(n_ * n_)), v(size_t(n_ * n_)), nb(size_t(n_ * n_)) {
        std::vector<int> zz(size_t(n * n));
        for (int i = 0; i < n * n; ++i) zz[size_t(i)] = i;
        std::stable_sort(zz.begin(), zz.end(), [&](int a, int b) {
            return ((a % n + a / n) * n * n + a / n) < ((b % n + b / n) * n * n + b / n);
        });
        std::vector<int> pos(size_t(n * n));
        for (int k = 0; k < n * n; ++k) pos[size_t(zz[size_t(k)])] = k;
        zpos = pos;
        for (int k = 0; k < n * n; ++k) {
            const int uu = zz[size_t(k)] % n, vv = zz[size_t(k)] / n, s = (uu + vv) * 8;
            u[size_t(k)] = uu;
            v[size_t(k)] = vv;
            band[size_t(k)] = s == 0 ? 0 : s <= 2 * n ? 1 : s <= 6 * n ? 2 : 3;
            const int d[3][2] = {{1, 0}, {0, 1}, {1, 1}};
            for (int j = 0; j < 3; ++j)
                nb[size_t(k)][size_t(j)] = (uu - d[j][0] >= 0 && vv - d[j][1] >= 0) ? pos[size_t((vv - d[j][1]) * n + uu - d[j][0])] : -1;
        }
    }
};
inline const SizeTab& size_tab(int i) {
    static const SizeTab s8(8), s16(16), s32(32), s4(4);
    return i == 0 ? s8 : i == 1 ? s16 : i == 2 ? s32 : s4;
}
inline int size_index(int n) { return n == 8 ? 0 : n == 16 ? 1 : n == 32 ? 2 : 3; }

// GSRB / GSRC partition: per node of 32, 16 and 8 pixels (depth first, Z
// order) one "split" bit, an adaptive bit under (level, how many of the
// left / upper neighbours are smaller than this node). cs: the smallest leaf
// (4); sizes per cs x cs cell, filled while decoding.
template <class IO>
void part_walk(IO& io, int32_t* sizes, int64_t bh, int64_t bw, int cs) {
    const Tabs& T = tabs();
    std::vector<uint32_t> m(9, 32768u);
    auto bit = [&](uint32_t& c, int y) {
        int p = int(c & 0xffff), n = int(c >> 16);
        const int p1 = std::min(std::max(p >> 4, 1), 4095);
        y = io.bit(p1, y);
        p += int((int64_t((y ? 65535 : 0) - p) * T.rate[n]) >> 16);
        if (n < 30) ++n;
        c = uint32_t(p) | uint32_t(n) << 16;
        return y;
    };
    auto fill = [&](int64_t y, int64_t x, int n) {
        for (int64_t yy = 0; yy < n / cs; ++yy)
            for (int64_t xx = 0; xx < n / cs; ++xx) sizes[(y + yy) * bw + x + xx] = n;
    };
    auto node = [&](auto&& self, int64_t y, int64_t x, int n, int lvl) -> void {
        if (n == cs) { if (IO::DEC) fill(y, x, n); return; }
        const int64_t cell = y * bw + x;
        const int ctx = lvl * 3 + (x > 0 && sizes[cell - 1] < n) + (y > 0 && sizes[cell - bw] < n);
        const int split = bit(m[size_t(ctx)], IO::DEC ? 0 : int(sizes[cell] < n));
        if (!split) { if (IO::DEC) fill(y, x, n); return; }
        const int64_t h = n / 2 / cs;
        for (int qd = 0; qd < 4; ++qd) self(self, y + (qd / 2) * h, x + (qd % 2) * h, n / 2, lvl + 1);
    };
    const int64_t a = 32 / cs;
    for (int64_t ay = 0; ay < bh; ay += a)
        for (int64_t ax = 0; ax < bw; ax += a) node(node, ay, ax, 32, 0);
}

// One channel, leaf by leaf in the GSR5..GSR8 order (gsimg/tree.leaves).
// q: this channel's levels in coding order (read by the encoder, written by
// both); qy / qco: the luma / Co levels (nullptr for luma / for Co). mag
// (out): per-cell AC magnitude; lmag: luma's (chroma only).
// LevelFn(Feat, idx, offset) -> the level to code (encoder; ignored by the decoder).
template <class IO, class LevelFn>
void walk(Model& M, IO& io, int dcpred, int ch, int64_t* q, const int64_t* qy, const int64_t* qco, const int32_t* sizes,
          int64_t bh, int64_t bw, int32_t* mag, const int32_t* lmag, LevelFn level, int cs = 8) {
    M.reset();
    const size_t nc = size_t(bh * bw);
    std::vector<int64_t> start(nc, 0), map32(nc, 0), dres(nc, 0);
    std::vector<int> ldiag(nc, -1);
    int64_t pos = 0;
    auto sg = [](int64_t x) { return x > 0 ? 1 : x < 0 ? 2 : 0; };
    auto rel = [](int d, int dd) {
        if (dd == -2) return 11;
        if (dd == -1) return 10;
        const int r = (d - dd) / 4 + 5;
        return r < 0 ? 0 : r > 9 ? 9 : r;
    };
    auto leaf = [&](int64_t cy, int64_t cx, int n) {
        const int si = size_index(n);
        const SizeTab& T = size_tab(si);
        const int64_t c = n / cs, cell = cy * bw + cx;
        int64_t s = 0, kk = 0, araw;
        if (cx > 0) for (int64_t y = 0; y < c; ++y, ++kk) s += mag[(cy + y) * bw + cx - 1];
        if (cy > 0) for (int64_t x = 0; x < c; ++x, ++kk) s += mag[(cy - 1) * bw + cx + x];
        if (lmag) {
            int64_t l = 0;
            for (int64_t y = 0; y < c; ++y)
                for (int64_t x = 0; x < c; ++x) l += lmag[(cy + y) * bw + cx + x];
            l /= c * c;
            araw = kk ? ((s + kk / 2) / kk + l + 1) / 2 : l;
        } else {
            araw = kk ? (s + kk / 2) / kk : 0;
        }
        Feat f{};
        f.ch = ch; f.si = si; f.a = araw < 3 ? 0 : 1; f.araw = araw;
        const bool hl = cx > 0, hu = cy > 0;
        const bool sl = hl && sizes[cell - 1] == n, su = hu && sizes[cell - bw] == n;
        int64_t* blk = q + pos;
        const int64_t* lq = sl ? q + start[size_t(cell - 1)] : nullptr;
        const int64_t* uq = su ? q + start[size_t(cell - bw)] : nullptr;
        int dnb = -1;
        if (hl) dnb = std::max(dnb, ldiag[size_t(cell - 1)]);
        if (hu) dnb = std::max(dnb, ldiag[size_t(cell - bw)]);
        if (!hl && !hu) dnb = -2;
        int dl = -2;
        if (qy) {
            dl = -1;
            for (int k = 0; k < n * n; ++k)
                if (qy[pos + k]) dl = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n;
        }
        int nz = 0;
        for (int k = 0; k < n * n; ++k) {
            const int d32 = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n;
            f.rnb = rel(d32, dnb); f.rl = rel(d32, dl);
            f.k = k; f.u = T.u[size_t(k)]; f.v = T.v[size_t(k)]; f.band = T.band[size_t(k)]; f.nz = nz;
            f.luma = qy ? iabs(qy[pos + k]) : -1;
            f.co = qco ? iabs(qco[pos + k]) : -1;
            f.sgy = qy ? sg(qy[pos + k]) : 0;
            f.sgc = qco ? sg(qco[pos + k]) : 0;
            f.sgl = lq ? sg(lq[k]) : 0;
            f.sgu = uq ? sg(uq[k]) : 0;
            f.sgil = T.nb[size_t(k)][0] >= 0 ? sg(blk[T.nb[size_t(k)][0]]) : 0;
            f.sgiu = T.nb[size_t(k)][1] >= 0 ? sg(blk[T.nb[size_t(k)][1]]) : 0;
            if (dcpred && k == 0) {
                const int64_t p32 = hl && hu ? med(map32[size_t(cell - 1)], map32[size_t(cell - bw)], map32[size_t(cell - bw - 1)])
                                  : hl ? map32[size_t(cell - 1)] : hu ? map32[size_t(cell - bw)] : 0;
                const int64_t pred = rdiv(p32, 32 / n);
                f.s = (hl ? iabs(dres[size_t(cell - 1)]) : 0) + (hu ? iabs(dres[size_t(cell - bw)]) : 0);
                f.sin = f.s; f.nbr = f.s;
                f.l1 = hl ? iabs(dres[size_t(cell - 1)]) : 0;
                f.u1 = hu ? iabs(dres[size_t(cell - bw)]) : 0;
                f.dc = 1;
                f.sgl = hl ? sg(dres[size_t(cell - 1)]) : 0;
                f.sgu = hu ? sg(dres[size_t(cell - bw)]) : 0;
                f.sgil = f.sgiu = 0;
                f.nbx = 0;
                const int64_t d = code_level(M, io, f, level(f, pos, pred));
                blk[0] = d + pred;
                for (int64_t y = 0; y < c; ++y)
                    for (int64_t x = 0; x < c; ++x) {
                        dres[size_t(cell + y * bw + x)] = d;
                        map32[size_t(cell + y * bw + x)] = blk[0] * (32 / n);
                    }
                if (blk[0]) ++nz;
                continue;
            }
            f.dc = 0;
            f.nbr = (lq ? iabs(lq[k]) : 0) + (uq ? iabs(uq[k]) : 0);
            f.nbx = 0;   // the same frequency in the left / upper leaf, whatever its size
            for (int side = 0; side < 2; ++side) {
                if (!(side ? hu : hl)) continue;
                const int64_t nc2 = side ? cell - bw : cell - 1;
                const int m = sizes[nc2], uu = f.u * m / n, vv = f.v * m / n;
                if (uu >= m || vv >= m) continue;
                const SizeTab& T2 = size_tab(size_index(m));
                f.nbx += iabs(q[start[size_t(nc2)] + T2.zpos[size_t(vv * m + uu)]]);
            }
            f.sin = 0;
            for (int j = 0; j < 3; ++j)
                if (T.nb[size_t(k)][size_t(j)] >= 0) f.sin += iabs(blk[T.nb[size_t(k)][size_t(j)]]);
            f.s = f.sin + f.nbr;
            f.l1 = T.nb[size_t(k)][0] >= 0 ? iabs(blk[T.nb[size_t(k)][0]]) : 0;
            f.u1 = T.nb[size_t(k)][1] >= 0 ? iabs(blk[T.nb[size_t(k)][1]]) : 0;
            blk[k] = code_level(M, io, f, level(f, pos + k, 0));
            if (blk[k]) ++nz;
        }
        int64_t sa = 0;
        int ld = -1;
        for (int k = 1; k < n * n; ++k) {
            sa += iabs(blk[k]);
            if (blk[k]) ld = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n;
        }
        const int32_t cm = int32_t(std::min<int64_t>(sa * 64 / (int64_t(n) * n), int64_t(1) << 30));
        for (int64_t y = 0; y < c; ++y)
            for (int64_t x = 0; x < c; ++x) {
                start[size_t(cell + y * bw + x)] = pos;
                mag[cell + y * bw + x] = cm;
                ldiag[size_t(cell + y * bw + x)] = ld;
            }
        pos += int64_t(n) * n;
    };
    auto node = [&](auto&& self, int64_t y, int64_t x, int n) -> void {   // Z order, as gsimg/tree.leaves
        if (n == cs || sizes[y * bw + x] == n) { leaf(y, x, n); return; }
        const int64_t h = n / 2 / cs;
        for (int qd = 0; qd < 4; ++qd) self(self, y + (qd / 2) * h, x + (qd % 2) * h, n / 2);
    };
    const int64_t a = 32 / cs;
    for (int64_t ay = 0; ay < bh; ay += a)
        for (int64_t ax = 0; ax < bw; ax += a) node(node, ay, ax, 32);
}
}  // namespace gsmix
