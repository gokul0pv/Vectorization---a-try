// Cost estimator for the GSR8 coefficient coder (exp_mixcoder.py): walks the
// three channels' levels exactly as rc5_walk (gsimg/ac_native.cpp, amode 2)
// and sums ideal code lengths under
//   variant 0: the GSR8 models (16-symbol adaptive counts, size x band x
//              activity x bucket7) -- checks the estimate against real bytes
//   variant 1: binarised levels (a > 0, a > 1, ... a > 14, then escape), each
//              decision's probability a logistic mix of several adaptive
//              binary counters with different contexts, including the same
//              coefficient in the luma (and Co) leaf, which has the same
//              partition and coding position
// Sign and escape bits are raw in both. Build:
//   g++ -O2 -shared -static -o out/exp_mixcoder.dll exp_mixcoder.cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
inline int bucket7(int64_t t) { return t <= 3 ? int(t) : t <= 5 ? 4 : t <= 8 ? 5 : 6; }
inline int64_t med(int64_t l, int64_t u, int64_t ul) {
    int64_t lo = l < u ? l : u, hi = l < u ? u : l;
    return ul >= hi ? lo : ul <= lo ? hi : l + u - ul;
}
inline int64_t rdiv(int64_t a, int64_t d) { return a >= 0 ? (a + d / 2) / d : -((-a + d / 2) / d); }
inline int capi(int64_t v, int c) { return int(v < c ? v : c); }

struct Size {
    int n;
    std::vector<int> band, u, v, zpos;
    std::vector<std::array<int, 3>> nb;
    explicit Size(int n_) : n(n_), band(size_t(n_ * n_)), u(size_t(n_ * n_)), v(size_t(n_ * n_)), zpos(size_t(n_ * n_)), nb(size_t(n_ * n_)) {
        std::vector<int> zz(size_t(n * n));
        for (int i = 0; i < n * n; ++i) zz[size_t(i)] = i;
        std::stable_sort(zz.begin(), zz.end(), [&](int a, int b) {
            return ((a % n + a / n) * n * n + a / n) < ((b % n + b / n) * n * n + b / n);
        });
        std::vector<int> pos(size_t(n * n));
        for (int k = 0; k < n * n; ++k) pos[size_t(zz[size_t(k)])] = k;
        zpos = pos;
        for (int k = 0; k < n * n; ++k) {
            int uu = zz[size_t(k)] % n, vv = zz[size_t(k)] / n, s = (uu + vv) * 8;
            u[size_t(k)] = uu;
            v[size_t(k)] = vv;
            band[size_t(k)] = s == 0 ? 0 : s <= 2 * n ? 1 : s <= 6 * n ? 2 : 3;
            const int d[3][2] = {{1, 0}, {0, 1}, {1, 1}};
            for (int j = 0; j < 3; ++j)
                nb[size_t(k)][size_t(j)] = (uu - d[j][0] >= 0 && vv - d[j][1] >= 0) ? pos[size_t((vv - d[j][1]) * n + uu - d[j][0])] : -1;
        }
    }
};
const Size& size_of(int i) {
    static const Size s8(8), s16(16), s32(32);
    return i == 0 ? s8 : i == 1 ? s16 : s32;
}

// Everything the decoder knows when it reaches one coefficient.
struct Feat {
    int ch, si, k, u, v, band, dc;   // dc: 1 = predicted DC (value is the difference)
    int a;                           // GSR8 activity bucket
    int64_t araw;                    // mean edge AC magnitude (before bucketing)
    int64_t s;                       // GSR8 neighbourhood sum (in-block + same coefficient left/upper)
    int64_t sin, nbr, l1, u1;        // in-block 3 neighbours; same coef left+up leaf; (u-1,v); (u,v-1)
    int64_t luma, co;                // |same coefficient| in the luma / Co leaf (-1: not available)
    int64_t nbx;                     // same frequency in the left + upper leaves of any size (scaled index)
    int nz;                          // nonzeros so far in this leaf
    int sgl, sgu, sgy, sgc, sgil, sgiu;   // signs (0 none, 1 +, 2 -) of: same coef left/up leaf, luma, Co, in-block (u-1,v), (u,v-1)
    int rnb, rl;                     // diagonal (32 units) minus last-nonzero diagonal of left/upper leaves; of the luma leaf
};

// ---- variant 0: GSR8 models ----
struct Freq {
    std::array<uint64_t, 16> c;
    uint64_t total = 16;
    Freq() { c.fill(1); }
    double cost(int s) {
        double b = -std::log2(double(c[size_t(s)]) / double(total));
        c[size_t(s)] += 24;
        total += 24;
        return b;
    }
};
struct V0 {
    std::vector<Freq> m{3 * 4 * 6 * 7};
    void reset() { m.assign(3 * 4 * 6 * 7, Freq()); }
    double code(const Feat& f, int64_t val) {
        int64_t a = iabs(val);
        double b = m[size_t(((f.si * 4 + f.band) * 6 + f.a) * 7 + bucket7(f.s))].cost(capi(a, 15));
        return b + (a ? 1.0 : 0.0);
    }
};

// ---- variant 1: binarised, logistic mixing ----
double P[8];   // tunables: lr, limit, w0, ...
inline double stretch(double p) { return std::log(p / (1 - p)); }
inline double squash(double x) { return 1 / (1 + std::exp(-x)); }
struct Ctr {
    float p = 0.5f;
    uint16_t n = 0;
};
constexpr int NIN = 9;
struct V1 {
    static constexpr size_t TB = 1 << 22;
    std::vector<Ctr> t;
    std::vector<std::array<float, NIN + 1>> w;
    std::vector<float> apm;
    V1() { reset(); }
    void reset() {
        t.assign(TB, Ctr());
        w.assign(4096, {});
        for (auto& x : w) x.fill(float(P[2]));
        apm.assign(4096 * 33, 0);
        for (size_t i = 0; i < apm.size(); ++i) apm[i] = float(squash((double(i % 33) - 16) / 2));
    }
    static uint64_t h(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return x;
    }
    double bit(const uint64_t* ctx, int mix, int actx, int y, int mix2 = -1) {
        double st[NIN + 1], dot = 0, dot2 = 0;
        Ctr* c[NIN];
        auto& ww = w[size_t(mix)];
        const int mask = int(P[4]);
        for (int i = 0; i < NIN; ++i) {
            if (!(mask >> i & 1)) { st[i] = 0; c[i] = nullptr; continue; }
            c[i] = &t[h(ctx[i] * 0x9E3779B97F4A7C15ULL + uint64_t(i)) & (TB - 1)];
            double p = std::min(std::max(double(c[i]->p), 1.0 / 4096), 1 - 1.0 / 4096);
            st[i] = stretch(p);
        }
        st[NIN] = 0.3;   // bias
        for (int i = 0; i <= NIN; ++i) dot += ww[size_t(i)] * st[i];
        double dot1 = dot;
        if (mix2 >= 0) {
            for (int i = 0; i <= NIN; ++i) dot2 += w[size_t(mix2)][size_t(i)] * st[i];
            dot = (dot1 + dot2) / 2;
        }
        double pm = std::min(std::max(squash(dot), 1.0 / 65536), 1 - 1.0 / 65536);
        double p = pm;
        size_t ai = 0;
        double af = 0;
        if (P[3] > 0) {
            double x = std::min(std::max(dot * 2 + 16, 0.0), 31.999);
            ai = size_t(actx) * 33 + size_t(x);
            af = x - std::floor(x);
            double pa = apm[ai] * (1 - af) + apm[ai + 1] * af;
            p = (1 - P[3]) * pm + P[3] * pa;
            p = std::min(std::max(p, 1.0 / 65536), 1 - 1.0 / 65536);
        }
        double cost = -std::log2(y ? p : 1 - p);
        double err = double(y) - squash(dot1);
        for (int i = 0; i <= NIN; ++i) ww[size_t(i)] += float(P[0] * err * st[i]);
        if (mix2 >= 0) {
            double e2 = double(y) - squash(dot2);
            for (int i = 0; i <= NIN; ++i) w[size_t(mix2)][size_t(i)] += float(P[0] * e2 * st[i]);
        }
        if (P[3] > 0) {
            apm[ai] += float((double(y) - apm[ai]) * 0.02 * (1 - af));
            apm[ai + 1] += float((double(y) - apm[ai + 1]) * 0.02 * af);
        }
        for (int i = 0; i < NIN; ++i) {
            if (!c[i]) continue;
            Ctr& cc = *c[i];
            double rate = 1.0 / (double(cc.n) + 1.5);
            cc.p += float((double(y) - cc.p) * rate);
            if (cc.n < (i == 7 ? P[5] : P[1])) ++cc.n;
        }
        return cost;
    }
    double sbit(const uint64_t* ctx, int mix, int y) {
        double save = P[4], sa = P[3];
        P[4] = 63; P[3] = 0;
        double c = bit(ctx, mix, 0, y);
        P[4] = save; P[3] = sa;
        return c;
    }
    double code(const Feat& f, int64_t val) {
        int64_t a = iabs(val);
        double b = 0;
        const uint64_t base = uint64_t(f.ch * 3 + f.si) * 2 + uint64_t(f.dc);
        const int lb = f.luma < 0 ? 7 : capi(f.luma, 3) * 2 + (f.co < 0 ? 0 : capi(f.co, 1));
        const int diag = capi(f.u + f.v, 15);
        for (int j = 0; j < 15; ++j) {
            const int y = a > j;
            const uint64_t jc = uint64_t(capi(j, 14)), j3 = uint64_t(capi(j, 3));
            uint64_t ctx[NIN];
            ctx[0] = ((((base * 16 + jc) * 4 + uint64_t(f.band)) * 6 + uint64_t(f.a)) * 7 + uint64_t(bucket7(f.s))) * 8 + 0;
            ctx[1] = ((((base * 16 + j3) * 16 + uint64_t(diag)) * 8 + uint64_t(capi(f.sin, 7))) * 8 + 1);
            ctx[2] = (((((base * 16 + j3) * 8 + uint64_t(capi(f.u, 7))) * 8 + uint64_t(capi(f.v, 7))) * 4 + uint64_t(capi(f.nbr, 3))) * 8 + 2);
            ctx[3] = ((((base * 16 + j3) * 4 + uint64_t(f.band)) * 8 + uint64_t(lb)) * 4 + uint64_t(capi(f.sin, 3))) * 8 + 3;
            ctx[4] = ((((base * 16 + j3) * 4 + uint64_t(f.band)) * 16 + uint64_t(capi(f.araw, 15))) * 8 + uint64_t(capi(f.nz, 7))) * 8 + 4;
            ctx[5] = ((((base * 16 + j3) * 4 + uint64_t(capi(f.l1, 3))) * 4 + uint64_t(capi(f.u1, 3))) * 16 + uint64_t(diag)) * 8 + 5;
            ctx[6] = ((((base * 16 + j3) * 4 + uint64_t(f.band)) * 12 + uint64_t(f.rnb)) * 12 + uint64_t(f.rl)) * 8 + 6;
            ctx[7] = ((((base * 16 + j3) * 16 + uint64_t(diag)) * 6 + uint64_t(capi(f.nbx, 5))) * 4 + uint64_t(capi(f.sin, 3))) * 8 + 7;
            ctx[8] = ((((base * 16 + j3) * 12 + uint64_t(f.rnb)) * 8 + uint64_t(capi(f.nz, 7))) * 4 + uint64_t(capi(f.nbr, 3))) * 8 + 8;
            const int mix = int(((f.ch * 3 + f.si) * 4 + int(j3)) * 4 + f.band) * 2 + f.dc;
            const int actx = int(((f.ch * 3 + f.si) * 4 + int(j3)) * 4 + f.band) * 2 + f.dc;
            const int mix2 = P[7] > 0 ? 1000 + (((f.ch * 3 + f.si) * 12 + f.rnb) * 4 + capi(f.nz, 3)) * 4 + int(j3) : -1;
            b += bit(ctx, mix, actx, y, mix2);
            if (!y) break;
        }
        if (a) {
            if (P[6] == 0) return b + 1;
            uint64_t ctx[NIN];
            const uint64_t sb = 1000003 + base;
            const uint64_t kk = uint64_t(f.si == 0 ? f.k : capi(f.u, 7) * 8 + capi(f.v, 7));
            ctx[0] = (((sb * 64 + kk) * 3 + uint64_t(f.sgl)) * 3 + uint64_t(f.sgu)) * 16 + 0;
            ctx[1] = (((sb * 4 + uint64_t(f.band)) * 3 + uint64_t(f.sgy)) * 3 + uint64_t(f.sgc)) * 16 + 1;
            ctx[2] = (((sb * 64 + kk) * 3 + uint64_t(f.sgy)) * 3 + uint64_t(f.sgc)) * 16 + 2;
            ctx[3] = (((sb * 16 + uint64_t(diag)) * 3 + uint64_t(f.sgil)) * 3 + uint64_t(f.sgiu)) * 16 + 3;
            ctx[4] = (((sb * 64 + kk) * 3 + uint64_t(f.sgil)) * 3 + uint64_t(f.sgiu)) * 16 + 4;
            ctx[5] = ((sb * 64 + kk) * 16 + 5);
            ctx[6] = ctx[7] = ctx[8] = 0;
            const int mix = 3000 + (f.ch * 3 + f.si) * 2 + f.dc;
            b += sbit(ctx, mix, val < 0);
        }
        return b;
    }
};

// Raw bits (sign, escape) shared by both variants.
double raw_bits(int64_t val) {
    int64_t a = iabs(val);
    double b = 0;
    if (a >= 15) {
        uint64_t x = uint64_t(a - 15) + 1;
        int n = 0;
        while ((x >> (n + 1)) != 0) ++n;
        b += 2 * n + 1;
    }
    return b;
}

template <class M>
double walk(M& model, int dcpred, int ch, int64_t* q, const int64_t* qy, const int64_t* qco, const int32_t* sizes,
            int64_t bh, int64_t bw, int32_t* mag, const int32_t* lmag) {
    const size_t nc = size_t(bh * bw);
    std::vector<int64_t> start(nc, 0), map32(nc, 0), dres(nc, 0);
    std::vector<int> ldiag(nc, -1);
    int64_t pos = 0;
    double bits = 0;
    auto leaf = [&](int64_t cy, int64_t cx, int n) {
        const int si = n == 8 ? 0 : n == 16 ? 1 : 2;
        const Size& T = size_of(si);
        const int64_t c = n / 8, cell = cy * bw + cx;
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
        int nz = 0;
        int dnb = -1;
        if (hl) dnb = std::max(dnb, ldiag[size_t(cell - 1)]);
        if (hu) dnb = std::max(dnb, ldiag[size_t(cell - bw)]);
        if (!hl && !hu) dnb = -2;
        int dl = -2;
        if (qy) {
            dl = -1;
            for (int k = 0; k < n * n; ++k) if (qy[pos + k]) dl = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n;
        }
        auto rel = [](int d, int dd) { if (dd == -2) return 11; if (dd == -1) return 10; int r = (d - dd) / 4 + 5; return r < 0 ? 0 : r > 9 ? 9 : r; };
        for (int k = 0; k < n * n; ++k) {
            const int d32 = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n;
            f.rnb = rel(d32, dnb); f.rl = rel(d32, dl);
            f.k = k; f.u = T.u[size_t(k)]; f.v = T.v[size_t(k)]; f.band = T.band[size_t(k)]; f.nz = nz;
            f.luma = qy ? iabs(qy[pos + k]) : -1;
            f.co = qco ? iabs(qco[pos + k]) : -1;
            auto sg = [](int64_t x) { return x > 0 ? 1 : x < 0 ? 2 : 0; };
            f.sgy = qy ? sg(qy[pos + k]) : 0;
            f.sgc = qco ? sg(qco[pos + k]) : 0;
            f.sgl = lq ? sg(lq[k]) : 0;
            f.sgu = uq ? sg(uq[k]) : 0;
            f.sgil = T.nb[size_t(k)][0] >= 0 ? sg(blk[T.nb[size_t(k)][0]]) : 0;
            f.sgiu = T.nb[size_t(k)][1] >= 0 ? sg(blk[T.nb[size_t(k)][1]]) : 0;
            if (dcpred && k == 0) {
                int64_t p32 = hl && hu ? med(map32[size_t(cell - 1)], map32[size_t(cell - bw)], map32[size_t(cell - bw - 1)])
                            : hl ? map32[size_t(cell - 1)] : hu ? map32[size_t(cell - bw)] : 0;
                int64_t pred = rdiv(p32, 32 / n);
                f.s = (hl ? iabs(dres[size_t(cell - 1)]) : 0) + (hu ? iabs(dres[size_t(cell - bw)]) : 0);
                f.sin = f.s; f.nbr = f.s; f.l1 = hl ? iabs(dres[size_t(cell - 1)]) : 0; f.u1 = hu ? iabs(dres[size_t(cell - bw)]) : 0;
                f.dc = 1;
                f.sgl = hl ? sg(dres[size_t(cell - 1)]) : 0; f.sgu = hu ? sg(dres[size_t(cell - bw)]) : 0; f.sgil = f.sgiu = 0;
                int64_t d = blk[0] - pred;
                bits += model.code(f, d) + raw_bits(d);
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
            f.nbx = 0;
            for (int side = 0; side < 2; ++side) {
                const bool has = side ? hu : hl;
                if (!has) continue;
                const int64_t nc2 = side ? cell - bw : cell - 1;
                const int m = sizes[nc2];
                const int uu = f.u * m / n, vv = f.v * m / n;
                if (uu >= m || vv >= m) continue;
                const Size& T2 = size_of(m == 8 ? 0 : m == 16 ? 1 : 2);
                f.nbx += iabs(q[start[size_t(nc2)] + T2.zpos[size_t(vv * m + uu)]]);
            }
            f.sin = 0;
            for (int j = 0; j < 3; ++j)
                if (T.nb[size_t(k)][size_t(j)] >= 0) f.sin += iabs(blk[T.nb[size_t(k)][size_t(j)]]);
            f.s = f.sin + f.nbr;
            f.l1 = T.nb[size_t(k)][0] >= 0 ? iabs(blk[T.nb[size_t(k)][0]]) : 0;
            f.u1 = T.nb[size_t(k)][1] >= 0 ? iabs(blk[T.nb[size_t(k)][1]]) : 0;
            bits += model.code(f, blk[k]) + raw_bits(blk[k]);
            if (blk[k]) ++nz;
        }
        int64_t sa = 0;
        int ld = -1;
        for (int k = 1; k < n * n; ++k) { sa += iabs(blk[k]); if (blk[k]) ld = (T.u[size_t(k)] + T.v[size_t(k)]) * 32 / n; }
        for (int64_t y = 0; y < c; ++y)
            for (int64_t x = 0; x < c; ++x) ldiag[size_t(cell + y * bw + x)] = ld;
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
    return bits;
}
}  // namespace

extern "C" {
__declspec(dllexport) void set_params(const double* p, int n) {
    for (int i = 0; i < n && i < 8; ++i) P[i] = p[i];
}
// qs: three flat coding-order level arrays (copied; DC walk does not modify them). out[3]: bits per channel.
// cross: 1 = give chroma the luma / Co coefficients (variant 1 only uses them).
__declspec(dllexport) void estimate(int variant, int dcpred, const int64_t* q0, const int64_t* q1, const int64_t* q2,
                                    int64_t n, const int32_t* sizes, int64_t bh, int64_t bw, int cross, double* out) {
    std::vector<int64_t> a(q0, q0 + n), b(q1, q1 + n), c(q2, q2 + n);
    std::vector<int32_t> m0(size_t(bh * bw)), m1(size_t(bh * bw)), m2(size_t(bh * bw));
    int64_t* qs[3] = {a.data(), b.data(), c.data()};
    int32_t* ms[3] = {m0.data(), m1.data(), m2.data()};
    for (int ch = 0; ch < 3; ++ch) {
        const int64_t* qy = (cross && ch > 0) ? qs[0] : nullptr;
        const int64_t* qc = (cross && ch == 2) ? qs[1] : nullptr;
        if (variant == 0) {
            V0 m;
            out[ch] = walk(m, dcpred, ch, qs[ch], qy, qc, sizes, bh, bw, ms[ch], ch ? ms[0] : nullptr);
        } else {
            static V1* m = nullptr;
            if (!m) m = new V1();
            m->reset();
            out[ch] = walk(*m, dcpred, ch, qs[ch], qy, qc, sizes, bh, bw, ms[ch], ch ? ms[0] : nullptr);
        }
    }
}
}
