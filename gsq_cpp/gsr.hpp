// gsr.hpp - decoder for GSR2 to GSRA files (gsimg/resid.py): a .gsq blob base plus a
// DCT residual coded with the base as side information. C++17, needs gsq.hpp.
//
//   int w, h;  std::vector<uint8_t> rgb = gsr::decode(bytes, &w, &h);   // 8-bit RGB
//
// Matches the Python decoder within one 8-bit level (the DCT is done in
// double here and in numpy there; rounding of exact .5 values can differ).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gsq.hpp"
#include "mix.hpp"

// The residual is rebuilt in doubles exactly as gsimg/resid.py does it (same
// tables, same summation order), so no fused multiply-add here: otherwise a
// rounding difference can flip a deblocking decision (up to tc * step per pass).
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

namespace gsr {
namespace detail {
struct Tables {
    double D[8][8];
    int zz[64], band[64];   // zigzag order -> natural index, band per zigzag position
    int nbk[64][3];         // zigzag positions of (u-1,v), (u,v-1), (u-1,v-1); -1 = none
    Tables() {
        const double pi = 3.14159265358979323846;
        for (int k = 0; k < 8; ++k)
            for (int n = 0; n < 8; ++n)
                D[k][n] = std::sqrt(2.0 / 8) * std::cos(pi * (2 * n + 1) * k / 16.0) / (k == 0 ? std::sqrt(2.0) : 1.0);
        int key[64];
        for (int v = 0; v < 8; ++v)
            for (int u = 0; u < 8; ++u) key[v * 8 + u] = (u + v) * 64 + v;
        for (int i = 0; i < 64; ++i) zz[i] = i;
        std::sort(zz, zz + 64, [&](int a, int b) { return key[a] < key[b]; });
        int pos[8][8];
        for (int k = 0; k < 64; ++k) {
            int s = zz[k] % 8 + zz[k] / 8;
            band[k] = s == 0 ? 0 : s <= 2 ? 1 : s <= 6 ? 2 : 3;
            pos[zz[k] / 8][zz[k] % 8] = k;
        }
        for (int k = 0; k < 64; ++k) {
            int u = zz[k] % 8, v = zz[k] / 8;
            const int d[3][2] = {{1, 0}, {0, 1}, {1, 1}};
            for (int j = 0; j < 3; ++j)
                nbk[k][j] = (u - d[j][0] >= 0 && v - d[j][1] >= 0) ? pos[v - d[j][1]][u - d[j][0]] : -1;
        }
    }
};
inline const Tables& T() { static Tables t; return t; }

// gsimg/ac_native.cpp rc_get2 (scheme 0 = GSR2, 1 = GSR3, 2 = GSR4: GSR3 + DC prediction)
inline void coefficients(gsq::detail::Decoder& d, std::vector<int64_t>& q, size_t nb, size_t bw,
                         const std::vector<int>& act, int scheme) {
    const int NCTX = scheme == 0 ? 4 * 6 * 3 * 3 : 4 * 6 * 7;
    std::vector<gsq::detail::Model> m;
    m.reserve(NCTX);
    for (int i = 0; i < NCTX; ++i) m.emplace_back(16);
    const Tables& t = T();
    q.assign(nb * 64, 0);
    std::vector<int64_t> dres(scheme == 2 ? nb : 0);
    auto level = [&](gsq::detail::Model& mm) {
        int64_t a = int64_t(d.sym(mm));
        if (a == 15) {
            unsigned n = 0;
            while (d.raw(1) == 0) ++n;
            uint64_t x = (uint64_t(1) << n) | uint64_t(n ? d.raw(n) : 0);
            a = 15 + int64_t(x) - 1;
        }
        return (a && d.raw(1)) ? -a : a;
    };
    for (size_t b = 0; b < nb; ++b) {
        int nz = 0;
        const bool hl = b % bw != 0, hu = b >= bw;
        for (int k = 0; k < 64; ++k) {
            if (scheme == 2 && k == 0) {   // DC: MED prediction from the left, upper, upper-left DC levels
                int64_t pred = 0;
                if (hl && hu) {
                    int64_t l = q[(b - 1) * 64], u = q[(b - bw) * 64], ul = q[(b - bw - 1) * 64];
                    int64_t lo = std::min(l, u), hi = std::max(l, u);
                    pred = ul >= hi ? lo : ul <= lo ? hi : l + u - ul;
                } else if (hl) {
                    pred = q[(b - 1) * 64];
                } else if (hu) {
                    pred = q[(b - bw) * 64];
                }
                int64_t s = (hl ? std::llabs(dres[b - 1]) : 0) + (hu ? std::llabs(dres[b - bw]) : 0);
                int64_t dv = level(m[size_t(act[b] * 7 + (s <= 3 ? int(s) : s <= 5 ? 4 : s <= 8 ? 5 : 6))]);
                dres[b] = dv;
                q[b * 64] = dv + pred;
                continue;
            }
            int64_t nbr = (b % bw ? std::llabs(q[(b - 1) * 64 + size_t(k)]) : 0) +
                          (b >= bw ? std::llabs(q[(b - bw) * 64 + size_t(k)]) : 0);
            int ctx;
            if (scheme == 0) {
                ctx = ((t.band[k] * 6 + act[b]) * 3 + (nz < 2 ? nz : 2)) * 3 + int(nbr < 2 ? nbr : 2);
            } else {
                int64_t s = nbr;
                for (int j = 0; j < 3; ++j)
                    if (t.nbk[k][j] >= 0) s += std::llabs(q[b * 64 + size_t(t.nbk[k][j])]);
                ctx = (t.band[k] * 6 + act[b]) * 7 + (s <= 3 ? int(s) : s <= 5 ? 4 : s <= 8 ? 5 : 6);
            }
            int64_t v = level(m[size_t(ctx)]);
            if (v) ++nz;
            q[b * 64 + size_t(k)] = v;
        }
    }
}

// resid._deblock_axis on the vertical block edges of r (h x w, row-major);
// ids (h/8 x w/8 leaf id per cell, optional): only edges between different leaves
inline void deblock_vertical(std::vector<double>& r, int h, int w, double step, const std::vector<int>* ids = nullptr, int g = 8) {
    const double alpha = 1.0, beta = 0.5, tc = 0.25;
    for (int y = 0; y < h; ++y)
        for (int x = g; x < w; x += g) {
            if (ids && (*ids)[size_t(y / g) * size_t(w / g) + size_t(x / g)] == (*ids)[size_t(y / g) * size_t(w / g) + size_t(x / g - 1)])
                continue;
            double* row = &r[size_t(y) * size_t(w)];
            double p1 = row[x - 2], p0 = row[x - 1], q0 = row[x], q1 = row[x + 1];
            if (std::fabs(q0 - p0) < alpha * step && std::fabs(p1 - p0) < beta * step && std::fabs(q1 - q0) < beta * step) {
                double dlt = std::clamp((4 * (q0 - p0) + (p1 - q1)) / 8, -tc * step, tc * step);
                row[x - 1] = p0 + dlt;
                row[x] = q0 - dlt;
            }
        }
}

inline void deblock(std::vector<double>& r, int h, int w, double step, const std::vector<int>* ids = nullptr, int g = 8) {
    deblock_vertical(r, h, w, step, ids, g);
    std::vector<double> tr(r.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) tr[size_t(x) * size_t(h) + size_t(y)] = r[size_t(y) * size_t(w) + size_t(x)];
    std::vector<int> tids;
    if (ids) {
        tids.resize(ids->size());
        for (int y = 0; y < h / g; ++y)
            for (int x = 0; x < w / g; ++x) tids[size_t(x) * size_t(h / g) + size_t(y)] = (*ids)[size_t(y) * size_t(w / g) + size_t(x)];
    }
    deblock_vertical(tr, w, h, step, ids ? &tids : nullptr, g);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) r[size_t(y) * size_t(w) + size_t(x)] = tr[size_t(x) * size_t(h) + size_t(y)];
}

// ---- GSR5 / GSR6 (gsimg/tree.py, ac_native.cpp rc5_*) ----
struct SizeTab {
    int n;
    std::vector<double> D;                 // n x n DCT matrix
    std::vector<int> zz, band;             // zigzag -> natural index, band per zigzag position
    std::vector<std::array<int, 3>> nb;    // in-block neighbours (zigzag positions), -1 = none
    explicit SizeTab(int n_) : n(n_), D(size_t(n_ * n_)), zz(size_t(n_ * n_)), band(size_t(n_ * n_)), nb(size_t(n_ * n_)) {
        const double pi = 3.14159265358979323846;
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < n; ++i)
                D[size_t(k * n + i)] = std::sqrt(2.0 / n) * std::cos(pi * (2 * i + 1) * k / (2.0 * n)) / (k == 0 ? std::sqrt(2.0) : 1.0);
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
inline const SizeTab& ST(int i) {
    static const SizeTab a(8), b(16), c(32), d(4);
    return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
}
struct Leaf { int cy, cx, n; size_t pos; };

inline std::vector<int> partition(gsq::detail::Decoder& d, int bh, int bw) {
    std::vector<int> sz(size_t(bh) * size_t(bw), 0);
    std::vector<gsq::detail::Model> m;
    for (int i = 0; i < 6; ++i) m.emplace_back(2);
    auto at = [&](int y, int x) -> int& { return sz[size_t(y) * size_t(bw) + size_t(x)]; };
    for (int ay = 0; ay < bh; ay += 4)
        for (int ax = 0; ax < bw; ax += 4) {
            int ctx = (ax > 0 && at(ay, ax - 1) != 32) + (ay > 0 && at(ay - 1, ax) != 32);
            if (!d.sym(m[size_t(ctx)])) {
                for (int y = 0; y < 4; ++y)
                    for (int x = 0; x < 4; ++x) at(ay + y, ax + x) = 32;
                continue;
            }
            for (int qd = 0; qd < 4; ++qd) {
                int y = ay + (qd / 2) * 2, x = ax + (qd % 2) * 2;
                int c2 = 3 + (x > 0 && at(y, x - 1) == 8) + (y > 0 && at(y - 1, x) == 8);
                int v = d.sym(m[size_t(c2)]) ? 8 : 16;
                for (int yy = 0; yy < 2; ++yy)
                    for (int xx = 0; xx < 2; ++xx) at(y + yy, x + xx) = v;
            }
        }
    return sz;
}

inline std::vector<Leaf> leaves(const std::vector<int>& sz, int bh, int bw, int cs = 8) {
    std::vector<Leaf> out;
    size_t pos = 0;
    auto node = [&](auto&& self, int y, int x, int n) -> void {   // Z order in each 32x32 area
        if (n == cs || sz[size_t(y) * size_t(bw) + size_t(x)] == n) {
            out.push_back({y, x, n, pos});
            pos += size_t(n) * size_t(n);
            return;
        }
        const int h = n / 2 / cs;
        for (int qd = 0; qd < 4; ++qd) self(self, y + (qd / 2) * h, x + (qd % 2) * h, n / 2);
    };
    for (int ay = 0; ay < bh; ay += 32 / cs)
        for (int ax = 0; ax < bw; ax += 32 / cs) node(node, ay, ax, 32);
    return out;
}

inline int64_t med3(int64_t l, int64_t u, int64_t ul) {
    int64_t lo = std::min(l, u), hi = std::max(l, u);
    return ul >= hi ? lo : ul <= lo ? hi : l + u - ul;
}
inline int64_t rdiv(int64_t a, int64_t dv) { return a >= 0 ? (a + dv / 2) / dv : -((-a + dv / 2) / dv); }
inline int b7(int64_t s) { return s <= 3 ? int(s) : s <= 5 ? 4 : s <= 8 ? 5 : 6; }

// ac_native.cpp rc5_get_x. amode 0: activity from the base (GSR5/6); 2: causal
// (GSR7/8), from the mean AC magnitude of the cells on the leaf's left/upper
// edges, for chroma averaged with the luma magnitude of its own cells (lmag).
inline void coefficients5(gsq::detail::Decoder& d, std::vector<int64_t>& q, const std::vector<int>& sz,
                          const std::vector<Leaf>& lv, int bw, const std::vector<int>& act, bool dcpred,
                          int amode, std::vector<int32_t>& mag, const std::vector<int32_t>* lmag) {
    std::vector<gsq::detail::Model> m;
    m.reserve(3 * 4 * 6 * 7);
    for (int i = 0; i < 3 * 4 * 6 * 7; ++i) m.emplace_back(16);
    const size_t nc = sz.size(), W8 = size_t(bw);
    std::vector<int64_t> start(nc, 0), map32(nc, 0), dres(nc, 0);
    q.assign(nc * 64, 0);
    mag.assign(nc, 0);
    auto level = [&](gsq::detail::Model& mm) {
        int64_t a = int64_t(d.sym(mm));
        if (a == 15) {
            unsigned k = 0;
            while (d.raw(1) == 0) ++k;
            uint64_t x = (uint64_t(1) << k) | uint64_t(k ? d.raw(k) : 0);
            a = 15 + int64_t(x) - 1;
        }
        return (a && d.raw(1)) ? -a : a;
    };
    for (const Leaf& L : lv) {
        const int n = L.n, si = n == 8 ? 0 : n == 16 ? 1 : 2, c = n / 8;
        const SizeTab& T = ST(si);
        const size_t cell = size_t(L.cy) * W8 + size_t(L.cx);
        int a = 0;
        if (amode == 0) {
            for (int y = 0; y < c; ++y)
                for (int x = 0; x < c; ++x) a = std::max(a, act[cell + size_t(y) * W8 + size_t(x)]);
        } else {
            int64_t s = 0, k = 0;
            if (L.cx > 0) for (int y = 0; y < c; ++y, ++k) s += mag[cell + size_t(y) * W8 - 1];
            if (L.cy > 0) for (int x = 0; x < c; ++x, ++k) s += mag[cell - W8 + size_t(x)];
            int64_t t = k ? (s + k / 2) / k : 0;
            if (amode == 2 && lmag) {
                int64_t l = 0;
                for (int y = 0; y < c; ++y)
                    for (int x = 0; x < c; ++x) l += (*lmag)[cell + size_t(y) * W8 + size_t(x)];
                l /= c * c;
                t = k ? (t + l + 1) / 2 : l;
            }
            a = t < 3 ? 0 : 1;
        }
        const bool hl = L.cx > 0, hu = L.cy > 0;
        const int64_t* lq = hl && sz[cell - 1] == n ? &q[size_t(start[cell - 1])] : nullptr;
        const int64_t* uq = hu && sz[cell - W8] == n ? &q[size_t(start[cell - W8])] : nullptr;
        int64_t* blk = &q[L.pos];
        for (int k = 0; k < n * n; ++k) {
            if (dcpred && k == 0) {
                int64_t p32 = hl && hu ? med3(map32[cell - 1], map32[cell - W8], map32[cell - W8 - 1])
                            : hl ? map32[cell - 1] : hu ? map32[cell - W8] : 0;
                int64_t pred = rdiv(p32, 32 / n);
                int64_t s = (hl ? std::llabs(dres[cell - 1]) : 0) + (hu ? std::llabs(dres[cell - W8]) : 0);
                int64_t dv = level(m[size_t(((si * 4 + T.band[0]) * 6 + a) * 7 + b7(s))]);
                blk[0] = dv + pred;
                for (int y = 0; y < c; ++y)
                    for (int x = 0; x < c; ++x) {
                        dres[cell + size_t(y) * W8 + size_t(x)] = dv;
                        map32[cell + size_t(y) * W8 + size_t(x)] = blk[0] * (32 / n);
                    }
                continue;
            }
            int64_t s = (lq ? std::llabs(lq[k]) : 0) + (uq ? std::llabs(uq[k]) : 0);
            for (int j = 0; j < 3; ++j)
                if (T.nb[size_t(k)][size_t(j)] >= 0) s += std::llabs(blk[T.nb[size_t(k)][size_t(j)]]);
            blk[k] = level(m[size_t(((si * 4 + T.band[size_t(k)]) * 6 + a) * 7 + b7(s))]);
        }
        int64_t sa = 0;
        for (int k = 1; k < n * n; ++k) sa += std::llabs(blk[k]);
        const int32_t cm = int32_t(std::min<int64_t>(sa * 64 / (int64_t(n) * n), int64_t(1) << 30));
        for (int y = 0; y < c; ++y)
            for (int x = 0; x < c; ++x) {
                start[cell + size_t(y) * W8 + size_t(x)] = int64_t(L.pos);
                mag[cell + size_t(y) * W8 + size_t(x)] = cm;
            }
    }
}

// inverse DCT of every leaf into r (H x W)
inline void place(const std::vector<int64_t>& q, const std::vector<Leaf>& lv, double s, std::vector<double>& r, int W, int cs = 8) {
    for (const Leaf& L : lv) {
        const int n = L.n;
        const SizeTab& T = ST(gsmix::size_index(n));
        std::vector<double> c(size_t(n * n), 0.0), tmp(size_t(n * n));
        for (int k = 0; k < n * n; ++k) c[size_t(T.zz[size_t(k)])] = double(q[L.pos + size_t(k)]) * s;
        for (int rr = 0; rr < n; ++rr)
            for (int x = 0; x < n; ++x) {
                double a = 0;
                for (int k = 0; k < n; ++k) a += c[size_t(rr * n + k)] * T.D[size_t(k * n + x)];
                tmp[size_t(rr * n + x)] = a;
            }
        const int y0 = L.cy * cs, x0 = L.cx * cs;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                double a = 0;
                for (int k = 0; k < n; ++k) a += T.D[size_t(k * n + y)] * tmp[size_t(k * n + x)];
                r[size_t(y0 + y) * size_t(W) + size_t(x0 + x)] = a;
            }
    }
}

// GSR9 / GSRA: gsq_cpp/mix.hpp drives this decoder bit by bit.
struct MixIO {
    gsq::detail::Decoder* d;
    static constexpr bool DEC = true;
    int bit(int p1, int) {
        const int y = d->value(4096) < uint64_t(p1) ? 1 : 0;
        if (y) d->narrow(0, uint64_t(p1), 4096);
        else d->narrow(uint64_t(p1), 4096, 4096);
        return y;
    }
    uint64_t raw(uint64_t, int k) { return uint64_t(d->raw(unsigned(k))); }
};

template <class V> V rd(const uint8_t* p) { V v; std::memcpy(&v, p, sizeof v); return v; }
}  // namespace detail

inline std::vector<uint8_t> decode(const std::vector<uint8_t>& buf, int* out_w, int* out_h) {
    using namespace detail;
    const size_t HEAD = 4 + 2 + 2 + 4 + 4 + 5 * 4 + 4;
    int scheme = -1;   // 0..2 = GSR2..GSR4 (8x8); 3..8 = GSR5..GSRA (8/16/32 quadtree; 4/6/8 DC prediction, 5/6 causal activity, 7/8 mixing coder); 9/10 = GSRB/GSRC (GSR9/GSRA with 4x4 leaves)
    const char* names[11] = {"GSR2", "GSR3", "GSR4", "GSR5", "GSR6", "GSR7", "GSR8", "GSR9", "GSRA", "GSRB", "GSRC"};
    if (buf.size() >= HEAD)
        for (int i = 0; i < 11; ++i)
            if (std::memcmp(buf.data(), names[i], 4) == 0) scheme = i;
    if (scheme < 0) throw std::runtime_error("not a GSR2..GSRC file");
    const bool tree = scheme >= 3;
    const int pad = tree ? 32 : 8;
    const uint8_t* p = buf.data();
    const int H0 = rd<uint16_t>(p + 4), W0 = rd<uint16_t>(p + 6);
    const int H = (H0 + pad - 1) / pad * pad, W = (W0 + pad - 1) / pad * pad;   // padded (edge pixels repeated)
    const float step = rd<float>(p + 8), chroma = rd<float>(p + 12);
    uint32_t edges[5];
    for (int i = 0; i < 5; ++i) edges[i] = rd<uint32_t>(p + 16 + 4 * i);
    const size_t n = rd<uint32_t>(p + 36);
    if (buf.size() < HEAD + n) throw std::runtime_error("bad GSR2 header");
    const size_t px = size_t(H) * size_t(W);
    std::vector<uint8_t> base(px * 3, 128);
    if (n) {   // the base exactly as gsq_view writes it, padded by repeating its edge pixels
        gsq::Blobs B = gsq::decode(std::vector<uint8_t>(buf.begin() + HEAD, buf.begin() + long(HEAD + n)));
        int w, h;
        std::vector<float> img = gsq::render(B, 1.f, &w, &h);
        if (w != W0 || h != H0) throw std::runtime_error("base size differs");
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    float v = img[(size_t(std::min(y, H0 - 1)) * size_t(W0) + size_t(std::min(x, W0 - 1))) * 3 + size_t(c)];
                    base[(size_t(y) * size_t(W) + size_t(x)) * 3 + size_t(c)] = uint8_t(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f);
                }
    }
    // integer activity per block (resid._energy) -> bucket
    const size_t bw = size_t(W) / 8, nb = px / 64;
    std::vector<int> act(nb);
    auto Y = [&](int y, int x) { const uint8_t* q = &base[(size_t(y) * size_t(W) + size_t(x)) * 3]; return int64_t(q[0]) + 2 * q[1] + q[2]; };
    for (size_t b = 0; b < nb; ++b) {
        int y0 = int(b / bw) * 8, x0 = int(b % bw) * 8;
        int64_t e = 0;
        for (int y = y0; y < y0 + 8; ++y)
            for (int x = x0; x < x0 + 8; ++x) {
                if (x > x0) e += std::llabs(Y(y, x) - Y(y, x - 1));
                if (y > y0) e += std::llabs(Y(y, x) - Y(y - 1, x));
            }
        int a = 0;
        while (a < 5 && uint64_t(e) > edges[a]) ++a;   // numpy searchsorted (left)
        act[b] = a;
    }
    gsq::detail::Decoder d(buf.data() + HEAD + n, buf.size() - HEAD - n);
    const Tables& t = T();
    const float s0 = step, s1 = step * chroma;
    std::vector<double> res[3];
    if (tree) {
        const int cs = scheme >= 9 ? 4 : 8;
        const int bh = H / cs, bwi = W / cs;
        std::vector<int> sz;
        if (cs == 4) {
            sz.assign(size_t(bh) * size_t(bwi), 0);
            MixIO io{&d};
            gsmix::part_walk(io, sz.data(), bh, bwi, cs);
        } else {
            sz = partition(d, bh, bwi);
        }
        std::vector<Leaf> lv = leaves(sz, bh, bwi, cs);
        std::vector<int> ids(sz.size());
        for (size_t i = 0; i < lv.size(); ++i)
            for (int y = 0; y < lv[i].n / cs; ++y)
                for (int x = 0; x < lv[i].n / cs; ++x) ids[size_t(lv[i].cy + y) * size_t(bwi) + size_t(lv[i].cx + x)] = int(i);
        std::vector<int32_t> mags[3];
        std::vector<int64_t> qs[3];
        const bool dcp = scheme == 4 || scheme == 6 || scheme == 8 || scheme == 10;
        for (int ch = 0; ch < 3; ++ch) {
            const double s = ch == 0 ? double(s0) : double(s1);
            std::vector<int64_t>& q = qs[ch];
            if (scheme >= 7) {
                q.assign(sz.size() * size_t(cs * cs), 0);
                mags[ch].assign(sz.size(), 0);
                MixIO io{&d};
                gsmix::Model M;
                gsmix::walk(M, io, dcp ? 1 : 0, ch, q.data(), ch > 0 ? qs[0].data() : nullptr, ch == 2 ? qs[1].data() : nullptr,
                            sz.data(), bh, bwi, mags[ch].data(), ch > 0 ? mags[0].data() : nullptr,
                            [](const gsmix::Feat&, int64_t, int64_t) { return int64_t(0); }, cs);
            } else {
                coefficients5(d, q, sz, lv, bwi, act, dcp, scheme >= 5 ? 2 : 0, mags[ch], ch > 0 ? &mags[0] : nullptr);
            }
            res[ch].assign(px, 0.0);
            place(q, lv, s, res[ch], W, cs);
            deblock(res[ch], H, W, s, &ids, cs);
        }
    }
    for (int ch = 0; ch < 3 && !tree; ++ch) {
        const double s = ch == 0 ? double(s0) : double(s1);
        std::vector<int64_t> q;
        coefficients(d, q, nb, bw, act, scheme);
        res[ch].assign(px, 0.0);
        for (size_t b = 0; b < nb; ++b) {
            double c[8][8] = {};
            for (int k = 0; k < 64; ++k) c[t.zz[k] / 8][t.zz[k] % 8] = double(q[b * 64 + size_t(k)]) * s;
            double tmp[8][8];
            for (int r = 0; r < 8; ++r)          // tmp = C @ D   (columns)
                for (int x = 0; x < 8; ++x) {
                    double a = 0;
                    for (int k = 0; k < 8; ++k) a += c[r][k] * t.D[k][x];
                    tmp[r][x] = a;
                }
            int y0 = int(b / bw) * 8, x0 = int(b % bw) * 8;
            for (int y = 0; y < 8; ++y)          // D^T @ tmp  (rows)
                for (int x = 0; x < 8; ++x) {
                    double a = 0;
                    for (int k = 0; k < 8; ++k) a += t.D[k][y] * tmp[k][x];
                    res[ch][size_t(y0 + y) * size_t(W) + size_t(x0 + x)] = a;
                }
        }
        deblock(res[ch], H, W, s);
    }
    std::vector<uint8_t> out(size_t(H0) * size_t(W0) * 3);
    for (int y = 0; y < H0; ++y)
        for (int x = 0; x < W0; ++x) {
            const size_t i = size_t(y) * size_t(W) + size_t(x), o = size_t(y) * size_t(W0) + size_t(x);
            const double Yv = res[0][i], co = res[1][i], cg = res[2][i];
            const double rgb[3] = {Yv + co - cg, Yv + cg, Yv - co - cg};
            for (int c = 0; c < 3; ++c)
                out[o * 3 + size_t(c)] = uint8_t(std::clamp(std::nearbyint(double(base[i * 3 + size_t(c)]) + rgb[c]), 0.0, 255.0));
        }
    *out_w = W0;
    *out_h = H0;
    return out;
}
}  // namespace gsr
#pragma GCC pop_options
