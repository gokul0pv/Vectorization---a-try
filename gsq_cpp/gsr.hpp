// gsr.hpp - decoder for GSR4 / GSR3 / GSR2 files (gsimg/resid.py): a .gsq blob base plus a
// DCT residual coded with the base as side information. C++17, needs gsq.hpp.
//
//   int w, h;  std::vector<uint8_t> rgb = gsr::decode(bytes, &w, &h);   // 8-bit RGB
//
// Matches the Python decoder within one 8-bit level (the DCT is done in
// double here and in numpy there; rounding of exact .5 values can differ).
#pragma once
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gsq.hpp"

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

// resid._deblock_axis on the vertical block edges of r (h x w, row-major)
inline void deblock_vertical(std::vector<double>& r, int h, int w, double step) {
    const double alpha = 1.0, beta = 0.5, tc = 0.25;
    for (int y = 0; y < h; ++y)
        for (int x = 8; x < w; x += 8) {
            double* row = &r[size_t(y) * size_t(w)];
            double p1 = row[x - 2], p0 = row[x - 1], q0 = row[x], q1 = row[x + 1];
            if (std::fabs(q0 - p0) < alpha * step && std::fabs(p1 - p0) < beta * step && std::fabs(q1 - q0) < beta * step) {
                double dlt = std::clamp((4 * (q0 - p0) + (p1 - q1)) / 8, -tc * step, tc * step);
                row[x - 1] = p0 + dlt;
                row[x] = q0 - dlt;
            }
        }
}

inline void deblock(std::vector<double>& r, int h, int w, double step) {
    deblock_vertical(r, h, w, step);
    std::vector<double> tr(r.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) tr[size_t(x) * size_t(h) + size_t(y)] = r[size_t(y) * size_t(w) + size_t(x)];
    deblock_vertical(tr, w, h, step);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) r[size_t(y) * size_t(w) + size_t(x)] = tr[size_t(x) * size_t(h) + size_t(y)];
}

template <class V> V rd(const uint8_t* p) { V v; std::memcpy(&v, p, sizeof v); return v; }
}  // namespace detail

inline std::vector<uint8_t> decode(const std::vector<uint8_t>& buf, int* out_w, int* out_h) {
    using namespace detail;
    const size_t HEAD = 4 + 2 + 2 + 4 + 4 + 5 * 4 + 4;
    int scheme = -1;
    if (buf.size() >= HEAD)
        for (int i = 0; i < 3; ++i)
            if (std::memcmp(buf.data(), i == 0 ? "GSR2" : i == 1 ? "GSR3" : "GSR4", 4) == 0) scheme = i;
    if (scheme < 0) throw std::runtime_error("not a GSR2/GSR3/GSR4 file");
    const uint8_t* p = buf.data();
    const int H0 = rd<uint16_t>(p + 4), W0 = rd<uint16_t>(p + 6);
    const int H = (H0 + 7) / 8 * 8, W = (W0 + 7) / 8 * 8;   // padded to whole blocks (edge pixels repeated)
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
    for (int ch = 0; ch < 3; ++ch) {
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
