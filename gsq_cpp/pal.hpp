// pal.hpp - GSP1, a colour-index coder for screenshots and flat art, shared by
// the encoder (gsimg/ac_native.cpp pal_put) and the decoder (gsq_view), so
// both run the very same integer code.
//
// Pixels in raster order. Each pixel is one of:
//   - a repeat of a neighbour's colour: the distinct colours of W, N, NE, NW,
//     WW, NN in that order are tried one by one ("is it this one?");
//   - a colour seen before (not among the neighbours): its index in the list
//     of colours in order of first appearance, MSB first;
//   - a new colour: G, R - G, B - G as differences from the left pixel (or the
//     one above), each as a binarised magnitude and a sign.
// Every yes/no decision is a logistic mix of adaptive counters under several
// contexts (gsmix::Model of mix.hpp): the equality pattern of the neighbours,
// their colour ids, how the neighbours themselves were coded, run lengths.
// GSP2 (ver 2) adds a match model: the colour that followed the last place
// with the same 2-D neighbourhood (10 neighbours' ids, else 4) is offered as
// one more candidate, and whether a candidate is that colour (and how long the
// match has held) is a context. Repeated glyphs, rows and icons get cheap.
// Lossy (encoder only, lam > 0): per pixel the option with the least
// squared RGB error + lam * bits, the bits estimated from the live model:
// each neighbour colour, the nearest seen colour, or the exact colour.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "mix.hpp"

namespace gspal {
using gsmix::Model;

// Bit-cost estimator (encoder only): nothing is written, the model is not updated.
struct CostIO {
    static constexpr bool DEC = false;
    double bits = 0;
    int bit(int p1, int y) {
        bits += gsmix::cost_tab()[size_t(y ? p1 : 4096 - p1)];
        return y;
    }
    uint64_t raw(uint64_t v, int k) { bits += k; return v; }
};

// Forwards to the real coder and counts the bits spent (for per-pixel costs).
template <class IO>
struct Track {
    IO& in;
    double bits = 0;
    static constexpr bool DEC = IO::DEC;
    int bit(int p1, int y) {
        y = in.bit(p1, y);
        bits += gsmix::cost_tab()[size_t(y ? p1 : 4096 - p1)];
        return y;
    }
    uint64_t raw(uint64_t v, int k) { bits += k; return in.raw(v, k); }
};

template <class IO>
int cbit(Model& M, IO& io, const uint64_t* ctx, int nin, int mix, int actx, int mix2, int y) {
    Model::Pred P;
    M.predict(P, ctx, nin, mix, actx, mix2);
    y = io.bit(P.p1, IO::DEC ? 0 : y);
    if constexpr (!std::is_same_v<IO, CostIO>) M.update(P, y);
    return y;
}

inline uint64_t hv(std::initializer_list<int64_t> v) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (int64_t x : v) h = Model::hash(h ^ uint64_t(x + 0x1000));
    return h;
}

// Signed value: |v| > 0, > 1, ... > 14 under contexts, Exp-Golomb of |v| - 15, sign.
template <class IO>
int64_t code_signed(Model& M, IO& io, int kind, uint64_t c1, uint64_t c2, int64_t v, int mb = 900, int salt = 0) {
    const int64_t a_in = v < 0 ? -v : v;
    int64_t a = 0;
    uint64_t ctx[4];
    for (int j = 0; j < 15; ++j) {
        ctx[0] = hv({100 + salt, kind, j});
        ctx[1] = hv({101 + salt, kind, j, int64_t(c1)});
        ctx[2] = hv({102 + salt, kind, j, int64_t(c2)});
        ctx[3] = hv({103 + salt, kind, j, int64_t(c1), int64_t(c2)});
        const int y = cbit(M, io, ctx, 4, mb + kind * 16 + j, -1, -1, int(a_in > j));
        if (!y) break;
        a = j + 1;
    }
    if (a == 15) {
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
    ctx[0] = hv({110 + salt, kind});
    ctx[1] = hv({111 + salt, kind, int64_t(c1)});
    const int neg = cbit(M, io, ctx, 2, mb + 60 + kind, -1, -1, int(v < 0));
    return neg ? -a : a;
}

// rgb: H x W x 3 (encoder: the picture in, the decoded picture out; decoder:
// output). id: H x W colour ids (output). lam: 0 = lossless (encoder).
// pcost (optional, H x W, out): bits spent per pixel (encoder, for GSH1's tile choice).
// skip (optional, H x W): pixels not coded here (GSH1 hybrid: coded by the
// transform coder); they count as outside the picture and keep id -1.
// Returns the number of colours.
template <class IO>
int64_t walk(IO& io_in, int64_t H, int64_t W, uint8_t* rgb, int32_t* id, double lam, int ver = 1,
             const uint8_t* skip = nullptr, float* pcost = nullptr) {
    Track<IO> io{io_in};   // pcost (optional, H x W): bits spent on each pixel
    Model M;
    const bool v2 = ver >= 2;   // GSP2+: match model; GSP3: MED prediction of new colours
    const int SEEN = v2 ? 7 : 6, NEW = v2 ? 8 : 7, OUT = v2 ? 9 : 8, HB = v2 ? 10 : 9;   // "how" codes
    const int MS = v2 ? 1200 : 1000, MI = v2 ? 1230 : 1030, MN = v2 ? 1100 : 900;     // weight-set bases
    constexpr int TB = 20;                       // match tables: 2^TB positions
    std::vector<int32_t> tl(v2 ? size_t(1) << TB : 0, -1), ts(v2 ? size_t(1) << TB : 0, -1);
    int mlen = 0;
    std::vector<std::array<uint8_t, 3>> cols;
    std::vector<int32_t> lookup;                 // packed rgb -> id + 1 (encoder)
    if (!IO::DEC) lookup.assign(size_t(1) << 24, 0);
    std::vector<uint8_t> how(size_t(H * W), 0);  // 0..5 neighbour j, 6 seen, 7 new
    std::vector<int32_t> run(size_t(H * W), 0);  // pixels to the left with the same id
    auto at = [&](int64_t y, int64_t x) -> int32_t { return (y < 0 || x < 0 || x >= W) ? -1 : id[y * W + x]; };
    auto hw = [&](int64_t y, int64_t x) -> int { return (y < 0 || x < 0 || x >= W) ? OUT : how[size_t(y * W + x)]; };
    auto err = [&](const uint8_t* p, int32_t c) {
        int64_t e = 0;
        for (int k = 0; k < 3; ++k) { const int64_t d = int64_t(p[k]) - cols[size_t(c)][size_t(k)]; e += d * d; }
        return e;
    };
    for (int64_t y = 0; y < H; ++y)
        for (int64_t x = 0; x < W; ++x) {
            const int64_t i = y * W + x;
            uint8_t* px = rgb + i * 3;
            const double bits0 = io.bits;
            if (skip && skip[i]) {
                id[i] = -1;
                how[size_t(i)] = uint8_t(OUT);
                mlen = 0;
                continue;
            }
            const int32_t w = at(y, x - 1), n = at(y - 1, x), ne = at(y - 1, x + 1), nw = at(y - 1, x - 1),
                          ww = at(y, x - 2), nn = at(y - 2, x);
            const int32_t nb[6] = {w, n, ne, nw, ww, nn};
            int32_t cand[7];
            int nc = 0;
            for (int32_t c : nb) {
                if (c < 0) continue;
                bool dup = false;
                for (int k = 0; k < nc; ++k) dup |= cand[k] == c;
                if (!dup) cand[nc++] = c;
            }
            int p6 = 0;
            const int32_t pr[6][2] = {{w, n}, {w, nw}, {w, ne}, {n, nw}, {n, ne}, {nw, ne}};
            for (int k = 0; k < 6; ++k) p6 |= int(pr[k][0] >= 0 && pr[k][0] == pr[k][1]) << k;
            const int hW = hw(y, x - 1), hN = hw(y - 1, x), hNE = hw(y - 1, x + 1), hNW = hw(y - 1, x - 1);
            const int rW = x > 0 ? std::min(run[size_t(i - 1)], 15) : 0;
            const int rN = y > 0 ? std::min(run[size_t(i - W)], 15) : 0;
            int32_t m = -1;   // match model (GSP2)
            uint64_t hl = 0, hs = 0;
            if (v2) {
                hl = hv({200, w, ww, nw, n, ne, nn, at(y - 2, x + 1), at(y - 1, x - 2), at(y - 1, x + 2), at(y - 2, x - 1)}) >> (64 - TB);
                hs = hv({201, w, nw, n, ne}) >> (64 - TB);
                const int32_t pl = tl[size_t(hl)], ps = ts[size_t(hs)];
                m = pl >= 0 ? id[pl] : ps >= 0 ? id[ps] : -1;
                bool dup = m < 0;
                for (int k = 0; k < nc; ++k) dup |= cand[k] == m;
                if (!dup) cand[nc++] = m;
            }
            const int ml = std::min(mlen, 7);
            const int64_t ns = int64_t(cols.size());
            int lg = 0;
            while ((int64_t(1) << lg) < ns) ++lg;
            const int32_t pc = w >= 0 ? w : n;
            int pred[3], act[3];   // new-colour prediction and local activity per channel
            for (int c = 0; c < 3; ++c) {
                pred[c] = pc >= 0 ? cols[size_t(pc)][size_t(c)] : 128;
                act[c] = 0;
                if (ver >= 3 && w >= 0 && n >= 0 && nw >= 0) {   // GSP3: MED of W, N, NW (as LOCO-I)
                    const int a = cols[size_t(w)][size_t(c)], b = cols[size_t(n)][size_t(c)], d = cols[size_t(nw)][size_t(c)];
                    pred[c] = int(gsmix::med(a, b, d));
                    const int g = std::abs(a - d) + std::abs(b - d);
                    act[c] = g == 0 ? 0 : g < 4 ? 1 : g < 12 ? 2 : g < 32 ? 3 : g < 96 ? 4 : 5;
                }
            }
            const int pr0 = pred[0], pg = pred[1], pb = pred[2];

            // the three kinds of decision, as functions of the IO (real or cost estimate)
            auto cands = [&](auto& io2, int want) {
                uint64_t ctx[9];
                for (int k = 0; k < nc; ++k) {
                    const int32_t ck = cand[k];
                    ctx[0] = hv({1, k, p6});
                    ctx[1] = hv({2, k, p6, hW, hN});
                    ctx[2] = hv({3, k, w, n, ne});
                    ctx[3] = v2 ? hv({4, k, int(ck == m), ml, nc, int(m == w)}) : hv({4, k, ck, nc});
                    ctx[4] = hv({5, k, w, nw, n, ne, ww, nn});
                    ctx[5] = hv({6, k, rW, p6 & 7});
                    ctx[6] = hv({7, k, hN, hNE, hW, hNW});
                    ctx[7] = hv({8, k, ck, w});
                    ctx[8] = hv({9, k, rN, p6, hNE});
                    const int mix = k * 64 + p6, mix2 = 384 + (k * HB + hW) * HB + hN;
                    if (cbit(M, io2, ctx, 9, mix, k < 6 ? mix : -1, mix2, int(want == k))) return k;
                }
                return -1;
            };
            auto seen_bit = [&](auto& io2, int y1) {
                uint64_t ctx[4] = {hv({20, nc, p6}), hv({21, hW, hN, nc}), hv({22, lg}), hv({23, w, n})};
                return cbit(M, io2, ctx, 4, MS + std::min(nc, 7), -1, MS + 10 + std::min(hW, 9), y1);
            };
            auto index = [&](auto& io2, int32_t target) {
                int64_t v = 0;
                uint64_t ctx[6];
                for (int b = lg - 1; b >= 0; --b) {   // MSB first; node = the prefix so far
                    const int64_t node = (int64_t(1) << (lg - 1 - b)) | (v >> (b + 1));
                    ctx[0] = hv({30, lg, node});
                    ctx[1] = hv({31, lg, node, w});
                    ctx[2] = hv({32, lg, node, n});
                    ctx[3] = hv({33, lg, node, w, n});
                    ctx[4] = hv({34, lg, node, ne});
                    ctx[5] = hv({35, lg, node, hW});
                    const int depth = std::min(lg - 1 - b, 15);
                    const int bit = cbit(M, io2, ctx, 6, MI + depth, -1, MI + 20 + depth, int((target >> b) & 1));
                    v |= int64_t(bit) << b;
                }
                return int32_t(v);
            };
            // GSP3 blend prediction: A + alpha / 16 * (B - A) for a pair of the first 4
            // distinct neighbour colours (anti-aliased edges are such blends)
            const int c4 = ver >= 3 ? std::min(nc, 4) : 0, npair = c4 * (c4 - 1) / 2;
            auto pair_of = [&](int k, int& a, int& b) {
                for (int u = 0, t = 0; u < c4; ++u)
                    for (int v = u + 1; v < c4; ++v, ++t)
                        if (t == k) { a = cand[u]; b = cand[v]; return; }
            };
            auto blend = [&](int k, int al, int* out) {
                int a, b;
                pair_of(k, a, b);
                for (int c = 0; c < 3; ++c)
                    out[c] = (cols[size_t(a)][size_t(c)] * (16 - al) + cols[size_t(b)][size_t(c)] * al + 8) >> 4;
            };
            // encoder: the pair and alpha whose blend is nearest (L1), as k * 17 + alpha; -1 none
            auto best_blend = [&](const uint8_t* p) {
                int bk = -1, be = 1 << 30;
                for (int k = 0; k < npair; ++k)
                    for (int al = 0; al <= 16; ++al) {
                        int q[3];
                        blend(k, al, q);
                        const int e = std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2]);
                        if (e < be) { be = e; bk = k * 17 + al; }
                    }
                return bk;
            };
            // bm: -1 = MED / W prediction, else k * 17 + alpha (encoder; the decoder reads it)
            auto newcol = [&](auto& io2, const uint8_t* p, int bm) {
                const bool v3 = ver >= 3;
                int P[3] = {pr0, pg, pb}, salt = 0, mb = MN;
                if (npair > 0) {
                    uint64_t ctx[3] = {hv({60, npair}), hv({61, npair, hW, hN}), hv({62, act[1]})};
                    const int use = cbit(M, io2, ctx, 3, 1400, -1, 1401 + std::min(hW, 9), int(bm >= 0));
                    if (use) {
                        int k = 0;
                        for (; k < npair - 1; ++k) {   // which pair: unary
                            uint64_t c2[2] = {hv({63, k, npair}), hv({64, k, npair, hW})};
                            if (cbit(M, io2, c2, 2, 1420 + k, -1, -1, int(bm / 17 == k))) break;
                        }
                        int al = 0;
                        for (int b = 4; b >= 0; --b) {   // alpha 0..16: 5 bits, MSB first
                            const int node = (1 << (4 - b)) | (al >> (b + 1));
                            uint64_t c3[3] = {hv({65, node}), hv({66, node, k}), hv({67, node, npair})};
                            al |= cbit(M, io2, c3, 3, 1430 + (4 - b), -1, -1, int(((bm % 17) >> b) & 1)) << b;
                        }
                        blend(k, std::min(al, 16), P);
                        salt = 1000;
                        mb = 1300;
                    }
                }
                int64_t dg = IO::DEC ? 0 : int64_t(p[1]) - P[1];
                dg = code_signed(M, io2, 0, uint64_t(v3 ? act[1] * 16 + std::min(hW, 15) : hW), uint64_t(nc), dg, mb, salt);
                const uint64_t ag = uint64_t(std::min<int64_t>(dg < 0 ? -dg : dg, 31));
                int64_t dr = IO::DEC ? 0 : (int64_t(p[0]) - P[0]) - dg;
                dr = code_signed(M, io2, 1, ag, v3 ? uint64_t(act[0] * 2 + (dg < 0)) : uint64_t(dg < 0), dr, mb, salt);
                int64_t db = IO::DEC ? 0 : (int64_t(p[2]) - P[2]) - dg;
                const uint64_t ar = uint64_t(std::min<int64_t>(dr < 0 ? -dr : dr, 31));
                db = code_signed(M, io2, 2, ag, v3 ? ar * 8 + uint64_t(act[2]) : ar, db, mb, salt);
                return std::array<uint8_t, 3>{uint8_t(P[0] + dr + dg), uint8_t(P[1] + dg), uint8_t(P[2] + db + dg)};
            };
            // encoder: MED or the best blend, whichever the model codes in fewer bits
            auto pick_mode = [&](const uint8_t* p) {
                const int bb = npair > 0 ? best_blend(p) : -1;
                if (bb < 0) return -1;
                CostIO c0, c1;
                newcol(c0, p, -1);
                newcol(c1, p, bb);
                return c1.bits < c0.bits ? bb : -1;
            };

            // encoder: what to code
            int want = -1;           // neighbour k, or 6 seen / 7 new
            int32_t target = -1;     // id for "seen"
            if (!IO::DEC) {
                const uint32_t key = uint32_t(px[0]) << 16 | uint32_t(px[1]) << 8 | px[2];
                const int32_t exact = lookup[key] - 1;
                for (int k = 0; k < nc && want < 0; ++k)
                    if (cand[k] == exact) want = k;
                if (want < 0) {
                    want = exact >= 0 ? SEEN : NEW;
                    target = exact;
                }
                if (lam > 0) {   // rate-distortion choice among the options
                    double best = 1e300;
                    int bw = want;
                    int32_t bt = target;
                    double pre = 0;   // bits of "no" for the neighbours before k
                    for (int k = 0; k < nc; ++k) {
                        CostIO ce;
                        cands(ce, k);
                        const double j = double(err(px, cand[k])) + lam * ce.bits;
                        if (j < best) { best = j; bw = k; bt = -1; }
                    }
                    CostIO none;
                    cands(none, -1);
                    pre = none.bits;
                    if (ns > 0) {   // nearest seen colour that is not a neighbour's
                        int32_t s = -1;
                        int64_t se = INT64_MAX;
                        for (int32_t c = 0; c < int32_t(ns); ++c) {
                            bool isn = false;
                            for (int k = 0; k < nc; ++k) isn |= cand[k] == c;
                            if (isn) continue;
                            const int64_t e = err(px, c);
                            if (e < se) { se = e; s = c; }
                        }
                        if (s >= 0) {
                            CostIO ce;
                            seen_bit(ce, 1);
                            index(ce, s);
                            const double j = double(se) + lam * (pre + ce.bits);
                            if (j < best) { best = j; bw = SEEN; bt = s; }
                        }
                    }
                    if (want == NEW) {
                        CostIO ce;
                        if (ns > 0) seen_bit(ce, 0);
                        newcol(ce, px, pick_mode(px));
                        const double j = lam * (pre + ce.bits);
                        if (j < best) { best = j; bw = NEW; bt = -1; }
                    }
                    want = bw;
                    target = bt;
                }
            }
            int32_t cid;
            const int got = cands(io, want);
            if (got >= 0) {
                cid = cand[got];
                how[size_t(i)] = uint8_t(got);
            } else if (ns > 0 && seen_bit(io, int(want == SEEN))) {
                cid = index(io, target);
                how[size_t(i)] = uint8_t(SEEN);
            } else {
                const std::array<uint8_t, 3> c = newcol(io, px, IO::DEC ? -1 : pick_mode(px));
                cid = int32_t(cols.size());
                cols.push_back(c);
                if (!IO::DEC) {
                    const uint32_t key = uint32_t(c[0]) << 16 | uint32_t(c[1]) << 8 | c[2];
                    if (!lookup[key]) lookup[key] = cid + 1;
                }
                how[size_t(i)] = uint8_t(NEW);
            }
            id[i] = cid;
            if (pcost) pcost[i] = float(io.bits - bits0);
            if (v2) {
                mlen = (m >= 0 && m == cid) ? mlen + 1 : 0;
                tl[size_t(hl)] = int32_t(i);
                ts[size_t(hs)] = int32_t(i);
            }
            run[size_t(i)] = (w == cid) ? (x > 0 ? run[size_t(i - 1)] + 1 : 0) : 0;
            for (int k = 0; k < 3; ++k) px[k] = cols[size_t(cid)][size_t(k)];   // the decoded colour
        }
    return int64_t(cols.size());
}
}  // namespace gspal
