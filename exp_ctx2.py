"""Richer contexts for the GSR2 coefficient coder (ideal adaptive code lengths
on the same quantised coefficients, so only the bits change).

  current   band x activity x nonzeros so far (0,1,2+) x left+upper block (0,1,2+)
  intra     + magnitude of the already coded neighbours inside the block:
            |(u-1,v)| + |(u,v-1)| + |(u-1,v-1)|, buckets 0,1,2,3-4,5+
  intra-nz  intra, without the nonzeros-so-far term
  eob       intra + the position of the last nonzero coefficient is coded
            first (context: activity, left/upper block's position bucket) and
            nothing after it
Residuals of the 1,600-blob base on 6 Kodak pictures at 5 steps.
usage: python exp_ctx2.py"""
import numpy as np
from PIL import Image

from bench import OUT, ROOT
from gsimg import resid, sq

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (3.5, 7.0, 14.0, 28.0, 40.0)
INC = 24.0
U = (resid.ZZ % 8)
V = (resid.ZZ // 8)
POS = {(u, v): k for k, (u, v) in enumerate(zip(U, V))}
NB_IDX = [[POS[(u - du, v - dv)] for du, dv in ((1, 0), (0, 1), (1, 1)) if u - du >= 0 and v - dv >= 0]
          for u, v in zip(U, V)]


def adaptive(sym, ctx, alpha):
    total = 0.0
    for c in np.unique(ctx):
        s = sym[ctx == c]
        order = np.argsort(s, kind="stable")
        ss = s[order]
        first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        seen = np.empty(len(s))
        seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
        total += -np.log2((1 + INC * seen) / (alpha + INC * np.arange(len(s)))).sum()
    return total


BASEQ = None   # per (nb, 64) zigzag: |base DCT coefficient| / step, set per channel in main


def bits(q, act, bw, scheme):
    """q (nb, 64) zigzag order, raster blocks."""
    nb = len(q)
    m = np.abs(q)
    band = np.broadcast_to(resid.BAND, m.shape)
    nzb = np.minimum(np.cumsum(m != 0, 1) - (m != 0), 2)
    left = np.zeros_like(m)
    up = np.zeros_like(m)
    idx = np.arange(nb)
    left[idx % bw > 0] = m[idx[idx % bw > 0] - 1]
    up[bw:] = m[:-bw]
    nbr = np.minimum(left + up, 2)
    a = np.broadcast_to(act[:, None], m.shape)
    ctx = band * 6 + a
    if scheme in ("current", "intra", "eob"):
        ctx = ctx * 3 + nzb
    ctx = ctx * 3 + nbr
    if scheme != "current":
        intra = np.zeros_like(m)
        for k, nbs in enumerate(NB_IDX):
            for j in nbs:
                intra[:, k] += m[:, j]
        if scheme == "intra-fine":
            ib = np.select([intra == 0, intra == 1, intra == 2, intra == 3, intra <= 5, intra <= 8], [0, 1, 2, 3, 4, 5], 6)
            ctx = ctx * 7 + ib
        elif scheme == "joint":       # one magnitude sum over in-block and neighbour-block positions
            t = intra + left + up
            ib = np.select([t == 0, t == 1, t == 2, t == 3, t <= 5, t <= 8], [0, 1, 2, 3, 4, 5], 6)
            ctx = (band * 6 + a) * 7 + ib
        elif scheme in ("joint-base", "joint-base4"):
            t = intra + left + up
            ib = np.select([t == 0, t == 1, t == 2, t == 3, t <= 5, t <= 8], [0, 1, 2, 3, 4, 5], 6)
            if scheme == "joint-base":
                bb = np.select([BASEQ < 0.5, BASEQ < 2], [0, 1], 2)
                ctx = ((band * 6 + a) * 7 + ib) * 3 + bb
            else:
                bb = np.select([BASEQ < 0.25, BASEQ < 1, BASEQ < 4], [0, 1, 2], 3)
                ctx = ((band * 6 + a) * 7 + ib) * 4 + bb
        elif scheme == "joint-band6":
            t = intra + left + up
            ib = np.select([t == 0, t == 1, t == 2, t == 3, t <= 5, t <= 8], [0, 1, 2, 3, 4, 5], 6)
            uv = np.broadcast_to(U + V, m.shape)
            b6 = np.select([uv == 0, uv == 1, uv == 2, uv <= 4, uv <= 7], [0, 1, 2, 3, 4], 5)
            ctx = (b6 * 6 + a) * 7 + ib
        else:
            ib = np.select([intra == 0, intra == 1, intra == 2, intra <= 4], [0, 1, 2, 3], 4)
            ctx = ctx * 5 + ib
    keep = np.ones(m.shape, bool)
    extra = 0.0
    if scheme == "eob":
        last = np.where((m != 0).any(1), 63 - np.argmax((m != 0)[:, ::-1], 1), -1)   # -1: empty block
        keep = np.arange(64)[None, :] <= last[:, None]
        lb = np.digitize(last, [-1, 0, 3, 9, 20, 40])           # neighbour's last-position bucket
        nl = np.zeros(nb, np.int64)
        nl[idx % bw > 0] = lb[idx[idx % bw > 0] - 1]
        extra = adaptive(last + 1, act * 7 + nl, 65)
    sym = np.minimum(m, 15)[keep]
    b = adaptive(sym, ctx[keep], 16) + extra
    esc = m[m >= 15] - 15
    return b + (2 * np.floor(np.log2(esc + 1)) + 1).sum() + (m > 0).sum()


def main():
    schemes = ("current", "joint", "joint-base", "joint-base4")
    tot = {s: 0.0 for s in schemes}
    for name in NAMES:
        img = np.asarray(Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB"))
        g = (OUT / f"{name}_1600_research.gsq").read_bytes()
        g = sq.compact_headers(g) if g[:4] == sq.MAGIC else g
        base = resid.render_base(g)
        e = resid._energy(base)
        act = np.searchsorted(np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95]).astype(np.uint32), e)
        res = resid._ycc(img.astype(np.float64) - base)
        W = img.shape[1]
        row = {s: 0.0 for s in schemes}
        for step in STEPS:
            steps = resid._steps(step, 1.15)
            bres = resid._ycc(base.astype(np.float64) - 128.0)
            for ch in range(3):
                global BASEQ
                BASEQ = np.abs(resid._blocks(bres[ch])[:, resid.ZZ]) / steps[ch]
                c = resid._blocks(res[ch])[:, resid.ZZ]
                q = (np.sign(c) * np.floor(np.abs(c) / steps[ch] + 0.5 - resid.DEADZONE)).astype(np.int64)
                for s in schemes:
                    row[s] += bits(q, act, W // 8, s)
        for s in schemes:
            tot[s] += row[s]
        print(name, " ".join(f"{s} {100 * (row[s] / row['current'] - 1):+.2f}%" for s in schemes[1:]), flush=True)
    print("total:", " ".join(f"{s} {100 * (tot[s] / tot['current'] - 1):+.2f}%" for s in schemes[1:]))


if __name__ == "__main__":
    main()
