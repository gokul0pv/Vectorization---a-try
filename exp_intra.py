"""Would intra prediction help GSR3? Closed-loop estimate.

Blocks are coded in raster order. Each 8x8 block picks a predictor, the
prediction error is DCT'd, quantised (dead zone) and reconstructed, so later
blocks predict from decoded pixels exactly as a decoder would. Modes (YCoCg):
  0  base                         (GSR3 today)
  1  base + residual DC           mean of (rec - base) on the top row / left column
  2  base + residual vertical     (rec - base) of the row above, repeated down
  3  base + residual horizontal   (rec - base) of the column to the left
  4  pixel DC / 5 vertical / 6 horizontal (no base)
Mode choice per block: SSE + lam * estimated bits. Real coefficient bits come
from rc_put2 (GSR3 contexts), mode bits are ideal adaptive code lengths by
activity bucket. Both curves skip deblocking. 1,600-blob base, 6 Kodak pictures.
usage: python exp_intra.py [modes, e.g. 0123]"""
import math
import sys

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate
from gsimg import ac, resid, sq

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0)
D = resid.D


def est_bits(q):
    a = np.abs(q)
    return float(((a > 0) * (2.5 + 2 * np.log2(1 + a))).sum() + 0.3 * q.size / 3)


def adaptive_bits(sym, ctx, n):
    tot = 0.0
    counts = {}
    for s, c in zip(sym, ctx):
        k = counts.setdefault(c, np.ones(n))
        tot -= math.log2(k[s] / k.sum())
        k[s] += 1
    return tot


def run(img, base, step, modes):
    H, W, _ = img.shape
    X = resid._ycc(img.astype(np.float64))
    B = resid._ycc(base.astype(np.float64))
    R = np.zeros_like(X)
    steps = np.array(resid._steps(step, 1.15))[:, None, None]
    bh, bw = H // 8, W // 8
    qs = np.zeros((3, bh * bw, 64), np.int64)
    chosen = np.zeros(bh * bw, np.int64)
    lam = 0.15 * step ** 2
    for by in range(bh):
        for bx in range(bw):
            y0, x0 = by * 8, bx * 8
            xb = X[:, y0:y0 + 8, x0:x0 + 8]
            bb = B[:, y0:y0 + 8, x0:x0 + 8]
            top = R[:, y0 - 1, x0:x0 + 8] if by else None
            left = R[:, y0:y0 + 8, x0 - 1] if bx else None
            tb = B[:, y0 - 1, x0:x0 + 8] if by else None
            lb = B[:, y0:y0 + 8, x0 - 1] if bx else None
            best = None
            for m in modes:
                if m == 0:
                    p = bb
                elif m in (1, 4):
                    nb = []
                    if top is not None:
                        nb.append(top - tb if m == 1 else top)
                    if left is not None:
                        nb.append(left - lb if m == 1 else left)
                    if not nb:
                        continue
                    dc = np.concatenate(nb, 1).mean(1)[:, None, None]
                    p = bb + dc if m == 1 else np.broadcast_to(dc, bb.shape)
                elif m in (2, 5):
                    if top is None:
                        continue
                    t = (top - tb) if m == 2 else top
                    p = (bb if m == 2 else 0) + t[:, None, :]
                else:
                    if left is None:
                        continue
                    l = (left - lb) if m == 3 else left
                    p = (bb if m == 3 else 0) + l[:, :, None]
                c = D @ (xb - p) @ D.T
                q = np.sign(c) * np.floor(np.abs(c) / steps + 0.5 - resid.DEADZONE)
                r = p + D.T @ (q * steps) @ D
                j = ((r - xb) ** 2).sum() + lam * est_bits(q)
                if best is None or j < best[0]:
                    best = (j, m, q, r)
            _, m, q, r = best
            R[:, y0:y0 + 8, x0:x0 + 8] = r
            k = by * bw + bx
            qs[:, k] = q.reshape(3, 64)[:, resid.ZZ]
            chosen[k] = m
    e = resid._energy(base)
    act = np.searchsorted(np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95]).astype(np.uint32), e).astype(np.int32)
    enc = ac.Encoder()
    for ch in range(3):
        q = np.ascontiguousarray(qs[ch])
        ac._lib.rc_put2(enc.h, 1, q.ctypes.data, len(q), bw, act.ctypes.data, resid.BAND.ctypes.data,
                        resid.ZZ32.ctypes.data)
    nbytes = len(enc.finish())
    if len(modes) > 1:
        nbytes += adaptive_bits(chosen, act, 7) / 8
    rec = np.clip(np.rint(resid._rgb(R)), 0, 255)
    psnr = 10 * math.log10(255 ** 2 / ((rec - img) ** 2).mean())
    return nbytes, psnr, np.bincount(chosen, minlength=7)


def main():
    modes = [int(c) for c in (sys.argv[1] if len(sys.argv) > 1 else "0123456")]
    rows = []
    for name in NAMES:
        img = np.asarray(Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB"))
        g = (OUT / f"{name}_1600_research.gsq").read_bytes()
        g = sq.compact_headers(g) if g[:4] == sq.MAGIC else g
        base = resid.render_base(g)
        a, b, hist = [], [], np.zeros(7, np.int64)
        for s in STEPS:
            n0, p0, _ = run(img, base, s, [0])
            n1, p1, h = run(img, base, s, modes)
            a.append((n0, p0))
            b.append((n1, p1))
            hist += h
        a.sort()
        b.sort()
        r = bd_rate(a, b)
        rows.append(r)
        print(f"{name}: modes {modes} vs base only {r:+.2f}%  mode use {hist.tolist()}", flush=True)
    print(f"mean {np.mean(rows):+.2f}%")


if __name__ == "__main__":
    main()
