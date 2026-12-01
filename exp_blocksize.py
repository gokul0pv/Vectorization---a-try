"""How much could a 16x16 transform add to GSR2? Estimate on the residual
of a 1,600-blob base: per 16x16 area, the encoder picks four 8x8 DCTs or one
16x16 DCT by size + distortion (J = SSE + lam * bits, lam = 0.25 * step^2),
with ideal adaptive code lengths (contexts: band, nonzeros so far, left and
upper neighbour, one flag per area). Compared with 8x8 only, by BD-rate on
the same 6 pictures as exp_gsr2_tune.py.
usage: python exp_blocksize.py"""
import math

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid, sq

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0)
INC = 24.0


def dct(n):
    k = np.arange(n)
    m = np.sqrt(2 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] /= np.sqrt(2)
    return m


def zz_band(n):
    u, v = np.meshgrid(np.arange(n), np.arange(n))
    zz = np.argsort((u + v).ravel() * n * n + v.ravel(), kind="stable")
    s = (u + v).ravel() * 8 / n                     # same frequency scale as 8x8
    band = np.select([s == 0, s <= 2, s <= 6], [0, 1, 2], 3)
    return zz, band[zz]


def blocks(x, n):
    H, W = x.shape
    D = dct(n)
    b = x.reshape(H // n, n, W // n, n).transpose(0, 2, 1, 3).reshape(-1, n, n)
    return (D @ b @ D.T).reshape(-1, n * n)


def unblocks(c, n, H, W):
    D = dct(n)
    b = D.T @ c.reshape(-1, n, n) @ D
    return b.reshape(H // n, W // n, n, n).transpose(0, 2, 1, 3).reshape(H, W)


def per_symbol_bits(sym, ctx, alpha=16):
    """Ideal adaptive code length of every symbol (one model per context)."""
    out = np.empty(len(sym))
    for c in np.unique(ctx):
        i = np.flatnonzero(ctx == c)
        s = sym[i]
        order = np.argsort(s, kind="stable")
        ss = s[order]
        first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        seen = np.empty(len(s))
        seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
        out[i] = -np.log2((1 + INC * seen) / (alpha + INC * np.arange(len(s))))
    return out


def coef_bits(q, n, bw):
    """q (nb, n*n) zigzag order, raster blocks; bits per block (ideal)."""
    zz, band = zz_band(n)
    nb = len(q)
    m = np.abs(q)
    nzb = np.minimum(np.cumsum(m != 0, 1) - (m != 0), 2)
    left = np.zeros_like(m)
    up = np.zeros_like(m)
    idx = np.arange(nb)
    left[idx % bw > 0] = m[idx[idx % bw > 0] - 1]
    up[bw:] = m[:-bw]
    ctx = ((np.broadcast_to(band, m.shape) * 3 + nzb) * 3 + np.minimum(left + up, 2)) + (0 if n == 8 else 1000)
    sym = np.minimum(m, 15).ravel()
    b = per_symbol_bits(sym, ctx.ravel()).reshape(m.shape)
    esc = np.maximum(m - 15, 0)
    b += np.where(m >= 15, 2 * np.floor(np.log2(esc + 1)) + 1, 0) + (m > 0)
    return b.sum(1)


def quant(c, s):
    return (np.sign(c) * np.floor(np.abs(c) / s + 0.5 - resid.DEADZONE)).astype(np.int64)


def run(ref, base, base_bytes, adaptive):
    H, W = ref.shape[:2]
    res = resid._ycc(ref.astype(np.float64) - base)
    pts = []
    for step in STEPS:
        rec = np.empty_like(res)
        bits = 0.0
        for ch in range(3):
            s = step * (1.0 if ch == 0 else 1.15)
            # 8x8 everywhere, grouped by 16x16 area
            zz8, _ = zz_band(8)
            c8 = blocks(res[ch], 8)
            q8 = quant(c8, s)
            b8 = coef_bits(q8[:, zz8], 8, W // 8)
            r8 = unblocks(q8 * s, 8, H, W)
            if not adaptive:
                bits += b8.sum()
                rec[ch] = r8
                continue
            zz16, _ = zz_band(16)
            c16 = blocks(res[ch], 16)
            q16 = quant(c16, s)
            b16 = coef_bits(q16[:, zz16], 16, W // 16)
            r16 = unblocks(q16 * s, 16, H, W)
            # per 16x16 area: sum the four 8x8 blocks
            a8 = b8.reshape(H // 16, 2, W // 16, 2).sum((1, 3)).ravel()
            e8 = ((res[ch] - r8) ** 2).reshape(H // 16, 16, W // 16, 16).sum((1, 3)).ravel()
            e16 = ((res[ch] - r16) ** 2).reshape(H // 16, 16, W // 16, 16).sum((1, 3)).ravel()
            lam = 0.25 * s * s
            use16 = e16 + lam * b16 < e8 + lam * a8
            bits += np.where(use16, b16, a8).sum() + len(use16)          # + 1 bit per area flag
            m = np.repeat(np.repeat(use16.reshape(H // 16, W // 16), 16, 0), 16, 1)
            rec[ch] = np.where(m, r16, r8)
        out = np.clip(np.rint(base + resid._rgb(rec)), 0, 255)
        pts.append((base_bytes + bits / 8 + 40, 10 * math.log10(255 ** 2 / ((out - ref) ** 2).mean())))
    return pts


def main():
    gains = []
    for name in NAMES:
        ref = np.asarray(Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB")).astype(np.float64)
        g = (OUT / f"{name}_1600_research.gsq").read_bytes()
        g = sq.compact_headers(g) if g[:4] == sq.MAGIC else g
        base = resid.render_base(g).astype(np.float64)
        a = envelope(run(ref, base, len(g), False))
        b = envelope(run(ref, base, len(g), True))
        gains.append(bd_rate(a, b))
        print(f"{name}: 8x8 or 16x16 per area vs 8x8 only: {gains[-1]:+.2f}% BD-rate", flush=True)
    print(f"mean {np.mean(gains):+.2f}%")


if __name__ == "__main__":
    main()
