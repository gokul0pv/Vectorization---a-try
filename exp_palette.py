"""Estimate: a palette (index map) coder for screenshots, ideal adaptive code
lengths, before building it. Each pixel is an index into the picture's
colour list. Per pixel: which of the distinct neighbour colours W, N, NW, NE
(in that order) it repeats, or "new"; context = the equality pattern of the
neighbours (+ whether W was new). A new colour: its index, adaptive over the
palette, context = W's index (colour transitions repeat: text on background).
Palette: 3 bytes per colour. Lossy points: the palette cut to K colours
(k-means in RGB, weighted by pixel count; pixels -> nearest).
usage: python exp_palette.py"""
import io
import json
import math

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope

INC = 24.0
NAMES = ("doc", "chart", "ui", "ui2")


def adaptive_bits(ctx, sym, alpha):
    """Ideal adaptive code length: per context, counts start at 1 per symbol, +INC per use."""
    out = np.empty(len(sym))
    key = ctx.astype(np.int64) * (alpha + 1) + sym
    for c in np.unique(ctx):
        i = np.flatnonzero(ctx == c)
        s = sym[i]
        k = key[i]
        order = np.argsort(k, kind="stable")
        ks = k[order]
        first = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
        seen = np.empty(len(s))
        seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
        out[i] = -np.log2((1 + INC * seen) / (alpha + INC * np.arange(len(s))))
    return out.sum()


def code_size(idx, P):
    """Bytes for the index map idx (H, W) with a palette of P colours."""
    H, W = idx.shape
    pad = np.full((H + 1, W + 2), -1, np.int64)
    pad[1:, 1:-1] = idx
    x = pad[1:, 1:-1]
    w, n, nw, ne = pad[1:, :-2], pad[:-1, 1:-1], pad[:-1, :-2], pad[:-1, 2:]
    cands = [w, n, nw, ne]
    sym = np.full(x.shape, -1)
    distinct = []
    for j, c in enumerate(cands):
        new = (c >= 0) & np.all([c != d for d in distinct], axis=0) if distinct else (c >= 0)
        distinct.append(np.where(new, c, -2))
    rank = np.zeros(x.shape, np.int64)
    for d in distinct:
        hit = (sym < 0) & (d == x)
        sym[hit] = rank[hit]
        rank += d >= 0
    esc = sym < 0
    sym[esc] = 4                                         # "new colour"
    pat = 0
    pairs = [(w, n), (w, nw), (w, ne), (n, nw), (n, ne), (nw, ne)]
    for k, (a, b) in enumerate(pairs):
        pat = pat + ((a == b) & (a >= 0)) * (1 << k)
    wesc = np.zeros(x.shape, np.int64)
    wesc[:, 1:] = esc[:, :-1]
    ctx = (pat * 5 + np.minimum(rank, 4)) * 2 + wesc
    bits = adaptive_bits(ctx.ravel(), sym.ravel(), 5)
    e = esc.ravel()
    wi = np.maximum(w.ravel()[e], -1) + 1
    bits += adaptive_bits(np.minimum(wi, 64), x.ravel()[e], P)
    return bits / 8 + 3 * P + 8


def kmeans(cols, wts, K, it=20):
    order = np.argsort(-wts)
    c = cols[order[:K]].astype(np.float64)
    for _ in range(it):
        d = ((cols[:, None, :] - c[None]) ** 2).sum(2)
        a = d.argmin(1)
        for k in range(K):
            m = a == k
            if m.any():
                c[k] = (cols[m] * wts[m, None]).sum(0) / wts[m].sum()
    return np.clip(np.rint(c), 0, 255), a


def main():
    cc = json.loads((OUT / "gsr2" / "curves_screens.json").read_text())
    rows = {}
    for name in NAMES:
        img = np.asarray(Image.open(ROOT / "testimgs" / f"{name}.png").convert("RGB")).astype(np.int64)
        flat = img.reshape(-1, 3)
        cols, inv, cnt = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        b = io.BytesIO()
        Image.fromarray(img.astype(np.uint8)).save(b, "WEBP", lossless=True)
        lossless = code_size(inv.reshape(img.shape[:2]), len(cols))
        pts = []
        for K in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            if K >= len(cols):
                continue
            c, a = kmeans(cols.astype(np.float64), cnt.astype(np.float64), K)
            rec = c[a[inv]]
            mse = ((rec - flat) ** 2).mean()
            pts.append((code_size(a[inv].reshape(img.shape[:2]), K), 10 * math.log10(255 ** 2 / mse)))
        ours = envelope(pts)
        avif = [tuple(p) for p in cc[name]["AVIF"]]
        r = bd_rate(avif, ours)
        rows[name] = dict(lossless=lossless, webp_lossless=b.tell(), points=ours, vs_avif=r)
        print(f"{name:5s} lossless est {lossless:7.0f} B (WebP lossless {b.tell()}) | lossy "
              + " ".join(f"{int(x)}B/{p:.1f}" for x, p in ours) + f" | vs AVIF {r if r is None else round(r, 1)}%", flush=True)
    (ROOT / "results" / "palette_estimate.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
