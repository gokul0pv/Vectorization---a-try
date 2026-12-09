"""Would 4x4 transforms or transform skip help GSRA on posters and flat art?
Estimate only (no file format change): no blob base, YCoCg residual on
mid-grey, per 32x32 area a bottom-up partition from the allowed leaf kinds by
J = SSE + LAM_SPLIT * step^2 * bits, with gsimg/tree.py's ideal adaptive code
length estimate. Leaf kinds: DCT 4/8/16/32 and "skip" (identity transform,
pixels coded directly, raster order) at 4 and 8. The chosen leaves' SSE and
estimated bits make one curve per config; BD-rate against the GSRA set
(8/16/32 DCT).
usage: python exp_small.py [names...]"""
import math
import sys

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid, tree

STEPS = (2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0)
NAMES = ("commons_14", "kodim05", "kodim13", "kodim23", "commons_07", "nasa_06")
CONFIGS = {
    "dct 8-32": ("d8", "d16", "d32"),
    "+dct4": ("d4", "d8", "d16", "d32"),
    "+skip8": ("d8", "s8", "d16", "d32"),
    "+dct4 +skip4/8": ("d4", "s4", "d8", "s8", "d16", "d32"),
}


def _tab(kind):
    n = int(kind[1:])
    if kind[0] == "d":
        D, zz, _, band = tree._tables(n)
        return D, zz, band
    return np.eye(n), np.arange(n * n), np.full(n * n, 3)


TABS = {k: _tab(k) for k in ("d4", "s4", "d8", "s8", "d16", "d32")}


def leaf_cost(res, steps, kind):
    """Per n x n block (grid of that size): J, SSE, bits; shape (H/n, W/n)."""
    D, zz, band = TABS[kind]
    n = len(D)
    H, W = res.shape[1:]
    Jt = Et = Bt = 0.0
    for ch in range(3):
        b = res[ch].reshape(H // n, n, W // n, n).transpose(0, 2, 1, 3).reshape(-1, n, n)
        c = (D @ b @ D.T).reshape(-1, n * n)[:, zz]
        s = steps[ch]
        q = np.sign(c) * np.floor(np.abs(c) / s + 0.5 - resid.DEADZONE)
        e = ((c - q * s) ** 2).sum(1)
        old = tree.T.get(n)
        tree.T[n] = (D, zz, None, band)
        try:
            bits = tree._est_bits(q.astype(np.int64), n, W // n, kind[0] == "d")
        finally:
            if old is None:
                del tree.T[n]
            else:
                tree.T[n] = old
        Et = Et + e
        Bt = Bt + bits
    Jt = Et + tree.LAM_SPLIT * steps[0] ** 2 * Bt
    sh = (H // n, W // n)
    return Jt.reshape(sh), Et.reshape(sh), Bt.reshape(sh)


def four(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).sum((1, 3))


def point(res, step, kinds):
    steps = resid._steps(step, 1.15)
    cost = {k: leaf_cost(res, steps, k) for k in kinds}
    lam = tree.LAM_SPLIT * steps[0] ** 2
    best = None    # (E, B) per block at the current size
    for n in (4, 8, 16, 32):
        here = [cost[k] for k in kinds if int(k[1:]) == n]
        if not here:
            continue
        sel = math.log2(len(here))                  # which kind, at a fixed cost
        i = np.stack([h[0] for h in here]).argmin(0)[None]
        E = np.take_along_axis(np.stack([h[1] for h in here]), i, 0)[0]
        B = np.take_along_axis(np.stack([h[2] for h in here]), i, 0)[0] + sel
        if best is not None:                        # split flag on both sides
            se, sb = four(best[0]), four(best[1])
            use = E + lam * B <= se + lam * sb
            E, B = np.where(use, E, se), np.where(use, B, sb) + 1
        best = (E, B)
    best = (None, best[0], best[1])
    H, W = res.shape[1:]
    bytes_ = best[2].sum() / 8 + 24
    mse = best[1].sum() / (H * W * 3)   # YCoCg-domain SSE, close enough for ranking
    return bytes_, 10 * math.log10(255 ** 2 / max(mse, 1e-9))


def main():
    names = sys.argv[1:] or NAMES
    tot = {k: [] for k in CONFIGS if k != "dct 8-32"}
    for name in names:
        p = ROOT / "kodak" / f"{name}.png"
        img = np.asarray(Image.open(p if p.exists() else OUT / f"{name}_orig.png").convert("RGB"))
        x = resid._pad(img.astype(np.float64), 32) - 128.0
        res = resid._ycc(x)
        curves = {k: envelope([point(res, s, kinds) for s in STEPS]) for k, kinds in CONFIGS.items()}
        ref = curves["dct 8-32"]
        row = []
        for k in tot:
            r = bd_rate(ref, curves[k])
            tot[k].append(r)
            row.append(f"{k} {r:+5.1f}%")
        print(f"{name:12s} " + " | ".join(row), flush=True)
    print("mean         " + " | ".join(f"{k} {np.mean(v):+5.1f}%" for k, v in tot.items()))


if __name__ == "__main__":
    main()
