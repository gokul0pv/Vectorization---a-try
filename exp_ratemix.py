"""Training rate model: one Laplace per channel (default) vs a 2-scale Laplace
mixture (GSQ_RATE_MIX=1). Same cached fits, same lambdas; compares the real
files (bytes, 8-bit PSNR) and BD-rate between the two curves.
usage: python exp_ratemix.py"""
import json
import math
import time

import numpy as np
import torch
from PIL import Image

from bench import ROOT, cached_fit, load, psnr8, to_t
from gsimg import sq
from gsimg.codec import render_decoded

CASES = [("kodim03", "kodak/kodim03.png", 8000, False), ("ribbons", "samples/ribbons/original.png", 4000, False),
         ("ui", "testimgs/ui.png", 8000, True)]
LAMS = (0.05, 0.2, 0.8)


def bd_rate(a, b):
    """Mean log-rate difference of b vs a over the shared PSNR range (piecewise linear)."""
    a, b = sorted(a, key=lambda r: r[1]), sorted(b, key=lambda r: r[1])
    lo, hi = max(a[0][1], b[0][1]), min(a[-1][1], b[-1][1])
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 50)
    ra = np.interp(grid, [p for _, p in a], [math.log(x) for x, _ in a])
    rb = np.interp(grid, [p for _, p in b], [math.log(x) for x, _ in b])
    return 100 * (math.exp((rb - ra).mean()) - 1)


def main():
    rows = []
    default = sq.RATE_MIX
    for name, path, n, small in CASES:
        im = load(ROOT / path, 512) if small else Image.open(ROOT / path).convert("RGB")
        t = to_t(im)
        m = cached_fit(name, t, n, 6000)
        curves = {}
        for mix in (False, True):
            sq.RATE_MIX = mix
            pts = []
            for lam in LAMS:
                torch.manual_seed(0)
                t0 = time.time()
                q = sq.train(m, t, lam)
                b = sq.encode(q)
                p = psnr8(render_decoded(sq.decode(b)), t)
                pts.append((len(b), p))
                rows.append(dict(image=name, mix=mix, lam=lam, bytes=len(b), psnr=round(p, 3), seconds=round(time.time() - t0, 1)))
                print(f"{name} mix={mix!s:5} lam {lam:<4} {len(b):6d} B {p:6.2f} dB", flush=True)
            curves[mix] = pts
        bd = bd_rate(curves[False], curves[True])
        rows.append(dict(image=name, bd_rate_pct=None if bd is None else round(bd, 2)))
        print(f"{name}: BD-rate of mixture vs Laplace {bd if bd is None else f'{bd:+.2f}%'}", flush=True)
    sq.RATE_MIX = default
    (ROOT / "results" / "rate_mix.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
