"""Blobs + AVIF residual (GSR1 layout from exp_followup.py), swept over the
blob count of the base and the AVIF quality of the residual, against AVIF
alone. The question: is there any split between blobs and a transform codec
that beats the transform codec by itself?

For each image: every (base blobs, residual quality) pair is one point;
the upper envelope of all points is compared with AVIF's own envelope
(best of 4:2:0 and 4:4:4) by BD-rate over the shared quality range, and
with GSQ alone where its points exist.
usage: python exp_hybrid.py"""
import io
import json
import math

import numpy as np
import torch
from PIL import Image

from bench import ROOT, cached_fit, curve, psnr8, to_t
from exp_followup import RESIDUAL_HEADER
from gsimg import sq
from gsimg.codec import render_decoded

CASES = [("kodim03", "kodak/kodim03.png"), ("kodim07", "kodak/kodim07.png"), ("kodim23", "kodak/kodim23.png"),
         ("ribbons", "samples/ribbons/original.png"), ("spheres", "samples/spheres/original.png")]
BLOBS = (200, 500, 1000, 2000, 4000)
QUALS = (20, 35, 50, 60, 70, 80, 90)


def envelope(pts):
    pts = sorted(pts)
    return [p for i, p in enumerate(pts) if all(p[1] > o[1] for o in pts[:i])]


def bd_rate(a, b):
    lo, hi = max(a[0][1], b[0][1]), min(a[-1][1], b[-1][1])
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 50)
    ra = np.interp(grid, [p for _, p in a], [math.log(x) for x, _ in a])
    rb = np.interp(grid, [p for _, p in b], [math.log(x) for x, _ in b])
    return 100 * (math.exp((rb - ra).mean()) - 1)


def main():
    rows = []
    for name, path in CASES:
        im = Image.open(ROOT / path).convert("RGB")
        ref = np.asarray(im, np.float64)
        t = to_t(im)
        avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
        hybrid, gsq_only = [], []
        for n in BLOBS:
            m = cached_fit(name, t, n, 2500)
            torch.manual_seed(0)
            base_buf = sq.encode(sq.train(m, t, 0.2))
            base = (render_decoded(sq.decode(base_buf)).clamp(0, 1) * 255 + 0.5).floor().cpu().numpy()
            gsq_only.append((len(base_buf), psnr8(render_decoded(sq.decode(base_buf)), t)))
            res = Image.fromarray(np.clip(np.rint(ref - base) + 128, 0, 255).astype(np.uint8))
            for q in QUALS:
                s = io.BytesIO()
                res.save(s, "AVIF", quality=q, subsampling="4:4:4", speed=6)
                tex = np.asarray(Image.open(io.BytesIO(s.getvalue())).convert("RGB"), np.float64)
                rec = np.clip(base + tex - 128, 0, 255)
                size = RESIDUAL_HEADER.size + len(base_buf) + s.tell()
                p = 10 * math.log10(255 ** 2 / max(((rec - ref) ** 2).mean(), 1e-12))
                hybrid.append((size, p))
                rows.append(dict(image=name, blobs=n, residual_quality=q, bytes=size, psnr=round(p, 3),
                                 base_bytes=len(base_buf)))
            print(f"{name} base {n:5} blobs {len(base_buf):6d} B {gsq_only[-1][1]:.2f} dB", flush=True)
        h = envelope(hybrid)
        bd = bd_rate(avif, h)
        # which base sizes make up the hybrid envelope
        used = sorted({r["blobs"] for r in rows if r["image"] == name and (r["bytes"], r["psnr"]) in
                       {(b, round(p, 3)) for b, p in h}})
        rows.append(dict(image=name, bd_rate_hybrid_vs_avif=None if bd is None else round(bd, 2), envelope_blobs=used))
        print(f"{name}: hybrid vs AVIF BD-rate {bd if bd is None else f'{bd:+.1f}%'}; envelope uses bases {used}", flush=True)
    (ROOT / "results" / "hybrid_sweep.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
