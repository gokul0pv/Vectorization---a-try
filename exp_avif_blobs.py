"""AVIF first, blobs on top (the reverse of exp_hybrid.py).

exp_hybrid.py showed that AVIF codes a blob residual worse than the
picture itself. Here AVIF codes the picture at a low quality and a few
blobs correct what it lost (blurred edges, highlights, ringing). The blobs
are fitted to the signed AVIF error (offset by 0.5 so the existing fitter
and quantiser work unchanged) and coded as a normal .gsq file.

Every (AVIF quality, blob count) pair is one point; the upper envelope is
compared with AVIF alone (best of 4:2:0 and 4:4:4) by BD-rate.
usage: python exp_avif_blobs.py"""
import io
import json
import math

import numpy as np
import torch
from PIL import Image

from bench import ROOT, curve, to_t
from exp_hybrid import bd_rate, envelope
from gsimg import model, sq
from gsimg.codec import render_decoded

CASES = [("kodim03", "kodak/kodim03.png"), ("kodim23", "kodak/kodim23.png"),
         ("ribbons", "samples/ribbons/original.png"), ("spheres", "samples/spheres/original.png")]
QUALS = (30, 50, 70)
BLOBS = (200, 500, 1000)
LAM = 0.2


def main():
    rows = []
    for name, path in CASES:
        im = Image.open(ROOT / path).convert("RGB")
        ref = np.asarray(im, np.float64)
        avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
        pts = []
        for q in QUALS:
            best = None
            for sub in ("4:2:0", "4:4:4"):     # pick the better AVIF variant at this quality
                s = io.BytesIO()
                im.save(s, "AVIF", quality=q, subsampling=sub)
                dec = np.asarray(Image.open(io.BytesIO(s.getvalue())).convert("RGB"), np.float64)
                p = 10 * math.log10(255 ** 2 / ((dec - ref) ** 2).mean())
                if best is None or p - 0 > best[2]:
                    best = (s.getvalue(), dec, p)
            abytes, adec, ap = best
            target = torch.tensor((ref - adec) / 255 + 0.5, dtype=torch.float32, device="cuda")
            for n in BLOBS:
                torch.manual_seed(0)
                m = model.fit(target, n, 2500)
                q_ = sq.train(m, target, LAM)
                buf = sq.encode(q_)
                corr = (render_decoded(sq.decode(buf)) - 0.5).cpu().numpy() * 255
                rec = np.clip(np.rint(adec + corr), 0, 255)
                p = 10 * math.log10(255 ** 2 / max(((rec - ref) ** 2).mean(), 1e-12))
                size = len(abytes) + len(buf) + 5
                pts.append((size, p))
                rows.append(dict(image=name, avif_quality=q, avif_bytes=len(abytes), avif_psnr=round(ap, 3),
                                 blobs=n, blob_bytes=len(buf), bytes=size, psnr=round(p, 3)))
                print(f"{name} AVIF q{q} {len(abytes):6d} B {ap:6.2f} dB + {n:4} blobs {len(buf):6d} B -> "
                      f"{size:6d} B {p:6.2f} dB", flush=True)
        bd = bd_rate(avif, envelope(pts + [(b, p) for b, p in avif]))
        bd_only = bd_rate(avif, envelope(pts))
        rows.append(dict(image=name, bd_rate_combined_vs_avif=None if bd is None else round(bd, 2),
                         bd_rate_blobs_on_avif_vs_avif=None if bd_only is None else round(bd_only, 2)))
        print(f"{name}: AVIF+blobs vs AVIF BD-rate {bd_only}", flush=True)
    (ROOT / "results" / "avif_blobs.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
