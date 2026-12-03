"""How much does AVIF's encoder speed setting matter for our comparison?
All other results use Pillow's default (speed 6). Here AVIF at speed 6 and at
a slower speed (best of 4:2:0 / 4:4:4, qualities 5..100 in steps of 3) is
compared with the tree residual coder (GSR6, now GSR8) without a base, by BD-rate, on the 6 tuning pictures.
usage: python exp_avif_speed.py [slow speed, default 2]"""
import io
import math
import sys

import numpy as np
from PIL import Image

from bench import ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)


def psnr(a, b):
    return 10 * math.log10(255 ** 2 / ((a.astype(np.float64) - b) ** 2).mean())


def avif(im, ref, speed):
    pts = []
    for sub in ("4:2:0", "4:4:4"):
        for q in range(5, 101, 3):
            b = io.BytesIO()
            im.save(b, "AVIF", quality=q, subsampling=sub, speed=speed)
            pts.append((b.tell(), psnr(np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")), ref)))
    return envelope(pts)


def main():
    slow = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rows = []
    for name in NAMES:
        im = Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB")
        ref = np.asarray(im)
        ours = []
        for s in STEPS:
            buf, rec = resid.encode(ref, b"", s)
            ours.append((len(buf), psnr(rec, ref)))
        ours = envelope(ours)
        a6, aslow = avif(im, ref, 6), avif(im, ref, slow)
        r = (bd_rate(a6, ours), bd_rate(aslow, ours), bd_rate(a6, aslow))
        rows.append(r)
        print(f"{name}: ours vs AVIF speed 6 {r[0]:+6.1f}% | vs speed {slow} {r[1]:+6.1f}% | "
              f"AVIF speed {slow} vs 6 {r[2]:+5.1f}%", flush=True)
    m = np.mean(rows, 0)
    print(f"mean: ours vs AVIF speed 6 {m[0]:+.1f}% | vs speed {slow} {m[1]:+.1f}% | AVIF speed {slow} vs 6 {m[2]:+.1f}%")


if __name__ == "__main__":
    main()
