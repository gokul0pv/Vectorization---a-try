"""The residual coder (GSRC, no blob base) on the synthetic screenshots
(testimgs/: doc, chart, ui, ui2): real files, BD-rate against AVIF and
JPEG XL (default speeds), and the files' size range. Steps go finer than for
photos, because screenshots are compared at 40-50 dB.
usage: python exp_screens.py"""
import json
import math
import sys

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_hybrid import bd_rate, envelope
from gsimg import resid

NAMES = ("doc", "chart", "ui", "ui2")
STEPS = (0.8, 1.2, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)


def main():
    names = sys.argv[1:] or NAMES
    cf = OUT / "gsr2" / "curves_screens.json"
    cc = json.loads(cf.read_text()) if cf.exists() else {}
    rows = {}
    for name in names:
        im = Image.open(ROOT / "testimgs" / f"{name}.png").convert("RGB")
        img = np.asarray(im)
        if name not in cc:
            cc[name] = {f: envelope([(b, p) for b, p, _ in curve(im, f)]) for f in ("AVIF", "JXL")}
            cf.write_text(json.dumps(cc))
        pts = []
        for s in STEPS:
            buf, rec = resid.encode(img, b"", s)
            assert np.array_equal(resid.decode(buf), rec), (name, s)
            mse = max(((rec.astype(np.float64) - img) ** 2).mean(), 1e-12)
            pts.append((len(buf), 10 * math.log10(255 ** 2 / mse)))
        ours = envelope(pts)
        a = bd_rate([tuple(p) for p in cc[name]["AVIF"]], ours)
        j = bd_rate([tuple(p) for p in cc[name]["JXL"]], ours)
        rows[name] = dict(vs_avif=a, vs_jxl=j, points=ours)
        f = lambda v: "  n/a " if v is None else f"{v:+6.1f}%"
        print(f"{name:6s} GSRC vs AVIF {f(a)} | vs JPEG XL {f(j)} | "
              f"{ours[0][0]} B {ours[0][1]:.1f} dB .. {ours[-1][0]} B {ours[-1][1]:.1f} dB", flush=True)
    (ROOT / "results" / "screens_gsrc.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
