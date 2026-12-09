"""GSP colour-index coder benchmark (defaults: lossless GSP3, lossy GSP2): real files.
Screenshots (testimgs/): lossy BD-rate against AVIF and JPEG XL (default
speeds; GSP1's lossless point has infinite PSNR and is left out of the
curves), against GSRC (results/screens_gsrc.json), and lossless size against
PNG (optimize), WebP lossless (method 6) and JPEG XL lossless (effort 9).
Photos / scans (Kodak, the poster): how badly it does where it is the wrong tool.
usage: python exp_gsp.py"""
import io
import json
import math

import numpy as np
import pillow_jxl  # noqa: F401
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import pal

LAMS = (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 130, 200, 350, 600, 1000)


def gsp_curve(img):
    pts = []
    for lam in LAMS:
        buf, rec = pal.encode(img, lam)
        mse = ((rec.astype(np.float64) - img) ** 2).mean()
        if mse > 0:
            pts.append((len(buf), 10 * math.log10(255 ** 2 / mse)))
    return envelope(pts)


def lossless_sizes(im):
    out = {}
    for fmt, kw in (("PNG", dict(optimize=True)), ("WEBP", dict(lossless=True, method=6, quality=100)),
                    ("JXL", dict(lossless=True, effort=9))):
        b = io.BytesIO()
        im.save(b, fmt, **kw)
        out[fmt] = b.tell()
    return out


def main():
    cc = json.loads((OUT / "gsr2" / "curves_screens.json").read_text())
    gsrc = json.loads((ROOT / "results" / "screens_gsrc.json").read_text())
    rows = {}
    for name in ("doc", "chart", "ui", "ui2"):
        im = Image.open(ROOT / "testimgs" / f"{name}.png").convert("RGB")
        img = np.asarray(im)
        cur = gsp_curve(img)
        ll = len(pal.encode(img, 0)[0])
        r = dict(vs_avif=bd_rate([tuple(p) for p in cc[name]["AVIF"]], cur),
                 vs_jxl=bd_rate([tuple(p) for p in cc[name]["JXL"]], cur),
                 vs_gsrc=bd_rate([tuple(p) for p in gsrc[name]["points"]], cur),
                 lossless=ll, others_lossless=lossless_sizes(im), points=cur)
        rows[name] = r
        f = lambda v: "  n/a " if v is None else f"{v:+6.1f}%"
        o = r["others_lossless"]
        print(f"{name:6s} lossy vs AVIF {f(r['vs_avif'])} | vs JPEG XL {f(r['vs_jxl'])} | vs GSRC {f(r['vs_gsrc'])} || "
              f"lossless {ll} B vs PNG {o['PNG']} WebP {o['WEBP']} JXL {o['JXL']}", flush=True)
    kc = json.loads((OUT / "gsr2" / "curves.json").read_text())
    kc.update(json.loads((OUT / "gsr2" / "curves_open.json").read_text()))
    for name in ("kodim05", "kodim23", "commons_14"):
        p = ROOT / "kodak" / f"{name}.png"
        img = np.asarray(Image.open(p if p.exists() else OUT / f"{name}_orig.png").convert("RGB"))
        cur = gsp_curve(img)
        a = bd_rate([tuple(p) for p in kc[name]["AVIF"]], cur)
        rows[name] = dict(vs_avif=a, points=cur)
        print(f"{name:10s} (wrong tool) lossy vs AVIF {'n/a' if a is None else f'{a:+.0f}%'}; "
              f"best {cur[-1][0]} B at {cur[-1][1]:.1f} dB", flush=True)
    (ROOT / "results" / "gsp3.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
