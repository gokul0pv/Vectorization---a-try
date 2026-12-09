"""GSP (defaults: lossless GSP3, lossy GSP2) and GSRC on screenshots drawn by real renderers (testimgs/real/, from
make_screens.py: Qt widgets with system fonts, matplotlib charts, one with a
photo inside). Real files, BD-rate against AVIF and JPEG XL (default speeds,
curves cached in out/gsr2/curves_screens.json), lossless sizes against PNG,
WebP (method 6) and JPEG XL (effort 9). Pictures are run 4 at a time.
usage: python exp_gsp_real.py [names...]"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_gsp import gsp_curve, lossless_sizes
from exp_hybrid import bd_rate, envelope
from gsimg import pal, resid

DIR = ROOT / "testimgs" / "real"
STEPS = (0.8, 1.2, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)


def one(name):
    im = Image.open(DIR / f"{name}.png").convert("RGB")
    img = np.asarray(im)
    base = {f: envelope([(b, p) for b, p, _ in curve(im, f)]) for f in ("AVIF", "JXL")}
    gsp = gsp_curve(img)
    pts = []
    for s in STEPS:
        buf, rec = resid.encode(img, b"", s)
        pts.append((len(buf), 10 * math.log10(255 ** 2 / max(((rec.astype(np.float64) - img) ** 2).mean(), 1e-12))))
    return name, base, gsp, envelope(pts), len(pal.encode(img, 0)[0]), lossless_sizes(im)


def main():
    names = sys.argv[1:] or sorted(p.stem for p in DIR.glob("*.png"))
    cf = OUT / "gsr2" / "curves_screens.json"
    cc = json.loads(cf.read_text()) if cf.exists() else {}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        done = list(ex.map(one, names))
    out = ROOT / "results" / "gsp3_real.json"
    allrows = json.loads(out.read_text()) if out.exists() else {}
    rows = {}
    f = lambda v: "   n/a " if v is None else f"{v:+6.1f}%"
    for name, base, gsp, gsrc, ll, oth in done:
        cc["real/" + name] = base
        a, j = [tuple(p) for p in base["AVIF"]], [tuple(p) for p in base["JXL"]]
        r = dict(gsp_vs_avif=bd_rate(a, gsp), gsp_vs_jxl=bd_rate(j, gsp), gsrc_vs_avif=bd_rate(a, gsrc),
                 gsrc_vs_jxl=bd_rate(j, gsrc), lossless=ll, others_lossless=oth, gsp=gsp, gsrc=gsrc)
        rows[name] = r
        print(f"{name:17s} GSP3 vs AVIF {f(r['gsp_vs_avif'])} JXL {f(r['gsp_vs_jxl'])} | GSRC vs AVIF {f(r['gsrc_vs_avif'])} "
              f"JXL {f(r['gsrc_vs_jxl'])} || lossless {ll} vs PNG {oth['PNG']} WebP {oth['WEBP']} JXL {oth['JXL']}")
    cf.write_text(json.dumps(cc))
    for k in ("gsp_vs_avif", "gsp_vs_jxl", "gsrc_vs_avif", "gsrc_vs_jxl"):
        v = [r[k] for r in rows.values() if r[k] is not None]
        print(f"mean {k}: {np.mean(v):+.1f}% (smaller on {sum(x < 0 for x in v)}/{len(v)})")
    best = [min(x for x in (r["others_lossless"]["WEBP"], r["others_lossless"]["JXL"])) for r in rows.values()]
    ratio = [r["lossless"] / b for r, b in zip(rows.values(), best)]
    print(f"lossless GSP3 / best of WebP and JPEG XL: mean {np.mean(ratio):.3f} (smaller on {sum(x < 1 for x in ratio)}/{len(ratio)})")
    allrows.update(rows)
    out.write_text(json.dumps(allrows, indent=1) + "\n")


if __name__ == "__main__":
    main()
