"""GSRB / GSRC (4x4 leaves too) against GSR9 / GSRA, real files, no blob base:
BD-rate of the new set against the old and both against AVIF, on the 6 tuning
Kodak pictures and the 8 held-out open pictures. Curves of AVIF / JPEG XL
come from out/gsr2/curves*.json (exp_gsr2.py / exp_gsr_open.py).
usage: python exp_small_real.py [LAM_SPLIT for the 4x4 set]"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid, tree

KODAK = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
OPEN = ("commons_00", "commons_07", "commons_14", "commons_21", "commons_28", "nasa_05", "nasa_12", "nasa_19")
LAM0 = tree.LAM_SPLIT
STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)


def one(args):
    name, lam = args
    p = ROOT / "kodak" / f"{name}.png"
    img = np.asarray(Image.open(p if p.exists() else OUT / f"{name}_orig.png").convert("RGB"))
    out = {}
    for small in (False, True):
        resid.SMALL = small
        tree.LAM_SPLIT = lam if (small and lam is not None) else LAM0
        pts = []
        for s in STEPS:
            buf, rec = resid.encode(img, b"", s)
            assert np.array_equal(resid.decode(buf), rec), (name, s)
            pts.append((len(buf), 10 * math.log10(255 ** 2 / ((rec.astype(np.float64) - img) ** 2).mean())))
        out["new" if small else "old"] = envelope(pts)
    out["both"] = envelope(out["old"] + out["new"])   # oracle: the better file per rate
    return name, out


def main():
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else None
    cc = json.loads((OUT / "gsr2" / "curves.json").read_text())
    cc.update(json.loads((OUT / "gsr2" / "curves_open.json").read_text()))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        done = list(ex.map(one, [(n, lam) for n in KODAK + OPEN]))
    rows = {}
    for name, c in done:
        avif = [tuple(x) for x in cc[name]["AVIF"]]
        r = dict(new_vs_old=bd_rate(c["old"], c["new"]), both_vs_old=bd_rate(c["old"], c["both"]), old_vs_avif=bd_rate(avif, c["old"]),
                 new_vs_avif=bd_rate(avif, c["new"]))
        rows[name] = r
        print(f"{name:11s} 4x4 vs old {r['new_vs_old']:+6.1f}% | vs AVIF old {r['old_vs_avif']:+6.1f}% "
              f"new {r['new_vs_avif']:+6.1f}%", flush=True)
    for label, names in (("Kodak 6", KODAK), ("open 8", OPEN)):
        m = {k: np.mean([rows[n][k] for n in names]) for k in ("new_vs_old", "both_vs_old", "old_vs_avif", "new_vs_avif")}
        print(f"{label}: 4x4 vs old {m['new_vs_old']:+.2f}% (best of both {m['both_vs_old']:+.2f}%) | vs AVIF {m['old_vs_avif']:+.1f}% -> {m['new_vs_avif']:+.1f}%")
    (ROOT / "results" / f"small_real{'' if lam is None else '_' + str(lam)}.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
