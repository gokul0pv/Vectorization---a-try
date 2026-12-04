"""Real GSR files (GSR3, or GSR4 when smaller) (gsimg/resid.py) on all 24 Kodak pictures: for each base
(none, 1,600 or 8,000 blobs) and residual step, write the file, decode it,
check the decoded picture is exactly the encoder's, and score it. The
upper envelope over bases (the encoder's choice) is compared with AVIF
(best of 4:2:0 and 4:4:4) and JPEG XL (effort 7) by BD-rate, and so is each base on its own. The envelope can score worse
than its best single base: a point of another base below the chord between
two neighbours is kept and dents the interpolated curve.
usage: python exp_gsr2.py"""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_hybrid import bd_rate, envelope
from gsimg import resid, sq

STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
BASES = {"none": None, "1600": "{}_1600_research.gsq", "8000": "{}_8000_sq_0.2.gsq"}


def one(path):
    """Points for one picture (run in a worker process) + its AVIF / JPEG XL envelopes."""
    name = path.stem
    im = Image.open(path).convert("RGB")
    img = np.asarray(im)
    work = OUT / "gsr2"
    pts = {}
    for label, pat in BASES.items():
        g = b""
        if pat:
            g = (OUT / pat.format(name)).read_bytes()
            if g[:4] == sq.MAGIC:
                g = sq.compact_headers(g)
        pts[label] = []
        for step in STEPS:
            buf, rec = resid.encode(img, g, step)
            dec = resid.decode(buf)
            assert np.array_equal(dec, rec), (name, label, step)
            p = 10 * math.log10(255 ** 2 / max(((dec.astype(np.float64) - img) ** 2).mean(), 1e-12))
            pts[label].append((len(buf), p))
            if label == "8000" and step == 7.0:
                (work / f"{name}.gsr").write_bytes(buf)
    cf = work / "curves.json"   # AVIF / JPEG XL envelopes, shared with exp_gsr2_tune.py
    cc = json.loads(cf.read_text()) if cf.exists() else {}
    cur = cc.get(name) or {f: envelope([(b, p) for b, p, _ in curve(im, f)]) for f in ("AVIF", "JXL")}
    return name, pts, cur


def main():
    rows, sums = [], []
    work = OUT / "gsr2"
    work.mkdir(exist_ok=True)
    paths = sorted((ROOT / "kodak").glob("kodim*.png"))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        done = list(ex.map(one, paths))
    cf = work / "curves.json"
    cc = json.loads(cf.read_text()) if cf.exists() else {}
    cc.update({name: cur for name, _, cur in done})
    cf.write_text(json.dumps(cc))
    for name, pts, cur in done:
        best = envelope([p for v in pts.values() for p in v])
        avif = [tuple(x) for x in cur["AVIF"]]
        jxl = [tuple(x) for x in cur["JXL"]]
        r = dict(image=name, best_vs_avif=bd_rate(avif, best), best_vs_jxl=bd_rate(jxl, best),
                 per_base_vs_avif={k: bd_rate(avif, envelope(v)) for k, v in pts.items()},
                 per_base_vs_jxl={k: bd_rate(jxl, envelope(v)) for k, v in pts.items()},
                 points={k: [(b, round(p, 3)) for b, p in v] for k, v in pts.items()})
        rows.append(r)
        sums.append([r["best_vs_avif"], r["best_vs_jxl"]])
        print(f"{name}: real files, best base vs AVIF {r['best_vs_avif']:+6.1f}% | vs JPEG XL {r['best_vs_jxl']:+6.1f}% | "
              f"no base vs AVIF {r['per_base_vs_avif']['none']:+6.1f}%", flush=True)
    m = np.mean(np.array(sums, float), 0)
    print(f"mean over {len(rows)}: vs AVIF {m[0]:+.1f}%, vs JPEG XL {m[1]:+.1f}%; "
          f"beats AVIF on {sum(r['best_vs_avif'] < 0 for r in rows)}, JPEG XL on {sum(r['best_vs_jxl'] < 0 for r in rows)}")
    for k in BASES:   # each base on its own (no interpolation between files of different bases)
        a = [r["per_base_vs_avif"][k] for r in rows if r["per_base_vs_avif"][k] is not None]
        j = [r["per_base_vs_jxl"][k] for r in rows if r["per_base_vs_jxl"][k] is not None]
        print(f"  base {k:>4} alone: vs AVIF {np.mean(a):+.1f}% (smaller on {sum(x < 0 for x in a)}/{len(a)}), "
              f"vs JPEG XL {np.mean(j):+.1f}% (smaller on {sum(x < 0 for x in j)}/{len(j)})")
    (ROOT / "results" / "gsr2_kodak.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
