"""The encoder can choose the base per picture and rate: no blobs, 1,600 or
8,000. This takes the upper envelope over the three curves of
exp_rescoder.py (results/residual_coder_{1600,8000}.json) and compares it
with AVIF and JPEG XL by BD-rate.
usage: python exp_rescoder_best.py   (after exp_rescoder.py 1600 and 8000)"""
import json

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve, load
from exp_hybrid import bd_rate, envelope


def main():
    runs = {b: {r["image"]: r for r in json.loads((ROOT / "results" / f"residual_coder_{b}.json").read_text())}
            for b in (1600, 8000)}
    rows, sums = [], []
    for name in sorted(set(runs[1600]) & set(runs[8000])):
        small = not name.startswith("kodim")
        path = next((ROOT / "open_images").glob(f"{name}.*")) if small else ROOT / "kodak" / f"{name}.png"
        im = load(path, 512) if small else Image.open(path).convert("RGB")
        im = im.crop((0, 0, im.width // 8 * 8, im.height // 8 * 8))
        pts = {"none": runs[8000][name]["plain"], "1600": runs[1600][name]["hybrid"], "8000": runs[8000][name]["hybrid"]}
        best = envelope([tuple(p) for v in pts.values() for p in v])
        avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
        jxl = envelope([(b, p) for b, p, _ in curve(im, "JXL")])
        used = sorted({k for k, v in pts.items() for p in v if tuple(p) in set(best)})
        r = dict(image=name, best_vs_avif=bd_rate(avif, best), best_vs_jxl=bd_rate(jxl, best),
                 none_vs_avif=bd_rate(avif, envelope([tuple(p) for p in pts["none"]])), bases_on_envelope=used)
        rows.append(r)
        sums.append([np.nan if r[k] is None else r[k] for k in ("best_vs_avif", "best_vs_jxl", "none_vs_avif")])
        print(f"{name:11} best-of vs AVIF {r['best_vs_avif']:+6.1f}% | vs JPEG XL {r['best_vs_jxl']:+6.1f}% | "
              f"no base vs AVIF {r['none_vs_avif']:+6.1f}% | bases used {used}", flush=True)
    m = np.nanmean(np.array(sums, float), 0)
    wins = sum(1 for r in rows if r["best_vs_avif"] is not None and r["best_vs_avif"] < 0)
    print(f"mean: best-of vs AVIF {m[0]:+.1f}%, vs JPEG XL {m[1]:+.1f}%, DCT coder alone vs AVIF {m[2]:+.1f}%; "
          f"beats AVIF on {wins}/{len(rows)}")
    (ROOT / "results" / "residual_coder_best.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
