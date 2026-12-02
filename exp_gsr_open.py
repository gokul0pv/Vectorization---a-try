"""Real GSR3 files on the 8 held-out open pictures (every 7th of open_images/,
as used by train_init.py): base none / 4,000 / 8,000 blobs, best per rate,
BD-rate against AVIF and JPEG XL. Writes results/gsr2_open.json (titles and
licences are kept from the existing file).
usage: python exp_gsr_open.py"""
import json
import math

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_hybrid import bd_rate, envelope
from gsimg import resid, sq

STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
BASES = (None, "{}_4000_sq_0.2.gsq", "{}_8000_sq_0.2.gsq")


def main():
    path = ROOT / "results" / "gsr2_open.json"
    old = json.loads(path.read_text())
    cf = OUT / "gsr2" / "curves_open.json"
    cc = json.loads(cf.read_text()) if cf.exists() else {}
    out = {}
    for name, meta in old.items():
        im = Image.open(OUT / f"{name}_orig.png").convert("RGB")
        img = np.asarray(im)
        pts, per = [], {}
        for pat in BASES:
            g = b""
            if pat:
                g = (OUT / pat.format(name)).read_bytes()
                g = sq.compact_headers(g) if g[:4] == sq.MAGIC else g
            for s in STEPS:
                buf, rec = resid.encode(img, g, s)
                assert np.array_equal(resid.decode(buf), rec), (name, pat, s)
                pts.append((len(buf), 10 * math.log10(255 ** 2 / ((rec.astype(np.float64) - img) ** 2).mean())))
            per[pat.split("_")[1] if pat else "none"] = envelope(pts[-len(STEPS):])
        if name not in cc:
            cc[name] = {f: envelope([(b, p) for b, p, _ in curve(im, f)]) for f in ("AVIF", "JXL")}
            cf.write_text(json.dumps(cc))
        best = envelope(pts)
        a = bd_rate([tuple(p) for p in cc[name]["AVIF"]], best)
        j = bd_rate([tuple(p) for p in cc[name]["JXL"]], best)
        pb = {k: (bd_rate([tuple(p) for p in cc[name]["AVIF"]], v), bd_rate([tuple(p) for p in cc[name]["JXL"]], v))
              for k, v in per.items()}
        out[name] = dict(meta, vs_avif=a, vs_jxl=j, per_base=pb)
        print(f"{name}: vs AVIF {a:+6.1f}% | vs JPEG XL {j:+6.1f}%   ({meta['title'][:50]})", flush=True)
    va = [v["vs_avif"] for v in out.values()]
    vj = [v["vs_jxl"] for v in out.values()]
    print(f"mean vs AVIF {np.mean(va):+.1f}% (smaller on {sum(x < 0 for x in va)}), "
          f"vs JPEG XL {np.mean(vj):+.1f}% (smaller on {sum(x < 0 for x in vj)})")
    for k in ("none", "4000", "8000"):
        a = [v["per_base"][k][0] for v in out.values() if v["per_base"][k][0] is not None]
        j = [v["per_base"][k][1] for v in out.values() if v["per_base"][k][1] is not None]
        print(f"  base {k:>4} alone: vs AVIF {np.mean(a):+.1f}% (smaller on {sum(x < 0 for x in a)}/{len(a)}), "
              f"vs JPEG XL {np.mean(j):+.1f}% (smaller on {sum(x < 0 for x in j)}/{len(j)})")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
