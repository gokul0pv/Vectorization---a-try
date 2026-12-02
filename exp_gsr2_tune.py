"""Quick GSR2 tuning loop on 6 Kodak pictures: real files, best base per
rate (none / 1,600 / 8,000 blobs), BD-rate against AVIF and JPEG XL.
AVIF/JPEG XL curves are cached in out/gsr2/curves.json.
usage: python exp_gsr2_tune.py   (import and call score() with options)"""
import json
import math

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_hybrid import bd_rate, envelope
from gsimg import resid, sq

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
BASES = (None, "{}_1600_research.gsq", "{}_8000_sq_0.2.gsq")
_cache = {}


def _load(name):
    if name not in _cache:
        img = np.asarray(Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB"))
        gs = []
        for pat in BASES:
            g = b""
            if pat:
                g = (OUT / pat.format(name)).read_bytes()
                g = sq.compact_headers(g) if g[:4] == sq.MAGIC else g
            gs.append(g)
        cf = OUT / "gsr2" / "curves.json"
        cf.parent.mkdir(exist_ok=True)
        cc = json.loads(cf.read_text()) if cf.exists() else {}
        if name not in cc:
            im = Image.fromarray(img)
            cc[name] = {f: envelope([(b, p) for b, p, _ in curve(im, f)]) for f in ("AVIF", "JXL")}
            cf.write_text(json.dumps(cc))
        _cache[name] = (img, gs, cc[name])
    return _cache[name]


def score(names=NAMES, steps=STEPS, verify=False, bases=(0, 1, 2), mod=None, **opts):
    """Mean BD-rate vs AVIF and JPEG XL with resid options set from opts
    (or options of module mod, e.g. gsimg.tree). bases: indices into BASES."""
    mod = mod or resid
    old = {k: getattr(mod, k) for k in opts}
    for k, v in opts.items():
        setattr(mod, k, v)
    try:
        ra, rj = [], []
        for name in names:
            img, gs, cc = _load(name)
            pts = []
            for g in [gs[i] for i in bases]:
                for s in steps:
                    buf, rec = resid.encode(img, g, s)
                    if verify:
                        assert np.array_equal(resid.decode(buf), rec)
                    pts.append((len(buf), 10 * math.log10(255 ** 2 / ((rec.astype(np.float64) - img) ** 2).mean())))
            best = envelope(pts)
            ra.append(bd_rate([tuple(p) for p in cc["AVIF"]], best))
            rj.append(bd_rate([tuple(p) for p in cc["JXL"]], best))
        return float(np.mean(ra)), float(np.mean(rj))
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


if __name__ == "__main__":
    print("baseline: vs AVIF %+.2f%%, vs JPEG XL %+.2f%%" % score(verify=True))
