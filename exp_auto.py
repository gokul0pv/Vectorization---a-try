"""One encoder for every picture: GSH1 (gsimg/hybrid.py encode_auto: per
step, the best by SSE + 0.12 * step^2 * bits of four tile masks - tiles where
under 50% / 70% of the pixels repeat their left or upper neighbour, all tiles,
none - photo tiles to the GSRC transform coder, the rest to the GSP
colour-index coder), real files, BD-rate against AVIF and against GSP and GSRC alone,
on synthetic and real-renderer screenshots, Kodak photos and open pictures.
usage: python exp_auto.py"""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from bench import OUT, ROOT, curve
from exp_gsp import gsp_curve
from exp_hybrid import bd_rate, envelope
from gsimg import hybrid, resid

STEPS = (0.8, 1.2, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
PICS = ([("syn", n, ROOT / "testimgs" / f"{n}.png") for n in ("doc", "chart", "ui", "ui2")]
        + [("real", p.stem, p) for p in sorted((ROOT / "testimgs" / "real").glob("*.png")) if p.stem[:3] in ("qt_", "mpl")]
        + [("web", p.stem, p) for p in sorted((ROOT / "testimgs" / "real").glob("web_*.png"))]
        + [("ctype", p.stem, p) for p in sorted((ROOT / "testimgs" / "real").glob("ct_*.png"))]
        + [("photo", n, ROOT / "kodak" / f"{n}.png") for n in ("kodim05", "kodim20", "kodim23")]
        + [("open", n, OUT / f"{n}_orig.png") for n in ("commons_07", "commons_14", "nasa_19")])


def psnr(rec, img):
    return 10 * math.log10(255 ** 2 / max(((rec.astype(np.float64) - img) ** 2).mean(), 1e-12))


def one(args):
    kind, name, path = args
    im = Image.open(path).convert("RGB")
    img = np.asarray(im)
    mask = hybrid.photo_mask(img)
    gsh = []
    for s in STEPS:
        buf, rec = hybrid.encode_auto(img, s)
        assert np.array_equal(hybrid.decode(buf), rec), (name, s)
        gsh.append((len(buf), psnr(rec, img)))
    gsrc = envelope([(len(b), psnr(r, img)) for b, r in (resid.encode(img, b"", s) for s in STEPS)])
    avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
    return kind, name, float(mask.mean()), envelope(gsh), gsp_curve(img), gsrc, avif


def main():
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        done = list(ex.map(one, PICS))
    rows = {}
    f = lambda v: "   n/a " if v is None else f"{v:+6.1f}%"
    for kind, name, frac, gsh, gsp, gsrc, avif in done:
        r = dict(kind=kind, photo_tiles=frac, vs_avif=bd_rate(avif, gsh), vs_gsp=bd_rate(gsp, gsh), vs_gsrc=bd_rate(gsrc, gsh),
                 gsp_vs_avif=bd_rate(avif, gsp), gsrc_vs_avif=bd_rate(avif, gsrc), gsh=gsh)
        rows[name] = r
        print(f"{kind:5s} {name:17s} photo tiles {frac:4.0%} | GSH1 vs AVIF {f(r['vs_avif'])} (GSP3 {f(r['gsp_vs_avif'])}, "
              f"GSRC {f(r['gsrc_vs_avif'])}) | vs GSP3 {f(r['vs_gsp'])} vs GSRC {f(r['vs_gsrc'])}", flush=True)
    for kind in ("syn", "real", "web", "ctype", "photo", "open"):
        v = [r["vs_avif"] for r in rows.values() if r["kind"] == kind and r["vs_avif"] is not None]
        print(f"{kind}: GSH1 vs AVIF mean {np.mean(v):+.1f}% (smaller on {sum(x < 0 for x in v)}/{len(v)})")
    (ROOT / "results" / "auto_gsh1.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
