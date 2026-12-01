"""Learned initialiser vs the Sobel start, on pictures it never saw.

For each held-out picture and blob count: fit from the usual start (Sobel
sampling, zero colours) and from the net's proposal for 0, 500, 1500 and
6000 steps, then quantise (sq.train, lam 0.2) and score the file.
usage: python exp_init.py [bd]   (after train_init.py)"""
import json
import time

import torch
from PIL import Image

from bench import ROOT, psnr8, to_t
from exp_coarse import finish
from gsimg import model, sq
from gsimg.codec import render_decoded
from gsimg.init_net import InitNet, init_model
from gsimg.model import GaussImage

CASES = [("kodim03", "kodak/kodim03.png", 4000), ("kodim07", "kodak/kodim07.png", 4000),
         ("kodim23", "kodak/kodim23.png", 4000), ("ribbons", "samples/ribbons/original.png", 4000),
         ("spheres", "samples/spheres/original.png", 2000)]
STEPS = (500, 1500, 6000)


def start(target, n, net):
    torch.manual_seed(0)
    m = GaussImage(target, n, 20)
    if net is not None:
        init_model(m, target, net)
    return m


def main():
    net = InitNet.load()
    rows = []
    for name, path, n in CASES:
        target = to_t(Image.open(ROOT / path).convert("RGB"))
        for label, use in (("sobel", None), ("learned", net)):
            with torch.no_grad():
                p0 = psnr8(start(target, n, use)(), target)
            print(f"{name} {label:8} start only: float {p0:.2f} dB", flush=True)
            for steps in STEPS:
                torch.cuda.synchronize()
                t0 = time.time()
                m = finish(start(target, n, use), target, steps, lr_scale=1.0, reloc_until=0.7)
                torch.cuda.synchronize()
                secs = time.time() - t0
                with torch.no_grad():
                    fp = psnr8(m(), target)
                torch.manual_seed(0)
                buf = sq.encode(sq.train(m, target, 0.2))
                p = psnr8(render_decoded(sq.decode(buf)), target)
                rows.append(dict(image=name, blobs=n, start=label, steps=steps, fit_seconds=round(secs, 2),
                                 start_psnr=round(p0, 3), float_psnr=round(fp, 3), bytes=len(buf), psnr=round(p, 3)))
                print(f"{name} {label:8} {steps:5} steps {secs:6.2f}s float {fp:6.2f}  file {len(buf):6d} B {p:6.2f} dB",
                      flush=True)
    (ROOT / "results" / "learned_init.json").write_text(json.dumps(rows, indent=1) + "\n")


def bd_main():
    """BD-rate of the learned start vs the Sobel start at equal step counts
    (quantiser lambdas 0.05, 0.2, 0.8 give each curve three points)."""
    from exp_hybrid import bd_rate, envelope
    net = InitNet.load()
    rows = []
    for name, path, n in CASES:
        target = to_t(Image.open(ROOT / path).convert("RGB"))
        for steps in (500, 1500):
            curves = {}
            for label, use in (("sobel", None), ("learned", net)):
                m = finish(start(target, n, use), target, steps, lr_scale=1.0, reloc_until=0.7)
                pts = []
                for lam in (0.05, 0.2, 0.8):
                    torch.manual_seed(0)
                    buf = sq.encode(sq.train(m, target, lam))
                    pts.append((len(buf), psnr8(render_decoded(sq.decode(buf)), target)))
                curves[label] = envelope(pts)
            bd = bd_rate(curves["sobel"], curves["learned"])
            rows.append(dict(image=name, steps=steps, bd_rate_learned_vs_sobel=None if bd is None else round(bd, 2),
                             sobel=curves["sobel"], learned=curves["learned"]))
            print(f"{name} {steps:5} steps: learned vs sobel BD-rate {bd if bd is None else f'{bd:+.1f}%'}", flush=True)
    (ROOT / "results" / "learned_init_bd.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    (bd_main if "bd" in sys.argv[1:] else main)()
