"""Faster fitting by starting at half resolution (plan item: fast initialiser).

A trained network that guesses blobs from pixels needs a big image set and
long training. This is the cheap version of the same idea: fit the picture
at half size first (4x fewer pixels per step, blob radius 10), scale the
blobs up by 2 (positions, Cholesky factors, base grid) and finish with a
short full-size fit. The 30 Nov test showed that simply fitting for fewer
steps loses about 1 dB.

Compared after quantisation (sq.train, lam 0.2) with the standard
6,000-step fit: fit seconds, file bytes and 8-bit PSNR.
usage: python exp_coarse.py"""
import json
import math
import time

import torch
import torch.nn.functional as F
from PIL import Image

from bench import ROOT, OUT, cached_fit, psnr8, to_t
from gsimg import model, sq
from gsimg.codec import render_decoded
from gsimg.model import GaussImage, base_shape, run_steps

CASES = [("kodim03", "kodak/kodim03.png", 8000), ("kodim07", "kodak/kodim07.png", 8000),
         ("ribbons", "samples/ribbons/original.png", 4000)]


def _logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def finish(m, target, iters, lr_scale=0.5, lr=(0.05, 0.05, 0.02, 0.005), reloc_until=0.5):
    """model.fit's loop, starting from an existing model."""
    groups = [{"params": [m.xy], "lr": lr[0] * lr_scale}, {"params": [m.sraw], "lr": lr[1] * lr_scale},
              {"params": [m.rgb], "lr": lr[2] * lr_scale}, {"params": [m.base], "lr": lr[3] * lr_scale}]
    lr0 = [g["lr"] for g in groups]
    opt_ref = {}

    def lr_at(it):
        f = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / iters))
        return [l0 * f for l0 in lr0]

    def hook(it, img):
        if it and it % 250 == 0 and it < reloc_until * iters:
            m.relocate(opt_ref["opt"], ((img - target) ** 2).sum(-1), 0.03)

    run_steps(m, target, groups, iters, lr_at, hook, None, opt_ref)
    return m


@torch.no_grad()
def upscale(small, target, N, R=20):
    """Full-size GaussImage with the half-size fit's blobs scaled by 2."""
    torch.manual_seed(0)
    m = GaussImage(target, N, R)
    m.xy.copy_(small.xy * 2)
    L = small.L() * 2
    m.sraw[:, 0] = _logit((L[:, 0] - 0.35) / (m.smax - 0.35))
    m.sraw[:, 2] = _logit((L[:, 2] - 0.35) / (m.smax - 0.35))
    m.sraw[:, 1] = torch.atanh((L[:, 1] / m.smax).clamp(-0.999, 0.999))
    m.rgb.copy_(small.rgb)
    m.base.copy_(F.interpolate(small.base, size=base_shape(m.H, m.W), mode="bicubic", align_corners=False))
    return m


def coarse_fit(target, N, half_iters, full_iters):
    t2 = F.avg_pool2d(target.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0).contiguous()
    small = model.fit(t2, N, half_iters, R=10)
    return finish(upscale(small, target, N), target, full_iters)


def score(m, target):
    torch.manual_seed(0)
    q = sq.train(m, target, 0.2)
    buf = sq.encode(q)
    return len(buf), psnr8(render_decoded(sq.decode(buf)), target)


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0


def main():
    rows = []
    for name, path, n in CASES:
        target = to_t(Image.open(ROOT / path).convert("RGB"))
        variants = [("standard 6000", lambda: model.fit(target, n, 6000)),
                    ("standard 2000", lambda: model.fit(target, n, 2000)),
                    ("half 3000 + full 1000", lambda: coarse_fit(target, n, 3000, 1000)),
                    ("half 2000 + full 500", lambda: coarse_fit(target, n, 2000, 500))]
        for label, fn in variants:
            m, secs = timed(fn)
            with torch.no_grad():
                fp = psnr8(m(), target)
            size, p = score(m, target)
            rows.append(dict(image=name, method=label, fit_seconds=round(secs, 2), float_psnr=round(fp, 3),
                             bytes=size, psnr=round(p, 3)))
            print(f"{name:8} {label:22} fit {secs:6.2f}s  float {fp:6.2f}  file {size:6d} B {p:6.2f} dB", flush=True)
    (ROOT / "results" / "coarse_init.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
