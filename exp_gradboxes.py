"""Gradient boxes with an automatic detector (plan item: gradient-box detector).

The 30 Nov prototype (exp_boxes.py) only gained when the box bounds were
given. Here the bounds come from the picture: pixels whose second
differences are (almost) zero in x and y lie on a plane, flat or sloped;
connected components of those pixels with a box-like fill become
candidates. exp_boxes.fit then picks, per candidate, flat or a linear
gradient along x or y, and a corner radius, by least squares, and keeps it
only if it lowers the error. Blobs (GSQ with boxes + symbols) code what is
left, as in exp_boxes.shape_first.

Compared on testimgs/ui2.png (gradients) and testimgs/ui.png (flat), at
several blob counts:
  gsq        plain GSQ layers (flat boxes + symbols + blobs)
  colour     candidates from common exact colours (the 30 Nov detector)
  smooth     candidates from the second-difference detector
plus AVIF at the same bytes.
Result (results/gradboxes_shape_first.json): fitting shapes first loses
on both images, so gradients went into GSQ's own box layer instead
(gsimg/rects.py find_grads, GSQ flag bit 4), trained with the blobs.
`python exp_gradboxes.py joint` compares GSQ with flat boxes only
(GSQ_GRAD_BOXES=0 behaviour) and with gradient boxes.
usage: python exp_gradboxes.py [shape-first|joint]"""
import json

import cv2
import numpy as np
import torch
from PIL import Image

from bench import ROOT, OUT, at_size, cached_fit, curve, load, to_t
from exp_boxes import decode, find_candidates, fit, pack, patch
from exp_followup import psnr, render
from gsimg import rects, sq
from gsimg.codec import render_decoded

WORK = OUT / "gradboxes"
RADII = (0, 2, 4, 6, 8, 10, 12, 16)
AXES = (0, 1, 2)


def find_smooth(img, tol=3, min_side=14, fill=0.6):
    """Boxes around regions where the picture is a plane (flat or gradient)."""
    a = img.astype(np.int32)
    d2x = np.abs(a[:, 2:] - 2 * a[:, 1:-1] + a[:, :-2]).sum(2)
    d2y = np.abs(a[2:] - 2 * a[1:-1] + a[:-2]).sum(2)
    s = np.zeros(a.shape[:2], np.int32) + 99
    s[1:-1, 1:-1] = np.maximum(d2x[1:-1], d2y[:, 1:-1])
    mask = (s <= tol).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if min(w, h) >= min_side and area >= fill * w * h and w * h < 0.6 * mask.size:
            # the mask skips the 1 px border ring of every region; grow back by 1
            x0, y0 = max(x - 1, 0), max(y - 1, 0)
            x1, y1 = min(x + w + 1, img.shape[1]), min(y + h + 1, img.shape[0])
            boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return sorted(boxes, key=lambda b: (-b[2] * b[3], b))


def shapes_then_blobs(target, name, candidates, n, lam):
    background = np.broadcast_to(np.rint(np.median(target, axis=(0, 1))), target.shape)
    shapes, _ = fit(target, background, candidates, RADII, AXES)
    layer = np.zeros(target.shape, np.float64)
    for record in shapes:
        patch(record, layer)
    values = np.rint((target - layer) / 2 + 128).clip(0, 255).astype(np.uint8)
    base_path = WORK / f"{name}_{n}_{lam}.gsq"
    if not base_path.exists():
        tensor = to_t(Image.fromarray(values))
        model = cached_fit(f"{name}_gradfirst", tensor, n, 2500, img=values)
        torch.manual_seed(0)
        base_path.write_bytes(sq.encode(sq.train(model, tensor, lam)))
    data = pack(base_path.read_bytes(), shapes, magic=b"GSB2")
    return data, shapes


def shape_first_main():
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("ui2", "ui"):
        src = load(ROOT / "testimgs" / f"{name}.png", 512)
        target = np.asarray(src, dtype=np.int16)
        avif = curve(src, "AVIF")
        cands = {"colour": find_candidates(target), "smooth": find_smooth(target)}
        print(name, {k: len(v) for k, v in cands.items()}, flush=True)
        for n in (300, 1000, 2000):
            lam = 0.05
            tensor = to_t(src)
            m = cached_fit(name, tensor, n, 6000, img=np.asarray(src))
            torch.manual_seed(0)
            buf = sq.encode(sq.train(m, tensor, lam))
            p = psnr(target, render(buf))
            entries = [("gsq", len(buf), p, 0)]
            for kind, c in cands.items():
                data, shapes = shapes_then_blobs(target, f"{name}_{kind}", c, n, lam)
                entries.append((kind, len(data), psnr(target, decode(data)), len(shapes)))
            for kind, size, score, nshapes in entries:
                a = at_size(avif, size)
                row = dict(image=name, blobs=n, method=kind, bytes=size, psnr=score, shapes=nshapes,
                           avif_same_bytes=None if a is None else round(a[1], 3))
                rows.append(row)
                print(f"  N {n:5} {kind:7} {size:6d} B {score:6.2f} dB  shapes {nshapes:3}  AVIF {row['avif_same_bytes']}", flush=True)
    (ROOT / "results" / "gradboxes_shape_first.json").write_text(json.dumps(rows, indent=1) + "\n")


def bd_rate(a, b):
    import math
    a, b = sorted(a, key=lambda r: r[1]), sorted(b, key=lambda r: r[1])
    lo, hi = max(a[0][1], b[0][1]), min(a[-1][1], b[-1][1])
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 50)
    ra = np.interp(grid, [p for _, p in a], [math.log(x) for x, _ in a])
    rb = np.interp(grid, [p for _, p in b], [math.log(x) for x, _ in b])
    return 100 * (math.exp((rb - ra).mean()) - 1)


def joint_main():
    from bench import psnr8
    rows = []
    for name in ("ui2", "ui"):
        src = load(ROOT / "testimgs" / f"{name}.png", 512)
        tensor = to_t(src)
        avif = curve(src, "AVIF")
        curves = {}
        for grad in (False, True):
            rects.GRAD_BOXES = grad
            pts = []
            for n in (300, 1000, 2000):
                m = cached_fit(name, tensor, n, 6000, img=np.asarray(src))
                for lam in (0.05, 0.2):
                    torch.manual_seed(0)
                    q = sq.train(m, tensor, lam)
                    buf = sq.encode(q)
                    p = psnr8(render_decoded(sq.decode(buf)), tensor)
                    a = at_size(avif, len(buf))
                    pts.append((len(buf), p))
                    row = dict(image=name, gradient_boxes=grad, blobs=n, lam=lam, bytes=len(buf), psnr=round(p, 3),
                               boxes=int(len(q.boxes)) if q.has_boxes else 0,
                               gradient=int(len(q.gidx)) if q.has_grad else 0,
                               avif_same_bytes=None if a is None else round(a[1], 3))
                    rows.append(row)
                    print(f"{name} grad={grad!s:5} N {n:5} lam {lam:<4} {len(buf):6d} B {p:6.2f} dB  "
                          f"boxes {row['boxes']:4} ({row['gradient']} grad)  AVIF {row['avif_same_bytes']}", flush=True)
            curves[grad] = sorted(pts)
        # upper envelope: keep points that beat every smaller file
        env = {g: [pt for i, pt in enumerate(c) if all(pt[1] > o[1] for o in c[:i])] for g, c in curves.items()}
        bd = bd_rate(env[False], env[True])
        rows.append(dict(image=name, bd_rate_pct=None if bd is None else round(bd, 2)))
        print(f"{name}: BD-rate gradient vs flat boxes {bd}", flush=True)
    rects.GRAD_BOXES = True
    (ROOT / "results" / "gradboxes.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    (shape_first_main if "shape-first" in sys.argv[1:] else joint_main)()
