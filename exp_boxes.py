"""Measure rounded and linear-gradient box corrections to a decoded GSQ image."""
import argparse
import struct
import zlib

import cv2
import numpy as np
import torch
from PIL import Image

from bench import OUT, ROOT, at_size, cached_fit, curve, to_t
from exp_followup import WORK, psnr, render, save_results
from gsimg import sq

RECORD = struct.Struct("<4HBB6h")
FRAME = struct.Struct("<4sI")
COLOR_SCALE = 2
UI_BASE = OUT / "ui_300_sq_0.05_sym.gsq"


def basis(w, h, radius, axis):
    x = np.arange(w, dtype=np.float64)[None, :] + 0.5
    y = np.arange(h, dtype=np.float64)[:, None] + 0.5
    dx = np.abs(x - w / 2) - (w / 2 - radius)
    dy = np.abs(y - h / 2) - (h / 2 - radius)
    dist = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    coverage = np.clip(0.5 - dist, 0, 1)
    if axis == 0:
        return coverage[..., None]
    t = np.broadcast_to(x / w if axis == 1 else y / h, (h, w))
    return np.stack([coverage * (1 - t), coverage * t], axis=-1)


def patch(record, img):
    x, y, w, h, radius, axis, *rgb = record
    weights = np.asarray(rgb).reshape(2, 3)[:1 if axis == 0 else 2] / COLOR_SCALE
    img[y:y+h, x:x+w] += basis(w, h, radius, axis) @ weights


def pack(base, shapes, magic=b"GSB1"):
    return FRAME.pack(magic, len(base)) + base + zlib.compress(b"".join(RECORD.pack(*r) for r in shapes), 9)


def decode(buf):
    magic, size = FRAME.unpack_from(buf)
    if magic not in (b"GSB1", b"GSB2"):
        raise ValueError("invalid GSB1 file")
    split = FRAME.size + size
    img = render(buf[FRAME.size:split]).astype(np.float64)
    if magic == b"GSB2":
        img = 2 * (img - 128)
    for record in RECORD.iter_unpack(zlib.decompress(buf[split:])):
        patch(record, img)
    return np.rint(img).clip(0, 255).astype(np.int16)


def find_candidates(img):
    """Dense components of common colors provide candidate bounds."""
    rgb, count = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    boxes = set()
    for color in rgb[count >= 250]:
        mask = np.all(img == color, axis=2).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            if min(w, h) >= 14 and 0.66 * w * h <= area < 0.9 * mask.size:
                boxes.add((int(x), int(y), int(w), int(h)))
    return sorted(boxes, key=lambda b: (-b[2] * b[3], b))


def fit(target, base, candidates, radii, axes):
    current = base.astype(np.float64)
    records = []
    for x, y, w, h in candidates:
        sub = np.s_[y:y+h, x:x+w]
        residual = target[sub] - current[sub]
        err0 = np.square(target[sub] - np.rint(current[sub]).clip(0, 255)).sum()
        best, gain = None, 64
        for r in radii:
            if r * 2 > min(w, h):
                continue
            for axis in axes:
                weights = basis(w, h, r, axis)
                flat = weights.reshape(w * h, -1)
                coef = np.linalg.lstsq(flat, residual.reshape(-1, 3), rcond=None)[0]
                quant = np.rint(coef * COLOR_SCALE).astype(np.int16)
                trial = (current[sub] + weights @ (quant / COLOR_SCALE))
                err = np.square(target[sub] - np.rint(trial).clip(0, 255)).sum()
                if err0 - err > gain:
                    gain = err0 - err
                    rgb = quant.ravel().tolist()
                    best = (x, y, w, h, r, axis, *(rgb + [0] * (6 - len(rgb))))
        if best is not None:
            records.append(best)
            patch(best, current)
    return records, np.rint(current).clip(0, 255).astype(np.int16)


def fixture():
    img = np.full((320, 512, 3), (33, 42, 61), dtype=np.float64)
    geometry = []
    for i in range(8):
        x, y = 18 + i % 4 * 124, 28 + i // 4 * 143
        w, h, radius = 104, 112, (6, 12, 16, 22)[i % 4]
        axis = i % 3
        c0 = (195, 135 + i * 12, 65 + i * 15)
        c1 = (100 - i * 7, 75, 130)
        patch((x, y, w, h, radius, axis, *(2 * n for n in (*c0, *c1))), img)
        geometry.append((x, y, w, h))
    image = Image.fromarray(np.rint(img).clip(0, 255).astype(np.uint8))
    image.save(WORK / "gradient_fixture.png")
    return image, geometry


def shape_first(src, name, candidates, baselines):
    target = np.asarray(src, dtype=np.int16)
    background = np.broadcast_to(np.rint(np.median(target, axis=(0, 1))), target.shape)
    rows = {}
    for kind, (radii, axes) in {
        "flat": ((0,), (0,)),
        "rounded_gradient": ((0, 2, 4, 6, 8, 12, 16, 22), (0, 1, 2)),
    }.items():
        shapes, _ = fit(target, background, candidates, radii, axes)
        layer = np.zeros_like(background, dtype=np.float64)
        for record in shapes:
            patch(record, layer)
        values = np.rint((target - layer) / 2 + 128).clip(0, 255).astype(np.uint8)
        base_path = WORK / f"{name}_{kind}_first.gsq"
        if not base_path.exists():
            tensor = to_t(Image.fromarray(values))
            model = cached_fit(f"{name}_{kind}_first_v1", tensor, 300, 2500, img=values)
            torch.manual_seed(0)
            base_path.write_bytes(sq.encode(sq.train(model, tensor, 0.2), compact=True))
        base = base_path.read_bytes()
        data = pack(base, shapes, magic=b"GSB2")
        avif = at_size(baselines, len(data))
        rows[kind] = dict(boxes=len(shapes), bytes=len(data), psnr=psnr(target, decode(data)),
                          avif_psnr=round(avif[1], 4) if avif else None)
        (WORK / f"{name}_{kind}_first.gsb").write_bytes(data)
    return rows


def main(first):
    WORK.mkdir(parents=True, exist_ok=True)
    image, geometry = fixture()
    fixture_base = WORK / "gradient_fixture.gsq"
    if not fixture_base.exists():
        target = to_t(image)
        model = cached_fit("gradient_fixture_v1", target, 300, 2500, img=np.asarray(image))
        torch.manual_seed(0)
        fixture_base.write_bytes(sq.encode(sq.train(model, target, 0.05), compact=True))
    ui = Image.open(ROOT / "testimgs" / "ui.png").convert("RGB")
    rows = []
    cases = [(ui, "ui", UI_BASE, find_candidates(np.asarray(ui))),
             (image, "gradient_fixture", fixture_base, geometry)]
    for src, name, base_path, candidates in cases:
        target = np.asarray(src, dtype=np.int16)
        buf = base_path.read_bytes()
        if buf[:4] == sq.MAGIC:
            buf = sq.compact_headers(buf)
        base = render(buf)
        baselines = curve(src, "AVIF")
        row = dict(image=name, candidates=len(candidates), base_bytes=len(buf),
                   base_psnr=psnr(target, base), variants={})
        variants = {"flat": ((0,), (0,)), "rounded": ((0, 2, 4, 6, 8, 12, 16, 22), (0,)),
                    "gradient": ((0,), (0, 1, 2)),
                    "rounded_gradient": ((0, 2, 4, 6, 8, 12, 16, 22), (0, 1, 2))}
        for kind, (radii, axes) in variants.items():
            shapes, rec = fit(target, base, candidates, radii, axes)
            data = pack(buf, shapes)
            assert np.array_equal(decode(data), rec)
            avif = at_size(baselines, len(data))
            row["variants"][kind] = dict(boxes=len(shapes), bytes=len(data), psnr=psnr(target, rec),
                                          avif_psnr=round(avif[1], 4) if avif else None)
            (WORK / f"{name}_{kind}.gsb").write_bytes(data)
        if first:
            row["shape_first"] = shape_first(src, name, candidates, baselines)
        print(row, flush=True)
        rows.append(row)
    save_results("boxes", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape-first", action="store_true")
    main(parser.parse_args().shape_first)
