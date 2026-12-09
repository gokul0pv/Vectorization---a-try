"""Tried and dropped (9 December): choosing GSRC or GSP2 per 16x16 tile by
measured cost. One whole-picture encode with each coder counts the bits spent
on every pixel (gsq_cpp/pal.hpp pcost) and every coefficient
(ac_native.cpp rcB_put_rdo_cost; per leaf, spread over its pixels, sums to
the real file size); each tile goes to the coder with the smaller
SSE + 0.12 * step^2 * bits; that mask is added to encode_auto's candidates.
Result (vs AVIF, BD-rate; per-picture masks in brackets): dashboard -32.6%
(-32.8%), table -71.8% (-70.2%), heat map -66.3% (-66.3%), kodim20 -13.4%
(-21.6%), kodim23 -24.6% (-26.5%), poster -8.5% (-9.3%), Moon -44.3% (-44.3%).
No gain: picking at a fixed step by J can land off the convex hull, so one
more candidate can make the curve worse.
usage: python exp_area.py"""
import math
import os
import sys

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

from bench import curve
from exp_hybrid import bd_rate, envelope
from gsimg import hybrid, pal, resid
from gsimg.hybrid import TILE, K_LAM, C_PICK, PICK_REPS, photo_mask, encode

def _gsp_bits(img, lam):
    """GSP2 on the whole picture: (decoded picture, bits per pixel)."""
    cost = np.zeros(img.shape[:2], np.float32)
    _, rec = pal.encode(img, lam, cost=cost)
    return rec, cost


def _gsrc_bits(img, step):
    """GSRC on the whole picture: (decoded picture, bits per pixel). The bits of
    each leaf (3 channels) are spread evenly over its pixels and scaled to the
    real file's size."""
    import ctypes
    from gsimg import ac, tree
    lib = ac._lib
    if not getattr(lib, "_cost_ready", False):
        _v, _i, _l, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double
        lib.rcB_put_rdo_cost.restype = None
        lib.rcB_put_rdo_cost.argtypes = [_v, _i, _i, _v, _v, _v, _v, _v, _l, _l, _v, _v, _d, _i, _v]
        lib._cost_ready = True
    buf, rec = resid.encode(img, b"", step)
    H0, W0, _ = img.shape
    x = resid._pad(img, 32)
    H, W, _ = x.shape
    res = resid._ycc(x.astype(np.float64) - 128.0)
    steps = resid._steps(step, 1.15)
    size = tree.choose(res, steps, resid.DEADZONE, True, tree.SIZES4)
    lv = tree.leaves(size, 4)
    bh, bw = size.shape
    enc = ac.Encoder()
    lib.rcB_part_put(enc.h, size.ctypes.data, bh, bw, 4)
    qs, mags, per_leaf = [], [], np.zeros(len(lv))
    starts = np.cumsum([0] + [n * n for _, _, n in lv])
    for ch in range(3):
        xs = np.ascontiguousarray(tree.gather(res[ch], lv, 4) / steps[ch])
        q = np.zeros(len(xs), np.int64)
        mag = np.zeros(bh * bw, np.int32)
        bits = np.zeros(len(xs))
        lib.rcB_put_rdo_cost(enc.h, 1, ch, xs.ctypes.data, q.ctypes.data, qs[0].ctypes.data if ch else None,
                             qs[1].ctypes.data if ch == 2 else None, size.ctypes.data, bh, bw, mag.ctypes.data,
                             mags[0].ctypes.data if ch else None, float(resid.RDO_MIX), 4, bits.ctypes.data)
        per_leaf += np.add.reduceat(bits, starts[:-1])
        qs.append(q)
        mags.append(mag)
    pix = np.zeros((H, W))
    for (cy, cx, n), b in zip(lv, per_leaf):
        pix[cy * 4:cy * 4 + n, cx * 4:cx * 4 + n] = b / (n * n)
    pix = pix[:H0, :W0]
    pix *= 8 * len(buf) / max(pix.sum(), 1e-9)
    return rec, pix


def _tile_sum(a, tile):
    H, W = a.shape
    th, tw = -(-H // tile), -(-W // tile)
    b = np.zeros((th * tile, tw * tile))
    b[:H, :W] = a
    return b.reshape(th, tile, tw, tile).sum((1, 3))


C_AREA = 0.12   # encode_area: tile J = SSE + C_AREA * step^2 * bits


def area_mask(img, step, c=C_AREA, tile=TILE):
    """Per tile, the coder with the smaller SSE + c * step^2 * bits, from one
    whole-picture encode with each (bits per pixel counted inside the coders)."""
    f = img.astype(np.float64)
    rp, bp = _gsp_bits(img, K_LAM * step * step)
    rt, bt = _gsrc_bits(img, step)
    lam = c * step * step
    jp = _tile_sum(((rp - f) ** 2).sum(2) + lam * bp, tile)
    jt = _tile_sum(((rt - f) ** 2).sum(2) + lam * bt, tile)
    return jt < jp


def encode_area(img, step=5.0, c=C_PICK):
    """encode_auto's candidates plus the per-tile cost mask (area_mask); keeps
    the file with the least SSE + c * step^2 * bits."""
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    th, tw = -(-img.shape[0] // TILE), -(-img.shape[1] // TILE)
    masks = [area_mask(img, step)] + [photo_mask(img, rep=r) for r in PICK_REPS] + [np.ones((th, tw), bool),
                                                                                    np.zeros((th, tw), bool)]
    best, seen = None, set()
    for m in masks:
        key = m.tobytes()
        if key in seen:
            continue
        seen.add(key)
        buf, rec = encode(img, step, mask=m)
        j = ((rec.astype(np.float64) - img) ** 2).sum() + c * step * step * 8 * len(buf)
        if best is None or j < best[0]:
            best = (j, buf, rec)
    return best[1], best[2]



STEPS = (0.8, 1.2, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
PICS = ["testimgs/real/qt_dashboard.png", "testimgs/real/qt_table.png", "testimgs/real/mpl_heatmap.png", "kodak/kodim20.png",
        "kodak/kodim23.png", "out/commons_14_orig.png", "out/nasa_19_orig.png"]


def one(p):
    im = Image.open(p).convert("RGB")
    img = np.asarray(im)
    avif = envelope([(b, q) for b, q, _ in curve(im, "AVIF")])
    pts = []
    for s in STEPS:
        buf, rec = encode_area(img, s)
        pts.append((len(buf), 10 * math.log10(255 ** 2 / max(((rec.astype(float) - img) ** 2).mean(), 1e-12))))
    return os.path.basename(p), bd_rate(avif, envelope(pts))


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as ex:
        for name, v in ex.map(one, PICS):
            print(f"{name:22s} per-tile cost mask: vs AVIF {v:+.1f}%", flush=True)
