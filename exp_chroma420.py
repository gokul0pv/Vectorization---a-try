"""Residual colour at half resolution (4:2:0) for GSR3?

Co and Cg of the residual are averaged over 2x2 pixels, coded as 8x8 DCT
blocks on the half-size planes (activity: the highest of the four full-size
blocks underneath), deblocked, and upsampled bilinearly. Luma is unchanged.
Real coded bits (gsimg/ac_native.cpp rc_put2), best base per rate on the
6 tuning pictures of exp_gsr2_tune.py, BD-rate against AVIF and JPEG XL.
usage: python exp_chroma420.py"""
import math

import cv2
import numpy as np

import exp_gsr2_tune as T
from exp_hybrid import bd_rate, envelope
from gsimg import ac, resid


def pad16(x):
    H, W = x.shape[:2]
    return np.pad(x, ((0, -H % 16), (0, -W % 16), (0, 0)), mode="edge")


def code_plane(enc, plane, step, act, bw):
    c = resid._blocks(plane)[:, resid.ZZ]
    q = (np.sign(c) * np.floor(np.abs(c) / step + 0.5 - resid.DEADZONE)).astype(np.int64)
    q = np.ascontiguousarray(q)
    act = np.ascontiguousarray(act, np.int32)
    ac._lib.rc_put2(enc.h, 1, q.ctypes.data, len(q), bw, act.ctypes.data, resid.BAND.ctypes.data, resid.ZZ32.ctypes.data)
    H, W = plane.shape
    return resid._deblock(resid._unblocks(q[:, np.argsort(resid.ZZ)] * step, H, W), step)


def encode420(img, gsq, step, chroma):
    H0, W0, _ = img.shape
    base = resid.render_base(gsq) if gsq else np.full_like(img, 128)
    img, base = pad16(img), pad16(base)
    H, W, _ = img.shape
    e = resid._energy(base)
    edges = np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95]).astype(np.uint32)
    act = np.searchsorted(edges, e).astype(np.int32)
    act_half = act.reshape(H // 16, 2, W // 16, 2).max((1, 3)).ravel()
    res = resid._ycc(img.astype(np.float64) - base)
    s = resid._steps(step, chroma)
    enc = ac.Encoder()
    rec = [code_plane(enc, res[0], s[0], act, W // 8)]
    for ch in (1, 2):
        half = res[ch].reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        r = code_plane(enc, half, s[ch], act_half, W // 16)
        rec.append(cv2.resize(r, (W, H), interpolation=cv2.INTER_LINEAR))
    out = np.clip(np.rint(base.astype(np.float64) + resid._rgb(np.stack(rec))), 0, 255).astype(np.uint8)
    return resid.HEAD.size + len(gsq) + len(enc.finish()), out[:H0, :W0]


def score420(chroma):
    ra, rj = [], []
    for name in T.NAMES:
        img, gs, cc = T._load(name)
        pts = []
        for g in gs:
            for st in T.STEPS:
                n, rec = encode420(img, g, st, chroma)
                pts.append((n, 10 * math.log10(255 ** 2 / ((rec.astype(np.float64) - img) ** 2).mean())))
        best = envelope(pts)
        ra.append(bd_rate([tuple(p) for p in cc["AVIF"]], best))
        rj.append(bd_rate([tuple(p) for p in cc["JXL"]], best))
    return float(np.mean(ra)), float(np.mean(rj))


if __name__ == "__main__":
    print("4:4:4 (GSR3):          vs AVIF %+.2f%%, vs JXL %+.2f%%" % T.score(), flush=True)
    for cr in (0.6, 0.8, 1.0):
        print(f"4:2:0 chroma step {cr}: vs AVIF %+.2f%%, vs JXL %+.2f%%" % score420(cr), flush=True)
