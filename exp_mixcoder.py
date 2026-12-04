"""Coefficient coder study for GSR8 (no base): ideal code lengths of the
GSR8 levels under the current models (variant 0) and a binarised
logistic-mixing coder (variant 1, exp_mixcoder.cpp). Levels are the real
encoder's (tree.choose + rc5_put_rdo_x, DC prediction as resid.encode picks).
Reports coefficient bits and the change in whole-file size.
Parameters (exp_mixcoder.cpp P[]): mixer lr, counter limit, initial weight,
APM share, input mask, input-7 counter limit, signs modelled (0/1), second
weight set (0/1). Input 7 is the same frequency in a left/upper leaf of any size.
Measured (whole-file, 6 pictures x 5 steps):
  6 inputs, lr 0.002                    -3.65%
  lr 0.006, limit 127, w0 0.2           -4.17%
  + last-nonzero distance input, APM    -4.48%   (a fast-rate duplicate input: no gain)
  + context-coded signs                 -5.37%
  + second weight set                   -5.50%
  + any-size neighbour input (mask 511) -5.56%   -> gsq_cpp/mix.hpp (GSR9 / GSRA)
usage: python exp_mixcoder.py [lr limit w0 apm mask limit7 signs mix2]"""
import ctypes
import subprocess
import sys

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from gsimg import ac, resid, tree

NAMES = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
STEPS = (2.4, 5.0, 10.0, 20.0, 40.0)
DLL = OUT / "exp_mixcoder.dll"
GXX = r"C:\Users\ADMIN\AppData\Local\winlibs-gcc16\mingw64\bin\g++.exe"


def lib():
    src = ROOT / "exp_mixcoder.cpp"
    if not DLL.exists() or DLL.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([GXX, "-O2", "-shared", "-static", "-o", str(DLL), str(src)], check=True)
    L = ctypes.CDLL(str(DLL))
    v, i, l = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    L.estimate.argtypes = [i, i, v, v, v, l, v, l, l, i, v]
    L.set_params.argtypes = [v, i]
    return L


def levels(img, step):
    """What resid.encode wrote with no base as GSR7/GSR8: (file bytes, dcpred, size, [q0,q1,q2])."""
    img = resid._pad(img, 32)
    H, W, _ = img.shape
    res = resid._ycc(img.astype(np.float64) - 128)
    steps = resid._steps(step, 1.15)
    act = np.zeros((H // 8) * (W // 8), np.int32)
    best = None
    for dc in (False, True):
        size = tree.choose(res, steps, resid.DEADZONE, dc)
        lv = tree.leaves(size)
        enc = ac.Encoder()
        qs = tree.put(enc, [tree.gather(res[ch], lv) for ch in range(3)], steps, size, act, dc, 0.06,
                      resid.DEADZONE, 2)   # GSR8 levels
        n = len(enc.finish())
        if best is None or n < best[0]:
            best = (n, dc, size, qs)
    return best


_cache = {}


def run(L, variant, cross=1, verbose=False):
    tot_file = tot_d = 0.0
    per = []
    for name in NAMES:
        img = np.asarray(Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB"))
        fb = db = 0.0
        for s in STEPS:
            key = (name, s)
            if key not in _cache:
                _cache[key] = levels(img, s)
            n, dc, size, qs = _cache[key]
            qs = [np.ascontiguousarray(q, np.int64) for q in qs]
            bh, bw = size.shape
            out0 = (ctypes.c_double * 3)()
            out1 = (ctypes.c_double * 3)()
            L.estimate(0, int(dc), qs[0].ctypes.data, qs[1].ctypes.data, qs[2].ctypes.data, len(qs[0]),
                       size.ctypes.data, bh, bw, cross, out0)
            L.estimate(variant, int(dc), qs[0].ctypes.data, qs[1].ctypes.data, qs[2].ctypes.data, len(qs[0]),
                       size.ctypes.data, bh, bw, cross, out1)
            b0, b1 = sum(out0) / 8, sum(out1) / 8
            if verbose:
                print(f"  {name} step {s:5.1f}: file {n} B, est v0 {b0:.0f} B, v{variant} {b1:.0f} B "
                      f"({100 * (b1 / b0 - 1):+.2f}%), Y/Co/Cg {[round(100 * (x / y - 1), 1) for x, y in zip(out1, out0)]}")
            fb += n
            db += b1 - b0
        per.append(100 * db / fb)
        tot_file += fb
        tot_d += db
    return 100 * tot_d / tot_file, per


if __name__ == "__main__":
    L = lib()
    p = [float(x) for x in sys.argv[1:]] or [0.006, 127, 0.2, 0.5, 511, 127, 1, 1]
    L.set_params((ctypes.c_double * 8)(*p, *[0] * (8 - len(p))), 8)
    tot, per = run(L, 1, verbose=True)
    print(f"params {p}: whole-file change {tot:+.2f}% | per picture {[round(x, 2) for x in per]}")
