"""GSR2 to GSRC: blob picture + a residual coded with the blob picture as side information.

File:  b"GSRC" (or b"GSRB" ... b"GSR2") | uint16 H, W | float32 step, chroma | 5 x uint32 activity edges |
       uint32 base length | base (.gsq, any GSQ version) | arithmetic-coded residual
The base may be empty (length 0): then the residual is coded on mid-grey.

Residual: picture - base (8-bit, the base as drawn by gsq_cpp's renderer) ->
YCoCg -> 8x8 orthonormal DCT -> uniform quantisation (step for Y,
step * chroma for Co/Cg, dead zone DEADZONE) -> gsimg/ac_native.cpp rc_put2:
adaptive models by frequency band, base activity (integer: the sum of
absolute differences of the base's luma r+2g+b inside each 8x8 block, 6
buckets, so every decoder gets the same buckets) and, in GSR3, the summed
magnitude of the already coded neighbours (u-1,v), (u,v-1), (u-1,v-1) in the
block and of the same coefficient in the left/upper blocks (7 buckets; -4%
bits against GSR2, which used nonzeros so far and the neighbour blocks). GSR4
is GSR3 with each block's quantised DC predicted from the left/upper/upper-left
DC levels (MED); the encoder writes both and keeps the smaller. It wins when
there is no base or the base is poor (smooth pictures), and loses with a good
base, whose residual DC is not smooth. GSR5 / GSR6 (TREE, the default, see
gsimg/tree.py) replace the 8x8 grid with 8x8, 16x16 or 32x32 transforms
chosen per 32x32 area; GSR6 is the one with DC prediction. GSR7 / GSR8
(AMODE 2, the default) are GSR5 / GSR6 with a causal activity context in
place of the base's: whether the mean AC magnitude of the decoded left/upper
neighbours (for chroma, averaged with the same cells' luma) is under 3. GSR9 /
GSRA (AMODE 3, the default) are GSR7 / GSR8 with the mixing coder of
gsq_cpp/mix.hpp: binarised levels and signs, each decision a logistic mix of
adaptive counters under 8 contexts, incl. the same coefficient in the luma
(and Co) leaf. GSRB / GSRC (SMALL, the default) are GSR9 / GSRA
with 4x4 leaves as well (cells of 4 pixels; tree.SIZES4). A light
deblocking filter (DEBLOCK) smooths the residual across block edges (on the
4-pixel grid for GSRB / GSRC). The residual is rebuilt in the same order as
gsq_cpp/gsr.hpp, so the C++ decoder gives exactly the same picture.
Any size: the picture and the base are padded to whole 8x8 blocks by
repeating their edge pixels, and the decoder crops back to H x W.
Needs the native coder (gsimg/ac_native.dll) and the C++ viewer for the base.
"""
import ctypes
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import ac, tree

MAGIC = b"GSR3"   # GSR4 (DC prediction) is chosen per file when it is smaller; see encode()
SCHEME = {b"GSR2": 0, b"GSR3": 1, b"GSR4": 2}
TREE_SCHEME = {b"GSR5": (0, 0, 8), b"GSR6": (1, 0, 8), b"GSR7": (0, 2, 8), b"GSR8": (1, 2, 8), b"GSR9": (0, 3, 8),
               b"GSRA": (1, 3, 8), b"GSRB": (0, 3, 4), b"GSRC": (1, 3, 4)}   # gsimg/tree.py: (DC prediction, activity mode, smallest leaf)
SMALL = True       # with AMODE 3: 4x4 leaves too (GSRB / GSRC)
AMODE = 3          # tree coder for new files: 0 base activity (GSR5/6), 2 causal activity (GSR7/8), 3 mixing coder (GSR9/GSRA)
DCPRED = True     # also try GSR4 (GSR6 with TREE) and keep the smaller file
TREE = True       # 8x8 / 16x16 / 32x32 transforms per area (GSR5..GSR8)
HEAD = struct.Struct("<4sHHff5II")
DEADZONE = 0.08
ONE_T = (0.58, 0.58)   # threshold (luma, chroma) for coding a coefficient as +-1, in steps
ONE_BAND = 0.0         # added per frequency band (0..3)
VIEWER = Path(__file__).resolve().parent.parent / "gsq_cpp" / "gsq_view.exe"

_n = 8
_k = np.arange(_n)
D = np.sqrt(2 / _n) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * _n))
D[0] /= np.sqrt(2)
_U, _V = np.meshgrid(np.arange(8), np.arange(8))
ZZ = np.argsort((_U + _V).ravel() * 64 + _V.ravel(), kind="stable")
BAND = np.select([(_U + _V) == 0, (_U + _V) <= 2, (_U + _V) <= 6], [0, 1, 2], 3).ravel()[ZZ].astype(np.int32)

ZZ32 = ZZ.astype(np.int32)
RDO_MIX = 0.075   # the same for the mixing coder (AMODE 3; exp_gsr2_tune: 0.04 -0.8, 0.06 -0.1 pts)
RDO = 0.06    # lambda (squared quantiser steps per bit) for rate-distortion quantisation; None = dead-zone rounding (exp_gsr2_tune.py: -2 pts vs AVIF)
if ac.NATIVE:
    ac._lib.rc_put2_rdo.restype = None
    ac._lib.rc_put2_rdo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double]
    for _name in ("rc_put2", "rc_get2"):
        _fn = getattr(ac._lib, _name)
        _fn.restype = None
        _fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]


def render_base(gsq):
    """The base exactly as the C++ viewer draws it (uint8 H x W x 3)."""
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "b.gsq", Path(t) / "b.png"
        src.write_bytes(gsq)
        subprocess.run([str(VIEWER), str(src), str(dst)], check=True, capture_output=True)
        return np.asarray(Image.open(dst).convert("RGB"))


def _blocks(x):
    H, W = x.shape
    b = x.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    return (D @ b @ D.T).reshape(-1, 64)


def _unblocks(c, H, W):
    b = D.T @ c.reshape(-1, 8, 8) @ D
    return b.reshape(H // 8, W // 8, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)


def _ycc(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([(r + 2 * g + b) / 4, (r - b) / 2, (-r + 2 * g - b) / 4])


def _rgb(y):
    Y, co, cg = y
    return np.stack([Y + co - cg, Y + cg, Y - co - cg], -1)


def _energy(base):
    """Integer activity per 8x8 block: sum |dx| + |dy| of luma r + 2g + b inside the block."""
    b = base.astype(np.int64)
    y = b[..., 0] + 2 * b[..., 1] + b[..., 2]
    H, W = y.shape
    dx = np.zeros_like(y)
    dy = np.zeros_like(y)
    dx[:, 1:] = np.abs(np.diff(y, axis=1))
    dy[1:] = np.abs(np.diff(y, axis=0))
    dx[:, ::8] = 0          # only differences inside a block
    dy[::8] = 0
    return (dx + dy).reshape(H // 8, 8, W // 8, 8).sum((1, 3)).ravel()


def _steps(step, chroma):
    s = np.float32(step)
    return [float(s), float(s * np.float32(chroma)), float(s * np.float32(chroma))]


DEBLOCK = (1.0, 0.5, 0.25)   # (alpha, beta, tc) in quantiser steps; None = off (exp_gsr2_tune.py: -3.3 pts vs AVIF)


def _deblock_axis(r, step, alpha, beta, tc, mask=None, g=8):
    """H.264-style normal filter across the vertical g-pixel grid edges of r (H, W);
    mask (H, W/g - 1): only where True (edges between blocks of a GSR5+ partition)."""
    p1, p0, q0, q1 = r[:, g - 2::g][:, :-1], r[:, g - 1::g][:, :-1], r[:, g::g], r[:, g + 1::g]
    ok = (np.abs(q0 - p0) < alpha * step) & (np.abs(p1 - p0) < beta * step) & (np.abs(q1 - q0) < beta * step)
    if mask is not None:
        ok &= mask
    d = np.clip((4 * (q0 - p0) + (p1 - q1)) / 8, -tc * step, tc * step) * ok
    r[:, g - 1::g][:, :-1] = p0 + d
    r[:, g::g] = q0 - d
    return r


def _deblock(r, step, masks=(None, None), g=8):
    if DEBLOCK is None:
        return r
    a, b, t = DEBLOCK
    r = _deblock_axis(r.copy(), step, a, b, t, masks[0], g)
    return _deblock_axis(r.T.copy(), step, a, b, t, masks[1], g).T


def _reconstruct(base, q, steps, H, W):
    rec = np.stack([_deblock(_unblocks(q[ch][:, np.argsort(ZZ)] * steps[ch], H, W), steps[ch]) for ch in range(3)])
    return np.clip(np.rint(base.astype(np.float64) + _rgb(rec)), 0, 255).astype(np.uint8)


def _pad(x, m=8):
    H, W = x.shape[:2]
    return np.pad(x, ((0, -H % m), (0, -W % m), (0, 0)), mode="edge")


def _reconstruct_tree(base, qs, steps, lv, H, W, cs=8):
    masks = tree.edge_masks(lv, H, W, cs)
    rec = np.stack([_deblock(tree.place(qs[ch] * steps[ch], lv, H, W, cs), steps[ch], masks, cs) for ch in range(3)])
    return np.clip(np.rint(base.astype(np.float64) + _rgb(rec)), 0, 255).astype(np.uint8)


def encode(img, gsq=b"", step=4.0, chroma=1.15):
    """img uint8 H x W x 3; gsq the base file (b"" for none).
    Returns (bytes, the decoded picture)."""
    img = np.asarray(img, np.uint8)
    H0, W0, _ = img.shape
    base = render_base(gsq) if gsq else np.full_like(img, 128)
    assert base.shape == img.shape, "the base must have the picture's size"
    img, base = _pad(img, 32 if TREE else 8), _pad(base, 32 if TREE else 8)
    H, W, _ = img.shape
    e = _energy(base)
    edges = np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95]).astype(np.uint32)
    act = np.searchsorted(edges, e).astype(np.int32)
    res = _ycc(img.astype(np.float64) - base)
    steps = _steps(step, chroma)
    if TREE:
        best = None
        cs = 4 if (SMALL and AMODE == 3) else 8
        for dc in ((False, True) if DCPRED else (False,)):
            size = tree.choose(res, steps, DEADZONE, dc, tree.SIZES4 if cs == 4 else tree.SIZES)
            lv = tree.leaves(size, cs)
            enc = ac.Encoder()
            rdo = RDO_MIX if (AMODE == 3 and RDO is not None) else RDO
            qs = tree.put(enc, [tree.gather(res[ch], lv, cs) for ch in range(3)], steps, size, act, dc, rdo, DEADZONE,
                          AMODE, cs)
            data = enc.finish()
            if best is None or len(data) < len(best[1]):
                best = ({v: k for k, v in TREE_SCHEME.items()}.get((int(dc), AMODE, cs), b"GSR?"), data, qs, lv)
        magic, data, qs, lv = best
        head = HEAD.pack(magic, H0, W0, np.float32(step), np.float32(chroma), *edges.tolist(), len(gsq))
        return head + gsq + data, _reconstruct_tree(base, qs, steps, lv, H, W, cs)[:H0, :W0]
    coefs = [_blocks(res[ch])[:, ZZ] for ch in range(3)]
    best = None
    for magic in ((MAGIC, b"GSR4") if DCPRED and MAGIC == b"GSR3" else (MAGIC,)):
        data, qs = _code(coefs, steps, SCHEME[magic], W // 8, act)
        if best is None or len(data) < len(best[1]):
            best = (magic, data, qs)
    magic, data, qs = best
    head = HEAD.pack(magic, H0, W0, np.float32(step), np.float32(chroma), *edges.tolist(), len(gsq))
    return head + gsq + data, _reconstruct(base, qs, steps, H, W)[:H0, :W0]


def _code(coefs, steps, scheme, bw, act):
    enc = ac.Encoder()
    qs = []
    for ch, c in enumerate(coefs):
        if RDO is not None:   # encoder-only: rate-distortion choice per coefficient (ac_native.cpp rc_put2_rdo)
            xs = np.ascontiguousarray(c / steps[ch])
            q = np.zeros(xs.shape, np.int64)
            ac._lib.rc_put2_rdo(enc.h, scheme, xs.ctypes.data, q.ctypes.data, len(q), bw, act.ctypes.data,
                                BAND.ctypes.data, ZZ32.ctypes.data, float(RDO))
            qs.append(q)
            continue
        x = np.abs(c) / steps[ch]
        q = np.floor(x + 0.5 - DEADZONE)
        q[(q == 1) & (x < ONE_T[ch > 0] + ONE_BAND * BAND)] = 0   # 0 -> 1 needs more than the rounding point
        q = np.ascontiguousarray((np.sign(c) * q).astype(np.int64))
        ac._lib.rc_put2(enc.h, scheme, q.ctypes.data, len(q), bw, act.ctypes.data, BAND.ctypes.data,
                        ZZ32.ctypes.data)
        qs.append(q)
    return enc.finish(), qs


def decode(buf):
    magic, H0, W0, step, chroma, *rest = HEAD.unpack_from(buf)
    assert magic in SCHEME or magic in TREE_SCHEME, magic
    m = 32 if magic in TREE_SCHEME else 8
    H, W = H0 + (-H0 % m), W0 + (-W0 % m)
    edges, n = np.array(rest[:5], np.uint32), rest[5]
    gsq = bytes(buf[HEAD.size:HEAD.size + n])
    base = _pad(render_base(gsq) if gsq else np.full((H0, W0, 3), 128, np.uint8), m)
    act = np.searchsorted(edges, _energy(base)).astype(np.int32)
    dec = ac.Decoder(buf[HEAD.size + n:])
    if magic in TREE_SCHEME:
        dc, am, cs = TREE_SCHEME[magic]
        size, qs = tree.get(dec, H // cs, W // cs, act, dc, am, cs)
        return _reconstruct_tree(base, qs, _steps(step, chroma), tree.leaves(size, cs), H, W, cs)[:H0, :W0]
    nb = (H // 8) * (W // 8)
    qs = []
    for ch in range(3):
        q = np.empty((nb, 64), np.int64)
        ac._lib.rc_get2(dec.h, SCHEME[magic], q.ctypes.data, nb, W // 8, act.ctypes.data, BAND.ctypes.data,
                        ZZ32.ctypes.data)
        qs.append(q)
    return _reconstruct(base, qs, _steps(step, chroma), H, W)[:H0, :W0]
