"""GSR2: blob picture + a residual coded with the blob picture as side information.

File:  b"GSR2" | uint16 H, W | float32 step, chroma | 5 x float32 activity edges |
       uint32 base length | base (.gsq, any GSQ version) | arithmetic-coded residual
The base may be empty (length 0): then the residual is coded on mid-grey.

Residual: picture - base (8-bit, the base as drawn by gsq_cpp's renderer) ->
YCoCg -> 8x8 orthonormal DCT -> uniform quantisation (step for Y,
step * chroma for Co/Cg, dead zone DEADZONE) -> gsimg/ac_native.cpp rc_put:
adaptive models by frequency band, base activity (the base's own 8x8 AC
energy, 6 buckets), nonzeros already coded in the block and the same
coefficient in the left/upper blocks. H and W must be multiples of 8.
Needs the native coder (gsimg/ac_native.dll) and the C++ viewer for the base.
"""
import ctypes
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import ac

MAGIC = b"GSR2"
HEAD = struct.Struct("<4sHHff5fI")
DEADZONE = 0.08
VIEWER = Path(__file__).resolve().parent.parent / "gsq_cpp" / "gsq_view.exe"

_n = 8
_k = np.arange(_n)
D = np.sqrt(2 / _n) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * _n))
D[0] /= np.sqrt(2)
_U, _V = np.meshgrid(np.arange(8), np.arange(8))
ZZ = np.argsort((_U + _V).ravel() * 64 + _V.ravel(), kind="stable")
BAND = np.select([(_U + _V) == 0, (_U + _V) <= 2, (_U + _V) <= 6], [0, 1, 2], 3).ravel()[ZZ].astype(np.int32)

if ac.NATIVE:
    for _name in ("rc_put", "rc_get"):
        _fn = getattr(ac._lib, _name)
        _fn.restype = None
        _fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]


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
    return np.sqrt((_blocks(_ycc(base.astype(np.float64))[0])[:, 1:] ** 2).sum(1)).astype(np.float32)


def _steps(step, chroma):
    s = np.float32(step)
    return [float(s), float(s * np.float32(chroma)), float(s * np.float32(chroma))]


def _reconstruct(base, q, steps, H, W):
    rec = np.stack([_unblocks(q[ch][:, np.argsort(ZZ)] * steps[ch], H, W) for ch in range(3)])
    return np.clip(np.rint(base.astype(np.float64) + _rgb(rec)), 0, 255).astype(np.uint8)


def encode(img, gsq=b"", step=4.0, chroma=1.15):
    """img uint8 H x W x 3 (multiples of 8); gsq the base file (b"" for none).
    Returns (bytes, the decoded picture)."""
    img = np.asarray(img, np.uint8)
    H, W, _ = img.shape
    assert H % 8 == 0 and W % 8 == 0, "H and W must be multiples of 8"
    base = render_base(gsq) if gsq else np.full_like(img, 128)
    e = _energy(base)
    edges = np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95]).astype(np.float32)
    act = np.searchsorted(edges, e).astype(np.int32)
    res = _ycc(img.astype(np.float64) - base)
    steps = _steps(step, chroma)
    enc = ac.Encoder()
    qs = []
    for ch in range(3):
        c = _blocks(res[ch])[:, ZZ]
        q = (np.sign(c) * np.floor(np.abs(c) / steps[ch] + 0.5 - DEADZONE)).astype(np.int64)
        q = np.ascontiguousarray(q)
        ac._lib.rc_put(enc.h, q.ctypes.data, len(q), W // 8, act.ctypes.data, BAND.ctypes.data)
        qs.append(q)
    head = HEAD.pack(MAGIC, H, W, np.float32(step), np.float32(chroma), *edges.tolist(), len(gsq))
    return head + gsq + enc.finish(), _reconstruct(base, qs, steps, H, W)


def decode(buf):
    magic, H, W, step, chroma, *rest = HEAD.unpack_from(buf)
    assert magic == MAGIC, magic
    edges, n = np.array(rest[:5], np.float32), rest[5]
    gsq = bytes(buf[HEAD.size:HEAD.size + n])
    base = render_base(gsq) if gsq else np.full((H, W, 3), 128, np.uint8)
    act = np.searchsorted(edges, _energy(base)).astype(np.int32)
    dec = ac.Decoder(buf[HEAD.size + n:])
    nb = (H // 8) * (W // 8)
    qs = []
    for ch in range(3):
        q = np.empty((nb, 64), np.int64)
        ac._lib.rc_get(dec.h, q.ctypes.data, nb, W // 8, act.ctypes.data, BAND.ctypes.data)
        qs.append(q)
    return _reconstruct(base, qs, _steps(step, chroma), H, W)
