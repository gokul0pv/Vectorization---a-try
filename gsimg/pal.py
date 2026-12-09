"""GSP1 / GSP2 / GSP3: colour-index coder for screenshots and flat art (gsq_cpp/pal.hpp).

File:  b"GSP3" (or b"GSP2", b"GSP1") | uint16 H, W | float32 lam | arithmetic-coded pixels
Each pixel repeats a neighbour's colour (W, N, NE, NW, WW, NN), or takes a
colour seen before (index in order of first appearance), or is a new colour
(G, R-G, B-G as differences from the left pixel); every decision is mixed
from adaptive counters as in the GSR9+ coefficient coder. lam = 0 is
lossless; above it, the encoder picks per pixel the option (a neighbour's
colour, the nearest seen colour, the exact colour) with the least squared
RGB error + lam * bits under the live model (lam stored for information only).
GSP2 adds a match model: the colour that followed the last place with the
same 2-D neighbourhood is one more candidate and a context. GSP3 (the
default for lossless files; lossy files use GSP2) predicts a new colour by MED of W, N, NW per channel, or as a blend
A + alpha/16 (B - A) of two neighbour colours (pair and alpha coded), which
ever the model codes in fewer bits.
Needs the native coder (gsimg/ac_native.dll)."""
import ctypes
import struct

import numpy as np

from . import ac

MAGIC = None   # default: GSP3 lossless (lam 0), GSP2 lossy (GSP3 lossy is 2-4% bigger: open question)
VERSION = {b"GSP1": 1, b"GSP2": 2, b"GSP3": 3}
HEAD = struct.Struct("<4sHHf")

if ac.NATIVE:
    _v, _l = ctypes.c_void_p, ctypes.c_int64
    ac._lib.pal_put.restype = _l
    ac._lib.pal_put.argtypes = [_v, _l, _l, _v, _v, ctypes.c_double, ctypes.c_int, _v, _v]
    ac._lib.pal_get.restype = _l
    ac._lib.pal_get.argtypes = [_v, _l, _l, _v, _v, ctypes.c_int, _v]


def encode(img, lam=0.0, magic=MAGIC, skip=None, cost=None):
    """img uint8 H x W x 3; skip: optional H x W bool, pixels left out (hybrid);
    cost: optional H x W float32 array, filled with the bits spent per pixel.
    Returns (bytes, the decoded picture; skipped pixels as given)."""
    magic = magic or (b"GSP3" if lam == 0 else b"GSP2")
    rgb = np.ascontiguousarray(np.asarray(img, np.uint8)).copy()
    H, W, _ = rgb.shape
    ids = np.zeros((H, W), np.int32)
    enc = ac.Encoder()
    ac._lib.pal_put(enc.h, H, W, rgb.ctypes.data, ids.ctypes.data, float(lam), VERSION[magic], _skip(skip, H, W),
                    None if cost is None else cost.ctypes.data)
    return HEAD.pack(magic, H, W, float(lam)) + enc.finish(), rgb


def _skip(skip, H, W):
    if skip is None:
        return None
    global _keep
    _keep = np.ascontiguousarray(skip, np.uint8).reshape(H, W)
    return _keep.ctypes.data


def decode(buf, skip=None):
    magic, H, W, _ = HEAD.unpack_from(buf)
    assert magic in VERSION, magic
    rgb = np.zeros((H, W, 3), np.uint8)
    ids = np.zeros((H, W), np.int32)
    dec = ac.Decoder(bytes(buf[HEAD.size:]))
    ac._lib.pal_get(dec.h, H, W, rgb.ctypes.data, ids.ctypes.data, VERSION[magic], _skip(skip, H, W))
    return rgb
