"""GSH1: screenshot with photos inside = GSP2 colour-index coder for the flat
parts + GSRC transform coder for the photo parts.

File:  b"GSH1" | uint16 H, W | uint8 tile | uint8 mask kind (0 none, 1 all, 2 bits) |
       [mask bits: ceil(H/tile) x ceil(W/tile), row-major, np.packbits] |
       uint32 GSP length | GSP file | GSR file
A set mask bit sends that tile to the transform coder: the GSR file codes the
picture with every other pixel replaced (mid-grey in 32x32 areas with no
photo tile, so their residual is zero and nearly free; inpainted in areas
that have one, so the tile edges stay smooth), and the GSP file skips those
tiles (they count as outside the picture). Either part may be empty.
Tiles go to the transform coder when under REP of their pixels exactly repeat
the left or upper pixel's colour (screenshot tiles: 0.75-1.0; photo tiles,
smooth or not: 0.0-0.3). A first rule, "at least 128 colours", sent smooth
photo areas to the colour-index coder (Kodak +41% vs AVIF).
"""
import struct

import cv2
import numpy as np

from . import pal, resid

MAGIC = b"GSH1"
HEAD = struct.Struct("<4sHHBB")
TILE = 16
REP = 0.5      # photo tile: fewer of its pixels than this repeat W or N exactly
K_LAM = 0.015  # GSP lambda = K_LAM * step^2 (dashboard: 0.005 -16%, 0.015 -17%, 0.15 +15% at NCOL 64)


def photo_mask(img, tile=TILE, rep=REP):
    """(ceil(H/tile), ceil(W/tile)) bool: tiles where under rep of the pixels
    have exactly the colour of their left or upper neighbour."""
    H, W, _ = img.shape
    same = np.zeros((H, W), bool)
    same[:, 1:] = (img[:, 1:] == img[:, :-1]).all(2)
    same[1:] |= (img[1:] == img[:-1]).all(2)
    th, tw = -(-H // tile), -(-W // tile)
    s = np.zeros((th * tile, tw * tile))
    c = np.zeros((th * tile, tw * tile))
    s[:H, :W] = same
    c[:H, :W] = 1
    r = s.reshape(th, tile, tw, tile).sum((1, 3)) / c.reshape(th, tile, tw, tile).sum((1, 3))
    return r < rep


def _pixels(mask, tile, H, W):
    return np.repeat(np.repeat(mask, tile, 0), tile, 1)[:H, :W]


def _fill(img, skip):
    """The picture the transform coder sees: photo pixels kept, the rest grey,
    or inpainted inside 32x32 areas that hold photo pixels."""
    H, W, _ = img.shape
    out = np.full_like(img, 128)
    out[skip] = img[skip]
    near = np.zeros((H, W), bool)
    for y in range(0, H, 32):
        for x in range(0, W, 32):
            if skip[y:y + 32, x:x + 32].any():
                near[y:y + 32, x:x + 32] = True
    hole = (near & ~skip).astype(np.uint8)
    if hole.any():
        out = cv2.inpaint(out, hole, 3, cv2.INPAINT_TELEA)
        out[~near] = 128
    return out


def encode(img, step=5.0, lam=None, mask=None, tile=TILE):
    """Returns (bytes, the decoded picture). lam defaults to K_LAM * step^2."""
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    H, W, _ = img.shape
    mask = photo_mask(img, tile) if mask is None else mask
    lam = K_LAM * step * step if lam is None else lam
    skip = _pixels(mask, tile, H, W)
    rec = np.zeros_like(img)
    gsr = gsp = b""
    if mask.any():
        gsr, r = resid.encode(_fill(img, skip), b"", step)
        rec[skip] = r[skip]
    if not mask.all():
        gsp, r = pal.encode(img, lam, skip=skip if mask.any() else None)
        rec[~skip] = r[~skip]
    kind = 0 if not mask.any() else 1 if mask.all() else 2
    bits = np.packbits(mask.ravel()).tobytes() if kind == 2 else b""
    return HEAD.pack(MAGIC, H, W, tile, kind) + bits + struct.pack("<I", len(gsp)) + gsp + gsr, rec


C_PICK = 0.12          # encode_auto: J = SSE (RGB, summed) + C_PICK * step^2 * bits
PICK_REPS = (0.5, 0.7)  # masks tried by encode_auto, besides all-photo and none


def encode_auto(img, step=5.0, c=C_PICK, reps=PICK_REPS):
    """Tries the masks of PICK_REPS, all tiles to the transform coder and none,
    and keeps the file with the least SSE + c * step^2 * bits."""
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    th, tw = -(-img.shape[0] // TILE), -(-img.shape[1] // TILE)
    masks = [photo_mask(img, rep=r) for r in reps] + [np.ones((th, tw), bool), np.zeros((th, tw), bool)]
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


def decode(buf):
    magic, H, W, tile, kind = HEAD.unpack_from(buf)
    assert magic == MAGIC, magic
    th, tw = -(-H // tile), -(-W // tile)
    nb = (th * tw + 7) // 8 if kind == 2 else 0
    o = HEAD.size
    if kind == 2:
        mask = np.unpackbits(np.frombuffer(buf[o:o + nb], np.uint8))[:th * tw].reshape(th, tw).astype(bool)
    else:
        mask = np.full((th, tw), kind == 1)
    o += nb
    (n,) = struct.unpack_from("<I", buf, o)
    o += 4
    gsp, gsr = bytes(buf[o:o + n]), bytes(buf[o + n:])
    skip = _pixels(mask, tile, H, W)
    rec = np.zeros((H, W, 3), np.uint8)
    if gsr:
        rec[skip] = resid.decode(gsr)[skip]
    if gsp:
        rec[~skip] = pal.decode(gsp, skip=skip if mask.any() else None)[~skip]
    return rec
