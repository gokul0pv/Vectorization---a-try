"""GSR5 to GSR8 residual: 8x8, 16x16 and 32x32 DCTs chosen per area.

Same file header as GSR3 (gsimg/resid.py); the picture is padded to whole
32x32 areas. After the header and base: the partition (per area "split 32",
per quadrant "split 16", ac_native.cpp rc5_part_put), then the three
channels' coefficients (rc5_put). GSRB / GSRC are GSR9 / GSRA with
4x4 leaves too (SIZES4, cell size 4: partition rcB_part_put, a split bit per
32, 16 and 8 node; contexts for size 4 of their own). GSR6 adds DC prediction (MED across
sizes, in 32x32 units). GSR7 / GSR8 are GSR5 / GSR6 with causal activity
(amode 2, rc5_put_x). GSR9 / GSRA are GSR7 / GSR8 with the mixing coder
(amode 3, gsq_cpp/mix.hpp, rc9_*): binarised levels, logistic mixing of 8
contexts incl. the luma / Co coefficient, context-coded signs. The encoder picks the partition by an estimated
rate-distortion cost summed over Y, Co and Cg (ideal adaptive code lengths
per size, as in exp_blocksize.py); the decoder only follows it. Deblocking
runs on block edges only (not inside a 16x16 or 32x32 block).
"""
import ctypes

import numpy as np

from . import ac

SIZES = (8, 16, 32)
SIZES4 = (4, 8, 16, 32)   # GSRB / GSRC
LAM_SPLIT = 0.03   # partition choice: J = SSE + LAM_SPLIT * step^2 * bits (per channel); exp_gsr2_tune: 0.015-0.06 best, 0.25 -1.3 pts
INC = 24.0

if ac.NATIVE:
    _v, _i, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    _l = ctypes.c_int64
    for _name, _args in (("rc5_part_put", [_v, _v, _l, _l]), ("rc5_part_get", [_v, _v, _l, _l]),
                         ("rc5_put", [_v, _i, _v, _v, _l, _l, _v]), ("rc5_get", [_v, _i, _v, _v, _l, _l, _v]),
                         ("rc5_put_rdo", [_v, _i, _v, _v, _v, _l, _l, _v, _d]),
                         ("rc5_put_x", [_v, _i, _v, _v, _l, _l, _v, _i, _v, _v]),
                         ("rc5_get_x", [_v, _i, _v, _v, _l, _l, _v, _i, _v, _v]),
                         ("rc5_put_rdo_x", [_v, _i, _v, _v, _v, _l, _l, _v, _d, _i, _v, _v]),
                         ("rc9_put", [_v, _i, _i, _v, _v, _v, _v, _l, _l, _v, _v]),
                         ("rc9_get", [_v, _i, _i, _v, _v, _v, _v, _l, _l, _v, _v]),
                         ("rc9_put_rdo", [_v, _i, _i, _v, _v, _v, _v, _v, _l, _l, _v, _v, _d]),
                         ("rcB_part_put", [_v, _v, _l, _l, _i]), ("rcB_part_get", [_v, _v, _l, _l, _i]),
                         ("rcB_get", [_v, _i, _i, _v, _v, _v, _v, _l, _l, _v, _v, _i]),
                         ("rcB_put_rdo", [_v, _i, _i, _v, _v, _v, _v, _v, _l, _l, _v, _v, _d, _i])):
        _fn = getattr(ac._lib, _name)
        _fn.restype = None
        _fn.argtypes = _args


def _tables(n):
    k = np.arange(n)
    D = np.sqrt(2 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    D[0] /= np.sqrt(2)
    U, V = np.meshgrid(k, k)
    zz = np.argsort((U + V).ravel() * n * n + V.ravel(), kind="stable")
    s = (U + V).ravel()[zz] * 8
    band = np.select([s == 0, s <= 2 * n, s <= 6 * n], [0, 1, 2], 3)
    return D, zz, np.argsort(zz), band


T = {n: _tables(n) for n in SIZES4}


def blocks(x, n):
    """(H, W) -> (H/n * W/n, n*n) DCT coefficients, zigzag order, raster blocks."""
    D, zz, _, _ = T[n]
    H, W = x.shape
    b = x.reshape(H // n, n, W // n, n).transpose(0, 2, 1, 3).reshape(-1, n, n)
    return (D @ b @ D.T).reshape(-1, n * n)[:, zz]


def _idct(c, n):
    """D^T C D summed in the order of gsq_cpp/gsr.hpp place() (k ascending, no
    fused multiply-add), so the C++ decoder gives the very same doubles."""
    D, _, izz, _ = T[n]
    C = c[:, izz].reshape(-1, n, n)
    tmp = np.zeros_like(C)
    for k in range(n):
        tmp = tmp + C[:, :, k, None] * D[k][None, None, :]
    out = np.zeros_like(C)
    for k in range(n):
        out = out + D[k][None, :, None] * tmp[:, k, None, :]
    return out


def _med_dc(q, bw):
    dc = q[:, 0].reshape(-1, bw)
    L, U, UL = (np.zeros_like(dc) for _ in range(3))
    L[:, 1:], U[1:], UL[1:, 1:] = dc[:, :-1], dc[:-1], dc[:-1, :-1]
    lo, hi = np.minimum(L, U), np.maximum(L, U)
    p = np.where(UL >= hi, lo, np.where(UL <= lo, hi, L + U - UL))
    p[0, 1:], p[1:, 0], p[0, 0] = dc[0, :-1], dc[:-1, 0], 0
    q = q.copy()
    q[:, 0] = (dc - p).ravel()
    return q


def _est_bits(q, n, bw, dcpred):
    """Ideal adaptive code length per block (estimate for the partition choice)."""
    if dcpred:
        q = _med_dc(q, bw)
    band = T[n][3]
    m = np.abs(q)
    nb = len(m)
    idx = np.arange(nb)
    left = np.zeros_like(m)
    up = np.zeros_like(m)
    left[idx % bw > 0] = m[idx[idx % bw > 0] - 1]
    up[bw:] = m[:-bw]
    nzb = np.minimum(np.cumsum(m != 0, 1) - (m != 0), 2)
    ctx = ((np.broadcast_to(band, m.shape) * 3 + nzb) * 3 + np.minimum(left + up, 2)).ravel()
    sym = np.minimum(m, 15).ravel()
    out = np.empty(len(sym))
    for c in np.unique(ctx):
        i = np.flatnonzero(ctx == c)
        s = sym[i]
        order = np.argsort(s, kind="stable")
        ss = s[order]
        first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        seen = np.empty(len(s))
        seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
        out[i] = -np.log2((1 + INC * seen) / (16 + INC * np.arange(len(s))))
    b = out.reshape(m.shape)
    esc = np.maximum(m - 15, 0)
    b += np.where(m >= 15, 2 * np.floor(np.log2(esc + 1)) + 1, 0) + (m > 0)
    return b.sum(1)


def choose(res, steps, deadzone, dcpred, sizes=SIZES):
    """Partition: int32 map of leaf sizes per cell (cell = the smallest size)."""
    H, W = res.shape[1:]
    J = {}
    for n in sizes:
        j = 0.0
        for ch in range(3):
            c = blocks(res[ch], n)
            s = steps[ch]
            q = np.sign(c) * np.floor(np.abs(c) / s + 0.5 - deadzone)
            e = ((c - q * s) ** 2).sum(1)
            j = j + e + LAM_SPLIT * s * s * _est_bits(q.astype(np.int64), n, W // n, dcpred)
        J[n] = j.reshape(H // n, W // n)
    flag = LAM_SPLIT * steps[0] ** 2
    four = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).sum((1, 3))
    cs = sizes[0]
    size = np.full((H // cs, W // cs), cs, np.int32)
    best = J[cs]
    for n in sizes[1:]:   # bottom up: one n x n leaf or its four best quarters
        js = four(best) + flag
        use = J[n] + flag <= js
        best = np.where(use, J[n] + flag, js)
        size[np.repeat(np.repeat(use, n // cs, 0), n // cs, 1)] = n
    return np.ascontiguousarray(size)


def leaves(size, cs=8):
    """Leaves (cy, cx, n) in coding order (Z order in each 32x32 area); cells of cs pixels."""
    bh, bw = size.shape
    out = []

    def node(y, x, n):
        if n == cs or size[y, x] == n:
            out.append((y, x, n))
            return
        h = n // 2 // cs
        for qd in range(4):
            node(y + (qd // 2) * h, x + (qd % 2) * h, n // 2)

    a = 32 // cs
    for ay in range(0, bh, a):
        for ax in range(0, bw, a):
            node(ay, ax, 32)
    return out


def gather(res_ch, lv, cs=8):
    """Coefficients of one channel in coding order (flat)."""
    H, W = res_ch.shape
    C = {n: blocks(res_ch, n) for n in {n for _, _, n in lv}}
    return np.concatenate([C[n][(cy * cs // n) * (W // n) + cx * cs // n] for cy, cx, n in lv])


def place(flat, lv, H, W, cs=8):
    """Inverse of gather + inverse DCTs: (H, W) residual."""
    out = np.empty((H, W))
    pos, groups = 0, {n: ([], []) for n in SIZES4}
    for cy, cx, n in lv:
        groups[n][0].append((cy, cx, pos))
        pos += n * n
    for n, (where, _) in groups.items():
        if not where:
            continue
        st = np.array([p for _, _, p in where])
        blk = _idct(flat[st[:, None] + np.arange(n * n)], n)
        for (cy, cx, _), b in zip(where, blk):
            out[cy * cs:cy * cs + n, cx * cs:cx * cs + n] = b
    return out


def edge_masks(lv, H, W, cs=8):
    """(vertical, horizontal) masks: True where a cs-pixel grid edge is a block edge."""
    ids = np.empty((H // cs, W // cs), np.int64)
    for i, (cy, cx, n) in enumerate(lv):
        ids[cy:cy + n // cs, cx:cx + n // cs] = i
    v = np.repeat(ids[:, 1:] != ids[:, :-1], cs, 0)         # (H, W/cs - 1)
    h = np.repeat((ids[1:] != ids[:-1]).T, cs, 0)           # for the transposed pass: (W, H/cs - 1)
    return v, h


def put(enc, coefs, steps, size, act, dcpred, rdo, deadzone, amode=0, cs=8):
    """coefs: 3 flat coding-order arrays. Codes partition + channels; returns levels.
    amode 0: activity from act (the base); 1: causal, from the left/upper leaves'
    coefficients; 2: as 1, chroma also uses the luma of the same cells (GSR7/8);
    3: as 2 with the mixing coder (GSR9/GSRA)."""
    bh, bw = size.shape
    if cs != 8:   # GSRB / GSRC
        assert amode == 3 and rdo is not None
        ac._lib.rcB_part_put(enc.h, size.ctypes.data, bh, bw, cs)
        qs, mags = [], []
        for ch in range(3):
            x = np.ascontiguousarray(coefs[ch] / steps[ch])
            q = np.zeros(len(x), np.int64)
            mag = np.zeros(bh * bw, np.int32)
            ac._lib.rcB_put_rdo(enc.h, int(dcpred), ch, x.ctypes.data, q.ctypes.data,
                                qs[0].ctypes.data if ch > 0 else None, qs[1].ctypes.data if ch == 2 else None,
                                size.ctypes.data, bh, bw, mag.ctypes.data, mags[0].ctypes.data if ch > 0 else None,
                                float(rdo), cs)
            qs.append(q)
            mags.append(mag)
        return qs
    ac._lib.rc5_part_put(enc.h, size.ctypes.data, bh, bw)
    qs, mags = [], []
    for ch in range(3):
        x = np.ascontiguousarray(coefs[ch] / steps[ch])
        q = np.zeros(len(x), np.int64)
        mag = np.zeros(bh * bw, np.int32)
        lm = mags[0].ctypes.data if (amode >= 2 and ch > 0) else None
        if amode == 3:
            qy = qs[0].ctypes.data if ch > 0 else None
            qc = qs[1].ctypes.data if ch == 2 else None
            if rdo is not None:
                ac._lib.rc9_put_rdo(enc.h, int(dcpred), ch, x.ctypes.data, q.ctypes.data, qy, qc, size.ctypes.data,
                                    bh, bw, mag.ctypes.data, lm, float(rdo))
            else:
                q = np.ascontiguousarray((np.sign(x) * np.floor(np.abs(x) + 0.5 - deadzone)).astype(np.int64))
                ac._lib.rc9_put(enc.h, int(dcpred), ch, q.ctypes.data, qy, qc, size.ctypes.data, bh, bw,
                                mag.ctypes.data, lm)
        elif rdo is not None:
            ac._lib.rc5_put_rdo_x(enc.h, int(dcpred), x.ctypes.data, q.ctypes.data, size.ctypes.data, bh, bw,
                                  act.ctypes.data, float(rdo), amode, mag.ctypes.data, lm)
        else:
            q = np.ascontiguousarray((np.sign(x) * np.floor(np.abs(x) + 0.5 - deadzone)).astype(np.int64))
            ac._lib.rc5_put_x(enc.h, int(dcpred), q.ctypes.data, size.ctypes.data, bh, bw, act.ctypes.data,
                              amode, mag.ctypes.data, lm)
        qs.append(q)
        mags.append(mag)
    return qs


def get(dec, bh, bw, act, dcpred, amode=0, cs=8):
    size = np.zeros((bh, bw), np.int32)
    if cs != 8:
        ac._lib.rcB_part_get(dec.h, size.ctypes.data, bh, bw, cs)
        qs, mags = [], []
        for ch in range(3):
            q = np.zeros(bh * bw * cs * cs, np.int64)
            mag = np.zeros(bh * bw, np.int32)
            ac._lib.rcB_get(dec.h, int(dcpred), ch, q.ctypes.data, qs[0].ctypes.data if ch > 0 else None,
                            qs[1].ctypes.data if ch == 2 else None, size.ctypes.data, bh, bw, mag.ctypes.data,
                            mags[0].ctypes.data if ch > 0 else None, cs)
            qs.append(q)
            mags.append(mag)
        return size, qs
    ac._lib.rc5_part_get(dec.h, size.ctypes.data, bh, bw)
    qs, mags = [], []
    for ch in range(3):
        q = np.zeros(bh * bw * 64, np.int64)
        mag = np.zeros(bh * bw, np.int32)
        lm = mags[0].ctypes.data if (amode >= 2 and ch > 0) else None
        if amode == 3:
            ac._lib.rc9_get(dec.h, int(dcpred), ch, q.ctypes.data, qs[0].ctypes.data if ch > 0 else None,
                            qs[1].ctypes.data if ch == 2 else None, size.ctypes.data, bh, bw, mag.ctypes.data, lm)
            qs.append(q)
            mags.append(mag)
            continue
        ac._lib.rc5_get_x(dec.h, int(dcpred), q.ctypes.data, size.ctypes.data, bh, bw, act.ctypes.data,
                          amode, mag.ctypes.data, lm)
        qs.append(q)
        mags.append(mag)
    return size, qs
