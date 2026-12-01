"""A residual coder that uses the blob picture as side information.

AVIF and JPEG XL code a blob residual worse than the picture itself
(exp_hybrid.py). They do not know what the decoder already has: the blob
picture. This coder does: residual -> YCoCg -> 8x8 orthonormal DCT ->
uniform quantisation with a dead zone, and each coefficient is coded with
an adaptive model chosen by
  frequency band   (DC, 3 AC rings)
  base activity    how busy the blob picture is in that block (6 buckets,
                   from the base's own 8x8 AC energy, known to the decoder)
  coded so far     nonzero coefficients already coded in this block (0, 1, 2+)
Sizes are ideal adaptive code lengths (what an arithmetic coder spends to
within ~1%, see exp_coder.py), plus the base file and a small header.

Compared at equal total bytes with direct AVIF, with the best AVIF/JPEG XL
residual of 30 Nov (followup_photos.json), and with the same coder
without the base-activity context.
usage: python exp_rescoder.py"""
import json
import math

import numpy as np
from PIL import Image

from bench import OUT, ROOT
from exp_followup import render
from exp_hybrid import bd_rate, envelope
from gsimg import sq

N8 = 8
STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
DEADZONE = 0.08   # tuned on 6 Kodak images (0.22 -> 0.08: -4 pts BD-rate)
CHROMA = 1.15
INC = 24.0


def dct_matrix(n=N8):
    k = np.arange(n)
    m = np.sqrt(2 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] /= np.sqrt(2)
    return m


D = dct_matrix()
U, V = np.meshgrid(np.arange(N8), np.arange(N8))
BAND = np.select([(U + V) == 0, (U + V) <= 2, (U + V) <= 6], [0, 1, 2], 3).ravel()
ZZ = np.argsort((U + V).ravel() * 64 + V.ravel(), kind="stable")    # zigzag-ish order


def blocks(x):
    """(H, W) -> (nb, 64) 8x8 DCT coefficients (H, W multiples of 8)."""
    H, W = x.shape
    b = x.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    return (D @ b @ D.T).reshape(-1, 64)


def unblocks(c, H, W):
    b = D.T @ c.reshape(-1, 8, 8) @ D
    return b.reshape(H // 8, W // 8, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)


def ycc(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([(r + 2 * g + b) / 4, (r - b) / 2, (-r + 2 * g - b) / 4])


def rgb(y):
    Y, co, cg = y
    return np.stack([Y + co - cg, Y + cg, Y - co - cg], -1)


def adaptive_bits(sym, ctx, n_alpha):
    """Ideal code length of one adaptive count model per context (flat start)."""
    total = 0.0
    for c in np.unique(ctx):
        s = sym[ctx == c]
        order = np.argsort(s, kind="stable")
        ss = s[order]
        first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        seen = np.empty(len(s))
        seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
        total += -np.log2((1 + INC * seen) / (n_alpha + INC * np.arange(len(s)))).sum()
    return total


NBR = True     # context from the same coefficient in the left and upper blocks (already decoded)
BW = 96        # blocks per row (set per image)


def code_bits(q, act, use_activity):
    """q (nb, 64) ints in raster block order; act (nb,) activity bucket."""
    nb = q.shape[0]
    qz = q[:, ZZ]
    band = np.broadcast_to(BAND[ZZ], qz.shape)
    nz_before = np.minimum(np.cumsum(qz != 0, 1) - (qz != 0), 2)
    a = np.broadcast_to(act[:, None], qz.shape) if use_activity else np.zeros_like(qz)
    ctx = (band * 6 + a) * 3 + nz_before
    if NBR:
        m = np.abs(qz)
        left = np.zeros_like(m)
        up = np.zeros_like(m)
        idx = np.arange(nb)
        has_left = idx % BW > 0
        left[has_left] = m[idx[has_left] - 1]
        up[BW:] = m[:-BW]
        ctx = ctx * 3 + np.minimum(left + up, 2)
    ctx = ctx.ravel()
    mag = np.abs(qz).ravel()
    # magnitude: 0..14 direct, 15 = escape + Exp-Golomb (raw bits)
    sym = np.minimum(mag, 15)
    bits = adaptive_bits(sym, ctx, 16)
    esc = mag[mag >= 15] - 15
    bits += (2 * np.floor(np.log2(esc + 1)) + 1).sum()
    bits += (mag > 0).sum()      # signs
    return bits / 8


def activity(base_y, edges):
    c = blocks(base_y)
    e = np.sqrt((c[:, 1:] ** 2).sum(1))
    return np.searchsorted(edges, e)


def curve_for(ref, base, base_bytes, use_activity):
    global BW
    H, W = ref.shape[:2]
    BW = W // 8
    res = ycc(ref - base)
    bc = blocks(ycc(base)[0])
    e = np.sqrt((bc[:, 1:] ** 2).sum(1))
    edges = np.quantile(e, [0.3, 0.5, 0.7, 0.85, 0.95])     # sent as 5 x 2 bytes
    act = np.searchsorted(edges, e)
    pts = []
    for step in STEPS:
        rec = np.empty_like(res)
        bits = 0.0
        for ch in range(3):
            s = step * (1.0 if ch == 0 else CHROMA)
            c = blocks(res[ch])
            q = (np.sign(c) * np.floor(np.abs(c) / s + 0.5 - DEADZONE)).astype(np.int64)
            bits += code_bits(q, act, use_activity)
            rec[ch] = unblocks(q * s, H, W)
        out = np.clip(np.rint(base + rgb(rec)), 0, 255)
        pts.append((base_bytes + bits + 16, 10 * math.log10(255 ** 2 / ((out - ref) ** 2).mean())))
    return pts


def cases(blobs):
    """(name, source image, base .gsq) for Kodak and the held-out open pictures."""
    out = []
    for p in sorted((ROOT / "kodak").glob("kodim*.png")):
        b = OUT / (f"{p.stem}_1600_research.gsq" if blobs == 1600 else f"{p.stem}_{blobs}_sq_0.2.gsq")
        if b.exists():
            out.append((p.stem, p, b, False))
    for p in sorted(p for p in (ROOT / "open_images").glob("*.*") if p.suffix in (".jpg", ".png"))[::7]:
        b = OUT / f"{p.stem}_{blobs}_sq_0.2.gsq"
        if b.exists():
            out.append((p.stem, p, b, True))
    return out


def main():
    import sys
    from bench import curve, load
    blobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    rows = []
    sums = []
    for name, path, gsq_path, small in cases(blobs):
        im = load(path, 512) if small else Image.open(path).convert("RGB")
        buf = gsq_path.read_bytes()
        if buf[:4] == sq.MAGIC:
            buf = sq.compact_headers(buf)
        base = render(buf).astype(np.float64)
        W8, H8 = im.width // 8 * 8, im.height // 8 * 8      # whole 8x8 blocks (crop of at most 7 px)
        im = im.crop((0, 0, W8, H8))
        ref = np.asarray(im, np.float64)
        base = base[:H8, :W8]
        hyb = curve_for(ref, base, len(buf), True)
        hyb_noctx = curve_for(ref, base, len(buf), False)
        plain = curve_for(ref, np.full_like(ref, 128.0), 0, False)
        avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
        jxl = envelope([(b, p) for b, p, _ in curve(im, "JXL")])
        r = dict(image=name, base_blobs=blobs, base_bytes=len(buf),
                 hybrid_vs_avif=bd_rate(avif, envelope(hyb)),
                 hybrid_vs_jxl=bd_rate(jxl, envelope(hyb)),
                 plain_vs_avif=bd_rate(avif, envelope(plain)),
                 hybrid_vs_plain=bd_rate(envelope(plain), envelope(hyb)),
                 activity_context=bd_rate(envelope(hyb_noctx), envelope(hyb)),
                 hybrid=[(round(b), round(p, 3)) for b, p in hyb], plain=[(round(b), round(p, 3)) for b, p in plain])
        rows.append(r)
        sums.append([np.nan if r[k] is None else r[k] for k in
                     ("hybrid_vs_avif", "hybrid_vs_jxl", "plain_vs_avif", "hybrid_vs_plain", "activity_context")])
        f = lambda v: "  n/a " if v is None else f"{v:+6.1f}%"
        print(f"{name:11} hybrid vs AVIF {f(r['hybrid_vs_avif'])} | vs JPEG XL {f(r['hybrid_vs_jxl'])} | plain DCT vs AVIF "
              f"{f(r['plain_vs_avif'])} | base helps {f(r['hybrid_vs_plain'])} | activity {f(r['activity_context'])}", flush=True)
    m = np.nanmean(np.array(sums, float), 0)
    print(f"mean: hybrid vs AVIF {m[0]:+.1f}%, vs JPEG XL {m[1]:+.1f}%, plain vs AVIF {m[2]:+.1f}%, "
          f"base vs no base {m[3]:+.1f}%, activity {m[4]:+.1f}%")
    (ROOT / "results" / f"residual_coder_{blobs}.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
