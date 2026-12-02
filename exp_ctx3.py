"""Activity contexts for GSR4 without a blob base. With no base every block
has base activity 0, so the coder loses that context. Causal replacements
(decoded data only), real bytes from rc_put2 scheme 2 (GSR4) on the same
quantised coefficients:
  zero   activity 0 (GSR4 today, no base)
  nb     bucket of the AC magnitude sum of the left + upper blocks, same channel
  luma   chroma only: bucket of the AC magnitude sum of the same block's luma
  mix    Y: nb; chroma: bucket of (luma same block + chroma left/upper) / 2
Buckets 0, 1-2, 3-6, 7-14, 15-30, 31+ (on the mean for two neighbours).
6 Kodak pictures + the Moon, no base, 5 steps.
usage: python exp_ctx3.py"""
import numpy as np
from PIL import Image

from bench import OUT, ROOT
from gsimg import ac, resid

PICS = [ROOT / "kodak" / f"{n}.png" for n in ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")]
PICS.append(OUT / "nasa_19_orig.png")
STEPS = (3.5, 7.0, 14.0, 28.0, 40.0)
EDGES = np.array([1, 3, 7, 15, 31])


def bucket(x):
    return np.searchsorted(EDGES, x, side="right").astype(np.int32)


def nb_sum(acs, bw):
    a = acs.reshape(-1, bw).astype(np.float64)
    s = np.zeros_like(a)
    n = np.zeros_like(a)
    s[:, 1:] += a[:, :-1]
    n[:, 1:] += 1
    s[1:] += a[:-1]
    n[1:] += 1
    return (s / np.maximum(n, 1)).ravel()


def nbytes(q, act, bw):
    enc = ac.Encoder()
    q = np.ascontiguousarray(q)
    act = np.ascontiguousarray(act, np.int32)
    ac._lib.rc_put2(enc.h, 2, q.ctypes.data, len(q), bw, act.ctypes.data, resid.BAND.ctypes.data,
                    resid.ZZ32.ctypes.data)
    return len(enc.finish())


def main():
    schemes = ("zero", "nb", "luma", "mix")
    tot = dict.fromkeys(schemes, 0)
    for p in PICS:
        img = resid._pad(np.asarray(Image.open(p).convert("RGB")))
        H, W, _ = img.shape
        bw = W // 8
        res = resid._ycc(img.astype(np.float64) - 128)
        row = dict.fromkeys(schemes, 0)
        for s in STEPS:
            st = resid._steps(s, 1.15)
            qs = [(np.sign(c) * np.floor(np.abs(c) / st[ch] + 0.5 - resid.DEADZONE)).astype(np.int64)
                  for ch, c in enumerate(resid._blocks(res[ch])[:, resid.ZZ] for ch in range(3))]
            acs = [np.abs(q[:, 1:]).sum(1) for q in qs]
            zero = np.zeros(len(qs[0]), np.int32)
            for ch, q in enumerate(qs):
                nbk = bucket(nb_sum(acs[ch], bw))
                row["zero"] += nbytes(q, zero, bw)
                row["nb"] += nbytes(q, nbk, bw)
                row["luma"] += nbytes(q, zero if ch == 0 else bucket(acs[0]), bw)
                row["mix"] += nbytes(q, nbk if ch == 0 else bucket((acs[0] + nb_sum(acs[ch], bw)) / 2), bw)
        for k in schemes:
            tot[k] += row[k]
        print(p.stem, " ".join(f"{k} {100 * (row[k] / row['zero'] - 1):+.2f}%" for k in schemes[1:]), flush=True)
    print("total", " ".join(f"{k} {100 * (tot[k] / tot['zero'] - 1):+.2f}%" for k in schemes[1:]))


if __name__ == "__main__":
    main()
