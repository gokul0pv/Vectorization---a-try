"""How far is the arithmetic coder from each column's empirical entropy,
and do better adaptive models close the gap?
usage: python exp_coder.py"""
import math
from pathlib import Path

import numpy as np

from bench import ROOT, OUT
from exp_followup import free_attributes
from gsimg import ac


def coded(col):
    enc = ac.Encoder()
    ac.put_ints(enc, col)
    return len(enc.finish())


def entropy(col):
    _, cnt = np.unique(col, return_counts=True)
    return -(cnt * np.log2(cnt / cnt.sum())).sum() / 8


def files():
    out = sorted((ROOT / "samples").glob("*/*.gsq"))
    out += sorted(OUT.glob("kodim0[1-6]_8000_sq_0.2.gsq"))
    out += sorted(OUT.glob("ui_*_sq_0.05_sym.gsq"))[:2]
    return out


def main():
    tot = np.zeros(2)
    for path in files():
        buf = path.read_bytes()
        if buf[:4] != b"GSQ4":
            continue
        x, y, w, cols, sel, heads = free_attributes(buf)
        row = np.zeros(2)
        worst = []
        for j, c in enumerate(cols):
            if len(c) < 16:
                continue
            e, b = entropy(c), coded(c)
            row += (e, b)
            worst.append((b - e, j, len(c), int(c.max() - c.min() + 1), e, b))
        tot += row
        worst.sort(reverse=True)
        print(f"{path.name:32} entropy {row[0]:8.0f}  coded {row[1]:8.0f}  over {100 * (row[1] / row[0] - 1):5.1f}%")
        for d, j, n, a, e, b in worst[:3]:
            print(f"    col {j:2} n={n:5} alphabet={a:5} entropy {e:7.0f} coded {b:7.0f} (+{d:.0f})")
    print(f"total over entropy: {100 * (tot[1] / tot[0] - 1):.1f}%")


if __name__ == "__main__":
    main()
