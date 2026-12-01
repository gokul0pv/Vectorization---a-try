"""Upper bound for any spatial context model (plan item: HAC-style hash grid).

For every free-blob attribute column, compare its empirical entropy with the
empirical conditional entropy given the quantised mean of the same attribute
over the K nearest OTHER blobs (non-causal, so more than a real decoder
could know). Empirical conditional entropy over-fits too, so the saving
shown is an optimistic ceiling. If even the ceiling is small, a learned
context model cannot pay for itself.
usage: python exp_context_bound.py"""
import json

import numpy as np
import torch

from bench import ROOT
from exp_coder import coded, entropy, files
from exp_followup import free_attributes


def knn(pts, k):
    p = torch.as_tensor(pts, dtype=torch.float32, device="cuda")
    d = torch.cdist(p, p)
    d.fill_diagonal_(float("inf"))
    return d.topk(k, largest=False).indices.cpu().numpy()


def cond_entropy(col, ctx):
    pairs = col.astype(np.int64) * 1_000_003 + ctx
    _, joint = np.unique(pairs, return_counts=True)
    _, marg = np.unique(ctx, return_counts=True)
    hj = -(joint * np.log2(joint / len(col))).sum()
    hm = -(marg * np.log2(marg / len(col))).sum()
    return (hj - hm) / 8


def adaptive_bytes(c, inc=24.0):
    """Ideal code length of the coder's adaptive model (flat start), vectorised."""
    s = c - c.min()
    order = np.argsort(s, kind="stable")
    ss = s[order]
    first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    seen = np.empty(len(s))
    seen[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
    a = ss[-1] + 1
    return -np.log2((1 + inc * seen) / (a + inc * np.arange(len(s)))).sum() / 8


def laplace_bytes(col, mu, b):
    lo = lambda t: 0.5 * np.exp(np.minimum(t, 0) / b) * (t < 0) + (1 - 0.5 * np.exp(-np.maximum(t, 0) / b)) * (t >= 0)
    p = lo(col - mu + 0.5) - lo(col - mu - 0.5)
    return -np.log2(np.maximum(p, 1e-12)).sum() / 8


def main(K=4, bins=16):
    rows = []
    for path in files():
        buf = path.read_bytes()
        if buf[:4] != b"GSQ4":
            continue
        x, y, _, cols, sel, _ = free_attributes(buf)
        base = bound = real = binned = lap_ctx = lap_plain = 0.0
        for col, s in zip(cols, sel):
            if len(col) < 64:
                continue
            nn = knn(np.stack([x[s], y[s]], 1), K)
            nmean = col[nn].mean(1)
            edges = np.unique(np.quantile(nmean, np.linspace(0, 1, bins + 1)[1:-1]))
            ctx = np.searchsorted(edges, nmean)
            base += entropy(col)
            bound += min(entropy(col), cond_entropy(col, ctx))
            cur = coded(col)
            real += cur
            # adaptive model per context bin (pays its own learning) + 1 byte per bin of side info
            binned += min(cur, sum(adaptive_bytes(col[ctx == v]) + 1 for v in np.unique(ctx)))
            # Laplace centred on the neighbour mean, one fitted scale (4 bytes)
            r = col - nmean
            lap_ctx += min(cur, laplace_bytes(col, nmean, max(np.abs(r - np.median(r)).mean(), 0.3)) + 4)
            med = np.median(col)
            lap_plain += min(cur, laplace_bytes(col, med, max(np.abs(col - med).mean(), 0.3)) + 4)
        row = dict(file=path.name, entropy_bytes=round(base), ceiling_bytes=round(bound), coded_bytes=round(real),
                   binned_adaptive_bytes=round(binned), laplace_neighbour_bytes=round(lap_ctx),
                   laplace_plain_bytes=round(lap_plain))
        rows.append(row)
        print(f"{path.name:28} coded {real:7.0f} | ceiling {100 * (1 - bound / base):5.1f}% | "
              f"binned {100 * (binned / real - 1):+5.1f}% | laplace(nbr) {100 * (lap_ctx / real - 1):+5.1f}% "
              f"| laplace(plain) {100 * (lap_plain / real - 1):+5.1f}%", flush=True)
    (ROOT / "results" / "context_bound.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
