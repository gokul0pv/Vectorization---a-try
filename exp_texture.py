"""Blobs + a learned texture pyramid, trained together (plan item: joint residual).

The texture is our own layer, not a borrowed codec: a few grids of YCoCg
coefficients at 2, 4, 8 and 16 px cells, upsampled bicubically and summed on
top of the blob picture. Each grid has learned quantisation steps and a
Laplace rate model, exactly like the blob attributes, so one loss
(bits + lam * 255^2 * MSE) trades blob bits against texture bits.

Compared, at each image's 8,000-blob GSQ byte budget:
  joint      blobs and texture trained together from the 1,600-blob fit
  sequential blobs quantised alone (sq.train), then the texture trained on top
  GSR1       the 30 Nov blobs + AVIF/JPEG XL residual (results/followup_photos.json)
  AVIF/JXL   direct, from results/kodak.json

usage: python exp_texture.py [kodim03 kodim07 ...] [--lams 0.05,0.1,0.2,0.4]
"""
import argparse
import json
import math
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bench import ROOT, OUT, cached_fit, curve, at_size, to_t
from gsimg import ac, sq
from gsimg.sq import _lap_cdf, _ste, ycc2rgb, rgb2ycc

RESULTS = ROOT / "results"
CELLS = tuple(int(c) for c in __import__("os").environ.get("GSQ_TEX_CELLS", "2,4,8,16").split(","))
STEP0 = (0.02, 0.03, 0.03)     # Y, Co, Cg initial steps


class Texture(torch.nn.Module):
    def __init__(self, H, W, device):
        super().__init__()
        self.H, self.W = H, W
        P = torch.nn.Parameter
        self.grids = torch.nn.ParameterList(
            [P(torch.zeros(1, 3, math.ceil(H / c), math.ceil(W / c), device=device)) for c in CELLS])
        st = torch.tensor(STEP0, device=device).log()
        self.logstep = P(st.repeat(len(CELLS), 1).clone())          # (levels, 3)
        self.logb = P(torch.zeros(len(CELLS), 3, device=device))     # Laplace scale in step units
        self.hard = False

    def forward(self):
        out, bits = 0.0, 0.0
        for i, g in enumerate(self.grids):
            step = self.logstep[i].exp().view(1, 3, 1, 1)
            y = g / step
            yq = _ste(y, torch.round(y)) if self.hard else y + torch.rand_like(y) - 0.5
            b = self.logb[i].exp().view(1, 3, 1, 1)
            p = _lap_cdf(yq + 0.5, 0.0, b) - _lap_cdf(yq - 0.5, 0.0, b)
            bits = bits + -torch.log2(p.clamp_min(1e-9)).sum()
            up = F.interpolate(yq * step, size=(self.H, self.W), mode="bicubic", align_corners=False)
            out = out + up
        return ycc2rgb(out[0].permute(1, 2, 0)), bits

    @torch.no_grad()
    def symbols(self):
        return [torch.round(g / self.logstep[i].exp().view(1, 3, 1, 1)).long()[0].cpu().numpy()
                for i, g in enumerate(self.grids)]


def encode_texture(t):
    """GTX1: steps (float32 levels x 3) + column headers + one arithmetic-coded body."""
    enc = ac.Encoder()
    heads = [ac.put_ints(enc, s[c].reshape(-1)) for s in t.symbols() for c in range(3)]
    steps = t.logstep.exp().detach().cpu().numpy().astype(np.float32)
    head = b"GTX1" + struct.pack("<HHB", t.H, t.W, len(CELLS)) + bytes(CELLS) + steps.tobytes()
    return head + sq._pack_heads(heads, True) + enc.finish()


def decode_texture(buf, device="cuda"):
    H, W, nl = struct.unpack_from("<HHB", buf, 4)
    cells = list(buf[9:9 + nl])
    o = 9 + nl
    steps = np.frombuffer(buf, np.float32, nl * 3, o).reshape(nl, 3)
    o += 12 * nl
    heads, o = sq._read_heads(buf, o, 3 * nl, True)
    dec = ac.Decoder(buf[o:])
    out = torch.zeros(1, 3, H, W, device=device)
    hi = 0
    for i, c in enumerate(cells):
        h, w = math.ceil(H / c), math.ceil(W / c)
        g = np.stack([ac.get_ints(dec, h * w, heads[hi + j]).reshape(h, w) * steps[i, j] for j in range(3)])
        hi += 3
        out += F.interpolate(torch.as_tensor(g[None], dtype=torch.float32, device=device), size=(H, W),
                             mode="bicubic", align_corners=False)
    return ycc2rgb(out[0].permute(1, 2, 0))


class Joint(torch.nn.Module):
    """SQ blobs + texture; same (img, bits) interface as SQ for sq._run."""

    def __init__(self, q, tex, train_blobs=True):
        super().__init__()
        self.q, self.tex, self.train_blobs = q, tex, train_blobs
        self.H, self.W = q.H, q.W
        self._hard = False

    @property
    def hard(self):
        return self._hard

    @hard.setter
    def hard(self, v):
        self._hard = self.q.hard = self.tex.hard = v

    def forward(self):
        if self.train_blobs:
            img, bits = self.q()
        else:
            with torch.no_grad():
                img, bits = self.q()
            bits = bits.detach()
        t, tbits = self.tex()
        return img + t, bits + tbits


def tex_groups(t, lr):
    return [{"params": list(t.grids), "lr": lr},
            {"params": [t.logstep, t.logb], "lr": 0.01}]


def train_joint(m, target, lam, train_blobs=True, q=None, iters_a=1000, iters_b=600):
    if q is None:
        q = sq.SQ(m)
    tex = Texture(q.H, q.W, target.device)
    j = Joint(q, tex, train_blobs)
    blob_a = [{"params": [q.xy], "lr": 0.005}, {"params": [q.lat], "lr": 0.003},
              {"params": [q.logstep, q.mu, q.logb], "lr": 0.01}, {"params": [q.base], "lr": 0.001}]
    blob_b = [{"params": [q.xy], "lr": 0.003}, {"params": [q.lat], "lr": 0.001},
              {"params": [q.mu, q.logb], "lr": 0.005}, {"params": [q.base], "lr": 0.0005}]
    j.hard = False
    sq._run(j, target, lam, iters_a, (blob_a if train_blobs else []) + tex_groups(tex, 0.003), None, "A")
    if train_blobs:
        q.prune()
    j.hard = True
    with torch.no_grad():                     # steps frozen in stage B
        pass
    sq._run(j, target, lam, iters_b, (blob_b if train_blobs else []) + [{"params": list(tex.grids), "lr": 0.001},
                                                                          {"params": [tex.logb], "lr": 0.005}], None, "B")
    if train_blobs:
        q.prune()
    return q, tex


def score(target, q_buf, t_buf):
    d = sq.decode(q_buf)
    from gsimg.codec import render_decoded
    img = render_decoded(d) + decode_texture(t_buf)
    r = (img.clamp(0, 1) * 255 + 0.5).floor()
    t = (target * 255).round()
    return 10 * math.log10(255 ** 2 / max(((r - t) ** 2).mean().item(), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", default=["kodim03", "kodim07", "kodim15", "kodim20"])
    ap.add_argument("--lams", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--no-sequential", action="store_true")
    a = ap.parse_args()
    lams = [float(v) for v in a.lams.split(",")]
    kodak = {r["image"]: r for r in json.loads((RESULTS / "kodak.json").read_text())}
    photos = {r["image"]: r for r in json.loads((RESULTS / "followup_photos.json").read_text())}
    out_path = RESULTS / "texture_joint.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["image"], r["mode"], r["lam"]) for r in rows}
    for name in a.images:
        im = Image.open(ROOT / "kodak" / f"{name}.png").convert("RGB")
        target = to_t(im)
        curves = {fmt: curve(im, fmt) for fmt in ("AVIF", "JXL")}
        for lam in lams:
            for mode in ("joint",) + (() if a.no_sequential else ("sequential",)):
                if (name, mode, lam) in done:
                    continue
                torch.manual_seed(0)
                m = cached_fit(name, target, 1600, 2500)
                t0 = time.time()
                if mode == "joint":
                    q, tex = train_joint(m, target, lam)
                else:
                    q = sq.train(m, target, lam)
                    q, tex = train_joint(None, target, lam, train_blobs=False, q=q)
                secs = time.time() - t0
                qb, tb = sq.encode(q), encode_texture(tex)
                total = len(qb) + len(tb) + 4
                p = score(target, qb, tb)
                direct = {fmt: at_size(c, total) for fmt, c in curves.items()}
                row = dict(image=name, mode=mode, lam=lam, bytes=total, blob_bytes=len(qb), texture_bytes=len(tb),
                           blobs=int(q.xy.shape[0]), psnr=round(p, 3), seconds=round(secs, 1),
                           avif_same_bytes=None if direct["AVIF"] is None else round(direct["AVIF"][1], 3),
                           jxl_same_bytes=None if direct["JXL"] is None else round(direct["JXL"][1], 3),
                           budget_8k=kodak[name]["bytes"], gsq8k_psnr=kodak[name]["psnr_file"],
                           gsr1_best=max(v["psnr"] for v in photos[name]["residual"].values()))
                rows.append(row)
                out_path.write_text(json.dumps(rows, indent=1) + "\n")
                print(f"{name} {mode:10} lam {lam:<5} {total:7d} B (blobs {len(qb)}, tex {len(tb)})  "
                      f"{p:6.2f} dB | AVIF {row['avif_same_bytes']} JXL {row['jxl_same_bytes']}  {secs:.0f}s", flush=True)


if __name__ == "__main__":
    main()
