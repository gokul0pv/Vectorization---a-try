"""Train the learned initialiser (gsimg/init_net.py) on finished fits.

Pairs every plain cached fit in out/cache with its source picture, keeps
the pairs whose fit really reproduces the picture, and holds out the test
images (kodim03, kodim07, kodim23, ribbons, spheres). Each step takes 8
random 160 px crops from different fits:
  density  cross-entropy between the net's softmax and the fit's blob positions (blurred)
  shape    L1 on log a, b, log c of the blobs inside the crop
  colour   L1 on their RGB
Only openly licensed pictures are used: Kodak, the repo's own synthetic
pictures and the public-domain / CC0 set from get_open_images.py. --more
fits the open pictures first (4,000 blobs, 6,000 steps each). Every 7th open
picture is held out for exp_init.py.
usage: python train_init.py [--more] [--steps 4000]"""
import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bench import CACHE, ROOT, cached_fit, load, to_t
from gsimg.init_net import InitNet
from gsimg.model import psnr

OPEN = sorted(p for p in (ROOT / "open_images").glob("*.*") if p.suffix in (".jpg", ".png"))
OPEN_HOLD = {p.stem for p in OPEN[::7]}
HOLD_OUT = {"kodim03", "kodim07", "kodim23", "ribbons", "spheres"} | OPEN_HOLD


def source(name, width):
    if name.startswith("kodim"):
        p = ROOT / "kodak" / f"{name}.png"
        return to_t(Image.open(p).convert("RGB")) if p.exists() else None
    for d in ("testimgs", "samples/" + name):
        for f in (ROOT / d / f"{name}.png", ROOT / d / "original.png"):
            if f.exists() and (d == "testimgs" or f.parent.name == name):
                return to_t(load(f, width))
    for p in OPEN:
        if p.stem == name:
            return to_t(load(p, width))
    return None


def dataset(log=print):
    data = []
    for f in sorted(CACHE.glob("*_r20.pt")):
        mt = re.fullmatch(r"(.+)_(\d+)_(\d+)_(\d+)_r20", f.stem)
        if not mt:
            continue
        name, width = mt.group(1), int(mt.group(2))
        if name in HOLD_OUT or name.endswith("_orig") or "fixture" in name or re.fullmatch(r"img\d+", name):
            continue
        tgt = source(name, width)
        if tgt is None or tgt.shape[1] != width:
            continue
        m = torch.load(f, weights_only=False)
        if getattr(m, "beta", False) or hasattr(m, "pxy") or (m.H, m.W) != tgt.shape[:2]:
            continue
        with torch.no_grad():
            p = psnr(m(), tgt)
            data.append(dict(name=name, img=tgt.permute(2, 0, 1).contiguous(), xy=m.xy.detach(),
                             L=m.L().detach(), rgb=m.rgb.detach(), n=m.xy.shape[0]))
        log(f"  {f.stem:34} {p:5.2f} dB")
        if p < 22:
            data.pop()
    return data


def batch(data, crop, gen):
    imgs, npx, dens, pts = [], [], [], []
    picks = torch.randint(len(data), (8,), generator=gen).tolist()
    for k, i in enumerate(picks):
        d = data[i]
        _, H, W = d["img"].shape
        y0 = int(torch.randint(H - crop + 1, (1,), generator=gen))
        x0 = int(torch.randint(W - crop + 1, (1,), generator=gen))
        imgs.append(d["img"][:, y0:y0 + crop, x0:x0 + crop])
        npx.append(d["n"] / (H * W))
        xy = d["xy"] - torch.tensor([x0, y0], device=d["xy"].device)
        ix = xy.floor().long()
        inside = (ix[:, 0] >= 0) & (ix[:, 0] < crop) & (ix[:, 1] >= 0) & (ix[:, 1] < crop)
        ix = ix[inside]
        h = torch.zeros(crop * crop, device=ix.device)
        h.index_add_(0, ix[:, 1] * crop + ix[:, 0], torch.ones(len(ix), device=ix.device))
        dens.append(h.view(1, crop, crop))
        pts.append((k, ix, d["L"][inside], d["rgb"][inside]))
    dens = torch.stack(dens)
    blur = torch.exp(-torch.arange(-3, 4, device=dens.device).float() ** 2 / 2)
    blur = (blur / blur.sum()).view(1, 1, 1, 7)
    dens = F.conv2d(F.conv2d(dens, blur, padding=(0, 3)), blur.transpose(-1, -2), padding=(3, 0))
    return torch.stack(imgs), torch.tensor(npx, device=dens.device), dens, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--more", action="store_true", help="fit the open pictures first (4000 blobs each)")
    ap.add_argument("--steps", type=int, default=4000)
    a = ap.parse_args()
    if a.more:
        for p in OPEN:
            t = to_t(load(p, 512))
            cached_fit(p.stem, t, 4000, 6000)
    data = dataset()
    print(f"{len(data)} fits from {len({d['name'] for d in data})} pictures")
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    net = InitNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        img, npx, dens, pts = batch(data, 160, gen)
        logit, L, rgb = net(img, npx)
        tgt = dens.flatten(1)
        tgt = tgt / tgt.sum(1, keepdim=True).clamp_min(1e-6)
        ld = -(tgt * F.log_softmax(logit.flatten(1), 1)).sum(1).mean() - math.log(160 * 160) * 0
        ls = lc = 0.0
        cnt = 0
        for k, ix, Lt, ct in pts:
            if not len(ix):
                continue
            Lp = L[k, :, ix[:, 1], ix[:, 0]].T
            cp = rgb[k, :, ix[:, 1], ix[:, 0]].T
            ls = ls + ((Lp[:, 0].log() - Lt[:, 0].log()).abs() + (Lp[:, 1] - Lt[:, 1]).abs()
                       + (Lp[:, 2].log() - Lt[:, 2].log()).abs()).sum()
            lc = lc + (cp - ct).abs().sum(1).sum()
            cnt += len(ix)
        ls, lc = ls / max(cnt, 1), lc / max(cnt, 1)
        loss = ld + ls + 4 * lc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(f"step {step:5d}  density {ld.item():.3f}  shape {float(ls):.3f}  colour {float(lc):.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    net.save()
    print("saved", net.__class__.__name__)


if __name__ == "__main__":
    main()
