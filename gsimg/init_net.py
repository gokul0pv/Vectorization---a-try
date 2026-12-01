"""Learned initialiser: a small fully convolutional net that looks at the
picture and proposes where blobs go and what shape and colour they start
with, so fitting can start close to a finished fit instead of from the
Sobel heuristic.

Outputs per pixel:
  density  where blobs sit (softmax over the picture; N positions are drawn from it)
  shape    a, b, c of the blob's Cholesky factor (pixels)
  colour   the blob's signed RGB
It is trained on finished fits (scripts/train_init.py). Weights live in
models/init_net.npz so they can be committed; only the encoder uses it.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "init_net.npz"


class InitNet(nn.Module):
    def __init__(self, ch=48, dil=(1, 2, 4, 8, 16, 1)):
        super().__init__()
        self.inp = nn.Conv2d(4, ch, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in dil])
        self.head = nn.Conv2d(ch, 7, 1)

    def forward(self, img, n_per_px):
        """img (B, 3, H, W) in 0..1; n_per_px blobs per pixel (float or (B,))."""
        B, _, H, W = img.shape
        dens = torch.as_tensor(n_per_px, dtype=img.dtype, device=img.device).reshape(-1, 1, 1, 1)
        x = torch.cat([img - 0.5, torch.log(dens).expand(B, 1, H, W) / 8 + 0.5], 1)
        h = F.gelu(self.inp(x))
        for conv in self.body:
            h = h + F.gelu(conv(h))
        o = self.head(h)
        logit = o[:, :1]
        a = F.softplus(o[:, 1:2]) + 0.35
        b = o[:, 2:3]
        c = F.softplus(o[:, 3:4]) + 0.35
        rgb = o[:, 4:7] * 0.25
        return logit, torch.cat([a, b, c], 1), rgb

    def save(self, path=WEIGHTS):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()})

    @classmethod
    def load(cls, path=WEIGHTS, device="cuda"):
        net = cls().to(device)
        data = np.load(path)
        net.load_state_dict({k: torch.tensor(data[k]) for k in data.files})
        return net.eval()


def _logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


@torch.no_grad()
def init_model(m, target, net, temperature=1.0, colour_scale=1.0, seed=0):
    """Overwrite a fresh GaussImage m (target H x W x 3) with the net's proposal."""
    H, W, _ = target.shape
    N = m.xy.shape[0]
    logit, L, rgb = net(target.permute(2, 0, 1)[None], N / (H * W))
    p = torch.softmax(logit.flatten() / temperature, 0)
    g = torch.Generator(device=p.device).manual_seed(seed)
    idx = torch.multinomial(p, N, replacement=True, generator=g)
    ys, xs = idx // W, idx % W
    m.xy.copy_(torch.stack([xs, ys], 1).float() + torch.rand(N, 2, device=p.device, generator=g))
    La = L[0, :, ys, xs].T
    a = La[:, 0].clamp(0.36, m.smax - 0.01)
    c = La[:, 2].clamp(0.36, m.smax - 0.01)
    m.sraw[:, 0] = _logit((a - 0.35) / (m.smax - 0.35))
    m.sraw[:, 2] = _logit((c - 0.35) / (m.smax - 0.35))
    m.sraw[:, 1] = torch.atanh((La[:, 1] / m.smax).clamp(-0.999, 0.999))
    m.rgb.copy_(rgb[0, :, ys, xs].T * colour_scale)
    return m
