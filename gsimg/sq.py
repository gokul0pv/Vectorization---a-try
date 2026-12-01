"""Learned scalar quantisation + entropy coding (.gsq).

Each Gaussian's 6 attributes (shape log a, b, log c; colour Y, Co, Cg)
are snapped to a grid whose step per channel is LEARNED. Training
minimises  bits + lam * 255^2 * MSE ; bits come from a Laplace model per
channel, so Gaussians drift to cheap common values (soft shape dedupe)
and weak ones collapse to colour 0 and are dropped. Positions are coded
in 8 px bands; everything goes through the adaptive arithmetic coder.
"""
import math
import struct

import numpy as np
import torch
import torch.nn.functional as F

from . import ac
from .codec import feat_to_L, shape_feat
from .model import CUT, KMAX, KMIN, base_shape, psnr, render
from .rects import render_grads, render_rects

# GSQ2: 6 channels, base step 1/127.5.  (GSQ3 = per-blob patch radius rule; off, see model.CUT)
# GSQ4: + flags byte after the header (bit 0: Beta blobs, 7th channel log k;
#       bit 1: adaptive shape precision, followed by float32 aref + uint8 G),
#       base step 1/510 (the 7-bit base cost up to 2.7 dB on flat screenshots).
#       With bit 1 the colour channels are coded first, then each shape
#       channel split by precision group g = -G..G (own model per group).
#       bit 2: symbol layer (gsimg/symbols.py), followed by uint16 P + uint32 C
#       + uint8 copy_e: P prototypes (blob counts, blob attributes coded like
#       free blobs, positions with the same adaptive precision as free blobs:
#       whole px + pos_exp fraction bits) and C copies (prototype id +
#       position at 2^-copy_e px, sorted in reading order).
#       Fixed 1/16 px prototype + 1/8 px copy positions capped text at 41 dB.
#       bit 3: boxes (gsimg/rects.py), followed by uint32 B: pixel-aligned
#       boxes that add a colour (step 1/BOX_S), coded in reading order
#       (row delta, x0, width, height, r, g, b).
#       bit 4 (with bit 3): gradient boxes. After the 7 box columns: one 0/1
#       column (box has a gradient, same order), then gx r,g,b and gy r,g,b
#       (step 1/BOX_S, total change across the box) for the boxes with 1.
#       A gradient box adds rgb + gx*((u-x0)/w - 0.5) + gy*((v-y0)/h - 0.5).
MAGIC_OLD, MAGIC = b"GSQ2", b"GSQ4"
MAGIC_COMPACT = b"GSQ5"
BASE_SCALE = {MAGIC_OLD: 127.5, MAGIC: 510.0, MAGIC_COMPACT: 510.0}
BASE_S = BASE_SCALE[MAGIC]
K_STEP0 = 0.1
SHAPE_AREF = 0.05  # adaptive shape precision (None = off): shape step * 2^-g, see shape_g
SHAPE_G = 2
MIXED = False    # stage A: rate from noisy values, picture from rounded (STE)
BAND = 8
BOX_S = 510.0     # box colour step (like the base grid)
COPY_E = 6        # copy positions: 2^-6 = 1/64 px
EMAX = 7          # finest position step 1/128 px
K_POS = 0.006     # position step ~ K_POS * sigma_min / colour amplitude
import os as _os
RATE_MIX = _os.environ.get("GSQ_RATE_MIX", "1") != "0"   # training rate model: 2-scale Laplace mixture per channel (-1 to -3% BD-rate, exp_ratemix.py)


def pos_exp(sym, steps, k):
    """Per-Gaussian position precision exponent e (step = 2^-e px), from the
    quantised shape + colour only, so the decoder can compute it too.
    Sharp, strong blobs get fine positions; soft, faint ones coarse."""
    v = sym.astype(np.float64) * steps.astype(np.float64)
    a, b, c = np.exp(v[:, 0]), v[:, 1], np.exp(v[:, 2])
    y, co, cg = v[:, 3], v[:, 4], v[:, 5]
    amp = np.maximum(np.abs(np.stack([y + co - cg, y + cg, y - co - cg], 1)).max(1), 1e-3)
    s11, s12, s22 = a * a, a * b, b * b + c * c
    h = (s11 + s22) / 2
    smin = np.sqrt(np.maximum(h - np.sqrt(np.maximum(h * h - (a * c) ** 2, 0)), 1e-12))
    return np.clip(np.round(-np.log2(np.clip(k * smin / amp, 2.0 ** -EMAX, 1.0))), 0, EMAX).astype(np.int64)


def shape_g(csym, csteps, aref, G):
    """Shape precision group per blob from the QUANTISED colour (float64, so
    the C++/Rust decoders get the same integers): strong blobs (large colour
    amplitude) get a finer shape step, faint ones a coarser one.
    g = clip(round_half_even(log2(amp / aref)), -G, G); shape step * 2^-g."""
    v = csym.astype(np.float64) * csteps.astype(np.float64)
    y, co, cg = v[:, 0], v[:, 1], v[:, 2]
    amp = np.maximum(np.abs(np.stack([y + co - cg, y + cg, y - co - cg], 1)).max(1), 1e-4)
    return np.clip(np.round(np.log2(amp / np.float64(aref))), -G, G).astype(np.int64)


def _amplitude(ycc):
    return ycc2rgb(ycc).abs().amax(dim=1)


def _position_scale(sym, steps, k, dtype):
    # Match the float64 arithmetic used by the file encoder and decoders.
    values = sym.double() * steps.double()
    la, b, lc = values[:, :3].unbind(dim=1)
    a, c = la.exp(), lc.exp()
    ac = a * c
    h = (a * a + (b * b + c * c)) / 2
    smin = (h - (h * h - ac * ac).clamp_min(0).sqrt()).clamp_min(1e-12).sqrt()
    amp = _amplitude(values[:, 3:6]).clamp_min(1e-3)
    e = -(k * smin / amp).clamp(2.0 ** -EMAX, 1.0).log2()
    return (2.0 ** e.round()).to(dtype=dtype)[:, None]


def rgb2ycc(c):
    r, g, b = c.unbind(-1)
    return torch.stack([(r + 2 * g + b) / 4, (r - b) / 2, (-r + 2 * g - b) / 4], -1)


def ycc2rgb(c):
    y, co, cg = c.unbind(-1)
    return torch.stack([y + co - cg, y + cg, y - co - cg], -1)


def _ste(x, q):
    return x + (q - x).detach()


def _lap_cdf(x, mu, b):
    d = x - mu
    return 0.5 + 0.5 * torch.sign(d) * (1 - torch.exp(-d.abs() / b))


class SQ(torch.nn.Module):
    def __init__(self, m, k=K_POS, steps=(0.08, 0.08, 0.08, 0.008, 0.012, 0.012)):
        super().__init__()
        self.H, self.W, self.R, self.k = m.H, m.W, m.R, float(np.float32(k))
        P = torch.nn.Parameter
        self.beta = bool(getattr(m, "beta", False))
        self.sym = hasattr(m, "pxy")
        assert not (self.sym and self.beta), "symbol layer is Gaussian-only for now"
        self.nf = m.xy.shape[0]
        self.has_boxes = bool(getattr(m, "has_boxes", False))
        if self.has_boxes:
            self.boxes = m.boxes.clone()
            self.brgb = P(m.brgb.detach().clone())
        gidx = getattr(m, "gidx", None)
        self.has_grad = self.has_boxes and gidx is not None and len(gidx) > 0
        if self.has_grad:
            self.gidx = gidx.clone()
            self.bgrad = P(m.bgrad.detach().clone())
        L, rgb = m.L(), m.rgb
        if self.sym:
            L, rgb = torch.cat([L, m.proto_L()]), torch.cat([rgb, m.prgb])
            self.pxy = P(m.pxy.detach().clone())
            self.off = P(m.off.detach().clone())
            self.blob_of, self.copy_of = m.blob_of.clone(), m.copy_of.clone()
            self.owner, self.copy_proto, self.n_protos = m.owner.clone(), m.copy_proto.clone(), m.n_protos
        lat = [shape_feat(L), rgb2ycc(rgb)]
        if self.beta:
            lat.append(m.K().log()[:, None])
            steps = tuple(steps) + (K_STEP0,)
        lat = torch.cat(lat, 1).detach()
        st = torch.tensor(steps, device=lat.device)
        self.xy = P(m.xy.detach().clone())
        self.lat = P(lat)
        self.logstep = P(st.log())
        y = lat / st
        mu = y.median(0).values
        self.mu = P(mu)
        self.logb = P((y - mu).abs().mean(0).clamp_min(0.3).log())
        if RATE_MIX:   # narrow + wide component, weight learned
            self.logb2 = P(self.logb.detach() + 1.0)
            self.wlogit = P(torch.zeros_like(mu))
        self.base = P(m.base.detach().clone())
        self.hard = False
        self.aref = None if SHAPE_AREF is None else float(np.float32(SHAPE_AREF))
        self.G = SHAPE_G

    def blob_scale(self):
        """Per-blob step multiplier (N, C): 1 for colour and k; for the shape
        channels 2^-g from the QUANTISED colour, so the decoder knows it
        before it reads the shape (colour is coded first)."""
        m = torch.ones_like(self.lat)
        if self.aref is None:
            return m
        with torch.no_grad():
            st = self.logstep.exp()[3:6]
            csym = (self.lat[:, 3:6] / st).round()
            amp = _amplitude(csym.double() * st.double()).clamp_min(1e-4)
            g = (amp / self.aref).log2().round().clamp(-self.G, self.G)
            m[:, :3] = (2.0 ** -g)[:, None]
        return m

    def symbols(self):
        return torch.round(self.lat / (self.logstep.exp() * self.blob_scale()))

    def parts(self):
        sc_b = self.blob_scale()
        step = self.logstep.exp() * sc_b
        y = self.lat / step
        if self.hard:
            yq = _ste(y, torch.round(y))
            v = yq * step
        else:
            yq = y + torch.rand_like(y) - 0.5
            v = (_ste(y, torch.round(y)) if MIXED else yq) * step
        b = self.logb.exp()
        mu, b = self.mu / sc_b, b / sc_b    # same spread in value units
        p = _lap_cdf(yq + 0.5, mu, b) - _lap_cdf(yq - 0.5, mu, b)
        if RATE_MIX:
            b2 = self.logb2.exp() / sc_b
            w = torch.sigmoid(self.wlogit)
            p = w * p + (1 - w) * (_lap_cdf(yq + 0.5, mu, b2) - _lap_cdf(yq - 0.5, mu, b2))
        bits = -torch.log2(p.clamp_min(1e-9)).sum()
        nf = self.nf
        with torch.no_grad():
            sc = _position_scale(torch.round(y) * sc_b, self.logstep.exp(), self.k, self.xy.dtype)
        xy = _ste(self.xy, torch.round(self.xy * sc[:nf]) / sc[:nf])
        base = _ste(self.base, torch.round((self.base.clamp(-0.5, 1.5) + 0.5) * BASE_S) / BASE_S - 0.5)
        k = v[:, 6].exp().clamp(KMIN, KMAX) if self.beta else None
        L, rgb = feat_to_L(v[:, :3]), ycc2rgb(v[:, 3:6])
        if self.sym:   # expand prototypes into their copies
            psc = sc[nf:]
            pxy = _ste(self.pxy, torch.round(self.pxy * psc) / psc)
            cq = 2.0 ** COPY_E
            off = _ste(self.off, torch.round(self.off * cq) / cq)
            bo = self.blob_of + nf
            xy = torch.cat([xy, pxy[self.blob_of] + off[self.copy_of]])
            L, rgb = torch.cat([L[:nf], L[bo]]), torch.cat([rgb[:nf], rgb[bo]])
        return xy, L, rgb, base, bits, k

    def box_rgb(self):
        return _ste(self.brgb, torch.round(self.brgb * BOX_S) / BOX_S)

    def box_grad(self):
        return _ste(self.bgrad, torch.round(self.bgrad * BOX_S) / BOX_S)

    def forward(self):
        xy, L, rgb, base, bits, k = self.parts()
        img = render(xy, L, rgb, base, self.H, self.W, self.R, k=k)
        if self.has_boxes:
            img = img + render_rects(self.boxes, self.box_rgb(), self.H, self.W)
        if self.has_grad:
            img = img + render_grads(self.boxes[self.gidx], self.box_grad(), self.H, self.W)
        return img, bits

    @torch.no_grad()
    def prune(self):
        """Drop Gaussians whose quantised colour is exactly zero (invisible)."""
        keep = (self.symbols()[:, 3:6] != 0).any(1)
        nf = self.nf
        self.xy = torch.nn.Parameter(self.xy[keep[:nf]].clone())
        self.lat = torch.nn.Parameter(self.lat[keep].clone())
        if self.sym:
            pk = keep[nf:]
            new = torch.cumsum(pk.long(), 0) - 1
            sel = pk[self.blob_of]
            self.blob_of, self.copy_of = new[self.blob_of[sel]], self.copy_of[sel]
            self.pxy = torch.nn.Parameter(self.pxy[pk].clone())
            self.owner = self.owner[pk]
        self.nf = int(keep[:nf].sum())
        return int((~keep).sum())


def _use_graph(target):
    from . import model as _m
    return _m.GRAPHS and target.is_cuda and _m.KERNEL == "cuda" and "cuda" in _m.KERNELS


def _run_graph(q, target, lam, iters, groups, log, tag):
    """_run with one step (forward, rate, backward, Adam) captured as a CUDA
    graph. In the hard stage the best step is kept on the GPU: each replay
    compares its loss with the best so far and copies the parameters that
    produced it (before the Adam update), so there is no host sync per step."""
    dev = target.device
    lr0 = [float(g["lr"]) for g in groups]
    for g in groups:
        g["lr"] = torch.tensor(g["lr"], device=dev)
    opt = torch.optim.Adam(groups, fused=True, capturable=True)
    npx = q.H * q.W
    params = dict(q.named_parameters())
    track = q.hard
    best = torch.full((), float("inf"), device=dev)
    snap = {k: v.detach().clone() for k, v in params.items()} if track else None

    def set_lr(it):
        f = 0.5 * (1 + math.cos(math.pi * it / iters))
        for g, l0 in zip(opt.param_groups, lr0):
            g["lr"].fill_(l0 * (0.02 + 0.98 * f))

    def step():
        img, bits = q()
        loss = bits / npx + lam * 255 ** 2 * F.mse_loss(img, target)
        if track:
            with torch.no_grad():
                better = loss.detach() < best
                for k, v in params.items():
                    snap[k].copy_(torch.where(better, v.detach(), snap[k]))
                best.copy_(torch.minimum(best, loss.detach()))
        loss.backward()
        opt.step()
        return img.detach(), bits.detach()

    warm = min(3, iters)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for it in range(warm):
            set_lr(it)
            opt.zero_grad(set_to_none=True)
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        img, bits = step()
    for it in range(warm, iters):
        set_lr(it)
        graph.replay()
        if log and (it % 500 == 0 or it == iters - 1):
            log(f"  {tag} it {it:5d}  psnr {psnr(img, target):.2f}  attr bpp {bits.item() / npx:.3f}")
    if track:
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(snap[k])


def _run(q, target, lam, iters, groups, log, tag):
    if _use_graph(target) and iters > 3:
        return _run_graph(q, target, lam, iters, groups, log, tag)
    opt = torch.optim.Adam(groups, fused=True)
    lr0 = [g["lr"] for g in opt.param_groups]
    npx = q.H * q.W
    best, best_state = float("inf"), None
    for it in range(iters):
        f = 0.5 * (1 + math.cos(math.pi * it / iters))
        for g, l0 in zip(opt.param_groups, lr0):
            g["lr"] = l0 * (0.02 + 0.98 * f)
        img, bits = q()
        mse = F.mse_loss(img, target)
        loss = bits / npx + lam * 255 ** 2 * mse
        if q.hard and loss.item() < best:
            best = loss.item()
            best_state = {k: v.detach().clone() for k, v in q.state_dict().items()}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (it % 500 == 0 or it == iters - 1):
            log(f"  {tag} it {it:5d}  psnr {psnr(img.detach(), target):.2f}  attr bpp {bits.item() / npx:.3f}")
    if best_state:
        q.load_state_dict(best_state)


def _mix(q):
    return [q.logb2, q.wlogit] if hasattr(q, "wlogit") else []


def _sym_groups(q, lr):
    g = [{"params": [q.pxy], "lr": lr}, {"params": [q.off], "lr": lr / 2}] if q.sym else []
    g += [{"params": [q.brgb], "lr": lr / 5}] if q.has_boxes else []
    return g + ([{"params": [q.bgrad], "lr": lr / 5}] if q.has_grad else [])


def train(m, target, lam=0.2, iters_a=1000, iters_b=600, k=K_POS, log=None):
    q = SQ(m, k)
    # A: noisy relaxation, learn the steps + rate model + values together
    q.hard = False
    _run(q, target, lam, iters_a, [
        {"params": [q.xy], "lr": 0.005},
        {"params": [q.lat], "lr": 0.003},
        {"params": [q.logstep, q.mu, q.logb] + _mix(q), "lr": 0.01},
        {"params": [q.base], "lr": 0.001},
    ] + _sym_groups(q, 0.005), log, "A")
    n = q.prune()
    if log:
        log(f"  pruned {n} invisible Gaussians -> {q.xy.shape[0]}")
    # B: hard rounding, steps frozen
    q.hard = True
    _run(q, target, lam, iters_b, [
        {"params": [q.xy], "lr": 0.003},
        {"params": [q.lat], "lr": 0.001},
        {"params": [q.mu, q.logb] + _mix(q), "lr": 0.005},
        {"params": [q.base], "lr": 0.0005},
    ] + _sym_groups(q, 0.003), log, "B")
    n = q.prune()
    if log:
        with torch.no_grad():
            q.hard = True
            img, bits = q()
            log(f"  final: {q.xy.shape[0]} Gaussians (pruned {n}), psnr {psnr(img, target):.2f}")
    return q


def _attr_cols(sym, steps, aref, G):
    """Attribute columns in coding order (see GSQ4 notes at the top)."""
    if aref is None:
        return [sym[:, j] for j in range(sym.shape[1])]
    g = shape_g(sym[:, 3:6], steps[3:6], aref, G)
    cols = [sym[:, j] for j in (3, 4, 5)]
    cols += [sym[g == v, j] for j in (0, 1, 2) for v in range(-G, G + 1)]
    return cols + [sym[:, j] for j in range(6, sym.shape[1])]


def _n_attr_cols(nch, aref, G):
    return nch if aref is None else nch + 6 * G


def _read_attrs(dec, n, heads, hi, steps, aref, G, nch):
    """Inverse of _attr_cols. Returns (sym (n, nch), shape multiplier (n,), next head)."""
    sym = np.zeros((n, nch), np.int64)
    if aref is None:
        for j in range(nch):
            sym[:, j] = ac.get_ints(dec, n, heads[hi]); hi += 1
        return sym, np.ones(n), hi
    for j in (3, 4, 5):
        sym[:, j] = ac.get_ints(dec, n, heads[hi]); hi += 1
    g = shape_g(sym[:, 3:6], steps[3:6], aref, G)
    for j in (0, 1, 2):
        for v in range(-G, G + 1):
            sel = g == v
            sym[sel, j] = ac.get_ints(dec, int(sel.sum()), heads[hi]); hi += 1
    for j in range(6, nch):
        sym[:, j] = ac.get_ints(dec, n, heads[hi]); hi += 1
    return sym, 2.0 ** -g, hi


def _copy_cols(proto, oq):
    """Copies in reading order: prototype id, row delta, x (delta within a row)."""
    order = np.lexsort((oq[:, 0], oq[:, 1]))
    proto, oq = proto[order], oq[order]
    dy = np.diff(oq[:, 1], prepend=0)
    dx = oq[:, 0].copy()
    same = np.r_[False, dy[1:] == 0]
    dx[same] = (oq[1:, 0] - oq[:-1, 0])[same[1:]]
    return [proto, dy, dx]


def _box_cols(boxes, bq):
    order = np.lexsort((boxes[:, 0], boxes[:, 1]))
    b, c = boxes[order], bq[order]
    dy = np.diff(b[:, 1], prepend=0)
    return [dy, b[:, 0], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], c[:, 0], c[:, 1], c[:, 2]]


def _varuint(n):
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return out


def _read_varuint(buf, offset):
    n = 0
    for shift in range(0, 35, 7):
        if offset == len(buf):
            break
        b = buf[offset]
        offset += 1
        n |= (b & 127) << shift
        if b < 128 and n <= 0xFFFFFFFF:
            return n, offset
    raise ValueError("invalid GSQ5 header integer")


def _pack_heads(heads, compact):
    if not compact:
        return b"".join(struct.pack("<Bih", *head) for head in heads)
    out = bytearray()
    for mode, lo, size in heads:
        out += _varuint(mode if mode == 1 else ((size - 1) << 3) | mode)
        out += _varuint(2 * lo if lo >= 0 else -2 * lo - 1)
    return bytes(out)


def _read_heads(buf, offset, count, compact):
    heads = []
    for _ in range(count):
        if compact:
            code, offset = _read_varuint(buf, offset)
            zigzag, offset = _read_varuint(buf, offset)
            mode = code & 7
            size = 64 if mode == 1 else (code >> 3) + 1
            if size > 32767 or (mode == 1 and code != mode):
                raise ValueError("invalid GSQ5 column header")
            heads.append((mode, (zigzag >> 1) ^ -(zigzag & 1), size))
        else:
            heads.append(struct.unpack_from("<Bih", buf, offset))
            offset += 7
    return heads, offset


def compact_headers(buf):
    """Repack a GSQ4 file as GSQ5 without changing the arithmetic-coded body."""
    if buf[:4] != MAGIC:
        raise ValueError("expected GSQ4")
    flags = buf[17]
    adaptive, symbols, boxes = flags & 2, flags & 4, flags & 8
    nch = 6 + (flags & 1)
    na = _n_attr_cols(nch, True if adaptive else None, buf[22] if adaptive else 0)
    count = 4 + na + (6 + na if symbols else 0) + (7 if boxes else 0) + (7 if flags & 16 else 0)
    offset = 18 + (5 if adaptive else 0) + (7 if symbols else 0) + (4 if boxes else 0) + 4 * nch
    heads, body = _read_heads(buf, offset, count, compact=False)
    return MAGIC_COMPACT + buf[4:offset] + _pack_heads(heads, compact=True) + buf[body:]


def encode(q, compact=True):
    with torch.no_grad():
        N, R, W, H = q.nf, q.R, q.W, q.H
        device_steps = q.logstep.exp().float()
        steps = device_steps.cpu().numpy()
        mult_all = np.ones(len(q.lat), np.float64)
        quant_steps = device_steps
        if q.aref is not None:
            # Use the file decoder's reference grouping for coding decisions.
            csym = (q.lat[:, 3:6] / device_steps[3:6]).round().long().cpu().numpy()
            mult_all = 2.0 ** -shape_g(csym, steps[3:6], q.aref, q.G)
            quant_steps = device_steps.expand_as(q.lat).clone()
            quant_steps[:, :3] *= torch.as_tensor(mult_all, device=q.lat.device, dtype=q.lat.dtype)[:, None]
        sym_all = (q.lat / quant_steps).round().long().cpu().numpy()
        sym, mult = sym_all[:N], mult_all[:N]
        symv = sym.astype(np.float64)
        symv[:, :3] *= mult[:, None]
        e = pos_exp(symv, steps, q.k)
        u = np.round((q.xy.double().cpu().numpy() + R) * (2.0 ** e)[:, None]).astype(np.int64)
        u = np.maximum(u, 0)
        u[:, 0] = np.minimum(u[:, 0], ((W + 2 * R) << e) - 1)
        u[:, 1] = np.minimum(u[:, 1], ((H + 2 * R) << e) - 1)
        coarse = u >> e[:, None]                      # whole pixels
        frac = u - (coarse << e[:, None])             # e extra bits per axis
        cx, cy = coarse[:, 0], coarse[:, 1]
        band, yin = cy // BAND, cy % BAND
        order = np.lexsort((cx, band))
        cx, band, yin, sym, e, frac = cx[order], band[order], yin[order], sym[order], e[order], frac[order]
        adaptive = q.aref is not None
        nb = (H + 2 * R) // BAND + 1
        counts = np.bincount(band, minlength=nb)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        dx = cx.copy()
        dx[1:] = np.diff(cx)
        dx[starts[counts > 0]] = cx[starts[counts > 0]]
        base = np.round((q.base.clamp(-0.5, 1.5).cpu().numpy() + 0.5) * BASE_S).astype(np.int64).reshape(-1)
        enc = ac.Encoder()
        heads = [ac.put_ints(enc, c) for c in [base, counts, dx, yin] + _attr_cols(sym, steps, q.aref, q.G)]
        enc.raw_many(frac.reshape(-1), np.repeat(e, 2))
        flags = int(q.beta) | (2 if adaptive else 0) | (4 if q.sym else 0) | (8 if q.has_boxes else 0) | (16 if q.has_grad else 0)
        extra = b""
        if q.sym:
            P = q.n_protos
            owner = q.owner.cpu().numpy()                       # sorted by prototype
            psym = sym_all[N:]
            pv = psym.astype(np.float64)
            pv[:, :3] *= mult_all[N:, None]
            ep = pos_exp(pv, steps, q.k)
            pu = np.round(q.pxy.double().cpu().numpy() * (2.0 ** ep)[:, None]).astype(np.int64)
            pcoarse = pu >> ep[:, None]                      # floor, also for negative
            pfrac = pu - (pcoarse << ep[:, None])
            oq = np.round(q.off.double().cpu().numpy() * 2.0 ** COPY_E).astype(np.int64)
            cp = q.copy_proto.cpu().numpy()
            cols = [np.bincount(owner, minlength=P)] + _attr_cols(psym, steps, q.aref, q.G)
            cols += [pcoarse[:, 0], pcoarse[:, 1]] + _copy_cols(cp, oq)
            heads += [ac.put_ints(enc, c) for c in cols]
            enc.raw_many(pfrac.reshape(-1), np.repeat(ep, 2))
            extra = struct.pack("<HIB", P, len(cp), COPY_E)
        if q.has_boxes:
            bx = q.boxes.cpu().numpy()
            bq = np.round(q.brgb.double().cpu().numpy() * BOX_S).astype(np.int64)
            heads += [ac.put_ints(enc, c) for c in _box_cols(bx, bq)]
            if q.has_grad:
                gq = np.zeros((len(bx), 6), np.int64)
                gq[q.gidx.cpu().numpy()] = np.round(q.bgrad.double().cpu().numpy() * BOX_S).astype(np.int64)
                order = np.lexsort((bx[:, 0], bx[:, 1]))
                gq = gq[order]
                has = (gq != 0).any(1)
                heads += [ac.put_ints(enc, c) for c in [has.astype(np.int64)] + [gq[has, j] for j in range(6)]]
            extra += struct.pack("<I", len(bx))
        body = enc.finish()
        head = (MAGIC_COMPACT if compact else MAGIC) + struct.pack("<HHBIfB", H, W, R, N, q.k, flags)
        if adaptive:
            head += struct.pack("<fB", q.aref, q.G)
        head += extra + steps.astype(np.float32).tobytes()
        head += _pack_heads(heads, compact)
        return head + body


def decode(buf, device="cuda"):
    mg = bytes(buf[:4])
    assert mg in BASE_SCALE, mg
    cut, beta, symb, hasb, aref, G = 0.0, False, False, False, None, 0
    H, W, R, N, k = struct.unpack("<HHBIf", buf[4:17])
    o = 17
    if mg != MAGIC_OLD:
        fl = buf[o]
        beta, symb, hasb = bool(fl & 1), bool(fl & 4), bool(fl & 8)
        o += 1
        if fl & 2:
            aref, G = struct.unpack("<fB", buf[o:o + 5])
            o += 5
    P = C = npb = 0
    if symb:
        P, C, copy_e = struct.unpack("<HIB", buf[o:o + 7])
        o += 7
    NB = 0
    if hasb:
        NB, = struct.unpack("<I", buf[o:o + 4])
        o += 4
    nch = 7 if beta else 6
    na = _n_attr_cols(nch, aref, G)
    hasg = hasb and mg != MAGIC_OLD and bool(fl & 16)
    nheads = 4 + na + ((1 + na + 2 + 3) if symb else 0) + (7 if hasb else 0) + (7 if hasg else 0)
    steps = np.frombuffer(buf[o:o + 4 * nch], np.float32)
    o += 4 * nch
    heads, o = _read_heads(buf, o, nheads, mg == MAGIC_COMPACT)
    dec = ac.Decoder(buf[o:])
    bh, bw = base_shape(H, W)
    nb = (H + 2 * R) // BAND + 1
    base = ac.get_ints(dec, 3 * bh * bw, heads[0])
    counts = ac.get_ints(dec, nb, heads[1])
    dx = ac.get_ints(dec, N, heads[2])
    yin = ac.get_ints(dec, N, heads[3])
    sym, mult, hi = _read_attrs(dec, N, heads, 4, steps, aref, G, nch)
    symv = sym.astype(np.float64)
    symv[:, :3] *= mult[:, None]
    e = pos_exp(symv, steps, np.float32(k))
    frac = dec.raw_many(np.repeat(e, 2)).reshape(N, 2)
    band = np.repeat(np.arange(nb), counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    cx = np.empty(N, np.int64)
    for s_, c in zip(starts, counts):
        cx[s_:s_ + c] = np.cumsum(dx[s_:s_ + c])
    cy = band * BAND + yin
    u = (np.stack([cx, cy], 1) << e[:, None]) + frac
    xy = (u / (2.0 ** e)[:, None] - R).astype(np.float32)
    if symb:
        pcount = ac.get_ints(dec, P, heads[hi]); hi += 1
        npb = int(pcount.sum())
        psym, pmult, hi = _read_attrs(dec, npb, heads, hi, steps, aref, G, nch)
        pv = psym.astype(np.float64)
        pv[:, :3] *= pmult[:, None]
        ep = pos_exp(pv, steps, np.float32(k))
        px = ac.get_ints(dec, npb, heads[hi]); hi += 1
        py = ac.get_ints(dec, npb, heads[hi]); hi += 1
        cproto = ac.get_ints(dec, C, heads[hi]); hi += 1
        dy = ac.get_ints(dec, C, heads[hi]); hi += 1
        cxq = ac.get_ints(dec, C, heads[hi]); hi += 1
        pfrac = dec.raw_many(np.repeat(ep, 2)).reshape(npb, 2)
        oy = np.cumsum(dy)
        ox = cxq.copy()
        for i in range(1, C):
            if dy[i] == 0:
                ox[i] = ox[i - 1] + cxq[i]
        # expand: every copy gets its prototype's blobs
        first = np.r_[0, np.cumsum(pcount)[:-1]]
        idx = np.concatenate([np.arange(first[p], first[p] + pcount[p]) for p in cproto] + [np.zeros(0, np.int64)])
        rep = np.repeat(np.arange(C), pcount[cproto])
        pxy = ((np.stack([px, py], 1) << ep[:, None]) + pfrac) / (2.0 ** ep)[:, None]
        cxy = np.stack([ox, oy], 1) / 2.0 ** copy_e
        xy = np.concatenate([xy, (pxy[idx] + cxy[rep]).astype(np.float32)])
        symv = np.concatenate([symv, pv[idx]])
    t = lambda a: torch.as_tensor(a, device=device)
    boxes = brgb = bgrad = None
    if hasb:
        dyb, x0, bw_, bh_, cr, cg_, cb = (ac.get_ints(dec, NB, heads[hi + j]) for j in range(7))
        hi += 7
        y0 = np.cumsum(dyb)
        boxes = t(np.stack([x0, y0, x0 + bw_, y0 + bh_], 1))
        brgb = t((np.stack([cr, cg_, cb], 1) / BOX_S).astype(np.float32))
        if hasg:
            has = ac.get_ints(dec, NB, heads[hi]).astype(bool)
            ng = int(has.sum())
            g = np.zeros((NB, 6), np.int64)
            g[has] = np.stack([ac.get_ints(dec, ng, heads[hi + 1 + j]) for j in range(6)], 1)
            hi += 7
            bgrad = t(g / BOX_S)
    v = t(symv.astype(np.float32)) * t(steps.copy())
    base = t(base.reshape(1, 3, bh, bw).astype(np.float32) / BASE_SCALE[mg] - 0.5)
    kb = v[:, 6].exp().clamp(KMIN, KMAX) if beta else None
    return dict(xy=t(xy), L=feat_to_L(v[:, :3]), rgb=ycc2rgb(v[:, 3:6]), base=base, H=H, W=W, R=R, cut=cut, k=kb,
                boxes=boxes, brgb=brgb, bgrad=bgrad,
                n_free=N, n_protos=P, n_proto_blobs=npb, n_copies=C)   # free blobs come first in xy
