"""Rectangle layer: flat panels, bars, swatches and 1 px lines (borders,
gridlines) as pixel-aligned boxes. Blobs are poor at long straight edges
and big flat areas; a box is 4 small integers + a colour.

A box covers pixels x0 <= x < x1, y0 <= y < y1 and ADDS its colour (like
blobs add theirs), so boxes can nest: a button on a panel adds the
difference. Drawn exactly with a difference image + two prefix sums.
"""
import cv2
import numpy as np
import torch


def _runs(row, tol):
    """Maximal runs of near-equal colour in one row: list of (x0, x1)."""
    d = np.abs(np.diff(row.astype(np.int32), axis=0)).max(1) > tol
    cut = np.r_[0, np.nonzero(d)[0] + 1, len(row)]
    return list(zip(cut[:-1], cut[1:]))


def _merge(img, mask, tol, min_len):
    """Runs (len >= min_len, inside mask) merged downwards into boxes with
    the same x range and colour. Returns [(x0, y0, x1, y1, colour)]."""
    H, W, _ = img.shape
    open_, out = {}, []
    for y in range(H):
        row = img[y]
        nxt = {}
        for x0, x1 in _runs(row, tol):
            if x1 - x0 < min_len or not mask[y, x0:x1].all():
                continue
            col = row[x0:x1].mean(0)
            key = (x0, x1)
            r = open_.pop(key, None)
            if r is not None and np.abs(r[4] - col).max() <= tol:
                r[3] = y + 1
                nxt[key] = r
            else:
                if r is not None:
                    out.append(r)
                nxt[key] = [x0, y, x1, y + 1, col]
        out += open_.values()
        open_ = nxt
    out += open_.values()
    return out


def _regions(img, min_area, fill=0.85):
    """One box per connected region of one exact colour: its bounding box,
    if the region plus the regions lying inside that box fill >= `fill` of
    it (nested boxes add their colour, so holes are filled by the boxes
    inside). Rounded corners and anti-aliased edges are left to blobs."""
    H, W, _ = img.shape
    key = (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
    vals, cnt = np.unique(key, return_counts=True)
    regs = []
    for v in vals[cnt >= min_area]:
        n, lab, st, _ = cv2.connectedComponentsWithStats((key == v).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area >= min_area:
                regs.append((x, y, x + w, y + h, area))
    regs.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    out = []
    for j, (x0, y0, x1, y1, area) in enumerate(regs):
        inner = sum(r[4] for r in regs[:j] if r[0] >= x0 and r[1] >= y0 and r[2] <= x1 and r[3] <= y1)
        if (area + inner) >= fill * (x1 - x0) * (y1 - y0):
            out.append([x0, y0, x1, y1, None])
    return out


def find_rects(a, tol=2, min_area=24, line_len=10, fg_thr=24):
    """a: H x W x 3 float array (0..255). Returns int array (n, 4) of boxes
    x0, y0, x1, y1 (flat regions first, then thin lines)."""
    a8 = a.astype(np.uint8)
    bg = cv2.medianBlur(a8, 15)
    fg = np.abs(a - bg.astype(np.float32)).max(2) > fg_thr
    # 1) flat regions: the picture with small detail replaced by its background
    clean = np.where(fg[..., None], bg, a8)
    flat = _regions(clean, min_area)
    # 2) thin lines in the detail: long runs, horizontally and vertically
    hl = [r for r in _merge(a8, fg, tol, line_len) if r[3] - r[1] <= 2]
    vl = _merge(np.ascontiguousarray(a8.transpose(1, 0, 2)), fg.T, tol, line_len)
    vl = [[r[1], r[0], r[3], r[2], r[4]] for r in vl if r[3] - r[1] <= 2]
    boxes = [r[:4] for r in flat + hl + vl]
    return np.array(boxes, np.int64).reshape(-1, 4)


def render_rects(boxes, rgb, H, W):
    """boxes (n, 4) int tensor x0 y0 x1 y1, rgb (n, 3) -> (H, W, 3), exact."""
    D = torch.zeros(H + 1, W + 1, 3, device=rgb.device, dtype=rgb.dtype)
    x0, y0, x1, y1 = boxes.unbind(1)
    ys = torch.cat([y0, y0, y1, y1])
    xs = torch.cat([x0, x1, x0, x1])
    v = torch.cat([rgb, -rgb, -rgb, rgb])
    D = D.index_put((ys, xs), v, accumulate=True)
    return D.cumsum(0).cumsum(1)[:H, :W]


def init_colours(boxes, target):
    """Colours that reproduce the target's mean inside each box, painting
    big boxes first and adding differences for boxes on top of them."""
    H, W, _ = target.shape
    order = np.argsort(-((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    canvas = torch.zeros_like(target)
    rgb = torch.zeros(len(boxes), 3, device=target.device)
    for i in order:
        x0, y0, x1, y1 = boxes[i].tolist()
        d = (target[y0:y1, x0:x1] - canvas[y0:y1, x0:x1]).reshape(-1, 3).mean(0)
        rgb[i] = d
        canvas[y0:y1, x0:x1] += d
    return rgb


# ---- gradient boxes (GSQ flag bit 4) ---------------------------------------
# A gradient box adds  rgb + gx * ((u - x0) / w - 0.5) + gy * ((v - y0) / h - 0.5)
# at every point (u, v) inside it (source pixel units, pixel centres at +0.5),
# so rgb stays the box mean and the picture can be drawn at any scale.
import os as _os

GRAD_BOXES = _os.environ.get("GSQ_GRAD_BOXES", "1") != "0"
GRAD_THROUGH_TEXT = _os.environ.get("GSQ_GRAD_TEXT", "1") != "0"   # stripe merge: -10% BD-rate on ui2 (results/gradboxes_stripe_merge.json)


def find_grads(a8, tol=3, min_side=8, fill=0.6, max_err=2.5, min_change=6.0):
    """Boxes around regions that are a sloped plane in every channel.
    Returns int (n, 4) x0 y0 x1 y1 and float (n, 6) plane slopes gx(rgb), gy(rgb)
    as total change across the box (0..255 units)."""
    a = a8.astype(np.int32)
    H, W, _ = a.shape
    d2x = np.abs(a[:, 2:] - 2 * a[:, 1:-1] + a[:, :-2]).sum(2)
    d2y = np.abs(a[2:] - 2 * a[1:-1] + a[:-2]).sum(2)
    s = np.full((H, W), 99, np.int32)
    s[1:-1, 1:-1] = np.maximum(d2x[1:-1], d2y[:, 1:-1])
    n, lab, st, _ = cv2.connectedComponentsWithStats((s <= tol).astype(np.uint8), connectivity=4)
    boxes, slopes = [], []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if min(w, h) < min_side or area < fill * w * h:
            continue
        x0, y0, x1, y1 = max(x - 1, 0), max(y - 1, 0), min(x + w + 1, W), min(y + h + 1, H)
        ys, xs = np.nonzero(lab[y0:y1, x0:x1] == i)
        bw, bh = x1 - x0, y1 - y0
        u = (xs + 0.5) / bw - 0.5
        v = (ys + 0.5) / bh - 0.5
        A = np.stack([np.ones_like(u), u, v], 1)
        vals = a[y0 + ys, x0 + xs].astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
        err = np.abs(A @ coef - vals).max()
        if err > max_err or np.abs(coef[1:]).max() < min_change:
            continue
        boxes.append((x0, y0, x1, y1))
        slopes.append(np.r_[coef[1], coef[2]])
    return np.array(boxes, np.int64).reshape(-1, 4), np.array(slopes, np.float64).reshape(-1, 6)


def find_rects_grad(a, **kw):
    """find_rects plus gradient boxes. Flat boxes lying inside a gradient box
    (the 1 px stripes a gradient breaks into) are dropped.
    Returns boxes (n, 4), slopes (n, 6) in 0..1 units (zero for flat boxes)."""
    flat = find_rects(a, **kw)
    if not GRAD_BOXES:
        return flat, np.zeros((len(flat), 6))
    a8 = a.astype(np.uint8)
    gb, gs = find_grads(a8)
    if len(gb):
        inside = np.zeros(len(flat), bool)
        for x0, y0, x1, y1 in gb:
            inside |= (flat[:, 0] >= x0) & (flat[:, 1] >= y0) & (flat[:, 2] <= x1) & (flat[:, 3] <= y1)
        flat = flat[~inside]
    if GRAD_THROUGH_TEXT:
        flat, mb, ms = merge_stripes(flat, a8, kw.get("fg_thr", 24))
        gb, gs = np.concatenate([gb, mb]), np.concatenate([gs, ms])
    boxes = np.concatenate([flat, gb])
    slopes = np.concatenate([np.zeros((len(flat), 6)), gs / 255.0])
    return boxes, slopes


def _robust_plane(px, max_err=3.0, min_inliers=0.6, drop=6.0):
    """Plane per channel through a box's pixels, ignoring outliers (text,
    rounded corners): fit, drop pixels more than `drop` levels off, refit.
    Returns the total change (gx rgb, gy rgb) or None if the plane does not
    fit at least min_inliers of the pixels within max_err."""
    h, w, _ = px.shape
    if h < 3 or w < 3:
        return None
    v, u = np.mgrid[0:h, 0:w]
    A = np.stack([np.ones(h * w), (u.ravel() + 0.5) / w - 0.5, (v.ravel() + 0.5) / h - 0.5], 1)
    y = px.reshape(-1, 3)
    keep = np.abs(y - np.median(y, 0)).max(1) <= 40      # start near the main colour (text, corners out)
    for _ in range(5):
        if keep.sum() < 3 * 3:
            return None
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        err = np.abs(A @ coef - y).max(1)
        keep = err <= drop
    good = err <= max_err
    if good.mean() < min_inliers:
        return None
    return np.r_[coef[1], coef[2]]


def merge_stripes(flat, a8, fg_thr=24, max_thick=16, max_gap=40, min_run=3, min_change=6.0, slack=6):
    """Gradients the plane detector misses (text crossing them, or a region
    that leaks into a neighbour of almost the same colour) still show up in
    the flat detector as stacks of stripes (one per colour level, up to
    max_thick px, with gaps where text was). Stripes stacked along one axis
    with about the same span (within `slack` px) and gaps up to max_gap
    become one gradient box if a plane fits at least 60% of the box's
    pixels within 3 levels (_robust_plane: text and rounded corners are
    outliers). Flat stripes inside it go. Returns the remaining flat boxes
    and the new gradient boxes and slopes (0..255 total change)."""
    used = np.zeros(len(flat), bool)
    out_b, out_s = [], []
    for axis in (1, 0):               # 1: horizontal stripes stacked in y (vertical gradient)
        lo, hi = (1, 3) if axis == 1 else (0, 2)     # stacking coordinate
        slo, shi = (0, 2) if axis == 1 else (1, 3)   # span coordinate
        thin = np.nonzero((flat[:, hi] - flat[:, lo] <= max_thick) & ~used
                          & (flat[:, shi] - flat[:, slo] >= 8))[0]
        runs = []
        for i in thin[np.argsort(flat[thin, lo], kind="stable")]:
            for run in runs:
                p = flat[run[-1]]
                if (-1 <= flat[i, lo] - p[hi] <= max_gap and abs(flat[i, slo] - p[slo]) <= slack
                        and abs(flat[i, shi] - p[shi]) <= slack):
                    run.append(i)
                    break
            else:
                runs.append([i])
        for run in runs:
            if len(run) < min_run:
                continue
            r = flat[run]
            box = [0, 0, 0, 0]
            box[slo], box[shi] = int(np.median(r[:, slo])), int(np.median(r[:, shi]))
            box[lo], box[hi] = int(r[:, lo].min()), int(r[:, hi].max())
            x0, y0, x1, y1 = box
            fit = _robust_plane(a8[y0:y1, x0:x1].astype(np.float64))
            if fit is None or np.abs(fit).max() < min_change:
                continue
            inside = (flat[:, 0] >= x0) & (flat[:, 1] >= y0) & (flat[:, 2] <= x1) & (flat[:, 3] <= y1)
            used[run] = True
            used |= inside & (np.minimum(flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 1]) <= max_thick)
            out_b.append(box)
            out_s.append(fit)
    keep = ~used          # stripes off the line stay as flat boxes on top
    return (flat[keep], np.array(out_b, np.int64).reshape(-1, 4), np.array(out_s, np.float64).reshape(-1, 6))


def render_grads(boxes, grad, H, W, scale=1.0, src=None):
    """Gradient part of the box layer. boxes (n, 4) at output resolution,
    src (n, 4) the same boxes in source pixels (defaults to boxes),
    grad (n, 6) total change gx(rgb), gy(rgb). Exact affine maps via prefix sums."""
    src = boxes if src is None else src
    sx0, sy0, sx1, sy1 = src.to(grad.dtype).unbind(1)
    w, h = sx1 - sx0, sy1 - sy0
    gx, gy = grad[:, :3], grad[:, 3:]
    const = -gx * (sx0 / w + 0.5)[:, None] - gy * (sy0 / h + 0.5)[:, None]
    A = render_rects(boxes, const, H, W)
    BX = render_rects(boxes, gx / w[:, None], H, W)
    CY = render_rects(boxes, gy / h[:, None], H, W)
    u = ((torch.arange(W, device=grad.device, dtype=grad.dtype) + 0.5) / scale)[None, :, None]
    v = ((torch.arange(H, device=grad.device, dtype=grad.dtype) + 0.5) / scale)[:, None, None]
    return A + u * BX + v * CY
