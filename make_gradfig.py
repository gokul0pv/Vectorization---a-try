"""Figure: the box layer on testimgs/ui2.png with flat boxes only vs with
gradient boxes (same blob count and lambda). Writes docs/gradient_boxes.png
and samples/ui2/flat_vs_gradient.png.
usage: python make_gradfig.py  (uses the fits cached by exp_gradboxes.py)"""
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from bench import ROOT, cached_fit, load, psnr8, to_t
from gsimg import rects, sq
from gsimg.codec import render_decoded

N, LAM, S = 2000, 0.05, 2
FONT = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22)
SMALL = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)


def encode(src, grad):
    rects.GRAD_BOXES = grad
    t = to_t(src)
    m = cached_fit("ui2", t, N, 6000, img=np.asarray(src))
    torch.manual_seed(0)
    q = sq.train(m, t, LAM)
    buf = sq.encode(q)
    d = sq.decode(buf)
    img = render_decoded(d)
    pic = Image.fromarray((img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
    boxes = d["boxes"].cpu().numpy()
    g = d["bgrad"]
    isg = np.zeros(len(boxes), bool) if g is None else (g != 0).any(1).cpu().numpy()
    return len(buf), psnr8(img, t), pic, boxes, isg


def panel(pic, title, sub, boxes=None, isg=None):
    w, h = pic.size
    big = pic.resize((w * S, h * S), Image.NEAREST)
    if boxes is not None:
        big = Image.blend(big, Image.new("RGB", big.size, "white"), 0.55)
        dr = ImageDraw.Draw(big)
        for (x0, y0, x1, y1), gr in zip(boxes, isg):
            dr.rectangle((x0 * S, y0 * S, x1 * S - 1, y1 * S - 1), outline=(214, 40, 40) if gr else (60, 60, 60),
                         width=3 if gr else 1)
    out = Image.new("RGB", (big.width, big.height + 62), "white")
    out.paste(big, (0, 62))
    d = ImageDraw.Draw(out)
    d.text((4, 2), title, font=FONT, fill="black")
    d.text((4, 32), sub, font=SMALL, fill=(90, 90, 90))
    return out


def main():
    src = load(ROOT / "testimgs" / "ui2.png", 512)
    fb, fp, fpic, fboxes, fg = encode(src, False)
    gb, gp, gpic, gboxes, gg = encode(src, True)
    rects.GRAD_BOXES = True
    panels = [
        panel(fpic, "Flat boxes only", f"{fb / 1024:.1f} KB, {fp:.1f} dB"),
        panel(fpic, "Their box layer", f"{len(fboxes)} boxes: gradients cut into 1 px stripes", fboxes, fg),
        panel(gpic, "With gradient boxes", f"{gb / 1024:.1f} KB, {gp:.1f} dB"),
        panel(gpic, "Their box layer", f"{len(gboxes)} boxes, {int(gg.sum())} with a gradient (red)", gboxes, gg),
    ]
    W = panels[0].width
    fig = Image.new("RGB", (2 * W + 20, 2 * panels[0].height + 20), "white")
    for i, p in enumerate(panels):
        fig.paste(p, ((i % 2) * (W + 20), (i // 2) * (p.height + 20)))
    for dst in (ROOT / "docs" / "gradient_boxes.png", ROOT / "samples" / "ui2" / "flat_vs_gradient.png"):
        fig.save(dst, optimize=True)
        print(dst)
    print(f"flat {fb} B {fp:.2f} dB, gradient {gb} B {gp:.2f} dB")


if __name__ == "__main__":
    main()
