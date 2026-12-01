"""Reproduce the GSQ follow-up benchmarks and bitstream checks."""
import argparse
import csv
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import types
import zlib
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bench import FORMATS, ROOT, OUT, at_size, cached_fit, curve, to_t
from gsimg import ac, model as gauss_model, sq
from gsimg.model import base_shape

WORK = OUT / "followup"
RESULTS = ROOT / "results"
DECODER = ROOT / "gsq_cpp" / "gsq_view.exe"
RESIDUAL_HEADER = struct.Struct("<4sIB")
RESIDUAL_FORMATS = {"AVIF": dict(speed=8, subsampling="4:4:4"), "JXL": dict(effort=3)}


def save_results(name, rows):
    (RESULTS / f"followup_{name}.json").write_text(json.dumps(rows, indent=2) + "\n")


def pixels(src):
    return np.asarray(Image.open(src).convert("RGB"), dtype=np.int16)


def psnr(ref, actual):
    mse = np.square(ref - actual, dtype=np.float64).mean()
    return round(10 * math.log10(255 ** 2 / max(mse, 1e-12)), 4)


def render(buf):
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        src = Path(temp) / "input.gsq"
        dst = Path(temp) / "output.png"
        src.write_bytes(buf)
        subprocess.run([str(DECODER), str(src), str(dst)], check=True, capture_output=True)
        return pixels(dst)


def headers():
    rows = []
    kind = {}
    for path in (ROOT / "samples").glob("*/*.gsq"):
        kind[path] = "sample"
    for pattern, category in (("*_sym.gsq", "screen"), ("kodim*_8000_sq_0.2.gsq", "Kodak")):
        for path in OUT.glob(pattern):
            kind[path] = category
    for path, category in sorted(kind.items()):
        original = path.read_bytes()
        if original[:4] != sq.MAGIC:
            continue
        compact = sq.compact_headers(original)
        rows.append(dict(file=path.name, category=category, gsq4=len(original), gsq5=len(compact)))
    save_results("headers", rows)
    print(f"{len(rows)} files")


def verify():
    from gsimg.codec import render_decoded

    torch.manual_seed(0)
    small = torch.rand(16, 16, 3)
    q = sq.SQ(gauss_model.GaussImage(small, 12))
    with torch.no_grad():
        q.lat[:, 3:6].normal_(0, 0.1)
    legacy = sq.encode(q, compact=False)
    assert sq.encode(q, compact=True) == sq.compact_headers(legacy)

    rust = ROOT / "gsq_rs" / "target" / "release" / "gsq_view.exe"
    paths = sorted((ROOT / "samples").glob("*/*.gsq"))
    paths += [OUT / "ui_8000_sq_0.05_beta.gsq", OUT / "ui_300_sq_0.05_sym.gsq"]
    paths += [p for p in [OUT / "gradtest.gsq"] if p.exists()]     # gradient boxes (GSQ5)
    rows = []
    for path in paths:
        original = path.read_bytes()
        compact = original if original[:4] == sq.MAGIC_COMPACT else sq.compact_headers(original)
        before, after = (sq.decode(buf, device="cpu") for buf in (original, compact))
        assert all(torch.equal(v, after[k]) if isinstance(v, torch.Tensor) else v == after[k]
                   for k, v in before.items())
        with torch.no_grad():
            python = (render_decoded(after).clamp(0, 1) * 255).round().to(torch.int16).numpy()
            python4 = (render_decoded(after, 4.0).clamp(0, 1) * 255).round().to(torch.int16).numpy()
        for name, decoder in (("cpp", DECODER), ("rust", rust)):
            with tempfile.TemporaryDirectory(dir=WORK) as temp:
                outputs = []
                for scale in (1, 4):
                    for buf in (original, compact):
                        src, dst = Path(temp) / "input.gsq", Path(temp) / "output.png"
                        src.write_bytes(buf)
                        subprocess.run([str(decoder), str(src), str(dst), "--scale", str(scale)],
                                       check=True, capture_output=True)
                        outputs.append(pixels(dst))
                assert np.array_equal(outputs[0], outputs[1])
                assert np.array_equal(outputs[2], outputs[3])
                diff = int(np.abs(outputs[0] - python).max())
                diff4 = int(np.abs(outputs[2] - python4).max())
                assert diff <= 1 and diff4 <= 1, (path.name, str(decoder), diff, diff4)
                rows.append(dict(file=path.name, decoder=name, max_python_difference=diff,
                                 max_python_difference_4x=diff4))
        print(path.name, "verified", flush=True)
    save_results("verify", rows)


def gpu():
    baseline = types.ModuleType("gsimg.sq_previous")
    source = subprocess.check_output(["git", "show", "4941c6e:gsimg/sq.py"], cwd=ROOT)
    exec(compile(source, "4941c6e:gsimg/sq.py", "exec"), baseline.__dict__)
    rows = []
    for name, path, n, layers in (
        ("kodim03", ROOT / "kodak" / "kodim03.png", 8000, False),
        ("ui", ROOT / "testimgs" / "ui.png", 1000, True),
    ):
        image = Image.open(path).convert("RGB")
        target = to_t(image)
        model = cached_fit(name, target, n, 6000, img=np.asarray(image) if layers else None)
        row = dict(image=name, cases={})
        reference = baseline.SQ(model)
        current = sq.SQ(model)
        assert torch.equal(reference.blob_scale(), current.blob_scale())
        for hard in (False, True):
            reference.hard = current.hard = hard
            torch.manual_seed(42)
            parts = reference.parts()
            torch.manual_seed(42)
            actual = current.parts()
            assert all(torch.equal(a, b) for a, b in zip(parts, actual) if a is not None)
        for label, module in (("GPU", sq), ("CPU", baseline), ("CPU", baseline), ("GPU", sq)):
            torch.manual_seed(42)
            torch.cuda.synchronize()
            started = time.perf_counter()
            q = module.train(model, target)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            output = module.encode(q)
            row["cases"].setdefault(label, []).append(dict(seconds=round(elapsed, 3), bytes=len(output),
                                                          psnr=psnr(pixels(path), render(output))))
            print(name, label, row["cases"][label][-1], flush=True)
        rows.append(row)
    save_results("gpu", rows)


def free_attributes(buf):
    h, w, radius, n, _ = struct.unpack_from("<HHBIf", buf, 4)
    flags = buf[17]
    aref, groups = struct.unpack_from("<fB", buf, 18) if flags & 2 else (None, 0)
    nch = 6 + (flags & 1)
    na = sq._n_attr_cols(nch, aref, groups)
    count = 4 + na + (6 + na if flags & 4 else 0) + (7 if flags & 8 else 0) + (7 if flags & 16 else 0)
    offset = 18 + (5 if flags & 2 else 0) + (7 if flags & 4 else 0) + (4 if flags & 8 else 0)
    steps = np.frombuffer(buf, dtype="<f4", count=nch, offset=offset)
    heads, offset = sq._read_heads(buf, offset + 4 * nch, count, compact=False)
    dec = ac.Decoder(buf[offset:])
    bh, bw = base_shape(h, w)
    ac.get_ints(dec, 3 * bh * bw, heads[0])
    counts = ac.get_ints(dec, (h + 2 * radius) // sq.BAND + 1, heads[1])
    dx = ac.get_ints(dec, n, heads[2])
    yin = ac.get_ints(dec, n, heads[3])
    y = np.repeat(np.arange(len(counts)), counts) * sq.BAND + yin
    x = np.concatenate([np.cumsum(group) for group in np.split(dx, counts.cumsum()[:-1])])
    sym, _, _ = sq._read_attrs(dec, n, heads, 4, steps, aref, groups, nch)
    cols = sq._attr_cols(sym, steps, aref, groups)
    if aref is None:
        selectors = [np.ones(n, dtype=bool)] * len(cols)
    else:
        g = sq.shape_g(sym[:, 3:6], steps[3:6], aref, groups)
        selectors = [np.ones(n, dtype=bool)] * 3
        selectors += [g == v for _ in range(3) for v in range(-groups, groups + 1)]
        selectors += [np.ones(n, dtype=bool)] * (nch - 6)
    return x, y, w + 2 * radius, cols, selectors, heads[4:4 + na]


def fitted_grid_bytes(col, labels):
    """Code one coarse, per-image grid of location-dependent medians."""
    cells, inverse = np.unique(labels, return_inverse=True)
    if not len(cells):
        return math.inf
    shifts = np.array([int(np.median(col[inverse == i])) for i in range(len(cells))], dtype="<i4")
    prior = zlib.compress(shifts.tobytes(), 9)
    residual = col - shifts[inverse]
    enc = ac.Encoder()
    head = ac.put_ints(enc, residual)
    stream = enc.finish()
    decoded_shifts = np.frombuffer(zlib.decompress(prior), dtype="<i4")
    decoded = ac.get_ints(ac.Decoder(stream), len(col), head) + decoded_shifts[inverse]
    assert np.array_equal(decoded, col)
    return len(sq._pack_heads([head], True)) + len(stream) + len(sq._varuint(len(prior))) + len(prior)


def context():
    # Reuse each column's transmitted distribution range across all tiles.
    # Resetting its adaptive frequencies per tile needs no side model.
    rows = []
    paths = list((ROOT / "samples").glob("*/*.gsq"))
    paths += [OUT / f"kodim{i:02d}_8000_sq_0.2.gsq" for i in (1, 3, 7, 13, 19, 24)]
    for path in sorted(paths):
        x, y, width, cols, selectors, heads = free_attributes(path.read_bytes())
        base_sizes = []
        for col, (mode, lo, alphabet) in zip(cols, heads):
            enc = ac.Encoder()
            ac._put_mode(enc, (col - lo).tolist(), mode, alphabet)
            base_sizes.append(len(enc.finish()))
        header_sizes = [len(sq._pack_heads([head], True)) for head in heads]
        base_total = [n + h for n, h in zip(base_sizes, header_sizes)]
        row = dict(file=path.name, attribute_bytes=sum(base_sizes),
                   attribute_bytes_with_headers=sum(base_total), tile={})
        for tile in (64, 128, 256):
            ids = (y // tile) * ((width + tile - 1) // tile) + x // tile
            sizes, fitted_sizes = [], []
            for col, sel, head in zip(cols, selectors, heads):
                mode, lo, alphabet = head
                labels = ids[sel]
                order = np.argsort(labels, kind="stable")
                boundaries = np.flatnonzero(np.diff(labels[order])) + 1
                groups = np.split(order, boundaries)
                enc = ac.Encoder()
                for idx in groups:
                    ac._put_mode(enc, (col[idx] - lo).tolist(), mode, alphabet)
                stream = enc.finish()
                dec = ac.Decoder(stream)
                decoded = np.empty_like(col)
                for idx in groups:
                    decoded[idx] = ac.get_ints(dec, len(idx), head)
                assert np.array_equal(decoded, col)
                sizes.append(len(stream))
                fitted_sizes.append(fitted_grid_bytes(col, labels))
            mask_bytes = (len(cols) + 7) // 8
            row["tile"][tile] = dict(all_context_bytes=sum(sizes) + 1,
                                     selected_context_bytes=sum(map(min, sizes, base_sizes)) + 1 + mask_bytes,
                                     fitted_grid_bytes=sum(map(min, fitted_sizes, base_total)) + 1 + mask_bytes)
        rows.append(row)
        print(path.name, row["attribute_bytes"], row["tile"], flush=True)
    save_results("context", rows)


def cool_chic():
    repo = OUT / "cool-chic"
    dataset = repo / "results" / "v5.0" / "image-kodak.tsv"
    points = {}
    with dataset.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            size = round(float(row["rate_bpp"]) * int(row["n_pixels"]) / 8)
            points.setdefault(row["seq_name"], []).append((size, float(row["psnr_db"])))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    rows = []
    for gsq in json.loads((RESULTS / "kodak.json").read_text()):
        name = gsq["image"]
        curve = points[name]
        budget = gsq["bytes"]
        measured = [q for b, q in curve if b <= budget]
        below = max((p for p in curve if p[0] <= budget), default=None)
        above = min((p for p in curve if p[0] > budget), default=None)
        interpolated = None
        if below and above:
            a, b = below, above
            t = math.log(budget / a[0]) / math.log(b[0] / a[0])
            interpolated = round(a[1] + t * (b[1] - a[1]), 4)
        rows.append(dict(image=name, gsq_bytes=budget, gsq_psnr=gsq["psnr_file"],
                         cool_best_measured_psnr=max(measured, default=None),
                         cool_interpolated_psnr=interpolated, cool_points=sorted(curve)))
    smoke = WORK / "cool_chic_kodim14.png"
    sample_bytes = (repo / "samples" / "bitstreams" / "kodim14.cool").stat().st_size
    save_results("cool_chic", dict(revision=revision, kodak=rows,
                 sample=dict(bytes=sample_bytes, psnr=psnr(pixels(ROOT / "kodak" / "kodim14.png"), pixels(smoke)))
                 if smoke.exists() else None))


def fast_fit():
    """Compare shorter fitting schedules and a residual-colour initializer."""
    old_init = gauss_model.GaussImage.__init__

    def seed_colour(self, target, n, radius, beta=False):
        old_init(self, target, n, radius, beta)
        with torch.no_grad():
            base = F.interpolate(self.base, size=(self.H, self.W), mode="bicubic", align_corners=False)
            error = target - base[0].permute(1, 2, 0)
            x, y = self.xy.long().unbind(dim=1)
            shape = self.L()
            overlap = 2 * math.pi * n * (shape[:, 0] * shape[:, 2]).mean() / (self.H * self.W)
            self.rgb.copy_(error[y, x] / overlap.clamp_min(1))

    rows = []
    for name, path in (("kodim03", ROOT / "kodak" / "kodim03.png"),
                       ("ribbons", ROOT / "samples" / "ribbons" / "original.png")):
        target = to_t(Image.open(path).convert("RGB"))
        n = 4000
        ref = pixels(path)
        gauss_model.fit(target, n, 20)
        for count, init in ((500, old_init), (500, seed_colour), (1500, old_init),
                            (1500, seed_colour), (6000, old_init)):
            with patch.object(gauss_model.GaussImage, "__init__", init):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m = gauss_model.fit(target, n, count)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
            with torch.no_grad():
                rgb = (m().clamp(0, 1) * 255).round().to(torch.int16).cpu().numpy()
            row = dict(image=name, n=n, steps=count, residual_init=init is seed_colour,
                       seconds=round(elapsed, 3), unquantized_psnr=psnr(ref, rgb))
            if count in (1500, 6000):
                torch.manual_seed(42)
                data = sq.encode(sq.train(m, target), compact=True)
                row.update(file_bytes=len(data), file_psnr=psnr(ref, render(data)))
            print(row, flush=True)
            rows.append(row)
    save_results("fast_fit", rows)


def fit_photos():
    for path in sorted((ROOT / "kodak").glob("*.png")):
        dst = OUT / f"{path.stem}_1600_research.gsq"
        if dst.exists():
            continue
        torch.manual_seed(0)
        target = to_t(Image.open(path).convert("RGB"))
        model = cached_fit(path.stem, target, 1600, 2500)
        dst.write_bytes(sq.encode(sq.train(model, target)))
        print(path.stem, dst.stat().st_size, flush=True)


def cool_residual():
    name = "kodim03"
    repo = OUT / "cool-chic"
    source = OUT / f"{name}_1600_research.gsq"
    base_buf = sq.compact_headers(source.read_bytes())
    ref = pixels(ROOT / "kodak" / f"{name}.png")
    base = render(base_buf)
    residual_path = WORK / f"{name}_cool_residual.png"
    payload_path = WORK / f"{name}_residual.cool"
    Image.fromarray(np.clip(ref - base + 128, 0, 255).astype(np.uint8)).save(residual_path)
    if not payload_path.exists():
        workdir = WORK / "cool_encode_03"
        workdir.mkdir(exist_ok=True)
        with (WORK / "cool_encode_03.log").open("w") as log:
            subprocess.run([sys.executable, str(repo / "cc_encode.py"), "-i", str(residual_path),
                            "-o", str(payload_path), "--workdir", str(workdir), "--n_itr", "2000",
                            "--lmbda", "0.001"], check=True, stdout=log, stderr=subprocess.STDOUT)
    texture = payload_path.read_bytes()
    encoded = RESIDUAL_HEADER.pack(b"GSC1", len(base_buf), 1) + base_buf + texture
    (WORK / f"{name}.gsc").write_bytes(encoded)
    _, base_length, step = RESIDUAL_HEADER.unpack_from(encoded)
    split = RESIDUAL_HEADER.size + base_length
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        src, dst = Path(temp) / "texture.cool", Path(temp) / "texture.png"
        src.write_bytes(encoded[split:])
        subprocess.run([sys.executable, str(repo / "cc_decode.py"), "-i", str(src), "-o", str(dst)],
                       check=True, capture_output=True)
        recovered = render(encoded[RESIDUAL_HEADER.size:split]) + (pixels(dst) - 128) * step
    curve_path = WORK / f"{name}_direct_curves.json"
    if curve_path.exists():
        points = json.loads(curve_path.read_text())
    else:
        image = Image.fromarray(ref.astype(np.uint8))
        points = {fmt: curve(image, fmt) for fmt in RESIDUAL_FORMATS if fmt in FORMATS}
        curve_path.write_text(json.dumps(points))
    direct = {fmt: at_size(values, len(encoded)) for fmt, values in points.items()}
    row = dict(image=name, training_steps=2000, lmbda=0.001, bytes=len(encoded),
               base_bytes=len(base_buf), texture_bytes=len(texture),
               base_psnr=psnr(ref, base), psnr=psnr(ref, recovered.clip(0, 255)),
               direct={fmt: dict(bytes=value[0], psnr=round(value[1], 4))
                       for fmt, value in direct.items() if value is not None})
    save_results("cool_residual", row)
    print(row)


def reconstruct(base, payload, step):
    texture = pixels(io.BytesIO(payload))
    return np.clip(base + (texture - 128) * step, 0, 255)


def decode_residual(buf):
    magic, length, step = RESIDUAL_HEADER.unpack_from(buf)
    if magic != b"GSR1" or step not in (1, 2):
        raise ValueError("invalid GSR1 file")
    boundary = RESIDUAL_HEADER.size + length
    return reconstruct(render(buf[RESIDUAL_HEADER.size:boundary]), buf[boundary:], step)


def photos():
    rows = []
    for old in json.loads((RESULTS / "kodak.json").read_text()):
        name, budget = old["image"], old["bytes"]
        source = OUT / f"{name}_1600_research.gsq"
        if not source.exists():
            raise FileNotFoundError(f"{source.name}: run exp_followup.py fit-photos first")
        base_buf = sq.compact_headers(source.read_bytes())
        base = render(base_buf)
        ref = pixels(ROOT / "kodak" / f"{name}.png")
        if base.shape != ref.shape:
            raise ValueError(f"{name}: source and base dimensions differ")
        base_score = psnr(ref, base)
        best_by_format = {}
        for step in (1, 2):
            residual = Image.fromarray(np.clip(np.rint((ref - base) / step) + 128, 0, 255).astype(np.uint8))
            for fmt, options in RESIDUAL_FORMATS.items():
                if fmt not in FORMATS:
                    continue
                header = RESIDUAL_HEADER.pack(b"GSR1", len(base_buf), step)
                for quality in (5, 15, 25, 35, 45, 55, 65, 75, 85, 95):
                    stream = io.BytesIO()
                    residual.save(stream, fmt, quality=quality, **options)
                    size = len(header) + len(base_buf) + stream.tell()
                    if size > budget:
                        continue
                    payload = stream.getvalue()
                    score = psnr(ref, reconstruct(base, payload, step))
                    if fmt not in best_by_format or score > best_by_format[fmt][0]["psnr"]:
                        best_by_format[fmt] = (dict(bytes=size, psnr=score, quality=quality, step=step), header + base_buf + payload)
        best_row, best_bytes = max(best_by_format.values(), key=lambda item: item[0]["psnr"])
        (WORK / f"{name}.gsr").write_bytes(best_bytes)
        assert psnr(ref, decode_residual(best_bytes)) == best_row["psnr"]
        results = {fmt: val[0] for fmt, val in best_by_format.items()}
        rows.append(dict(image=name, budget=budget, gsq8k_psnr=old["psnr_file"],
                         avif_psnr=old["avif"], jxl_psnr=old["jxl"],
                         base_bytes=len(base_buf), base_psnr=base_score, residual=results))
        print(name, budget, {fmt: val["psnr"] for fmt, val in results.items()}, flush=True)
    save_results("photos", rows)


if __name__ == "__main__":
    experiments = {"headers": headers, "fit-photos": fit_photos, "photos": photos,
                   "context": context, "verify": verify, "gpu": gpu, "cool-chic": cool_chic,
                   "fast-fit": fast_fit, "cool-residual": cool_residual}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=experiments)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    experiments[args.experiment]()
