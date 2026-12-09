"""GSP1 / GSP2 / GSP3 round trip: the Python decoder and the C++ viewer (gsq_cpp/gsq_view.exe)
must both give exactly the encoder's picture, lossless (lam 0, also equal to
the input) and lossy, on the screenshots, a render and odd sizes.
usage: python test_gsp.py"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from gsimg import pal, resid

ROOT = Path(__file__).parent
cases = [(n, np.asarray(Image.open(ROOT / "testimgs" / f"{n}.png").convert("RGB"))) for n in ("doc", "chart", "ui", "ui2")]
rib = np.asarray(Image.open(ROOT / "samples" / "ribbons" / "original.png").convert("RGB"))
cases += [("ribbons", rib[:160, :200]), ("odd", cases[2][1][13:50, 101:154]), ("1px", cases[0][1][:1, :7])]
for name, img in cases:
    for magic, lam in [(m, l) for m in (b"GSP1", b"GSP2", b"GSP3") for l in (0.0, 5.0, 60.0)]:
        buf, rec = pal.encode(img, lam, magic)
        py = pal.decode(buf)
        assert np.array_equal(py, rec), (name, lam)
        if lam == 0:
            assert np.array_equal(rec, img), name
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "a.gsp", Path(t) / "a.png"
            src.write_bytes(buf)
            subprocess.run([str(resid.VIEWER), str(src), str(dst)], check=True, capture_output=True)
            cpp = np.asarray(Image.open(dst).convert("RGB"))
        assert np.array_equal(cpp, py), (name, lam)
        print(f"{name:8} {img.shape[1]}x{img.shape[0]} {magic.decode()} lam {lam:5}: {len(buf):7d} B, Python and C++ exact")
print("GSP ok")

# GSH1 hybrid: photo tiles to GSRC, the rest to GSP2 (mask none / some / all; odd sizes)
from gsimg import hybrid
dash = np.asarray(Image.open(ROOT / "testimgs" / "real" / "qt_dashboard.png").convert("RGB"))
kod = np.asarray(Image.open(ROOT / "open_images" / "commons_07.jpg").convert("RGB"))
for name, img in (("dashboard", dash), ("dash odd", dash[37:290, 301:700]), ("ui", cases[2][1]), ("photo", kod[100:196, 100:230])):
    for step, forced in ((2.4, None), (12.0, None), (6.0, True)):
        if forced and name != "photo":
            continue
        mask = None if forced is None else np.ones((-(-img.shape[0] // 16), -(-img.shape[1] // 16)), bool)
        buf, rec = hybrid.encode(img, step, mask=mask)
        py = hybrid.decode(buf)
        assert np.array_equal(py, rec), (name, step)
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "a.gsh", Path(t) / "a.png"
            src.write_bytes(buf)
            subprocess.run([str(resid.VIEWER), str(src), str(dst)], check=True, capture_output=True)
            cpp = np.asarray(Image.open(dst).convert("RGB"))
        assert np.array_equal(cpp, py), (name, step)
        print(f"GSH1 {name:9} {img.shape[1]}x{img.shape[0]} step {step:4} mask kind {buf[9]}: {len(buf):7d} B, Python and C++ exact")
print("GSH1 ok")
