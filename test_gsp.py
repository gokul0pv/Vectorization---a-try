"""GSP1 round trip: the Python decoder and the C++ viewer (gsq_cpp/gsq_view.exe)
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
    for lam in (0.0, 5.0, 60.0):
        buf, rec = pal.encode(img, lam)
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
        print(f"{name:8} {img.shape[1]}x{img.shape[0]} lam {lam:5}: {len(buf):7d} B, Python and C++ exact")
print("GSP1 ok")
