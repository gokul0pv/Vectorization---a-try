"""GSR3..GSRC round trip: the Python decoder must give exactly the encoder's
picture, and the C++ viewer (gsq_cpp/gsq_view.exe) exactly the same (both
rebuild the residual with the same doubles: no fused multiply-add in gsr.hpp).
Uses the committed samples (any size; padded to 8x8 blocks) as bases. usage: python test_gsr2.py"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from gsimg import resid

ROOT = Path(__file__).parent
worst = 0
for d in ("ribbons", "spheres", "earthrise"):
    img = np.asarray(Image.open(ROOT / "samples" / d / "original.png").convert("RGB"))
    g = (ROOT / "samples" / d / f"{d}.gsq").read_bytes()
    for base, step, (tr, am, sm) in [(b, s, t) for t in ((False, 3, False), (True, 2, False), (True, 3, False), (True, 3, True)) for b in (b"", g) for s in (2.4, 8.0, 30.0)]:
        if True:
            resid.TREE, resid.AMODE, resid.SMALL = tr, am, sm   # GSR3/4 (8x8); GSR7/8 (8/16/32); GSR9/A (mixing coder); GSRB/C (+4x4)
            buf, rec = resid.encode(img, base, step)
            py = resid.decode(buf)
            assert np.array_equal(py, rec), (d, step)
            with tempfile.TemporaryDirectory() as t:
                src, dst = Path(t) / "a.gsr", Path(t) / "a.png"
                src.write_bytes(buf)
                subprocess.run([str(resid.VIEWER), str(src), str(dst)], check=True, capture_output=True)
                cpp = np.asarray(Image.open(dst).convert("RGB")).astype(int)
            diff = int(np.abs(cpp - py).max())
            worst = max(worst, diff)
            assert diff == 0, (d, step, diff)
            print(f"{d:9} base={'yes' if base else 'no ':3} step {step:4}: {buf[:4].decode()} {len(buf):6d} B, Python exact, C++ max diff {diff}")
print("GSR ok, worst C++ difference", worst)
