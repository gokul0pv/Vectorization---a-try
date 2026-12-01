"""Native coder (gsimg/ac_native.dll) must write and read the same bytes as
the Python coder. usage: python test_ac_native.py"""
import time
from pathlib import Path

import numpy as np

from gsimg import ac, sq

assert ac.NATIVE, "build gsimg/ac_native.dll first (see gsimg/ac_native.cpp)"
rng = np.random.default_rng(0)
cols = [rng.integers(0, 5, 3000), rng.integers(-40, 40, 5000), np.round(rng.laplace(0, 30, 8000)).astype(int),
        np.round(rng.laplace(5, 900, 4000)).astype(int), rng.integers(-3000, 3000, 2000), np.zeros(10, int),
        np.array([7]), np.zeros(0, int), rng.integers(0, 1 << 20, 500)]
raw_v = rng.integers(0, 128, 4000)
raw_k = rng.integers(0, 8, 4000)
raw_v &= (1 << raw_k) - 1


def write(E):
    enc = E()
    heads = [ac.put_ints(enc, c) for c in cols]
    enc.raw_many(raw_v, raw_k)
    return heads, enc.finish()


def read(D, buf, heads):
    dec = D(buf)
    got = [ac.get_ints(dec, len(c), h) for c, h in zip(cols, heads)]
    return got, dec.raw_many(raw_k)


hp, bp = write(ac.PyEncoder)
hn, bn = write(ac.NativeEncoder)
assert hp == hn and bp == bn, "encoders differ"
for D in (ac.PyDecoder, ac.NativeDecoder):
    got, raws = read(D, bn, hn)
    assert all(np.array_equal(g, c) for g, c in zip(got, cols)) and np.array_equal(raws, raw_v), D
print(f"synthetic columns: identical ({len(bn)} bytes)")

root = Path(__file__).parent
files = sorted(root.glob("samples/*/*.gsq")) + sorted((root / "out").glob("*_sym.gsq"))[:6]
for f in files:
    buf = f.read_bytes()
    ac.Encoder, ac.Decoder = ac.PyEncoder, ac.PyDecoder
    t0 = time.time(); a = sq.decode(buf, device="cpu"); tp = time.time() - t0
    ac.Encoder, ac.Decoder = ac.NativeEncoder, ac.NativeDecoder
    t0 = time.time(); b = sq.decode(buf, device="cpu"); tn = time.time() - t0
    for k, v in a.items():
        if hasattr(v, "shape"):
            assert (v == b[k]).all(), (f.name, k)
    print(f"{f.name:28} identical  python {tp:6.3f}s  native {tn:6.3f}s")

# whole-file encode: native and Python writers give the same GSQ bytes
import torch
from gsimg import model as gauss_model

torch.manual_seed(0)
q = sq.SQ(gauss_model.GaussImage(torch.rand(48, 40, 3), 60))
with torch.no_grad():
    q.lat[:, 3:6].normal_(0, 0.1)
ac.Encoder, ac.Decoder = ac.PyEncoder, ac.PyDecoder
py = sq.encode(q)
ac.Encoder, ac.Decoder = ac.NativeEncoder, ac.NativeDecoder
nat = sq.encode(q)
assert py == nat, "sq.encode differs"
print(f"sq.encode: identical ({len(nat)} bytes)")
