# Vectorization: a try

**Can an image be stored as shapes instead of pixels, so the file is smaller and a computer can work with what's in it directly?**

A normal image stores the colour of every pixel. This project stores an image as layers of simple parts:
- **soft coloured ellipses** ("blobs") for gloss, gradients and curves;
- **boxes** for flat panels, bars and thin lines;
- a **symbol layer** for shapes that repeat, such as letters and icons. Each one is stored once and drawn wherever it appears.

The computer redraws the picture by stacking these parts.

What you get from storing shapes:
- **Smaller files** for some kinds of images.
- **Any size from one file:** the same file can be drawn at 2× or 4×.
- **Content a program can read:** every part is a row of numbers (position, size, angle, colour), and every repeated letter points to the same stored shape. A program can count, search or compare them without decoding pixels.

> **Status (9 Dec 2026):** works end to end, from encoder to file to decoders (Python, Rust, C++). Compared at equal quality against AVIF and JPEG XL, today's best image formats:
> - **Rendered and artistic images:** **10–50% smaller** than the best of them at high quality; on some, none of them reaches our quality at any size.
> - **Screenshots, UI, charts (GSP colour-index coder):** on 14 screenshots drawn by real renderers (Qt widgets, Chromium pages, matplotlib charts, ClearType-style text; `make_screens.py`), **57% smaller than AVIF** on average and 75% smaller than JPEG XL at the same quality; code and document views are 72–81% smaller. **Lossless, 22% smaller than the better of WebP and JPEG XL** on average (smaller on 12 of 14). Before it, the blob files were about AVIF's size on text and 2–4× AVIF on UI ([details](docs/FOLLOWUP.md#browser-pages-cleartype-gsp3-and-four-ideas-that-did-not-pay-9-december-night)).
> - **One encoder for every picture (GSH1):** sends photo tiles to the transform coder and the rest to the colour-index coder, choosing the split per picture. It is **smaller than AVIF on all 23 test pictures** that share a quality range with AVIF: screenshots −63 to −80% by kind, a dashboard with a photo inside −33%, Kodak photos −19%, open pictures −21%.
> - **Natural photos:** blobs alone are 2.2× AVIF's size on Kodak. Our own residual coder with 4×4–32×32 transforms and a context-mixing entropy coder (GSRC) is **16.6% smaller than AVIF and 28.6% smaller than JPEG XL** over all 24 Kodak photos (smaller than both on all 24), both at their default encoder settings, and 2.3% smaller than a slow AVIF encode (speed 2) on the tuning pictures. It is also smaller than AVIF on all 8 held-out open pictures (−15.0%), the 1918 poster included. Honest catch: on photos this comes from the coder with *no* blob base; the blobs do not help there ([details](docs/FOLLOWUP.md#gsrb--gsrc-44-transforms-9-december)).

The [1 December follow-up](docs/FOLLOWUP.md#1-december-2026-follow-up) adds a native coder, faster quantisation training, a better training rate model and gradient boxes, and records five ideas that did not pay off. The [30 November follow-up](docs/FOLLOWUP.md) covers the GSQ5 compact header, GPU quantization, rounded and gradient boxes, photo residuals, spatial attribute coding, and a Cool-chic 5.0 comparison.

---

## Samples

Four sample images, each at its best setting. Every folder in [`samples/`](samples/) holds:
- the original
- the file (`.gsq`)
- the decoded picture
- a **4× render from the same file**
- AVIF at the same size

| Sample | Our file | Best of JPEG / WebP / AVIF / JPEG XL for the same quality |
|---|---|---|
| [Colour ribbons](samples/ribbons/) (generated here) | **24.8 KB**, 52.3 dB | none of them reaches 52.3 dB at any size; **+3.3 dB** over the best at our size |
| [Glossy spheres](samples/spheres/) (ray-traced here) | **18.5 KB**, 51.5 dB | JPEG XL 18.4 KB: about even |
| [Text document](samples/doc/) (drawn here) | **9.2 KB**, 44.1 dB | AVIF needs 9.6 KB; JPEG XL needs only 8.5 KB |
| [Earthrise](samples/earthrise/) (NASA, public domain) | 45.0 KB, 48.2 dB | 19.6 KB: ours 2.3× bigger (photos are not its strength) |

![Ribbons: original, blob file, AVIF at the same size, the blobs, zooms, 2× render](samples/ribbons/comparison.png)

![Text document: the letters are a symbol layer: each letter shape is stored once](samples/doc/comparison.png)

---

## How it works

```mermaid
flowchart LR
    A[Pixel image] --> L[Find layers<br/>boxes · repeated shapes]
    L --> B[Fit everything together on the GPU<br/>6000 steps, CUDA C++ kernel,<br/>one step = one CUDA graph]
    B --> C[Learned quantisation<br/>similar values become<br/>cheap shared values]
    C --> D[Adaptive precision<br/>strong blobs precise,<br/>faint blobs rough]
    D --> E[Arithmetic coder]
    E --> F[(.gsq file)]
    F --> G[Decoders<br/>Python · Rust · C++]
    G --> H[Picture at any size]
    G --> I[Parts list as CSV]
```

```
pixel = base_grid(p)                                  tiny colour grid for the smooth background
      + Σ boxes   colour_b  · [p inside box b]        flat panels, bars, 1 px lines
      + Σ blobs   colour_i  · exp(−½ · dᵀ Σ_i⁻¹ d)    soft ellipses, d = p − position_i
      + Σ copies  (the blobs of one stored shape, moved to where the copy is)
```

- **Blob:** a position, a shape (width, height and tilt) and a colour.
- **Box:** four whole-pixel numbers and a colour.
- **Symbol copy:** just a shape number and a position, which can be a fraction of a pixel, unlike pixel-based symbol dictionaries such as JBIG2.

All layers are trained together, so a stored letter shape learns from every copy of itself. On the text sample, 617 letters became 44 stored shapes.

---

## Where we are

```mermaid
flowchart TB
    classDef done fill:#d9ecd9,stroke:#0ca30c,color:#0b0b0b
    classDef now fill:#cde2fb,stroke:#2a78d6,color:#0b0b0b,stroke-width:3px
    classDef next fill:#f3f2ee,stroke:#8a8984,color:#0b0b0b,stroke-dasharray:5 4
    classDef drop fill:#fbe3e3,stroke:#d03b3b,color:#0b0b0b

    I[Idea: pixels → shapes,<br/>merge similar shapes]:::done
    V1[v1 · Shared shape lists<br/>k-means codebooks]:::done
    V2[v2 · Learned quantisation<br/>+ arithmetic coder]:::done
    V5[v3–v5 · Bigger blobs, fine and<br/>adaptive positions<br/>beats AVIF on renders]:::done
    S1[Speed · Triton + CUDA C++<br/>kernels, Rust + C++ decoders]:::done
    V6[v6 · Finer base grid, adaptive<br/>shape precision, better coder<br/>+2.6 dB vs AVIF on renders]:::done
    SY[Symbol layer<br/>repeated letters stored once<br/>text 6× → 0.95× AVIF]:::done
    BX[Boxes<br/>panels, bars, lines<br/>UI 8× → 2× AVIF]:::done
    SP[CUDA graphs<br/>fit 1.6–3.8× faster]:::done
    FU[30 Nov follow-up<br/>GSQ5 compact headers −3% on UI,<br/>GPU quantisation, photo residual<br/>+2.1 dB on Kodak]:::done
    D1[1 Dec · Native coder 31×,<br/>graph quantisation 1.6–3×,<br/>mixture rate model −1 to −3%,<br/>gradient boxes −50% on gradient UI,<br/>learned initialiser 3× faster fits]:::done
    NOW((WE ARE HERE)):::now
    D2[GSR2 residual coder<br/>using the blob picture:<br/>photos −11.7% vs JPEG XL,<br/>+2.1% vs AVIF (GSR3)]:::done
    G4[GSR4 DC prediction:<br/>photos −5.0% vs AVIF,<br/>−18.6% vs JPEG XL<br/>(no blob base needed)]:::done
    G6[GSR6 8/16/32 transforms:<br/>photos −9.3% vs AVIF,<br/>−22% vs JPEG XL<br/>(+7% vs slow AVIF)]:::done
    G8[GSR8 causal activity context:<br/>photos −9.7% vs AVIF,<br/>−22.4% vs JPEG XL<br/>(+6% vs slow AVIF)]:::done
    GA[GSRA context-mixing coder:<br/>photos −16.2% vs AVIF,<br/>−28.3% vs JPEG XL,<br/>−1.9% vs slow AVIF]:::done
    GC[GSRC 4×4 transforms:<br/>photos −16.6% vs AVIF,<br/>open pictures −15.0% (8/8),<br/>−2.3% vs slow AVIF]:::done
    GP[GSP colour-index coder:<br/>screenshots −57% vs AVIF (14 real renderers),<br/>lossless 0.78× WebP/JPEG XL]:::done
    GH[GSH1 one encoder for all:<br/>smaller than AVIF on 23/23,<br/>screenshots −63 to −80%, photos −19%]:::done
    N4[Next · Make blobs pay on photos;<br/>lossy colour-list planning]:::next
    X1[Tried and dropped:<br/>codebook hopping, 2-stage codebooks,<br/>neighbour, colour, tile and spatial context,<br/>learned blob shapes, short fits,<br/>texture pyramid, half-size warm start,<br/>AVIF residual and AVIF+blobs hybrids,<br/>intra prediction, chroma from luma]:::drop

    I --> V1 --> V2 --> V5 --> V6
    V5 --> S1
    V6 --> SY --> BX --> FU --> D1 --> D2 --> G4 --> G6 --> G8 --> GA --> GC --> GP --> GH --> NOW
    V6 --> SP --> FU
    V2 -.- X1
    NOW -.-> N4
```

**Progress on one image** (a 3D render, 8,000 blobs). Each bar is the quality difference against AVIF at the *same file size*:

![Progress against AVIF per milestone](docs/journey.png)

*Measurement note:* milestones 1–5 measured our quality before rounding the decoded picture to 8-bit pixels, while the other formats were measured after. That flatters us by about 0.1–0.5 dB. Milestone 6 and everything below use the fair 8-bit measure, so the real step from 5 to 6 is a little larger than shown.

---

## Results

![File size vs quality for 7 images](docs/rd_curves.png)

| Image type | Result at the same quality |
|---|---|
| 3D renders, glossy or colourful art | ✅ **11–50% smaller** than AVIF at high quality; JPEG XL is far behind on these. At low quality AVIF wins. |
| Smooth photos (sky, landscape) | ➖ ours 7–21% bigger than JPEG XL at high quality; AVIF much smaller at low quality |
| Natural camera photos | ❌ blobs alone 20–70% bigger than the best of them; ✅ the GSRC residual coder without blobs is 16.6% smaller than default-speed AVIF and 29% smaller than JPEG XL on Kodak, and 2.3% smaller than slow (speed 2) AVIF; ❌ blob bases add nothing on photos |
| Text documents | ✅ GSP: document views 74–81% smaller than AVIF and 79–81% smaller than JPEG XL (Qt, Chromium, ClearType); lossless 0.6–0.8× WebP |
| UI screens, charts | ✅ GSP: 29–80% smaller than AVIF on 13 of 14 real-renderer screenshots; with a photo inside, GSH1 −33% |

Two honest caveats:
- **Lossless screenshots.** GSP3 stores the 14 real-renderer screenshots 22% smaller than the better of WebP (method 6) and JPEG XL (effort 9) on average; it loses on two (a dashboard with a photo, +4%; a web form, +1.5%). The screenshots are drawn on one PC (Qt, Chromium, matplotlib, a ClearType-style filter), not taken from real desktops. GSP stores pixels, not shapes: the blob file is still the one with a parts list that draws at any size.
- **Photos lose.** On the standard **Kodak set** (24 photos, 768×512, 8,000 blobs, about 33 dB) our files are 2.2× AVIF's size, 1.7× JPEG XL's, 1.9× WebP's and 1.2× JPEG's:

![Kodak: our file size against each format](docs/kodak.png)

### Screenshots: what boxes and the symbol layer did

![Screenshots before and after boxes and the symbol layer](docs/screens.png)

![App screen: original, our file, AVIF, the blobs and boxes, zooms](docs/figure_ui.png)

### Speed (RTX 5060)

| Step | First version | Now |
|---|---|---|
| One fitting step (8,000 blobs) | 27 ms (PyTorch) | **3.1 ms** (CUDA C++ kernel + CUDA graph) |
| Fit with boxes + symbols (2,000 steps) | 27.6 s | **7.2 s** |
| Quantise + write a Kodak photo (768×512, after fitting) | n/a | about 21 s |
| Open a file | about 350 ms (Python) | **5 ms** (C++) / 6 ms (Rust) |
| Draw at 4× (2048×1280) | n/a | about 0.5 s (C++, CPU only) |

---

## Repository layout

| Path | What |
|---|---|
| `gsimg/model.py` | Blob model, renderer (CUDA, Triton or PyTorch kernel), CUDA-graph fitting loop |
| `gsimg/rects.py` | **Boxes:** finding flat regions and lines; exact renderer |
| `gsimg/symbols.py` | **Symbol layer:** finding repeated shapes; the layered model and its fit |
| `gsimg/sq.py` | **Codec `.gsq`:** learned quantisation, adaptive precision, the `GSQ4` file format |
| `gsimg/ac.py` | Adaptive arithmetic coder |
| `gsimg/codec.py` | First codec `.gsi` (shared k-means shape lists), kept for comparison |
| `gsimg/tri.py`, `gsimg/cuda_splat.py`, `gsq_cuda/` | GPU kernels: Triton, and the CUDA C++ kernel (Gaussian and Beta blobs) |
| `gsq_rs/` | Rust decoder `gsq_view` (`--scale`, `--csv`) |
| `gsq_cpp/` | C++ decoder: single-header `gsq.hpp` + `gsq_view.cpp` |
| `bench.py` | Fit, compress, decode, compare against JPEG / WebP / AVIF / JPEG XL (`--symbols` for boxes + symbols, `--beta`) |
| `make_charts.py`, `make_figure.py` | The charts and figures in this README |
| `make_tests.py`, `testimgs/` | Synthetic screenshot test images |
| `make_samples.py`, `publish_samples.py`, `samples/` | Sample images and their best outputs |
| `exp_*.py` | Experiments: quantisation loss breakdown, rate model, learned shapes, symbols |
| `get_kodak.sh` | Downloads the Kodak test set (not included) |
| `open_images/` | 56 public-domain / CC0 / NASA test pictures with their sources ([list](open_images/README.md)); `get_open_images.py` downloads them again |
| `results/` | Benchmark numbers for every milestone (JSON) |
| `docs/TECHNICAL.md` | Format details, commands, everything tried |
| `docs/RESEARCH.md` | **Research map:** papers, books and open source from 1980 to 2026 |

Some photo test images (img27, img50, img102, img103) were Windows wallpapers. They're copyrighted, so they aren't included; use your own images.

## Run

```bash
# encode + benchmark (Python 3.12, torch with CUDA; triton-windows and pillow-jxl-plugin optional)
python bench.py my_image.png --n 4000,8000 --lam 0.2,0.8 --tag test
python bench.py my_screenshot.png --n 1000,2000 --lam 0.02,0.05 --symbols --tag test

# decode a .gsq anywhere (no Python, no GPU)
gsq_cpp/gsq_view.exe out/my_image_8000_sq_0.8.gsq picture.png --scale 4 --csv blobs.csv
```

Build commands for the Rust, C++ and CUDA parts are in [docs/TECHNICAL.md](docs/TECHNICAL.md).

## Further reading

[docs/RESEARCH.md](docs/RESEARCH.md) maps the related work, from vector quantization (1980) and JBIG2 to GaussianImage, Cool-chic, Beta and triangle splatting, and LLM-to-SVG models (2026). It explains what each could add here.
