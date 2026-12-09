# GSQ follow-up experiments

30 November 2026. The starting revision was `4941c6e`. Quality measurements use RGB PSNR on decoded 8-bit pixels unless specified. File-size budgets include framing and all payloads.

| Experiment | Measured result | Decision |
|---|---|---|
| Compact column headers | On 80 GSQ4 files, saved 193–239 bytes per screenshot (2.79% mean, 6.44% maximum) and 87–91 bytes per Kodak image (0.15% mean). | Added opt-in GSQ5 encoding and decoding. |
| GPU adaptive precision | Mean quantization training time across two runs went from 13.16 to 10.53 s for Kodak 03 and from 11.76 to 11.28 s for the UI image on the RTX 5060. | Kept device-side precision selection. |
| Rounded and gradient boxes | Fitting the shapes first helped the controlled gradient fixture. On the existing UI image, the shape-first treatment cost more bytes and lost quality against the flat control. | Kept as a research prototype. |
| Photo texture residual | At the existing GSQ byte budgets, the best residual improved on GSQ on 24/24 Kodak images by 2.09 dB on average. It trailed direct AVIF on 24/24, by 1.90 dB on average. | Kept as a research prototype. |
| Faster fitting | 1,500-step fits took about one quarter of the 6,000-step time and lost 0.90 dB on Kodak 03 and 1.04 dB on Ribbons after quantization. | Retained the standard schedule. |
| Spatial attribute coding | Tile resets and transmitted median grids showed little or no savings once their costs were included. | Kept the existing entropy model. |
| Cool-chic 5.0 | Its published curve has a measured operating point within the existing GSQ byte budget that is better on every Kodak photo, by 5.69 dB on average. | Recorded the independent baseline and decoded the upstream sample locally. |

## Compact headers and encoder time

GSQ5 has the GSQ4 arithmetic payload. Each seven-byte column header becomes two base-128 unsigned integers containing mode and alphabet size, then the ZigZag-encoded minimum. GSQ5 has since become the default encoder output (`bench.py --gsq4` writes the old layout). A caller with an existing GSQ4 byte string can use `gsimg.sq.compact_headers` to repack it directly.

Python decoded GSQ4 and GSQ5 to identical tensors on six cases covering photos, art, Beta blobs, boxes and symbols. On the same cases the C++ and Rust viewers rendered the two versions to identical pixels at 1× and 4×. Native and Python renders at 1× were within one 8-bit level. The size sweep used 52 layered screenshot outputs, four committed samples and all 24 Kodak outputs.

The quantization experiment uses the same two cached initial fits, resets the seed before each run, and times only the 1,600-step training. The old CPU and new device-side precision calculations produced identical outputs in the initial soft and hard forward checks. Full CUDA splatting runs have nondeterministic accumulation, and the individual timings varied. Final size and quality stayed close. The file encoder uses the reference precision grouping when generating the bitstream, and arithmetic coding remains on the CPU.

## Rounded and gradient boxes

The box experiment compares flat, rounded, axis-aligned linear-gradient, and rounded-gradient corrections to an existing GSQ reconstruction. It separately fits a flat or rounded-gradient layer before encoding the remainder with a 300-blob budget. The prototypes store geometry and signed RGB coefficients in the file and reconstruct at source resolution. Candidate bounds come from connected components of common colors for the existing UI. The eight-panel synthetic fixture supplies known bounds and uses the same coverage model as the prototype.

| Image and treatment | Flat | Rounded + gradient | AVIF within rounded + gradient budget |
|---|---:|---:|---:|
| Existing UI, correction to GSQ | 3,310 B / 29.388 dB | 3,346 B / 29.391 dB | 44.974 dB |
| Existing UI, shapes fitted first | 2,266 B / 27.559 dB | 2,729 B / 27.414 dB | 38.965 dB |
| Gradient fixture, shapes fitted first | 4,013 B / 35.919 dB | 2,568 B / 38.214 dB | 45.054 dB |

The synthetic result measures what the layer can capture with known geometry. An automatic detector for gradients and joint optimization with the GSQ model would need separate evaluation before using it on general UI.

## Kodak residual

This experiment encodes a 1,600-blob GSQ base, computes the signed 8-bit reconstruction error around a neutral bias, and codes it with AVIF (4:4:4) or JPEG XL. It tries two residual scales and ten qualities per codec and picks the best decoded PSNR under each image's original 8,000-blob byte limit. A GSR1 file contains its header, the whole GSQ5 base and the compressed residual. Each selected file was reopened and scored again. The texture layer is sampled at the source resolution.

The best hybrid was 0.51 dB behind direct JPEG XL on average and better on 3/24 images. The budget uses the previous `results/kodak.json` comparisons. Residual coding uses a separate ten-point sweep with faster encoder settings. The measured result depends on those settings and the independently fitted GSQ base.

A separate learned-latent pilot used Cool-chic to encode the Kodak 03 residual. The complete file was 21,991 bytes (13,748 bytes GSQ, 8,234 bytes texture, 9 bytes framing) and decoded to 36.082 dB. Within that budget, direct AVIF reached 37.011 dB and direct JPEG XL reached 34.272 dB. This was one image at one setting, with 2,000 main training steps and lambda 0.001. The result measures a separately trained residual. Joint training and a learned-texture sweep across Kodak remain open.

## Attribute context

The context experiment tests free-blob attributes from six Kodak images and four samples. Both encoder and decoder know positions and per-column shape groups. The first variant gives each 64, 128, or 256 pixel tile a fresh adaptive model with the original column range. The second uses a fitted per-tile median, transmits the compressed grid, and entropy-codes shifted attributes. Column selection and tile-choice overhead are included. Both prototypes reconstruct the original attributes exactly. Applying tile resets to all columns increased size on all ten inputs at every tile width. Giving the encoder a choice per column saved at most 46 bytes after signaling. The fitted median grid saved too little to pay for its side data. These results cover simple spatial priors. A learned hash grid of the kind proposed by HAC remains untested. [HAC paper](https://arxiv.org/abs/2403.14530)

## Faster fitting

With 4,000 blobs and the existing Sobel sampling, 1,500 steps took 4.33 s on Kodak 03 and 3.12 s on Ribbons. The 6,000-step fits took 17.06 s and 12.31 s respectively, excluding quantization in both cases. The differences after quantization were 0.90 dB and 1.04 dB, with smaller files for the shorter runs. Initializing blob colors from the local background residual reduced the pre-quantization PSNR at both 500 and 1,500 steps on both images. The test covers a simple initializer. A trained feed-forward initializer remains untested.

## Cool-chic 5.0

The comparison uses the authors' five operating points per image and reported bitrates, converted using the native Kodak pixel count. It records both the best measured operating point under the budget and the interpolated result when the published points bracket the budget. Comparing measured points avoids extrapolating for the other 11 images. These are upstream encode results. I independently decoded the repository's packaged Kodak 14 bitstream and measured 32.981 dB at 33,020 bytes. [Pinned Kodak data](https://github.com/Orange-OpenSource/Cool-Chic/blob/a6fe38a414dd098b39c41636bd6e423626402f7e/results/v5.0/image-kodak.tsv) · [Cool-chic 5.0 paper](https://arxiv.org/abs/2605.02726) · [Upstream setup](https://orange-opensource.github.io/Cool-Chic/getting_started/quickstart.html)

## Reproduce

Use the existing CUDA Python environment and build the native viewers as described in [Technical notes](TECHNICAL.md). `headers`, `context`, and `verify` use committed samples and local GSQ4 benchmark outputs in `out/`. `photos` uses the Kodak PNGs and the base streams generated by `fit-photos`. The box experiment uses the existing `out/ui_300_sq_0.05_sym.gsq` output. `cool-chic` and `cool-residual` use the upstream checkout at `out/cool-chic/`. The latter needs the upstream Python dependencies and, with CUDA, can take several minutes. The pinned revision and upstream setup documentation are linked above.

```powershell
python exp_followup.py headers
python exp_followup.py verify
python exp_followup.py gpu
python exp_followup.py context
python exp_boxes.py --shape-first
python exp_followup.py fit-photos
python exp_followup.py photos
python exp_followup.py fast-fit
python exp_followup.py cool-chic
python exp_followup.py cool-residual
```

The scripts write [per-image measurements](../results/) and put generated bitstreams and images in `out/followup/`.

# 1 December 2026 follow-up

Starting revision `d689c59`. Same measures as above: decoded 8-bit RGB PSNR, full file bytes.

| Item | Measured result | Decision |
|---|---|---|
| GSQ5 by default | Same body as GSQ4, 2.8% smaller on screenshots | `sq.encode` writes GSQ5; `bench.py --gsq4` writes the old layout |
| Native arithmetic coder | Same bytes as the Python coder; Kodak 03 at 8,000 blobs encodes in 0.05 s instead of 1.57 s and decodes in 0.01 s instead of 0.37 s | Kept (`gsimg/ac_native.cpp`, Python fallback) |
| Quantisation training as a CUDA graph | 8.7 → 5.6 s on Kodak 03, 6.1 → 3.7 s on Ribbons, 12.8 → 4.3 s on the layered doc; same sizes and quality | Kept |
| Two-scale Laplace rate model in training | BD-rate −1.1% Kodak 03, −0.9% Ribbons, −2.75% UI | Kept as default; no format change |
| Gradient boxes (flag bit 4) | −44% BD-rate on a UI with gradients; no change on the flat UI | Kept |
| Coder overhead (Laplace prior / static model) | Coder is 1.6–4% above empirical entropy; a Laplace-shaped prior saves 0.1–0.3% on photos | Dropped |
| Spatial context, honest bound | Under 1% even with non-causal neighbours; the 9–16% "ceiling" was over-fitting | Dropped |
| Blobs + learned texture pyramid, joint vs sequential | Joint +0.2 dB but 5–6% more bytes; both lose to blobs alone | Dropped |
| Half-resolution warm start | Same quality as a plain shorter fit of equal time | Dropped |
| Learned initialiser | +0.6 to +1.6 dB at equal size after 500 steps on held-out pictures; equal at 6,000 | Kept as `learned_init` / `bench.py --fast` |
| Gradient merge through text | ui2: 158 → 85 boxes, −10% BD-rate on top of gradient boxes | Kept, on by default |
| AVIF first, blobs on top | +14 to +16% BD-rate against AVIF | Dropped |
| Blobs + AVIF residual, all splits | +32 to +59% BD-rate against AVIF | Dropped |

## Coder

`exp_coder.py` decodes every attribute column of 12 files and compares the coded bytes with each column's empirical entropy. The total is 2.1% above it: 1.6–1.9% on Kodak, 1.9–4.2% on the samples and 8–13% on small UI files, where empirical entropy is itself optimistic. A discretised Laplace with fitted centre and scale, used either as a static model or as the starting counts of the adaptive model, saved 0.24% overall (0.1–0.3% on photos, 1–5% on files under 5 KB). That does not justify a format change in three decoders.

`gsimg/ac_native.cpp` is a C++ copy of the coder, loaded with ctypes. `test_ac_native.py` checks that both coders write identical bytes for synthetic columns, raw bits and a whole `sq.encode`, and that both decode the samples to identical tensors.

## Training

Quantisation training now runs through `sq._run_graph`, which captures forward, rate, backward and Adam in a CUDA graph. In the hard stage the best step is tracked on the GPU: each replay compares its loss with the best so far and copies the parameters that produced it.

`exp_rate.py` showed the single Laplace per channel charging 1.4–6% more than the coder spends (17.9 KB vs 16.8 KB on the UI image; 15–17% on `log c` and `Cg`). Over-charging makes training shrink values further than the real cost warrants. A mixture of a narrow and a wide Laplace with a learned weight per channel (`GSQ_RATE_MIX`, on by default) lowered the BD-rate on all three test images (`exp_ratemix.py`, three lambdas each).

## Gradient boxes

The shape-first prototype from 30 November lost again with automatically found bounds (`results/gradboxes_shape_first.json`). The useful finding was that GSQ's own box layer slices a gradient into one-pixel stripes: 746 boxes on the new `testimgs/ui2.png` against 72 on the flat UI. `rects.find_grads` now finds plane-shaped regions, `find_rects_grad` drops the stripes inside them, and the gradient slopes are coded under flag bit 4 and trained with the blobs. Results over three blob counts and two lambdas (`exp_gradboxes.py`):

| Image | Boxes (gradient) | BD-rate vs flat boxes | At ~12.5 KB |
|---|---|---|---|
| ui2 (gradients) | 746 → 158 (9) | −44% | 41.5 dB, AVIF 50.6 dB |
| ui (flat) | 72 → 72 (0) | −2% (refit noise) | — |

![Flat boxes vs gradient boxes on ui2](gradient_boxes.png)

*Top: flat boxes only, 746 boxes, most of them stripes. Bottom: 158 boxes, 9 with a gradient (red). Same 2,000 blobs and lambda; `make_gradfig.py`.*

The detector misses gradients that text crosses (the sidebar, most buttons), because text breaks their zero-curvature regions. AVIF is still about 9 dB ahead on these screens.

### Gradients crossed by text

`rects.merge_stripes` (on by default; `GSQ_GRAD_TEXT=0` turns it off) finds the gradients the plane detector misses. These are gradients broken by text, small buttons, and regions that leak into a neighbour of almost the same colour, as the sidebar of `ui2` does. In the flat detector they appear as stacks of stripes, one per colour level, with gaps where text was. Stripes with about the same span and gaps up to 40 px are grouped. A group becomes one gradient box when a plane fits at least 60% of the box's pixels within 3 levels; the fit starts from the pixels near the median colour and drops outliers, so text and rounded corners do not pull it. The first version fitted only the stripe means, and its 70% coverage rule rejected the buttons; it found the sidebar alone and gained nothing. With the pixel fit, `ui2` goes from 158 to 85 boxes with 15 gradients (sidebar and 5 of 6 buttons), and files are **10% smaller** than with plane-only gradient boxes (50% smaller than flat boxes). On `ui`, `doc` and `chart` the boxes are unchanged (the +2.8% on `ui` is refit noise). See `results/gradboxes_stripe_merge.json` and the updated `gradient_boxes.png`.

## Learned texture, joint training

`exp_texture.py` adds our own texture layer: YCoCg coefficient grids at 2, 4, 8 and 16 px, upsampled bicubically, with learned steps and a Laplace rate. It is trained either together with the blobs (joint) or after them (sequential). On Kodak 03 joint training was 0.2 dB better than sequential at 5–6% more bytes, but both were far below blobs alone (35.5 dB at 62 KB against 38.2 dB at 52 KB for 8,000 blobs). Leaving out the 2 px level made it worse. Bicubic grids are a poor texture basis; the AVIF/JPEG XL residual from 30 November remains the better hybrid.

## Blobs + AVIF residual, full sweep

`exp_hybrid.py` repeats the 30 November hybrid over every split: bases of 200, 500, 1,000, 2,000 and 4,000 blobs, each with an AVIF 4:4:4 residual at seven qualities. The upper envelope of all 35 points per image is compared with AVIF alone by BD-rate:

| Image | Hybrid vs AVIF |
|---|---|
| kodim03 | +43.8% |
| kodim07 | +38.4% |
| kodim23 | +31.8% |
| ribbons (render) | +59.3% |
| spheres (render) | +53.4% |

No split helps, not even on the renders where blobs alone beat AVIF. Removing the smooth part leaves a noise-like residual that AVIF codes worse than the picture itself. A transform-codec residual is closed as a direction; a hybrid would need a texture coder made for residuals (`results/hybrid_sweep.json`).

## AVIF first, blobs on top

`exp_avif_blobs.py` reverses the hybrid. AVIF codes the picture at quality 30, 50 or 70 (better of 4:2:0 and 4:4:4), and 200, 500 or 1,000 blobs are fitted to the signed AVIF error and coded as a normal `.gsq`. The blobs add 0.1–0.6 dB on photos and 1.1–6.1 dB on renders, but they cost more than the same gain from a higher AVIF quality. Envelope BD-rate against AVIF alone: kodim03 +13.7%, kodim23 +13.8%, ribbons +16.2%, spheres +14.4%. That is better than a blob base with an AVIF residual (+32 to +59%), but it still loses (`results/avif_blobs.json`).

## Learned initialiser

`gsimg/init_net.py` is a small dilated convolutional net (seven 3×3 layers, 48 channels, 119k weights, `models/init_net.npz`). For each pixel it predicts how likely a blob is there, and that blob's shape and colour. It also gets the blob budget as an input. `train_init.py` trains it on 73 finished fits of 47 pictures (Kodak, the test screens, Earthrise and local wallpapers that are not published), with kodim03, kodim07, kodim23, ribbons and spheres held out. Training took 3.2 minutes on the RTX 5060. `model.fit(..., learned_init=True)` draws the N starting positions from the predicted map and takes shapes and colours from it; `bench.py --fast` uses it with 500 steps.

On the held-out pictures, quality at equal file size over three quantiser settings (`exp_init.py bd`):

| Image | 500 steps | 1,500 steps |
|---|---|---|
| kodim03 | +0.67 dB | +0.34 dB |
| kodim07 | +0.59 dB | +0.13 dB |
| kodim23 | +0.69 dB | +0.22 dB |
| ribbons | +1.57 dB | +1.20 dB |
| spheres | +0.78 dB | −0.36 dB |

At 6,000 steps both starts end at the same quality (`results/learned_init.json`). In practice 500 learned steps (1.4 s for 4,000 blobs) match about 1,500 Sobel steps (4.2 s), a 3× faster fit. The full-quality default stays the 6,000-step Sobel fit. The density part learned little (cross-entropy 9.76 against 10.15 for a uniform map); most of the gain comes from the starting shapes and colours.

## Context bound

`exp_context_bound.py` conditions each attribute on the mean of its four nearest blobs, including later ones that a decoder could not know. The empirical conditional entropy suggests 9–16% (photos) to 24–37% (small screenshots), but with 16 bins over alphabets of up to 1,800 values that number over-fits. Charging honestly, either an adaptive model per bin that pays its own learning or a Laplace centred on the neighbour mean, saves 0–0.8%. A learned hash grid would also have to send its own parameters.

## Half-resolution warm start

`exp_coarse.py` fits at half size (radius 10), scales the blobs up and finishes at full size. At equal fit time it matched a plain shorter fit (Kodak 03: 36.7 dB in 8.1 s against 37.0 dB in 6.7 s; Ribbons 48.45 dB in 4.5 s against 48.38 dB in 4.1 s). The full 6,000-step fit stays the default; a trained feed-forward initialiser remains untested.

## Reproduce

```powershell
g++ -O2 -shared -static -o gsimg/ac_native.dll gsimg/ac_native.cpp
python test_ac_native.py
python exp_coder.py
python exp_context_bound.py
python exp_ratemix.py
python make_tests.py ui2
python exp_gradboxes.py            # joint; add shape-first for the prototype
python exp_texture.py kodim03 --lams 0.1,0.4
python exp_coarse.py
python train_init.py --more     # learned initialiser, about 5 min
python exp_init.py bd
python exp_hybrid.py
python exp_avif_blobs.py
python exp_followup.py verify
```

# 1 December 2026, later: open pictures and a residual coder of our own

## Open test pictures

`get_open_images.py` downloads 56 openly licensed pictures into `out/open_images/` (not committed): 6 scikit-image samples (CC0 / public domain), 20 NASA Image Library pictures and 30 Wikimedia Commons featured pictures whose licence is public domain or CC0 (photos, paintings, maps, posters). `docs/OPEN_IMAGES.json` lists every source page and licence.

The learned initialiser was retrained on these, Kodak and the repo's own pictures only, with no wallpapers (80 fits of 57 pictures; every 7th open picture held out). It is as good as the earlier one: at equal size after 500 steps it gains +0.7 to +1.0 dB on the held-out Kodak and render pictures and +0.2 to +1.05 dB on the 8 held-out open pictures (`results/learned_init_bd.json`). `models/init_net.npz` now holds these weights.

On the 8 held-out open pictures, plain GSQ behaves as on Kodak: AVIF needs 41–49% of our bytes for the same quality, or 64–74% on the two smooth NASA pictures (`results/open_images_bench.json`).

## GSR2: a residual coder that uses the blob picture

Every earlier hybrid lost because AVIF and JPEG XL code a blob residual worse than the picture. `gsimg/resid.py` (GSR2) codes the residual with a coder of our own that knows the blob picture:

- residual → YCoCg → 8×8 DCT → uniform quantisation with a small dead zone (0.08); chroma steps 1.15× the luma step
- each coefficient's magnitude is coded with an adaptive model chosen by frequency band, **base activity** (the blob picture's own 8×8 AC energy, 6 buckets, which the decoder has), the nonzeros already coded in the block, and the same coefficient in the left and upper blocks
- coded in C++ (`rc_put`/`rc_get` in `gsimg/ac_native.cpp`); about 0.2 s to encode or decode a Kodak picture
- the file holds the `.gsq` base (or none) and the residual; the decoder reproduces the encoder's picture exactly (checked on every file)

How it got there (`exp_rescoder.py`, ideal code lengths, which the real files match to within 24 bytes):

| Step | Hybrid vs AVIF (BD-rate) |
|---|---|
| AVIF/JPEG XL residual (30 Nov, `exp_hybrid.py`) | +32 to +59% |
| Our DCT coder, 1,600-blob base, first version | +18.4% |
| + left/upper-block context | +14.6% |
| + dead zone 0.22 → 0.08, chroma 1.6 → 1.15 (6 pictures) | +5.6% |

With the blob picture as base, the same coder needs 8–12% fewer bytes than without it; the base-activity context alone gives 1–2%. More blobs help some pictures (kodim23: −10.5% vs AVIF with 4,000 blobs) and hurt others, so the encoder picks the base per picture and rate.

**Real files on all 24 Kodak pictures** (`exp_gsr2.py`; base = none, 1,600 or 8,000 blobs, whichever is best at each rate):

| Against | BD-rate (mean of 24) | Pictures where GSR2 is smaller |
|---|---|---|
| JPEG XL (effort 7) | **−2.3%** | 11 / 24 |
| AVIF (best of 4:2:0 / 4:4:4) | +12.1% | 1 / 24 (kodim23, −3.4%) |

This is the first configuration in the project that beats JPEG XL on photos on average. AVIF is still about 12% ahead; its larger transforms, intra prediction and loop filters are what the 8×8 DCT lacks. Only the Python decoder reads GSR2 so far.

## GSR2, continued

Tuned on 6 Kodak pictures with real files (`exp_gsr2_tune.py`; best base per rate, BD-rate against AVIF):

| Change | vs AVIF | vs JPEG XL |
|---|---|---|
| GSR2 as above | +15.9% | −7.3% |
| + deblocking filter on the residual (α 1.0, β 0.5, tc 0.25 steps) | +12.5% | −9.6% |
| + integer base activity (sum of \|dx\|+\|dy\| of luma r+2g+b per block) | +12.4% | −9.7% |

Tried and not kept:
- a higher threshold for coding a coefficient as ±1 (rate–distortion zeroing): worse at every setting, since this coder gains from keeping small coefficients
- seven base choices (two blob counts × three base λ) instead of three: no gain
- adaptive 16×16 transforms (estimate, `exp_blocksize.py`): −2.1% only, not worth the format work yet
- activity from blob centres per block instead of base pixels (`exp_gsr2_tune.py`): about 1 point worse. Blob positions are exact in every language, while the drawn base differs between the C++ and Rust renderers on 2–13 pixels per picture by one level, and a changed pixel can move a block to another context. So only decoders that draw the base with the C++ renderer read GSR2: Python (which calls it) and `gsq_cpp/gsr.hpp`. The Rust viewer does not.

**All 24 Kodak pictures, real files** (`exp_gsr2.py`): **−5.2% against JPEG XL** (smaller on 18 of 24) and **+8.7% against AVIF** (smaller on kodim23, −6.0%; within 1.4–3.4% on kodim21, 18, 13 and 17).

**The 8 held-out open pictures** (`results/gsr2_open.json`; sizes any, padded to 8×8 blocks): mean +27.4% against AVIF and +5.1% against JPEG XL. GSR2 is smaller than JPEG XL on four (tiles −21.9%, a 1936 map −19.2%, a 1794 map −8.5%, a photograph −4.5%) and far behind both on a smooth Moon picture (+93% / +84%) and a poster (+54% / +6%).

The C++ viewer decodes GSR2 (`gsq_cpp/gsr.hpp`, 45–120 ms for a Kodak picture) and matches Python within one level on at most a few pixels (`test_gsr2.py`). Pictures of any size work: picture and base are padded by repeating their edge pixels.

`samples/map_gsr2/` shows one public-domain map at 110.7 KB: 38.98 dB, against AVIF 38.63 dB and JPEG XL 35.59 dB at the same size.

## GSR3: neighbour-magnitude contexts

`exp_ctx2.py` compares coefficient contexts on identical quantised coefficients (only the bits change):

| Context (with band and base activity) | Residual bits |
|---|---|
| GSR2: nonzeros so far (0,1,2+) × left+upper block (0,1,2+) | reference |
| + magnitude of the in-block neighbours (u−1,v), (u,v−1), (u−1,v−1) | −2.7% |
| same, without nonzeros so far | −3.3% |
| finer buckets | −3.2% |
| **one sum over in-block neighbours and left/upper blocks, 7 buckets** | **−4.1%** |
| same, 6 bands | −4.0% |
| last-nonzero position coded first, nothing after it | +0.1% |

The 7-bucket sum became GSR3 (`rc_put2`/`rc_get2`, `gsr.hpp`). GSR2 files still decode in both decoders.

Also tried: residual colour at half resolution (4:2:0, `exp_chroma420.py`): +14.7 to +17.4% against AVIF on the tuning set, against +8.6% for 4:4:4 GSR3. Not kept.

**All 24 Kodak pictures, real files** (`exp_gsr2.py`): **−9.3% against JPEG XL** (smaller on 23 of 24) and **+4.3% against AVIF**, smaller than AVIF on 5: kodim23 −8.7%, kodim21 −2.3%, kodim18 −2.2%, kodim13 −1.8%, kodim17 −1.1%.

**The 8 held-out open pictures** (`results/gsr2_open.json`): mean +23.1% against AVIF and +1.5% against JPEG XL. Smaller than JPEG XL on five (tiles −28.4%, 1936 map −20.8%, 1794 map −12.6%, photograph −10.9%, Mars −1.3%), smaller than AVIF on the 1936 map (−1.2%). The smooth Moon picture (+92% / +83%) and a poster (+49% / +3%) remain far behind.

The public-domain map sample is now `samples/map_gsr2/map.gsr3`: 108.3 KB at 38.98 dB (AVIF 38.63 dB, JPEG XL 35.59 dB at the same size).

## Rate–distortion quantisation, and what did not help

Tuning set (6 Kodak pictures, real files, best base per rate, BD-rate against AVIF):

| Change | vs AVIF | vs JPEG XL |
|---|---|---|
| GSR3 | +8.6% | −12.9% |
| + rate–distortion quantisation, λ 0.06 (`rc_put2_rdo`) | **+6.6%** | **−15.0%** |

λ 0.035–0.08 all helped; 0.12 and above hurt (+11.5% to +43.5%). The encoder rounds each coefficient to nearest and keeps one step toward zero when distortion + λ·bits is lower, with bits from the live adaptive model of its context. The decoder is unchanged.

Not kept (`exp_ctx2.py`, `exp_gsr2_tune.py`):
- the base's own DCT coefficient at the same position as an extra context: −3.8% bits against −4.1% without it (more contexts, no information)
- faster or slower model adaptation (count increment 8–64 instead of 24): within ±0.2%
- dead zone 0.0–0.12 and chroma step 1.0–1.3 re-tuned under GSR3: within noise of 0.08 / 1.15

**All 24 Kodak pictures, real files** (`exp_gsr2.py`): **−11.7% against JPEG XL** (smaller on all 24) and **+2.1% against AVIF**, smaller than AVIF on 9: kodim23 −9.2%, kodim18 −5.3%, kodim21 −5.1%, kodim13 −3.7%, kodim17 −3.7%, kodim11 −0.3%, kodim14 −0.3%, kodim22 −0.2%, kodim16 −0.0%.

The map sample is re-encoded: 105.9 KB at 38.86 dB (AVIF 38.63 dB, JPEG XL 34.96 dB at the same size). The open-picture means above were measured before rate–distortion quantisation.

## GSR4: DC prediction, and what it says about the blobs

GSR3 coded every block's DC coefficient on its own. JPEG has predicted DC from the previous block since 1992; GSR3 did not, because with a blob base the residual's DC is small and not smooth. Without a base, or with a weak one, the DC is smooth and costs a lot.

GSR4 (`rc_walk` scheme 2 in `gsimg/ac_native.cpp`, `gsq_cpp/gsr.hpp`): each block's quantised DC is coded as the difference from a MED (LOCO-I) prediction from the left, upper and upper-left DC levels, with a context from the neighbours' differences. Rate–distortion quantisation applies to the difference. The encoder writes GSR3 and GSR4 and keeps the smaller; GSR2/GSR3 files decode as before. Python and C++ decode GSR4 identically (`test_gsr2.py` covers both).

What DC prediction does to the residual bits, same quantised coefficients:

| Picture | No base | With a blob base |
|---|---|---|
| Moon (`nasa_19`) | −34 to −63% | +3 to +21% |
| kodim02 / kodim23 | −13 to −27% | +1 to +5% |
| kodim13 | −3 to −5% | +0.4 to +1.7% |

With a base it is worse in every channel (Y +0.3 to +3.6%, chroma up to +25%), so it is chosen per file, not per channel.

**All 24 Kodak pictures, real files** (`exp_gsr2.py`):

| Curve | vs AVIF | vs JPEG XL |
|---|---|---|
| best base per rate (as reported so far) | **−2.8%** (smaller on 17/24) | −16.2% (24/24) |
| no base, GSR4 alone | **−5.0%** (19/24) | −18.6% (24/24) |
| 1,600-blob base alone | +0.2% (12/24) | −12.9% (24/24) |
| 8,000-blob base alone | +12.2% (3/24) | +3.3% (9/24) |

**The 8 held-out open pictures** (`exp_gsr_open.py`, `results/gsr2_open.json`): best base per rate +1.9% vs AVIF (smaller on 4) and −16.5% vs JPEG XL (8/8); no base alone +1.5% / −17.0%. The Moon went from +92% to +5.7% against AVIF; the poster (`commons_14`) is still +36%.

Two things to read from this:

- **On photos, the blobs no longer help.** The DCT coder on its own, with the contexts and quantisation built for the blob residual, is now better than any blob base. The blob layer still wins on renders, text and UI (sections above); on camera photos it is a cost.
- **The "best base per rate" curve is biased.** It keeps every point that beats all smaller files, so a point from another base that sits just below the chord between two neighbours dents the interpolated curve. That is why it scores 2.2 points worse than the no-base curve it contains. Earlier GSR numbers used the same curve, so they were, if anything, pessimistic. `exp_gsr2.py` and `exp_gsr_open.py` now also print each base on its own. (A convex hull is no fix: PSNR against log bytes bends upward at high rates, and the hull of AVIF's curve collapses to two points.)

Also tried and not kept:
- intra prediction of the residual or the pixels from decoded neighbours (`exp_intra.py`, closed loop, 7 modes): −0.2% with all modes, −1.0% with pixel DC/vertical/horizontal only; the mode signalling eats the rest. The blob base was already the predictor.
- chroma from luma on the residual: a per-block factor chosen with the answer known cuts chroma energy by only 10–15%, less than the factor costs to send; the same factor taken from the base makes chroma 1.4–5× worse.

## GSR5 / GSR6: 8×8, 16×16 and 32×32 transforms

With no blob base, smooth areas go straight to the DCT, and an 8×8 grid spends many bytes on them. `exp_blocksize.py --nobase [--32]` estimated the gain of larger transforms (ideal code lengths, DC prediction on each grid): 8×8 or 16×16 per area −4.7% on the 6 tuning pictures (Moon −17%); adding 32×32 −6.1% (Moon −25%).

GSR5 / GSR6 (`gsimg/tree.py`, `rc5_*` in `gsimg/ac_native.cpp`, `gsq_cpp/gsr.hpp`):

- the picture is padded to whole 32×32 areas; each area is one 32×32 block, or four 16×16 quadrants, each of which may split into four 8×8 blocks; one partition for Y, Co and Cg
- the partition is coded first: one binary flag per area and per split quadrant, with a context from the left and upper neighbours at that level
- coefficients use the GSR3 contexts, with separate models per block size; a left or upper block counts as a neighbour only when it has the same size
- GSR6 predicts the DC level (MED) across sizes in 32×32 units (level × 32 / n); GSR5 does not; the encoder writes both and keeps the smaller
- rate–distortion quantisation as in GSR3; deblocking only on edges between blocks, not inside a 16×16 or 32×32 block
- the encoder chooses the partition by SSE + λ · step² · estimated bits summed over the three channels. The bit estimate overstates the cost of large blocks: λ 0.015–0.06 is best, 0.25 costs 1.3 points, and 0 (distortion only) is 0.6 points worse than 0.03

Tuning set (6 Kodak pictures, no base, BD-rate):

| | vs AVIF | vs JPEG XL |
|---|---|---|
| GSR4, 8×8 only | +0.0% | −20.8% |
| GSR5/6, λ 0.25 | −4.0% | −23.6% |
| GSR5/6, λ 0.03 | **−5.3%** | **−24.5%** |
| same, no deblocking | −2.6% | −22.5% |
| same, deblocking 1.5 / 0.75 / 0.35 | −5.0% | −24.3% |

**All 24 Kodak pictures, real files** (`exp_gsr2.py`):

| Curve | vs AVIF | vs JPEG XL |
|---|---|---|
| no base | **−9.3%** (smaller on 24/24) | **−22.0%** (24/24) |
| 1,600-blob base | −0.4% (15/24) | −13.1% (24/24) |
| 8,000-blob base | +11.8% (3/24) | +3.1% (9/24) |
| best base per rate | −7.1% (23/24) | −19.6% (24/24) |

No base, best: kodim23 −19.7%, kodim16 −15.6%, kodim09 −14.5%; closest: kodim08 −0.9%, kodim20 −2.9%.

**The 8 held-out open pictures** (`exp_gsr_open.py`): no base −5.0% against AVIF (smaller on 5) and −21.7% against JPEG XL (8/8). The Moon is now −35.7% against AVIF (it was +92% this morning); the poster (`commons_14`) is still +36%.

### How strong is the AVIF we compare with?

Every AVIF number in this project uses Pillow 13 / libavif 1.4.2 at its default encoder speed (6). `exp_avif_speed.py` re-encodes the 6 tuning pictures at speed 2:

| | BD-rate |
|---|---|
| AVIF speed 2 vs speed 6 | −10.7% |
| GSR6 (no base) vs AVIF speed 6 | −3.0% |
| GSR6 (no base) vs AVIF speed 2 | **+6.9%** (about level on kodim09, 13, 23; +11 to +16% on kodim02, 05, 20) |

(This script uses a coarser AVIF quality grid than `bench.py`, so its speed-6 figure differs from the table above.) So GSR6 beats AVIF at default settings but is still about 7% behind a slow AVIF encode. JPEG XL is likewise at its default effort (7).

GSR5/6 encode a Kodak picture in about 1.7 s (the partition estimate is in numpy); decoding in C++ is exact against Python on every test file.

Also measured and not kept (estimates):
- activity from the left/upper blocks' decoded coefficients instead of the base (no-base pictures all fall into one activity bucket): −1.5% bits (`exp_ctx3.py`, on 8×8 GSR4); the luma block's activity for chroma: −0.3%. Taken up on the tree coder below (GSR7 / GSR8).

## GSR7 / GSR8: causal activity context (3 December)

Without a blob base every block has base activity 0, so the coder loses that context. GSR7 / GSR8 are GSR5 / GSR6 with the activity computed from data the decoder already has (`rc5_walk` amode 2 in `gsimg/ac_native.cpp`, `resid.AMODE`, `gsq_cpp/gsr.hpp`):

- each 8×8 cell stores its leaf's AC magnitude, sum |AC level| × 64 / n² (so 16×16 and 32×32 leaves count per cell)
- a leaf's activity is the mean over the cells along its left and upper edges, same channel; for Co and Cg it is averaged with the luma magnitude of the leaf's own cells (luma is coded first)
- **two buckets** (mean under 3, or not), replacing the base's 6

Tuning set (6 Kodak pictures, no base, BD-rate vs AVIF): GSR5/6 −5.33%; 6 buckets −5.31..−5.42% (kodim05 was 0.2–1.6% *bigger*: six times more models dilute the adaptive statistics, and the block size already separates smooth from busy areas); 3 buckets −5.90%; **2 buckets, threshold 3, luma for chroma −5.96%**; thresholds 1, 2, 8 −5.79..−5.92%. With a blob base the causal context also beats the base's activity (1,600 blobs: +2.15% vs +3.35%; 8,000: +13.78% vs +14.18%), so it replaces it everywhere.

**All 24 Kodak pictures, real files** (`exp_gsr2.py`):

| Curve | vs AVIF | vs JPEG XL |
|---|---|---|
| no base | **−9.7%** (24/24; GSR6 −9.3%) | **−22.4%** (24/24; GSR6 −22.0%) |
| 1,600-blob base | −1.4% (15/24) | −14.1% (24/24) |
| 8,000-blob base | +11.5% (3/24) | +2.8% (9/24) |
| best base per rate | −7.5% (24/24) | −19.9% (24/24) |

**The 8 held-out open pictures** (`exp_gsr_open.py`): no base −5.3% against AVIF (smaller on 5; GSR6 −5.0%) and −22.1% against JPEG XL (8/8; GSR6 −21.7%). The poster (`commons_14`) is still +35.6%.

Against AVIF at speed 2 (`exp_avif_speed.py`, 6 tuning pictures): **+6.2%** (GSR6 +6.9%); against the default speed 6 −3.6%.

Python and C++ decoders are exact on every test file (`test_gsr2.py`); GSR2..GSR6 files still decode.

## GSR9 / GSRA: a mixing coefficient coder (4 December)

GSR3..GSR8 code each level with one adaptive 16-symbol model picked from 504 contexts, and the sign as a raw bit. GSR9 / GSRA (GSR7 / GSR8 with `resid.AMODE = 3`) replace that coder; partition, transforms, quantisation and filtering are unchanged.

- each level is binarised: a > 0, a > 1, … a > 14, then Exp-Golomb of a − 15 in raw bits, then the sign
- each yes/no decision mixes the predictions of 9 adaptive counters looked up under different contexts (logistic mixing, as in PAQ-family coders): two weight sets, one picked by size/frequency band, one by how far this frequency is past the neighbours' last nonzero, are averaged, then an APM stage corrects the result
- contexts use only decoded data: leaf size, frequency, in-block neighbours, the same coefficient in the left/upper leaves (same size, and mapped into a leaf of another size), the causal activity of GSR7/8, the distance past the last nonzero of the neighbours and of the luma leaf, and **for chroma the same coefficient in the luma leaf (and for Cg in the Co leaf)**: Y, Co and Cg share the partition and the coding order, so it is free side information
- signs mix 6 counters: signs of the same coefficient in the neighbour leaves, in luma/Co, and of the in-block neighbours
- integer arithmetic only, in one header (`gsq_cpp/mix.hpp`) used by both the encoder (`gsimg/ac_native.cpp` `rc9_*`) and the C++ decoder (`gsr.hpp`), so they cannot drift; rate–distortion quantisation uses the live model's bit estimates (λ 0.075)

Design study (`exp_mixcoder.py` / `exp_mixcoder.cpp`, ideal code lengths on GSR8's own levels, 6 tuning pictures × 5 steps, whole-file change):

| | |
|---|---|
| 6 inputs, binarised + mixing | −3.65% |
| learning rate 0.006, counter limit 127 | −4.17% |
| + last-nonzero distance input, APM | −4.48% |
| + context-coded signs | −5.37% |
| + second weight set | −5.50% |
| + neighbour of any size | **−5.56%** |

A fast-adapting duplicate counter gave nothing. The gain is largest for chroma (Cg −10..−30%) and at low rates; real files gain more than the estimate because rate–distortion quantisation works with the better model.

Tuning set (6 Kodak pictures, no base, BD-rate): GSR8 −5.96% vs AVIF / −25.0% vs JPEG XL → **GSRA −12.89% / −30.84%** (RD λ 0.05 −12.48%, 0.06 −12.71%; partition λ 0.015 / 0.05 no better than 0.03).

**All 24 Kodak pictures, real files** (`exp_gsr2.py`, now 8 pictures at a time, AVIF / JPEG XL curves cached):

| Curve | vs AVIF | vs JPEG XL |
|---|---|---|
| no base | **−16.2%** (24/24; GSR8 −9.7%) | **−28.3%** (24/24; GSR8 −22.4%) |
| 1,600-blob base | −5.3% (20/24) | −17.5% (24/24) |
| 8,000-blob base | +9.2% (5/24) | +1.0% (10/24) |
| best base per rate | −15.0% (24/24) | −27.1% (24/24) |

No base: best kodim23 −26.4%, kodim16 −22.0%, kodim09 −21.6%; closest kodim08 −6.4%, kodim05 −7.7%.

**The 8 held-out open pictures** (`exp_gsr_open.py`): no base −13.4% vs AVIF (smaller on 7/8; GSR8 −5.3%) and −29.2% vs JPEG XL (8/8). The poster (`commons_14`) went from +35.6% to +10.3%; the Moon is −44%.

**Against slow AVIF** (`exp_avif_speed.py`, speed 2, 6 tuning pictures): **−1.9%** (GSR8 +6.2%); smaller on 4 of 6 (kodim02 +3.1%, kodim05 +8.4%). Against the default speed 6: −11.0%.

Cost: encode about 1.2× and decode about 2× GSR8's time (Kodak, Python driver: 1.7 s / 0.25 s). Python and C++ decoders are exact on every test file (`test_gsr2.py`, now also covering GSR8); GSR2..GSR8 files still decode.

## GSRB / GSRC: 4×4 transforms (9 December)

The poster (`commons_14`, flat colours, hard edges, lettering) was the one open picture where AVIF still won. GSRB / GSRC are GSR9 / GSRA with **4×4 leaves** added under the 8×8 ones (`resid.SMALL`, on by default). Nothing else changes: same mixing coder, contexts, RD quantisation and deblocking.

- cells are 4 pixels instead of 8; the partition codes a split bit per 32, 16 and 8 node (adaptive bit under level × how many left/upper neighbours are smaller; `gsmix::part_walk`, shared by encoder and decoder)
- 4×4 leaves get their own context classes and mixer weight sets (the 8/16/32 ones are unchanged, so GSR9/GSRA files decode bit for bit as before; checked on the stored Kodak files)
- deblocking runs on the 4-pixel grid where two leaves meet
- `gsimg/ac_native.cpp` `rcB_*`, `gsimg/tree.py` (any cell size), `gsq_cpp/gsr.hpp`, `gsq_view` reads GSR2..GSRC

**Estimate first** (`exp_small.py`, ideal code lengths, no base): 4×4 DCT −10.7% on the poster, −1.3 to −3.5% on photos; *transform skip* (pixels coded directly at 4×4 / 8×8) +0.3%, so it was not built.

**Real files, no base** (`exp_small_real.py`, BD-rate of GSRC against GSRA):

| | 4×4 vs 8×8-and-up |
|---|---|
| 6 Kodak tuning pictures | −0.19% (kodim20 −1.5%, kodim23 +0.7%) |
| 8 open pictures | **−1.40%** (poster −7.4%, commons_07 −2.4%, commons_00 −2.0%) |

Partition λ 0.06 is the same and 0.1 is worse, so it stays at 0.03. Choosing GSRA or GSRC per file was also checked: even the best of both curves scored −0.15% / −1.34%, no better than always using 4×4. That is the envelope dent seen before.

**All 24 Kodak pictures** (`exp_gsr2.py`): no base **−16.6%** vs AVIF (GSRA −16.2%) and −28.6% vs JPEG XL, smaller than both on 24/24. With a 1,600-blob base the result is −5.8%, with 8,000 blobs +8.7%.

**8 open pictures** (`exp_gsr_open.py`): no base **−15.0%** vs AVIF (GSRA −13.4%), smaller on **8/8**, and −30.4% vs JPEG XL. **The poster is now −0.3% vs AVIF** (no base; it was +8.3% with GSRA alone and +35.6% with GSR6). The best-base envelope reads +1.1% because of the envelope dent.

**Against slow AVIF** (speed 2, 6 tuning pictures): **−2.3%** (GSRA −1.9%).

Cost: encoding takes about 1.2× as long (kodim05 2.2 s vs 1.8 s). Decoding takes the same time (C++ 219 ms vs 217 ms).

**Python and C++ now decode exactly the same pixels.** At step 30 the C++ viewer differed by up to 11 levels on 3 pixels at a block corner. GCC had fused the multiply-adds of the inverse DCT and the deblocking filter, which flipped a filter decision. `gsr.hpp` is now compiled with `fp-contract=off` (the blob renderer is not affected, so bases are unchanged). `tree._idct` sums in the C++ order, and the DCT tables match bit for bit. `test_gsr2.py` now requires a difference of 0, and every format passes.

## GSP1: a colour-index coder for screenshots (9 December)

Screenshots were the weak spot. On the synthetic UI and chart screenshots, both our coders were 2–4× AVIF's size: the blob file (with symbols and boxes) and GSRC (`exp_screens.py`: +119% to +314% vs AVIF). Yet lossless WebP stores chart and ui in 2.8–3.8 KB, about what AVIF needs at 44 dB. 95–98% of their 8×8 blocks have 4 colours or fewer. An estimate with ideal code lengths (`exp_palette.py`) put a plain index-map coder at −41% vs AVIF on chart and −29% on ui, so I built one.

**GSP1** (`gsq_cpp/pal.hpp`, shared by the encoder in `gsimg/ac_native.cpp` `pal_put` and by `gsq_view`; Python wrapper `gsimg/pal.py`). Each pixel, in raster order, is one of:

- **a repeat of a neighbour:** the distinct colours of W, N, NE, NW, WW, NN, asked in that order ("is it this one?")
- **a colour seen before:** its index in first-appearance order, binary, most significant bit first
- **a new colour:** G, R−G, B−G as differences from the left pixel

Every yes/no is mixed from adaptive counters with the GSR9+ mixer (`gsmix::Model`). The contexts are:

- the equality pattern of the four neighbours
- their colour ids
- how each neighbour was itself coded (repeat k / seen / new)
- run lengths
- the colour being asked about

There is no palette header: colours enter the list when they first appear.

**Lossy** (encoder only): per pixel, the option with the least squared RGB error + λ·bits. The bits are estimated from the live model without updating it. The options are each neighbour colour, the nearest seen colour, and the exact colour. A first version snapped to anything within a fixed error tolerance instead; it scored doc −37% and ui −41% vs AVIF, but several of its lossy files were bigger than the lossless one.

**Results** (`exp_gsp.py`, real files; BD-rate over the lossy curve, the lossless point left out):

| | vs AVIF | vs JPEG XL | vs GSRC | lossless: GSP1 | PNG | WebP m6 | JXL e9 |
|---|---|---|---|---|---|---|---|
| doc | **−57.0%** | −55.5% | −90.1% | **4,177** | 17,610 | 6,696 | 5,278 |
| chart | **−59.9%** | −90.8% | −89.9% | **1,815** | 6,652 | 2,830 | 3,383 |
| ui | **−41.6%** | −80.5% | −79.0% | **3,414** | 9,237 | 3,698 | 4,961 |
| ui2 (gradients) | **−31.3%** | −80.2% | −71.4% | **6,449** | 11,755 | 7,548 | 11,371 |

The wrong tool for photos: kodim05 +86%, kodim23 +176% vs AVIF; the scanned poster +5%.

Python and C++ decode exactly the same pixels (`test_gsp.py`: lossless equals the input; lossy; odd sizes; a render). Encoding takes 0.2–0.5 s and decoding a few ms per 512×320 screenshot.

Caveats:

- the four screenshots are synthetic (`make_tests.py`, drawn with Pillow); real screenshots, with ClearType text and photos inside, are untested
- GSP1 stores pixels, not shapes; the blob file is still the one that draws at any size
- the right coder has to be chosen per picture; nothing chooses yet

Next: real screenshots, an automatic choice (or GSP1 areas inside GSRC, like AV1's palette blocks), and a lossy path that plans ahead. The per-pixel choice is greedy, so at high quality a lossy file can still be bigger than the lossless one (doc at λ 2).

## Real screenshots, a match model and one encoder for every picture (9 December, evening)

**Real renderers.** The four test screenshots were drawn with Pillow (`make_tests.py`). `make_screens.py` now draws 8 more with real renderers, from text and numbers in the script and one public-domain NASA photo, never from anyone's screen. They go in `testimgs/real/`:

- Qt 6 widgets in the Fusion style with Windows system fonts (Segoe UI, Consolas), light theme at 1×: a settings dialog, a table, a code view (Pygments colours), an HTML document, and a dashboard with a photo
- matplotlib (Agg): line chart, bars + scatter, heat map

GSP1 there (`exp_gsp_real.py`): −49.2% vs AVIF on average (smaller on 7/8) and −71% vs JPEG XL; GSRC alone is +60% vs AVIF. Lossless, GSP1 beat the better of WebP and JPEG XL on only 4/8. WebP won the table and the settings dialog, most likely with its long-range copies.

**GSP2: a match model** (`gsq_cpp/pal.hpp`, `ver 2`; GSP1 files still decode). A hash of the 10 nearest decoded colour ids (else of 4) remembers where that neighbourhood last appeared. The colour that followed it is offered as one more candidate. Whether a candidate is that colour, and how long the match has held, becomes a context. Repeated glyphs, rows and icons get cheap.

| Lossless | GSP1 | GSP2 |
|---|---|---|
| mean over 12 screenshots | | **−10.4%** |
| doc / qt_doc / qt_table / qt_code | 4,177 / 16,992 / 23,056 / 6,841 | 3,117 / 13,434 / 18,770 / 5,845 |
| vs the better of WebP and JPEG XL (8 real) | 0.93×, smaller on 4/8 | **0.85×, smaller on 7/8** |

Lossy GSP2 vs AVIF: real renderers **−53.7%** (7/8), synthetic doc −77.6%, chart −62.7%, ui −48.5%, ui2 −38.2%. matplotlib charts gain little (−1 to −3% lossless) because anti-aliased lines make many one-off colours.

**GSH1: one encoder for every picture** (`gsimg/hybrid.py`, `exp_auto.py`). 16×16 tiles marked "photo" go to GSRC; the rest go to GSP2, which treats them as outside the picture.

- GSRC sees the picture with the other pixels set to grey. Grey 32×32 areas are free; areas that are only partly photo are inpainted, so tile edges stay smooth.
- The mask costs 1 bit per tile, or 1 byte when it is all or nothing.
- GSP's λ = 0.015 · step², so one step sets both parts.

Which tiles are photo:

- *at least 128 colours* (first rule): the dashboard went from +9% to −33% vs AVIF, but smooth photo areas, sky and dark sky, went to GSP (Kodak +41% vs AVIF)
- *under 50% of pixels repeat their left or upper colour exactly*: screenshot tiles sit at 0.75–1.0 and photo tiles at 0.0–0.3. No single threshold suits everything (dashboard −33% at 0.5 but −12% at 0.7; kodim23 −20% at 0.5, −25% at 0.7)
- so `encode_auto` tries four masks per step (0.5, 0.7, all, none) and keeps the one with the least SSE + 0.12 · step² · bits (c 0.04 broke kodim20, 0.4 lost on the poster)

**Results, real files, 18 pictures, BD-rate vs AVIF** (GSH1 is smaller than AVIF on **18/18**):

| Set | GSH1 | GSP2 alone | GSRC alone |
|---|---|---|---|
| 4 synthetic screenshots | **−65.3%** | −57% | +185% |
| 8 real-renderer screenshots | **−65.8%** | −53.7% (dashboard +8.8%) | +60% |
| dashboard with a photo | **−32.8%** | +8.8% | +9.1% |
| 3 Kodak photos | **−19.0%** | +122% | −16.6% |
| poster / tiles / Moon | **−9.3% / −9.9% / −44.3%** | +6.0% / +3.0% / +210% | −0.3% / −6.7% / −44.9% |

Like-for-like curves of GSH1 against the coder it mostly uses:

- pure screenshots: 0–3% worse than GSP2 alone (header, and a λ chosen by the hybrid)
- Kodak: 7–18% better than GSRC alone, because some flat tiles, such as white overexposed parts, go to GSP2

GSH1's vs-AVIF numbers on screenshots are better than GSP2's mainly because its λ mapping reaches higher qualities, which changes the BD range.

Python and C++ decode exactly the same pixels for GSP1, GSP2 and GSH1 (`test_gsp.py`: mask none / some / all, odd sizes). Encoding tries up to 4 masks, so it takes about 4× as long.

Next: choose per 32×32 area instead of per picture; ClearType screenshots and browser pages; non-greedy lossy GSP.

## Browser pages, ClearType, GSP3 and four ideas that did not pay (9 December, night)

**More real screenshots** (`make_screens.py web` / `cleartype`):

- 4 Chromium pages rendered by QtWebEngine from local HTML: an article, a card dashboard with CSS gradients, shadows and rounded corners, a form, a code listing. 13–16% of their pixels carry colour fringes.
- 2 ClearType-style screens: Qt text drawn 3× wide and filtered [1 2 3 2 1]/9 onto the R, G, B subpixels. They have 3–7× more colours than the grey-antialiased versions.

GSP2 on these 6: −62.7% vs AVIF (6/6) and −75% vs JPEG XL. Lossless, 0.84× the better of WebP and JPEG XL. The one encoder, GSH1: web −63% (3/3; `web_code` has no AVIF overlap because even GSH1's smallest file is above AVIF's best quality), ClearType −80% (2/2).

**Where the lossless bits go:** new colours (first appearances) are 0.3–1.1% of the pixels but carry **30–73% of the bits**, at 22–34 bits each.

**GSP3** (`pal.hpp` ver 3) predicts a new colour better:

- per channel, MED of W, N, NW (as in LOCO-I), with the local gradient as a context (−3.6% alone)
- or as a **blend** A + α/16·(B − A) of a pair among the first 4 distinct neighbour colours. Anti-aliased edges are such blends. The pair (unary) and α (5 bits) are coded with the mixer, and the encoder takes MED or the best blend, whichever the model codes in fewer bits. An offline estimate gave 4–6 bits saved per new colour.

Lossless GSP3 vs GSP2: **−7.8% on average** (ui2 −27%, matplotlib bars/scatter −18%, ui −13%, ClearType doc −13%, table/settings −10%). Against the better of WebP (method 6) and JPEG XL (effort 9) on the 14 real-renderer screenshots: **0.784×**, smaller on 12/14. The two losses: the dashboard with a photo (+4%) and the web form (+1.5%).

**GSP3 loses when lossy** (+2 to +4% vs GSP2, BD-rate). Cheaper new colours make the greedy per-pixel choice add more of them, and a longer colour list costs later pixels. So **lossless files are GSP3 and lossy files GSP2** (`pal.encode` picks by λ; both decode everywhere).

**Tried and dropped:**

| Idea | Result |
|---|---|
| per-tile coder choice by measured cost (bits counted inside both coders; `exp_area.py`) | no gain: dashboard −32.6% vs −32.8%, kodim20 −13.4% vs −21.6%; one more candidate at a fixed step can land off the hull |
| lossy look-ahead bias β on the bits of "seen" / "new" options (GSP2) | +0.7 to +1.1% worse on average |
| lossy GSP3: a new colour equal to its prediction (blend or MED, residual 0) | +10.4% worse: every anti-aliased pixel became a new list entry |
| lossy GSP3: flat penalty κ on new colours | κ 8 +0.8%, 16 +4.2%, 24 +5.8% vs GSP2: noisy, never better |

**Final numbers with the shipped defaults** (`exp_gsp.py`, `exp_gsp_real.py`, `exp_auto.py`):

- GSH1 is smaller than AVIF on **every one of the 23 pictures with a quality range to compare** (synthetic −65%, Qt/matplotlib −66%, Chromium −63%, ClearType −80%, Kodak −19%, open −21%)
- lossless GSP3 is 0.78× the best of WebP and JPEG XL

All Python/C++ round trips are exact (`test_gsp.py`: GSP1, GSP2, GSP3, GSH1; `test_gsr2.py`).

Open question: why GSP3 loses when lossy, and a lossy choice that sees what a new list entry costs later.
