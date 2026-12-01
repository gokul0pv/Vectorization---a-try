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
