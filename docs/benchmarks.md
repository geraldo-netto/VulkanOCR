# Benchmarks

The headline comparison was rerun on 2026-12-11. The August diagnostic
experiments below retain their original inputs and dates.

## The corpus

`benchmarks/make_corpus.py` renders 5 texts × 11 degradations = 55 images with
exact ground truth: three sizes, three fonts, 5° and 12° skew, blur, noise,
JPEG q30, and a faded scan. Synthetic on purpose — a comparison needs
identical inputs and exact truth for every engine. The enlarged rotation canvas
preserves text at both skew angles.
The default manifest SHA-256 for this run is
`3ef26ed9fa2301b377074abb2947661bb03fae08260d31e8cc915b9bf86bf033`.
Every result row records its image SHA-256, ground-truth lines and observation.
The August 2026 run used clipped 12° images and yielded CER 0.0159 for
VulkanOCR medium and 0.0158 for PaddleOCR. The corrected results below use
all 55 pages. Evidence on hand-transcribed real scans remains separate.
`ground-truth.json` uses corpus schema version 4 and records each case's
script, BCP 47 language, exact line sequence, font source/version/licence,
palette, rendered size, background objects, variant, and relative image path.
Generation checks each font covers its case's characters and fails before
writing an invalid manifest. Use repeatable `--font-root PATH` options to
search local font collections before the documented system paths.
Positive CJK confusables and non-text glyph/background cases carry explicit
`content_label` and `known_false_readings` fields so false-positive policy is
tested without treating legitimate `花` or `回` as noise.
Each case also declares VulkanOCR, PaddleOCR, and Tesseract model/language
selection. Runners warm and dispatch per declared selection and refuse the
whole corpus if any case has no model for that engine; they never substitute a
convenient default silently. Result case ids are checked against the manifest
before the document is written and again before comparison.

`benchmarks/scoring.py` scores a read: CER and WER as total edit distance over
total length (never a mean of per-image rates), whitespace-normalised, NFC,
reading order ignored. It is unit-tested in `tests/test_scoring.py`.

Accuracy policy: reading order is excluded. Detector traversal is not a text
recognition error; line content and within-line character/word order remain
significant. Result documents still preserve engine order for diagnostics.
After NFC and whitespace normalisation (which drops empty lines), CER and WER
independently choose the minimum-cost one-to-one line alignment using character
or word edit distance. When a corpus has zero reference units, the table reports `n/a` for that rate.
An unmatched line costs all its units; duplicate lines
remain distinct. Aggregate denominators are total ground-truth characters or
words, and exact means equality of the normalised line multisets.

```sh
benchmark_root="$(mktemp -d)"
.venv/bin/python benchmarks/make_corpus.py "$benchmark_root/corpus"
.venv/bin/python benchmarks/make_corpus.py --script-samples samples/corpus
.venv/bin/python benchmarks/make_corpus.py --orientation-samples samples/orientation-corpus
.venv/bin/python benchmarks/read_with_vulkanocr.py "$benchmark_root/corpus" v6-medium
.venv/bin/python benchmarks/read_with_vulkanocr.py "$benchmark_root/corpus" v6-medium --precision fp16
.venv/bin/python benchmarks/read_with_tesseract.py "$benchmark_root/corpus" 6
<paddle-venv>/bin/python benchmarks/read_with_paddleocr.py "$benchmark_root/corpus"
.venv/bin/python benchmarks/compare_engines.py "$benchmark_root" "$benchmark_root/corpus"
```

Each runner writes `results-*.json` beside the corpus directory, and the
comparator loads every matching file from that parent. Use a fresh benchmark root.
Comparison checks each image hash and reference text, then recomputes scores
from the observation. Different model selections may share the same inputs.

The Paddle virtualenv installs the `paddle` extra's pins
(`paddleocr>=3.7,<4`, `paddlepaddle>=3.2,<3.3`); the corpus generator needs
the `corpus` extra (Pillow, FontTools and JSON Schema) in the project's own
venv, and the Tesseract runner needs the system `tesseract-ocr` binary. The
README's Install section lists all of it in one place.
The runner also accepts `--precision int8`, but no quantized profile is
catalogued; enabling int8 flags on the current float profiles is not a
validated int8 benchmark and is therefore absent from the published table.
On 3.3.1 the PIR→oneDNN instruction converter fails on a `conv2d` attribute
(`ConvertPirAttribute2RuntimeAttribute not support`), for every PP-OCR graph,
with no flag or blocklist that avoids it — bisected to the op. `--no-mkldnn`
reproduces that crippled configuration; the default is upstream's fair fight.

## Results — all engines, same 55 images, same scorer

| engine | device | CER | WER | exact | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- |
| vulkanocr/v6-medium | RX 6600 XT | 0.0027 | 0.0238 | 46/55 | 108.1 ms | 137.3 ms |
| vulkanocr/v6-medium+fp16 | RX 6600 XT | 0.0027 | 0.0238 | 46/55 | 80.3 ms | 106.2 ms |
| paddleocr 3.7.0 / paddle 3.2.2 / oneDNN | CPU | 0.0037 | 0.0346 | 44/55 | 219.8 ms | 290.2 ms |
| vulkanocr/v6-small | RX 6600 XT | 0.0021 | 0.0195 | 44/55 | 61.6 ms | 88.4 ms |
| vulkanocr/v6-tiny | RX 6600 XT | 0.0048 | 0.0476 | 36/55 | 32.0 ms | 41.1 ms |
| vulkanocr/v5-mobile | RX 6600 XT | 0.0135 | 0.0768 | 34/55 | 55.9 ms | 73.8 ms |
| tesseract 5.3.4 psm6 | CPU | 0.0241 | 0.0812 | 40/55 | 99.5 ms | 111.4 ms |

VulkanOCR medium made 15 character edits across 5,643 reference characters
and 22 word edits across 924 reference words. PaddleOCR made 21 character
edits and 32 word edits. The VulkanOCR tier runs used identical image bytes
and truth with manifests declaring each corresponding profile.

Per-degradation CER, from the same run:

| variant | v6-medium | +fp16 | paddle+oneDNN | tesseract |
| --- | --- | --- | --- | --- |
| blur 5px | 0.000 | 0.000 | 0.000 | 0.000 |
| clean 12px sans | 0.006 | 0.006 | 0.006 | 0.012 |
| clean 16px sans | 0.006 | 0.006 | 0.006 | 0.006 |
| clean 28px mono | 0.002 | 0.002 | 0.004 | 0.002 |
| clean 28px sans | 0.006 | 0.006 | 0.006 | 0.000 |
| clean 28px serif | 0.002 | 0.002 | 0.006 | 0.006 |
| faded 40 % | 0.002 | 0.002 | 0.006 | 0.000 |
| JPEG q30 | 0.006 | 0.006 | 0.004 | 0.000 |
| noise σ25 | 0.000 | 0.000 | 0.002 | 0.000 |
| skew 5° | 0.000 | 0.000 | 0.000 | 0.025 |
| skew 12° | 0.000 | 0.000 | 0.002 | 0.214 |

## CPU cost, dense real page (2026-08-21)

`../samples/sample-applet.png`, 585×770 of 12 px UI text: vulkanocr ~671 ms
wall / ~1.4 s CPU; PaddleOCR + oneDNN ~1.2 s wall / ~12.0 s CPU; with oneDNN
off (the 3.3 regression's configuration) ~9-10 s wall / ~90-100 s CPU.
The compared PaddlePaddle build cannot use this GPU:
`is_compiled_with_cuda()` and `is_compiled_with_rocm()` are both false, and it
has no Vulkan backend.

## That it really is Vulkan

The CLI matches this process's DRM fdinfo engine counters to the selected
device when the driver supplies them; this is preferred proof because it
excludes other processes. `benchmarks/gpu_proof.py` is a narrower,
single-engine diagnostic that totals the benchmark process's DRM counters:
~1.2-1.3 s of `drm-engine-compute` per ~700 ms read and ~721 MiB VRAM held in
the 2026-08-21 run. AMD `gpu_busy_percent` remains an explicitly system-wide
CLI fallback when fdinfo lacks engine counters. With `--all-gpus`, fdinfo sees
the parent process's detection and optional orientation work, not recognition
in child workers.
`benchmarks/vulkan_vs_cpu.py` runs the same models with the Vulkan knob off:
identical output, GPU ~1.2× faster for v6-medium on the current dense-page
rerun. `benchmarks/phase_timings.py`
profiles detection, OpenCV cropping, and recognition in isolation: ~38 ms,
~1 ms, and ~594 ms respectively across 46 sequential recognition calls on the
current dense page. The optional orientation pass used by PP-OCRv6 is excluded
from that script; the full CLI read measured 665 ms median over three warm
passes on 2026-08-25.

## The interpolation experiment (2026-08-21, retained negative)

The earlier run's tie-breaking miss (`subíu`/`fría` for 16 px
`subiu`/`fria`) looked like a preprocessing bug: on that single crop, cubic
or Lanczos
resampling reads it clean where the fused bilinear warp does not. But every
global alternative regresses the corpus — cubic-on-upscale CER 0.0154→0.0159,
Lanczos 0.0165, and rectifying at native size before a separate resize (the
PaddleOCR reference's two-step shape) 0.0165 with an exact image lost. The
model is near-tied on that crop (0.977 vs 0.970 confidence), and any kernel
that flips it flips more elsewhere. The fused bilinear crop stays; fixing one
image at the corpus's expense would be tuning the benchmark, not the engine.

## Multi-GPU: measured, positive — after two measured failures

`benchmarks/multi_gpu.py`. A thread pool over both of this desk's GPUs ran
**4x slower** than one: the ncnn binding holds the GIL through `extract`
(a Python spin stalls the full 225 ms of an iGPU extract), so threads
serialise. Process-per-device fixed the parallelism; the scheduler then had
to price work, because on a 7.5x-asymmetric pair a slow card that *takes* a
crop the fast card would finish sooner hurts the page. The dispatcher grants
a slow device a cheap crop only while its cumulative commitment stays under
the fast side's projected work; prices are seeded by a start-up probe strip
and refined by every finished crop, so an unrepresentative probe cannot
mis-price the pool for its whole life. The current result on RX 6600 XT +
Radeon 610M is **668 → 617 ms (1.08x), text identical**; on near-equal devices
the same policy can split more of the page. On a machine with one hardware
device the pool builds no worker fleet at all — it is the single engine, same
answers, nothing spawned.

## Batching (2026-08-21, retained negative)

Three attempts, all in [`benchmarks/`](../benchmarks): concurrent extractors
(0.9-1.0×, the binding serialises), packing every crop into one strip
(≤1.35×, and it corrupts lines — the encoder mixes across the strip), packing
only narrow crops (inside the noise). The contemporaneous
`dispatch_vs_compute.py` run measured per-call overhead at ~5 ms and wide
crops at ~900 ms/MPix fp32. The threaded runner unpacks the current
`(region, patch)` pairs. Both strip-packing runners and the dispatch experiment
still need that update before rerunning. On the December corpus, v6-tiny
took 32.0 ms per page at the median,
with CER 0.0048. The medium fp32 profile took 108.1 ms with CER 0.0027.
