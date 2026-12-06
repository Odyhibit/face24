# Foveated 128-byte experiment

This experiment fine-tunes the existing 128-byte checkpoint with a fixed spatial
warp. It leaves the application, deployed weights, and browser models alone.
You need already aligned **64×80 grayscale face crops**, using the current
Face24 alignment (eyes at x=19.5/43.5, y=23). Arbitrary resized portraits are
not interchangeable with aligned training crops.

## Run

Use the existing runtime requirements; no extra training packages are needed.
A CUDA GPU is recommended for real training. CPU works for verification and
small experiments. The script selects CUDA when available, otherwise CPU.

Create separate train, validation, and test JSONL manifests. Each row is:

```json
{"output_path": "/absolute/path/to/aligned_face.png"}
```

`path` is also accepted. Relative image paths resolve against the manifest's
directory. Existing Face24 manifests using `output_path` are supported; relocate
paths if a manifest came from a different machine. Crops must be exactly 64×80;
the loader converts them to grayscale but does not align or resize them.

```bash
python tools/train_foveated.py train \
  --train-manifest /data/manifests/train.jsonl \
  --validation-manifest /data/manifests/validation.jsonl \
  --test-manifest /data/manifests/test.jsonl \
  --out output/foveated128-v1 \
  --epochs 30 --batch-size 16 --lr 1e-5 --strength 1.5
```

Thirty epochs is a starting budget, not a claim that the warped model will
converge in that time. Start with a small training subset to estimate runtime,
then use the full training set and a fresh output directory. Both arms start
from `weights/face24_128/best.pt`; override with `--baseline` if needed.

Use disjoint splits and keep identities separated if identity generalization
is the objective. The script checks cross-split duplicate file content, but
cannot detect shared identities or re-encoded copies of the same photograph.
Never choose warp strengths, loss weights, or epoch budgets using test results;
use validation, then reserve a final test evaluation for the chosen experiment.

## What is trained and compared

| Name | Initialization | Fine-tuning | Warp |
|---|---|---|---|
| original | Current 128-byte checkpoint | None | None |
| control | Same checkpoint | Yes | None (exact identity) |
| foveated | Same checkpoint | Same budget, batches, objective | Fixed smooth map |

Encoder, codebook, and decoder are all trainable in both fine-tuning arms.
The warp itself is fixed. Both arms run the same number of epochs and use the
same per-epoch shuffle seed. Each selects its best checkpoint by validation
reconstruction loss, excluding VQ losses. Test images are not used for selection.

The default training objective is:

```text
whole-image MAE + feature-region MAE + codebook loss + 0.25 × commitment loss
```

`--region-weight` controls the feature MAE coefficient; `--commitment-weight`
controls the commitment coefficient. All reconstruction errors are measured
**after inverse warping, in original image coordinates**. Features are the union
of fixed ellipses: eyes centered at (19.5,23) and (43.5,23), radii (7,5);
nose at (31.5,38), radii (5,8); mouth at (31.5,53), radii (11,5).
These approximate regions are shared by both arms.

The original training pipeline is not included in this repository. This script
does not reproduce its LPIPS or ArcFace losses. The unchanged original and
fine-tuned control are both necessary comparisons: a gain over the original
alone does not establish that warping helped. Inspect faces as well as metrics,
especially for identity/detail loss and peripheral degradation.

## How the warp works

The map integrates a positive sampling-density function independently along
x and y, then normalizes the cumulative maps to the image boundaries. Gaussian
density peaks near the features allocate more samples there. Inverse cumulative
maps sample the encoder input; forward maps sample the decoder output to restore
the original proportions. Bilinear `grid_sample` remains differentiable.

The separable design produces nonuniform rectangular coverage. It also expands
parts of the same rows and columns outside the actual features; it is an initial
controlled experiment, not a fully localized two-dimensional allocation. Larger
`--strength` means greater central allocation. Default 1.5; allowed range 0–4.
Zero gives an exact identity. Resampling introduces its own losses, particularly
in compressed peripheral areas; warp followed by inverse warp is not lossless
for sampled images. There is no explicit antialiasing filter in this version.

The latent grid remains **16×8, one unsigned byte per cell**. No warp parameters
are transmitted. The decoder must already have the matching experimental
checkpoint and warp configuration. These payloads must not be decoded with the
existing deployed model, even though they also contain 128 bytes. Experiment
checkpoints use a separate format and are not installed into the application.

## Outputs and interpreting the comparison

- `run.json`: configuration, seed, PyTorch version, baseline and data hashes.
- `control/` and `foveated/`: `best.pt`, `last.pt` (including optimizer state),
  and one training/validation record per epoch in `history.jsonl`.
- `report.json`: whole-image, feature-region, and peripheral PSNR/MSE; MAE;
  whole-image SSIM; paired comparisons against both original and control.
- `per_image.csv`: scores for every image and model.
- `comparison.png`: first 12 test images, target/original/control/foveated.

PSNR is averaged per image; it is not PSNR of the pooled MSE. SSIM uses 11×11
Gaussian valid windows with sigma 1.5 and range 1. Paired deltas include a
1,000-resample image bootstrap interval. These intervals do not account for
shared identities or variation between training seeds. Repeat promising runs
with different seeds before drawing strong conclusions.

A useful result improves facial features against **both** comparisons without
unacceptable loss elsewhere. Check peripheral scores and the previews, and
visually inspect more than the first 12 images before expanding to other codecs.

To resume, repeat the training command with `--resume`. `--epochs` is the total
target per arm, so increasing it extends the run. Data and training settings must
match the saved run. Last checkpoints save optimizer state; shuffles are seeded
per epoch. Resumption restarts an interrupted epoch from its beginning. GPU
operations may still introduce numerical nondeterminism.

To rerun evaluation without training:

```bash
python tools/train_foveated.py evaluate \
  --out output/foveated128-v1 \
  --test-manifest /data/manifests/test.jsonl
```

Evaluation verifies the reserved test manifest/image hashes and baseline hash,
and checks actual 128-byte serialization/decoding for each model. It does not
replace test data with another split.

## Verification without a face dataset

```bash
python tools/train_foveated.py smoke-test --out output/foveated128-smoke
python -m pytest -q tests/test_foveated128.py
```

The smoke test trains both arms for one epoch on synthetic noise, reloads their
checkpoints, and generates all evaluation outputs. It tests the pipeline only;
its scores say nothing about face reconstruction quality. Use a new directory
for each smoke test. New training runs also require an empty output directory.
