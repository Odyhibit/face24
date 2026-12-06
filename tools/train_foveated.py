"""Fine-tune and compare Face24 128-byte codecs. See docs/FOVEATED.md."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face24.codec128 import load_full
from face24.foveated128 import Foveated128, WarpConfig, feature_mask, load_experiment

DEFAULT_BASELINE = ROOT / "weights/face24_128/best.pt"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_manifest(path):
    """JSONL output_path/path entries, relative to the manifest, or absolute."""
    path = Path(path).resolve()
    paths = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        value = row.get("output_path", row.get("path"))
        if not isinstance(value, str):
            raise ValueError(f"{path}: each row requires output_path or path")
        image = Path(value)
        image = (path.parent / image).resolve() if not image.is_absolute() else image.resolve()
        if not image.is_file():
            raise ValueError(f"Image not found: {image}")
        paths.append(image)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError(f"{path}: manifest must be nonempty with no repeated paths")
    return paths


def check_splits(splits):
    # Content hashes also catch copies under different filenames across splits.
    owners = {}
    for name, paths in splits.items():
        for path in paths:
            key = digest(path)
            if key in owners and owners[key] != name:
                raise ValueError(f"Image content overlaps {name} and {owners[key]}: {path}")
            owners[key] = name


class Faces(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            if image.size != (64, 80):
                raise ValueError(f"Expected already aligned 64x80 image: {self.paths[index]}")
            pixels = np.array(image.convert("L"), dtype=np.float32) / 255
        return torch.from_numpy(pixels)[None]


def loader(paths, batch_size, workers=0, shuffle=False, seed=0):
    return DataLoader(Faces(paths), batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed), pin_memory=False)


def reconstruction_loss(prediction, target, mask, region_weight):
    error = (prediction - target).abs()
    # Same original-coordinate objective for both training arms.
    return error.mean() + region_weight * (error * mask).sum() / (mask.sum() * len(target))


def ssim(prediction, target):
    """Per-image SSIM: 11x11 Gaussian, sigma=1.5, valid windows, range 1."""
    t = torch.arange(11, device=target.device, dtype=target.dtype) - 5
    g = torch.exp(-t.square() / (2 * 1.5 ** 2))
    g /= g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]
    conv = lambda value: F.conv2d(value, kernel)
    ux, uy = conv(prediction), conv(target)
    vx = (conv(prediction.square()) - ux.square()).clamp_min(0)
    vy = (conv(target.square()) - uy.square()).clamp_min(0)
    cov = conv(prediction * target) - ux * uy
    score = ((2 * ux * uy + .01 ** 2) * (2 * cov + .03 ** 2)
             / ((ux.square() + uy.square() + .01 ** 2) * (vx + vy + .03 ** 2)))
    return score.mean((1, 2, 3))


@torch.inference_mode()
def validation(model, batches, device, mask, region_weight):
    model.eval()
    total, count = 0., 0
    for target in batches:
        target = target.to(device)
        prediction = model(target)[0]
        total += reconstruction_loss(prediction, target, mask, region_weight).item() * len(target)
        count += len(target)
    return total / count


def checkpoint(model, optimizer, epoch, best_loss, run, arm):
    return {"format": "face24-foveated128-experiment-v1", "warp": asdict(model.warp.config),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
            "best_validation_loss": best_loss, "run": run, "arm": arm, "payload_bytes": 128}


def save_checkpoint(bundle, path):
    temporary = path.with_suffix(".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)


def train_arm(arm, config, args, run, splits, device):
    directory = args.out / arm
    directory.mkdir(exist_ok=True)
    seed_all(args.seed)
    codec, _ = load_full(args.baseline)
    model = Foveated128(codec, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start, best = 1, float("inf")
    if args.resume:
        model, saved = load_experiment(directory / "last.pt", device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["epoch"] + 1, saved["best_validation_loss"]
    mask = feature_mask(WarpConfig(**run["warp"])).to(device)
    val_batches = loader(splits["validation"], args.batch_size, args.workers)
    for epoch in range(start, args.epochs + 1):
        seed_all(args.seed + epoch)
        model.train()
        total, count = 0., 0
        for target in loader(splits["train"], args.batch_size, args.workers, True, args.seed + epoch):
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction, _, codebook, commitment = model(target)
            loss = (reconstruction_loss(prediction, target, mask, args.region_weight)
                    + codebook + args.commitment_weight * commitment)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss in {arm}, epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(target)
            count += len(target)
        score = validation(model, val_batches, device, mask, args.region_weight)
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite validation score")
        improved = score < best
        best = min(best, score)
        bundle = checkpoint(model, optimizer, epoch, best, run, arm)
        if improved:
            save_checkpoint(bundle, directory / "best.pt")
        save_checkpoint(bundle, directory / "last.pt")
        record = {"arm": arm, "epoch": epoch, "training_loss": total / count,
                  "validation_reconstruction_loss": score, "best_validation_loss": best}
        with (directory / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()


def summarize_comparison(candidate, reference, seed):
    result = {}
    for metric in ("psnr_db", "feature_psnr_db", "periphery_psnr_db", "ssim"):
        delta = candidate[metric] - reference[metric]
        rng = np.random.default_rng(seed)
        # Bounded memory even for large test sets.
        means = [float(delta[rng.integers(0, len(delta), len(delta))].mean()) for _ in range(1000)]
        result[metric] = {"mean_delta": float(delta.mean()),
                          "paired_bootstrap_95pct_ci": np.percentile(means, [2.5, 97.5]).tolist(),
                          "fraction_better": float((delta > 0).mean())}
    return result


@torch.inference_mode()
def evaluate(args, device):
    run = json.loads((args.out / "run.json").read_text())
    if digest(args.baseline) != run["baseline_sha256"]:
        raise ValueError("Baseline checkpoint differs from the training run")
    paths = read_manifest(args.test_manifest)
    if digest(args.test_manifest) != run["manifests"]["test"]["sha256"]:
        raise ValueError("Test manifest differs from the reserved test split")
    # Verify data content, too: a manifest can stay unchanged while images change.
    if image_fingerprint(paths) != run["manifests"]["test"]["images_sha256"]:
        raise ValueError("Test image content has changed")
    mask = feature_mask(WarpConfig(**run["warp"])).to(device)
    results, previews, checkpoints = {}, {}, {}
    for name in ("original", "control", "foveated"):
        if name == "original":
            codec, _ = load_full(args.baseline)
            model = Foveated128(codec, WarpConfig(strength=0)).to(device).eval()
            checkpoints[name] = {"sha256": digest(args.baseline)}
        else:
            path = args.out / name / "best.pt"
            model, saved = load_experiment(path, device)
            if saved["run"] != run:
                raise ValueError(f"{name} checkpoint belongs to a different experiment")
            checkpoints[name] = {"sha256": digest(path), "epoch": saved["epoch"]}
        collected = {key: [] for key in ("mse", "mae", "feature_mse", "periphery_mse", "ssim")}
        pictures = []
        for target in loader(paths, args.batch_size, args.workers):
            target = target.to(device)
            prediction, indices, _, _ = model(target)
            if tuple(indices.shape[1:]) != (16, 8):
                raise RuntimeError("Experiment no longer has a 128-byte payload")
            error = (prediction - target).square()
            values = {"mse": error.mean((1, 2, 3)),
                      "mae": (prediction - target).abs().mean((1, 2, 3)),
                      "feature_mse": (error * mask).sum((1, 2, 3)) / mask.sum(),
                      "periphery_mse": (error * (1 - mask)).sum((1, 2, 3)) / (1 - mask).sum(),
                      "ssim": ssim(prediction, target)}
            for key, value in values.items():
                collected[key].extend(value.cpu().tolist())
            if len(pictures) < 12:
                pictures.extend(prediction[:12-len(pictures), 0].cpu().numpy())
        # Exercise the actual byte serialization/lookup/inverse-warp path.
        first = Faces(paths)[0][None].to(device)
        payload = model.encode(first)
        if len(payload) != 128 or not torch.allclose(model.decode(payload), model(first)[0], atol=1e-6):
            raise RuntimeError("128-byte encode/decode roundtrip failed")
        stats = {key: np.array(value) for key, value in collected.items()}
        for key, source in [("psnr_db", "mse"), ("feature_psnr_db", "feature_mse"),
                            ("periphery_psnr_db", "periphery_mse")]:
            stats[key] = -10 * np.log10(np.maximum(stats[source], 1e-12))
        results[name], previews[name] = stats, pictures
        del model
    report = {"images": len(paths), "payload_bytes": 128, "checkpoints": checkpoints,
              "mean_per_image_metrics": {name: {k: float(v.mean()) for k, v in stats.items()}
                                         for name, stats in results.items()},
              "paired_comparisons": {
                  f"foveated_minus_{name}": summarize_comparison(results["foveated"], results[name], run["seed"])
                  for name in ("original", "control")},
              "notes": ["Positive PSNR/SSIM deltas favor foveation; lower MSE/MAE is better.",
                        "Intervals bootstrap images, not identities; correlated identities weaken inference.",
                        "This experiment does not reproduce the original perceptual/identity training losses."]}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "per_image.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        keys = list(results["original"])
        writer.writerow(["path", "model"] + keys)
        for i, path in enumerate(paths):
            for name, stats in results.items():
                writer.writerow([str(path), name] + [stats[k][i] for k in keys])
    save_preview(paths, previews, args.out / "comparison.png")
    print(json.dumps(report, indent=2), flush=True)
    return report


def save_preview(paths, previews, destination):
    columns = ["target", "original", "control", "foveated"]
    canvas = Image.new("RGB", (4 * 160, 24 + len(previews["original"]) * 200), "white")
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(columns):
        draw.text((col * 160 + 8, 6), name, fill="black")
        for i in range(len(previews["original"])):
            if name == "target":
                with Image.open(paths[i]) as source:
                    image = source.convert("L")
            else:
                image = Image.fromarray(np.rint(np.clip(previews[name][i], 0, 1) * 255).astype(np.uint8))
            canvas.paste(image.resize((160, 200), Image.Resampling.NEAREST), (col * 160, 24 + i * 200))
    canvas.save(destination)


def image_fingerprint(paths):
    return hashlib.sha256("\n".join(digest(path) for path in paths).encode()).hexdigest()


def train(args, device):
    splits = {name: read_manifest(getattr(args, f"{name}_manifest"))
              for name in ("train", "validation", "test")}
    check_splits(splits)
    warp = WarpConfig(strength=args.strength)
    run = {"format": "face24-foveated128-run-v1", "baseline_sha256": digest(args.baseline),
           "warp": asdict(warp), "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
           "region_weight": args.region_weight, "commitment_weight": args.commitment_weight,
           "torch_version": str(torch.__version__),
           "manifests": {name: {"path": str(getattr(args, f"{name}_manifest").resolve()),
                                "sha256": digest(getattr(args, f"{name}_manifest")),
                                "images_sha256": image_fingerprint(paths), "count": len(paths)}
                         for name, paths in splits.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    run_path = args.out / "run.json"
    if args.resume:
        if json.loads(run_path.read_text()) != run:
            raise ValueError("Resume requires the same baseline, data, warp and training settings")
    else:
        if any(args.out.iterdir()):
            raise ValueError("Output directory must be empty for a new run; use --resume for an existing run")
        run_path.write_text(json.dumps(run, indent=2) + "\n")
    # Finishing control first permits resuming an interruption during either arm.
    for arm, config in [("control", WarpConfig(strength=0)), ("foveated", warp)]:
        arm_args = copy.copy(args)
        arm_args.resume = args.resume and (args.out / arm / "last.pt").exists()
        train_arm(arm, config, arm_args, run, splits, device)
    evaluate(args, device)


def smoke_test(args, device):
    """Synthetic data verifies plumbing only; never evidence of face quality."""
    data = args.out / "synthetic_data"
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Smoke-test output directory must be empty")
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(27)
    for split in ("train", "validation", "test"):
        rows = []
        for i in range(2):
            name = f"{split}_{i}.png"
            pixels = rng.integers(0, 256, (80, 64), dtype=np.uint8)
            Image.fromarray(pixels).save(data / name)
            rows.append(json.dumps({"output_path": name}))
        manifest = data / f"{split}.jsonl"
        manifest.write_text("\n".join(rows) + "\n")
        setattr(args, f"{split}_manifest", manifest)
    args.out = args.out / "run"
    args.epochs, args.batch_size, args.workers, args.resume = 1, 2, 0, False
    train(args, device)
    print("SMOKE TEST ONLY: synthetic noise, not a quality experiment.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "smoke-test"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    for name in ("train", "validation", "test"):
        parser.add_argument(f"--{name}-manifest", type=Path)
    parser.add_argument("--epochs", type=int, default=30, help="Total epochs per training arm, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--strength", type=float, default=1.5)
    parser.add_argument("--region-weight", type=float, default=1.)
    parser.add_argument("--commitment-weight", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) <= 0 or args.workers < 0:
        parser.error("epochs, batch-size and threads must be positive; workers must be nonnegative")
    if not np.isfinite([args.lr, args.region_weight, args.commitment_weight]).all() or args.lr <= 0 or min(args.region_weight, args.commitment_weight) < 0:
        parser.error("lr must be finite and positive; loss weights must be finite and nonnegative")
    required = ("train", "validation", "test") if args.command == "train" else ("test",)
    if args.command != "smoke-test" and any(getattr(args, f"{name}_manifest") is None for name in required):
        parser.error("Supply " + ", ".join(f"--{name}-manifest" for name in required))
    torch.set_num_threads(args.threads)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    {"train": train, "evaluate": evaluate, "smoke-test": smoke_test}[args.command](args, device)


if __name__ == "__main__":
    main()
