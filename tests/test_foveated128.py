from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from face24.foveated128 import FaceWarp, Foveated128, WarpConfig, feature_mask, load_experiment
from tools.train_foveated import check_splits, read_manifest, ssim


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_warp_is_monotone_spends_more_samples_on_features_and_has_matching_inverse():
    warp = FaceWarp()
    inverse_x = warp.warp_grid[0, 0, :, 0]
    inverse_y = warp.warp_grid[0, :, 0, 1]
    assert torch.all(inverse_x.diff() > 0) and torch.all(inverse_y.diff() > 0)
    assert inverse_x[0] == -1 and inverse_x[-1] == 1
    forward_x = warp.unwarp_grid[0, 0, :, 0]
    # A fixed original-space distance occupies more warped space near an eye.
    assert forward_x[20] - forward_x[19] > forward_x[2] - forward_x[1]
    # Linear coordinate ramps isolate mapping errors from image-frequency losses.
    x = torch.linspace(0, 1, 64)[None, None, None].expand(1, 1, 80, 64)
    y = torch.linspace(0, 1, 80)[None, None, :, None].expand(1, 1, 80, 64)
    for image in (x, y):
        assert (warp.unwarp(warp.warp(image)) - image).abs().max() < .002
    image = torch.rand(1, 1, 80, 64, requires_grad=True)
    warp.unwarp(warp.warp(image)).square().mean().backward()
    assert torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0


def test_zero_strength_control_is_exact_identity():
    image = torch.rand(2, 1, 80, 64)
    warp = FaceWarp(WarpConfig(strength=0))
    assert torch.equal(warp.warp(image), image)
    assert torch.equal(warp.unwarp(image), image)


def test_checkpoint_and_exact_128_byte_decode_roundtrip(tmp_path):
    torch.manual_seed(5)
    model = Foveated128().eval()
    image = torch.rand(1, 1, 80, 64)
    payload = model.encode(image)
    assert len(payload) == 128
    with torch.inference_mode():
        assert torch.allclose(model.decode(payload), model(image)[0], atol=1e-6)
    path = tmp_path / "model.pt"
    torch.save({"format": "face24-foveated128-experiment-v1",
                "warp": asdict(model.warp.config), "model": model.state_dict()}, path)
    restored, _ = load_experiment(path)
    assert torch.equal(restored.decode(payload), model.decode(payload))
    with pytest.raises(ValueError, match="128"):
        restored.decode(bytes(64))


def test_manifest_relative_resolution_and_content_leakage_detection(tmp_path):
    image = tmp_path / "face.png"
    Image.fromarray(np.zeros((80, 64), dtype=np.uint8)).save(image)
    manifest = tmp_path / "faces.jsonl"
    manifest.write_text('{"output_path":"face.png"}\n')
    assert read_manifest(manifest) == [image.resolve()]
    duplicate = tmp_path / "copy.png"
    duplicate.write_bytes(image.read_bytes())
    with pytest.raises(ValueError, match="overlaps"):
        check_splits({"train": [image], "test": [duplicate]})


def test_metrics_and_mask_use_original_coordinates():
    image = torch.rand(2, 1, 80, 64)
    assert torch.allclose(ssim(image, image), torch.ones(2), atol=1e-6)
    assert (ssim(image, 1 - image) < .1).all()
    mask = feature_mask()[0, 0]
    assert mask[23, 20] == 1 and mask[53, 32] == 1 and mask[0, 0] == 0
