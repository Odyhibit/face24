"""Experimental 128-byte codec with a fixed, invertible foveated coordinate map.

The smooth separable map allocates more samples to the aligned facial features.
It is shared by encoder and decoder; no coordinates are sent in the payload.
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec128 import Face24VQVAE128, decode_indices, serialize_indices


@dataclass(frozen=True)
class WarpConfig:
    strength: float = 1.5
    # Pixel coordinates in the existing aligned 64x80 image (eyes at y=23).
    eye_y: float = 23.0
    nose_y: float = 38.0
    mouth_y: float = 53.0

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Warp parameters must be finite")
        if not 0 <= self.strength <= 4:
            raise ValueError("Warp strength must be between 0 and 4")
        if not 0 < self.eye_y < self.nose_y < self.mouth_y < 79:
            raise ValueError("Expected ordered eye/nose/mouth coordinates inside the image")


def _axis_map(size, peaks, strength):
    """Return original->warped and warped->original normalized coordinates."""
    x = np.linspace(0, size - 1, 4097)
    density = np.ones_like(x)
    for center, sigma, weight in peaks:
        density += strength * weight * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    cdf = np.r_[0, np.cumsum((density[1:] + density[:-1]) / 2)]
    cdf /= cdf[-1]
    u = np.linspace(0, 1, size)
    forward = np.interp(u * (size - 1), x, cdf) * 2 - 1
    inverse = np.interp(u, cdf, x) / (size - 1) * 2 - 1
    return forward.astype(np.float32), inverse.astype(np.float32)


class FaceWarp(nn.Module):
    def __init__(self, config=WarpConfig()):
        super().__init__()
        self.config = config
        fx, ix = _axis_map(64, [(19.5, 6, 1), (43.5, 6, 1), (31.5, 7, .5)], config.strength)
        fy, iy = _axis_map(80, [(config.eye_y, 5, 1), (config.nose_y, 6, .7),
                              (config.mouth_y, 5, 1)], config.strength)
        for name, xs, ys in [("warp_grid", ix, iy), ("unwarp_grid", fx, fy)]:
            xx, yy = np.meshgrid(xs, ys)
            self.register_buffer(name, torch.from_numpy(np.stack((xx, yy), -1))[None], persistent=False)

    def _sample(self, image, grid):
        if image.ndim != 4 or tuple(image.shape[1:]) != (1, 80, 64):
            raise ValueError("Expected N x 1 x 80 x 64 images")
        if self.config.strength == 0:
            return image
        return F.grid_sample(image, grid.expand(image.shape[0], -1, -1, -1),
                             mode="bilinear", padding_mode="border", align_corners=True)

    def warp(self, image):
        return self._sample(image, self.warp_grid)

    def unwarp(self, image):
        return self._sample(image, self.unwarp_grid)


def feature_mask(config=WarpConfig()):
    """Fixed union of ellipses, in original pixel coordinates, for loss/metrics."""
    y, x = torch.meshgrid(torch.arange(80), torch.arange(64), indexing="ij")
    mask = torch.zeros((80, 64), dtype=torch.bool)
    for cx, cy, rx, ry in [(19.5, config.eye_y, 7, 5), (43.5, config.eye_y, 7, 5),
                           (31.5, config.nose_y, 5, 8), (31.5, config.mouth_y, 11, 5)]:
        mask |= ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
    return mask.float()[None, None]


class Foveated128(nn.Module):
    def __init__(self, codec=None, config=WarpConfig()):
        super().__init__()
        self.codec = codec if codec is not None else Face24VQVAE128()
        self.warp = FaceWarp(config)

    def forward(self, image):
        reconstruction, indices, codebook, commitment = self.codec(self.warp.warp(image))
        return self.warp.unwarp(reconstruction), indices, codebook, commitment

    @torch.inference_mode()
    def encode(self, image):
        if image.shape[0] != 1:
            raise ValueError("Encode one image at a time")
        indices = self.codec.quantizer.indices(self.codec.encoder(self.warp.warp(image)))
        return serialize_indices(indices[0])

    @torch.inference_mode()
    def decode(self, payload):
        indices = decode_indices(payload).to(next(self.parameters()).device)
        embeddings = self.codec.quantizer.embedding(indices).permute(0, 3, 1, 2).contiguous()
        return self.warp.unwarp(self.codec.decoder(embeddings))


def load_experiment(path, device="cpu"):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format") != "face24-foveated128-experiment-v1":
        raise ValueError("Expected a foveated128 experiment checkpoint")
    model = Foveated128(config=WarpConfig(**bundle["warp"]))
    model.load_state_dict(bundle["model"], strict=True)
    return model.to(device).eval(), bundle
