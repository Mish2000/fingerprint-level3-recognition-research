"""Dense CNN's description network and its training augmentation (F7), in the fingerprint-level3-gpu environment.

The network has the layout of L2-Net and HardNet (as Pore CNN, with one more stride for a window twice as wide):
seven 3 x 3 convolutions without bias (32, 32, 64, 64, 128, 128 and 128 filters, strides 1, 1, 2, 1, 2, 1 and 2), each
followed by batch normalisation without learned scale and a ReLU, dropout 0.3, an 8 x 8 convolution and batch
normalisation to 128 numbers of unit length. Its input is a 64 x 64 window of the native 1000 ppi image (1.6 mm, about
three ridge periods), turned so that the local ridges run horizontally and standardised to mean 0 and spread 1.
The window's side is a parameter (F8; a power of two from 32): each doubling adds one 128-filter stride, so that the
last convolution always sees 8 x 8; 32 has the six convolutions of Pore CNN's layout, 64 is F7's network unchanged, and
a saved network's side is read from its weights (`window_of`). F8 chose 128 on the validation subjects; the defaults
here stay F7's 64, so that F7's commands still reproduce it. The crop a window is read from is twice its side, which
leaves room for any turn.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .geometry import ridge_orientation  # noqa: F401  (re-exported for the matcher)

PATCH = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def blocks(patch: int = PATCH) -> list[tuple[int, int, int]]:
    """The 3 x 3 convolutions (in, out, stride) for a window of this side."""
    if patch < 32 or patch & (patch - 1):
        raise ValueError("the window's side must be a power of two from 32")
    base = [(1, 32, 1), (32, 32, 1), (32, 64, 2), (64, 64, 1), (64, 128, 2), (128, 128, 1)]
    return base + [(128, 128, 2)] * (patch.bit_length() - 6)


def window_of(state: dict[str, torch.Tensor]) -> int:
    """The window's side a saved network was built for (F8): 32 for six 3 x 3 convolutions, twice for each more."""
    convolutions = sum(key.startswith("features.") and key.endswith(".weight") and value.dim() == 4
                       for key, value in state.items())
    if convolutions < 6:
        raise ValueError("not a Dense CNN network")
    return 32 << (convolutions - 6)


class DenseDescriptor(nn.Module):
    def __init__(self, patch: int = PATCH) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for cin, cout, stride in blocks(patch):
            layers += [nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout, affine=False),
                       nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Conv2d(128, 128, 8, bias=False), nn.BatchNorm2d(128, affine=False))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:  # N x 1 x side x side, standardised per window
        return F.normalize(self.head(self.features(patches)).flatten(1), dim=1)


def windows(images: list[np.ndarray], index: np.ndarray, xy: np.ndarray,
            patch: int = PATCH) -> tuple[np.ndarray, np.ndarray]:
    """Crops of twice the window's side around the points (white outside the image) and each point's place inside
    its crop."""
    crop = 2 * patch
    out = np.full((len(index), crop, crop), 255, np.uint8)
    centre = np.zeros((len(index), 2), np.float32)
    half = crop // 2
    for k, (i, (x, y)) in enumerate(zip(index, xy, strict=True)):
        image = images[int(i)]
        h, w = image.shape
        x0, y0 = int(round(x)) - half, int(round(y)) - half
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + crop, w), min(y0 + crop, h)
        if sx1 > sx0 and sy1 > sy0:
            out[k, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
        centre[k] = (x - x0, y - y0)
    return out, centre


def sample(crops: torch.Tensor, centre: torch.Tensor, angle: torch.Tensor, scale: torch.Tensor | None = None,
           shift: torch.Tensor | None = None, patch: int = PATCH) -> torch.Tensor:
    """Windows of the given side read from the crops along the given angle (the window's x axis follows the ridges),
    with an optional scale per axis and shift (training augmentation)."""
    n, crop = len(crops), crops.shape[-1]
    u = torch.arange(patch, device=crops.device, dtype=torch.float32) - (patch - 1) / 2
    vv, uu = torch.meshgrid(u, u, indexing="ij")
    su = scale[:, 0, None, None] if scale is not None else 1.0
    sv = scale[:, 1, None, None] if scale is not None else 1.0
    cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
    x = centre[:, 0, None, None] + cos * (su * uu) - sin * (sv * vv)
    y = centre[:, 1, None, None] + sin * (su * uu) + cos * (sv * vv)
    if shift is not None:
        x = x + shift[:, 0, None, None]
        y = y + shift[:, 1, None, None]
    grid = torch.stack(((2 * x + 1) / crop - 1, (2 * y + 1) / crop - 1), -1)
    return F.grid_sample(crops.view(n, 1, crop, crop), grid, mode="bilinear", padding_mode="border",
                         align_corners=False)


def standardise(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True)
    return (x - mean) / (std + 1e-3)


def photometric(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """What changes between sittings, on windows of gray levels in [0, 1] with dark ridges: a firmer or a lighter
    press (the ridges widened or narrowed by a 3 x 3 minimum or maximum), dry or moist skin (gamma, contrast,
    brightness), blur, noise, and a covered square of 12 to 24 px."""
    n, patch = len(x), x.shape[-1]
    r = lambda *s: torch.rand(*s, generator=g, device=x.device)  # noqa: E731
    z = lambda *s: torch.randn(*s, generator=g, device=x.device)  # noqa: E731
    pick = r(n)
    firmer = (pick < 0.25)[:, None, None, None]
    lighter = ((pick >= 0.25) & (pick < 0.5))[:, None, None, None]
    x = torch.where(firmer, -F.max_pool2d(-x, 3, 1, 1), x)
    x = torch.where(lighter, F.max_pool2d(x, 3, 1, 1), x)
    x = x.clamp(1e-3, 1) ** torch.exp(0.3 * z(n))[:, None, None, None]
    x = (x - 0.5) * torch.exp(0.25 * z(n))[:, None, None, None] + 0.5 + 0.08 * z(n)[:, None, None, None]
    blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = torch.where((r(n) < 0.3)[:, None, None, None], blurred, x)
    x = x + 0.04 * r(n)[:, None, None, None] * z(*x.shape)
    covered = (r(n) < 0.2)[:, None, None]
    size = (12 + 12 * r(n))[:, None, None]
    cx, cy = (r(n) * (patch - 24))[:, None, None], (r(n) * (patch - 24))[:, None, None]
    coord = torch.arange(patch, device=x.device, dtype=torch.float32)
    inside = ((coord[None, None, :] >= cx) & (coord[None, None, :] < cx + size)
              & (coord[None, :, None] >= cy) & (coord[None, :, None] < cy + size) & covered)
    return torch.where(inside[:, None], x.mean(dim=(1, 2, 3), keepdim=True), x)


def geometric(angle: torch.Tensor, g: torch.Generator, shift_px: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The angle with an error of about 5 degrees and a random half turn, a stretch of about 5 % per axis, and a
    shift of up to `shift_px`."""
    n = len(angle)
    z = torch.randn(n, generator=g, device=angle.device)
    half_turn = (torch.rand(n, generator=g, device=angle.device) < 0.5).float()
    turned = angle + math.radians(5) * z + math.pi * half_turn
    scale = torch.exp(0.05 * torch.randn(n, 2, generator=g, device=angle.device))
    shift = shift_px * (2 * torch.rand(n, 2, generator=g, device=angle.device) - 1)
    return turned, scale, shift


def hardnet_loss(a: torch.Tensor, b: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """HardNet's loss: each pair of corresponding windows closer, by the margin, than the closest window of another
    finger in the batch, in either direction."""
    d = torch.cdist(a, b)
    positive = d.diagonal()
    masked = d + 10 * torch.eye(len(a), device=a.device)
    negative = torch.minimum(masked.min(dim=1).values, masked.min(dim=0).values)
    return F.relu(margin + positive - negative).mean()
