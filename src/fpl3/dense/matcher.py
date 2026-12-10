"""Dense CNN's description of a print and its comparison (F7), in the fingerprint-level3-gpu environment.

A print is described at every point of an 8 px grid inside it (16 px blocks whose gray levels spread by more than 12):
each point's 64 x 64 window of the native 1000 ppi image, turned along the local ridges, goes through the network. A
comparison takes the probe's points of the 16 px grid and all of the reference's points: mutual nearest descriptors
whose distance is below RATIO times that of the nearest reference point at least 24 px away from the first (two
neighbouring grid points look alike), then the inliers of one similarity transform as in the checked SIFT (RANSAC at 20
px, scale 0.8 to 1.25). The score is the number of inliers.

The native template is the grid points and their descriptors (float16), as an NPZ (`template_bytes`).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch

from . import geometry
from .network import (
    DEVICE,
    DenseDescriptor,
    ridge_orientation,
    sample,
    standardise,
    windows,
)

STEP = 8
RATIO, AWAY, TOP = 0.8, 24.0, 16
CHUNK = 2048


class DenseMatcher:
    def __init__(self, model: Path | str) -> None:
        self.net = DenseDescriptor().to(DEVICE)
        self.net.load_state_dict(torch.load(model, map_location=DEVICE, weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def describe(self, image: np.ndarray) -> dict:
        """The grid points (x, y), which of them are on the 16 px grid, and their descriptors (on the GPU)."""
        area = geometry.print_area(image)
        h, w = image.shape
        ys, xs = np.mgrid[STEP // 2:h:STEP, STEP // 2:w:STEP]
        xy = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float32)
        xy = xy[geometry.in_area(area, xy)]
        coarse = ((xy[:, 0] - STEP // 2) % (2 * STEP) == 0) & ((xy[:, 1] - STEP // 2) % (2 * STEP) == 0)
        if len(xy) == 0:
            return {"xy": xy, "coarse": coarse, "desc": torch.zeros((0, 128), device=DEVICE, dtype=torch.half)}
        angle, _ = ridge_orientation(image, xy)
        out = []
        for start in range(0, len(xy), CHUNK):
            part = slice(start, start + CHUNK)
            crops, centre = windows([image], np.zeros(len(xy[part]), int), xy[part])
            patches = sample(torch.from_numpy(crops).to(DEVICE).float() / 255, torch.from_numpy(centre).to(DEVICE),
                             torch.from_numpy(angle[part]).to(DEVICE))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                out.append(self.net(standardise(patches)).float().half())
        return {"xy": xy, "coarse": coarse, "desc": torch.cat(out)}

    @torch.no_grad()
    def matches(self, probe: dict, reference: dict) -> tuple[int, np.ndarray]:
        """The score and the counted pairs of points (x1, y1, x2, y2: probe, then reference)."""
        none = np.zeros((0, 4), np.float32)
        pa = probe["xy"][probe["coarse"]]
        da = probe["desc"][torch.from_numpy(probe["coarse"]).to(probe["desc"].device)].float()
        pb, db = reference["xy"], reference["desc"].float()
        if len(pa) < 3 or len(pb) < TOP:
            return 0, none
        d = torch.cdist(da, db)
        values, order = d.topk(TOP, dim=1, largest=False)
        first = order[:, 0]
        mutual = d.argmin(dim=0)[first] == torch.arange(len(pa), device=d.device)
        xyb = torch.from_numpy(pb).to(d.device)
        far = ((xyb[order] - xyb[first][:, None, :]) ** 2).sum(-1) > AWAY ** 2
        far[:, 0] = False
        second = torch.where(far.any(dim=1), values.gather(1, far.float().argmax(dim=1, keepdim=True)).squeeze(1),
                             values[:, -1])
        keep = (mutual & (values[:, 0] < RATIO * second)).cpu().numpy()
        if keep.sum() < 3:
            return 0, none
        src, dst = pa[keep], pb[first.cpu().numpy()[keep]]
        score, _, inlier = geometry.similarity(src, dst)
        if score == 0:
            return 0, none
        return score, np.column_stack((src[inlier], dst[inlier])).astype(np.float32)

    def compare(self, probe: dict, reference: dict) -> int:
        return self.matches(probe, reference)[0]


def template_bytes(described: dict) -> bytes:
    """The native template: grid points (int16 x, y), the 16 px flags and the float16 descriptors, as an NPZ."""
    buffer = io.BytesIO()
    np.savez(buffer, points=described["xy"].astype(np.int16), coarse=described["coarse"],
             descriptors=described["desc"].cpu().numpy().astype(np.float16))
    return buffer.getvalue()


def template_from(data: bytes, device: torch.device = DEVICE) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        points, coarse, descriptors = arrays["points"], arrays["coarse"], arrays["descriptors"]
    if points.ndim != 2 or points.shape[1] != 2 or descriptors.shape != (len(points), 128) or coarse.shape != (len(points),):
        raise ValueError("invalid Dense CNN template")
    if descriptors.dtype != np.float16 or not np.isfinite(descriptors).all():
        raise ValueError("invalid Dense CNN descriptors")
    return {"xy": points.astype(np.float32), "coarse": coarse.astype(bool),
            "desc": torch.from_numpy(descriptors).to(device)}
