"""The checked SIFT (F6): OpenCV SIFT's features counted by a check of their geometry.

OpenCV SIFT's documented pipeline (docs/algorithms/opencv-sift.md) counts the RANSAC inliers of an unconstrained
homography between ratio-test matches, where many keypoints may match one and a degenerate homography (every match
mapped to a point or a line) still counts. The checked SIFT keeps OpenCV SIFT's keypoints and descriptors and counts
instead: mutual nearest matches that pass the ratio test (0.8), each keypoint used once, and the inliers of one
similarity transform (rotation, translation and one scale) found by RANSAC at 20 px, kept only when its scale suits
two native 1000 ppi impressions of one finger (0.8 to 1.25). On an image, only keypoints inside the print count: 16
px blocks whose gray levels spread by more than 12 (stored features of earlier runs keep every keypoint).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

RATIO, THRESHOLD, ITERATIONS, CONFIDENCE = 0.8, 20.0, 5000, 0.999
MIN_SCALE, MAX_SCALE = 0.8, 1.25
BLOCK, FLAT = 16, 12.0
RANSAC_SEED = 20261207  # cv2's own generator; fixed so that every count can be repeated (R5)
LOCAL_RADIUS, LOCAL_MIN = 60.0, 3
TENSOR_SIGMA = 16.0  # ridge orientation: structure tensor over about one ridge period at 1000 ppi


def print_area(image: np.ndarray) -> np.ndarray:
    """The print's 16 px blocks: those whose gray levels spread by more than 12 (the empty glass is flat)."""
    h, w = image.shape
    hb, wb = h // BLOCK, w // BLOCK
    return image[:hb * BLOCK, :wb * BLOCK].astype(np.float32).reshape(hb, BLOCK, wb, BLOCK).std(axis=(1, 3)) > FLAT


def in_area(area: np.ndarray, xy: np.ndarray) -> np.ndarray:
    rows = np.clip((xy[:, 1] // BLOCK).astype(int), 0, area.shape[0] - 1)
    cols = np.clip((xy[:, 0] // BLOCK).astype(int), 0, area.shape[1] - 1)
    return area[rows, cols] if len(xy) else np.zeros(0, bool)


def features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV SIFT keypoints (x, y) and descriptors inside the print, with OpenCV's defaults."""
    keypoints, descriptors = cv2.SIFT_create().detectAndCompute(image, None)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2)
    if descriptors is None:
        descriptors = np.zeros((0, 128), np.float32)
    inside = in_area(print_area(image), points)
    return points[inside], descriptors[inside]


def similarity(pa: np.ndarray, pb: np.ndarray) -> tuple[int, np.ndarray | None, np.ndarray]:
    """Inliers of one similarity transform by RANSAC; 0 when its scale does not suit two 1000 ppi impressions.
    Returns the count, the transform (2 x 3) and the inlier mask."""
    if len(pa) < 3:
        return 0, None, np.zeros(len(pa), bool)
    cv2.setRNGSeed(RANSAC_SEED)
    model, mask = cv2.estimateAffinePartial2D(np.ascontiguousarray(pa, np.float32), np.ascontiguousarray(pb, np.float32),
                                              method=cv2.RANSAC, ransacReprojThreshold=THRESHOLD,
                                              maxIters=ITERATIONS, confidence=CONFIDENCE)
    if model is None:
        return 0, None, np.zeros(len(pa), bool)
    keep = mask.reshape(-1).astype(bool)
    if not MIN_SCALE <= math.hypot(model[0, 0], model[1, 0]) <= MAX_SCALE:
        return 0, model, np.zeros(len(pa), bool)
    return int(keep.sum()), model, keep


def mutual_matches(da: np.ndarray, db: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest descriptors that pass the ratio test, best first, each keypoint (by its rounded place) used once.
    Returns the matched rows of a and of b."""
    if len(da) < 3 or len(db) < 3:
        return np.zeros(0, int), np.zeros(0, int)
    cv2.setRNGSeed(RANSAC_SEED)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    forward = [p for p in matcher.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    backward = {p[0].queryIdx: p[0].trainIdx for p in matcher.knnMatch(db, da, k=1) if p}
    rows_a, rows_b, used_a, used_b = [], [], set(), set()
    for m, _ in sorted(forward, key=lambda p: p[0].distance):
        if backward.get(m.trainIdx) != m.queryIdx:
            continue
        key_a = tuple(np.round(pa[m.queryIdx]).astype(int))
        key_b = tuple(np.round(pb[m.trainIdx]).astype(int))
        if key_a in used_a or key_b in used_b:
            continue
        used_a.add(key_a)
        used_b.add(key_b)
        rows_a.append(m.queryIdx)
        rows_b.append(m.trainIdx)
    return np.asarray(rows_a, int), np.asarray(rows_b, int)


def checked_sift(probe: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray]
                 ) -> tuple[int, np.ndarray | None, np.ndarray]:
    """The checked SIFT's score, its transform and its inlier pairs (x1, y1, x2, y2)."""
    (pa, da), (pb, db) = probe, reference
    ra, rb = mutual_matches(da, db, pa, pb)
    if len(ra) < 3:
        return 0, None, np.zeros((0, 4), np.float32)
    score, model, keep = similarity(pa[ra], pb[rb])
    pairs = np.column_stack((pa[ra][keep], pb[rb][keep])).astype(np.float32)
    return score, model if score else None, pairs


def corrected(points: np.ndarray, model: np.ndarray, inliers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points mapped by the transform and moved by the median residual of the inlier pairs within 60 px of them
    (at least 3), since one transform leaves the skin's local stretch. Returns the mapped points and which of them
    had enough inliers near them."""
    mapped = points @ model[:, :2].T + model[:, 2]
    residual = inliers[:, 2:] - (inliers[:, :2] @ model[:, :2].T + model[:, 2])
    near = ((points[:, None, :] - inliers[None, :, :2]) ** 2).sum(-1) <= LOCAL_RADIUS ** 2
    enough = near.sum(1) >= LOCAL_MIN
    for k in np.nonzero(enough)[0]:
        mapped[k] += np.median(residual[near[k]], axis=0)
    return mapped, enough


def ridge_orientation(image: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The local ridge orientation (radians, known up to half a turn) and its coherence at the points."""
    f = image.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gxx, gyy, gxy = (cv2.GaussianBlur(g, (0, 0), TENSOR_SIGMA) for g in (gx * gx, gy * gy, gx * gy))
    h, w = image.shape
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
    a, b, c = gxx[yi, xi], gyy[yi, xi], gxy[yi, xi]
    angle = 0.5 * np.arctan2(2 * c, a - b) + np.pi / 2
    coherence = np.sqrt((a - b) ** 2 + 4 * c ** 2) / (a + b + 1e-6)
    return angle.astype(np.float32), coherence.astype(np.float32)
