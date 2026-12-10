"""The checked SIFT (F6) and the geometry Dense CNN (F7) shares with it, on synthetic data; no SD302 image is read."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fpl3.dense import geometry  # noqa: E402


def stripes(angle: float, period: float = 18.0, size: int = 200) -> np.ndarray:
    """Ridges running along `angle` (radians), dark on light, as a 1000 ppi print shows them."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    across = -xs * math.sin(angle) + ys * math.cos(angle)
    return (128 + 100 * np.cos(2 * math.pi * across / period)).astype(np.uint8)


def test_similarity_counts_a_rigid_motion_and_refuses_a_wrong_scale():
    rng = np.random.default_rng(0)
    pa = rng.uniform(0, 800, (60, 2))
    turn = math.radians(30)
    rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    score, model, keep = geometry.similarity(pa, pa @ rotation.T + (40, -25))
    assert score == 60 and keep.all() and model is not None
    assert math.hypot(model[0, 0], model[1, 0]) == pytest.approx(1.0, abs=1e-6)
    assert geometry.similarity(pa, 2.0 * pa)[0] == 0  # a scale no two 1000 ppi impressions show


def test_checked_sift_counts_one_to_one_matches_that_agree():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 900, (80, 2)).astype(np.float32)
    descriptors = rng.uniform(0, 1, (80, 128)).astype(np.float32)
    moved = points + np.float32([12, -7])
    score, model, pairs = geometry.checked_sift((points, descriptors), (moved, descriptors))
    assert score == 80 and model is not None and pairs.shape == (80, 4)
    other = rng.uniform(0, 1, (80, 128)).astype(np.float32)
    assert geometry.checked_sift((points, descriptors), (rng.uniform(0, 900, (80, 2)).astype(np.float32), other))[0] < 10


def test_corrected_moves_points_by_the_local_residual():
    model = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    anchors = np.array([[100.0, 100.0, 103.0, 98.0], [110.0, 100.0, 113.0, 98.0], [100.0, 110.0, 103.0, 108.0]])
    mapped, enough = geometry.corrected(np.array([[105.0, 105.0], [500.0, 500.0]]), model, anchors)
    assert enough.tolist() == [True, False]
    assert mapped[0].tolist() == pytest.approx([108.0, 103.0]) and mapped[1].tolist() == [500.0, 500.0]


def test_print_area_and_ridge_orientation():
    assert not geometry.print_area(np.full((64, 64), 230, np.uint8)).any()
    assert geometry.print_area(stripes(0.0)).all()
    points = np.array([[100.0, 100.0]])
    along_x, coherence = geometry.ridge_orientation(stripes(0.0), points)
    along_y, _ = geometry.ridge_orientation(stripes(math.pi / 2), points)
    assert math.sin(float(along_x[0])) == pytest.approx(0.0, abs=0.05) and float(coherence[0]) > 0.9
    assert abs(math.cos(float(along_y[0]))) == pytest.approx(0.0, abs=0.05)
