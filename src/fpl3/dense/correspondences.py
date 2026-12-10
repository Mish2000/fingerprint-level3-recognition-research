"""Dense CNN's training data (F7): places that correspond in two impressions of one finger, development subjects only.

For every finger of the training (or validation) subjects of `fpl3.method.data.split_development` (R7), every pair of
its native 1000 ppi impressions (U and V rolled; R, Q and J plain) is aligned by the checked SIFT, kept when it has at
least 40 inliers. Up to 300 points of a 16 px grid in the first impression's print, 64 px or more from its borders and
with at least 3 inliers within 60 px, are mapped into the second impression by the transform and the median residual of
those inliers; a mapped point must fall in the second impression's print, 64 px from its borders. Every point gets the
local ridge orientation and coherence of its own image. The images stay where they are (R1, R8); the output holds
numbers and image identifiers only.

Run in the project environment:
    python -m fpl3.dense.correspondences train|validation      -> runs/dense/correspondences-SPLIT.npz
"""

from __future__ import annotations

import argparse
import itertools
from multiprocessing import Pool

import cv2
import numpy as np

from ..data.sampling import keyed_hash
from ..experiments.common import REPO_ROOT, image_path
from ..method.data import dataset_root, fingers, protocol_and_images, split_development
from . import geometry

GRID, MARGIN, PER_PAIR, MIN_INLIERS = 16, 64, 300, 40
OUT = REPO_ROOT / "runs" / "dense"


def usable(image: np.ndarray, area: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h, w = image.shape
    inside = (xy[:, 0] >= MARGIN) & (xy[:, 0] < w - MARGIN) & (xy[:, 1] >= MARGIN) & (xy[:, 1] < h - MARGIN)
    return inside & geometry.in_area(area, xy)


def finger(job: tuple[str, list[tuple[str, str]]]) -> tuple[list[tuple], list[np.ndarray]]:
    """Every aligned pair of one finger's impressions: pair rows (image ids, score) and their correspondences."""
    master_seed, members = job
    images = {image_id: cv2.imread(path, cv2.IMREAD_GRAYSCALE) for image_id, path in members}
    feats = {image_id: geometry.features(image) for image_id, image in images.items()}
    areas = {image_id: geometry.print_area(image) for image_id, image in images.items()}
    pairs, points = [], []
    for (ia, _), (ib, _) in itertools.combinations(members, 2):
        score, model, inliers = geometry.checked_sift(feats[ia], feats[ib])
        if score < MIN_INLIERS or model is None:
            continue
        a, b = images[ia], images[ib]
        h, w = a.shape
        ys, xs = np.mgrid[MARGIN:h - MARGIN:GRID, MARGIN:w - MARGIN:GRID]
        grid = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)
        grid = grid[usable(a, areas[ia], grid)]
        if len(grid) == 0:
            continue
        mapped, enough = geometry.corrected(grid, model, inliers.astype(np.float64))
        keep = enough & usable(b, areas[ib], mapped)
        grid, mapped = grid[keep], mapped[keep]
        if len(grid) > PER_PAIR:
            order = np.argsort([keyed_hash(master_seed, f"dense-correspondences:{ia}:{ib}", str(k)) for k in range(len(grid))])
            grid, mapped = grid[order[:PER_PAIR]], mapped[order[:PER_PAIR]]
        if len(grid) == 0:
            continue
        ta, ca = geometry.ridge_orientation(a, grid)
        tb, cb = geometry.ridge_orientation(b, mapped)
        pairs.append((ia, ib, score))
        points.append(np.column_stack((grid, mapped, ta, tb, ca, cb)).astype(np.float32))
    return pairs, points


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    protocol, images = protocol_and_images()
    master_seed = protocol["randomness"]["master_seed"]
    train, validation = split_development(protocol, images)
    subjects = train if args.split == "train" else validation
    root = dataset_root(protocol)
    jobs = [(master_seed, [(row["image_id"], image_path(row, root)) for _, row in sorted(sets.items())])
            for _, sets in sorted(fingers(images, subjects).items()) if len(sets) >= 2]
    print(f"{args.split}: {len(subjects)} subjects, {len(jobs)} fingers", flush=True)
    ids: list[str] = []
    index: dict[str, int] = {}
    pair_rows, point_rows = [], []
    with Pool(args.workers) as pool:
        for n, (pairs, points) in enumerate(pool.imap(finger, jobs, chunksize=4)):
            for (ia, ib, score), pts in zip(pairs, points, strict=True):
                for image_id in (ia, ib):
                    if image_id not in index:
                        index[image_id] = len(ids)
                        ids.append(image_id)
                pid = len(pair_rows)
                pair_rows.append((index[ia], index[ib], score))
                point_rows.append(np.column_stack((np.full(len(pts), pid, np.float32), pts)))
            if n % 200 == 199:
                print(f"  {n + 1} fingers, {len(pair_rows)} pairs", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"correspondences-{args.split}.npz", image_ids=np.asarray(ids), pairs=np.asarray(pair_rows, np.int64),
             points=np.concatenate(point_rows) if point_rows else np.zeros((0, 9), np.float32))
    print(f"{args.split}: {len(pair_rows)} pairs of {len(ids)} images, {sum(len(p) for p in point_rows)} correspondences",
          flush=True)


if __name__ == "__main__":
    main()
