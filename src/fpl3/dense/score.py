"""Scores of the checked SIFT (F6) and of Dense CNN (F7, F8) on the evaluation pairs.

The pairs are those of the full run (UxV, RxV: runs/full/scores/opencv-sift.csv) and of the plain vs plain run (RxJ,
QxJ: runs/plain/scores/opencv-sift.csv) whose two subjects are both test subjects (C1) or both validation subjects (the
pairs that fix thresholds for methods trained on the other development subjects, R7).

- checked-sift (project environment): from the OpenCV SIFT features those runs stored (runs/full/features and
  runs/plain/features), so no image is read and every keypoint counts; in parallel.
- dense-cnn (GPU environment): each image is described once per finger position, and the pairs of that position are
  compared on the GPU.

Run:
    python -m fpl3.dense.score checked-sift [--workers 14]
    python -m fpl3.dense.score dense-cnn            -> runs/dense/scores/ALGORITHM.csv
    python -m fpl3.dense.score dense-cnn --model runs/dense-window/w128/model.pt --out runs/dense-window/w128
        (another window side, F8: the model's side is read from its weights)
"""

from __future__ import annotations

import argparse
import csv
import functools
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..data.samples import development_subjects
from ..experiments.common import REPO_ROOT, image_path, load_toml, read_images
from ..method.data import dataset_root, split_development

RUNS = REPO_ROOT / "runs"
SOURCES = (RUNS / "full" / "scores" / "opencv-sift.csv", RUNS / "plain" / "scores" / "opencv-sift.csv")
FEATURES = (RUNS / "full" / "features" / "opencv-sift", RUNS / "plain" / "features" / "opencv-sift")
OUT = RUNS / "dense" / "scores"
FIELDS = ["pair_id", "scenario", "half", "kind", "frgp", "probe_image_id", "reference_image_id", "status", "reason", "score"]


def evaluation_pairs() -> list[dict]:
    protocol, images = load_toml("protocol.toml"), read_images()
    development, _ = development_subjects(images, protocol["randomness"]["master_seed"], protocol["split"]["dev_fraction"])
    validation = set(split_development(protocol, images)[1])
    subjects = {row["image_id"]: row["subject"] for row in images}
    pairs = []
    for source in SOURCES:
        with open(source, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                a, b = subjects[row["probe_image_id"]], subjects[row["reference_image_id"]]
                half = ("test" if a not in development and b not in development
                        else "validation" if a in validation and b in validation else None)
                if half:
                    pairs.append({"pair_id": row["pair_id"], "scenario": row["scenario"], "half": half, "kind": row["kind"],
                                  "frgp": row["frgp"], "probe_image_id": row["probe_image_id"],
                                  "reference_image_id": row["reference_image_id"]})
    return pairs


@functools.lru_cache(maxsize=48)
def stored_features(image_id: str) -> tuple[np.ndarray, np.ndarray]:
    for folder in FEATURES:
        path = folder / f"{image_id}.npz"
        if path.exists():
            with np.load(path) as data:
                return data["points"], data["descriptors"]
    raise FileNotFoundError(f"no stored OpenCV SIFT features for {image_id}")


def checked_chunk(chunk: list[dict]) -> list[tuple[str, str, str, int | str]]:
    from .geometry import checked_sift
    out = []
    for p in chunk:
        try:
            score, _, _ = checked_sift(stored_features(p["probe_image_id"]), stored_features(p["reference_image_id"]))
            out.append((p["pair_id"], "ok", "", score))
        except Exception as error:  # a failure scores lowest (E1)
            out.append((p["pair_id"], "failed", type(error).__name__, ""))
    return out


def score_checked(pairs: list[dict], workers: int) -> dict[str, tuple]:
    ordered = sorted(pairs, key=lambda p: (p["probe_image_id"], p["reference_image_id"]))
    chunks = [ordered[i:i + 200] for i in range(0, len(ordered), 200)]
    results: dict[str, tuple] = {}
    begun = time.perf_counter()
    with Pool(workers) as pool:
        for n, part in enumerate(pool.imap_unordered(checked_chunk, chunks)):
            for pair_id, status, reason, score in part:
                results[pair_id] = (status, reason, score)
            if n % 100 == 99:
                print(f"  {len(results)} of {len(pairs)} pairs ({time.perf_counter() - begun:.0f} s)", flush=True)
    return results


def score_dense(pairs: list[dict], model: Path = RUNS / "dense" / "model.pt",
                patch: int | None = None) -> dict[str, tuple]:
    import cv2

    from .matcher import DenseMatcher
    matcher = DenseMatcher(model, patch)
    rows = {row["image_id"]: row for row in read_images()}
    root = dataset_root(load_toml("protocol.toml"))
    by_position: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_position[p["frgp"]].append(p)
    results: dict[str, tuple] = {}
    begun = time.perf_counter()
    for position, group in sorted(by_position.items()):
        needed = sorted({p[k] for p in group for k in ("probe_image_id", "reference_image_id")})
        described = {i: matcher.describe(cv2.imread(image_path(rows[i], root), cv2.IMREAD_GRAYSCALE)) for i in needed}
        for p in group:
            try:
                results[p["pair_id"]] = ("ok", "", matcher.compare(described[p["probe_image_id"]],
                                                                   described[p["reference_image_id"]]))
            except Exception as error:  # a failure scores lowest (E1)
                results[p["pair_id"]] = ("failed", type(error).__name__, "")
        del described
        print(f"  position {position}: {len(group)} pairs, {len(needed)} images ({time.perf_counter() - begun:.0f} s)",
              flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("algorithm", choices=("checked-sift", "dense-cnn"))
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--patch", type=int, default=None, help="Dense CNN's window side (default: the model's)")
    parser.add_argument("--model", type=Path, default=RUNS / "dense" / "model.pt")
    parser.add_argument("--out", type=Path, default=OUT, help="the folder of the scores' CSV")
    args = parser.parse_args(argv)
    resolve = lambda path: path if path.is_absolute() else REPO_ROOT / path  # noqa: E731
    pairs = evaluation_pairs()
    print(f"{args.algorithm}: {len(pairs)} pairs", flush=True)
    results = (score_checked(pairs, args.workers) if args.algorithm == "checked-sift"
               else score_dense(pairs, resolve(args.model), args.patch))
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path: Path = out / f"{args.algorithm}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for p in pairs:
            status, reason, score = results[p["pair_id"]]
            writer.writerow([p[k] for k in FIELDS[:7]] + [status, reason, score])
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
