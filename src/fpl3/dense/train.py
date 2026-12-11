"""Training Dense CNN (F7, F8), in the fingerprint-level3-gpu environment.

Each step takes 512 fingers of the training subjects, one aligned pair of impressions of each and one corresponding
place of that pair (so no other window of a batch shows the same place), cuts both windows along their own ridge
orientation with the augmentation of `network.geometric` (a shift of up to 1 px on the first window and up to 4 px on
the second, as a grid of 8 px leaves at matching) and `network.photometric`, and applies HardNet's loss. Adam with a
one-cycle schedule (peak learning rate 0.002, weight decay 0.0001), bfloat16 arithmetic, 20,000 steps. Every 1,000
steps the windows of the validation subjects (one place per finger, up to 4,000, with a fixed half turn on half of
them, as at matching) give the share whose partner is the nearest of all (top-1) and the false positive rate at 95 %
recall (FPR95); the checkpoint with the lowest FPR95 is kept (R7).

Run in the GPU environment:
    python -m fpl3.dense.train [--steps 20000]       -> runs/dense/model.pt, runs/dense/train.json
    python -m fpl3.dense.train --patch 128 --out runs/dense-window/w128   (F8: another window side, the same recipe,
        seeds and correspondences; 32 likewise into runs/dense-window/w32)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data.sampling import keyed_hash
from ..experiments.common import REPO_ROOT, image_path, load_toml, read_images
from ..method.data import dataset_root
from .network import (
    DEVICE,
    PATCH,
    DenseDescriptor,
    geometric,
    hardnet_loss,
    photometric,
    sample,
    standardise,
    windows,
)

BATCH = 512
DATA = OUT = REPO_ROOT / "runs" / "dense"
torch.backends.cudnn.benchmark = True


def seed(master_seed: str, purpose: str) -> int:
    return int(keyed_hash(master_seed, purpose, "")[:15], 16)


def fingers_of(pairs: np.ndarray) -> np.ndarray:
    """Pairs of one finger share an impression, so a finger is a connected set of pairs."""
    parent = list(range(int(pairs[:, :2].max()) + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs[:, :2]:
        parent[find(int(a))] = find(int(b))
    return np.array([find(int(a)) for a in pairs[:, 0]])


class Sampler:
    def __init__(self, split: str) -> None:
        data = np.load(DATA / f"correspondences-{split}.npz")
        rows = {row["image_id"]: row for row in read_images()}
        root = dataset_root(load_toml("protocol.toml"))
        self.pairs, self.points = data["pairs"], data["points"]
        self.images = [cv2.imread(image_path(rows[str(i)], root), cv2.IMREAD_GRAYSCALE) for i in data["image_ids"]]
        pid = self.points[:, 0].astype(int)
        self.start = np.searchsorted(pid, np.arange(len(self.pairs)))
        self.count = np.bincount(pid, minlength=len(self.pairs))
        finger = fingers_of(self.pairs)
        groups = [np.nonzero(finger == f)[0] for f in np.unique(finger)]
        self.flat = np.concatenate(groups)
        self.size = np.array([len(g) for g in groups])
        self.first = np.concatenate(([0], np.cumsum(self.size)[:-1]))

    def rows(self, rng: np.random.Generator, n: int) -> np.ndarray:
        chosen = rng.choice(len(self.size), n, replace=n > len(self.size))
        pair = self.flat[self.first[chosen] + (rng.random(n) * self.size[chosen]).astype(int)]
        return self.start[pair] + (rng.random(n) * self.count[pair]).astype(int)

    def batch(self, rows: np.ndarray, patch: int = PATCH) -> tuple[torch.Tensor, ...]:
        p = self.points[rows]
        pairs = self.pairs[p[:, 0].astype(int)]
        ca, centre_a = windows(self.images, pairs[:, 0], p[:, 1:3], patch)
        cb, centre_b = windows(self.images, pairs[:, 1], p[:, 3:5], patch)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)  # noqa: E731
        return to(ca).float() / 255, to(centre_a), to(p[:, 5]), to(cb).float() / 255, to(centre_b), to(p[:, 6])


@torch.no_grad()
def validate(net: DenseDescriptor, data: tuple[torch.Tensor, ...], patch: int = PATCH) -> dict:
    net.eval()
    ca, centre_a, ta, cb, centre_b, tb = data
    da = torch.cat([net(standardise(sample(ca[i:i + 1024], centre_a[i:i + 1024], ta[i:i + 1024], patch=patch)))
                    for i in range(0, len(ca), 1024)])
    db = torch.cat([net(standardise(sample(cb[i:i + 1024], centre_b[i:i + 1024], tb[i:i + 1024], patch=patch)))
                    for i in range(0, len(cb), 1024)])
    d = torch.cdist(da, db)
    top1 = float((d.argmin(dim=1) == torch.arange(len(d), device=d.device)).float().mean())
    negative = d[~torch.eye(len(d), dtype=torch.bool, device=d.device)]
    fpr95 = float((negative < torch.quantile(d.diagonal(), 0.95)).float().mean())
    net.train()
    return {"top1": top1, "fpr95": fpr95}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--patch", type=int, default=PATCH, help="the window's side, a power of two from 32")
    parser.add_argument("--out", type=Path, default=OUT, help="where the model and its training record go")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    master_seed = load_toml("protocol.toml")["randomness"]["master_seed"]
    torch.manual_seed(seed(master_seed, "dense-training:torch"))
    rng = np.random.default_rng(seed(master_seed, "dense-training:batches"))
    g = torch.Generator(device=DEVICE).manual_seed(seed(master_seed, "dense-training:augmentation"))
    begun = time.perf_counter()
    train, val = Sampler("train"), Sampler("validation")
    print(f"train: {len(train.pairs)} pairs, {len(train.points)} correspondences, {len(train.size)} fingers;"
          f" validation: {len(val.pairs)} pairs, {len(val.size)} fingers ({time.perf_counter() - begun:.0f} s)", flush=True)
    vrng = np.random.default_rng(seed(master_seed, "dense-training:validation"))
    vrows = np.concatenate([val.rows(vrng, len(val.size)) for _ in range(20)])[:4000]
    vdata = list(val.batch(vrows, args.patch))
    vdata[5] = vdata[5] + math.pi * torch.from_numpy((vrng.random(len(vrows)) < 0.5).astype(np.float32)).to(DEVICE)
    vdata_t = tuple(vdata)
    net = DenseDescriptor(args.patch).to(DEVICE)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=args.steps, pct_start=0.05)
    history, best = [], None
    out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        ca, centre_a, ta, cb, centre_b, tb = train.batch(train.rows(rng, BATCH), args.patch)
        angle_a, scale_a, shift_a = geometric(ta, g, 1.0)
        angle_b, scale_b, shift_b = geometric(tb, g, 4.0)
        pa = sample(ca, centre_a, angle_a, scale_a, shift_a, args.patch)
        pb = sample(cb, centre_b, angle_b, scale_b, shift_b, args.patch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            da = net(standardise(photometric(pa, g)))
            db = net(standardise(photometric(pb, g)))
        loss = hardnet_loss(da.float(), db.float())
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % 1000 == 0 or step == args.steps:
            score = validate(net, vdata_t, args.patch)
            history.append({"step": step, "loss": round(loss.item(), 4), **{k: round(v, 5) for k, v in score.items()},
                            "seconds": round(time.perf_counter() - begun)})
            print(json.dumps(history[-1]), flush=True)
            if best is None or score["fpr95"] < best["fpr95"]:
                best = history[-1]
                torch.save(net.state_dict(), out / "model.pt")
    record = {"steps": args.steps, "batch": BATCH, "patch": args.patch, "best": best, "history": history}
    (out / "train.json").write_bytes((json.dumps(record, indent=1) + "\n").encode("utf-8"))
    print("best", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
