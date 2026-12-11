"""Evaluation of the checked SIFT (F6) and Dense CNN (F7, F8) beside the existing methods, on the test pairs (C1, E2 to E4).

For each scenario (UxV, RxV, RxJ, QxJ): TAR at FAR 1, 0.1 and 0.01 % from the test pairs' own scores with 95 %
subject-bootstrap intervals (E2, E4), EER, Dense CNN's paired differences with every other method on the same
subject draws, and the operational thresholds of the checked SIFT and Dense CNN from the validation subjects' pairs
(R7: Dense CNN is trained on the other development subjects; the checked SIFT uses the same pairs for symmetry),
applied to the test pairs. Existing methods: OpenCV SIFT and Pore SIFT from the full and plain runs, Pore CNN from its
second training (runs/method/scores/learned-pore-repeat*.csv, the system's descriptor).

Run in the project environment, after `fpl3.dense.score`:
    python -m fpl3.dense.evaluate [--replicates 1000]       -> runs/dense/eval/report.json
    python -m fpl3.dense.evaluate --dense runs/dense-window/w128/dense-cnn.csv \
        --variant w64=runs/dense/scores/dense-cnn.csv --variant w32=runs/dense-window/w32/dense-cnn.csv \
        --out runs/dense-window/eval
        (F8: Dense CNN's window of 128 beside the others, each with its own thresholds from the validation subjects)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..data.sampling import keyed_hash
from ..eval import verification as v
from ..experiments.common import REPO_ROOT, load_toml, write_json
from ..experiments.evaluate import TARGETS, point
from ..experiments.plain_eval import operational

RUNS = REPO_ROOT / "runs"
FILES = {
    "opencv-sift": (RUNS / "full" / "scores" / "opencv-sift.csv", RUNS / "plain" / "scores" / "opencv-sift.csv"),
    "pore-sift": (RUNS / "full" / "scores" / "pore-sift.csv", RUNS / "plain" / "scores" / "pore-sift.csv"),
    "pore-cnn": (RUNS / "method" / "scores" / "learned-pore-repeat.csv",
                 RUNS / "method" / "scores" / "learned-pore-repeat-plain.csv"),
    "checked-sift": (RUNS / "dense" / "scores" / "checked-sift.csv",),
    "dense-cnn": (RUNS / "dense" / "scores" / "dense-cnn.csv",),
}
LABELS = {"opencv-sift": "OpenCV SIFT", "pore-sift": "Pore SIFT", "pore-cnn": "Pore CNN", "checked-sift": "checked SIFT",
          "dense-cnn": "Dense CNN"}
FITTED = ("checked-sift", "dense-cnn")


def read(paths: tuple) -> dict[str, float]:
    out = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["pair_id"]] = float(row["score"]) if row["status"] == "ok" and row["score"] != "" else v.FAILED
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--dense", type=Path, default=None,
                        help="Dense CNN's own scores (default: F7's, runs/dense/scores/dense-cnn.csv)")
    parser.add_argument("--variant", action="append", default=[], help="NAME=CSV: another Dense CNN's scores")
    parser.add_argument("--out", type=Path, default=RUNS / "dense" / "eval")
    args = parser.parse_args(argv)
    if args.dense is not None:
        FILES["dense-cnn"] = (args.dense if args.dense.is_absolute() else REPO_ROOT / args.dense,)
    for variant in args.variant:
        name, _, path = variant.partition("=")
        csv_path = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
        FILES[name], LABELS[name] = (csv_path,), name
    fitted = (*FITTED, *(variant.partition("=")[0] for variant in args.variant))
    master_seed = load_toml("protocol.toml")["randomness"]["master_seed"]
    with open(FILES["dense-cnn"][0], newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    scores = {name: read(paths) for name, paths in FILES.items()}
    subjects = sorted({row[k].split("_")[1] for row in pairs for k in ("probe_image_id", "reference_image_id")})
    index = {s: i for i, s in enumerate(subjects)}

    def score_set(name: str, rows: list[dict]) -> v.Scores:
        genuine = [r for r in rows if r["kind"] == "genuine"]
        impostor = [r for r in rows if r["kind"] == "impostor"]
        values = scores[name]
        return v.Scores(
            genuine=np.array([values[r["pair_id"]] for r in genuine]),
            genuine_subject=np.array([index[r["probe_image_id"].split("_")[1]] for r in genuine]),
            impostor=np.array([values[r["pair_id"]] for r in impostor]),
            impostor_probe=np.array([index[r["probe_image_id"].split("_")[1]] for r in impostor]),
            impostor_reference=np.array([index[r["reference_image_id"].split("_")[1]] for r in impostor]),
            n_subjects=len(index))

    report = {"replicates": args.replicates, "confidence": 0.95, "targets": list(TARGETS),
              "files": {n: [str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in ps] for n, ps in FILES.items()},
              "fit": "validation subjects' pairs (R7)", "scenarios": {}}
    for scenario in ("UxV", "RxV", "RxJ", "QxJ"):
        test = [r for r in pairs if r["scenario"] == scenario and r["half"] == "test"]
        fit = [r for r in pairs if r["scenario"] == scenario and r["half"] == "validation"]
        sets = {name: score_set(name, test) for name in FILES}
        boot = v.subject_bootstrap(sets, TARGETS, args.replicates,
                                   int(keyed_hash(master_seed, f"bootstrap:dense-test:{scenario}", "")[:16], 16))
        result = {"genuine": len(sets["dense-cnn"].genuine), "impostor": len(sets["dense-cnn"].impostor),
                  "fit_pairs": {"genuine": sum(r["kind"] == "genuine" for r in fit),
                                "impostor": sum(r["kind"] == "impostor" for r in fit)},
                  "methods": {}, "paired": {}}
        for name, s in sets.items():
            r = v.rates(s, v.Grid(s))
            entry = {"eer": {"value": v.eer(r), "ci": v.interval(boot[name]["eer"])},
                     "at_far": {f"{t * 100:g}%": {**point(r, t), "tar_ci": v.interval(boot[name][f"tar_at_{t!r}"])}
                                for t in TARGETS}}
            if name in fitted:
                entry["operational"] = {f"{t * 100:g}%": operational(score_set(name, fit), s, t) for t in TARGETS}
            result["methods"][name] = entry
        for other in FILES:
            if other != "dense-cnn":
                result["paired"][f"dense-cnn minus {other}"] = {
                    f"tar_at_{t * 100:g}%": v.interval(boot["dense-cnn"][f"tar_at_{t!r}"] - boot[other][f"tar_at_{t!r}"])
                    for t in TARGETS}
        report["scenarios"][scenario] = result
        print(f"{scenario}: {result['genuine']:,} genuine, {result['impostor']:,} impostor test pairs", flush=True)
        for name, x in result["methods"].items():
            y = x["at_far"]["0.1%"]
            print(f"  {LABELS[name]:<14} FAR 0.1 %: TAR {100 * y['tar']:.1f}% ({y['true_accepts']}/{y['genuine']}) "
                  f"[{100 * y['tar_ci'][0]:.1f}, {100 * y['tar_ci'][1]:.1f}]  EER {100 * x['eer']['value']:.2f}%"
                  + (f"  | validation threshold {x['operational']['0.1%']['accept_if_score_above']:g}:"
                     f" TAR {100 * x['operational']['0.1%']['tar']:.1f}%, FAR {100 * x['operational']['0.1%']['far']:.3f}%"
                     if "operational" in x else ""), flush=True)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)


if __name__ == "__main__":
    main()
