# Our method, part 2: Dense CNN, a learned dense descriptor

Status: **approved and run, 2026-12-10** (decision record F6 and F7); its window, **128 x 128 since 2026-12-11**, was
chosen among 32, 64 and 128 on the validation subjects (F8). Results below.

[Research overview](../research-projects.md) · [Repository](../../README.md) ·
[Part 1: Pore CNN](learned-pore-descriptor.md)

## Results on the test pairs (C1; 100 subjects never used for training or the checkpoint)

TAR at FAR 0.1 % with 95 % subject-bootstrap intervals, from each method's own scores on the test pairs (E2 to E4;
`runs/dense-window/eval/report.json`, `python -m fpl3.dense.evaluate`, see Reproduce):

| | Rolled vs rolled (UxV) (1,000 / 99,000) | Plain vs rolled (RxV) (460 / 45,540) | Plain vs plain, RxJ (226 / 29,628) | Plain vs plain, QxJ (423 / 34,623) |
|---|---|---|---|---|
| OpenCV SIFT | 64.7 % [56.0, 75.2] | 64.6 % [53.8, 75.6] | 70.8 % [55.5, 82.3] | 68.1 % [56.0, 77.2] |
| Pore SIFT | 76.5 % [72.8, 81.1] | 53.7 % [44.7, 62.3] | 77.9 % [70.8, 84.8] | 78.5 % [72.6, 84.1] |
| Pore CNN (second training) | 98.1 % [97.0, 99.1] | 88.9 % [85.2, 93.0] | 95.1 % [91.4, 98.0] | 93.4 % [88.5, 97.0] |
| Checked SIFT (F6) | 99.9 % [99.7, 100.0] | 96.5 % [94.8, 98.1] | 97.3 % [94.9, 99.3] | 94.3 % [89.3, 97.8] |
| Dense CNN, window 64 (F7) | 100.0 % [100.0, 100.0] | 99.6 % [98.7, 100.0] | 99.6 % [98.6, 100.0] | 96.9 % [92.6, 100.0] |
| **Dense CNN, window 128 (F8)** | **100.0 % [100.0, 100.0]** | **99.6 % [98.9, 100.0]** | **99.6 % [98.6, 100.0]** | **96.9 % [92.8, 99.8]** |

- Pore CNN is its second training, the one the system uses. OpenCV SIFT, Pore SIFT and Pore CNN keep their
  full-run and plain-run scores; the checked SIFT (F6) and Dense CNN (F7, F8) were scored on the same pairs.
- The checked SIFT shows what OpenCV SIFT's documented scoring rule costs: the same keypoints and descriptors,
  counted as mutual one-to-one matches that agree with one similarity transform, are above Pore CNN in all four
  scenarios. Most of the earlier gap between Pore CNN and OpenCV SIFT therefore lies in OpenCV SIFT's scoring rule.
- Dense CNN (window 128) minus the checked SIFT, paired TAR at FAR 0.1 % (points, 95 %): UxV 0.0 to +0.3 (both near
  100 %), RxV +1.6 to +4.8, RxJ +0.7 to +4.3, QxJ +0.8 to +4.9. Dense CNN minus Pore CNN: UxV +0.9 to +3.0, RxV +6.6
  to +14.7, RxJ +1.8 to +7.8, QxJ +1.5 to +5.9.
- EER of Dense CNN (window 128): UxV 0.00 %, RxV 0.22 %, RxJ 0.44 %, QxJ 2.42 % (window 64: 0.00, 0.35, 0.44 and
  2.58 %). At FAR 0.01 %, its TAR is UxV 100.0 %, RxV 99.3 %, RxJ 99.6 % and QxJ 96.9 %.
- At the thresholds from the validation subjects' pairs (R7), applied to the test pairs:

| Accepted above (TAR; FAR) | UxV | RxV | RxJ | QxJ |
|---|---|---|---|---|
| Checked SIFT | 9 (99.9 %; 85/99,000) | 8 (96.5 %; 26/45,540) | 9 (97.3 %; 18/29,628) | 9 (94.3 %; 18/34,623) |
| Dense CNN, window 64 (F7) | 4 (100.0 %; 83/99,000) | 5 (99.3 %; 17/45,540) | 5 (99.6 %; 12/29,628) | 4 (97.4 %; 39/34,623) |
| Dense CNN, window 128 (F8) | 13 (100.0 %; 61/99,000) | 10 (99.6 %; 61/45,540) | 10 (99.6 %; 55/29,628) | 11 (96.9 %; 59/34,623) |

  Several of these thresholds let through more than 0.1 % of the test impostors (up to 0.19 % for the 128 window's
  RxJ): the validation subjects give 1,304 to 1,710 impostor pairs for RxV, RxJ and QxJ, too few to place 0.1 %
  precisely.
- Scoring the 219,740 test and validation pairs took 37 minutes for Dense CNN's 64 window and 75 minutes for its 128
  window on the RTX 5080, and about four hours for the checked SIFT in 14 worker processes, from the stored OpenCV SIFT
  features.

## The window (F8)

The window's side is a parameter: each doubling adds one stride-2 convolution of 128 filters, so that the last
convolution still sees 8 x 8 and the description stays 128 numbers, at native 1000 ppi (no window is reduced). The
three sides were trained with the same recipe, seeds, batch and correspondences, and the side was chosen on the
validation subjects' correspondences only (R7), as F7 chose its checkpoint:

| Window | Network | Validation top-1 / FPR95 | Training | TAR at FAR 0.1 %, UxV / RxV / RxJ / QxJ | EER, RxV / QxJ |
|---|---|---|---|---|---|
| 32 (0.8 mm) | 6 convolutions, 1,334,560 parameters | 68.4 % / 7.58 % | 8 min | 99.6 / 95.2 / 95.1 / 95.0 % | 4.01 / 4.79 % |
| 64 (1.6 mm, F7) | 7 convolutions, 1,482,016 | 89.0 % / 0.259 % | 27 min | 100.0 / 99.6 / 99.6 / 96.9 % | 0.35 / 2.58 % |
| **128 (3.2 mm, F8)** | 8 convolutions, 1,629,472 | **94.7 % / 0.012 %** | 99 min | 100.0 / 99.6 / 99.6 / 96.9 % | 0.22 / 2.42 % |

- The validation subjects choose 128. On the test pairs it equals 64 (the paired 95 % intervals of their difference
  contain 0 in all four scenarios) and is above 32 in all four (UxV +0.1 to +0.8, RxV +2.3 to +6.7, RxJ +1.5 to +8.1,
  QxJ +0.8 to +4.9 points).
- Different-subject scores run higher with the wider window: the highest ordinary test impostor score is 26 with 128
  and 9 with 64, hence its higher thresholds. Two QxJ test pairs score far above every other impostor pair with both
  windows (64: 112 and 43; 128: 222 and 208): they pair subject 00002569's Q prints of fingers 7 and 9 with J prints
  filed under subject 00002437, none of whose seven J prints matches that subject's own U or Q prints. They are very
  likely a labelling error in the data rather than false matches, and they stay counted as impostors here.
- A window four times larger costs about three times as long to describe (0.91 against 0.27 s for a 1000 x 1000 cut of
  an SD302 image on the RTX 5080); training the 128 window used 15.2 of the card's 16.3 GB. The time of a comparison
  and the size of a template do not depend on the window.
- A comparison reads only the probe's points of the 16 px grid, so a probe may be described at those points only: a
  quarter of the windows (on 60 R and 60 J test images, 138 against 458 ms with the 128 window), with equal scores
  in all 3,600 comparisons between them.

## The method

1. **Where it looks:** every point of an 8 px grid inside the print (16 px blocks whose gray levels spread by more
   than 12), with no detector. The comparison takes the probe's points of a 16 px grid.
2. **What it describes:** the 128 x 128 window (F8; 64 x 64 in F7) of the native 1000 ppi image around each point
   (3.2 mm, about six ridge periods), turned so that the local ridges run horizontally (structure tensor over 16 px).
   The orientation is known up to half a turn; a random half turn in training makes the description ignore it.
3. **Network:** the layout of L2-Net and HardNet, as Pore CNN's, with one more stride for each doubling of the window:
   eight 3 x 3 convolutions for the 128 window (32, 32, 64, 64, 128, 128, 128, 128 filters; seven for F7's 64), batch
   normalisation and ReLU after each, dropout, an 8 x 8 convolution to 128 numbers of unit length. Trained from
   scratch.
4. **Training data:** every pair of one finger's impressions (U, V, R, Q, J) of the 80 training subjects, aligned by
   the checked SIFT (at least 40 inliers): 2,823 pairs of 2,599 impressions with 826,703 correspondences, and for
   the checkpoint 821 pairs of 705 impressions of the 20 validation subjects with 241,100. Each correspondence is a
   point of a 16 px grid in one impression mapped into the other by the transform and the median residual of the
   SIFT inliers within 60 px.
5. **Training:** HardNet's loss (each pair closer, by a margin of 1, than the closest window of another finger in the
   batch, both ways), one place per finger in each batch of 512, Adam with a one-cycle schedule (peak 0.002),
   bfloat16, 20,000 steps. The 128 window took 99 minutes on the RTX 5080, and its lowest FPR95 on the validation
   correspondences, 0.012 % (top-1 94.7 %), came at step 18,000 (F7's 64 window: 27 minutes, 0.26 % and 89.0 % at the
   last step).
6. **Augmentation:** what changes between two sittings of one finger: a firmer or lighter press (the dark ridges
   widened or narrowed by a 3 x 3 minimum or maximum), dry or moist skin (gamma, contrast, brightness), blur, noise,
   the skin's stretch (about 5 % per axis), small errors of orientation (about 5 degrees) and position (up to 4 px on
   the second window, as an 8 px grid leaves at matching), and a covered square of 12 to 24 px. Sizes are in pixels,
   the same for every window.
7. **Comparison:** mutual nearest descriptors whose distance is below 0.8 times that of the nearest reference point
   at least 24 px away from the first (two neighbouring grid points look alike), then the inliers of one similarity
   transform by RANSAC at 20 px with a scale of 0.8 to 1.25, as in the checked SIFT. The score is the number of
   inliers. The ratio, 0.8, was chosen in the system's pilot of the method on the validation subjects' plain pairs
   (152 same-finger pairs): 0.8, 0.9 and 1.0 all kept 151 above every different-subject pair, and 0.8 had the
   lowest different-subject maximum.

## On another scanner and across sittings

The multimodal system's decisions H74 and H77 measured Dense CNN, unchanged, on captures of one person on a
Biometrika HiScan PRO at native 1000 ppi, over sittings up to seven weeks apart (its `docs/hiscan-methods.md`). Above
the highest of 2,997 different-finger scores, the 64 window accepts 178 of 180 same-finger pairs across sittings and
the 128 window all 180, against 151 for the checked SIFT; of fragments across sittings, the 128 window accepts 100,
99.4, 96.3 and 66.7 % at 10.2, 8.1, 6.1 and 4.1 mm (the 64 window 96.5, 94.1, 84.3 and 59.3 %; the checked SIFT 60.4,
51.1, 28.3 and 16.7 %). Its one loss is the smallest fragment within one sitting: 92.1 % against 98.6 % for 64.
SD302 has no pair from two sittings (every subject was captured on one day), so these numbers come from one person
and do not replace a population study. A pilot of the same method in the system, trained and tested with only the
information of 500 ppi (each image reduced to half and enlarged back), came within 2 points of the native one on
these measures: most of the gain comes from the learned description and its training, not from detail finer than
500 ppi.

## Reproduce

```bash
python -m fpl3.dense.correspondences validation && python -m fpl3.dense.correspondences train   # project environment
python -m fpl3.dense.train                                                                         # GPU environment
python -m fpl3.dense.score checked-sift      # project environment: from the stored OpenCV SIFT features
python -m fpl3.dense.score dense-cnn         # GPU environment
python -m fpl3.dense.evaluate                # project environment: F7's report, runs/dense/eval/report.json
# F8: the 128 window (32 likewise into runs/dense-window/w32), its scores and the report of all three
python -m fpl3.dense.train --patch 128 --out runs/dense-window/w128
python -m fpl3.dense.score dense-cnn --model runs/dense-window/w128/model.pt --out runs/dense-window/w128
python -m fpl3.dense.evaluate --dense runs/dense-window/w128/dense-cnn.csv \
    --variant w64=runs/dense/scores/dense-cnn.csv --variant w32=runs/dense-window/w32/dense-cnn.csv \
    --out runs/dense-window/eval
```
