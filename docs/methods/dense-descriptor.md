# Our method, part 2: Dense CNN, a learned dense descriptor

Status: **approved and run, 2026-12-10** (decision record F6 and F7; results below).

[Research overview](../research-projects.md) · [Repository](../../README.md) ·
[Part 1: Pore CNN](learned-pore-descriptor.md)

## Results on the test pairs (C1; 100 subjects never used for training or the checkpoint)

TAR at FAR 0.1 % with 95 % subject-bootstrap intervals, from each method's own scores on the test pairs (E2 to E4;
`runs/dense/eval/report.json`, `python -m fpl3.dense.evaluate`):

| | Rolled vs rolled (UxV) (1,000 / 99,000) | Plain vs rolled (RxV) (460 / 45,540) | Plain vs plain, RxJ (226 / 29,628) | Plain vs plain, QxJ (423 / 34,623) |
|---|---|---|---|---|
| OpenCV SIFT | 64.7 % [56.0, 75.2] | 64.6 % [53.8, 75.6] | 70.8 % [55.5, 82.3] | 68.1 % [56.0, 77.2] |
| Pore SIFT | 76.5 % [72.8, 81.1] | 53.7 % [44.7, 62.3] | 77.9 % [70.8, 84.8] | 78.5 % [72.6, 84.1] |
| Pore CNN (second training) | 98.1 % [97.0, 99.1] | 88.9 % [85.2, 93.0] | 95.1 % [91.4, 98.0] | 93.4 % [88.5, 97.0] |
| Checked SIFT (F6) | 99.9 % [99.7, 100.0] | 96.5 % [94.8, 98.1] | 97.3 % [94.9, 99.3] | 94.3 % [89.3, 97.8] |
| **Dense CNN (F7)** | **100.0 % [100.0, 100.0]** | **99.6 % [98.7, 100.0]** | **99.6 % [98.6, 100.0]** | **96.9 % [92.6, 100.0]** |

- Pore CNN is its second training, the one the system uses. OpenCV SIFT, Pore SIFT and Pore CNN keep their
  full-run and plain-run scores; the checked SIFT (F6) and Dense CNN (F7) were scored on the same pairs.
- The checked SIFT shows what OpenCV SIFT's documented scoring rule costs: the same keypoints and descriptors,
  counted as mutual one-to-one matches that agree with one similarity transform, are above Pore CNN in all four
  scenarios. Most of the earlier gap between Pore CNN and OpenCV SIFT therefore lies in OpenCV SIFT's scoring rule.
- Dense CNN minus the checked SIFT, paired TAR at FAR 0.1 % (points, 95 %): UxV 0.0 to +0.3 (both near 100 %),
  RxV +1.5 to +4.7, RxJ +0.7 to +4.3, QxJ +0.7 to +5.6. Dense CNN minus Pore CNN: UxV +0.9 to +3.0, RxV +6.5 to
  +14.6, RxJ +1.8 to +7.8, QxJ +1.4 to +6.5.
- EER of Dense CNN: UxV 0.00 %, RxV 0.35 %, RxJ 0.44 %, QxJ 2.58 %. At FAR 0.01 %, its TAR is UxV 100.0 %,
  RxV 99.3 %, RxJ 99.1 % and QxJ 96.7 %.
- At the thresholds from the validation subjects' pairs (R7), applied to the test pairs:

| Accepted above (TAR; FAR) | UxV | RxV | RxJ | QxJ |
|---|---|---|---|---|
| Checked SIFT | 9 (99.9 %; 85/99,000) | 8 (96.5 %; 26/45,540) | 9 (97.3 %; 18/29,628) | 9 (94.3 %; 18/34,623) |
| Dense CNN | 4 (100.0 %; 83/99,000) | 5 (99.3 %; 17/45,540) | 5 (99.6 %; 12/29,628) | 4 (97.4 %; 39/34,623) |

  Dense CNN's QxJ threshold lets through 0.113 % of the test impostors, slightly above the target: the validation
  subjects give 1,584 impostor pairs for it, too few to place 0.1 % precisely.
- Scoring the 219,740 test and validation pairs took 37 minutes for Dense CNN on the RTX 5080 and about four hours
  for the checked SIFT in 14 worker processes, from the stored OpenCV SIFT features.

## The method

1. **Where it looks:** every point of an 8 px grid inside the print (16 px blocks whose gray levels spread by more
   than 12), with no detector. The comparison takes the probe's points of a 16 px grid.
2. **What it describes:** the 64 x 64 window of the native 1000 ppi image around each point (1.6 mm, about three
   ridge periods), turned so that the local ridges run horizontally (structure tensor over 16 px). The orientation is
   known up to half a turn; a random half turn in training makes the description ignore it.
3. **Network:** the layout of L2-Net and HardNet, as Pore CNN's, with one more stride for the wider window: seven
   3 x 3 convolutions (32, 32, 64, 64, 128, 128, 128 filters), batch normalisation and ReLU after each, dropout, an
   8 x 8 convolution to 128 numbers of unit length. Trained from scratch.
4. **Training data:** every pair of one finger's impressions (U, V, R, Q, J) of the 80 training subjects, aligned by
   the checked SIFT (at least 40 inliers): 2,823 pairs of 2,599 impressions with 826,703 correspondences, and for
   the checkpoint 821 pairs of 705 impressions of the 20 validation subjects with 241,100. Each correspondence is a
   point of a 16 px grid in one impression mapped into the other by the transform and the median residual of the
   SIFT inliers within 60 px.
5. **Training:** HardNet's loss (each pair closer, by a margin of 1, than the closest window of another finger in the
   batch, both ways), one place per finger in each batch of 512, Adam with a one-cycle schedule (peak 0.002),
   bfloat16, 20,000 steps, 27 minutes on the RTX 5080; the lowest FPR95 on the validation correspondences, 0.26 %
   (top-1 89.0 %), came at the last step.
6. **Augmentation:** what changes between two sittings of one finger: a firmer or lighter press (the dark ridges
   widened or narrowed by a 3 x 3 minimum or maximum), dry or moist skin (gamma, contrast, brightness), blur, noise,
   the skin's stretch (about 5 % per axis), small errors of orientation (about 5 degrees) and position (up to 4 px on
   the second window, as an 8 px grid leaves at matching), and a covered square of 12 to 24 px.
7. **Comparison:** mutual nearest descriptors whose distance is below 0.8 times that of the nearest reference point
   at least 24 px away from the first (two neighbouring grid points look alike), then the inliers of one similarity
   transform by RANSAC at 20 px with a scale of 0.8 to 1.25, as in the checked SIFT. The score is the number of
   inliers. The ratio, 0.8, was chosen in the system's pilot of the method on the validation subjects' plain pairs
   (152 same-finger pairs): 0.8, 0.9 and 1.0 all kept 151 above every different-subject pair, and 0.8 had the
   lowest different-subject maximum.

## On another scanner and across sittings

The multimodal system's decision H74 measured Dense CNN, unchanged, on captures of one person on a Biometrika
HiScan PRO at native 1000 ppi, over sittings up to seven weeks apart (its `docs/hiscan-methods.md`): 178 of 180
same-finger pairs across sittings above the highest of 2,997 different-finger scores, against 151 for the checked
SIFT, and 96.5 % of 10.2 mm fragments across sittings against 60.4 %. SD302 has no pair from two sittings (every
subject was captured on one day), so these numbers come from one person and do not replace a population study.
A pilot of the same method in the system, trained and tested with only the information of 500 ppi (each image reduced
to half and enlarged back), came within 2 points of the native one on these measures: most of the gain comes
from the learned description and its training, not from detail finer than 500 ppi.

## Reproduce

```bash
python -m fpl3.dense.correspondences validation && python -m fpl3.dense.correspondences train   # project environment
python -m fpl3.dense.train                                                                         # GPU environment
python -m fpl3.dense.score checked-sift      # project environment: from the stored OpenCV SIFT features
python -m fpl3.dense.score dense-cnn         # GPU environment
python -m fpl3.dense.evaluate                # project environment
```
