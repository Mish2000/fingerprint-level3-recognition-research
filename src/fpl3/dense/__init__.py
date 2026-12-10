"""Dense CNN and the checked SIFT baseline (decision record 2026-12-10, F6 and F7).

- `geometry`: the checked SIFT: OpenCV SIFT keypoints, mutual one-to-one matches that pass the ratio test, and the
  inliers of one similarity transform with a scale that suits two native 1000 ppi impressions (F6). It is the fair
  Level-2 baseline, and it aligns impressions for Dense CNN's training data.
- `network`: Dense CNN's description network and its training augmentation (F7).
- `correspondences`, `train`: training data from development subjects only, and training (R7).
- `matcher`: describing a print on a dense grid and comparing two prints.
- `score`, `evaluate`: scores of both methods on the evaluation pairs, and their evaluation (E2 to E4).
"""
