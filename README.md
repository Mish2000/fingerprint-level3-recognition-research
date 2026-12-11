# Learning from Fingerprint Pores

Fingerprint verification on **native 1000 ppi NIST SD302 live-scan images**,
combining Pore CNN, a learned pore descriptor, with OpenCV SIFT and Pore SIFT, and
Dense CNN, a learned description of the whole print.
Research by **Michael Sirkovich**, under academic supervision.

**[Research overview](docs/research-projects.md)** ·
[Pore CNN](docs/methods/learned-pore-descriptor.md) ·
[Dense CNN](docs/methods/dense-descriptor.md) ·
[Protocol decisions](docs/decisions.md)

## Results

TAR (true-accept rate) at FAR (false-accept rate) **≤ 0.1%**, on subjects held out
from training, early stopping and fusion fitting:

| Method | Rolled vs rolled | Plain vs rolled |
|---|---:|---:|
| OpenCV SIFT + Pore SIFT | 87.4% | 76.5% |
| Pore CNN alone | 96.9% | 85.0% |
| Pore CNN + OpenCV SIFT + Pore SIFT | 98.6% | 91.5% |
| Checked SIFT, a fair SIFT baseline (2026-12-10) | 99.9% | 96.5% |
| **Dense CNN, a learned dense descriptor (2026-12-10)** | **100.0%** | **99.6%** |

Test pairs: **1,000 genuine / 99,000 impostor** rolled comparisons and
**460 / 45,540** plain comparisons. The first three-method fusion rejects
14/1,000 and 39/460 genuine pairs (FRR **1.4% / 8.5%**), with 99/99,000 and
45/45,540 false accepts. A second training seed reaches **99.2% / 93.9% TAR**
with the same fusion. [All methods, counts and intervals](docs/methods/learned-pore-descriptor.md).

Plain vs plain across two scanners (2026-10-19), TAR at FAR ≤ 0.1%: Pore CNN
(second training) reaches **95.1% / 93.4%** (RxJ / QxJ), against
70.8% / 68.1% for OpenCV SIFT and 77.9% / 78.5% for Pore SIFT, on 226 / 423
genuine and 29,628 / 34,623 impostor test pairs.

Dense CNN, the second method of our own (2026-12-10), describes 128 x 128 windows
of the native image at every point of an 8 px grid inside the print (its window
chosen among 32, 64 and 128 on the validation subjects, 2026-12-11), with a
network trained on the 80 training subjects and augmentation for what changes
between two sittings of a finger. Plain vs plain it reaches **99.6% / 96.9%**
(RxJ / QxJ), against 97.3% / 94.3% for the checked SIFT, OpenCV SIFT's features
counted as one-to-one matches that agree with one similarity transform. [Method
and results](docs/methods/dense-descriptor.md).

The checked SIFT, added as a fair baseline, is above Pore CNN in every scenario:
most of the earlier gap between Pore CNN and OpenCV SIFT lies in OpenCV SIFT's
scoring rule. Dense CNN is above the checked SIFT in every scenario, with paired
95% intervals above zero except rolled vs rolled, where both are near 100%.

## What is implemented

- **Data and evaluation:** verified image metadata and exclusions, deterministic
  pair lists, subject separation, resumable runs and paired evaluation.
- **Learning:** automatic correspondence generation, **1,064,023 patches** from
  80 training subjects, a PyTorch pore-description network trained from scratch,
  and 20 validation subjects for early stopping and fusion with Pore CNN.
- **Execution:** one extraction per image, cached descriptors and GPU batch
  matching. OpenCV SIFT, Pore SIFT and Pore CNN were each scored
  on **582,724 pairs**; the reported test evaluation uses 100 held-out subjects.
- **Dense CNN and its baseline (2026-12-10):** 826,703 correspondences from 2,823
  pairs of the training subjects' impressions, aligned by the checked SIFT; a
  network trained from scratch with augmentation for press, dryness, stretch and
  turns; both scored on the 219,740 test and validation pairs; windows of 32,
  64 and 128 compared, 128 kept (2026-12-11).

The descriptor follows Dahia & Pamplona Segundo's published architecture.
The local contribution is its PyTorch implementation, SD302 training-data
pipeline, training, matching execution and controlled evaluation. The
[method note](docs/methods/learned-pore-descriptor.md) describes attribution and
implementation details.

| Code | Responsibility |
|---|---|
| [data](src/fpl3/data) | SD302 readers, manifests, pairs and subject split |
| [algorithms](src/fpl3/algorithms) | OpenCV SIFT and Pore SIFT integrations |
| [method](src/fpl3/method) | Alignment, Pore CNN (the learned pore descriptor) and score fusion |
| [dense](src/fpl3/dense) | The checked SIFT and Dense CNN (the learned dense descriptor) |
| [experiments](src/fpl3/experiments) / [eval](src/fpl3/eval) | Runs, timing, evaluation and result pages |

## Software checks

Core environment, using conda-forge:

```bash
conda create -n fingerprint-level3-recognition-research --override-channels -c conda-forge python=3.12 pip setuptools pytest numpy "opencv=4.13.0"
conda activate fingerprint-level3-recognition-research
pip install -e . --no-deps --no-build-isolation
```

```bash
pytest -m "not dataset"
```

Optional-runtime tests skip when their dependencies are absent. Pore SIFT uses
its [separate environment](environments/pore-sift-requirements.txt); Pore CNN
and Dense CNN tests and execution require the PyTorch GPU environment described in the
[method note](docs/methods/learned-pore-descriptor.md).

Research runs additionally need the local SD302 data, the pinned upstream
components in [algorithm configuration](configs/algorithms.toml), and the
[data configuration](configs/protocol.toml). The dataset must be obtained from
NIST under its own terms. Images, crops, templates, descriptors and weights
remain local; public source and aggregate results can be inspected independently.

## Research context

This is the current research repository (Stage A). The [six-repository overview](docs/research-projects.md)
places it after the earlier application workbench, the completed 500 ppi
benchmark, the synthetic localization study and the historical SD300B Level-3
study, all now archived. The present results concern 1:1 verification; Stage B,
[multimodal-biometric-system](https://github.com/Mish2000/multimodal-biometric-system),
has built them into a system with 1:N identification.

## License

© 2026 Michael Sirkovich. All rights reserved. The code and documentation are
public so that the research can be read, evaluated and cited; using, copying,
modifying or distributing any part of them needs prior written permission. To
ask for it, open an issue in this repository. The upstream components pinned
in the [algorithm configuration](configs/algorithms.toml) and the SD302 data
keep their own licenses and terms.
