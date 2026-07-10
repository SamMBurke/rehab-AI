# rehab-AI

Offline squat assessment on the REHAB24-6 dataset: MediaPipe pose extraction,
joint-angle features, and interpretable correct/incorrect scoring with
plain-language feedback. SYDE 660A Group 5.

Key documents:

- [data/SYDE660A_Dataset/PLAN.md](data/SYDE660A_Dataset/PLAN.md) — overall pipeline plan (six modules, validation strategy)
- [data/SYDE660A_Dataset/REPORT.md](data/SYDE660A_Dataset/REPORT.md) — dataset exploration report and the four-stage next-steps plan
- [data/SYDE660A_Dataset/exploration/](data/SYDE660A_Dataset/exploration/) — figures, data-quality report, and the rep manifests that drive the pipeline

## Repo layout

```
src/rehab_ai/            main package
  PoseEstimator, Pose      MediaPipe wrappers
  PoseAnalyzer             joint angles (knee, hip, ankle, shoulder, elbow) from a pose
  pose_extraction.py       Stage 1: cache per-rep landmarks
  pose_adapter.py          feed cached reps through PoseAnalyzer -> per-frame angle series
  segmentation.py          split each rep into descent / bottom / ascent phases
  features.py              per-rep interpretable feature vector
  build_features.py        batch-build the feature table CSV
  evaluation.py            leave-one-subject-out folds, hygiene drops, metrics
  models_rules.py          min-knee threshold rule
  models_linear.py         logistic regression
  models_trees.py          gradient-boosted trees
  run_loso.py              run all models under LOSO, write the results report
  score_rep.py             score a single rep npz end to end
src/config/settings.py   paths to the pretrained MediaPipe models
models/pretrained/       MediaPipe pose_landmarker .task files (lite/full/heavy)
notebooks/               live-webcam pose demo notebooks
tests/                   pytest suite (run from the repo root)
reports/                 generated evaluation reports
data/SYDE660A_Dataset/   REHAB24-6 dataset + exploration outputs (videos NOT in git)
data/poses/ex6/          cached per-rep pose landmarks (committed, ~30MB)
```

## Setup

Requires Python 3.8-3.11 (mediapipe 0.10.5 has no wheels for newer versions).
From the repo root:

```bash
py -3.8 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

## Getting the data

The small annotation files and all exploration outputs (manifests, figures,
reports) are committed, as are the extracted pose landmarks in
`data/poses/ex6/`. **If you only need to work on Stages 2-4 (angles, phase
segmentation, classification), you do not need the videos at all.**

The videos (~2.6GB) are only needed to re-run pose extraction. Download from
Zenodo (REHAB24-6, DOI 10.5281/zenodo.13305826, CC-BY-NC-4.0):

```bash
cd data/SYDE660A_Dataset
curl -L -o videos.zip "https://zenodo.org/records/13305826/files/videos.zip?download=1"
unzip videos.zip        # creates videos/Ex1 ... videos/Ex6
```

## Stage 1: pose extraction

Runs MediaPipe Pose (VIDEO mode) over every annotated Ex6 squat rep listed in
`exploration/manifests/ex6_rep_manifest.csv` and caches landmarks to disk.
Camera choice follows the exploration report: Camera18 for front-orientation
sessions (sagittal view); both cameras for half-profile sessions, with the
higher-visibility one marked primary.

```bash
# from the repo root (~10 min on CPU with the full model)
PYTHONPATH=src .venv/Scripts/python -m rehab_ai.pose_extraction --model full
```

Already-extracted reps are skipped, so an interrupted run resumes where it
left off. `--model lite|full|heavy` trades speed for accuracy.

Outputs:

- `data/poses/ex6/{video_id}_rep{NN}_{cam}.npz` — one file per rep per camera:
  - `image_landmarks` `(n_frames, 33, 4)`: normalized x, y, z, visibility
  - `world_landmarks` `(n_frames, 33, 4)`: metric x, y, z, visibility
  - `frame_indices` plus video `width`/`height`/`fps` metadata
  - frames where detection failed are NaN
- `exploration/manifests/ex6_rep_manifest_pose.csv` — the rep manifest plus
  `pose_camera`, `pose_path`, per-knee visibility, and a `pose_ok` flag
  (false only when *both* knees are poorly visible; in a sagittal view the
  far knee is expected to be occluded).

Load a rep in two lines:

```python
import numpy as np
rep = np.load("data/poses/ex6/PM_008_rep01_cam18.npz")
```

## Stages 2-4a: angles, segmentation, features, and scoring

The cached landmarks are fed through `PoseAnalyzer` (the same joint-angle code
used by the live demo) to produce per-frame knee/hip/trunk angle series. Each
rep is smoothed and segmented into descent / bottom / ascent, reduced to one
interpretable feature vector (depth, trunk lean, tempo, lockout, range of
motion), and scored correct/incorrect. World landmarks (metric, hip-centered)
are used throughout — image landmarks distort angles on the portrait videos.

Everything below runs from the repo root and needs only the committed pose
cache (no videos). Dev dependencies (scikit-learn, scipy, pytest) come with
`requirements.txt`.

```bash
# rebuild the per-rep feature table -> ex6_rep_features.csv
PYTHONPATH=src .venv/Scripts/python -m rehab_ai.build_features

# run all models under leave-one-subject-out CV -> reports/stage4_loso_results.md
PYTHONPATH=src .venv/Scripts/python -m rehab_ai.run_loso

# score a single rep end to end (angles -> features -> prediction)
PYTHONPATH=src .venv/Scripts/python -m rehab_ai.score_rep data/poses/ex6/PM_008_rep01_cam18.npz

# tests
.venv/Scripts/python -m pytest tests/ -v
```

**Evaluation protocol.** Splits are leave-one-subject-out (9 folds, never split
a subject across train/test); low-quality reps are dropped and the count is
printed (40 of 195 → N=155); one subject with too few incorrect reps is flagged
and excluded from the pooled numbers; every accuracy is reported next to the
majority-class baseline on the same rows.

**Current results** (pooled LOSO, majority baseline 64.5%): logistic regression
70.2% (F1 0.61) is the strongest model; gradient-boosted trees 69.5%; the
single min-knee threshold rule 65.2%. The features that separate the classes
are squat depth and forward trunk lean. See
[reports/stage4_loso_results.md](reports/stage4_loso_results.md) for the full
per-fold breakdown and model coefficients.

## Live webcam demo

`notebooks/pose_estimator_test.ipynb` runs the `PoseEstimator` in LIVE_STREAM
mode against your webcam using the same pretrained models.

## Next steps (see REPORT.md for detail)

1. ~~Pose extraction~~ (done — this repo)
2. ~~Joint angle computation (knee, hip, trunk) from cached landmarks~~ (done — `pose_adapter.py` via `PoseAnalyzer`)
3. ~~Phase segmentation within each rep (descent / bottom / ascent)~~ (done — `segmentation.py`)
4. Interpretable classifier (done through the LOSO baseline — `run_loso.py`) + plain-language feedback generation (next)

## Citation / license

REHAB24-6: Cernek, Sedmidubsky, Budikova — SISAP 2024.
Dataset licensed CC-BY-NC-4.0 (academic, non-commercial).
