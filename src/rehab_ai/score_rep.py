"""Score one squat rep end to end: pose npz -> PoseAnalyzer joint angles ->
phase features -> trained logistic regression -> correct/incorrect.

Run from the repo root:
    PYTHONPATH=src .venv/Scripts/python -m rehab_ai.score_rep data/poses/ex6/PM_008_rep01_cam18.npz

When the rep belongs to a subject in the committed feature table, the model is
trained with that subject held out (no rep of theirs in training), matching the
LOSO protocol; unknown reps are scored by a model trained on all quality_ok
rows. This is decision support, not a diagnosis.
"""
import argparse

import numpy as np
import pandas as pd

from rehab_ai.evaluation import FEATURES_CSV
from rehab_ai.features import FEATURE_COLUMNS, rep_features
from rehab_ai.models_linear import fit_logreg, predict_logreg


def train_model(features_csv=FEATURES_CSV, exclude_person=None):
    """Fit the logistic regression on quality_ok rows; returns (model, n_train)."""
    df = pd.read_csv(features_csv)
    df = df[df["quality_ok"]]
    if exclude_person is not None:
        df = df[df["person_id"] != exclude_person]
    return fit_logreg(df), len(df)


def score_rep(npz_path, features_csv=FEATURES_CSV):
    """Score one rep npz; returns a result dict, or None if unsegmentable."""
    d = np.load(npz_path)
    feats = rep_features(d["world_landmarks"], float(d["fps"]))
    if feats is None:
        return None

    table = pd.read_csv(features_csv)
    key = str(npz_path).replace("\\", "/")
    row = table[table["pose_path"] == key]
    person = int(row.iloc[0]["person_id"]) if len(row) else None
    true_label = int(row.iloc[0]["correctness"]) if len(row) else None

    model, n_train = train_model(features_csv, exclude_person=person)
    x = pd.DataFrame([feats], columns=FEATURE_COLUMNS)
    pred = int(predict_logreg(model, x)[0])
    return dict(
        features=feats,
        prediction=pred,
        label="correct" if pred == 1 else "incorrect",
        true_label=true_label,
        held_out_person=person,
        n_train=n_train,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", nargs="+", help="pose-cache npz path(s) to score")
    args = parser.parse_args()

    for path in args.npz:
        result = score_rep(path)
        print(f"\n=== {path} ===")
        if result is None:
            print("could not segment this rep (no usable knee-angle signal)")
            continue
        f = result["features"]
        print(f"joint angles: standing knee {f['standing_knee_deg']:.1f} deg, "
              f"min knee {f['min_knee_deg']:.1f} deg, "
              f"peak trunk lean {f['peak_trunk_deg']:.1f} deg")
        print(f"tempo: duration {f['duration_s']:.2f} s, "
              f"descent fraction {f['descent_frac']:.2f}, "
              f"bottom hold {f['bottom_len_s']:.2f} s")
        held = (f"person {result['held_out_person']} held out of training"
                if result["held_out_person"] is not None
                else "rep not in dataset; trained on all subjects")
        print(f"model: logistic regression on {result['n_train']} reps ({held})")
        verdict = f"prediction: {result['label'].upper()}"
        if result["true_label"] is not None:
            truth = "correct" if result["true_label"] == 1 else "incorrect"
            verdict += f" (dataset label: {truth})"
        print(verdict)
    print("\nDecision support only — not a clinical assessment.")


if __name__ == "__main__":
    main()
