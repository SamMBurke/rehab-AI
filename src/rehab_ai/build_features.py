"""Build the per-rep feature table from the cached pose npz files.

Run from the repo root:
    PYTHONPATH=src .venv/Scripts/python -m rehab_ai.build_features
Writes exploration/manifests/ex6_rep_features.csv (committed derived artifact).
"""
import numpy as np
import pandas as pd

from rehab_ai.features import FEATURE_COLUMNS, rep_features

MANIFEST = "data/SYDE660A_Dataset/exploration/manifests/ex6_rep_manifest_pose.csv"
OUT_CSV = "data/SYDE660A_Dataset/exploration/manifests/ex6_rep_features.csv"

PASSTHROUGH_COLUMNS = [
    "video_id", "repetition_number", "person_id", "correctness",
    "quality_ok", "cam17_orientation", "pose_camera", "pose_path", "n_frames",
]


def build_feature_table(manifest_path=MANIFEST):
    man = pd.read_csv(manifest_path)
    rows = []
    for _, rep in man.iterrows():
        d = np.load(rep.pose_path)
        feats = rep_features(d["world_landmarks"], float(d["fps"]))
        if feats is None:
            raise RuntimeError(f"segmentation failed for {rep.pose_path}")
        row = {c: rep[c] for c in PASSTHROUGH_COLUMNS}
        row.update(feats)
        rows.append(row)
    return pd.DataFrame(rows, columns=PASSTHROUGH_COLUMNS + FEATURE_COLUMNS)


def main():
    df = build_feature_table()
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}: {len(df)} reps")
    means = df.groupby("correctness")[["min_knee_deg", "knee_rom_deg",
                                       "peak_trunk_deg"]].mean().round(1)
    print("class means (sanity, in-sample — NOT a result):")
    print(means)


if __name__ == "__main__":
    main()
