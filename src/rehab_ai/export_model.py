import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "standing_knee_deg", "min_knee_deg", "knee_rom_deg",
    "peak_trunk_deg", "trunk_at_bottom_deg", "hip_at_bottom_deg",
    "final_knee_deg", "lockout_deficit_deg",
    "duration_s", "descent_frac", "descent_ascent_ratio",
    "bottom_len_s", "descent_speed_deg_s", "knee_asym_max_deg",
]

ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = ROOT / "data/SYDE660A_Dataset/exploration/manifests/ex6_rep_features.csv"
OUT_JSON = ROOT / "ios/RehabAI/Resources/squat_model.json"

def main():
    df = pd.read_csv(FEATURES_CSV)
    df = df[df["quality_ok"]].reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df["correctness"].astype(int)

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    model.fit(X, y)

    imputer = model.named_steps["impute"]
    scaler = model.named_steps["scale"]
    clf = model.named_steps["clf"]

    payload = {
        "features": FEATURE_COLUMNS,
        "medians": imputer.statistics_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "classes": clf.classes_.tolist(),
        "n_train": int(len(df)),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # sanity: resubstitution accuracy ( just a smoke test)
    acc = float((model.predict(X) == y).mean())
    print(f"trained on {len(df)} quality_ok reps")
    print(f"resubstitution accuracy: {acc:.3f} (sanity check only)")
    print("top coefficients (standardized, + = pushes toward CORRECT):")
    for name, c in sorted(zip(FEATURE_COLUMNS, clf.coef_[0]),
                          key=lambda t: -abs(t[1]))[:6]:
        print(f"  {name:>22}: {c:+.3f}")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
