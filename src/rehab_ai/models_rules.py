"""Single-feature threshold rule as an interpretable first model.

Threshold AND direction are fit on the training fold only; the measured
fault direction in this dataset (incorrect reps tend to be DEEPER) is the
opposite of the naive prior, so direction is never hard-coded.
"""
import numpy as np


def fit_threshold_rule(x_train, y_train):
    x = np.asarray(x_train, dtype=float)
    y = np.asarray(y_train).astype(int)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    majority = int(np.bincount(y).argmax())
    best = dict(threshold=np.nan, direction="lt", train_acc=-1.0,
                majority=majority)
    for t in np.arange(np.floor(x.min()), np.ceil(x.max()) + 1):
        for direction in ("lt", "gt"):
            flagged = (x < t) if direction == "lt" else (x > t)
            pred = np.where(flagged, 0, 1)  # flagged -> incorrect
            acc = float(np.mean(pred == y))
            if acc > best["train_acc"]:
                best = dict(threshold=float(t), direction=direction,
                            train_acc=acc, majority=majority)
    return best


def predict_threshold_rule(rule, x):
    x = np.asarray(x, dtype=float)
    if rule["direction"] == "lt":
        flagged = x < rule["threshold"]
    else:
        flagged = x > rule["threshold"]
    pred = np.where(flagged, 0, 1)
    return np.where(np.isnan(x), rule.get("majority", 1), pred)
