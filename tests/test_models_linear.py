import numpy as np
import pandas as pd

from rehab_ai.features import FEATURE_COLUMNS
from rehab_ai.models_linear import coefficients, fit_logreg, predict_logreg


def make_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))),
                      columns=FEATURE_COLUMNS)
    df["min_knee_deg"] = np.where(y == 0, 70, 95) + rng.normal(0, 2, n)
    df["correctness"] = y
    return df


def test_learns_separable_signal():
    df = make_df()
    model = fit_logreg(df)
    pred = predict_logreg(model, df)
    assert np.mean(pred == df["correctness"]) > 0.95


def test_handles_nan_features():
    df = make_df()
    df.loc[3, "descent_ascent_ratio"] = np.nan
    model = fit_logreg(df)
    test = make_df(seed=1)
    test.loc[0, "peak_trunk_deg"] = np.nan
    pred = predict_logreg(model, test)
    assert not np.any(pd.isna(pred))


def test_coefficients_named_and_signal_dominant():
    model = fit_logreg(make_df())
    coefs = coefficients(model)
    assert set(coefs.index) == set(FEATURE_COLUMNS)
    assert coefs.abs().idxmax() == "min_knee_deg"
