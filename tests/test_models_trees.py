import numpy as np
import pandas as pd

from rehab_ai.features import FEATURE_COLUMNS
from rehab_ai.models_trees import fit_gbt, importances, predict_gbt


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
    model = fit_gbt(df)
    pred = predict_gbt(model, df)
    assert np.mean(pred == df["correctness"]) > 0.95


def test_handles_nan_features():
    df = make_df()
    df.loc[3, "descent_ascent_ratio"] = np.nan
    model = fit_gbt(df)
    test = make_df(seed=1)
    test.loc[0, "peak_trunk_deg"] = np.nan
    pred = predict_gbt(model, test)
    assert not np.any(pd.isna(pred))


def test_importances_named_signal_dominant_and_normalized():
    model = fit_gbt(make_df())
    imp = importances(model)
    assert set(imp.index) == set(FEATURE_COLUMNS)
    assert imp.idxmax() == "min_knee_deg"
    assert np.isclose(imp.sum(), 1.0)


def test_reproducible():
    df = make_df()
    p1 = predict_gbt(fit_gbt(df), df)
    p2 = predict_gbt(fit_gbt(df), df)
    assert np.array_equal(p1, p2)
