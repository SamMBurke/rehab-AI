import numpy as np

from rehab_ai.models_rules import fit_threshold_rule, predict_threshold_rule


def test_recovers_separable_lt_rule():
    # incorrect (0) reps deeper (smaller min knee) than correct (1)
    x = np.array([60, 62, 65, 68, 95, 97, 100, 105], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rule = fit_threshold_rule(x, y)
    assert rule["direction"] == "lt"
    assert 68 < rule["threshold"] <= 95
    assert rule["train_acc"] == 1.0
    assert np.array_equal(predict_threshold_rule(rule, x), y)


def test_recovers_separable_gt_rule():
    # direction must be learned, not assumed
    x = np.array([60, 62, 65, 68, 95, 97, 100, 105], dtype=float)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    rule = fit_threshold_rule(x, y)
    assert rule["direction"] == "gt"
    assert np.array_equal(predict_threshold_rule(rule, x), y)


def test_nan_features_predict_majority():
    rule = dict(threshold=80.0, direction="lt", train_acc=1.0, majority=1)
    pred = predict_threshold_rule(rule, np.array([70.0, np.nan]))
    assert pred[0] == 0
    assert pred[1] == 1  # NaN feature falls back to majority class
