import numpy as np
import pandas as pd

from rehab_ai.evaluation import fold_metrics, load_eval_table, loso_folds


def test_hygiene_drop_counts():
    df, drops = load_eval_table()
    assert drops == {"n_total": 195, "n_dropped_quality": 40, "n_eval": 155}
    assert len(df) == 155
    assert df["quality_ok"].all()


def test_folds_are_subject_disjoint():
    df, _ = load_eval_table()
    folds = loso_folds(df)
    assert len(folds) == 9  # Person 10 has no squat reps
    for f in folds:
        train_people = set(f["train"]["person_id"])
        test_people = set(f["test"]["person_id"])
        assert test_people == {f["person_id"]}
        assert not train_people & test_people
        assert len(f["train"]) + len(f["test"]) == len(df)
    assert any(f["too_few_flag"] for f in folds if f["person_id"] == 2)


def test_fold_metrics_positive_class_is_incorrect():
    y_true = np.array([1, 1, 0, 0])   # correctness labels
    y_pred = np.array([1, 0, 0, 1])   # predicted correctness
    m = fold_metrics(y_true, y_pred)
    assert m["n"] == 4
    assert np.isclose(m["acc"], 0.5)
    # incorrect (0) as positive: 1 true positive, 1 false positive -> P=0.5, R=0.5
    assert np.isclose(m["precision"], 0.5)
    assert np.isclose(m["recall"], 0.5)
