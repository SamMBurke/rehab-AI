import shutil

import numpy as np

from rehab_ai.features import FEATURE_COLUMNS
from rehab_ai.score_rep import score_rep

NPZ = "data/poses/ex6/PM_008_rep01_cam18.npz"


def test_scores_known_rep_end_to_end():
    result = score_rep(NPZ)
    assert result["prediction"] in (0, 1)
    assert result["label"] in ("correct", "incorrect")
    assert set(result["features"]) == set(FEATURE_COLUMNS)
    # PM_008 rep 1 is person 1, labeled correct, in the committed table
    assert result["true_label"] == 1
    assert result["held_out_person"] == 1
    # honest scoring: no rep from person 1 in the training rows
    assert 0 < result["n_train"] < 155


def test_unknown_rep_trains_on_all_quality_rows(tmp_path):
    # an npz outside the manifest gets no held-out subject and no true label
    copy = tmp_path / "new_person_rep.npz"
    shutil.copy(NPZ, copy)
    result = score_rep(str(copy))
    assert result["held_out_person"] is None
    assert result["true_label"] is None
    assert result["n_train"] == 155  # all quality_ok rows


def test_unsegmentable_rep_returns_none(tmp_path):
    bad = tmp_path / "all_nan.npz"
    np.savez(bad, world_landmarks=np.full((60, 33, 4), np.nan),
             image_landmarks=np.full((60, 33, 4), np.nan),
             frame_indices=np.arange(60), width=1080, height=1920, fps=30.0)
    assert score_rep(str(bad)) is None
