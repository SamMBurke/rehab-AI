import numpy as np

from rehab_ai.features import FEATURE_COLUMNS, rep_features


def test_real_rep_feature_values():
    d = np.load("data/poses/ex6/PM_008_rep01_cam18.npz")
    f = rep_features(d["world_landmarks"], float(d["fps"]))
    assert set(f) == set(FEATURE_COLUMNS)
    assert abs(f["standing_knee_deg"] - 167.3) < 0.5
    assert 90.0 < f["min_knee_deg"] < 95.0          # smoothed minimum
    assert abs(f["peak_trunk_deg"] - 32.5) < 0.5
    assert abs(f["duration_s"] - 121 / 30.0) < 1e-6
    assert 0.0 < f["descent_frac"] < 1.0
    assert f["knee_rom_deg"] > 60.0
    assert f["bottom_len_s"] > 0.0
    assert f["descent_speed_deg_s"] > 0.0
    # a correct rep returns close to standing
    assert f["lockout_deficit_deg"] < 10.0


def test_all_nan_rep_returns_none():
    w = np.full((60, 33, 4), np.nan)
    assert rep_features(w, 30.0) is None


def test_asymmetry_gated_out_when_far_knee_occluded():
    # front-orientation sagittal rep: right (far) knee visibility ~0.40 < gate,
    # so the L-R asymmetry is an occlusion artifact and must be suppressed
    d = np.load("data/poses/ex6/PM_008_rep01_cam18.npz")
    f = rep_features(d["world_landmarks"], float(d["fps"]))
    assert np.isnan(f["knee_asym_max_deg"])
    # depth is sagittal-measurable and must NOT be gated
    assert not np.isnan(f["min_knee_deg"])


def test_asymmetry_kept_when_both_knees_visible():
    # half-profile rep: both knees visible (>=0.94), asymmetry is measurable
    d = np.load("data/poses/ex6/PM_008_rep18_cam17.npz")
    f = rep_features(d["world_landmarks"], float(d["fps"]))
    assert not np.isnan(f["knee_asym_max_deg"])
    assert f["knee_asym_max_deg"] >= 0.0
