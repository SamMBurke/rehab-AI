import numpy as np

from rehab_ai.pose_adapter import rep_angles
from rehab_ai.segmentation import nan_moving_avg, segment


def test_moving_avg_handles_nan():
    x = np.array([1.0, np.nan, 3.0, 5.0, 7.0])
    s = nan_moving_avg(x, win=3)
    assert not np.any(np.isnan(s))
    assert np.isclose(s[1], 2.0)  # mean of 1 and 3


def test_synthetic_v_signal_phases():
    # 170 -> 90 -> 170 over 61 frames: a clean squat shape
    down = np.linspace(170, 90, 31)
    up = np.linspace(90, 170, 31)[1:]
    sig = np.concatenate([down, up])
    seg = segment(sig)
    assert seg is not None
    for k in ("descent", "bottom", "ascent"):
        assert len(seg[k]) > 0
    assert seg["descent"][-1] < seg["bottom"][0]
    assert seg["bottom"][-1] < seg["ascent"][0]
    assert len(seg["descent"]) + len(seg["bottom"]) + len(seg["ascent"]) == len(sig)
    assert abs(seg["i_min"] - 30) <= 2


def test_all_nan_returns_none():
    assert segment(np.full(50, np.nan)) is None


def test_real_rep_bottom_roughly_centered():
    w = np.load("data/poses/ex6/PM_008_rep01_cam18.npz")["world_landmarks"]
    seg = segment(rep_angles(w)["knee_mean"])
    frac = seg["i_min"] / len(seg["smoothed"])
    assert 0.35 < frac < 0.65
    # smoothing raises the min slightly vs the raw 91.1; stays in a sane band
    assert 90.0 < seg["v_min"] < 95.0
