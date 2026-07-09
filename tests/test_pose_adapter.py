import numpy as np

from rehab_ai.pose_adapter import CachedFramePose, rep_angles
from rehab_ai.pose_analyzer import PoseAnalyzer


def load(rep):
    return np.load(f"data/poses/ex6/{rep}.npz")["world_landmarks"]


def test_pose_analyzer_runs_on_cached_frame():
    # the adapter must satisfy PoseAnalyzer's Pose interface end to end
    w = load("PM_008_rep01_cam18")
    analyzer = PoseAnalyzer(CachedFramePose(w[0]))
    for name in ("left_knee", "right_knee", "left_hip", "right_hip"):
        val = getattr(analyzer, name)
        assert val is not None
        assert 30.0 < float(val) < 180.0


def test_rep_angles_sourced_from_pose_analyzer():
    # per-frame series must equal what PoseAnalyzer itself reports
    w = load("PM_008_rep01_cam18")
    ang = rep_angles(w)
    for i in (0, 60, 120):
        analyzer = PoseAnalyzer(CachedFramePose(w[i]))
        assert np.isclose(ang["knee_L"][i], analyzer.left_knee)
        assert np.isclose(ang["knee_R"][i], analyzer.right_knee)
        assert np.isclose(ang["hip_L"][i], analyzer.left_hip)
        assert np.isclose(ang["hip_R"][i], analyzer.right_hip)


def test_output_keys_and_shapes():
    w = load("PM_008_rep01_cam18")
    ang = rep_angles(w)
    assert set(ang) == {"knee_L", "knee_R", "knee_mean", "hip_L", "hip_R", "trunk"}
    for v in ang.values():
        assert v.shape == (w.shape[0],)


def test_pm008_rep01_known_values():
    # correct-labeled rep; anchors from the verified Stage 2 spot checks
    ang = rep_angles(load("PM_008_rep01_cam18"))
    standing = np.nanmean(ang["knee_mean"][:5])
    assert abs(standing - 167.3) < 0.5
    assert abs(np.nanmin(ang["knee_mean"]) - 91.1) < 0.5
    assert abs(np.nanmax(ang["trunk"]) - 32.5) < 0.5


def test_pm029_rep06_known_values():
    # incorrect-labeled rep — deeper minimum than the correct rep above
    ang = rep_angles(load("PM_029_rep06_cam18"))
    assert abs(np.nanmean(ang["knee_mean"][:5]) - 144.7) < 0.5
    assert abs(np.nanmin(ang["knee_mean"]) - 65.6) < 0.5


def test_nan_frame_propagates_not_crashes():
    w = load("PM_008_rep01_cam18").copy()
    w[10, :, :] = np.nan  # simulated detection failure
    ang = rep_angles(w)
    assert np.isnan(ang["knee_mean"][10])
    assert not np.isnan(ang["knee_mean"][11])
