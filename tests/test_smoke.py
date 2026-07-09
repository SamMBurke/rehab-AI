import numpy as np


def test_pose_cache_rep_loads():
    d = np.load("data/poses/ex6/PM_008_rep01_cam18.npz")
    assert set(d.keys()) == {
        "image_landmarks", "world_landmarks", "frame_indices",
        "width", "height", "fps",
    }
    assert d["world_landmarks"].shape == (121, 33, 4)
    assert float(d["fps"]) == 30.0


def test_sklearn_importable():
    import sklearn  # noqa: F401
