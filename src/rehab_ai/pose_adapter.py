"""Feed the cached pose npz files through the live PoseAnalyzer.

PoseAnalyzer is the single source of joint-angle math for the pipeline; this
module only adapts one cached world-landmarks frame to the Pose interface it
expects (`is_detected` + `get_landmark`) and stacks its per-frame outputs into
the per-rep series the segmentation/feature stages consume.

Trunk inclination is computed here because PoseAnalyzer has no trunk property:
angle between the mid-hip -> mid-shoulder vector and vertical. World y points
DOWN (image convention), so "up" is (0, -1, 0).
"""
from types import SimpleNamespace

import mediapipe as mp
import numpy as np
from mediapipe.python.solutions.pose import PoseLandmark

# PoseAnalyzer resolves mp.tasks.vision.PoseLandmark lazily inside its
# properties; mediapipe 0.10.5 only ships the enum under solutions.pose, so
# alias it rather than editing PoseAnalyzer (same drift-shim approach as the
# lazy drawing-helper lookup in pose.py).
if not hasattr(mp.tasks.vision, "PoseLandmark"):
    mp.tasks.vision.PoseLandmark = PoseLandmark

from rehab_ai.pose_analyzer import PoseAnalyzer  # noqa: E402  (needs the alias first)

L_SHOULDER, R_SHOULDER = int(PoseLandmark.LEFT_SHOULDER), int(PoseLandmark.RIGHT_SHOULDER)
L_HIP, R_HIP = int(PoseLandmark.LEFT_HIP), int(PoseLandmark.RIGHT_HIP)
L_KNEE, R_KNEE = int(PoseLandmark.LEFT_KNEE), int(PoseLandmark.RIGHT_KNEE)

UP = np.array([0.0, -1.0, 0.0])


class CachedFramePose:
    """One cached frame presented through the live Pose interface."""

    def __init__(self, frame_landmarks):
        # (33, 4) row of a pose-cache world_landmarks array: x, y, z, visibility
        self._lm = np.asarray(frame_landmarks, dtype=float)

    @property
    def is_detected(self):
        return not np.all(np.isnan(self._lm[:, :3]))

    def get_landmark(self, pose_landmark):
        if not self.is_detected:
            return None
        x, y, z, vis = self._lm[int(pose_landmark)]
        return SimpleNamespace(x=x, y=y, z=z, visibility=vis, presence=vis)


def _trunk_inclination(frame):
    mid_sh = (frame[L_SHOULDER, :3] + frame[R_SHOULDER, :3]) / 2
    mid_hip = (frame[L_HIP, :3] + frame[R_HIP, :3]) / 2
    v = mid_sh - mid_hip
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v @ UP) / np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def rep_angles(world):
    """Per-frame angle series (degrees) for one rep, via PoseAnalyzer.

    world: (n_frames, 33, 4) world_landmarks array from a pose-cache npz.
    Returns arrays of shape (n_frames,), keys knee_L/knee_R/knee_mean/
    hip_L/hip_R/trunk; undetected frames yield NaN, never an exception.
    """
    w = np.asarray(world, dtype=float)
    n = w.shape[0]
    out = {k: np.full(n, np.nan) for k in
           ("knee_L", "knee_R", "knee_mean", "hip_L", "hip_R", "trunk")}
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(n):
            analyzer = PoseAnalyzer(CachedFramePose(w[i]))
            if not analyzer.pose.is_detected:
                continue
            out["knee_L"][i] = analyzer.left_knee
            out["knee_R"][i] = analyzer.right_knee
            out["hip_L"][i] = analyzer.left_hip
            out["hip_R"][i] = analyzer.right_hip
            out["trunk"][i] = _trunk_inclination(w[i])
        out["knee_mean"] = np.nanmean(np.stack([out["knee_L"], out["knee_R"]]),
                                      axis=0)
    return out
