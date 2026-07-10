"""One interpretable feature vector per squat rep.

Every feature maps to a fault hypothesis (depth, lean, tempo, lockout,
asymmetry) so classifier weights and rule thresholds stay explainable.
knee_asym_max_deg is view-confounded in sagittal sessions (far-knee occlusion)
and must only be interpreted alongside the session orientation column.
"""
import numpy as np

from rehab_ai.pose_adapter import L_KNEE, R_KNEE, rep_angles
from rehab_ai.segmentation import segment

# Per-knee mean visibility below which the far knee is treated as occluded and
# bilateral (left-right) features are suppressed. The two Ex6 view groups are
# physically separated with an empty gap between them — front-orientation
# sagittal reps have far-knee visibility 0.27-0.65, half-profile reps 0.89-0.99
# so 0.7 is a visibility floor sitting in that gap, not a label-tuned value.
KNEE_VIS_GATE = 0.7

FEATURE_COLUMNS = [
    "standing_knee_deg", "min_knee_deg", "knee_rom_deg",
    "peak_trunk_deg", "trunk_at_bottom_deg", "hip_at_bottom_deg",
    "final_knee_deg", "lockout_deficit_deg",
    "duration_s", "descent_frac", "descent_ascent_ratio",
    "bottom_len_s", "descent_speed_deg_s", "knee_asym_max_deg",
]


def rep_features(world, fps):
    """Compute the per-rep feature dict; None if the rep cannot be segmented."""
    ang = rep_angles(world)
    seg = segment(ang["knee_mean"])
    if seg is None:
        return None
    n = len(ang["knee_mean"])
    i_min = seg["i_min"]

    # View/visibility gate: bilateral asymmetry is only trustworthy when BOTH
    # knees are visible. In a sagittal view the far knee is occluded, so its
    # angle is estimation noise and the L-R difference is an artifact, therefore I gate it.
    vis = np.asarray(world, dtype=float)[:, :, 3]
    with np.errstate(invalid="ignore"):
        knee_vis_min = float(min(np.nanmean(vis[:, L_KNEE]),
                                 np.nanmean(vis[:, R_KNEE])))
    asym_measurable = knee_vis_min >= KNEE_VIS_GATE

    standing = float(np.nanmean(ang["knee_mean"][:5]))
    v_min = seg["v_min"]
    final = float(np.nanmean(ang["knee_mean"][-5:]))
    n_desc, n_asc = len(seg["descent"]), len(seg["ascent"])
    desc_s = n_desc / fps

    with np.errstate(invalid="ignore"):
        hip_bottom = float(np.nanmean([ang["hip_L"][i_min], ang["hip_R"][i_min]]))
        asym = (float(np.nanmax(np.abs(ang["knee_L"] - ang["knee_R"])))
                if asym_measurable else np.nan)

    return dict(
        standing_knee_deg=standing,
        min_knee_deg=v_min,
        knee_rom_deg=standing - v_min,
        peak_trunk_deg=float(np.nanmax(ang["trunk"])),
        trunk_at_bottom_deg=float(ang["trunk"][i_min]),
        hip_at_bottom_deg=hip_bottom,
        final_knee_deg=final,
        lockout_deficit_deg=standing - final,
        duration_s=n / fps,
        descent_frac=n_desc / n,
        descent_ascent_ratio=n_desc / n_asc if n_asc else np.nan,
        bottom_len_s=len(seg["bottom"]) / fps,
        descent_speed_deg_s=(standing - v_min) / desc_s if desc_s else np.nan,
        knee_asym_max_deg=asym,
    )
