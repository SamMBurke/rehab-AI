"""Squat-rep phase segmentation off the smoothed mean-knee-angle signal.

Descent = start -> first bottom frame; bottom = frames within `bottom_band`
degrees of the smoothed minimum; ascent = after last bottom frame -> end.
"""
import numpy as np


def nan_moving_avg(x, win=7):
    """NaN-aware centered moving average; NaN only where the window is all-NaN."""
    x = np.asarray(x, dtype=float)
    n, h = len(x), win // 2
    out = np.full(n, np.nan)
    for i in range(n):
        seg = x[max(0, i - h):min(n, i + h + 1)]
        if np.any(~np.isnan(seg)):
            out[i] = np.nanmean(seg)
    return out


def segment(knee_mean, bottom_band=5.0, win=7):
    """Split one rep into descent/bottom/ascent index arrays.

    Returns None when the signal is unusable (all-NaN). The bottom span runs
    from the first to the last frame inside the band, bridging any short gap
    (the one known double-bottom rep, PM_113 rep 15, is spanned conservatively).
    """
    s = nan_moving_avg(knee_mean, win)
    if np.all(np.isnan(s)):
        return None
    i_min = int(np.nanargmin(s))
    with np.errstate(invalid="ignore"):
        bot = np.where(s <= s[i_min] + bottom_band)[0]
    b0, b1 = int(bot.min()), int(bot.max())
    return dict(
        descent=np.arange(0, b0),
        bottom=np.arange(b0, b1 + 1),
        ascent=np.arange(b1 + 1, len(s)),
        i_min=i_min,
        v_min=float(s[i_min]),
        contiguous=bool(np.all(np.diff(bot) == 1)),
        smoothed=s,
    )
