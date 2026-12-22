"""Keypoint cleaning and basic geometry."""
import numpy as np
from scipy.signal import savgol_filter

from .keypoints import IDX


def clean(K, S, min_score=0.3, max_gap=10, smooth_window=7):
    """Drop low-confidence points, fill short gaps linearly, smooth.

    K: (T, J, 2) pixel coords (NaN = missing); S: (T, J) scores.
    Gaps longer than max_gap frames stay NaN.
    """
    K = K.astype(np.float64).copy()
    K[S < min_score] = np.nan
    T = len(K)
    t = np.arange(T)
    for j in range(K.shape[1]):
        for c in range(2):
            x = K[:, j, c]
            ok = ~np.isnan(x)
            if ok.sum() < 2:
                continue
            filled = np.interp(t, t[ok], x[ok])
            # only fill gaps up to max_gap
            gap_len = _gap_lengths(ok)
            fill = ~ok & (gap_len <= max_gap)
            fill &= (t > t[ok][0]) & (t < t[ok][-1])
            x[fill] = filled[fill]
            K[:, j, c] = _smooth_runs(x, smooth_window)
    return K


def _gap_lengths(ok):
    """For each missing frame, the length of the run of missing frames."""
    out = np.zeros(len(ok), dtype=int)
    i = 0
    while i < len(ok):
        if not ok[i]:
            j = i
            while j < len(ok) and not ok[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def _smooth_runs(x, window):
    """Savitzky-Golay smoothing applied to each contiguous non-NaN run."""
    if window < 5:
        return x
    y = x.copy()
    ok = ~np.isnan(x)
    i = 0
    while i < len(x):
        if ok[i]:
            j = i
            while j < len(x) and ok[j]:
                j += 1
            if j - i >= window:
                y[i:j] = savgol_filter(x[i:j], window, 2)
            i = j
        else:
            i += 1
    return y


def P(K, name):
    """(T, 2) trajectory of a named keypoint."""
    return K[:, IDX[name]]


def mid(K, a, b):
    return (P(K, a) + P(K, b)) / 2.0


def torso_length(K):
    """Per-frame neck(mid-shoulder) to mid-hip distance; the body scale used to
    make distances and speeds independent of zoom. Median-filled."""
    d = np.linalg.norm(mid(K, "left_shoulder", "right_shoulder")
                       - mid(K, "left_hip", "right_hip"), axis=1)
    med = np.nanmedian(d) if np.isfinite(d).any() else np.nan
    return np.where(np.isfinite(d), d, med), med


def angle(a, b, c):
    """Angle at b (degrees) formed by points a-b-c, per frame."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1)
                               * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def line_angle(a, b):
    """Orientation (degrees, -180..180) of the line a->b in image coords."""
    d = b - a
    return np.degrees(np.arctan2(d[..., 1], d[..., 0]))


def wrap90(x):
    """Wrap to [-90, 90): the difference between two *undirected* lines.
    Body lines (shoulders, hips) seen side-on can flip direction by 180° in 2D
    when the left/right points swap sides in the image, so they must be
    compared as lines, not as arrows."""
    return (x + 90.0) % 180.0 - 90.0


def unwrap_lines(deg):
    """Unwrap an undirected-line angle series (period 180°)."""
    return np.degrees(np.unwrap(np.radians(deg) * 2.0)) / 2.0


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def speed(xy, fps):
    """Per-frame speed (pixels/s) using central differences."""
    v = np.gradient(xy, axis=0) * fps
    return np.linalg.norm(v, axis=1)
