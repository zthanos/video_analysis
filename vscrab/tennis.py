"""Tennis: stroke detection, rule-based stroke type, per-stroke posture metrics.

All metrics come from 2D keypoints, so angles depend on the camera view.
They are most meaningful for a fixed camera behind the baseline or side-on,
and best compared between strokes of the same video.
"""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import find_peaks

from . import signals as sg
from .keypoints import side


@dataclass
class Stroke:
    index: int
    type: str                 # forehand | backhand | serve_overhead
    type_confidence: float    # 0..1, heuristic
    two_handed: bool
    start_frame: int
    backswing_frame: int      # end of backswing (slowest point before the forward swing)
    impact_frame: int         # frame of peak racket-hand speed (≈ contact)
    end_frame: int
    start_s: float
    impact_s: float
    end_s: float
    peak_wrist_speed: float   # torso lengths / second
    elbow_angle_impact: float           # dominant arm, degrees (180 = straight)
    min_knee_angle_prep: float          # smallest knee angle before impact
    knee_angle_impact: float            # mean of both knees at impact
    trunk_lean_impact: float            # degrees from vertical
    shoulder_hip_separation_max: float  # |shoulder line - hip line|, degrees
    shoulder_turn_range: float          # range of shoulder-line angle, degrees
    wrist_height_impact: float          # torso lengths above mid-hip
    contact_lateral_offset: float       # torso lengths, + = dominant side

    def as_dict(self):
        def clean(v):
            if isinstance(v, float):
                return round(v, 3) if np.isfinite(v) else None
            return v
        return {k: clean(v) for k, v in asdict(self).items()}


def detect_strokes(K, fps, hand="right", min_speed=6.0, min_gap_s=1.0,
                   pre_s=0.8, post_s=0.6):
    """Find swings as peaks of the racket-hand wrist speed.

    Speed is measured in torso lengths per second so the threshold does not
    depend on how big the player is in the frame. Returns a list of
    (start, impact, end) frame indices.
    """
    dom, _ = side(hand)
    torso, _ = sg.torso_length(K)
    v = sg.speed(sg.P(K, f"{dom}_wrist"), fps) / torso
    v = np.nan_to_num(v, nan=0.0)
    peaks, _ = find_peaks(v, height=min_speed,
                          distance=max(1, int(min_gap_s * fps)))
    T = len(K)
    pre, post = int(pre_s * fps), int(post_s * fps)
    return [(max(0, p - pre), int(p), min(T - 1, p + post)) for p in peaks], v


def _lateral(K, f, point, dom, other):
    """Signed lateral offset of `point` from the body midline at frame f,
    along the hip axis pointing to the dominant side, in torso lengths.
    Uses the player's own left/right keypoints, so it does not depend on
    whether the camera sees the player's front or back."""
    hip_dom, hip_oth = sg.P(K, f"{dom}_hip")[f], sg.P(K, f"{other}_hip")[f]
    axis = hip_dom - hip_oth
    n = np.linalg.norm(axis)
    if not np.isfinite(n) or n < 1e-6:
        return np.nan
    center = (sg.mid(K, "left_shoulder", "right_shoulder")[f]
              + sg.mid(K, "left_hip", "right_hip")[f]) / 2
    torso, _ = sg.torso_length(K)
    return float(np.dot(point - center, axis / n) / torso[f])


def backswing_frame(K, start, impact, hand="right"):
    """End of the backswing: the turning point where the racket hand is
    slowest just before the fast forward swing (walk back from contact while
    the speed keeps dropping)."""
    dom, _ = side(hand)
    v = np.nan_to_num(sg.speed(sg.P(K, f"{dom}_wrist"), 30.0), nan=np.inf)
    b = impact
    while b > start and v[b - 1] <= v[b]:
        b -= 1
    return int(b)


def classify(K, start, impact, hand="right"):
    """Rule-based stroke type.

    - serve_overhead: racket wrist clearly above the head at contact.
    - forehand / backhand: on which side of the body the racket hand is during
      the backswing (the slowest point between start and contact).
    Returns (type, confidence, two_handed).
    """
    dom, other = side(hand)
    torso, _ = sg.torso_length(K)
    wd = sg.P(K, f"{dom}_wrist")
    wo = sg.P(K, f"{other}_wrist")
    head_y = sg.P(K, "head")[impact, 1]
    if not np.isfinite(head_y):
        head_y = sg.P(K, "nose")[impact, 1]
    above = (head_y - wd[impact, 1]) / torso[impact]  # image y grows downward
    hands_gap = np.nanmedian(np.linalg.norm(wd[start:impact + 1]
                                            - wo[start:impact + 1], axis=1)
                             / torso[start:impact + 1])
    two_handed = bool(np.isfinite(hands_gap) and hands_gap < 0.35)

    if np.isfinite(above) and above > 0.15:
        return "serve_overhead", float(min(1.0, 0.5 + above)), two_handed

    b = backswing_frame(K, start, impact, hand)
    if not np.isfinite(wd[b]).all():
        return "unknown", 0.0, two_handed
    lat = _lateral(K, b, wd[b], dom, other)
    if not np.isfinite(lat):
        return "unknown", 0.0, two_handed
    kind = "forehand" if lat > 0 else "backhand"
    if two_handed and kind == "forehand" and abs(lat) < 0.3:
        kind = "backhand"  # two hands near the midline: usually a 2H backhand
    return kind, float(min(1.0, 0.5 + abs(lat))), two_handed


def series(K, fps, hand="right"):
    """Per-frame posture signals for the whole video (arrays of length T)."""
    dom, other = side(hand)
    torso, _ = sg.torso_length(K)
    sh_d, sh_o = sg.P(K, f"{dom}_shoulder"), sg.P(K, f"{other}_shoulder")
    hp_d, hp_o = sg.P(K, f"{dom}_hip"), sg.P(K, f"{other}_hip")
    neck = sg.mid(K, "left_shoulder", "right_shoulder")
    pelvis = sg.mid(K, "left_hip", "right_hip")
    trunk = neck - pelvis
    wrist = sg.P(K, f"{dom}_wrist")
    sh_line = sg.line_angle(sh_o, sh_d)
    hp_line = sg.line_angle(hp_o, hp_d)
    knee = {s_: sg.angle(sg.P(K, f"{s_}_hip"), sg.P(K, f"{s_}_knee"),
                         sg.P(K, f"{s_}_ankle")) for s_ in ("left", "right")}
    return {
        "wrist_speed": sg.speed(wrist, fps) / torso,
        "elbow": sg.angle(sh_d, sg.P(K, f"{dom}_elbow"), wrist),
        "other_elbow": sg.angle(sh_o, sg.P(K, f"{other}_elbow"),
                                sg.P(K, f"{other}_wrist")),
        "knee_left": knee["left"], "knee_right": knee["right"],
        "trunk_lean": np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1])),
        "shoulder_line": sh_line, "hip_line": hp_line,
        "separation": np.abs(sg.wrap180(sh_line - hp_line)),
        "shoulder_width": np.linalg.norm(sh_d - sh_o, axis=1) / torso,
        "wrist_height": (pelvis[:, 1] - wrist[:, 1]) / torso,
        "wrist_lateral": np.array([_lateral(K, f, wrist[f], dom, other)
                                   if np.isfinite(wrist[f]).all() else np.nan
                                   for f in range(len(K))]),
    }


def _f(x):
    return float(x) if np.isfinite(x) else float("nan")


def _nanmin(x):
    return _f(np.nanmin(x)) if np.isfinite(x).any() else float("nan")


def _nanmax(x):
    return _f(np.nanmax(x)) if np.isfinite(x).any() else float("nan")


def stroke_metrics(sr, start, impact, end):
    w = slice(start, end + 1)
    prep = slice(start, impact + 1)
    knees = np.stack([sr["knee_left"], sr["knee_right"]], axis=1)
    sh = sr["shoulder_line"][w]
    sh = sh[np.isfinite(sh)]
    return dict(
        elbow_angle_impact=_f(sr["elbow"][impact]),
        min_knee_angle_prep=_nanmin(knees[prep]),
        knee_angle_impact=_f(np.nanmean(knees[impact])) if np.isfinite(knees[impact]).any() else float("nan"),
        trunk_lean_impact=_f(sr["trunk_lean"][impact]),
        shoulder_hip_separation_max=_nanmax(sr["separation"][prep]),
        shoulder_turn_range=_f(np.ptp(np.degrees(np.unwrap(np.radians(sh))))) if sh.size else float("nan"),
        wrist_height_impact=_f(sr["wrist_height"][impact]),
        contact_lateral_offset=_f(sr["wrist_lateral"][impact]),
    )


def phase(stroke, f):
    if f < stroke.backswing_frame:
        return "preparation"
    if f <= stroke.impact_frame:
        return "forward_swing" if f < stroke.impact_frame else "impact"
    return "follow_through"


def analyze(K, fps, hand="right", min_speed=6.0, min_gap_s=1.0):
    """Full tennis analysis on cleaned keypoints K (T, 26, 2)."""
    windows, wrist_speed = detect_strokes(K, fps, hand, min_speed, min_gap_s)
    sr = series(K, fps, hand)
    strokes = []
    for n, (s, p, e) in enumerate(windows):
        kind, conf, two = classify(K, s, p, hand)
        m = stroke_metrics(sr, s, p, e)
        bs = backswing_frame(K, s, p, hand)
        strokes.append(Stroke(
            index=n + 1, type=kind, type_confidence=conf, two_handed=two,
            start_frame=s, backswing_frame=bs, impact_frame=p, end_frame=e,
            start_s=s / fps, impact_s=p / fps, end_s=e / fps,
            peak_wrist_speed=float(wrist_speed[p]), **m))
    return strokes, sr


def summarize(strokes):
    """Averages per stroke type."""
    out = {}
    keys = ["peak_wrist_speed", "elbow_angle_impact", "min_knee_angle_prep",
            "knee_angle_impact", "trunk_lean_impact",
            "shoulder_hip_separation_max", "shoulder_turn_range",
            "wrist_height_impact", "contact_lateral_offset"]
    for t in sorted({s.type for s in strokes}):
        group = [s for s in strokes if s.type == t]
        out[t] = {"count": len(group)}
        for k in keys:
            vals = np.array([getattr(s, k) for s in group], dtype=float)
            out[t][k + "_mean"] = (round(float(np.nanmean(vals)), 3)
                                   if np.isfinite(vals).any() else None)
    return out
