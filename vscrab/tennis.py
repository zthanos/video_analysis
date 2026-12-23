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

PRE_S, POST_S = 0.8, 0.6   # stroke window before and after contact
# Below these apparent widths (torso lengths) the direction of the shoulder or
# hip line is noise: its two points almost overlap in the image.
MIN_SHOULDER_WIDTH, MIN_HIP_WIDTH = 0.25, 0.15


@dataclass
class Stroke:
    index: int
    type: str                 # forehand | backhand | serve_overhead
    type_confidence: float    # 0..1, heuristic
    two_handed: bool
    start_frame: int
    backswing_frame: int      # end of backswing (slowest point before the forward swing)
    impact_frame: int         # estimated ball contact
    contact_source: str       # ball+racket | ball+wrist | wrist_speed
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
                   pre_s=PRE_S, post_s=POST_S):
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


def backswing_frame(K, start, peak, hand="right", fps=30.0):
    """End of the backswing: the slow turning point just before the fast
    forward swing. Walk back from the speed peak until the racket hand is
    clearly slow (< 35% of the peak), then on to the local minimum."""
    dom, _ = side(hand)
    v = np.nan_to_num(sg.speed(sg.P(K, f"{dom}_wrist"), fps), nan=0.0)
    vp = v[peak]
    b = peak
    while b > start and v[b] > 0.35 * vp:
        b -= 1
    while b > start and v[b - 1] <= v[b]:
        b -= 1
    return int(b)


def refine_contact(K, objects, peak, fps, hand="right", before_s=0.4,
                   after_s=0.25):
    """Estimate the ball contact frame around a wrist-speed peak.

    Uses the YOLO ball and racket detections: contact = the frame where the
    ball is closest to the racket head (or, with no racket found, to the
    racket hand). Falls back to the wrist-speed peak when the ball is not
    seen close enough. Returns (frame, source).
    """
    if not objects:
        return int(peak), "wrist_speed"
    dom, _ = side(hand)
    torso, _ = sg.torso_length(K)
    wrist = sg.P(K, f"{dom}_wrist")
    T = len(K)
    best = (np.inf, None, None)
    for f in range(max(0, peak - int(before_s * fps)),
                   min(T, peak + int(after_s * fps) + 1)):
        w, obj = wrist[f], objects[f]
        if not np.isfinite(w).all() or not obj["balls"]:
            continue
        ref, src, thr = w, "ball+wrist", 2.5
        rk = [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in obj["rackets"]]
        if rk:
            rc = min(rk, key=lambda c: np.hypot(c[0] - w[0], c[1] - w[1]))
            if np.hypot(rc[0] - w[0], rc[1] - w[1]) / torso[f] < 2.0:
                ref, src, thr = np.array(rc), "ball+racket", 1.0
        d = min(np.hypot(bx - ref[0], by - ref[1]) for bx, by, _ in obj["balls"]) / torso[f]
        if d < thr and d / thr < best[0]:
            best = (d / thr, f, src)
    if best[1] is None:
        return int(peak), "wrist_speed"
    return int(best[1]), best[2]


def guard_contact(sr, contact, fps, back_s=0.4, min_elbow=90.0):
    """Keep a wrist-speed contact out of the follow-through.

    With small, blurry players the wrist-speed peak sometimes lands in the
    follow-through, where the arm is folded over the shoulder (elbow angle
    far below 90°) and the pose is often unreliable. In that case take the
    fastest earlier frame (within back_s) with an open arm instead."""
    el, v = sr["elbow"], np.nan_to_num(sr["wrist_speed"], nan=0.0)
    if np.isfinite(el[contact]) and el[contact] >= min_elbow:
        return contact
    lo = max(0, contact - int(back_s * fps))
    cand = [f for f in range(lo, contact) if np.isfinite(el[f]) and el[f] >= min_elbow]
    return max(cand, key=lambda f: v[f]) if cand else contact


def classify(K, start, peak, impact, hand="right", fps=30.0):
    """Rule-based stroke type, built to survive side and diagonal views.

    - serve_overhead: racket wrist clearly above the head at contact.
    - forehand / backhand: mainly from the hands during the preparation.
      In a backhand (one- or two-handed) the free hand stays on the racket,
      so the wrists stay close; in a forehand the free hand leaves the racket
      and goes out in front, away from the racket hand. The side of the body the racket hand is on
      (along the hip axis) is added only as far as the hips are visible apart
      (side-on, the hip axis collapses and its sign is unreliable).
    Returns (type, confidence, two_handed).
    """
    dom, other = side(hand)
    torso, _ = sg.torso_length(K)
    wd = sg.P(K, f"{dom}_wrist")
    wo = sg.P(K, f"{other}_wrist")
    gap = np.linalg.norm(wd - wo, axis=1) / torso
    head_y = sg.P(K, "head")[impact, 1]
    if not np.isfinite(head_y):
        head_y = sg.P(K, "nose")[impact, 1]
    above = (head_y - wd[impact, 1]) / torso[impact]  # image y grows downward
    b = min(backswing_frame(K, start, peak, hand, fps), max(start, impact - 1))
    swing_gap = gap[b:impact + 1]
    two_handed = bool(np.isfinite(swing_gap).any() and np.nanmedian(swing_gap) < 0.35)

    if np.isfinite(above) and above > 0.15:
        return "serve_overhead", float(min(1.0, 0.5 + above)), two_handed

    # Widest hand gap during the preparation (0.6 s to 0.15 s before
    # contact): in a forehand the free hand leaves the racket and points
    # forward at some point; in a backhand it stays on the racket until the
    # forward swing (one-handed) or throughout (two-handed).
    g = gap[max(start, impact - int(0.6 * fps)):max(start + 1, impact - int(0.15 * fps))]
    gap_b = np.nanmax(g) if np.isfinite(g).any() else np.nan
    hands = float(np.clip((gap_b - 0.7) / 0.3, -1, 1)) if np.isfinite(gap_b) else 0.0
    lat = _lateral(K, b, wd[b], dom, other) if np.isfinite(wd[b]).all() else np.nan
    hip_ratio = (np.linalg.norm(sg.P(K, f"{dom}_hip")[b] - sg.P(K, f"{other}_hip")[b])
                 / torso[b])
    rel = float(np.clip((hip_ratio - 0.15) / 0.3, 0, 1)) * 0.7 if np.isfinite(hip_ratio) else 0.0
    side_term = float(np.clip(lat / 0.5, -1, 1)) * rel if np.isfinite(lat) else 0.0
    score = hands + side_term
    if score == 0.0 and not np.isfinite(gap_b):
        return "unknown", 0.0, two_handed
    kind = "forehand" if score > 0 else "backhand"
    return kind, float(min(1.0, 0.5 + abs(score) / 2)), two_handed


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
        # A line's direction is meaningless when its two points (almost)
        # overlap in the image, as happens side-on: mask those frames.
        "separation": np.where(
            (np.linalg.norm(sh_d - sh_o, axis=1) / torso >= MIN_SHOULDER_WIDTH)
            & (np.linalg.norm(hp_d - hp_o, axis=1) / torso >= MIN_HIP_WIDTH),
            np.abs(sg.wrap90(sh_line - hp_line)), np.nan),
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
    sh = sh[np.isfinite(sh) & (sr["shoulder_width"][w] >= MIN_SHOULDER_WIDTH)]
    return dict(
        elbow_angle_impact=_f(sr["elbow"][impact]),
        min_knee_angle_prep=_nanmin(knees[prep]),
        knee_angle_impact=_f(np.nanmean(knees[impact])) if np.isfinite(knees[impact]).any() else float("nan"),
        trunk_lean_impact=_f(sr["trunk_lean"][impact]),
        shoulder_hip_separation_max=_nanmax(sr["separation"][prep]),
        shoulder_turn_range=_f(min(180.0, np.ptp(sg.unwrap_lines(sh)))) if sh.size >= 3 else float("nan"),
        wrist_height_impact=_f(sr["wrist_height"][impact]),
        contact_lateral_offset=_f(sr["wrist_lateral"][impact]),
    )


def phase(stroke, f):
    if f < stroke.backswing_frame:
        return "preparation"
    if f <= stroke.impact_frame:
        return "forward_swing" if f < stroke.impact_frame else "impact"
    return "follow_through"


def analyze(K, fps, hand="right", min_speed=6.0, min_gap_s=1.0,
            objects=None, pre_s=PRE_S, post_s=POST_S):
    """Full tennis analysis on cleaned keypoints K (T, 26, 2).
    objects: optional per-frame ball/racket detections for the contact."""
    windows, wrist_speed = detect_strokes(K, fps, hand, min_speed, min_gap_s,
                                          pre_s, post_s)
    sr = series(K, fps, hand)
    T = len(K)
    strokes = []
    for n, (s0, peak, _) in enumerate(windows):
        contact, src = refine_contact(K, objects, peak, fps, hand)
        if src == "wrist_speed":
            guarded = guard_contact(sr, contact, fps)
            if guarded != contact:  # the peak was in the follow-through
                contact = peak = guarded
        s = max(0, contact - int(pre_s * fps))
        e = min(T - 1, contact + int(post_s * fps))
        kind, conf, two = classify(K, s, peak, contact, hand, fps)
        bs = min(backswing_frame(K, s, peak, hand, fps), max(s, contact - 1))
        m = stroke_metrics(sr, s, contact, e)
        strokes.append(Stroke(
            index=n + 1, type=kind, type_confidence=conf, two_handed=two,
            start_frame=s, backswing_frame=bs, impact_frame=contact,
            contact_source=src, end_frame=e,
            start_s=s / fps, impact_s=contact / fps, end_s=e / fps,
            peak_wrist_speed=float(np.nanmax(wrist_speed[s:e + 1])), **m))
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
