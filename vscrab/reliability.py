"""How far each tennis metric can be trusted, 0..1, with reason codes.

It judges the measurement, never the player's technique. Every known problem
gives a factor 0..1; the reliability is their product, and the codes of the
factors that lowered it noticeably are the reasons. The thresholds are chosen
by hand: there is no ground truth yet, so 0.8 does not mean "right 80% of the
time". CONTRACT.md describes the same rules for readers: keep both in step.
"""
from dataclasses import dataclass, field

import numpy as np

from . import signals as sg
from . import tennis
from .keypoints import IDX, side

MIN_SCORE = 0.3        # signals.clean drops points below this
GOOD_SCORE = 0.6
SMOOTH = 3             # frames on each side that the smoothing mixes in
MIN_USABLE = 0.5       # share of a window that must be measurable
SWAPPED = 0.3
PROJECTION = 0.3
BASE = 0.9             # one camera, no ground truth: nothing is ever certain
FULL_FPS = 60.0
WIDE_CONTACT_S = 0.07  # contact error when the ball was not seen
REPORT_BELOW = 0.9     # factors above this are not worth a reason code
# Change that makes a value useless, per unit
TOLERANCE = {"deg": 30.0, "torso_lengths": 0.5}
# Apparent width, in torso lengths, where a body line becomes steady
FULL_SHOULDERS, FULL_HIPS = 0.5, 0.35

UNITS = {
    "peak_wrist_speed": "torso_lengths_per_s",
    "elbow_angle_impact": "deg",
    "min_knee_angle_prep": "deg",
    "knee_angle_impact": "deg",
    "trunk_lean_impact": "deg",
    "shoulder_hip_separation_max": "deg",
    "shoulder_turn_range": "deg",
    "wrist_height_impact": "torso_lengths",
    "contact_lateral_offset": "torso_lengths",
}
SHOULDERS, HIPS = ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")
TORSO = SHOULDERS + HIPS
PAIRS = [("left_" + p, "right_" + p) for p in ("shoulder", "elbow", "hip", "knee", "ankle")]


@dataclass
class Measure:
    value: float | None
    reliability: float
    reasons: list = field(default_factory=list)
    frame: int | None = None


def _ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0, 1)) if np.isfinite(x) else 0.0


class Assessor:
    """K_raw, S: pose output. K: cleaned points. sr: tennis.series(K, ...)."""

    def __init__(self, K_raw, S, K, sr, fps, hand="right"):
        self.S, self.K, self.sr, self.fps = S, K, sr, fps
        self.dom, _ = side(hand)
        self.torso, _ = sg.torso_length(K)
        self.hip_width = self._length(*HIPS)
        self.line_ok = {
            "shoulders": sr["shoulder_width"] >= tennis.MIN_SHOULDER_WIDTH,
            "hips": self.hip_width >= tennis.MIN_HIP_WIDTH}
        self.swaps = {pair: self._swaps(K_raw, *pair) for pair in PAIRS}
        # Shoulders and hips pointing in opposite directions while both are
        # clearly visible: one of the two pairs has left and right exchanged.
        self.opposed = (np.abs(sg.wrap180(sr["shoulder_line"] - sr["hip_line"])) > 90) \
            & self.line_ok["shoulders"] & self.line_ok["hips"]

    def _length(self, a, b):
        return np.linalg.norm(sg.P(self.K, a) - sg.P(self.K, b), axis=1) / self.torso

    def _swaps(self, K, left, right):
        """Frames where left and right continue each other's path better than
        their own, although they are clearly apart."""
        L, R = sg.P(K, left), sg.P(K, right)

        def step(a, b):
            return np.linalg.norm(a[1:] - b[:-1], axis=1)
        apart = np.linalg.norm(L - R, axis=1) / self.torso > 0.15
        out = np.zeros(len(K), bool)
        out[1:] = (step(L, R) + step(R, L) < 0.5 * (step(L, L) + step(R, R))) \
            & apart[1:] & apart[:-1]
        return out

    # --------------------------------------------------------- factors ----

    def _points(self, names, w):
        """low_keypoint_score, interpolated for these points in window w."""
        s = self.S[w][:, [IDX[n] for n in names]].min(axis=1)
        seen = s >= MIN_SCORE
        score = _ramp(np.median(s[seen]), MIN_SCORE, GOOD_SCORE) if seen.any() else 0.0
        return {"low_keypoint_score": score, "interpolated": float(seen.mean())}

    def _swapped(self, names, w, lines=False):
        hit = any(self.swaps[p][w].any() for p in PAIRS if set(p) & set(names))
        return {"side_swap": SWAPPED if hit or (lines and self.opposed[w].any()) else 1.0}

    def _limb(self, f, *segments):
        """A limb pointing at the camera looks short and its angle is not the
        real one. Compared with its (nearly) longest look in this video."""
        worst = 1.0
        for a, b in segments:
            d = self._length(a, b)
            if np.isfinite(d).any():
                worst = min(worst, _ramp(d[f] / np.nanpercentile(d, 95), 0.3, 0.7))
        return {"foreshortened": worst}

    def _contact(self, key, stroke):
        """How much the value moves if contact is some frames off."""
        def change(k):
            now = getattr(stroke, key)
            moved = [tennis.stroke_metrics(self.sr, stroke.start_frame, p, stroke.end_frame)[key]
                     for p in (max(stroke.start_frame, stroke.impact_frame - k),
                               min(stroke.end_frame, stroke.impact_frame + k))]
            d = np.abs(np.array(moved) - now)
            return float(np.nanmax(d)) if np.isfinite(d).any() else np.inf
        tol = TOLERANCE[UNITS[key]]
        one = change(1)
        out = {"low_fps": 1 - _ramp(one, 0, tol)}
        if stroke.contact_source == "wrist_speed" and np.isfinite(one):
            wide = change(max(2, round(WIDE_CONTACT_S * self.fps)))
            out["uncertain_contact"] = 1 - _ramp(wide - one, 0, 2 * tol)
        return out

    def _cut(self, stroke, end=False):
        """Share of the nominal window that is inside the video."""
        pre, post = int(tennis.PRE_S * self.fps), int(tennis.POST_S * self.fps)
        have, want = stroke.impact_frame - stroke.start_frame, pre
        if end:
            have, want = stroke.end_frame - stroke.start_frame, pre + post
        return {"partial_window": min(1.0, have / max(1, want))}

    # --------------------------------------------------------- metrics ----

    def assess(self, stroke):
        """{metric key: Measure} for all nine metrics of a stroke."""
        f = stroke.impact_frame
        near = slice(max(0, f - SMOOTH), f + SMOOTH + 1)
        prep = slice(stroke.start_frame, f + 1)
        whole = slice(stroke.start_frame, stroke.end_frame + 1)
        d, sr = self.dom, self.sr
        arm = (f"{d}_shoulder", f"{d}_elbow", f"{d}_wrist")
        out = {}

        def put(key, frame, *factors, usable=1.0, lost="low_keypoint_score"):
            value = getattr(stroke, key)
            fac = {k: v for part in factors for k, v in part.items()}
            why = [k for k, v in fac.items() if v < REPORT_BELOW]
            if not np.isfinite(value) or usable < MIN_USABLE:
                out[key] = Measure(None, 0.0, [lost] + [k for k in why if k != lost])
            else:
                out[key] = Measure(round(float(value), 3),
                                   round(BASE * float(np.prod(list(fac.values()))), 2), why, frame)

        def leg(s):
            return (f"{s}_hip", f"{s}_knee", f"{s}_ankle")

        def leg_view(s, at):
            h, k, a = leg(s)
            return self._limb(at, (h, k), (k, a))

        v = sr["wrist_speed"][whole]
        peak = stroke.start_frame + int(np.nanargmax(v)) if np.isfinite(v).any() else None
        at = f if peak is None else peak
        put("peak_wrist_speed", peak,
            self._points((f"{d}_wrist",), slice(max(0, at - SMOOTH), at + SMOOTH + 1)),
            {"low_fps": min(1.0, self.fps / FULL_FPS)}, self._cut(stroke, end=True))

        put("elbow_angle_impact", f, self._points(arm, near), self._swapped(arm, near),
            self._limb(f, arm[:2], arm[1:]), self._contact("elbow_angle_impact", stroke))

        knees = np.stack([sr["knee_left"], sr["knee_right"]], axis=1)[prep]
        low, which = None, "left"
        if np.isfinite(knees).any():
            row, col = np.unravel_index(np.nanargmin(knees), knees.shape)
            low, which = stroke.start_frame + int(row), ("left", "right")[col]
        at = f if low is None else low
        around = slice(max(0, at - SMOOTH), at + SMOOTH + 1)
        put("min_knee_angle_prep", low, self._points(leg(which), around),
            self._swapped(leg(which), around), leg_view(which, at),
            self._contact("min_knee_angle_prep", stroke), self._cut(stroke),
            usable=np.isfinite(knees).any(axis=1).mean())

        both = leg("left") + leg("right")
        views = [leg_view(s, f)["foreshortened"] for s in ("left", "right")]
        put("knee_angle_impact", f, self._points(both, near), self._swapped(both, near),
            {"foreshortened": min(views)}, self._contact("knee_angle_impact", stroke))

        put("trunk_lean_impact", f, self._points(TORSO, near),
            self._contact("trunk_lean_impact", stroke))

        put("wrist_height_impact", f, self._points(TORSO + arm[2:], near),
            self._contact("wrist_height_impact", stroke))

        put("contact_lateral_offset", f, self._points(TORSO + arm[2:], near),
            self._swapped(HIPS, near),
            {"foreshortened": _ramp(self.hip_width[f], tennis.MIN_HIP_WIDTH, FULL_HIPS)},
            self._contact("contact_lateral_offset", stroke))

        # The two rotation metrics. Turning about the vertical axis hardly
        # tilts a line in the image of a level camera, so even a clean value
        # says little about the real rotation: PROJECTION keeps them low.
        sep = sr["separation"][prep]
        top = stroke.start_frame + int(np.nanargmax(sep)) if np.isfinite(sep).any() else None
        at = f if top is None else top
        put("shoulder_hip_separation_max", top, {"projection_2d": PROJECTION},
            self._points(TORSO, prep), self._swapped(TORSO, prep, lines=True),
            {"foreshortened": float(np.isfinite(sep).mean()) * min(
                _ramp(sr["shoulder_width"][at], tennis.MIN_SHOULDER_WIDTH, FULL_SHOULDERS),
                _ramp(self.hip_width[at], tennis.MIN_HIP_WIDTH, FULL_HIPS))},
            self._contact("shoulder_hip_separation_max", stroke), self._cut(stroke),
            usable=np.isfinite(sep).mean(), lost="foreshortened")

        wide = self.line_ok["shoulders"][whole]
        put("shoulder_turn_range", None, {"projection_2d": PROJECTION},
            self._points(SHOULDERS, whole), self._swapped(SHOULDERS, whole, lines=True),
            {"foreshortened": float(wide.mean())}, self._cut(stroke, end=True),
            usable=wide.mean(), lost="foreshortened")
        return {k: out[k] for k in UNITS}
