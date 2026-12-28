"""Running on a treadmill, filmed from the side: steps, posture and how far
each measurement can be trusted.

Every stride of a leg gives one value per metric; the result is the median of
the strides, so single bad ones do not matter. Distances are in torso lengths
and only cadence and contact time need the real time scale: everything else
also works on a slow-motion export.

The reliability follows the idea of reliability.py (a product of factors, each
with a reason code). Its thresholds are chosen by hand as well. CONTRACT.md
describes metrics and factors for readers: keep both in step.
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.signal import detrend, find_peaks

from . import signals as sg
from .keypoints import IDX
from .reliability import BASE, GOOD_SCORE, MIN_SCORE, REPORT_BELOW, _ramp

RUN_UNITS = {
    "cadence": "steps_per_min",
    "trunk_lean_forward": "deg",
    "neck_lean_forward": "deg",
    "elbow_angle_mean": "deg",
    "vertical_oscillation": "torso_lengths",
}
LEG_UNITS = {
    "foot_angle_contact": "deg",
    "shin_angle_contact": "deg",
    "foot_ahead_of_hips_contact": "torso_lengths",
    "knee_angle_contact": "deg",
    "min_knee_angle_stance": "deg",
    "thigh_angle_toe_off": "deg",
    "min_knee_angle_swing": "deg",
    "contact_time": "s",
}
ROLES = ("contact", "midstance", "toe_off")

MIN_SWEEP = 0.5        # torso lengths a foot travels front to back in a stride
PERIOD_RANGE = 0.75, 1.25   # accepted stride length, relative to the median
STANCE_RANGE = 0.12, 0.75   # accepted contact, share of the stride
GROUND_TOL = 0.07      # height above the ground that still counts as contact
GROUND_SPEED = 0.85    # vertical torso lengths per stride of a foot on the ground
MIDSTANCE = 0.4        # share of the contact where the foot is flat
SWAP_APART = 0.15      # torso lengths, below this left and right are the same spot
MIN_STRIDES = 3
FULL_STRIDES = 8
MIN_CADENCE = 100      # nobody runs slower than this: the video is slow motion
FAR_LEG = 0.7          # the near leg covers it in part of every stride
SIDE_VIEW = 0.65, 0.35  # apparent shoulder width: useless, good
TILT = 8.0, 1.0        # degrees of ground slope in the image: useless, fine
TILT_WARNING = 2.0
# Change by one frame of contact or toe-off that makes a value useless
TOLERANCE = {"deg": 20.0, "torso_lengths": 0.4}


@dataclass
class Stride:
    """Frames of one stride of one leg."""
    start: int          # foot furthest in front of the hips
    contact: int
    mid: int
    toe_off: int
    end: int            # start of the next stride


@dataclass
class Measure:
    value: float | None
    reliability: float
    reasons: list = field(default_factory=list)
    frame: int | None = None      # of the stride closest to the median
    spread: float | None = None   # interquartile range over the strides
    samples: int = 0


@dataclass
class Event:
    type: str                     # run | left_steps | right_steps
    confidence: float             # share of the strides that could be used
    start: int
    time: int
    end: int
    measures: dict
    images: dict                  # role -> frame


@dataclass
class Run:
    K: np.ndarray                 # cleaned points
    events: list
    warnings: list
    near: str | None              # the leg on the camera's side
    strides: dict                 # side -> [Stride]

    def as_dict(self):
        return {"events": [asdict(e) for e in self.events], "warnings": self.warnings}


def clean(K_raw, S, fps):
    """signals.clean with windows in time: its 7 frames would flatten the
    steps at 30 fps and barely smooth them at 240."""
    window = max(5, round(0.06 * fps))
    return sg.clean(K_raw, S, max_gap=max(2, round(0.05 * fps)),
                    smooth_window=window + 1 - window % 2)


def _runs(mask):
    """(first, last) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


class _Body:
    """The signals all metrics are made of. X grows in the running direction,
    Y upwards, both in torso lengths."""

    def __init__(self, K_raw, S, fps):
        self.S, self.fps = S, fps
        self.K = clean(K_raw, S, fps)
        _, self.torso = sg.torso_length(self.K)
        ahead = np.concatenate([sg.P(self.K, f"{s}_big_toe")[:, 0]
                                - sg.P(self.K, f"{s}_heel")[:, 0] for s in ("left", "right")])
        self.direction = -1 if np.isfinite(ahead).any() and np.nanmedian(ahead) < 0 else 1
        self.near = "right" if self.direction > 0 else "left"
        self.XY = self._scaled(self.K)
        self.raw = self._scaled(np.where(S[..., None] < MIN_SCORE, np.nan, K_raw))
        self.neck = (self.p("left_shoulder") + self.p("right_shoulder")) / 2
        self.pelvis = (self.p("left_hip") + self.p("right_hip")) / 2
        width = np.linalg.norm(self.p("left_shoulder") - self.p("right_shoulder"), axis=1)
        self.shoulder_width = float(np.nanmedian(width)) if np.isfinite(width).any() else np.nan
        self.knee = {s: sg.angle(self.p(f"{s}_hip"), self.p(f"{s}_knee"), self.p(f"{s}_ankle"))
                     for s in ("left", "right")}

    def _scaled(self, K):
        return K * np.array([self.direction, -1.0]) / self.torso

    def p(self, name):
        return self.XY[:, IDX[name]]

    def lean(self, low, high):
        """Degrees from vertical of the line low->high, + = high end in front."""
        d = high - low
        return np.degrees(np.arctan2(d[:, 0], d[:, 1]))

    def swaps(self):
        """Frames where the two legs continue each other's movement better than
        their own. Predicting from the speed matters: legs that simply pass
        each other would look like a swap from their positions alone."""
        out = np.zeros(len(self.raw), bool)
        for part in ("knee", "ankle"):
            L, R = (self.raw[:, IDX[f"{s}_{part}"]] for s in ("left", "right"))
            next_l, next_r = 2 * L[1:-1] - L[:-2], 2 * R[1:-1] - R[:-2]

            def off(a, b):
                return np.linalg.norm(a[2:] - b, axis=1)
            out[2:] |= (off(L, next_r) + off(R, next_l) < 0.5 * (off(L, next_l) + off(R, next_r))) \
                & (np.linalg.norm(L - R, axis=1)[2:] > SWAP_APART)
        return out


def _fill(x):
    ok = np.isfinite(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]) if ok.any() else np.zeros(len(x))


def _on_ground(body, side, period):
    """Frames where the heel or the big toe is on the belt."""
    on = np.zeros(len(body.XY), bool)
    for part in ("heel", "big_toe"):
        y = body.p(f"{side}_{part}")[:, 1]
        if not np.isfinite(y).any():
            continue
        still = np.abs(np.gradient(y)) * period < GROUND_SPEED
        with np.errstate(invalid="ignore"):
            on |= (y - np.nanpercentile(y, 5) < GROUND_TOL) & still
    for a, b in _runs(~on):                 # one noisy frame does not end a contact
        if 0 < a and b < len(on) - 1 and b - a + 1 <= max(1, round(0.03 * period)):
            on[a:b + 1] = True
    return on


def find_strides(body, side):
    """(usable strides, number seen, stride period in frames or nan)."""
    sweep = body.p(f"{side}_ankle")[:, 0] - body.pelvis[:, 0]
    peaks, _ = find_peaks(_fill(sweep), prominence=MIN_SWEEP)
    if len(peaks) < 2:
        return [], 0, np.nan
    period = float(np.median(np.diff(peaks)))
    on, swaps = _on_ground(body, side, period), body.swaps()
    out = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        if not PERIOD_RANGE[0] <= (b - a) / period <= PERIOD_RANGE[1] or swaps[a:b + 1].any():
            continue
        lo = max(0, int(a - 0.1 * period))
        runs = _runs(on[lo:int(a + 0.8 * period)])
        if not runs:
            continue
        first, last = max(runs, key=lambda r: r[1] - r[0])
        if not STANCE_RANGE[0] <= (last - first + 1) / period <= STANCE_RANGE[1]:
            continue
        # Smoothing makes the foot look still one frame too late and moving one
        # frame too early.
        c, t = max(0, lo + first - 1), min(len(on) - 1, lo + last + 1)
        out.append(Stride(int(a), c, c + round(MIDSTANCE * (t - c)), t, int(b)))
    return out, len(peaks) - 1, period


def _low(x, a, b):
    """(value, frame) of the minimum in a..b."""
    w = x[a:b + 1]
    return (float(np.nanmin(w)), a + int(np.nanargmin(w))) if np.isfinite(w).any() else (np.nan, a)


class _Judge:
    """Turns one value per stride into a Measure."""

    def __init__(self, body, share, slope):
        self.body = body
        self.common = {"side_swap": share, "not_side_view": _ramp(-body.shoulder_width,
                                                                  -SIDE_VIEW[0], -SIDE_VIEW[1])}
        self.tilt = {"camera_tilt": _ramp(-abs(slope), -TILT[0], -TILT[1])}

    def _points(self, names, frames):
        s = self.body.S[frames][:, [IDX[n] for n in names]].min(axis=1)
        seen = s >= MIN_SCORE
        return {"low_keypoint_score":
                _ramp(np.median(s[seen]), MIN_SCORE, GOOD_SCORE) if seen.any() else 0.0,
                "interpolated": float(seen.mean())}

    def measure(self, values, frames, names, *factors, look=None):
        """values, frames: one per stride. names: the points used. look: the
        frames where their scores count, when not just the frames of the values."""
        values, frames = np.asarray(values, float), np.asarray(frames, int)
        ok = np.isfinite(values)
        look = np.unique(frames) if look is None else look
        fac = {**self.common, "few_strides": min(1.0, ok.sum() / FULL_STRIDES)}
        if len(look):
            fac |= self._points(names, look)
        for f in factors:
            fac |= f
        why = [k for k, v in fac.items() if v < REPORT_BELOW]
        n = int(ok.sum())
        if n < MIN_STRIDES:
            why = ["few_strides"] + [k for k in why if k != "few_strides"]
            return Measure(None, 0.0, why, samples=n)
        if fac.get("slow_motion") == 0:
            return Measure(None, 0.0, why, samples=n)
        v, f = values[ok], frames[ok]
        mid = float(np.median(v))
        lo, hi = np.percentile(v, [25, 75])
        return Measure(round(mid, 3), round(BASE * math.prod(map(float, fac.values())), 2), why,
                       int(f[np.argmin(np.abs(v - mid))]), round(float(hi - lo), 3), n)


def _low_fps(series, frames, unit):
    """How much the value moves when the event is one frame off."""
    f = np.asarray(frames, int)
    last = len(series) - 1
    moved = np.concatenate([np.abs(series[np.clip(f + k, 0, last)] - series[f]) for k in (-1, 1)])
    change = np.nanmedian(moved) if np.isfinite(moved).any() else np.inf
    return {"low_fps": 1 - _ramp(change, 0, TOLERANCE[unit]) if np.isfinite(change) else 0.0}


def _leg_event(body, side, strides, seen, slope, slow):
    share = len(strides) / seen
    judge = _Judge(body, share, slope)
    far = {} if side == body.near else {"far_leg": FAR_LEG}
    hip, knee, ankle, heel, toe = (f"{side}_{n}" for n in ("hip", "knee", "ankle", "heel", "big_toe"))
    contact, mid, off = (np.array([getattr(s, k) for s in strides])
                         for k in ("contact", "mid", "toe_off"))

    foot = body.p(toe) - body.p(heel)
    foot = np.degrees(np.arctan2(foot[:, 1], foot[:, 0]))
    flat = foot[mid]                         # the two points are not level on a flat foot
    foot = foot - (np.nanmedian(flat) if np.isfinite(flat).any() else np.nan)
    shin = -body.lean(body.p(ankle), body.p(knee))
    ahead = body.p(ankle)[:, 0] - body.pelvis[:, 0]
    thigh = body.lean(body.p(knee), body.p(hip))
    angle = body.knee[side]
    leg = (hip, knee, ankle)

    def at(key, series, frames, names, *more):
        return judge.measure(series[frames], frames, names, far,
                             _low_fps(series, frames, LEG_UNITS[key]), *more)

    def lowest(ranges):
        found = [_low(angle, a, b) for a, b in ranges]
        return judge.measure([v for v, _ in found], [f for _, f in found], leg, far)

    m = {
        "foot_angle_contact": at("foot_angle_contact", foot, contact, (heel, toe)),
        "shin_angle_contact": at("shin_angle_contact", shin, contact, (knee, ankle), judge.tilt),
        "foot_ahead_of_hips_contact": at("foot_ahead_of_hips_contact", ahead, contact,
                                         (ankle, "left_hip", "right_hip")),
        "knee_angle_contact": at("knee_angle_contact", angle, contact, leg),
        "min_knee_angle_stance": lowest([(s.contact, s.toe_off) for s in strides]),
        "thigh_angle_toe_off": at("thigh_angle_toe_off", thigh, off, (hip, knee), judge.tilt),
        "min_knee_angle_swing": lowest([(s.toe_off, s.end) for s in strides]),
    }
    frames = off - contact
    m["contact_time"] = judge.measure(
        frames / body.fps, contact, (heel, toe), far, slow,
        {"low_fps": 1 - _ramp(1 / np.median(frames), 0, 0.5)},
        look=np.unique(np.concatenate([contact, off])))

    # The stride that looks most like the medians is the one to show.
    score = np.zeros(len(strides))
    for series, at_frames, key in ((shin, contact, "shin_angle_contact"),
                                   (angle, contact, "knee_angle_contact"),
                                   (thigh, off, "thigh_angle_toe_off")):
        if m[key].value is not None:
            d = np.abs(series[at_frames] - m[key].value) / max(1.0, m[key].spread)
            score += np.where(np.isfinite(d), d, 1e3)
    shown = strides[int(np.argmin(score))]
    return Event(f"{side}_steps", round(share, 3), strides[0].contact, shown.contact,
                 strides[-1].toe_off, m,
                 {"contact": shown.contact, "midstance": shown.mid, "toe_off": shown.toe_off})


def _run_event(body, side, strides, seen, period, slope, slow, shown):
    """Metrics of the whole body, one value per stride of the clearest leg."""
    judge = _Judge(body, len(strides) / seen, slope)
    near = body.near
    look = np.unique(np.concatenate([np.arange(s.start, s.end) for s in strides]))
    middle = [(s.start + s.end) // 2 for s in strides]
    hips, shoulders = ("left_hip", "right_hip"), ("left_shoulder", "right_shoulder")
    arm = tuple(f"{near}_{n}" for n in ("shoulder", "elbow", "wrist"))
    ear = f"{near}_ear"

    def per_stride(series, names, *more):
        """Mean of each stride; shown at the frame closest to that mean."""
        values, frames = [], []
        for s in strides:
            w = series[s.start:s.end]
            v = float(np.nanmean(w)) if np.isfinite(w).mean() > 0.9 else np.nan
            values.append(v)
            frames.append(s.start + int(np.nanargmin(np.abs(w - v))) if np.isfinite(v) else s.start)
        return judge.measure(values, frames, names, *more, look=look)

    bounce = []
    for s in strides:
        y = body.pelvis[s.start:s.end, 1]
        bounce.append(np.ptp(detrend(y)) if np.isfinite(y).all() else np.nan)
    cadence = [120 * body.fps / (s.end - s.start) for s in strides]
    m = {
        "cadence": judge.measure(cadence, middle, (f"{side}_ankle",) + hips, slow, look=look),
        "trunk_lean_forward": per_stride(body.lean(body.pelvis, body.neck), hips + shoulders,
                                         judge.tilt),
        "neck_lean_forward": per_stride(body.lean(body.neck, body.p(ear)), shoulders + (ear,),
                                        judge.tilt),
        "elbow_angle_mean": per_stride(sg.angle(*(body.p(n) for n in arm)), arm),
        "vertical_oscillation": judge.measure(bounce, middle, hips, look=look),
    }
    return Event("run", round(len(strides) / seen, 3), strides[0].start, shown, strides[-1].end, m, {})


def _slope(body, strides):
    """Slope of the belt in the image, from the foot that rides on it. It is
    the camera's roll plus the incline of the treadmill."""
    found = []
    for side, group in strides.items():
        toe = body.p(f"{side}_big_toe")
        for s in group:
            a, b = toe[s.mid], toe[s.contact + round(0.75 * (s.toe_off - s.contact))]
            if np.isfinite([*a, *b]).all() and a[0] - b[0] > 0.1:
                found.append(np.degrees(np.arctan2(a[1] - b[1], a[0] - b[0])))
    return float(np.median(found)) if found else 0.0


def analyze(K_raw, S, fps):
    """Full analysis of the pose output. Without strides, events is empty."""
    body = _Body(K_raw, S, fps)
    warnings = []

    def warn(code, value):
        warnings.append({"code": code, "value": round(float(value), 3)})
    if body.shoulder_width > sum(SIDE_VIEW) / 2:
        warn("not_side_view", body.shoulder_width)

    found = {s: find_strides(body, s) for s in ("left", "right")}
    strides = {s: f[0] for s, f in found.items()}
    if not any(strides.values()):
        warn("no_strides", max(f[1] for f in found.values()))
        return Run(body.K, [], warnings, None, strides)

    slope = _slope(body, strides)
    if abs(slope) > TILT_WARNING:
        warn("camera_tilt", slope)
    cadence = 120 * fps / np.nanmedian([f[2] for f in found.values()])
    slow = {"slow_motion": 0.0 if cadence < MIN_CADENCE else 1.0}
    if cadence < MIN_CADENCE:
        warn("slow_motion", cadence)

    legs = {s: _leg_event(body, s, strides[s], found[s][1], slope, slow)
            for s in ("left", "right") if strides[s]}
    far = "left" if body.near == "right" else "right"
    clear = body.near if len(strides[body.near]) >= min(MIN_STRIDES, len(strides[far])) \
        and strides[body.near] else far
    run = _run_event(body, clear, strides[clear], found[clear][1], found[clear][2], slope, slow,
                     legs[clear].time)
    return Run(body.K, [run, *legs.values()], warnings, body.near, strides)


def markdown(run, video, fps):
    """report.md: one table for the body, one for the two legs."""
    def cell(m):
        if m is None or m.value is None:
            return "–"
        return f"{m.value:g} (±{m.spread / 2:.2g}, rel. {m.reliability:g})"
    events = {e.type: e for e in run.events}
    lines = [f"# Running: `{video}`", "", f"- {fps:g} fps. Side near the camera: {run.near}.",
             "- Median of all strides (± half the interquartile range, reliability 0-1). "
             "Definitions: CONTRACT.md.", ""]
    lines += [f"- warning `{w['code']}`: {w['value']}" for w in run.warnings]
    if events:
        lines += ["", "| body | value | unit |", "|---|---|---|"]
        lines += [f"| {k} | {cell(events['run'].measures[k])} | {u} |" for k, u in RUN_UNITS.items()]
        lines += ["", "| leg | left | right | unit |", "|---|---|---|---|"]
        for k, u in LEG_UNITS.items():
            row = [cell(events[s].measures[k]) if s in events else "–"
                   for s in ("left_steps", "right_steps")]
            lines.append(f"| {k} | {row[0]} | {row[1]} | {u} |")
    return "\n".join(lines) + "\n"
