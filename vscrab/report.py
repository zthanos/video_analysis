"""Per-stroke metadata (JSON) and LLM-ready Markdown tables.

For every stroke, next to its clip:
  clips/stroke_XX_<type>.json   all numbers (metrics, phases, frame-by-frame)
  clips/stroke_XX_<type>.md     the same as tables, ready to paste into an LLM
and for the whole video:
  report.md                     context, per-type averages, one row per stroke
"""
import json
from dataclasses import asdict

import numpy as np

from . import tennis

METRICS = [
    # key, label, unit, meaning
    ("peak_wrist_speed", "Peak racket-hand speed", "torso lengths/s",
     "speed of the racket-hand wrist at its peak (≈ contact)"),
    ("elbow_angle_impact", "Elbow angle at contact", "deg",
     "racket arm, 180 = fully straight"),
    ("min_knee_angle_prep", "Lowest knee angle in preparation", "deg",
     "smaller = deeper knee bend before the swing"),
    ("knee_angle_impact", "Knee angle at contact", "deg", "mean of both knees"),
    ("trunk_lean_impact", "Trunk lean at contact", "deg",
     "angle of pelvis→neck line from vertical"),
    ("shoulder_hip_separation_max", "Max shoulder-hip separation", "deg",
     "largest difference between shoulder line and hip line (2D X-factor)"),
    ("shoulder_turn_range", "Shoulder turn range", "deg",
     "how much the shoulder line rotated during the stroke (image plane)"),
    ("wrist_height_impact", "Contact height", "torso lengths",
     "racket wrist above mid-hip at contact (0 = hip, 1 ≈ shoulder)"),
    ("contact_lateral_offset", "Contact lateral offset", "torso lengths",
     "+ = contact on the racket-hand side of the body, − = across the body"),
]

SERIES = [("wrist_speed", "wrist_speed", 1), ("elbow", "elbow_deg", 0),
          ("other_elbow", "other_elbow_deg", 0), ("knee_left", "knee_L_deg", 0),
          ("knee_right", "knee_R_deg", 0), ("trunk_lean", "trunk_lean_deg", 0),
          ("separation", "shoulder_hip_sep_deg", 0),
          ("shoulder_width", "shoulder_width", 2),
          ("wrist_height", "wrist_height", 2),
          ("wrist_lateral", "wrist_lateral", 2)]

CONTEXT = ("All values come from 2D pose (RTMPose, 26 keypoints) on a single "
           "camera, so angles are measured in the image plane and depend on "
           "the camera view. Distances are in torso lengths (mid-shoulder to "
           "mid-hip) so they do not depend on zoom. Contact is the frame where "
           "the detected ball is closest to the racket (or racket hand); "
           "when the ball is not seen it falls back to the peak of "
           "racket-hand wrist speed. Shoulder-hip separation is between "
           "undirected lines, 0-90 degrees.")


def _num(v, nd=1):
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), nd)


def _fmt(v):
    return "–" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def _rows(stroke, sr, fps, max_rows=30):
    """Frame-by-frame rows for the stroke window (subsampled, always keeping
    the phase key frames)."""
    frames = list(range(stroke.start_frame, stroke.end_frame + 1))
    if len(frames) > max_rows:
        step = int(np.ceil(len(frames) / max_rows))
        keep = set(frames[::step]) | {stroke.backswing_frame,
                                       stroke.impact_frame, stroke.end_frame}
        frames = sorted(keep)
    rows = []
    for f in frames:
        r = {"frame": f, "t_ms": int(round((f - stroke.impact_frame) / fps * 1000)),
             "phase": tennis.phase(stroke, f)}
        for key, name, nd in SERIES:
            r[name] = _num(sr[key][f], nd)
        rows.append(r)
    return rows


def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def stroke_record(stroke, sr, fps, context, measures=None):
    d = stroke.as_dict()
    return {
        "context": context,
        "stroke": d,
        "measures": {k: asdict(m) for k, m in (measures or {}).items()},
        "phases": {
            "preparation": {"start_frame": stroke.start_frame,
                            "t_ms": int(round((stroke.start_frame - stroke.impact_frame) / fps * 1000))},
            "backswing_end": {"frame": stroke.backswing_frame,
                              "t_ms": int(round((stroke.backswing_frame - stroke.impact_frame) / fps * 1000))},
            "impact": {"frame": stroke.impact_frame, "t_ms": 0},
            "follow_through_end": {"frame": stroke.end_frame,
                                   "t_ms": int(round((stroke.end_frame - stroke.impact_frame) / fps * 1000))},
        },
        "frames": _rows(stroke, sr, fps),
        "keyframes": {k: f"{stroke_name(stroke)}_{k}.jpg"
                      for k in ("backswing", "impact", "finish")},
        "clip": f"{stroke_name(stroke)}.mp4",
    }


def stroke_name(stroke):
    return f"stroke_{stroke.index:02d}_{stroke.type}"


def stroke_markdown(rec, type_means):
    s, c = rec["stroke"], rec["context"]
    lines = [
        f"# Tennis stroke #{s['index']}: {s['type']}"
        + (" (two-handed)" if s["two_handed"] else ""),
        "",
        f"- Player: {c['hand']}-handed. Video: `{c['video']}`, {c['fps']:g} fps.",
        f"- Contact at {s['impact_s']} s (frame {s['impact_frame']}, from {s['contact_source']}). "
        f"Stroke type confidence: {s['type_confidence']} (rule-based).",
        f"- Clip: `{rec['clip']}`. Key frames: "
        + ", ".join(f"`{v}`" for v in rec["keyframes"].values()) + ".",
        f"- Note: {CONTEXT}",
        "",
        "## Metrics",
        "",
    ]
    rows = []
    for key, label, unit, meaning in METRICS:
        mean = type_means.get(key + "_mean")
        rows.append((label, s.get(key), mean if type_means.get("count", 0) > 1 else None,
                     unit, meaning))
    lines.append(_md_table(["metric", "value", f"session mean ({s['type']})",
                            "unit", "meaning"], rows))
    lines += ["", "## Phases", ""]
    ph = rec["phases"]
    lines.append(_md_table(["phase", "frame", "time from contact (ms)"], [
        ("preparation starts", ph["preparation"]["start_frame"], ph["preparation"]["t_ms"]),
        ("backswing ends", ph["backswing_end"]["frame"], ph["backswing_end"]["t_ms"]),
        ("contact", ph["impact"]["frame"], 0),
        ("follow-through ends", ph["follow_through_end"]["frame"], ph["follow_through_end"]["t_ms"]),
    ]))
    lines += ["", "## Frame by frame", "",
              "wrist_speed in torso lengths/s; wrist_height and wrist_lateral "
              "in torso lengths; shoulder_width = apparent shoulder width / "
              "torso length (smaller = shoulders turned more side-on to the camera).",
              ""]
    hdr = list(rec["frames"][0].keys()) if rec["frames"] else []
    lines.append(_md_table(hdr, [list(r.values()) for r in rec["frames"]]))
    lines += ["", "## Suggested prompt", "",
              "> You are a tennis coach. Using the tables above (and the key "
              "frames if attached), evaluate this stroke's technique: "
              "preparation, knee bend, trunk and shoulder rotation, contact "
              "point and arm extension, follow-through. Point out the 2–3 "
              "most important improvements and a drill for each. Keep in "
              "mind the values are 2D estimates from one camera.", ""]
    return "\n".join(lines)


def session_markdown(context, strokes, per_type):
    lines = [f"# Tennis session: `{context['video']}`", "",
             f"- {context['hand']}-handed player, {context['fps']:g} fps, "
             f"{len(strokes)} strokes detected.",
             f"- Note: {CONTEXT}", "", "## Averages per stroke type", ""]
    keys = [m[0] for m in METRICS]
    lines.append(_md_table(["type", "count"] + keys, [
        [t, v["count"]] + [v.get(k + "_mean") for k in keys]
        for t, v in per_type.items()]))
    lines += ["", "## All strokes", ""]
    lines.append(_md_table(["#", "type", "contact_s"] + keys, [
        [s.index, s.type + (" 2H" if s.two_handed else ""), round(s.impact_s, 2)]
        + [_num(getattr(s, k), 2) for k in keys] for s in strokes]))
    lines.append("")
    return "\n".join(lines)


def _json_default(o):
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def write(out_dir, strokes, sr, context, assessor=None):
    """Write per-stroke JSON/MD into out_dir/clips and report.md.
    assessor: optional reliability.Assessor, adds "measures" to the JSON."""
    clips = out_dir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    per_type = tennis.summarize(strokes)
    for s in strokes:
        rec = stroke_record(s, sr, context["fps"], context,
                            assessor.assess(s) if assessor else None)
        name = stroke_name(s)
        (clips / f"{name}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False, default=_json_default))
        (clips / f"{name}.md").write_text(
            stroke_markdown(rec, per_type.get(s.type, {})))
    (out_dir / "report.md").write_text(session_markdown(context, strokes, per_type))
