"""result.json: the fixed output that other applications read.

Data only: strokes or steps, times, key frames, measurements and how reliable each one
is. No texts and no ratings; readers build those from the codes. Built from
the files pipeline.run writes, so those can change freely as long as this module
still produces the same shape. New optional fields or codes bump the minor
SCHEMA_VERSION; a change that breaks readers bumps the major one. When the way
a metric or its reliability is computed changes, bump __version__ so readers
do not compare unlike values; a new definition needs a new key.
See CONTRACT.md.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .reliability import UNITS
from .running import LEG_UNITS, RUN_UNITS

SCHEMA_VERSION = "2.1"
LOW_COVERAGE = 0.8
LOW_FPS = 50       # below this, contact falls between two frames

# image role -> its entry in "phases" of a stroke file
ROLES = {"backswing": "backswing_end", "impact": "impact", "finish": "follow_through_end"}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _images(sources, images_dir):
    """sources: (role, file, time_s). Copies the files that exist."""
    out = []
    for role, src, time_s in sources:
        if src.exists():
            data = src.read_bytes()
            name = f"{src.stem}_{hashlib.sha256(data).hexdigest()[:8]}.jpg"
            tmp = images_dir / (name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, images_dir / name)
            out.append({"role": role, "file": f"images/{name}", "time_s": time_s})
    return out


def _seconds(fps):
    return lambda frame: None if frame is None else round(frame / fps, 3)


def _stroke(path, images_dir, fps):
    seconds = _seconds(fps)
    rec = _load(path)
    s = rec["stroke"]
    return {
        "id": s["index"],
        "type": s["type"],
        "type_confidence": s["type_confidence"],
        "two_handed": s["two_handed"],
        "start_s": seconds(s["start_frame"]),
        "backswing_s": seconds(s["backswing_frame"]),
        "time_s": seconds(s["impact_frame"]),
        "end_s": seconds(s["end_frame"]),
        "metrics": [{"key": key, "value": m["value"], "unit": unit,
                     "reliability": m["reliability"],
                     "reliability_reasons": m["reasons"],
                     "time_s": seconds(m["frame"])}
                    for key, unit in UNITS.items() for m in [rec["measures"][key]]],
        "images": _images([(role, path.parent / rec["keyframes"][role],
                            seconds(rec["phases"][phase]["frame"]))
                           for role, phase in ROLES.items()], images_dir),
    }


def _steps(i, rec, clips, images_dir, fps):
    """An event of running.json: the whole body or all steps of one leg."""
    seconds = _seconds(fps)
    units = RUN_UNITS if rec["type"] == "run" else LEG_UNITS
    return {
        "id": i,
        "type": rec["type"],
        "type_confidence": rec["confidence"],
        "two_handed": None,
        "start_s": seconds(rec["start"]),
        "backswing_s": None,
        "time_s": seconds(rec["time"]),
        "end_s": seconds(rec["end"]),
        "metrics": [{"key": key, "value": m["value"], "unit": unit,
                     "reliability": m["reliability"],
                     "reliability_reasons": m["reasons"],
                     "time_s": seconds(m["frame"]),
                     "spread": m["spread"], "samples": m["samples"]}
                    for key, unit in units.items() for m in [rec["measures"][key]]],
        "images": _images([(role, clips / f"{rec['type']}_{role}.jpg", seconds(frame))
                           for role, frame in rec["images"].items()], images_dir),
    }


def stroke_files(work_dir):
    return sorted(p for p in (Path(work_dir) / "clips").glob("stroke_*.json")
                  if not p.name.endswith(".eval.json"))


def build(work_dir, images_dir, size):
    """Return the result dict and copy the key frames into images_dir.

    work_dir is an analysis folder written by pipeline.run.
    size is the video's (width, height) as displayed.
    """
    work_dir, images_dir = Path(work_dir), Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    info = _load(work_dir / "summary.json")
    fps, coverage = info["fps"], info["athlete_coverage"]

    warnings = [{"code": "single_camera", "value": None}]
    if coverage < LOW_COVERAGE:
        warnings.append({"code": "low_coverage", "value": coverage})
    if fps < LOW_FPS:
        warnings.append({"code": "low_fps", "value": round(fps, 3)})
    if info["sport"] == "running":
        run = _load(work_dir / "running.json")
        events = [_steps(i, e, work_dir / "clips", images_dir, fps)
                  for i, e in enumerate(run["events"], 1)]
        warnings += run["warnings"]
    else:
        events = sorted((_stroke(p, images_dir, fps) for p in stroke_files(work_dir)),
                        key=lambda e: e["id"])
    return {
        "schema_version": SCHEMA_VERSION,
        "module_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": info["sport"],
        "hand": info["hand"],
        "video": {"fps": round(fps, 3), "duration_s": round(info["frames"] / fps, 2),
                  "width": size[0], "height": size[1], "athlete_coverage": coverage},
        "events": events,
        "warnings": warnings,
    }
