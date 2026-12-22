"""result.json: the fixed output that other applications read.

Built from the files analyze.py and evaluate.py write, so those can change
freely as long as this module still produces the same shape. New optional
fields bump the minor SCHEMA_VERSION; a change that breaks readers bumps the
major one. See CONTRACT.md.
"""
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .report import METRICS

SCHEMA_VERSION = "1.0"

TEXT = {
    "el": {
        "types": {"forehand": "Forehand", "backhand": "Backhand",
                  "serve_overhead": "Σερβίς / smash", "unknown": "Άγνωστο χτύπημα"},
        "captions": {"backswing": "Προετοιμασία", "impact": "Επαφή",
                     "finish": "Τελείωμα", "corrected": "Διορθωμένη γωνία"},
        "metrics": {
            "peak_wrist_speed": "Μέγιστη ταχύτητα χεριού",
            "elbow_angle_impact": "Γωνία αγκώνα στην επαφή",
            "min_knee_angle_prep": "Μικρότερη γωνία γονάτου στην προετοιμασία",
            "knee_angle_impact": "Γωνία γονάτων στην επαφή",
            "trunk_lean_impact": "Κλίση κορμού στην επαφή",
            "shoulder_hip_separation_max": "Μέγιστη διαφορά ώμων-λεκάνης",
            "shoulder_turn_range": "Εύρος περιστροφής ώμων",
            "wrist_height_impact": "Ύψος επαφής",
            "contact_lateral_offset": "Πλάγια απόσταση επαφής",
        },
        "summary": "{n} χτυπήματα: {good} καλά, {ok} μέτρια, {needs_work} για βελτίωση.",
        "none": "Δεν βρέθηκαν χτυπήματα στο βίντεο.",
        "camera": "Οι γωνίες μετρήθηκαν από μία κάμερα και είναι κατά προσέγγιση.",
        "coverage": "Ο παίκτης φαίνεται μόνο στο {p}% του βίντεο.",
        "no_llm": "Σε {k} από {n} χτυπήματα τα κείμενα βγήκαν από κανόνες, χωρίς γλωσσικό μοντέλο.",
    },
    "en": {
        "types": {"forehand": "Forehand", "backhand": "Backhand",
                  "serve_overhead": "Serve / smash", "unknown": "Unknown stroke"},
        "captions": {"backswing": "Preparation", "impact": "Contact",
                     "finish": "Finish", "corrected": "Corrected angle"},
        "metrics": {},  # falls back to the English labels in report.METRICS
        "summary": "{n} strokes: {good} good, {ok} average, {needs_work} to improve.",
        "none": "No strokes were found in the video.",
        "camera": "Angles were measured from a single camera and are approximate.",
        "coverage": "The player is visible in only {p}% of the video.",
        "no_llm": "For {k} of {n} strokes the texts came from rules, without a language model.",
    },
}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _issues(evaluation, flags):
    """Mistakes of one stroke: the LLM's when it answered, else the rules'.
    image_role names the key frame that shows the mistake, null if unknown."""
    if evaluation:
        return [{"code": i.get("code"), "title": i.get("issue", ""),
                 "why": i.get("why") or None, "fix": i.get("fix") or None,
                 "image_role": i.get("image_role")}
                for i in evaluation.get("issues", [])]
    return [{"code": f["code"], "title": f["text"], "why": None, "fix": None,
             "image_role": None} for f in flags]


def _images(rec, clips, images_dir, text):
    out = []
    for role, name in rec["keyframes"].items():
        src = clips / name
        if not src.exists():
            continue
        shutil.copyfile(src, images_dir / src.name)
        out.append({"role": role, "file": f"images/{src.name}",
                    "caption": text["captions"].get(role, role)})
    return out


def _event(path, images_dir, text):
    rec = _load(path)
    ev = _load(path.with_name(path.stem + ".eval.json"))
    s, evaluation = rec["stroke"], ev["evaluation"]
    return {
        "id": s["index"],
        "type": s["type"],
        "label": text["types"].get(s["type"], s["type"]),
        "type_confidence": s.get("type_confidence"),
        "time_s": s["impact_s"],
        "rating": ev["rating"],
        "group": ev["group"],
        "text_source": "llm" if evaluation else "rules",
        "summary": (evaluation or {}).get("summary") or None,
        "images": _images(rec, path.parent, images_dir, text),
        "metrics": [{"key": key, "label": text["metrics"].get(key, label),
                     "value": s[key], "unit": unit}
                    for key, label, unit, _ in METRICS if s.get(key) is not None],
        "strengths": (evaluation or {}).get("strengths", []),
        "issues": _issues(evaluation, ev["flags"]),
        "drills": (evaluation or {}).get("drills", []),
    }


def stroke_files(work_dir):
    return sorted(p for p in (Path(work_dir) / "clips").glob("stroke_*.json")
                  if not p.name.endswith(".eval.json"))


def build(work_dir, images_dir, lang="el", size=None):
    """Return the result dict and copy the key frames into images_dir.

    work_dir is an analysis folder after analyze.py and `evaluate.py --all`.
    size is the video's (width, height), when known.
    """
    work_dir, images_dir = Path(work_dir), Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    text, info = TEXT[lang], _load(work_dir / "summary.json")
    events = sorted((_event(p, images_dir, text) for p in stroke_files(work_dir)),
                    key=lambda e: e["id"])
    n, count = len(events), Counter(e["group"] for e in events)
    groups = {g: count.get(g, 0) for g in ("good", "ok", "needs_work")}

    warnings = [text["camera"]]
    if info["athlete_coverage"] < 0.8:
        warnings.append(text["coverage"].format(p=round(info["athlete_coverage"] * 100)))
    by_rules = sum(e["text_source"] == "rules" for e in events)
    if by_rules:
        warnings.append(text["no_llm"].format(k=by_rules, n=n))

    width, height = size or (None, None)
    return {
        "schema_version": SCHEMA_VERSION,
        "module_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": info["sport"],
        "hand": info["hand"],
        "lang": lang,
        "video": {"fps": round(info["fps"], 3),
                  "duration_s": round(info["frames"] / info["fps"], 2),
                  "width": width, "height": height},
        "summary": {"text": text["summary"].format(n=n, **groups) if n else text["none"],
                    "events_total": n, "groups": groups},
        "events": events,
        "warnings": warnings,
    }
