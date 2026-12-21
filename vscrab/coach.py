"""Stroke evaluation: rule-based flags + local LLM (Ollama) + grouping.

The rules are simple 2D heuristics that give the LLM (and the grouping)
something concrete to anchor on; thresholds are deliberately conservative
and can be tuned in RULES.
"""
import base64
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

GROUPS = [("good", 7), ("ok", 5), ("needs_work", 0)]  # rating >= threshold
GROUP_LABEL = {"good": "Καλά", "ok": "Μέτρια", "needs_work": "Για βελτίωση"}

# code, applies to, test(stroke) -> bool, severity (2 major / 1 minor), text
RULES = [
    ("little_knee_bend", {"forehand", "backhand"},
     lambda s: _gt(s, "min_knee_angle_prep", 160), 2,
     "Λίγο λύγισμα γονάτων στην προετοιμασία (γωνία γονάτου > 160°)."),
    ("contact_close_to_body", {"forehand"},
     lambda s: _lt(s, "contact_lateral_offset", 0.3), 2,
     "Επαφή πολύ κοντά στο σώμα στο forehand (μικρή πλάγια απόσταση)."),
    ("contact_close_to_body", {"backhand"},
     lambda s: _gt(s, "contact_lateral_offset", -0.3), 2,
     "Επαφή πολύ κοντά στο σώμα στο backhand (μικρή πλάγια απόσταση)."),
    ("little_shoulder_turn", {"forehand", "backhand"},
     lambda s: _lt(s, "shoulder_turn_range", 20), 1,
     "Μικρή περιστροφή ώμων (< 20° στην εικόνα)."),
    ("cramped_arm", {"forehand"},
     lambda s: not s.get("two_handed") and _lt(s, "elbow_angle_impact", 100), 1,
     "Λυγισμένο χέρι στην επαφή (αγκώνας < 100°)."),
    ("low_contact", {"forehand", "backhand"},
     lambda s: _lt(s, "wrist_height_impact", 0.0), 1,
     "Επαφή χαμηλά, κάτω από τη λεκάνη."),
    ("strong_trunk_lean", {"forehand", "backhand", "serve_overhead"},
     lambda s: _gt(s, "trunk_lean_impact", 25), 1,
     "Μεγάλη κλίση κορμού στην επαφή (> 25°)."),
    ("bent_arm_serve", {"serve_overhead"},
     lambda s: _lt(s, "elbow_angle_impact", 150), 2,
     "Το χέρι δεν τεντώνει στην επαφή του σερβίς (αγκώνας < 150°)."),
]


def _gt(s, k, v):
    return s.get(k) is not None and s[k] > v


def _lt(s, k, v):
    return s.get(k) is not None and s[k] < v


def rule_flags(stroke):
    out = []
    for code, types, test, sev, text in RULES:
        if stroke["type"] in types and test(stroke):
            out.append({"code": code, "severity": sev, "text": text})
    return out


def rule_rating(flags):
    return max(1, min(10, 9 - sum(2 if f["severity"] == 2 else 1 for f in flags)))


def group_of(rating):
    for name, thr in GROUPS:
        if rating >= thr:
            return name
    return "needs_work"


# ---------------------------------------------------------------- LLM ------

SCHEMA = {
    "type": "object",
    "properties": {
        "rating": {"type": "integer", "minimum": 1, "maximum": 10},
        "summary": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {"issue": {"type": "string"}, "why": {"type": "string"},
                           "fix": {"type": "string"}},
            "required": ["issue", "why", "fix"]}},
        "drills": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["rating", "summary", "strengths", "issues", "drills"],
}

SYSTEM = {
    "el": ("Είσαι έμπειρος προπονητής τένις. Αξιολογείς ένα χτύπημα από "
           "μετρήσεις στάσης σώματος (2D, μία κάμερα, άρα κατά προσέγγιση). "
           "Βασίσου ΜΟΝΟ στα δεδομένα που σου δίνονται, μην επινοείς τιμές. "
           "Βαθμολόγησε 1-10 (10 = άψογη τεχνική για ερασιτέχνη). "
           "Απάντησε στα ελληνικά, σύντομα, ΜΟΝΟ με JSON στο ζητούμενο σχήμα."),
    "en": ("You are an experienced tennis coach. You evaluate one stroke from "
           "2D pose measurements of a single camera (approximate). Use ONLY "
           "the data given, do not invent numbers. Rate 1-10 (10 = flawless "
           "technique for a club player). Answer briefly, ONLY with JSON in "
           "the requested schema."),
}


def build_messages(stroke_md, flags, lang="el", images=None):
    flag_txt = "\n".join(f"- {f['text']}" for f in flags) or "- (καμία)"
    user = (f"{stroke_md}\n\n## Αυτόματες σημαίες (κανόνες)\n{flag_txt}\n\n"
            "Δώσε: rating, summary (1-2 προτάσεις), strengths (έως 3), "
            "issues (έως 3, με issue/why/fix), drills (έως 3).")
    msg = {"role": "user", "content": user}
    if images:
        msg["images"] = [base64.b64encode(Path(p).read_bytes()).decode()
                         for p in images]
    return [{"role": "system", "content": SYSTEM[lang]}, msg]


def _post(host, payload, timeout):
    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_json(text):
    """Parse the model's JSON, tolerating <think> blocks or code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in model output")
    obj = json.loads(m.group(0))
    obj["rating"] = int(max(1, min(10, round(float(obj["rating"])))))
    for k in ("strengths", "issues", "drills"):
        obj.setdefault(k, [])
    obj.setdefault("summary", "")
    return obj


def ask_ollama(messages, model="qwen3.5:4b", host="http://localhost:11434",
               think=False, temperature=0.2, timeout=600):
    """Call Ollama /api/chat with a JSON schema. Some Ollama versions ignore
    the schema when thinking is off; if the answer does not parse, retry once
    with thinking on (the schema is honoured there)."""
    payload = {"model": model, "messages": messages, "stream": False,
               "format": SCHEMA, "think": think,
               "options": {"temperature": temperature}}
    last = None
    for attempt_think in ([think, True] if not think else [True]):
        payload["think"] = attempt_think
        resp = _post(host, payload, timeout)
        content = resp.get("message", {}).get("content", "")
        try:
            return parse_json(content), {"think": attempt_think,
                                         "eval_count": resp.get("eval_count"),
                                         "total_duration_s": round((resp.get("total_duration") or 0) / 1e9, 1)}
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"model answer was not valid JSON: {last}")


# ------------------------------------------------------------ outputs ------

def eval_markdown(stroke, flags, ev, rating, source):
    lines = [f"# Αξιολόγηση: χτύπημα #{stroke['index']} ({stroke['type']})", "",
             f"**Βαθμός: {rating}/10** ({GROUP_LABEL[group_of(rating)]}, πηγή: {source})", ""]
    if ev:
        lines += [ev.get("summary", ""), ""]
        if ev.get("strengths"):
            lines += ["## Δυνατά σημεία", ""] + [f"- {x}" for x in ev["strengths"]] + [""]
        if ev.get("issues"):
            lines += ["## Τι να βελτιώσεις", "",
                      "| θέμα | γιατί | πώς |", "|---|---|---|"]
            lines += [f"| {i.get('issue','')} | {i.get('why','')} | {i.get('fix','')} |"
                      for i in ev["issues"]] + [""]
        if ev.get("drills"):
            lines += ["## Ασκήσεις", ""] + [f"- {x}" for x in ev["drills"]] + [""]
    lines += ["## Σημαίες κανόνων", ""]
    lines += [f"- {f['text']}" for f in flags] or ["- καμία"]
    return "\n".join(lines) + "\n"


def grouping_markdown(results, video):
    """results: list of dicts with stroke, rating, group, flags, clip."""
    lines = [f"# Ομαδοποίηση χτυπημάτων: `{video}`", ""]
    types = sorted({r["stroke"]["type"] for r in results})
    groups = [g for g, _ in GROUPS]
    lines += ["## Πόσα καλά, πόσα για βελτίωση", "",
              "| είδος | " + " | ".join(GROUP_LABEL[g] for g in groups) + " | σύνολο | μέσος βαθμός |",
              "|---|" + "---|" * (len(groups) + 2)]
    for t in types + ["όλα"]:
        rs = [r for r in results if t == "όλα" or r["stroke"]["type"] == t]
        if not rs:
            continue
        c = Counter(r["group"] for r in rs)
        avg = sum(r["rating"] for r in rs) / len(rs)
        lines.append(f"| {t} | " + " | ".join(str(c.get(g, 0)) for g in groups)
                     + f" | {len(rs)} | {avg:.1f} |")
    lines += ["", "## Συχνότερα θέματα (κανόνες)", ""]
    fc = Counter(f["text"] for r in results for f in r["flags"])
    lines += [f"- {n}× {t}" for t, n in fc.most_common()] or ["- κανένα"]
    lines += ["", "## Παραδείγματα για σύγκριση", "",
              "Για κάθε είδος: το καλύτερο χτύπημα (πρότυπο) και το χειρότερο (τι να αποφύγεις).", ""]
    for t in types:
        rs = sorted([r for r in results if r["stroke"]["type"] == t],
                    key=lambda r: (-r["rating"], r["stroke"]["index"]))
        best, worst = rs[0], rs[-1]
        if len(rs) == 1:
            lines.append(f"- **{t}**: μόνο ένα χτύπημα, #{best['stroke']['index']} "
                         f"({best['rating']}/10, `{best['clip']}`)")
            continue
        lines.append(f"- **{t}**: καλύτερο #{best['stroke']['index']} "
                     f"({best['rating']}/10, `{best['clip']}`), χειρότερο "
                     f"#{worst['stroke']['index']} ({worst['rating']}/10, `{worst['clip']}`)")
    for g in groups:
        rs = [r for r in results if r["group"] == g]
        if not rs:
            continue
        lines += ["", f"## {GROUP_LABEL[g]} ({len(rs)})", "",
                  "| # | είδος | βαθμός | κύριο θέμα | clip |", "|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: -r["rating"]):
            top = (r["issues"][0] if r["issues"] else
                   (r["flags"][0]["text"] if r["flags"] else "–"))
            lines.append(f"| {r['stroke']['index']} | {r['stroke']['type']} | "
                         f"{r['rating']} | {top} | `{r['clip']}` |")
    return "\n".join(lines) + "\n"
