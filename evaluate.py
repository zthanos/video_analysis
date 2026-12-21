#!/usr/bin/env python3
"""Evaluate strokes with a local LLM (Ollama) and group them by rating.

    uv run evaluate.py out/test --stroke 1          # one stroke
    uv run evaluate.py out/test --all               # all strokes + ratings.md
    uv run evaluate.py out/test --all --no-llm      # rules only, no Ollama

Needs `ollama serve` running and the model pulled: `ollama pull qwen3.5:4b`.
Per stroke it writes clips/stroke_XX_<type>.eval.json / .eval.md; with --all
also ratings.md and ratings.json (groups: good >= 7, ok 5-6, needs_work <= 4).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from vscrab import coach


def load_strokes(out_dir):
    clips = out_dir / "clips"
    files = sorted(p for p in clips.glob("stroke_*.json")
                   if not p.name.endswith(".eval.json"))
    if not files:
        sys.exit(f"no stroke files in {clips}: run analyze.py first")
    return [(p, json.loads(p.read_text())) for p in files]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="analysis folder, e.g. out/test")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stroke", type=int, default=1, help="stroke number (default 1)")
    g.add_argument("--all", action="store_true", help="evaluate every stroke and group them")
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--images", action="store_true",
                    help="also send the 3 key-frame images (model must accept images)")
    ap.add_argument("--think", action="store_true", help="let the model think (slower)")
    ap.add_argument("--lang", choices=["el", "en"], default="el")
    ap.add_argument("--no-llm", action="store_true", help="rule-based rating only")
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    strokes = load_strokes(out)
    if not a.all:
        strokes = [x for x in strokes if x[1]["stroke"]["index"] == a.stroke]
        if not strokes:
            sys.exit(f"stroke {a.stroke} not found")

    results = []
    for path, rec in strokes:
        s = rec["stroke"]
        flags = coach.rule_flags(s)
        ev, meta, source = None, {}, "κανόνες"
        if not a.no_llm:
            md = path.with_suffix(".md").read_text()
            imgs = ([path.parent / f for f in rec["keyframes"].values()
                     if (path.parent / f).exists()] if a.images else None)
            t0 = time.time()
            try:
                ev, meta = coach.ask_ollama(
                    coach.build_messages(md, flags, a.lang, imgs),
                    a.model, a.host, a.think)
                source = a.model
            except Exception as e:  # keep going with rules only
                print(f"  #{s['index']}: LLM failed ({e}); using rules")
            meta["seconds"] = round(time.time() - t0, 1)
        rating = ev["rating"] if ev else coach.rule_rating(flags)
        res = {"stroke": s, "rating": rating, "group": coach.group_of(rating),
               "source": source, "rule_rating": coach.rule_rating(flags),
               "flags": flags, "evaluation": ev, "llm": meta,
               "issues": [i.get("issue", "") for i in (ev or {}).get("issues", [])],
               "clip": rec["clip"]}
        results.append(res)
        eval_json = path.with_name(path.stem + ".eval.json")
        eval_md = path.with_name(path.stem + ".eval.md")
        eval_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        eval_md.write_text(coach.eval_markdown(s, flags, ev, rating, source))
        print(f"#{s['index']:02d} {s['type']:15s} {rating}/10 "
              f"({coach.GROUP_LABEL[res['group']]}, {source}) -> {eval_md.name}")

    if a.all:
        video = strokes[0][1]["context"]["video"]
        (out / "ratings.md").write_text(coach.grouping_markdown(results, video))
        (out / "ratings.json").write_text(json.dumps(
            [{k: r[k] for k in ("rating", "group", "source", "rule_rating", "issues", "clip")}
             | {"index": r["stroke"]["index"], "type": r["stroke"]["type"],
                "flags": [f["code"] for f in r["flags"]]} for r in results],
            indent=2, ensure_ascii=False))
        print(f"grouping -> {out / 'ratings.md'}")
    elif ev:
        print("\n" + coach.eval_markdown(results[0]["stroke"], results[0]["flags"],
                                          ev, results[0]["rating"], source))


if __name__ == "__main__":
    main()
