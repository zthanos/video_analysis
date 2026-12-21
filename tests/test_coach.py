"""Rule flags, grouping and LLM-answer parsing (no Ollama needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vscrab import coach  # noqa: E402


def stroke(**kw):
    base = dict(index=1, type="forehand", two_handed=False,
                min_knee_angle_prep=140.0, contact_lateral_offset=0.8,
                shoulder_turn_range=60.0, elbow_angle_impact=140.0,
                wrist_height_impact=0.6, trunk_lean_impact=10.0)
    return base | kw


def test_clean_stroke_has_no_flags():
    assert coach.rule_flags(stroke()) == []
    assert coach.group_of(coach.rule_rating([])) == "good"


def test_flags_and_rating():
    f = coach.rule_flags(stroke(min_knee_angle_prep=170.0,
                                contact_lateral_offset=0.1))
    assert {x["code"] for x in f} == {"little_knee_bend", "contact_close_to_body"}
    assert coach.rule_rating(f) == 5 and coach.group_of(5) == "ok"


def test_missing_values_do_not_flag():
    assert coach.rule_flags(stroke(min_knee_angle_prep=None)) == []


def test_parse_json_tolerates_think_and_text():
    obj = coach.parse_json('<think>x</think> ok: {"rating": 11.2, "summary": "s"}')
    assert obj["rating"] == 10 and obj["issues"] == []


def test_grouping_markdown():
    rs = [{"stroke": stroke(index=i), "rating": r, "group": coach.group_of(r),
           "flags": [], "issues": [], "clip": f"c{i}.mp4"}
          for i, r in [(1, 8), (2, 3), (3, 6)]]
    md = coach.grouping_markdown(rs, "v.mp4")
    assert "| forehand | 1 | 1 | 1 | 3 | 5.7 |" in md
    assert "καλύτερο #1" in md and "χειρότερο #2" in md
