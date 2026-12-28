"""The running analysis on a synthetic runner with known angles and timing."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_library import files, load, output, vision  # noqa: E402,F401
from vscrab import analyze_video, running, video  # noqa: E402
from vscrab.keypoints import IDX, NUM  # noqa: E402

TORSO = 120.0                 # pixels
STRIDE, STANCE = 0.72, 0.26   # seconds: 166.7 steps/min
LEAN, STRIKE = 8.0, 15.0      # trunk forward, toes up at contact
AHEAD, BEHIND = 0.45, 0.75    # ankle to hips at contact and toe-off, torso lengths
BOUNCE = 0.16


def _smooth(u):
    return u * u * (3 - 2 * u)


def _foot(u):
    """(forward position of the ankle, height of the lowest end of the sole, sole
    angle) at phase u of the stride, 0 = contact. On the ground the height is 0."""
    st = STANCE / STRIDE
    if u < st:
        v = u / st
        lift = max(0.0, (v - 0.6) / 0.4)
        flat = max(0.0, 1 - v / 0.2)
        return AHEAD - (AHEAD + BEHIND) * v, 0.0, STRIKE * flat - 40 * lift ** 2
    v = (u - st) / (1 - st)
    # forward past the landing point and back again, as a real foot does
    x = -BEHIND + (AHEAD + BEHIND + 0.12) * _smooth(min(1, v / 0.85))
    x -= 0.12 * max(0.0, (v - 0.85) / 0.15)
    return x, 0.6 * np.sin(np.pi * v), -40 + (40 + STRIKE) * _smooth(min(1, v / 0.9))


def runner(fps=120, seconds=12, right=True, lean=LEAN, stride=STRIDE, noise=0.0, roll=0.0,
           shoulders=0.1, seed=0):
    """Side view. right: running towards the right of the image."""
    T = int(fps * seconds)
    XY = np.zeros((T, NUM, 2))
    for i in range(T):
        phase = i / fps / stride
        hips = np.array([0.0, 1.75 + BOUNCE / 2 * np.cos(4 * np.pi * (phase - 0.18))])
        up = np.array([np.sin(np.radians(lean)), np.cos(np.radians(lean))])
        neck = hips + up
        put = lambda name, p: XY.__setitem__((i, IDX[name]), p)      # noqa: E731
        for s, sign, shift in (("right", 1, 0.0), ("left", -1, 0.5)):
            hip, shoulder = hips + (0.03 * sign, 0), neck + (shoulders / 2 * sign, 0)
            x, low, sole = _foot((phase + shift) % 1)
            a = np.radians(sole)
            along, normal = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            heel, toe = -0.15 * normal - 0.1 * along, -0.15 * normal + 0.35 * along
            ankle = np.array([x, low - min(heel[1], toe[1])])
            d = ankle - hip
            n = min(np.linalg.norm(d), 1.79)
            bend = np.sqrt(0.9 ** 2 - (n / 2) ** 2)
            knee = hip + d / 2 + bend * np.array([-d[1], d[0]]) / np.linalg.norm(d)
            put(f"{s}_hip", hip), put(f"{s}_knee", knee), put(f"{s}_ankle", ankle)
            put(f"{s}_heel", ankle + heel), put(f"{s}_big_toe", ankle + toe)
            put(f"{s}_small_toe", ankle + toe - 0.05 * along)
            swing = 25 * np.sin(2 * np.pi * (phase + shift)) * np.pi / 180
            elbow = shoulder + 0.6 * np.array([np.sin(swing), -np.cos(swing)])
            put(f"{s}_shoulder", shoulder), put(f"{s}_elbow", elbow)
            put(f"{s}_wrist", elbow + 0.5 * np.array([np.cos(swing), np.sin(swing)]))
            put(f"{s}_ear", neck + (0.1, 0.45)), put(f"{s}_eye", neck + (0.2, 0.5))
        put("nose", neck + (0.25, 0.4)), put("head", neck + (0.1, 0.7))
        put("neck", neck), put("hip", hips)
    r = np.radians(roll)
    XY = XY @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
    XY += np.random.default_rng(seed).normal(0, noise, XY.shape)
    K = np.stack([320 + (1 if right else -1) * TORSO * XY[..., 0], 560 - TORSO * XY[..., 1]], -1)
    S = np.full((T, NUM), 0.9)
    return K.astype(np.float32), S.astype(np.float32)


def by_type(run):
    return {e.type: e for e in run.events}


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("fps,noise", [(120, 0.0), (120, 0.012), (60, 0.012)])
def test_known_runner(fps, noise, right):
    run = running.analyze(*runner(fps, noise=noise, right=right), fps)
    ev = by_type(run)
    assert set(ev) == {"run", "left_steps", "right_steps"} and run.warnings == []
    assert run.near == ("right" if right else "left")
    body = ev["run"].measures
    assert set(body) == set(running.RUN_UNITS)
    assert body["cadence"].value == pytest.approx(120 / STRIDE, abs=3)
    assert body["trunk_lean_forward"].value == pytest.approx(LEAN, abs=0.5)
    assert body["neck_lean_forward"].value == pytest.approx(12.5, abs=1)
    assert body["elbow_angle_mean"].value == pytest.approx(90, abs=1.5)
    assert body["vertical_oscillation"].value == pytest.approx(BOUNCE, abs=0.04)
    for side in ("left", "right"):
        m = ev[f"{side}_steps"].measures
        assert set(m) == set(running.LEG_UNITS)
        assert m["contact_time"].value == pytest.approx(STANCE, abs=0.02)
        assert m["foot_angle_contact"].value == pytest.approx(STRIKE, abs=4)
        assert m["foot_ahead_of_hips_contact"].value == pytest.approx(AHEAD, abs=0.1)
        assert m["contact_time"].samples >= 13
        far = side != run.near
        for x in m.values():
            assert ("far_leg" in x.reasons) == far
    near = ev[f"{run.near}_steps"].measures
    assert all(m.reliability >= 0.4 for m in near.values())


def test_events_are_close_to_the_truth():
    fps = 120
    run = running.analyze(*runner(fps, noise=0.012), fps)
    for s in run.strides["right"]:
        contact = s.contact / fps % STRIDE
        off = (s.toe_off / fps - STANCE) % STRIDE
        for err in (contact, off):
            assert min(err, STRIDE - err) < 0.02


def test_leg_angles_against_the_exact_geometry():
    fps = 100                                  # contact and toe-off fall on whole frames
    K, S = runner(fps)

    def at(t, a, b):
        """Forward and upward distance from a to b at time t."""
        d = K[round(t * fps), IDX[f"right_{b}"]] - K[round(t * fps), IDX[f"right_{a}"]]
        return d[0], -d[1]
    m = by_type(running.analyze(K, S, fps))["right_steps"].measures
    x, y = at(STRIDE, "ankle", "knee")
    assert m["shin_angle_contact"].value == pytest.approx(-np.degrees(np.arctan2(x, y)), abs=3)
    x, y = at(STRIDE + STANCE, "knee", "hip")
    assert m["thigh_angle_toe_off"].value == pytest.approx(np.degrees(np.arctan2(x, y)), abs=3)
    u, v = np.array(at(STRIDE, "knee", "hip")), np.array(at(STRIDE, "knee", "ankle"))
    knee = np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    assert m["knee_angle_contact"].value == pytest.approx(knee, abs=3)


def test_one_frame_matters_more_at_low_fps():
    def rel(fps):
        run = running.analyze(*runner(fps, noise=0.01), fps)
        return by_type(run)["right_steps"].measures["contact_time"]
    assert rel(30).reliability < rel(60).reliability < rel(120).reliability
    assert "low_fps" in rel(30).reasons


def test_swapped_legs_are_left_out():
    K, S = runner(noise=0.01)
    clean = by_type(running.analyze(K, S, 120))["right_steps"]
    left = [i for n, i in IDX.items() if n.startswith("left") and n.split("_", 1)[1] in
            ("hip", "knee", "ankle", "heel", "big_toe", "small_toe")]
    right = [i + 1 for i in left]
    for f in (200, 600, 1000):
        K[f:f + 8, left + right] = K[f:f + 8, right + left]
    e = by_type(running.analyze(K, S, 120))["right_steps"]
    assert e.confidence < clean.confidence
    assert "side_swap" in e.measures["knee_angle_contact"].reasons
    assert e.measures["knee_angle_contact"].value == pytest.approx(
        clean.measures["knee_angle_contact"].value, abs=2)


def test_passing_legs_are_not_a_swap():
    for fps in (30, 60, 120):
        assert running._Body(*runner(fps), fps).swaps().sum() == 0


def test_slow_motion_export_keeps_the_angles_only():
    K, S = runner(240, seconds=8)
    ev = by_type(run := running.analyze(K, S, 30))        # 240 fps played at 30
    assert [w["code"] for w in run.warnings] == ["slow_motion"]
    cadence = ev["run"].measures["cadence"]
    assert cadence.value is None and cadence.reasons == ["slow_motion"]
    assert ev["right_steps"].measures["contact_time"].value is None
    assert ev["run"].measures["trunk_lean_forward"].value == pytest.approx(LEAN, abs=0.5)


def test_view_from_behind_and_tilted_camera():
    run = running.analyze(*runner(shoulders=0.7), 120)
    assert "not_side_view" in [w["code"] for w in run.warnings]
    assert all(m.reliability == 0 for e in run.events for m in e.measures.values())

    run = running.analyze(*runner(roll=5.0), 120)
    tilt = {w["code"]: w["value"] for w in run.warnings}
    assert abs(tilt["camera_tilt"]) == pytest.approx(5, abs=1)
    body, leg = (by_type(run)[t].measures for t in ("run", "right_steps"))
    assert "camera_tilt" in body["trunk_lean_forward"].reasons
    assert "camera_tilt" not in leg["foot_angle_contact"].reasons
    assert leg["foot_angle_contact"].value == pytest.approx(STRIKE, abs=5)


def test_standing_still_and_missing_points():
    K, S = runner()
    still = running.analyze(np.repeat(K[:1], 600, axis=0), S[:600], 120)
    assert still.events == [] and [w["code"] for w in still.warnings] == ["no_strides"]
    S[:, [IDX["right_ear"], IDX["right_wrist"]]] = 0.1
    body = by_type(running.analyze(K, S, 120))["run"].measures
    for key in ("neck_lean_forward", "elbow_angle_mean"):
        assert body[key].value is None and body[key].reliability == 0 and body[key].reasons
    assert body["trunk_lean_forward"].value is not None


# ------------------------------------------------------------ the package ----

def test_result(tmp_path, vision, output):          # noqa: F811
    vision.K, vision.S = runner(60, seconds=6, noise=0.005)
    source = tmp_path / "run.mp4"
    w = video.writer(source, 60, 640, 640)
    for _ in range(len(vision.K)):
        w.write(np.full((640, 640, 3), 90, np.uint8))
    w.release()
    analyze_video(source, output, sport="running")
    res = load(output)
    assert res["sport"] == "running" and res["warnings"] == [
        {"code": "single_camera", "value": None}]
    assert [e["type"] for e in res["events"]] == ["run", "left_steps", "right_steps"]
    assert [e["id"] for e in res["events"]] == [1, 2, 3]
    for e, units in zip(res["events"], (running.RUN_UNITS, running.LEG_UNITS, running.LEG_UNITS)):
        assert set(e) == {"id", "type", "type_confidence", "two_handed", "start_s",
                          "backswing_s", "time_s", "end_s", "metrics", "images"}
        assert e["two_handed"] is None and e["backswing_s"] is None
        assert e["start_s"] <= e["time_s"] <= e["end_s"]
        assert {m["key"]: m["unit"] for m in e["metrics"]} == units
        for m in e["metrics"]:
            assert set(m) == {"key", "value", "unit", "reliability", "reliability_reasons",
                              "time_s", "spread", "samples"}
            assert 0 <= m["reliability"] <= 0.9 and m["samples"] >= 3
        roles = [] if e["type"] == "run" else list(running.ROLES)
        assert [i["role"] for i in e["images"]] == roles
        assert all((output / i["file"]).stat().st_size > 0 for i in e["images"])
    assert len(files(output)) == 7
    assert "| trunk_lean_forward |" in (output / "_work" / "report.md").read_text()

    # the same folder and cache for the other sport: nothing is left of the first
    analyze_video(source, output, sport="tennis")
    assert vision.calls == ["tracking", "pose"] and load(output)["sport"] == "tennis"
    assert not [n for n in files(output) if "steps" in n]
    json.dumps(res, allow_nan=False)
