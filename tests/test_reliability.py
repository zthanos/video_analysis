"""Reliability of the metrics on a synthetic player with known problems."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_tennis import FPS, synthetic_player  # noqa: E402
from vscrab import signals, tennis  # noqa: E402
from vscrab.keypoints import IDX  # noqa: E402
from vscrab.reliability import UNITS, Assessor  # noqa: E402

ROTATION = ("shoulder_hip_separation_max", "shoulder_turn_range")


def measure(K, S, stroke=0, fps=FPS):
    Kc = signals.clean(K, S)
    strokes, sr = tennis.analyze(Kc, fps)
    return strokes[stroke], Assessor(K, S, Kc, sr, fps).assess(strokes[stroke])


def test_good_data():
    s, m = measure(*synthetic_player())
    assert list(m) == list(UNITS)
    for key in ("min_knee_angle_prep", "trunk_lean_impact"):
        assert m[key].reliability == 0.9 and m[key].reasons == []
    # half the frame rate the peak speed needs
    assert m["peak_wrist_speed"].reliability <= 0.45
    assert "low_fps" in m["peak_wrist_speed"].reasons
    # rotations seen by one camera never reach the 0.4 a reader asks for
    for key in ROTATION:
        assert m[key].reliability <= 0.3 and "projection_2d" in m[key].reasons


def side_on(K):
    """The shoulder and hip lines collapse and flip, as in the clip where the
    separation came out at 137-144 degrees."""
    K = K.copy()
    s, _ = measure(K, np.ones(K.shape[:2]))
    for pair, y, tilt in ((("left_shoulder", "right_shoulder"), 300, 1.5),
                          (("left_hip", "right_hip"), 400, -1.0)):
        half = np.full(len(K), 25.0)
        n = s.impact_frame - s.start_frame
        half[s.start_frame:s.impact_frame] = np.linspace(4, -2, n)
        K[:, IDX[pair[0]]] = np.stack([320 - half, np.full(len(K), y - tilt)], 1)
        K[:, IDX[pair[1]]] = np.stack([320 + half, np.full(len(K), y + tilt)], 1)
    return K


def test_side_on_rotation_is_not_measured():
    K = side_on(synthetic_player()[0])
    sh = signals.line_angle(signals.P(K, "left_shoulder"), signals.P(K, "right_shoulder"))
    hp = signals.line_angle(signals.P(K, "left_hip"), signals.P(K, "right_hip"))
    assert np.abs(signals.wrap180(sh - hp)).max() > 100   # what 1.0 reported
    _, m = measure(K, np.ones(K.shape[:2]))
    for key in ROTATION[:1]:
        assert m[key].value is None and m[key].reliability == 0
        assert m[key].reasons[0] == "foreshortened" and m[key].frame is None


def test_low_scores_and_gaps():
    K, S = synthetic_player()
    s, _ = measure(K, S)
    knee = IDX["left_knee"]
    S[:, knee] = 0.4
    _, m = measure(K, S)
    assert "low_keypoint_score" in m["knee_angle_impact"].reasons
    assert m["knee_angle_impact"].reliability < 0.4
    S[:, knee] = 1
    S[s.impact_frame - 2:s.impact_frame + 1, knee] = 0.1
    _, m = measure(K, S)
    assert m["knee_angle_impact"].reasons == ["interpolated"]
    S[s.impact_frame - 20:s.impact_frame + 20, knee] = 0.1   # too long to fill
    S[s.impact_frame - 20:s.impact_frame + 20, IDX["right_knee"]] = 0.1
    _, m = measure(K, S)
    assert m["knee_angle_impact"].value is None
    assert m["knee_angle_impact"].reasons[0] == "low_keypoint_score"


def test_side_swap():
    K, S = synthetic_player()
    s, _ = measure(K, S)
    a, b = IDX["left_shoulder"], IDX["right_shoulder"]
    f = s.impact_frame - 10
    K[f:f + 3, [a, b]] = K[f:f + 3, [b, a]]
    _, m = measure(K, S)
    for key in ROTATION:
        assert "side_swap" in m[key].reasons and m[key].reliability < 0.1


def test_stroke_cut_by_the_start_of_the_video():
    K, S = synthetic_player()
    s, _ = measure(K, S)
    cut = s.impact_frame - 10
    _, m = measure(K[cut:], S[cut:])
    assert "partial_window" in m["min_knee_angle_prep"].reasons
    assert "partial_window" not in m["knee_angle_impact"].reasons
