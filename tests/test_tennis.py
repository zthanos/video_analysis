"""Synthetic check of stroke detection and classification (no models needed).

Run:  python -m pytest tests   (or: python tests/test_tennis.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vscrab import signals, tennis  # noqa: E402
from vscrab.keypoints import IDX, NUM  # noqa: E402

FPS = 30.0


def ease(a, b, n):
    t = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    return a[None] + (b - a)[None] * t[:, None]


def synthetic_player(T=330):
    """Right-handed player seen from behind (player's right = image right):
    forehand at ~2s, backhand at ~5s, serve at ~8s."""
    base = {
        "nose": (320, 262), "head": (320, 250), "neck": (320, 300),
        "left_eye": (314, 258), "right_eye": (326, 258),
        "left_ear": (308, 260), "right_ear": (332, 260),
        "left_shoulder": (295, 300), "right_shoulder": (345, 300),
        "left_elbow": (285, 350), "right_elbow": (355, 350),
        "left_wrist": (280, 390), "right_wrist": (360, 385),
        "left_hip": (300, 400), "right_hip": (340, 400), "hip": (320, 400),
        "left_knee": (298, 470), "right_knee": (342, 470),
        "left_ankle": (296, 540), "right_ankle": (344, 540),
        "left_heel": (292, 545), "right_heel": (348, 545),
        "left_big_toe": (290, 552), "right_big_toe": (350, 552),
        "left_small_toe": (286, 550), "right_small_toe": (354, 550),
    }
    K = np.zeros((T, NUM, 2))
    for n, xy in base.items():
        K[:, IDX[n]] = xy
    rest = np.array(base["right_wrist"], float)
    w = np.repeat(rest[None], T, 0)

    def swing(t0, back, through, prep=15, fast=6, ret=15):
        seq = [ease(rest, back, prep), ease(back, through, fast),
               ease(through, rest, ret)]
        seq = np.concatenate(seq)
        w[t0:t0 + len(seq)] = seq

    swing(45, np.array([450., 330.]), np.array([240., 320.]))   # forehand
    swing(135, np.array([200., 330.]), np.array([430., 320.]))  # backhand
    swing(225, np.array([330., 230.]), np.array([365., 110.]))  # serve
    K[:, IDX["right_wrist"]] = w
    # ready position: the free hand rests on the racket throat
    K[:, IDX["left_wrist"]] = w + np.array([12.0, 8.0])
    # forehand: the free hand leaves the racket and points forward
    K[45:70, IDX["left_wrist"]] = (250.0, 330.0)
    # one-handed backhand: the free hand stays on the racket during the
    # backswing and lets go as the forward swing starts
    K[150:175, IDX["left_wrist"]] = (280.0, 390.0)
    S = np.ones((T, NUM))
    return K, S


def test_detect_and_classify():
    K, S = synthetic_player()
    Kc = signals.clean(K, S)
    strokes, _ = tennis.analyze(Kc, FPS, hand="right")
    types = [s.type for s in strokes]
    assert types == ["forehand", "backhand", "serve_overhead"], types
    assert all(np.isfinite(s.elbow_angle_impact) for s in strokes)
    # mirrored player (left-handed, same motion mirrored) gives same labels
    Km = K.copy()
    Km[..., 0] = 640 - Km[..., 0]
    # mirroring swaps image sides but not the player's own left/right labels,
    # so swap the L/R keypoints to describe a left-hander correctly
    from vscrab.keypoints import NAMES
    perm = [IDX[n.replace("left", "TMP").replace("right", "left")
                  .replace("TMP", "right")] for n in NAMES]
    Km = Km[:, perm]
    strokes_l, _ = tennis.analyze(signals.clean(Km, S), FPS, hand="left")
    assert [s.type for s in strokes_l] == types


def test_contact_from_ball_and_racket():
    K, S = synthetic_player()
    Kc = signals.clean(K, S)
    T = len(K)
    objects = [{"balls": [], "rackets": []} for _ in range(T)]
    # a leaf-like false ball far away all the time, the real ball reaching
    # the racket 3 frames before the wrist-speed peak of the forehand (63)
    for f in range(T):
        objects[f]["balls"].append([600.0, 580.0, 0.2])
    for f in range(52, 66):
        objects[f]["balls"].append([320.0 + 15 * abs(60 - f) + 2, 320.0, 0.5])
        objects[f]["rackets"].append([300.0, 300.0, 340.0, 340.0, 0.4])
    strokes, _ = tennis.analyze(Kc, FPS, hand="right", objects=objects)
    s = strokes[0]
    assert s.contact_source == "ball+racket"
    assert s.impact_frame == 60
    assert [x.contact_source for x in strokes[1:]] == ["wrist_speed", "wrist_speed"]


def test_gaps_are_filled():
    K, S = synthetic_player()
    S[100:105] = 0.0
    Kc = signals.clean(K, S)
    assert np.isfinite(Kc[100:105]).all()
    S[10:60] = 0.0
    Kc = signals.clean(K, S)
    assert np.isnan(Kc[30]).all()


def test_report_files(tmp_path):
    import json
    from vscrab import report
    K, S = synthetic_player()
    strokes, sr = tennis.analyze(signals.clean(K, S), FPS, hand="right")
    report.write(tmp_path, strokes, sr, {"video": "x.mp4", "fps": FPS,
                                         "hand": "right", "sport": "tennis"})
    rec = json.loads((tmp_path / "clips" / "stroke_01_forehand.json").read_text())
    phases = [r["phase"] for r in rec["frames"]]
    assert phases[0] == "preparation" and "impact" in phases
    assert phases[-1] == "follow_through"
    assert (tmp_path / "clips" / "stroke_01_forehand.md").exists()
    assert (tmp_path / "report.md").exists()


if __name__ == "__main__":
    test_detect_and_classify()
    test_contact_from_ball_and_racket()
    test_gaps_are_filled()
    print("ok")
