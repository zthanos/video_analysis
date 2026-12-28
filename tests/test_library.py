"""analyze_video and the video-scrabber command on a synthetic player. Only
the two vision models are replaced; their output is what they would return."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_tennis import FPS, synthetic_player  # noqa: E402
import vscrab  # noqa: E402
from vscrab import AnalysisError, analyze_video, api, models, pose, tracking, video  # noqa: E402

METRICS = {
    "peak_wrist_speed": "torso_lengths_per_s", "elbow_angle_impact": "deg",
    "min_knee_angle_prep": "deg", "knee_angle_impact": "deg", "trunk_lean_impact": "deg",
    "shoulder_hip_separation_max": "deg", "shoulder_turn_range": "deg",
    "wrist_height_impact": "torso_lengths", "contact_lateral_offset": "torso_lengths"}


def write_video(path, frames, grey=90):
    w = video.writer(path, FPS, 640, 640)
    for _ in range(frames):
        w.write(np.full((640, 640, 3), grey, np.uint8))
    w.release()


class Vision:
    """Stands in for YOLO and RTMPose and counts how often each one runs."""

    def __init__(self):
        self.K, self.S = synthetic_player()
        self.people = True
        self.fail_at = None         # pose frame where the run breaks
        self.calls = []

    def track(self, path, *args, progress=None, **kw):
        self.calls.append("tracking")
        n = video.probe(path).frames
        for i in range(n):
            if progress:
                progress(i)
        box = {1: [220.0, 100.0, 420.0, 560.0, 0.9]} if self.people else {}
        return [dict(box) for _ in range(n)], [{"balls": [], "rackets": []} for _ in range(n)]

    def estimate(self, path, boxes, est, progress=None):
        self.calls.append("pose")
        for i in range(len(boxes)):
            if i == self.fail_at:
                raise RuntimeError("GPU lost")
            if progress:
                progress(i)
        return self.K, self.S


@pytest.fixture
def vision(monkeypatch):
    v = Vision()
    monkeypatch.setattr(tracking, "track_people", v.track)
    monkeypatch.setattr(pose, "PoseEstimator", lambda *a, **kw: None)
    monkeypatch.setattr(pose, "estimate", v.estimate)
    return v


@pytest.fixture
def source(tmp_path, vision):
    path = tmp_path / "in" / "source.mp4"
    write_video(path, len(vision.K))
    return path


@pytest.fixture
def output(tmp_path):
    return tmp_path / "analysis"


def load(output):
    return json.loads((output / "result.json").read_text())


def files(output):
    """Everything a reader sees, with its content."""
    return {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob("*")
            if p.is_file() and api.WORK not in p.relative_to(output).parts}


def test_result(source, output, vision, tmp_path, monkeypatch):
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    seen = []
    path = analyze_video(source, output, on_progress=lambda *a: seen.append(a))
    assert path == output / "result.json"
    assert not list(elsewhere.iterdir()) and list(source.parent.iterdir()) == [source]
    assert {p.name for p in output.iterdir()} == {"images", "result.json", "_work"}
    assert not list(output.rglob("stroke_*.mp4"))

    assert list(dict.fromkeys(s for s, _ in seen)) == ["tracking", "pose", "rendering"]
    percents = [p for _, p in seen]
    assert percents == sorted(percents) and percents[-1] == 98
    assert len(set(seen)) == len(seen)

    res = load(output)
    # exactly the fields of the contract: no texts, ratings or labels
    assert set(res) == {"schema_version", "module_version", "created_at", "sport",
                        "hand", "video", "events", "warnings"}
    assert (res["schema_version"], res["module_version"]) == ("2.1", vscrab.__version__)
    assert res["video"] == {"fps": 30.0, "duration_s": 11.0, "width": 640, "height": 640,
                            "athlete_coverage": 1.0}
    assert res["warnings"] == [{"code": "single_camera", "value": None},
                               {"code": "low_fps", "value": 30.0}]
    assert [e["type"] for e in res["events"]] == ["forehand", "backhand", "serve_overhead"]
    assert [e["id"] for e in res["events"]] == [1, 2, 3]
    for e in res["events"]:
        assert set(e) == {"id", "type", "type_confidence", "two_handed", "start_s",
                          "backswing_s", "time_s", "end_s", "metrics", "images"}
        assert e["start_s"] <= e["backswing_s"] < e["time_s"] < e["end_s"]
        assert {m["key"]: m["unit"] for m in e["metrics"]} == METRICS
        for m in e["metrics"]:
            assert set(m) == {"key", "value", "unit", "reliability",
                              "reliability_reasons", "time_s"}
            assert 0 <= m["reliability"] <= 1
            if m["value"] is None:
                assert m["reliability"] == 0 and m["reliability_reasons"]
            no_time = m["value"] is None or m["key"] == "shoulder_turn_range"
            assert (m["time_s"] is None) == no_time
        assert [i["role"] for i in e["images"]] == ["backswing", "impact", "finish"]
        assert [i["time_s"] for i in e["images"]] == [e["backswing_s"], e["time_s"], e["end_s"]]
        for i in e["images"]:
            assert set(i) == {"role", "file", "time_s"}
            assert re.fullmatch(r"images/[A-Za-z0-9_-]+\.jpg", i["file"])
            assert (output / i["file"]).stat().st_size > 0


def test_cache_is_used_only_for_the_same_video_and_version(source, output, vision, monkeypatch):
    analyze_video(source, output)
    analyze_video(source, output, hand="left")
    assert vision.calls == ["tracking", "pose"]
    write_video(source, len(vision.K), grey=120)
    os.utime(source, (0, 0))                       # an older file is still another video
    analyze_video(source, output)
    assert vision.calls == ["tracking", "pose"] * 2
    monkeypatch.setattr("vscrab.pipeline.__version__", "9.9.9")
    analyze_video(source, output)
    assert vision.calls == ["tracking", "pose"] * 3
    (output / "_work" / "tracking.npz").write_bytes(b"half a file")
    analyze_video(source, output)
    assert vision.calls == ["tracking", "pose"] * 3 + ["tracking"]


def test_failure_keeps_the_old_result_and_the_next_run_goes_on(source, output, vision):
    analyze_video(source, output)
    before = files(output)
    write_video(source, len(vision.K), grey=120)
    vision.calls.clear()
    vision.fail_at = 100
    with pytest.raises(AnalysisError, match="GPU lost") as e:
        analyze_video(source, output)
    assert e.value.code == "analysis_failed" and files(output) == before
    vision.fail_at = None
    analyze_video(source, output)
    assert vision.calls == ["tracking", "pose", "pose"]    # tracking was not repeated
    after = files(output)
    assert len(after) == 10 and not set(after) & set(before) - {"result.json"}


def test_stop_between_images_and_result(source, output, vision, monkeypatch):
    analyze_video(source, output)
    before = files(output)
    write_video(source, len(vision.K), grey=120)
    with monkeypatch.context() as m:
        def stop(*a, **kw):
            raise OSError("disk full")
        m.setattr(json, "dumps", lambda *a, _real=json.dumps, **kw:
                  stop() if "allow_nan" in kw else _real(*a, **kw))
        with pytest.raises(AnalysisError) as e:
            analyze_video(source, output)
    assert e.value.code == "internal"
    now = files(output)
    assert all(now[name] == data for name, data in before.items())
    analyze_video(source, output)
    assert len(files(output)) == 10


def test_no_strokes_is_a_valid_result(source, output, vision):
    vision.K = np.repeat(vision.K[:1], len(vision.K), axis=0)
    analyze_video(source, output)
    assert load(output)["events"] == [] and not list((output / "images").iterdir())


def test_error_codes(source, output, vision, tmp_path):
    vision.people = False
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    for src, code in ((source, "no_person"), (bad, "unreadable_video"),
                      (tmp_path / "none.mp4", "unreadable_video")):
        with pytest.raises(AnalysisError) as e:
            analyze_video(src, output)
        assert e.value.code == code
    vision.people, vision.S = True, vision.S * 0.08        # a pattern taken for a person
    with pytest.raises(AnalysisError) as e:
        analyze_video(source, output)
    assert e.value.code == "no_person"
    assert not (output / "result.json").exists()
    with pytest.raises(ValueError):
        analyze_video(source, output, sport="golf")


def test_model_files(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_SCRABBER_MODELS", str(tmp_path / "env"))
    assert models.models_dir() == tmp_path / "env"
    assert models.models_dir(tmp_path / "arg") == tmp_path / "arg"
    monkeypatch.delenv("VIDEO_SCRABBER_MODELS")
    assert models.models_dir() == Path.home() / ".cache" / "video-scrabber"

    def broken(tmp):
        (tmp / "m.pt").write_text("half")
        raise OSError("connection lost")

    def works(tmp):
        (tmp / "m.pt").write_text("whole")
        return tmp / "m.pt"
    with pytest.raises(OSError):
        models.fetch(tmp_path, "m.pt", broken)
    assert not list(tmp_path.iterdir())
    assert models.fetch(tmp_path, "m.pt", works).read_text() == "whole"
    assert models.fetch(tmp_path, "m.pt", broken).read_text() == "whole"   # not again
    monkeypatch.setitem(models.CHECKSUMS, "n.pt", "0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        models.fetch(tmp_path, "n.pt", works)
    assert [p.name for p in tmp_path.iterdir()] == ["m.pt"]
    names = {url.rsplit("/", 1)[1].replace(".zip", ".onnx") for url, _ in pose.MODELS.values()}
    assert names | {"yolo11m.pt"} <= set(models.CHECKSUMS)


# ------------------------------------------------------------ command ----

def command(*args, cwd, umask=0o022):
    root = Path(vscrab.__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, "-m", "vscrab.cli", *map(str, args)], cwd=cwd,
                       capture_output=True, text=True, umask=umask,
                       env=os.environ | {"PYTHONPATH": str(root)})
    return p.returncode, [json.loads(x) for x in p.stdout.splitlines()], p.stderr


def test_command(source, output, vision, tmp_path):
    analyze_video(source, output)            # leaves the cache, so no models are needed
    (output / "result.json").unlink()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    code, out, err = command("analyze", source, output, "--sport", "tennis", "--hand", "right",
                             "--json", cwd=cwd, umask=0o002)
    assert code == 0, err
    assert out[-1] == {"event": "done", "result": "result.json"}
    assert out[:-1] and all(set(o) == {"event", "stage", "percent"} for o in out[:-1])
    assert "strokes found: 3" in err
    assert (output / "result.json").stat().st_mode & 0o777 == 0o664
    assert {p.stat().st_mode & 0o777 for p in (output / "images").iterdir()} == {0o664}

    (tmp_path / "bad.mp4").write_text("not a video")
    code, out, _ = command("analyze", tmp_path / "bad.mp4", tmp_path / "x", "--json", cwd=cwd)
    assert code == 1 and [(o["event"], o["code"]) for o in out] == [("error", "unreadable_video")]

    code, out, _ = command("version", "--json", cwd=cwd)
    assert code == 0 and out == [{"module_version": vscrab.__version__,
                                  "schema_version": "2.1", "sports": ["tennis", "running"]}]
    assert not list(cwd.iterdir())
