"""The service end to end over HTTP: real analyze.py on a synthetic player.
Only the two vision models are skipped (their cache is written by the test)."""
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve  # noqa: E402
from test_tennis import FPS, synthetic_player  # noqa: E402
from vscrab import video  # noqa: E402

KEY = "test-key"
VIDEO, OUTPUT = "1/-42/m1/source.mp4", "1/-42/m1/analysis"
JOB = {"video": VIDEO, "output": OUTPUT, "sport": "tennis", "hand": "right"}


def no_objects(n):
    return np.array([{"balls": [], "rackets": []} for _ in range(n)], dtype=object)


@pytest.fixture
def media(tmp_path):
    """MEDIA_ROOT with one video and the cached output of the vision models."""
    K, S = synthetic_player()
    src = tmp_path / VIDEO
    w = video.writer(src, FPS, 640, 640)
    for _ in range(len(K)):
        w.write(np.full((640, 640, 3), 90, np.uint8))
    w.release()
    work = tmp_path / OUTPUT / serve.WORK / "source"
    work.mkdir(parents=True)
    boxes = [{1: [220.0, 100.0, 420.0, 560.0, 0.9]} for _ in range(len(K))]
    np.savez_compressed(work / "tracking.npz", per_frame=np.array(boxes, dtype=object),
                        objects=no_objects(len(K)))
    np.savez_compressed(work / "pose.npz", K=K, S=S, target=1)
    return tmp_path


@pytest.fixture
def http():
    servers = []

    def start(handler):
        s = HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return f"http://127.0.0.1:{s.server_port}"
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def post(url, job, key=KEY):
    req = urllib.request.Request(url + "/jobs", json.dumps(job).encode(),
                                 {"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def read(media, name):
    return json.loads((media / OUTPUT / name).read_text())


METRICS = {
    "peak_wrist_speed": "torso_lengths_per_s", "elbow_angle_impact": "deg",
    "min_knee_angle_prep": "deg", "knee_angle_impact": "deg", "trunk_lean_impact": "deg",
    "shoulder_hip_separation_max": "deg", "shoulder_turn_range": "deg",
    "wrist_height_impact": "torso_lengths", "contact_lateral_offset": "torso_lengths"}


def test_job(media, http):
    worker = serve.Worker(media)
    url = http(serve.make_handler(worker, KEY))
    code, status = post(url, JOB | {"lang": "anything"})     # 1.0 field, ignored
    assert code == 202 and status["state"] == "queued" and "lang" not in status["job"]
    assert post(url, JOB)[0] == 202 and worker.queue.qsize() == 1  # not twice
    worker.run_next()

    status = read(media, "status.json")
    assert (status["state"], status["percent"], status["error"]) == ("done", 100, None)
    res = read(media, "result.json")
    # exactly the fields of the contract: no texts, ratings or labels
    assert set(res) == {"schema_version", "module_version", "created_at", "sport",
                        "hand", "video", "events", "warnings"}
    assert res["schema_version"] == "2.0"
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
            assert (media / OUTPUT / i["file"]).stat().st_size > 0
    with urllib.request.urlopen(url + "/health") as r:
        health = json.loads(r.read())
    assert health["jobs"] == 0 and health["schema_version"] == "2.0"


def test_rerun_replaces_old_files(media):
    worker = serve.Worker(media)
    clips = media / OUTPUT / serve.WORK / "source" / "clips"
    clips.mkdir()
    (clips / "stroke_01_backhand.json").write_text("{}")  # left by an earlier run
    (media / OUTPUT / "images").mkdir()
    (media / OUTPUT / "images" / "old.jpg").write_text("x")
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    assert len(read(media, "result.json")["events"]) == 3
    assert not (media / OUTPUT / "images" / "old.jpg").exists()


def test_no_strokes_is_a_valid_result(media):
    K, S = synthetic_player()
    K[:] = K[0]
    np.savez_compressed(media / OUTPUT / serve.WORK / "source" / "pose.npz",
                        K=K, S=S, target=1)
    worker = serve.Worker(media)
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    assert read(media, "status.json")["state"] == "done"
    assert read(media, "result.json")["events"] == []


def test_failures_are_reported(media):
    worker = serve.Worker(media)
    np.savez_compressed(media / OUTPUT / serve.WORK / "source" / "tracking.npz",
                        per_frame=np.array([{}, {}], dtype=object),
                        objects=no_objects(2))
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    assert read(media, "status.json")["error"]["code"] == "no_person"
    (media / VIDEO).write_text("not a video")
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    assert read(media, "status.json")["error"]["code"] == "unreadable_video"


def test_bad_requests(media, http):
    worker = serve.Worker(media)
    url = http(serve.make_handler(worker, KEY))
    assert post(url, JOB, key="wrong")[0] == 401
    assert post(url, JOB, key="λάθος".encode().decode("latin-1"))[0] == 401
    assert post(url, JOB | {"video": "1/-42/m1/none.mp4"})[0] == 404
    (media / "link").symlink_to("/tmp")
    for bad in ({"output": "../x"}, {"output": "/tmp/x"}, {"output": "."},
                {"output": "link/x"}, {"output": VIDEO}, {"video": None},
                {"sport": "golf"}, {"hand": "--redo"}, {"hand": ["right"]}):
        assert post(url, JOB | bad)[0] == 400, bad
    assert post(url, [1])[0] == 400
    assert worker.queue.empty()


def test_unfinished_job_resumes_after_restart(media):
    serve.Worker(media).submit(serve.parse_job(media.resolve(), JOB))
    again = serve.Worker(media)
    again.resume()
    again.run_next()
    status = read(media, "status.json")
    assert (status["state"], status["attempts"]) == ("done", 1)
    # one that already brought the service down twice is given up
    serve.write_json(media / OUTPUT / "status.json",
                     status | {"state": "running", "attempts": serve.MAX_ATTEMPTS})
    again.resume()
    assert again.queue.empty()
    assert read(media, "status.json")["error"]["code"] == "interrupted"


def test_replaced_video_drops_the_cache(media):
    work = media / OUTPUT / serve.WORK / "source"
    assert not serve.Worker._cache_is_old(work, media / VIDEO)
    later = (work / "tracking.npz").stat().st_mtime + 5
    os.utime(media / VIDEO, (later, later))
    assert serve.Worker._cache_is_old(work, media / VIDEO)
