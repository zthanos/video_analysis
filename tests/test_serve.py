"""The service end to end over HTTP: real analyze.py and evaluate.py on a
synthetic player. Only the two vision models are skipped (their cache is
written by the test) and Ollama is replaced by a local stub."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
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
ANSWER = {"rating": 6, "summary": "Καλή κίνηση.", "strengths": ["Ισορροπία"],
          "issues": [{"issue": "Γόνατα τεντωμένα", "why": "Χάνεις δύναμη",
                      "fix": "Χαμήλωσε νωρίτερα", "image_role": "backswing"}],
          "drills": ["10 αργά χτυπήματα"]}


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
    np.savez_compressed(work / "tracking.npz", per_frame=np.array(boxes, dtype=object))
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


class Ollama(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"message": {"content": json.dumps(ANSWER)}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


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


def test_job_with_llm(media, http):
    worker = serve.Worker(media, ollama=http(Ollama))
    url = http(serve.make_handler(worker, KEY))
    code, status = post(url, JOB)
    assert code == 202 and status["state"] == "queued"
    assert post(url, JOB)[0] == 202 and worker.queue.qsize() == 1  # not twice
    worker.run_next()

    status = read(media, "status.json")
    assert (status["state"], status["percent"], status["error"]) == ("done", 100, None)
    res = read(media, "result.json")
    assert res["schema_version"] == "1.0"
    assert res["video"] == {"fps": 30.0, "duration_s": 11.0, "width": 640, "height": 640}
    assert [e["type"] for e in res["events"]] == ["forehand", "backhand", "serve_overhead"]
    assert res["summary"]["groups"] == {"good": 0, "ok": 3, "needs_work": 0}
    first = res["events"][0]
    assert first["text_source"] == "llm"
    assert first["issues"] == [{"code": None, "title": "Γόνατα τεντωμένα",
                                "why": "Χάνεις δύναμη", "fix": "Χαμήλωσε νωρίτερα",
                                "image_role": "backswing"}]
    assert [i["role"] for i in first["images"]] == ["backswing", "impact", "finish"]
    for e in res["events"]:
        for i in e["images"]:
            assert (media / OUTPUT / i["file"]).stat().st_size > 0
    with urllib.request.urlopen(url + "/health") as r:
        assert json.loads(r.read())["jobs"] == 0


def test_rerun_without_llm_replaces_old_files(media):
    worker = serve.Worker(media, llm=False)
    clips = media / OUTPUT / serve.WORK / "source" / "clips"
    clips.mkdir()
    (clips / "stroke_01_backhand.json").write_text("{}")  # left by an earlier run
    (media / OUTPUT / "images").mkdir()
    (media / OUTPUT / "images" / "old.jpg").write_text("x")
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    res = read(media, "result.json")
    assert len(res["events"]) == 3
    assert {e["text_source"] for e in res["events"]} == {"rules"}
    assert any("3 από 3" in w for w in res["warnings"])
    assert not (media / OUTPUT / "images" / "old.jpg").exists()


def test_no_strokes_is_a_valid_result(media):
    K, S = synthetic_player()
    K[:] = K[0]
    np.savez_compressed(media / OUTPUT / serve.WORK / "source" / "pose.npz",
                        K=K, S=S, target=1)
    worker = serve.Worker(media, llm=False)
    worker.submit(serve.parse_job(worker.root, JOB))
    worker.run_next()
    assert read(media, "status.json")["state"] == "done"
    assert read(media, "result.json")["events"] == []


def test_failures_are_reported(media):
    worker = serve.Worker(media, llm=False)
    np.savez_compressed(media / OUTPUT / serve.WORK / "source" / "tracking.npz",
                        per_frame=np.array([{}, {}], dtype=object))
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
    again = serve.Worker(media, llm=False)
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
