#!/usr/bin/env python3
"""Small local service that analyses videos for other applications.

    uv run --env-file .env serve.py

POST /jobs   queue a video (needs "Authorization: Bearer <VIDEO_ANALYSIS_KEY>")
GET  /health is the service up, and which sports it supports

Jobs run one at a time. Progress goes to <output>/status.json and the outcome
to <output>/result.json plus <output>/images/. Paths in a job are relative to
MEDIA_ROOT. The contract is described in CONTRACT.md.
"""
import argparse
import hmac
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vscrab import __version__, result, video

HERE = Path(__file__).resolve().parent
SPORTS = ["tennis"]
MAX_BODY = 64 * 1024
MAX_ATTEMPTS = 2          # a job that takes the service down is not retried forever
JOB_TIMEOUT_S = 2 * 3600
WORK = "_work"            # intermediate files and cache, inside the output folder

# stage -> (percent at its start, percent at its end)
STAGES = {"tracking": (0, 40), "pose": (40, 65), "rendering": (65, 75),
          "evaluation": (75, 98)}


class JobError(Exception):
    """A failure with a stable code for the caller and a readable message."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, obj):
    """Replace the file in one step, so a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def inside(root, rel, field):
    """Resolve a job path and refuse anything outside root."""
    if not isinstance(rel, str) or not rel or "\0" in rel:
        raise JobError("bad_request", f"{field} is required")
    path = (root / rel).resolve()
    if path == root or not path.is_relative_to(root):
        raise JobError("bad_request", f"{field} must be inside MEDIA_ROOT")
    return path


def parse_job(root, data):
    if not isinstance(data, dict):
        raise JobError("bad_request", "the body must be a JSON object")
    job = {"video": data.get("video"), "output": data.get("output"),
           "sport": data.get("sport", "tennis"), "hand": data.get("hand", "right"),
           "lang": data.get("lang", "el")}
    source = inside(root, job["video"], "video")
    output = inside(root, job["output"], "output")
    for field, allowed in (("sport", SPORTS), ("hand", ["right", "left"]),
                           ("lang", ["el", "en"])):
        if job[field] not in allowed:
            raise JobError("bad_request", f"{field} must be one of {allowed}")
    if not source.is_file():
        raise JobError("video_not_found", "the video file does not exist")
    if output.exists() and not output.is_dir():
        raise JobError("bad_request", "output is not a folder")
    # one spelling per folder, so the same job is recognised when sent twice
    job["video"] = source.relative_to(root).as_posix()
    job["output"] = output.relative_to(root).as_posix()
    return job


class Worker:
    def __init__(self, root, llm=True, ollama="http://localhost:11434",
                 scripts=HERE):
        self.root = Path(root).resolve()
        self.llm, self.ollama, self.scripts = llm, ollama, Path(scripts)
        self.queue = queue.Queue()
        self.active = {}             # output -> last status, queued or running
        self.lock = threading.Lock()
        self.proc = None
        self.stopping = False

    # ------------------------------------------------------------ queue ----

    def submit(self, job, attempts=0):
        """Queue a job. The same output folder is never queued twice."""
        with self.lock:
            if job["output"] in self.active:
                return self.active[job["output"]]
            out = self.root / job["output"]
            out.mkdir(parents=True, exist_ok=True)
            status = {"state": "queued", "stage": None, "percent": 0,
                      "updated_at": now(), "error": None, "attempts": attempts,
                      "job": job}
            write_json(out / "status.json", status)
            self.active[job["output"]] = status
        self.queue.put(job["output"])
        return status

    def resume(self):
        """Queue again what a previous run of the service left unfinished."""
        found = []
        for path in self.root.rglob("status.json"):
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
                if status["state"] not in ("queued", "running"):
                    continue
                job, attempts = status["job"], int(status["attempts"])
            except (OSError, ValueError, KeyError, TypeError):
                continue             # not one of ours
            found.append((str(status.get("updated_at")), path, status, job, attempts))
        for _, path, status, job, attempts in sorted(found, key=lambda x: x[0]):
            try:
                job = parse_job(self.root, job)
                if self.root / job["output"] != path.parent.resolve():
                    raise JobError("bad_request", "status.json was moved")
                if attempts >= MAX_ATTEMPTS:
                    raise JobError("interrupted", "the analysis was interrupted twice")
            except JobError as e:
                write_json(path, status | {"state": "error", "updated_at": now(),
                                           "error": {"code": e.code, "message": str(e)}})
                continue
            self.submit(job, attempts)

    def _update(self, output, **changes):
        with self.lock:
            status = self.active[output] | changes | {"updated_at": now()}
            self.active[output] = status
            write_json(self.root / output / "status.json", status)

    def run_forever(self):
        while not self.stopping:
            self.run_next()

    def run_next(self):
        output = self.queue.get()
        if output is None:
            return
        try:
            status = self.active[output]
            self._update(output, state="running", stage="tracking",
                         attempts=status["attempts"] + 1)
            self._run(status["job"])
            final = {"state": "done", "stage": None, "percent": 100}
        except JobError as e:
            final = {"state": "error", "error": {"code": e.code, "message": str(e)}}
        except Exception as e:  # keep serving the next jobs
            print(f"{output}: {e!r}", file=sys.stderr)
            final = {"state": "error",
                     "error": {"code": "internal", "message": "unexpected error"}}
        try:
            if self.stopping:        # a normal stop is not a failed attempt
                final = {"state": "queued", "stage": None, "percent": 0,
                         "error": None, "attempts": self.active[output]["attempts"] - 1}
            self._update(output, **final)
        except OSError as e:         # e.g. the folder was deleted meanwhile
            print(f"{output}: cannot write status ({e})", file=sys.stderr)
        finally:
            with self.lock:
                self.active.pop(output, None)

    def stop(self):
        self.stopping = True
        self.queue.put(None)
        self._kill()

    # --------------------------------------------------------- analysis ----

    def _run(self, job):
        source, out = self.root / job["video"], self.root / job["output"]
        try:
            info = video.probe(source)
        except FileNotFoundError:
            raise JobError("unreadable_video", "the video cannot be opened") from None
        work = out / WORK / source.stem
        # Stroke files are named after the stroke type, so files of an earlier
        # run would mix with the new ones. The tracking/pose cache stays.
        shutil.rmtree(work / "clips", ignore_errors=True)
        if self._cache_is_old(work, source):
            shutil.rmtree(work, ignore_errors=True)

        self._script(job["output"], "analyze.py", str(source), "--out", str(out / WORK),
                     "--sport", job["sport"], "--hand", job["hand"], "--no-video")
        if result.stroke_files(work):
            self._update(job["output"], stage="evaluation",
                         percent=STAGES["evaluation"][0])
            args = [str(work), "--all", "--lang", job["lang"], "--host", self.ollama]
            self._script(job["output"], "evaluate.py", *args,
                         *([] if self.llm else ["--no-llm"]))

        fresh = out / "images.new"
        shutil.rmtree(fresh, ignore_errors=True)
        res = result.build(work, fresh, job["lang"], (info.width, info.height))
        # The old result goes first: result.json never points at missing images.
        (out / "result.json").unlink(missing_ok=True)
        shutil.rmtree(out / "images", ignore_errors=True)
        fresh.rename(out / "images")
        write_json(out / "result.json", res)

    @staticmethod
    def _cache_is_old(work, source):
        """True when the video was replaced after its tracking was cached."""
        cache = work / "tracking.npz"
        return cache.exists() and cache.stat().st_mtime < source.stat().st_mtime

    def _script(self, output, name, *args):
        """Run one of the CLIs as its own process: GPU memory is freed after
        every job and a crash there does not take the service down."""
        tail = []
        timed_out = threading.Event()
        self.proc = proc = subprocess.Popen(
            [sys.executable, str(self.scripts / name), *args], cwd=self.scripts,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", start_new_session=True,
            env=os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        if self.stopping:            # stop() may have run just before Popen
            self._kill()

        def expire():
            timed_out.set()
            self._kill()
        timer = threading.Timer(JOB_TIMEOUT_S, expire)
        timer.start()
        try:
            for line in proc.stdout:
                line = line.strip()
                if line:
                    tail = (tail + [line])[-15:]
                    self._progress(output, line)
            code = proc.wait()
        finally:
            timer.cancel()
            self._kill()
            proc.stdout.close()
            self.proc = None
        if timed_out.is_set():
            raise JobError("timeout", "the analysis took too long")
        if code:
            if self.stopping:
                raise JobError("interrupted", "the service is stopping")
            if any("no person found" in x for x in tail):
                raise JobError("no_person", "no person was found in the video")
            print(f"{output}: {name} failed ({code})\n  " + "\n  ".join(tail),
                  file=sys.stderr)
            raise JobError("analysis_failed", f"{name} failed, see the service log")

    def _progress(self, output, line):
        status = self.active[output]
        if m := re.match(r"(tracking|pose): (\d+)/(\d+)", line):
            stage, part = m[1], int(m[2]) / max(1, int(m[3]))
        elif m := re.match(r"strokes found: (\d+)", line):
            self.strokes, stage, part = int(m[1]), "rendering", 0
        elif status["stage"] == "evaluation" and (m := re.match(r"#(\d+) ", line)):
            stage, part = "evaluation", int(m[1]) / max(1, self.strokes)
        else:
            return
        lo, hi = STAGES[stage]
        percent = round(lo + (hi - lo) * min(1, part))
        if (stage, percent) != (status["stage"], status["percent"]):
            self._update(output, stage=stage, percent=percent)

    def _kill(self):
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def make_handler(worker, key):
    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": {"code": "not_found", "message": self.path}})
            self.reply(200, {"status": "ok", "module_version": __version__,
                             "schema_version": result.SCHEMA_VERSION,
                             "sports": SPORTS, "jobs": len(worker.active)})

        def do_POST(self):
            if self.path != "/jobs":
                return self.reply(404, {"error": {"code": "not_found", "message": self.path}})
            sent = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(sent, f"Bearer {key}".encode()):
                return self.reply(401, {"error": {"code": "unauthorized",
                                                  "message": "wrong or missing key"}})
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 <= length <= MAX_BODY:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
            except ValueError:
                return self.reply(400, {"error": {"code": "bad_request",
                                                  "message": "the body must be JSON"}})
            try:
                status = worker.submit(parse_job(worker.root, data))
            except JobError as e:
                code = 404 if e.code == "video_not_found" else 400
                return self.reply(code, {"error": {"code": e.code, "message": str(e)}})
            except OSError as e:
                print(f"cannot write in the output folder: {e}", file=sys.stderr)
                return self.reply(500, {"error": {
                    "code": "not_writable",
                    "message": "the service cannot write in the output folder"}})
            self.reply(202, status)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; 172.17.0.1 lets Docker containers "
                         "in without opening the service to the network")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--no-llm", action="store_true", help="texts from rules only")
    a = ap.parse_args(argv)

    key, root = os.environ.get("VIDEO_ANALYSIS_KEY"), os.environ.get("MEDIA_ROOT")
    if not key or not root:
        sys.exit("set MEDIA_ROOT and VIDEO_ANALYSIS_KEY (see .env.example)")
    if not Path(root).is_dir():
        sys.exit(f"MEDIA_ROOT is not a folder: {root}")
    os.umask(0o002)  # the other application shares these files through a group

    worker = Worker(root, llm=not a.no_llm, ollama=a.ollama)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(worker, key))
    worker.resume()
    thread = threading.Thread(target=worker.run_forever, daemon=True)
    thread.start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"listening on http://{a.host}:{a.port}, media in {worker.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
