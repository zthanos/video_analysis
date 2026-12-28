"""The video-scrabber command.

    video-scrabber analyze SOURCE OUTPUT --sport tennis --hand right --json
    video-scrabber version --json

With --json, stdout has one JSON object per line and nothing else; every other
message goes to stderr. The exit code is 0 only when the analysis is done.
"""
import argparse
import json
import logging
import os
import sys
import traceback

from . import SCHEMA_VERSION, AnalysisError, __version__, analyze_video
from .api import HANDS, SPORTS


def _json_lines():
    """Keep the real stdout for our JSON and send whatever else is printed, by
    any library, to stderr. Returns the function that writes an object."""
    stdout = os.fdopen(os.dup(1), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)

    def emit(obj):
        try:
            stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            stdout.flush()
        except BrokenPipeError:      # the caller is gone: nobody wants the result
            os._exit(1)
    return emit


def _text(obj):
    if obj["event"] == "progress":
        print(f"{obj['percent']:3d}%  {obj['stage']}", file=sys.stderr)
    elif obj["event"] == "done":
        print(obj["result"])
    else:
        print(f"error ({obj['code']}): {obj['message']}", file=sys.stderr)


def _analyze(a):
    emit = _json_lines() if a.json else _text
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    try:
        path = analyze_video(
            a.source, a.output, sport=a.sport, hand=a.hand, models_dir=a.models_dir,
            on_progress=lambda stage, percent: emit(
                {"event": "progress", "stage": stage, "percent": percent}))
    except AnalysisError as e:
        if e.__cause__:
            traceback.print_exception(e, file=sys.stderr)
        emit({"event": "error", "code": e.code, "message": str(e)})
        return 1
    emit({"event": "done", "result": path.name if a.json else str(path)})
    return 0


def _version(a):
    v = {"module_version": __version__, "schema_version": SCHEMA_VERSION,
         "sports": list(SPORTS)}
    print(json.dumps(v) if a.json else f"video-scrabber {__version__} (schema {SCHEMA_VERSION})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video-scrabber", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True, metavar="{analyze,version}")

    p = sub.add_parser("analyze", help="analyse one video")
    p.add_argument("source", help="the video file")
    p.add_argument("output", help="folder for result.json and images/")
    p.add_argument("--sport", choices=SPORTS, default="tennis")
    p.add_argument("--hand", choices=HANDS, default="right", help="player's racket hand (tennis only)")
    p.add_argument("--models-dir", help="folder of the model files (default: "
                   "$VIDEO_SCRABBER_MODELS or ~/.cache/video-scrabber)")
    p.add_argument("--json", action="store_true", help="one JSON object per line on stdout")
    p.set_defaults(run=_analyze)

    p = sub.add_parser("version", help="versions and supported sports")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=_version)

    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
