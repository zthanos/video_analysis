"""The entry point for other applications: one video in, result.json out.
CONTRACT.md describes it."""
import contextlib
import fcntl
import json
import logging
import os
import shutil
from pathlib import Path

from . import pipeline, result
from .errors import AnalysisError

log = logging.getLogger(__name__)

SPORTS = ("tennis", "running")
HANDS = ("right", "left")
WORK = "_work"   # intermediate files and cache, inside the output folder

# stage -> (percent at its start, percent at its end)
STAGES = {"tracking": (0, 55), "pose": (55, 88), "rendering": (88, 98)}


def analyze_video(source, output, sport="tennis", hand="right", on_progress=None,
                  models_dir=None):
    """Analyse one video and return the Path of its result.json.

    sport: tennis or running. hand: the racket hand, not used for running.
    source: the video. output: folder for images/, result.json and _work/.
    on_progress(stage, percent): stage is tracking, pose or rendering, percent
    is that of the whole analysis. models_dir: see vscrab.models.

    Raises AnalysisError when the analysis fails; an older result in the same
    folder then stays as it was. Raises ValueError for a wrong sport or hand.
    """
    for name, value, allowed in (("sport", sport, SPORTS), ("hand", hand, HANDS)):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {value!r}")
    output = Path(output)
    work = output / WORK
    if not Path(source).is_file():
        raise AnalysisError("unreadable_video", "the video file does not exist")

    try:
        work.mkdir(parents=True, exist_ok=True)
        with _only_one(work):
            # Key frames and stroke files of an earlier run would mix with the
            # new ones: their names depend on what was found.
            shutil.rmtree(work / "clips", ignore_errors=True)
            try:
                info = pipeline.run(source, work, sport=sport, hand=hand,
                                    models_dir=models_dir, on_frame=_percent(on_progress))
            except AnalysisError:
                raise
            except Exception as e:
                raise AnalysisError("analysis_failed", f"{type(e).__name__}: {e}") from e
            return _publish(work, output, info)
    except AnalysisError:
        raise
    except Exception as e:
        raise AnalysisError("internal", f"{type(e).__name__}: {e}") from e


@contextlib.contextmanager
def _only_one(work):
    """Wait for another analysis of the same folder, e.g. one that is still
    stopping. The system releases the lock when a process ends, however it ends."""
    with open(work / "lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.warning("another analysis is using this folder, waiting for it")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _percent(on_progress):
    if on_progress is None:
        return None
    last = None

    def on_frame(stage, i, total):
        nonlocal last
        lo, hi = STAGES[stage]
        now = stage, round(lo + (hi - lo) * min(1, (i + 1) / max(1, total)))
        if now != last:
            last = now
            on_progress(*now)
    return on_frame


def _publish(work, output, info):
    """Images first, then result.json in one step. Image names contain a hash
    of their content, so the images of an older result stay untouched until the
    new result.json has replaced it."""
    images = output / "images"
    res = result.build(work, images, (info.width, info.height))
    path = output / "result.json"
    tmp = output / "result.json.tmp"
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)

    used = {i["file"] for e in res["events"] for i in e["images"]}
    for old in images.iterdir():
        if f"images/{old.name}" not in used:
            old.unlink()
    return path
