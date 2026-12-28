"""The analysis stages in order: tracking, pose, analysis of the sport, reports,
rendering."""
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

from . import __version__, export, reliability, render, report, running, signals, \
    tennis, tracking, video
from .errors import AnalysisError
from .keypoints import IDX

log = logging.getLogger(__name__)


def _cache_key(source, **settings):
    """What a cached result depends on: the video's content, the version of
    this package and the model settings."""
    with open(source, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    return json.dumps({"version": __version__, "video": digest, **settings}, sort_keys=True)


def _load_cache(path, key):
    """The cached arrays, or None when missing, unreadable or made for another
    video, version or setting."""
    try:
        with np.load(path, allow_pickle=True) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in z.files}
    except FileNotFoundError:
        return None
    except Exception as e:
        log.warning("ignoring the cache %s: %s", path.name, e)
        return None
    log.info("%s is from another video, version or setting: not used", path.name)
    return None


def _save_cache(path, key, **arrays):
    """Written in one step, so an interrupted run leaves no half cache."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, key=key, **arrays)
    os.replace(tmp, path)


def _objects(items):
    """One Python object per frame. np.array() alone would build a 2-D array
    out of some inputs."""
    out = np.empty(len(items), dtype=object)
    out[:] = items
    return out


def run(source, out, *, sport="tennis", hand="right", det_model="yolo11m.pt", imgsz=1280,
        device=None, pose_mode="balanced", pose_device="cpu", track_id=None, min_speed=6.0,
        min_gap=1.0, annotated=False, clips=False, redo=False, models_dir=None,
        on_frame=None):
    """Analyse source and write all files into the folder out.

    annotated: also write annotated.mp4. clips: also write one .mp4 per stroke
    (tennis). hand, min_speed and min_gap matter only for tennis.
    on_frame(stage, i, total) is called after every frame of a stage.
    Returns the VideoInfo.
    """
    def progress(stage, total):
        return (lambda i: on_frame(stage, i, total)) if on_frame else None

    out = Path(out)
    try:
        info = video.probe(source)
    except FileNotFoundError:
        raise AnalysisError("unreadable_video", "the video cannot be opened") from None
    log.info("%s: %dx%d @ %.2f fps, %d frames -> %s", info.path.name, info.width,
             info.height, info.fps, info.frames, out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. detection + tracking
    key = _cache_key(source, det_model=str(det_model), imgsz=imgsz)
    cached = None if redo else _load_cache(out / "tracking.npz", key)
    if cached:
        per_frame, objects = list(cached["per_frame"]), list(cached["objects"])
    else:
        per_frame, objects = tracking.track_people(
            source, det_model, device, imgsz=imgsz, models=models_dir,
            progress=progress("tracking", info.frames))
        if not per_frame:
            raise AnalysisError("unreadable_video", "the video has no readable frames")
        _save_cache(out / "tracking.npz", key, per_frame=_objects(per_frame),
                    objects=_objects(objects))
    target = track_id if track_id is not None else tracking.choose_target(per_frame)
    if target is None:
        raise AnalysisError("no_person", "no person was found in the video")
    boxes = tracking.target_boxes(per_frame, target)
    coverage = float(np.isfinite(boxes[:, 0]).mean())
    log.info("athlete = track %s, visible in %.0f%% of frames", target, 100 * coverage)

    # 2. pose
    key = json.dumps([key, pose_mode, int(target)])
    cached = None if redo else _load_cache(out / "pose.npz", key)
    if cached:
        K_raw, S = cached["K"], cached["S"]
    else:
        from .pose import PoseEstimator, estimate
        est = PoseEstimator(pose_mode, pose_device, models=models_dir)
        K_raw, S = estimate(source, boxes, est, progress=progress("pose", len(boxes)))
        _save_cache(out / "pose.npz", key, K=K_raw, S=S)
    # The detector sometimes sees a person in a pattern. The pose model does
    # not: without one frame of a usable torso nothing can be measured anyway.
    if not (S[:, [IDX[n] for n in reliability.TORSO]] >= reliability.MIN_SCORE).all(axis=1).any():
        raise AnalysisError("no_person", "no person was found in the video")

    # 3. analysis and outputs
    tracks = {}
    for b in per_frame:
        for tid in b:
            if tid >= 0:
                tracks[tid] = tracks.get(tid, 0) + 1
    summary = {
        "video": str(info.path), "fps": info.fps, "frames": info.frames,
        "sport": sport, "hand": hand, "athlete_track_id": target,
        "athlete_coverage": round(coverage, 3),
        "tracks_frames": dict(sorted(tracks.items(), key=lambda x: -x[1])[:10]),
    }
    models_used = {"det_model": str(det_model), "pose_mode": pose_mode}
    if sport == "running":
        _running(out, info, K_raw, S, boxes, summary | {"settings": models_used}, annotated,
                 progress("rendering", len(K_raw)))
        return info

    K = signals.clean(K_raw, S)
    strokes, series = tennis.analyze(K, info.fps, hand, min_speed, min_gap, objects=objects)
    log.info("strokes found: %d", len(strokes))
    for s in strokes:
        log.info("  #%02d %7.2fs  %-15s elbow %5.0f  knee-min %5.0f  sep %5.0f  contact: %s",
                 s.index, s.impact_s, s.type, s.elbow_angle_impact, s.min_knee_angle_prep,
                 s.shoulder_hip_separation_max, s.contact_source)

    export.write_strokes_csv(out / "strokes.csv", strokes)
    export.write_keypoints_csv(out / "keypoints.csv", K, S, info.fps)
    export.write_json(out / "summary.json", summary | {
        "settings": {"min_speed": min_speed, "min_gap": min_gap, **models_used},
        "per_type": tennis.summarize(strokes),
        "strokes": [s.as_dict() for s in strokes],
    })
    report.write(out, strokes, series,
                 {"video": info.path.name, "fps": info.fps, "hand": hand, "sport": sport},
                 reliability.Assessor(K_raw, S, K, series, info.fps, hand))
    render.render(info, K, boxes, strokes, out, objects=objects, clips=clips, full=annotated,
                  progress=progress("rendering", len(K)))
    return info


def _running(out, info, K_raw, S, boxes, summary, annotated, progress):
    run = running.analyze(K_raw, S, info.fps)
    log.info("strides found: %s", ", ".join(f"{s} {len(v)}" for s, v in run.strides.items()))
    for w in run.warnings:
        log.info("  warning %s: %s", w["code"], w["value"])
    export.write_keypoints_csv(out / "keypoints.csv", run.K, S, info.fps)
    export.write_json(out / "running.json", run.as_dict())
    export.write_json(out / "summary.json", summary)
    (out / "report.md").write_text(running.markdown(run, info.path.name, info.fps),
                                   encoding="utf-8")
    render.render_running(info, run, boxes, out, full=annotated, progress=progress)
