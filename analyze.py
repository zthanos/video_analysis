#!/usr/bin/env python3
"""Analyse a sports video locally.

    python analyze.py match.mp4 --sport tennis --hand right

Outputs go to out/<video name>/ : annotated.mp4, report.md, clips/ (per
stroke: .mp4, .json metadata, .md tables for an LLM, key-frame .jpg),
strokes.csv, keypoints.csv, summary.json and a cache (tracking.npz, pose.npz) so that
re-running the analysis with other thresholds skips the slow steps.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from vscrab import (export, reliability, render, report, signals, tennis,
                    tracking, video)


def progress_printer(total, label):
    t0 = time.time()

    def cb(i):
        if i % 50 == 0 or i == total - 1:
            el = time.time() - t0
            fps = (i + 1) / el if el else 0
            print(f"\r{label}: {i + 1}/{total} frames ({fps:.1f} fps)",
                  end="", flush=True)
            if i == total - 1:
                print()
    return cb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--sport", choices=["tennis"], default="tennis",
                    help="running comes next")
    ap.add_argument("--hand", choices=["right", "left"], default="right",
                    help="player's racket hand")
    ap.add_argument("--out", default="out")
    ap.add_argument("--det-model", default="yolo11m.pt",
                    help="Ultralytics person detector, e.g. yolo11m.pt, yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="detector input size (larger finds the ball better)")
    ap.add_argument("--device", default=None,
                    help="detector device: 0 (GPU, ROCm/CUDA) or cpu; auto by default")
    ap.add_argument("--pose-mode", choices=["lightweight", "balanced", "performance"],
                    default="balanced")
    ap.add_argument("--pose-device", choices=["cpu", "migraphx", "rocm", "cuda"],
                    default="cpu")
    ap.add_argument("--track-id", type=int, default=None,
                    help="force which tracked person to analyse (see tracks in summary.json)")
    ap.add_argument("--min-speed", type=float, default=6.0,
                    help="swing threshold, torso lengths/s (lower = more strokes)")
    ap.add_argument("--min-gap", type=float, default=1.0,
                    help="minimum seconds between two strokes")
    ap.add_argument("--no-video", action="store_true", help="skip annotated.mp4")
    ap.add_argument("--no-clips", action="store_true", help="skip per-stroke clips")
    ap.add_argument("--redo", action="store_true", help="ignore cached tracking/pose")
    a = ap.parse_args(argv)

    info = video.probe(a.video)
    out = Path(a.out) / info.path.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f"{info.path.name}: {info.width}x{info.height} @ {info.fps:.2f} fps, "
          f"{info.frames} frames -> {out}")

    # 1. detection + tracking
    trk_cache = out / "tracking.npz"
    cached_trk = np.load(trk_cache, allow_pickle=True) if trk_cache.exists() and not a.redo else None
    if cached_trk is not None and "objects" in cached_trk.files:
        per_frame = list(cached_trk["per_frame"])
        objects = list(cached_trk["objects"])
    else:
        if cached_trk is not None:
            print("tracking cache has no ball/racket detections: running detection again")
        per_frame, objects = tracking.track_people(
            a.video, a.det_model, a.device, imgsz=a.imgsz,
            progress=progress_printer(info.frames, "tracking"))
        np.savez_compressed(trk_cache, per_frame=np.array(per_frame, dtype=object),
                            objects=np.array(objects, dtype=object))
    target = a.track_id if a.track_id is not None else tracking.choose_target(per_frame)
    if target is None:
        sys.exit("no person found in the video")
    boxes = tracking.target_boxes(per_frame, target)
    coverage = float(np.isfinite(boxes[:, 0]).mean())
    print(f"athlete = track {target}, visible in {coverage:.0%} of frames")

    # 2. pose
    pose_cache = out / "pose.npz"
    cached = np.load(pose_cache) if pose_cache.exists() and not a.redo else None
    if cached is not None and int(cached["target"]) == target:
        K_raw, S = cached["K"], cached["S"]
    else:
        from vscrab.pose import PoseEstimator, estimate
        est = PoseEstimator(a.pose_mode, a.pose_device)
        K_raw, S = estimate(a.video, boxes, est,
                            progress=progress_printer(len(boxes), "pose"))
        np.savez_compressed(pose_cache, K=K_raw, S=S, target=target)

    # 3. analysis
    K = signals.clean(K_raw, S)
    strokes, series = tennis.analyze(K, info.fps, a.hand, a.min_speed, a.min_gap,
                                     objects=objects)
    print(f"strokes found: {len(strokes)}")
    for s in strokes:
        print(f"  #{s.index:02d} {s.impact_s:7.2f}s  {s.type:15s} "
              f"elbow {s.elbow_angle_impact:5.0f}  knee-min {s.min_knee_angle_prep:5.0f}  "
              f"sep {s.shoulder_hip_separation_max:5.0f}  contact: {s.contact_source}")

    # 4. outputs
    export.write_strokes_csv(out / "strokes.csv", strokes)
    export.write_keypoints_csv(out / "keypoints.csv", K, S, info.fps)
    tracks = {}
    for b in per_frame:
        for tid in b:
            if tid >= 0:
                tracks[tid] = tracks.get(tid, 0) + 1
    export.write_json(out / "summary.json", {
        "video": str(info.path), "fps": info.fps, "frames": info.frames,
        "sport": a.sport, "hand": a.hand, "athlete_track_id": target,
        "athlete_coverage": round(coverage, 3),
        "tracks_frames": dict(sorted(tracks.items(), key=lambda x: -x[1])[:10]),
        "settings": {"min_speed": a.min_speed, "min_gap": a.min_gap,
                     "det_model": a.det_model, "pose_mode": a.pose_mode},
        "per_type": tennis.summarize(strokes),
        "strokes": [s.as_dict() for s in strokes],
    })
    report.write(out, strokes, series, {
        "video": info.path.name, "fps": info.fps, "hand": a.hand,
        "sport": a.sport},
        reliability.Assessor(K_raw, S, K, series, info.fps, a.hand))
    if not (a.no_video and a.no_clips):
        render.render(info, K, boxes, strokes, out, objects=objects, clips=not a.no_clips,
                      full=not a.no_video)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
