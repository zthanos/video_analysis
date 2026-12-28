#!/usr/bin/env python3
"""Analyse a sports video locally, with all settings and extra outputs.

    python analyze.py match.mp4 --sport tennis --hand right

    python analyze.py treadmill.mp4 --sport running

Outputs go to out/<video name>/ : annotated.mp4, report.md, clips/ (per
stroke: .mp4, .json metadata, .md tables for an LLM, key-frame .jpg),
strokes.csv, keypoints.csv, summary.json and a cache (tracking.npz, pose.npz) so that
re-running the analysis with other thresholds skips the slow steps.
For running: annotated.mp4, report.md, running.json, key frames in clips/,
keypoints.csv, summary.json and the same cache.

Other applications use the installed package instead (see CONTRACT.md).
"""
import argparse
import logging
import sys
import time
from pathlib import Path

from vscrab import AnalysisError, pipeline


def progress_printer():
    start = {}

    def cb(stage, i, total):
        t0 = start.setdefault(stage, time.time())
        if i % 50 == 0 or i == total - 1:
            el = time.time() - t0
            fps = (i + 1) / el if el else 0
            print(f"\r{stage}: {i + 1}/{total} frames ({fps:.1f} fps)",
                  end="", flush=True)
            if i == total - 1:
                print()
    return cb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--sport", choices=["tennis", "running"], default="tennis",
                    help="running: on a treadmill, filmed from the side")
    ap.add_argument("--hand", choices=["right", "left"], default="right",
                    help="player's racket hand (tennis)")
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
    ap.add_argument("--no-clips", action="store_true", help="skip the per-stroke .mp4 files")
    ap.add_argument("--redo", action="store_true", help="ignore cached tracking/pose")
    a = ap.parse_args(argv)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    out = Path(a.out) / Path(a.video).stem
    try:
        pipeline.run(a.video, out, sport=a.sport, hand=a.hand, det_model=a.det_model,
                     imgsz=a.imgsz, device=a.device, pose_mode=a.pose_mode,
                     pose_device=a.pose_device, track_id=a.track_id, min_speed=a.min_speed,
                     min_gap=a.min_gap, annotated=not a.no_video, clips=not a.no_clips,
                     redo=a.redo, on_frame=progress_printer())
    except AnalysisError as e:
        sys.exit(str(e))
    print(f"done: {out}")


if __name__ == "__main__":
    main()
