"""Video reading/writing helpers built on OpenCV."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    frames: int


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    info = VideoInfo(Path(path), float(fps),
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def frames(path: str | Path, start: int = 0, end: int | None = None
           ) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, BGR frame) from start (inclusive) to end (exclusive)."""
    cap = cv2.VideoCapture(str(path))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    try:
        while end is None or i < end:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
    finally:
        cap.release()


def writer(path: str | Path, fps: float, width: int, height: int
           ) -> cv2.VideoWriter:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                        (width, height))
    if not w.isOpened():
        raise RuntimeError(f"cannot write video: {path}")
    return w
