"""Person detection + tracking (Ultralytics YOLO + ByteTrack) and selection
of the athlete to analyse."""
from collections import defaultdict

import numpy as np

from . import video


def default_device() -> str:
    """'0' when PyTorch sees a GPU (CUDA or ROCm/HIP), else 'cpu'."""
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def track_people(path, model_name="yolo11m.pt", device=None, conf=0.3,
                 imgsz=960, progress=None):
    """Run detection+tracking over the whole video.

    Returns a list (one entry per frame) of dicts {track_id: [x1,y1,x2,y2,score]}.
    Detections without a track id get negative ids so they can still be used
    for re-association.
    """
    from ultralytics import YOLO

    model = YOLO(model_name)
    device = device or default_device()
    per_frame = []
    for i, frame in video.frames(path):
        res = model.track(frame, persist=True, classes=[0], conf=conf,
                          imgsz=imgsz, device=device, verbose=False,
                          tracker="bytetrack.yaml")[0]
        boxes = {}
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            ids = (res.boxes.id.cpu().numpy().astype(int)
                   if res.boxes.id is not None else None)
            for k in range(len(xyxy)):
                tid = int(ids[k]) if ids is not None else -(k + 1)
                boxes[tid] = [*map(float, xyxy[k]), float(scores[k])]
        per_frame.append(boxes)
        if progress:
            progress(i)
    return per_frame


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def choose_target(per_frame) -> int | None:
    """Pick the track that is present most and largest (sum of box areas).
    In a typical filmed practice session this is the near player."""
    score = defaultdict(float)
    for boxes in per_frame:
        for tid, b in boxes.items():
            if tid >= 0:
                score[tid] += _area(b)
    return max(score, key=score.get) if score else None


def target_boxes(per_frame, target_id, min_iou=0.3, max_gap=15):
    """Build one box per frame for the athlete (NaN where unknown).

    Follows target_id; when the tracker loses or switches the id, picks the
    box with the best overlap with the last known athlete box, so a short
    occlusion or id switch does not break the sequence.
    """
    out = np.full((len(per_frame), 4), np.nan, dtype=np.float32)
    last, gap, current = None, 0, target_id
    for i, boxes in enumerate(per_frame):
        box = boxes.get(current)
        if box is None and last is not None and gap <= max_gap and boxes:
            best_id, best = max(((t, iou(last, b)) for t, b in boxes.items()),
                                key=lambda x: x[1])
            if best >= min_iou:
                current, box = best_id, boxes[best_id]
        if box is not None:
            out[i] = box[:4]
            last, gap = box[:4], 0
        else:
            gap += 1
    return out
