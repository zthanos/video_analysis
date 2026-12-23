"""Draw skeleton overlays and cut per-stroke clips."""
import cv2
import numpy as np

from . import video
from .keypoints import IDX, SKELETON

COLORS = {"forehand": (60, 180, 75), "backhand": (230, 130, 40),
          "serve_overhead": (40, 40, 230), "unknown": (160, 160, 160)}


def draw_pose(img, kpts, box=None, color=(0, 255, 255)):
    if box is not None and np.isfinite(box).all():
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
    for a, b in SKELETON:
        pa, pb = kpts[IDX[a]], kpts[IDX[b]]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            cv2.line(img, tuple(map(int, pa)), tuple(map(int, pb)), color, 2,
                     cv2.LINE_AA)
    for p in kpts:
        if np.isfinite(p).all():
            cv2.circle(img, tuple(map(int, p)), 3, (255, 255, 255), -1,
                       cv2.LINE_AA)
    return img


def _label(img, text, color, y=36):
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
                cv2.LINE_AA)


def _crop(img, box, scale=1.6):
    """Crop around the athlete box (enlarged) for key-frame images."""
    if box is None or not np.isfinite(box).all():
        return img
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1]) * scale / 2
    h, w = img.shape[:2]
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(w, cx + half)), int(min(h, cy + half))
    return img[y1:y2, x1:x2]


def render(info, K, boxes, strokes, out_dir, clips=True, full=True,
           objects=None, progress=None):
    """Write the key frames clips/stroke_XX_type_{backswing,impact,finish}.jpg
    and, when asked, annotated.mp4 (full: the whole video) and
    clips/stroke_XX_type.mp4 (clips)."""
    from .report import stroke_name
    keyframes = {}
    for s in strokes:
        for kind, f in (("backswing", s.backswing_frame),
                        ("impact", s.impact_frame), ("finish", s.end_frame)):
            keyframes.setdefault(f, []).append((s, kind))
    by_frame = {}
    for s in strokes:
        for f in range(s.start_frame, s.end_frame + 1):
            by_frame[f] = s
    full_w = (video.writer(out_dir / "annotated.mp4", info.fps, info.width,
                           info.height) if full else None)
    clip_w, clip_of = None, None
    try:
        for i, frame in video.frames(info.path, end=len(K)):
            if progress:
                progress(i)
            if not (full or clips or i in keyframes):
                continue
            s = by_frame.get(i)
            color = COLORS.get(s.type, COLORS["unknown"]) if s else (0, 255, 255)
            draw_pose(frame, K[i], boxes[i], color)
            if objects is not None and i < len(objects):
                for x1, y1, x2, y2, _ in objects[i]["rackets"]:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (255, 0, 255), 1)
                for bx, by, _ in objects[i]["balls"]:
                    cv2.circle(frame, (int(bx), int(by)), 9, (0, 255, 255), 2)
            # key frames are cropped before any text is drawn on the picture
            for ks, kind in keyframes.get(i, []):
                (out_dir / "clips").mkdir(parents=True, exist_ok=True)
                path = out_dir / "clips" / f"{stroke_name(ks)}_{kind}.jpg"
                if not cv2.imwrite(str(path), _crop(frame, boxes[i])):
                    raise OSError(f"cannot write {path}")
            if s:
                tag = f"#{s.index} {s.type}" + (" (2H)" if s.two_handed else "")
                if i == s.impact_frame:
                    tag += f"  CONTACT ({s.contact_source})"
                _label(frame, tag, color)
                _label(frame, f"elbow {s.elbow_angle_impact:.0f}  knee min "
                       f"{s.min_knee_angle_prep:.0f}  sep "
                       f"{s.shoulder_hip_separation_max:.0f}", color, 72)
            if full_w:
                full_w.write(frame)
            if clips:
                if s is not clip_of:
                    if clip_w:
                        clip_w.release()
                    clip_w, clip_of = None, s
                    if s:
                        clip_w = video.writer(
                            out_dir / "clips" / f"{stroke_name(s)}.mp4",
                            info.fps, info.width, info.height)
                if clip_w:
                    clip_w.write(frame)
    finally:
        if full_w:
            full_w.release()
        if clip_w:
            clip_w.release()
