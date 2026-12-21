"""CSV / JSON outputs."""
import csv
import json

import numpy as np

from .keypoints import NAMES


def write_keypoints_csv(path, K, S, fps):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s"] + [f"{n}_{c}" for n in NAMES
                                          for c in ("x", "y", "score")])
        for i in range(len(K)):
            row = [i, round(i / fps, 4)]
            for j in range(len(NAMES)):
                x, y = K[i, j]
                row += ["" if not np.isfinite(x) else round(float(x), 1),
                        "" if not np.isfinite(y) else round(float(y), 1),
                        round(float(S[i, j]), 3)]
            w.writerow(row)


def write_strokes_csv(path, strokes):
    rows = [s.as_dict() for s in strokes]
    with open(path, "w", newline="") as fh:
        if not rows:
            fh.write("no strokes detected\n")
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=default,
                  allow_nan=True)
