"""Where the model files live. They are downloaded on first use.

Default ~/.cache/video-scrabber; change it with the VIDEO_SCRABBER_MODELS
environment variable or the models_dir argument.
"""
import hashlib
import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

# sha256 of the files as their publishers served them on 2026-12-23
CHECKSUMS = {
    "yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.onnx":
        "85c5d669aa0b0c7969799ea9e0620d3b8c1d3c2b6878243e98a1ef8351457986",
    "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx":
        "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
    "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.onnx":
        "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a",
}


def models_dir(path=None) -> Path:
    path = path or os.environ.get("VIDEO_SCRABBER_MODELS") or "~/.cache/video-scrabber"
    return Path(path).expanduser().absolute()


def fetch(folder, name, download) -> Path:
    """folder/name, downloaded first if it is missing.

    download(tmp) saves the file under the folder tmp and returns its path. It
    is moved into place when complete and its checksum is right, so a broken
    download is never taken for a model.
    """
    folder = models_dir(folder)
    dst = folder / name
    if not dst.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="download-", dir=folder) as tmp:
            got = download(Path(tmp))
            with open(got, "rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
            if name not in CHECKSUMS:
                log.warning("%s: no known checksum, sha256 is %s", name, digest)
            elif digest != CHECKSUMS[name]:
                raise RuntimeError(f"{name}: wrong checksum after download ({digest})")
            os.replace(got, dst)
    return dst
