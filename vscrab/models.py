"""Where the model files live. They are downloaded on first use.

Default ~/.cache/video-scrabber; change it with the VIDEO_SCRABBER_MODELS
environment variable or the models_dir argument.
"""
import os
import tempfile
from pathlib import Path


def models_dir(path=None) -> Path:
    path = path or os.environ.get("VIDEO_SCRABBER_MODELS") or "~/.cache/video-scrabber"
    return Path(path).expanduser().absolute()


def fetch(folder, name, download) -> Path:
    """folder/name, downloaded first if it is missing.

    download(tmp) saves the file under the folder tmp and returns its path. It
    is moved into place when complete, so an interrupted download is never
    taken for a model.
    """
    folder = models_dir(folder)
    dst = folder / name
    if not dst.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="download-", dir=folder) as tmp:
            os.replace(download(Path(tmp)), dst)
    return dst
