"""Top-down 2D pose with RTMPose (Halpe26: body + feet) via rtmlib."""
import numpy as np

from .keypoints import NUM
from .models import fetch

# rtmlib's Halpe26 RTMPose checkpoints.
MODELS = {
    "lightweight": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.zip", (192, 256)),
    "balanced": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip", (192, 256)),
    "performance": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip", (288, 384)),
}

_PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    # AMD GPU through ONNX Runtime's MIGraphX execution provider
    # (needs an onnxruntime build with MIGraphX, see README).
    "migraphx": ["MIGraphXExecutionProvider", "CPUExecutionProvider"],
    "rocm": ["ROCMExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


def _checkpoint(url, models=None):
    def download(tmp):
        from rtmlib.tools.file import download_checkpoint
        return download_checkpoint(url, dst_dir=tmp)
    return str(fetch(models, url.rsplit("/", 1)[1].removesuffix(".zip") + ".onnx", download))


class PoseEstimator:
    def __init__(self, mode="balanced", device="cpu", model_path=None,
                 input_size=None, models=None):
        from rtmlib import RTMPose

        url, size = MODELS[mode]
        self.model = RTMPose(model_path or _checkpoint(url, models),
                             model_input_size=input_size or size,
                             backend="onnxruntime", device="cpu")
        if device != "cpu":
            import onnxruntime as ort
            wanted = _PROVIDERS[device]
            have = ort.get_available_providers()
            if wanted[0] not in have:
                raise RuntimeError(
                    f"{wanted[0]} not available in this onnxruntime "
                    f"(available: {have}). Use --pose-device cpu.")
            self.model.session = ort.InferenceSession(
                self.model.onnx_model, providers=wanted)

    def __call__(self, frame, box):
        """Return (keypoints (26,2), scores (26,)) for one person box."""
        kpts, scores = self.model(frame, bboxes=[list(map(float, box))])
        return kpts[0].astype(np.float32), scores[0].astype(np.float32)


def estimate(path, boxes, estimator, progress=None):
    """Run pose on every frame that has an athlete box."""
    from . import video

    T = len(boxes)
    K = np.full((T, NUM, 2), np.nan, dtype=np.float32)
    S = np.zeros((T, NUM), dtype=np.float32)
    for i, frame in video.frames(path, end=T):
        if not np.isnan(boxes[i]).any():
            K[i], S[i] = estimator(frame, boxes[i])
        if progress:
            progress(i)
    return K, S
