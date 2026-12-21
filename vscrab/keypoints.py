"""Halpe26 keypoint layout (RTMPose body7-halpe26 models)."""

NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
]
IDX = {n: i for i, n in enumerate(NAMES)}
NUM = len(NAMES)

SKELETON = [
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"),
    ("right_ankle", "right_knee"), ("right_knee", "right_hip"),
    ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("neck", "head"), ("neck", "hip"),
    ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"),
    ("left_big_toe", "left_small_toe"),
    ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"),
    ("right_big_toe", "right_small_toe"),
]


def side(hand: str) -> tuple[str, str]:
    """Return (dominant, other) prefixes, e.g. ('right', 'left')."""
    hand = hand.lower()
    if hand not in ("right", "left"):
        raise ValueError("hand must be 'right' or 'left'")
    return hand, ("left" if hand == "right" else "right")
