import numpy as np

EXPECTED_SHAPE = (21, 3)
FEATURE_DIM = 63


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalize a (21, 3) hand landmark array so it is invariant to
    translation (wrist position) and scale (hand/camera distance).

    Returns:
        1D float32 NumPy array of shape (63,).
    """
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected landmarks of shape {EXPECTED_SHAPE}, got {arr.shape}")

    # 1. Translate relative to wrist (landmark 0)
    wrist = arr[0]
    centered = arr - wrist

    # 2. Scale by max 3D distance from wrist (prevents divide-by-zero)
    distances = np.linalg.norm(centered, axis=1)
    scale = float(np.max(distances))
    if scale < 1e-6:
        raise ValueError("Degenerate hand landmarks: scale is too close to zero.")

    normalized = centered / scale
    return normalized.reshape(FEATURE_DIM).astype(np.float32)