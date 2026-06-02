from __future__ import annotations

import cv2
import numpy as np

# Histogram shape: 16 hue bins x 3 saturation bins -> 48-d flattened signature.
_HUE_BINS = 16
_SAT_BINS = 3
_SIGNATURE_LEN = _HUE_BINS * _SAT_BINS


def torso_signature(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Normalized HSV color histogram over the torso sub-region of a detection.

    The torso band (upper-center of the box) carries the shirt color, which is
    the strongest cheap Re-ID signal available within the GEN-001 stack. An
    empty or out-of-bounds ROI yields a zero vector so callers can compare
    safely without crashing.
    """
    x, y, w, h = bbox
    if w <= 0 or h <= 0 or frame_bgr is None or frame_bgr.size == 0:
        return np.zeros(_SIGNATURE_LEN, dtype=np.float32)

    frame_h, frame_w = frame_bgr.shape[:2]
    y1 = max(y + h // 6, 0)
    y2 = min(y + h // 2, frame_h)
    x1 = max(x + w // 4, 0)
    x2 = min(x + 3 * w // 4, frame_w)
    if y2 <= y1 or x2 <= x1:
        return np.zeros(_SIGNATURE_LEN, dtype=np.float32)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return np.zeros(_SIGNATURE_LEN, dtype=np.float32)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [_HUE_BINS, _SAT_BINS], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram correlation in roughly [-1, 1]; 1.0 means identical color.

    Returns 0.0 when either signature is degenerate (all zeros) so a missing
    torso never produces a spuriously strong match.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.size != _SIGNATURE_LEN or b.size != _SIGNATURE_LEN:
        return 0.0
    if not np.any(a) or not np.any(b):
        return 0.0
    return float(cv2.compareHist(a.reshape(_HUE_BINS, _SAT_BINS), b.reshape(_HUE_BINS, _SAT_BINS), cv2.HISTCMP_CORREL))
