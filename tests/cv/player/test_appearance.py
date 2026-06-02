import numpy as np

from padel_ai_coach.cv.player.appearance import similarity, torso_signature

BBOX = (20, 20, 80, 200)  # x, y, w, h


def _solid_frame(color_bgr):
    frame = np.zeros((300, 200, 3), dtype=np.uint8)
    x, y, w, h = BBOX
    frame[y : y + h, x : x + w] = color_bgr
    return frame


def test_identical_crops_high_similarity():
    a = torso_signature(_solid_frame((0, 0, 255)), BBOX)  # red shirt
    b = torso_signature(_solid_frame((0, 0, 255)), BBOX)  # same red shirt
    assert similarity(a, b) > 0.95


def test_different_colors_low_similarity():
    red = torso_signature(_solid_frame((0, 0, 255)), BBOX)
    blue = torso_signature(_solid_frame((255, 0, 0)), BBOX)
    sim_same = similarity(red, red)
    sim_diff = similarity(red, blue)
    assert sim_same > 0.95
    assert sim_diff < 0.5
    assert sim_diff < sim_same


def test_empty_roi_returns_zero_signature():
    frame = np.zeros((300, 200, 3), dtype=np.uint8)
    sig = torso_signature(frame, (0, 0, 0, 0))
    assert sig.shape == (48,)
    assert not np.any(sig)
    # zero signatures must not produce a spurious strong match
    assert similarity(sig, sig) == 0.0
