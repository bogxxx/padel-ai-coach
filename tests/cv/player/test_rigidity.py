import cv2
import numpy as np

from padel_ai_coach.cv.player.reid import Track
from padel_ai_coach.cv.player.rigidity import (
    RigidityClassifier,
    descriptor_variance,
    is_rigid_track,
    pose_descriptor,
)

# Key MediaPipe Pose landmark indices used by the descriptor.
_BASE = {
    11: (0.45, 0.30), 12: (0.55, 0.30),
    13: (0.42, 0.45), 14: (0.58, 0.45),
    15: (0.40, 0.60), 16: (0.60, 0.60),
    23: (0.46, 0.60), 24: (0.54, 0.60),
    25: (0.46, 0.78), 26: (0.54, 0.78),
    27: (0.46, 0.95), 28: (0.54, 0.95),
}


def _landmarks(dx: float, visible: bool = True) -> np.ndarray:
    """A (33,4) landmark array; ``dx`` flexes wrists/knees to change joint angles."""
    lm = np.zeros((33, 4), dtype=np.float32)
    vis = 1.0 if visible else 0.0
    for idx, (x, y) in _BASE.items():
        lm[idx, 0] = x
        lm[idx, 1] = y
        lm[idx, 3] = vis
    # Move multiple joints so several descriptor dimensions vary together.
    lm[15, 0] += dx
    lm[16, 0] -= dx
    lm[25, 0] += dx * 0.5
    lm[26, 0] -= dx * 0.5
    return lm


class ScriptedPose:
    """Offline pose estimator: returns scripted landmark arrays in call order."""

    def __init__(self, arrays):
        self._arrays = arrays
        self._i = 0

    def process(self, frame_bgr):
        arr = self._arrays[min(self._i, len(self._arrays) - 1)]
        self._i += 1
        if arr is None:
            return None

        class _PF:
            landmarks = arr

        return _PF()


def _dummy_crops(n):
    return [np.zeros((160, 80, 3), dtype=np.uint8) for _ in range(n)]


def test_pose_descriptor_shape_and_low_visibility():
    desc = pose_descriptor(_landmarks(0.1))
    assert desc is not None and desc.shape == (8,)
    # All landmarks invisible -> not enough usable angles -> None.
    assert pose_descriptor(_landmarks(0.1, visible=False)) is None


def test_identical_descriptors_zero_variance():
    descs = [_d for _d in (pose_descriptor(_landmarks(0.1)),) ] * 5
    assert descriptor_variance(descs) < 1e-9


def test_rigid_track_flagged_rigid():
    arrays = [_landmarks(0.1) for _ in range(6)]  # identical -> rigid
    rigid, score = is_rigid_track(_dummy_crops(6), ScriptedPose(arrays), min_var=0.005)
    assert rigid is True
    assert score < 0.005


def test_moving_track_not_rigid():
    arrays = [_landmarks(dx) for dx in (0.0, 0.06, 0.12, 0.18, 0.24, 0.30)]
    rigid, score = is_rigid_track(_dummy_crops(6), ScriptedPose(arrays), min_var=0.005)
    assert rigid is False
    assert score > 0.005


def test_pose_not_detected_is_inconclusive_not_rigid():
    arrays = [None, None, None, None]  # pose never detected
    rigid, score = is_rigid_track(_dummy_crops(4), ScriptedPose(arrays), min_var=0.005)
    # is_rigid_track alone must NOT reject on weak evidence (lean on other gates).
    assert rigid is False
    assert np.isnan(score)


def _track_with_frames(tmp_path, n: int) -> tuple[Track, dict[int, str]]:
    """A Track whose detections point at small on-disk frames (so the classifier
    can load crops), plus the frame_paths lookup it needs."""
    track = Track(identity_id=7, video_index=0)
    frame_paths: dict[int, str] = {}
    for fi in range(n):
        img = np.full((300, 200, 3), 60, dtype=np.uint8)
        p = tmp_path / f"f{fi}.jpg"
        cv2.imwrite(str(p), img)
        frame_paths[fi] = str(p)
        track.add(fi, (40, 30, 120, 240), np.zeros(48, dtype=np.float32), 0.9)
    return track, frame_paths


def test_classifier_rejects_zero_pose_poster(tmp_path):
    # A behind-glass poster: the estimator detects no pose on any crop. Once
    # enough crops are sampled, this MUST be treated as a poster (non-player).
    track, frame_paths = _track_with_frames(tmp_path, 8)
    clf = RigidityClassifier(
        ScriptedPose([None] * 8),
        min_var=0.005,
        min_pose_evidence=1,
        min_pose_evidence_samples=6,
    )
    assert clf.is_rigid(track, frame_paths) is True


def test_classifier_keeps_moving_player(tmp_path):
    track, frame_paths = _track_with_frames(tmp_path, 8)
    arrays = [_landmarks(dx) for dx in (0.0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42)]
    clf = RigidityClassifier(
        ScriptedPose(arrays),
        min_var=0.005,
        min_pose_evidence=1,
        min_pose_evidence_samples=6,
    )
    assert clf.is_rigid(track, frame_paths) is False
