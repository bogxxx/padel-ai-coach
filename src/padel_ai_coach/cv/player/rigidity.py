from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from padel_ai_coach.cv.player.reid import Track

Bbox = tuple[int, int, int, int]

# Joint-angle triplets (MediaPipe Pose landmark indices). Angles are inherently
# translation- and scale-invariant, so they survive a panning/zooming camera —
# a printed poster's joint angles stay constant frame to frame while a real
# player's change as the body moves.
_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (11, 13, 15),  # left elbow
    (12, 14, 16),  # right elbow
    (13, 11, 23),  # left shoulder
    (14, 12, 24),  # right shoulder
    (11, 23, 25),  # left hip
    (12, 24, 26),  # right hip
    (23, 25, 27),  # left knee
    (24, 26, 28),  # right knee
)
_N_ANGLES = len(_TRIPLETS)
_MAX_LM_INDEX = max(idx for triplet in _TRIPLETS for idx in triplet)

# Crop sizing for pose inference on a detection.
_CROP_PAD = 0.15
_CROP_MAX_H = 192


class PoseEstimatorLike(Protocol):
    def process(self, frame_bgr: np.ndarray): ...  # returns object with .landmarks or None


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    nba = float(np.linalg.norm(ba))
    nbc = float(np.linalg.norm(bc))
    if nba < 1e-6 or nbc < 1e-6:
        return float("nan")
    cosang = float(np.dot(ba, bc) / (nba * nbc))
    cosang = max(-1.0, min(1.0, cosang))
    return math.acos(cosang)


def pose_descriptor(landmarks: np.ndarray | None, vis_thr: float = 0.4) -> np.ndarray | None:
    """Scale/translation-invariant joint-angle descriptor from MediaPipe landmarks.

    Returns an ``(8,)`` vector of key joint angles in radians (``nan`` for any
    angle whose landmarks are insufficiently visible), or ``None`` when fewer
    than three angles are usable (pose not reliably detected) so callers can
    treat the frame as inconclusive instead of crashing.
    """
    if landmarks is None:
        return None
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.ndim != 2 or lm.shape[0] <= _MAX_LM_INDEX or lm.shape[1] < 4:
        return None
    desc = np.full(_N_ANGLES, np.nan, dtype=np.float64)
    valid = 0
    for i, (a, b, c) in enumerate(_TRIPLETS):
        if lm[a, 3] < vis_thr or lm[b, 3] < vis_thr or lm[c, 3] < vis_thr:
            continue
        ang = _angle(lm[a], lm[b], lm[c])
        if not math.isnan(ang):
            desc[i] = ang
            valid += 1
    if valid < 3:
        return None
    return desc


def descriptor_variance(descriptors: list[np.ndarray]) -> float:
    """Mean per-dimension temporal variance of pose descriptors (``nan``-aware).

    Near zero for a rigid figure (a printed poster), clearly positive for a
    moving body. Returns ``nan`` when no dimension has at least two samples.
    """
    if len(descriptors) < 2:
        return float("nan")
    mat = np.vstack(descriptors)
    per_dim: list[float] = []
    for d in range(mat.shape[1]):
        col = mat[:, d]
        col = col[~np.isnan(col)]
        if col.size >= 2:
            per_dim.append(float(np.var(col)))
    if not per_dim:
        return float("nan")
    return float(np.mean(per_dim))


def _even_indices(n: int, k: int) -> list[int]:
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    return [int(i * n / k) for i in range(k)]


@dataclass(frozen=True)
class RigidityAssessment:
    """Outcome of pose-dynamics analysis over a track's sampled crops."""

    n_crops: int          # crops actually fed to the pose estimator
    n_valid: int          # crops that yielded a usable joint-angle descriptor
    variance: float       # temporal variance of descriptors (nan if < 2 valid)
    is_rigid: bool        # pose detected but static across time (printed figure)


def assess_rigidity(
    crops: list[np.ndarray],
    pose_estimator: PoseEstimatorLike,
    *,
    min_var: float,
    max_samples: int = 8,
    min_valid: int = 3,
) -> RigidityAssessment:
    """Analyse pose dynamics over evenly sampled crops of a track.

    Runs the pose estimator on up to ``max_samples`` crops, builds an invariant
    joint-angle descriptor per frame, and measures their temporal variance.
    ``variance < min_var`` with at least ``min_valid`` usable descriptors =>
    rigid (a printed poster whose pose never changes even as the camera pans).
    The returned counts let callers apply a complementary "no detectable pose"
    rule for figures the estimator cannot read at all.
    """
    if not crops:
        return RigidityAssessment(0, 0, float("nan"), False)
    sampled = _even_indices(len(crops), max_samples)
    descriptors: list[np.ndarray] = []
    for i in sampled:
        pose = pose_estimator.process(crops[i])
        landmarks = getattr(pose, "landmarks", None) if pose is not None else None
        desc = pose_descriptor(landmarks)
        if desc is not None:
            descriptors.append(desc)
    n_crops = len(sampled)
    n_valid = len(descriptors)
    if n_valid < min_valid:
        return RigidityAssessment(n_crops, n_valid, float("nan"), False)
    var = descriptor_variance(descriptors)
    if math.isnan(var):
        return RigidityAssessment(n_crops, n_valid, float("nan"), False)
    return RigidityAssessment(n_crops, n_valid, var, var < float(min_var))


def is_rigid_track(
    crops: list[np.ndarray],
    pose_estimator: PoseEstimatorLike,
    *,
    min_var: float,
    max_samples: int = 8,
    min_valid: int = 3,
) -> tuple[bool, float]:
    """Backwards-compatible wrapper: ``(is_rigid, variance)`` via :func:`assess_rigidity`."""
    a = assess_rigidity(
        crops, pose_estimator, min_var=min_var, max_samples=max_samples, min_valid=min_valid
    )
    return (a.is_rigid, a.variance)


def crop_for_pose(frame_bgr: np.ndarray, bbox: Bbox) -> np.ndarray | None:
    """Padded, height-bounded crop of a detection suitable for pose inference."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    frame_h, frame_w = frame_bgr.shape[:2]
    x, y, w, h = bbox
    px = int(w * _CROP_PAD)
    py = int(h * _CROP_PAD)
    x1 = max(x - px, 0)
    y1 = max(y - py, 0)
    x2 = min(x + w + px, frame_w)
    y2 = min(y + h + py, frame_h)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if crop.shape[0] > _CROP_MAX_H:
        scale = _CROP_MAX_H / float(crop.shape[0])
        crop = cv2.resize(crop, (max(int(crop.shape[1] * scale), 1), _CROP_MAX_H))
    return crop


class RigidityClassifier:
    """Decides whether a track is a rigid printed figure (poster) via pose-dynamics.

    Camera-pan robust: because the descriptor is built from invariant joint
    angles, a poster panning across the frame still reads as rigid. Loads the
    track's sampled crops from disk (``frame_paths``) and runs the injected pose
    estimator — keeping the tracker itself free of pose/disk concerns. Results
    are cached per track; call :meth:`reset` between clips.
    """

    def __init__(
        self,
        pose_estimator: PoseEstimatorLike,
        *,
        min_var: float,
        max_samples: int = 8,
        min_valid: int = 3,
        min_pose_evidence: int = 1,
        min_pose_evidence_samples: int = 6,
        enabled: bool = True,
    ):
        self.pose_estimator = pose_estimator
        self.min_var = float(min_var)
        self.max_samples = int(max_samples)
        self.min_valid = int(min_valid)
        # A candidate must yield at least ``min_pose_evidence`` usable poses once
        # we have sampled ``min_pose_evidence_samples`` crops; otherwise the
        # figure is unreadable by pose (a behind-glass printed poster) and is
        # both non-analysable and almost certainly not a player.
        self.min_pose_evidence = int(min_pose_evidence)
        self.min_pose_evidence_samples = int(min_pose_evidence_samples)
        self.enabled = bool(enabled)
        self._cache: dict[int, tuple[bool, float]] = {}

    def reset(self) -> None:
        self._cache.clear()

    def _crops_for_track(self, track: Track, frame_paths: dict[int, str]) -> list[np.ndarray]:
        crops: list[np.ndarray] = []
        for i in _even_indices(len(track.detections), self.max_samples):
            frame_index, bbox, _sig = track.detections[i]
            path = frame_paths.get(frame_index) or frame_paths.get(str(frame_index))
            if not path:
                continue
            frame = cv2.imread(path)
            if frame is None:
                continue
            crop = crop_for_pose(frame, bbox)
            if crop is not None:
                crops.append(crop)
        return crops

    def evaluate(self, track: Track, frame_paths: dict[int, str]) -> tuple[bool, float]:
        """Return ``(is_poster, variance)``.

        ``is_poster`` is True when the track is either pose-rigid (static pose
        across time) OR yields essentially no detectable pose despite enough
        sampled crops (an unreadable printed figure behind glass).
        """
        if not self.enabled:
            return (False, float("nan"))
        # identity_id is unique within a clip and the cache is reset per clip,
        # so this is stable without relying on object identity.
        key = track.identity_id
        if key in self._cache:
            return self._cache[key]
        crops = self._crops_for_track(track, frame_paths)
        a = assess_rigidity(
            crops,
            self.pose_estimator,
            min_var=self.min_var,
            max_samples=self.max_samples,
            min_valid=self.min_valid,
        )
        no_pose = a.n_crops >= self.min_pose_evidence_samples and a.n_valid < self.min_pose_evidence
        result = (bool(a.is_rigid or no_pose), a.variance)
        self._cache[key] = result
        return result

    def is_rigid(self, track: Track, frame_paths: dict[int, str]) -> bool:
        return self.evaluate(track, frame_paths)[0]
