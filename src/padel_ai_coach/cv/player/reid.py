from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from padel_ai_coach.cv.player.appearance import similarity, torso_signature
from padel_ai_coach.cv.player.detector import PersonDetection
from padel_ai_coach.cv.player.filters import BboxGeometryFilter

Bbox = tuple[int, int, int, int]

# Reference track length (in sampled frames) at which the length component of
# quality saturates. Short flickering tracks score low; persistent ones max out.
_QUALITY_TARGET_LEN = 10


def _center(bbox: Bbox) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def _iou(a: Bbox, b: Bbox) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    """A clustered per-person identity within one clip (ARCH-005)."""

    identity_id: int
    video_index: int = 0
    # (frame_index, bbox, signature) per associated detection.
    detections: list[tuple[int, Bbox, np.ndarray]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    signature: np.ndarray = field(default_factory=lambda: np.zeros(48, dtype=np.float32))
    motion_std: float = 0.0
    quality: float = 0.0

    def add(self, frame_index: int, bbox: Bbox, signature: np.ndarray, score: float) -> None:
        self.detections.append((int(frame_index), bbox, signature))
        self.scores.append(float(score))
        sigs = [d[2] for d in self.detections if d[2] is not None and np.any(d[2])]
        if sigs:
            self.signature = np.mean(np.stack(sigs), axis=0).astype(np.float32)

    @property
    def length(self) -> int:
        return len(self.detections)

    @property
    def first_frame(self) -> int:
        return self.detections[0][0] if self.detections else -1

    @property
    def last_frame(self) -> int:
        return self.detections[-1][0] if self.detections else -1

    @property
    def last_bbox(self) -> Bbox | None:
        return self.detections[-1][1] if self.detections else None

    @property
    def mean_score(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0

    @property
    def representative_frame_index(self) -> int:
        """Frame index of the clearest (highest detector score) detection."""
        if not self.detections:
            return -1
        best = max(range(len(self.detections)), key=lambda i: self.scores[i])
        return self.detections[best][0]

    @property
    def representative_bbox(self) -> Bbox | None:
        if not self.detections:
            return None
        best = max(range(len(self.detections)), key=lambda i: self.scores[i])
        return self.detections[best][1]

    @property
    def mean_bbox(self) -> Bbox:
        if not self.detections:
            return (0, 0, 0, 0)
        boxes = np.array([d[1] for d in self.detections], dtype=np.float64)
        m = boxes.mean(axis=0)
        return (int(m[0]), int(m[1]), int(m[2]), int(m[3]))

    def recompute(self) -> None:
        """Refresh ``motion_std`` (center dispersion) and ``quality``."""
        if self.detections:
            centers = np.array([_center(d[1]) for d in self.detections], dtype=np.float64)
            self.motion_std = float((centers[:, 0].std() + centers[:, 1].std()) / 2.0)
        else:
            self.motion_std = 0.0
        length_score = min(self.length / float(_QUALITY_TARGET_LEN), 1.0)
        score_component = self.mean_score
        motion_component = min(self.motion_std / 20.0, 1.0)
        self.quality = float(0.4 * length_score + 0.4 * score_component + 0.2 * motion_component)

    def is_static(self, static_motion_px: float, static_window_frames: int) -> bool:
        if self.length < static_window_frames:
            return False
        return self.motion_std < static_motion_px


def merge_tracks(tracks: list["Track"]) -> "Track":
    """Merge several fragmented tracks of the same person into one.

    Used when the user confirms that multiple re-ID identities in a clip are all
    the coached player. Detections are unioned and time-ordered; one detection
    is kept per frame (fragments are normally temporally disjoint).
    """
    if not tracks:
        raise ValueError("merge_tracks requires at least one track")
    if len(tracks) == 1:
        return tracks[0]
    merged = Track(
        identity_id=min(t.identity_id for t in tracks),
        video_index=tracks[0].video_index,
    )
    rows: list[tuple[int, Bbox, np.ndarray, float]] = []
    for t in tracks:
        for (fi, bbox, sig), score in zip(t.detections, t.scores):
            rows.append((fi, bbox, sig, score))
    rows.sort(key=lambda r: r[0])
    seen: set[int] = set()
    for fi, bbox, sig, score in rows:
        if fi in seen:
            continue
        seen.add(fi)
        merged.add(fi, bbox, sig, score)
    merged.recompute()
    return merged


class MultiPersonTracker:
    """Clusters per-frame person detections into stable per-clip identities.

    Detections are associated to existing tracks greedily by a blend of spatial
    overlap (IoU) and torso-appearance similarity. New tracks spawn for
    unassigned detections. :meth:`identities` returns geometry-valid,
    non-static (poster-rejected), sufficiently stable tracks. The tracker MUST
    be :meth:`reset` between clips (per ARCH-003 per-video isolation).
    """

    def __init__(
        self,
        *,
        geometry_filter: BboxGeometryFilter | None = None,
        static_motion_px: float = 6.0,
        static_window_frames: int = 30,
        max_identities: int = 8,
        min_track_length: int = 2,
        iou_weight: float = 0.5,
        sim_weight: float = 0.5,
        assoc_min_score: float = 0.2,
    ):
        self.geometry_filter = geometry_filter or BboxGeometryFilter()
        self.static_motion_px = float(static_motion_px)
        self.static_window_frames = int(static_window_frames)
        self.max_identities = int(max_identities)
        self.min_track_length = int(min_track_length)
        self.iou_weight = float(iou_weight)
        self.sim_weight = float(sim_weight)
        self.assoc_min_score = float(assoc_min_score)
        self._tracks: list[Track] = []
        self._next_id = 0
        self._video_index = 0
        self._frame_shape: tuple[int, int] | None = None

    def reset(self, video_index: int = 0) -> None:
        self._tracks = []
        self._next_id = 0
        self._video_index = int(video_index)
        self._frame_shape = None

    def update(self, frame_index: int, detections: list[PersonDetection], frame_bgr: np.ndarray) -> None:
        self._frame_shape = frame_bgr.shape[:2]
        dets: list[tuple[Bbox, float, np.ndarray]] = []
        for d in detections:
            sig = torso_signature(frame_bgr, d.bbox)
            dets.append((d.bbox, d.score, sig))

        pairs: list[tuple[float, float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            last = track.last_bbox
            if last is None:
                continue
            for di, (bbox, _score, sig) in enumerate(dets):
                iou = _iou(last, bbox)
                sim = max(similarity(track.signature, sig), 0.0)
                combined = self.iou_weight * iou + self.sim_weight * sim
                pairs.append((combined, iou, ti, di))

        pairs.sort(key=lambda p: p[0], reverse=True)
        assigned_tracks: set[int] = set()
        assigned_dets: set[int] = set()
        for combined, iou, ti, di in pairs:
            if ti in assigned_tracks or di in assigned_dets:
                continue
            # Accept an association only with real spatial or appearance support.
            if combined < self.assoc_min_score and iou <= 0.0:
                continue
            bbox, score, sig = dets[di]
            self._tracks[ti].add(frame_index, bbox, sig, score)
            assigned_tracks.add(ti)
            assigned_dets.add(di)

        for di, (bbox, score, sig) in enumerate(dets):
            if di in assigned_dets:
                continue
            track = Track(identity_id=self._next_id, video_index=self._video_index)
            track.add(frame_index, bbox, sig, score)
            self._tracks.append(track)
            self._next_id += 1

    def all_tracks(self) -> list[Track]:
        for t in self._tracks:
            t.recompute()
        return list(self._tracks)

    def identities(self, rigid_ids: set[int] | None = None) -> list[Track]:
        """Stable, non-static, geometry-valid identities.

        ``rigid_ids`` (computed externally by a pose-dynamics
        :class:`RigidityClassifier`) lists tracks judged to be rigid printed
        figures (wall posters); they are excluded here in addition to the
        existing geometry and image-space static filters (ARCH-005).
        """
        if self._frame_shape is None:
            return []
        rigid = rigid_ids or set()
        frame_h, frame_w = self._frame_shape
        valid: list[Track] = []
        for t in self._tracks:
            t.recompute()
            if t.identity_id in rigid:
                continue
            if t.length < self.min_track_length:
                continue
            if t.is_static(self.static_motion_px, self.static_window_frames):
                continue
            rb = t.representative_bbox
            if rb is None:
                continue
            ok, _reason = self.geometry_filter.accept(rb[0], rb[1], rb[2], rb[3], frame_w, frame_h)
            if not ok:
                continue
            valid.append(t)
        valid.sort(key=lambda t: t.quality, reverse=True)
        return valid[: self.max_identities]


def _side_of_frame(cx: float, frame_w: float) -> str:
    return "left" if cx < frame_w / 2.0 else "right"


def _blend_centers(
    prev: tuple[float, float] | None,
    anchor: tuple[float, float] | None,
    anchor_blend: float,
) -> tuple[float, float] | None:
    if prev is None and anchor is None:
        return None
    if prev is None:
        return anchor
    if anchor is None:
        return prev
    w = float(np.clip(anchor_blend, 0.0, 1.0))
    return (
        (1.0 - w) * prev[0] + w * anchor[0],
        (1.0 - w) * prev[1] + w * anchor[1],
    )


def reacquire(
    picked: Track,
    detections: list[PersonDetection],
    frame_bgr: np.ndarray,
    prev_bbox: Bbox | None,
    *,
    reid_similarity_min: float = 0.4,
    reid_max_center_dist_ratio: float = 0.12,
    reid_max_center_dist_ratio_per_frame: float = 0.05,
    frames_since_prev: int = 1,
    reid_similarity_weight: float = 0.45,
    reid_proximity_weight: float = 0.45,
    reid_jump_penalty_weight: float = 0.25,
    reid_anchor_blend: float = 0.35,
    reid_swap_similarity_min: float = 0.85,
    reid_min_accept_score: float = 0.35,
) -> int | None:
    """Index of the detection best matching ``picked``, or None.

    Scores each detection by torso-appearance similarity to the picked identity
    plus spatial proximity to a blended previous/anchor position. Large center
    jumps are penalized; left↔right identity swaps require very high similarity.
    Detections below ``reid_similarity_min``, beyond the allowed center distance,
    or below ``reid_min_accept_score`` are rejected — the caller MUST mark such
    frames low-confidence rather than fabricate a box on the wrong person.

    The spatial jump gate is **gap-aware**: when a previous box exists, the
    allowed center distance scales with ``frames_since_prev`` — the number of
    sampled-frame steps elapsed since ``prev_bbox`` was last set. A player cannot
    cross the court between two adjacent sampled frames, so a single step permits
    only ``reid_max_center_dist_ratio_per_frame * diag``; longer gaps permit
    proportionally more, capped by the absolute ``reid_max_center_dist_ratio *
    diag`` ceiling so even a very long gap cannot license an unbounded teleport.
    When ``prev_bbox`` is None (first acquisition / post-reset) the gate falls
    back to the absolute ceiling, preserving prior behavior. The effective
    distance is used for both the hard reject test and the proximity/jump-penalty
    normalization.
    """
    if not detections or frame_bgr is None or frame_bgr.size == 0:
        return None
    frame_h, frame_w = frame_bgr.shape[:2]
    diag = float(np.hypot(frame_w, frame_h))
    ceiling = reid_max_center_dist_ratio * diag
    if prev_bbox is not None:
        gap = max(1, int(frames_since_prev))
        gated = reid_max_center_dist_ratio_per_frame * diag * gap
        # Tight per-step allowance, but never beyond the absolute ceiling.
        max_dist = min(gated, ceiling) if ceiling > 0 else gated
    else:
        max_dist = ceiling

    prev_center = _center(prev_bbox) if prev_bbox is not None else None
    anchor_bbox = picked.mean_bbox
    anchor_center = _center(anchor_bbox) if anchor_bbox[2] > 0 and anchor_bbox[3] > 0 else None
    ref_center = _blend_centers(prev_center, anchor_center, reid_anchor_blend)
    anchor_side = _side_of_frame(anchor_center[0], frame_w) if anchor_center is not None else None

    best_idx: int | None = None
    best_score = -1.0
    for i, d in enumerate(detections):
        sig = torso_signature(frame_bgr, d.bbox)
        sim = similarity(picked.signature, sig)
        if sim < reid_similarity_min:
            continue

        cx, cy = _center(d.bbox)
        if anchor_side is not None and _side_of_frame(cx, frame_w) != anchor_side:
            if sim < reid_swap_similarity_min:
                continue

        if ref_center is not None and diag > 0 and max_dist > 0:
            dist = float(np.hypot(cx - ref_center[0], cy - ref_center[1]))
            if dist > max_dist:
                continue
            jump_ratio = dist / max_dist
            proximity = max(0.0, 1.0 - jump_ratio)
            jump_penalty = jump_ratio * jump_ratio
        else:
            proximity = 0.5
            jump_penalty = 0.0

        score = (
            reid_similarity_weight * sim
            + reid_proximity_weight * proximity
            - reid_jump_penalty_weight * jump_penalty
        )
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx is None or best_score < reid_min_accept_score:
        return None
    return best_idx
