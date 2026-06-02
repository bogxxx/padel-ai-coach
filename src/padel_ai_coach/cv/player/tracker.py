from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from padel_ai_coach.cv.player.confidence import compute_frame_confidence
from padel_ai_coach.cv.player.cue import PlayerCue
from padel_ai_coach.cv.player.filters import BboxGeometryFilter, CourtRoiMask
from padel_ai_coach.cv.player.static_detector import StaticRegionTracker
from padel_ai_coach.cv.player.validation import PoseValidator

_MIN_COMPONENT_AREA = 400


@dataclass
class TrackBox:
    x: int
    y: int
    w: int
    h: int
    score: float


@dataclass
class _Candidate:
    x: int
    y: int
    w: int
    h: int
    area: float
    score: float = 0.0
    pose_valid: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)


@dataclass
class PlayerTrackFrame:
    frame_index: int
    timestamp_ms: float
    bbox: TrackBox | None
    candidate_count: int
    player_id_confidence: float = 0.0
    pose_validated: bool = False
    visibility_notes: list[str] = field(default_factory=list)


def _iou(a: _Candidate, seed: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    sx, sy, sw, sh = seed
    bx1, by1, bx2, by2 = sx, sy, sx + sw, sy + sh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = a.w * a.h + sw * sh - inter
    return inter / union if union > 0 else 0.0


class AppearancePlayerTracker:
    """Tracks the coached player by appearance with poster/ambiguity defenses.

    The tracker masks out the wall-poster band, finds connected components in
    the HSV appearance mask, rejects geometrically implausible boxes, validates
    the leading candidates with a pose check, and emits a per-frame
    ``player_id_confidence``. Call :meth:`reset` between videos so continuity
    from one clip never anchors the next.
    """

    def __init__(
        self,
        cue: PlayerCue,
        *,
        court_mask: CourtRoiMask | None = None,
        geometry_filter: BboxGeometryFilter | None = None,
        static_tracker: StaticRegionTracker | None = None,
        pose_validator: PoseValidator | None = None,
        max_validate: int = 3,
    ):
        self.cue = cue
        self.court_mask = court_mask or CourtRoiMask()
        self.geometry_filter = geometry_filter or BboxGeometryFilter()
        self.static_tracker = static_tracker or StaticRegionTracker()
        self.pose_validator = pose_validator
        self.max_validate = int(max_validate)
        self._last_center: tuple[float, float] | None = None
        self._seed: tuple[int, int, int, int] | None = None
        self._seed_used = False

    def reset(self, seed_bbox: tuple[int, int, int, int] | None = None) -> None:
        """Clear continuity state; optionally lock the first frame to ``seed_bbox``."""
        self._last_center = None
        self._seed = tuple(seed_bbox) if seed_bbox is not None else None
        self._seed_used = False
        self.static_tracker.reset()

    def _build_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.cue.hsv_low, dtype=np.uint8), np.array(self.cue.hsv_high, dtype=np.uint8))
        mask = self.court_mask.apply(mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        return mask

    def _collect_candidates(
        self, mask: np.ndarray, frame_w: int, frame_h: int, notes: list[str]
    ) -> list[_Candidate]:
        num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates: list[_Candidate] = []
        for i in range(1, num):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < _MIN_COMPONENT_AREA:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            ok, reason = self.geometry_filter.accept(x, y, w, h, frame_w, frame_h)
            if not ok:
                if reason and reason not in notes:
                    notes.append(f"rejected:{reason}")
                continue
            candidates.append(_Candidate(x=x, y=y, w=w, h=h, area=area))
        return candidates

    def _score(self, c: _Candidate, frame_w: int, frame_h: int) -> float:
        frame_area = float(frame_w * frame_h)
        size_score = min(c.area / (0.05 * frame_area), 1.0) if frame_area > 0 else 0.0
        if self._last_center is not None:
            diag = float(np.hypot(frame_w, frame_h))
            cx, cy = c.center
            dist = float(np.hypot(cx - self._last_center[0], cy - self._last_center[1]))
            continuity = max(0.0, 1.0 - dist / (0.25 * diag)) if diag > 0 else 0.0
        else:
            continuity = 0.5
        return float(0.5 * size_score + 0.5 * continuity)

    def _crop(self, frame_bgr: np.ndarray, c: _Candidate) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(c.x, 0), max(c.y, 0)
        x2, y2 = min(c.x + c.w, w), min(c.y + c.h, h)
        return frame_bgr[y1:y2, x1:x2]

    def _validate(self, frame_bgr: np.ndarray, c: _Candidate) -> bool:
        if self.pose_validator is None:
            return True
        return bool(self.pose_validator.is_person(self._crop(frame_bgr, c)))

    def track_frame(self, frame_bgr: np.ndarray, frame_index: int, timestamp_ms: float) -> PlayerTrackFrame:
        frame_h, frame_w = frame_bgr.shape[:2]
        notes: list[str] = []
        mask = self._build_mask(frame_bgr)
        candidates = self._collect_candidates(mask, frame_w, frame_h, notes)
        candidate_count = len(candidates)

        if not candidates:
            notes.append("no appearance candidates after filtering")
            return PlayerTrackFrame(frame_index, timestamp_ms, None, 0, 0.0, False, notes)

        for c in candidates:
            c.score = self._score(c, frame_w, frame_h)
        candidates.sort(key=lambda c: c.score, reverse=True)

        score_gap = (candidates[0].score - candidates[1].score) if candidate_count >= 2 else 1.0

        best: _Candidate | None = None
        if self._seed is not None and not self._seed_used:
            best = max(candidates, key=lambda c: _iou(c, self._seed))
            best.pose_valid = self._validate(frame_bgr, best)
            self._seed_used = True
            notes.append("seed lock applied")
        else:
            for c in candidates[: self.max_validate]:
                if self._validate(frame_bgr, c):
                    c.pose_valid = True
                    best = c
                    break
            if best is None:
                best = candidates[0]
                notes.append("no pose-valid candidate among top scorers")

        center = best.center
        static = self.static_tracker.update(center)
        if static:
            notes.append("static region (poster prior)")

        frame_area = float(frame_w * frame_h)
        bbox_area_ratio = (best.w * best.h) / frame_area if frame_area > 0 else 0.0
        confidence = compute_frame_confidence(
            candidate_count=candidate_count,
            score_gap=score_gap,
            pose_valid=best.pose_valid,
            static=static,
            bbox_area_ratio=bbox_area_ratio,
            oversize_ratio=self.geometry_filter.max_bbox_area_ratio,
        )

        if best.pose_valid and not static:
            self._last_center = center

        if candidate_count > 1 and confidence < 0.7:
            notes.append("multiple appearance matches; player lock soft")

        bbox = TrackBox(x=best.x, y=best.y, w=best.w, h=best.h, score=round(best.score, 4))
        return PlayerTrackFrame(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            bbox=bbox,
            candidate_count=candidate_count,
            player_id_confidence=confidence,
            pose_validated=best.pose_valid,
            visibility_notes=notes,
        )
