from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from padel_ai_coach.cv.player.confidence import evaluate_gates
from padel_ai_coach.cv.player.cue import resolve_cue
from padel_ai_coach.cv.player.filters import BboxGeometryFilter, CourtRoiMask
from padel_ai_coach.cv.player.preview import build_preview_set
from padel_ai_coach.cv.player.static_detector import StaticRegionTracker
from padel_ai_coach.cv.player.tracker import AppearancePlayerTracker
from padel_ai_coach.cv.player.validation import PoseCandidateValidator, PoseValidator
from padel_ai_coach.shared.errors import PlayerIdentificationError
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId

_ROI_PAD = 20


@dataclass
class PlayerTrackManifest:
    mean_confidence: float
    p10_confidence: float
    ambiguous_frame_ratio: float
    tracked_frame_ratio: float
    candidate_frames_multi: int
    tracked_frames: int
    total_frames: int
    passed_gates: bool


def _seed_for_video(params: StageParams, video_index: int):
    seeds = params.seed_bboxes or {}
    if video_index in seeds:
        return tuple(seeds[video_index])
    if str(video_index) in seeds:
        return tuple(seeds[str(video_index)])
    return None


def _save_roi(frame, bbox, roi_dir: Path, frame_index: int) -> str:
    h, w = frame.shape[:2]
    x1 = max(bbox.x - _ROI_PAD, 0)
    y1 = max(bbox.y - _ROI_PAD, 0)
    x2 = min(bbox.x + bbox.w + _ROI_PAD, w)
    y2 = min(bbox.y + bbox.h + _ROI_PAD, h)
    roi = frame[y1:y2, x1:x2]
    roi_path = roi_dir / f"roi_{frame_index:06d}.jpg"
    cv2.imwrite(str(roi_path), roi)
    return str(roi_path)


def run_s3_identify_player(
    run_dir: Path,
    params: StageParams,
    manifest,
    pose_validator: PoseValidator | None = None,
) -> PlayerTrackManifest:
    stage = StageId.S3_PLAYER
    stage_dir = run_dir / stage.value
    track_path = stage_dir / "player_track.json"

    if should_skip_stage(stage, run_dir, manifest) and track_path.exists():
        return PlayerTrackManifest(**json.loads(track_path.read_text(encoding="utf-8"))["summary"])

    frames_data = json.loads(
        (run_dir / StageId.S2_FRAMES.value / "frame_index.json").read_text(encoding="utf-8")
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    roi_root = stage_dir / "roi_frames"
    preview_dir = stage_dir / "preview_frames"

    cue = resolve_cue(params.shirt_preset, params.hsv_low, params.hsv_high)
    court_mask = CourtRoiMask(top_exclude=params.court_roi_top_exclude)
    geometry_filter = BboxGeometryFilter(
        max_bbox_area_ratio=params.max_bbox_area_ratio,
        min_person_height_ratio=params.min_person_height_ratio,
    )

    owns_validator = pose_validator is None
    validator = pose_validator or PoseCandidateValidator()
    tracker = AppearancePlayerTracker(
        cue,
        court_mask=court_mask,
        geometry_filter=geometry_filter,
        static_tracker=StaticRegionTracker(),
        pose_validator=validator,
    )

    frames_by_video: "OrderedDict[int, list[dict]]" = OrderedDict()
    for item in frames_data["frames"]:
        frames_by_video.setdefault(int(item["video_index"]), []).append(item)

    tracks: list[dict] = []
    frame_results: list[dict] = []
    all_notes: list[str] = []
    video_summaries: list[dict] = []

    try:
        for video_index, items in frames_by_video.items():
            tracker.reset(seed_bbox=_seed_for_video(params, video_index))
            roi_dir = roi_root / f"video_{video_index:02d}"
            roi_dir.mkdir(parents=True, exist_ok=True)

            v_confidences: list[float] = []
            v_tracked = 0
            for item in sorted(items, key=lambda r: r["index"]):
                frame = cv2.imread(item["path"])
                if frame is None:
                    continue
                tracked = tracker.track_frame(frame, item["index"], item["timestamp_ms"])
                for note in tracked.visibility_notes:
                    if note not in all_notes:
                        all_notes.append(note)

                bbox_payload = None
                roi_path = None
                if tracked.bbox is not None:
                    v_tracked += 1
                    v_confidences.append(tracked.player_id_confidence)
                    roi_path = _save_roi(frame, tracked.bbox, roi_dir, item["index"])
                    bbox_payload = {
                        "x": tracked.bbox.x,
                        "y": tracked.bbox.y,
                        "w": tracked.bbox.w,
                        "h": tracked.bbox.h,
                    }
                    tracks.append(
                        {
                            "frame_index": item["index"],
                            "video_index": video_index,
                            "timestamp_ms": item["timestamp_ms"],
                            "bbox": bbox_payload,
                            "player_id_confidence": tracked.player_id_confidence,
                            "candidate_count": tracked.candidate_count,
                            "pose_validated": tracked.pose_validated,
                            "roi_path": roi_path,
                        }
                    )

                frame_results.append(
                    {
                        "frame_index": item["index"],
                        "video_index": video_index,
                        "path": item["path"],
                        "bbox": bbox_payload,
                        "confidence": tracked.player_id_confidence,
                        "candidate_count": tracked.candidate_count,
                        "pose_validated": tracked.pose_validated,
                    }
                )

            video_summaries.append(
                {
                    "video_index": video_index,
                    "mean_confidence": float(np.mean(v_confidences)) if v_confidences else 0.0,
                    "tracked_frames": v_tracked,
                    "total_frames": len(items),
                }
            )
    finally:
        if owns_validator and hasattr(validator, "close"):
            validator.close()

    total_frames = len(frame_results)
    tracked_confidences = [r["confidence"] for r in frame_results if r["bbox"] is not None]
    mean_conf = float(np.mean(tracked_confidences)) if tracked_confidences else 0.0
    p10_conf = float(np.percentile(tracked_confidences, 10)) if tracked_confidences else 0.0
    ambiguous = sum(1 for r in frame_results if r["confidence"] < params.player_confidence_threshold)
    ambiguous_ratio = ambiguous / total_frames if total_frames else 1.0
    tracked_ratio = len(tracked_confidences) / total_frames if total_frames else 0.0
    multi = sum(1 for r in frame_results if r["candidate_count"] > 1)

    gate_input = {
        "mean_confidence": mean_conf,
        "p10_confidence": p10_conf,
        "ambiguous_frame_ratio": ambiguous_ratio,
        "tracked_frame_ratio": tracked_ratio,
        "videos": video_summaries,
    }
    passed, reasons = evaluate_gates(gate_input, params)

    build_preview_set(frame_results, preview_dir)

    summary = PlayerTrackManifest(
        mean_confidence=round(mean_conf, 4),
        p10_confidence=round(p10_conf, 4),
        ambiguous_frame_ratio=round(ambiguous_ratio, 4),
        tracked_frame_ratio=round(tracked_ratio, 4),
        candidate_frames_multi=multi,
        tracked_frames=len(tracked_confidences),
        total_frames=total_frames,
        passed_gates=passed,
    )
    payload = {
        "summary": {**asdict(summary), "visibility_notes": all_notes[:20]},
        "videos": video_summaries,
        "tracks": tracks,
    }
    track_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not passed and not params.force_continue:
        raise PlayerIdentificationError(
            "Player identification gates failed:\n  - "
            + "\n  - ".join(reasons)
            + f"\nReview preview frames at {preview_dir}\n"
            "Re-run with corrected --player-seed-bbox-video / --shirt-preset / --hsv-* "
            "or pass --force-continue to accept a soft player lock."
        )

    mark_stage_complete(stage, run_dir, manifest)
    return summary
