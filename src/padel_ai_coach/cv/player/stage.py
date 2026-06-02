from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from padel_ai_coach.cv.player.cue import cue_from_preset
from padel_ai_coach.cv.player.tracker import AppearancePlayerTracker
from padel_ai_coach.shared.errors import PlayerIdentificationError
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId


@dataclass
class PlayerTrackManifest:
    mean_confidence: float
    candidate_frames_multi: int
    tracked_frames: int
    total_frames: int


def run_s3_identify_player(run_dir: Path, params: StageParams, manifest) -> PlayerTrackManifest:
    stage = StageId.S3_PLAYER
    stage_dir = run_dir / stage.value
    track_path = stage_dir / "player_track.json"

    if should_skip_stage(stage, run_dir, manifest) and track_path.exists():
        return PlayerTrackManifest(**json.loads(track_path.read_text(encoding="utf-8"))["summary"])

    frames_data = json.loads((run_dir / StageId.S2_FRAMES.value / "frame_index.json").read_text(encoding="utf-8"))
    stage_dir.mkdir(parents=True, exist_ok=True)
    roi_dir = stage_dir / "roi_frames"
    roi_dir.mkdir(exist_ok=True)

    tracker = AppearancePlayerTracker(cue_from_preset(params.shirt_preset))
    tracks: list[dict] = []
    scores: list[float] = []
    multi = 0

    preview_writer = None
    preview_frames: list = []
    max_preview = 120
    for item in frames_data["frames"]:
        frame = cv2.imread(item["path"])
        if frame is None:
            continue
        tracked = tracker.track_frame(frame, item["index"], item["timestamp_ms"])
        if tracked.candidate_count > 1:
            multi += 1
        if tracked.bbox:
            scores.append(tracked.bbox.score)
            bbox = tracked.bbox
            pad = 20
            x1 = max(bbox.x - pad, 0)
            y1 = max(bbox.y - pad, 0)
            x2 = min(bbox.x + bbox.w + pad, frame.shape[1])
            y2 = min(bbox.y + bbox.h + pad, frame.shape[0])
            roi = frame[y1:y2, x1:x2]
            roi_path = roi_dir / f"roi_{item['index']:06d}.jpg"
            cv2.imwrite(str(roi_path), roi)
            cv2.rectangle(frame, (bbox.x, bbox.y), (bbox.x + bbox.w, bbox.y + bbox.h), (0, 255, 0), 2)
            tracks.append(
                {
                    "frame_index": item["index"],
                    "timestamp_ms": item["timestamp_ms"],
                    "bbox": asdict(bbox),
                    "roi_path": str(roi_path),
                    "candidate_count": tracked.candidate_count,
                }
            )
        if preview_writer is None and len(preview_frames) < max_preview:
            preview_frames.append(frame.copy())

    preview_dir = stage_dir / "preview_frames"
    preview_dir.mkdir(exist_ok=True)
    for i, img in enumerate(preview_frames[:max_preview]):
        cv2.imwrite(str(preview_dir / f"preview_{i:04d}.jpg"), img)

    mean_conf = float(np.mean(scores)) if scores else 0.0
    summary = PlayerTrackManifest(
        mean_confidence=mean_conf,
        candidate_frames_multi=multi,
        tracked_frames=len(tracks),
        total_frames=len(frames_data["frames"]),
    )
    payload = {"summary": asdict(summary), "tracks": tracks}
    track_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if mean_conf < params.player_confidence_threshold and not params.force_continue:
        raise PlayerIdentificationError(
            f"Player confidence {mean_conf:.2f} below threshold {params.player_confidence_threshold}. "
            f"See {stage_dir / 'preview_frames'}. Use --force-continue if correct."
        )

    mark_stage_complete(stage, run_dir, manifest)
    return summary
