from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from padel_ai_coach.analysis.pose_collect import collect_pose_frames
from padel_ai_coach.cv.metrics.analysis import analyze_pose_series
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId


def _ms_to_timecode(ms: float) -> str:
    total = int(ms // 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_s4_analyze_technique(run_dir: Path, params: StageParams, manifest) -> dict:
    stage = StageId.S4_ANALYZE
    stage_dir = run_dir / stage.value
    summary_path = stage_dir / "analysis_summary.json"

    if should_skip_stage(stage, run_dir, manifest) and summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    track = json.loads((run_dir / StageId.S3_PLAYER.value / "player_track.json").read_text(encoding="utf-8"))
    stage_dir.mkdir(parents=True, exist_ok=True)

    # ARCH-003: run pose/metrics on a player ROI only when the lock is confident.
    confidence_threshold = params.player_confidence_threshold
    track_items = track["tracks"]
    pose_frames, skipped_low_confidence = collect_pose_frames(track_items, confidence_threshold)

    domains = analyze_pose_series(pose_frames)
    domain_payload = {}
    for key, domain in domains.items():
        domain_path = stage_dir / f"{key}.json"
        payload = {
            "domain": domain.domain,
            "confidence": domain.confidence,
            "observations": [o.as_dict() for o in domain.observations],
        }
        domain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        domain_payload[key] = payload

    visibility_notes: list[str] = []
    eligible = len(track_items)
    if eligible and skipped_low_confidence / eligible > 0.5:
        visibility_notes.append(
            f"{skipped_low_confidence}/{eligible} tracked frames skipped: "
            f"player_id_confidence < {confidence_threshold:.2f} (soft player lock)."
        )

    summary = {
        "pose_frames_analyzed": len(pose_frames),
        "frames_skipped_low_confidence": skipped_low_confidence,
        "camera_mode": params.camera_mode,
        "visibility_notes": visibility_notes,
        "domains": domain_payload,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return summary
