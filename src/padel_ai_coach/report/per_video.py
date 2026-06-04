from __future__ import annotations

import json
from pathlib import Path

from padel_ai_coach.analysis.pose_collect import collect_pose_frames
from padel_ai_coach.cv.metrics.analysis import analyze_pose_series_full
from padel_ai_coach.report.builder import build_report
from padel_ai_coach.shared.manifest import StageParams


def _video_label(video_index: int, ingest: dict) -> str:
    videos = ingest.get("normalized_videos") or []
    if video_index < len(videos):
        path = Path(videos[video_index].get("path") or videos[video_index].get("source", ""))
        return path.name
    return f"video_{video_index:02d}"


def analyze_tracks_by_video(
    track_items: list[dict],
    params: StageParams,
    *,
    camera_mode: str,
) -> dict[int, dict]:
    """Run pose metrics per clip (video_index)."""
    indices = sorted({int(t["video_index"]) for t in track_items if "video_index" in t})
    out: dict[int, dict] = {}
    for vi in indices:
        pose_frames, skipped = collect_pose_frames(
            track_items, params.player_confidence_threshold, video_index=vi
        )
        result = analyze_pose_series_full(pose_frames, dominant=params.dominant_hand)
        domain_payload = {}
        for key, domain in result.domains.items():
            domain_payload[key] = {
                "domain": domain.domain,
                "confidence": domain.confidence,
                "observations": [o.as_dict() for o in domain.observations],
            }
        stroke_events_payload = [
            {
                "start_idx": e.start_idx,
                "peak_idx": e.peak_idx,
                "end_idx": e.end_idx,
                "start_ms": e.start_ms,
                "peak_ms": e.peak_ms,
                "end_ms": e.end_ms,
                "type_hint": e.type_hint,
                "wrist_velocity": round(e.wrist_velocity, 4),
                "hip_drop": round(e.hip_drop, 4),
            }
            for e in result.stroke_events
        ]
        out[vi] = {
            "video_index": vi,
            "pose_frames_analyzed": len(pose_frames),
            "frames_skipped_low_confidence": skipped,
            "camera_mode": camera_mode,
            "domains": domain_payload,
            "stroke_events": stroke_events_payload,
        }
    return out


def build_per_video_reports(
    run_id: str,
    by_video: dict[int, dict],
    ingest: dict,
    *,
    video_gates: dict[int, dict] | None = None,
    player_level: str = "intermediate",
) -> dict[int, dict]:
    reports: dict[int, dict] = {}
    gates = video_gates or {}
    for vi, analysis in sorted(by_video.items()):
        label = _video_label(vi, ingest)
        report = build_report(
            run_id,
            analysis,
            player_level=player_level,
            scope_label=f"Клип {vi} — {label}",
            video_gate=gates.get(vi),
        )
        reports[vi] = report.model_dump(mode="json", exclude_none=True)
    return reports


def load_ingest_manifest(run_dir: Path) -> dict:
    path = run_dir / "s1-ingest" / "ingest_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
