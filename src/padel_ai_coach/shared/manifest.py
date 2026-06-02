from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from padel_ai_coach.shared.types import PIPELINE_VERSION, StageId


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class StageParams:
    sample_fps: float = 5.0
    camera_mode: str = "static"
    dominant_hand: str = "right"
    shirt_preset: str = "blue"
    player_confidence_threshold: float = 0.7
    force_continue: bool = False
    # S3 player-identification tuning (ARCH-003).
    court_roi_top_exclude: float = 0.35
    max_bbox_area_ratio: float = 0.15
    min_person_height_ratio: float = 0.08
    ambiguous_frame_ratio_max: float = 0.30
    min_tracked_frame_ratio: float = 0.70
    p10_confidence_min: float = 0.5
    per_video_gate: bool = True
    hsv_low: tuple[int, int, int] | None = None
    hsv_high: tuple[int, int, int] | None = None
    # Per-video seed boxes (pixel x,y,w,h) keyed by video_index.
    seed_bboxes: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)


@dataclass
class RunManifest:
    run_id: str
    created_at: str
    pipeline_version: str
    source_files: list[dict[str, Any]]
    params: dict[str, Any]
    completed_stages: list[str] = field(default_factory=list)

    def save(self, run_dir: Path) -> None:
        path = run_dir / "run_manifest.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, run_dir: Path) -> RunManifest:
        data = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        return cls(**data)

    def mark_complete(self, stage: StageId, run_dir: Path) -> None:
        sid = stage.value
        if sid not in self.completed_stages:
            self.completed_stages.append(sid)
        self.save(run_dir)


def should_skip_stage(stage: StageId, run_dir: Path, manifest: RunManifest) -> bool:
    marker = run_dir / stage.value / ".complete"
    return marker.exists() and stage.value in manifest.completed_stages


def mark_stage_complete(stage: StageId, run_dir: Path, manifest: RunManifest) -> None:
    stage_dir = run_dir / stage.value
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / ".complete").write_text("ok", encoding="utf-8")
    manifest.mark_complete(stage, run_dir)
