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
    # S3 detect -> track -> pick -> re-ID tuning (ARCH-005).
    detector_score_threshold: float = 0.4
    max_identities_per_video: int = 8
    static_motion_px: float = 6.0
    static_window_frames: int = 30
    reid_similarity_min: float = 0.4
    # Absolute ceiling on the re-ID center jump, as a fraction of the frame
    # diagonal, regardless of elapsed time (a hard teleport guard).
    reid_max_center_dist_ratio: float = 0.12
    # Tight per-sampled-frame jump allowance, as a fraction of the frame diagonal
    # per elapsed sampled-frame step. At the 5 fps default sampling each step is
    # ~0.2 s; a player physically cannot cross the court in one step, so the
    # single-step gate is small (0.05 * diagonal ≈ a few player-widths) and the
    # effective allowance grows linearly with the gap, capped by the absolute
    # ceiling above. This stops identity from hopping to a partner between
    # adjacent frames while still re-acquiring after a genuine multi-frame gap.
    reid_max_center_dist_ratio_per_frame: float = 0.05
    reid_similarity_weight: float = 0.45
    reid_proximity_weight: float = 0.45
    reid_jump_penalty_weight: float = 0.25
    reid_anchor_blend: float = 0.35
    reid_swap_similarity_min: float = 0.85
    reid_min_accept_score: float = 0.35
    reid_hold_prev_on_miss: bool = True
    reid_hold_prev_confidence: float = 0.18
    min_reacquired_ratio: float = 0.5
    # Camera-pan-robust poster rejection via pose-dynamics rigidity (ARCH-005).
    rigidity_enabled: bool = True
    # Temporal variance of invariant joint angles (rad^2) below which a track is
    # judged rigid (a printed figure). A still poster ~0; a moving player >> this.
    pose_rigidity_min_var: float = 0.005
    pose_rigidity_max_samples: int = 8
    pose_rigidity_min_valid: int = 3
    # Complementary "no detectable pose" poster rule: once at least
    # ``min_pose_evidence_samples`` crops are sampled, a track with fewer than
    # ``min_pose_evidence`` usable poses is an unreadable printed figure (pose
    # estimator finds nothing) — rejected as both non-player and non-analysable.
    pose_min_evidence: int = 1
    pose_min_evidence_samples: int = 6
    # IoU above which a candidate detection is treated as the known rigid poster
    # during re-ID propagation and rejected.
    poster_iou_reject: float = 0.5
    # Coached-player picks: {video_index: identity_id | [identity_ids]}. A list
    # merges several fragmented re-ID tracks into one player. Empty => halt.
    picks: dict[int, int | list[int]] = field(default_factory=dict)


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
