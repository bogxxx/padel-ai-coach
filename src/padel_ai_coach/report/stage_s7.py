from __future__ import annotations

import json
import shutil
from pathlib import Path

from padel_ai_coach.report.coach_review_parser import (
    build_combined_review,
    coach_review_to_report,
    load_video_coach_review,
    save_video_coach_review,
)
from padel_ai_coach.report.dashboard_html import DashboardContext, EvidenceFrame, write_dashboard, write_manifest
from padel_ai_coach.report.evidence import build_evidence_for_video, publish_evidence_assets, resolve_picks
from padel_ai_coach.report.per_video import load_ingest_manifest
from padel_ai_coach.report.review_frames import export_review_frames, review_frame_paths
from padel_ai_coach.report.stage_s6 import _video_track_summary
from padel_ai_coach.shared.manifest import RunManifest, StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.paths import DEFAULT_OUTPUT_DIR, REPO_ROOT, ensure_dir
from padel_ai_coach.shared.types import StageId


def _video_label(video_index: int, ingest: dict) -> str:
    videos = ingest.get("normalized_videos") or []
    if video_index < len(videos):
        path = Path(videos[video_index].get("path") or videos[video_index].get("source", ""))
        return path.name
    return f"video_{video_index:02d}"


def _video_indices(run_dir: Path, ingest: dict) -> list[int]:
    videos = ingest.get("normalized_videos") or []
    if videos:
        return list(range(len(videos)))
    analysis = run_dir / StageId.S6_DASHBOARD.value / "analysis_by_video.json"
    if analysis.exists():
        data = json.loads(analysis.read_text(encoding="utf-8"))
        return sorted(int(k) for k in data.get("videos", {}))
    return []


def _evidence_for_video(
    run_dir: Path,
    track_items: list[dict],
    gallery: dict,
    picks: dict[int, list[int]],
    vi: int,
    stage_dir: Path,
    review_root: Path,
) -> list[EvidenceFrame]:
    s6_dir = run_dir / StageId.S6_DASHBOARD.value
    frames: list[EvidenceFrame] = []
    for src, cap in review_frame_paths(review_root, vi, stage_dir):
        frames.append(EvidenceFrame(src=src, caption=cap))
    if frames:
        return frames[:8]
    if (s6_dir / "evidence").exists():
        s6_evidence = s6_dir / "evidence" / f"video_{vi:02d}"
        if s6_evidence.exists():
            dest = stage_dir / "evidence" / f"video_{vi:02d}"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(s6_evidence, dest)
            for img in sorted(dest.glob("*.jpg"))[:8]:
                rel = f"evidence/video_{vi:02d}/{img.name}"
                frames.append(EvidenceFrame(src=rel, caption=img.stem))
            return frames
    by_video_path = run_dir / StageId.S6_DASHBOARD.value / "analysis_by_video.json"
    if by_video_path.exists():
        by_video = json.loads(by_video_path.read_text(encoding="utf-8")).get("videos", {})
        if str(vi) in by_video or vi in by_video:
            analysis = by_video.get(str(vi)) or by_video.get(vi)
            return build_evidence_for_video(
                run_dir, track_items, analysis, gallery, picks, vi, stage_dir
            )
    return frames


def run_s7_coach_dashboard(
    run_dir: Path,
    run_id: str,
    *,
    params: StageParams | None = None,
    manifest: RunManifest | None = None,
    publish: bool = True,
    copy_to_repo_root: bool = True,
    export_frames: bool = True,
    refresh_frames: bool = False,
) -> Path:
    """S7 — HTML dashboards from per-video coach reviews (markdown/JSON in s7-coach-review/)."""
    stage = StageId.S7_COACH_DASHBOARD
    stage_dir = run_dir / stage.value
    manifest_path = stage_dir / "coach_dashboard_manifest.json"

    if manifest is None:
        manifest = RunManifest.load(run_dir)
    if params is None:
        params = StageParams(**manifest.params)

    if should_skip_stage(stage, run_dir, manifest) and manifest_path.exists() and not refresh_frames:
        return stage_dir

    stage_dir.mkdir(parents=True, exist_ok=True)
    review_root = run_dir / "s7-coach-review"

    if export_frames and (refresh_frames or not (review_root / "video_00").exists()):
        export_review_frames(run_dir)

    ingest = load_ingest_manifest(run_dir)
    indices = _video_indices(run_dir, ingest)
    if not indices:
        raise FileNotFoundError("No videos found in ingest manifest for S7.")

    track_path = run_dir / StageId.S3_PLAYER.value / "player_track.json"
    track = json.loads(track_path.read_text(encoding="utf-8")) if track_path.exists() else {}
    track_items = track.get("tracks", [])
    picks = resolve_picks(params.picks, track)
    gallery_path = run_dir / StageId.S3_PLAYER.value / "preview_frames" / "gallery" / "gallery.json"
    gallery = json.loads(gallery_path.read_text(encoding="utf-8")) if gallery_path.exists() else {"identities": []}

    reviews = []
    for vi in indices:
        review = load_video_coach_review(run_dir, vi)
        if not review.video_label:
            review = review.model_copy(update={"video_label": _video_label(vi, ingest)})
        save_video_coach_review(review, run_dir)
        reviews.append(review)

    combined_review = build_combined_review(reviews)
    per_reports: dict[int, dict] = {}
    outputs: list[dict] = []

    combined_name = "coaching_dashboard.html"
    video_names = {vi: f"coaching_dashboard_video_{vi:02d}.html" for vi in indices}
    sibling_combined = [("Общий", combined_name)] + [
        (f"Клип {vi}", video_names[vi]) for vi in sorted(indices)
    ]

    evidence_dir = stage_dir / "evidence"
    if evidence_dir.exists():
        shutil.rmtree(evidence_dir)

    combined_evidence: list[EvidenceFrame] = []
    for vi in indices:
        combined_evidence.extend(
            _evidence_for_video(run_dir, track_items, gallery, picks, vi, stage_dir, review_root)[:3]
        )

    combined_report = coach_review_to_report(run_id, combined_review)
    write_dashboard(
        stage_dir / combined_name,
        DashboardContext(
            title="Технический разбор — все клипы (S7)",
            subtitle=combined_review.diagnosis[:500],
            run_id=run_id,
            report=combined_report.model_dump(mode="json", exclude_none=True),
            track_summary=track.get("summary"),
            analysis_stats=None,
            evidence=combined_evidence[:10],
            sibling_links=[(l, h) for l, h in sibling_combined if h != combined_name],
            scope="combined",
            badge_label="S7 coach dashboard",
            unique_observations=tuple(combined_review.unique_observations),
            limitations_text=combined_review.limitations,
            footer_stage="s7-coach-dashboard",
            show_analysis_blocks=False,
        ),
    )
    outputs.append({"scope": "combined", "path": str((stage_dir / combined_name).relative_to(REPO_ROOT))})

    for review in reviews:
        vi = review.video_index
        report = coach_review_to_report(run_id, review)
        per_reports[vi] = report.model_dump(mode="json", exclude_none=True)
        siblings = [("Общий", combined_name)] + [
            (f"Клип {j}", video_names[j]) for j in sorted(indices) if j != vi
        ]
        evidence = _evidence_for_video(
            run_dir, track_items, gallery, picks, vi, stage_dir, review_root
        )
        vname = video_names[vi]
        write_dashboard(
            stage_dir / vname,
            DashboardContext(
                title=f"Технический разбор — Клип {vi} (S7)",
                subtitle=review.diagnosis[:400],
                run_id=run_id,
                report=per_reports[vi],
                track_summary=_video_track_summary(track, vi) if track else None,
                analysis_stats=None,
                evidence=evidence,
                sibling_links=siblings,
                scope="video",
                badge_label="S7 coach dashboard",
                unique_observations=tuple(review.unique_observations),
                limitations_text=review.limitations,
                footer_stage="s7-coach-dashboard",
                show_analysis_blocks=False,
            ),
        )
        outputs.append({"scope": f"video_{vi:02d}", "path": str((stage_dir / vname).relative_to(REPO_ROOT))})

    (stage_dir / "coach_reports_index.json").write_text(
        json.dumps({"videos": per_reports, "combined_source": "s7-coach-review"}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_manifest(manifest_path, outputs)

    if publish:
        pub_dir = ensure_dir(DEFAULT_OUTPUT_DIR)
        for entry in outputs:
            src = REPO_ROOT / entry["path"]
            shutil.copy2(src, pub_dir / Path(src).name)
        publish_evidence_assets(stage_dir, pub_dir)
        shutil.copy2(stage_dir / combined_name, pub_dir / f"{run_id}_coaching_dashboard.html")

    if copy_to_repo_root:
        shutil.copy2(stage_dir / combined_name, REPO_ROOT / "coaching_dashboard.html")
        for vi, vname in video_names.items():
            shutil.copy2(stage_dir / vname, REPO_ROOT / vname)
        publish_evidence_assets(stage_dir, REPO_ROOT)

    mark_stage_complete(stage, run_dir, manifest)
    return stage_dir
