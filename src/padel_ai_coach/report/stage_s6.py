from __future__ import annotations

import json
import shutil
from pathlib import Path

from padel_ai_coach.report.builder import build_report
from padel_ai_coach.report.dashboard_html import DashboardContext, write_dashboard, write_manifest
from padel_ai_coach.report.evidence import (
    build_evidence_for_video,
    publish_evidence_assets,
    resolve_picks,
)
from padel_ai_coach.report.per_video import (
    analyze_tracks_by_video,
    build_per_video_reports,
    load_ingest_manifest,
)
from padel_ai_coach.shared.manifest import RunManifest, StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.paths import DEFAULT_OUTPUT_DIR, REPO_ROOT, ensure_dir
from padel_ai_coach.shared.types import StageId


def run_s6_generate_dashboard(
    run_dir: Path,
    run_id: str,
    *,
    params: StageParams | None = None,
    manifest: RunManifest | None = None,
    publish: bool = True,
    copy_to_repo_root: bool = True,
) -> Path:
    """S6 — HTML dashboards (combined + per-video) from S3–S5 artifacts."""
    stage = StageId.S6_DASHBOARD
    stage_dir = run_dir / stage.value
    manifest_path = stage_dir / "dashboard_manifest.json"

    if manifest is None:
        manifest = RunManifest.load(run_dir)
    if params is None:
        params = StageParams(**manifest.params)

    if should_skip_stage(stage, run_dir, manifest) and manifest_path.exists():
        return stage_dir

    stage_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = stage_dir / "evidence"
    if evidence_dir.exists():
        shutil.rmtree(evidence_dir)

    track = json.loads((run_dir / StageId.S3_PLAYER.value / "player_track.json").read_text(encoding="utf-8"))
    track_summary = track.get("summary")
    track_items = track.get("tracks", [])
    resolved_picks = resolve_picks(params.picks, track)

    analysis_summary = json.loads(
        (run_dir / StageId.S4_ANALYZE.value / "analysis_summary.json").read_text(encoding="utf-8")
    )
    combined_report = build_report(
        run_id,
        analysis_summary,
        scope_label="Сводка по всем клипам",
        video_gate=track.get("summary"),
    ).model_dump(mode="json", exclude_none=True)

    ingest = load_ingest_manifest(run_dir)
    by_video = analyze_tracks_by_video(track_items, params, camera_mode=params.camera_mode)
    video_gates = {int(v["video_index"]): v for v in track.get("videos", []) if "video_index" in v}
    per_video_reports = build_per_video_reports(
        run_id, by_video, ingest, video_gates=video_gates
    )

    analysis_path = stage_dir / "analysis_by_video.json"
    analysis_path.write_text(
        json.dumps({"videos": by_video, "reports": per_video_reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    gallery_path = run_dir / StageId.S3_PLAYER.value / "preview_frames" / "gallery" / "gallery.json"
    gallery = json.loads(gallery_path.read_text(encoding="utf-8")) if gallery_path.exists() else {"identities": []}

    combined_name = "coaching_dashboard.html"
    video_names: dict[int, str] = {}
    for vi in sorted(per_video_reports):
        video_names[vi] = f"coaching_dashboard_video_{vi:02d}.html"

    sibling_links_combined = [("Общий", combined_name)] + [
        (f"Клип {vi}", name) for vi, name in sorted(video_names.items())
    ]

    outputs: list[dict] = []

    combined_evidence: list = []
    for vi in sorted(by_video):
        combined_evidence.extend(
            build_evidence_for_video(
                run_dir,
                track_items,
                by_video[vi],
                gallery,
                resolved_picks,
                vi,
                stage_dir,
            )[:2]
        )

    combined_html = stage_dir / combined_name
    write_dashboard(
        combined_html,
        DashboardContext(
            title="Технический разбор — все клипы",
            subtitle=combined_report.get("diagnosis", {}).get("verdict", ""),
            run_id=run_id,
            report=combined_report,
            track_summary=track_summary,
            analysis_stats={
                "pose_frames_analyzed": analysis_summary.get("pose_frames_analyzed"),
                "frames_skipped_low_confidence": analysis_summary.get("frames_skipped_low_confidence"),
            },
            evidence=combined_evidence[:8],
            sibling_links=[(label, href) for label, href in sibling_links_combined if href != combined_name],
            scope="combined",
        ),
    )
    outputs.append({"scope": "combined", "path": str(combined_html.relative_to(REPO_ROOT))})

    for vi, report in sorted(per_video_reports.items()):
        vname = video_names[vi]
        label = f"Клип {vi}"
        siblings = [("Общий", combined_name)] + [
            (f"Клип {j}", video_names[j]) for j in sorted(video_names) if j != vi
        ]
        v_analysis = by_video[vi]
        evidence = build_evidence_for_video(
            run_dir,
            track_items,
            v_analysis,
            gallery,
            resolved_picks,
            vi,
            stage_dir,
        )
        write_dashboard(
            stage_dir / vname,
            DashboardContext(
                title=f"Технический разбор — {label}",
                subtitle=report.get("diagnosis", {}).get("verdict", ""),
                run_id=run_id,
                report=report,
                track_summary=_video_track_summary(track, vi),
                analysis_stats={
                    "pose_frames_analyzed": v_analysis.get("pose_frames_analyzed"),
                    "frames_skipped_low_confidence": v_analysis.get("frames_skipped_low_confidence"),
                },
                evidence=evidence,
                sibling_links=siblings,
                scope="video",
            ),
        )
        outputs.append({"scope": f"video_{vi:02d}", "path": str((stage_dir / vname).relative_to(REPO_ROOT))})

    write_manifest(manifest_path, outputs)

    if publish:
        pub_dir = ensure_dir(DEFAULT_OUTPUT_DIR)
        for entry in outputs:
            src = REPO_ROOT / entry["path"]
            dst = pub_dir / Path(src).name
            shutil.copy2(src, dst)
        publish_evidence_assets(stage_dir, pub_dir)
        shutil.copy2(combined_html, pub_dir / f"{run_id}_coaching_dashboard.html")

    if copy_to_repo_root:
        shutil.copy2(combined_html, REPO_ROOT / "coaching_dashboard.html")
        for vi, vname in video_names.items():
            shutil.copy2(stage_dir / vname, REPO_ROOT / vname)
        publish_evidence_assets(stage_dir, REPO_ROOT)

    mark_stage_complete(stage, run_dir, manifest)
    return stage_dir


def _video_track_summary(track: dict, video_index: int) -> dict:
    for v in track.get("videos", []):
        if int(v.get("video_index", -1)) == video_index:
            return {
                "tracked_frames": v.get("tracked_frames"),
                "mean_confidence": round(float(v.get("mean_confidence", 0)), 4),
                "reacquired_ratio": round(float(v.get("reacquired_ratio", 0)), 4),
                "passed_gates": track.get("summary", {}).get("passed_gates"),
                "tracked_frame_ratio": round(
                    float(v.get("tracked_frames", 0)) / float(v.get("total_frames", 1) or 1),
                    4,
                ),
                "ambiguous_frame_ratio": track.get("summary", {}).get("ambiguous_frame_ratio"),
            }
    return {}
