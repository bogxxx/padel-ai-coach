from __future__ import annotations

from pathlib import Path

import typer

from padel_ai_coach.cli.orchestrator import PipelineRunner
from padel_ai_coach.report.validator import CoachingReportValidator
from padel_ai_coach.shared.manifest import StageParams
from padel_ai_coach.shared.paths import DEFAULT_INPUT_DIR
from padel_ai_coach.shared.types import StageId

app = typer.Typer(add_completion=False, help="Padel AI Coach — video analysis pipeline")


def _parse_hsv(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    parts = [int(p.strip()) for p in value.split(",")]
    if len(parts) != 3:
        raise typer.BadParameter("HSV must be 'h,s,v' (three integers)")
    return (parts[0], parts[1], parts[2])


def _parse_picks(value: str | None) -> dict[int, int | list[int]]:
    """Parse picks into {video_index: identity_id | [identity_ids]}.

    Single id per clip: ``'0:2;1:5;2:1'``. When re-ID fragments one player into
    several tracks in a clip, merge them with ``+``: ``'2:0+1+2'`` selects all
    three as the same coached player.
    """
    if not value:
        return {}
    picks: dict[int, int | list[int]] = {}
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise typer.BadParameter("Pick must be 'video_index:identity_id' (ids joinable with '+')")
        idx_str, id_str = chunk.split(":", 1)
        try:
            ids = [int(p.strip()) for p in id_str.split("+") if p.strip() != ""]
            if not ids:
                raise ValueError("no identity id")
            picks[int(idx_str.strip())] = ids[0] if len(ids) == 1 else ids
        except ValueError as exc:
            raise typer.BadParameter("Pick values must be integers: 'video_index:identity_id' (e.g. '2:0+1+2')") from exc
    return picks


def _parse_seed_bboxes(value: str | None) -> dict[int, tuple[int, int, int, int]]:
    """Parse '0:x,y,w,h;1:x,y,w,h' into {video_index: (x, y, w, h)}."""
    if not value:
        return {}
    seeds: dict[int, tuple[int, int, int, int]] = {}
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise typer.BadParameter("Seed bbox must be 'video_index:x,y,w,h'")
        idx_str, coords = chunk.split(":", 1)
        coords_parts = [int(p.strip()) for p in coords.split(",")]
        if len(coords_parts) != 4:
            raise typer.BadParameter("Seed bbox coords must be 'x,y,w,h' (four integers)")
        seeds[int(idx_str.strip())] = (
            coords_parts[0],
            coords_parts[1],
            coords_parts[2],
            coords_parts[3],
        )
    return seeds


@app.command("run")
def run_pipeline(
    source: Path = typer.Option(DEFAULT_INPUT_DIR, help="Input directory with videos/archives"),
    sample_fps: float = typer.Option(5.0, help="Frame sampling rate"),
    camera_mode: str = typer.Option("static", help="static or handheld"),
    shirt_preset: str = typer.Option("blue", help="Player shirt color preset (blue|navy); Re-ID appearance signal only"),
    player_confidence_threshold: float = typer.Option(0.7),
    force_continue: bool = typer.Option(False, help="Continue if player ID confidence is low"),
    pick: str | None = typer.Option(
        None,
        "--pick",
        help='Coached-player pick per clip: "0:ID;1:ID;2:ID" (video_index:identity_id). '
        "Omit to halt and emit the candidate gallery first.",
    ),
    detector_score: float = typer.Option(
        0.4, "--detector-score", help="Min person-detector confidence (S3 detection threshold)"
    ),
    rigidity: bool = typer.Option(
        True, "--rigidity/--no-rigidity", help="Pose-dynamics poster rejection (camera-pan robust)"
    ),
    pose_rigidity_min_var: float = typer.Option(
        0.005,
        "--pose-rigidity-min-var",
        help="Joint-angle variance below which a figure is judged a rigid poster",
    ),
    player_seed_bbox_video: str | None = typer.Option(
        None,
        "--player-seed-bbox-video",
        help="Per-video seed boxes in pixels: '0:x,y,w,h;1:x,y,w,h;2:x,y,w,h'",
    ),
    hsv_low: str | None = typer.Option(None, "--hsv-low", help="Override cue HSV low as 'h,s,v'"),
    hsv_high: str | None = typer.Option(None, "--hsv-high", help="Override cue HSV high as 'h,s,v'"),
    court_roi_top: float = typer.Option(
        0.35, "--court-roi-top", help="Fraction of frame height excluded from the top (poster band)"
    ),
    from_stage: str | None = typer.Option(None, help="Start stage id"),
    to_stage: str | None = typer.Option(None, help="End stage id"),
    publish: bool = typer.Option(True, help="Copy report to output/"),
) -> None:
    params = StageParams(
        sample_fps=sample_fps,
        camera_mode=camera_mode,
        shirt_preset=shirt_preset,
        player_confidence_threshold=player_confidence_threshold,
        force_continue=force_continue,
        court_roi_top_exclude=court_roi_top,
        hsv_low=_parse_hsv(hsv_low),
        hsv_high=_parse_hsv(hsv_high),
        seed_bboxes=_parse_seed_bboxes(player_seed_bbox_video),
        picks=_parse_picks(pick),
        detector_score_threshold=detector_score,
        rigidity_enabled=rigidity,
        pose_rigidity_min_var=pose_rigidity_min_var,
    )
    fs = StageId(from_stage) if from_stage else None
    ts = StageId(to_stage) if to_stage else None
    runner = PipelineRunner()
    result = runner.run(source, params=params, from_stage=fs, to_stage=ts, publish=publish)
    typer.echo(f"Done: {result}")


@app.command("validate-report")
def validate_report(path: Path) -> None:
    CoachingReportValidator().validate_file(path)
    typer.echo(f"Valid: {path}")


if __name__ == "__main__":
    app()
