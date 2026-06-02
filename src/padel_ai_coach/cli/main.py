from __future__ import annotations

from pathlib import Path

import typer

from padel_ai_coach.cli.orchestrator import PipelineRunner
from padel_ai_coach.report.validator import CoachingReportValidator
from padel_ai_coach.shared.manifest import StageParams
from padel_ai_coach.shared.paths import DEFAULT_INPUT_DIR
from padel_ai_coach.shared.types import StageId

app = typer.Typer(add_completion=False, help="Padel AI Coach — video analysis pipeline")


@app.command("run")
def run_pipeline(
    source: Path = typer.Option(DEFAULT_INPUT_DIR, help="Input directory with videos/archives"),
    sample_fps: float = typer.Option(5.0, help="Frame sampling rate"),
    camera_mode: str = typer.Option("static", help="static or handheld"),
    shirt_preset: str = typer.Option("blue", help="Player shirt color preset"),
    player_confidence_threshold: float = typer.Option(0.7),
    force_continue: bool = typer.Option(False, help="Continue if player ID confidence is low"),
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
