#!/usr/bin/env python3
"""Run the full padel-ai-coach pipeline.

Usage:
    # Pass 1: build gallery, stop for player pick
    python scripts/run_pipeline.py --pass1

    # Pass 2: pick player identities, run full pipeline through S7
    python scripts/run_pipeline.py --pass2 --pick "0:0+2;1:1+2;2:0+1+2"

    # Resume existing run from S4 onward
    python scripts/run_pipeline.py --resume runs/<run_id> --from-stage s4-analyze-technique

    # Regenerate dashboards only
    python scripts/run_pipeline.py --resume runs/<run_id> --from-stage s6-generate-dashboard

Prefer the CLI when possible:
    uv run padel-coach run --source input --pick "0:0+2;1:1+2;2:0+1+2" --force-continue
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from padel_ai_coach.cli.orchestrator import PipelineRunner  # noqa: E402
from padel_ai_coach.shared.manifest import StageParams  # noqa: E402
from padel_ai_coach.shared.paths import DEFAULT_INPUT_DIR  # noqa: E402
from padel_ai_coach.shared.types import StageId  # noqa: E402


def _parse_picks(value: str) -> dict[int, int | list[int]]:
    picks: dict[int, int | list[int]] = {}
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        idx_str, id_str = chunk.split(":", 1)
        ids = [int(p.strip()) for p in id_str.split("+") if p.strip()]
        picks[int(idx_str.strip())] = ids[0] if len(ids) == 1 else ids
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description="Padel AI Coach pipeline runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pass1", action="store_true", help="Run S1-S3 (stop for pick)")
    group.add_argument("--pass2", action="store_true", help="Run full pipeline S1-S7")
    group.add_argument("--resume", type=Path, help="Resume from existing run directory")

    parser.add_argument("--source", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--pick", type=str, default=None)
    parser.add_argument("--shirt-preset", type=str, default="blue")
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--from-stage", type=str, default=None)
    parser.add_argument("--to-stage", type=str, default=None)
    parser.add_argument("--force-continue", action="store_true")
    parser.add_argument("--publish", action="store_true", default=True)
    args = parser.parse_args()

    runner = PipelineRunner()

    params = StageParams(
        sample_fps=args.sample_fps,
        shirt_preset=args.shirt_preset,
    )
    if args.pick:
        params.picks = _parse_picks(args.pick)
    if args.force_continue:
        params.force_continue = True

    if args.pass1:
        to_stage = StageId.S3_PLAYER
        result = runner.run(args.source, params=params, to_stage=to_stage)
        print(f"\n[Pass 1 complete] Run directory: {result}")
        print("Inspect gallery, then re-run with --pass2 --pick '...'")

    elif args.pass2:
        to_stage = StageId(args.to_stage) if args.to_stage else StageId.S7_COACH_DASHBOARD
        result = runner.run(args.source, params=params, to_stage=to_stage, publish=args.publish)
        print(f"\n[Pass 2 complete] Result: {result}")

    elif args.resume:
        run_dir = args.resume if args.resume.is_absolute() else REPO / args.resume
        from_stage = StageId(args.from_stage) if args.from_stage else None
        to_stage = StageId(args.to_stage) if args.to_stage else None
        result = runner.run_existing(
            run_dir.resolve(),
            from_stage=from_stage,
            to_stage=to_stage,
            publish=args.publish,
        )
        print(f"\n[Resume complete] Result: {result}")


if __name__ == "__main__":
    main()
