#!/usr/bin/env python3
"""Export review stills for S7 coach analysis. Prefer: uv run padel-coach export-review-frames --run RUN."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from padel_ai_coach.report.review_frames import export_review_frames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export s7-coach-review frames")
    parser.add_argument("run", type=Path, help="Run directory, e.g. runs/20260603-...")
    args = parser.parse_args()
    run_dir = args.run if args.run.is_absolute() else REPO / args.run
    out = export_review_frames(run_dir.resolve())
    print(out)


if __name__ == "__main__":
    main()
