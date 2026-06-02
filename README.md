# padel-ai-coach

AI padel coaching from match video. Ingests footage from `input/`, runs a staged CV pipeline (player tracking, pose analysis), and produces a structured coaching report.

## Stack

- Python 3.11+
- OpenCV, MediaPipe, Typer
- Archgate governance in `.archgate/adrs/`

## Setup

```powershell
uv sync
uv run padel-coach --help
```

Place match videos (or archives) in `input/`. Pipeline artifacts are written to `runs/`; published reports to `output/`.

## Governance

```powershell
archgate check
archgate adr list
```

See ADRs in `.archgate/adrs/` for architecture, pipeline stages, CV module design, and report schema.
