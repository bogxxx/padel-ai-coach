# padel-ai-coach

AI padel coaching from match video. Ingests footage from `input/`, runs a staged CV pipeline (player tracking, pose analysis), and produces a structured coaching report plus an annotated preview video.

## Stack

- Python 3.11+
- OpenCV, MediaPipe, Typer
- Archgate governance in `.archgate/adrs/`

## Prerequisites

- [uv](https://docs.astral.sh/uv/) for dependency management
- **ffmpeg / ffprobe** on `PATH` (used by S1 ingest for rotation probing and optional re-encode). If ffmpeg cannot decode your codec (e.g. HEVC on some Windows builds), S1 falls back to a raw copy and S2 applies orientation correction via OpenCV.

## Setup

```powershell
uv sync
uv run padel-coach --help
```

Place match videos (or archives) in `input/`. Pipeline artifacts are written to `runs/`; published reports and copied previews to `output/`.

## Running the pipeline

### 1. First pass — build the candidate gallery

S3 detects and clusters players in every clip, then **stops** until you pick which identity is the coached player:

```powershell
uv run padel-coach run --source input --to-stage s3-identify-player --shirt-preset blue
```

Inspect thumbnails under:

```text
runs/<run_id>/s3-identify-player/preview_frames/gallery/video_NN/identity_KK.jpg
```

The CLI prints available identity IDs per video, e.g. `video 0: identities [0, 1, 2, 3]`.

### 2. Second pass — pick the player and finish

Re-run with `--pick` using `video_index:identity_id` pairs. When re-ID splits one player into several tracks in a clip, merge them with `+`:

```powershell
uv run padel-coach run --source input --pick "0:0+2;1:1+2;2:0+1+2" --shirt-preset blue --force-continue
```

Use `--force-continue` if confidence gates are soft but the overlay looks correct.

### Useful flags

| Flag | Purpose |
|------|---------|
| `--sample-fps 5` | Frame sampling rate (default 5 fps) |
| `--detector-score 0.4` | Person-detector threshold |
| `--pick "0:2;1:1;2:0"` | Coached-player identity per clip |
| `--force-continue` | Continue past S3 confidence gates |
| `--to-stage s3-identify-player` | Stop after gallery / overlay generation |
| `--to-stage s7-coach-dashboard` | Run through coach-review HTML dashboards (default end stage) |
| `--to-stage s6-generate-dashboard` | CV-template HTML only |
| `--publish / --no-publish` | Copy final report to `output/` (default on) |

**S7 coach dashboards** (per-video human/agent review → HTML):

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
# edit runs/<run_id>/s7-coach-review/coach_report_video_00.md … 02.md
uv run padel-coach coach-dashboard --run runs/<run_id> --force
```

See `docs/s7-coach-dashboard.md`. Agent prompt: `docs/agents/padel-coach-analyst.md`.

Regenerate CV dashboards (S6) only:

```powershell
uv run padel-coach dashboard --run runs/<run_id>
```

## Outputs (where to look)

Each run lives under `runs/<run_id>/`:

| Path | Description |
|------|-------------|
| `s1-ingest/ingest_manifest.json` | Normalized clips + rotation metadata |
| `s2-frames/frames/` | Sampled JPEG frames (upright landscape) |
| `s3-identify-player/preview_frames/gallery/` | Candidate identity thumbnails |
| `s3-identify-player/overlay_preview.mp4` | **Annotated preview** — green box on coached player, all clips concatenated |
| `s3-identify-player/overlay_preview_square.mp4` | Same overlay on a square letterboxed canvas |
| `s3-identify-player/player_track.json` | Per-frame bboxes and confidence |
| `s5-generate-report/coaching_report.json` | Final coaching report |
| `s6-generate-dashboard/coaching_dashboard.html` | **HTML dashboard** — all clips combined |
| `s6-generate-dashboard/coaching_dashboard_video_NN.html` | Per-clip HTML dashboards |

Published copies (when `--publish` is on):

```text
output/<run_id>_coaching_report.json
```

Large preview MP4s can be copied manually to `output/` (that directory is gitignored).

## Video orientation

Phone clips often carry `rotate` metadata. The pipeline normalizes every extracted frame to **upright landscape** before detection:

- **Landscape raw pixels + `rotate=90/270`** — tag treated as spurious; no rotation applied.
- **Landscape raw pixels + `rotate=180`** — genuine upside-down clip; 180° flip applied.
- **Portrait raw pixels** — rotated into landscape using the metadata direction.

See `.archgate/adrs/ARCH-003-computer-vision-module-design.md` for the full policy.

## Governance

```powershell
archgate check
archgate adr list
```

See ADRs in `.archgate/adrs/` for architecture, pipeline stages, CV module design, player re-ID (ARCH-005), and report schema.
