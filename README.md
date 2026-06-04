# padel-ai-coach

AI padel coaching from match video. Ingests footage from `input/`, runs a 7-stage CV pipeline (player tracking, pose estimation, ball detection, stroke classification), and produces structured coaching reports plus interactive HTML dashboards.

## Stack

- Python 3.11+, uv
- OpenCV, MediaPipe (pose), YOLO (ball detection), Typer (CLI)
- Rule-based stroke classifier + DTW reference comparison
- Archgate governance in `.archgate/adrs/`

## Prerequisites

- [uv](https://docs.astral.sh/uv/) for dependency management
- **ffmpeg / ffprobe** on `PATH` (S1 ingest uses it for rotation probing and optional re-encode; falls back to raw copy + OpenCV orientation if unavailable)

## Quick start

```powershell
uv sync
uv run padel-coach --help
```

Place match videos (or zip archives) in `input/`. Pipeline writes to `runs/`; final dashboards and reports are published to `output/`.

## Pipeline stages

| Stage | ID | What it does |
|-------|----|-------------|
| **S1** | `s1-ingest` | Extract archives, normalize videos (codec, rotation) |
| **S2** | `s2-frames` | Sample frames at 5 fps, save as JPEGs |
| **S3** | `s3-identify-player` | Detect persons, cluster identities, interactive player pick, per-frame tracking |
| **S4** | `s4-analyze-technique` | MediaPipe pose on tracked ROIs, 6 domain metrics, stroke segmentation, ball detection + trajectories, stroke classification (rule-based + DTW) |
| **S5** | `s5-generate-report` | Assemble structured JSON coaching report, validate against schema |
| **S6** | `s6-generate-dashboard` | Split analysis by video, select evidence frames, generate HTML dashboards **from CV metrics** |
| **S7** | `s7-coach-dashboard` | Read per-video coach reviews (`.md`/`.json`), regenerate HTML dashboards **from coach narrative** (replaces S6 text, keeps S6 data) |

S6 and S7 both produce `coaching_dashboard*.html` files using the same renderer. The difference is the content source: S6 fills dashboards with raw CV metric observations; S7 replaces that text with human/agent-written coaching analysis from `s7-coach-review/`. S7 depends on S6 (reads its `analysis_by_video.json` and falls back to its evidence frames).

## Running the pipeline

### Pass 1 — build the candidate gallery

S3 detects and clusters players, then stops until you pick:

```powershell
uv run padel-coach run --source input --to-stage s3-identify-player --shirt-preset blue
```

Inspect thumbnails: `runs/<run_id>/s3-identify-player/preview_frames/gallery/video_NN/identity_KK.jpg`

### Pass 2 — pick the player and run full pipeline

```powershell
uv run padel-coach run --source input --pick "0:0+2;1:1+2;2:0+1+2" --shirt-preset blue --force-continue
```

Merge fragmented tracks with `+` (e.g. `2:0+1+2`). Use `--force-continue` if confidence gates are soft but overlay looks correct.

### S7 coach dashboards (per-video review)

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
# write reviews: runs/<run_id>/s7-coach-review/coach_report_video_00.md … 02.md
uv run padel-coach coach-dashboard --run runs/<run_id> --force
```

See `docs/s7-coach-dashboard.md` and `docs/agents/padel-coach-analyst.md`.

### Regenerate dashboards only

```powershell
uv run padel-coach dashboard --run runs/<run_id>        # S6 CV dashboards
uv run padel-coach coach-dashboard --run runs/<run_id>  # S7 coach dashboards
```

### CLI flags

| Flag | Purpose |
|------|---------|
| `--sample-fps 5` | Frame sampling rate (default 5) |
| `--detector-score 0.4` | Person-detector threshold |
| `--pick "0:2;1:1;2:0"` | Coached-player identity per clip |
| `--force-continue` | Continue past S3 confidence gates |
| `--to-stage <stage_id>` | Stop after specified stage |
| `--publish / --no-publish` | Copy final report to `output/` |
| `--use-llm` | Use LLM for narrative report generation (S5) |

## Output structure

### Per-run artifacts (`runs/<run_id>/`)

| Path | Description |
|------|-------------|
| `s1-ingest/ingest_manifest.json` | Normalized clips + rotation metadata |
| `s2-frames/frames/` | Sampled JPEG frames |
| `s3-identify-player/player_track.json` | Per-frame bboxes, confidence, ROI paths |
| `s3-identify-player/overlay_preview.mp4` | Annotated preview video |
| `s4-analyze-technique/analysis_summary.json` | Full analysis: pose metrics, 6 domains, stroke events, ball trajectories, contacts |
| `s5-generate-report/coaching_report.json` | Structured coaching report (JSON Schema v1.0.0) |
| `s6-generate-dashboard/coaching_dashboard*.html` | CV-template HTML dashboards |
| `s7-coach-review/coach_report_video_NN.json` | Per-video coach reviews |
| `s7-coach-dashboard/coaching_dashboard*.html` | Coach-review HTML dashboards |

### Published dashboards (`output/`) — [deploy to Azure](docs/azure-dashboard-deployment.md)

| File | Description |
|------|-------------|
| `dashboard_master.html` | Master dashboard — cross-video analysis, training plan, product roadmap |
| `dashboard_video_00.html` | Video 0: Biomechanical X-Ray (body mechanics focus) |
| `dashboard_video_01.html` | Video 1: Stroke DNA Profiler (stroke technique focus) |
| `dashboard_video_02.html` | Video 2: Ball Flight Control Center (trajectories + vibora) |
| `coaching_dashboard*.html` | CV pipeline dashboards (S6/S7 output) |
| `coaching_report.json` | Latest structured coaching report |

## Analysis data

The pipeline produces rich per-stroke analysis including:

- **Pose metrics**: knee flexion, elbow extension, split steps, racket preparation ratio
- **Stroke classification**: backhand, forehand, overhead, vibora, bandeja (rule-based + DTW)
- **Ball tracking**: 2213 detections, 77 trajectories (drive/smash/drop/lob), 4 contact points
- **Reference comparison**: DTW distance to professional reference patterns per stroke
- **6 analysis domains**: ready position, footwork, stroke technique, grip, positioning, biomechanics

## Agent-assisted analysis

Use the agent prompt at `docs/agents/padel-coach-analyst.md` for AI-assisted per-video coaching reviews. The agent reads pipeline artifacts and generates coach reports that feed into S7 dashboards.

Automated entry point: `scripts/run_pipeline.py`

## Video orientation

Phone clips often carry `rotate` metadata. S1/S2 normalizes to upright landscape:

- Landscape + `rotate=90/270` — spurious tag, no rotation
- Landscape + `rotate=180` — 180° flip
- Portrait — rotated using metadata direction

## Governance

```powershell
archgate check
archgate adr list
```

ADRs: `.archgate/adrs/` (ARCH-001 through ARCH-006, GEN-001).
