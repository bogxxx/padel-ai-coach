# S7 — coach review dashboard (not the CV template)

Stage **s7-coach-dashboard** builds HTML from an **independent review of each clip**, rather than from the repetitive `build_report()` output of S5/S6.

> **Note:** Dashboard output is in **Russian** (player's native language).

## When to use

- You need **different** advice per video (frame review / agent / human coach).
- S6 already exists but the text is "identical" across clips — S7 reads your reports from `s7-coach-review/`.

## Quick start (existing run)

### 1. Export frames for review (optional, done automatically in S7)

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
```

Output:

```text
runs/<run_id>/s7-coach-review/video_00/sample_*.jpg
runs/<run_id>/s7-coach-review/video_00/tracked/
...
```

### 2. Write a review for each clip

For each video, create **one** of these files:

- `runs/<run_id>/s7-coach-review/coach_report_video_00.md`
- `runs/<run_id>/s7-coach-review/coach_report_video_01.md`
- `runs/<run_id>/s7-coach-review/coach_report_video_02.md`

Template: `docs/templates/coach_report_video.md.template`

You can use an AI agent following `docs/agents/padel-coach-analyst.md` (one agent per clip).

### 3. Build HTML

```powershell
uv run padel-coach coach-dashboard --run runs/<run_id> --force
```

Output:

| File | Description |
|------|-------------|
| `runs/<run_id>/s7-coach-dashboard/coaching_dashboard.html` | All clips combined |
| `runs/<run_id>/s7-coach-dashboard/coaching_dashboard_video_XX.html` | Per clip |
| `output/coaching_dashboard.html` | Published copy |
| `evidence/` next to HTML | Frames from s7-coach-review |

## Full pipeline through S7

```powershell
uv run padel-coach run --source input --pick "0:0+2;1:1+2;2:0+1+2" --to-stage s7-coach-dashboard --force-continue
```

S7 does **not** generate review text itself — it requires `.md` or `.json` files in `s7-coach-review/`. Write the reports first (step 2), then run `coach-dashboard`.

## JSON format (alternative to Markdown)

```json
{
  "video_index": 0,
  "video_label": "normalized_00.mp4",
  "diagnosis": "...",
  "unique_observations": ["...", "..."],
  "key_errors": [
    {
      "priority_rank": 1,
      "title": "Passive stance",
      "timecodes": ["00:00:45"],
      "detail": "...",
      "game_impact": "...",
      "fix_drill": "..."
    }
  ],
  "training_tips": ["..."],
  "limitations": "..."
}
```

On first run, S7 converts `.md` to `.json` for subsequent rebuilds.

## Difference from S6

| | S6 | S7 |
|---|----|----|
| Error text source | CV + pose rules | Your coach_report |
| Evidence frames | Metrics / gallery | s7-coach-review + S6 fallback |
| "Unique observations" section | No | Yes |
| 6 domain blocks | CV metrics shown | Hidden (focus on review) |

## Commands

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
uv run padel-coach coach-dashboard --run runs/<run_id> --force
uv run padel-coach coach-dashboard --run runs/<run_id> --refresh-frames --force
```
