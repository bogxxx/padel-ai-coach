---
id: ARCH-002
title: Video Analysis Pipeline
domain: architecture
rules: false
---

## Context

Padel AI Coach transforms recorded doubles match footage into structured coaching feedback. Users supply video from a static or handheld camera—typically archived match recordings or single `.mp4` files placed under `input/`. The system must extract usable frames, isolate the target player (identified by a blue shirt in the initial implementation), run pose and technique analysis across multiple coaching domains, and emit a coaching report consumable by downstream tooling and human review.

Without a defined pipeline architecture, implementation tends toward one of several failure modes:

1. **Monolithic scripts** that ingest video and emit a report in a single pass. While fast to prototype, they hide stage boundaries, make partial re-runs impossible, and entangle ingestion, computer vision, and report formatting in one file.
2. **Real-time streaming pipelines** optimized for live broadcast. Padel match analysis is post-hoc; frame latency and stream backpressure add complexity without benefit for archived footage.
3. **Distributed microservice pipelines** (queue workers, object storage, orchestrators). Appropriate at scale, but premature for a greenfield Windows development environment with no existing pipeline code and a single-operator workflow.
4. **Notebook-only workflows** suitable for experimentation but poor for repeatable runs, CI validation, and artifact traceability across sessions.

For padel-ai-coach, the dominant constraints are: doubles padel format with four players on court; a static or lightly moving camera; Windows as the primary development environment; and six analysis domains that must compose cleanly—ready position, footwork, stroke technique, grip, positioning/tactics, and biomechanics/injury prevention. The pipeline must support re-running individual stages when parameters change (e.g., frame rate, player color threshold) without re-processing the entire video from scratch.

This ADR defines the **orchestration and data-flow contract** between stages. Algorithm choices, model selection, and per-domain heuristics belong in [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md). Report field definitions and serialization belong in [Coaching Report Schema](./ARCH-004-coaching-report-schema.md). Module layout and package boundaries belong in [Code Organization](./ARCH-001-code-organization.md). Runtime language, dependency management, and execution environment belong in [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md).

## Decision

Padel AI Coach **MUST** implement video analysis as a **linear, staged batch pipeline** orchestrated by a single CLI entry point. Each stage reads well-defined inputs from disk, writes well-defined outputs to disk, and exposes a stable stage identifier used for selective re-execution.

**Scope — this ADR covers:**

- Pipeline stage ordering, naming, and responsibilities
- On-disk artifact layout and metadata conventions between stages
- Idempotency, checkpointing, and partial re-run semantics
- Error propagation and stage-level validation gates
- Windows-compatible path and subprocess conventions for external media tools

**Scope — this ADR does not cover:**

- Specific CV models, pose estimators, or domain analyzers (see ARCH-003)
- Coaching report JSON/YAML field schemas (see ARCH-004)
- Source tree module naming beyond stage boundaries (see ARCH-001)
- Package manager, Python version, or virtualenv setup (see GEN-001)

**Integration with related ADRs:**

- Stages delegate vision work to modules governed by ARCH-003.
- The final stage emits artifacts conforming to ARCH-004.
- All pipeline code lives under the package structure defined in ARCH-001.
- External binaries (e.g., FFmpeg) and runtime invocation follow GEN-001.

**Pipeline stages (mandatory order):**

| Stage ID | Name | Primary Input | Primary Output |
|----------|------|---------------|----------------|
| `S1` | Ingest | `input/` archives or `.mp4` | Normalized video + ingest manifest |
| `S2` | Extract Frames | Normalized video | Frame image sequence + frame index |
| `S3` | Identify Player | Frame sequence | Player track metadata + cropped ROI frames |
| `S4` | Analyze Technique | Player track + ROI frames | Per-domain analysis records |
| `S5` | Generate Report | Analysis records | Coaching report document |

**Capabilities:**

- **Reproducibility:** Every run produces a run manifest with timestamps, source hashes, and stage parameters.
- **Checkpointing:** Completed stages are skipped on re-run when inputs and parameters are unchanged.
- **Observability:** Each stage logs start/end, record counts, and failure reasons to a shared run log.
- **Extensibility:** New analysis domains plug into `S4` without altering ingest or frame extraction.
- **Windows compatibility:** All paths use pathlib-style normalization; subprocess calls avoid shell-specific quoting.

## Do's and Don'ts

### Do

**DO** place raw user-supplied video only under `input/` and treat that directory as read-only during pipeline execution.

**DO** write all intermediate and final artifacts under `runs/<run_id>/` with one subdirectory per stage (`s1-ingest/`, `s2-frames/`, etc.).

**DO** emit a `run_manifest.json` at the run root before any stage executes, recording `run_id`, source file paths, SHA-256 hashes, and stage parameter snapshots.

**DO** implement each stage as an independent callable with the signature `(run_dir: Path, params: StageParams) -> StageResult`, returning success/failure and output artifact paths.

**DO** validate stage inputs at stage entry—missing prior-stage artifacts MUST fail fast with a message naming the expected path.

**DO** support `--from-stage` and `--to-stage` CLI flags to re-execute a subset of the pipeline without manual file manipulation.

**DO** record frame timestamps, source video timecode, and frame index in `s2-frames/frame_index.json` for downstream temporal alignment.

**DO** pass only the identified player track (blue shirt in v1) from `S3` to `S4`; do not run domain analyzers on full-court frames containing all four players.

**DO** aggregate all six analysis domains in `S4` before invoking `S5`; partial domain results MUST be flagged in analysis metadata, not silently omitted.

**DO** use UTF-8 encoding for all JSON manifests and log files, with `\n` line endings regardless of Windows defaults.

### Don't

**DON'T** mutate or delete files in `input/` during any pipeline stage.

**DON'T** embed report formatting logic inside CV analysis modules; `S5` is the sole stage that assembles the coaching report schema.

**DON'T** hard-code absolute paths (e.g., `C:\Users\...`); all paths MUST resolve relative to the project root or the active `run_dir`.

**DON'T** skip the ingest normalization step (`S1`) even when the source is already `.mp4`; normalization ensures consistent codec, resolution metadata, and duration for downstream stages.

**DON'T** run pose or technique analysis on every extracted frame by default; `S2` MUST expose a configurable sample rate (default: 5 fps equivalent) to bound processing time.

**DON'T** merge multiple pipeline stages into a single module file; each stage gets its own module under the pipeline package per ARCH-001.

**DON'T** write coaching reports directly from `S4`; analysis records and the final report are separate artifacts.

**DON'T** assume a POSIX-only environment; subprocess invocation MUST work on Windows without `bash` or `WSL`.

## Consequences

### Positive

**Maintainability:** Explicit stage boundaries allow developers to modify player identification without touching report generation.

**Debuggability:** Intermediate artifacts (frames, track overlays, per-domain JSON) can be inspected when a run produces unexpected coaching output.

**Partial re-runs:** Changing blue-shirt HSV thresholds requires re-running only `S3` onward, saving frame extraction time on long matches.

**Testability:** Each stage accepts a fixture `run_dir` and can be unit-tested in isolation with synthetic manifests.

**Traceability:** Run manifests link a coaching report back to exact source video hashes and parameter sets.

**Alignment with greenfield scope:** A linear batch pipeline matches single-developer Windows workflows without operational overhead.

**Clear handoffs:** ARCH-003 and ARCH-004 teams can implement against stable stage output contracts.

### Negative

**Disk usage:** Storing extracted frames and ROI crops for a full match consumes significantly more space than streaming analysis.

**Latency:** Multi-stage disk I/O adds overhead compared to an in-memory monolith; acceptable for offline analysis but not real-time.

**Orchestration code:** A stage runner, manifest diff logic, and CLI add boilerplate before any CV code delivers user-visible value.

**Manual cleanup:** `runs/` accumulates artifacts; the project MUST document retention expectations (not enforced by this ADR).

### Risks

**Stale checkpoints:** Re-running with changed code but unchanged inputs may skip stages incorrectly. **Mitigation:** Include a `pipeline_version` field in `run_manifest.json`; bump it when stage logic changes to invalidate downstream checkpoints.

**Player misidentification:** Blue-shirt heuristics may lock onto the wrong player in poor lighting or when multiple players wear similar colors. **Mitigation:** `S3` MUST emit a confidence score and preview overlay; runs below threshold halt before `S4` and surface a user-visible warning.

**Windows path length limits:** Deep `runs/` trees with many frame files can exceed legacy MAX_PATH constraints. **Mitigation:** Use short stage directory names (as specified) and enable long-path support in project setup documentation per GEN-001.

**Inconsistent frame timing:** Handheld camera footage may have variable frame rate. **Mitigation:** `S1` normalizes to constant frame rate where possible and records original timing metadata in the ingest manifest.

## Compliance and Enforcement

**Automated enforcement:**

- When pipeline code exists, `archgate check` SHOULD verify that stage modules exist for `S1`–`S5` and that no module under the pipeline package writes directly to `input/`.
- CI (when configured) SHOULD run a smoke test pipeline against a short fixture video, asserting that all stage directories and `run_manifest.json` are created.

**Manual enforcement (code review checklist):**

1. Does the change respect stage ordering and write only to the designated `runs/<run_id>/sN-*` directory?
2. Are new analysis domains added to `S4` rather than as ad-hoc scripts bypassing the pipeline?
3. Does the stage expose input validation with actionable error messages referencing expected artifact paths?
4. Are subprocess and path operations Windows-safe (no hard-coded `/` assumptions in external tool arguments without normalization)?
5. Does the final report pass through `S5` and validate against ARCH-004 schema?

**Templates and scaffolding:**

- New pipeline stages MUST NOT be added without updating this ADR or creating a superseding ADR approved by the lead architect.
- Fixture videos for development SHOULD live outside `input/` (e.g., `tests/fixtures/`) and be copied or linked into test run directories programmatically.

**Exceptions:**

- Bypassing a stage or writing artifacts outside `runs/` requires lead architect approval and a documented ADR amendment.

## Implementation Pattern

### Run directory layout

```
runs/
  20260602-143022-a1b2c3/
    run_manifest.json
    pipeline.log
    s1-ingest/
      normalized.mp4
      ingest_manifest.json
    s2-frames/
      frames/
        frame_000001.jpg
        ...
      frame_index.json
    s3-identify-player/
      player_track.json
      roi_frames/
      overlay_preview.mp4
    s4-analyze-technique/
      ready_position.json
      footwork.json
      stroke_technique.json
      grip.json
      positioning_tactics.json
      biomechanics.json
      analysis_summary.json
    s5-generate-report/
      coaching_report.json
```

### Pipeline stage diagram

```mermaid
flowchart LR
    subgraph Input
        A[input/ archives or mp4]
    end

    subgraph S1["S1 — Ingest"]
        B[normalize video]
        C[ingest_manifest.json]
    end

    subgraph S2["S2 — Extract Frames"]
        D[frame sequence]
        E[frame_index.json]
    end

    subgraph S3["S3 — Identify Player"]
        F[blue shirt detection]
        G[player_track.json + ROI]
    end

    subgraph S4["S4 — Analyze Technique"]
        H[ready position]
        I[footwork]
        J[stroke technique]
        K[grip]
        L[positioning / tactics]
        M[biomechanics]
    end

    subgraph S5["S5 — Generate Report"]
        N[coaching_report.json]
    end

    A --> B --> C
    C --> D --> E
    E --> F --> G
    G --> H & I & J & K & L & M
    H & I & J & K & L & M --> N
```

### Stage runner interface

Each stage implements a common contract so the CLI orchestrator can invoke, skip, or resume stages uniformly:

```python
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class StageId(str, Enum):
    INGEST = "s1-ingest"
    EXTRACT_FRAMES = "s2-frames"
    IDENTIFY_PLAYER = "s3-identify-player"
    ANALYZE_TECHNIQUE = "s4-analyze-technique"
    GENERATE_REPORT = "s5-generate-report"


@dataclass(frozen=True)
class StageResult:
    stage_id: StageId
    success: bool
    artifacts: tuple[Path, ...]
    message: str


def run_stage(stage_id: StageId, run_dir: Path, params: dict) -> StageResult:
    stage_dir = run_dir / stage_id.value
    stage_dir.mkdir(parents=True, exist_ok=True)
    # Dispatch to stage-specific module; validate prior artifacts first.
    ...
```

### Good example — checkpoint skip logic

```python
def should_skip_stage(run_dir: Path, stage_id: StageId, params: dict) -> bool:
    manifest_path = run_dir / "run_manifest.json"
    manifest = load_json(manifest_path)
    stage_record = manifest["stages"].get(stage_id.value)
    if stage_record is None:
        return False
    if stage_record.get("pipeline_version") != PIPELINE_VERSION:
        return False
    if stage_record.get("params") != params:
        return False
    return all((run_dir / stage_id.value / f).exists() for f in stage_record["required_outputs"])
```

### Bad example — monolithic bypass

```python
# BAD: ingests video, runs CV, and writes report in one function
def analyze_video(path: str) -> dict:
    frames = extract_all_frames(path)
    poses = [detect_pose(f) for f in frames]
    return {"tips": guess_tips(poses)}  # no manifests, no checkpoints, no stage artifacts
```

The bad example violates stage separation, produces no inspectable intermediates, and cannot re-run player identification without repeating frame extraction.

## References

- [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [Code Organization](./ARCH-001-code-organization.md)
- [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)
- [Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [FFmpeg Documentation](https://ffmpeg.org/documentation.html) — external tool for video normalization and frame extraction in `S1`/`S2`
- [Mermaid Flowchart Syntax](https://mermaid.js.org/syntax/flowchart.html) — diagram format used in this ADR
