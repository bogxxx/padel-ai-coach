---
id: ARCH-001
title: Code Organization
domain: architecture
rules: false
---

## Context

### Problem statement

The padel-ai-coach project turns raw match footage (single videos or archives) into structured coaching reports through a multi-stage pipeline: ingest, computer vision, technique analysis, and report generation. Without an agreed layout for source code, data directories, and module boundaries, each stage will accrete ad hoc imports, shared globals, and duplicated I/O logic. That makes the pipeline hard to test in isolation, hard to evolve when [ARCH-002](./ARCH-002-video-analysis-pipeline.md) changes stage contracts, and hard for reviewers to know where new code belongs.

### Pain points without standardization

1. **Circular dependencies** — CV helpers imported from report formatting, then report imports CV models, blocking clean unit tests and lazy loading of heavy ML dependencies.
2. **Leaky pipeline stages** — Ingest code that parses coaching metrics or writes final JSON forces every archive extractor change to touch analysis and report code.
3. **Untestable monoliths** — A single `main.py` or `utils.py` spanning extraction, tracking, metrics, and templating prevents mocking stage inputs and verifying contracts per ADR.
4. **Ambiguous data locations** — Raw videos mixed with generated reports under `data/` or `tmp/` causes accidental commits of outputs and non-reproducible CLI defaults.
5. **Onboarding friction** — Contributors cannot tell whether a change belongs in ingest, cv, analysis, or report without reading thousands of lines.

### Alternatives considered

1. **Flat repository layout (`ingest.py`, `cv.py`, `analysis.py`, `report.py` at repo root)**  
   Simple for a demo script but does not scale: no package namespace, no mirrored tests, and no place for shared types. Rejected for anything beyond a throwaway prototype.

2. **Monolithic `src/padel_ai_coach/pipeline.py` with internal functions**  
   Keeps one entry file but hides stage boundaries, encourages shared mutable state, and makes it impossible to enforce import direction between stages. Rejected because pipeline stages are independently specified in ARCH-002 and ARCH-003.

3. **Micro-packages (separate installable packages per stage)**  
   Maximizes isolation but adds release/version overhead for a greenfield single-repo product. Reserved as a future option if stages are extracted to separate services; not chosen for initial delivery.

4. **Framework-first layout (`app/`, `domain/`, `infrastructure/` DDD layers)**  
   Useful for long-lived APIs with many aggregates; here the dominant axis is **data flow through video processing stages**, not CRUD domains. A layer-only layout obscures where ingest ends and cv begins. Rejected as the primary structure; limited shared infrastructure may still live under `shared/`.

### Project-specific motivation

For padel-ai-coach, the user priority is **architecture governance**: decisions must be visible in the tree, enforceable in review, and aligned with downstream ADRs. The repository is greenfield (no `src/` yet), which is the right moment to fix stage boundaries before [GEN-001](./GEN-001-tech-stack-and-runtime.md) tooling and [ARCH-002](./ARCH-002-video-analysis-pipeline.md) stage contracts land. This ADR defines **where** code and artifacts live; ARCH-002 defines **what** each stage consumes and produces; ARCH-003 and ARCH-004 define **how** CV and report payloads are shaped inside those boundaries.

## Decision

All application code for the video-to-coaching-report pipeline **MUST** live under a single Python package rooted at `src/padel_ai_coach/`, organized into **four pipeline packages** (`ingest`, `cv`, `analysis`, `report`) plus a **`shared`** package for cross-cutting types and utilities that do not belong to one stage.

### Scope

**Covers:**

- Top-level repository layout for source, tests, default input, and default output locations.
- Package names, public entry surfaces (`cli`), and **allowed import direction** between pipeline stages.
- Naming conventions for modules inside each stage.

**Does not cover:**

- Python version, dependency manager, or virtualenv layout ([GEN-001](./GEN-001-tech-stack-and-runtime.md)).
- Per-stage algorithms, frame formats, or report JSON schema ([ARCH-002](./ARCH-002-video-analysis-pipeline.md), [ARCH-003](./ARCH-003-computer-vision-module-design.md), [ARCH-004](./ARCH-004-coaching-report-schema.md)).
- CI job definitions, container images, or cloud deployment topology.

### Mandate

1. **Pipeline packages** — `ingest`, `cv`, `analysis`, and `report` are first-class directories under `src/padel_ai_coach/`. Each stage owns its orchestration, stage-specific models, and adapters to external libraries for that concern only.
2. **Import direction** — Dependencies between stages **MUST** follow the pipeline order only: `ingest` → `cv` → `analysis` → `report`. No stage may import from a later stage. All stages **MAY** import from `shared`. `shared` **MUST NOT** import from any pipeline stage.
3. **Repository data directories** — Raw user-provided videos and archives **MUST** default to `input/` at the repository root. Generated coaching reports and other published outputs **MUST** default to `output/` at the repository root. Intermediate artifacts (extracted frames, pose caches) **MUST** live under `output/` (or a subdirectory documented by ARCH-002), not under `input/`.
4. **Tests** — Unit and integration tests **MUST** mirror the package layout under `tests/`, with one directory per pipeline package (e.g. `tests/ingest/`, `tests/cv/`).
5. **CLI** — User-facing commands **MUST** be implemented under `src/padel_ai_coach/cli/` and **MUST** delegate to the appropriate pipeline package rather than embedding stage logic in the CLI module.

### Integration with related ADRs

| ADR | Relationship |
|-----|----------------|
| [GEN-001](./GEN-001-tech-stack-and-runtime.md) | Defines Python runtime, packaging tool, and how `src/` is installed editable; this ADR assumes a standard `src/` layout compatible with that tooling. |
| [ARCH-002](./ARCH-002-video-analysis-pipeline.md) | Defines stage inputs/outputs and orchestration; packages here are the physical home for each stage. |
| [ARCH-003](./ARCH-003-computer-vision-module-design.md) | All CV implementation **MUST** reside under `src/padel_ai_coach/cv/`. |
| [ARCH-004](./ARCH-004-coaching-report-schema.md) | Report builders and schema validation **MUST** reside under `src/padel_ai_coach/report/`. |

### Capabilities enabled by this layout

- **Isolated testing** — Each stage can be tested with fixtures under its `tests/<stage>/` tree without loading GPU/ML stacks unless required.
- **Clear ownership** — Pull requests map to a single pipeline directory in most cases.
- **Governance hooks** — Future `rules: true` checks can glob `src/padel_ai_coach/<stage>/**` per ADR.
- **Incremental delivery** — Stages can ship as stubs (`NotImplementedError` or no-op passes) while preserving import boundaries.

## Implementation Pattern

### Proposed directory tree

```text
padel-ai-coach/
├── input/                          # Raw videos/archives (gitignored contents; keep .gitkeep)
├── output/                         # Reports and pipeline intermediates (gitignored contents)
├── src/
│   └── padel_ai_coach/
│       ├── __init__.py
│       ├── cli/
│       │   ├── __init__.py
│       │   └── main.py             # Typer/argparse entry; calls pipeline runners
│       ├── ingest/
│       │   ├── __init__.py
│       │   ├── extract.py          # Archive/video → normalized clips or paths
│       │   └── models.py           # Ingest result types
│       ├── cv/
│       │   ├── __init__.py
│       │   ├── tracking.py         # Pose/player tracking (per ARCH-003)
│       │   └── models.py
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── metrics.py          # Technique metrics from CV artifacts
│       │   └── models.py
│       ├── report/
│       │   ├── __init__.py
│       │   ├── builder.py          # Assemble coaching report (per ARCH-004)
│       │   └── schema.py           # Validation / serialization
│       └── shared/
│           ├── __init__.py
│           ├── paths.py            # input/output path helpers
│           └── types.py            # Cross-stage IDs, enums, base errors
├── tests/
│   ├── conftest.py
│   ├── ingest/
│   ├── cv/
│   ├── analysis/
│   ├── report/
│   └── shared/
├── pyproject.toml                  # Defined in GEN-001
└── .archgate/
    └── adrs/
```

### Stage responsibility map

| Package | Owns | Must not own |
|---------|------|----------------|
| `ingest` | Archive expansion, video normalization, clip manifest | Pose estimation, technique scoring, report templating |
| `cv` | Frame sampling, pose/player tracking outputs | Archive parsing, final coaching copy |
| `analysis` | Technique metrics derived from CV artifacts | Raw video I/O, report HTML/PDF rendering |
| `report` | Coaching report structure, validation, export | Video extraction, model inference |
| `shared` | Path constants, shared exceptions, tiny pure helpers | Stage orchestration or ML inference |

### Good example: thin CLI delegating to stages

```python
# src/padel_ai_coach/cli/main.py
from pathlib import Path

from padel_ai_coach.ingest.extract import run_ingest
from padel_ai_coach.cv.tracking import run_cv
from padel_ai_coach.analysis.metrics import run_analysis
from padel_ai_coach.report.builder import run_report
from padel_ai_coach.shared.paths import default_input_dir, default_output_dir


def run_pipeline(source: Path | None = None, out_dir: Path | None = None) -> Path:
    """Run full pipeline; returns path to coaching report."""
    inp = source or default_input_dir()
    out = out_dir or default_output_dir()
    manifest = run_ingest(inp, out)
    cv_artifact = run_cv(manifest, out)
    metrics = run_analysis(cv_artifact, out)
    return run_report(metrics, out)
```

The CLI wires stages in order and does not implement extraction or tracking itself.

### Bad example: stage logic and cross-imports in CLI

```python
# src/padel_ai_coach/cli/main.py  — DO NOT DO THIS
import zipfile
import mediapipe as mp  # Heavy CV dep in CLI

from padel_ai_coach.report.builder import format_coaching_pdf  # Wrong direction


def run_pipeline(archive: str) -> None:
    with zipfile.ZipFile(archive) as z:  # Ingest logic in CLI
        ...
    pose = mp.solutions.pose.Pose()  # CV logic in CLI
    score = compute_smash_quality(pose)  # Analysis in CLI
    format_coaching_pdf(score)  # Report called before analysis package exists
```

This couples all dependencies to the entrypoint, breaks test isolation, and violates import direction.

### Good example: ingest returns a typed manifest

```python
# src/padel_ai_coach/ingest/models.py
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClipManifest:
    session_id: str
    clips: tuple[Path, ...]


# src/padel_ai_coach/ingest/extract.py
from padel_ai_coach.ingest.models import ClipManifest
from padel_ai_coach.shared.paths import ensure_output_subdir


def run_ingest(input_dir: Path, output_dir: Path) -> ClipManifest:
    work = ensure_output_subdir(output_dir, "ingest")
    # ... extract archives/videos into work ...
    return ClipManifest(session_id="...", clips=(...))
```

Downstream stages depend on `ClipManifest`, not on zip internals.

### Bad example: ingest imports report formatting

```python
# src/padel_ai_coach/ingest/extract.py  — DO NOT DO THIS
from padel_ai_coach.report.builder import write_summary  # Later stage


def run_ingest(input_dir: Path, output_dir: Path) -> None:
    ...
    write_summary({"status": "extracted"})  # Report concern in ingest
```

Ingest must emit manifests or paths only; report assembly belongs in `report/`.

### Good example: shared path helpers without pipeline imports

```python
# src/padel_ai_coach/shared/paths.py
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def default_input_dir() -> Path:
    return REPO_ROOT / "input"


def default_output_dir() -> Path:
    return REPO_ROOT / "output"


def ensure_output_subdir(output_dir: Path, stage: str) -> Path:
    path = output_dir / stage
    path.mkdir(parents=True, exist_ok=True)
    return path
```

### Bad example: shared imports cv for convenience

```python
# src/padel_ai_coach/shared/types.py  — DO NOT DO THIS
from padel_ai_coach.cv.tracking import PoseSequence  # Pipeline → shared violation


def normalize_pose(seq: PoseSequence) -> PoseSequence:
    ...
```

Shared types that encode CV shapes belong in `cv/models.py` or a dedicated contract module referenced by ARCH-003, not by pulling CV into `shared`.

## Do's and Don'ts

### Do

- **DO** place all production Python under `src/padel_ai_coach/` with pipeline subpackages `ingest`, `cv`, `analysis`, `report`, and `shared`.
- **DO** keep raw videos and archives in `input/` and write coaching reports and stage outputs under `output/` unless the CLI documents an explicit override path.
- **DO** mirror package names under `tests/` (`tests/ingest/test_extract.py`, etc.).
- **DO** expose each stage’s primary entry as `run_<stage>(...)` or a clearly named runner module (`extract.py`, `tracking.py`, `metrics.py`, `builder.py`) documented in ARCH-002.
- **DO** use `dataclasses` or typed structures in `<stage>/models.py` for outputs passed to the next stage.
- **DO** implement new CLI commands in `src/padel_ai_coach/cli/` by composing stage runners, not by duplicating stage internals.
- **DO** add `.gitkeep` under `input/` and `output/` and gitignore generated media while keeping directory structure in version control.
- **DO** keep third-party ML/CV imports (e.g. OpenCV, MediaPipe, PyTorch) inside `cv/` (and analysis if purely numerical post-processing) so ingest/report tests stay lightweight.
- **DO** document new top-level directories only via a follow-up ADR or an explicit amendment to this ADR.

### Don't

- **DON'T** create application modules at the repository root (e.g. `ingest.py`, `pipeline/` sibling to `src/`) except minimal bootstrap scripts approved in GEN-001.
- **DON'T** import `report` from `ingest`, `cv`, or `analysis`, or import `analysis` from `ingest` or `cv` in the reverse direction of the pipeline.
- **DON'T** import any pipeline package from `shared`.
- **DON'T** store generated reports or extracted frames under `input/`.
- **DON'T** commit large binary outputs under `src/` or `tests/`; use `output/` or pytest `tmp_path` fixtures.
- **DON'T** put technique metric algorithms in `report/` or video extraction logic in `analysis/`.
- **DON'T** use a catch-all `utils.py` at package root; place helpers in the stage package they serve or in `shared/` if truly cross-cutting and dependency-free.
- **DON'T** bypass stage boundaries with dynamic imports (`importlib.import_module("padel_ai_coach.report...")`) from earlier stages to “avoid circular imports”; fix the dependency direction instead.

## Consequences

### Positive

- **Clarity:** Directory names match pipeline language used in ARCH-002 and product discussions.
- **Testability:** Stages run with small fixtures; heavy CV deps load only in `tests/cv/`.
- **Review efficiency:** Reviewers can scope PRs to one package and verify import rules quickly.
- **Evolution:** ARCH-003 and ARCH-004 can expand module trees within fixed roots without reorganizing the repo.
- **Onboarding:** New contributors learn one pattern: one stage, one package, one test folder.
- **Governance:** Archgate and CI can target globs per stage when rules are enabled later.
- **Stub-friendly delivery:** Empty or minimal stage packages preserve structure while features land incrementally.

### Negative

- **Ceremony:** Small fixes may touch multiple packages when contracts change between stages.
- **Boilerplate:** Each stage needs `__init__.py`, `models.py`, and runner modules before logic exists.
- **Path discipline:** Developers must respect `input/` vs `output/` rather than ad hoc temp folders.
- **Single package:** All stages share one version line until a future split into multiple distributions.

### Risks

- **Risk: `shared/` becomes a junk drawer.**  
  **Mitigation:** Require shared modules to be dependency-free of pipeline packages; reject PRs that add business logic to `shared/` without architect approval; prefer stage-local `models.py` for stage-specific types.

- **Risk: CLI grows into a god module.**  
  **Mitigation:** Enforce thin CLI in review; add an optional `orchestration/` module in a future ADR if multi-command workflows need shared scheduling—until then, only `cli/` composes runners.

- **Risk: Intermediate artifacts clutter `output/` without cleanup.**  
  **Mitigation:** ARCH-002 will define retention and subpaths (`output/ingest/`, etc.); CLI documents `--clean` behavior in GEN-001 tooling ADR.

- **Risk: Tests drift from package layout.**  
  **Mitigation:** CI fails if a new `src/padel_ai_coach/<pkg>/` lacks a matching `tests/<pkg>/` directory once the package contains non-empty modules (enforced manually until automated rules exist).

## Compliance and Enforcement

### Automated enforcement

- `archgate check` (when companion rules are added) **SHOULD** verify that files under `src/padel_ai_coach/ingest/` do not import `padel_ai_coach.report`, `padel_ai_coach.analysis` (except via contracts moved to shared in approved cases), or `padel_ai_coach.cv`.
- Future `ARCH-001-code-organization.rules.ts` may grep for forbidden import strings and require `tests/<stage>/` when `src/padel_ai_coach/<stage>/` contains `*.py` other than `__init__.py`.
- `.gitignore` **MUST** exclude `input/**` and `output/**` binary content except `.gitkeep` (documented in GEN-001 or project README).

### Manual enforcement (code review)

Reviewers **MUST** verify:

1. New code sits in the correct pipeline package per the stage responsibility table.
2. Import statements respect `ingest` → `cv` → `analysis` → `report` and `shared` has no pipeline imports.
3. CLI changes only orchestrate; they do not embed CV, ingest, or report internals.
4. User-visible paths default to `input/` and `output/`.
5. Tests accompany new modules in the mirrored `tests/` tree.

### Templates and scaffolding

Initial project bootstrap **SHOULD** create the full tree (empty `__init__.py` files, `.gitkeep` in `input/` and `output/`) so the first PR already complies. GEN-001 scaffolding **MUST** align `pyproject.toml` package discovery with `src/padel_ai_coach`.

### Exceptions

Exceptions to package placement or import direction **MUST** be approved by the lead architect, documented in this ADR’s **Approved Exceptions** subsection (when used), or captured in a new ADR that explicitly supersedes the relevant bullet.

## References

- [GEN-001: Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [ARCH-002: Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md)
- [ARCH-003: Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)
- [ARCH-004: Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [Python Packaging — src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)
- [PEP 420 – Implicit Namespace Packages](https://peps.python.org/pep-0420/) (not used; explicit `padel_ai_coach` package preferred for clarity)
