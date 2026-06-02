---
id: GEN-001
title: Tech Stack and Runtime
domain: general
rules: true
---

## Context

padel-ai-coach is a greenfield project that analyzes amateur and intermediate padel match videos and produces structured FEP-level coaching reports (diagnosis, top-five errors, monthly plan, and drills). The system must decode long-form video, run pose estimation and computer-vision pipelines, and emit typed structured output. Without an explicit stack decision, contributors may mix runtimes (Node, Python, or hybrid), choose incompatible CV libraries, or pin ad-hoc Python versions that break MediaPipe and OpenCV wheels on Windows.

Pain points if the stack is left implicit:

1. **Fragmented tooling** — Mixed package managers and runtimes make local setup and CI reproduction unreliable.
2. **CV library mismatch** — Pose estimation, video I/O, and numerical code belong in one ecosystem; splitting across languages adds serialization overhead and debugging cost.
3. **Windows friction** — The primary development platform is Windows; binary wheels and path handling differ from Linux/macOS and must be chosen deliberately.
4. **Unpinned Python** — Libraries such as MediaPipe and OpenCV publish version-specific wheels; running on Python 3.9 or 3.10 causes install failures or subtle ABI bugs.

Alternatives considered:

- **Node.js / TypeScript:** Strong for CLI and report templating, but the CV/ML ecosystem (OpenCV bindings, MediaPipe, NumPy) is weaker and less mature than Python for offline video analysis. Would require subprocess bridges or WASM ports for core work.
- **Rust:** Excellent performance and safety, but steep ramp-up for a solo or small team, fewer off-the-shelf pose-estimation bindings, and slower iteration on coaching-report prototypes.
- **Julia:** Good for numerical work, but smaller hiring pool, fewer maintained pose-estimation packages, and less Archgate/CI tooling familiarity.
- **Python 3.11+:** Native home for OpenCV, MediaPipe, NumPy, and pytest; `uv` or `pip` handle reproducible installs; aligns with how [ARCH-002](./ARCH-002-video-analysis-pipeline.md) and [ARCH-003](./ARCH-003-computer-vision-module-design.md) will be implemented.

For padel-ai-coach, Python is the only option that keeps video I/O, pose estimation, report generation, and automated tests in one language while remaining productive on Windows. This ADR establishes the runtime and core libraries; [ARCH-001](./ARCH-001-code-organization.md) governs layout, and [ARCH-004](./ARCH-004-coaching-report-schema.md) governs output shape.

## Decision

All application code, computer-vision pipelines, CLI entry points, and tests **MUST** be implemented in **Python 3.11 or newer**.

**Scope:** This ADR covers language version, dependency management, primary CV/ML libraries, test runner, and local development platform. It does **not** cover module layout ([ARCH-001](./ARCH-001-code-organization.md)), pipeline stages ([ARCH-002](./ARCH-002-video-analysis-pipeline.md)), CV abstractions ([ARCH-003](./ARCH-003-computer-vision-module-design.md)), or report JSON schema ([ARCH-004](./ARCH-004-coaching-report-schema.md)).

**Dependency management:** The project **MUST** declare dependencies in **`pyproject.toml`** (PEP 621). A standalone `requirements.txt` is permitted only as a lock or export artifact generated from `pyproject.toml`, not as the sole source of truth.

**Package manager:** **`uv`** is the preferred tool for creating the virtual environment, installing dependencies, and running scripts (`uv sync`, `uv run`, `uv add`). **`pip`** inside a project-local `.venv` is an acceptable fallback when `uv` is unavailable.

**Core libraries (mandated categories):**

| Category | Library | Role |
|----------|---------|------|
| Video I/O | **OpenCV** (`opencv-python` or `opencv-python-headless`) | Frame decode, resize, color conversion |
| Pose estimation | **MediaPipe** (`mediapipe`) | Body/pose landmarks for stroke analysis |
| Numerics | **NumPy** | Array operations shared across CV modules |
| Testing | **pytest** | Unit and integration tests |
| CLI (when needed) | **typer** or **click** | Typed command-line interface |

**Development platform:** Local development **MUST** target **Windows 10/11**. CI **SHOULD** include a Windows job; Linux CI is permitted for headless pipeline tests using `opencv-python-headless`.

**Python version declaration:** `pyproject.toml` **MUST** include `requires-python = ">=3.11"` under `[project]`. A `.python-version` file **MAY** mirror the same constraint for `uv`/`pyenv` users.

## Do's and Don'ts

### Do

- **DO** pin the project to Python 3.11+ via `requires-python = ">=3.11"` in `pyproject.toml`.
- **DO** use `uv init` / `uv sync` (or `python -m venv .venv` + `pip install -e ".[dev]"`) for reproducible environments.
- **DO** install OpenCV and MediaPipe from PyPI using version pins recorded in `pyproject.toml`.
- **DO** run tests with `uv run pytest` or `pytest` inside the activated `.venv`.
- **DO** use `opencv-python` on Windows dev machines and `opencv-python-headless` in CI/containers where no GUI is needed.
- **DO** keep input videos under `input/` and treat that directory as gitignored runtime data.
- **DO** document any new runtime dependency in `pyproject.toml` before importing it in source.

### Don't

- **DON'T** introduce Node.js, Rust, or other runtimes for core video analysis without a superseding ADR.
- **DON'T** rely on a bare `requirements.txt` as the only dependency manifest.
- **DON'T** target Python 3.10 or below — MediaPipe and project typing assume 3.11+.
- **DON'T** commit virtual environments (`.venv/`, `env/`) or downloaded model weights without explicit ADR approval.
- **DON'T** use conda as the primary package manager; it conflicts with PEP 621 and Archgate check expectations.
- **DON'T** assume Linux-only path or shell conventions in scripts intended for local Windows development.

## Consequences

### Positive

- **Ecosystem fit:** OpenCV, MediaPipe, and NumPy are battle-tested for offline sports video analysis.
- **Single language:** Pipeline, CV modules, and report builders share types and test fixtures without FFI overhead.
- **Reproducibility:** `pyproject.toml` + `uv` gives lockfile-style installs and fast CI caching.
- **Windows alignment:** PyPI wheels for OpenCV and MediaPipe support Windows amd64 out of the box.
- **Test maturity:** pytest fixtures map cleanly to sample frames and golden report files.
- **Archgate enforcement:** Companion rules verify manifest and Python version before merge.

### Negative

- **GIL-bound CPU work:** Pure Python loops are slow; hot paths must delegate to NumPy/OpenCV native code.
- **Heavy dependencies:** OpenCV and MediaPipe increase install size and CI cache requirements.
- **MediaPipe API churn:** Google occasionally deprecates solutions; pins must be reviewed on upgrade.

### Risks

- **Wheel availability on new Python releases.** **Mitigation:** Stay on 3.11 or 3.12 until both OpenCV and MediaPipe publish wheels; bump `requires-python` only after verification.
- **GPU/CUDA optional paths.** **Mitigation:** Default to CPU inference; document GPU as an optional ADR if latency becomes a bottleneck.
- **Mixed OpenCV packages.** **Mitigation:** Enforce one OpenCV distribution per environment in code review; never install both `opencv-python` and `opencv-python-headless`.

## Compliance and Enforcement

**Automated:** `archgate check` runs companion rules in `GEN-001-tech-stack-and-runtime.rules.ts`:

- `dependency-manifest-exists` — fails if neither `pyproject.toml` nor `requirements.txt` is present.
- `python-version-declared` — fails if `requires-python` is missing or below 3.11; warns if only `requirements.txt` exists without a version pin.

**Manual (code review):**

- Verify new dependencies are added to `pyproject.toml`, not installed ad hoc.
- Confirm sample commands in PR descriptions use `uv run` or `.venv` activation.
- Reject imports from undeclared packages.

**Scaffolding:** Initial project bootstrap **MUST** run `uv init` (or equivalent) before the first application module lands on main.

**Exceptions:** A different runtime or dependency manager requires a new ADR approved by the project owner and an update to this ADR's rules file.

## References

- [Code Organization](./ARCH-001-code-organization.md)
- [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md)
- [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)
- [Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [PEP 621 — Storing project metadata in pyproject.toml](https://peps.python.org/pep-0621/)
- [uv documentation](https://docs.astral.sh/uv/)
- [OpenCV Python bindings](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker)
- [pytest documentation](https://docs.pytest.org/)
