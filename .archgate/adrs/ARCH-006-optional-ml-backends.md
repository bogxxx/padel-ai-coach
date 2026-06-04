---
id: ARCH-006
title: Optional ML Backends
domain: architecture
rules: false
---

## Context

The baseline padel-ai-coach stack ([GEN-001](./GEN-001-tech-stack-and-runtime.md)) mandates MediaPipe + OpenCV + NumPy — lightweight, CPU-first, and sufficient for pose estimation and player detection. Two planned capabilities require heavier ML inference that MediaPipe does not cover:

1. **Ball detection and tracking** — TrackNet-style CNNs that locate a small fast-moving ball across consecutive frames. No MediaPipe solution exists; the dominant open-source implementations use PyTorch.
2. **Stroke classification** — While the initial classifier is rule-based (decision tree on pose features), a future temporal model (LSTM/Transformer over pose sequences) would need a tensor framework.
3. **LLM-based coaching narrative** — Structured metrics are sent to an external LLM API to generate natural coaching text. This requires an HTTP client library (e.g. `openai`), not a local ML framework.

[GEN-001](./GEN-001-tech-stack-and-runtime.md) does not prohibit new PyPI dependencies but requires them declared in `pyproject.toml`. [ARCH-005](./ARCH-005-player-detection-and-interactive-reid.md) explicitly states that torch/YOLO "MAY be added later as an alternative implementation behind the same protocol, but MUST NOT become a hard dependency without a superseding ADR." This ADR is that superseding document.

### Alternatives considered

| Option | Evaluation |
|--------|------------|
| **Keep CPU-only, no torch** | Blocks ball tracking entirely; limits future model upgrades. Rejected. |
| **ONNX Runtime only** | Lighter than torch but requires model conversion; TrackNet community weights are PyTorch-native. Accepted as a secondary option. |
| **torch as hard dependency** | Adds ~2 GB to install, breaks lightweight CI, penalizes users who only need pose analysis. Rejected as hard dep. |
| **torch + onnxruntime as optional extras (chosen)** | Users who want ball tracking install `[ml]`; baseline pipeline works without it; CI can test both paths. |

## Decision

PyTorch, ONNX Runtime, and LLM client libraries **MAY** be used in padel-ai-coach as **optional dependencies** declared under `[project.optional-dependencies]` extras in `pyproject.toml`. They **MUST NOT** appear in the base `[project.dependencies]` list.

### Scope

**Covers:** Policy for torch, torchvision, onnxruntime, and LLM API client libraries (openai, anthropic, etc.) as optional runtime dependencies; model weight management; graceful degradation.

**Does not cover:** Specific model architectures, training pipelines, or cloud API data-handling policies (future ADRs as needed).

### Mandate

1. **Core ML dependencies** — `torch` and `torchvision` are **core dependencies** declared in `[project.dependencies]` because ball detection (TrackNet) is a primary pipeline feature. `onnxruntime` remains optional under `[project.optional-dependencies.ml]`. LLM client libraries **MUST** be declared under `[project.optional-dependencies.llm]`.

2. **Graceful degradation** — Every module that imports torch, onnxruntime, or LLM clients **MUST** guard the import with `try/except ImportError` and degrade gracefully. When the optional dependency is absent, the feature **MUST** either skip silently (setting metrics to `confidence: "insufficient_footage"` or equivalent) or log a one-line info message. It **MUST NOT** crash the pipeline.

3. **Protocol-first design** — ML-powered components (ball detector, stroke classifier, LLM builder) **MUST** implement a protocol/ABC defined in the same subpackage. The protocol **MUST** have at least one non-ML fallback (stub, rule-based, or skip). This preserves testability and allows swapping backends.

4. **Model weight management** — Pretrained model weights **MUST** be cached under `.cache/models/` at the repository root. This directory **MUST** be gitignored. Download **MUST** happen lazily on first use, not at import time. The download URL and expected SHA-256 hash **MUST** be documented in the module that uses the model.

5. **GPU-first default** — When a CUDA-capable GPU is available, inference **MUST** default to GPU (`torch.device("cuda")`) for maximum throughput. The pipeline **MUST** fall back to CPU automatically when no GPU is detected. No CLI flag is required — device selection is automatic via `torch.cuda.is_available()`.

6. **Test isolation** — Unit tests for ML-dependent modules **MUST** run without torch/onnxruntime installed by using injected fakes or mocks behind the protocol. Integration tests that require torch **MUST** be marked with `@pytest.mark.requires_ml` and skipped when the extra is not installed.

7. **LLM API policy** — LLM calls **MUST** send only structured metric data (JSON), never raw video frames or images. API keys **MUST** be read from environment variables, never hardcoded. LLM output **MUST** be validated against the coaching report schema before acceptance. If validation fails after one retry, the pipeline **MUST** fall back to the rule-based builder.

### Integration with related ADRs

| ADR | Relationship |
|-----|-------------|
| [GEN-001](./GEN-001-tech-stack-and-runtime.md) | This ADR extends GEN-001's dependency policy to allow optional ML extras. Base dependencies remain unchanged. |
| [ARCH-003](./ARCH-003-computer-vision-module-design.md) | Ball detection and stroke classification modules live under `cv/ball/` and `cv/techniques/` per ARCH-003's submodule structure. |
| [ARCH-005](./ARCH-005-player-detection-and-interactive-reid.md) | This ADR fulfills ARCH-005's provision for "a heavier backend added later behind the same protocol." |
| [ARCH-004](./ARCH-004-coaching-report-schema.md) | LLM-generated reports MUST validate against the ARCH-004 schema. |

## Do's and Don'ts

### Do

- **DO** declare torch/torchvision in `[project.dependencies]` and LLM clients under `[project.optional-dependencies.llm]`.
- **DO** guard every `import torch` / `import onnxruntime` / `import openai` with `try/except ImportError`.
- **DO** provide a non-ML fallback for every ML-powered feature (skip, stub, or rule-based).
- **DO** cache model weights under `.cache/models/` with lazy download and SHA-256 verification.
- **DO** default to GPU inference when CUDA is available; fall back to CPU automatically.
- **DO** mark integration tests requiring ML extras with `@pytest.mark.requires_ml`.
- **DO** validate all LLM output against the ARCH-004 schema before accepting it.
- **DO** read API keys from environment variables only.

### Don't

- **DON'T** add LLM clients or onnxruntime to base `[project.dependencies]` — keep them as optional extras.
- **DON'T** let a missing optional dependency crash the pipeline — degrade gracefully.
- **DON'T** download model weights at module import time — defer to first inference call.
- **DON'T** commit model weights to the repository.
- **DON'T** send video frames or images to LLM APIs — only structured metric JSON.
- **DON'T** hardcode API keys or model download URLs in source code without SHA-256 verification.
- **DON'T** crash when no GPU is available — always fall back to CPU gracefully.

## Consequences

### Positive

- **Unblocks ball tracking and future ML features** without breaking the lightweight baseline.
- **Install size stays small** for users who only need pose analysis.
- **CI stays fast** — ML integration tests are opt-in.
- **Protocol design** ensures testability and backend swappability.

### Negative

- **Two install paths** — users must know to `pip install -e ".[ml]"` for full features.
- **Conditional imports** add code complexity and branching.
- **Model weight downloads** require internet on first run.

### Risks

- **Torch version conflicts with MediaPipe.** Mitigation: pin compatible version ranges in extras; test in CI.
- **Model weights become unavailable.** Mitigation: document mirror URLs; SHA-256 verification catches corruption.
- **LLM API costs.** Mitigation: LLM is opt-in via CLI flag; rule-based builder is always available.

## Compliance and Enforcement

### Automated enforcement

- Future `archgate check` rule MAY verify that torch/onnxruntime/openai do not appear in base `[project.dependencies]`.
- CI SHOULD run tests both with and without `[ml]` and `[llm]` extras to verify graceful degradation.

### Manual enforcement

Reviewers MUST verify:
1. New ML imports are guarded with `try/except ImportError`.
2. A non-ML fallback exists for every ML-powered feature.
3. Model weights are not committed to the repository.
4. LLM output is schema-validated before use.

### Exceptions

Adding a new optional ML framework beyond torch/onnxruntime (e.g., TensorFlow, JAX) requires an amendment to this ADR.

## References

- [GEN-001: Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [ARCH-003: Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)
- [ARCH-005: Player Detection and Interactive Re-Identification](./ARCH-005-player-detection-and-interactive-reid.md)
- [ARCH-004: Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications](https://arxiv.org/abs/1907.03698)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
