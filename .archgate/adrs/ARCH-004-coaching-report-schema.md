---
id: ARCH-004
title: Coaching Report Schema
domain: architecture
rules: true
files:
  - "src/padel_ai_coach/report/**"
  - "src/padel_ai_coach/shared/**"
---

## Context

Padel AI Coach delivers its primary user value as a **coaching report**: a structured document that translates computer-vision and technique analysis into actionable feedback for doubles players at amateur or intermediate level. [ARCH-002](./ARCH-002-video-analysis-pipeline.md) defines stage `S5 — Generate Report`, which consumes per-domain analysis records from `S4` and writes `coaching_report.json` under `runs/<run_id>/s5-generate-report/`. Without a canonical schema, report generation will drift across prompts, templates, and ad-hoc dict assembly—producing inconsistent sections, missing timestamps on key errors, or generic praise that the product spec explicitly forbids.

### Pain points without standardization

1. **Inconsistent report shape** — Consumers cannot rely on field names or section order across builder iterations.
2. **Product spec drift** — Required sections get omitted when there is no machine-verifiable contract.
3. **Unverifiable tone** — Empty praise or unsupported claims slip through without validation hooks.
4. **Broken pipeline handoff** — `S4` records and `S5` report fields diverge, causing silent data loss.
5. **Missing camera disclosure** — Reports omit angle limitations and mislead players.

### Alternatives considered

1. **Free-form Markdown only** — Not machine-validatable; rejected as primary artifact.
2. **YAML coaching report** — Weaker JSON Schema tooling; rejected.
3. **Protobuf / Avro** — Overkill for offline single-report runs; rejected for v1.
4. **Pydantic-only, no JSON Schema** — No portable contract; rejected as sole approach.

### Project-specific motivation

For padel-ai-coach, the product spec mandates a **direct coaching voice**, **doubles padel context**, **amateur/intermediate player level**, and six fixed analysis domains aligned with [ARCH-002](./ARCH-002-video-analysis-pipeline.md) stage `S4` outputs: Ready Position, Footwork, Stroke Technique, Grip, Positioning/Tactics, and Biomechanics/Injury Prevention. Reports MUST surface the top five priority errors with timestamps, explain game impact, and prescribe fix drills. This ADR defines the **canonical JSON schema**, **content rules**, and **validation location** under `src/padel_ai_coach/report/` per [ARCH-001](./ARCH-001-code-organization.md). Algorithm and CV detail remain in [ARCH-003](./ARCH-003-computer-vision-module-design.md).

## Decision

All coaching reports emitted by pipeline stage `S5` **MUST** conform to a single JSON document validated against **`src/padel_ai_coach/report/schema/coaching_report.schema.json`** (JSON Schema draft 2020-12). The validated document **MUST** be written as **`coaching_report.json`** in the active run directory. Companion Pydantic models **MUST** live in **`src/padel_ai_coach/report/models.py`** and MUST validate the same structure at runtime.

### Scope

**Covers:**

- Top-level report sections, field names, types, cardinality, and ordering semantics
- Required metadata: player level, match format, camera sufficiency, generation provenance
- Content rules for tone, evidence binding, and priority ordering of key errors
- Validation entry points and test fixture expectations

**Does not cover:**

- How `S4` computes per-domain metrics ([ARCH-003](./ARCH-003-computer-vision-module-design.md))
- Pipeline orchestration, run manifests, or stage checkpointing ([ARCH-002](./ARCH-002-video-analysis-pipeline.md))
- PDF/HTML rendering, localization, or email delivery formats
- Professional or elite player level schemas (out of scope for v1)

### Mandate

1. **Canonical artifact** — `coaching_report.json` is the sole authoritative coaching output; other formats are exports.
2. **Required sections** — Every report MUST include, at minimum: `metadata`, `diagnosis`, `key_errors`, `monthly_plan`, `training_recommendations`, and `analysis_blocks`.
3. **Key errors** — Exactly one to five items in `key_errors`, strictly ordered by descending priority (`priority_rank` 1 = highest). Each item MUST include `observation` (what is wrong, with timestamp or time range when video evidence exists), `game_impact` (why it breaks doubles play), and `fix_drill`.
4. **Monthly plan** — Three to five entries in `monthly_plan.priority_zones`, each naming a development zone and concrete weekly focus.
5. **Training recommendations** — MUST split guidance into `wall_solo_drills` and `pair_drills` arrays (either MAY be empty only when camera or coverage metadata documents why no drill is applicable).
6. **Analysis blocks** — MUST contain exactly six blocks keyed by domain id: `ready_position`, `footwork`, `stroke_technique`, `grip`, `positioning_tactics`, `biomechanics_injury_prevention`. Each block MUST include `summary`, `observations` (evidence-backed), and `confidence` (`high` | `medium` | `low` | `insufficient_footage`).
7. **Tone and evidence** — Report text MUST be direct and specific. Empty praise, vague encouragement, and claims not tied to `observations` or `key_errors` evidence are forbidden. When camera angle or coverage is inadequate, `metadata.camera_assessment.sufficient_for_analysis` MUST be `false` and affected blocks MUST use `confidence: "insufficient_footage"` with an explicit limitation note.
8. **Player and format context** — `metadata.player_level` MUST be `amateur` or `intermediate`. `metadata.match_format` MUST be `doubles` for v1.

### Integration with related ADRs

| ADR | Relationship |
|-----|----------------|
| [ARCH-001](./ARCH-001-code-organization.md) | Schema, models, builder, and validator reside under `src/padel_ai_coach/report/`. |
| [ARCH-002](./ARCH-002-video-analysis-pipeline.md) | `S5` reads `s4-analyze-technique/*` artifacts and writes validated `coaching_report.json`. |
| [ARCH-003](./ARCH-003-computer-vision-module-design.md) | Domain analyzers supply inputs mapped into `analysis_blocks`; they MUST NOT write final report JSON. |
| [GEN-001](./GEN-001-tech-stack-and-runtime.md) | Validation uses Python 3.11+ and project dependency manifest for JSON Schema library. |

### Capabilities

- **Contract testing** — Fixtures validate against the schema in CI without running full CV.
- **Stable UI/API surface** — Future frontends consume one documented JSON shape.
- **Reviewability** — Reviewers compare reports to schema and tone rules objectively.
- **Traceability** — `metadata.source_run_id` and `metadata.generated_at` link reports to pipeline runs.

## Do's and Don'ts

**DO** validate every `coaching_report.json` with `CoachingReportValidator` in `src/padel_ai_coach/report/validator.py` before stage `S5` marks success.

**DO** keep `coaching_report.schema.json` as source of truth; update `models.py` whenever the schema changes.

**DO** include video time references in `key_errors[].observation.time_range` when frame evidence exists.

**DO** populate `metadata.camera_assessment` and set affected blocks to `confidence: "insufficient_footage"` when angle is inadequate.

**DO** write `key_errors` in priority order with contiguous `priority_rank` starting at 1.

**DO** unit-test schema compliance with golden fixtures under `tests/report/fixtures/`.

**DON'T** emit coaching reports from `ingest`, `cv`, or `analysis` packages.

**DON'T** include fewer than three or more than five `monthly_plan.priority_zones`, or more than five `key_errors`.

**DON'T** use player levels other than `amateur` or `intermediate`, or add domains beyond the six mandated blocks.

**DON'T** publish generic praise without a linked observation, or mark `confidence: "high"` when camera assessment is insufficient.

**DON'T** hand-author divergent field names; use validated models or schema-driven serialization.

## Consequences

### Positive

**Product alignment:** Structure matches the coaching product spec section-for-section.

**Validation:** JSON Schema catches missing sections before users see incomplete reports.

**Testability:** Golden JSON fixtures enable regression tests without video re-processing.

**Interoperability:** Standard JSON supports future Markdown, PDF, or API exports.

**Governance:** Schema file presence is enforceable via archgate rules.

### Negative

**Schema rigidity:** Field changes require schema, model, and fixture updates in lockstep.

**Content rules partially manual:** Tone violations require prompt discipline and human review.

**Version migration:** Schema changes invalidate historical reports unless migrated.

### Risks

**Schema drift from Pydantic models.** **Mitigation:** CI validates fixtures; archgate rule verifies schema file; paired updates in review.

**Over-confident LLM copy.** **Mitigation:** Observations MUST reference `frame_refs` or `time_range`; prompts MUST abstain when evidence is weak.

**False precision on timestamps.** **Mitigation:** Propagate `frame_index.json` timecodes from ARCH-002; include `timestamp_source` in observations.

**Internationalization deferred.** **Mitigation:** v1 uses `language: "en"`; localized variants require a future ADR.

## Compliance and Enforcement

**Automated enforcement:**

- `archgate check` runs rule `coaching-report-schema-exists` verifying the schema file is present.
- CI MUST validate `tests/report/fixtures/*.json` against the schema when report code exists.
- Stage `S5` MUST exit non-zero on validation failure.

**Manual enforcement:** Reviewers verify schema/model/fixture parity, section cardinalities, direct tone, camera limitations, and drill categorization.

**Exceptions:** Relaxing cardinality or adding domains requires lead architect approval and ADR amendment.

## Implementation Pattern

### JSON Schema example

The full schema lives at `src/padel_ai_coach/report/schema/coaching_report.schema.json`. Root contract:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://padel-ai-coach.local/schemas/coaching_report.schema.json",
  "title": "CoachingReport",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "metadata", "diagnosis", "key_errors", "monthly_plan",
    "training_recommendations", "analysis_blocks"
  ],
  "properties": {
    "metadata": {
      "type": "object",
      "required": ["schema_version", "generated_at", "source_run_id",
        "player_level", "match_format", "language", "camera_assessment"],
      "properties": {
        "schema_version": { "const": "1.0.0" },
        "player_level": { "enum": ["amateur", "intermediate"] },
        "match_format": { "enum": ["doubles"] },
        "camera_assessment": {
          "required": ["angle_description", "sufficient_for_analysis"],
          "properties": {
            "sufficient_for_analysis": { "type": "boolean" },
            "limited_domains": { "type": "array" }
          }
        }
      }
    },
    "diagnosis": {
      "required": ["verdict", "technique_level", "stability"],
      "properties": {
        "stability": { "enum": ["unstable", "mixed", "consistent"] }
      }
    },
    "key_errors": {
      "type": "array", "minItems": 1, "maxItems": 5,
      "items": {
        "required": ["priority_rank", "observation", "game_impact", "fix_drill"]
      }
    },
    "monthly_plan": {
      "properties": {
        "priority_zones": { "type": "array", "minItems": 3, "maxItems": 5 }
      }
    },
    "training_recommendations": {
      "required": ["wall_solo_drills", "pair_drills"]
    },
    "analysis_blocks": {
      "required": ["ready_position", "footwork", "stroke_technique", "grip",
        "positioning_tactics", "biomechanics_injury_prevention"]
    }
  },
  "$defs": {
    "analysis_block": {
      "required": ["summary", "observations", "confidence"],
      "properties": {
        "confidence": {
          "enum": ["high", "medium", "low", "insufficient_footage"]
        }
      }
    }
  }
}
```

### Good example — valid report excerpt

```json
{
  "metadata": {
    "schema_version": "1.0.0",
    "generated_at": "2026-06-02T14:30:22Z",
    "source_run_id": "20260602-143022-a1b2c3",
    "player_level": "intermediate",
    "match_format": "doubles",
    "language": "en",
    "camera_assessment": {
      "angle_description": "Baseline corner; rear three-quarters view",
      "sufficient_for_analysis": true,
      "limited_domains": []
    }
  },
  "diagnosis": {
    "verdict": "Solid intermediate rally tolerance; ready position collapses after bandejas.",
    "technique_level": "solid_intermediate",
    "stability": "mixed"
  },
  "key_errors": [{
    "priority_rank": 1,
    "observation": {
      "description": "No split-step before opponent contact.",
      "time_range": { "start": "00:04:12", "end": "00:04:18" }
    },
    "game_impact": "Late first step; partner covers extra court in doubles.",
    "fix_drill": "Wall split-step rhythm: 3×3 min sets."
  }],
  "monthly_plan": {
    "priority_zones": [
      { "zone": "Ready position", "focus": "Split-step timing", "weekly_goal": "3 sessions" },
      { "zone": "Net transitions", "focus": "First step forward", "weekly_goal": "2 pair sessions" },
      { "zone": "Bandeja recovery", "focus": "Reset to base", "weekly_goal": "2 wall sessions" }
    ]
  },
  "training_recommendations": {
    "wall_solo_drills": [{ "name": "Split-step wall rally", "instructions": "..." }],
    "pair_drills": [{ "name": "Feeder net approach", "instructions": "..." }]
  },
  "analysis_blocks": {
    "ready_position": { "summary": "Late preload.", "observations": [{ "text": "Flat feet at 00:04:12" }], "confidence": "high" },
    "footwork": { "summary": "...", "observations": [], "confidence": "medium" },
    "stroke_technique": { "summary": "...", "observations": [], "confidence": "medium" },
    "grip": { "summary": "...", "observations": [], "confidence": "insufficient_footage" },
    "positioning_tactics": { "summary": "...", "observations": [], "confidence": "medium" },
    "biomechanics_injury_prevention": { "summary": "...", "observations": [], "confidence": "low" }
  }
}
```

Remaining four analysis blocks follow the same `analysis_block` shape.

### Bad example

Empty praise (`"Great job overall!"`), zero `key_errors`, incomplete `analysis_blocks`, and `confidence: "high"` without observations — all forbidden.

### Python validation entry point

```python
from pathlib import Path
import json
from jsonschema import Draft202012Validator

from padel_ai_coach.report.models import CoachingReport


def validate_coaching_report(path: Path) -> CoachingReport:
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema_path = Path(__file__).resolve().parent / "schema" / "coaching_report.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(payload)
    return CoachingReport.model_validate(payload)
```

## References

- [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [Code Organization](./ARCH-001-code-organization.md)
- [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md)
- [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)
- [JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12/json-schema-validation)
- [Understanding JSON Schema — enum and required](https://json-schema.org/understanding-json-schema/reference/type)
