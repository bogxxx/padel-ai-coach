---
id: ARCH-005
title: Player Detection and Interactive Re-Identification
domain: architecture
rules: false
---

## Context

The first implementation of player identification (see [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md)) relied on a single appearance cue — an HSV "blue/navy shirt" mask plus track continuity. On real user footage this approach failed to identify the coached player, and the failure was confirmed both visually and by the Stage S3 confidence gates (mean player-id confidence ≈ 0.05, ambiguous-frame ratio ≈ 0.96 across three clips). The rebuilt S3 (ROI masking, geometry filters, pose validation, per-video reset, honest gating) correctly *refuses* to proceed on this footage, but it cannot *positively* identify the player. Root causes are inherent to the source material:

1. **Multiple players in similar dark/navy shirts** — color alone cannot separate the coached player from opponents and partner.
2. **Life-size player posters** printed on the glass walls — large blue/white human figures that fixed-color masking and even pose models treat as people.
3. **Phone framing** — clips open pointed at the floor or the user's racket; footage is frequently shot **through fence mesh**; the coached player appears at wildly different scales (a foot close-up in one clip, a distant figure in another).
4. **No stable seed** — because clips do not open on the player, a "seed bounding box at frame 0" is meaningless.

A purely automatic appearance heuristic is therefore insufficient and, worse, *dishonest* if forced. The coached player's identity is ground truth that only the user holds. The product needs a perception layer that (a) detects **people as people** (not posters, not court), (b) maintains **stable per-person identities** across a clip, and (c) lets the user **pick themselves once** from a small visual gallery, after which the system propagates that identity through every frame of the clip.

**Alternatives considered:**

| Option | Evaluation |
|--------|------------|
| **Keep HSV appearance tracking only** | Already shown to fail on real footage (multi-navy, posters, scale changes). Rejected as a primary identifier. |
| **YOLO / torch-based detector + deep Re-ID embeddings** | Most accurate for crowded multi-person scenes, but adds a heavy `torch` dependency (~GBs), GPU pressure, and CI weight that conflicts with the CPU-first, consumer-hardware stance of [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md). Deferred as a future opt-in backend behind a protocol. |
| **Fully automatic re-identification (no user input)** | Impossible to guarantee correctness — the coached player is not distinguishable from the partner/opponents by any automatic signal in this footage. Rejected. |
| **MediaPipe person detection + lightweight appearance Re-ID + interactive gallery pick (chosen)** | Stays within the existing MediaPipe/OpenCV/NumPy stack; detects humans (rejecting posters via motion + pose validation); clusters detections into per-person tracks via IoU + torso-color/appearance similarity; presents a small candidate gallery so the user confirms identity exactly once per clip; honest confidence throughout. |

This ADR **extends** ARCH-003's player-identification mandate. It does **not** change the pose/metrics/technique design, the pipeline staging in [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md), or the [Coaching Report Schema](./ARCH-004-coaching-report-schema.md). Where this ADR and ARCH-003's "appearance-only" identification conflict, **this ADR supersedes** ARCH-003 for player identification.

## Key Definitions

| Term | Definition |
|------|------------|
| **Person detection** | Per-frame localization of human bounding boxes using a MediaPipe-based detector (Object Detector "person" class and/or multi-pose landmarker), independent of shirt color. |
| **Track** | A temporally continuous sequence of detections believed to be the same physical person within one clip, built from IoU overlap and appearance similarity. |
| **Identity / candidate** | A stable track (or merged set of tracks) surfaced to the user as one selectable person in the candidate gallery. |
| **Appearance signature** | A compact, comparable descriptor of a detection's torso region (e.g. normalized HSV color histogram) used to associate detections across frames and re-acquire a person after a gap. |
| **Candidate gallery** | A set of cropped thumbnails — one clear frame per identity per clip — written to disk for the user to inspect and choose from. |
| **Pick** | The user's selection mapping a clip to the identity that is the coached player, expressed as `video_index:identity_id`. |
| **Re-identification (Re-ID)** | Propagating the picked identity across all frames of the clip, including re-acquisition after occlusion or the player leaving frame, using appearance signature + spatial continuity. |
| **Static-figure rejection** | Excluding detections whose bounding box is effectively motionless over a long window (wall posters) from being treated as players. |

## Decision

Player identification for padel-ai-coach **MUST** be performed by a detect → track → user-pick → re-identify pipeline implemented inside `padel_ai_coach/cv/player/` (path per [Code Organization](./ARCH-001-code-organization.md)), replacing appearance-only selection as the primary identifier.

**Detection backend:** A `PersonDetector` protocol **MUST** be defined. The production default **MUST** be MediaPipe-based (Object Detector "person" class and/or multi-pose `PoseLandmarker` with `num_poses > 1`), keeping the CPU-first MediaPipe/OpenCV/NumPy stack of GEN-001. A heavier backend (e.g. YOLO/torch) **MAY** be added later as an alternative implementation behind the same protocol, but **MUST NOT** become a hard dependency without a superseding ADR.

**Poster / non-human rejection:** Detections **MUST** be filtered by (a) bbox geometry (reuse ARCH-003-era filters: oversize cap, aspect, minimum person height, top-band exclusion) and (b) **static-figure rejection** — a detection cluster whose center is effectively motionless over a long window (configurable, default ≥ ~2 s) **MUST NOT** be offered as a candidate identity. Pose validation **MAY** further confirm human-ness but **MUST NOT** be the sole signal (poster figures can pass pose).

**Tracking:** Within a clip, detections **MUST** be associated into tracks using spatial overlap (IoU / center distance) and **appearance signature** similarity. The tracker **MUST** reset between clips (per-video, per ARCH-003). Each track **MUST** carry a stability/quality score.

**Interactive identity selection (mandatory human-in-the-loop):** The system **MUST** generate a **candidate gallery** (one annotated thumbnail per stable identity per clip) and **MUST** stop and require an explicit user **pick** (`--pick "0:ID;1:ID;2:ID"`) before emitting any coached-player track for analysis. The system **MUST NOT** silently auto-select the coached player. A heuristic *suggestion* MAY be highlighted, but the user's pick is authoritative.

**Re-identification:** Given a pick, the system **MUST** propagate the chosen identity across all frames of the clip via appearance signature + spatial continuity, including re-acquisition after gaps, and **MUST** emit per-frame `player_id_confidence ∈ [0,1]` and `visibility_notes` consistent with ARCH-003. Frames where the picked identity cannot be re-acquired **MUST** be marked low-confidence and **MUST NOT** fabricate a box.

**Output & integration:** The stage **MUST** continue to write `player_track.json` in the structure consumed by Stage S4 (tracks with `frame_index`, `video_index`, `timestamp_ms`, `bbox`, `player_id_confidence`, `roi_path`) plus an `identities`/gallery manifest. Confidence gating from ARCH-003 still applies: a run without a valid pick, or with insufficient re-acquired coverage, **MUST** halt unless `--force-continue` is passed.

## Implementation Pattern

### Detector and signature protocols

```python
# padel_ai_coach/cv/player/detector.py
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass(frozen=True)
class PersonDetection:
    bbox: tuple[int, int, int, int]   # x, y, w, h (pixels)
    score: float                      # detector confidence in [0,1]

class PersonDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]: ...

class MediaPipePersonDetector:
    """Default CPU detector (GEN-001 stack). Object Detector 'person' class
    and/or multi-pose landmarker boxes. Model cached under .cache/."""
    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]: ...
```

```python
# padel_ai_coach/cv/player/appearance.py
import cv2
import numpy as np

def torso_signature(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Normalized HSV histogram over the upper-center (torso) region of a detection."""
    x, y, w, h = bbox
    roi = frame_bgr[y + h // 6 : y + h // 2, x + w // 4 : x + 3 * w // 4]
    if roi.size == 0:
        return np.zeros(48, dtype=np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 3], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)

def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.reshape(16, 3), b.reshape(16, 3), cv2.HISTCMP_CORREL))
```

### Track association and identity clustering

```python
# padel_ai_coach/cv/player/reid.py
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Track:
    identity_id: int
    detections: list  # (frame_index, bbox, signature)
    signature: np.ndarray
    motion_std: float = 0.0          # static-figure rejection signal
    quality: float = 0.0

class MultiPersonTracker:
    """IoU + appearance association, per-video. reset() between clips."""
    def update(self, frame_index: int, detections: list) -> None: ...
    def identities(self) -> list[Track]: ...      # stable, non-static identities
    def reset(self) -> None: ...

def reacquire(picked: Track, detections: list) -> int | None:
    """Return the detection index best matching the picked identity by
    appearance similarity + spatial proximity, or None if no match passes."""
    ...
```

### Gallery and interactive pick

```python
# padel_ai_coach/cv/player/gallery.py
from pathlib import Path

def build_candidate_gallery(stage_dir: Path, identities_by_video: dict[int, list]) -> Path:
    """Write preview_frames/gallery/video_NN/identity_KK.jpg — one clear,
    annotated thumbnail per identity. Returns the gallery manifest path."""
    ...

# CLI contract (cli/main.py):
#   padel-coach run ... --to-stage s3-identify-player        # produces gallery, then HALTS
#   padel-coach run ... --pick "0:2;1:5;2:1"                 # locks identities, re-IDs, continues
```

### Bad example (violates this ADR)

```python
# BAD: silently auto-pick the "biggest" person as the coached player
identities = tracker.identities()
coached = max(identities, key=lambda t: t.quality)   # no user confirmation
emit_player_track(coached)                            # fabricates ground truth
```

## Do's and Don'ts

**DO** detect people with a `PersonDetector` (MediaPipe default) independent of shirt color; treat appearance only as an association/Re-ID signal, never as the sole identifier.

**DO** reject static figures (wall posters) via long-window motion analysis before offering candidates.

**DO** require an explicit user `--pick` mapping each clip to an identity before emitting a coached-player track for analysis.

**DO** write an inspectable candidate gallery (one annotated thumbnail per identity per clip) and reference its path in halt messages.

**DO** keep the detector behind a protocol so a YOLO/torch backend can be added later without rewiring the stage.

**DO** reset the tracker between clips and emit per-frame `player_id_confidence` and `visibility_notes` per ARCH-003.

**DO** reuse the ARCH-003 geometry filters and confidence gates; halt (unless `--force-continue`) when re-acquired coverage is insufficient.

**DO** gate the re-acquisition spatial jump by *physically-plausible per-sampled-frame motion* (gap-aware): the allowed center displacement MUST scale with the number of sampled-frame steps elapsed since the last accepted box (a tight per-step fraction of the frame diagonal), and MUST stay bounded by an absolute teleport ceiling. A player cannot cross the court between two adjacent sampled frames, so a single-step jump that large MUST be rejected rather than attributed to the same identity.

**DON'T** introduce `torch`/YOLO as a hard dependency, or any cloud detection API, without a superseding ADR (respect GEN-001 CPU-first stack).

**DON'T** auto-select the coached player without a user pick, even if one candidate looks dominant.

**DON'T** offer motionless poster figures, oversized merged blobs, or sub-minimum-height boxes as candidate identities.

**DON'T** fabricate a bounding box on frames where the picked identity cannot be re-acquired — mark them low-confidence instead.

**DON'T** gate re-acquisition jumps with a constant frame-fraction distance that ignores how many sampled frames elapsed — a fixed allowance lets identity hop to a partner/opponent between adjacent frames during occlusion or a missed detection.

**DON'T** place coaching narrative in the player module — it emits structured tracks only (per ARCH-003).

## Consequences

**Positive**

- **Correctness on hard footage:** Detecting humans + one user pick resolves the multi-navy / poster / scale-change failure that defeated appearance-only tracking.
- **Honesty preserved:** The system never guesses identity; it halts for a pick and gates on re-acquired coverage.
- **Stack alignment:** MediaPipe + OpenCV + NumPy only — no torch, CPU-friendly per GEN-001.
- **Evolvable:** `PersonDetector` protocol allows a future YOLO/deep-Re-ID backend without changing the stage contract.
- **Auditable:** The candidate gallery is a concrete artifact the user (and reviewers) can inspect.

**Negative**

- **Human-in-the-loop:** Analysis cannot be fully unattended — each clip needs one pick. This is an intentional accuracy/automation trade-off.
- **Lightweight Re-ID limits:** HSV-histogram appearance is weaker than deep embeddings; similarly dressed players may still be confused after long occlusions, surfacing as low confidence.
- **Detector cost:** Multi-person detection per frame is heavier than a single HSV mask; mitigated by S2 frame sampling and detecting on sampled frames only.

**Risks**

- **Posters detected as people.** *Mitigation:* static-figure rejection + geometry filters + the user pick never selecting a motionless figure.
- **Identity switch after long gap.** *Mitigation:* appearance + spatial re-acquire thresholds; unmatched frames marked low-confidence rather than wrongly attributed.
- **MediaPipe detector availability/version drift.** *Mitigation:* pin versions in the lockfile, cache models under `.cache/`, keep a synthetic offline test path with injected fake detector.

## Compliance and Enforcement

**Automated**

- CI **MUST** run `pytest tests/cv/player/` on changes touching `padel_ai_coach/cv/player/**`; tests **MUST** run offline with an injected fake `PersonDetector` (no model download in unit tests).
- Import direction per ARCH-001: `cv/player` **MUST NOT** import from `report`/coaching layers.
- `archgate check` continues to enforce GEN-001 (dependency manifest, Python version); adding `torch`/YOLO to the manifest as a hard runtime dependency is a violation absent a superseding ADR.

**Manual review checklist**

1. Is the coached player chosen by an explicit user pick (no silent auto-select)?
2. Are posters/static figures and geometry-invalid boxes excluded from candidates?
3. Does the stage emit per-frame `player_id_confidence` and halt on insufficient coverage (unless `--force-continue`)?
4. Is the detector behind `PersonDetector` with a MediaPipe default and no new heavy hard dependency?
5. Is there an offline unit test using a fake detector?

**Exceptions**

Adding a YOLO/torch or cloud detection backend, or making any non-MediaPipe detector the production default, requires a new ADR and lead-architect approval. Feature-branch experiments are permitted but **MUST NOT** merge to `main` without documentation.

## References

- [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [Code Organization](./ARCH-001-code-organization.md)
- [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md)
- [Computer Vision Module Design](./ARCH-003-computer-vision-module-design.md) (superseded for player identification)
- [Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [MediaPipe Object Detector — Google](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector)
- [MediaPipe Pose Landmarker — Google](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [OpenCV Histogram Comparison](https://docs.opencv.org/4.x/d8/dc8/tutorial_histogram_comparison.html)
