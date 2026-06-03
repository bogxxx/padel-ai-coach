---
id: ARCH-003
title: Computer Vision Module Design
domain: architecture
rules: false
---

## Context

Padel AI Coach turns match and practice footage into structured coaching feedback. The computer vision (CV) module is the perception layer: it must locate the coached player, estimate body pose over time, classify strokes and court situations, and derive biomechanical metrics that downstream coaching logic and reports consume (see [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md) and [Coaching Report Schema](./ARCH-004-coaching-report-schema.md)).

Without a dedicated CV design, analysis code tends to mix frame I/O, model inference, heuristics, and report formatting in one script. That produces:

1. **Unstable player focus** — The coached athlete is identified by a user cue (e.g. blue shirt) but multiple players may match; tracking drifts after occlusions or camera pans.
2. **Overconfident coaching** — Models infer grip, contact height, or glass-defense quality from pixels that do not support those claims (wrong angle, motion blur, partial occlusion).
3. **Technique sprawl** — Padel-specific shots (globo, bandeja, vibora, remate, bajada) are lumped into generic “overhead” or “volley” labels, losing coaching value.
4. **Pipeline fragility** — Static tripod footage behaves differently from handheld phone video; one-size preprocessing breaks pose stability.

**Alternatives considered:**

| Option | Evaluation |
|--------|------------|
| **End-to-end action recognition (e.g. VideoMAE, SlowFast)** | Strong on coarse action classes but weak on explainable joint angles, grip, and “not visible” semantics; heavy GPU and retraining cost for padel-specific taxonomy. |
| **Commercial sport-analytics APIs** | Fast to integrate but opaque models, recurring cost, and limited padel stroke vocabulary; hard to align with [Coaching Report Schema](./ARCH-004-coaching-report-schema.md). |
| **Manual keypoint annotation tools** | High label quality for training but not scalable for user-uploaded videos in a coaching product. |
| **Pose estimation + rule/ML hybrid (chosen)** | MediaPipe Pose (or equivalent) gives 2D/3D landmarks per frame; padel-specific classifiers and metric calculators sit in small, testable units under [Code Organization](./ARCH-001-code-organization.md), with explicit visibility gates. |

For **padel-ai-coach**, the coached player is not always the largest or closest figure on court. Users specify appearance cues (e.g. blue shirt). The module MUST treat identification as probabilistic, maintain temporal continuity, and emit `confidence` and `visibility` metadata on every derived metric. The runtime stack is Python with OpenCV and scientific Python per [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md); GPU acceleration is optional, not required for baseline operation.

This ADR covers the **cv package layout**, pose pipeline, player tracking, technique analyzers, metric extraction, and visibility policy. It does **not** define HTTP APIs, job orchestration (see ARCH-002), or final JSON report fields (see ARCH-004).

## Key Definitions

| Term | Definition |
|------|------------|
| **Coached player** | The athlete under analysis, selected via user-provided appearance cues (e.g. shirt color) and tracked across frames. |
| **Ready position** | Athletic stance before the opponent strikes: knees flexed, weight balanced, racket prepared in front of the body. |
| **Split step** | Small hop landing on both feet as the opponent contacts the ball, timed to enable first-step reaction. |
| **Unit turn** | Shoulder/hip rotation loading the stroke before forward swing; measured relative to net and baseline. |
| **Racket prep** | Backswing phase where racket head rises and elbow loads prior to forward swing. |
| **Contact point** | Estimated ball–racket intersection region; often inferred from arm extension peak and timing, not direct ball detect in v1. |
| **Follow-through** | Post-contact racket path including finish height and deceleration. |
| **Forehand / backhand** | Groundstrokes classified by dominant side, grip proxy, and shoulder orientation relative to camera. |
| **Volley** | Ball struck before bounce at the net; includes block and punch volleys. |
| **Globo** | Defensive high lob off the back glass or deep court to reset the point. |
| **Bandeja** | Controlled overhead tray shot with slice, typically defensive at the net. |
| **Vibora** | Aggressive snake-shot overhead with sidespin, often off the glass. |
| **Remate** | Finishing smash, typically aggressive and downward. |
| **Glass play** | Shots involving back/side glass: **bajada** (ball dropping off glass then attacked downward) and **defense** (controlled return after glass rebound). |
| **Footwork pattern** | Steps between shots: recovery, crossover, shuffle, and lunge toward ball. |
| **Landmark visibility** | Fraction of key joints (shoulders, elbows, wrists, hips, knees) with MediaPipe visibility above threshold in the frame. |
| **Metric confidence** | Scalar in `[0, 1]` combining landmark visibility, tracking stability, and classifier probability. |

## Decision

All computer vision logic for padel-ai-coach **MUST** live in a dedicated Python package `padel_ai_coach/cv/` (exact path per [Code Organization](./ARCH-001-code-organization.md)), subdivided into:

| Submodule | Responsibility |
|-----------|----------------|
| `io` | Frame decoding, resize, color space, optional stabilization hooks |
| `player` | Appearance-based detection, multi-player disambiguation, track IDs |
| `pose` | MediaPipe Pose (or compatible) wrapper, landmark smoothing, camera-motion compensation flags |
| `techniques` | Stroke and situation classifiers (ready, split step, footwork, groundstrokes, volleys, overheads, glass play) |
| `metrics` | Biomechanical derivations: racket prep, unit turn, contact proxy, follow-through, grip heuristic |
| `schemas` | Typed dataclasses / Pydantic models for CV outputs consumed by ARCH-002 and ARCH-004 |

**Mandate:** The CV module exposes a **single orchestrated entry** `VisionAnalyzer.analyze(clip_context) -> VisionResult` that returns time-series events and per-stroke metrics with mandatory `confidence`, `visibility_notes`, and `missing_angles` fields. Internal steps MUST NOT write coaching narrative text; they emit structured observations only.

**Pose estimation:** **MediaPipe Pose** (BlazePose) is the default landmark provider. Alternatives (e.g. MMPose, MoveNet) MAY be added behind `PoseEstimator` protocol implementations, but production defaults MUST remain MediaPipe until a separate ADR supersedes this choice.

**Player identification:** Primary cue is user-supplied appearance (e.g. HSV range for “blue shirt”). When multiple candidates match, the module MUST score candidates by track continuity, court-side prior (if calibrated), and largest visible torso ROI; ambiguous frames MUST set `player_id_confidence < 0.7` and propagate uncertainty to all metrics.

**Camera modes:** Configuration flag `camera_mode: static | handheld`. Handheld mode MUST enable temporal smoothing (e.g. One Euro filter on landmarks) and optional lightweight optical-flow stabilization; static mode MAY skip stabilization for performance.

**Visibility policy:** A metric or technique label MUST NOT be emitted unless `landmark_visibility >= 0.6` for the joints required by that metric (documented per metric). Otherwise the module MUST emit `status: "insufficient_visibility"` with `missing_angles` describing what was blocked (e.g. `"back to camera — grip not estimable"`).

**Technique taxonomy:** Classifiers MUST use the padel vocabulary in Key Definitions. Generic labels (`"overhead"`) are allowed only as parent categories with required `technique_subtype` when confidence exceeds threshold.

**Integration:** `VisionResult` is passed unchanged in structure to the pipeline stage defined in ARCH-002; field names MUST align with ARCH-004 report sections where applicable.

## Implementation Pattern

### Package layout and protocols

```python
# padel_ai_coach/cv/__init__.py
from padel_ai_coach.cv.analyzer import CvAnalyzer, ClipContext, CvResult

__all__ = ["VisionAnalyzer", "ClipContext", "VisionResult"]
```

```python
# padel_ai_coach/cv/pose/estimator.py
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass(frozen=True)
class PoseFrame:
    timestamp_ms: float
    landmarks: np.ndarray  # shape (33, 4) -> x, y, z, visibility
    world_landmarks: np.ndarray | None

class PoseEstimator(Protocol):
    def process(self, frame_bgr: np.ndarray) -> PoseFrame: ...

class MediaPipePoseEstimator:
    """Default BlazePose wrapper; GEN-001 stack."""

    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5):
        import mediapipe as mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray) -> PoseFrame:
        import mediapipe as mp
        import time
        rgb = frame_bgr[:, :, ::-1]
        res = self._pose.process(rgb)
        if not res.pose_landmarks:
            return PoseFrame(time.time() * 1000, np.zeros((33, 4)), None)
        lm = res.pose_landmarks.landmark
        arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm])
        world = None
        if res.pose_world_landmarks:
            w = res.pose_world_landmarks.landmark
            world = np.array([[p.x, p.y, p.z, p.visibility] for p in w])
        return PoseFrame(time.time() * 1000, arr, world)
```

### Player tracking with appearance disambiguation

```python
# padel_ai_coach/cv/player/tracker.py
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class PlayerCue:
    shirt_hsv_low: tuple[int, int, int]   # e.g. blue shirt
    shirt_hsv_high: tuple[int, int, int]

@dataclass
class PlayerTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float

class AppearancePlayerTracker:
    """Tracks coached player; disambiguates multiple blue-shirt detections."""

    def __init__(self, cue: PlayerCue):
        self._cue = cue
        self._prev_center: tuple[float, float] | None = None

    def _mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lo = np.array(self._cue.shirt_hsv_low, dtype=np.uint8)
        hi = np.array(self._cue.shirt_hsv_high, dtype=np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def update(self, frame_bgr: np.ndarray) -> PlayerTrack | None:
        mask = self._mask(frame_bgr)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 800]
        if not boxes:
            return None
        if len(boxes) == 1 or self._prev_center is None:
            bbox = max(boxes, key=lambda b: b[2] * b[3])
            conf = 0.85 if len(boxes) == 1 else 0.65
        else:
            def dist(b):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                return (cx - self._prev_center[0]) ** 2 + (cy - self._prev_center[1]) ** 2
            bbox = min(boxes, key=dist)
            conf = 0.75  # ambiguous multi-match — downstream must treat as soft
        cx = bbox[0] + bbox[2] / 2
        cy = bbox[1] + bbox[3] / 2
        self._prev_center = (cx, cy)
        return PlayerTrack(track_id=1, bbox=bbox, confidence=conf)
```

### Visibility-gated metric example

```python
# padel_ai_coach/cv/metrics/contact_point.py
from dataclasses import dataclass
from enum import Enum
import numpy as np

class MetricStatus(Enum):
    OK = "ok"
    INSUFFICIENT_VISIBILITY = "insufficient_visibility"

REQUIRED_JOINTS = {
    "right_shoulder": 12,
    "right_elbow": 14,
    "right_wrist": 16,
    "left_shoulder": 11,
    "left_elbow": 13,
    "left_wrist": 15,
}

@dataclass
class ContactPointMetric:
    status: MetricStatus
    height_proxy: float | None  # normalized image y
    confidence: float
    missing_angles: list[str]

def estimate_contact_point(landmarks: np.ndarray, dominant_side: str) -> ContactPointMetric:
    missing = []
    vis = []
    for name, idx in REQUIRED_JOINTS.items():
        v = landmarks[idx, 3]
        vis.append(v)
        if v < 0.6:
            missing.append(f"low visibility: {name}")
    if np.mean(vis) < 0.6:
        return ContactPointMetric(
            status=MetricStatus.INSUFFICIENT_VISIBILITY,
            height_proxy=None,
            confidence=float(np.mean(vis)),
            missing_angles=missing or ["torso not visible"],
        )
    wrist_idx = 16 if dominant_side == "right" else 15
    y = float(landmarks[wrist_idx, 1])
    return ContactPointMetric(
        status=MetricStatus.OK,
        height_proxy=y,
        confidence=float(np.mean(vis)),
        missing_angles=[],
    )
```

### Technique classifier hook and orchestrator

```python
# padel_ai_coach/cv/techniques/base.py
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass
class TechniqueEvent:
    technique: str  # e.g. "bandeja", "split_step", "bajada"
    start_ms: float
    end_ms: float
    confidence: float
    parent_category: str | None  # e.g. "overhead"

class TechniqueDetector(Protocol):
    def detect(self, pose_series: list[np.ndarray], timestamps_ms: list[float]) -> list[TechniqueEvent]: ...

# padel_ai_coach/cv/analyzer.py
from dataclasses import dataclass, field

@dataclass
class ClipContext:
    video_path: str
    player_cue: PlayerCue
    camera_mode: str  # "static" | "handheld"
    dominant_hand: str  # "left" | "right"

@dataclass
class VisionResult:
    events: list[TechniqueEvent] = field(default_factory=list)
    metrics_by_event: dict[str, list] = field(default_factory=dict)
    visibility_notes: list[str] = field(default_factory=list)
    player_id_confidence: float = 0.0

class VisionAnalyzer:
    def __init__(
        self,
        pose: MediaPipePoseEstimator,
        tracker: AppearancePlayerTracker,
        detectors: list[TechniqueDetector],
    ):
        self._pose = pose
        self._tracker = tracker
        self._detectors = detectors

    def analyze(self, ctx: ClipContext) -> VisionResult:
        import cv2
        cap = cv2.VideoCapture(ctx.video_path)
        poses, times = [], []
        result = VisionResult()
        track = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            track = self._tracker.update(frame)
            if track and track.confidence < 0.7:
                result.visibility_notes.append("multiple appearance matches; player lock soft")
            roi = self._crop(frame, track.bbox if track else None)
            pf = self._pose.process(roi)
            poses.append(pf.landmarks)
            times.append(pf.timestamp_ms)
        cap.release()
        result.player_id_confidence = track.confidence if track else 0.0
        for det in self._detectors:
            result.events.extend(det.detect(poses, times))
        return result

    def _crop(self, frame, bbox):
        if bbox is None:
            return frame
        x, y, w, h = bbox
        return frame[y : y + h, x : x + w]
```

### Bad example (violates separation and visibility policy)

```python
# BAD: monolithic script — do not implement
def analyze_video(path):
    pose = mediapipe.solutions.pose.Pose()
    cap = cv2.VideoCapture(path)
    report = {"grip": "continental", "bandeja": "excellent"}  # no confidence
    while cap.read()[0]:
        res = pose.process(cap.read()[1])
        if res.pose_landmarks:
            report["grip"] = guess_grip(res)  # emits even when wrists occluded
    return json.dumps(report)  # mixes CV with coaching copy
```

## Do's and Don'ts

**DO** implement each technique family (footwork, groundstroke, volley, overhead/glass) as a separate `TechniqueDetector` class registered in `VisionAnalyzer`.

**DO** crop or mask frames to the coached player ROI before pose inference when tracking confidence is ≥ 0.7.

**DO** record `camera_mode` on `ClipContext` and apply stronger temporal smoothing when `handheld`.

**DO** attach `confidence`, `status`, and `missing_angles` to every metric dataclass before serialization.

**DO** use OpenCV (`cv2`) for decode, resize, color conversion, and morphology on appearance masks per GEN-001.

**DO** take explicit control of frame orientation in `cv/io`: disable OpenCV's implicit auto-orientation (`cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)`) and decide the rotation deterministically from the RAW pixel dimensions plus container metadata, so the detector always receives upright frames. Padel court footage is always wide, so `cv/io` MUST normalize extracted frames to **upright landscape** (output `width >= height`).

**DO** treat container rotation metadata (`rotate` tag / `CAP_PROP_ORIENTATION_META`) as an advisory direction hint qualified by the raw aspect: on a landscape raw frame a `180` tag is a legitimate upside-down correction and MUST be applied (still landscape), while a `90`/`270` tag is a spurious portrait tag on an already-upright clip and MUST be ignored; only genuinely portrait raw frames are rotated into landscape using the metadata direction (default 90). Document the heuristic in the function docstring, and keep ingest's `rotation_degrees`/`rotation_corrected` manifest fields honest (only `rotation_corrected=True` when pixels were actually baked upright).

**DO** unit-test metric functions with synthetic landmark arrays (fixed visibility values) without loading video.

**DO** document required joint indices per metric in the module docstring and keep constants in `cv/metrics/joints.py`.

**DO** emit technique labels from the padel taxonomy (globo, bandeja, vibora, remate, bajada) when classifier confidence exceeds configured thresholds.

**DON'T** emit grip type, exact contact height, or glass-defense quality when wrists or racket are not visible for ≥ 3 consecutive frames in the stroke window.

**DON'T** hard-code coaching language (“fix your split step”) inside `padel_ai_coach/cv/` — narrative belongs in coaching/report layers (ARCH-004).

**DON'T** assume the coached player is the only person matching the shirt color; always score multi-match frames with reduced confidence.

**DON'T** call cloud vision APIs from this module without a new ADR approving data handling and cost.

**DON'T** block the pipeline on GPU availability; CPU MediaPipe MUST remain a supported path.

**DON'T** store raw video frames in `VisionResult`; pass frame references only within the analyzer process.

**DON'T** rely on OpenCV's implicit auto-orientation or blindly honor a container `rotate` tag — doing so rotates upright landscape clips into sideways portrait frames the person detector cannot read.

**DON'T** detect rotation metadata via a single ffprobe selector (e.g. `stream_side_data=rotation`) that some ffprobe builds reject; query selectors independently and fall back to OpenCV `CAP_PROP_ORIENTATION_META` so orientation detection survives a limited toolchain.

**DON'T** classify strokes from single frames without temporal context of at least ±5 frames at 30 fps (configurable window).

## Consequences

**Positive**

- **Modularity:** Clear boundaries between I/O, tracking, pose, techniques, and metrics simplify testing and parallel development.
- **Explainability:** Visibility and confidence metadata make report sections auditable for coaches and players.
- **Padel fidelity:** Dedicated taxonomy improves relevance versus generic tennis/pickleball classifiers.
- **Stack alignment:** MediaPipe + OpenCV match GEN-001 and run on consumer hardware.
- **Pipeline fit:** Structured `VisionResult` integrates cleanly with ARCH-002 stages and ARCH-004 schema fields.
- **Evolvability:** `PoseEstimator` and `TechniqueDetector` protocols allow model upgrades without rewriting orchestration.

**Negative**

- **Heuristic fragility:** Shirt-color tracking fails under lighting shifts, same-color opponents, and washed-out exposure.
- **2D limitations:** MediaPipe landmarks without calibrated court geometry weaken absolute contact-height and depth judgments.
- **Label ambiguity:** Bandeja vs vibora vs remate overlap in appearance; high-confidence discrimination may require future labeled data.
- **Compute cost:** Per-frame pose on full-resolution video is slow; downscaling trades away fine grip detail.

**Risks**

- **Wrong player tracked.** **Mitigation:** Confidence gating, user re-cue API in pipeline (ARCH-002), and preview frames flagged when `player_id_confidence < 0.7`.
- **Overstated coaching claims.** **Mitigation:** Mandatory `insufficient_visibility` status; ARCH-004 consumers MUST suppress prose for gated metrics (cross-ADR review).
- **Handheld jitter false positives.** **Mitigation:** `camera_mode=handheld` smoothing and footwork detectors requiring velocity thresholds relative to background motion.
- **Model drift on new MediaPipe versions.** **Mitigation:** Pin dependency versions in project lockfile; regression tests on golden clips committed under `tests/fixtures/cv/`.

## Compliance and Enforcement

**Automated**

- `archgate check` (when ARCH-003 rules are enabled in a future revision) MAY grep for forbidden imports (e.g. OpenAI vision) under `padel_ai_coach/cv/`.
- CI MUST run `pytest tests/cv/` on changes touching `padel_ai_coach/cv/**`.
- Lint/import rules per ARCH-001: `cv` MUST NOT import from `coaching` or `report` packages (dependency direction toward schemas only).

**Manual review checklist**

1. Does every new metric define required joints and visibility threshold?
2. Are technique strings drawn from Key Definitions or documented parent categories?
3. Does the PR avoid coaching copy in vision modules?
4. Are ambiguous player-tracking frames reflected in `visibility_notes`?
5. Is handheld vs static behavior covered by tests or fixture metadata?

**Exceptions**

Substituting a non-MediaPipe pose backend or adding ball tracking via dedicated detectors requires a new ADR and lead-architect approval. Short-term experiments MAY live on feature branches but MUST NOT merge to `main` without documentation.

## References

- [Tech Stack and Runtime](./GEN-001-tech-stack-and-runtime.md)
- [Code Organization](./ARCH-001-code-organization.md)
- [Video Analysis Pipeline](./ARCH-002-video-analysis-pipeline.md)
- [Coaching Report Schema](./ARCH-004-coaching-report-schema.md)
- [MediaPipe Pose — Google](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [OpenCV Documentation](https://docs.opencv.org/)
- [BlazePose paper (arXiv:2006.10204)](https://arxiv.org/abs/2006.10204)
