from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from padel_ai_coach.cv.metrics.segmentation import StrokeWindow, segment_strokes

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28


def _vis(lm: np.ndarray, idx: int) -> float:
    return float(lm[idx, 3])


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


@dataclass
class MetricObservation:
    name: str
    value: float | str
    timestamp_ms: float
    confidence: str
    note: str = ""

    def as_dict(self) -> dict:
        val = self.value
        if hasattr(val, "item"):
            val = val.item()
        return {
            "name": self.name,
            "value": val,
            "timestamp_ms": float(self.timestamp_ms),
            "confidence": self.confidence,
            "note": self.note,
        }


@dataclass
class DomainMetrics:
    domain: str
    observations: list[MetricObservation] = field(default_factory=list)
    confidence: str = "medium"


@dataclass
class AnalysisResult:
    """Full analysis output including per-clip metrics and stroke events."""

    domains: dict[str, DomainMetrics]
    stroke_events: list[StrokeWindow] = field(default_factory=list)


def analyze_pose_series(
    frames: list[tuple[float, np.ndarray]],
    *,
    dominant: str = "right",
) -> dict[str, DomainMetrics]:
    """Analyze pose series and return per-domain metrics.

    Use :func:`analyze_pose_series_full` for the extended result that includes
    stroke segmentation events.
    """
    return analyze_pose_series_full(frames, dominant=dominant).domains


def analyze_pose_series_full(
    frames: list[tuple[float, np.ndarray]],
    *,
    dominant: str = "right",
) -> AnalysisResult:
    if not frames:
        empty = DomainMetrics("ready_position", confidence="insufficient_footage")
        return AnalysisResult(
            domains={
                "ready_position": empty,
                "footwork": DomainMetrics("footwork", confidence="insufficient_footage"),
                "stroke_technique": DomainMetrics("stroke_technique", confidence="insufficient_footage"),
                "grip": DomainMetrics("grip", confidence="insufficient_footage"),
                "positioning_tactics": DomainMetrics("positioning_tactics", confidence="low"),
                "biomechanics_injury_prevention": DomainMetrics(
                    "biomechanics_injury_prevention", confidence="insufficient_footage"
                ),
            },
            stroke_events=[],
        )

    knee_angles: list[tuple[float, float]] = []
    wrist_heights: list[tuple[float, float]] = []
    hip_y: list[tuple[float, float]] = []
    elbow_angles: list[tuple[float, float]] = []
    split_candidates: list[tuple[float, float]] = []

    prev_hip_y: float | None = None
    for ts, lm in frames:
        vis = min(_vis(lm, L_HIP), _vis(lm, R_HIP), _vis(lm, L_KNEE), _vis(lm, R_KNEE))
        if vis >= 0.6:
            left_knee = _angle(lm[L_HIP, :2], lm[L_KNEE, :2], lm[L_ANKLE, :2])
            right_knee = _angle(lm[R_HIP, :2], lm[R_KNEE, :2], lm[R_ANKLE, :2])
            knee_angles.append((ts, (left_knee + right_knee) / 2))
            hip_center_y = (lm[L_HIP, 1] + lm[R_HIP, 1]) / 2
            hip_y.append((ts, hip_center_y))
            if prev_hip_y is not None and prev_hip_y - hip_center_y > 0.015:
                split_candidates.append((ts, prev_hip_y - hip_center_y))
            prev_hip_y = hip_center_y

        arm_vis = min(_vis(lm, L_SHOULDER), _vis(lm, L_ELBOW), _vis(lm, L_WRIST))
        if arm_vis >= 0.6:
            elbow = _angle(lm[L_SHOULDER, :2], lm[L_ELBOW, :2], lm[L_WRIST, :2])
            elbow_angles.append((ts, elbow))
            shoulder_y = (lm[L_SHOULDER, 1] + lm[R_SHOULDER, 1]) / 2
            wrist_rel = lm[L_WRIST, 1] - shoulder_y
            wrist_heights.append((ts, wrist_rel))

    ready = DomainMetrics("ready_position", confidence="medium")
    footwork = DomainMetrics("footwork", confidence="medium")
    stroke = DomainMetrics("stroke_technique", confidence="medium")
    grip = DomainMetrics("grip", confidence="insufficient_footage")
    positioning = DomainMetrics("positioning_tactics", confidence="low")
    bio = DomainMetrics("biomechanics_injury_prevention", confidence="medium")

    if knee_angles:
        avg_knee = sum(v for _, v in knee_angles) / len(knee_angles)
        low_knee_pct = sum(1 for _, v in knee_angles if v < 145) / len(knee_angles)
        ts = knee_angles[int(len(knee_angles) * 0.3)][0]
        ready.observations.append(
            MetricObservation(
                "avg_knee_flexion_deg",
                round(avg_knee, 1),
                ts,
                "medium",
                "Средний угол в коленях; <145° — признак более низкой стойки.",
            )
        )
        if low_knee_pct < 0.35:
            ready.observations.append(
                MetricObservation(
                    "upright_stance",
                    f"{low_knee_pct:.0%} frames with flexed knees",
                    ts,
                    "medium",
                    "Часто играешь на более прямых ногах в ожидании.",
                )
            )

    if split_candidates:
        footwork.observations.append(
            MetricObservation(
                "split_step_events",
                len(split_candidates),
                split_candidates[0][0],
                "medium",
                "Обнаружены вертикальные импульсы бёдер, похожие на split step.",
            )
        )
    else:
        footwork.observations.append(
            MetricObservation(
                "split_step_events",
                0,
                frames[0][0],
                "medium",
                "Split step не зафиксирован стабильно — возможен поздний первый шаг.",
            )
        )
        footwork.confidence = "low"

    if wrist_heights:
        high_prep = sum(1 for _, v in wrist_heights if v < -0.08) / len(wrist_heights)
        stroke.observations.append(
            MetricObservation(
                "early_racket_prep_ratio",
                round(high_prep, 2),
                wrist_heights[0][0],
                "medium",
                "Доля кадров с высоким положением кисти относительно плеч (ранняя подготовка).",
            )
        )

    grip.observations.append(
        MetricObservation(
            "grip_visibility",
            "blocked",
            frames[0][0],
            "insufficient_footage",
            "Ракурс не позволяет оценить хват — кисть/ракетка не видны стабильно.",
        )
    )

    if hip_y:
        depth_var = max(v for _, v in hip_y) - min(v for _, v in hip_y)
        positioning.observations.append(
            MetricObservation(
                "depth_movement_proxy",
                round(depth_var, 3),
                hip_y[0][0],
                "low",
                "Proxy глубины по вертикальному смещению бёдер; без калибровки корта.",
            )
        )

    if elbow_angles:
        max_elbow = max(v for _, v in elbow_angles)
        ts = max(elbow_angles, key=lambda x: x[1])[0]
        bio.observations.append(
            MetricObservation(
                "max_elbow_extension_deg",
                round(max_elbow, 1),
                ts,
                "medium",
                "Пик разгибания локтя; >165° при частых ударах — риск перегрузки.",
            )
        )
        if max_elbow > 165:
            bio.confidence = "high"

    # Stroke segmentation
    stroke_events = segment_strokes(frames, dominant=dominant)
    if stroke_events:
        stroke.observations.append(
            MetricObservation(
                "stroke_count",
                len(stroke_events),
                stroke_events[0].peak_ms,
                "medium",
                f"Обнаружено {len(stroke_events)} ударов: "
                + ", ".join(
                    f"{e.type_hint} ({e.peak_ms / 1000:.1f}s)"
                    for e in stroke_events[:5]
                )
                + ("..." if len(stroke_events) > 5 else ""),
            )
        )
        overhead_count = sum(1 for e in stroke_events if e.type_hint == "overhead")
        if overhead_count:
            stroke.observations.append(
                MetricObservation(
                    "overhead_count",
                    overhead_count,
                    next(e.peak_ms for e in stroke_events if e.type_hint == "overhead"),
                    "medium",
                    f"Верхних ударов: {overhead_count} (bandeja/víbora/remate — уточнение требует классификатора).",
                )
            )

    domains = {
        "ready_position": ready,
        "footwork": footwork,
        "stroke_technique": stroke,
        "grip": grip,
        "positioning_tactics": positioning,
        "biomechanics_injury_prevention": bio,
    }
    return AnalysisResult(domains=domains, stroke_events=stroke_events)
