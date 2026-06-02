from __future__ import annotations

from typing import Any

# Confidence below this is treated as a soft / ambiguous player lock per ARCH-003.
AMBIGUOUS_THRESHOLD = 0.7

# Confidence base values keyed on how separable the leading candidate is.
_SINGLE_CANDIDATE = 0.85
_CLEAR_GAP = 0.75
_MODERATE_GAP = 0.68
_AMBIGUOUS = 0.55  # strictly below AMBIGUOUS_THRESHOLD by construction

_CLEAR_GAP_MIN = 0.15
_MODERATE_GAP_MIN = 0.05


def compute_frame_confidence(
    candidate_count: int,
    score_gap: float,
    pose_valid: bool,
    static: bool,
    bbox_area_ratio: float,
    oversize_ratio: float = 0.15,
) -> float:
    """Per-frame ``player_id_confidence`` in [0, 1].

    A frame with no pose-valid candidate scores 0.0. A single pose-valid
    candidate scores ~0.85. Multi-candidate frames are scored by how clearly
    the leading candidate separates from the next (``score_gap``); a gap below
    ``_MODERATE_GAP_MIN`` is ambiguous and is guaranteed to stay below
    ``AMBIGUOUS_THRESHOLD``. Static regions, oversized boxes, and crowded frames
    apply multiplicative penalties.
    """
    if not pose_valid:
        return 0.0

    if candidate_count <= 1:
        conf = _SINGLE_CANDIDATE
    elif score_gap >= _CLEAR_GAP_MIN:
        conf = _CLEAR_GAP
    elif score_gap >= _MODERATE_GAP_MIN:
        conf = _MODERATE_GAP
    else:
        conf = _AMBIGUOUS

    if static:
        conf *= 0.7
    if bbox_area_ratio > oversize_ratio:
        conf *= 0.8
    if candidate_count > 3:
        conf *= 0.9

    return float(min(max(conf, 0.0), 1.0))


def evaluate_gates(summary: dict[str, Any], params: Any) -> tuple[bool, list[str]]:
    """Validate aggregate tracking quality against ARCH-003 gating thresholds.

    ALL gates must pass. ``summary`` carries the aggregate metrics plus an
    optional ``videos`` list for the per-video gate.
    """
    reasons: list[str] = []
    threshold = float(getattr(params, "player_confidence_threshold", 0.7))
    p10_min = float(getattr(params, "p10_confidence_min", 0.5))
    ambiguous_max = float(getattr(params, "ambiguous_frame_ratio_max", 0.30))
    min_tracked = float(getattr(params, "min_tracked_frame_ratio", 0.70))
    per_video_gate = bool(getattr(params, "per_video_gate", True))

    mean_conf = float(summary.get("mean_confidence", 0.0))
    p10_conf = float(summary.get("p10_confidence", 0.0))
    ambiguous_ratio = float(summary.get("ambiguous_frame_ratio", 1.0))
    tracked_ratio = float(summary.get("tracked_frame_ratio", 0.0))

    if mean_conf < threshold:
        reasons.append(f"mean_confidence {mean_conf:.3f} < threshold {threshold:.2f}")
    if p10_conf < p10_min:
        reasons.append(f"p10_confidence {p10_conf:.3f} < {p10_min:.2f}")
    if ambiguous_ratio > ambiguous_max:
        reasons.append(
            f"ambiguous_frame_ratio {ambiguous_ratio:.3f} > {ambiguous_max:.2f}"
        )
    if tracked_ratio < min_tracked:
        reasons.append(
            f"tracked_frame_ratio {tracked_ratio:.3f} < {min_tracked:.2f}"
        )

    min_reacquired = float(getattr(params, "min_reacquired_ratio", 0.5))

    if per_video_gate:
        for video in summary.get("videos", []):
            vi = video.get("video_index", "?")
            total = int(video.get("total_frames", 0)) or 0
            tracked = int(video.get("tracked_frames", 0))
            v_mean = float(video.get("mean_confidence", 0.0))
            v_ratio = (tracked / total) if total else 0.0
            if v_ratio < min_tracked:
                reasons.append(
                    f"video {vi} tracked_frame_ratio {v_ratio:.3f} < {min_tracked:.2f}"
                )
            if v_mean < threshold:
                reasons.append(
                    f"video {vi} mean_confidence {v_mean:.3f} < threshold {threshold:.2f}"
                )
            # ARCH-005 re-ID coverage gate: fraction of frames where the picked
            # identity was matched (direct or re-acquired) must be sufficient.
            if "reacquired_ratio" in video:
                reacq = float(video.get("reacquired_ratio", 0.0))
                if reacq < min_reacquired:
                    reasons.append(
                        f"video {vi} reacquired_ratio {reacq:.3f} < {min_reacquired:.2f}"
                    )

    return (len(reasons) == 0), reasons
