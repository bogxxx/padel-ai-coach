from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from padel_ai_coach.analysis.pose_collect import collect_pose_frames
from padel_ai_coach.analysis.reference import compare_to_reference
from padel_ai_coach.cv.metrics.analysis import analyze_pose_series_full
from padel_ai_coach.cv.techniques.classifier import classify_all_strokes
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId

logger = logging.getLogger(__name__)


def _ms_to_timecode(ms: float) -> str:
    total = int(ms // 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_s4_analyze_technique(run_dir: Path, params: StageParams, manifest) -> dict:
    stage = StageId.S4_ANALYZE
    stage_dir = run_dir / stage.value
    summary_path = stage_dir / "analysis_summary.json"

    if should_skip_stage(stage, run_dir, manifest) and summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    track = json.loads((run_dir / StageId.S3_PLAYER.value / "player_track.json").read_text(encoding="utf-8"))
    stage_dir.mkdir(parents=True, exist_ok=True)

    # ARCH-003: run pose/metrics on a player ROI only when the lock is confident.
    confidence_threshold = params.player_confidence_threshold
    track_items = track["tracks"]
    pose_frames, skipped_low_confidence = collect_pose_frames(track_items, confidence_threshold)

    result = analyze_pose_series_full(pose_frames, dominant=params.dominant_hand)
    domains = result.domains
    domain_payload = {}
    for key, domain in domains.items():
        domain_path = stage_dir / f"{key}.json"
        payload = {
            "domain": domain.domain,
            "confidence": domain.confidence,
            "observations": [o.as_dict() for o in domain.observations],
        }
        domain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        domain_payload[key] = payload

    visibility_notes: list[str] = []
    eligible = len(track_items)
    if eligible and skipped_low_confidence / eligible > 0.5:
        visibility_notes.append(
            f"{skipped_low_confidence}/{eligible} tracked frames skipped: "
            f"player_id_confidence < {confidence_threshold:.2f} (soft player lock)."
        )

    # ── Stroke classification (rule-based decision tree, ARCH-003 taxonomy) ──
    classifications = []
    if result.stroke_events and pose_frames:
        classifications = classify_all_strokes(
            pose_frames,
            result.stroke_events,
            dominant=params.dominant_hand,
        )

    # ── Pro reference comparison (DTW) ──
    reference_comparisons = []
    for i, event in enumerate(result.stroke_events):
        stroke_label = (
            classifications[i].stroke_type.value
            if i < len(classifications)
            else event.type_hint
        )
        try:
            comp = compare_to_reference(
                pose_frames, event, stroke_label, dominant=params.dominant_hand,
            )
            reference_comparisons.append(comp)
        except Exception:
            logger.debug("DTW comparison failed for stroke %d", i, exc_info=True)

    # ── Ball detection (ARCH-006: torch is a core dependency) ──
    ball_detections_payload: list[dict] = []
    contacts_payload: list[dict] = []
    trajectories_payload: list[dict] = []
    try:
        import cv2

        from padel_ai_coach.cv.ball.detector import create_ball_detector
        from padel_ai_coach.cv.ball.models import BallDetection
        from padel_ai_coach.cv.ball.tracker import (
            estimate_contacts,
            segment_trajectories,
            smooth_detections,
        )

        ball_detector = create_ball_detector()
        frame_index_path = run_dir / StageId.S2_FRAMES.value / "frame_index.json"
        if frame_index_path.exists():
            frame_data = json.loads(frame_index_path.read_text(encoding="utf-8"))
            all_frames = frame_data.get("frames", [])
            frame_paths = [f["path"] for f in all_frames]

            raw_dets: list[BallDetection | None] = []
            total = len(frame_paths)
            logger.info("Running ball detection on %d frames (GPU: %s)...", total, ball_detector._device)

            # Sliding window cache: keep last 3 loaded frames to avoid re-reads
            frame_cache: dict[int, np.ndarray | None] = {}
            import time as _time

            t0 = _time.monotonic()
            for i in range(total):
                # Load current frame (cache previous 2)
                if i not in frame_cache:
                    p = frame_paths[i]
                    fp = Path(p) if Path(p).is_absolute() else run_dir.parent.parent / p
                    frame_cache[i] = cv2.imread(str(fp))
                # Evict old frames from cache
                for old_key in list(frame_cache):
                    if old_key < i - 2:
                        del frame_cache[old_key]

                # Build triplet from cache
                triplet = []
                for idx in [max(0, i - 2), max(0, i - 1), i]:
                    if idx not in frame_cache:
                        p = frame_paths[idx]
                        fp = Path(p) if Path(p).is_absolute() else run_dir.parent.parent / p
                        frame_cache[idx] = cv2.imread(str(fp))
                    img = frame_cache.get(idx)
                    if img is not None:
                        triplet.append(img)

                if triplet:
                    dets = ball_detector.detect(triplet)
                    if dets and dets[-1] is not None:
                        d = dets[-1]
                        raw_dets.append(BallDetection(
                            frame_index=i, x=d.x, y=d.y, confidence=d.confidence,
                        ))
                    else:
                        raw_dets.append(None)
                else:
                    raw_dets.append(None)

                if (i + 1) % 200 == 0:
                    elapsed = _time.monotonic() - t0
                    fps = (i + 1) / elapsed
                    eta = (total - i - 1) / fps if fps > 0 else 0
                    detected = sum(1 for d in raw_dets if d is not None)
                    logger.info(
                        "  ball detection: %d/%d (%.1f fps, ETA %.0fs, %d detected)",
                        i + 1, total, fps, eta, detected,
                    )

            ball_detector.close()

            smoothed = smooth_detections(raw_dets)
            trajectories = segment_trajectories(smoothed)
            contacts = estimate_contacts(
                smoothed, pose_frames, result.stroke_events,
                dominant=params.dominant_hand,
            )

            ball_detections_payload = [
                {"frame_index": d.frame_index, "x": round(d.x, 1), "y": round(d.y, 1), "confidence": round(d.confidence, 3)}
                for d in smoothed if d is not None
            ]
            contacts_payload = [
                {
                    "frame_index": c.frame_index, "timestamp_ms": c.timestamp_ms,
                    "ball_x": round(c.ball_x, 1), "ball_y": round(c.ball_y, 1),
                    "wrist_x": round(c.wrist_x, 1), "wrist_y": round(c.wrist_y, 1),
                    "distance_px": round(c.distance_px, 1),
                    "contact_height_normalized": round(c.contact_height_normalized, 3),
                    "stroke_window_idx": c.stroke_window_idx,
                }
                for c in contacts
            ]
            trajectories_payload = [
                {
                    "type": t.trajectory_type.value,
                    "speed_px_per_frame": round(t.speed_px_per_frame, 2),
                    "detection_count": len(t.detections),
                }
                for t in trajectories
            ]
            detected_count = sum(1 for d in smoothed if d is not None)
            logger.info(
                "Ball detection complete: %d/%d frames detected, %d trajectories, %d contacts",
                detected_count, total, len(trajectories), len(contacts),
            )
    except Exception:
        logger.warning("Ball detection failed", exc_info=True)

    # ── Build stroke events payload with classification and DTW ──
    stroke_events_payload = []
    for i, e in enumerate(result.stroke_events):
        entry: dict = {
            "start_idx": e.start_idx,
            "peak_idx": e.peak_idx,
            "end_idx": e.end_idx,
            "start_ms": e.start_ms,
            "peak_ms": e.peak_ms,
            "end_ms": e.end_ms,
            "type_hint": e.type_hint,
            "wrist_velocity": round(e.wrist_velocity, 4),
            "hip_drop": round(e.hip_drop, 4),
        }
        if i < len(classifications):
            c = classifications[i]
            entry["stroke_type"] = c.stroke_type.value
            entry["classification_confidence"] = round(c.confidence, 3)
            entry["parent_category"] = c.parent_category
        if i < len(reference_comparisons):
            r = reference_comparisons[i]
            entry["reference_similarity"] = r.similarity
            entry["dtw_distance"] = r.dtw_distance
            entry["reference_notes"] = r.notes
        stroke_events_payload.append(entry)

    summary = {
        "pose_frames_analyzed": len(pose_frames),
        "frames_skipped_low_confidence": skipped_low_confidence,
        "camera_mode": params.camera_mode,
        "visibility_notes": visibility_notes,
        "domains": domain_payload,
        "stroke_events": stroke_events_payload,
        "stroke_classification_count": len(classifications),
        "reference_comparisons_count": len(reference_comparisons),
        "ball_detections_count": len(ball_detections_payload),
        "ball_contacts": contacts_payload,
        "ball_trajectories": trajectories_payload,
    }
    import numpy as _np

    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (_np.integer,)):
                return int(obj)
            if isinstance(obj, (_np.floating,)):
                return float(obj)
            if isinstance(obj, _np.ndarray):
                return obj.tolist()
            return super().default(obj)

    summary_path.write_text(json.dumps(summary, indent=2, cls=_NumpyEncoder), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return summary
