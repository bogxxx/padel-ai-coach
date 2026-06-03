from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from padel_ai_coach.cv.player.confidence import evaluate_gates
from padel_ai_coach.cv.player.detector import MediaPipePersonDetector, PersonDetection, PersonDetector
from padel_ai_coach.cv.player.filters import BboxGeometryFilter, CourtRoiMask
from padel_ai_coach.cv.player.gallery import build_candidate_gallery
from padel_ai_coach.cv.player.overlay_video import build_overlay_video
from padel_ai_coach.cv.player.preview import build_preview_set
from padel_ai_coach.cv.player.reid import MultiPersonTracker, Track, merge_tracks, reacquire
from padel_ai_coach.cv.player.rigidity import PoseEstimatorLike, RigidityClassifier
from padel_ai_coach.cv.player.validation import PoseValidator
from padel_ai_coach.shared.errors import PlayerIdentificationError, PlayerPickRequired
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId

_ROI_PAD = 20

# Per-frame confidence bands for the re-identified coached player.
_DIRECT_BASE = 0.7   # frame belonged to the picked track during clustering
_REACQ_BASE = 0.3    # frame matched only via appearance/spatial re-acquisition


@dataclass
class PlayerTrackManifest:
    mean_confidence: float
    p10_confidence: float
    ambiguous_frame_ratio: float
    tracked_frame_ratio: float
    candidate_frames_multi: int
    tracked_frames: int
    total_frames: int
    passed_gates: bool


def _save_roi(frame: np.ndarray, bbox: tuple[int, int, int, int], roi_dir: Path, frame_index: int) -> str:
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox
    x1 = max(x - _ROI_PAD, 0)
    y1 = max(y - _ROI_PAD, 0)
    x2 = min(x + bw + _ROI_PAD, w)
    y2 = min(y + bh + _ROI_PAD, h)
    roi = frame[y1:y2, x1:x2]
    roi_path = roi_dir / f"roi_{frame_index:06d}.jpg"
    cv2.imwrite(str(roi_path), roi)
    return str(roi_path)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _matches_poster(bbox: tuple[int, int, int, int], poster_boxes: list, iou_thr: float) -> bool:
    """True if ``bbox`` overlaps a known rigid-poster box beyond ``iou_thr``."""
    return any(_bbox_iou(bbox, pb) >= iou_thr for pb in poster_boxes)


def _accept_detection(
    det: PersonDetection,
    court_mask: CourtRoiMask,
    geometry_filter: BboxGeometryFilter,
    frame_w: int,
    frame_h: int,
) -> bool:
    """Reject poster-band and geometry-implausible detections (ARCH-005)."""
    x, y, w, h = det.bbox
    cut = court_mask.top_cut(frame_h)
    center_y = y + h / 2.0
    if center_y < cut:
        return False
    ok, _reason = geometry_filter.accept(x, y, w, h, frame_w, frame_h)
    return ok


def _detect_and_cluster(
    frames_by_video: "OrderedDict[int, list[dict]]",
    detector: PersonDetector,
    tracker: MultiPersonTracker,
    court_mask: CourtRoiMask,
    geometry_filter: BboxGeometryFilter,
    classifier: RigidityClassifier | None,
) -> tuple[
    dict[int, list[Track]],
    dict[int, dict[int, list[PersonDetection]]],
    dict[int, str],
    dict[int, dict[int, list[tuple[int, int, int, int]]]],
]:
    identities_by_video: dict[int, list[Track]] = {}
    detections_by_video: dict[int, dict[int, list[PersonDetection]]] = {}
    poster_boxes_by_video: dict[int, dict[int, list[tuple[int, int, int, int]]]] = {}
    frame_paths: dict[int, str] = {}

    for video_index, items in frames_by_video.items():
        tracker.reset(video_index=video_index)
        per_frame: dict[int, list[PersonDetection]] = {}
        for item in sorted(items, key=lambda r: r["index"]):
            frame_paths[item["index"]] = item["path"]
            frame = cv2.imread(item["path"])
            if frame is None:
                per_frame[item["index"]] = []
                continue
            frame_h, frame_w = frame.shape[:2]
            raw = detector.detect(frame)
            filtered = [d for d in raw if _accept_detection(d, court_mask, geometry_filter, frame_w, frame_h)]
            per_frame[item["index"]] = filtered
            tracker.update(item["index"], filtered, frame)

        # Pose-dynamics rigidity: a printed wall poster moves with the camera but
        # never changes pose. Classify per-video so rigid tracks are excluded as
        # candidate identities AND recorded for re-ID propagation rejection.
        rigid_ids: set[int] = set()
        poster_boxes: dict[int, list[tuple[int, int, int, int]]] = {}
        if classifier is not None:
            classifier.reset()
            for track in tracker.all_tracks():
                if classifier.is_rigid(track, frame_paths):
                    rigid_ids.add(track.identity_id)
                    for frame_index, bbox, _sig in track.detections:
                        poster_boxes.setdefault(frame_index, []).append(bbox)

        identities_by_video[video_index] = tracker.identities(rigid_ids=rigid_ids)
        detections_by_video[video_index] = per_frame
        poster_boxes_by_video[video_index] = poster_boxes

    return identities_by_video, detections_by_video, frame_paths, poster_boxes_by_video


def _identities_summary(identities_by_video: dict[int, list[Track]]) -> list[dict]:
    summary: list[dict] = []
    for video_index in sorted(identities_by_video):
        ids = [
            {
                "identity_id": t.identity_id,
                "quality": round(float(t.quality), 4),
                "representative_frame_index": t.representative_frame_index,
                "mean_bbox": list(t.mean_bbox),
                "track_length": t.length,
            }
            for t in identities_by_video[video_index]
        ]
        summary.append({"video_index": int(video_index), "identities": ids})
    return summary


def _pick_required_message(stage_dir: Path, gallery_path: Path, id_summary: list[dict]) -> str:
    lines = [
        "No coached-player pick provided — S3 cannot identify the player without one.",
        f"Inspect the candidate gallery: {stage_dir / 'preview_frames' / 'gallery'}",
        "  Thumbnails: preview_frames/gallery/video_NN/identity_KK.jpg",
        f"  Manifest:   {gallery_path}",
        "Available identities per video:",
    ]
    pick_parts: list[str] = []
    for entry in id_summary:
        vi = entry["video_index"]
        ids = [i["identity_id"] for i in entry["identities"]]
        lines.append(f"  video {vi}: identities {ids}")
        if ids:
            pick_parts.append(f"{vi}:{ids[0]}")
    example = ";".join(pick_parts) if pick_parts else "0:0;1:0;2:0"
    lines.append('Re-run with your pick, e.g.: --pick "' + example + '"')
    lines.append('(format: "video_index:identity_id" pairs separated by ";")')
    return "\n".join(lines)


def _propagate_pick(
    video_index: int,
    items: list[dict],
    picked: Track,
    per_frame_dets: dict[int, list[PersonDetection]],
    poster_boxes: dict[int, list[tuple[int, int, int, int]]],
    roi_dir: Path,
    params: StageParams,
    pose_validator: PoseValidator | None,
) -> tuple[list[dict], list[dict]]:
    """Re-ID the picked identity across every sampled frame of one video.

    Candidate detections that coincide with a known rigid-poster box are
    rejected so re-ID never attaches the player identity to the printed figure
    (ARCH-005 — never emit a high-confidence track frame on the poster).
    """
    track_frames: dict[int, tuple[int, int, int, int]] = {
        fi: bbox for (fi, bbox, _sig) in picked.detections
    }
    score_by_frame: dict[int, float] = {
        fi: sc for (fi, _b, _s), sc in zip(picked.detections, picked.scores)
    }
    iou_thr = params.poster_iou_reject

    tracks: list[dict] = []
    frame_results: list[dict] = []
    prev_bbox: tuple[int, int, int, int] | None = None
    # Sampled-frame step at which ``prev_bbox`` was last set. ``items`` are the
    # sampled frames of this video in order, so the enumerated step index is a
    # direct count of sampled-frame steps (0.2 s each at the 5 fps default),
    # independent of how ``frame_index`` is numbered globally across videos.
    last_accepted_step: int | None = None

    for step, item in enumerate(sorted(items, key=lambda r: r["index"])):
        fi = item["index"]
        frame = cv2.imread(item["path"])
        dets = per_frame_dets.get(fi, [])
        posters = poster_boxes.get(fi, [])
        bbox: tuple[int, int, int, int] | None = None
        confidence = 0.0

        if fi in track_frames and not _matches_poster(track_frames[fi], posters, iou_thr):
            bbox = track_frames[fi]
            confidence = min(1.0, _DIRECT_BASE + 0.3 * float(score_by_frame.get(fi, 0.0)))
        elif frame is not None:
            # Drop poster detections before re-acquisition so a same-colored
            # printed figure can never be re-acquired as the player.
            clean_dets = [d for d in dets if not _matches_poster(d.bbox, posters, iou_thr)]
            frames_since_prev = (step - last_accepted_step) if last_accepted_step is not None else 1
            idx = reacquire(
                picked,
                clean_dets,
                frame,
                prev_bbox,
                reid_similarity_min=params.reid_similarity_min,
                reid_max_center_dist_ratio=params.reid_max_center_dist_ratio,
                reid_max_center_dist_ratio_per_frame=params.reid_max_center_dist_ratio_per_frame,
                frames_since_prev=frames_since_prev,
                reid_similarity_weight=params.reid_similarity_weight,
                reid_proximity_weight=params.reid_proximity_weight,
                reid_jump_penalty_weight=params.reid_jump_penalty_weight,
                reid_anchor_blend=params.reid_anchor_blend,
                reid_swap_similarity_min=params.reid_swap_similarity_min,
                reid_min_accept_score=params.reid_min_accept_score,
            )
            if idx is not None:
                from padel_ai_coach.cv.player.appearance import similarity, torso_signature

                bbox = clean_dets[idx].bbox
                sim = similarity(picked.signature, torso_signature(frame, bbox))
                confidence = min(0.69, _REACQ_BASE + 0.4 * max(sim, 0.0))
            elif (
                clean_dets
                and prev_bbox is not None
                and params.reid_hold_prev_on_miss
            ):
                bbox = prev_bbox
                confidence = min(params.reid_hold_prev_confidence, _REACQ_BASE)

        roi_path = None
        bbox_payload = None
        pose_validated = False
        # Per-frame pose-presence guard: a printed poster figure that merged into
        # the player track yields no detectable pose. Such a box is not an
        # analysable player frame, so drop it (treat as untracked) rather than
        # emit a confident lock on the poster (ARCH-005).
        if bbox is not None and frame is not None and pose_validator is not None:
            x, y, w, h = bbox
            crop = frame[max(y, 0) : y + h, max(x, 0) : x + w]
            if pose_validator.is_person(crop):
                pose_validated = True
            else:
                bbox = None
                confidence = 0.0
        elif bbox is not None:
            pose_validated = True

        if bbox is not None and frame is not None:
            prev_bbox = bbox
            last_accepted_step = step
            roi_path = _save_roi(frame, bbox, roi_dir, fi)
            bbox_payload = {"x": int(bbox[0]), "y": int(bbox[1]), "w": int(bbox[2]), "h": int(bbox[3])}
            tracks.append(
                {
                    "frame_index": fi,
                    "video_index": video_index,
                    "timestamp_ms": item["timestamp_ms"],
                    "bbox": bbox_payload,
                    "player_id_confidence": round(float(confidence), 4),
                    "candidate_count": len(dets),
                    "pose_validated": pose_validated,
                    "roi_path": roi_path,
                }
            )

        frame_results.append(
            {
                "frame_index": fi,
                "video_index": video_index,
                "path": item["path"],
                "bbox": bbox_payload,
                "confidence": round(float(confidence), 4),
                "candidate_count": len(dets),
                "pose_validated": pose_validated,
            }
        )

    return tracks, frame_results


def run_s3_identify_player(
    run_dir: Path,
    params: StageParams,
    manifest,
    *,
    detector: PersonDetector | None = None,
    pose_validator: PoseValidator | None = None,
    pose_estimator: PoseEstimatorLike | None = None,
) -> PlayerTrackManifest:
    stage = StageId.S3_PLAYER
    stage_dir = run_dir / stage.value
    track_path = stage_dir / "player_track.json"

    if should_skip_stage(stage, run_dir, manifest) and track_path.exists():
        return PlayerTrackManifest(**json.loads(track_path.read_text(encoding="utf-8"))["summary"])

    frames_data = json.loads(
        (run_dir / StageId.S2_FRAMES.value / "frame_index.json").read_text(encoding="utf-8")
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    roi_root = stage_dir / "roi_frames"
    preview_dir = stage_dir / "preview_frames"

    court_mask = CourtRoiMask(top_exclude=params.court_roi_top_exclude)
    geometry_filter = BboxGeometryFilter(
        max_bbox_area_ratio=params.max_bbox_area_ratio,
        min_person_height_ratio=params.min_person_height_ratio,
    )
    tracker = MultiPersonTracker(
        geometry_filter=geometry_filter,
        static_motion_px=params.static_motion_px,
        static_window_frames=params.static_window_frames,
        max_identities=params.max_identities_per_video,
    )

    owns_detector = detector is None
    det = detector or MediaPipePersonDetector(score_threshold=params.detector_score_threshold)

    # Pose-dynamics poster rejection. The estimator is reused from the GEN-001
    # MediaPipe stack (same model family as S4 / PoseCandidateValidator) and is
    # injectable so unit tests run fully offline.
    owns_estimator = False
    classifier: RigidityClassifier | None = None
    if params.rigidity_enabled:
        if pose_estimator is None:
            from padel_ai_coach.cv.pose.estimator import MediaPipePoseEstimator

            pose_estimator = MediaPipePoseEstimator()
            owns_estimator = True
        classifier = RigidityClassifier(
            pose_estimator,
            min_var=params.pose_rigidity_min_var,
            max_samples=params.pose_rigidity_max_samples,
            min_valid=params.pose_rigidity_min_valid,
            min_pose_evidence=params.pose_min_evidence,
            min_pose_evidence_samples=params.pose_min_evidence_samples,
            enabled=True,
        )

    frames_by_video: "OrderedDict[int, list[dict]]" = OrderedDict()
    for item in frames_data["frames"]:
        frames_by_video.setdefault(int(item["video_index"]), []).append(item)

    try:
        (
            identities_by_video,
            detections_by_video,
            frame_paths,
            poster_boxes_by_video,
        ) = _detect_and_cluster(
            frames_by_video, det, tracker, court_mask, geometry_filter, classifier
        )
    finally:
        if owns_detector and hasattr(det, "close"):
            det.close()

    # The pose estimator must stay alive through pick propagation (per-frame
    # poster guard below), so defer its cleanup to this idempotent helper.
    _estimator_closed = False

    def _cleanup_estimator() -> None:
        nonlocal _estimator_closed
        if not _estimator_closed and owns_estimator and pose_estimator is not None and hasattr(pose_estimator, "close"):
            pose_estimator.close()
            _estimator_closed = True

    # Per-frame pose-presence guard during re-ID: reuse the same estimator so a
    # poster box merged into a player track (which yields no pose) is dropped
    # rather than emitted as a confident lock. Injected validators win; when no
    # estimator exists (e.g. rigidity disabled in offline tests) validation is
    # simply skipped, preserving existing behaviour.
    if pose_validator is None and pose_estimator is not None:
        from padel_ai_coach.cv.player.validation import PoseCandidateValidator

        pose_validator = PoseCandidateValidator(estimator=pose_estimator)

    gallery_path = build_candidate_gallery(stage_dir, identities_by_video, frame_paths)
    id_summary = _identities_summary(identities_by_video)

    # --- No pick: write a partial track, do NOT mark complete, halt for a pick.
    if not params.picks:
        empty = PlayerTrackManifest(0.0, 0.0, 1.0, 0.0, 0, 0, 0, False)
        payload = {
            "summary": asdict(empty),
            "awaiting_pick": True,
            "gallery_path": str(gallery_path),
            "identities": id_summary,
            "picks": {},
            "videos": [],
            "tracks": [],
        }
        track_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _cleanup_estimator()
        raise PlayerPickRequired(_pick_required_message(stage_dir, gallery_path, id_summary))

    # --- Pick provided: re-ID the chosen identity across each picked clip.
    tracks: list[dict] = []
    frame_results: list[dict] = []
    video_summaries: list[dict] = []

    for video_index, items in frames_by_video.items():
        roi_dir = roi_root / f"video_{video_index:02d}"
        roi_dir.mkdir(parents=True, exist_ok=True)
        total = len(items)
        picked_id = params.picks.get(video_index, params.picks.get(str(video_index)))

        if picked_id is None:
            video_summaries.append(
                {
                    "video_index": video_index,
                    "mean_confidence": 0.0,
                    "tracked_frames": 0,
                    "total_frames": total,
                    "reacquired_ratio": 0.0,
                    "note": "no pick provided for this video",
                }
            )
            for item in sorted(items, key=lambda r: r["index"]):
                frame_results.append(
                    {
                        "frame_index": item["index"],
                        "video_index": video_index,
                        "path": item["path"],
                        "bbox": None,
                        "confidence": 0.0,
                        "candidate_count": len(detections_by_video[video_index].get(item["index"], [])),
                        "pose_validated": False,
                    }
                )
            continue

        wanted_ids = [int(i) for i in (picked_id if isinstance(picked_id, list) else [picked_id])]
        available_tracks = identities_by_video.get(video_index, [])
        by_id = {t.identity_id: t for t in available_tracks}
        missing = [i for i in wanted_ids if i not in by_id]
        if missing:
            available = [t.identity_id for t in available_tracks]
            _cleanup_estimator()
            raise PlayerIdentificationError(
                f"--pick references identity {missing} for video {video_index}, "
                f"but available identities are {available}.\n"
                f"Inspect the gallery: {gallery_path}"
            )
        picked = merge_tracks([by_id[i] for i in wanted_ids])

        v_tracks, v_frames = _propagate_pick(
            video_index,
            items,
            picked,
            detections_by_video[video_index],
            poster_boxes_by_video.get(video_index, {}),
            roi_dir,
            params,
            pose_validator,
        )
        tracks.extend(v_tracks)
        frame_results.extend(v_frames)

        v_confs = [t["player_id_confidence"] for t in v_tracks]
        matched = len(v_tracks)
        video_summaries.append(
            {
                "video_index": video_index,
                "mean_confidence": float(np.mean(v_confs)) if v_confs else 0.0,
                "tracked_frames": matched,
                "total_frames": total,
                "reacquired_ratio": (matched / total) if total else 0.0,
            }
        )

    _cleanup_estimator()

    total_frames = len(frame_results)
    tracked_confidences = [r["confidence"] for r in frame_results if r["bbox"] is not None]
    mean_conf = float(np.mean(tracked_confidences)) if tracked_confidences else 0.0
    p10_conf = float(np.percentile(tracked_confidences, 10)) if tracked_confidences else 0.0
    ambiguous = sum(1 for r in frame_results if r["confidence"] < params.player_confidence_threshold)
    ambiguous_ratio = ambiguous / total_frames if total_frames else 1.0
    tracked_ratio = len(tracked_confidences) / total_frames if total_frames else 0.0
    multi = sum(1 for r in frame_results if r["candidate_count"] > 1)

    gate_input = {
        "mean_confidence": mean_conf,
        "p10_confidence": p10_conf,
        "ambiguous_frame_ratio": ambiguous_ratio,
        "tracked_frame_ratio": tracked_ratio,
        "videos": video_summaries,
    }
    passed, reasons = evaluate_gates(gate_input, params)

    build_preview_set(frame_results, preview_dir)
    build_overlay_video(frame_results, stage_dir, sample_fps=params.sample_fps)
    build_overlay_video(
        frame_results,
        stage_dir,
        sample_fps=params.sample_fps,
        output_name="overlay_preview_square.mp4",
        square_canvas=True,
    )

    summary = PlayerTrackManifest(
        mean_confidence=round(mean_conf, 4),
        p10_confidence=round(p10_conf, 4),
        ambiguous_frame_ratio=round(ambiguous_ratio, 4),
        tracked_frame_ratio=round(tracked_ratio, 4),
        candidate_frames_multi=multi,
        tracked_frames=len(tracked_confidences),
        total_frames=total_frames,
        passed_gates=passed,
    )
    payload = {
        "summary": asdict(summary),
        "awaiting_pick": False,
        "gallery_path": str(gallery_path),
        "identities": id_summary,
        "picks": {
            str(k): ([int(i) for i in v] if isinstance(v, list) else int(v))
            for k, v in params.picks.items()
        },
        "videos": video_summaries,
        "tracks": tracks,
    }
    track_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not passed and not params.force_continue:
        raise PlayerIdentificationError(
            "Player identification gates failed:\n  - "
            + "\n  - ".join(reasons)
            + f"\nReview preview frames at {preview_dir}\n"
            f"Inspect the candidate gallery at {gallery_path}\n"
            "Re-pick with a corrected --pick or pass --force-continue to accept a soft player lock."
        )

    mark_stage_complete(stage, run_dir, manifest)
    return summary
