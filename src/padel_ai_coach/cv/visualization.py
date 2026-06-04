"""Diagnostic visualization: overlay player bbox, pose skeleton, and ball position.

Reads existing run artifacts (S2 frames, S3 player track) and re-runs pose
estimation and ball detection to produce an annotated MP4 where the user can
visually validate all CV outputs at once.

This is a diagnostic tool, not a pipeline stage — it writes directly to the
output path specified by the caller (typically ``output/`` or the run dir).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── MediaPipe Pose landmark connections (BlazePose 33-point model) ──
# Each tuple is (start_landmark_index, end_landmark_index).
_POSE_CONNECTIONS: list[tuple[int, int]] = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15),
    # Right arm
    (12, 14), (14, 16),
    # Left hand
    (15, 17), (15, 19), (15, 21), (17, 19),
    # Right hand
    (16, 18), (16, 20), (16, 22), (18, 20),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# Minimum landmark visibility to draw a joint/connection.
_VIS_THRESHOLD = 0.5

# Colors (BGR)
_COLOR_BBOX = (0, 255, 0)          # green — player bounding box
_COLOR_BBOX_LOW = (0, 200, 255)    # yellow — low-confidence bbox
_COLOR_SKELETON = (0, 255, 255)    # cyan — skeleton lines
_COLOR_JOINT = (0, 0, 255)         # red — joint dots
_COLOR_BALL = (0, 165, 255)        # orange — ball position
_COLOR_BALL_TRAIL = (100, 100, 255)  # light red — ball trail
_COLOR_TEXT_BG = (0, 0, 0)         # black — text background
_COLOR_TEXT = (255, 255, 255)      # white — text


def _draw_skeleton(
    image: np.ndarray,
    landmarks: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
    roi_w: int | None = None,
    roi_h: int | None = None,
) -> None:
    """Draw pose skeleton on ``image`` from normalized landmarks.

    Landmarks are in normalized [0, 1] coordinates relative to the ROI.
    ``offset_x/y`` shift them to the ROI position in the full frame.
    ``roi_w/h`` are the pixel dimensions of the ROI used for scaling.
    """
    if landmarks is None or len(landmarks) == 0:
        return

    h_img, w_img = image.shape[:2]
    scale_w = roi_w if roi_w is not None else w_img
    scale_h = roi_h if roi_h is not None else h_img

    # Convert normalized landmarks to pixel coordinates in the full frame.
    points: list[tuple[int, int] | None] = []
    for i in range(len(landmarks)):
        vis = landmarks[i, 3] if landmarks.shape[1] > 3 else 1.0
        if vis < _VIS_THRESHOLD:
            points.append(None)
            continue
        px = int(landmarks[i, 0] * scale_w) + offset_x
        py = int(landmarks[i, 1] * scale_h) + offset_y
        points.append((px, py))

    # Draw connections.
    for start_idx, end_idx in _POSE_CONNECTIONS:
        if start_idx >= len(points) or end_idx >= len(points):
            continue
        p1 = points[start_idx]
        p2 = points[end_idx]
        if p1 is not None and p2 is not None:
            cv2.line(image, p1, p2, _COLOR_SKELETON, 2, cv2.LINE_AA)

    # Draw joints.
    for pt in points:
        if pt is not None:
            cv2.circle(image, pt, 4, _COLOR_JOINT, -1, cv2.LINE_AA)


def _draw_ball(
    image: np.ndarray,
    x: float,
    y: float,
    confidence: float,
) -> None:
    """Draw ball position as a filled circle with confidence ring."""
    cx, cy = int(x), int(y)
    # Outer ring — size proportional to confidence.
    radius = max(8, int(12 * confidence))
    cv2.circle(image, (cx, cy), radius + 4, _COLOR_BALL, 2, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), radius, _COLOR_BALL, -1, cv2.LINE_AA)


def _draw_ball_trail(
    image: np.ndarray,
    trail: list[tuple[float, float]],
) -> None:
    """Draw recent ball positions as a fading trail."""
    n = len(trail)
    for i in range(1, n):
        alpha = i / n  # fade: older = dimmer
        thickness = max(1, int(2 * alpha))
        p1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
        p2 = (int(trail[i][0]), int(trail[i][1]))
        color = (
            int(_COLOR_BALL_TRAIL[0] * alpha),
            int(_COLOR_BALL_TRAIL[1] * alpha),
            int(_COLOR_BALL_TRAIL[2] * alpha),
        )
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    font_scale: float = 0.6,
    color: tuple[int, int, int] = _COLOR_TEXT,
    bg_color: tuple[int, int, int] = _COLOR_TEXT_BG,
) -> None:
    """Draw text with a dark background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(image, (x, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
    cv2.putText(image, text, (x + 2, y), font, font_scale, color, thickness, cv2.LINE_AA)


def build_visualization_video(
    run_dir: Path,
    output_path: Path,
    *,
    sample_fps: float = 5.0,
    max_frames: int = 0,
    ball_trail_length: int = 10,
    video_filter: int | None = None,
) -> Path:
    """Build a diagnostic overlay video from an existing pipeline run.

    Reads S2 frame images and S3 player track, then re-runs pose estimation
    and ball detection on each frame to produce a video with:
    - Player bounding box (green/yellow by confidence)
    - Pose skeleton (cyan lines, red joints)
    - Ball position (orange circle with trail)
    - Frame metadata labels (video index, frame index, confidence, timestamp)

    Parameters
    ----------
    run_dir:
        Path to the pipeline run directory (e.g. ``runs/20260603-200222-39057d``).
    output_path:
        Where to write the output MP4.
    sample_fps:
        Playback FPS for the output video.
    max_frames:
        Limit processing to this many frames (0 = all).
    ball_trail_length:
        Number of recent ball positions to draw as a trail.
    video_filter:
        If set, only process frames from this video index.

    Returns
    -------
    Path to the written MP4 file.
    """
    # ── Load run artifacts ──
    frame_index_path = run_dir / "s2-frames" / "frame_index.json"
    track_path = run_dir / "s3-identify-player" / "player_track.json"

    if not frame_index_path.exists():
        raise FileNotFoundError(f"Frame index not found: {frame_index_path}")
    if not track_path.exists():
        raise FileNotFoundError(f"Player track not found: {track_path}")

    frame_data = json.loads(frame_index_path.read_text(encoding="utf-8"))
    track_data = json.loads(track_path.read_text(encoding="utf-8"))

    all_frames = frame_data["frames"]
    tracks = track_data.get("tracks", [])

    # Build lookup: frame_index -> track entry (bbox, confidence, roi_path).
    track_by_frame: dict[int, dict] = {}
    for t in tracks:
        track_by_frame[t["frame_index"]] = t

    # Filter frames if requested.
    if video_filter is not None:
        all_frames = [f for f in all_frames if f["video_index"] == video_filter]

    # Sort by (video_index, index).
    all_frames = sorted(all_frames, key=lambda f: (f["video_index"], f["index"]))

    if max_frames > 0:
        all_frames = all_frames[:max_frames]

    if not all_frames:
        raise ValueError("No frames to process after filtering.")

    total = len(all_frames)
    logger.info("Visualization: %d frames to process", total)

    # ── Initialize models ──
    # Pose estimator — graceful fallback if MediaPipe unavailable.
    pose_estimator = None
    try:
        from padel_ai_coach.cv.pose.estimator import MediaPipePoseEstimator

        pose_estimator = MediaPipePoseEstimator()
    except Exception:
        logger.warning("Pose estimator unavailable — skipping skeleton overlay", exc_info=True)

    # Ball detector — graceful fallback if weights missing.
    ball_detector = None
    try:
        from padel_ai_coach.cv.ball.detector import create_ball_detector

        ball_detector = create_ball_detector()
        logger.info("Ball detector initialized")
    except Exception:
        logger.warning("Ball detector unavailable — skipping ball overlay", exc_info=True)

    # ── Determine output video dimensions from first frame ──
    first_img = cv2.imread(all_frames[0]["path"])
    if first_img is None:
        raise FileNotFoundError(f"Cannot read first frame: {all_frames[0]['path']}")
    out_h, out_w = first_img.shape[:2]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(sample_fps), (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {output_path}")

    # ── Process frames ──
    ball_trail: list[tuple[float, float]] = []
    # Keep a small cache of recent frames for TrackNet triplet input.
    recent_frames: list[np.ndarray] = []
    last_video_index: int | None = None
    t0 = time.monotonic()

    try:
        for i, frame_info in enumerate(all_frames):
            frame_index = frame_info["index"]
            video_index = frame_info["video_index"]
            timestamp_ms = frame_info["timestamp_ms"]

            # Video transition: insert title card and reset trail.
            if last_video_index is not None and video_index != last_video_index:
                title = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                cv2.putText(
                    title,
                    f"Video {video_index}",
                    (out_w // 2 - 150, out_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2.0,
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
                for _ in range(max(1, int(sample_fps))):
                    writer.write(title)
                ball_trail.clear()
                recent_frames.clear()
            last_video_index = video_index

            # Read frame.
            image = cv2.imread(frame_info["path"])
            if image is None:
                continue

            # Resize if dimensions differ (mixed-orientation clips).
            if image.shape[:2] != (out_h, out_w):
                image = cv2.resize(image, (out_w, out_h))

            out_frame = image.copy()

            # ── Player bbox ──
            track = track_by_frame.get(frame_index)
            bbox = None
            confidence = 0.0
            if track and track.get("bbox"):
                bbox_data = track["bbox"]
                bx, by, bw, bh = bbox_data["x"], bbox_data["y"], bbox_data["w"], bbox_data["h"]
                bbox = (bx, by, bw, bh)
                confidence = float(track.get("player_id_confidence", 0.0))
                color = _COLOR_BBOX if confidence >= 0.5 else _COLOR_BBOX_LOW
                cv2.rectangle(out_frame, (bx, by), (bx + bw, by + bh), color, 2)
                _draw_label(
                    out_frame,
                    f"Player conf={confidence:.2f}",
                    bx,
                    by - 8,
                    color=color,
                )

            # ── Pose skeleton ──
            if bbox is not None and pose_estimator is not None:
                bx, by, bw, bh = bbox
                # Crop ROI with padding.
                pad = 20
                x1 = max(bx - pad, 0)
                y1 = max(by - pad, 0)
                x2 = min(bx + bw + pad, out_w)
                y2 = min(by + bh + pad, out_h)
                roi = image[y1:y2, x1:x2]
                if roi.size > 0:
                    pose_result = pose_estimator.process(roi)
                    if pose_result is not None and pose_result.visibility_mean > 0.3:
                        _draw_skeleton(
                            out_frame,
                            pose_result.landmarks,
                            offset_x=x1,
                            offset_y=y1,
                            roi_w=x2 - x1,
                            roi_h=y2 - y1,
                        )

            # ── Ball detection ──
            if ball_detector is not None:
                recent_frames.append(image)
                if len(recent_frames) > 3:
                    recent_frames.pop(0)

                triplet = recent_frames[-3:] if len(recent_frames) >= 3 else list(recent_frames)
                dets = ball_detector.detect(triplet)
                ball_det = dets[-1] if dets else None

                if ball_det is not None:
                    _draw_ball(out_frame, ball_det.x, ball_det.y, ball_det.confidence)
                    ball_trail.append((ball_det.x, ball_det.y))
                    if len(ball_trail) > ball_trail_length:
                        ball_trail.pop(0)
                    _draw_label(
                        out_frame,
                        f"Ball conf={ball_det.confidence:.2f}",
                        int(ball_det.x) + 15,
                        int(ball_det.y) - 5,
                        font_scale=0.5,
                        color=_COLOR_BALL,
                    )

                if len(ball_trail) > 1:
                    _draw_ball_trail(out_frame, ball_trail)

            # ── Frame info label ──
            ts_sec = timestamp_ms / 1000.0
            ts_str = f"{int(ts_sec // 60):02d}:{int(ts_sec % 60):02d}.{int((ts_sec % 1) * 10)}"
            info = f"v{video_index} f{frame_index} t={ts_str}"
            _draw_label(out_frame, info, 10, out_h - 20, font_scale=0.7, color=(200, 200, 200))

            writer.write(out_frame)

            # Progress logging.
            if (i + 1) % 100 == 0 or i == total - 1:
                elapsed = time.monotonic() - t0
                fps = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (total - i - 1) / fps if fps > 0 else 0
                logger.info(
                    "  visualization: %d/%d (%.1f fps, ETA %.0fs)",
                    i + 1, total, fps, eta,
                )
    finally:
        writer.release()
        if pose_estimator is not None:
            pose_estimator.close()
        if ball_detector is not None:
            ball_detector.close()

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Visualization video written: %s (%.1f MB)", output_path, size_mb)
    return output_path
