from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _annotate_frame(image: np.ndarray, frame_index: int, video_index: int, result: dict) -> np.ndarray:
    out = image.copy()
    bbox = result.get("bbox")
    conf = float(result.get("confidence", 0.0))
    if bbox is not None:
        x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
        color = (0, 255, 0) if conf >= 0.5 else (0, 200, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    label = (
        f"v{video_index} f{frame_index} conf={conf:.2f} "
        f"cand={int(result.get('candidate_count', 0))}"
    )
    cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def _fit_onto_canvas(image: np.ndarray, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Scale ``image`` to fit the canvas while preserving aspect ratio (letterbox).

    Clips of different orientations (e.g. a portrait clip among landscape ones)
    keep their true proportions instead of being stretched.
    """
    if image.shape[1] == canvas_w and image.shape[0] == canvas_h:
        return image
    src_h, src_w = image.shape[:2]
    scale = min(canvas_w / src_w, canvas_h / src_h)
    new_w, new_h = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=image.dtype)
    off_x, off_y = (canvas_w - new_w) // 2, (canvas_h - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return canvas


def build_overlay_video(
    frame_results: list[dict[str, Any]],
    stage_dir: Path,
    *,
    sample_fps: float = 5.0,
    output_name: str = "overlay_preview.mp4",
    square_canvas: bool = False,
) -> Path | None:
    """Concatenate sampled frames (all clips) into one annotated preview MP4.

    Each frame is read from ``path``, overlaid with the coached-player bbox when
    present, and written in ``video_index`` / ``frame_index`` order.

    When ``square_canvas`` is True, frames are letterboxed onto a 1:1 canvas sized
    to ``min(width, height)`` of the first frame (useful for portrait clips).
    """
    if not frame_results:
        return None

    ordered = sorted(frame_results, key=lambda r: (int(r["video_index"]), int(r["frame_index"])))
    first = cv2.imread(ordered[0]["path"])
    if first is None:
        return None

    out_path = stage_dir / output_name
    h, w = first.shape[:2]
    if square_canvas:
        side = min(w, h)
        w, h = side, side
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(sample_fps), (w, h))
    if not writer.isOpened():
        return None

    try:
        last_video = None
        for result in ordered:
            video_index = int(result["video_index"])
            if last_video is not None and video_index != last_video:
                title = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(
                    title,
                    f"Video {video_index}",
                    (w // 2 - 120, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                for _ in range(max(1, int(sample_fps))):
                    writer.write(title)
            last_video = video_index

            image = cv2.imread(result["path"])
            if image is None:
                continue
            # Annotate in the frame's own pixel space (bbox coords are native),
            # then letterbox onto the shared canvas so mixed orientations stay
            # undistorted and upright.
            annotated = _annotate_frame(image, int(result["frame_index"]), video_index, result)
            writer.write(_fit_onto_canvas(annotated, w, h))
    finally:
        writer.release()

    return out_path if out_path.exists() and out_path.stat().st_size > 0 else None
