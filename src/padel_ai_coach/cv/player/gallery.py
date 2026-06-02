from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from padel_ai_coach.cv.player.reid import Track

_THUMB_PAD = 0.2  # fraction of bbox size added around the crop
_THUMB_MAX_DIM = 320  # longest thumbnail edge in pixels


def _padded_crop(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = bbox
    pad_x = int(w * _THUMB_PAD)
    pad_y = int(h * _THUMB_PAD)
    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, frame_w)
    y2 = min(y + h + pad_y, frame_h)
    if x2 <= x1 or y2 <= y1:
        return frame.copy()
    return frame[y1:y2, x1:x2].copy()


def _resize_thumb(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    longest = max(h, w)
    if longest <= _THUMB_MAX_DIM or longest == 0:
        return crop
    scale = _THUMB_MAX_DIM / float(longest)
    return cv2.resize(crop, (max(int(w * scale), 1), max(int(h * scale), 1)))


def build_candidate_gallery(
    stage_dir: Path,
    identities_by_video: dict[int, list[Track]],
    frame_paths: dict[int, str],
) -> Path:
    """Write one annotated thumbnail per identity per clip plus a manifest.

    Thumbnails land at ``preview_frames/gallery/video_NN/identity_KK.jpg`` and a
    ``gallery.json`` manifest (returned) lists every
    ``(video_index, identity_id, thumb_path, representative_frame_index,
    quality, mean_bbox)``. ``frame_paths`` maps frame_index -> image path so the
    path-agnostic ``Track`` objects can be cropped without coupling the cv layer
    to disk layout.
    """
    gallery_root = stage_dir / "preview_frames" / "gallery"
    gallery_root.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    for video_index in sorted(identities_by_video):
        video_dir = gallery_root / f"video_{video_index:02d}"
        video_dir.mkdir(parents=True, exist_ok=True)
        for track in identities_by_video[video_index]:
            rep_index = track.representative_frame_index
            rep_bbox = track.representative_bbox
            thumb_path = video_dir / f"identity_{track.identity_id:02d}.jpg"

            frame_path = frame_paths.get(rep_index) or frame_paths.get(str(rep_index))
            frame = cv2.imread(frame_path) if frame_path else None
            if frame is not None and rep_bbox is not None:
                crop = _resize_thumb(_padded_crop(frame, rep_bbox))
            else:
                crop = np.zeros((_THUMB_MAX_DIM, _THUMB_MAX_DIM, 3), dtype=np.uint8)

            label = f"v{video_index} id{track.identity_id} q={track.quality:.2f}"
            cv2.putText(
                crop, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA
            )
            cv2.imwrite(str(thumb_path), crop)

            entries.append(
                {
                    "video_index": int(video_index),
                    "identity_id": int(track.identity_id),
                    "thumb_path": str(thumb_path),
                    "representative_frame_index": int(rep_index),
                    "quality": round(float(track.quality), 4),
                    "mean_bbox": list(track.mean_bbox),
                }
            )

    manifest_path = gallery_root / "gallery.json"
    manifest = {
        "gallery_dir": str(gallery_root),
        "identities": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
