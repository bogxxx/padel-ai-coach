from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2


def _evenly_spaced(items: list[Any], count: int) -> list[Any]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    step = len(items) / float(count)
    return [items[int(i * step)] for i in range(count)]


def _select_frames(
    frame_results: list[dict],
    per_video_sample: int,
    lowest_conf: int,
    highest_cand: int,
) -> dict[int, dict]:
    """Pick a diverse, review-friendly subset keyed by frame_index."""
    selected: dict[int, dict] = {}

    by_video: dict[int, list[dict]] = {}
    for r in frame_results:
        by_video.setdefault(int(r["video_index"]), []).append(r)

    for video_index in sorted(by_video):
        frames = sorted(by_video[video_index], key=lambda r: r["frame_index"])
        for r in _evenly_spaced(frames, per_video_sample):
            selected[r["frame_index"]] = r
        first_valid = next(
            (r for r in frames if r.get("bbox") is not None and r.get("pose_validated")),
            next((r for r in frames if r.get("bbox") is not None), None),
        )
        if first_valid is not None:
            selected[first_valid["frame_index"]] = first_valid

    tracked = [r for r in frame_results if r.get("bbox") is not None]
    for r in sorted(tracked, key=lambda r: r.get("confidence", 0.0))[:lowest_conf]:
        selected[r["frame_index"]] = r
    for r in sorted(frame_results, key=lambda r: r.get("candidate_count", 0), reverse=True)[:highest_cand]:
        selected[r["frame_index"]] = r

    return selected


def build_preview_set(
    frame_results: list[dict],
    preview_dir: Path,
    per_video_sample: int = 30,
    lowest_conf: int = 20,
    highest_cand: int = 10,
) -> list[Path]:
    """Render annotated preview frames grouped by video under ``preview_dir``.

    ``frame_results`` items carry ``frame_index``, ``video_index``, ``path``,
    ``bbox`` ({x,y,w,h} or None), ``confidence``, ``candidate_count``, and
    ``pose_validated``. Each selected frame is saved with the green player box
    and a label so a human can audit a low-confidence run quickly.
    """
    selected = _select_frames(frame_results, per_video_sample, lowest_conf, highest_cand)
    written: list[Path] = []

    for frame_index in sorted(selected):
        r = selected[frame_index]
        image = cv2.imread(r["path"])
        if image is None:
            continue
        bbox = r.get("bbox")
        if bbox is not None:
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = (
            f"f{frame_index} conf={float(r.get('confidence', 0.0)):.2f} "
            f"cand={int(r.get('candidate_count', 0))}"
        )
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        video_index = int(r["video_index"])
        video_dir = preview_dir / f"video_{video_index:02d}"
        video_dir.mkdir(parents=True, exist_ok=True)
        out = video_dir / f"preview_f{frame_index:06d}_c{float(r.get('confidence', 0.0)):.2f}.jpg"
        cv2.imwrite(str(out), image)
        written.append(out)

    return written
