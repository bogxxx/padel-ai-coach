from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId


@dataclass
class FrameRecord:
    index: int
    timestamp_ms: float
    path: str
    video_index: int


def _format_timecode(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _rotate_code(degrees: int) -> int | None:
    """Map clockwise degrees to the matching ``cv2.rotate`` code (or ``None``)."""
    d = int(degrees) % 360
    if d == 90:
        return cv2.ROTATE_90_CLOCKWISE
    if d == 180:
        return cv2.ROTATE_180
    if d == 270:
        return cv2.ROTATE_90_COUNTERCLOCKWISE
    return None


def _resolve_landscape_rotation(raw_w: int, raw_h: int, meta_rotation: int) -> int:
    """Clockwise degrees to rotate RAW frames so padel footage is upright landscape.

    Padel court footage is always shot wide (landscape). OpenCV's implicit
    auto-orientation honors the container ``rotate`` tag, but the tag cannot be
    trusted blindly: some phones write a spurious ``rotate=90`` on clips that were
    in fact captured upright in landscape (honoring it yields sideways frames),
    while a ``rotate=180`` on a landscape clip is a legitimate upside-down
    correction that MUST be applied. We disable auto-orientation upstream and
    decide here from the RAW pixel aspect plus the metadata direction:

    * landscape raw frame (``w >= h``):
        - ``meta_rotation == 180`` -> 180 (still landscape, flip upside-down clip
          upright; the video_index 2 case),
        - ``meta_rotation in {90, 270}`` -> 0 (spurious portrait tag on an already
          upright landscape clip; the video_index 1 case),
        - otherwise -> 0 (already upright; the video_index 0 case);
    * portrait raw frame (``h > w``): rotate into landscape using the metadata
      direction (90/270) when present, defaulting to 90.
    """
    if raw_w >= raw_h:
        return 180 if meta_rotation == 180 else 0
    if meta_rotation in (90, 270):
        return meta_rotation
    return 90


def run_s2_extract_frames(run_dir: Path, params: StageParams, manifest) -> list[FrameRecord]:
    stage = StageId.S2_FRAMES
    stage_dir = run_dir / stage.value
    index_path = stage_dir / "frame_index.json"

    if should_skip_stage(stage, run_dir, manifest) and index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return [FrameRecord(**item) for item in data["frames"]]

    ingest = json.loads((run_dir / StageId.S1_INGEST.value / "ingest_manifest.json").read_text(encoding="utf-8"))
    stage_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = stage_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    records: list[FrameRecord] = []
    frame_index = 0
    for video_index, video in enumerate(ingest["normalized_videos"]):
        cap = cv2.VideoCapture(video["path"])
        if not cap.isOpened():
            continue
        # Take explicit control of orientation: disable OpenCV's implicit
        # auto-orientation so it never silently applies a (possibly spurious)
        # container rotate tag, then decide the rotation ourselves from the raw
        # pixel dimensions + orientation metadata.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta_rotation = int(float(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360
        rotate_code = _rotate_code(_resolve_landscape_rotation(raw_w, raw_h, meta_rotation))
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(int(round(native_fps / params.sample_fps)), 1)
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if rotate_code is not None:
                    frame = cv2.rotate(frame, rotate_code)
                out = frames_dir / f"frame_{frame_index:06d}.jpg"
                cv2.imwrite(str(out), frame)
                records.append(
                    FrameRecord(
                        index=frame_index,
                        timestamp_ms=float(ts_ms),
                        path=str(out),
                        video_index=video_index,
                    )
                )
                frame_index += 1
            idx += 1
        cap.release()

    payload = {
        "sample_fps": params.sample_fps,
        "frames": [asdict(r) for r in records],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return records
