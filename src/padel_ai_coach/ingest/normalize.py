from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from padel_ai_coach.ingest.discover import resolve_video_paths
from padel_ai_coach.shared.errors import StageInputError
from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId


@dataclass
class IngestManifest:
    normalized_videos: list[dict]
    duration_seconds: list[float]


def _probe_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if fps <= 0:
        return 0.0
    return float(frames / fps)


def _opencv_readable(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    ok, _ = cap.read()
    cap.release()
    return ok


def _ffprobe_rotation(path: Path, entries: str) -> int | None:
    """Run one ``ffprobe`` query for ``entries`` and return its rotation, if any.

    Returns the clockwise rotation in degrees, or ``None`` when the query fails
    (e.g. an ffprobe build that does not support the ``stream_side_data``
    selector) or reports no rotation for this selector. Querying each selector
    independently keeps a single unsupported selector from poisoning the others.
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        entries,
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    for stream in data.get("streams", []):
        for side in stream.get("side_data_list") or []:
            if "rotation" in side:
                return int(float(side["rotation"])) % 360
        tags = stream.get("tags") or {}
        if "rotate" in tags:
            return int(float(tags["rotate"])) % 360
    return None


def _opencv_rotation_meta(path: Path) -> int:
    """Container rotation reported by OpenCV (``CAP_PROP_ORIENTATION_META``)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    cap.release()
    try:
        return int(float(meta)) % 360
    except (TypeError, ValueError):
        return 0


def _probe_rotation_degrees(path: Path) -> int:
    """Clockwise rotation (0/90/180/270) stored in container metadata, if any.

    Robust to limited ffprobe builds: the side-data and ``rotate`` tag selectors
    are queried independently, and OpenCV's orientation metadata is the final
    fallback so detection still works when ffprobe lacks ``stream_side_data``.
    """
    for entries in ("stream_side_data=rotation", "stream_tags=rotate"):
        degrees = _ffprobe_rotation(path, entries)
        if degrees is not None:
            return degrees
    return _opencv_rotation_meta(path)


def _rotation_filter(degrees: int) -> str | None:
    """ffmpeg ``-vf`` filter that bakes upright pixels for metadata rotation."""
    d = int(degrees) % 360
    if d == 0:
        return None
    if d == 90:
        return "transpose=1"
    if d == 180:
        return "hflip,vflip"
    if d == 270:
        return "transpose=2"
    return None


def _try_ffmpeg_normalize(source: Path, dest: Path, rotation_degrees: int = 0) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    vf = _rotation_filter(rotation_degrees)
    cmd = [
        "ffmpeg",
        "-y",
        "-noautorotate",
        "-i",
        str(source),
    ]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-metadata:s:v:0",
            "rotate=0",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return result.returncode == 0 and dest.exists() and _opencv_readable(dest)


@dataclass
class NormalizeResult:
    path: Path
    rotation_degrees: int
    rotation_corrected: bool


def _normalize_video(source: Path, dest: Path) -> NormalizeResult:
    """Normalize one source clip.

    ``rotation_degrees`` is the clockwise rotation detected in the source
    metadata. ``rotation_corrected`` is ``True`` only when ffmpeg actually baked
    upright pixels (and reset the tag); on the copy fallback it is ``False`` so
    the manifest never claims a correction that did not happen. When the file is
    copied verbatim, orientation is left for S2 frame extraction to resolve.
    """
    rotation = _probe_rotation_degrees(source)
    if _try_ffmpeg_normalize(source, dest, rotation):
        return NormalizeResult(dest, rotation, rotation != 0)
    if rotation != 0 and _try_ffmpeg_normalize(source, dest, 0):
        return NormalizeResult(dest, rotation, False)
    if _opencv_readable(source):
        shutil.copy2(source, dest)
        return NormalizeResult(dest, rotation, False)
    raise StageInputError(f"Cannot decode video: {source}")


def run_s1_ingest(run_dir: Path, source_dir: Path, params: StageParams, manifest) -> IngestManifest:
    stage = StageId.S1_INGEST
    stage_dir = run_dir / stage.value
    if should_skip_stage(stage, run_dir, manifest):
        return IngestManifest(**json.loads((stage_dir / "ingest_manifest.json").read_text(encoding="utf-8")))

    stage_dir.mkdir(parents=True, exist_ok=True)
    sources = resolve_video_paths(source_dir, stage_dir)
    if not sources:
        raise StageInputError(f"No videos found in {source_dir}. Place .mp4 or archives there.")

    normalized: list[dict] = []
    durations: list[float] = []
    for index, source in enumerate(sources):
        dest = stage_dir / f"normalized_{index:02d}.mp4"
        result = _normalize_video(source, dest)
        duration = _probe_duration(result.path)
        normalized.append(
            {
                "source": str(source),
                "path": str(result.path),
                "duration_seconds": duration,
                "rotation_degrees": result.rotation_degrees,
                "rotation_corrected": result.rotation_corrected,
            }
        )
        durations.append(duration)

    payload = IngestManifest(normalized_videos=normalized, duration_seconds=durations)
    (stage_dir / "ingest_manifest.json").write_text(json.dumps(asdict(payload), indent=2), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return payload
