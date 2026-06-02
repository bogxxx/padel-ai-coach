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


def _try_ffmpeg_normalize(source: Path, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return result.returncode == 0 and dest.exists() and _opencv_readable(dest)


def _normalize_video(source: Path, dest: Path) -> Path:
    if _try_ffmpeg_normalize(source, dest):
        return dest
    if _opencv_readable(source):
        shutil.copy2(source, dest)
        return dest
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
        out = _normalize_video(source, dest)
        duration = _probe_duration(out)
        normalized.append({"source": str(source), "path": str(out), "duration_seconds": duration})
        durations.append(duration)

    payload = IngestManifest(normalized_videos=normalized, duration_seconds=durations)
    (stage_dir / "ingest_manifest.json").write_text(json.dumps(asdict(payload), indent=2), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return payload
