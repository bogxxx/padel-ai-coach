from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from padel_ai_coach.cv.io.frame_extractor import (
    _resolve_landscape_rotation,
    _rotate_code,
    run_s2_extract_frames,
)
from padel_ai_coach.shared.manifest import RunManifest, StageParams
from padel_ai_coach.shared.types import PIPELINE_VERSION, StageId


def test_landscape_raw_ignores_spurious_portrait_tag():
    # 1920x1080 raw pixels with a bogus rotate=90/270 tag (video_index 1): the raw
    # frame is already upright landscape, so the spurious portrait tag is ignored.
    assert _resolve_landscape_rotation(1920, 1080, 90) == 0
    assert _resolve_landscape_rotation(1920, 1080, 0) == 0
    assert _resolve_landscape_rotation(1920, 1080, 270) == 0


def test_landscape_raw_honors_180_flip():
    # 1920x1080 raw pixels with rotate=180 (video_index 2): still landscape but
    # upside-down, so the 180 correction MUST be applied.
    assert _resolve_landscape_rotation(1920, 1080, 180) == 180


def test_square_raw_honors_180_but_ignores_portrait_tag():
    assert _resolve_landscape_rotation(720, 720, 90) == 0
    assert _resolve_landscape_rotation(720, 720, 180) == 180


def test_portrait_raw_rotated_to_landscape_using_metadata():
    assert _resolve_landscape_rotation(1080, 1920, 90) == 90
    assert _resolve_landscape_rotation(1080, 1920, 270) == 270


def test_portrait_raw_without_metadata_defaults_to_90():
    assert _resolve_landscape_rotation(1080, 1920, 0) == 90
    assert _resolve_landscape_rotation(1080, 1920, 180) == 90


def test_rotate_code_mapping():
    assert _rotate_code(0) is None
    assert _rotate_code(360) is None
    assert _rotate_code(90) == cv2.ROTATE_90_CLOCKWISE
    assert _rotate_code(180) == cv2.ROTATE_180
    assert _rotate_code(270) == cv2.ROTATE_90_COUNTERCLOCKWISE


def test_rotate_code_turns_portrait_array_landscape():
    portrait = np.zeros((64, 32, 3), dtype=np.uint8)
    rotated = cv2.rotate(portrait, _rotate_code(90))
    assert rotated.shape[0] < rotated.shape[1]  # height < width => landscape


def _write_video(path: Path, width: int, height: int, frames: int = 6, fps: float = 10.0) -> bool:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        return False
    for i in range(frames):
        frame = np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.exists()


def _make_run(tmp_path: Path, video_paths: list[Path]) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / StageId.S1_INGEST.value).mkdir(parents=True)
    manifest = RunManifest(
        run_id="test",
        created_at="2026-01-01T00:00:00Z",
        pipeline_version=PIPELINE_VERSION,
        source_files=[],
        params={},
    )
    manifest.save(run_dir)
    ingest = {
        "normalized_videos": [
            {
                "source": str(p),
                "path": str(p),
                "duration_seconds": 1.0,
                "rotation_degrees": 0,
                "rotation_corrected": False,
            }
            for p in video_paths
        ],
        "duration_seconds": [1.0 for _ in video_paths],
    }
    (run_dir / StageId.S1_INGEST.value / "ingest_manifest.json").write_text(
        json.dumps(ingest), encoding="utf-8"
    )
    return run_dir


def test_extracted_frames_are_landscape_regardless_of_source_aspect(tmp_path: Path):
    landscape = tmp_path / "landscape.mp4"
    portrait = tmp_path / "portrait.mp4"
    if not _write_video(landscape, 64, 32) or not _write_video(portrait, 32, 64):
        pytest.skip("mp4v VideoWriter unavailable in this environment")

    run_dir = _make_run(tmp_path, [landscape, portrait])
    records = run_s2_extract_frames(run_dir, StageParams(sample_fps=10.0), RunManifest.load(run_dir))

    assert records, "expected extracted frames"
    for record in records:
        frame = cv2.imread(record.path)
        assert frame is not None
        height, width = frame.shape[:2]
        assert height < width, f"frame {record.path} not landscape: {frame.shape}"
