import json
from dataclasses import asdict

import cv2
import numpy as np

from padel_ai_coach.cv.player.stage import run_s3_identify_player
from padel_ai_coach.shared.manifest import RunManifest, StageParams
from padel_ai_coach.shared.types import PIPELINE_VERSION, StageId

W, H = 200, 300
BLUE = (255, 0, 0)


class AlwaysPersonValidator:
    def is_person(self, roi_bgr):
        return True


def _blue_frame(boxes):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        frame[y1:y2, x1:x2] = BLUE
    return frame


def _write_three_video_index(run_dir):
    frames_dir = run_dir / StageId.S2_FRAMES.value / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    idx = 0

    def add(video_index, boxes):
        nonlocal idx
        for _ in range(3):
            frame = _blue_frame(boxes)
            path = frames_dir / f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(path), frame)
            frames.append(
                {
                    "index": idx,
                    "timestamp_ms": float(idx * 200),
                    "path": str(path),
                    "video_index": video_index,
                }
            )
            idx += 1

    # Videos 0 and 1: single person on the LEFT establishes a left anchor.
    add(0, [(20, 150, 60, 250)])
    add(1, [(20, 150, 60, 250)])
    # Video 2 (the third): small left decoy + larger RIGHT person.
    add(2, [(20, 200, 50, 240), (130, 130, 180, 260)])

    index_path = run_dir / StageId.S2_FRAMES.value / "frame_index.json"
    index_path.write_text(json.dumps({"sample_fps": 5.0, "frames": frames}), encoding="utf-8")


def test_tracker_resets_between_videos(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_three_video_index(run_dir)

    params = StageParams(force_continue=True)
    manifest = RunManifest(
        run_id="t",
        created_at="2026-06-02T00:00:00Z",
        pipeline_version=PIPELINE_VERSION,
        source_files=[],
        params=asdict(params),
    )
    manifest.save(run_dir)

    summary = run_s3_identify_player(
        run_dir, params, manifest, pose_validator=AlwaysPersonValidator()
    )

    payload = json.loads(
        (run_dir / StageId.S3_PLAYER.value / "player_track.json").read_text(encoding="utf-8")
    )
    assert len(payload["videos"]) == 3
    assert summary.total_frames == 9

    video2_tracks = [t for t in payload["tracks"] if t["video_index"] == 2]
    assert video2_tracks, "video 2 should produce tracks"
    # Because the tracker reset before video 2, the left anchor from videos 0/1
    # does not pull the lock; the larger RIGHT person wins on size.
    for t in video2_tracks:
        cx = t["bbox"]["x"] + t["bbox"]["w"] / 2
        assert cx > W / 2


def test_roi_frames_written_under_video_subdirs(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_three_video_index(run_dir)

    params = StageParams(force_continue=True)
    manifest = RunManifest(
        run_id="t",
        created_at="2026-06-02T00:00:00Z",
        pipeline_version=PIPELINE_VERSION,
        source_files=[],
        params=asdict(params),
    )
    manifest.save(run_dir)

    run_s3_identify_player(run_dir, params, manifest, pose_validator=AlwaysPersonValidator())

    roi_root = run_dir / StageId.S3_PLAYER.value / "roi_frames"
    assert (roi_root / "video_00").is_dir()
    assert (roi_root / "video_02").is_dir()
    assert list((roi_root / "video_02").glob("roi_*.jpg"))
