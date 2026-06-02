import json
import types
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from padel_ai_coach.cv.player.detector import PersonDetection
from padel_ai_coach.cv.player.stage import run_s3_identify_player
from padel_ai_coach.shared.errors import PlayerPickRequired
from padel_ai_coach.shared.manifest import RunManifest, StageParams
from padel_ai_coach.shared.types import PIPELINE_VERSION, StageId

H, W = 400, 600
RED = (0, 0, 255)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

_BASE_LM = {
    11: (0.45, 0.30), 12: (0.55, 0.30), 13: (0.42, 0.45), 14: (0.58, 0.45),
    15: (0.40, 0.60), 16: (0.60, 0.60), 23: (0.46, 0.60), 24: (0.54, 0.60),
    25: (0.46, 0.78), 26: (0.54, 0.78), 27: (0.46, 0.95), 28: (0.54, 0.95),
}


def _landmarks(dx):
    lm = np.zeros((33, 4), dtype=np.float32)
    for idx, (x, y) in _BASE_LM.items():
        lm[idx, 0] = x
        lm[idx, 1] = y
        lm[idx, 3] = 1.0
    lm[15, 0] += dx
    lm[16, 0] -= dx
    lm[25, 0] += dx * 0.5
    lm[26, 0] -= dx * 0.5
    return lm


class MovingPose:
    """Always returns a changing pose -> no figure is ever judged rigid."""

    def __init__(self):
        self._i = 0

    def process(self, crop):
        self._i += 1
        return types.SimpleNamespace(landmarks=_landmarks(0.06 * (self._i % 5)))


class ContentPose:
    """White-marker row drives pose phase; a marker-less (solid) crop reads rigid."""

    def process(self, crop):
        white = (crop[:, :, 0] > 200) & (crop[:, :, 1] > 200) & (crop[:, :, 2] > 200)
        if white.any():
            rows = np.where(white.any(axis=1))[0]
            phase = float(rows.mean()) / max(crop.shape[0], 1)
        else:
            phase = 0.5
        return types.SimpleNamespace(landmarks=_landmarks((phase - 0.5) * 0.6))


class FakeBlobDetector:
    """Offline person detector: bounding boxes of solid colored rectangles."""

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
        num, _l, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        return [
            PersonDetection(
                bbox=(
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                ),
                score=0.9,
            )
            for i in range(1, num)
            if stats[i, cv2.CC_STAT_AREA] >= 200
        ]


def _frame(boxes):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for (x, y, w, h), color in boxes:
        frame[y : y + h, x : x + w] = color
    return frame


def _write_three_video_index(run_dir):
    frames_dir = run_dir / StageId.S2_FRAMES.value / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    idx = 0

    def add(video_index, box):
        nonlocal idx
        for _ in range(5):
            frame = _frame([box])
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

    # Videos 0 and 1: red person on the LEFT.
    add(0, ((60, 200, 70, 170), RED))
    add(1, ((60, 200, 70, 170), RED))
    # Video 2: green person on the RIGHT (distinct location + color).
    add(2, ((470, 160, 80, 200), GREEN))

    index_path = run_dir / StageId.S2_FRAMES.value / "frame_index.json"
    index_path.write_text(json.dumps({"sample_fps": 5.0, "frames": frames}), encoding="utf-8")


def _manifest(run_dir, params):
    manifest = RunManifest(
        run_id="t",
        created_at="2026-06-02T00:00:00Z",
        pipeline_version=PIPELINE_VERSION,
        source_files=[],
        params=asdict(params),
    )
    manifest.save(run_dir)
    return manifest


def test_no_pick_raises_and_writes_gallery(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_three_video_index(run_dir)
    params = StageParams()  # no picks
    manifest = _manifest(run_dir, params)

    with pytest.raises(PlayerPickRequired) as exc:
        run_s3_identify_player(
            run_dir, params, manifest, detector=FakeBlobDetector(), pose_estimator=MovingPose()
        )

    msg = str(exc.value)
    assert "--pick" in msg
    assert "gallery" in msg.lower()

    stage_dir = run_dir / StageId.S3_PLAYER.value
    gallery_json = stage_dir / "preview_frames" / "gallery" / "gallery.json"
    assert gallery_json.exists()
    gallery = json.loads(gallery_json.read_text(encoding="utf-8"))
    assert len(gallery["identities"]) == 3  # one identity per video

    payload = json.loads((stage_dir / "player_track.json").read_text(encoding="utf-8"))
    assert payload["awaiting_pick"] is True
    assert payload["tracks"] == []
    assert len(payload["identities"]) == 3

    # Stage MUST NOT be marked complete while awaiting a pick.
    assert not (stage_dir / ".complete").exists()
    assert StageId.S3_PLAYER.value not in manifest.completed_stages


def test_with_picks_produces_tracks_and_resets_per_video(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_three_video_index(run_dir)

    # First pass (no pick) to discover the available identity ids per video.
    params0 = StageParams()
    manifest0 = _manifest(run_dir, params0)
    with pytest.raises(PlayerPickRequired):
        run_s3_identify_player(
            run_dir, params0, manifest0, detector=FakeBlobDetector(), pose_estimator=MovingPose()
        )

    stage_dir = run_dir / StageId.S3_PLAYER.value
    discovered = json.loads((stage_dir / "player_track.json").read_text(encoding="utf-8"))
    picks = {
        entry["video_index"]: entry["identities"][0]["identity_id"]
        for entry in discovered["identities"]
    }
    assert set(picks) == {0, 1, 2}

    # Second pass with the picks locked in.
    params = StageParams(picks=picks)
    manifest = _manifest(run_dir, params)
    summary = run_s3_identify_player(
        run_dir, params, manifest, detector=FakeBlobDetector(), pose_estimator=MovingPose()
    )

    payload = json.loads((stage_dir / "player_track.json").read_text(encoding="utf-8"))
    assert payload["awaiting_pick"] is False
    assert payload["tracks"], "picked identity must yield tracks"
    assert payload["picks"] == {str(k): v for k, v in picks.items()}

    # Per-video reset: video 2's player is the RIGHT-side green person, not the
    # left anchor carried over from videos 0/1.
    v2 = [t for t in payload["tracks"] if t["video_index"] == 2]
    assert v2
    for t in v2:
        cx = t["bbox"]["x"] + t["bbox"]["w"] / 2
        assert cx > W / 2

    # Gates evaluated; clean single-person clips should pass and mark complete.
    assert summary.passed_gates is True
    assert (stage_dir / ".complete").exists()
    for video in payload["videos"]:
        assert "reacquired_ratio" in video


def test_invalid_pick_raises_identification_error(tmp_path):
    from padel_ai_coach.shared.errors import PlayerIdentificationError

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_three_video_index(run_dir)
    params = StageParams(picks={0: 99, 1: 0, 2: 0})  # 99 does not exist
    manifest = _manifest(run_dir, params)

    with pytest.raises(PlayerIdentificationError):
        run_s3_identify_player(
            run_dir, params, manifest, detector=FakeBlobDetector(), pose_estimator=MovingPose()
        )


def _write_poster_player_index(run_dir):
    """One clip: a rigid poster (left) + a real moving player (right).

    Poster and player share the same RED color so only pose-dynamics can tell
    them apart. The player is absent on the final frame so re-ID is tempted to
    re-acquire the same-colored poster nearby.
    """
    frames_dir = run_dir / StageId.S2_FRAMES.value / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in range(6):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        # Poster: solid RED, panning, NO marker -> rigid pose -> poster.
        px = 300 + f * 3
        frame[150:330, px : px + 60] = RED
        # Player: RED with a moving white marker -> pose changes -> real player.
        if f <= 4:
            rx = 400 + f * 3
            frame[140:330, rx : rx + 70] = RED
            my = 160 + f * 22
            frame[my : my + 8, rx + 12 : rx + 58] = WHITE
        path = frames_dir / f"frame_{f:06d}.jpg"
        cv2.imwrite(str(path), frame)
        frames.append(
            {"index": f, "timestamp_ms": float(f * 200), "path": str(path), "video_index": 0}
        )
    index_path = run_dir / StageId.S2_FRAMES.value / "frame_index.json"
    index_path.write_text(json.dumps({"sample_fps": 5.0, "frames": frames}), encoding="utf-8")


def test_poster_excluded_and_never_tracked_during_reid(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_poster_player_index(run_dir)

    # First pass: discover identities. The rigid poster MUST be excluded.
    params0 = StageParams()
    manifest0 = _manifest(run_dir, params0)
    with pytest.raises(PlayerPickRequired):
        run_s3_identify_player(
            run_dir, params0, manifest0, detector=FakeBlobDetector(), pose_estimator=ContentPose()
        )

    stage_dir = run_dir / StageId.S3_PLAYER.value
    discovered = json.loads((stage_dir / "player_track.json").read_text(encoding="utf-8"))
    v0 = next(e for e in discovered["identities"] if e["video_index"] == 0)
    assert len(v0["identities"]) == 1, "poster must NOT be offered as a candidate identity"
    player_id = v0["identities"][0]["identity_id"]

    # Second pass: pick the player; re-ID must never attach the poster.
    params = StageParams(picks={0: player_id})
    manifest = _manifest(run_dir, params)
    run_s3_identify_player(
        run_dir, params, manifest, detector=FakeBlobDetector(), pose_estimator=ContentPose()
    )

    payload = json.loads((stage_dir / "player_track.json").read_text(encoding="utf-8"))
    assert payload["tracks"], "the real player must still be tracked"
    for t in payload["tracks"]:
        cx = t["bbox"]["x"] + t["bbox"]["w"] / 2
        # Player lives on the right (cx ~ >410); poster center is ~ <360.
        assert cx > 375, "a track frame landed on the poster"
    # The gap frame (player absent) must not be re-acquired onto the poster.
    tracked_frames = {t["frame_index"] for t in payload["tracks"]}
    assert 5 not in tracked_frames
