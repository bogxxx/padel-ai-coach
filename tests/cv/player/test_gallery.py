import json

import cv2
import numpy as np

from padel_ai_coach.cv.player.detector import PersonDetection
from padel_ai_coach.cv.player.gallery import build_candidate_gallery
from padel_ai_coach.cv.player.reid import MultiPersonTracker

H, W = 400, 600
RED = (0, 0, 255)
GREEN = (0, 255, 0)


class FakeBlobDetector:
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


def test_gallery_thumbnails_and_manifest(tmp_path):
    stage_dir = tmp_path / "s3-identify-player"
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True)
    detector = FakeBlobDetector()
    tracker = MultiPersonTracker(min_track_length=2, static_window_frames=30)

    frame_paths: dict[int, str] = {}
    tracker.reset(video_index=0)
    for f in range(4):
        boxes = [
            ((60 + f * 6, 200, 70, 170), RED),
            ((470 - f * 6, 160, 80, 200), GREEN),
        ]
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        for (x, y, w, h), color in boxes:
            frame[y : y + h, x : x + w] = color
        path = frames_dir / f"frame_{f:06d}.jpg"
        cv2.imwrite(str(path), frame)
        frame_paths[f] = str(path)
        tracker.update(f, detector.detect(frame), frame)

    identities = tracker.identities()
    assert len(identities) == 2
    identities_by_video = {0: identities}

    manifest_path = build_candidate_gallery(stage_dir, identities_by_video, frame_paths)
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["identities"]) == 2
    for entry in manifest["identities"]:
        assert entry["video_index"] == 0
        assert "identity_id" in entry
        assert "quality" in entry
        assert "representative_frame_index" in entry
        assert len(entry["mean_bbox"]) == 4
        # one thumbnail file per identity under video_00/
        thumb = stage_dir / "preview_frames" / "gallery" / "video_00" / f"identity_{entry['identity_id']:02d}.jpg"
        assert thumb.exists()
