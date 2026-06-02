import numpy as np

from padel_ai_coach.cv.player.cue import BLUE_SHIRT
from padel_ai_coach.cv.player.tracker import AppearancePlayerTracker

W, H = 400, 600
BLUE = (255, 0, 0)  # BGR -> pure blue, matches BLUE_SHIRT cue
SENTINEL_RED = (0, 0, 255)  # marks the real person for the fake validator


class FakePersonValidator:
    """Offline stand-in for MediaPipe: a crop is a person only if it carries the
    sentinel red marker. The wall poster (pure blue) never validates."""

    def is_person(self, roi_bgr: np.ndarray) -> bool:
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        red = (roi_bgr[:, :, 2] > 200) & (roi_bgr[:, :, 0] < 60) & (roi_bgr[:, :, 1] < 60)
        return bool(red.any())


def _poster_and_person_frame() -> np.ndarray:
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    # Poster: larger blue figure printed on a wall banner, below the masked band.
    frame[220:440, 250:340] = BLUE
    # Person: smaller blue shirt on the left, lower in frame, with the sentinel.
    frame[350:540, 60:130] = BLUE
    frame[442:448, 92:98] = SENTINEL_RED
    return frame


def test_tracker_ignores_poster_and_locks_person():
    tracker = AppearancePlayerTracker(BLUE_SHIRT, pose_validator=FakePersonValidator())
    frame = _poster_and_person_frame()
    result = tracker.track_frame(frame, frame_index=0, timestamp_ms=0.0)

    assert result.bbox is not None
    assert result.pose_validated is True
    cx = result.bbox.x + result.bbox.w / 2
    # Person is on the left half; poster is on the right half.
    assert cx < W / 2
    assert result.player_id_confidence > 0.0


def test_reset_clears_continuity_anchor():
    tracker = AppearancePlayerTracker(BLUE_SHIRT, pose_validator=FakePersonValidator())
    frame = _poster_and_person_frame()
    tracker.track_frame(frame, 0, 0.0)
    assert tracker._last_center is not None
    tracker.reset()
    assert tracker._last_center is None


def test_seed_locks_first_frame_to_nearest_candidate():
    tracker = AppearancePlayerTracker(BLUE_SHIRT, pose_validator=FakePersonValidator())
    frame = _poster_and_person_frame()
    # Seed overlapping the poster forces the first-frame lock onto it.
    tracker.reset(seed_bbox=(250, 220, 90, 220))
    result = tracker.track_frame(frame, 0, 0.0)
    assert result.bbox is not None
    cx = result.bbox.x + result.bbox.w / 2
    assert cx > W / 2
