import types

import cv2
import numpy as np

from padel_ai_coach.cv.player.detector import PersonDetection
from padel_ai_coach.cv.player.reid import MultiPersonTracker, Track, merge_tracks, reacquire
from padel_ai_coach.cv.player.rigidity import RigidityClassifier

H, W = 400, 600
RED = (0, 0, 255)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

_BASE_LM = {
    11: (0.45, 0.30), 12: (0.55, 0.30), 13: (0.42, 0.45), 14: (0.58, 0.45),
    15: (0.40, 0.60), 16: (0.60, 0.60), 23: (0.46, 0.60), 24: (0.54, 0.60),
    25: (0.46, 0.78), 26: (0.54, 0.78), 27: (0.46, 0.95), 28: (0.54, 0.95),
}


def test_merge_tracks_unions_detections_time_ordered():
    sig = np.ones(48, dtype=np.float32)
    a = Track(identity_id=2, video_index=1)
    for fi in (10, 12, 14):
        a.add(fi, (5, 5, 20, 40), sig, 0.9)
    b = Track(identity_id=0, video_index=1)
    for fi in (1, 3, 5):
        b.add(fi, (7, 7, 20, 40), sig, 0.8)
    merged = merge_tracks([a, b])
    # Lowest id is kept; detections unioned and time-ordered.
    assert merged.identity_id == 0
    assert [fi for fi, _b, _s in merged.detections] == [1, 3, 5, 10, 12, 14]


def test_merge_tracks_dedupes_same_frame():
    sig = np.ones(48, dtype=np.float32)
    a = Track(identity_id=0, video_index=0)
    a.add(5, (0, 0, 10, 20), sig, 0.9)
    b = Track(identity_id=1, video_index=0)
    b.add(5, (1, 1, 10, 20), sig, 0.7)  # same frame -> one kept
    merged = merge_tracks([a, b])
    assert merged.length == 1


def test_merge_tracks_single_passthrough():
    t = Track(identity_id=3, video_index=0)
    t.add(1, (0, 0, 10, 20), np.ones(48, dtype=np.float32), 0.9)
    assert merge_tracks([t]) is t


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


class ContentPose:
    """Pose from a crop: white-marker row drives the pose phase; no marker -> rigid."""

    def process(self, crop):
        white = (crop[:, :, 0] > 200) & (crop[:, :, 1] > 200) & (crop[:, :, 2] > 200)
        if white.any():
            rows = np.where(white.any(axis=1))[0]
            phase = float(rows.mean()) / max(crop.shape[0], 1)
        else:
            phase = 0.5
        return types.SimpleNamespace(landmarks=_landmarks((phase - 0.5) * 0.6))


class FakeBlobDetector:
    """Detects solid colored rectangles in a synthetic frame (offline)."""

    def __init__(self, score=0.9, min_area=200):
        self.score = score
        self.min_area = min_area

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
        num, _labels, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        dets = []
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                continue
            dets.append(
                PersonDetection(
                    bbox=(
                        int(stats[i, cv2.CC_STAT_LEFT]),
                        int(stats[i, cv2.CC_STAT_TOP]),
                        int(stats[i, cv2.CC_STAT_WIDTH]),
                        int(stats[i, cv2.CC_STAT_HEIGHT]),
                    ),
                    score=self.score,
                )
            )
        return dets


def _frame(boxes):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for (x, y, w, h), color in boxes:
        frame[y : y + h, x : x + w] = color
    return frame


def test_two_people_cluster_into_two_identities():
    tracker = MultiPersonTracker(static_window_frames=3, static_motion_px=2.0, min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(5):
        boxes = [
            ((60 + f * 6, 180 + f * 6, 70, 180), RED),    # moving person A (left)
            ((470 - f * 6, 160 + f * 6, 80, 200), GREEN),  # moving person B (right)
        ]
        frame = _frame(boxes)
        tracker.update(f, detector.detect(frame), frame)

    ids = tracker.identities()
    assert len(ids) == 2
    centers_x = sorted((t.mean_bbox[0] + t.mean_bbox[2] / 2) for t in ids)
    assert centers_x[0] < W / 2 < centers_x[1]


def test_motionless_poster_excluded_from_identities():
    tracker = MultiPersonTracker(static_window_frames=4, static_motion_px=4.0, min_track_length=2)
    detector = FakeBlobDetector()
    poster_box = (300, 60, 70, 180)  # never moves
    for f in range(6):
        boxes = [
            ((60 + f * 8, 200, 70, 170), RED),  # moving real person
            (poster_box, GREEN),                # static wall poster
        ]
        frame = _frame(boxes)
        tracker.update(f, detector.detect(frame), frame)

    ids = tracker.identities()
    assert len(ids) == 1, "the motionless poster must be excluded"
    survivor = ids[0]
    assert survivor.motion_std >= 4.0
    # the survivor is the moving person, not the fixed poster center
    cx = survivor.mean_bbox[0] + survivor.mean_bbox[2] / 2
    assert cx < 300


def test_reacquire_matches_correct_person_after_gap():
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    # Build a red-person identity over a few frames.
    for f in range(3):
        boxes = [((60 + f * 5, 200, 70, 180), RED)]
        frame = _frame(boxes)
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox

    # After a gap the red person reappears alongside a green decoy.
    gap_boxes = [
        ((480, 150, 80, 190), GREEN),  # decoy, different color
        ((90, 205, 70, 180), RED),     # the real (red) person, moved
    ]
    gap_frame = _frame(gap_boxes)
    dets = detector.detect(gap_frame)
    idx = reacquire(picked, dets, gap_frame, prev_bbox, reid_similarity_min=0.4)
    assert idx is not None
    # Returned detection must be the RED person (left), not the green decoy.
    cx = dets[idx].bbox[0] + dets[idx].bbox[2] / 2
    assert cx < W / 2


def test_reacquire_returns_none_when_no_match():
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(3):
        frame = _frame([((60, 200, 70, 180), RED)])
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]

    # Only a green decoy present -> no appearance match passes the threshold.
    green_frame = _frame([((480, 150, 80, 190), GREEN)])
    dets = detector.detect(green_frame)
    idx = reacquire(picked, dets, green_frame, picked.last_bbox, reid_similarity_min=0.5)
    assert idx is None


def test_reacquire_rejects_cross_side_swap_without_high_similarity():
    """A moderate-similarity detection on the opposite side must not steal identity."""
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(4):
        boxes = [((60 + f * 4, 200, 70, 180), RED)]
        frame = _frame(boxes)
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox

    # Green decoy on the opposite (right) side — passes base sim threshold in some
    # lighting but must fail the cross-side swap guard (< reid_swap_similarity_min).
    swap_frame = _frame([((470, 190, 75, 185), GREEN)])
    dets = detector.detect(swap_frame)
    idx = reacquire(
        picked,
        dets,
        swap_frame,
        prev_bbox,
        reid_similarity_min=0.35,
        reid_swap_similarity_min=0.85,
    )
    assert idx is None


def test_reacquire_prefers_same_side_neighbor_over_cross_side_decoy():
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(4):
        frame = _frame([((60 + f * 4, 200, 70, 180), RED)])
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox

    both_frame = _frame(
        [
            ((95, 205, 70, 180), RED),      # correct side, small motion
            ((470, 190, 75, 185), GREEN),  # cross-side decoy
        ]
    )
    dets = detector.detect(both_frame)
    idx = reacquire(picked, dets, both_frame, prev_bbox, reid_similarity_min=0.35)
    assert idx is not None
    cx = dets[idx].bbox[0] + dets[idx].bbox[2] / 2
    assert cx < W / 2


def test_reacquire_rejects_excessive_center_jump():
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(3):
        frame = _frame([((60, 200, 70, 180), RED)])
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox

    # Same color but jumped far across the frame — beyond tightened max_dist.
    jump_frame = _frame([((420, 200, 70, 180), RED)])
    dets = detector.detect(jump_frame)
    idx = reacquire(
        picked,
        dets,
        jump_frame,
        prev_bbox,
        reid_similarity_min=0.35,
        reid_max_center_dist_ratio=0.12,
    )
    assert idx is None


def test_reacquire_gap_aware_jump_gate_scales_with_elapsed_frames():
    """A moderate same-color move is rejected at one step but accepted after a gap.

    A player cannot cross the court between two adjacent sampled frames, so a
    jump that is too far for ``frames_since_prev == 1`` must be rejected; the same
    jump becomes admissible once enough sampled-frame steps have elapsed.
    """
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(3):
        frame = _frame([((60, 200, 70, 180), RED)])
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox  # center ~ (95, 290)

    # Same color, same (left) side, center moved ~45 px to the right. That is
    # beyond the single-step allowance (0.05 * diag ≈ 36 px) but well within the
    # absolute ceiling (0.12 * diag ≈ 87 px).
    moved_frame = _frame([((105, 200, 70, 180), RED)])  # center x = 140
    dets = detector.detect(moved_frame)

    rejected = reacquire(
        picked,
        dets,
        moved_frame,
        prev_bbox,
        reid_similarity_min=0.35,
        frames_since_prev=1,
    )
    assert rejected is None, "a ~45px move is too far for a single sampled-frame step"

    accepted = reacquire(
        picked,
        dets,
        moved_frame,
        prev_bbox,
        reid_similarity_min=0.35,
        frames_since_prev=2,
    )
    assert accepted is not None, "the same move is admissible once a larger gap has elapsed"
    cx = dets[accepted].bbox[0] + dets[accepted].bbox[2] / 2
    assert cx < W / 2


def test_reacquire_absolute_ceiling_rejects_teleport_even_with_large_gap():
    """The absolute ceiling caps the gap scaling: no unbounded teleport."""
    tracker = MultiPersonTracker(min_track_length=2)
    detector = FakeBlobDetector()
    for f in range(3):
        frame = _frame([((60, 200, 70, 180), RED)])
        tracker.update(f, detector.detect(frame), frame)
    picked = tracker.identities()[0]
    prev_bbox = picked.last_bbox  # center ~ (95, 290)

    # Same color, still on the left side, but center jumped ~155 px — beyond the
    # absolute ceiling (0.12 * diag ≈ 87 px). Even an enormous gap must not allow
    # this teleport, because the per-frame scaling is capped by the ceiling.
    teleport_frame = _frame([((215, 200, 70, 180), RED)])  # center x = 250 (< 300, left)
    dets = detector.detect(teleport_frame)

    idx = reacquire(
        picked,
        dets,
        teleport_frame,
        prev_bbox,
        reid_similarity_min=0.35,
        frames_since_prev=100,
    )
    assert idx is None


def test_rigid_poster_excluded_from_identities_under_camera_pan(tmp_path):
    """A panning poster (moves in image space, but rigid pose) is excluded."""
    detector = FakeBlobDetector()
    tracker = MultiPersonTracker(min_track_length=2, static_window_frames=30)
    frame_paths: dict[int, str] = {}
    tracker.reset(video_index=0)

    for f in range(6):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        # Poster: GREEN, no marker, PANS across the frame (camera motion).
        poster = (70 + f * 6, 120, 70, 180)
        px, py, pw, ph = poster
        frame[py : py + ph, px : px + pw] = GREEN
        # Player: RED, also pans, with a white marker that moves -> pose changes.
        player = (420 + f * 6, 140, 80, 190)
        rx, ry, rw, rh = player
        frame[ry : ry + rh, rx : rx + rw] = RED
        marker_y = ry + 20 + f * 22
        frame[marker_y : marker_y + 8, rx + 10 : rx + rw - 10] = WHITE

        path = tmp_path / f"frame_{f:06d}.jpg"
        cv2.imwrite(str(path), frame)
        frame_paths[f] = str(path)
        tracker.update(f, detector.detect(frame), frame)

    all_tracks = tracker.all_tracks()
    assert len(all_tracks) == 2
    poster_track = min(all_tracks, key=lambda t: t.mean_bbox[0])
    player_track = max(all_tracks, key=lambda t: t.mean_bbox[0])

    classifier = RigidityClassifier(ContentPose(), min_var=0.005)
    assert classifier.is_rigid(poster_track, frame_paths) is True
    assert classifier.is_rigid(player_track, frame_paths) is False

    # Without rigidity both survive; with rigidity the poster is dropped.
    assert len(tracker.identities()) == 2
    rigid_ids = {poster_track.identity_id}
    surviving = [t.identity_id for t in tracker.identities(rigid_ids=rigid_ids)]
    assert player_track.identity_id in surviving
    assert poster_track.identity_id not in surviving
