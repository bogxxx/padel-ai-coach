import itertools

from padel_ai_coach.cv.player.confidence import compute_frame_confidence, evaluate_gates
from padel_ai_coach.shared.manifest import StageParams


def test_confidence_always_in_unit_interval():
    counts = [0, 1, 2, 4, 8]
    gaps = [-0.5, 0.0, 0.04, 0.05, 0.15, 0.9]
    areas = [0.01, 0.1, 0.2, 0.9]
    for cc, gap, pose_valid, static, area in itertools.product(
        counts, gaps, [True, False], [True, False], areas
    ):
        conf = compute_frame_confidence(cc, gap, pose_valid, static, area)
        assert 0.0 <= conf <= 1.0


def test_no_pose_valid_candidate_is_zero():
    assert compute_frame_confidence(1, 1.0, pose_valid=False, static=False, bbox_area_ratio=0.05) == 0.0


def test_single_pose_valid_candidate_high():
    conf = compute_frame_confidence(1, 1.0, pose_valid=True, static=False, bbox_area_ratio=0.05)
    assert conf >= 0.8


def test_multi_candidate_small_gap_is_ambiguous():
    conf = compute_frame_confidence(2, 0.04, pose_valid=True, static=False, bbox_area_ratio=0.05)
    assert conf < 0.7


def test_multi_candidate_clear_gap_above_ambiguous_band():
    clear = compute_frame_confidence(2, 0.2, pose_valid=True, static=False, bbox_area_ratio=0.05)
    moderate = compute_frame_confidence(2, 0.07, pose_valid=True, static=False, bbox_area_ratio=0.05)
    assert clear > moderate


def test_gates_fail_on_996_ambiguous_ratio():
    # The user's real run: 1048/1052 frames ambiguous.
    summary = {
        "mean_confidence": 0.82,
        "p10_confidence": 0.7,
        "ambiguous_frame_ratio": 0.996,
        "tracked_frame_ratio": 0.95,
        "videos": [],
    }
    passed, reasons = evaluate_gates(summary, StageParams())
    assert passed is False
    assert any("ambiguous_frame_ratio" in r for r in reasons)


def test_gates_pass_when_all_metrics_healthy():
    summary = {
        "mean_confidence": 0.84,
        "p10_confidence": 0.72,
        "ambiguous_frame_ratio": 0.1,
        "tracked_frame_ratio": 0.9,
        "videos": [
            {"video_index": 0, "mean_confidence": 0.85, "tracked_frames": 90, "total_frames": 100},
        ],
    }
    passed, reasons = evaluate_gates(summary, StageParams())
    assert passed is True
    assert reasons == []


def test_per_video_gate_flags_weak_clip():
    summary = {
        "mean_confidence": 0.84,
        "p10_confidence": 0.72,
        "ambiguous_frame_ratio": 0.1,
        "tracked_frame_ratio": 0.9,
        "videos": [
            {"video_index": 2, "mean_confidence": 0.4, "tracked_frames": 10, "total_frames": 100},
        ],
    }
    passed, reasons = evaluate_gates(summary, StageParams())
    assert passed is False
    assert any("video 2" in r for r in reasons)
