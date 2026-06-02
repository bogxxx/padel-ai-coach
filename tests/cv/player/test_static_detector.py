from padel_ai_coach.cv.player.static_detector import StaticRegionTracker


def test_fixed_center_flagged_static_after_window():
    tracker = StaticRegionTracker(window=30, std_threshold=5.0)
    result = False
    for _ in range(30):
        result = tracker.update((100.0, 200.0))
    assert result is True
    assert tracker.is_static() is True


def test_not_static_before_window_fills():
    tracker = StaticRegionTracker(window=30, std_threshold=5.0)
    for _ in range(29):
        assert tracker.update((100.0, 200.0)) is False


def test_moving_region_not_static():
    tracker = StaticRegionTracker(window=30, std_threshold=5.0)
    result = True
    for i in range(60):
        result = tracker.update((100.0 + i * 4.0, 200.0 + i * 4.0))
    assert result is False


def test_reset_clears_history():
    tracker = StaticRegionTracker(window=30, std_threshold=5.0)
    for _ in range(30):
        tracker.update((100.0, 200.0))
    assert tracker.is_static() is True
    tracker.reset()
    assert tracker.is_static() is False
