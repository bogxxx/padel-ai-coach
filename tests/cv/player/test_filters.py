import numpy as np

from padel_ai_coach.cv.player.filters import BboxGeometryFilter, CourtRoiMask

FRAME_W, FRAME_H = 400, 600


def test_giant_bbox_rejected():
    flt = BboxGeometryFilter(max_bbox_area_ratio=0.15)
    # Half-screen box: area is way over 15% of the frame.
    ok, reason = flt.accept(0, 100, 300, 400, FRAME_W, FRAME_H)
    assert ok is False
    assert reason == "oversized_bbox"


def test_banner_aspect_rejected():
    flt = BboxGeometryFilter()
    # Wide, flat blob from merged wall branding: aspect h/w well below the floor.
    ok, reason = flt.accept(0, 300, 380, 50, FRAME_W, FRAME_H)
    assert ok is False
    assert reason == "bad_aspect"


def test_short_blob_rejected():
    flt = BboxGeometryFilter(min_person_height_ratio=0.08)
    ok, reason = flt.accept(50, 300, 40, 20, FRAME_W, FRAME_H)
    assert ok is False
    assert reason == "too_short"


def test_top_edge_poster_prior_rejected():
    flt = BboxGeometryFilter(min_top_edge_ratio=0.05)
    # Top edge above 5% of frame height -> poster prior.
    ok, reason = flt.accept(50, 5, 60, 200, FRAME_W, FRAME_H)
    assert ok is False
    assert reason == "poster_prior_top_edge"


def test_plausible_person_accepted():
    flt = BboxGeometryFilter()
    ok, reason = flt.accept(50, 300, 60, 180, FRAME_W, FRAME_H)
    assert ok is True
    assert reason is None


def test_court_roi_excludes_top_band():
    mask = np.full((FRAME_H, FRAME_W), 255, dtype=np.uint8)
    out = CourtRoiMask(top_exclude=0.35).apply(mask)
    cut = int(FRAME_H * 0.35)
    assert out[: cut - 1, :].sum() == 0
    assert out[cut + 1 :, :].sum() > 0
