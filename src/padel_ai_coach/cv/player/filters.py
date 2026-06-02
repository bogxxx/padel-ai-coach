from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CourtRoiMask:
    """Zeros out the top fraction of an appearance mask.

    Indoor padel footage frames branded glass-wall posters in the upper band.
    Dropping that band before component analysis stops the tracker from locking
    onto a life-size player figure printed on a wall banner.
    """

    def __init__(self, top_exclude: float = 0.35):
        self.top_exclude = float(top_exclude)

    def top_cut(self, frame_h: int) -> int:
        return int(frame_h * self.top_exclude)

    def apply(self, mask: np.ndarray) -> np.ndarray:
        cut = self.top_cut(mask.shape[0])
        if cut <= 0:
            return mask
        out = mask.copy()
        out[:cut, :] = 0
        return out


@dataclass
class BboxGeometryFilter:
    """Rejects candidate boxes that cannot plausibly be a single person.

    ``aspect`` is height / width. The default bounds reject both the wide,
    flat blobs produced when wall branding merges with the court and the giant
    half-screen contours produced when clothing, court, and posters connect.
    """

    max_bbox_area_ratio: float = 0.15
    min_aspect: float = 0.25
    max_aspect: float = 4.0
    min_person_height_ratio: float = 0.08
    min_top_edge_ratio: float = 0.05

    def accept(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        frame_w: int,
        frame_h: int,
    ) -> tuple[bool, str | None]:
        if w <= 0 or h <= 0:
            return False, "degenerate_bbox"
        frame_area = float(frame_w * frame_h)
        area = float(w * h)
        if frame_area > 0 and area > self.max_bbox_area_ratio * frame_area:
            return False, "oversized_bbox"
        aspect = h / w
        if aspect < self.min_aspect or aspect > self.max_aspect:
            return False, "bad_aspect"
        if h < self.min_person_height_ratio * frame_h:
            return False, "too_short"
        if y < self.min_top_edge_ratio * frame_h:
            return False, "poster_prior_top_edge"
        return True, None
