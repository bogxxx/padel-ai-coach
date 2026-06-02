from __future__ import annotations

from collections import deque

import numpy as np


class StaticRegionTracker:
    """Flags a tracked region that does not move over a sliding window.

    A printed player figure on a wall poster produces a bbox whose center barely
    moves frame to frame. When the standard deviation of recent centers drops
    below ``std_threshold`` pixels over a full window, the region is treated as
    static (poster-like) so the caller can penalize confidence and avoid
    anchoring continuity to it.
    """

    def __init__(self, window: int = 30, std_threshold: float = 5.0):
        self.window = int(window)
        self.std_threshold = float(std_threshold)
        self._centers: deque[tuple[float, float]] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._centers.clear()

    def update(self, center: tuple[float, float] | None) -> bool:
        if center is not None:
            self._centers.append((float(center[0]), float(center[1])))
        return self.is_static()

    def is_static(self) -> bool:
        if len(self._centers) < self.window:
            return False
        arr = np.asarray(self._centers, dtype=np.float64)
        return bool(arr[:, 0].std() < self.std_threshold and arr[:, 1].std() < self.std_threshold)
