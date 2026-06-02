from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlayerCue:
    name: str
    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]


BLUE_SHIRT = PlayerCue("blue", (90, 40, 40), (130, 255, 255))


def cue_from_preset(preset: str) -> PlayerCue:
    if preset == "blue":
        return BLUE_SHIRT
    return BLUE_SHIRT
