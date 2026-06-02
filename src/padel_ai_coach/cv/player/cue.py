from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlayerCue:
    name: str
    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]


# Broad blue range. Matches both shirts and bright wall-poster branding,
# so it should only be used when posters are excluded by the court ROI.
BLUE_SHIRT = PlayerCue("blue", (90, 40, 40), (130, 255, 255))

# Dark-navy shirt. The high cap on Value (120) separates a dark navy shirt
# from the bright, high-value blue used on INTERPADEL wall posters.
NAVY_SHIRT = PlayerCue("navy", (100, 50, 20), (130, 255, 120))

_PRESETS = {
    "blue": BLUE_SHIRT,
    "navy": NAVY_SHIRT,
}


def cue_from_preset(preset: str) -> PlayerCue:
    return _PRESETS.get(preset, BLUE_SHIRT)


def resolve_cue(
    preset: str,
    hsv_low: tuple[int, int, int] | None = None,
    hsv_high: tuple[int, int, int] | None = None,
) -> PlayerCue:
    """Build the active cue, preferring explicit HSV overrides over the preset."""
    if hsv_low is not None and hsv_high is not None:
        return PlayerCue("custom", tuple(hsv_low), tuple(hsv_high))
    return cue_from_preset(preset)
