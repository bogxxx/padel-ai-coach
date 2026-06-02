class PipelineError(Exception):
    """Base pipeline error."""


class StageInputError(PipelineError):
    """Required stage input artifact is missing or invalid."""


class PlayerIdentificationError(PipelineError):
    """Player tracking confidence below threshold."""
