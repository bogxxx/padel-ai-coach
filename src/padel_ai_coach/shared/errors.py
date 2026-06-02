class PipelineError(Exception):
    """Base pipeline error."""


class StageInputError(PipelineError):
    """Required stage input artifact is missing or invalid."""


class PlayerIdentificationError(PipelineError):
    """Player tracking confidence below threshold."""


class PlayerPickRequired(PipelineError):
    """The coached player must be picked from the candidate gallery.

    This is an EXPECTED halt, not a crash: S3 detected and clustered people
    into per-video identities and wrote a candidate gallery, but no ``--pick``
    was supplied so the coached player cannot be identified yet. The message
    points at the gallery directory and lists the available identity ids per
    video plus the exact ``--pick`` syntax.
    """
