from __future__ import annotations

from enum import Enum

PIPELINE_VERSION = "0.2.0"


class StageId(str, Enum):
    S1_INGEST = "s1-ingest"
    S2_FRAMES = "s2-frames"
    S3_PLAYER = "s3-identify-player"
    S4_ANALYZE = "s4-analyze-technique"
    S5_REPORT = "s5-generate-report"

    @classmethod
    def ordered(cls) -> list[StageId]:
        return [
            cls.S1_INGEST,
            cls.S2_FRAMES,
            cls.S3_PLAYER,
            cls.S4_ANALYZE,
            cls.S5_REPORT,
        ]

    def index(self) -> int:
        return self.ordered().index(self)
