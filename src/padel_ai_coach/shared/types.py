from __future__ import annotations

from enum import Enum

PIPELINE_VERSION = "0.5.0"


class StageId(str, Enum):
    S1_INGEST = "s1-ingest"
    S2_FRAMES = "s2-frames"
    S3_PLAYER = "s3-identify-player"
    S4_ANALYZE = "s4-analyze-technique"
    S5_REPORT = "s5-generate-report"
    S6_DASHBOARD = "s6-generate-dashboard"
    S7_COACH_DASHBOARD = "s7-coach-dashboard"

    @classmethod
    def ordered(cls) -> list[StageId]:
        return [
            cls.S1_INGEST,
            cls.S2_FRAMES,
            cls.S3_PLAYER,
            cls.S4_ANALYZE,
            cls.S5_REPORT,
            cls.S6_DASHBOARD,
            cls.S7_COACH_DASHBOARD,
        ]

    def index(self) -> int:
        return self.ordered().index(self)
