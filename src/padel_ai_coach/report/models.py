from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class TimeRange(BaseModel):
    start: str
    end: str


class Observation(BaseModel):
    text: str
    time_range: TimeRange | None = None


class AnalysisBlock(BaseModel):
    summary: str
    observations: list[Observation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low", "insufficient_footage"]


class CameraAssessment(BaseModel):
    angle_description: str
    sufficient_for_analysis: bool
    limited_domains: list[str] = Field(default_factory=list)


class Metadata(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    generated_at: str
    source_run_id: str
    player_level: Literal["amateur", "intermediate"]
    match_format: Literal["doubles"] = "doubles"
    language: str = "ru"
    camera_assessment: CameraAssessment


class Diagnosis(BaseModel):
    verdict: str
    technique_level: str
    stability: Literal["unstable", "mixed", "consistent"]


class KeyErrorObservation(BaseModel):
    description: str
    time_range: TimeRange | None = None


class KeyError(BaseModel):
    priority_rank: int = Field(ge=1, le=5)
    observation: KeyErrorObservation
    game_impact: str
    fix_drill: str


class PriorityZone(BaseModel):
    zone: str
    focus: str
    weekly_goal: str


class MonthlyPlan(BaseModel):
    priority_zones: list[PriorityZone] = Field(min_length=3, max_length=5)


class Drill(BaseModel):
    name: str
    instructions: str


class TrainingRecommendations(BaseModel):
    wall_solo_drills: list[Drill] = Field(default_factory=list)
    pair_drills: list[Drill] = Field(default_factory=list)


class AnalysisBlocks(BaseModel):
    ready_position: AnalysisBlock
    footwork: AnalysisBlock
    stroke_technique: AnalysisBlock
    grip: AnalysisBlock
    positioning_tactics: AnalysisBlock
    biomechanics_injury_prevention: AnalysisBlock


class ShootingTip(BaseModel):
    tip: str
    reason: str


class CoachingReport(BaseModel):
    metadata: Metadata
    diagnosis: Diagnosis
    key_errors: list[KeyError] = Field(min_length=1, max_length=5)
    monthly_plan: MonthlyPlan
    training_recommendations: TrainingRecommendations
    analysis_blocks: AnalysisBlocks
    shooting_guide: list[ShootingTip] | None = None

    def to_json_dict(self) -> dict:
        return self.model_dump(mode="json")
