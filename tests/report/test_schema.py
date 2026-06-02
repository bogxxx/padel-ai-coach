from pathlib import Path

from padel_ai_coach.report.validator import validate_coaching_report
from padel_ai_coach.report.models import CoachingReport, Metadata, Diagnosis, MonthlyPlan, TrainingRecommendations, AnalysisBlocks, AnalysisBlock, CameraAssessment, KeyError, KeyErrorObservation, PriorityZone, Drill


def test_schema_loads():
    from padel_ai_coach.report.validator import load_schema
    schema = load_schema()
    assert schema["title"] == "CoachingReport"


def test_minimal_report_validates():
    report = CoachingReport(
        metadata=Metadata(
            generated_at="2026-06-02T12:00:00Z",
            source_run_id="test-run",
            player_level="intermediate",
            camera_assessment=CameraAssessment(
                angle_description="test",
                sufficient_for_analysis=True,
            ),
        ),
        diagnosis=Diagnosis(
            verdict="test",
            technique_level="intermediate",
            stability="mixed",
        ),
        key_errors=[
            KeyError(
                priority_rank=1,
                observation=KeyErrorObservation(description="test error"),
                game_impact="impact",
                fix_drill="drill",
            )
        ],
        monthly_plan=MonthlyPlan(
            priority_zones=[
                PriorityZone(zone="a", focus="b", weekly_goal="c"),
                PriorityZone(zone="d", focus="e", weekly_goal="f"),
                PriorityZone(zone="g", focus="h", weekly_goal="i"),
            ]
        ),
        training_recommendations=TrainingRecommendations(
            wall_solo_drills=[Drill(name="w", instructions="i")],
            pair_drills=[Drill(name="p", instructions="i")],
        ),
        analysis_blocks=AnalysisBlocks(
            ready_position=AnalysisBlock(summary="s", confidence="medium"),
            footwork=AnalysisBlock(summary="s", confidence="medium"),
            stroke_technique=AnalysisBlock(summary="s", confidence="medium"),
            grip=AnalysisBlock(summary="s", confidence="insufficient_footage"),
            positioning_tactics=AnalysisBlock(summary="s", confidence="low"),
            biomechanics_injury_prevention=AnalysisBlock(summary="s", confidence="medium"),
        ),
    )
    validate_coaching_report(report)
