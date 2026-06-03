from pathlib import Path

from padel_ai_coach.report.dashboard_html import DashboardContext, EvidenceFrame, render_dashboard, write_dashboard
from padel_ai_coach.report.models import (
    AnalysisBlock,
    AnalysisBlocks,
    CameraAssessment,
    CoachingReport,
    Diagnosis,
    Drill,
    KeyError,
    KeyErrorObservation,
    Metadata,
    MonthlyPlan,
    PriorityZone,
    TrainingRecommendations,
)
from padel_ai_coach.report.validator import validate_coaching_report


def _minimal_report() -> dict:
    report = CoachingReport(
        metadata=Metadata(
            generated_at="2026-06-03T12:00:00Z",
            source_run_id="test-run",
            player_level="intermediate",
            camera_assessment=CameraAssessment(
                angle_description="test",
                sufficient_for_analysis=True,
            ),
        ),
        diagnosis=Diagnosis(
            verdict="test verdict",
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
            biomechanics_injury_prevention=AnalysisBlock(summary="s", confidence="high"),
        ),
    )
    validate_coaching_report(report)
    return report.model_dump(mode="json", exclude_none=True)


def test_render_dashboard_contains_sections(tmp_path: Path) -> None:
    ctx = DashboardContext(
        title="Test",
        subtitle="sub",
        run_id="test-run",
        report=_minimal_report(),
        track_summary={"passed_gates": False, "tracked_frame_ratio": 0.5},
        analysis_stats={"pose_frames_analyzed": 10},
        evidence=[EvidenceFrame(src="../x.jpg", caption="cap")],
        sibling_links=[("Клип 0", "v00.html")],
        scope="combined",
    )
    html = render_dashboard(ctx)
    assert "Ключевые ошибки" in html
    assert "test-run" in html
    assert "test error" in html
    out = tmp_path / "dash.html"
    write_dashboard(out, ctx)
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
