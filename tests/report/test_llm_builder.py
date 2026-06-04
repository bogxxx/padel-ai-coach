"""Tests for the LLM coaching report builder (ARCH-006).

All tests run without the openai package installed — they verify the fallback
path and the parse/validate logic with mock responses.
"""
from __future__ import annotations

import json
from unittest.mock import patch

from padel_ai_coach.report.llm_builder import (
    _parse_and_validate,
    build_report_llm,
)
from padel_ai_coach.report.validator import validate_coaching_report


def _minimal_analysis() -> dict:
    """Minimal S4 analysis summary for testing."""
    block = {"domain": "ready_position", "confidence": "medium", "observations": []}
    return {
        "pose_frames_analyzed": 10,
        "frames_skipped_low_confidence": 0,
        "camera_mode": "static",
        "visibility_notes": [],
        "domains": {
            "ready_position": {**block, "domain": "ready_position"},
            "footwork": {**block, "domain": "footwork"},
            "stroke_technique": {**block, "domain": "stroke_technique"},
            "grip": {**block, "domain": "grip", "confidence": "insufficient_footage"},
            "positioning_tactics": {**block, "domain": "positioning_tactics", "confidence": "low"},
            "biomechanics_injury_prevention": {**block, "domain": "biomechanics_injury_prevention"},
        },
    }


def _valid_report_json(run_id: str = "test-run") -> str:
    """A valid CoachingReport JSON string that passes schema validation."""
    return json.dumps({
        "metadata": {
            "schema_version": "1.0.0",
            "generated_at": "2026-06-03T12:00:00Z",
            "source_run_id": run_id,
            "player_level": "intermediate",
            "match_format": "doubles",
            "language": "ru",
            "camera_assessment": {
                "angle_description": "test",
                "sufficient_for_analysis": True,
                "limited_domains": [],
            },
        },
        "diagnosis": {
            "verdict": "Test verdict.",
            "technique_level": "intermediate",
            "stability": "mixed",
        },
        "key_errors": [{
            "priority_rank": 1,
            "observation": {"description": "Test error"},
            "game_impact": "Test impact",
            "fix_drill": "Test drill",
        }],
        "monthly_plan": {
            "priority_zones": [
                {"zone": "A", "focus": "B", "weekly_goal": "C"},
                {"zone": "D", "focus": "E", "weekly_goal": "F"},
                {"zone": "G", "focus": "H", "weekly_goal": "I"},
            ],
        },
        "training_recommendations": {
            "wall_solo_drills": [{"name": "W", "instructions": "I"}],
            "pair_drills": [{"name": "P", "instructions": "I"}],
        },
        "analysis_blocks": {
            "ready_position": {"summary": "s", "observations": [], "confidence": "medium"},
            "footwork": {"summary": "s", "observations": [], "confidence": "medium"},
            "stroke_technique": {"summary": "s", "observations": [], "confidence": "medium"},
            "grip": {"summary": "s", "observations": [], "confidence": "insufficient_footage"},
            "positioning_tactics": {"summary": "s", "observations": [], "confidence": "low"},
            "biomechanics_injury_prevention": {"summary": "s", "observations": [], "confidence": "medium"},
        },
    })


def test_parse_and_validate_accepts_valid_json():
    raw = _valid_report_json("test-run")
    report = _parse_and_validate(raw, "test-run")
    assert report is not None
    assert report.metadata.source_run_id == "test-run"


def test_parse_and_validate_rejects_invalid_json():
    report = _parse_and_validate("not json at all", "test-run")
    assert report is None


def test_parse_and_validate_rejects_schema_violation():
    # Missing required key_errors
    raw = json.dumps({"metadata": {}, "diagnosis": {}})
    report = _parse_and_validate(raw, "test-run")
    assert report is None


def test_fallback_to_rule_based_when_llm_unavailable():
    """When _call_llm returns None, build_report_llm falls back to rules."""
    analysis = _minimal_analysis()
    with patch("padel_ai_coach.report.llm_builder._call_llm", return_value=None):
        report = build_report_llm("test-run", analysis)
    # Should produce a valid report via the rule-based fallback
    validate_coaching_report(report)
    assert report.metadata.source_run_id == "test-run"


def test_llm_success_path():
    """When _call_llm returns valid JSON, it is used directly."""
    analysis = _minimal_analysis()
    valid_json = _valid_report_json("test-run")
    with patch("padel_ai_coach.report.llm_builder._call_llm", return_value=valid_json):
        report = build_report_llm("test-run", analysis)
    validate_coaching_report(report)
    assert report.diagnosis.verdict == "Test verdict."


def test_llm_retry_then_fallback():
    """When LLM returns invalid JSON twice, falls back to rules."""
    analysis = _minimal_analysis()
    with patch("padel_ai_coach.report.llm_builder._call_llm", return_value="bad json"):
        report = build_report_llm("test-run", analysis)
    # Should still produce a valid report via fallback
    validate_coaching_report(report)
