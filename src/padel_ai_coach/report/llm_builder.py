"""LLM-powered coaching report builder (ARCH-006 optional dependency).

Sends structured analysis metrics to an LLM and receives a CoachingReport-shaped
JSON response. Falls back to the rule-based builder when the LLM extra is not
installed or the API call fails.

The LLM never sees video frames — only the structured metric JSON from S4.
All output is validated against the ARCH-004 schema before acceptance.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from padel_ai_coach.report.builder import build_report as build_report_rules
from padel_ai_coach.report.models import CoachingReport, ShootingTip
from padel_ai_coach.report.validator import validate_coaching_report
from padel_ai_coach.shared.manifest import utc_now_iso

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a professional padel doubles coach writing a structured coaching report \
for an amateur or intermediate player. You receive structured computer-vision \
metrics from a match video analysis pipeline.

RULES (mandatory):
- Write in Russian.
- Be direct and specific. No empty praise, no vague encouragement.
- Every observation MUST reference concrete metric values or timestamps.
- If a domain has confidence "insufficient_footage", say so honestly — do not \
  invent observations.
- key_errors: 1-5 items, priority_rank 1 = most important. Each MUST have \
  observation (with description and time_range if available), game_impact \
  (why it hurts doubles play), and fix_drill (concrete drill prescription).
- monthly_plan: 3-5 priority_zones with zone, focus, weekly_goal.
- training_recommendations: split into wall_solo_drills and pair_drills.
- analysis_blocks: exactly 6 blocks (ready_position, footwork, stroke_technique, \
  grip, positioning_tactics, biomechanics_injury_prevention). Each has summary, \
  observations list, and confidence (high/medium/low/insufficient_footage).
- diagnosis: verdict (one-paragraph summary), technique_level, stability \
  (unstable/mixed/consistent).
- shooting_guide: list of tips for better filming next time.

OUTPUT FORMAT: Return ONLY valid JSON matching the CoachingReport schema. \
No markdown, no explanation, no code fences. Just the JSON object.
"""


def _build_user_prompt(
    run_id: str,
    analysis: dict,
    track_summary: dict | None,
    player_level: str,
) -> str:
    """Build the user message with all structured data the LLM needs."""
    payload = {
        "run_id": run_id,
        "player_level": player_level,
        "match_format": "doubles",
        "analysis": analysis,
    }
    if track_summary:
        payload["track_summary"] = track_summary
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _call_llm(system: str, user: str) -> str | None:
    """Call the OpenAI-compatible API. Returns raw response text or None."""
    try:
        import openai  # noqa: F811
    except ImportError:
        logger.info("openai package not installed — LLM builder unavailable")
        return None

    api_key = os.environ.get("PADEL_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("No API key found (PADEL_OPENAI_API_KEY / OPENAI_API_KEY)")
        return None

    base_url = os.environ.get("PADEL_OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    model = os.environ.get("PADEL_LLM_MODEL", "gpt-4o-mini")

    client_kwargs: dict = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    try:
        client = openai.OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content
    except Exception:
        logger.exception("LLM API call failed")
        return None


def _parse_and_validate(raw: str, run_id: str) -> CoachingReport | None:
    """Parse LLM response JSON and validate against ARCH-004 schema."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("LLM returned invalid JSON")
        return None

    # Inject metadata fields the LLM might not set correctly
    if "metadata" not in data:
        data["metadata"] = {}
    meta = data["metadata"]
    meta["schema_version"] = "1.0.0"
    meta["generated_at"] = utc_now_iso()
    meta["source_run_id"] = run_id
    meta.setdefault("match_format", "doubles")
    meta.setdefault("language", "ru")
    if "camera_assessment" not in meta:
        meta["camera_assessment"] = {
            "angle_description": "LLM-generated report",
            "sufficient_for_analysis": True,
            "limited_domains": [],
        }
    if "limited_domains" not in meta["camera_assessment"]:
        meta["camera_assessment"]["limited_domains"] = []

    try:
        validate_coaching_report(data)
        return CoachingReport.model_validate(data)
    except Exception:
        logger.warning("LLM output failed schema validation", exc_info=True)
        return None


def build_report_llm(
    run_id: str,
    analysis: dict,
    player_level: str = "intermediate",
    *,
    track_summary: dict | None = None,
) -> CoachingReport:
    """Build a coaching report using an LLM, with rule-based fallback.

    Per ARCH-006: if the LLM is unavailable or output fails validation after
    one retry, falls back to the deterministic rule-based builder.
    """
    user_prompt = _build_user_prompt(run_id, analysis, track_summary, player_level)

    for attempt in range(2):
        raw = _call_llm(_SYSTEM_PROMPT, user_prompt)
        if raw is None:
            break
        report = _parse_and_validate(raw, run_id)
        if report is not None:
            logger.info("LLM report validated successfully (attempt %d)", attempt + 1)
            return report
        logger.warning("LLM attempt %d failed validation, retrying", attempt + 1)

    logger.info("Falling back to rule-based report builder")
    return build_report_rules(run_id, analysis, player_level, track_summary=track_summary)


def run_s5_generate_report_llm(run_dir: Path, run_id: str) -> Path:
    """S5 entry point using LLM builder with rule-based fallback."""
    analysis = json.loads(
        (run_dir / "s4-analyze-technique" / "analysis_summary.json").read_text(encoding="utf-8")
    )
    stage_dir = run_dir / "s5-generate-report"
    stage_dir.mkdir(parents=True, exist_ok=True)

    track_summary: dict | None = None
    track_path = run_dir / "s3-identify-player" / "player_track.json"
    if track_path.exists():
        track_data = json.loads(track_path.read_text(encoding="utf-8"))
        track_summary = track_data.get("summary")

    report = build_report_llm(run_id, analysis, track_summary=track_summary)
    out = stage_dir / "coaching_report.json"
    out.write_text(
        json.dumps(report.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out
