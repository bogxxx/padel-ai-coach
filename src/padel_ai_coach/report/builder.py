from __future__ import annotations

import json
from pathlib import Path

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
    Observation,
    PriorityZone,
    TimeRange,
    TrainingRecommendations,
)
from padel_ai_coach.report.validator import validate_coaching_report
from padel_ai_coach.shared.manifest import utc_now_iso


def _ms_to_timecode(ms: float) -> str:
    total = int(ms // 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _block_from_domain(data: dict) -> AnalysisBlock:
    observations = []
    for obs in data.get("observations", []):
        tr = None
        if obs.get("timestamp_ms") is not None:
            tc = _ms_to_timecode(float(obs["timestamp_ms"]))
            tr = TimeRange(start=tc, end=tc)
        observations.append(Observation(text=f"{obs['name']}: {obs['value']} — {obs.get('note', '')}".strip(), time_range=tr))
    conf = data.get("confidence", "medium")
    if conf == "insufficient_footage":
        summary = "Недостаточно данных с камеры для уверенной оценки."
    else:
        summary = observations[0].text if observations else "Наблюдений мало — нужен другой ракурс."
    return AnalysisBlock(summary=summary, observations=observations[:5], confidence=conf)


def build_report(run_id: str, analysis: dict, player_level: str = "intermediate") -> CoachingReport:
    domains = analysis["domains"]
    blocks = AnalysisBlocks(
        ready_position=_block_from_domain(domains["ready_position"]),
        footwork=_block_from_domain(domains["footwork"]),
        stroke_technique=_block_from_domain(domains["stroke_technique"]),
        grip=_block_from_domain(domains["grip"]),
        positioning_tactics=_block_from_domain(domains["positioning_tactics"]),
        biomechanics_injury_prevention=_block_from_domain(domains["biomechanics_injury_prevention"]),
    )

    limited = [k for k, v in domains.items() if v.get("confidence") == "insufficient_footage"]
    sufficient = len(limited) < 3

    key_errors: list[KeyError] = []
    rank = 1

    foot = domains["footwork"]
    for obs in foot.get("observations", []):
        if obs.get("name") == "split_step_events" and int(obs.get("value", 1)) == 0:
            tc = _ms_to_timecode(float(obs["timestamp_ms"]))
            key_errors.append(
                KeyError(
                    priority_rank=rank,
                    observation=KeyErrorObservation(
                        description=f"Split step не стабилен ({tc}).",
                        time_range=TimeRange(start=tc, end=tc),
                    ),
                    game_impact="Поздний первый шаг — опоздание к мячу и передача давления партнёру.",
                    fix_drill="3×3 мин: split step на каждый подброс мяча партнёром у сетки; акцент на приземление на носки.",
                )
            )
            rank += 1
            break

    ready = domains["ready_position"]
    for obs in ready.get("observations", []):
        if obs.get("name") == "upright_stance":
            tc = _ms_to_timecode(float(obs["timestamp_ms"]))
            key_errors.append(
                KeyError(
                    priority_rank=rank,
                    observation=KeyErrorObservation(
                        description=f"Игра на прямых ногах в ожидании ({tc}).",
                        time_range=TimeRange(start=tc, end=tc),
                    ),
                    game_impact="Медленный старт к низким мячам и слабая стабильность у стекла.",
                    fix_drill="Wall ready: у стенки — мяч от стекла, стойка с согнутыми коленями, ракетка перед корпусом.",
                )
            )
            rank += 1
            break

    bio = domains["biomechanics_injury_prevention"]
    for obs in bio.get("observations", []):
        if obs.get("name") == "max_elbow_extension_deg" and float(obs.get("value", 0)) > 165:
            tc = _ms_to_timecode(float(obs["timestamp_ms"]))
            key_errors.append(
                KeyError(
                    priority_rank=rank,
                    observation=KeyErrorObservation(
                        description=f"Переразгибание локтя до {obs['value']}° ({tc}).",
                        time_range=TimeRange(start=tc, end=tc),
                    ),
                    game_impact="Риск перегрузки локтя при повторяющихся ударах только за счёт руки.",
                    fix_drill="Shadow FH/BH: укороченный замах, финиш у плеча; 3×50 повторов без мяча.",
                )
            )
            rank += 1
            break

    if not key_errors:
        ts = "00:00:00"
        key_errors.append(
            KeyError(
                priority_rank=1,
                observation=KeyErrorObservation(
                    description="CV не выделил доминирующую ошибку — нужен дополнительный ракурс (бок/сзади).",
                ),
                game_impact="Без стабильного трекинга и ракурса точность разбора падает.",
                fix_drill="Сними следующий матч с угла baseline + короткий клип у сетки.",
            )
        )

    stability = "mixed"
    if len(key_errors) >= 3:
        stability = "unstable"
    elif len(key_errors) <= 1:
        stability = "consistent"

    report = CoachingReport(
        metadata=Metadata(
            generated_at=utc_now_iso(),
            source_run_id=run_id,
            player_level=player_level,  # type: ignore[arg-type]
            camera_assessment=CameraAssessment(
                angle_description="Статичная/handheld камера; один ракурс, без калибровки корта.",
                sufficient_for_analysis=sufficient,
                limited_domains=limited,
            ),
        ),
        diagnosis=Diagnosis(
            verdict="Intermediate с нестабильной готовностью и работой ног; техника ударов требует уточнения по другим ракурсам.",
            technique_level="intermediate",
            stability=stability,
        ),
        key_errors=key_errors[:5],
        monthly_plan=MonthlyPlan(
            priority_zones=[
                PriorityZone(zone="Ready position", focus="Колени согнуты, ракетка в центре", weekly_goal="3 сессии"),
                PriorityZone(zone="Footwork", focus="Split step + мелкие шаги", weekly_goal="3 сессии"),
                PriorityZone(zone="Biomechanics", focus="Короткий замах, локоть", weekly_goal="2 сессии"),
            ]
        ),
        training_recommendations=TrainingRecommendations(
            wall_solo_drills=[
                Drill(name="Split-step wall", instructions="У стенки: split step на каждый отскок, 3×3 мин."),
                Drill(name="Short swing shadow", instructions="50 FH + 50 BH с укороченным замахом."),
            ],
            pair_drills=[
                Drill(name="Feeder reaction", instructions="Партнёр у сетки подаёт — ты split step + первый шаг."),
            ],
        ),
        analysis_blocks=blocks,
    )
    validate_coaching_report(report)
    return report


def run_s5_generate_report(run_dir: Path, run_id: str) -> Path:
    analysis = json.loads((run_dir / "s4-analyze-technique" / "analysis_summary.json").read_text(encoding="utf-8"))
    stage_dir = run_dir / "s5-generate-report"
    stage_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(run_id, analysis)
    out = stage_dir / "coaching_report.json"
    out.write_text(
        json.dumps(report.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out
