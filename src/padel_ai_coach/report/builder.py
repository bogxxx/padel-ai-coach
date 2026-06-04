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
    ShootingTip,
    TimeRange,
    TrainingRecommendations,
)
from padel_ai_coach.report.validator import validate_coaching_report
from padel_ai_coach.shared.manifest import utc_now_iso


def _build_shooting_guide(
    domains: dict,
    track_summary: dict | None = None,
) -> list[ShootingTip]:
    """Generate camera and filming recommendations based on analysis gaps."""
    tips: list[ShootingTip] = []

    # Grip is almost always insufficient — recommend close-up
    grip = domains.get("grip", {})
    if grip.get("confidence") == "insufficient_footage":
        tips.append(ShootingTip(
            tip="Снимите 10-секундный крупный план кисти и хвата ракетки.",
            reason="Ракурс не позволяет оценить хват — кисть/ракетка не видны стабильно.",
        ))

    # Low tracking quality — camera placement issue
    if track_summary:
        tracked = float(track_summary.get("tracked_frame_ratio", 1.0))
        ambiguous = float(track_summary.get("ambiguous_frame_ratio", 0.0))
        if tracked < 0.7:
            tips.append(ShootingTip(
                tip="Снимайте с угла baseline (задняя линия), не через сетку и не через забор.",
                reason=f"Трекинг игрока покрыл только {tracked:.0%} кадров — камера теряет игрока.",
            ))
        if ambiguous > 0.3:
            tips.append(ShootingTip(
                tip="Наденьте футболку контрастного цвета, отличающуюся от партнёра и соперников.",
                reason=f"В {ambiguous:.0%} кадров система не может уверенно отличить вас от других игроков.",
            ))

    # Positioning is always low without court calibration
    pos = domains.get("positioning_tactics", {})
    if pos.get("confidence") in ("low", "insufficient_footage"):
        tips.append(ShootingTip(
            tip="Зафиксируйте камеру на штативе на уровне пояса, с угла baseline — это позволит калибровать корт.",
            reason="Без стабильного ракурса невозможно точно оценить позиционирование и глубину.",
        ))

    # Count insufficient domains
    insufficient = sum(
        1 for d in domains.values()
        if d.get("confidence") == "insufficient_footage"
    )
    if insufficient >= 3:
        tips.append(ShootingTip(
            tip="Попробуйте снять матч с двух ракурсов: baseline + боковая линия.",
            reason=f"{insufficient} из 6 блоков анализа не имеют достаточных данных с камеры.",
        ))

    # Always add the ideal setup tip
    tips.append(ShootingTip(
        tip="Идеальная съёмка: задний угол baseline, камера на уровне пояса, штатив, полный корт в кадре.",
        reason="Этот ракурс даёт максимум данных для всех 6 блоков анализа.",
    ))

    return tips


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


def _metric(domains: dict, domain: str, name: str) -> object | None:
    for obs in domains.get(domain, {}).get("observations", []):
        if obs.get("name") == name:
            return obs.get("value")
    return None


def _verdict_from_metrics(scope_label: str | None, domains: dict, gate: dict | None) -> str:
    knee = _metric(domains, "ready_position", "avg_knee_flexion_deg")
    upright = _metric(domains, "ready_position", "upright_stance")
    splits = _metric(domains, "footwork", "split_step_events")
    prep = _metric(domains, "stroke_technique", "early_racket_prep_ratio")
    elbow = _metric(domains, "biomechanics_injury_prevention", "max_elbow_extension_deg")

    parts: list[str] = []
    if scope_label:
        parts.append(scope_label)
    else:
        parts.append("Сводка по всем клипам")

    if knee is not None:
        parts.append(f"колени ~{float(knee):.0f}°")
    if isinstance(upright, str) and "%" in upright:
        parts.append(f"низкая стойка в {upright.split()[0]} кадров")
    if splits is not None:
        n = int(splits)
        parts.append("split step зафиксирован" if n > 0 else "split step слабый")
    if prep is not None:
        p = float(prep)
        parts.append(
            "ранняя подготовка редкая" if p < 0.1 else f"ранняя подготовка ~{p:.0%} кадров"
        )
    if elbow is not None and float(elbow) > 165:
        parts.append(f"пик локтя {float(elbow):.0f}°")

    if gate:
        ratio = gate.get("reacquired_ratio")
        if ratio is not None and float(ratio) < 0.55:
            parts.append(f"трекинг клипа {float(ratio):.0%} — метрики ориентировочные")

    return "; ".join(parts) + "."


def build_report(
    run_id: str,
    analysis: dict,
    player_level: str = "intermediate",
    *,
    scope_label: str | None = None,
    video_gate: dict | None = None,
    track_summary: dict | None = None,
) -> CoachingReport:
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

    stroke = domains["stroke_technique"]
    for obs in stroke.get("observations", []):
        if obs.get("name") == "early_racket_prep_ratio" and float(obs.get("value", 1)) < 0.1:
            tc = _ms_to_timecode(float(obs["timestamp_ms"]))
            key_errors.append(
                KeyError(
                    priority_rank=rank,
                    observation=KeyErrorObservation(
                        description=f"Поздняя подготовка ракетки ({tc}).",
                        time_range=TimeRange(start=tc, end=tc),
                    ),
                    game_impact="Удар начинается поздно — теряются время и контроль на волеях и защите.",
                    fix_drill="Prep-call: партнёр кричит «prep» — замах до отскока; 4×2 мин у сетки.",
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

    zones: list[PriorityZone] = []
    prep_val = _metric(domains, "stroke_technique", "early_racket_prep_ratio")
    if prep_val is not None and float(prep_val) < 0.1:
        zones.append(
            PriorityZone(
                zone="Stroke prep",
                focus="Ранний замах до отскока",
                weekly_goal="3 сессии",
            )
        )
    if any(e.observation.description.startswith("Игра на прямых") for e in key_errors):
        zones.append(
            PriorityZone(zone="Ready position", focus="Колени согнуты, ракетка в центре", weekly_goal="3 сессии")
        )
    if any("Split step" in e.observation.description for e in key_errors):
        zones.append(
            PriorityZone(zone="Footwork", focus="Split step + мелкие шаги", weekly_goal="3 сессии")
        )
    if any("локтя" in e.observation.description for e in key_errors):
        zones.append(
            PriorityZone(zone="Biomechanics", focus="Короткий замах, локоть", weekly_goal="2 сессии")
        )
    if len(zones) < 3:
        zones.extend(
            [
                PriorityZone(zone="Ready position", focus="Колени согнуты, ракетка в центре", weekly_goal="3 сессии"),
                PriorityZone(zone="Footwork", focus="Split step + мелкие шаги", weekly_goal="3 сессии"),
                PriorityZone(zone="Biomechanics", focus="Короткий замах, локоть", weekly_goal="2 сессии"),
            ]
        )
    seen: set[str] = set()
    unique_zones: list[PriorityZone] = []
    for z in zones:
        if z.zone in seen:
            continue
        seen.add(z.zone)
        unique_zones.append(z)

    shooting_guide = _build_shooting_guide(domains, track_summary)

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
            verdict=_verdict_from_metrics(scope_label, domains, video_gate),
            technique_level="intermediate",
            stability=stability,
        ),
        key_errors=key_errors[:5],
        monthly_plan=MonthlyPlan(priority_zones=unique_zones[:5]),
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
        shooting_guide=shooting_guide,
    )
    validate_coaching_report(report)
    return report


def run_s5_generate_report(run_dir: Path, run_id: str) -> Path:
    analysis = json.loads((run_dir / "s4-analyze-technique" / "analysis_summary.json").read_text(encoding="utf-8"))
    stage_dir = run_dir / "s5-generate-report"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Load track summary for shooting guide recommendations
    track_summary: dict | None = None
    track_path = run_dir / "s3-identify-player" / "player_track.json"
    if track_path.exists():
        track_data = json.loads(track_path.read_text(encoding="utf-8"))
        track_summary = track_data.get("summary")

    report = build_report(run_id, analysis, track_summary=track_summary)
    out = stage_dir / "coaching_report.json"
    out.write_text(
        json.dumps(report.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out
