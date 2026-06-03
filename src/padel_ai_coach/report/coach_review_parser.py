from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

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
    TimeRange,
    TrainingRecommendations,
)
from padel_ai_coach.report.validator import validate_coaching_report
from padel_ai_coach.shared.manifest import utc_now_iso

_TIMECODE_RE = re.compile(r"~?\s*(\d{1,2}:\d{2}(?::\d{2})?)")


class CoachErrorItem(BaseModel):
    priority_rank: int = Field(ge=1, le=5)
    title: str
    timecodes: list[str] = Field(default_factory=list)
    detail: str = ""
    game_impact: str = ""
    fix_drill: str = ""


class VideoCoachReview(BaseModel):
    video_index: int
    video_label: str = ""
    diagnosis: str
    unique_observations: list[str] = Field(default_factory=list)
    key_errors: list[CoachErrorItem] = Field(default_factory=list)
    training_tips: list[str] = Field(default_factory=list)
    limitations: str = ""
    technique_level: str = "intermediate"
    stability: str = "mixed"
    source: str = "coach_review"


def _section(text: str, name: str) -> str:
    pattern = rf"(?im)^#{{1,3}}\s*{re.escape(name)}\s*$"
    m = re.search(pattern, text)
    if not m:
        return ""
    start = m.end()
    nxt = re.search(r"(?im)^#{1,3}\s+\S", text[start:])
    end = start + nxt.start() if nxt else len(text)
    return text[start:end].strip()


def _parse_timecodes(blob: str) -> list[str]:
    found: list[str] = []
    for m in _TIMECODE_RE.finditer(blob):
        tc = m.group(1)
        if len(tc.split(":")) == 2:
            tc = f"00:{tc}"
        found.append(tc)
    return found


def _parse_numbered_errors(body: str) -> list[CoachErrorItem]:
    if not body.strip():
        return []
    chunks = re.split(r"(?m)^\s*\d+\.\s+", body)
    items: list[CoachErrorItem] = []
    rank = 0
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        rank += 1
        title_m = re.match(r"\*\*(.+?)\*\*", chunk)
        title = title_m.group(1).strip() if title_m else chunk.split("\n", 1)[0].strip()
        timecodes = _parse_timecodes(chunk[:200])
        impact = _field(chunk, "Почему ломает")
        drill = _field(chunk, "Drill")
        detail_lines = []
        for line in chunk.splitlines():
            line = line.strip()
            if not line or line.startswith("*") or line.startswith("-"):
                continue
            if "**" in line and title in line:
                continue
            detail_lines.append(line)
        detail = " ".join(detail_lines[:2])
        items.append(
            CoachErrorItem(
                priority_rank=min(rank, 5),
                title=title,
                timecodes=timecodes,
                detail=detail,
                game_impact=impact,
                fix_drill=drill,
            )
        )
    return items[:5]


def _field(chunk: str, label: str) -> str:
    for pat in (
        rf"\*{{0,2}}{label}:\*{{0,2}}\s*(.+)",
        rf"-\s*\*\*{label}:\*\*\s*(.+)",
        rf"-\s*{label}:\s*(.+)",
    ):
        m = re.search(pat, chunk, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return ""


def _parse_bullets(body: str) -> list[str]:
    lines = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(("-", "*", "•")):
            lines.append(line.lstrip("-*• ").strip())
        elif line and not line.startswith("#"):
            lines.append(line)
    return [x for x in lines if x]


def parse_coach_markdown(text: str, *, video_index: int, video_label: str = "") -> VideoCoachReview:
    title_m = re.search(r"(?m)^#\s+Клип\s+\d+[^—\n]*—\s*(.+)$", text)
    label = video_label or (title_m.group(1).strip() if title_m else f"video_{video_index:02d}")
    diagnosis = _section(text, "Диагноз") or _section(text, "Диагноз (2-4 sentences, specific to this match)")
    unique = _parse_bullets(
        _section(text, "Уникально в этой игре")
        or _section(text, "Что уникально в ЭТОЙ игре")
        or _section(text, "Уникальные наблюдения этой игры")
    )
    errors_body = (
        _section(text, "Топ-5 ошибок")
        or _section(text, "Топ-5 ошибок (priority)")
        or _section(text, "Топ-5 ошибок (timecoded from what you saw)")
    )
    tips = _parse_bullets(
        _section(text, "Советы под эту игру")
        or _section(text, "Советы по тренировкам")
        or _section(text, "3-5 советов на ближайшие тренировки")
        or _section(text, "Тренировки под эту игру")
    )
    limitations = _section(text, "Ограничения") or _section(text, "Ограничения ракурса / качества трекинга")
    return VideoCoachReview(
        video_index=video_index,
        video_label=label,
        diagnosis=diagnosis or "Диагноз не заполнен.",
        unique_observations=unique,
        key_errors=_parse_numbered_errors(errors_body),
        training_tips=tips,
        limitations=limitations,
    )


def load_video_coach_review(run_dir: Path, video_index: int) -> VideoCoachReview:
    review_dir = run_dir / "s7-coach-review"
    json_path = review_dir / f"coach_report_video_{video_index:02d}.json"
    md_path = review_dir / f"coach_report_video_{video_index:02d}.md"
    if json_path.exists():
        return VideoCoachReview.model_validate_json(json_path.read_text(encoding="utf-8"))
    if md_path.exists():
        return parse_coach_markdown(
            md_path.read_text(encoding="utf-8"),
            video_index=video_index,
        )
    raise FileNotFoundError(
        f"Missing coach report for video {video_index}. "
        f"Create {md_path.name} or {json_path.name} — see docs/s7-coach-dashboard.md"
    )


def save_video_coach_review(review: VideoCoachReview, run_dir: Path) -> Path:
    review_dir = run_dir / "s7-coach-review"
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / f"coach_report_video_{review.video_index:02d}.json"
    path.write_text(
        json.dumps(review.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _tip_to_drill(tip: str) -> Drill:
    if " — " in tip:
        name, instr = tip.split(" — ", 1)
        return Drill(name=name.strip(), instructions=instr.strip())
    if ":" in tip and len(tip) < 120:
        name, instr = tip.split(":", 1)
        return Drill(name=name.strip(), instructions=instr.strip())
    return Drill(name=tip[:48], instructions=tip)


def coach_review_to_report(run_id: str, review: VideoCoachReview) -> CoachingReport:
    key_errors: list[KeyError] = []
    for item in review.key_errors[:5]:
        tc = item.timecodes[0] if item.timecodes else None
        desc = item.title
        if item.detail:
            desc = f"{item.title} — {item.detail}"
        if tc:
            desc = f"{desc} ({tc})"
        tr = TimeRange(start=tc, end=tc) if tc else None
        key_errors.append(
            KeyError(
                priority_rank=item.priority_rank,
                observation=KeyErrorObservation(description=desc, time_range=tr),
                game_impact=item.game_impact or "Снижает стабильность розыгрыша на этом клипе.",
                fix_drill=item.fix_drill or "См. советы по тренировкам в отчёте.",
            )
        )
    if not key_errors:
        key_errors.append(
            KeyError(
                priority_rank=1,
                observation=KeyErrorObservation(description="Заполните топ ошибок в coach_report."),
                game_impact="—",
                fix_drill="—",
            )
        )

    zones: list[PriorityZone] = []
    for i, tip in enumerate(review.training_tips[:5]):
        zones.append(PriorityZone(zone=f"Клип {review.video_index} — зона {i + 1}", focus=tip[:80], weekly_goal="2–3 сессии"))
    while len(zones) < 3:
        zones.append(PriorityZone(zone="Technique", focus="Повторить разбор на корте", weekly_goal="2 сессии"))

    wall: list[Drill] = []
    pair: list[Drill] = []
    for tip in review.training_tips:
        low = tip.lower()
        d = _tip_to_drill(tip)
        if any(k in low for k in ("стен", "wall", "соло", "shadow", "тенев")):
            wall.append(d)
        elif any(k in low for k in ("пар", "партн", "feeder", "корм")):
            pair.append(d)
        else:
            pair.append(d)
    if not wall:
        wall = [Drill(name="По клипу", instructions=review.training_tips[0] if review.training_tips else "—")]
    if not pair:
        pair = [Drill(name="По клипу", instructions=review.training_tips[-1] if review.training_tips else "—")]

    unique_summary = "; ".join(review.unique_observations[:3])
    blocks = AnalysisBlocks(
        ready_position=AnalysisBlock(
            summary=unique_summary or review.diagnosis[:200],
            confidence="medium",
        ),
        footwork=AnalysisBlock(summary="См. ключевые ошибки и кадры.", confidence="medium"),
        stroke_technique=AnalysisBlock(summary="Разбор по видео (S7), не CV-шаблон.", confidence="medium"),
        grip=AnalysisBlock(summary="По ракурсу клипа.", confidence="insufficient_footage"),
        positioning_tactics=AnalysisBlock(summary=review.limitations[:200] or "—", confidence="low"),
        biomechanics_injury_prevention=AnalysisBlock(summary="Оценка по видимым кадрам.", confidence="medium"),
    )

    report = CoachingReport(
        metadata=Metadata(
            generated_at=utc_now_iso(),
            source_run_id=run_id,
            player_level="intermediate",
            camera_assessment=CameraAssessment(
                angle_description=f"Coach review (S7): {review.video_label}",
                sufficient_for_analysis=True,
                limited_domains=["grip"] if "хват" in review.limitations.lower() else [],
            ),
        ),
        diagnosis=Diagnosis(
            verdict=review.diagnosis,
            technique_level=review.technique_level,
            stability=review.stability if review.stability in ("unstable", "mixed", "consistent") else "mixed",  # type: ignore[arg-type]
        ),
        key_errors=key_errors,
        monthly_plan=MonthlyPlan(priority_zones=zones[:5]),
        training_recommendations=TrainingRecommendations(wall_solo_drills=wall[:4], pair_drills=pair[:4]),
        analysis_blocks=blocks,
    )
    validate_coaching_report(report)
    return report


def build_combined_review(reviews: list[VideoCoachReview]) -> VideoCoachReview:
    reviews = sorted(reviews, key=lambda r: r.video_index)
    diagnosis = " ".join(f"Клип {r.video_index}: {r.diagnosis[:180]}" for r in reviews)
    unique: list[str] = []
    errors: list[CoachErrorItem] = []
    tips: list[str] = []
    limits: list[str] = []
    rank = 0
    for r in reviews:
        unique.extend([f"[Клип {r.video_index}] {u}" for u in r.unique_observations[:2]])
        for e in r.key_errors[:2]:
            rank += 1
            errors.append(
                CoachErrorItem(
                    priority_rank=rank,
                    title=f"[Клип {r.video_index}] {e.title}",
                    timecodes=e.timecodes,
                    detail=e.detail,
                    game_impact=e.game_impact,
                    fix_drill=e.fix_drill,
                )
            )
        tips.extend([f"Клип {r.video_index}: {t}" for t in r.training_tips[:2]])
        if r.limitations:
            limits.append(f"Клип {r.video_index}: {r.limitations[:120]}")
    return VideoCoachReview(
        video_index=-1,
        video_label="all_clips",
        diagnosis=diagnosis,
        unique_observations=unique[:6],
        key_errors=errors[:5],
        training_tips=tips[:5],
        limitations=" ".join(limits),
        source="combined",
    )
