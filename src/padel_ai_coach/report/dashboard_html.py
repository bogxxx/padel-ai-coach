from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvidenceFrame:
    src: str
    caption: str


@dataclass(frozen=True)
class DashboardContext:
    title: str
    subtitle: str
    run_id: str
    report: dict
    track_summary: dict | None
    analysis_stats: dict | None
    evidence: list[EvidenceFrame]
    sibling_links: list[tuple[str, str]]
    scope: str  # "combined" | "video"
    badge_label: str = "S6 dashboard"
    unique_observations: tuple[str, ...] = ()
    limitations_text: str = ""
    footer_stage: str = "s6-generate-dashboard"
    show_analysis_blocks: bool = True


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _badge(conf: str) -> str:
    mapping = {
        "high": ("b-high", "high"),
        "medium": ("b-med", "medium"),
        "low": ("b-low", "low"),
        "insufficient_footage": ("b-na", "нет данных"),
    }
    cls, label = mapping.get(conf, ("b-med", conf))
    return f'<span class="badge {cls}">{_esc(label)}</span>'


def _metric_bar(value: float, good_max: float, bad_min: float, width_pct: float) -> str:
    bar_cls = "good" if value <= good_max else ("warnb" if value <= bad_min else "badb")
    return f'<div class="bar {bar_cls}"><i style="width:{width_pct:.0f}%"></i></div>'


def _render_errors(key_errors: list[dict]) -> str:
    parts: list[str] = []
    for err in key_errors[:5]:
        rank = err.get("priority_rank", 1)
        obs = err.get("observation", {})
        desc = obs.get("description", "")
        tr = obs.get("time_range") or {}
        tc = ""
        if tr.get("start"):
            tc = f'<span class="tc">{_esc(tr["start"])}</span>'
        parts.append(
            f"""<div class="err">
  <div class="rank">{rank}</div>
  <div>
    <h4>{_esc(desc)}{tc}</h4>
    <div class="row2"><b>Почему ломает игру:</b> {_esc(err.get("game_impact", ""))}</div>
    <div class="drill"><b>Drill:</b> {_esc(err.get("fix_drill", ""))}</div>
  </div>
</div>"""
        )
    return "\n".join(parts)


def _render_blocks(blocks: dict) -> str:
    labels = [
        ("ready_position", "1. Стойка и готовность"),
        ("footwork", "2. Работа ног"),
        ("stroke_technique", "3. Техника ударов"),
        ("grip", "4. Хват и контроль ракетки"),
        ("positioning_tactics", "5. Позиционирование и тактика"),
        ("biomechanics_injury_prevention", "6. Биомеханика / профилактика"),
    ]
    cards: list[str] = []
    for key, title in labels:
        block = blocks.get(key) or {}
        conf = block.get("confidence", "medium")
        summary = block.get("summary", "")
        extra = ""
        if key == "ready_position":
            for obs in block.get("observations", []):
                if "avg_knee_flexion_deg" in obs.get("text", ""):
                    try:
                        val = float(str(obs["text"]).split(":")[1].split("—")[0].strip())
                        extra = f"""<div class="metric"><span class="v">{val}°</span><span class="u">средний угол в коленях</span></div>
{_metric_bar(val, 145, 165, min(100, val / 180 * 100))}"""
                    except (ValueError, IndexError):
                        pass
        if key == "biomechanics_injury_prevention":
            for obs in block.get("observations", []):
                if "max_elbow_extension_deg" in obs.get("text", ""):
                    try:
                        val = float(str(obs["text"]).split(":")[1].split("—")[0].strip())
                        extra = f"""<div class="metric"><span class="v">{val}°</span><span class="u">пик разгибания локтя</span></div>
{_metric_bar(val, 165, 175, min(100, val / 180 * 100))}"""
                    except (ValueError, IndexError):
                        pass
        cards.append(
            f"""<div class="card">
  <div class="conf-row"><h3>{_esc(title)}</h3>{_badge(conf)}</div>
  {extra}
  <p class="lead" style="margin-top:10px">{_esc(summary)}</p>
</div>"""
        )
    return '<div class="grid g2">' + "\n".join(cards) + "</div>"


def _quality_banner(track_summary: dict | None, analysis_stats: dict | None) -> str:
    if not track_summary:
        return ""
    passed = track_summary.get("passed_gates", True)
    items = [
        f"tracked_frame_ratio: <b>{track_summary.get('tracked_frame_ratio', '—')}</b> (порог ≥0.70)",
        f"reacquired_ratio: <b>{track_summary.get('reacquired_ratio', '—')}</b>",
        f"ambiguous_frame_ratio: <b>{track_summary.get('ambiguous_frame_ratio', '—')}</b> (порог ≤0.30)",
        f"mean_confidence: <b>{track_summary.get('mean_confidence', '—')}</b>",
    ]
    if analysis_stats:
        items.append(f"pose_frames_analyzed: <b>{analysis_stats.get('pose_frames_analyzed', '—')}</b>")
        items.append(f"skipped_low_confidence: <b>{analysis_stats.get('frames_skipped_low_confidence', '—')}</b>")
    status = "пройдены" if passed else "<b style='color:var(--warn)'>НЕ пройдены</b>"
    return f"""<div class="quality">
  <h3>⚠️ Качество данных ({status})</h3>
  <ul>{''.join(f'<li>{x}</li>' for x in items)}</ul>
  <p class="note">Метрики — ориентиры CV; при смешении идентичностей или съёмке через сетку часть блоков помечена low/нет данных.</p>
</div>"""


def render_dashboard(ctx: DashboardContext) -> str:
    meta = ctx.report.get("metadata", {})
    diag = ctx.report.get("diagnosis", {})
    blocks = ctx.report.get("analysis_blocks", {})
    key_errors = ctx.report.get("key_errors", [])
    plan = ctx.report.get("monthly_plan", {})
    training = ctx.report.get("training_recommendations", {})

    nav_siblings = ""
    if ctx.sibling_links:
        links = " · ".join(f'<a href="{_esc(href)}">{_esc(label)}</a>' for label, href in ctx.sibling_links)
        nav_siblings = f'<p class="sub" style="margin-top:8px">Дашборды: {links}</p>'

    evidence_html = ""
    if ctx.evidence:
        figs = []
        for frame in ctx.evidence:
            figs.append(
                f"""<figure>
  <img src="{_esc(frame.src)}" alt=""/>
  <figcaption>{_esc(frame.caption)}</figcaption>
</figure>"""
            )
        evidence_html = f'<div class="frames">{"".join(figs)}</div>'

    zones = plan.get("priority_zones", [])
    zone_rows = "".join(
        f"<tr><td>{_esc(z.get('zone',''))}</td><td>{_esc(z.get('focus',''))}</td>"
        f"<td>{_esc(z.get('weekly_goal',''))}</td></tr>"
        for z in zones
    )

    wall_drills = training.get("wall_solo_drills", [])
    pair_drills = training.get("pair_drills", [])
    wall_li = "".join(f"<li><b>{_esc(d.get('name',''))}</b> — {_esc(d.get('instructions',''))}</li>" for d in wall_drills)
    pair_li = "".join(f"<li><b>{_esc(d.get('name',''))}</b> — {_esc(d.get('instructions',''))}</li>" for d in pair_drills)

    camera = meta.get("camera_assessment", {})
    limited = ", ".join(camera.get("limited_domains", []))

    unique_html = ""
    if ctx.unique_observations:
        bullets = "".join(f"<li>{_esc(u)}</li>" for u in ctx.unique_observations)
        unique_html = f"""<section id="unique"><div class="sec-head"><h2>Уникально в этой игре</h2></div>
  <div class="card"><ul>{bullets}</ul></div></section>"""

    limits_html = ""
    if ctx.limitations_text:
        limits_html = f"""<section id="limits"><div class="sec-head"><h2>Ограничения разбора</h2></div>
  <div class="card"><p class="lead">{_esc(ctx.limitations_text)}</p></div></section>"""

    blocks_section = ""
    if ctx.show_analysis_blocks:
        blocks_section = f"""<section id="blocks"><div class="sec-head"><h2>Разбор по блокам</h2></div>
  {_render_blocks(blocks)}</section>"""

    shooting_guide = ctx.report.get("shooting_guide") or []
    guide_html = ""
    if shooting_guide:
        guide_items = []
        for tip_data in shooting_guide:
            guide_items.append(
                f'<div class="card" style="margin-bottom:10px">'
                f'<p style="margin:0 0 4px"><b>{_esc(tip_data.get("tip", ""))}</b></p>'
                f'<p class="lead" style="margin:0">{_esc(tip_data.get("reason", ""))}</p>'
                f'</div>'
            )
        guide_html = (
            '<section id="guide"><div class="sec-head"><h2>Рекомендации по съёмке</h2></div>\n'
            + "\n".join(guide_items)
            + "</section>"
        )

    toc_blocks = '<a href="#blocks">6 блоков</a>' if ctx.show_analysis_blocks else ""
    toc_unique = '<a href="#unique">Уникально</a>' if ctx.unique_observations else ""
    toc_limits = '<a href="#limits">Ограничения</a>' if ctx.limitations_text else ""
    toc_guide = '<a href="#guide">Съёмка</a>' if shooting_guide else ""

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>{_esc(ctx.title)}</title>
<style>
:root{{--bg:#0b1220;--card:#13203a;--line:#22324f;--ink:#e8eefc;--muted:#93a3c2;--court:#2f7be4;--acc:#c6f042;--warn:#f2b13b;--bad:#ef5d6b;--ok:#36c692;--na:#7b8aa8}}
*{{box-sizing:border-box}} body{{margin:0;background:#0b1220;color:var(--ink);font:15px/1.55 Segoe UI,Roboto,sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:0 20px 80px}}
header.hero{{padding:40px 20px 28px;border-bottom:1px solid var(--line);background:radial-gradient(900px 300px at 10% -20%,rgba(47,123,228,.25),transparent)}}
.hero-inner{{max-width:1180px;margin:0 auto}} h1{{margin:12px 0 6px;font-size:30px}} .accent{{color:var(--acc)}}
.sub{{color:var(--muted);max-width:760px}} .pills{{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}}
.pill{{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:6px 12px;font-size:13px}}
.pill b{{color:var(--acc)}}
nav.toc{{position:sticky;top:0;z-index:20;background:rgba(10,16,30,.9);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}}
nav.toc .row{{max-width:1180px;margin:0 auto;display:flex;flex-wrap:wrap;gap:6px;padding:10px 20px}}
nav.toc a{{color:var(--muted);text-decoration:none;font-size:13px;padding:5px 10px;border-radius:8px}}
nav.toc a:hover{{color:var(--ink);background:var(--card)}}
section{{margin-top:36px}} .sec-head h2{{margin:0;font-size:21px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}}
.grid.g2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:860px){{.grid.g2{{grid-template-columns:1fr}}}}
.quality{{border:1px solid #5a3b12;background:#1a1407;border-radius:14px;padding:16px;margin-top:28px}}
.quality ul{{color:#e7d9bd}} .note{{color:var(--muted);font-size:12.5px}}
.err{{display:grid;grid-template-columns:48px 1fr;gap:12px;padding:14px;border:1px solid var(--line);border-radius:12px;background:var(--card);margin-bottom:10px}}
.err .rank{{font-size:22px;font-weight:800;background:var(--acc);color:#0a1322;border-radius:10px;display:flex;align-items:center;justify-content:center}}
.err h4{{margin:0 0 4px;font-size:15px}} .tc{{font-family:monospace;font-size:12px;color:var(--court);margin-left:8px}}
.row2{{color:var(--muted);font-size:13.5px;margin-top:6px}} .drill{{margin-top:8px;padding:8px 10px;border:1px dashed var(--court);border-radius:8px;font-size:13.5px}}
.badge{{font-size:11px;font-weight:700;text-transform:uppercase;padding:3px 8px;border-radius:999px;border:1px solid var(--line)}}
.b-high{{background:var(--ok);color:#061a12}} .b-med{{background:var(--warn);color:#1c1304}}
.b-low{{background:var(--bad);color:#2a0c10}} .b-na{{background:var(--na);color:#0c1322}}
.conf-row{{display:flex;justify-content:space-between;align-items:center}}
.metric .v{{font-size:26px;font-weight:800;color:var(--acc)}} .metric .u{{color:var(--muted);font-size:12px;margin-left:8px}}
.bar{{height:8px;border-radius:6px;background:#0c1730;border:1px solid var(--line);overflow:hidden;margin-top:6px}}
.bar > i{{display:block;height:100%;background:linear-gradient(90deg,var(--court),#5aa0ff)}}
.bar.good > i{{background:linear-gradient(90deg,#1d7a53,var(--ok))}}
.bar.warnb > i{{background:linear-gradient(90deg,#9a7414,var(--warn))}}
.bar.badb > i{{background:linear-gradient(90deg,#8e2932,var(--bad))}}
.lead{{color:var(--muted);font-size:13px}}
.frames{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
figure{{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden}}
figure img{{width:100%;height:200px;object-fit:cover;display:block}}
figure figcaption{{padding:8px 10px;font-size:12px;color:var(--muted)}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}}
th{{color:var(--muted);font-size:11px;text-transform:uppercase}}
footer{{margin-top:48px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}}
.mono{{font-family:ui-monospace,Consolas,monospace}}
</style>
</head>
<body>
<header class="hero"><div class="hero-inner">
  <div class="sub" style="font-weight:700">PADEL AI COACH · {_esc(ctx.badge_label)}</div>
  <h1>{_esc(ctx.title)}</h1>
  <p class="sub">{_esc(ctx.subtitle)}</p>
  {nav_siblings}
  <div class="pills">
    <span class="pill">run: <b class="mono">{_esc(ctx.run_id)}</b></span>
    <span class="pill">уровень: <b>{_esc(diag.get("technique_level",""))}</b></span>
    <span class="pill">стабильность: <b>{_esc(diag.get("stability",""))}</b></span>
    <span class="pill">ограничения: <b>{_esc(limited or "—")}</b></span>
  </div>
</div></header>
<nav class="toc"><div class="row">
  <a href="#quality">Качество</a><a href="#diagnosis">Диагноз</a><a href="#errors">Ошибки</a>
  {toc_unique}{toc_blocks}<a href="#evidence">Кадры</a><a href="#plan">План</a><a href="#drills">Тренировки</a>{toc_guide}{toc_limits}
</div></nav>
<div class="wrap">
<section id="quality">{_quality_banner(ctx.track_summary, ctx.analysis_stats)}</section>
<section id="diagnosis"><div class="sec-head"><h2>Диагноз</h2></div>
  <div class="card"><p>{_esc(diag.get("verdict",""))}</p></div></section>
{unique_html}
<section id="errors"><div class="sec-head"><h2>Ключевые ошибки</h2></div>
  {_render_errors(key_errors)}</section>
{blocks_section}
<section id="evidence"><div class="sec-head"><h2>Кадры</h2></div>
  {evidence_html or '<p class="note">Нет превью — проверьте gallery S3.</p>'}</section>
<section id="plan"><div class="sec-head"><h2>План на месяц</h2></div>
  <div class="card"><table><thead><tr><th>Зона</th><th>Фокус</th><th>Объём</th></tr></thead><tbody>{zone_rows}</tbody></table></div></section>
<section id="drills"><div class="sec-head"><h2>Тренировки</h2></div>
  <div class="grid g2">
    <div class="card"><h3>Соло / стена</h3><ul>{wall_li}</ul></div>
    <div class="card"><h3>В паре</h3><ul>{pair_li}</ul></div>
  </div></section>
{guide_html}
{limits_html}
<footer>Источник: <span class="mono">runs/{_esc(ctx.run_id)}</span> · scope={_esc(ctx.scope)} · generated by {_esc(ctx.footer_stage)}</footer>
</div>
</body>
</html>"""


def write_dashboard(path: Path, ctx: DashboardContext) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_dashboard(ctx), encoding="utf-8")


def write_manifest(path: Path, entries: list[dict]) -> None:
    path.write_text(json.dumps({"dashboards": entries}, indent=2, ensure_ascii=False), encoding="utf-8")
