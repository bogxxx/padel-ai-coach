# S7 — дашборд по разбору тренера (не CV-шаблон)

Стадия **s7-coach-dashboard** собирает HTML из **независимого разбора каждого клипа**, а не из повторяющегося `build_report()` S5/S6.

## Когда использовать

- Нужны **разные** советы по каждому видео (просмотр кадров / агент / тренер).
- S6 уже есть, но текст «одинаковый» — S7 читает ваши отчёты в `s7-coach-review/`.

## Быстрый старт (существующий run)

### 1. Кадры для просмотра (опционально, делается автоматически в S7)

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
```

Появится:

```text
runs/<run_id>/s7-coach-review/video_00/sample_*.jpg
runs/<run_id>/s7-coach-review/video_00/tracked/
...
```

### 2. Написать разбор по каждому клипу

Для каждого видео создайте **один** из файлов:

- `runs/<run_id>/s7-coach-review/coach_report_video_00.md`
- `runs/<run_id>/s7-coach-review/coach_report_video_01.md`
- `runs/<run_id>/s7-coach-review/coach_report_video_02.md`

Шаблон: `docs/templates/coach_report_video.md.template`

Можно править в Cursor по `docs/agents/padel-coach-analyst.md` (отдельный агент на клип).

### 3. Собрать HTML

```powershell
uv run padel-coach coach-dashboard --run runs/<run_id> --force
```

Результат:

| Файл | Описание |
|------|----------|
| `runs/<run_id>/s7-coach-dashboard/coaching_dashboard.html` | Все клипы |
| `runs/<run_id>/s7-coach-dashboard/coaching_dashboard_video_XX.html` | По клипам |
| `coaching_dashboard.html` (корень репо) | Копия при publish |
| `evidence/` рядом с HTML | Кадры из s7-coach-review |

## Полный пайплайн до S7

```powershell
uv run padel-coach run --source input --pick "0:0+2;1:1+2;2:0+1+2" --to-stage s7-coach-dashboard --force-continue
```

S7 **не** генерирует текст разбора сам — нужны `.md` или `.json` в `s7-coach-review/`. Сначала заполните отчёты (шаг 2), затем `coach-dashboard`.

## Формат JSON (альтернатива Markdown)

```json
{
  "video_index": 0,
  "video_label": "normalized_00.mp4",
  "diagnosis": "…",
  "unique_observations": ["…", "…"],
  "key_errors": [
    {
      "priority_rank": 1,
      "title": "Пассивная стойка",
      "timecodes": ["00:00:45"],
      "detail": "…",
      "game_impact": "…",
      "fix_drill": "…"
    }
  ],
  "training_tips": ["…"],
  "limitations": "…"
}
```

S7 при первом запуске конвертирует `.md` → `.json` для повторных сборок.

## Отличие от S6

| | S6 | S7 |
|---|----|----|
| Текст ошибок | Правила CV + pose | Ваш coach_report |
| Кадры | Метрики / gallery | s7-coach-review + fallback S6 |
| Секция «Уникально» | Нет | Да |
| Блоки 6 доменов | CV-метрики | Скрыты (фокус на разборе) |

## Команды

```powershell
uv run padel-coach export-review-frames --run runs/<run_id>
uv run padel-coach coach-dashboard --run runs/<run_id> --force
uv run padel-coach coach-dashboard --run runs/<run_id> --refresh-frames --force
```
