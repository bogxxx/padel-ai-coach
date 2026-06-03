from padel_ai_coach.report.coach_review_parser import parse_coach_markdown


SAMPLE = """# Клип 0 — normalized_00.mp4

## Диагноз

Intermediate, тест диагноз.

## Уникально в этой игре

- Съёмка через сетку
- Длинные паузы

## Топ-5 ошибок

1. **Пассивная стойка** (~00:45)  
   Ракетка вниз.  
   *Почему ломает:* опоздание.  
   *Drill:* alarm ready 3x3.

2. **Поздний замах** (~00:18)  
   *Почему ломает:* контакт поздно.  
   *Drill:* feed у стекла.

## Советы под эту игру

- Стенка 10 мин
- Пара: mirror ready

## Ограничения

Трекинг 64%.
"""


def test_parse_coach_markdown() -> None:
    review = parse_coach_markdown(SAMPLE, video_index=0, video_label="normalized_00.mp4")
    assert review.video_index == 0
    assert "Intermediate" in review.diagnosis
    assert len(review.unique_observations) == 2
    assert len(review.key_errors) == 2
    assert review.key_errors[0].timecodes == ["00:00:45"]
    assert "опоздание" in review.key_errors[0].game_impact
    assert len(review.training_tips) == 2
