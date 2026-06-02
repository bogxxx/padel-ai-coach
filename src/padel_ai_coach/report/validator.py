from __future__ import annotations

import json
from pathlib import Path

import jsonschema
from jsonschema import Draft202012Validator

from padel_ai_coach.report.models import CoachingReport
from padel_ai_coach.shared.paths import PACKAGE_ROOT


def schema_path() -> Path:
    return PACKAGE_ROOT / "report" / "schema" / "coaching_report.schema.json"


def load_schema() -> dict:
    return json.loads(schema_path().read_text(encoding="utf-8"))


def validate_coaching_report(report: CoachingReport | dict) -> None:
    if isinstance(report, CoachingReport):
        payload = report.model_dump(mode="json", exclude_none=True)
    else:
        payload = report
    schema = load_schema()
    Draft202012Validator(schema).validate(payload)


class CoachingReportValidator:
    def validate_file(self, path: Path) -> CoachingReport:
        data = json.loads(path.read_text(encoding="utf-8"))
        validate_coaching_report(data)
        return CoachingReport.model_validate(data)
