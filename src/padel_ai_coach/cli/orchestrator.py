from __future__ import annotations

import shutil
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from padel_ai_coach.analysis.stage import run_s4_analyze_technique
from padel_ai_coach.cv.io.frame_extractor import run_s2_extract_frames
from padel_ai_coach.cv.player.stage import run_s3_identify_player
from padel_ai_coach.ingest.normalize import run_s1_ingest
from padel_ai_coach.report.builder import run_s5_generate_report
from padel_ai_coach.report.stage_s6 import run_s6_generate_dashboard
from padel_ai_coach.report.stage_s7 import run_s7_coach_dashboard
from padel_ai_coach.report.validator import CoachingReportValidator
from padel_ai_coach.shared.errors import PlayerIdentificationError, PlayerPickRequired
from padel_ai_coach.shared.manifest import RunManifest, StageParams, mark_stage_complete, sha256_file, utc_now_iso
from padel_ai_coach.shared.paths import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_RUNS_DIR, ensure_dir
from padel_ai_coach.shared.types import PIPELINE_VERSION, StageId


def new_run_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


class PipelineRunner:
    def __init__(self, runs_dir: Path | None = None):
        self.runs_dir = runs_dir or DEFAULT_RUNS_DIR

    def run(
        self,
        source_dir: Path,
        params: StageParams | None = None,
        from_stage: StageId | None = None,
        to_stage: StageId | None = None,
        publish: bool = False,
        use_llm: bool = False,
    ) -> Path:
        params = params or StageParams()
        run_id = new_run_id()
        run_dir = ensure_dir(self.runs_dir / run_id)

        source_files = []
        for path in sorted(source_dir.glob("*")):
            if path.is_file() and not path.name.startswith("."):
                source_files.append({"path": str(path), "sha256": sha256_file(path)})

        manifest = RunManifest(
            run_id=run_id,
            created_at=utc_now_iso(),
            pipeline_version=PIPELINE_VERSION,
            source_files=source_files,
            params=asdict(params),
        )
        manifest.save(run_dir)

        stages = StageId.ordered()
        start = from_stage.index() if from_stage else 0
        end = to_stage.index() if to_stage else len(stages) - 1
        selected = stages[start : end + 1]

        if StageId.S1_INGEST in selected:
            run_s1_ingest(run_dir, source_dir, params, manifest)
        if StageId.S2_FRAMES in selected:
            run_s2_extract_frames(run_dir, params, manifest)
        if StageId.S3_PLAYER in selected:
            try:
                run_s3_identify_player(run_dir, params, manifest)
            except PlayerPickRequired as exc:
                # Expected "need your pick" stop: gallery is written, exit cleanly.
                print(f"\n[S3 awaiting your player pick]\n{exc}\n")
                return run_dir
            except PlayerIdentificationError as exc:
                print(f"\n[S3 player identification halted]\n{exc}\n")
                raise
        if StageId.S4_ANALYZE in selected:
            run_s4_analyze_technique(run_dir, params, manifest)
        result: Path = run_dir
        if StageId.S5_REPORT in selected:
            if use_llm:
                from padel_ai_coach.report.llm_builder import run_s5_generate_report_llm
                report_path = run_s5_generate_report_llm(run_dir, run_id)
            else:
                report_path = run_s5_generate_report(run_dir, run_id)
            mark_stage_complete(StageId.S5_REPORT, run_dir, manifest)
            CoachingReportValidator().validate_file(report_path)
            result = report_path
        if StageId.S6_DASHBOARD in selected:
            result = run_s6_generate_dashboard(
                run_dir, run_id, params=params, manifest=manifest, publish=publish
            )
        if StageId.S7_COACH_DASHBOARD in selected:
            result = run_s7_coach_dashboard(
                run_dir, run_id, params=params, manifest=manifest, publish=publish
            )
        if publish and StageId.S5_REPORT in selected:
            report_json = run_dir / StageId.S5_REPORT.value / "coaching_report.json"
            if report_json.exists():
                pub = ensure_dir(DEFAULT_OUTPUT_DIR) / f"{run_id}_coaching_report.json"
                shutil.copy2(report_json, pub)
        return result

    def run_existing(
        self,
        run_dir: Path,
        *,
        from_stage: StageId | None = None,
        to_stage: StageId | None = None,
        publish: bool = True,
    ) -> Path:
        """Resume pipeline stages on an existing run directory."""
        run_dir = run_dir.resolve()
        manifest = RunManifest.load(run_dir)
        params = StageParams(**manifest.params)
        run_id = manifest.run_id

        stages = StageId.ordered()
        start = from_stage.index() if from_stage else 0
        end = to_stage.index() if to_stage else len(stages) - 1
        selected = stages[start : end + 1]

        if StageId.S4_ANALYZE in selected:
            run_s4_analyze_technique(run_dir, params, manifest)
        result: Path = run_dir
        if StageId.S5_REPORT in selected:
            report_path = run_s5_generate_report(run_dir, run_id)
            mark_stage_complete(StageId.S5_REPORT, run_dir, manifest)
            CoachingReportValidator().validate_file(report_path)
            result = report_path
        if StageId.S6_DASHBOARD in selected:
            result = run_s6_generate_dashboard(
                run_dir, run_id, params=params, manifest=manifest, publish=publish
            )
        if StageId.S7_COACH_DASHBOARD in selected:
            result = run_s7_coach_dashboard(
                run_dir, run_id, params=params, manifest=manifest, publish=publish
            )
        if publish and StageId.S5_REPORT in selected:
            report_json = run_dir / StageId.S5_REPORT.value / "coaching_report.json"
            if report_json.exists():
                pub = ensure_dir(DEFAULT_OUTPUT_DIR) / f"{run_id}_coaching_report.json"
                shutil.copy2(report_json, pub)
        return result
