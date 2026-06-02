from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from padel_ai_coach.shared.manifest import StageParams, mark_stage_complete, should_skip_stage
from padel_ai_coach.shared.types import StageId


@dataclass
class FrameRecord:
    index: int
    timestamp_ms: float
    path: str
    video_index: int


def _format_timecode(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_s2_extract_frames(run_dir: Path, params: StageParams, manifest) -> list[FrameRecord]:
    stage = StageId.S2_FRAMES
    stage_dir = run_dir / stage.value
    index_path = stage_dir / "frame_index.json"

    if should_skip_stage(stage, run_dir, manifest) and index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return [FrameRecord(**item) for item in data["frames"]]

    ingest = json.loads((run_dir / StageId.S1_INGEST.value / "ingest_manifest.json").read_text(encoding="utf-8"))
    stage_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = stage_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    records: list[FrameRecord] = []
    frame_index = 0
    for video_index, video in enumerate(ingest["normalized_videos"]):
        cap = cv2.VideoCapture(video["path"])
        if not cap.isOpened():
            continue
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(int(round(native_fps / params.sample_fps)), 1)
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                out = frames_dir / f"frame_{frame_index:06d}.jpg"
                cv2.imwrite(str(out), frame)
                records.append(
                    FrameRecord(
                        index=frame_index,
                        timestamp_ms=float(ts_ms),
                        path=str(out),
                        video_index=video_index,
                    )
                )
                frame_index += 1
            idx += 1
        cap.release()

    payload = {
        "sample_fps": params.sample_fps,
        "frames": [asdict(r) for r in records],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mark_stage_complete(stage, run_dir, manifest)
    return records
