from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from padel_ai_coach.report.dashboard_html import EvidenceFrame
from padel_ai_coach.shared.paths import REPO_ROOT

_CAPTION_LABELS = {
    "avg_knee_flexion_deg": "Стойка — угол в коленях",
    "upright_stance": "Стойка — прямые ноги",
    "split_step_events": "Ноги — split step",
    "early_racket_prep_ratio": "Удар — ранняя подготовка",
    "max_elbow_extension_deg": "Биомеханика — локоть",
    "depth_movement_proxy": "Позиционирование — глубина",
    "grip_visibility": "Хват",
}


def _ms_to_timecode(ms: float) -> str:
    total = int(ms // 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def resolve_picks(params_picks: dict | None, track: dict) -> dict[int, list[int]]:
    """Merge CLI/manifest picks with player_track.json and identity heuristics."""
    raw: dict[int, int | list[int]] = {}
    for k, v in (params_picks or {}).items():
        raw[int(k)] = v
    if not raw and track.get("picks"):
        for k, v in track["picks"].items():
            raw[int(k)] = v
    if not raw:
        for entry in track.get("identities", []):
            vi = int(entry["video_index"])
            ids = entry.get("identities") or []
            if not ids:
                continue
            best = max(ids, key=lambda x: int(x.get("track_length", 0)))
            raw[vi] = int(best["identity_id"])
    return {vi: ([int(v)] if isinstance(v, int) else [int(x) for x in v]) for vi, v in raw.items()}


def _load_frame_index(run_dir: Path) -> dict[int, dict]:
    path = run_dir / "s2-frames" / "frame_index.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(f["index"]): f for f in data.get("frames", [])}


def _nearest_track(tracks: list[dict], timestamp_ms: float) -> dict | None:
    best: dict | None = None
    best_dt = float("inf")
    for t in tracks:
        if t.get("bbox") is None:
            continue
        dt = abs(float(t["timestamp_ms"]) - timestamp_ms)
        if dt < best_dt:
            best_dt = dt
            best = t
    return best


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def _annotate_and_save(
    frame_path: Path,
    bbox: dict,
    out_path: Path,
    label: str,
) -> bool:
    image = cv2.imread(str(frame_path))
    if image is None:
        return False
    x, y, w, h = int(bbox["x"]), int(bbox["y"]), int(bbox["w"]), int(bbox["h"])
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(
        image,
        label,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)
    return True


def _observation_timestamps(analysis: dict, *, max_frames: int = 4) -> list[tuple[float, str, str]]:
    """(timestamp_ms, metric_name, caption) sorted by coaching relevance."""
    priority = [
        "upright_stance",
        "avg_knee_flexion_deg",
        "max_elbow_extension_deg",
        "early_racket_prep_ratio",
        "split_step_events",
        "depth_movement_proxy",
    ]
    by_name: dict[str, tuple[float, str]] = {}
    for domain in (analysis.get("domains") or {}).values():
        for obs in domain.get("observations", []):
            name = obs.get("name", "")
            if name == "grip_visibility":
                continue
            ts = obs.get("timestamp_ms")
            if ts is None:
                continue
            label = _CAPTION_LABELS.get(name, name)
            tc = _ms_to_timecode(float(ts))
            by_name[name] = (float(ts), f"{label} · {tc}")
    ordered: list[tuple[float, str, str]] = []
    for name in priority:
        if name in by_name:
            ts, cap = by_name[name]
            ordered.append((ts, name, cap))
    for name, (ts, cap) in by_name.items():
        if name not in priority:
            ordered.append((ts, name, cap))
    return ordered[:max_frames]


def build_coaching_evidence(
    run_dir: Path,
    track_items: list[dict],
    analysis: dict,
    video_index: int,
    html_dir: Path,
) -> list[EvidenceFrame]:
    """Export annotated full-frame crops next to the dashboard HTML."""
    video_tracks = [t for t in track_items if int(t.get("video_index", -1)) == video_index]
    if not video_tracks:
        return []

    frame_by_index = _load_frame_index(run_dir)
    evidence_root = html_dir / "evidence" / f"video_{video_index:02d}"
    evidence_root.mkdir(parents=True, exist_ok=True)

    frames: list[EvidenceFrame] = []
    for idx, (ts, _name, caption) in enumerate(_observation_timestamps(analysis)):
        track = _nearest_track(video_tracks, ts)
        if track is None:
            continue
        frame_meta = frame_by_index.get(int(track["frame_index"]))
        if frame_meta is None:
            continue
        src = _resolve_path(frame_meta["path"])
        if not src.exists():
            continue
        out_name = f"metric_{idx:02d}_f{int(track['frame_index']):06d}.jpg"
        out_path = evidence_root / out_name
        if not _annotate_and_save(src, track["bbox"], out_path, caption):
            continue
        rel = f"evidence/video_{video_index:02d}/{out_name}"
        frames.append(EvidenceFrame(src=rel, caption=caption))
    return frames


def copy_gallery_thumb(
    run_dir: Path,
    gallery: dict,
    pick_ids: list[int],
    video_index: int,
    html_dir: Path,
) -> EvidenceFrame | None:
    """Copy the coached-player gallery thumbnail into the dashboard folder."""
    if not pick_ids:
        return None
    primary_id = pick_ids[0]
    for entry in gallery.get("identities", []):
        if int(entry["video_index"]) != video_index:
            continue
        if int(entry["identity_id"]) != primary_id:
            continue
        thumb = _resolve_path(entry["thumb_path"])
        if not thumb.exists():
            thumb = (
                run_dir
                / "s3-identify-player"
                / "preview_frames"
                / "gallery"
                / f"video_{video_index:02d}"
                / f"identity_{primary_id:02d}.jpg"
            )
        if not thumb.exists():
            return None
        dest_dir = html_dir / "evidence" / f"video_{video_index:02d}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"player_identity_{primary_id:02d}.jpg"
        shutil.copy2(thumb, dest)
        q = entry.get("quality", 0)
        return EvidenceFrame(
            src=f"evidence/video_{video_index:02d}/{dest.name}",
            caption=f"Игрок (identity {primary_id}, q={q:.2f})",
        )
    return None


def build_evidence_for_video(
    run_dir: Path,
    track_items: list[dict],
    analysis: dict,
    gallery: dict,
    picks: dict[int, list[int]],
    video_index: int,
    html_dir: Path,
) -> list[EvidenceFrame]:
    pick_ids = picks.get(video_index, [])
    frames = build_coaching_evidence(run_dir, track_items, analysis, video_index, html_dir)
    thumb = copy_gallery_thumb(run_dir, gallery, pick_ids, video_index, html_dir)
    if thumb is not None:
        return [thumb, *frames]
    return frames


def publish_evidence_assets(stage_dir: Path, target_dir: Path) -> None:
    """Copy evidence/ subtree when dashboards are published outside the run folder."""
    src = stage_dir / "evidence"
    if not src.exists():
        return
    dst = target_dir / "evidence"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
