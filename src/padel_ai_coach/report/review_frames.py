from __future__ import annotations

import json
from pathlib import Path

import cv2

from padel_ai_coach.shared.paths import REPO_ROOT


def export_review_frames(
    run_dir: Path,
    *,
    samples_per_video: int = 12,
    tracked_picks: int = 6,
    fix_video_1_rotation: bool = True,
) -> Path:
    """Write review stills under ``s7-coach-review/video_NN/`` for coach analysis."""
    run_dir = run_dir.resolve()
    review_root = run_dir / "s7-coach-review"
    review_root.mkdir(parents=True, exist_ok=True)

    track_path = run_dir / "s3-identify-player" / "player_track.json"
    frame_index_path = run_dir / "s2-frames" / "frame_index.json"
    if not track_path.exists() or not frame_index_path.exists():
        raise FileNotFoundError("S7 frame export requires S2 frames and S3 player_track.json")

    track = json.loads(track_path.read_text(encoding="utf-8"))
    frames_idx = json.loads(frame_index_path.read_text(encoding="utf-8"))["frames"]
    by_idx = {int(f["index"]): f for f in frames_idx}

    for vi in _video_indices(run_dir, track):
        _export_uniform_samples(run_dir, review_root, vi, samples_per_video)
        _export_tracked_stills(track, by_idx, review_root, vi, tracked_picks)
        if fix_video_1_rotation and vi == 1:
            _export_upright_rotated(run_dir, review_root)

    return review_root


def _video_indices(run_dir: Path, track: dict) -> list[int]:
    ingest = run_dir / "s1-ingest" / "ingest_manifest.json"
    if ingest.exists():
        data = json.loads(ingest.read_text(encoding="utf-8"))
        return list(range(len(data.get("normalized_videos") or [])))
    return sorted({int(t["video_index"]) for t in track.get("tracks", []) if "video_index" in t})


def _export_uniform_samples(run_dir: Path, review_root: Path, vi: int, count: int) -> None:
    vid = run_dir / "s1-ingest" / f"normalized_{vi:02d}.mp4"
    out = review_root / f"video_{vi:02d}"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(vid))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        cap.release()
        return
    for i in range(count):
        idx = int(total * i / max(1, count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        t_ms = int((idx / fps) * 1000)
        cv2.imwrite(str(out / f"sample_{i:02d}_t{t_ms}.jpg"), frame)
    cap.release()


def _export_tracked_stills(
    track: dict,
    by_idx: dict[int, dict],
    review_root: Path,
    vi: int,
    picks: int,
) -> None:
    items = [t for t in track.get("tracks", []) if int(t.get("video_index", -1)) == vi and t.get("bbox")]
    items.sort(key=lambda t: float(t.get("player_id_confidence", 0)), reverse=True)
    step = max(1, len(items) // picks)
    selected = items[::step][:picks]
    out = review_root / f"video_{vi:02d}" / "tracked"
    out.mkdir(parents=True, exist_ok=True)
    for t in selected:
        fi = int(t["frame_index"])
        meta = by_idx.get(fi)
        if not meta:
            continue
        img = cv2.imread(meta["path"])
        if img is None:
            continue
        b = t["bbox"]
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        tc = int(float(t["timestamp_ms"]) // 1000)
        m, s = divmod(tc, 60)
        h_tc, m = divmod(m, 60)
        conf = float(t.get("player_id_confidence", 0))
        label = f"{h_tc:02d}:{m:02d}:{s:02d} c={conf:.2f}"
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"f{fi:06d}.jpg"), img)


def _export_upright_rotated(run_dir: Path, review_root: Path) -> None:
    vid = run_dir / "s1-ingest" / "normalized_01.mp4"
    out = review_root / "video_01"
    cap = cv2.VideoCapture(str(vid))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    for pct in (25, 50, 75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * pct / 100))
        ok, frame = cap.read()
        if ok:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite(str(out / f"upright_pct{pct}.jpg"), frame)
    cap.release()


def review_frame_paths(review_root: Path, vi: int, html_dir: Path) -> list[tuple[str, str]]:
    """Relative (src, caption) pairs for dashboard evidence from review folder."""
    video_dir = review_root / f"video_{vi:02d}"
    if not video_dir.exists():
        return []
    paths: list[Path] = []
    for sub in ("tracked", ""):
        folder = video_dir / sub if sub else video_dir
        if folder.is_dir():
            paths.extend(sorted(folder.glob("*.jpg")))
    seen: set[str] = set()
    frames: list[tuple[str, str]] = []
    for path in paths[:8]:
        key = path.name
        if key in seen:
            continue
        seen.add(key)
        try:
            rel = path.resolve().relative_to(html_dir.resolve()).as_posix()
        except ValueError:
            rel = path.relative_to(REPO_ROOT).as_posix()
        cap = path.stem.replace("_", " ")
        frames.append((rel, cap))
    return frames
