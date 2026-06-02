from __future__ import annotations

import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DiscoveredSource:
    path: Path
    kind: str


def discover_sources(source_dir: Path) -> list[DiscoveredSource]:
    sources: list[DiscoveredSource] = []
    if not source_dir.exists():
        return sources

    for path in sorted(source_dir.iterdir()):
        if path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix == ".mp4":
            sources.append(DiscoveredSource(path=path, kind="video"))
        elif suffix == ".zip":
            sources.append(DiscoveredSource(path=path, kind="archive"))

    return sources


def extract_archive(archive: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            target = dest / Path(name).name
            with zf.open(name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if target.suffix.lower() in {".mp4", ".mov", ".mkv"}:
                extracted.append(target)
    return extracted


def resolve_video_paths(source_dir: Path, work_dir: Path) -> list[Path]:
    videos: list[Path] = []
    for item in discover_sources(source_dir):
        if item.kind == "video":
            videos.append(item.path)
        elif item.kind == "archive":
            videos.extend(extract_archive(item.path, work_dir / "extracted"))
    return sorted(set(videos))
