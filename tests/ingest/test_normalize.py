from __future__ import annotations

import json
import subprocess
from pathlib import Path

from padel_ai_coach.ingest import normalize


def _fake_run(stdout: str, returncode: int = 0):
    def _run(cmd, capture_output, text, check):  # noqa: ARG001 - signature match
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

    return _run


def test_ffprobe_rotation_reads_rotate_tag(monkeypatch):
    payload = json.dumps({"streams": [{"tags": {"rotate": "90"}}]})
    monkeypatch.setattr(subprocess, "run", _fake_run(payload))
    assert normalize._ffprobe_rotation(Path("x.mp4"), "stream_tags=rotate") == 90


def test_ffprobe_rotation_reads_side_data(monkeypatch):
    payload = json.dumps({"streams": [{"side_data_list": [{"rotation": -90}]}]})
    monkeypatch.setattr(subprocess, "run", _fake_run(payload))
    # -90 normalizes to a positive clockwise angle.
    assert normalize._ffprobe_rotation(Path("x.mp4"), "stream_side_data=rotation") == 270


def test_ffprobe_rotation_returns_none_on_unsupported_selector(monkeypatch):
    # A build that rejects the selector exits non-zero with no usable stdout.
    monkeypatch.setattr(subprocess, "run", _fake_run("", returncode=1))
    assert normalize._ffprobe_rotation(Path("x.mp4"), "stream_side_data=rotation") is None


def test_ffprobe_rotation_returns_none_when_binary_missing(monkeypatch):
    def _raise(*_args, **_kwargs):
        raise OSError("ffprobe not found")

    monkeypatch.setattr(subprocess, "run", _raise)
    assert normalize._ffprobe_rotation(Path("x.mp4"), "stream_tags=rotate") is None


def test_probe_falls_back_to_rotate_tag_when_side_data_unsupported(monkeypatch):
    # Mimics the broken toolchain: stream_side_data selector fails (None), but
    # the rotate-tag query works and returns 90.
    def _selector(path, entries):  # noqa: ARG001
        return None if entries.startswith("stream_side_data") else 90

    monkeypatch.setattr(normalize, "_ffprobe_rotation", _selector)
    assert normalize._probe_rotation_degrees(Path("x.mp4")) == 90


def test_probe_falls_back_to_opencv_meta(monkeypatch):
    monkeypatch.setattr(normalize, "_ffprobe_rotation", lambda *_: None)
    monkeypatch.setattr(normalize, "_opencv_rotation_meta", lambda _path: 90)
    assert normalize._probe_rotation_degrees(Path("x.mp4")) == 90


def test_normalize_copy_fallback_reports_uncorrected(monkeypatch, tmp_path: Path):
    source = tmp_path / "src.mp4"
    source.write_bytes(b"fake")
    dest = tmp_path / "out.mp4"

    monkeypatch.setattr(normalize, "_probe_rotation_degrees", lambda _p: 90)
    monkeypatch.setattr(normalize, "_try_ffmpeg_normalize", lambda *a, **k: False)
    monkeypatch.setattr(normalize, "_opencv_readable", lambda _p: True)

    result = normalize._normalize_video(source, dest)

    assert result.rotation_degrees == 90
    # ffmpeg never baked anything, so we must not claim a correction.
    assert result.rotation_corrected is False
    assert dest.exists()


def test_normalize_ffmpeg_bake_reports_corrected(monkeypatch, tmp_path: Path):
    source = tmp_path / "src.mp4"
    source.write_bytes(b"fake")
    dest = tmp_path / "out.mp4"

    monkeypatch.setattr(normalize, "_probe_rotation_degrees", lambda _p: 90)
    monkeypatch.setattr(normalize, "_try_ffmpeg_normalize", lambda *a, **k: True)

    result = normalize._normalize_video(source, dest)

    assert result.rotation_degrees == 90
    assert result.rotation_corrected is True


def test_normalize_no_rotation_not_marked_corrected(monkeypatch, tmp_path: Path):
    source = tmp_path / "src.mp4"
    source.write_bytes(b"fake")
    dest = tmp_path / "out.mp4"

    monkeypatch.setattr(normalize, "_probe_rotation_degrees", lambda _p: 0)
    monkeypatch.setattr(normalize, "_try_ffmpeg_normalize", lambda *a, **k: True)

    result = normalize._normalize_video(source, dest)

    assert result.rotation_degrees == 0
    assert result.rotation_corrected is False
