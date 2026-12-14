"""Input discovery and the global timeline across recording files."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mkv", ".mov"}
_NAME_RE = re.compile(r"(\d{4})[ _-](\d{2})[ _-](\d{2})[ _-](\d{2})[ _-](\d{2})[ _-](\d{2})")


@dataclass(frozen=True)
class InputFile:
    path: Path
    start: datetime
    duration_s: float
    offset_s: float


def _duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video file: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not (fps > 0 and n > 0):
        raise ValueError(f"non-positive duration (fps={fps}, frames={n}): {path}")
    return n / fps


def parse_start(path: Path, duration_s: float | None = None) -> datetime:
    m = _NAME_RE.search(Path(path).stem)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            pass
    if duration_s is None:
        duration_s = _duration(Path(path))
    mtime = datetime.fromtimestamp(Path(path).stat().st_mtime)
    return mtime - timedelta(seconds=duration_s)


def discover_inputs(paths: list[Path]) -> list[InputFile]:
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
        else:
            found.append(p)
    probed = []
    for f in found:
        d = _duration(f)
        probed.append((parse_start(f, d), f, d))
    probed.sort(key=lambda t: (t[0], str(t[1])))
    if not probed:
        return []
    t0 = probed[0][0]
    return [InputFile(f, s, d, (s - t0).total_seconds()) for s, f, d in probed]


def global_to_local(files: list[InputFile], t: float) -> tuple[InputFile, float] | None:
    for f in files:
        if f.offset_s <= t < f.offset_s + f.duration_s:
            return f, t - f.offset_s
    return None
