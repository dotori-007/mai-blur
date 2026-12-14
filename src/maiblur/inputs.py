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
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    return n / fps if fps > 0 else 0.0


def parse_start(path: Path) -> datetime:
    m = _NAME_RE.search(Path(path).stem)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            pass
    mtime = datetime.fromtimestamp(Path(path).stat().st_mtime)
    return mtime - timedelta(seconds=_duration(Path(path)))


def discover_inputs(paths: list[Path]) -> list[InputFile]:
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
        else:
            found.append(p)
    items = sorted(((parse_start(f), f) for f in found), key=lambda t: (t[0], str(t[1])))
    if not items:
        return []
    t0 = items[0][0]
    return [InputFile(f, s, _duration(f), (s - t0).total_seconds()) for s, f in items]


def global_to_local(files: list[InputFile], t: float) -> tuple[InputFile, float] | None:
    for f in files:
        if f.offset_s <= t < f.offset_s + f.duration_s:
            return f, t - f.offset_s
    return None
