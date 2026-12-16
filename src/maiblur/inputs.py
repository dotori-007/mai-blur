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


MP4_EPOCH_OFFSET = 2082844800    # seconds from 1904-01-01 (mp4 clock) to 1970-01-01 UTC
META_TOLERANCE_S = 600           # metadata must agree with the file name this closely


def mp4_created(path: Path) -> datetime | None:
    """The mp4/mov 'media created' time (moov/mvhd creation_time, UTC) as local time, or
    None (no such box, zero, unreadable or not an mp4)."""
    try:
        with open(path, "rb") as fh:
            end = fh.seek(0, 2)
            pos = 0
            while pos + 8 <= end:                      # top level: find moov
                fh.seek(pos)
                size, kind = int.from_bytes(fh.read(4), "big"), fh.read(4)
                head = 8
                if size == 1:
                    size, head = int.from_bytes(fh.read(8), "big"), 16
                elif size == 0:
                    size = end - pos
                if size < head:
                    return None
                if kind == b"moov":
                    body = fh.read(min(size - head, 1 << 16))
                    i = body.find(b"mvhd")
                    if i < 4:
                        return None
                    ver = body[i + 4]
                    raw = body[i + 8:i + (16 if ver == 1 else 12)]
                    secs = int.from_bytes(raw, "big") - MP4_EPOCH_OFFSET
                    return datetime.fromtimestamp(secs) if secs > 0 else None
                pos += size
    except (OSError, ValueError, OverflowError):
        return None
    return None


def parse_start(path: Path, duration_s: float | None = None) -> datetime:
    """Recording start.  The metadata (media created = end of recording) is used when the
    file name has no time, or when it agrees with the name's time within META_TOLERANCE_S;
    files that were uploaded or re-saved carry that later time, so then the name wins.
    Without either: file modified time minus the duration."""
    path = Path(path)
    named = None
    m = _NAME_RE.search(path.stem)
    if m:
        try:
            named = datetime(*map(int, m.groups()))
        except ValueError:
            pass
    created = mp4_created(path)
    if created is not None:
        if duration_s is None:
            duration_s = _duration(path)
        meta = created - timedelta(seconds=duration_s)
        if named is None or abs((meta - named).total_seconds()) <= META_TOLERANCE_S:
            return meta
    if named is not None:
        return named
    if duration_s is None:
        duration_s = _duration(path)
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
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
