"""Face detection on the camera panel (OpenCV YuNet): suggests blur regions and adds
moving blur boxes where a face shows up outside the fixed regions.

YuNet misses most side views and faces behind glasses or hands (on the two sample
recordings it fired on ~10% of the frames that showed a face), so it is only an aid: the
fixed regions (blur.py) are the protection, the detector a second layer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .blur import BlurRegion, data_dir

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             + MODEL_NAME)
SCORE = 0.3          # low: a false blur costs little, a missed face is the failure
HOLD_S = 0.5         # a detection blurs this long before and after it (flicker gaps)
PAD = 0.2            # box grows by this fraction on every side
SUGGEST_PAD = 1.0    # suggested regions: a face-size margin around where faces were seen

Box = tuple[float, float, float, float]   # camera-relative x, y, w, h


@dataclass
class FaceTrack:
    box: Box
    t0: float
    t1: float


def model_path(download: bool = True, root: Path | None = None) -> Path | None:
    """The YuNet model file (downloaded once into the data dir); None when unavailable."""
    path = (root or data_dir() / "models") / MODEL_NAME
    if path.exists() and path.stat().st_size > 100_000:
        return path
    if not download:
        return None
    try:
        import requests
        r = requests.get(MODEL_URL, timeout=30)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        os.replace(tmp, path)
        return path
    except Exception:          # offline or blocked: fixed regions only
        return None


class FaceDetector:
    def __init__(self, model: Path, score: float = SCORE):
        self._model, self._score = str(model), score
        self._det = None
        self._size: tuple[int, int] | None = None

    def detect(self, cam: np.ndarray) -> list[Box]:
        h, w = cam.shape[:2]
        if self._det is None:
            self._det = cv2.FaceDetectorYN.create(self._model, "", (w, h), self._score, 0.3, 50)
            self._size = (w, h)
        elif self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(cam)
        if faces is None:
            return []
        return [(float(f[0]) / w, float(f[1]) / h, float(f[2]) / w, float(f[3]) / h)
                for f in faces]


def pad_box(b: Box, pad: float) -> Box:
    x, y, w, h = b
    x0, y0 = max(0.0, x - pad * w), max(0.0, y - pad * h)
    x1, y1 = min(1.0, x + w + pad * w), min(1.0, y + h + pad * h)
    return x0, y0, x1 - x0, y1 - y0


def _overlap(a: Box, b: Box) -> bool:
    return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and
            a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


def _union(a: Box, b: Box) -> Box:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


def track_boxes(dets: list[tuple[float, list[Box]]], hold: float = HOLD_S, pad: float = PAD
                ) -> list[FaceTrack]:
    """Detections (time, boxes) -> blur intervals: each padded box covers [t-hold, t+hold];
    intervals that overlap in time and space merge (union box, union time)."""
    tracks: list[FaceTrack] = []
    for t, boxes in sorted(dets, key=lambda d: d[0]):
        for b in boxes:
            nb, t0, t1 = pad_box(b, pad), max(0.0, t - hold), t + hold
            for tr in tracks:
                if tr.t1 >= t0 and _overlap(tr.box, nb):
                    tr.box, tr.t1 = _union(tr.box, nb), max(tr.t1, t1)
                    break
            else:
                tracks.append(FaceTrack(nb, t0, t1))
    return _merge_tracks(tracks)


def _merge_tracks(tracks: list[FaceTrack]) -> list[FaceTrack]:
    merged = True
    while merged:
        merged = False
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                a, b = tracks[i], tracks[j]
                if a.t0 <= b.t1 and b.t0 <= a.t1 and _overlap(a.box, b.box):
                    tracks[i] = FaceTrack(_union(a.box, b.box), min(a.t0, b.t0), max(a.t1, b.t1))
                    del tracks[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(tracks, key=lambda tr: tr.t0)


def suggest_regions(dets: list[tuple[float, list[Box]]], pad: float = SUGGEST_PAD
                    ) -> list[BlurRegion]:
    """Where faces were seen over the whole recording -> a few generous fixed regions."""
    groups: list[Box] = []
    for _, boxes in dets:
        for b in boxes:
            nb = pad_box(b, pad)
            for k, g in enumerate(groups):
                if _overlap(g, nb):
                    groups[k] = _union(g, nb)
                    break
            else:
                groups.append(nb)
    changed = True
    while changed:                      # groups grown into each other
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if _overlap(groups[i], groups[j]):
                    groups[i] = _union(groups[i], groups[j])
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    return [BlurRegion(*g).clamped() for g in groups]


def scan(frames, detector: FaceDetector, camera_crop) -> list[tuple[float, list[Box]]]:
    """frames: iterable of (time, full frame); camera_crop(frame) -> camera panel."""
    out = []
    for t, f in frames:
        boxes = detector.detect(camera_crop(f))
        if boxes:
            out.append((t, boxes))
    return out


def outside(box: Box, regions: list[BlurRegion], cover: float = 0.9) -> bool:
    """True unless a fixed region already covers `cover` of the box's area."""
    x, y, w, h = box
    area = max(w * h, 1e-9)
    for r in regions:
        ix = max(0.0, min(x + w, r.x + r.w) - max(x, r.x))
        iy = max(0.0, min(y + h, r.y + r.h) - max(y, r.y))
        if ix * iy >= cover * area:
            return False
    return True
