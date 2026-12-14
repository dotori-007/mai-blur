"""Sample frames from recording files on one global timeline."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from .inputs import InputFile
from .screens import ScreenClassifier
from .segment import Sample


def _iter_file(f: InputFile, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(f.path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video file: {f.path}")
        vfps = cap.get(cv2.CAP_PROP_FPS)
        if not vfps > 0:
            raise ValueError(f"invalid fps {vfps}: {f.path}")
        # sample times lie on the global grid k / fps, so files butt together seamlessly
        k = math.ceil(f.offset_s * fps - 1e-9)
        pos = 0  # index of the next frame cap.read()/grab() will return
        while True:
            t = k / fps
            local = t - f.offset_s
            if local >= f.duration_s - 1e-9:
                return
            target = max(int(round(local * vfps)), pos)
            while pos < target:
                if not cap.grab():
                    return
                pos += 1
            ok, frame = cap.read()
            if not ok:
                return
            pos += 1
            yield t, frame
            k += 1
    finally:
        cap.release()


def iter_samples(files: list[InputFile], fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (global_time_s, frame) at ``fps`` across all files, in global order."""
    last = -math.inf
    for f in sorted(files, key=lambda x: x.offset_s):
        for t, frame in _iter_file(f, fps):
            if t <= last:  # overlapping recordings: keep the earlier file's sample
                continue
            last = t
            yield t, frame


def classify_all(
    files: list[InputFile],
    classifier: ScreenClassifier,
    fps: float = 2.0,
    progress: Callable[[float], None] | None = None,
) -> list[Sample]:
    samples = []
    for t, frame in iter_samples(files, fps):
        samples.append(Sample(t, classifier.classify(frame)))
        if progress is not None:
            progress(t)
    return samples
