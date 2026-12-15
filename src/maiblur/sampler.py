"""Sample frames from recording files on one global timeline."""
from __future__ import annotations

import math
import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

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


def _prefetch(items: Iterable, depth: int = 8) -> Iterator:
    """Run ``items`` on a helper thread, ``depth`` ahead: OpenCV releases the GIL while it
    decodes, so the next frames are read while the caller classifies this one."""
    q: queue.Queue = queue.Queue(depth)
    stop = threading.Event()
    end = object()

    def run():
        try:
            for x in items:
                if stop.is_set():
                    return
                q.put((x, None))
        except BaseException as e:  # handed to the consumer
            q.put((end, e))
            return
        q.put((end, None))

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        while True:
            x, err = q.get()
            if x is end:
                if err is not None:
                    raise err
                return
            yield x
    finally:
        stop.set()
        while th.is_alive():  # unblock a producer waiting on a full queue
            try:
                q.get_nowait()
            except queue.Empty:
                th.join(0.05)


def _classify_file(f: InputFile, classifier: ScreenClassifier, fps: float,
                   tick: Callable[[InputFile, float], None]) -> list[Sample]:
    out = []
    for t, frame in _prefetch(_iter_file(f, fps)):
        out.append(Sample(t, classifier.classify(frame)))
        tick(f, t - f.offset_s)
    return out


def classify_all(
    files: list[InputFile],
    classifier: ScreenClassifier,
    fps: float = 2.0,
    progress: Callable[[float], None] | None = None,
    workers: int | None = None,
) -> list[Sample]:
    """Classify every input at ``fps``, several files at once; the result is in global
    order with the same overlap rule as iter_samples (the earlier file's sample wins).
    progress(seconds) gets the seconds of recording done so far, always on this thread."""
    files = sorted(files, key=lambda x: x.offset_s)
    if not files:
        return []
    # 2 measured best on a 12-thread laptop: more files at once only fight over the CPU
    workers = workers or min(len(files), 2)
    events: queue.Queue = queue.Queue()
    done = {id(f): 0.0 for f in files}

    def tick(f: InputFile, local: float) -> None:
        events.put((id(f), local))

    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(_classify_file, f, classifier, fps, tick) for f in files]
        while not all(fu.done() for fu in futs) or not events.empty():
            try:
                key, local = events.get(timeout=0.1)
            except queue.Empty:
                continue
            done[key] = max(done[key], local)
            if progress is not None:
                progress(sum(done.values()))
        per_file = [fu.result() for fu in futs]  # re-raises a worker's error
    if progress is not None:
        progress(sum(f.duration_s for f in files))
    samples, last = [], -math.inf
    for got in per_file:
        for smp in got:
            if smp.t <= last:
                continue
            last = smp.t
            samples.append(smp)
    return samples
