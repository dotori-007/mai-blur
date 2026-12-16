"""Where on the recording a value was read: a small crop to type a value from.

The review screen shows, next to each value to check, just the part of the game screen it
came from (the DX score box, the judgement table, the intro card's previous best ...)
instead of the whole screen - and from the right screen (main or side).
"""
from __future__ import annotations

import cv2
import numpy as np

from .layout import Layout, Rect, crop
from .screens import ScreenClassifier, ScreenKind
from .readers import NO_OFFSET, main_offset
from .segment import SongSegment

# field -> candidate (screen, region keys); the first screen that was recorded wins
_TABLE = ("sub.result_table_header", "sub.result_table_grid")
SOURCES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "achievement": [("result", ("main.result_achievement",))],
    # the main-screen panel comes in late and is often skipped; the side screen's
    # name plate shows the same rating the whole time
    "rating": [("result", ("main.result_rating",)), ("result", ("sub.rating_plate",))],
    "dx_score": [("result", ("main.result_dx",))],
    "combo": [("result", ("main.result_combo_badge",))],
    "fast": [("result", ("sub.result_fast", "sub.result_late"))],
    "late": [("result", ("sub.result_fast", "sub.result_late"))],
    "prev_achievement": [("intro", ("main.intro_prev_ach", "main.intro_prev_dx")),
                         ("result", ("main.result_my_best",))],
    "prev_dx_score": [("intro", ("main.intro_prev_ach", "main.intro_prev_dx"))],
    "difficulty": [("intro", ("main.intro_card_border",)), ("result", ("main.result_diff_band",))],
    "chart_type": [("intro", ("main.intro_card_border",)), ("result", ("main.result_diff_band",))],
    "level": [("intro", ("main.intro_level", "main.intro_chart_badge")),
              ("result", ("main.result_diff_band",))],
    "track": [("intro", ("main.intro_track_bar",)), ("result", ("sub.track",))],
    "track_total": [("intro", ("main.intro_track_bar",)), ("result", ("sub.track",))],
    "title": [("intro", ("main.intro_title_bar",)), ("result", ("main.result_title_bar",))],
}
PAD = 0.35            # margin around the regions, fraction of their size
MIN_H = 220           # crops are scaled up to at least this height (px)
ANCHOR = {"intro": "main.intro_anchor", "result": "main.result_anchor"}
RESULT_FRAMES = 8     # result frames to look through (players often skip the screen)
EMPTY = 8.0           # crop sharpness below this = nothing legible (background, not shown yet)
KEEP = 0.6            # prefer the latest frame at least this sharp (numbers count up first)


def sources_for(name: str) -> list[tuple[str, tuple[str, ...]]]:
    if name.startswith("judgements."):
        return [("result", _TABLE)]
    return SOURCES.get(name, [])


def _bounds(rects: list[Rect], pad: float) -> Rect:
    x0, y0 = min(r.x for r in rects), min(r.y for r in rects)
    x1, y1 = max(r.x + r.w for r in rects), max(r.y + r.h for r in rects)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - py), min(1, x1 + px), min(1, y1 + py)
    return Rect(x0, y0, x1 - x0, y1 - y0)


def field_crop(frame: np.ndarray, layout: Layout, screen: str, keys: tuple[str, ...]
               ) -> np.ndarray:
    """The regions `keys` (one screen) with a margin, aligned like the readers align them."""
    off = NO_OFFSET
    if any(k.startswith("main.") for k in keys):
        off = main_offset(frame, layout, ANCHOR[screen])
    rects = []
    for k in keys:
        r = layout.region(k)
        if k.startswith("main."):
            r = Rect(r.x + off[0], r.y + off[1], r.w, r.h)
        rects.append(r)
    img = crop(frame, _bounds(rects, PAD))
    if img.shape[0] < MIN_H:
        s = MIN_H / img.shape[0]
        img = cv2.resize(img, (round(img.shape[1] * s), MIN_H), interpolation=cv2.INTER_CUBIC)
    return img


def frame_times(seg: SongSegment, screen: str, n: int = 6) -> list[float]:
    """Candidate frames of a screen: the last result frames, or the intro spread evenly.
    The result panels (DX score, combo, rating) come in one after another and the player
    often skips the screen early, so the last few frames alone may not show them."""
    if screen == "result":
        ts = seg.result_times or ([seg.result_start] if seg.result_start is not None else [])
        return list(ts[-RESULT_FRAMES:])
    ts = list(seg.intro_times)
    if len(ts) > n:
        ts = [ts[round(i * (len(ts) - 1) / (n - 1))] for i in range(n)]
    return ts


SURE_BAR = 0.8        # navy on the result title bar: the classifier's 0.5 also passes the
                      # rainbow on the screen after the result


def shows(clf: ScreenClassifier, frame: np.ndarray, screen: str) -> bool:
    """The frame really is that screen (the segment's edges can hold the next one)."""
    if screen == "intro":
        return clf.classify(frame) == ScreenKind.TRACK_INTRO
    f = clf.features(frame)
    return f["result_bar"] >= SURE_BAR or (f["table_header"] >= clf.TABLE_HEADER_MIN
                                           and f["table_cells"] >= clf.TABLE_CELL_MIN)


def sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def best_crop(frames: list[np.ndarray], layout: Layout, screen: str, keys: tuple[str, ...]
              ) -> tuple[np.ndarray | None, float]:
    """(crop, sharpness): the latest crop nearly as sharp as the sharpest one - screens
    fade in and out, panels come in late, numbers count up. Sharpness below EMPTY means
    the value is not on screen in any of the frames."""
    crops = [field_crop(f, layout, screen, keys) for f in frames]
    if not crops:
        return None, 0.0
    scores = [sharpness(c) for c in crops]
    top = max(scores)
    i = max(i for i, s in enumerate(scores) if s >= KEEP * top)
    return crops[i], scores[i]
