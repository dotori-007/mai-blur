"""Screen-kind classifier based on fixed game-UI elements.

Every cue is a colour test on a small layout region (see layouts/*.json, keys "main.*"/"sub.*"),
so it is resolution independent and needs nothing beyond OpenCV + NumPy:

* PLAY        - the white judgement ring around the play field (polar profile of main.circle),
                or - when the ring is hidden (FULL COMBO / ALL PERFECT end-of-song animation) -
                a dark main circle while the sub monitor still shows the in-play song panel
                (navy title bar, sub.play_title_bar).
* TRANSITION  - the pink/white curtain pattern filling the main circle.
* RESULT      - the navy song-title bar under "CLEAR!" (main.result_title_bar), or the
                judgement table on the sub monitor (blue header column + white cells).
* TRACK_INTRO - white "TRACK n" bar above the song card + navy title bar under the jacket.
* SONG_SELECT - blue BACK + orange NEXT buttons at the bottom of the main circle, plus the white
                countdown digits between them (the CONTINUE? screen reuses the same
                blue/orange buttons for NO/YES but has no countdown). Covers both the song list
                and the difficulty-select step.
* OTHER       - everything else (login, attract, GAME OVER, total result, ...).
"""
from __future__ import annotations

from enum import Enum

import cv2
import numpy as np

from .layout import Layout, crop


class ScreenKind(str, Enum):
    PLAY = "play"
    TRACK_INTRO = "track_intro"
    RESULT = "result"
    SONG_SELECT = "song_select"
    TRANSITION = "transition"
    OTHER = "other"


# HSV colour boxes (OpenCV: H 0-179, S/V 0-255): (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi)
NAVY = (100, 116, 170, 255, 80, 170)            # title bars (result + intro)
WHITE = (0, 179, 0, 50, 200, 255)
BUTTON_BLUE = (98, 116, 140, 255, 180, 255)     # BACK
BUTTON_ORANGE = (5, 22, 140, 255, 180, 255)     # NEXT
TABLE_BLUE = (110, 128, 130, 255, 110, 230)     # judgement table row headers
TABLE_CELL = (0, 179, 0, 80, 200, 255)          # white / pale-blue table cells
PINK = (135, 175, 40, 255, 150, 255)            # transition curtain

POLAR = 256                 # main.circle is resampled to a POLAR x POLAR square
RING_WIN = (0.85, 0.93)     # radial search window; the ring sits at ~0.89 of the screen radius
INNER_R = (0.74, 0.80)      # play field just inside the ring
OUTER_R = (0.95, 0.99)      # band between ring and screen edge (black during play)

REQUIRED_REGIONS = (
    "main.circle", "main.result_title_bar", "main.intro_track_bar", "main.intro_title_bar",
    "main.select_back", "main.select_next", "main.select_timer",
    "sub.play_title_bar", "sub.result_table_header", "sub.result_table_cells",
)


def _frac(hsv: np.ndarray, box: tuple[int, int, int, int, int, int]) -> float:
    if hsv.size == 0:
        return 0.0
    h0, h1, s0, s1, v0, v1 = box
    m = cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    return float(np.count_nonzero(m)) / m.size


class ScreenClassifier:
    # Thresholds are deliberately far from the observed class distributions (see report).
    RING_MIN = 0.5
    TRANSITION_MIN = 0.9
    DARK_MAIN_V = 80        # median brightness of the main circle below which it counts as dark
    BAR_MIN = 0.5
    TITLE_TEXT_MIN = 0.01   # white song title on the result bar: 0.036+ seen; the dark-blue
                            # rainbow band on the screen after the result has none
    BUTTON_MIN = 0.4
    TIMER_MIN = 0.08        # white countdown digits cover ~0.15-0.22 of main.select_timer
    TABLE_HEADER_MIN = 0.5
    TABLE_CELL_MIN = 0.6

    def __init__(self, layout: Layout):
        missing = [k for k in REQUIRED_REGIONS if k not in layout.regions]
        if missing:
            raise ValueError(f"layout {layout.name!r} lacks regions: {missing}")
        self.layout = layout
        self._rects = {k: layout.region(k) for k in REQUIRED_REGIONS}
        n = POLAR
        yy, xx = np.mgrid[0:n, 0:n]
        rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) / (n / 2)
        self._disc = rr < 0.85              # curtain / brightness test area inside the circle
        self._disc_n = int(self._disc.sum())

    def _hsv(self, frame: np.ndarray, key: str) -> np.ndarray:
        return cv2.cvtColor(crop(frame, self._rects[key]), cv2.COLOR_BGR2HSV)

    def features(self, frame: np.ndarray) -> dict[str, float]:
        circ = cv2.resize(crop(frame, self._rects["main.circle"]), (POLAR, POLAR),
                          interpolation=cv2.INTER_AREA)
        f = {"ring": self._ring_score(circ)}

        chsv = cv2.cvtColor(circ, cv2.COLOR_BGR2HSV)
        disc = self._disc
        cur = (cv2.inRange(chsv, WHITE[::2], WHITE[1::2]) | cv2.inRange(chsv, PINK[::2], PINK[1::2]))
        f["curtain_main"] = float(np.count_nonzero(cur[disc])) / self._disc_n
        f["main_v"] = float(np.median(chsv[..., 2][disc]))
        f["play_panel"] = _frac(self._hsv(frame, "sub.play_title_bar"), NAVY)

        bar = self._hsv(frame, "main.result_title_bar")
        f["result_bar"] = _frac(bar, NAVY)
        f["result_text"] = _frac(bar, WHITE)
        f["table_header"] = _frac(self._hsv(frame, "sub.result_table_header"), TABLE_BLUE)
        f["table_cells"] = _frac(self._hsv(frame, "sub.result_table_cells"), TABLE_CELL)
        f["intro_track"] = _frac(self._hsv(frame, "main.intro_track_bar"), WHITE)
        f["intro_title"] = _frac(self._hsv(frame, "main.intro_title_bar"), NAVY)
        f["back"] = _frac(self._hsv(frame, "main.select_back"), BUTTON_BLUE)
        f["next"] = _frac(self._hsv(frame, "main.select_next"), BUTTON_ORANGE)
        f["timer"] = _frac(self._hsv(frame, "main.select_timer"), WHITE)
        return f

    @staticmethod
    def _ring_score(circ: np.ndarray) -> float:
        """Fraction of angles where a bright thin ring stands out from both its sides."""
        gray = cv2.cvtColor(circ, cv2.COLOR_BGR2GRAY)
        c = (POLAR - 1) / 2
        polar = cv2.warpPolar(gray, (POLAR // 2, 180), (c, c), POLAR / 2,
                              cv2.WARP_POLAR_LINEAR).astype(np.int16)
        n = polar.shape[1]

        def band(lo, hi):
            return polar[:, int(lo * n):max(int(hi * n), int(lo * n) + 1)]

        ring = band(*RING_WIN).max(axis=1)
        inner = np.median(band(*INNER_R), axis=1)
        outer = np.median(band(*OUTER_R), axis=1)
        ok = (ring > 160) & (ring - np.maximum(inner, outer) > 50)
        return float(ok.mean())

    def classify(self, frame: np.ndarray) -> ScreenKind:
        f = self.features(frame)
        if f["curtain_main"] >= self.TRANSITION_MIN:
            return ScreenKind.TRANSITION
        if f["ring"] >= self.RING_MIN or (
                f["play_panel"] >= self.BAR_MIN and f["main_v"] < self.DARK_MAIN_V):
            return ScreenKind.PLAY
        if (f["result_bar"] >= self.BAR_MIN and f["result_text"] >= self.TITLE_TEXT_MIN) or (
                f["table_header"] >= self.TABLE_HEADER_MIN and f["table_cells"] >= self.TABLE_CELL_MIN):
            return ScreenKind.RESULT
        if f["intro_track"] >= self.BAR_MIN and f["intro_title"] >= self.BAR_MIN:
            return ScreenKind.TRACK_INTRO
        if (f["back"] >= self.BUTTON_MIN and f["next"] >= self.BUTTON_MIN
                and f["timer"] >= self.TIMER_MIN):
            return ScreenKind.SONG_SELECT
        return ScreenKind.OTHER
