"""Record types filled by the screen readers, plus rank and difficulty rules."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .segment import SongSegment


class Difficulty(str, Enum):
    BASIC = "BASIC"
    ADVANCED = "ADVANCED"
    EXPERT = "EXPERT"
    MASTER = "MASTER"
    REMASTER = "REMASTER"
    UTAGE = "UTAGE"


class ChartType(str, Enum):
    STD = "STD"
    DX = "DX"


JUDGEMENT_ROWS = ("tap", "hold", "slide", "touch", "break")
JUDGEMENT_COLS = ("critical", "perfect", "great", "good", "miss")


@dataclass
class Judgements:
    """rows[row][col] -> count, or None where the screen does not show that cell."""
    rows: dict[str, dict[str, int | None]]


@dataclass
class IntroInfo:
    track: int
    track_total: int | None
    difficulty: Difficulty
    level: str | None          # None: unreadable (doubtful)
    chart_type: ChartType
    prev_achievement: float | None
    prev_rank: str | None
    prev_dx_score: int | None
    jacket: np.ndarray | None = None


@dataclass
class ResultInfo:
    achievement: float
    rank: str
    combo: str | None  # FC, FC+, AP, AP+ or None
    judgements: Judgements
    fast: int
    late: int
    dx_score: int | None      # None: not readable (e.g. still sliding in)
    dx_score_max: int | None
    rating: int | None
    my_best: float | None = None  # "MY BEST" plate (previous best); None: absent/unread
    # chart info from the result screen's header (read for songs without an intro)
    difficulty: Difficulty | None = None
    level: str | None = None
    chart_type: ChartType | None = None


@dataclass
class SongRecord:
    segment: SongSegment
    intro: IntroInfo | None
    result: ResultInfo | None
    song_id: str | None
    title: str | None
    confidence: float
    # field names whose value is doubtful (readers.read_*_detail names, plus "title" for an
    # unconfirmed song match); the user is asked about exactly these
    doubtful: set[str] = field(default_factory=set)
    edited: bool = False          # the user confirmed / changed values
    # song-match candidates, best first: (song_id, title, score)
    alternatives: list[tuple[str, str, float]] = field(default_factory=list)
    cover: np.ndarray | None = None   # album art from the song DB (BGR)

    @property
    def prev_achievement(self) -> float | None:
        """Previous best: the intro's record, else the result screen's MY BEST."""
        if self.intro is not None:
            return self.intro.prev_achievement
        return self.result.my_best if self.result is not None else None


# (minimum achievement, rank), checked top-down.
_RANKS = [(100.5, "SSS+"), (100.0, "SSS"), (99.5, "SS+"), (99.0, "SS"), (98.0, "S+"),
          (97.0, "S"), (94.0, "AAA"), (90.0, "AA"), (80.0, "A"), (75.0, "BBB"),
          (70.0, "BB"), (60.0, "B"), (50.0, "C")]


def rank_for(achievement: float) -> str:
    """Rank for an achievement percentage in 0..101 (101 is the max with all breaks)."""
    if not (0.0 <= achievement <= 101.0):  # also rejects NaN
        raise ValueError(f"achievement out of range 0..101: {achievement!r}")
    for lo, rank in _RANKS:
        if achievement >= lo:
            return rank
    return "D"


# Reference card-border colours, RGB.  MASTER values come from the two fixture recordings
# (v1 median BGR (230,110,180), v2 (228,82,161)); EXPERT and Re:MASTER add the medians of
# the user captures intro_expert_lv10 / intro_remaster_13p (tests/fixtures/crops); BASIC,
# ADVANCED and UTAGE are nominal maimai colours, not yet calibrated against real frames.
DIFFICULTY_REFS_RGB: dict[Difficulty, list[tuple[int, int, int]]] = {
    Difficulty.BASIC: [(70, 200, 70)],
    Difficulty.ADVANCED: [(250, 190, 10)],
    Difficulty.EXPERT: [(250, 70, 80), (255, 96, 120)],
    Difficulty.MASTER: [(180, 110, 230), (161, 82, 228)],
    Difficulty.REMASTER: [(235, 225, 250), (228, 210, 235)],
    Difficulty.UTAGE: [(255, 60, 190), (254, 126, 253)],
}


# Doubt rule for the colour classification.  The calibrated MASTER reads (6 fixture intros
# of the two recordings + the 1080p spec sample) lie within 14 of a MASTER reference, and
# their nearest other difficulty is >= 84 further away.  A read can move by that spread s
# towards another reference, changing both distances by up to s, so the ranking is only
# trusted when the runner-up is more than 2 * 14 ~ 30 further away than the winner.
DIFFICULTY_MIN_MARGIN = 30.0


def classify_difficulty_detail(bgr: tuple[int, int, int]) -> tuple[Difficulty, float]:
    """Nearest reference colour (Euclidean in BGR) -> (difficulty, margin): how much further
    the nearest *other* difficulty is.  Below DIFFICULTY_MIN_MARGIN the read is doubtful."""
    b, g, r = bgr
    dist: dict[Difficulty, float] = {}
    for diff, refs in DIFFICULTY_REFS_RGB.items():
        dist[diff] = min(math.sqrt((r - rr) ** 2 + (g - rg) ** 2 + (b - rb) ** 2)
                         for rr, rg, rb in refs)
    ranked = sorted(dist, key=dist.get)
    return ranked[0], dist[ranked[1]] - dist[ranked[0]]


def classify_difficulty(bgr: tuple[int, int, int]) -> Difficulty:
    """Nearest reference colour (Euclidean in BGR) -> difficulty."""
    return classify_difficulty_detail(bgr)[0]
