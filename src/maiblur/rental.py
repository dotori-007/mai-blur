"""Rentals: the recordings of one arcade-machine rental (a few hours, possibly past
midnight), split where the recordings stop for RENTAL_GAP_S or longer."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .analyze import Analysis
from .records import SongRecord

RENTAL_GAP_S = 3 * 3600     # recordings this far apart belong to different rentals


@dataclass
class Rental:
    name: str                                   # "20260925_대여" (first recording's date)
    day: date
    games: list[list[SongRecord]] = field(default_factory=list)


def _game_start(a: Analysis, game: list[SongRecord]) -> datetime | None:
    s = game[0].segment
    return a.wall(s.intro_start if s.intro_start is not None else s.play_start)


def split_rentals(a: Analysis) -> list[Rental]:
    """Group the games by rental, in time order; rentals without a game are left out."""
    files = sorted(a.inputs, key=lambda f: f.start)
    spans: list[list[datetime]] = []            # [start, end] of each rental
    for f in files:
        end = f.start + timedelta(seconds=f.duration_s)
        if spans and (f.start - spans[-1][1]).total_seconds() < RENTAL_GAP_S:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([f.start, end])
    groups: list[list[list[SongRecord]]] = [[] for _ in spans]
    for game in a.games:
        t = _game_start(a, game)
        k = 0
        for i, (s, _) in enumerate(spans):      # the last rental that started before it
            if t is not None and s <= t:
                k = i
        if groups:
            groups[k].append(game)
    out: list[Rental] = []
    used: dict[str, int] = {}
    for (s, _), games in zip(spans, groups):
        if not games:
            continue
        base = f"{s:%Y%m%d}_대여"
        used[base] = used.get(base, 0) + 1
        out.append(Rental(base if used[base] == 1 else f"{base}_{used[base]}", s.date(), games))
    return out
