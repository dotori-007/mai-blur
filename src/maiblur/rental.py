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


RANK_ORDER = ["SSS+", "SSS", "SS+", "SS", "S+", "S", "AAA", "AA", "A", "BBB", "BB", "B", "C",
              "D"]


def rating_gain(recs: list[SongRecord], start: int | None) -> int | None:
    """Last rating read on a result screen minus the typed-in start rating; without one,
    minus the first result's rating (that song's own gain is then not counted)."""
    ratings = [r.result.rating for r in recs if r.result.rating is not None]
    if not ratings:
        return None
    if start is not None:
        return ratings[-1] - start
    return ratings[-1] - ratings[0] if len(ratings) >= 2 else None


@dataclass
class RentalStats:
    n_games: int
    n_songs: int
    best: SongRecord | None                     # highest achievement
    top_gain: tuple[SongRecord, float] | None   # biggest rise over the previous best
    ranks: list[tuple[str, int]]                # best rank first, only ranks that occur
    rating: int | None                          # last rating read
    rating_gain: int | None


def rental_stats(r: Rental, start_rating: int | None) -> RentalStats:
    recs = [rec for g in r.games for rec in g]
    best = max(recs, key=lambda x: x.result.achievement, default=None)
    rises = [(x, x.result.achievement - x.prev_achievement) for x in recs
             if x.prev_achievement is not None and x.result.achievement > x.prev_achievement]
    top = max(rises, key=lambda t: t[1], default=None)
    counts: dict[str, int] = {}
    for x in recs:
        counts[x.result.rank] = counts.get(x.result.rank, 0) + 1
    order = {k: i for i, k in enumerate(RANK_ORDER)}
    ranks = sorted(counts.items(), key=lambda kv: order.get(kv[0], len(order)))
    ratings = [x.result.rating for x in recs if x.result.rating is not None]
    return RentalStats(len(r.games), len(recs), best, top, ranks,
                       ratings[-1] if ratings else None, rating_gain(recs, start_rating))
