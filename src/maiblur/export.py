"""Export: analysis + recordings -> blurred per-song / per-game videos with cards.

Ties together cards.py (card images) and render.py (FFmpeg).
"""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np

from . import cards, render
from .analyze import Analysis, FrameSource, track_of
from .blur import BlurConfig
from .layout import Layout
from .records import SongRecord
from .rental import rental_stats, split_rentals

MODES = ("song", "game", "rental")
ALIASES = {"both": {"song", "game"}, "all": set(MODES)}

Progress = Callable[[str], None]


def doubtful_records(a: Analysis) -> list[tuple[int, SongRecord]]:
    return [(gi, r) for gi, g in enumerate(a.games, 1) for r in g if r.doubtful]


def song_label(rec: SongRecord) -> str:
    t = track_of(rec)
    chart, _ = cards.chart_text(rec)
    head = f"TRACK {t} " if t is not None else ""
    return f"{head}{rec.title or '곡명 미상'}" + (f" ({chart})" if chart else "")


def editor_frames(a: Analysis, n: int = 8) -> list[np.ndarray]:
    """A few frames spread evenly over the play parts, for the blur-region editor."""
    plays = [(r.segment.play_start, r.segment.result_start or r.segment.play_start + 60)
             for g in a.games for r in g]
    total = sum(e - s for s, e in plays)
    if total <= 0:
        return []
    times = []
    for k in range(n):
        left = (k + 0.5) / n * total
        for s, e in plays:
            if left <= e - s:
                times.append(s + left)
                break
            left -= e - s
    src = FrameSource(a.inputs)
    try:
        return [f for _, f in src.frames(times)]
    finally:
        src.close()


def _unique_len(plans: list[render.OutputPlan]) -> float:
    """Seconds to encode when every distinct clip of these plans is encoded once."""
    seen = {repr(c): render.clip_len(c) for p in plans for c in p.clips}
    return sum(seen.values())


def parse_modes(mode: str | set[str] | list[str]) -> set[str]:
    """'song,game' -> {'song', 'game'}; 'both' = song,game; 'all' = all three."""
    parts = [m.strip() for m in mode.split(",")] if isinstance(mode, str) else list(mode)
    out: set[str] = set()
    for m in parts:
        if m in ALIASES:
            out |= ALIASES[m]
        elif m in MODES:
            out.add(m)
        else:
            out = set()
            break
    if not out:
        raise ValueError(f"내보내기 방식은 {', '.join(MODES)} 중에서 쉼표로 고릅니다 "
                         f"(both = song,game, all = 셋 다): {mode!r}")
    return out


def export(a: Analysis, layout: Layout, blur: BlurConfig, out_dir: Path,
           mode: str | set[str], ffmpeg: Path, progress: Progress | None = None,
           fraction: Callable[[float], None] | None = None) -> list[Path]:
    """Write the videos (and chapter files) into out_dir, one folder per rental
    (``20261116_대여/``) holding the rental video and one folder per game
    (``20261116_0440_G1/``); returns the files written.
    mode: a set of song / game / rental, or the text form parse_modes reads.
    fraction(0..1) follows the work: cards, then the seconds FFmpeg has encoded."""
    modes = parse_modes(mode)
    say = progress or (lambda s: None)
    frac = fraction or (lambda f: None)
    w_cards = 0.05
    w_enc = 1.0 - w_cards
    rentals = split_rentals(a)
    want_summary = bool(modes & {"game", "rental"})
    n_cards = sum(len(g) + want_summary for r in rentals for g in r.games) \
        + ("rental" in modes) * sum(len(r.games) + 2 for r in rentals)
    done_cards = [0]

    def card_done() -> None:
        done_cards[0] += 1
        frac(w_cards * done_cards[0] / max(n_cards, 1))

    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = render.pick_encoder(ffmpeg)
    say(f"인코더: {encoder}")
    # several videos share footage (song / game / rental): encode every clip once, as a
    # piece, then join the pieces of each video without re-encoding the picture
    use_pieces = len(modes) > 1 or "rental" in modes
    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="maiblur-export-") as tmp:
        tmpd = Path(tmp)
        jobs: list[tuple[render.OutputPlan, Path, bool]] = []  # (plan, output, chapters?)
        for ri, rent in enumerate(rentals):
            rdir = out_dir / rent.name
            rdir.mkdir(parents=True, exist_ok=True)
            game_plans: list[render.OutputPlan] = []
            art_by: dict[int, str | None] = {}
            for n, game in enumerate(rent.games, 1):
                key = f"r{ri}_g{n}"
                card_pngs: list[Path | None] = []
                arts: list[str | None] = []
                for si, rec in enumerate(game):
                    say(f"{rent.name} 게임 {n} 카드 {si + 1}/{len(game)}")
                    art = cards.write_image(cards.art_of(rec), tmpd / f"{key}_{si}_art.png")
                    arts.append(art)
                    art_by[id(rec)] = art
                    # transparent: the card goes over the recording, which keeps playing
                    card_pngs.append(cards.render_png(
                        cards.card_html(rec, None, art, transparent=True),
                        tmpd / f"{key}_{si}_card.png", transparent=True))
                    card_done()
                stamp = a.wall(render.song_span(game[0])[0]) or datetime.now()
                base = stamp.strftime("%Y%m%d_%H%M")
                game_dir = rdir / f"{base}_G{n}"
                if modes & {"song", "game"}:
                    game_dir.mkdir(parents=True, exist_ok=True)
                if "song" in modes:
                    for si, rec in enumerate(game):
                        name = render.safe_name(f"{base}_G{n}_T{track_of(rec) or si + 1}_"
                                                f"{rec.title or '곡명미상'}")
                        jobs.append((render.plan_song(rec, a.inputs, card_pngs[si]),
                                     game_dir / f"{name}.mp4", False))
                if want_summary:
                    label = f"GAME {n} 기록"
                    when = stamp.strftime("%Y년 %m월 %d일 %H:%M")
                    # transparent: it slides in over the last card's still-playing background
                    summary = cards.render_png(
                        cards.summary_html(game, when, None, arts, True, title=label),
                        tmpd / f"{key}_summary.png", transparent=True)
                    card_done()
                    plan = render.plan_game(game, a.inputs, card_pngs, summary,
                                            [song_label(r) for r in game], summary_label=label)
                    game_plans.append(plan)
                    if "game" in modes:
                        jobs.append((plan, game_dir / f"{base}_G{n}_game.mp4", True))
            if "rental" in modes:
                say(f"{rent.name} 카드")
                day = rent.day.strftime("%Y.%m.%d")
                stats = rental_stats(rent, a.start_rating.get(rent.name))
                title = cards.render_png(
                    cards.rental_title_html(day, stats.n_games, stats.n_songs),
                    tmpd / f"r{ri}_title.png")
                card_done()
                game_titles = []
                for n in range(1, len(rent.games) + 1):
                    game_titles.append(cards.render_png(cards.game_title_html(n),
                                                        tmpd / f"r{ri}_game{n}.png"))
                    card_done()
                picks = [stats.best, stats.top_gain[0] if stats.top_gain else None]
                summary = cards.render_png(
                    cards.rental_summary_html(stats, day,
                                              [art_by.get(id(r)) if r else None for r in picks]),
                    tmpd / f"r{ri}_summary.png")
                card_done()
                jobs.append((render.plan_rental(title, game_titles, game_plans, summary),
                             rdir / f"{rent.name}.mp4", True))

        plans = [p for p, _, _ in jobs]
        total_s = (_unique_len(plans) if use_pieces
                   else sum(render.plan_len(p) for p in plans)) or 1.0
        done_s = [0.0]

        def encode(args: list[str], length: float) -> None:
            base_s = done_s[0]
            render.run_ffmpeg(args, lambda t: frac(
                w_cards + w_enc * min(base_s + t, base_s + length) / total_s))
            done_s[0] = base_s + length

        pieces: dict[str, Path] = {}
        for plan, out, chaptered in jobs:
            say(f"영상 {out.name}")
            if not use_pieces:
                encode(render.ffmpeg_args(ffmpeg, plan, blur, layout, out, encoder),
                       render.plan_len(plan))
            else:
                parts = []
                for c in plan.clips:
                    k = repr(c)
                    if k not in pieces:
                        seg = tmpd / f"piece{len(pieces)}.mkv"
                        encode(render.ffmpeg_args(ffmpeg, render.OutputPlan([c]), blur, layout,
                                                  seg, encoder, segment=True),
                               render.clip_len(c))
                        pieces[k] = seg
                    parts.append(pieces[k])
                render.run_ffmpeg(render.concat_args(ffmpeg, parts, tmpd / "pieces.txt", out))
            written.append(out)
            if plan.chapters and not out.stem.endswith(("_T",)) and out.parent.name != "" \
                    and (out.stem.endswith("_game") or out.stem == out.parent.name):
                chap = out.with_name(out.stem + "_chapters.txt")
                chap.write_text(render.chapters_text(plan.chapters), encoding="utf-8")
                written.append(chap)
    return written
