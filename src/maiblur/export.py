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

MODES = ("song", "game", "both")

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


def export(a: Analysis, layout: Layout, blur: BlurConfig, out_dir: Path, mode: str,
           ffmpeg: Path, progress: Progress | None = None,
           fraction: Callable[[float], None] | None = None) -> list[Path]:
    """Write the videos (and chapter files) into out_dir, one folder per game
    (``20261116_0440_G1/``); returns the files written.
    fraction(0..1) follows the work: cards, then the seconds FFmpeg has encoded."""
    if mode not in MODES:
        raise ValueError(f"내보내기 방식은 {', '.join(MODES)} 중 하나입니다: {mode!r}")
    say = progress or (lambda s: None)
    frac = fraction or (lambda f: None)
    w_cards = 0.05
    w_enc = 1.0 - w_cards
    n_cards = sum(len(g) for g in a.games)
    card = Path("card.png")                 # lengths only: the plans with stand-in cards
    song_s = [[render.plan_len(render.plan_song(r, a.inputs, card)) for r in g] for g in a.games]
    game_s = [render.plan_len(render.plan_game(g, a.inputs, [card] * len(g), card, [""] * len(g)))
              for g in a.games]
    if mode == "both":   # each shared piece is encoded once (see `pieces` below)
        total_s = sum(_unique_len([render.plan_song(r, a.inputs, card) for r in g]
                                  + [render.plan_game(g, a.inputs, [card] * len(g), card,
                                                      [""] * len(g))])
                      for g in a.games) or 1.0
    else:
        total_s = sum((sum(s) if mode == "song" else gs)
                      for s, gs in zip(song_s, game_s)) or 1.0
    done_s = [0.0]

    def encode(args: list[str], length: float) -> None:
        base = done_s[0]
        render.run_ffmpeg(args, lambda t: frac(w_cards
                                               + w_enc * min(base + t, base + length) / total_s))
        done_s[0] = base + length

    pieces: dict[str, Path] = {}

    def make(plan: render.OutputPlan, out: Path, length: float, tmpd: Path) -> None:
        if mode != "both":
            encode(render.ffmpeg_args(ffmpeg, plan, blur, layout, out, encoder), length)
            return
        # song and game videos share the play footage: encode every clip once, as a piece,
        # then join the pieces of each video without re-encoding the picture
        parts = []
        for c in plan.clips:
            key = repr(c)
            if key not in pieces:
                seg = tmpd / f"piece{len(pieces)}.mkv"
                encode(render.ffmpeg_args(ffmpeg, render.OutputPlan([c]), blur, layout, seg,
                                          encoder, segment=True), render.clip_len(c))
                pieces[key] = seg
            parts.append(pieces[key])
        render.run_ffmpeg(render.concat_args(ffmpeg, parts, tmpd / "pieces.txt", out))

    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = render.pick_encoder(ffmpeg)
    say(f"인코더: {encoder}")
    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="maiblur-export-") as tmp:
        tmpd = Path(tmp)
        for gi, game in enumerate(a.games, 1):
            card_pngs: list[Path | None] = []
            arts: list[str | None] = []
            for si, rec in enumerate(game):
                say(f"게임 {gi} 카드 {si + 1}/{len(game)}")
                art = cards.write_image(cards.art_of(rec), tmpd / f"g{gi}_{si}_art.png")
                arts.append(art)
                # transparent: the card goes over the recording, which keeps playing
                png = cards.render_png(cards.card_html(rec, None, art, transparent=True),
                                       tmpd / f"g{gi}_{si}_card.png", transparent=True)
                card_pngs.append(png)
                frac(w_cards * (sum(map(len, a.games[:gi - 1])) + si + 1) / n_cards)
            stamp = a.wall(render.song_span(game[0])[0]) or datetime.now()
            base = stamp.strftime("%Y%m%d_%H%M")
            game_dir = out_dir / f"{base}_G{gi}"    # one folder per game
            game_dir.mkdir(parents=True, exist_ok=True)
            if mode in ("song", "both"):
                for si, rec in enumerate(game):
                    name = render.safe_name(f"{base}_G{gi}_T{track_of(rec) or si + 1}_"
                                            f"{rec.title or '곡명미상'}")
                    out = game_dir / f"{name}.mp4"
                    say(f"곡 영상 {out.name}")
                    plan = render.plan_song(rec, a.inputs, card_pngs[si])
                    make(plan, out, song_s[gi - 1][si], tmpd)
                    written.append(out)
            if mode in ("game", "both"):
                when = stamp.strftime("%Y년 %m월 %d일 %H:%M")
                # transparent: it slides in over the last card's still-playing background
                summary = cards.render_png(cards.summary_html(game, when, None, arts, True),
                                           tmpd / f"g{gi}_summary.png", transparent=True)
                plan = render.plan_game(game, a.inputs, card_pngs, summary,
                                        [song_label(r) for r in game])
                out = game_dir / f"{base}_G{gi}_game.mp4"
                say(f"게임 영상 {out.name}")
                make(plan, out, game_s[gi - 1], tmpd)
                chap = out.with_name(out.stem + "_chapters.txt")
                chap.write_text(render.chapters_text(plan.chapters), encoding="utf-8")
                written += [out, chap]
    return written
