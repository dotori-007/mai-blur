"""Export: analysis + recordings -> blurred per-song / per-game videos with cards.

Ties together faces.py (where faces are), cards.py (card images), render.py (FFmpeg).
"""
from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import cards, render
from .analyze import Analysis, FrameSource, track_of
from .blur import BlurConfig, BlurRegion, apply_regions, blur_box, region_px
from .faces import (PAD, Box, FaceDetector, FaceTrack, outside, pad_box, suggest_regions,
                    track_boxes)
from .layout import Layout, crop
from .records import SongRecord

FACE_FPS = 4.0        # detector rate during songs (a face shows for well over 1/4 s)
SUGGEST_FPS = 1.0     # detector rate when looking for where faces usually are
MODES = ("song", "game", "both")

Progress = Callable[[str], None]


def doubtful_records(a: Analysis) -> list[tuple[int, SongRecord]]:
    return [(gi, r) for gi, g in enumerate(a.games, 1) for r in g if r.doubtful]


def song_label(rec: SongRecord) -> str:
    t = track_of(rec)
    chart, _ = cards.chart_text(rec)
    head = f"TRACK {t} " if t is not None else ""
    return f"{head}{rec.title or '곡명 미상'}" + (f" ({chart})" if chart else "")


def scan_spans(inputs, spans: list[tuple[float, float]], detector: FaceDetector,
               layout: Layout, fps: float, progress: Progress | None = None
               ) -> list[tuple[float, list[Box]]]:
    """Detect faces on the camera panel through global spans at `fps` (sequential decode:
    much faster than seeking every sample)."""
    out: list[tuple[float, list[Box]]] = []
    for k, (a, b) in enumerate(spans):
        for clip in render.video_clips(inputs, a, b):
            cap = cv2.VideoCapture(str(clip.path))
            if not cap.isOpened():
                raise ValueError(f"얼굴을 찾으려고 녹화를 열지 못했습니다: {clip.path}")
            try:
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                step = max(1, round(src_fps / fps))
                cap.set(cv2.CAP_PROP_POS_MSEC, clip.start * 1000)
                n = int((clip.end - clip.start) * src_fps)
                for i in range(n):
                    if i % step:
                        if not cap.grab():
                            break
                        continue
                    ok, frame = cap.read()
                    if not ok:
                        break
                    boxes = detector.detect(crop(frame, layout.camera))
                    if boxes:
                        out.append((clip.t_global + i / src_fps, boxes))
            finally:
                cap.release()
        if progress:
            progress(f"얼굴 찾는 중 {k + 1}/{len(spans)}")
    return out


def song_spans(a: Analysis) -> list[tuple[float, float]]:
    return [render.song_span(r) for g in a.games for r in g]


def suggest(a: Analysis, detector: FaceDetector, layout: Layout,
            progress: Progress | None = None) -> list[BlurRegion]:
    return suggest_regions(scan_spans(a.inputs, song_spans(a), detector, layout, SUGGEST_FPS,
                                      progress))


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


def _card_background(frame: np.ndarray, blur: BlurConfig, layout: Layout,
                     detector: FaceDetector | None) -> np.ndarray:
    """Result frame for the card backdrop with the same face protection as the video."""
    bg = apply_regions(frame, blur, layout)
    if detector is not None and blur.faces:
        H, W = bg.shape[:2]
        for b in detector.detect(crop(frame, layout.camera)):
            if outside(b, blur.regions):
                blur_box(bg, region_px(BlurRegion(*pad_box(b, PAD)).clamped(), layout, W, H))
    return bg


def export(a: Analysis, layout: Layout, blur: BlurConfig, out_dir: Path, mode: str,
           ffmpeg: Path, detector: FaceDetector | None = None,
           progress: Progress | None = None,
           fraction: Callable[[float], None] | None = None) -> list[Path]:
    """Write the videos (and chapter files) into out_dir; returns the files written.
    fraction(0..1) follows the work: faces, cards, then the seconds FFmpeg has encoded."""
    if mode not in MODES:
        raise ValueError(f"내보내기 방식은 {', '.join(MODES)} 중 하나입니다: {mode!r}")
    say = progress or (lambda s: None)
    frac = fraction or (lambda f: None)
    faces_on = detector is not None and blur.faces
    w_faces, w_cards = (0.15 if faces_on else 0.0), 0.05
    w_enc = 1.0 - w_faces - w_cards
    n_cards = sum(len(g) for g in a.games)
    song_s = [[sum(render.clip_len(c) for c in render.plan_song(r, a.inputs, None).clips)
               + render.CARD_S for r in g] for g in a.games]
    total_s = sum((sum(g) if mode in ("song", "both") else 0)
                  + (sum(g) + render.SUMMARY_S if mode in ("game", "both") else 0)
                  for g in song_s) or 1.0
    done_s = [0.0]

    def encode(args: list[str], length: float) -> None:
        base = done_s[0]
        render.run_ffmpeg(args, lambda t: frac(w_faces + w_cards
                                               + w_enc * min(base + t, base + length) / total_s))
        done_s[0] = base + length

    def face_say(s: str) -> None:
        say(s)
        m = re.search(r"(\d+)/(\d+)$", s)
        if m:
            frac(w_faces * int(m[1]) / int(m[2]))
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = render.pick_encoder(ffmpeg)
    say(f"인코더: {encoder}")
    tracks: list[FaceTrack] = []
    if faces_on:
        dets = scan_spans(a.inputs, song_spans(a), detector, layout, FACE_FPS, face_say)
        tracks = [t for t in track_boxes(dets) if outside(t.box, blur.regions)]
        say(f"영역 밖 얼굴 구간 {len(tracks)}개")
    written: list[Path] = []
    src = FrameSource(a.inputs)
    with tempfile.TemporaryDirectory(prefix="maiblur-export-") as tmp:
        tmpd = Path(tmp)
        for gi, game in enumerate(a.games, 1):
            card_pngs: list[Path | None] = []
            arts: list[str | None] = []
            last_bg = None
            for si, rec in enumerate(game):
                say(f"게임 {gi} 카드 {si + 1}/{len(game)}")
                if si == len(game) - 1:             # the summary's backdrop: last result
                    t_bg = (rec.segment.result_times or [rec.segment.result_start])[-1]
                    frame = src.get(t_bg)
                    if frame is not None:
                        last_bg = _card_background(frame, blur, layout, detector)
                art = cards.write_image(cards.art_of(rec), tmpd / f"g{gi}_{si}_art.png")
                arts.append(art)
                # transparent: the card goes over the recording, which keeps playing
                png = cards.render_png(cards.card_html(rec, None, art, transparent=True),
                                       tmpd / f"g{gi}_{si}_card.png", transparent=True)
                card_pngs.append(png)
                frac(w_faces + w_cards * (sum(map(len, a.games[:gi - 1])) + si + 1) / n_cards)
            stamp = a.wall(render.song_span(game[0])[0]) or datetime.now()
            base = stamp.strftime("%Y%m%d_%H%M")
            if mode in ("song", "both"):
                for si, rec in enumerate(game):
                    name = render.safe_name(f"{base}_G{gi}_T{track_of(rec) or si + 1}_"
                                            f"{rec.title or '곡명미상'}")
                    out = out_dir / f"{name}.mp4"
                    say(f"곡 영상 {out.name}")
                    plan = render.plan_song(rec, a.inputs, card_pngs[si])
                    encode(render.ffmpeg_args(ffmpeg, plan, blur, layout, tracks, out, encoder),
                           song_s[gi - 1][si])
                    written.append(out)
            if mode in ("game", "both"):
                bg_uri = (cards.write_image(last_bg, tmpd / f"g{gi}_sum_bg.png")
                          if last_bg is not None else None)
                when = stamp.strftime("%Y년 %m월 %d일 %H:%M")
                summary = cards.render_png(cards.summary_html(game, when, bg_uri, arts),
                                           tmpd / f"g{gi}_summary.png")
                plan = render.plan_game(game, a.inputs, card_pngs, summary,
                                        [song_label(r) for r in game])
                out = out_dir / f"{base}_G{gi}_game.mp4"
                say(f"게임 영상 {out.name}")
                encode(render.ffmpeg_args(ffmpeg, plan, blur, layout, tracks, out, encoder),
                       sum(song_s[gi - 1]) + render.SUMMARY_S)
                chap = out.with_name(out.stem + "_chapters.txt")
                chap.write_text(render.chapters_text(plan.chapters), encoding="utf-8")
                written += [out, chap]
    src.close()
    return written
