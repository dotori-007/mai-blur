"""The analysis pass: recordings -> games of song records (+ the skipped songs), the summary
table, and the human-editable analysis JSON that plan B reads.

Pass order (one decode of every input, then seeks only to the frames that are read):
1. classify every input at 2 fps (sampler.classify_all) and segment without track numbers;
2. read each song's intro from settled intro frames (>= INTRO_SETTLE_S after the first intro
   sample, later samples first - the plate animates in) and put the track numbers into the
   samples; read the sub monitor's "TRACK n/m" once per PLAY run into the play samples
   (songs recorded from mid-play get a track, and a track change splits songs);
3. segment again, so track numbers split songs and games correctly;
4. read each complete song's result from the last stable frame of its result window,
   identify the song by its jacket (intro jacket, else the result-screen jacket), and fall
   back to the result screen's MY BEST when the intro's previous record is missing/doubtful.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from . import readers
from .inputs import InputFile, discover_inputs, global_to_local
from .layout import Layout
from .records import (JUDGEMENT_COLS, JUDGEMENT_ROWS, ChartType, Difficulty, IntroInfo,
                      Judgements, ResultInfo, SongRecord, rank_for)
from .sampler import classify_all
from .screens import ScreenClassifier, ScreenKind
from .segment import MAX_GAP, Sample, SongSegment, segment, smooth
from .songdb import SongDB

FORMAT = "maiblur-analysis"
VERSION = 1
ASSET_DIR = "analysis_assets"
INTRO_SETTLE_S = 1.0     # the intro plate is still animating in before this
INTRO_TRIES = 4          # intro frames read per song (latest settled samples)
SEEK_FORWARD_MAX = 90    # frames: decode forward instead of seeking when this close

Progress = Callable[[str, float, float], None]   # (stage, done, total)

# Doubtful-field names (readers.read_*_detail + "title") -> label, in prompt / note order.
FIELD_LABELS: dict[str, str] = {
    "title": "곡명", "track": "트랙 번호", "track_total": "총 트랙 수",
    "chart_type": "보면 종류", "difficulty": "난이도", "level": "레벨",
    "achievement": "달성률", "combo": "콤보", "fast": "FAST", "late": "LATE",
    "dx_score": "DX 점수", "rating": "레이팅", "prev_achievement": "이전 최고",
    "prev_dx_score": "이전 최고 DX 점수",
}
for _r in JUDGEMENT_ROWS:
    for _c in JUDGEMENT_COLS:
        FIELD_LABELS[f"judgements.{_r}.{_c}"] = f"판정 {_r.upper()} {_c.upper()}"
COMBOS = ("FC", "FC+", "AP", "AP+")


@dataclass
class Analysis:
    inputs: list[InputFile]
    games: list[list[SongRecord]]
    skipped: list[SongSegment] = field(default_factory=list)
    layout: str = "woorigame2"        # the screen layout it was read with
    start_rating: dict[str, int] = field(default_factory=dict)  # rental name -> rating
    # typed in before the rental's first song (the recording never shows it)

    @property
    def t0(self) -> datetime | None:
        """Wall-clock time of global time 0 (the earliest input's start)."""
        if not self.inputs:
            return None
        return min(f.start - timedelta(seconds=f.offset_s) for f in self.inputs)

    def wall(self, t: float | None) -> datetime | None:
        """Wall-clock time of global time t, from the start of the file that holds it
        (files can be days apart; global time just runs one file after the other)."""
        if t is None or not self.inputs:
            return None
        files = sorted(self.inputs, key=lambda f: f.offset_s)
        f = next((f for f in reversed(files) if f.offset_s <= t), files[0])
        return f.start + timedelta(seconds=t - f.offset_s)


# ---------------------------------------------------------------- frame access

class FrameSource:
    """Frames at global times, by seeking (short forward hops are decoded instead)."""

    def __init__(self, files: list[InputFile]):
        self.files = files
        self._caps: dict[Path, tuple[cv2.VideoCapture, float]] = {}
        self._pos: dict[Path, int] = {}

    def _cap(self, f: InputFile) -> tuple[cv2.VideoCapture, float]:
        if f.path not in self._caps:
            cap = cv2.VideoCapture(str(f.path))
            if not cap.isOpened():
                raise ValueError(f"cannot open video file: {f.path}")
            self._caps[f.path] = (cap, cap.get(cv2.CAP_PROP_FPS))
            self._pos[f.path] = 0
        return self._caps[f.path]

    def get(self, t: float) -> np.ndarray | None:
        loc = global_to_local(self.files, t)
        if loc is None:
            return None
        f, local = loc
        cap, fps = self._cap(f)
        idx = int(round(local * fps))           # same rounding as sampler._iter_file
        pos = self._pos[f.path]
        if not pos <= idx <= pos + SEEK_FORWARD_MAX:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            pos = idx
        while pos < idx:
            if not cap.grab():
                self._pos[f.path] = pos
                return None
            pos += 1
        ok, frame = cap.read()
        self._pos[f.path] = pos + 1 if ok else pos
        return frame if ok else None

    def frames(self, times: list[float]) -> list[tuple[float, np.ndarray]]:
        out = []
        for t in sorted(times):
            img = self.get(t)
            if img is not None:
                out.append((t, img))
        return out

    def close(self) -> None:
        for cap, _ in self._caps.values():
            cap.release()
        self._caps.clear()


# ---------------------------------------------------------------- reading songs

@dataclass
class _IntroRead:
    info: IntroInfo
    confidence: float
    doubtful: set[str]


def _read_intro(src: FrameSource, seg: SongSegment, layout: Layout) -> _IntroRead | None:
    if not seg.intro_times:
        return None
    first = seg.intro_times[0]
    settled = [t for t in seg.intro_times if t >= first + INTRO_SETTLE_S] or seg.intro_times
    best: _IntroRead | None = None
    frames = src.frames(settled[-INTRO_TRIES:])
    for _, img in reversed(frames):                       # later = more settled
        try:
            info, conf, doubtful = readers.read_intro_detail(img, layout)
        except readers.ReadError:
            continue
        cand = _IntroRead(info, conf, doubtful)
        if best is None or (len(doubtful), -conf) < (len(best.doubtful), -best.confidence):
            best = cand
        if not doubtful and conf >= readers.CONFIDENCE_OK:
            break
    return best


def _read_result(src: FrameSource, seg: SongSegment, layout: Layout):
    """-> (ResultInfo, confidence, doubtful, chosen frame, back-half frames) or None."""
    frames = src.frames(seg.result_times)
    if not frames:
        return None
    chosen = readers.pick_stable_frame(frames, layout)
    back = frames[max(1, len(frames) // 2):] or frames
    order = [chosen] + [img for _, img in reversed(back) if img is not chosen]
    for img in order:
        try:
            info, conf, doubtful = readers.read_result_detail(img, layout)
        except readers.ReadError:
            continue
        return info, conf, doubtful, img, back
    return None


def _read_my_best(back: list[tuple[float, np.ndarray]], layout: Layout
                  ) -> tuple[float | None, float]:
    """Best-confidence MY BEST read over the back half of the result window."""
    best: tuple[float | None, float] = (None, 0.0)
    for _, img in back:
        v, conf = readers.read_result_my_best(img, layout)
        if v is not None and conf > best[1]:
            best = (v, conf)
    return best


def chart_of(rec: SongRecord | None = None, *, rec_info: IntroInfo | None = None,
             result: ResultInfo | None = None):
    """Where a record's chart info (difficulty, level, chart_type) lives: the intro card, or
    for songs without one the result-screen header (None when neither was read)."""
    if rec is not None:
        rec_info, result = rec.intro, rec.result
    if rec_info is not None:
        return rec_info
    if result is not None and result.difficulty is not None:
        return result
    return None


def _identify(songdb: SongDB | None, jacket: np.ndarray | None, intro: IntroInfo | None,
              doubtful: set[str] = frozenset()):
    """-> (song_id, title, confidence, needs_confirmation, alternatives, cover).  Doubtful
    chart fields are not used to filter the candidates."""
    if songdb is None or not songdb.songs or jacket is None:
        return None, None, None, False, [], None

    def sure(name):
        return getattr(intro, name) if intro is not None and name not in doubtful else None
    m = songdb.match_jacket_detail(jacket, sure("chart_type"), sure("difficulty"), sure("level"))
    alts = [(s.id, s.title, round(float(sc), 4)) for s, sc in m.alternatives]
    if m.song is None:
        return None, None, 0.0, True, alts, None
    return m.song.id, m.song.title, m.confidence, m.needs_confirmation, alts, songdb.cover(m.song)


TRACK_READS_AGREE = 2  # sub-monitor reads that must agree before a play run gets a track


def _tag_play_tracks(src: FrameSource, samples: list[Sample], layout: Layout) -> None:
    """Sub-monitor track number into the samples of every PLAY run (smoothed kinds, split at
    recording gaps).  A run is tagged only when two reads agree (middle, quarters, eighths
    are tried in turn): a play track that disagrees with the song's splits it, so a single
    misread must not count (readers.read_sub_track only returns sure reads)."""
    kinds = [s.kind for s in smooth(samples)]
    i = 0
    while i < len(samples):
        if kinds[i] != ScreenKind.PLAY:
            i += 1
            continue
        j = i + 1
        while (j < len(samples) and kinds[j] == ScreenKind.PLAY
               and samples[j].t - samples[j - 1].t <= MAX_GAP):
            j += 1
        n = j - i
        seen: dict[int, int] = {}
        for k in dict.fromkeys((n // 2, n // 4, 3 * n // 4, n // 8, 7 * n // 8)):
            got = None
            for _, img in src.frames([samples[i + k].t]):
                got = readers.read_sub_track(img, layout)
            if got is None:
                continue
            seen[got[0]] = seen.get(got[0], 0) + 1
            if seen[got[0]] >= TRACK_READS_AGREE:
                for s in samples[i:j]:
                    s.track = got[0]
                break
        i = j


def _build_record(src: FrameSource, seg: SongSegment, intro: _IntroRead | None,
                  layout: Layout, songdb: SongDB | None,
                  track_read: bool = False) -> SongRecord | None:
    """track_read: seg.track was read from the frames (not inferred from neighbours)."""
    res = _read_result(src, seg, layout)
    if res is None:
        return None
    result, rconf, rdoubt, frame, back = res
    doubtful = set(rdoubt)
    confs = [rconf]
    info = None
    if intro is not None:
        info = intro.info
        doubtful |= intro.doubtful
        confs.append(intro.confidence)
    elif not track_read:
        doubtful.add("track")
    # previous best: the intro plate, else (missing / doubtful) the result screen's MY BEST
    if info is None or "prev_achievement" in doubtful:
        v, conf = _read_my_best(back, layout)
        result.my_best = v
        if v is not None and conf >= readers.CONFIDENCE_OK:
            if info is not None:
                info.prev_achievement, info.prev_rank = v, rank_for(v)
            doubtful.discard("prev_achievement")
        else:
            doubtful.add("prev_achievement")
            # an unsure MY BEST is only a default where the intro gave nothing; a doubtful
            # intro value is kept (the user is asked either way)
            if info is not None and info.prev_achievement is None and v is not None:
                info.prev_achievement, info.prev_rank = v, rank_for(v)
    if info is None:
        result.difficulty, result.level, result.chart_type, cdoubt =             readers.read_result_chart(frame, layout)
        doubtful |= cdoubt
    jacket = info.jacket if info is not None else readers.read_result_jacket(frame, layout)
    chart = chart_of(rec_info=info, result=result)
    sid, title, mconf, confirm, alts, cover = _identify(songdb, jacket, chart, doubtful)
    if mconf is not None:
        confs.append(mconf)
        if confirm:
            doubtful.add("title")
    if seg.track is None and info is not None:
        seg.track = info.track
    return SongRecord(seg, info, result, sid, title, round(min(confs), 4), doubtful,
                      alternatives=alts, cover=cover)


def skip_reason(seg: SongSegment) -> str:
    """Why a song is in Analysis.skipped.  Songs without an intro are not skipped (the
    recording started mid-play: identified by the result screen)."""
    if seg.result_start is None or not seg.complete:
        return "녹화 끊김"
    return "결과 화면 읽기 실패"


def _infer_tracks(segs: list[SongSegment]) -> None:
    """Fill unknown track numbers of one game from the neighbours (display only)."""
    for i, s in enumerate(segs):
        if s.track is not None:
            continue
        if i + 1 < len(segs) and segs[i + 1].track is not None and segs[i + 1].track > 1:
            s.track = segs[i + 1].track - 1
        elif i > 0 and segs[i - 1].track is not None:
            s.track = segs[i - 1].track + 1


def analyze(paths: list[Path], layout: Layout, songdb: SongDB | None,
            progress: Progress | None = None, fps: float = 2.0) -> Analysis:
    files = discover_inputs(paths)
    total = sum(f.duration_s for f in files)
    cb = (lambda s: progress("classify", s, total)) if progress else None
    samples = classify_all(files, ScreenClassifier(layout), fps, cb)
    if progress:
        progress("classify", total, total)

    src = FrameSource(files)
    try:
        first = [s for g in segment(samples) for s in g.songs]
        intros: dict[float, _IntroRead] = {}
        for i, seg in enumerate(first):
            if progress:
                progress("intro", i, len(first))
            r = _read_intro(src, seg, layout)
            if r is None:
                continue
            intros[seg.intro_start] = r
            times = set(seg.intro_times)
            for s in samples:
                if s.t in times:
                    s.track = r.info.track
        _tag_play_tracks(src, samples, layout)
        if progress:
            progress("intro", len(first), len(first))
        games_seg = segment(samples)
        games: list[list[SongRecord]] = []
        skipped: list[SongSegment] = []
        n = sum(len(g.songs) for g in games_seg)
        done = 0
        for g in games_seg:
            for seg in g.songs:
                r = intros.get(seg.intro_start) if seg.intro_start is not None else None
                if r is not None and seg.track is None:
                    seg.track = r.info.track
            read = {id(seg) for seg in g.songs if seg.track is not None}
            _infer_tracks(g.songs)
            recs = []
            for seg in g.songs:
                if progress:
                    progress("result", done, n)
                done += 1
                rec = None
                if seg.complete:
                    rec = _build_record(src, seg, intros.get(seg.intro_start), layout, songdb,
                                        track_read=id(seg) in read)
                if rec is None:
                    skipped.append(seg)
                else:
                    recs.append(rec)
            if recs:
                games.append(recs)
        if progress:
            progress("result", n, n)
    finally:
        src.close()
    return Analysis(files, games, skipped, layout.name)


# ---------------------------------------------------------------- table

def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _ljust(s: str, w: int) -> str:
    return s + " " * max(0, w - _width(s))


def _rjust(s: str, w: int) -> str:
    return " " * max(0, w - _width(s)) + s


def _q(rec: SongRecord, *fields: str) -> str:
    return "?" if any(f in rec.doubtful for f in fields) else ""


def track_of(rec: SongRecord) -> int | None:
    return rec.intro.track if rec.intro is not None else rec.segment.track


def _time(a: Analysis, seg: SongSegment) -> datetime | None:
    return a.wall(seg.intro_start if seg.intro_start is not None else seg.play_start)


def _fmt_time(d: datetime | None) -> str:
    return d.strftime("%Y-%m-%d %H:%M") if d else "????-??-?? ??:??"


def song_label(a: Analysis, rec: SongRecord) -> str:
    t = track_of(rec)
    return (f"TRACK {t if t is not None else '?'}, {_fmt_time(_time(a, rec.segment))}, "
            f"{rec.title or '곡명 미상'}")


def _row(rec: SongRecord) -> list[str]:
    t = track_of(rec)
    num = (str(t) if t is not None else "?") + _q(rec, "track")
    title = (rec.title or "?") + _q(rec, "title")
    i = chart_of(rec)
    if i is not None:
        level = i.level if i.level is not None else ("" if "level" in rec.doubtful else "-")
        chart = (f"{i.chart_type.value}{_q(rec, 'chart_type')} "
                 f"{i.difficulty.value}{_q(rec, 'difficulty')} {level}{_q(rec, 'level')}")
    else:
        chart = "-"
    r = rec.result
    ach = f"{r.achievement:.4f}%"
    mark = _q(rec, "achievement") or " "
    cells = any(f.startswith("judgements.") for f in rec.doubtful)
    fc = (r.combo or "-") + ("?" if "combo" in rec.doubtful or cells else "")
    prev = rec.prev_achievement
    if prev is None:
        p = "?" if "prev_achievement" in rec.doubtful else "-"
    else:
        p = f"{prev:.4f}%" + _q(rec, "prev_achievement")
    return [num, title, chart, ach, mark, r.rank, fc, p]


def _sorted_fields(fields) -> list[str]:
    order = list(FIELD_LABELS)
    return sorted(fields, key=lambda f: (order.index(f) if f in order else len(order), f))


def _seg_start(seg: SongSegment) -> float:
    return seg.intro_start if seg.intro_start is not None else seg.play_start


def skipped_by_game(a: Analysis) -> list[list[SongSegment]]:
    """Skipped songs per game (the game whose time span is nearest); a last extra list
    holds those that belong to no game (there are no games)."""
    out: list[list[SongSegment]] = [[] for _ in range(len(a.games) + 1)]
    spans = []
    for game in a.games:
        first, last = game[0].segment, game[-1].segment
        end = last.result_end if last.result_end is not None else last.play_start
        spans.append((_seg_start(first), end))
    for seg in a.skipped:
        t = _seg_start(seg)
        if not spans:
            out[-1].append(seg)
            continue
        dist = [max(lo - t, t - hi, 0.0) for lo, hi in spans]
        out[dist.index(min(dist))].append(seg)
    return out


def _skip_line(a: Analysis, seg: SongSegment) -> str:
    t = seg.track if seg.track is not None else "?"
    return f"건너뜀: {_fmt_time(_time(a, seg))} TRACK {t} ({skip_reason(seg)})"


def format_table(a: Analysis) -> str:
    lines: list[str] = []
    skipped = skipped_by_game(a)
    for gi, game in enumerate(a.games, 1):
        extra = f" · 건너뜀 {len(skipped[gi - 1])}" if skipped[gi - 1] else ""
        lines.append(f"게임 {gi} ({_fmt_time(_time(a, game[0].segment))}, {len(game)}곡{extra})")
        rows = [_row(r) for r in game]
        wt = max([_width("곡명")] + [_width(r[1]) for r in rows])
        wc = max([_width("보면")] + [_width(r[2]) for r in rows])
        wa = max(_width(r[3]) for r in rows)
        wr = max([_width("랭크")] + [_width(r[5]) for r in rows])
        wf = max([3] + [_width(r[6]) for r in rows])

        def line(num, title, chart, ach, rank, fc, prev):
            return (f"{_rjust(num, 2)}  {_ljust(title, wt)}  {_ljust(chart, wc)} {ach}  "
                    f"{_ljust(rank, wr)}  {_ljust(fc, wf)}  {prev}").rstrip()
        lines.append(line("#", "곡명", "보면", _ljust("달성률", wa + 1), "랭크", "FC", "이전 최고"))
        for rec, r in zip(game, rows):
            lines.append(line(r[0], r[1], r[2], _rjust(r[3], wa) + r[4], r[5], r[6], r[7]))
        for rec in game:
            if rec.doubtful:
                t = track_of(rec)
                labels = ", ".join(FIELD_LABELS.get(f, f) for f in _sorted_fields(rec.doubtful))
                lines.append(f"    #{t if t is not None else '?'} 확인 필요: {labels}")
        lines += [_skip_line(a, seg) for seg in skipped[gi - 1]]
    lines += [_skip_line(a, seg) for seg in skipped[-1]]
    return "\n".join(lines)


# ---------------------------------------------------------------- field edits

_LEVEL_RE = re.compile(r"^\d{1,2}[+?]?$")        # "7", "13", "13+", UTAGE "14?"
INTRO_FIELDS = ("track_total", "chart_type", "difficulty", "level", "prev_dx_score")
CHART_FIELDS = ("difficulty", "level", "chart_type")  # also on the result screen
_DIFFICULTY_NAMES = {d.value: d for d in Difficulty} | {
    "RE:MASTER": Difficulty.REMASTER, "RE MASTER": Difficulty.REMASTER,
    "BAS": Difficulty.BASIC, "ADV": Difficulty.ADVANCED, "EXP": Difficulty.EXPERT,
    "MAS": Difficulty.MASTER, "REMAS": Difficulty.REMASTER, "U·TA·GE": Difficulty.UTAGE,
    "宴": Difficulty.UTAGE}
_CHART_NAMES = {"STD": ChartType.STD, "STANDARD": ChartType.STD, "SD": ChartType.STD,
                "DX": ChartType.DX, "DELUXE": ChartType.DX}


def editable_fields(rec: SongRecord) -> list[str]:
    """Field names the user may change for this record (intro fields need an intro)."""
    return [f for f in FIELD_LABELS if rec.intro is not None or f not in INTRO_FIELDS
            or (f in CHART_FIELDS and chart_of(rec) is not None)]


def _parse_ach(raw: str, allow_none: bool = False) -> float | None:
    s = raw.strip().rstrip("%").strip()
    if allow_none and s in ("-", "0", "0.0", "0.0000"):
        return None
    try:
        v = round(float(s), 4)
    except ValueError:
        raise ValueError(f"달성률은 0~101 사이 숫자여야 합니다: {raw!r}") from None
    if not 0.0 <= v <= 101.0:
        raise ValueError(f"달성률은 0~101 사이여야 합니다: {raw!r}")
    return v


def _parse_int(raw: str, lo: int = 0, hi: int | None = None, allow_none: bool = False
               ) -> int | None:
    s = raw.strip()
    if allow_none and s == "-":
        return None
    if not re.fullmatch(r"\d+", s):
        raise ValueError(f"0 이상의 정수를 입력하세요: {raw!r}")
    v = int(s)
    if v < lo or (hi is not None and v > hi):
        raise ValueError(f"{lo}~{hi if hi is not None else ''} 범위의 정수를 입력하세요: {raw!r}")
    return v


def field_value(rec: SongRecord, name: str) -> str:
    """Current value of a doubtful field as the prompt default."""
    i, r = rec.intro, rec.result
    if name == "title":
        return rec.title or ""
    if name == "track":
        t = track_of(rec)
        return "" if t is None else str(t)
    if name == "prev_achievement":
        p = rec.prev_achievement
        return "-" if p is None else f"{p:.4f}"
    if name.startswith("judgements."):
        _, row, col = name.split(".")
        v = r.judgements.rows[row][col]
        return "" if v is None else str(v)
    if name == "achievement":
        return f"{r.achievement:.4f}"
    if name == "dx_score":
        return "" if r.dx_score is None else f"{r.dx_score}/{r.dx_score_max}"
    if name in ("difficulty", "chart_type", "level"):
        c = chart_of(rec)
        v = getattr(c, name) if c is not None else None
        return "" if v is None else (v if isinstance(v, str) else v.value)
    obj = i if name in ("track_total", "level", "prev_dx_score") else r
    v = getattr(obj, name, None) if obj is not None else None
    return "-" if v is None and name in ("combo", "prev_dx_score") else ("" if v is None else str(v))


def _set_song(rec: SongRecord, song_id: str | None, title: str, songdb) -> None:
    """Change the identified song; the album art follows it (from the song DB; None when
    it cannot be had - plan B then has no art rather than the wrong song's)."""
    if song_id != rec.song_id or song_id is None:
        song = None
        if song_id is not None and songdb is not None:
            song = next((s for s in getattr(songdb, "songs", []) if getattr(s, "id", None)
                         == song_id), None)
        rec.cover = songdb.cover(song) if song is not None else None
    rec.song_id, rec.title = song_id, title


def _rematch(rec: SongRecord, songdb) -> None:
    """Chart fields changed: match the intro jacket again with the corrected values.  A
    confident new match replaces the song (and its art); otherwise only the candidate list is
    refreshed.  A title the user typed by hand (no song id) is left alone."""
    i = rec.intro
    if songdb is None or i is None or i.jacket is None or (rec.song_id is None and rec.title):
        return
    sid, title, _, confirm, alts, cover = _identify(songdb, i.jacket, i)
    if alts:
        rec.alternatives = alts
    if sid is not None and not confirm and sid != rec.song_id:
        rec.song_id, rec.title, rec.cover = sid, title, cover


def set_field(rec: SongRecord, name: str, raw: str, songdb: SongDB | None = None) -> None:
    """Validate and apply a typed value (ValueError with a Korean message when invalid).
    Does not touch `doubtful` / `edited`.  `songdb` supplies the cover of a newly chosen
    song, and re-identifies the song when difficulty, chart type or level change."""
    i, r = rec.intro, rec.result
    if name in ("difficulty", "chart_type", "level") and i is not None:
        before = (i.difficulty, i.chart_type, i.level)
        _set_field(rec, name, raw, songdb)
        if (i.difficulty, i.chart_type, i.level) != before:
            _rematch(rec, songdb)
        return
    _set_field(rec, name, raw, songdb)


def _set_field(rec: SongRecord, name: str, raw: str, songdb) -> None:
    i, r = rec.intro, rec.result
    if name in CHART_FIELDS:
        i = chart_of(rec)     # the intro card, or the result-screen header
    raw = raw.strip()
    if name in INTRO_FIELDS and i is None:
        raise ValueError("곡 시작 화면이 녹화되지 않은 곡이라 이 값은 없습니다")
    if name == "title":
        if not raw:
            raise ValueError("곡명을 입력하세요")
        if raw.isdigit() and 1 <= int(raw) <= len(rec.alternatives):
            sid, title, _ = rec.alternatives[int(raw) - 1]
            _set_song(rec, sid, title, songdb)
        elif raw.isdigit() and rec.alternatives:
            raise ValueError(f"1~{len(rec.alternatives)} 중에서 고르거나 곡명을 입력하세요")
        else:
            match = [a for a in rec.alternatives if a[1] == raw]
            _set_song(rec, match[0][0] if match else None, raw, songdb)
    elif name == "difficulty":
        key = raw.upper()
        if key not in _DIFFICULTY_NAMES:
            raise ValueError(f"난이도는 {', '.join(d.value for d in Difficulty)} 중 하나입니다: "
                             f"{raw!r}")
        i.difficulty = _DIFFICULTY_NAMES[key]
    elif name == "chart_type":
        key = raw.upper()
        if key not in _CHART_NAMES:
            raise ValueError(f"보면 종류는 STD 또는 DX입니다: {raw!r}")
        i.chart_type = _CHART_NAMES[key]
    elif name == "track":
        v = _parse_int(raw, 1, 99)
        if i is not None:
            i.track = v
        rec.segment.track = v
    elif name == "track_total":
        v = _parse_int(raw, 1, 99, allow_none=True)
        if i is not None:
            i.track_total = v
    elif name == "level":
        if not _LEVEL_RE.match(raw):
            raise ValueError(f"레벨은 7, 13, 13+, 14? 같은 형식이어야 합니다: {raw!r}")
        i.level = raw
    elif name == "prev_achievement":
        v = _parse_ach(raw, allow_none=True)
        if i is not None:
            i.prev_achievement, i.prev_rank = v, (None if v is None else rank_for(v))
            if v is None:
                i.prev_dx_score = None
        r.my_best = v
    elif name == "prev_dx_score":
        if i is not None:
            i.prev_dx_score = _parse_int(raw, allow_none=True)
    elif name == "achievement":
        r.achievement = _parse_ach(raw)
        r.rank = rank_for(r.achievement)
    elif name == "combo":
        v = raw.upper()
        if v in ("-", "NONE", ""):
            r.combo = None
        elif v in COMBOS:
            r.combo = v
        else:
            raise ValueError(f"콤보는 {', '.join(COMBOS)} 또는 - 중 하나입니다: {raw!r}")
    elif name in ("fast", "late", "rating"):
        setattr(r, name, _parse_int(raw, allow_none=name == "rating"))
    elif name == "dx_score":
        m = re.fullmatch(r"\s*(\d+)\s*(?:/\s*(\d+))?\s*", raw)
        if not m:
            raise ValueError(f"DX 점수는 1234 또는 1234/2250 형식입니다: {raw!r}")
        r.dx_score = int(m.group(1))
        if m.group(2):
            r.dx_score_max = int(m.group(2))
    elif name.startswith("judgements."):
        _, row, col = name.split(".")
        r.judgements.rows[row][col] = _parse_int(raw)
        r.combo = readers.combo_for(r.judgements, r.dx_score, r.dx_score_max)
    else:
        raise ValueError(f"알 수 없는 항목: {name}")


# ---------------------------------------------------------------- JSON

class AnalysisFormatError(ValueError):
    """The analysis JSON is malformed or holds an invalid value (message says where)."""


def _seg_to_json(s: SongSegment) -> dict:
    return {"track": s.track, "intro_start": s.intro_start, "play_start": s.play_start,
            "result_start": s.result_start, "result_end": s.result_end,
            "complete": s.complete, "intro_times": s.intro_times,
            "result_times": s.result_times}


def _write_png(img: np.ndarray | None, base: Path, rel: str) -> str | None:
    if img is None:
        return None
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"cannot encode image for {rel}")
    path.write_bytes(buf.tobytes())
    return rel


def _record_to_json(a: Analysis, rec: SongRecord, base: Path, prefix: str) -> dict:
    d: dict = {
        "time": (lambda w: w.isoformat(sep=" ") if w else None)(_time(a, rec.segment)),
        "title": rec.title, "song_id": rec.song_id, "confidence": rec.confidence,
        "doubtful": _sorted_fields(rec.doubtful), "edited": rec.edited,
        "alternatives": [{"song_id": s, "title": t, "score": sc} for s, t, sc in rec.alternatives],
        "cover": _write_png(rec.cover, base, f"{prefix}_cover.png"),
        "intro": None, "result": None, "segment": _seg_to_json(rec.segment),
    }
    if rec.intro is not None:
        i = rec.intro
        d["intro"] = {"track": i.track, "track_total": i.track_total,
                      "difficulty": i.difficulty.value, "level": i.level,
                      "chart_type": i.chart_type.value,
                      "prev_achievement": i.prev_achievement, "prev_rank": i.prev_rank,
                      "prev_dx_score": i.prev_dx_score,
                      "jacket": _write_png(i.jacket, base, f"{prefix}_jacket.png")}
    if rec.result is not None:
        r = rec.result
        d["result"] = {"achievement": r.achievement, "rank": r.rank, "combo": r.combo,
                       "fast": r.fast, "late": r.late, "dx_score": r.dx_score,
                       "dx_score_max": r.dx_score_max, "rating": r.rating,
                       "my_best": r.my_best, "judgements": r.judgements.rows}
        if r.difficulty is not None:
            d["result"] |= {"difficulty": r.difficulty.value, "level": r.level,
                            "chart_type": r.chart_type.value}
    return d


def save_analysis(a: Analysis, path: Path) -> None:
    """Write the analysis JSON (UTF-8, indent 2) plus its images as PNGs in ASSET_DIR next
    to it; the JSON holds the images' relative paths."""
    path = Path(path)
    base = path.parent
    stem = re.sub(r"[^\w\-]", "_", path.stem)
    d = {
        "format": FORMAT, "version": VERSION, "layout": a.layout,
        "inputs": [{"path": str(f.path), "start": f.start.isoformat(sep=" "),
                    "duration_s": f.duration_s, "offset_s": f.offset_s} for f in a.inputs],
        "games": [[_record_to_json(a, rec, base, f"{ASSET_DIR}/{stem}_g{gi}_s{si}")
                   for si, rec in enumerate(game, 1)] for gi, game in enumerate(a.games, 1)],
        "skipped": [dict(_seg_to_json(s), reason=skip_reason(s),
                         time=(lambda w: w.isoformat(sep=" ") if w else None)(_time(a, s)))
                    for s in a.skipped],
    }
    if a.start_rating:
        d["start_rating"] = dict(a.start_rating)
    d["checksum"] = _checksum(d)
    base.mkdir(parents=True, exist_ok=True)
    path.write_text(_dumps(d) + "\n", encoding="utf-8")


def _dumps(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, indent=2)


def _checksum(d: dict) -> str:
    """Hash of the content written by save_analysis (without the checksum itself)."""
    body = {k: v for k, v in d.items() if k != "checksum"}
    return hashlib.sha256(_dumps(body).encode("utf-8")).hexdigest()


def is_pristine(path: Path) -> bool:
    """True when `path` is an analysis written by save_analysis and not changed since -
    neither edited by hand nor holding values the user confirmed at the prompts - so a
    new analysis may replace it."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    if not isinstance(d, dict) or d.get("checksum") != _checksum(d):
        return False
    games = d.get("games") or []
    return not any(isinstance(r, dict) and r.get("edited") for g in games
                   if isinstance(g, list) for r in g)


def free_path(path: Path) -> Path:
    """`path` itself if unused, else the first free <stem>-<n><suffix>."""
    path = Path(path)
    n = 0
    cand = path
    while cand.exists():
        n += 1
        cand = path.with_name(f"{path.stem}-{n}{path.suffix}")
    return cand


class _Reader:
    """Typed access to the parsed JSON with error messages naming the value's path."""

    def __init__(self, base: Path):
        self.base = base

    @staticmethod
    def fail(where: str, msg: str):
        raise AnalysisFormatError(f"{where}: {msg}")

    def get(self, d, key, where):
        if not isinstance(d, dict):
            self.fail(where, "객체(JSON object)여야 합니다")
        if key not in d:
            self.fail(f"{where}.{key}", "값이 없습니다")
        return d[key]

    def num(self, d, key, where, lo=None, hi=None, none=False):
        v = self.get(d, key, where)
        w = f"{where}.{key}"
        if v is None and none:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            self.fail(w, f"숫자여야 합니다 (현재 {v!r})")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            self.fail(w, f"{lo}~{hi} 범위여야 합니다 (현재 {v!r})")
        return float(v)

    def int(self, d, key, where, lo=0, none=False):
        v = self.get(d, key, where)
        w = f"{where}.{key}"
        if v is None and none:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            self.fail(w, f"{lo} 이상의 정수여야 합니다 (현재 {v!r})")
        return v

    def str(self, d, key, where, none=False):
        v = self.get(d, key, where)
        if v is None and none:
            return None
        if not isinstance(v, str):
            self.fail(f"{where}.{key}", f"문자열이어야 합니다 (현재 {v!r})")
        return v

    def enum(self, d, key, where, cls):
        v = self.get(d, key, where)
        try:
            return cls(v)
        except ValueError:
            self.fail(f"{where}.{key}", f"{', '.join(m.value for m in cls)} 중 하나여야 합니다 "
                                        f"(현재 {v!r})")

    def list(self, d, key, where):
        v = self.get(d, key, where)
        if not isinstance(v, list):
            self.fail(f"{where}.{key}", f"목록(JSON array)이어야 합니다 (현재 {v!r})")
        return v

    def times(self, d, key, where):
        out = []
        for k, t in enumerate(self.list(d, key, where)):
            if isinstance(t, bool) or not isinstance(t, (int, float)):
                self.fail(f"{where}.{key}[{k}]", f"숫자여야 합니다 (현재 {t!r})")
            out.append(float(t))
        return out

    def image(self, d, key, where):
        rel = self.str(d, key, where, none=True)
        if rel is None:
            return None
        p = self.base / rel
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) if p.is_file() else None
        if img is None:
            self.fail(f"{where}.{key}", f"이미지를 읽을 수 없습니다: {p}")
        return img

    def rank(self, d, key, where, ach):
        v = d.get(key) if isinstance(d, dict) else None
        if ach is None:
            return None
        expected = rank_for(ach)
        if v is None:
            return expected
        if v != expected:
            self.fail(f"{where}.{key}", f"달성률 {ach:.4f}%의 랭크는 {expected}입니다 (현재 {v!r}; "
                                        "null로 두면 자동 계산)")
        return v


def _segment_from(R: _Reader, d, w) -> SongSegment:
    if not isinstance(d, dict):
        R.fail(w, "객체(JSON object)여야 합니다")
    complete = R.get(d, "complete", w)
    if not isinstance(complete, bool):
        R.fail(f"{w}.complete", f"true/false여야 합니다 (현재 {complete!r})")
    return SongSegment(
        intro_start=R.num(d, "intro_start", w, none=True), play_start=R.num(d, "play_start", w),
        result_start=R.num(d, "result_start", w, none=True),
        result_end=R.num(d, "result_end", w, none=True), complete=complete,
        intro_times=R.times(d, "intro_times", w), result_times=R.times(d, "result_times", w),
        track=R.int(d, "track", w, lo=1, none=True) if "track" in d else None)


def _record_from(R: _Reader, d, w) -> SongRecord:
    seg = _segment_from(R, R.get(d, "segment", w), f"{w}.segment")
    intro = None
    di = R.get(d, "intro", w)
    if di is not None:
        wi = f"{w}.intro"
        level = R.str(di, "level", wi, none=True)      # null: unreadable
        if level is not None and not _LEVEL_RE.match(level):
            R.fail(f"{wi}.level", f"7, 13, 13+, 14? 같은 형식이어야 합니다 (현재 {level!r})")
        prev = R.num(di, "prev_achievement", wi, 0, 101, none=True)
        prev = None if prev == 0.0 else prev
        intro = IntroInfo(
            track=R.int(di, "track", wi, lo=1), track_total=R.int(di, "track_total", wi, 1, True),
            difficulty=R.enum(di, "difficulty", wi, Difficulty), level=level,
            chart_type=R.enum(di, "chart_type", wi, ChartType), prev_achievement=prev,
            prev_rank=R.rank(di, "prev_rank", wi, prev),
            prev_dx_score=R.int(di, "prev_dx_score", wi, none=True),
            jacket=R.image(di, "jacket", wi) if "jacket" in di else None)
    result = None
    dr = R.get(d, "result", w)
    if dr is not None:
        wr = f"{w}.result"
        ach = R.num(dr, "achievement", wr, 0, 101)
        combo = R.get(dr, "combo", wr)
        if combo is not None and combo not in COMBOS:
            R.fail(f"{wr}.combo", f"{', '.join(COMBOS)} 또는 null이어야 합니다 (현재 {combo!r})")
        jd = R.get(dr, "judgements", wr)
        rows: dict[str, dict[str, int | None]] = {}
        for row in JUDGEMENT_ROWS:
            rd = R.get(jd, row, f"{wr}.judgements")
            rows[row] = {col: R.int(rd, col, f"{wr}.judgements.{row}", none=True)
                         for col in JUDGEMENT_COLS}
        my_best = R.num(dr, "my_best", wr, 0, 101, none=True) if "my_best" in dr else None
        result = ResultInfo(
            achievement=ach, rank=R.rank(dr, "rank", wr, ach), combo=combo,
            judgements=Judgements(rows), fast=R.int(dr, "fast", wr), late=R.int(dr, "late", wr),
            dx_score=R.int(dr, "dx_score", wr, none=True),
            dx_score_max=R.int(dr, "dx_score_max", wr, none=True),
            rating=R.int(dr, "rating", wr, none=True),
            my_best=None if my_best == 0.0 else my_best)
        if dr.get("difficulty") is not None:            # chart info of a song without intro
            level = R.str(dr, "level", wr, none=True)
            if level is not None and not _LEVEL_RE.match(level):
                R.fail(f"{wr}.level", f"7, 13, 13+, 14? 같은 형식이어야 합니다 (현재 {level!r})")
            result.difficulty = R.enum(dr, "difficulty", wr, Difficulty)
            result.level = level
            result.chart_type = R.enum(dr, "chart_type", wr, ChartType)
    if result is None:
        R.fail(f"{w}.result", "곡 기록에는 결과(result)가 있어야 합니다")
    doubtful = R.list(d, "doubtful", w)
    for k, f in enumerate(doubtful):
        if f not in FIELD_LABELS:
            R.fail(f"{w}.doubtful[{k}]", f"알 수 없는 항목 {f!r}")
    edited = d.get("edited", False)
    if not isinstance(edited, bool):
        R.fail(f"{w}.edited", f"true/false여야 합니다 (현재 {edited!r})")
    alts = []
    for k, al in enumerate(d.get("alternatives") or []):
        wa = f"{w}.alternatives[{k}]"
        alts.append((R.str(al, "song_id", wa, none=True), R.str(al, "title", wa),
                     R.num(al, "score", wa)))
    conf = R.num(d, "confidence", w, 0, 1) if d.get("confidence") is not None else 0.0
    song_id = R.str(d, "song_id", w, none=True) if "song_id" in d else None
    cover = R.image(d, "cover", w) if "cover" in d else None
    return SongRecord(seg, intro, result, song_id, R.str(d, "title", w, none=True), conf,
                      set(doubtful), edited, alts, cover)


def load_analysis(path: Path) -> Analysis:
    """Read an analysis JSON (possibly edited by hand).  Ranks set to null are recomputed
    from the achievement; any invalid value raises AnalysisFormatError naming its path."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as e:
        raise AnalysisFormatError(f"{path}: 읽을 수 없습니다 ({e})") from None
    except json.JSONDecodeError as e:
        raise AnalysisFormatError(f"{path}: JSON 문법 오류 {e.lineno}행 {e.colno}열: {e.msg}"
                                  ) from None
    R = _Reader(path.parent)
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        R.fail("(최상위)", f'"format": "{FORMAT}" 인 분석 파일이 아닙니다')
    inputs = []
    for k, f in enumerate(R.list(d, "inputs", "")):
        w = f"inputs[{k}]"
        try:
            start = datetime.fromisoformat(R.str(f, "start", w))
        except ValueError:
            R.fail(f"{w}.start", f"날짜/시각 형식이 아닙니다 (현재 {f.get('start')!r})")
        inputs.append(InputFile(Path(R.str(f, "path", w)), start, R.num(f, "duration_s", w, 0),
                                R.num(f, "offset_s", w)))
    games = []
    for gi, g in enumerate(R.list(d, "games", "")):
        if not isinstance(g, list):
            R.fail(f"games[{gi}]", "곡 목록(JSON array)이어야 합니다")
        games.append([_record_from(R, rec, f"games[{gi}][{si}]") for si, rec in enumerate(g)])
    skipped = [_segment_from(R, s, f"skipped[{k}]")
               for k, s in enumerate(R.list(d, "skipped", ""))]
    lay = d.get("layout", "woorigame2")
    if not isinstance(lay, str) or not lay.strip():
        R.fail("layout", "화면 배치 이름(문자열)이어야 합니다")
    start_rating = d.get("start_rating") or {}
    if not isinstance(start_rating, dict) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in start_rating.items()):
        R.fail("start_rating", '{"대여 이름": 레이팅 정수} 형식이어야 합니다')
    return Analysis(inputs, games, skipped, lay, dict(start_rating))
