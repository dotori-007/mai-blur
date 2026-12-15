"""Group classified frame samples into songs and games (pure functions, no video access).

A song is TRACK_INTRO -> PLAY -> RESULT.  Tolerances (see tests):
* runs shorter than ``min_run`` samples are absorbed by the previous run (``smooth``), but
  never across a recording gap;
* a song is complete when PLAY was followed by RESULT without a gap; the intro is optional;
* a gap > MAX_GAP seconds between samples (a recording cut, e.g. between two files) closes
  the song in progress - incomplete unless its result was already seen - and whatever comes
  after the gap starts a new song (a PLAY after the gap is a song recorded from mid-play);
* an OTHER run or a recording gap of >= GAME_BREAK_OTHER seconds ends the game; shorter OTHER runs (e.g. the
  pre-start OPTION screen between intro and play) and any SONG_SELECT/TRANSITION belong to
  the current song / gap between songs;
* ``track`` (intro reads, and the sub monitor during play) changing starts a new song,
  returning to 1 (when known) a new game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .screens import ScreenKind

MAX_GAP = 10.0
GAME_BREAK_OTHER = 20.0


@dataclass
class Sample:
    t: float
    kind: ScreenKind
    track: int | None = None


@dataclass
class SongSegment:
    intro_start: float | None
    play_start: float
    result_start: float | None
    result_end: float | None
    complete: bool
    intro_times: list[float] = field(default_factory=list)
    result_times: list[float] = field(default_factory=list)
    track: int | None = None   # from Sample.track (the intro reads), when known


@dataclass
class Game:
    songs: list[SongSegment]


def _gap(a: Sample, b: Sample) -> bool:
    return b.t - a.t > MAX_GAP


def smooth(samples: list[Sample], min_run: int = 2) -> list[Sample]:
    """Absorb runs shorter than ``min_run`` into the preceding run's kind.  A recording gap
    (> MAX_GAP) ends a run, and a run right after a gap is never absorbed."""
    if not samples:
        return []
    out: list[Sample] = []
    i = 0
    prev_kind: ScreenKind | None = None
    while i < len(samples):
        j = i + 1
        while (j < len(samples) and samples[j].kind == samples[i].kind
               and not _gap(samples[j - 1], samples[j])):
            j += 1
        kind = samples[i].kind
        after_gap = i > 0 and _gap(samples[i - 1], samples[i])
        if j - i < min_run and prev_kind is not None and not after_gap:
            kind = prev_kind
        out.extend(Sample(s.t, kind, s.track) for s in samples[i:j])
        prev_kind = kind
        i = j
    return out


@dataclass
class _Run:
    kind: ScreenKind
    samples: list[Sample]
    end_t: float  # time at which the run ends (start of the next sample, or last t)
    gap_before: float  # length of the recording gap before the run (0.0: none)

    @property
    def start_t(self) -> float:
        return self.samples[0].t

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t


def _runs(samples: list[Sample]) -> list[_Run]:
    runs: list[_Run] = []
    cur: list[Sample] = []
    gap = 0.0

    def flush(next_t: float | None, next_gap: float) -> None:
        nonlocal cur, gap
        if cur:
            end = next_t if next_t is not None and not next_gap else cur[-1].t
            runs.append(_Run(cur[0].kind, cur, end, gap))
        cur = []
        gap = next_gap

    for s in samples:
        gapped = s.t - cur[-1].t if cur and _gap(cur[-1], s) else 0.0
        if cur and (s.kind != cur[0].kind or gapped):
            flush(s.t, gapped)
        cur.append(s)
    flush(None, 0.0)
    return runs


class _Song:
    def __init__(self) -> None:
        self.intro: list[float] = []
        self.result: list[float] = []
        self.play_start: float | None = None
        self.result_end: float | None = None
        self.phase = "intro"  # intro | play | result
        self.track: int | None = None

    def note_track(self, samples: list[Sample]) -> None:
        if self.track is None:
            self.track = next((s.track for s in samples if s.track is not None), None)


def segment(samples: list[Sample]) -> list[Game]:
    games: list[Game] = []
    songs: list[SongSegment] = []
    cur: _Song | None = None

    def close_song() -> None:
        nonlocal cur, songs
        song, cur = cur, None
        if song is None or song.play_start is None:
            return
        if song.track == 1 and songs:
            games.append(Game(songs))
            songs = []
        songs.append(SongSegment(
            intro_start=song.intro[0] if song.intro else None,
            play_start=song.play_start,
            result_start=song.result[0] if song.result else None,
            result_end=song.result_end,
            # complete = play + result (a recording gap closes the song, so they are
            # always gap-free); the intro is optional (a recording may start mid-play:
            # intro_start stays None, the video starts at play_start)
            complete=bool(song.result),
            intro_times=list(song.intro),
            result_times=list(song.result),
            track=song.track,
        ))

    def end_game() -> None:
        nonlocal songs
        close_song()
        if songs:
            games.append(Game(songs))
        songs = []

    for run in _runs(smooth(samples)):
        if run.gap_before:
            # recording cut: the song in progress ends here (without a result it is
            # incomplete -> skipped); what follows the gap is a new song
            if run.gap_before >= GAME_BREAK_OTHER:
                end_game()
            else:
                close_song()
        times = [s.t for s in run.samples]
        kind = run.kind

        if kind in (ScreenKind.TRACK_INTRO, ScreenKind.PLAY) and cur is not None:
            run_track = next((x.track for x in run.samples if x.track is not None), None)
            # the play right after an intro is that intro's song: a disagreeing play track
            # is a misread, not a new song (the intro's track is kept)
            after_intro = kind == ScreenKind.PLAY and cur.phase == "intro"
            if (cur.track is not None and run_track is not None and run_track != cur.track
                    and not after_intro):
                close_song()  # track number changed: a different song, whatever lies between
                cur = None

        if kind == ScreenKind.TRACK_INTRO:
            if cur is None or cur.phase != "intro":
                close_song()
                cur = _Song()
            cur.intro.extend(times)
            cur.note_track(run.samples)
        elif kind == ScreenKind.PLAY:
            if cur is None or cur.phase == "result":
                close_song()
                cur = _Song()
            if cur.phase == "intro":
                cur.phase = "play"
                cur.play_start = times[0]
            cur.note_track(run.samples)
        elif kind == ScreenKind.RESULT:
            if cur is not None and cur.phase in ("play", "result"):
                cur.phase = "result"
                cur.result.extend(times)
                cur.result_end = run.end_t
        elif kind == ScreenKind.SONG_SELECT:
            close_song()
        elif kind == ScreenKind.OTHER:
            if run.duration >= GAME_BREAK_OTHER:
                end_game()
        # TRANSITION: ignored (curtain frames occur inside intros and between songs)

    end_game()
    return games
