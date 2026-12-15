"""Song database (community data) and jacket (album art) matching.

Data: zetaraku's arcade-songs maimai `data.json` and its cover images, downloaded at run time
into a cache directory (never shipped with the package).  Schema used here, per song:
  songId, title, artist, imageName, sheets[]
and per sheet: type ("std" | "dx" | "utage"), difficulty ("basic" .. "remaster"; for utage a
bracketed tag such as "【宴】"), level ("13+", "*" or "13?" for utage) and regionOverrides
(intl/usa) which may carry a different level - the recordings are of the international
version, whose levels differ from the jp ones for ~500 charts.  STD and DX charts of one tune
are separate sheets.  Utage sheets have no STD/DX distinction: they are stored as
(STD, UTAGE, level) and matched whatever the chart type asked for.

Matching: the screen jacket is a small (50-210 px), compressed, slightly misaligned crop
while the cover is clean, so a perceptual hash is useless on the small result-screen jacket
(measured: dHash ranks the right cover first for only 6 of 17 fixture jackets, with 64x64
or blurred inputs alike).  What works is a normalised correlation of an 8x8 BGR thumbnail,
taking the best of 3x3 sliding windows of the screen jacket to absorb a few pixels of
misalignment (a cover and its screen jacket correlate >= 0.93, other covers <= 0.78).

Confidence combines the best score and its margin over the best *different* cover (STD / DX /
utage entries of one tune share a cover).  With the right song missing from the candidates
the best candidate is wrong and both terms collapse, so a threshold separates the two
(CONFIDENCE_OK).  Candidates are filtered by chart type, difficulty and level; when nothing
is left the filter is relaxed step by step (misread level, new songs) with a penalty.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from .records import ChartType, Difficulty

# The one place the data source is named.  Covers live next to the data file.
DATA_URL = "https://dp4p6x0xfi5o9.cloudfront.net/maimai/data.json"
COVER_URL = DATA_URL.rsplit("/", 1)[0] + "/img/cover/"
USER_AGENT = "maiblur/0.1 (maimai recording analyser)"
REQUEST_TIMEOUT = 30.0          # seconds, the song list
COVER_TIMEOUT = (5.0, 30.0)     # (connect, read): a dead network must fail fast per cover
SONGS_FILE = "songs.json"
COVER_DIR = "covers"
FEATURE_VERSION = 1
FEATURE_DIR = f"features-v{FEATURE_VERSION}"
MAX_AGE_DAYS = 30.0             # older song lists are refreshed when the network allows

# Features
THUMB = 8                       # BGR thumbnail side
WIN = 0.84                      # fraction of the jacket that is compared
OFFSETS = (0.0, 0.08, 0.16)     # window origins (fraction of the side): 3x3 windows
# Confidence
SCORE_LO, SCORE_SPAN = 0.70, 0.20       # score 0.70 -> 0, 0.90 -> 1
MARGIN_SPAN = 0.15                      # margin 0 -> 0, 0.15 -> 1
RUNNER_UP_FLOOR = 0.5                   # typical score of an unrelated cover
SAME_ART = 0.98     # covers correlating above this are one artwork (e.g. a utage re-release)
STAGE_PENALTY = (1.0, 0.9, 0.75, 0.5)   # exact / adjacent level / type+difficulty / anything
# Recommended threshold for SongRecord.confidence (see the Task 8 report): measured right
# matches score 1.0, right songs removed from the DB score <= 0.2.
CONFIDENCE_OK = 0.6
NEEDS_CONFIRM_BELOW = 0.85

Chart = tuple[ChartType, Difficulty, str]
_DIFFICULTY = {"basic": Difficulty.BASIC, "advanced": Difficulty.ADVANCED,
               "expert": Difficulty.EXPERT, "master": Difficulty.MASTER,
               "remaster": Difficulty.REMASTER}


@dataclass(frozen=True)
class Song:
    id: str
    title: str
    artist: str
    image_url: str
    # (chart type, difficulty, level); a chart whose level differs between regions appears
    # once per level (jp and international)
    charts: tuple[Chart, ...] = field(default_factory=tuple)

    def __post_init__(self):
        object.__setattr__(self, "charts", tuple(self.charts))


@dataclass
class JacketMatch:
    song: Song | None
    confidence: float
    score: float = 0.0          # best correlation (0..1)
    margin: float = 0.0         # score over the best different cover (floored, see above)
    stage: int = 0              # 0 exact filter; higher = relaxed (see STAGE_PENALTY)
    candidates: int = 0
    alternatives: list[tuple[Song, float]] = field(default_factory=list)   # best first

    @property
    def fallback(self) -> bool:
        return self.stage > 0

    @property
    def needs_confirmation(self) -> bool:
        """Show the user the jacket and `alternatives` before trusting this match.

        Measured on 17 fixture jackets against real covers (filtered by chart): right matches
        score 0.933-0.999 with margin 0.287-0.498 (confidence 1.00); with the right song
        removed the best wrong candidate scores 0.412-0.689 with margin <= 0.072 (confidence
        0.00).  Nothing was observed in between, so the confidence is saturated: 0.6 and 0.85
        separate the fixtures equally well.  The rule is therefore driven by what is not
        measured: a relaxed filter (stage >= 2 ignores the level / chart, stage 3 has no chart
        information) is unverified evidence, and so is any confidence below 0.85 (stage 1
        tops out at 0.9, a clean stage 0 match at 1.0)."""
        return self.song is None or self.stage >= 2 or self.confidence < NEEDS_CONFIRM_BELOW


# ---------------------------------------------------------------- network

def _http_get(url: str, timeout=REQUEST_TIMEOUT) -> bytes:
    """The only network access.  Always with a timeout and a generic User-Agent."""
    r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return r.content


# ---------------------------------------------------------------- data parsing

def _add(charts: list[Chart], c: Chart) -> None:
    if c not in charts:
        charts.append(c)


def parse_songs(data: dict) -> list[Song]:
    out = []
    for s in data.get("songs", []):
        try:
            sid, title, artist, img = s["songId"], s["title"], s.get("artist") or "", s["imageName"]
            charts: list[Chart] = []
            for sh in s["sheets"]:
                kind = sh["type"]
                if kind == "utage":
                    ctype, diff = ChartType.STD, Difficulty.UTAGE
                elif kind in ("std", "dx") and sh["difficulty"] in _DIFFICULTY:
                    ctype, diff = ChartType(kind.upper()), _DIFFICULTY[sh["difficulty"]]
                else:
                    continue
                _add(charts, (ctype, diff, str(sh["level"])))
                for ov in (sh.get("regionOverrides") or {}).values():
                    if isinstance(ov, dict) and "level" in ov:
                        _add(charts, (ctype, diff, str(ov["level"])))
            if not all(isinstance(v, str) for v in (sid, title, img)):
                continue
            out.append(Song(sid, title, artist, COVER_URL + img, tuple(charts)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _dump(songs: list[Song]) -> dict:
    return {"version": 1, "source": DATA_URL, "fetched": time.time(),
            "songs": [{"id": s.id, "title": s.title, "artist": s.artist,
                       "image_url": s.image_url,
                       "charts": [[c[0].value, c[1].value, c[2]] for c in s.charts]}
                      for s in songs]}


def _read_cache(path: Path) -> tuple[list[Song], float] | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("source") != DATA_URL:
            return None
        songs = [Song(s["id"], s["title"], s["artist"], s["image_url"],
                      tuple((ChartType(c[0]), Difficulty(c[1]), c[2]) for c in s["charts"]))
                 for s in d["songs"]]
        return songs, float(d["fetched"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a uniquely named temp file in the same directory (safe with several
    writers: the last complete file wins, no reader ever sees a partial one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- features

def _unit(t: np.ndarray) -> np.ndarray:
    v = t.astype(np.float32).ravel()
    v -= v.mean()
    return v / (float(np.linalg.norm(v)) + 1e-6)


def _as_bgr(img: np.ndarray | None) -> np.ndarray | None:
    if img is None or img.ndim not in (2, 3) or min(img.shape[:2]) < THUMB:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img if img.shape[2] == 3 else None


def cover_feature(cover: np.ndarray) -> np.ndarray:
    """Thumbnail of the central WIN of a clean cover (the screen jacket's border is cut off)."""
    h, w = cover.shape[:2]
    m = (1 - WIN) / 2
    y, x = round(m * h), round(m * w)
    return _unit(cv2.resize(cover[y:h - y, x:w - x], (THUMB, THUMB), interpolation=cv2.INTER_AREA))


def jacket_features(jacket: np.ndarray) -> np.ndarray:
    """One thumbnail per sliding window (OFFSETS x OFFSETS) of a screen jacket."""
    h, w = jacket.shape[:2]
    wh, ww = round(WIN * h), round(WIN * w)
    out = []
    for oy in OFFSETS:
        for ox in OFFSETS:
            y, x = round(oy * h), round(ox * w)
            out.append(_unit(cv2.resize(jacket[y:y + wh, x:x + ww], (THUMB, THUMB),
                                        interpolation=cv2.INTER_AREA)))
    return np.array(out)


def _confidence(score: float, margin: float, stage: int) -> float:
    a = min(max((score - SCORE_LO) / SCORE_SPAN, 0.0), 1.0)
    b = min(max(margin / MARGIN_SPAN, 0.0), 1.0)
    return min(a, b) * STAGE_PENALTY[stage]


# ---------------------------------------------------------------- levels / filtering

_LEVEL = re.compile(r"^(\d{1,2})(\+?)$")


def _norm_level(level: str) -> str:
    return level.replace("?", "").strip()


def _level_value(level: str) -> float | None:
    m = _LEVEL.match(_norm_level(level))
    return int(m.group(1)) + (0.5 if m.group(2) else 0.0) if m else None


def _level_ok(chart_level: str, level: str | None, adjacent: bool) -> bool:
    if level is None or chart_level == "*":      # "*": utage chart without a level
        return True
    a, b = _norm_level(chart_level), _norm_level(level)
    if a == b:
        return True
    if adjacent:
        va, vb = _level_value(a), _level_value(b)
        return va is not None and vb is not None and abs(va - vb) <= 0.5
    return False


def _chart_ok(c: Chart, ctype: ChartType | None, diff: Difficulty | None) -> bool:
    if diff is not None and c[1] is not diff:
        return False
    # utage charts have no STD/DX distinction
    return ctype is None or c[1] is Difficulty.UTAGE or c[0] is ctype


# ---------------------------------------------------------------- the database

def _cache_name(url: str) -> str:
    name = re.sub(r"[^\w.\-]", "_", Path(urlparse(url).path).name)
    return name if name else hashlib.sha1(url.encode()).hexdigest()[:16]


class SongDB:
    def __init__(self, songs: list[Song], cache_dir: Path | None = None,
                 cover_loader: Callable[[Song], np.ndarray | None] | None = None,
                 status: str = "manual"):
        self.songs = list(songs)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.status = status     # "fresh" | "cache" | "stale-cache" | "empty-offline" | "manual"
        self._loader = cover_loader or self._download_cover
        self._features: dict[str, np.ndarray | None] = {}
        self._failed: set[str] = set()      # covers that failed this session: not retried

    # ---- loading
    @classmethod
    def load(cls, cache_dir: Path, refresh: bool = False,
             max_age_days: float | None = MAX_AGE_DAYS) -> "SongDB":
        """Cached song list when there is one (refreshed when `refresh` or older than
        `max_age_days`), otherwise downloaded; offline -> the cache even if stale; no cache
        either -> an empty DB.  Never raises for network or data problems.  `status` says
        which: "fresh" (just downloaded), "cache", "stale-cache" (refresh failed),
        "empty-offline"."""
        cache_dir = Path(cache_dir)
        path = cache_dir / SONGS_FILE
        cached = _read_cache(path)
        stale = cached is None or refresh or (
            max_age_days is not None and time.time() - cached[1] > max_age_days * 86400)
        if not stale:
            return cls(cached[0], cache_dir, status="cache")
        try:
            songs = parse_songs(json.loads(_http_get(DATA_URL).decode("utf-8")))
            if not songs:
                raise ValueError("no songs in the downloaded data")
        except (requests.RequestException, ValueError, TypeError, AttributeError, OSError):
            if cached:
                return cls(cached[0], cache_dir, status="stale-cache")
            return cls([], cache_dir, status="empty-offline")
        try:            # an unwritable cache must not throw the fresh list away
            _write_atomic(path, json.dumps(_dump(songs), ensure_ascii=False).encode("utf-8"))
        except OSError:
            pass
        return cls(songs, cache_dir, status="fresh")

    # ---- covers
    def _download_cover(self, song: Song) -> np.ndarray | None:
        path = self.cache_dir / COVER_DIR / _cache_name(song.image_url) if self.cache_dir else None
        if path is not None and path.exists():
            try:
                img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                img = None
            if img is not None:
                return img
            try:                    # corrupt / truncated cache file: repair by re-downloading
                path.unlink()
            except OSError:
                pass
        try:
            data = _http_get(song.image_url, COVER_TIMEOUT)
        except (requests.RequestException, OSError):
            return None
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        if path is not None:
            try:
                _write_atomic(path, data)
            except OSError:
                pass
        return img

    def cover(self, song: Song) -> np.ndarray | None:
        """The song's album art (BGR; from the cache, downloaded if needed), or None."""
        return _as_bgr(self._loader(song))

    def _cover_feature(self, song: Song) -> np.ndarray | None:
        key = song.image_url
        if key in self._features:
            return self._features[key]
        if key in self._failed:
            return None
        fpath = (self.cache_dir / FEATURE_DIR / (_cache_name(key) + ".npy")
                 if self.cache_dir else None)
        vec = None
        if fpath is not None and fpath.exists():
            try:
                vec = np.load(fpath, allow_pickle=False)
                if vec.shape != (THUMB * THUMB * 3,) or vec.dtype != np.float32:
                    vec = None      # wrong / stale feature file: recompute
            except (OSError, ValueError, EOFError):
                vec = None
        if vec is None:
            img = _as_bgr(self._loader(song))
            if img is not None:
                vec = cover_feature(img)
                if fpath is not None:
                    try:
                        buf = io.BytesIO()
                        np.save(buf, vec)
                        _write_atomic(fpath, buf.getvalue())
                    except OSError:
                        pass
        if vec is None:
            self._failed.add(key)   # not retried within this session (prefetch retries)
        else:
            self._features[key] = vec
        return vec

    def _fetch_many(self, songs: list[Song], workers: int, progress, retry: bool) -> int:
        by_url: dict[str, Song] = {}
        for s in songs:                      # one job per distinct cover file
            by_url.setdefault(s.image_url, s)
        if retry:
            self._failed -= set(by_url)
        total, done, ready = len(by_url), 0, 0
        with ThreadPoolExecutor(workers) as ex:
            for fut in as_completed([ex.submit(self._cover_feature, s) for s in by_url.values()]):
                done += 1
                ready += fut.result() is not None
                if progress:
                    progress(done, total)
        return ready

    def prefetch(self, songs: list[Song] | None = None, workers: int = 8,
                 progress: Callable[[int, int], None] | None = None) -> int:
        """Download covers and compute features for `songs` (default all), deduped by cover
        URL; failed covers are retried.  `progress(done, total)` after each cover.  Returns
        the number of covers ready."""
        return self._fetch_many(self.songs if songs is None else songs, workers, progress, True)

    def prefetch_all(self, progress: Callable[[int, int], None] | None = None,
                     workers: int = 8) -> int:
        """First-run download of every cover (~1700 files, ~115 MB) into the cache."""
        return self.prefetch(None, workers, progress)

    def _ensure(self, songs: list[Song]) -> None:
        """Fetch the not yet cached covers of a candidate list in parallel; covers that
        already failed this session are not retried."""
        missing = [s for s in songs if s.image_url not in self._features
                   and s.image_url not in self._failed]
        if len(missing) > 2:
            self._fetch_many(missing, 8, None, False)

    # ---- candidates
    def _stage_candidates(self, ctype, diff, level):
        """Yield (stage, candidates), exact filter first, then relaxed ones (lazily)."""
        def pick(adjacent: bool, use_level: bool, anything: bool = False):
            return [s for s in self.songs if anything or any(
                _chart_ok(c, ctype, diff) and (not use_level or _level_ok(c[2], level, adjacent))
                for c in s.charts)]
        yield 0, pick(False, True)
        yield 1, pick(True, True)
        yield 2, pick(True, False)
        yield 3, pick(True, False, anything=True)

    def candidates(self, chart_type: ChartType | None, difficulty: Difficulty | None,
                   level: str | None) -> list[Song]:
        """Songs having a chart of that type, difficulty and level (None = any)."""
        return next(self._stage_candidates(chart_type, difficulty, level))[1]

    # ---- matching
    def match_jacket_detail(self, jacket: np.ndarray, chart_type: ChartType | None,
                            difficulty: Difficulty | None, level: str | None) -> JacketMatch:
        img = _as_bgr(jacket)
        if img is None or not self.songs:
            return JacketMatch(None, 0.0)
        feats = jacket_features(img)
        for stage, cands in self._stage_candidates(chart_type, difficulty, level):
            if not cands:
                continue
            self._ensure(cands)
            best: dict[str, tuple[float, Song, np.ndarray]] = {}   # per distinct cover
            for s in cands:
                vec = self._cover_feature(s)
                if vec is None:
                    continue
                sc = float((feats @ vec).max())
                if s.image_url not in best or sc > best[s.image_url][0]:
                    best[s.image_url] = (sc, s, vec)
            if not best:
                # no cover obtainable (network down?): a wider stage would only fail again
                # on more covers
                return JacketMatch(None, 0.0, stage=stage, candidates=len(cands))
            ranked = sorted(best.values(), key=lambda t: -t[0])
            score, song, top_vec = ranked[0]
            # the runner-up must be a different artwork: STD / DX / utage entries of one
            # tune share (or re-encode) a cover and would otherwise make every match ambiguous
            others = [(sc, s) for sc, s, v in ranked[1:] if float(top_vec @ v) < SAME_ART]
            second = others[0][0] if others else RUNNER_UP_FLOOR
            margin = score - max(second, RUNNER_UP_FLOOR)
            return JacketMatch(song, _confidence(score, margin, stage), score, margin, stage,
                               len(cands), [(song, score)] + [(s, sc) for sc, s in others[:4]])
        return JacketMatch(None, 0.0)

    def match_jacket(self, jacket: np.ndarray, chart_type: ChartType | None,
                     difficulty: Difficulty | None, level: str | None
                     ) -> tuple[Song | None, float]:
        r = self.match_jacket_detail(jacket, chart_type, difficulty, level)
        return (r.song, r.confidence) if r.song else (None, 0.0)
