"""Read numbers from the track-intro and result screens (glyph template matching).

Every location is a layout region (layouts/*.json, relative 0..1); every ink test is a colour
rule, so the readers work at any capture resolution.  Fields and the colour rules:

result (main)  achievement  big digits with a dark outline          -> dark pixels
               rating       yellow digits in a dark box             -> yellow
               dx           slate "1234/2345" on white (the coloured +/- diff is ignored)
result (sub)   table        5x5 judgement table, coloured digits on white / pale-blue cells;
                            a blue diagonal-slash cell means "not shown" -> None
               fast / late  blue / red digits on white
intro (main)   track        navy digit on white; level: white digits ("+" superscript) on
                            purple; prev_ach: yellow on navy; prev_dx: white on navy
intro (sub)    track        coloured "n/m" -> track_total

Ranks: the intro screen's previous rank is derived from the previous achievement (rank_for);
the result rank logo is matched against whole-logo templates (assets/ranks) only as a
cross-check of the achievement - on disagreement rank_for wins and the confidence drops.
Combo (FC/FC+/AP/AP+) is derived from the judgement table (+ DX score for AP+) and
cross-checked against the combo badge being lit.

The `*_scored` functions also return a confidence in 0..1 (minimum glyph match score times
penalties for failed cross-checks) for `SongRecord.confidence`.  The `*_detail` functions add
the set of *doubtful fields*: every value keeps its own confidence (its glyphs' minimum times
the penalties attributed to it), and a field below CONFIDENCE_OK - or an optional field that
came back None because it was unreadable - is doubtful.  Field names: "track", "track_total",
"difficulty", "chart_type", "level", "prev_achievement", "prev_dx_score" (intro);
"achievement", "combo", "fast", "late", "dx_score", "rating", "judgements.<row>.<col>"
(result).  A rank-logo disagreement is charged to "achievement" (the rank is derived from
it), a DX max that does not fit the table to "dx_score" and the (up to 3) weakest table cells, a combo badge disagreement to "combo".
Difficulty and chart type are colour tests: doubtful when the card-border colour is close to
two reference colours (records.DIFFICULTY_MIN_MARGIN) or the badge's blue fraction lies
between the DX and STD values (CHART_BLUE_DOUBT).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .glyphs import GLYPH_ROOT, GlyphReader, main_cluster
from .layout import Layout, Rect, crop, load_layout
from .records import (JUDGEMENT_COLS, JUDGEMENT_ROWS, ChartType, Difficulty, IntroInfo,
                      Judgements, ResultInfo, DIFFICULTY_MIN_MARGIN,
                      classify_difficulty_detail, rank_for)

RANK_ROOT = Path(__file__).parent / "assets" / "ranks"
RANKS = ["SSS+", "SSS", "SS+", "SS", "S+", "S", "AAA", "AA", "A", "BBB", "BB", "B", "C", "D"]

# Confidence penalties (multiplied into the glyph confidence).
P_RANK_MISMATCH = 0.5      # rank logo read as a different rank than rank_for(achievement)
P_RANK_UNREAD = 0.9        # rank logo matched no template well enough
P_DXMAX = 0.5              # dx_score_max != 3 * total notes of the table
P_BADGE = 0.7              # combo badge lit/unlit disagrees with the derived combo
P_EXTRA = 0.97             # a field had glyphs that are not part of the parsed value
P_INCOMPLETE = 0.97        # a font used for the frame lacks some digits (once per frame)
P_IMPLAUSIBLE = 0.6        # an optional value (rating, DX, track total, prev DX) was
                           # unreadable, implausible or doubtful and is returned as None
DXMAX_SUSPECT_CELLS = 3    # table cells doubted when the DX max does not fit the table
P_TRACK_MISMATCH = 0.5     # main-screen track number != sub-monitor "TRACK n/m"
P_UNVERIFIED = 0.8         # a value the readers have never seen a real sample of (asked)
P_COLOUR = 0.8             # difficulty colour / chart badge close to the decision boundary
# chart badge: blue fraction measured 0.024 on DX and 0.247 on STD intros (threshold 0.12);
# fractions in the middle third between them are doubtful
CHART_BLUE_THRESHOLD = 0.12
CHART_BLUE_DOUBT = (0.06, 0.18)
# the result-screen badge region holds more band around the badge: DX ~0.01, STD 0.16-0.20
RESULT_CHART_BLUE_THRESHOLD = 0.08
RESULT_CHART_BLUE_DOUBT = (0.04, 0.12)
# A value containing a glyph below this confidence (glyphs.glyph_confidence) is doubtful:
# a required value raises ReadError, an optional one becomes None (with P_IMPLAUSIBLE).
GLYPH_FLOOR = 0.8
# Recommended SongRecord.confidence threshold for Task 9 (see the Task 7 report).
CONFIDENCE_OK = 0.9
RATING_RANGE = (1000, 17999)
# Fonts whose glyph hole counts agree with the matched template for >= 97% of correct
# held-out reads; elsewhere (thin / small digits) the hole check is too noisy to use.
# result_rating agrees only 84% of the time, but without the check a missing 6 or 8 is
# read as the other at ~0.96, so its correct reads pay x0.9 now and then instead.
# (sub_track is left out: its hole counts tell an unseen digit apart only 12% of the time.)
TOPOLOGY_FONTS = {"result_achievement", "result_dx", "result_fastlate", "result_rating",
                  "intro_level", "intro_track"}
RANK_MIN_SCORE = 0.6
DIGITS = "0123456789"


class ReadError(ValueError):
    """A required value could not be read from the frame."""


# ---------------------------------------------------------------- ink rules

def _hsv(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def ink_dark(thr: int) -> Callable[[np.ndarray], np.ndarray]:
    def f(bgr):
        return np.where(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < thr, 255, 0).astype(np.uint8)
    return f


def ink_outline(thr: int) -> Callable[[np.ndarray], np.ndarray]:
    """Glyphs drawn with a dark outline (and dark-filled counters, e.g. the hole of a 9):
    fill everything the outline encloses, then cut the dark counters back out, giving solid
    glyph silhouettes that match far more robustly than thin outlines."""
    def f(bgr):
        dark = np.where(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < thr, 255, 0).astype(np.uint8)
        h, w = dark.shape
        flood = np.pad(cv2.bitwise_not(dark), 1, constant_values=255)
        ffmask = np.zeros((h + 4, w + 4), np.uint8)
        cv2.floodFill(flood, ffmask, (0, 0), 128)
        outside = flood[1:-1, 1:-1] == 128
        solid = ~outside
        # dark components not touching the outside region are counters (holes)
        n, labels = cv2.connectedComponents(dark, connectivity=8)
        near_out = cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        touching = np.unique(labels[near_out & (dark > 0)])
        counters = (labels > 0) & ~np.isin(labels, touching)
        return np.where(solid & ~counters, 255, 0).astype(np.uint8)
    return f


def ink_relative(frac: float = 0.45, up: int = 2, close: int = 2,
                 min_contrast: float = 40) -> Callable[[np.ndarray], np.ndarray]:
    """Coloured or grey ink on a white/pale cell: the weakest channel drops below the cell's
    background by more than `frac` of the ink contrast.  The cell is upscaled `up` x and
    closed so that thin, faint strokes stay connected.  Empty cells (contrast below
    `min_contrast`) give an empty mask."""
    def f(bgr):
        if up > 1:
            bgr = cv2.resize(bgr, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        mc = bgr.min(axis=2).astype(np.float32)
        # the table's blue grid lines are not ink (no judgement colour is blue)
        hsv = _hsv(bgr)
        grid = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] > 80)
        vals = mc[~grid]
        if vals.size == 0:
            return np.zeros(mc.shape, np.uint8)
        bg, lo = float(np.median(vals)), float(np.percentile(vals, 1))
        if bg - lo < min_contrast:
            return np.zeros(mc.shape, np.uint8)
        m = np.where((mc < bg - frac * (bg - lo)) & ~grid, 255, 0).astype(np.uint8)
        if close:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        return m
    return f


def ink_hsv(*boxes: tuple[int, int, int, int, int, int]) -> Callable[[np.ndarray], np.ndarray]:
    """Union of HSV boxes (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi), OpenCV ranges."""
    def f(bgr):
        hsv = _hsv(bgr)
        m = np.zeros(bgr.shape[:2], np.uint8)
        for h0, h1, s0, s1, v0, v1 in boxes:
            m |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        return m
    return f


def ink_slate(bgr: np.ndarray) -> np.ndarray:
    """Dark, weakly saturated ink (DX score digits); drops the yellow/red score diff."""
    hsv = _hsv(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return np.where((gray < 200) & (hsv[..., 1] < 110), 255, 0).astype(np.uint8)


@dataclass(frozen=True)
class Field:
    region: str
    font: str
    ink: Callable[[np.ndarray], np.ndarray]
    up: int = 1                  # upscale the crop before the ink rule (small, tight text)
    pitch: float | None = None   # glyph width / height, to split touching glyphs
    vclose: int = 0              # vertical closing (px after upscaling): joins a broken "/"
    cluster: bool = True         # keep only the main run of glyphs (see glyphs.main_cluster)


YELLOW = (12, 40, 90, 255, 120, 255)
PREV_YELLOW = (15, 40, 80, 255, 150, 255)
FIELDS: dict[str, Field] = {
    "result_achievement": Field("main.result_achievement", "result_achievement",
                                ink_outline(115)),
    "result_rating": Field("main.result_rating", "result_rating", ink_hsv(YELLOW)),
    "result_dx": Field("main.result_dx", "result_dx", ink_slate),
    "result_fast": Field("sub.result_fast", "result_fastlate", ink_hsv((92, 130, 40, 255, 60, 235))),
    "result_late": Field("sub.result_late", "result_fastlate",
                         ink_hsv((0, 12, 40, 255, 60, 235), (165, 179, 40, 255, 60, 235))),
    "intro_track": Field("main.intro_track_num", "intro_track", ink_dark(120)),
    "intro_level": Field("main.intro_level", "intro_level", ink_hsv((0, 179, 0, 45, 240, 255))),
    # Re:MASTER cards: purple digits on a white badge (same font)
    "intro_level_remaster": Field("main.intro_level", "intro_level",
                                  ink_hsv((120, 155, 110, 255, 60, 255))),
    "result_level": Field("main.result_level", "intro_level", ink_hsv((0, 179, 0, 45, 240, 255))),
    "result_level_remaster": Field("main.result_level", "intro_level",
                                   ink_hsv((120, 155, 110, 255, 60, 255))),
    "intro_prev_ach": Field("main.intro_prev_ach", "intro_prev", ink_hsv(PREV_YELLOW), up=3),
    "intro_prev_dx": Field("main.intro_prev_dx", "intro_prev",
                           ink_hsv((0, 179, 0, 100, 200, 255)), up=3, vclose=3),
    # result-screen MY BEST: white digits on navy, small enough that neighbours touch
    "result_my_best": Field("main.result_my_best", "intro_prev",
                            ink_hsv((0, 179, 0, 60, 215, 255)), up=3, pitch=0.7),
    "sub_track": Field("sub.track", "sub_track", ink_hsv((0, 179, 90, 255, 70, 255)), up=2,
                       vclose=5, cluster=False),
}
TABLE_FONT = "result_table"
TABLE_INK = ink_relative()
TABLE_PITCH = 0.68     # table digit width / height, used to split touching digits
HEADER_BLUE = (110, 128, 130, 255, 110, 230)  # judgement-table row-header column
SLASH_BLUE = (100, 112, 150, 255, 180, 255)   # "not shown" cell: bright blue with a slash


Offset = tuple[float, float]   # (dx, dy), frame-relative
NO_OFFSET: Offset = (0.0, 0.0)
NAVY = (100, 116, 170, 255, 80, 170)   # title bars (same as screens.NAVY)
ANCHOR_MARGIN = 0.04                   # anchor search margin, fraction of the panel size


def _shift(r: Rect, off: Offset) -> Rect:
    return Rect(r.x + off[0], r.y + off[1], r.w, r.h)


def region(layout: Layout, key: str, off: Offset = NO_OFFSET) -> Rect:
    return _shift(layout.region(key), off)


def main_offset(frame: np.ndarray, layout: Layout, anchor: str) -> Offset:
    """Displacement of the main-screen content from the layout, measured on a navy title
    bar (`anchor` region = the bar's nominal bounding box).  Captures differ by a few pixels
    between recordings, which matters for the small number regions."""
    a = layout.region(anchor)
    mx, my = ANCHOR_MARGIN * layout.main.w, ANCHOR_MARGIN * layout.main.h
    win = Rect(a.x - mx, a.y - my, a.w + 2 * mx, a.h + 2 * my)
    hsv = _hsv(crop(frame, win))
    m = cv2.inRange(hsv, NAVY[::2], NAVY[1::2]) > 0
    H, W = frame.shape[:2]
    rows = np.flatnonzero(m.mean(axis=1) > 0.4)
    cols = np.flatnonzero(m.mean(axis=0) > 0.3)
    if len(rows) == 0 or len(cols) == 0:
        return NO_OFFSET
    if abs((cols[-1] - cols[0] + 1) / W - a.w) > 0.15 * a.w:
        return NO_OFFSET  # bar only partly drawn (transition) or occluded: don't trust it
    x0 = round(win.x * W)
    y0 = round(win.y * H)
    cx = (x0 + (cols[0] + cols[-1] + 1) / 2) / W
    top = (y0 + rows[0]) / H
    return cx - (a.x + a.w / 2), top - a.y


def clean(mask: np.ndarray) -> np.ndarray:
    """Drop components touching the crop border (neighbouring UI, art) and long thin lines."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue
        if cw > 4 * ch:
            continue
        keep[i] = True
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def field_mask(frame: np.ndarray, layout: Layout, name: str,
               off: Offset = NO_OFFSET) -> np.ndarray:
    return field_mask_img(crop(frame, region(layout, FIELDS[name].region, off)), name)


def field_mask_img(img: np.ndarray, name: str) -> np.ndarray:
    """Ink mask of an image that is already cropped to field `name`."""
    f = FIELDS[name]
    if img.size == 0:
        return np.zeros((1, 1), np.uint8)
    if f.up > 1:
        img = cv2.resize(img, None, fx=f.up, fy=f.up, interpolation=cv2.INTER_CUBIC)
    m = f.ink(img)
    if f.vclose:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((f.vclose, 1), np.uint8))
    return clean(m)


def _box(r):
    return r[2]


def from_first_tall(items: list, box=lambda it: it) -> list:
    """Drop leading items shorter than the digits (the 'LV' label before the level)."""
    if not items:
        return items
    max_h = max(box(it)[3] for it in items)
    for i, it in enumerate(items):
        if box(it)[3] >= 0.8 * max_h:
            return items[i:]
    return items


@lru_cache(maxsize=None)
def _reader(font: str, root: str = str(GLYPH_ROOT)) -> GlyphReader:
    return GlyphReader(Path(root) / font, topology=font in TOPOLOGY_FONTS)


class _Ctx:
    """Collects the confidences of the glyphs that make up the values read from one frame,
    plus penalty factors (failed cross-checks, extra glyphs, incomplete fonts)."""

    def __init__(self, glyph_root: Path):
        self.root = str(glyph_root)
        self.scores: list[float] = []
        self.penalty = 1.0
        self.notes: list[str] = []   # why the confidence was lowered (debugging/report)
        self._incomplete: set[str] = set()
        self.field_conf: dict[str, float] = {}   # per-field confidence (see module doc)
        self._font_of: dict[str, str] = {}       # field -> font it was read with

    def charge(self, fields, factor: float) -> None:
        """Lower the confidence of individual fields (not the record confidence)."""
        for k in fields:
            self.field_conf[k] = self.field_conf.get(k, 1.0) * factor

    def penalize(self, factor: float, why: str, fields=()) -> None:
        if factor < 1.0:
            self.penalty *= factor
            self.notes.append(f"{why} x{factor}")
            self.charge(fields, factor)

    def read(self, mask: np.ndarray, font: str, charset: str, pitch: float | None = None,
             cluster: bool = True, what: str | None = None) -> list[tuple[str, float, tuple]]:
        reader = _reader(font, self.root)
        res = reader.read_glyphs(mask, charset, pitch)
        if cluster:
            res = main_cluster(res, box=_box)
        if font == "intro_level":
            res = from_first_tall(res, box=_box)
        if reader.missing(charset.translate({ord(c): None for c in ".%/+"})):
            if not self._incomplete:
                self.penalize(P_INCOMPLETE, f"font {font} lacks {reader.missing(DIGITS)}")
            self._incomplete.add(font)
        if what is not None:
            self._font_of[what] = font
        return res

    def field(self, frame: np.ndarray, layout: Layout, name: str, charset: str,
              off: Offset = NO_OFFSET, what: str | None = None) -> list[tuple[str, float, tuple]]:
        f = FIELDS[name]
        return self.read(field_mask(frame, layout, name, off), f.font, charset, f.pitch,
                         f.cluster, what)

    def accept(self, value_scores: list[float], n_extra: int = 0, what: str = "") -> bool:
        """Score a parsed value by its own glyphs.  False (nothing recorded) when a glyph
        is below GLYPH_FLOOR - the caller then treats the value as unreadable."""
        if not value_scores or min(value_scores) < GLYPH_FLOOR:
            self.notes.append(f"{what}: doubtful glyph" if value_scores else f"{what}: empty")
            return False
        self.scores.extend(value_scores)
        self.charge([what], min(value_scores))
        if self._font_of.get(what) in self._incomplete:
            self.charge([what], P_INCOMPLETE)
        if min(value_scores) < 1.0:
            self.notes.append(f"{what}: min glyph {min(value_scores):.3f}")
        if n_extra:
            self.penalize(P_EXTRA, f"{what}: {n_extra} extra glyph(s)", [what])
        return True

    def optional_missing(self, what: str) -> None:
        self.penalize(P_IMPLAUSIBLE, f"{what} -> None")
        self.field_conf[what] = 0.0     # unreadable: the value is unknown, not "none"

    @property
    def confidence(self) -> float:
        return (min(self.scores) if self.scores else 0.0) * self.penalty

    @property
    def doubtful(self) -> set[str]:
        return {k for k, c in self.field_conf.items() if c < CONFIDENCE_OK}


# ---------------------------------------------------------------- parsing helpers

_ACH = re.compile(r"(\d{1,3})\.(\d{4})")


def _ach_value(m: re.Match | None) -> float | None:
    if not m:
        return None
    v = round(float(f"{m.group(1)}.{m.group(2)}"), 4)
    return v if 0.0 <= v <= 101.0 else None


def parse_achievement(text: str) -> float | None:
    """'101.0000%' -> 101.0; None when no 'N.NNNN' or out of 0..101.  A run of dots counts
    as one (a faint dot can fall apart in two)."""
    return _ach_value(_ACH.search(re.sub(r"\.+", ".", text)))


def parse_prev_achievement(text: str) -> float | None:
    """Intro-screen previous record: 0.0000% (or nothing) means never played -> None."""
    v = parse_achievement(text)
    return None if v is None or v == 0.0 else v


Glyphs = list[tuple[str, float, tuple]]


def match_glyphs(res: Glyphs, pattern: re.Pattern | str, allowed: str = ""
                 ) -> tuple[re.Match | None, list[float], int]:
    """Search `pattern` in the glyph string (runs of "." collapsed into one glyph) ->
    (match, confidences of the digit glyphs inside the match, number of glyphs outside it
    that are not in `allowed`).  Separators (".", "+") are told apart from digits by their
    height, not their shape, and the pattern already pins where they go, so their template
    score is no evidence about the value (a clean "." can score < 0.5 on a video frame)."""
    chars: list[str] = []
    groups: list[list[int]] = []
    for i, (c, _, _) in enumerate(res):
        if c == "." and chars and chars[-1] == ".":
            groups[-1].append(i)
        else:
            chars.append(c)
            groups.append([i])
    m = re.search(pattern, "".join(chars))
    if not m:
        return None, [], 0
    inside = range(m.start(), m.end())
    scores = [res[groups[k][0]][1] for k in inside if chars[k].isdigit()]
    extra = sum(1 for k, c in enumerate(chars) if k not in inside and c not in allowed)
    return m, scores, extra


def leading_digits(res: Glyphs) -> Glyphs:
    """Glyphs up to the first non-digit or clearly shorter glyph (e.g. a broken "/")."""
    if not res:
        return []
    max_h = max(b[3] for _, _, b in res)
    out = []
    for g in res:
        if not g[0].isdigit() or g[2][3] < 0.75 * max_h:
            break
        out.append(g)
    return out


# ---------------------------------------------------------------- result screen

def table_offset(frame: np.ndarray, layout: Layout) -> tuple[float, float, float]:
    """Locate the judgement table body via its blue header column.

    Returns (dy, top, bottom) in frame-relative units: dy is the vertical displacement from
    the nominal `sub.result_table_grid` (the table slides in during the entry animation).
    """
    loc = layout.region("sub.result_table_locator")
    hsv = _hsv(crop(frame, loc))
    m = cv2.inRange(hsv, HEADER_BLUE[::2], HEADER_BLUE[1::2])
    rows = np.flatnonzero((m > 0).mean(axis=1) > 0.5)
    grid = layout.region("sub.result_table_grid")
    if len(rows) < 0.5 * grid.h / loc.h * m.shape[0]:
        raise ReadError("judgement table not found")
    H = frame.shape[0]
    top = loc.y + rows[0] / H
    bottom = loc.y + (rows[-1] + 1) / H
    return top - grid.y, top, bottom


def _slashed(cell_bgr: np.ndarray) -> bool:
    hsv = _hsv(cell_bgr)
    return np.count_nonzero(cv2.inRange(hsv, SLASH_BLUE[::2], SLASH_BLUE[1::2])) > 0.4 * hsv[..., 0].size


def table_cells(frame: np.ndarray, layout: Layout) -> tuple[dict[tuple[str, str], np.ndarray], float]:
    """{(row, col): BGR cell crop (inset from the borders)}, dy."""
    dy, top, bottom = table_offset(frame, layout)
    grid = layout.region("sub.result_table_grid")
    rh = (bottom - top) / len(JUDGEMENT_ROWS)
    cw = grid.w / len(JUDGEMENT_COLS)
    out = {}
    for i, row in enumerate(JUDGEMENT_ROWS):
        for j, col in enumerate(JUDGEMENT_COLS):
            r = Rect(grid.x + j * cw + 0.06 * cw, top + i * rh + 0.04 * rh, 0.88 * cw, 0.92 * rh)
            out[(row, col)] = crop(frame, r)
    return out, dy


def read_table(frame: np.ndarray, layout: Layout, ctx: _Ctx) -> tuple[Judgements, float]:
    cells, dy = table_cells(frame, layout)
    rows: dict[str, dict[str, int | None]] = {r: {} for r in JUDGEMENT_ROWS}
    for (row, col), cell in cells.items():
        if _slashed(cell):
            rows[row][col] = None
            continue
        key = f"judgements.{row}.{col}"
        res = ctx.read(clean(TABLE_INK(cell)), TABLE_FONT, DIGITS, TABLE_PITCH, what=key)
        m, sc, extra = match_glyphs(res, r"^\d+$")
        if not m or not ctx.accept(sc, extra, key):
            raise ReadError(f"judgement cell {row}/{col} unreadable or doubtful")
        rows[row][col] = int(m.group())
    return Judgements(rows), dy


def _weak_cells(ctx: _Ctx) -> list[str]:
    """Up to DXMAX_SUSPECT_CELLS table cells not read at full confidence, weakest first."""
    cells = sorted((c, k) for k, c in ctx.field_conf.items()
                   if k.startswith("judgements.") and c < 1.0)
    return [k for _, k in cells[:DXMAX_SUSPECT_CELLS]]


def combo_for(j: Judgements, dx_score: int | None, dx_score_max: int | None) -> str | None:
    """FC: no MISS; FC+: no GOOD either; AP: no GREAT either; AP+: DX score is the maximum
    (every note CRITICAL PERFECT - the table does not show non-break CRITICALs, and 101%
    does not imply it).  With an unreadable DX score an all-perfect play reports "AP"."""
    def total(col):
        return sum(r.get(col) or 0 for r in j.rows.values())
    if total("miss"):
        return None
    if total("good"):
        return "FC"
    if total("great"):
        return "FC+"
    return "AP+" if dx_score is not None and dx_score == dx_score_max else "AP"


def total_notes(j: Judgements) -> int:
    return sum(v or 0 for r in j.rows.values() for v in r.values())


def badge_lit(frame: np.ndarray, layout: Layout, off: Offset = NO_OFFSET) -> bool:
    hsv = _hsv(crop(frame, region(layout, "main.result_combo_badge", off)))
    return float(np.mean(hsv[..., 1])) > 80


def _rank_features(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (96, 36), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)


@lru_cache(maxsize=None)
def _rank_templates(root: str = str(RANK_ROOT)) -> list[tuple[str, np.ndarray]]:
    out = []
    for p in sorted(Path(root).glob("*.png")):
        name = p.stem.split("_", 1)[0].replace("p", "+")
        out.append((name, _rank_features(cv2.imread(str(p)))))
    return out


def read_rank(frame: np.ndarray, layout: Layout, off: Offset = NO_OFFSET,
              root: Path = RANK_ROOT) -> tuple[str | None, float]:
    """Best-matching rank-logo template (None if nothing matches >= RANK_MIN_SCORE)."""
    feat = _rank_features(crop(frame, region(layout, "main.result_rank", off)))
    pad = cv2.copyMakeBorder(feat, 3, 3, 4, 4, cv2.BORDER_REPLICATE)
    best, best_s = None, -1.0
    for name, t in _rank_templates(str(root)):
        s = float(cv2.matchTemplate(pad, t, cv2.TM_CCOEFF_NORMED).max())
        if s > best_s:
            best, best_s = name, s
    return (best, best_s) if best_s >= RANK_MIN_SCORE else (None, max(best_s, 0.0))


def reconcile_rank(read: str | None, achievement: float) -> tuple[str, float]:
    """(rank, confidence factor): rank_for(achievement) always wins; a disagreeing or
    unreadable rank logo lowers the confidence."""
    expected = rank_for(achievement)
    if read is None:
        return expected, P_RANK_UNREAD
    return expected, (1.0 if read == expected else P_RANK_MISMATCH)


def read_achievement_scored(frame: np.ndarray, layout: Layout,
                           glyph_root: Path = GLYPH_ROOT) -> tuple[float, float]:
    """The result-screen achievement alone (also readable while it counts up) ->
    (value, confidence); ReadError when unreadable or doubtful."""
    ctx = _Ctx(glyph_root)
    ach = _read_achievement(frame, layout, ctx,
                            main_offset(frame, layout, "main.result_anchor"))
    return ach, ctx.confidence


def _read_achievement(frame, layout, ctx: _Ctx, off: Offset) -> float:
    res = ctx.field(frame, layout, "result_achievement", DIGITS + ".%", off, "achievement")
    m, sc, extra = match_glyphs(res, _ACH, allowed="%")
    ach = _ach_value(m)
    if ach is None or not ctx.accept(sc, extra, "achievement"):
        raise ReadError("achievement unreadable or doubtful")
    return ach


def _read_int(ctx: _Ctx, res: Glyphs, what: str) -> int | None:
    """All glyphs of a field as one integer (None if not all digits or doubtful)."""
    m, sc, extra = match_glyphs(res, r"^\d+$")
    return int(m.group()) if m and ctx.accept(sc, extra, what) else None


def read_result_scored(frame: np.ndarray, layout: Layout,
                       glyph_root: Path = GLYPH_ROOT,
                       rank_root: Path = RANK_ROOT) -> tuple[ResultInfo, float]:
    info, conf, _ = read_result_detail(frame, layout, glyph_root, rank_root)
    return info, conf


def read_result_detail(frame: np.ndarray, layout: Layout,
                       glyph_root: Path = GLYPH_ROOT,
                       rank_root: Path = RANK_ROOT) -> tuple[ResultInfo, float, set[str]]:
    """read_result_scored plus the doubtful field names (see the module doc)."""
    ctx = _Ctx(glyph_root)
    off = main_offset(frame, layout, "main.result_anchor")
    ach = _read_achievement(frame, layout, ctx, off)
    judgements, dy = read_table(frame, layout, ctx)

    fl = {}
    for k in ("fast", "late"):
        fl[k] = _read_int(ctx, ctx.field(frame, layout, f"result_{k}", DIGITS, (0.0, dy), k), k)
        if fl[k] is None:
            raise ReadError(f"{k} unreadable or doubtful")

    # DX score: the panel slides in last; unreadable / inconsistent -> None (lower confidence)
    res = ctx.field(frame, layout, "result_dx", DIGITS + "/", off, "dx_score")
    m, sc, extra = match_glyphs(res, r"(\d+)/(\d+)")
    dx = dx_max = None
    if m and ctx.accept(sc, extra, "dx_score"):
        dx, dx_max = int(m.group(1)), int(m.group(2))
        if dx_max != 3 * total_notes(judgements) or dx > dx_max:
            # either the DX score or a table cell is wrong: doubt the DX score and the
            # weakest table cells (a real 8->6 misread scored 0.958, the lowest cell)
            ctx.penalize(P_DXMAX, "dx_max != 3 x notes", ["dx_score"] + _weak_cells(ctx))
    else:
        ctx.optional_missing("dx_score")

    rating = _read_int(ctx, ctx.field(frame, layout, "result_rating", DIGITS, off, "rating"),
                       "rating")
    if rating is None or not RATING_RANGE[0] <= rating <= RATING_RANGE[1]:
        rating = None
        ctx.optional_missing("rating")

    rank, factor = reconcile_rank(read_rank(frame, layout, off, rank_root)[0], ach)
    ctx.penalize(factor, "rank logo disagrees / unreadable",
                 ["achievement"] if factor < P_RANK_UNREAD else [])

    combo = combo_for(judgements, dx, dx_max)
    if badge_lit(frame, layout, off) != (combo is not None):
        ctx.penalize(P_BADGE, "combo badge disagrees", ["combo"])

    info = ResultInfo(achievement=ach, rank=rank, combo=combo, judgements=judgements,
                      fast=fl["fast"], late=fl["late"], dx_score=dx, dx_score_max=dx_max,
                      rating=rating)
    return info, ctx.confidence, ctx.doubtful


def read_result_my_best(frame: np.ndarray, layout: Layout,
                        glyph_root: Path = GLYPH_ROOT) -> tuple[float | None, float]:
    """The result screen's "MY BEST" plate (the previous best, shown above the achievement)
    -> (value, confidence).  None when the plate is absent, empty, 0.0000% (never played) or
    doubtful; read with the intro_prev font (same game font, white instead of yellow).
    A 6 can read as 5 at ~0.88 - use the value only at confidence >= CONFIDENCE_OK."""
    ctx = _Ctx(glyph_root)
    off = main_offset(frame, layout, "main.result_anchor")
    res = ctx.field(frame, layout, "result_my_best", DIGITS + ".%", off, "my_best")
    m, sc, extra = match_glyphs(res, _ACH, allowed="%")
    v = _ach_value(m)
    if v is None or v == 0.0 or not ctx.accept(sc, extra, "my_best"):
        return None, 0.0
    return v, ctx.confidence


def read_result_chart(frame: np.ndarray, layout: Layout, glyph_root: Path = GLYPH_ROOT
                      ) -> tuple[Difficulty, str | None, ChartType, set[str]]:
    """Result-screen header: difficulty band colour, chart badge, "LV 13+" ->
    (difficulty, level or None, chart type, doubtful field names).  Same rules as the
    intro card (colour margin, badge blue band, white or Re:MASTER purple digits)."""
    ctx = _Ctx(glyph_root)
    off = main_offset(frame, layout, "main.result_anchor")
    px = crop(frame, region(layout, "main.result_diff_band", off)).reshape(-1, 3)
    difficulty, margin = classify_difficulty_detail(tuple(int(v) for v in np.median(px, axis=0)))
    if margin < DIFFICULTY_MIN_MARGIN:
        ctx.penalize(P_COLOUR, f"difficulty colour margin {margin:.0f}", ["difficulty"])
    hsv = _hsv(crop(frame, region(layout, "main.result_chart_badge", off)))
    blue = np.count_nonzero(cv2.inRange(hsv, (95, 150, 150), (115, 255, 255))) / hsv[..., 0].size
    ctype = ChartType.STD if blue > RESULT_CHART_BLUE_THRESHOLD else ChartType.DX
    if RESULT_CHART_BLUE_DOUBT[0] <= blue <= RESULT_CHART_BLUE_DOUBT[1]:
        ctx.penalize(P_COLOUR, f"chart badge blue {blue:.2f}", ["chart_type"])
    name = "result_level_remaster" if difficulty == Difficulty.REMASTER else "result_level"
    m, sc, extra = match_glyphs(ctx.field(frame, layout, name, DIGITS + "+", off, "level"),
                                r"^\d{1,2}\+?$")
    level = None
    if m and ctx.accept(sc, extra, "level"):
        level = m.group()
    else:
        ctx.optional_missing("level")
    _flag_unverified(ctx, difficulty, level)
    return difficulty, level, ctype, ctx.doubtful


# Difficulty colours never calibrated on a real capture, and single-digit levels (the level
# font lacks 6-9, so a "7" could match a known digit confidently): always asked.
UNVERIFIED_DIFFICULTIES = (Difficulty.BASIC, Difficulty.ADVANCED)


def _flag_unverified(ctx: "_Ctx", difficulty: Difficulty, level: str | None) -> None:
    if difficulty in UNVERIFIED_DIFFICULTIES:
        ctx.penalize(P_UNVERIFIED, f"{difficulty.value} colour not calibrated", ["difficulty"])
    if level is not None and len(level.rstrip("+?")) == 1:
        ctx.penalize(P_UNVERIFIED, f"single-digit level {level}", ["level"])


def read_result_jacket(frame: np.ndarray, layout: Layout) -> np.ndarray:
    """The small jacket next to the title, top-left of the result card (BGR crop).  Used to
    identify songs whose track intro was not recorded."""
    off = main_offset(frame, layout, "main.result_anchor")
    return crop(frame, region(layout, "main.result_jacket", off)).copy()


def read_result(main_frame: np.ndarray, layout: Layout) -> ResultInfo:
    """Read the result screen (main + sub monitor are both in the one frame)."""
    return read_result_scored(main_frame, layout)[0]


# ---------------------------------------------------------------- intro screen

def chart_type_detail(frame: np.ndarray, layout: Layout, off: Offset = NO_OFFSET
                      ) -> tuple[ChartType, float]:
    """STD charts show a blue 'スタンダード' badge; DX charts a white 'でらっくす' one.
    -> (chart type, blue fraction of the badge region)."""
    hsv = _hsv(crop(frame, region(layout, "main.intro_chart_badge", off)))
    blue = cv2.inRange(hsv, (95, 150, 150), (115, 255, 255))
    frac = np.count_nonzero(blue) / blue.size
    return (ChartType.STD if frac > CHART_BLUE_THRESHOLD else ChartType.DX), float(frac)


def chart_type(frame: np.ndarray, layout: Layout, off: Offset = NO_OFFSET) -> ChartType:
    return chart_type_detail(frame, layout, off)[0]


def read_intro_scored(frame: np.ndarray, layout: Layout,
                      glyph_root: Path = GLYPH_ROOT) -> tuple[IntroInfo, float]:
    info, conf, _ = read_intro_detail(frame, layout, glyph_root)
    return info, conf


def read_intro_detail(frame: np.ndarray, layout: Layout,
                      glyph_root: Path = GLYPH_ROOT) -> tuple[IntroInfo, float, set[str]]:
    """read_intro_scored plus the doubtful field names (see the module doc)."""
    ctx = _Ctx(glyph_root)
    off = main_offset(frame, layout, "main.intro_anchor")

    track = _read_int(ctx, ctx.field(frame, layout, "intro_track", DIGITS, off, "track"),
                      "track")
    # sub monitor "TRACK n/m": the thin "/" may fall apart, so use the first and last glyph
    sub = ctx.field(frame, layout, "sub_track", DIGITS + "/", what="track_total")
    sub_ok = (len(sub) >= 2 and sub[0][0].isdigit() and sub[-1][0].isdigit()
              and ctx.accept([sub[0][1], sub[-1][1]], 0, "track_total"))
    track_total = int(sub[-1][0]) if sub_ok else None
    if track is None and sub_ok:
        track = int(sub[0][0])
        ctx.charge(["track"], ctx.field_conf.get("track_total", 1.0))
    if track is None:
        raise ReadError("track number unreadable or doubtful")
    if not sub_ok:
        ctx.optional_missing("track_total")
    elif int(sub[0][0]) != track or track_total < track:
        ctx.penalize(P_TRACK_MISMATCH, "sub-monitor track disagrees", ["track", "track_total"])

    rect = region(layout, "main.intro_card_border", off)
    px = crop(frame, rect).reshape(-1, 3)
    difficulty, margin = classify_difficulty_detail(tuple(int(v) for v in np.median(px, axis=0)))
    if margin < DIFFICULTY_MIN_MARGIN:
        ctx.penalize(P_COLOUR, f"difficulty colour margin {margin:.0f}", ["difficulty"])
    ctype, blue = chart_type_detail(frame, layout, off)
    if CHART_BLUE_DOUBT[0] <= blue <= CHART_BLUE_DOUBT[1]:
        ctx.penalize(P_COLOUR, f"chart badge blue {blue:.2f}", ["chart_type"])

    # the intro_level font has only seen 0-5, "+" and "?" (no 6-9): an unreadable level is a
    # doubtful None, not a lost intro (track, chart, record, jacket).  Re:MASTER cards show
    # purple digits on white; only then is the purple rule used (MASTER cards are purple
    # themselves, so a fallback would read card pixels as digits)
    # UTAGE levels end in "?" ("14?", the song DB's form) and never in "+"; the "?" is
    # only allowed there, so it cannot be confused with a "+" on other cards
    name = "intro_level_remaster" if difficulty == Difficulty.REMASTER else "intro_level"
    utage = difficulty == Difficulty.UTAGE
    lv = ctx.field(frame, layout, name, DIGITS + ("?" if utage else "+"), off, "level")
    m, sc, extra = match_glyphs(lv, r"^\d{1,2}\?$" if utage else r"^\d{1,2}\+?$")
    level = None
    if m and ctx.accept(sc, extra, "level"):
        level = m.group()
    else:
        ctx.optional_missing("level")
    _flag_unverified(ctx, difficulty, level)

    # previous record: "0.0000%" or an empty plate = never played -> None (no penalty);
    # ink that does not read as a plausible record -> None with a penalty
    res = ctx.field(frame, layout, "intro_prev_ach", DIGITS + ".%", off, "prev_achievement")
    m, sc, extra = match_glyphs(res, _ACH, allowed="%")
    v = _ach_value(m)
    prev_ach = prev_rank = prev_dx = None
    if v is not None and ctx.accept(sc, extra, "prev_achievement"):
        prev_ach = v if v > 0.0 else None
    elif res:
        ctx.optional_missing("prev_achievement")
        ctx.field_conf["prev_dx_score"] = 0.0   # not read without a previous record
    if prev_ach is not None:
        prev_rank = rank_for(prev_ach)
        # "1234/ 2345": the numerator is the leading run of digits
        lead = leading_digits(ctx.field(frame, layout, "intro_prev_dx", DIGITS + "/", off,
                                        "prev_dx_score"))
        if lead and ctx.accept([g[1] for g in lead], 0, "prev_dx_score"):
            prev_dx = int("".join(g[0] for g in lead))
        else:
            ctx.optional_missing("prev_dx_score")

    info = IntroInfo(track=track, track_total=track_total, difficulty=difficulty, level=level,
                     chart_type=ctype, prev_achievement=prev_ach,
                     prev_rank=prev_rank, prev_dx_score=prev_dx,
                     jacket=crop(frame, region(layout, "main.intro_jacket", off)).copy())
    return info, ctx.confidence, ctx.doubtful


def read_sub_track(frame: np.ndarray, layout: Layout,
                   glyph_root: Path = GLYPH_ROOT) -> tuple[int, int] | None:
    """Sub-monitor "TRACK n/m" -> (n, m), shown during intro, play and result.  Used on play
    frames so that songs whose intro was not recorded still carry a track number (and a
    track change splits songs).  None unless both digits match at >= CONFIDENCE_OK and
    1 <= n <= m (a wrong track would split a song or a game, so only sure reads count)."""
    ctx = _Ctx(glyph_root)
    sub = ctx.field(frame, layout, "sub_track", DIGITS + "/", what="track")
    if len(sub) < 2 or not (sub[0][0].isdigit() and sub[-1][0].isdigit()):
        return None
    if min(sub[0][1], sub[-1][1]) < CONFIDENCE_OK:
        return None
    n, m = int(sub[0][0]), int(sub[-1][0])
    return (n, m) if 1 <= n <= m else None


def read_intro(frame: np.ndarray, layout: Layout) -> IntroInfo:
    return read_intro_scored(frame, layout)[0]


# ---------------------------------------------------------------- frame choice

STABLE_DIFF = 4.0   # mean |grey difference| (0..255) below which two frames count as equal


def _stable_view(frame: np.ndarray, layout: Layout) -> np.ndarray:
    parts = []
    for key in ("main.result_achievement", "sub.result_table_cells"):
        g = cv2.cvtColor(crop(frame, layout.region(key)), cv2.COLOR_BGR2GRAY)
        parts.append(cv2.resize(g, (64, 24), interpolation=cv2.INTER_AREA).astype(np.float32))
    return np.concatenate(parts, axis=0)


def pick_stable_frame(frames: list[tuple[float, np.ndarray]],
                      layout: Layout | None = None) -> np.ndarray:
    """From the back half of a result window, the *last* frame whose achievement and
    judgement-table regions match the previous frame; falls back to the last frame.

    The last (not the first) stable frame is taken because a transient overlay - e.g. the
    dimmed "RATING up" pop-up shown after a rating increase - can itself stay still for a
    second in the middle of the window, after which the plain result screen returns."""
    if not frames:
        raise ValueError("no frames")
    layout = layout or load_layout("woorigame2")
    start = max(1, len(frames) // 2)
    prev = _stable_view(frames[start - 1][1], layout)
    chosen = None
    for _, f in frames[start:]:
        cur = _stable_view(f, layout)
        if float(np.mean(np.abs(cur - prev))) <= STABLE_DIFF:
            chosen = f
        prev = cur
    return chosen if chosen is not None else frames[-1][1]
