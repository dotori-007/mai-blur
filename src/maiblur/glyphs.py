"""Template-matching glyph (digit) reader - OpenCV + NumPy only, no OCR engine.

Pipeline: binary ink mask -> connected components -> components grouped into glyphs by
horizontal overlap (so "%" or an outlined digit with a filled hole stays one glyph) ->
each glyph's own bounding box scaled into a fixed canvas (resolution independent, and robust
to mixed font sizes on one line); its height relative to the line's tallest glyph is kept
separately so small marks such as "." can only match small templates -> normalised
cross-correlation against the font's templates.

A font is a directory of PNG canvases, one per character (``3.png``, ``dot.png``...;
optional variants ``3_1.png``).  They are built from labelled fixtures by
``tools/build_glyphs.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

GLYPH_ROOT = Path(__file__).parent / "assets" / "glyphs"

LINE_H = 32          # glyph height on the canvas
CANVAS_H = 40
CANVAS_W = 40
SHIFT = 2            # matching tolerates +-SHIFT canvas pixels of misalignment
TALL = 0.55          # glyphs at least TALL * max height define the line top/bottom

_NAMES = {".": "dot", "%": "pct", "/": "slash", "+": "plus", "-": "minus"}
SMALL_CHARS = ".+-"  # glyphs much shorter than the digits of their line
SMALL_REL_H = 0.5    # a glyph below this relative height can only be a SMALL_CHARS glyph
_CHARS = {v: k for k, v in _NAMES.items()}


def char_to_name(ch: str) -> str:
    return _NAMES.get(ch, ch)


def name_to_char(stem: str) -> str:
    base = stem.split("_", 1)[0]
    return _CHARS.get(base, base)


@dataclass
class Glyph:
    x: int
    y: int
    w: int
    h: int
    canvas: np.ndarray  # float32 CANVAS_H x CANVAS_W, 0..1
    rel_h: float = 1.0  # height relative to the tallest glyph of the line


def to_mask(img: np.ndarray) -> np.ndarray:
    """Binary ink mask (uint8 0/255). 2-D input is taken as a mask already; BGR input is
    split into ink/background by Otsu on the distance from the median border colour."""
    if img.ndim == 2:
        return np.where(img > 127, 255, 0).astype(np.uint8)
    f = img.astype(np.int16)
    border = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.abs(f - bg).max(axis=2).astype(np.uint8)
    _, m = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return m


def segment(img: np.ndarray, min_area: int = 2, pitch: float | None = None) -> list[Glyph]:
    """Split a text line into glyphs (left to right), each normalised to a canvas.

    `pitch` (typical glyph width / line height) enables splitting of touching glyphs: a
    group wider than 1.4 x pitch x line height is cut into round(width / (pitch x line
    height)) pieces at the emptiest columns near the even cut positions.
    """
    mask = to_mask(img)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not comps:
        return []
    # text line band from the tall components; anything entirely above/below it is not text
    max_h = max(stats[i, cv2.CC_STAT_HEIGHT] for i in comps)
    tall = [i for i in comps if stats[i, cv2.CC_STAT_HEIGHT] >= TALL * max_h]
    top = float(np.median([stats[i, cv2.CC_STAT_TOP] for i in tall]))
    bottom = float(np.median([stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
                              for i in tall]))
    comps = [i for i in comps if stats[i, cv2.CC_STAT_TOP] < bottom
             and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] > top]
    comps.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    line_h = max(bottom - top, 1.0)

    groups: list[list[int]] = []
    spans: list[list[int]] = []  # x0, x1 per group
    for i in comps:
        x0 = stats[i, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[i, cv2.CC_STAT_WIDTH]
        if groups:
            g0, g1 = spans[-1]
            overlap = min(x1, g1) - max(x0, g0)
            if overlap >= 0.5 * min(x1 - x0, g1 - g0):
                groups[-1].append(i)
                spans[-1] = [min(g0, x0), max(g1, x1)]
                continue
        groups.append([i])
        spans.append([x0, x1])

    pieces: list[tuple[int, np.ndarray]] = []  # (x offset, column slice of the group mask)
    for g, (x0, x1) in zip(groups, spans):
        gm = np.isin(labels[:, x0:x1], g)
        w = x1 - x0
        k = round(w / (pitch * line_h)) if pitch else 1
        if not pitch or w <= 1.4 * pitch * line_h or k < 2:
            pieces.append((x0, gm))
            continue
        col = gm.sum(axis=0)
        cuts = [0]
        for j in range(1, k):
            c = round(j * w / k)
            r = max(1, round(0.2 * w / k))
            lo, hi = max(cuts[-1] + 1, c - r), min(w - 1, c + r)
            cuts.append(lo + int(np.argmin(col[lo:hi + 1])) if hi >= lo else c)
        cuts.append(w)
        for a, b in zip(cuts, cuts[1:]):
            pieces.append((x0 + a, gm[:, a:b]))

    boxes = []
    for x0, pm in pieces:
        rows = np.flatnonzero(pm.any(axis=1))
        cols = np.flatnonzero(pm.any(axis=0))
        if len(rows) == 0:
            continue
        y, h = int(rows[0]), int(rows[-1] - rows[0] + 1)
        boxes.append((int(x0 + cols[0]), y, int(cols[-1] - cols[0] + 1), h,
                      pm[y:y + h, cols[0]:cols[-1] + 1]))
    if not boxes:
        return []
    max_gh = max(b[3] for b in boxes)
    return [Glyph(x, y, w, h, _canvas(sub), h / max_gh) for x, y, w, h, sub in boxes]


def _canvas(sub: np.ndarray) -> np.ndarray:
    """Scale a glyph's own bounding box to the canvas height (or width, if wider) and centre
    it.  Per-glyph scaling makes the match independent of the capture resolution and of
    mixed font sizes on one line (e.g. the big integer part of the achievement); the glyph's
    relative height is kept separately (Glyph.rel_h)."""
    h, w = sub.shape
    s = min(LINE_H / h, (CANVAS_W - 2 * SHIFT) / w)
    tw, th = max(1, round(w * s)), max(1, round(h * s))
    img = cv2.resize(sub.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CANVAS_H, CANVAS_W), np.float32)
    r0, c0 = (CANVAS_H - th) // 2, (CANVAS_W - tw) // 2
    canvas[r0:r0 + th, c0:c0 + tw] = img
    return canvas


def main_cluster(items: list, box=lambda it: it, gap_rel: float = 0.6,
                 digit_w: float = 0.6) -> list:
    """Split left-to-right items into runs separated by gaps wider than gap_rel x the median
    box height and return the run with the most items (drops stray marks and trailing
    labels such as the "+31" next to the DX score).

    A glyph narrower than digit_w x its height (e.g. "1") is padded to that width around
    its centre when measuring gaps, so it does not look like it is followed by a wide gap."""
    if not items:
        return []
    gap = gap_rel * float(np.median([box(it)[3] for it in items]))

    def span(it):
        x, _, w, h = box(it)
        half = max(w, digit_w * h) / 2
        return x + w / 2 - half, x + w / 2 + half

    runs = [[items[0]]]
    for prev, it in zip(items, items[1:]):
        if span(it)[0] - span(prev)[1] > gap:
            runs.append([])
        runs[-1].append(it)
    return max(runs, key=len)


def save_templates(samples: dict[str, list[np.ndarray]], font_dir: Path) -> None:
    """Average each character's canvases into one template PNG."""
    font_dir = Path(font_dir)
    font_dir.mkdir(parents=True, exist_ok=True)
    for ch, canvases in samples.items():
        mean = np.mean(np.stack(canvases), axis=0)
        cv2.imwrite(str(font_dir / f"{char_to_name(ch)}.png"),
                    np.clip(mean * 255 + 0.5, 0, 255).astype(np.uint8))


def _prep(canvas: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(canvas.astype(np.float32), (5, 5), 1.2)


class GlyphReader:
    def __init__(self, font_dir: Path):
        self.font_dir = Path(font_dir)
        self.templates: list[tuple[str, np.ndarray]] = []
        for p in sorted(self.font_dir.glob("*.png")):
            t = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if t is None or t.shape != (CANVAS_H, CANVAS_W):
                raise ValueError(f"bad glyph template {p}")
            self.templates.append((name_to_char(p.stem), _prep(t.astype(np.float32) / 255)))
        self.chars = "".join(sorted({c for c, _ in self.templates}))

    def match(self, glyph: Glyph, charset: str) -> tuple[str, float]:
        """Best (char, score) among the templates in charset; ("", 0.0) when the glyph's size
        rules out every candidate (a small mark where only digits are allowed)."""
        small = glyph.rel_h < SMALL_REL_H
        charset = "".join(c for c in charset if (c in SMALL_CHARS) == small)
        padded = cv2.copyMakeBorder(_prep(glyph.canvas), SHIFT, SHIFT, SHIFT, SHIFT,
                                    cv2.BORDER_CONSTANT, value=0)
        best, best_s = "", -1.0
        for ch, t in self.templates:
            if ch not in charset:
                continue
            s = float(cv2.matchTemplate(padded, t, cv2.TM_CCOEFF_NORMED).max())
            if s > best_s:
                best, best_s = ch, s
        return best, max(best_s, 0.0)

    def read_glyphs(self, img: np.ndarray, charset: str = "0123456789.%",
                    pitch: float | None = None
                    ) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """[(char, score, (x, y, w, h))] for every glyph found, left to right."""
        out = []
        for g in segment(img, pitch=pitch):
            ch, s = self.match(g, charset)
            if ch:
                out.append((ch, s, (g.x, g.y, g.w, g.h)))
        return out

    def read(self, img: np.ndarray, charset: str = "0123456789.%",
             pitch: float | None = None) -> tuple[str, float]:
        """(text, minimum per-glyph score); ("", 0.0) when there is no ink."""
        res = self.read_glyphs(img, charset, pitch)
        if not res:
            return "", 0.0
        return "".join(c for c, _, _ in res), min(s for _, s, _ in res)
