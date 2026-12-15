"""Face-blur regions: fixed boxes on the camera panel (always blurred), saved as named
presets ("나", "친구A"), plus the pixel geometry the renderer and the editor share.

Regions are relative (0-1) to the camera panel of the layout, so a preset survives a
different recording resolution.  Face detections (faces.py) add moving boxes on top.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .layout import Layout

MIN_SIZE = 0.02          # smallest region side (camera-relative)
BLUR_DOWNSCALE = 16      # blur = shrink by this, then blow up: unrecognisable, cheap


SHAPES = ("rect", "ellipse", "poly")


@dataclass
class BlurRegion:
    """Bounding box (camera-relative) plus its shape: the whole box, the ellipse inside it,
    or a drawn outline whose points are relative to the box (0-1), so moving or resizing
    the box carries the outline along."""
    x: float
    y: float
    w: float
    h: float
    shape: str = "rect"
    points: list[list[float]] | None = None

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"모양은 {', '.join(SHAPES)} 중 하나입니다: {self.shape!r}")
        if self.shape == "poly":
            if not self.points or len(self.points) < 3:
                raise ValueError("직접 그린 영역은 점이 3개 이상이어야 합니다")
            self.points = [[min(max(float(px), 0.0), 1.0), min(max(float(py), 0.0), 1.0)]
                           for px, py in self.points]
        else:
            self.points = None

    def clamped(self) -> "BlurRegion":
        w = min(max(self.w, MIN_SIZE), 1.0)
        h = min(max(self.h, MIN_SIZE), 1.0)
        return BlurRegion(min(max(self.x, 0.0), 1.0 - w), min(max(self.y, 0.0), 1.0 - h), w, h,
                          self.shape, self.points)

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h


@dataclass
class BlurConfig:
    regions: list[BlurRegion] = field(default_factory=list)
    faces: bool = True   # also blur faces detected outside the regions


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "maiblur"


def preset_dir() -> Path:
    return data_dir() / "presets"


def _preset_path(name: str, root: Path | None) -> Path:
    name = name.strip()
    if not name or re.search(r'[\\/:*?"<>|]', name):
        raise ValueError(f"프리셋 이름에 쓸 수 없는 글자가 있습니다: {name!r}")
    return (root or preset_dir()) / f"{name}.json"


def save_preset(name: str, cfg: BlurConfig, root: Path | None = None) -> Path:
    path = _preset_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_preset(name: str, root: Path | None = None) -> BlurConfig:
    path = _preset_path(name, root)
    if not path.exists():
        raise ValueError(f"블러 프리셋 '{name}'이(가) 없습니다 ({path})")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        regions = [BlurRegion(*(float(r[k]) for k in "xywh"), r.get("shape", "rect"),
                              r.get("points")).clamped() for r in d["regions"]]
        return BlurConfig(regions, bool(d.get("faces", True)))
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"블러 프리셋 '{name}' 파일이 잘못되었습니다: {e}") from None


def list_presets(root: Path | None = None) -> list[str]:
    d = root or preset_dir()
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def camera_px(layout: Layout, width: int, height: int) -> tuple[int, int, int, int]:
    return layout.camera.to_px(width, height)


def region_px(r: BlurRegion, layout: Layout, width: int, height: int
              ) -> tuple[int, int, int, int]:
    """Camera-relative region -> frame pixels (x, y, w, h), even-aligned for the encoder.
    Rounded OUTWARD (never leaves an edge strip sharp) and kept inside the frame."""
    cx, cy, cw, ch = camera_px(layout, width, height)

    def span(a: float, b: float, limit: int) -> tuple[int, int]:
        lo = max(0, int(np.floor(a)) & ~1)
        hi = min(limit & ~1, (int(np.ceil(b)) + 1) & ~1)
        if hi - lo < 2:
            lo = max(0, min(lo, (limit & ~1) - 2))
            hi = lo + 2
        return lo, hi - lo

    x, w = span(cx + r.x * cw, cx + (r.x + r.w) * cw, width)
    y, h = span(cy + r.y * ch, cy + (r.y + r.h) * ch, height)
    return x, y, w, h


def blur_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Blur one pixel box in place (shrink + enlarge: no face survives)."""
    x, y, w, h = box
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = frame[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(1, (x1 - x0) // BLUR_DOWNSCALE),
                             max(1, (y1 - y0) // BLUR_DOWNSCALE)), interpolation=cv2.INTER_AREA)
    frame[y0:y1, x0:x1] = cv2.GaussianBlur(
        cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), (0, 0), 6)


def region_mask(regions: list[BlurRegion], layout: Layout, width: int, height: int
                ) -> np.ndarray:
    """uint8 mask (255 = blur) of the regions' shapes in frame pixels.  The renderer and
    the card backgrounds both use it, so the video and the preview agree."""
    m = np.zeros((height, width), np.uint8)
    for r in regions:
        x, y, w, h = region_px(r, layout, width, height)
        if r.shape == "rect":
            m[y:y + h, x:x + w] = 255
        elif r.shape == "ellipse":
            cv2.ellipse(m, ((x + w / 2, y + h / 2), (w, h), 0), 255, -1, cv2.LINE_8)
        else:
            pts = np.array([[x + px * w, y + py * h] for px, py in r.points], np.float64)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    return m


def apply_regions(frame: np.ndarray, cfg: BlurConfig, layout: Layout) -> np.ndarray:
    if not cfg.regions:
        return frame.copy()
    H, W = frame.shape[:2]
    blurred = frame.copy()
    for r in cfg.regions:
        blur_box(blurred, region_px(r, layout, W, H))
    m = region_mask(cfg.regions, layout, W, H) > 0
    out = frame.copy()
    out[m] = blurred[m]
    return out
