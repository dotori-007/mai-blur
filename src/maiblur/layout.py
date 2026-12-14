"""Layout config: relative (0-1) regions loaded from JSON, never hard-coded."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    def to_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (round(self.x * width), round(self.y * height),
                round(self.w * width), round(self.h * height))


@dataclass(frozen=True)
class Layout:
    """Panel rects are relative to the whole frame.

    `regions` keys are "<panel>.<name>" where <panel> is "main", "sub" or "camera";
    the Rect is relative to the INSIDE of that panel (so it survives panel re-tuning).
    Use `region(key)` to get the frame-relative Rect.
    """
    name: str
    main: Rect
    sub: Rect
    camera: Rect
    regions: dict[str, Rect] = field(default_factory=dict)

    def region(self, key: str) -> Rect:
        panel_name, _, _ = key.partition(".")
        if panel_name not in ("main", "sub", "camera"):
            raise ValueError(f"region key must start with main./sub./camera.: {key!r}")
        p: Rect = getattr(self, panel_name)
        r = self.regions[key]
        return Rect(p.x + r.x * p.w, p.y + r.y * p.h, r.w * p.w, r.h * p.h)


def load_layout(name_or_path: str) -> Layout:
    p = Path(name_or_path)
    if p.suffix == ".json" or p.exists():
        text = p.read_text(encoding="utf-8")
    else:
        text = (resources.files("maiblur") / "layouts" / f"{name_or_path}.json").read_text(
            encoding="utf-8")
    d = json.loads(text)
    return Layout(
        name=d["name"],
        main=Rect(*d["main"]),
        sub=Rect(*d["sub"]),
        camera=Rect(*d["camera"]),
        regions={k: Rect(*v) for k, v in d.get("regions", {}).items()},
    )


def crop(frame: np.ndarray, rect: Rect) -> np.ndarray:
    h, w = frame.shape[:2]
    x, y, cw, ch = rect.to_px(w, h)
    return frame[y:y + ch, x:x + cw]
