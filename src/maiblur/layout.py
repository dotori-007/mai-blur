"""Layout config: relative (0-1) regions loaded from JSON, never hard-coded."""
from __future__ import annotations

import json
import os
import re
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


BUILTIN = "woorigame2"
PANELS = {"main": "메인", "sub": "서브", "camera": "카메라"}
MIN_SIDE = 0.05       # a panel narrower or lower than this is a slip of the mouse


def user_dir(root: Path | None = None) -> Path:
    """Layouts drawn in the GUI: %LOCALAPPDATA%\maiblur\layouts."""
    if root is not None:
        return root
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "maiblur" / "layouts"


def _builtin_text(name: str) -> str | None:
    f = resources.files("maiblur") / "layouts" / f"{name}.json"
    return f.read_text(encoding="utf-8") if f.is_file() else None


def load_layout(name_or_path: str, root: Path | None = None) -> Layout:
    """A layout by name (drawn ones first, then the built-in) or by JSON path."""
    p = Path(name_or_path)
    user = user_dir(root) / f"{name_or_path}.json"
    if p.suffix == ".json" or p.exists():
        text = p.read_text(encoding="utf-8")
    elif _valid_name(name_or_path) and user.is_file():
        text = user.read_text(encoding="utf-8")
    else:
        text = _builtin_text(name_or_path) if _valid_name(name_or_path) else None
        if text is None:
            raise ValueError(f"화면 배치 '{name_or_path}'이(가) 없습니다")
    d = json.loads(text)
    return Layout(
        name=d["name"],
        main=Rect(*d["main"]),
        sub=Rect(*d["sub"]),
        camera=Rect(*d["camera"]),
        regions={k: Rect(*v) for k, v in d.get("regions", {}).items()},
    )


def _valid_name(name: str) -> bool:
    return bool(name.strip()) and not re.search(r'[\/:*?"<>|]', name)


def list_layouts(root: Path | None = None) -> list[dict]:
    d = user_dir(root)
    names = sorted(f.stem for f in d.glob("*.json")) if d.is_dir() else []
    return [{"name": BUILTIN, "builtin": True}] + [
        {"name": n, "builtin": False} for n in names if n != BUILTIN]


def save_layout(name: str, main: Rect, sub: Rect, camera: Rect,
                root: Path | None = None) -> Path:
    """A new layout: where the three panels are in this arcade's recording.  The game's own
    regions are relative to the panels, so they come from the built-in layout unchanged."""
    name = name.strip()
    if not _valid_name(name):
        raise ValueError(f"배치 이름에 쓸 수 없는 글자가 있습니다: {name!r}")
    if name.casefold() == BUILTIN.casefold():
        raise ValueError(f"'{BUILTIN}'은(는) 기본 배치라 덮어쓸 수 없습니다. 다른 이름을 쓰세요.")
    panels = {"main": main, "sub": sub, "camera": camera}
    for key, r in panels.items():
        if not (r.x >= -1e-6 and r.y >= -1e-6 and r.x + r.w <= 1 + 1e-6
                and r.y + r.h <= 1 + 1e-6):
            raise ValueError(f"{PANELS[key]} 화면이 녹화 밖으로 나갔습니다.")
        if r.w < MIN_SIDE or r.h < MIN_SIDE:
            raise ValueError(f"{PANELS[key]} 화면이 너무 작습니다. 화면 테두리에 맞게 그려 주세요.")
    d = json.loads(_builtin_text(BUILTIN))
    d["name"] = name
    for key, r in panels.items():
        d[key] = [round(v, 4) for v in (r.x, r.y, r.w, r.h)]
    path = user_dir(root) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def crop(frame: np.ndarray, rect: Rect) -> np.ndarray:
    h, w = frame.shape[:2]
    x, y, cw, ch = rect.to_px(w, h)
    return frame[y:y + ch, x:x + cw]
