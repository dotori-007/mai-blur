"""Blur-region editor: the camera panel of a few frames with the blur boxes drawn on top.

Mouse: drag on empty space = new box, drag inside a box = move, drag a corner = resize.
Keys: ←/→ other frame, Del delete the selected box, f toggle face detection, Enter save
and close, Esc close without saving.

EditorState holds the logic (camera-relative coordinates, no window) so it can be tested;
run_editor is the thin tkinter window around it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .blur import MIN_SIZE, BlurConfig, BlurRegion, apply_regions
from .layout import Layout, crop

HANDLE = 0.03            # corner grab distance (camera-relative)
VIEW_W = 1100            # displayed camera width in pixels


@dataclass
class EditorState:
    regions: list[BlurRegion] = field(default_factory=list)
    faces: bool = True
    selected: int | None = None
    _mode: str | None = None          # "new" | "move" | "resize"
    _start: tuple[float, float] = (0.0, 0.0)
    _orig: BlurRegion | None = None
    _fixed: tuple[float, float] = (0.0, 0.0)   # resize: the opposite corner

    @classmethod
    def from_config(cls, cfg: BlurConfig) -> "EditorState":
        return cls([replace(r) for r in cfg.regions], cfg.faces)

    def config(self) -> BlurConfig:
        return BlurConfig([r.clamped() for r in self.regions], self.faces)

    def _corner_at(self, x: float, y: float) -> tuple[int, tuple[float, float]] | None:
        order = ([self.selected] if self.selected is not None else []) + list(
            reversed(range(len(self.regions))))
        for i in order:
            r = self.regions[i]
            for cx, cy, ox, oy in ((r.x, r.y, r.x + r.w, r.y + r.h),
                                   (r.x + r.w, r.y, r.x, r.y + r.h),
                                   (r.x, r.y + r.h, r.x + r.w, r.y),
                                   (r.x + r.w, r.y + r.h, r.x, r.y)):
                if abs(x - cx) <= HANDLE and abs(y - cy) <= HANDLE:
                    return i, (ox, oy)
        return None

    def press(self, x: float, y: float) -> None:
        self._start = (x, y)
        hit = self._corner_at(x, y)
        if hit is not None:
            self.selected, self._fixed = hit
            self._mode = "resize"
            return
        for i in reversed(range(len(self.regions))):
            if self.regions[i].contains(x, y):
                self.selected, self._mode = i, "move"
                self._orig = replace(self.regions[i])
                return
        self.regions.append(BlurRegion(x, y, 0.0, 0.0))
        self.selected, self._mode = len(self.regions) - 1, "new"
        self._fixed = (x, y)

    def drag(self, x: float, y: float) -> None:
        if self._mode is None or self.selected is None:
            return
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        if self._mode == "move":
            o = self._orig
            r = BlurRegion(o.x + x - self._start[0], o.y + y - self._start[1], o.w, o.h)
            self.regions[self.selected] = r.clamped()
        else:   # new / resize: span from the fixed corner to the pointer
            fx, fy = self._fixed
            self.regions[self.selected] = BlurRegion(min(fx, x), min(fy, y), abs(x - fx),
                                                     abs(y - fy))

    def release(self, x: float, y: float) -> None:
        if self._mode is None or self.selected is None:
            return
        self.drag(x, y)
        r = self.regions[self.selected]
        if self._mode == "new" and (r.w < MIN_SIZE or r.h < MIN_SIZE):
            del self.regions[self.selected]      # a click, not a drag: no box
            self.selected = None
        else:
            self.regions[self.selected] = r.clamped()
        self._mode = None

    def delete_selected(self) -> None:
        if self.selected is not None and self.selected < len(self.regions):
            del self.regions[self.selected]
        self.selected = None


def draw(cam: np.ndarray, state: EditorState, layout_cam: Layout | None = None) -> np.ndarray:
    """Camera image with the blur applied and the boxes outlined (selected one in yellow)."""
    h, w = cam.shape[:2]
    view = cam.copy()
    if layout_cam is not None:
        view = apply_regions(view, state.config(), layout_cam)
    for i, r in enumerate(state.regions):
        p0 = (round(r.x * w), round(r.y * h))
        p1 = (round((r.x + r.w) * w), round((r.y + r.h) * h))
        colour = (0, 230, 255) if i == state.selected else (80, 220, 80)
        cv2.rectangle(view, p0, p1, colour, 2)
        for c in (p0, p1, (p0[0], p1[1]), (p1[0], p0[1])):
            cv2.circle(view, c, 5, colour, -1)
    return view


def _camera_only_layout() -> Layout:
    from .layout import Rect
    whole = Rect(0, 0, 1, 1)
    return Layout("camera-view", whole, whole, whole)


def run_editor(frames: list[np.ndarray], layout: Layout, cfg: BlurConfig,
               title: str = "블러 영역") -> BlurConfig | None:
    """Tk window on the camera panel of `frames`; returns the edited config, or None when
    closed without saving.  (tkinter: in the standard library, no OpenCV GUI needed.)"""
    import base64
    import tkinter as tk

    cams = [crop(f, layout.camera) for f in frames]
    if not cams:
        raise ValueError("블러 영역을 조정할 프레임이 없습니다")
    scale = VIEW_W / cams[0].shape[1]
    cams = [cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for c in cams]
    h, w = cams[0].shape[:2]
    state = EditorState.from_config(cfg)
    cam_layout = _camera_only_layout()
    result: dict = {"cfg": None, "k": 0}

    root = tk.Tk()
    root.title(f"mai-blur - {title}")
    canvas = tk.Canvas(root, width=w, height=h, highlightthickness=0)
    canvas.pack()
    info = tk.Label(root, anchor="w", justify="left")
    info.pack(fill="x")

    def redraw() -> None:
        view = draw(cams[result["k"]], state, cam_layout)
        ok, png = cv2.imencode(".png", view)
        img = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        canvas.image = img                    # keep a reference (Tk would drop it)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=img)
        info.config(text=(
            f"프레임 {result['k'] + 1}/{len(cams)}   영역 {len(state.regions)}개   "
            f"자동 얼굴 검출 {'켬' if state.faces else '끔'} (f)\n"
            "빈 곳 드래그 = 새 영역, 영역 안 드래그 = 이동, 모서리 드래그 = 크기   "
            "←/→ 다른 장면   Del = 삭제   Enter = 저장   Esc = 취소"))

    def rel(e):
        return e.x / w, e.y / h

    def on_press(e):
        state.press(*rel(e))
        redraw()

    def on_drag(e):
        state.drag(*rel(e))
        redraw()

    def on_release(e):
        state.release(*rel(e))
        redraw()

    def step(d):
        result["k"] = (result["k"] + d) % len(cams)
        redraw()

    def save(_=None):
        result["cfg"] = state.config()
        root.destroy()

    def toggle_faces(_=None):
        state.faces = not state.faces
        redraw()

    def delete(_=None):
        state.delete_selected()
        redraw()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Left>", lambda e: step(-1))
    root.bind("<Right>", lambda e: step(1))
    root.bind("<Delete>", delete)
    root.bind("<BackSpace>", delete)
    root.bind("<Return>", save)
    root.bind("f", toggle_faces)
    root.bind("<Escape>", lambda e: root.destroy())
    redraw()
    root.mainloop()
    return result["cfg"]
