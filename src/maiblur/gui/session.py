"""GUI state and actions, independent of the window toolkit (tested directly).

Every public method returns plain JSON-able data for the web page.  Long work (analysis,
export) runs on a worker thread; the page polls `job()`.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .. import blur, cards, export, render, sources
from ..analyze import (FIELD_LABELS, Analysis, _sorted_fields, analyze, editable_fields,
                       field_value, free_path, is_pristine, load_analysis, save_analysis,
                       set_field, track_of)
from ..inputs import discover_inputs
from ..layout import BUILTIN, PANELS, Layout, Rect, crop, list_layouts, load_layout, save_layout
from ..rental import rental_stats, split_rentals

VIDEO_EXT = (".mp4", ".mkv", ".mov")
DEFAULT_PRESET = "기본"


@dataclass
class Job:
    kind: str = ""
    text: str = ""
    frac: float | None = None          # None = indeterminate
    running: bool = False
    error: str | None = None
    result: object = None
    cancelled: bool = False
    started: float = field(default_factory=time.monotonic)

    def view(self) -> dict:
        return {"kind": self.kind, "text": self.text, "frac": self.frac,
                "running": self.running, "error": self.error, "result": self.result,
                "cancelled": self.cancelled,
                "elapsed": round(time.monotonic() - self.started)}


def _fmt(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def _jpeg_uri(img, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


CANCELLED = "영상 만들기를 멈췄습니다. 다 만든 영상은 저장 폴더에 남아 있습니다."


class Session:
    def __init__(self, layout: str | None = None, songdb_loader=None):
        name = layout or self._settings().get("layout", BUILTIN)
        try:
            self.layout: Layout = load_layout(name)
        except (ValueError, OSError, KeyError, TypeError):     # deleted or broken: built-in
            self.layout = load_layout(BUILTIN)
        self.a: Analysis | None = None
        self.path: Path | None = None
        self.songdb = None
        self._songdb_loader = songdb_loader
        self.job_ = Job()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ layouts
    @staticmethod
    def _settings_path() -> Path:
        return blur.data_dir() / "settings.json"

    @classmethod
    def _settings(cls) -> dict:
        try:
            return json.loads(cls._settings_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @classmethod
    def _remember(cls, **kv) -> None:
        d = cls._settings() | kv
        path = cls._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    def layouts(self) -> dict:
        return {"ok": True, "layouts": list_layouts(), "current": self.layout.name}

    def set_layout(self, name: str) -> dict:
        try:
            self.layout = load_layout(name)
        except (ValueError, OSError, KeyError, TypeError) as e:
            return {"ok": False, "error": f"화면 배치를 불러오지 못했습니다: {e}"}
        self._remember(layout=self.layout.name)
        return self.layouts()

    def layout_frames(self, paths: list[str], n: int = 5) -> dict:
        """A few scenes of the first recording (to draw the panels on) + the current panels."""
        try:
            f = discover_inputs([Path(p) for p in paths])[0]
        except (ValueError, OSError, IndexError):
            return {"ok": False, "error": "녹화 파일을 먼저 넣어 주세요."}
        cap = cv2.VideoCapture(str(f.path))
        frames, aspect = [], 16 / 9
        try:
            for k in range(n):
                cap.set(cv2.CAP_PROP_POS_MSEC, f.duration_s * (0.15 + 0.7 * k / (n - 1)) * 1000)
                ok, img = cap.read()
                if not ok:
                    continue
                h, w = img.shape[:2]
                aspect = w / h
                frames.append(_jpeg_uri(cv2.resize(img, (1280, round(1280 * h / w)))))
        finally:
            cap.release()
        if not frames:
            return {"ok": False, "error": "녹화에서 장면을 읽지 못했습니다."}
        lay = self.layout
        return {"ok": True, "frames": frames, "aspect": aspect, "name": lay.name,
                "panels": {k: vars(getattr(lay, k)) for k in PANELS}}

    def layout_save(self, name: str, panels: dict) -> dict:
        try:
            rects = {k: Rect(*(float(panels[k][c]) for c in "xywh")) for k in PANELS}
            save_layout(name, rects["main"], rects["sub"], rects["camera"])
        except (KeyError, TypeError) as e:
            return {"ok": False, "error": f"화면 세 개를 모두 그려 주세요 ({e})"}
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        return self.set_layout(name.strip())

    # ------------------------------------------------------------------ jobs
    def job(self) -> dict:
        return self.job_.view()

    def cancel_export(self) -> dict:
        """Stop the running export: FFmpeg is stopped now (its half-made file deleted), and
        the next step sees the flag."""
        job = self.job_
        if not job.running or job.kind != "export":
            return {"ok": False, "error": "진행 중인 영상 만들기가 없습니다."}
        job.cancelled = True
        job.text = "멈추는 중…"
        render.cancel_all()
        return {"ok": True}

    def _run(self, kind: str, fn) -> dict:
        with self._lock:
            if self.job_.running:
                return {"ok": False, "error": "다른 작업이 진행 중입니다."}
            self.job_ = Job(kind=kind, text="준비 중…", running=True)
        job = self.job_

        def work():
            try:
                job.result = fn(job)
            except Exception as e:                       # shown on the page, never lost
                job.error = CANCELLED if job.cancelled else (f"{e}" or type(e).__name__)
                traceback.print_exc()
            finally:
                job.running = False
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def describe_inputs(paths: list[str]) -> dict:
        try:
            files = discover_inputs([Path(p) for p in paths])
        except (ValueError, OSError) as e:
            return {"ok": False, "error": f"입력 파일을 열 수 없습니다 - {e}", "files": []}
        return {"ok": True, "files": [{"name": f.path.name, "path": str(f.path),
                                       "start": f.start.strftime("%Y-%m-%d %H:%M"),
                                       "duration": _fmt(f.duration_s)} for f in files],
                "total": _fmt(sum(f.duration_s for f in files))}

    def start_analyze(self, paths: list[str]) -> dict:
        ps = [Path(p) for p in paths]
        if not ps:
            return {"ok": False, "error": "녹화 파일을 먼저 넣어 주세요."}

        def fn(job: Job):
            if self.songdb is None and self._songdb_loader is not None:
                job.text = "곡 목록 준비 중…"
                self.songdb = self._songdb_loader(lambda d, n: self._covers(job, d, n))

            def cb(stage: str, done: float, total: float) -> None:
                job.frac = (0.0 if stage == "classify" else 0.7) + \
                    (0.7 if stage == "classify" else 0.15) * (done / total if total else 1)
                if stage == "result":
                    job.frac = 0.85 + 0.15 * (done / total if total else 1)
                job.text = (f"화면 판별 {_fmt(done)} / {_fmt(total)}" if stage == "classify"
                            else ("곡 시작 화면 읽기" if stage == "intro" else "결과 화면 읽기")
                            + f" {int(done)}/{int(total)}")
            a = analyze(ps, self.layout, self.songdb, progress=cb)
            first = ps[0] if ps[0].is_dir() else ps[0].parent
            out = first / "analysis.json"
            if out.exists() and not is_pristine(out):
                out = free_path(out)
            save_analysis(a, out)
            self.a, self.path = a, out
            job.frac, job.text = 1.0, "분석 완료"
            return self.summary()
        return self._run("analyze", fn)

    @staticmethod
    def _covers(job: Job, done: int, n: int) -> None:
        job.text, job.frac = f"처음 실행: 앨범 아트 받는 중 {done}/{n}", done / n if n else None

    def open_analysis(self, path: str) -> dict:
        try:
            self.a, self.path = load_analysis(Path(path)), Path(path)
        except (OSError, ValueError) as e:
            return {"ok": False, "error": str(e)}
        note = None
        try:                                   # crops and blur need the layout it was read with
            self.layout = load_layout(self.a.layout)
        except (ValueError, OSError, KeyError, TypeError):
            note = f"이 분석의 화면 배치 '{self.a.layout}'이(가) 없어 '{self.layout.name}'로 봅니다."
        missing = [f.path.name for f in self.a.inputs if not Path(f.path).exists()]
        out = self.summary()
        out["missing"] = missing
        out["layout"], out["note"] = self.layout.name, note
        return out

    # ------------------------------------------------------------------ review
    def summary(self) -> dict:
        a = self.a
        if a is None:
            return {"ok": False, "error": "분석 결과가 없습니다."}
        songs = [r for g in a.games for r in g]
        play = sum(render.song_span(r)[1] - render.song_span(r)[0] for r in songs)
        return {"ok": True, "path": str(self.path), "games": len(a.games), "songs": len(songs),
                "doubtful": sum(len(r.doubtful) for r in songs),
                "doubtful_songs": sum(1 for r in songs if r.doubtful),
                "skipped": len(a.skipped), "minutes": round(play / 60),
                "rentals": self._rentals()}

    def _rentals(self) -> list[dict]:
        """Rentals with their typed-in start rating and the last rating read on screen."""
        return [{"name": r.name, "games": len(r.games), "songs": sum(map(len, r.games)),
                 "start_rating": self.a.start_rating.get(r.name),
                 "last_rating": rental_stats(r, None).rating}
                for r in split_rentals(self.a)]

    def _rec_view(self, gi: int, si: int) -> dict:
        r = self.a.games[gi][si]
        chart, colour = cards.chart_text(r)
        res = r.result
        return {"gi": gi, "si": si, "track": track_of(r), "title": r.title or "곡명 미상",
                "chart": chart, "colour": colour,
                "achievement": None if res is None else f"{res.achievement:.4f}%",
                "rank": None if res is None or res.rank is None else str(res.rank),
                "when": (self.a.wall(render.song_span(r)[0]).strftime("%H:%M")
                         if self.a.wall(0) else ""),
                "doubtful": [{"name": f, "label": FIELD_LABELS.get(f, f),
                              "value": field_value(r, f)} for f in _sorted_fields(r.doubtful)],
                "fields": [{"name": f, "label": FIELD_LABELS.get(f, f)}
                           for f in editable_fields(r)]}

    def records(self) -> list[dict]:
        if self.a is None:
            return []
        return [{"game": gi + 1, "when": (self.a.wall(render.song_span(g[0])[0]).strftime(
                    "%Y-%m-%d %H:%M") if g and self.a.wall(0) else ""),
                 "songs": [self._rec_view(gi, si) for si in range(len(g))]}
                for gi, g in enumerate(self.a.games)]

    def get_value(self, gi: int, si: int, name: str) -> str:
        return field_value(self.a.games[gi][si], name)

    def set_value(self, gi: int, si: int, name: str, raw: str) -> dict:
        r = self.a.games[gi][si]
        if raw.strip() != field_value(r, name):
            try:
                set_field(r, name, raw, self.songdb)
            except ValueError as e:
                return {"ok": False, "error": str(e)}
        return self._confirmed(gi, si, name)

    def keep_value(self, gi: int, si: int, name: str) -> dict:
        """The read value is right: just clear the doubt."""
        return self._confirmed(gi, si, name)

    def _confirmed(self, gi: int, si: int, name: str) -> dict:
        """Like the terminal review: a field the user has looked at is no longer doubtful."""
        r = self.a.games[gi][si]
        r.doubtful.discard(name)
        r.edited = True
        save_analysis(self.a, self.path)
        return {"ok": True, "record": self._rec_view(gi, si), "summary": self.summary()}

    # ------------------------------------------------------------------ blur
    def blur_init(self, n: int = 8) -> dict:
        if self.a is None:
            return {"ok": False, "error": "분석 결과가 없습니다."}
        have = DEFAULT_PRESET in blur.list_presets()
        cfg = blur.load_preset(DEFAULT_PRESET) if have else blur.BlurConfig([])
        frames = export.editor_frames(self.a, n)
        if not frames:
            return {"ok": False, "error": "녹화에서 플레이 화면을 읽지 못했습니다."}
        cams = [crop(f, self.layout.camera) for f in frames]
        h, w = cams[0].shape[:2]
        return {"ok": True, "have_preset": have,
                "regions": [vars(r) for r in cfg.regions], "aspect": w / h,
                "frames": [_jpeg_uri(c) for c in cams]}

    def record_frames(self, gi: int, si: int, names: list[str] | None = None) -> dict:
        """For each field (default: the doubtful ones) the part of the recording it was
        read from - the right screen (main / side), only the box around the value."""
        from .. import analyze as an
        rec = self.a.games[gi][si]
        seg = rec.segment
        names = list(names) if names else _sorted_fields(rec.doubtful)
        src = an.FrameSource(self.a.inputs)
        cache: dict[str, list] = {}

        from ..screens import ScreenClassifier
        clf = ScreenClassifier(self.layout)

        def frames_of(screen: str) -> list:
            if screen not in cache:
                fr = [f for f in (src.get(t) for t in sources.frame_times(seg, screen))
                      if f is not None]
                # the segment's edges can hold the next screen already
                on = [f for f in fr if sources.shows(clf, f, screen)]
                cache[screen] = on or fr
            return cache[screen]
        out = []
        try:
            for name in names:
                img, label = None, FIELD_LABELS.get(name, name)
                srcs = sources.sources_for(name)
                for screen, keys in srcs:
                    if any(k not in self.layout.regions for k in keys):
                        continue                        # an older saved layout
                    fr = frames_of(screen)
                    if fr:
                        img, sharp = sources.best_crop(fr, self.layout, screen, keys)
                        if sharp >= sources.EMPTY:
                            break
                        img = None                      # not on screen: try the next source
                if img is None:                         # the whole screen instead
                    fr = frames_of("result")
                    if not fr:
                        continue
                    img = crop(fr[-1], self.layout.main)
                    label = f"{label} · 녹화에 안 보여 결과 화면 전체" if srcs else "결과 화면"
                out.append({"name": name, "label": label, "src": _jpeg_uri(img)})
        except (ValueError, OSError):
            return {"ok": False, "error": "녹화 파일을 열 수 없습니다. 파일이 옮겨졌는지 확인하세요."}
        finally:
            src.close()
        if not out:
            return {"ok": False, "error": "녹화에서 이 곡의 화면을 읽지 못했습니다."}
        return {"ok": True, "frames": out}

    @staticmethod
    def blur_save(regions: list[dict]) -> dict:
        """Fixed regions only: face detection fired on hands and the game screen far more
        often than on faces with this camera angle, so it is not used."""
        try:
            raw = [blur.BlurRegion(float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"]),
                                   r.get("shape", "rect"), r.get("points"))
                   for r in regions]
        except (KeyError, TypeError, ValueError) as e:
            return {"ok": False, "error": f"영역 값이 잘못되었습니다: {e}"}
        regs = [r.clamped() for r in raw if r.w > 0.01 and r.h > 0.01]     # stray clicks
        if not regs:
            return {"ok": False, "error": "블러 영역을 하나 이상 그려 주세요."}
        path = blur.save_preset(DEFAULT_PRESET, blur.BlurConfig(regs))
        return {"ok": True, "path": str(path), "count": len(regs)}

    # ------------------------------------------------------------------ export
    def export_info(self) -> dict:
        ff = render.find_ffmpeg()
        out = (self.path.parent / "output") if self.path else None
        return {"ffmpeg": None if ff is None else str(ff), "out": str(out) if out else "",
                "preset": DEFAULT_PRESET in blur.list_presets(),
                "doubtful": self.summary().get("doubtful", 0)}

    def set_start_rating(self, name: str, raw: str) -> dict:
        """The rating before the rental (typed in); empty clears it."""
        if self.a is None or name not in {r.name for r in split_rentals(self.a)}:
            return {"ok": False, "error": f"없는 대여입니다: {name}"}
        raw = (raw or "").strip()
        if not raw:
            self.a.start_rating.pop(name, None)
        else:
            if not raw.isdigit() or not 1000 <= int(raw) <= 17999:
                return {"ok": False, "error": "레이팅은 1000~17999 사이 숫자로 적어 주세요."}
            self.a.start_rating[name] = int(raw)
        save_analysis(self.a, self.path)
        return {"ok": True, "start_rating": self.a.start_rating.get(name)}

    def start_export(self, modes: list[str] | str, out_dir: str) -> dict:
        if not modes:
            return {"ok": False, "error": "곡별 · 게임 단위 · 대여 전체 중 하나 이상 고르세요."}
        try:
            modes = export.parse_modes(modes)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        ff = render.find_ffmpeg()
        if ff is None:
            return {"ok": False, "error": "FFmpeg가 없습니다. 'winget install Gyan.FFmpeg'로 "
                                          "설치한 뒤 다시 시도하세요."}
        if DEFAULT_PRESET not in blur.list_presets():
            return {"ok": False, "error": "블러 영역을 먼저 저장해 주세요."}
        cfg = blur.load_preset(DEFAULT_PRESET)
        if not cfg.regions:
            return {"ok": False, "error": "블러 영역이 없어 얼굴이 그대로 나옵니다."}
        def fn(job: Job):
            def say(s: str):
                if job.cancelled:
                    raise RuntimeError(CANCELLED)
                job.text = s

            def frac(f: float):
                if job.cancelled:
                    raise RuntimeError(CANCELLED)
                job.frac = min(0.99, max(job.frac or 0.0, f))
            job.frac = 0.0
            files = export.export(self.a, self.layout, cfg, Path(out_dir), modes, ff, say,
                                  frac)
            if job.cancelled:
                raise RuntimeError(CANCELLED)
            job.frac, job.text = 1.0, "완료"
            return [{"name": f.name, "path": str(f), "size": f.stat().st_size} for f in files]
        return self._run("export", fn)

    @staticmethod
    def open_path(path: str) -> dict:
        p = Path(path)
        if not p.exists():
            return {"ok": False, "error": f"없는 경로입니다: {path}"}
        os.startfile(str(p))                                       # noqa: S606 (local file)
        return {"ok": True}
