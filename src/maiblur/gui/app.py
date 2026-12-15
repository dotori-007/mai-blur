"""Desktop window: ``mai-blur gui`` (or ``mai-blur-gui``).

pywebview shows web/index.html in a native window using the Edge (WebView2) runtime that
ships with Windows; the page calls `Api` methods through ``window.pywebview.api``.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .session import VIDEO_EXT, Session

WEB = Path(__file__).with_name("web")


def _load_songdb(progress):
    from ..cli import cache_dir
    from ..songdb import COVER_DIR, SongDB
    cdir = cache_dir()
    db = SongDB.load(cdir)
    if db.status != "empty-offline":
        covers = cdir / COVER_DIR
        if not covers.is_dir() or not any(covers.iterdir()):
            db.prefetch_all(progress)
    return db


class Api:
    """Methods the page may call.  Kept thin: the logic lives in Session."""

    def __init__(self):
        self._s = Session(songdb_loader=_load_songdb)
        self._window = None

    # dialogs (need the window)
    def pick_files(self):
        import webview
        kinds = ("녹화 파일 (" + ";".join(f"*{e}" for e in VIDEO_EXT) + ")",)
        got = self._window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=True,
                                              file_types=kinds)
        return list(got or [])

    def pick_folder(self):
        import webview
        got = self._window.create_file_dialog(webview.FOLDER_DIALOG)
        return got[0] if got else None

    def pick_analysis(self):
        import webview
        got = self._window.create_file_dialog(webview.OPEN_DIALOG,
                                              file_types=("분석 결과 (*.json)",))
        return got[0] if got else None

    # everything else goes straight to the session
    def describe_inputs(self, paths): return self._s.describe_inputs(paths)
    def start_analyze(self, paths): return self._s.start_analyze(paths)
    def layouts(self): return self._s.layouts()
    def set_layout(self, name): return self._s.set_layout(name)
    def layout_frames(self, paths): return self._s.layout_frames(paths)
    def layout_save(self, name, panels): return self._s.layout_save(name, panels)
    def open_analysis(self, path): return self._s.open_analysis(path)
    def job(self): return self._s.job()
    def summary(self): return self._s.summary()
    def records(self): return self._s.records()
    def get_value(self, gi, si, name): return self._s.get_value(gi, si, name)
    def set_value(self, gi, si, name, raw): return self._s.set_value(gi, si, name, raw)
    def keep_value(self, gi, si, name): return self._s.keep_value(gi, si, name)
    def record_frames(self, gi, si, names=None): return self._s.record_frames(gi, si, names)
    def blur_init(self): return self._s.blur_init()
    def blur_save(self, regions): return self._s.blur_save(regions)
    def export_info(self): return self._s.export_info()
    def start_export(self, mode, out_dir): return self._s.start_export(mode, out_dir)
    def cancel_export(self): return self._s.cancel_export()
    def open_path(self, path): return self._s.open_path(path)


def main(debug: bool = False) -> int:
    try:
        import webview
    except ImportError:
        print("GUI에는 pywebview가 필요합니다:  pip install -e .[gui]", file=sys.stderr)
        return 2
    api = Api()
    api._window = webview.create_window("mai-blur", str(WEB / "index.html"), js_api=api,
                                        width=1320, height=900, min_size=(1100, 760),
                                        background_color="#F5F5F7")
    api._window.events.closing += lambda: _on_closing(api)
    webview.start(_bind_drop, api._window, debug=debug)
    return 0


def _on_closing(api: Api) -> bool:
    """Closing mid-job: ask first, then stop FFmpeg so no orphan keeps running."""
    from .. import render
    if not api._s.job().get("running"):
        return True
    if not api._window.create_confirmation_dialog(
            "작업 중", "아직 작업 중입니다. 중단하고 닫을까요?\n만들던 영상은 지워집니다."):
        return False
    render.cancel_all()
    return True


def _bind_drop(window) -> None:
    """Dropped files: the page cannot see full paths, pywebview can (pywebviewFullPath)."""
    import json

    from webview.dom import DOMEventHandler

    def on_drop(e):
        files = e.get("dataTransfer", {}).get("files", [])
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        if paths:
            window.evaluate_js(f"App.addPaths({json.dumps(paths)})")
    window.events.loaded.wait()
    window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)


def entry() -> None:
    sys.exit(main("--debug" in sys.argv))
