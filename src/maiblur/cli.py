"""Command line: ``python -m maiblur analyze <files or folder>... [--layout woorigame2]
[--out analysis.json] [--no-prompt] [--refresh-songs]``.

After the analysis the table is printed, then - when stdin is a terminal and --no-prompt is
not given - every doubtful field is asked one by one (Enter keeps the read value), and then
"틀린 값이 있으면 수정하시겠어요? [y/N]" offers to change any field of any song.  Values
still doubtful are marked "?" in the table and listed in the JSON's "doubtful".  The JSON is
saved before the prompts and again after them (also on Ctrl-C); it may be edited by hand.

``python -m maiblur render analysis.json [--mode song|game|both] [--preset 이름]
[--edit-blur] [--out 폴더] [--force]`` makes the blurred videos (see export.py).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import TextIO

import cv2

from .analyze import (FIELD_LABELS, Analysis, _sorted_fields, analyze, editable_fields,
                      field_value, format_table, free_path, is_pristine, save_analysis,
                      set_field, song_label)
from .inputs import discover_inputs
from .layout import load_layout
from .songdb import COVER_DIR, SongDB


def builtin_layouts() -> list[str]:
    return sorted(p.name[:-5] for p in (resources.files("maiblur") / "layouts").iterdir()
                  if p.name.endswith(".json"))


def cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "maiblur" / "cache"


class _Line:
    """A self-overwriting progress line (plain lines when not a terminal)."""

    def __init__(self, out: TextIO):
        self.out = out
        self.tty = hasattr(out, "isatty") and out.isatty()
        self._last = 0.0

    def show(self, text: str, final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - self._last < 0.5:
            return
        self._last = now
        if self.tty:
            self.out.write("\r" + text + " " * 8 + ("\n" if final else ""))
        elif final:
            self.out.write(text + "\n")
        self.out.flush()


def load_songdb(out: TextIO, refresh: bool = False) -> SongDB:
    """Song list from the cache (refreshed when old); on the first run every album cover is
    downloaded once (~116 MB) with a progress line."""
    cdir = cache_dir()
    db = SongDB.load(cdir, refresh=refresh)
    if db.status == "empty-offline":
        return db
    covers = cdir / COVER_DIR
    if not covers.is_dir() or not any(covers.iterdir()):
        line = _Line(out)
        out.write("처음 실행: 앨범 아트를 한 번 받아 둡니다 (약 116 MB)\n")
        ready = db.prefetch_all(lambda d, n: line.show(f"앨범 아트 받는 중… {d}/{n}"))
        line.show(f"앨범 아트 {ready}개 준비됨", final=True)
    return db


class _Eof(Exception):
    pass


def _prompt_value(rec, name: str, ask: Callable[[str], str], out: TextIO, songdb) -> bool:
    """Ask one field until a valid value or Enter.  True when a typed value was applied,
    False for Enter (value kept); _Eof at end of input."""
    label = FIELD_LABELS.get(name, name)
    hint = ""
    if name == "title":
        for k, (_, title, score) in enumerate(rec.alternatives, 1):
            out.write(f"  {k}) {title}  ({score:.2f})\n")
        hint = "번호를 고르거나 곡명을 입력, " if rec.alternatives else "곡명을 입력, "
    elif name == "prev_achievement":
        hint = "첫 플레이는 0, "
    elif name == "combo":
        hint = "FC/FC+/AP/AP+/-, "
    elif name == "difficulty":
        hint = "BASIC/ADVANCED/EXPERT/MASTER/REMASTER/UTAGE, "
    elif name == "chart_type":
        hint = "STD/DX, "
    default = field_value(rec, name)
    while True:
        try:
            raw = ask(f"  {label} [{default}] ({hint}Enter=그대로): ")
        except EOFError:
            raise _Eof from None
        if not raw.strip():
            return False
        try:
            set_field(rec, name, raw, songdb)
            return True
        except ValueError as e:
            out.write(f"  잘못된 값: {e}\n")


def review(a: Analysis, ask: Callable[[str], str], out: TextIO, songdb=None) -> int:
    """Ask the user about every doubtful field, one at a time.  Enter keeps the shown
    value; a typed value is validated and applied (a newly chosen song brings its cover
    from `songdb`).  Either way the field is no longer doubtful and the record is marked
    edited.  Returns the number of fields asked; stops quietly at EOF (the remaining fields
    stay doubtful)."""
    asked = 0
    for game in a.games:
        for rec in game:
            for name in _sorted_fields(rec.doubtful):
                label = FIELD_LABELS.get(name, name)
                out.write(f"\n[{song_label(a, rec)}] {label} - 읽은 값이 확실하지 않습니다\n")
                asked += 1
                try:
                    _prompt_value(rec, name, ask, out, songdb)
                except _Eof:
                    out.write("\n")
                    return asked
                rec.doubtful.discard(name)
                rec.edited = True
    return asked


_YES = ("y", "yes", "ㅛ", "예", "네")


def _resolve_field(rec, raw: str) -> str | None:
    """A field typed as its number in editable_fields (judgement cells excluded), its name
    ("achievement", "tap.miss", "judgements.tap.miss") or its Korean label."""
    names = editable_fields(rec)
    main = [n for n in names if not n.startswith("judgements.")]
    raw = raw.strip()
    if raw.isdigit():
        k = int(raw)
        return main[k - 1] if 1 <= k <= len(main) else None
    key = raw.lower()
    for n in names:
        if key in (n, n.removeprefix("judgements.")) or raw == FIELD_LABELS.get(n):
            return n
    return None


def edit_values(a: Analysis, ask: Callable[[str], str], out: TextIO, songdb=None) -> int:
    """The spec's "틀린 값이 있으면 수정하시겠어요? [y/N]" step: on y, repeatedly a song number,
    a field and its new value, until Enter at the song prompt.  A changed field is no longer
    doubtful and its record is marked edited.  Returns the number of changed fields; stops
    quietly at EOF."""
    recs = [(gi, rec) for gi, game in enumerate(a.games, 1) for rec in game]
    if not recs:
        return 0
    changed = 0
    try:
        try:
            if ask("\n틀린 값이 있으면 수정하시겠어요? [y/N] ").strip().lower() not in _YES:
                return 0
        except EOFError:
            raise _Eof from None
        while True:
            out.write("\n")
            for k, (gi, rec) in enumerate(recs, 1):
                out.write(f"  {k}) 게임 {gi} · {song_label(a, rec)}\n")
            try:
                raw = ask(f"곡 번호 (1~{len(recs)}, Enter=끝): ").strip()
            except EOFError:
                raise _Eof from None
            if not raw:
                return changed
            if not raw.isdigit() or not 1 <= int(raw) <= len(recs):
                out.write(f"  잘못된 번호: {raw}\n")
                continue
            rec = recs[int(raw) - 1][1]
            main = [n for n in editable_fields(rec) if not n.startswith("judgements.")]
            out.write("  " + "  ".join(f"{k}) {FIELD_LABELS[n]} [{field_value(rec, n)}]"
                                       for k, n in enumerate(main, 1)) + "\n")
            out.write("  판정 칸은 tap.great 처럼 입력 (tap/hold/slide/touch/break . "
                      "critical/perfect/great/good/miss)\n")
            while True:
                try:
                    raw = ask("항목 번호 또는 이름 (Enter=곡 다시 고르기): ").strip()
                except EOFError:
                    raise _Eof from None
                if not raw:
                    break
                name = _resolve_field(rec, raw)
                if name is None:
                    out.write(f"  알 수 없는 항목: {raw}\n")
                    continue
                if _prompt_value(rec, name, ask, out, songdb):
                    rec.doubtful.discard(name)
                    rec.edited = True
                    changed += 1
                break
    except _Eof:
        out.write("\n")
        return changed


def _progress(line: _Line) -> Callable[[str, float, float], None]:
    def fmt(s: float) -> str:
        return f"{int(s) // 60}:{int(s) % 60:02d}"

    def cb(stage: str, done: float, total: float) -> None:
        if stage == "classify":
            line.show(f"분석 중… 화면 판별 {fmt(done)} / {fmt(total)}", final=done >= total)
        else:
            what = "곡 시작 화면 읽기" if stage == "intro" else "결과 화면 읽기"
            line.show(f"분석 중… {what} {int(done)}/{int(total)}", final=done >= total)
    return cb


def _analyze_cmd(args, stdin: TextIO, out: TextIO) -> int:
    paths = [Path(p) for p in args.paths]
    try:
        files = discover_inputs(paths)
    except (ValueError, OSError) as e:
        out.write(f"오류: 입력 파일을 열 수 없습니다 - {e}\n")
        return 2
    if not files:
        out.write("오류: 분석할 녹화 파일(.mp4 .mkv .mov)이 없습니다: "
                  + ", ".join(str(p) for p in paths) + "\n")
        return 2
    try:
        layout = load_layout(args.layout)
    except (OSError, ValueError, KeyError, TypeError) as e:
        out.write(f"오류: 화면 구성 '{args.layout}'을(를) 불러올 수 없습니다 "
                  f"(기본 제공: {', '.join(builtin_layouts())}, 또는 .json 경로) - {e}\n")
        return 2
    try:
        db = load_songdb(out, args.refresh_songs)
        if db.status == "empty-offline":
            out.write("곡 목록을 받을 수 없어(오프라인, 캐시 없음) 곡명 없이 분석합니다.\n")
        elif db.status == "stale-cache":
            out.write("곡 목록을 새로 받지 못해 저장된 목록을 씁니다.\n")
        t0 = time.perf_counter()
        a = analyze(paths, layout, db, progress=_progress(_Line(out)))
    except KeyboardInterrupt:
        out.write("\n중단했습니다. 분석 결과는 저장하지 않았습니다.\n")
        return 130
    except (ValueError, OSError, cv2.error) as e:
        out.write(f"\n오류: 분석 중 녹화 파일을 읽지 못했습니다 - {e}\n")
        return 1
    out.write(f"분석 완료 ({time.perf_counter() - t0:.0f}초)\n\n감지 결과\n")
    out.write(format_table(a) + "\n")

    # never silently replace an analysis the user has edited (by hand or at the prompts)
    out_path = Path(args.out)
    if out_path.exists() and not is_pristine(out_path):
        new_path = free_path(out_path)
        out.write(f"\n{out_path}에는 수정한 내용이 있어 덮어쓰지 않고 {new_path}에 저장합니다.\n")
        out_path = new_path
    save_analysis(a, out_path)           # saved before any prompt: Ctrl-C loses nothing

    n_doubt = sum(len(r.doubtful) for g in a.games for r in g)
    tty = hasattr(stdin, "isatty") and stdin.isatty()
    if not args.no_prompt and tty and a.games:
        def ask(prompt: str) -> str:
            out.write(prompt)
            out.flush()
            line = stdin.readline()
            if not line:
                raise EOFError
            return line.rstrip("\r\n")
        changed = 0
        try:
            if n_doubt:
                out.write(f"\n확실하지 않은 값 {n_doubt}개를 확인합니다. (저장됨: {out_path})\n")
                changed += review(a, ask, out, db)
            changed += edit_values(a, ask, out, db)
        except KeyboardInterrupt:
            save_analysis(a, out_path)
            out.write(f"\n중단했습니다. 지금까지 입력한 값까지 {out_path}에 저장했습니다.\n")
            return 130
        if changed:
            out.write("\n수정 반영 결과\n" + format_table(a) + "\n")
            save_analysis(a, out_path)
    elif n_doubt:
        why = ("--no-prompt" if args.no_prompt
               else "터미널이 아니라 묻지 않음 — --no-prompt 결과로 저장")
        out.write(f"\n확실하지 않은 값 {n_doubt}개는 '?'로 표시하고 JSON의 \"doubtful\"에 "
                  f"남겼습니다 ({why}).\n")
    out.write(f"저장: {out_path} (틀린 값은 이 JSON 파일을 텍스트 편집기로 직접 고쳐도 됩니다)\n")
    return 0


DEFAULT_PRESET = "기본"


def _blur_config(args, a, layout, detector, out: TextIO):
    """--preset, else the saved default, else face suggestions; --edit-blur (or no preset
    yet) opens the region window.  None = the user cancelled."""
    from . import blur, blur_editor, export
    name = (args.preset or DEFAULT_PRESET).strip()
    have = name.casefold() in {n.casefold() for n in blur.list_presets()}
    if args.preset and not have:
        raise ValueError(f"블러 프리셋 '{name}'이(가) 없습니다 "
                         f"(있는 것: {', '.join(blur.list_presets()) or '없음'})")
    if have:
        cfg = blur.load_preset(name)
        if not args.edit_blur:
            return cfg
    else:
        regions = []
        if detector is not None:
            out.write("처음 사용: 카메라 화면에서 얼굴 위치를 찾아 블러 영역을 제안합니다.\n")
            regions = export.suggest(a, detector, layout, _say(out))
        cfg = blur.BlurConfig(regions)
    frames = export.editor_frames(a)
    if not frames:
        raise ValueError("블러 영역을 정할 플레이 화면을 녹화에서 읽지 못했습니다")
    out.write("블러 영역 창: 드래그로 추가/이동, Delete 삭제, f 얼굴 자동 블러 켜기/끄기, "
              "Enter 저장, Esc 취소\n")
    cfg = blur_editor.run_editor(frames, layout, cfg, f"블러 영역 - {name}")
    if cfg is not None and not cfg.regions:
        out.write("블러 영역이 하나도 없어 저장하지 않았습니다 (얼굴 자동 인식만으로는 "
                  "옆얼굴·안경을 놓칩니다).\n")
        return None
    if cfg is not None:
        out.write(f"블러 프리셋 저장: {blur.save_preset(name, cfg)}\n")
    return cfg


def _say(out: TextIO) -> Callable[[str], None]:
    line = _Line(out)
    return lambda s: line.show(s, final=not s.startswith("얼굴 찾는 중"))


def _render_cmd(args, out: TextIO) -> int:
    from . import export, render
    from .analyze import AnalysisFormatError, load_analysis
    from .faces import FaceDetector, model_path
    ffmpeg = render.find_ffmpeg()
    if ffmpeg is None:
        out.write("오류: FFmpeg가 없습니다. 'winget install Gyan.FFmpeg'로 설치한 뒤 "
                  "다시 실행하세요.\n")
        return 2
    try:
        a = load_analysis(Path(args.analysis))
        layout = load_layout(args.layout)
    except (OSError, ValueError, KeyError, TypeError, AnalysisFormatError) as e:
        out.write(f"오류: {e}\n")
        return 2
    if not a.games:
        out.write("내보낼 곡이 없습니다.\n")
        return 1
    missing = [str(f.path) for f in a.inputs if not Path(f.path).exists()]
    if missing:
        out.write("오류: 녹화 파일이 없습니다: " + ", ".join(missing) + "\n")
        return 2
    doubt = export.doubtful_records(a)
    if doubt and not args.force:
        out.write(f"확실하지 않은 값이 남은 곡이 {len(doubt)}개 있습니다. "
                  f"'mai-blur analyze'로 확인하거나 JSON을 고친 뒤 다시 실행하세요 "
                  f"(그대로 내보내려면 --force).\n")
        for gi, r in doubt:
            out.write(f"  게임 {gi}: {export.song_label(r)} - "
                      f"{', '.join(FIELD_LABELS.get(f, f) for f in _sorted_fields(r.doubtful))}\n")
        return 1
    model = model_path()
    detector = FaceDetector(model) if model is not None else None
    if detector is None:
        out.write("얼굴 인식 모델을 받지 못해 고정 블러 영역만 씁니다.\n")
    try:
        cfg = _blur_config(args, a, layout, detector, out)
        if cfg is None:
            out.write("블러 영역을 저장하지 않아 내보내기를 취소했습니다.\n")
            return 1
        if not cfg.regions and (not cfg.faces or detector is None):
            out.write("오류: 블러 영역이 없고 얼굴 자동 블러도 쓸 수 없어 얼굴이 그대로 "
                      "나옵니다. --edit-blur로 영역을 정하세요.\n")
            return 1
        t0 = time.perf_counter()
        files = export.export(a, layout, cfg, Path(args.out), args.mode, ffmpeg,
                              detector if cfg.faces else None, _say(out))
    except KeyboardInterrupt:
        out.write("\n중단했습니다.\n")
        return 130
    except (ValueError, OSError, RuntimeError, cv2.error) as e:
        out.write(f"\n오류: {e}\n")
        return 1
    out.write(f"\n완료 ({time.perf_counter() - t0:.0f}초)\n")
    for f in files:
        out.write(f"  {f}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="maiblur", description="maimai 플레이 녹화 분석")
    sub = p.add_subparsers(dest="command", required=True)
    an = sub.add_parser("analyze", help="녹화를 분석해 곡별 기록을 JSON으로 저장")
    an.add_argument("paths", nargs="+", help="녹화 파일 또는 폴더")
    an.add_argument("--layout", default="woorigame2", help="화면 구성 (기본 woorigame2)")
    an.add_argument("--out", default="analysis.json", help="결과 JSON 경로")
    an.add_argument("--no-prompt", action="store_true",
                    help="확실하지 않은 값을 묻지 않고 '?'로 표시만 함")
    an.add_argument("--refresh-songs", action="store_true", help="곡 목록을 새로 받기")
    sub.add_parser("gui", help="창 프로그램 열기 (pip install -e .[gui])")
    rn = sub.add_parser("render", help="분석 결과로 블러 처리한 곡별/게임별 영상 만들기")
    rn.add_argument("analysis", help="analyze가 만든 JSON")
    rn.add_argument("--mode", choices=("song", "game", "both"), default="both",
                    help="song: 곡마다 한 파일, game: 게임마다 한 파일 (기본 both)")
    rn.add_argument("--preset", help=f"블러 프리셋 이름 (기본 '{DEFAULT_PRESET}')")
    rn.add_argument("--edit-blur", action="store_true", help="블러 영역 창을 다시 열기")
    rn.add_argument("--out", default="output", help="영상 저장 폴더 (기본 output)")
    rn.add_argument("--layout", default="woorigame2", help="화면 구성 (기본 woorigame2)")
    rn.add_argument("--force", action="store_true",
                    help="확실하지 않은 값이 있어도 내보내기")
    return p


def main(argv: list[str] | None = None, stdin: TextIO | None = None,
         stdout: TextIO | None = None) -> int:
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return _analyze_cmd(args, stdin, stdout)
    if args.command == "render":
        return _render_cmd(args, stdout)
    if args.command == "gui":
        from .gui.app import main as gui_main
        return gui_main()
    return 2


def entry() -> None:
    """Console entry point (``mai-blur`` and ``python -m maiblur``)."""
    # redirected output defaults to the ANSI code page, which lacks many Japanese titles
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
