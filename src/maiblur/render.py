"""Cut plan and FFmpeg rendering: per-song and per-game videos with the face blur, the
result cards and the game summary, plus YouTube chapter text.

Python decides what goes where (clips, blur boxes, face intervals); one FFmpeg run per
output file does the decoding, blurring, compositing and encoding.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .blur import BlurConfig, BlurRegion, region_mask, region_px
from .faces import FaceTrack
from .inputs import InputFile
from .layout import Layout
from .records import SongRecord

CARD_S = 5.0          # result card after each song (with its slide in and out)
IN_S = 0.7            # blur in + card slides up
OUT_S = 0.6           # card slides down ...
CLEAR_S = 0.7         # ... and the blur clears onto the next screen
T_OUT = CARD_S - 1.1  # when the card starts to leave
SLIDE_S = 0.8         # card slides left as the summary comes in
CUT_AT = 2.2          # behind the card: jump to just before the next song
END_FADE_S = 0.8      # the game video fades to black at its end
SUMMARY_S = 5.0       # game summary at the end of a game video
LEAD_S = 0.5          # kept before the intro
RESULT_HOLD_S = 2.0   # result screen (score and rank in) before the card takes over
AUDIO_FMT = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
SCRIM = "0x140A1E@0.66"   # dim over the playing video behind a card (cards.BASE_CSS .scrim)
BACKDROP = "0x2A1A33"     # behind a card when there is no video left
FPS = 30
SIZE = (1920, 1080)
ENCODERS = ("h264_nvenc", "h264_qsv", "h264_amf")
QUALITY = {"h264_nvenc": ["-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"],
           "h264_qsv": ["-global_quality", "21"],
           "h264_amf": ["-rc", "cqp", "-qp_i", "21", "-qp_p", "21"],
           "libx264": ["-preset", "veryfast", "-crf", "20"]}


@dataclass
class VideoClip:
    path: Path
    start: float          # seconds in the file
    end: float
    t_global: float       # global time of `start` (for face intervals)


@dataclass
class StillClip:
    png: Path
    duration: float


@dataclass
class CardClip:
    """The result card over the recording that keeps playing: the blur comes in, the card
    slides up and holds, then slides down and the blur clears - or, with `summary`, slides
    left as the summary comes in from the right.  With two background parts the cut between
    them hides under the card, and the second runs straight into the next song."""
    png: Path
    video: list[VideoClip]
    duration: float
    summary: Path | None = None


Clip = VideoClip | StillClip | CardClip


@dataclass
class Chapter:
    start: float
    label: str


@dataclass
class OutputPlan:
    clips: list[Clip]
    chapters: list[Chapter] = field(default_factory=list)


def song_span(rec: SongRecord) -> tuple[float, float]:
    seg = rec.segment
    start = seg.intro_start if seg.intro_start is not None else seg.play_start
    if seg.result_start is not None:
        return max(0.0, start - LEAD_S), seg.result_start + RESULT_HOLD_S
    return max(0.0, start - LEAD_S), seg.result_end + LEAD_S


def video_clips(inputs: list[InputFile], a: float, b: float) -> list[VideoClip]:
    """Global span [a, b] -> one clip per recording file it touches (a song cut by a file
    change plays on from the next file)."""
    out = []
    for f in sorted(inputs, key=lambda f: f.offset_s):
        lo, hi = max(a, f.offset_s), min(b, f.offset_s + f.duration_s)
        if hi - lo > 0.05:
            out.append(VideoClip(f.path, lo - f.offset_s, hi - f.offset_s, lo))
    return out


def plan_song(rec: SongRecord, inputs: list[InputFile], card: Path | None,
              next_start: float | None = None, summary: Path | None = None) -> OutputPlan:
    """next_start: where the next song's clip begins (the card's background leads into it);
    summary: the game summary slides in after this card (last song of a game video)."""
    a, b = song_span(rec)
    clips: list[Clip] = list(video_clips(inputs, a, b))
    if card is None:
        return OutputPlan(clips)
    dur = CARD_S if summary is None else T_OUT + SLIDE_S + SUMMARY_S
    after = video_clips(inputs, b, b + dur)
    if not after or after[0].t_global > b + 0.05 or clip_len(after[0]) < 0.5:  # recording ends
        clips.append(StillClip(card, CARD_S))
        if summary is not None:
            clips.append(StillClip(summary, SUMMARY_S))
        return OutputPlan(clips)
    first, bg = after[0], [after[0]]
    if summary is None and next_start is not None:
        tail = dur - CUT_AT
        nxt = video_clips(inputs, next_start - tail, next_start)
        if (len(nxt) == 1 and clip_len(nxt[0]) >= tail - 0.05 and clip_len(first) >= CUT_AT
                and next_start - tail >= b + CUT_AT):
            bg = [VideoClip(first.path, first.start, first.start + CUT_AT, first.t_global),
                  nxt[0]]
    clips.append(CardClip(card, bg, dur, summary))
    return OutputPlan(clips)


def clip_len(c: Clip) -> float:
    if isinstance(c, CardClip):
        return c.duration
    return c.end - c.start if isinstance(c, VideoClip) else c.duration


def plan_len(plan: OutputPlan) -> float:
    return sum(clip_len(c) for c in plan.clips)


def plan_game(recs: list[SongRecord], inputs: list[InputFile], cards: list[Path | None],
              summary: Path | None, labels: list[str]) -> OutputPlan:
    clips: list[Clip] = []
    chapters: list[Chapter] = []
    t = 0.0
    shown = summary is None
    for i, (rec, card, label) in enumerate(zip(recs, cards, labels)):
        last = i == len(recs) - 1
        nxt = song_span(recs[i + 1])[0] if not last else None
        chapters.append(Chapter(t, label))
        for c in plan_song(rec, inputs, card, nxt, summary if last else None).clips:
            if isinstance(c, CardClip) and c.summary is not None:
                chapters.append(Chapter(t + T_OUT, "오늘의 기록"))
                shown = True
            elif isinstance(c, StillClip) and summary is not None and c.png == summary:
                chapters.append(Chapter(t, "오늘의 기록"))
                shown = True
            clips.append(c)
            t += clip_len(c)
    if not shown:
        chapters.append(Chapter(t, "오늘의 기록"))
        clips.append(StillClip(summary, SUMMARY_S))
    return OutputPlan(clips, chapters)


def _ts(t: float) -> str:
    s = int(t)
    h, m, s = s // 3600, s // 60 % 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def chapters_text(chapters: list[Chapter]) -> str:
    """YouTube chapter list (the first chapter must start at 0:00)."""
    return "\n".join(f"{_ts(c.start)} {c.label}" for c in chapters) + "\n"


# ---------------------------------------------------------------- ffmpeg

def find_ffmpeg() -> Path | None:
    w = shutil.which("ffmpeg")
    if w:
        return Path(w)
    base = os.environ.get("LOCALAPPDATA")
    if base:
        pk = Path(base) / "Microsoft" / "WinGet" / "Packages"
        if pk.exists():
            for p in sorted(pk.glob("*FFmpeg*/**/bin/ffmpeg.exe"), reverse=True):
                return p
    return None


def pick_encoder(ffmpeg: Path) -> str:
    """First hardware H.264 encoder that really works here (a listed encoder may have no
    device behind it), else libx264."""
    for enc in ENCODERS:
        r = subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=s=256x256:d=0.2", "-c:v", enc, "-f", "null", "-"],
                           capture_output=True, timeout=60)
        if r.returncode == 0:
            return enc
    return "libx264"


def _blur_chain(src: str, boxes: list[tuple[tuple[int, int, int, int], str | None]],
                tag: str) -> tuple[list[str], str]:
    """Filters blurring pixel boxes of stream `src`; each box (x,y,w,h) with an optional
    enable expression.  -> (filter lines, output label).

    The frame is blurred ONCE and each box is a crop of that copy laid over the original
    (a split per box nests frame queues and FFmpeg stalls beyond ~15 boxes)."""
    if not boxes:
        return [], src
    W, H = SIZE
    n = len(boxes)
    lines = [f"[{src}]split[{tag}base][{tag}bi]",
             f"[{tag}bi]scale={W // 48}:{H // 48},scale={W}:{H},gblur=sigma=10"
             + (f",split={n}" if n > 1 else "") + "".join(f"[{tag}bl{k}]" for k in range(n))]
    cur = f"{tag}base"
    for k, ((x, y, w, h), enable) in enumerate(boxes):
        out = f"{tag}o{k}"
        lines.append(f"[{tag}bl{k}]crop={w}:{h}:{x}:{y}[{tag}p{k}]")
        en = f":enable='{enable}'" if enable else ""
        lines.append(f"[{cur}][{tag}p{k}]overlay={x}:{y}{en}[{out}]")
        cur = out
    return lines, cur


def face_boxes(tracks: list[FaceTrack], clip: VideoClip, layout: Layout
               ) -> list[tuple[tuple[int, int, int, int], str]]:
    """Face intervals overlapping the clip -> pixel boxes enabled in clip-local time.
    Overlapping boxes are merged into their union (enabled when any of them is), so a face
    that keeps coming back to the same place costs one overlay, not one per interval."""
    groups: list[tuple[list[int], list[str]]] = []          # [x0,y0,x1,y1], intervals
    for tr in tracks:
        a = max(tr.t0, clip.t_global) - clip.t_global
        b = min(tr.t1, clip.t_global + clip.end - clip.start) - clip.t_global
        if b > 0 and a < clip.end - clip.start:
            x, y, w, h = region_px(BlurRegion(*tr.box), layout, *SIZE)
            box, ivs = [x, y, x + w, y + h], [f"between(t,{a:.3f},{b:.3f})"]
            merged = True
            while merged:
                merged = False
                for g in groups:
                    gb = g[0]
                    if box[0] < gb[2] and gb[0] < box[2] and box[1] < gb[3] and gb[1] < box[3]:
                        box = [min(box[0], gb[0]), min(box[1], gb[1]),
                               max(box[2], gb[2]), max(box[3], gb[3])]
                        ivs = g[1] + ivs
                        groups.remove(g)
                        merged = True
                        break
            groups.append((box, ivs))
    return [((b[0], b[1], b[2] - b[0], b[3] - b[1]), "+".join(ivs)) for b, ivs in groups]


def mask_file(blur: BlurConfig, layout: Layout) -> Path:
    """The fixed regions as a frame-size PNG mask (cached by content in the temp dir)."""
    import hashlib
    import json
    import tempfile

    import cv2
    key = json.dumps([vars(r) for r in blur.regions] + [layout.name], sort_keys=True)
    path = Path(tempfile.gettempdir()) / f"maiblur-mask-{hashlib.sha1(key.encode()).hexdigest()[:16]}.png"
    if not path.exists():
        cv2.imwrite(str(path), region_mask(blur.regions, layout, *SIZE))
    return path


_AUDIO: dict[Path, bool] = {}


def has_audio(ffmpeg: Path, path: Path) -> bool:
    if path not in _AUDIO:
        r = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(path)], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        _AUDIO[path] = "Audio:" in r.stderr
    return _AUDIO[path]


def ffmpeg_args(ffmpeg: Path, plan: OutputPlan, blur: BlurConfig, layout: Layout,
                tracks: list[FaceTrack], out: Path, encoder: str,
                audio: callable = None) -> list[str]:
    """audio(path) -> whether the recording has sound (default: ask ffmpeg)."""
    audio = audio or (lambda p: has_audio(ffmpeg, p))
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y"]
    graph: list[str] = []
    labels: list[str] = []
    mask = mask_file(blur, layout) if blur.regions else None
    norm = f"scale={SIZE[0]}:{SIZE[1]},fps={FPS},format=yuv420p,setsar=1"
    W, H = SIZE
    n_in = 0

    def add(*inp: str) -> int:
        nonlocal n_in
        args.extend(inp)
        n_in += 1
        return n_in - 1

    def sound(out: str, vi: int, v: VideoClip) -> None:
        if audio(v.path):
            graph.append(f"[{vi}:a]aresample=48000,{AUDIO_FMT},asetpts=PTS-STARTPTS[{out}]")
        else:
            si = add("-f", "lavfi", "-t", f"{v.end - v.start:.3f}", "-i",
                     "anullsrc=channel_layout=stereo:sample_rate=48000")
            graph.append(f"[{si}:a]{AUDIO_FMT}[{out}]")

    def masked(cur: str, length: float, tag: str) -> str:
        """Fixed regions, any shape: one masked overlay of a blurred copy."""
        if mask is None:
            return cur
        mi = add("-loop", "1", "-t", f"{length:.3f}", "-i", str(mask))
        graph.extend([f"[{cur}]split[{tag}base][{tag}bi]",
                      f"[{tag}bi]scale={W // 48}:{H // 48},scale={W}:{H},gblur=sigma=10[{tag}bl]",
                      f"[{mi}:v]format=gray,scale={W}:{H}[{tag}mk]",
                      f"[{tag}bl][{tag}mk]alphamerge[{tag}bm]",
                      f"[{tag}base][{tag}bm]overlay=0:0[{tag}m]"])
        return f"{tag}m"

    for k, c in enumerate(plan.clips):
        if isinstance(c, VideoClip):
            vi = add("-ss", f"{c.start:.3f}", "-to", f"{c.end:.3f}", "-i", str(c.path))
            graph.append(f"[{vi}:v]{norm}[c{k}v0]")
            cur = masked(f"c{k}v0", c.end - c.start, f"c{k}")
            lines, vout = _blur_chain(cur, face_boxes(tracks, c, layout), f"c{k}")
            graph += lines
            graph.append(f"[{vout}]format=yuv420p[v{k}]")
            sound(f"a{k}", vi, c)
        elif isinstance(c, CardClip):
            graph += _card_graph(c, k, add, sound, masked, norm)
        else:
            vi = add("-loop", "1", "-framerate", str(FPS), "-t", f"{c.duration:.3f}",
                     "-i", str(c.png))
            bi = add("-f", "lavfi", "-i",
                     f"color=c={BACKDROP}:s={W}x{H}:r={FPS}:d={c.duration:.3f}")
            ai = add("-f", "lavfi", "-t", f"{c.duration:.3f}", "-i",
                     "anullsrc=channel_layout=stereo:sample_rate=48000")
            graph += [f"[{vi}:v]scale={W}:{H},format=rgba[c{k}p]",
                      f"[{bi}:v][c{k}p]overlay=0:0,{norm}[v{k}]",
                      f"[{ai}:a]{AUDIO_FMT}[a{k}]"]
        labels.append(f"[v{k}][a{k}]")
    graph.append(f"{''.join(labels)}concat=n={len(plan.clips)}:v=1:a=1[vout][aout]")
    args += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]",
             "-c:v", encoder, *QUALITY.get(encoder, []), "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
    return args


def _ease_out(p: str) -> str:            # 1 -> 0, fast then slow
    return f"pow(1-{p},3)"


def _ease_inout(p: str) -> str:          # 0 -> 1, slow - fast - slow
    return f"if(lt({p},0.5),4*pow({p},3),1-pow(2-2*{p},3)/2)"


def _card_graph(c: CardClip, k: int, add, sound, masked, norm: str) -> list[str]:
    """Background (one or two parts, padded to the card's length) -> privacy blur -> a dimmed
    blur that fades in (and out) -> the card (and the summary) moving over it."""
    W, H, T = SIZE[0], SIZE[1], c.duration
    g: list[str] = []
    for j, v in enumerate(c.video):
        vi = add("-ss", f"{v.start:.3f}", "-to", f"{v.end:.3f}", "-i", str(v.path))
        g.append(f"[{vi}:v]{norm},setpts=PTS-STARTPTS[c{k}p{j}]")
        sound(f"c{k}s{j}", vi, v)
    if len(c.video) == 2:            # result fades out, the next screen's sound fades in
        l0, l1 = (v.end - v.start for v in c.video)
        g += [f"[c{k}s0]afade=t=out:st=0.4:d={max(0.1, l0 - 0.4):.3f}[c{k}f0]",
              f"[c{k}s1]afade=t=in:st={max(0.0, l1 - 1.5):.3f}:d=1.5[c{k}f1]",
              f"[c{k}p0][c{k}f0][c{k}p1][c{k}f1]concat=n=2:v=1:a=1[c{k}bv][c{k}ba]"]
        fade = ""
    else:
        g += [f"[c{k}p0]null[c{k}bv]", f"[c{k}s0]anull[c{k}ba]"]
        fade = (f",afade=t=out:st={T - 2:.3f}:d=2" if c.summary is not None
                else f",afade=t=out:st=1:d={T - 1:.3f}")
    g += [f"[c{k}bv]tpad=stop_mode=clone:stop_duration={T:.3f},trim=duration={T:.3f}[c{k}pd]",
          f"[c{k}ba]apad,atrim=duration={T:.3f}{fade}[a{k}]"]
    cur = masked(f"c{k}pd", T, f"c{k}")
    clear = (f",fade=t=out:st={T - CLEAR_S:.3f}:d={CLEAR_S}:alpha=1"
             if c.summary is None else "")
    g += [f"[{cur}]split[c{k}sh][c{k}tb]",
          f"[c{k}tb]scale={W // 10}:{H // 10},gblur=sigma=2,scale={W}:{H},"
          f"drawbox=c={SCRIM}:t=fill,format=yuva420p,"
          f"fade=t=in:st=0:d={IN_S - 0.2:.2f}:alpha=1{clear}[c{k}bl]",
          f"[c{k}sh][c{k}bl]overlay=0:0[c{k}bg]"]
    pi = add("-loop", "1", "-framerate", str(FPS), "-t", f"{T:.3f}", "-i", str(c.png))
    g.append(f"[{pi}:v]scale={W}:{H},format=rgba[c{k}card]")
    p_in = f"clip(t/{IN_S},0,1)"
    y = f"{H}*{_ease_out(p_in)}"
    if c.summary is None:
        p_out = f"clip((t-{T_OUT})/{OUT_S},0,1)"
        g.append(f"[c{k}bg][c{k}card]overlay=x=0:y='{y}+{H}*pow({p_out},3)':eval=frame,"
                 f"format=yuv420p[v{k}]")
        return g
    si = add("-loop", "1", "-framerate", str(FPS), "-t", f"{T:.3f}", "-i", str(c.summary))
    x = f"-{W}*{_ease_inout(f'clip((t-{T_OUT})/{SLIDE_S},0,1)')}"
    g += [f"[{si}:v]scale={W}:{H},format=rgba[c{k}sum]",
          f"[c{k}bg][c{k}card]overlay=x='{x}':y='{y}':eval=frame[c{k}o]",
          f"[c{k}o][c{k}sum]overlay=x='{W}+{x}':y=0:eval=frame,"
          f"fade=t=out:st={T - END_FADE_S:.3f}:d={END_FADE_S},format=yuv420p[v{k}]"]
    return g


_ACTIVE: set[subprocess.Popen] = set()
_CANCELLED: set[int] = set()


def run_ffmpeg(args: list[str], on_time: Callable[[float], None] | None = None) -> None:
    """Run FFmpeg; on_time(seconds written so far) while it encodes.  `cancel_all` (e.g. the
    window closing) stops it and removes the half-written file."""
    if on_time is not None:
        args = [args[0], "-progress", "pipe:1", "-nostats", *args[1:]]
    p = subprocess.Popen(args, stdout=subprocess.PIPE if on_time else subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    _ACTIVE.add(p)
    errs: list[str] = []
    reader = threading.Thread(target=lambda: errs.append(p.stderr.read()), daemon=True)
    reader.start()
    try:
        if on_time is not None:
            for line in p.stdout:
                key, _, val = line.strip().partition("=")
                if key == "out_time_us" and val.lstrip("-").isdigit() and int(val) >= 0:
                    on_time(int(val) / 1e6)
        p.wait()
        reader.join()
    finally:
        _ACTIVE.discard(p)
    err = errs[0] if errs else ""
    if p.pid in _CANCELLED:
        _CANCELLED.discard(p.pid)
        Path(args[-1]).unlink(missing_ok=True)
        raise RuntimeError("영상 만들기를 취소했습니다")
    if p.returncode != 0:
        tail = "\n".join(err.strip().splitlines()[-5:])
        raise RuntimeError(f"FFmpeg 실패 (코드 {p.returncode}):\n{tail}")


def cancel_all() -> int:
    """Kill every FFmpeg started by run_ffmpeg; returns how many were running."""
    procs = list(_ACTIVE)
    for p in procs:
        _CANCELLED.add(p.pid)
        p.kill()
    return len(procs)


def safe_name(s: str, limit: int = 60) -> str:
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", s).strip(" .")
    return s[:limit] or "untitled"
