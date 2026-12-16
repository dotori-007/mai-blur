"""Result cards and the game summary: HTML in the approved mock-up style,
rendered to 1920x1080
PNGs by the Edge that ships with Windows (headless) - nothing to bundle.
"""
from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import cv2
import numpy as np

from .analyze import chart_of
from .records import Difficulty, SongRecord, rank_for

SIZE = (1920, 1080)
COMBO_TEXT = {"FC": "FULL COMBO", "FC+": "FULL COMBO+", "AP": "ALL PERFECT",
              "AP+": "ALL PERFECT+"}
DIFF_COLOUR = {Difficulty.BASIC: "#7FE08A", Difficulty.ADVANCED: "#FFD06B",
               Difficulty.EXPERT: "#FF8A9A", Difficulty.MASTER: "#C99BFF",
               Difficulty.REMASTER: "#EBD9FF", Difficulty.UTAGE: "#FF8AE0"}
DIFF_NAME = {Difficulty.REMASTER: "Re:MASTER", Difficulty.UTAGE: "U·TA·GE"}
ROWS = ("tap", "hold", "slide", "touch", "break")
COLS = ("critical", "perfect", "great", "good", "miss")
MISSED = ("great", "good", "miss")


def _fonts_css() -> str:
    d = resources.files("maiblur") / "assets" / "fonts"
    dela = Path(str(d / "DelaGothicOne-Regular.ttf")).as_uri()
    mplus = Path(str(d / "MPLUS1.ttf")).as_uri()
    return (f'@font-face{{font-family:"Dela Gothic One";src:url("{dela}")}}'
            f'@font-face{{font-family:"M PLUS 1";src:url("{mplus}");font-weight:100 900}}')


BASE_CSS = """
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:#2a1a33}
.fr{position:relative;width:1920px;height:1080px;overflow:hidden;container-type:inline-size}
.bg{position:absolute;inset:-4%;width:108%;height:108%;object-fit:cover;
    filter:blur(14px) saturate(1.2);opacity:.9}
.scrim{position:absolute;inset:0;background:rgba(20,10,30,.66)}
.w{font-family:"M PLUS 1",sans-serif;color:#fff}
.D{font-family:"Dela Gothic One";line-height:1;font-variant-numeric:tabular-nums}
.art{aspect-ratio:1;object-fit:cover;background:#3a2a48;display:block;
     box-shadow:0 .4cqw 1.2cqw rgba(0,0,0,.35)}
.rk{color:#FFD23F}.fc{color:#7CF0A0;font-weight:800}.mut{color:#b9b2cc}
.up{color:#5FE39A}.down{color:#9A97A8}.new{color:#FFD23F}
"""

CARD_CSS = """
.ti{font-weight:800;line-height:1.15;overflow-wrap:anywhere}
.df{font-weight:700}
.pct{font-family:"Dela Gothic One";line-height:.9;font-variant-numeric:tabular-nums}
.jt{border-collapse:collapse;font-variant-numeric:tabular-nums}
.jt th{font-weight:500;color:#b9b2cc;text-align:right;padding:0 0 .6cqw 2.2cqw}
.jt th:first-child{text-align:left;padding-left:0}
.jt td{text-align:right;padding:.4cqw 0 .4cqw 2.2cqw;font-weight:700}
.jt td:first-child{text-align:left;padding-left:0;color:#b9b2cc;font-weight:500}
.jt thead tr{border-bottom:1px solid rgba(255,255,255,.3)}
.jt td.miss{color:#FF8A9A}
.v2{position:absolute;left:6cqw;right:6cqw;top:50%;transform:translateY(-50%);display:flex;
    gap:5cqw;align-items:center}
.v2 .l{width:28cqw;flex:none}
.v2 .art{width:28cqw}
.v2 .ti{font-size:3.2cqw;margin-top:1.8cqw}
.v2 .ti.long{font-size:2.4cqw}
.v2 .ti.vlong{font-size:1.9cqw}
.v2 .df{font-size:1.6cqw;margin-top:.5cqw}
.v2 .r{flex:1;min-width:0}
.v2 .pct{font-size:6cqw;white-space:nowrap}
.v2 .rk{font-family:"Dela Gothic One";font-size:3cqw;margin-top:1.2cqw;display:flex;
        align-items:baseline;gap:1.6cqw}
.v2 .rk .delta{margin-left:auto}
.v2 .rk .fc{font-family:"M PLUS 1";font-size:1.8cqw}
.v2 .jt{width:100%;margin-top:2.6cqw;font-size:1.6cqw}
.v2 .fl{margin-top:1cqw;font-size:1.5cqw;color:#b9b2cc;text-align:right}
.v2 .fl b{color:#fff;margin-left:.5cqw}
.v2 .fl span+span{margin-left:2cqw}
.delta{font-family:"Dela Gothic One";font-size:2.6cqw;line-height:1;padding-bottom:.4cqw}
.prev{margin-top:1.4cqw;font-size:1.55cqw;color:#b9b2cc;display:flex;gap:2.4cqw}
.prev b{color:#fff;font-weight:700}
.prev .chg{color:#5FE39A;font-weight:800}
"""

SUMMARY_CSS = """
.scrim{background:rgba(20,10,30,.72)}
.A{position:absolute;left:7cqw;right:7cqw;top:50%;transform:translateY(-50%)}
.hd{display:flex;align-items:flex-end}
.hd .when{font-size:1.6cqw}
.hd .rt{margin-left:auto;text-align:right}
.hd .rt .lab{font-size:1.5cqw}
.hd .rt .num{font-size:3.6cqw;margin-top:.5cqw}
.hd .rt .num span{font-size:2cqw;margin-left:1cqw}
.A .ttl{font-size:3.4cqw;margin-top:.8cqw}
.A .rows{margin-top:2.6cqw;border-top:1px solid rgba(255,255,255,.3)}
.A .row{display:flex;align-items:center;gap:2.2cqw;padding:1.5cqw 0;
        border-bottom:1px solid rgba(255,255,255,.12)}
.A.many .row{padding:1cqw 0}
.A .art{width:7.5cqw;flex:none}
.A.many .art{width:6cqw}
.A .nm{flex:1 1 0;min-width:0}
.A .nm .t{font-weight:800;font-size:2.3cqw;white-space:nowrap;overflow:hidden;
          text-overflow:ellipsis}
.A .nm .d{font-weight:700;font-size:1.4cqw;margin-top:.4cqw}
/* the percentage sits mid-row; a fixed right-aligned box keeps the decimals lined up */
.A .pc{font-size:3.2cqw;flex:1 1 0;display:flex;justify-content:center;white-space:nowrap}
.A .pc span{min-width:16.5cqw;text-align:right}
.A .rr{width:13cqw;text-align:right;position:relative}
.A .rr .r{font-size:2.2cqw}
.A .rr .x{position:absolute;right:0;top:100%;font-size:1.4cqw;margin-top:.5cqw;white-space:nowrap}
.A .dl{width:13cqw;text-align:right;font-size:1.8cqw;white-space:nowrap}
"""


def _e(s) -> str:
    return html.escape(str(s))


def chart_text(rec: SongRecord) -> tuple[str, str]:
    """('MASTER 13+', colour) - empty text when the chart is unknown."""
    c = chart_of(rec)
    if c is None or c.difficulty is None:
        return "", "#b9b2cc"
    name = DIFF_NAME.get(c.difficulty, c.difficulty.value)
    utage = c.difficulty is Difficulty.UTAGE        # no STD/DX distinction
    parts = [c.chart_type.value if c.chart_type is not None and not utage else "", name,
             c.level or ""]
    return " ".join(p for p in parts if p), DIFF_COLOUR.get(c.difficulty, "#fff")


def delta_state(rec: SongRecord) -> tuple[str, str]:
    """('up'|'down'|'new', text) against the previous best."""
    ach, prev = rec.result.achievement, rec.prev_achievement
    if prev is None:
        return "new", "첫 기록"
    d = round(ach - prev, 4)
    if d > 0:
        return "up", f"+{d:.4f}%"
    return "down", f"−{abs(d):.4f}%"


def _title_class(title: str) -> str:
    n = len(title)
    return "ti vlong" if n > 34 else "ti long" if n > 18 else "ti"


def _num(v) -> str:
    return "" if v in (None, 0) else str(v)


CLEAR_CSS = "html,body{background:transparent}"


def card_html(rec: SongRecord, bg_uri: str | None, art_uri: str | None,
              transparent: bool = False) -> str:
    """transparent: no backdrop or dimming - the card goes over the playing video, which
    the renderer blurs and dims itself."""
    r = rec.result
    title = rec.title or "곡명 미상"
    chart, colour = chart_text(rec)
    state, dtext = delta_state(rec)
    combo = COMBO_TEXT.get(r.combo or "", "")
    prev_line = ""
    prev = rec.prev_achievement
    if prev is not None:
        bits = []
        if state == "up":
            bits.append(f"<span>이전 <b>{prev:.4f}%</b></span>")
            old_rank = rec.intro.prev_rank if rec.intro and rec.intro.prev_rank else rank_for(prev)
            if old_rank != r.rank:
                bits.append(f'<span>{_e(old_rank)} → <span class="chg">{_e(r.rank)}</span></span>')
        else:
            bits.append(f"<span>최고 <b>{prev:.4f}%</b></span>")
        pdx = rec.intro.prev_dx_score if rec.intro else None
        if pdx is not None and r.dx_score is not None:
            dd = r.dx_score - pdx
            cls = "chg" if dd > 0 else ""
            sty = "" if dd > 0 else ' style="color:#9A97A8"'
            bits.append(f'<span>DX <b>{r.dx_score}</b> <span class="{cls}"{sty}>'
                        f'{"+" if dd > 0 else "−" if dd < 0 else "±"}{abs(dd)}</span></span>')
        prev_line = f'<div class="prev">{"".join(bits)}</div>'
    rows = []
    for row in ROWS:
        vals = r.judgements.rows.get(row, {})
        if not any(vals.get(c) for c in COLS):
            continue
        cells = "".join(
            f'<td{" class=miss" if c in MISSED and vals.get(c) else ""}>{_num(vals.get(c))}</td>'
            for c in COLS)
        rows.append(f"<tr><td>{row.capitalize()}</td>{cells}</tr>")
    head = "".join(f"<th>{c.capitalize()}</th>" for c in COLS)
    art = (f'<img class="art" src="{art_uri}">' if art_uri else '<div class="art"></div>')
    bg = f'<img class="bg" src="{bg_uri}">' if bg_uri and not transparent else ""
    scrim = "" if transparent else '<div class="scrim"></div>'
    clear = CLEAR_CSS if transparent else ""
    return f"""<!doctype html><meta charset="utf-8"><style>{_fonts_css()}{BASE_CSS}{CARD_CSS}{clear}</style>
<div class="fr">{bg}{scrim}
<div class="v2 w">
  <div class="l">{art}<div class="{_title_class(title)}">{_e(title)}</div>
    <div class="df" style="color:{colour}">{_e(chart)}</div></div>
  <div class="r">
    <div class="pct">{r.achievement:.4f}%</div>
    <div class="rk">{_e(r.rank)}{f'<span class="fc">{combo}</span>' if combo else ''}<div class="delta {state}">{_e(dtext)}</div></div>
    {prev_line}
    <table class="jt"><thead><tr><th></th>{head}</tr></thead>{''.join(rows)}</table>
    <div class="fl"><span>Fast<b>{r.fast}</b></span><span>Late<b>{r.late}</b></span></div>
  </div>
</div></div>"""


def summary_html(recs: list[SongRecord], when: str, bg_uri: str | None,
                 art_uris: list[str | None], transparent: bool = False,
                 title: str | None = None) -> str:
    """title: the heading (default 오늘의 N곡; a rental's game: GAME n 기록)."""
    ratings = [r.result.rating for r in recs if r.result.rating is not None]
    rating = ""
    if ratings:
        gain = ratings[-1] - ratings[0]
        span = f'<span class="up">+{gain}</span>' if gain > 0 else ""
        rating = (f'<div class="rt"><div class="lab mut">でらっくす RATING</div>'
                  f'<div class="num D">{ratings[-1]}{span}</div></div>')
    rows = []
    for rec, art in zip(recs, art_uris):
        r = rec.result
        chart, colour = chart_text(rec)
        state, dtext = delta_state(rec)
        combo = COMBO_TEXT.get(r.combo or "", "&nbsp;")
        img = f'<img class="art" src="{art}">' if art else '<div class="art"></div>'
        rows.append(f"""<div class="row">{img}
  <div class="nm"><div class="t">{_e(rec.title or "곡명 미상")}</div>
    <div class="d" style="color:{colour}">{_e(chart)}</div></div>
  <div class="pc D"><span>{r.achievement:.4f}%</span></div>
  <div class="rr"><div class="r D rk">{_e(r.rank)}</div><div class="x fc">{combo}</div></div>
  <div class="dl D {state}">{_e(dtext)}</div></div>""")
    bg = f'<img class="bg" src="{bg_uri}">' if bg_uri and not transparent else ""
    scrim = "" if transparent else '<div class="scrim"></div>'
    clear = CLEAR_CSS if transparent else ""
    many = " many" if len(recs) > 3 else ""
    return f"""<!doctype html><meta charset="utf-8"><style>{_fonts_css()}{BASE_CSS}{SUMMARY_CSS}{clear}</style>
<div class="fr">{bg}{scrim}
<div class="w A{many}">
  <div class="hd"><div><div class="when mut">{_e(when)}</div>
    <div class="ttl D">{_e(title or f"오늘의 {len(recs)}곡")}</div></div>{rating}</div>
  <div class="rows">{''.join(rows)}</div>
</div></div>"""


# ---------------------------------------------------------------- rental cards

RENTAL_CSS = """
.ct{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
    justify-content:center;text-align:center}
.ct .big{font-size:6.4cqw}
.ct .sub{font-size:2.6cqw;margin-top:2cqw;color:#b9b2cc}
.ct .gm{font-size:9cqw;letter-spacing:.3cqw}
.R{position:absolute;left:7cqw;right:7cqw;top:50%;transform:translateY(-50%)}
.R .hd{display:flex;align-items:flex-end}
.R .when{font-size:1.6cqw}
.R .ttl{font-size:3.4cqw;margin-top:.8cqw}
.R .cnt{font-size:1.8cqw;margin-top:.8cqw}
.R .rt{margin-left:auto;text-align:right}
.R .rt .lab{font-size:1.5cqw}
.R .rt .num{font-size:3.6cqw;margin-top:.5cqw}
.R .rt .num span{font-size:2cqw;margin-left:1cqw}
.R .hl{margin-top:2.6cqw;border-top:1px solid rgba(255,255,255,.3)}
.R .row{display:flex;align-items:center;gap:2.2cqw;padding:1.5cqw 0;
        border-bottom:1px solid rgba(255,255,255,.12)}
.R .lab2{width:12cqw;flex:none;font-size:1.6cqw;color:#b9b2cc}
.R .art{width:7cqw;flex:none}
.R .nm{flex:1 1 0;min-width:0}
.R .nm .t{font-weight:800;font-size:2.2cqw;white-space:nowrap;overflow:hidden;
          text-overflow:ellipsis}
.R .nm .d{font-weight:700;font-size:1.4cqw;margin-top:.4cqw}
.R .val{font-size:3cqw;white-space:nowrap;text-align:right}
.R .val small{display:block;font-size:1.8cqw;margin-top:.5cqw}
.R .rk{display:flex;flex-wrap:wrap;gap:1.2cqw 3cqw;margin-top:2.4cqw;font-size:2.2cqw}
.R .rk span b{color:#fff;margin-left:.8cqw}
"""


def _plain(body: str) -> str:
    return (f'<!doctype html><meta charset="utf-8"><style>{_fonts_css()}{BASE_CSS}'
            f'{RENTAL_CSS}</style><div class="fr">{body}</div>')


def rental_title_html(day_text: str, n_games: int, n_songs: int) -> str:
    """Opening card of a rental video: '2026.09.25 대여 기록' / '7게임 24곡'."""
    return _plain(f'<div class="ct w"><div class="big D">{_e(day_text)} 대여 기록</div>'
                  f'<div class="sub">{n_games}게임 {n_songs}곡</div></div>')


def game_title_html(n: int) -> str:
    """Card between the games of a rental video: 'GAME n'."""
    return _plain(f'<div class="ct w"><div class="gm D">GAME {n}</div></div>')


def _highlight(label: str, rec: SongRecord, art: str | None, value: str) -> str:
    chart, colour = chart_text(rec)
    img = f'<img class="art" src="{art}">' if art else '<div class="art"></div>'
    return (f'<div class="row"><div class="lab2">{_e(label)}</div>{img}'
            f'<div class="nm"><div class="t">{_e(rec.title or "곡명 미상")}</div>'
            f'<div class="d" style="color:{colour}">{_e(chart)}</div></div>'
            f'<div class="val D">{value}</div></div>')


def rental_summary_html(stats, day_text: str, art_uris: list[str | None]) -> str:
    """Last card of a rental video, 오늘의 기록.  stats: rental.RentalStats; art_uris: the
    jackets of [best, top_gain] (None for none)."""
    arts = list(art_uris) + [None, None]
    rating = ""
    if stats.rating is not None:
        up = (f'<span class="up">+{stats.rating_gain}</span>'
              if stats.rating_gain is not None and stats.rating_gain > 0 else "")
        rating = (f'<div class="rt"><div class="lab mut">でらっくす RATING</div>'
                  f'<div class="num D">{stats.rating}{up}</div></div>')
    rows = []
    if stats.best is not None:
        b = stats.best.result
        rows.append(_highlight("최고 달성률", stats.best, arts[0],
                               f'{b.achievement:.4f}%<small class="rk">{_e(b.rank)}</small>'))
    if stats.top_gain is not None:
        rec, gain = stats.top_gain
        rows.append(_highlight("최고 신기록", rec, arts[1],
                               f'<span class="up">+{gain:.4f}%</span>'
                               f'<small>{rec.result.achievement:.4f}%</small>'))
    ranks = "".join(f'<span class="D rk">{_e(k)}<b>{n}</b></span>' for k, n in stats.ranks)
    return _plain(f"""<div class="scrim"></div><div class="R w">
  <div class="hd"><div><div class="when mut">{_e(day_text)}</div>
    <div class="ttl D">오늘의 기록</div>
    <div class="cnt mut">{stats.n_games}게임 {stats.n_songs}곡</div></div>{rating}</div>
  <div class="hl">{''.join(rows)}</div>
  <div class="rk">{ranks}</div>
</div>""")


# ---------------------------------------------------------------- rendering

def find_edge() -> Path | None:
    for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.exists():
                return p
    w = shutil.which("msedge")
    return Path(w) if w else None


def render_png(page: str, out: Path, edge: Path | None = None,
               transparent: bool = False) -> Path:
    """HTML -> 1920x1080 PNG with headless Edge (with an alpha channel if transparent)."""
    edge = edge or find_edge()
    if edge is None:
        raise RuntimeError("Microsoft Edge를 찾을 수 없어 카드를 만들 수 없습니다")
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maiblur-card-") as tmp:
        src = Path(tmp) / "card.html"
        src.write_text(page, encoding="utf-8")
        cmd = [str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars",
               "--no-first-run", "--allow-file-access-from-files", f"--user-data-dir={tmp}/u",
               f"--window-size={SIZE[0]},{SIZE[1]}", "--virtual-time-budget=3000",
               f"--screenshot={out}", src.as_uri()]
        if transparent:
            cmd.insert(-1, "--default-background-color=00000000")
        subprocess.run(cmd, capture_output=True, timeout=60)
    if not out.exists():
        raise RuntimeError(f"카드 이미지를 만들지 못했습니다: {out.name}")
    return out


def write_image(img: np.ndarray | None, path: Path) -> str | None:
    if img is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path.resolve().as_uri()


def art_of(rec: SongRecord) -> np.ndarray | None:
    """Album art: the song DB cover, else the intro's jacket crop."""
    if rec.cover is not None:
        return rec.cover
    return rec.intro.jacket if rec.intro is not None else None
