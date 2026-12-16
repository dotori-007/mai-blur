"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = () => window.pywebview.api;
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const S = { paths: [], view: "rec", reached: { rec: true }, modes: ["song", "game", "rental"], outDir: "" };

function toast(msg, ms = 3200) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("on");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("on"), ms);
}

// ------------------------------------------------------------------ steps
function go(view) {
  S.view = view;
  S.reached[view] = true;
  $$(".view").forEach((v) => v.classList.toggle("on", v.id === "v-" + view));
  const order = ["rec", "review", "blur", "export"];
  $$(".step").forEach((b) => {
    const v = b.dataset.go;
    b.disabled = !S.reached[v];
    b.classList.toggle("done", S.reached[v] && order.indexOf(v) < order.indexOf(view));
    if (v === view) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
  if (view === "review") loadReview();
  if (view === "blur") Blur.open();
  if (view === "export") loadExport();
}
$$(".step").forEach((b) => b.addEventListener("click", () => go(b.dataset.go)));

// ------------------------------------------------------------------ jobs
function poll(kind, onTick, onDone) {
  const t = setInterval(async () => {
    const j = await api().job();
    if (j.kind !== kind) return;
    onTick(j);
    if (!j.running) {
      clearInterval(t);
      onDone(j);
    }
  }, 350);
}

function showProgress(prefix, j) {
  $(`#${prefix}-text`).textContent = j.text || "";
  const bar = $(`#${prefix}-bar`);
  bar.classList.toggle("indet", j.running && j.frac == null);
  bar.firstElementChild.style.width = j.frac == null ? "" : `${Math.round(j.frac * 100)}%`;
  $(`#${prefix}-pct`).innerHTML = j.frac == null ? (j.running ? "…" : "0%")
    : `${Math.round(j.frac * 100)}<small>%</small>`;
}

// ------------------------------------------------------------------ 1. recordings
async function setPaths(paths) {
  S.paths = [...new Set(paths)];
  const r = await api().describe_inputs(S.paths);
  $("#rec-err").textContent = r.ok ? "" : r.error;
  const files = r.files || [];
  $("#files").innerHTML = files.map((f) =>
    `<div class="file"><span>${esc(f.name)}</span><span class="mono">${esc(f.start)}</span><span class="mono">${esc(f.duration)}</span></div>`).join("");
  const any = files.length > 0;
  $("#files").hidden = $("#files-actions").hidden = !any;
  $("#drop-empty").hidden = any;
  $("#n-files").innerHTML = `${files.length}<small>개</small>`;
  $("#len-files").textContent = r.total || "0:00";
  $("#analyze").disabled = !any;
}
window.App = { addPaths: (ps) => setPaths(S.paths.concat(ps)) };   // called from Python on drop

$("#pick-files").onclick = $("#add-files").onclick = async () => {
  const got = await api().pick_files();
  if (got.length) setPaths(S.paths.concat(got));
};
$("#pick-folder").onclick = async () => {
  const got = await api().pick_folder();
  if (got) setPaths(S.paths.concat([got]));
};
$("#clear-files").onclick = () => setPaths([]);

const drop = $("#drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));

$("#analyze").onclick = async () => {
  const r = await api().start_analyze(S.paths);
  if (!r.ok) return toast(r.error);
  $("#analyze").disabled = $("#open-prev").disabled = true;
  $("#rec-state").textContent = "분석 중";
  $("#rec-err").textContent = "";
  poll("analyze", (j) => showProgress("rec", j), (j) => {
    $("#analyze").disabled = $("#open-prev").disabled = false;
    if (j.error) {
      $("#rec-state").textContent = "실패";
      $("#rec-err").textContent = j.error;
      return;
    }
    $("#rec-state").textContent = "분석 완료";
    $("#rec-text").textContent = `${j.result.songs}곡 · 저장: ${j.result.path}`;
    toReviewOrBlur();
  });
};

$("#open-prev").onclick = async () => {
  const p = await api().pick_analysis();
  if (!p) return;
  const r = await api().open_analysis(p);
  if (!r.ok) return toast(r.error);
  if (r.missing && r.missing.length) toast(`녹화 파일이 없습니다: ${r.missing.join(", ")}`, 6000);
  else if (r.note) toast(r.note, 6000);
  fillLayouts();
  $("#rec-state").textContent = "불러옴";
  $("#rec-text").textContent = r.path;
  toReviewOrBlur();
};

// ------------------------------------------------------------------ 1b. screen layout
async function fillLayouts(res) {
  const r = res || await api().layouts();
  if (!r.ok) return toast(r.error);
  $("#layout-sel").innerHTML = r.layouts.map((l) =>
    `<option value="${esc(l.name)}"${l.name === r.current ? " selected" : ""}>${esc(l.builtin ? `${l.name} (기본)` : l.name)}</option>`).join("");
}
$("#layout-sel").onchange = async (ev) => {
  const r = await api().set_layout(ev.target.value);
  if (!r.ok) { toast(r.error); return fillLayouts(); }
  Blur.loaded = false;                       // the camera panel moved: new editor frames
  toast(`화면 배치: ${r.current}`);
};

const PANEL = { main: ["메인", "#0066FF"], sub: ["서브", "#FF9F0A"], camera: ["카메라", "#30D158"] };
const Lay = {
  imgs: [], cur: 0, panels: {}, sel: "main", aspect: 16 / 9, drag: null, HANDLE: 12,
  async open() {
    if (!S.paths.length) return toast("녹화 파일을 먼저 넣어 주세요");
    $("#layout-new").disabled = true;
    const r = await api().layout_frames(S.paths);
    $("#layout-new").disabled = false;
    if (!r.ok) return toast(r.error);
    this.aspect = r.aspect;
    this.panels = JSON.parse(JSON.stringify(r.panels));
    this.imgs = await Promise.all(r.frames.map((src) => new Promise((ok) => {
      const im = new Image(); im.onload = () => ok(im); im.src = src;
    })));
    this.cur = Math.floor(this.imgs.length / 2);
    $("#lthumbs").innerHTML = r.frames.map((src, i) => `<img src="${src}" data-i="${i}" alt="장면 ${i + 1}"${i === this.cur ? ' class="on"' : ""}>`).join("");
    $("#layout-name").value = "";
    this.pick("main");
    $("#layout-dlg").showModal();
    requestAnimationFrame(() => this.draw());
  },
  pick(k) {
    this.sel = k;
    $$("#layout-legend button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.panel === k)));
    this.draw();
  },
  box() {
    const cv = $("#lcv"), W = cv.clientWidth, H = cv.clientHeight;
    let w = W, h = W / this.aspect;
    if (h > H) { h = H; w = H * this.aspect; }
    return { x: (W - w) / 2, y: (H - h) / 2, w, h };
  },
  draw() {
    const cv = $("#lcv"), dpr = devicePixelRatio || 1;
    if (!cv.clientWidth) return;
    cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const b = this.box(), im = this.imgs[this.cur];
    if (im) g.drawImage(im, b.x, b.y, b.w, b.h);
    const order = Object.keys(PANEL).filter((k) => k !== this.sel).concat(this.sel);
    for (const k of order) {
      const r = this.panels[k], [label, col] = PANEL[k], on = k === this.sel;
      const x = b.x + r.x * b.w, y = b.y + r.y * b.h, w = r.w * b.w, h = r.h * b.h;
      g.fillStyle = col + (on ? "22" : "10"); g.fillRect(x, y, w, h);
      g.lineWidth = on ? 3 : 2; g.strokeStyle = col; g.strokeRect(x, y, w, h);
      g.font = "700 13px Pretendard, sans-serif";
      const tw = g.measureText(label).width + 14;
      g.fillStyle = col; g.fillRect(x, y, tw, 22);
      g.fillStyle = "#fff"; g.fillText(label, x + 7, y + 15);
      if (on) [[x, y], [x + w, y], [x, y + h], [x + w, y + h]].forEach(([hx, hy]) => {
        g.beginPath(); g.arc(hx, hy, 6, 0, Math.PI * 2); g.fillStyle = "#fff"; g.fill();
        g.lineWidth = 2; g.strokeStyle = col; g.stroke();
      });
    }
  },
  rel(ev) {
    const b = this.box(), rc = $("#lcv").getBoundingClientRect();
    return { x: (ev.clientX - rc.left - b.x) / b.w, y: (ev.clientY - rc.top - b.y) / b.h, b };
  },
  down(ev) {
    const p = this.rel(ev), hx = this.HANDLE / p.b.w, hy = this.HANDLE / p.b.h;
    const inside = (r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
    const r = this.panels[this.sel];
    const corners = { nw: [r.x, r.y], ne: [r.x + r.w, r.y], sw: [r.x, r.y + r.h], se: [r.x + r.w, r.y + r.h] };
    for (const [c, [cx, cy]] of Object.entries(corners))
      if (Math.abs(p.x - cx) < hx && Math.abs(p.y - cy) < hy) {
        this.drag = { corner: c, start: { ...r }, p };
        return $("#lcv").setPointerCapture(ev.pointerId);
      }
    const k = inside(r) ? this.sel : Object.keys(PANEL).find((q) => inside(this.panels[q]));
    if (!k) return;
    this.pick(k);
    this.drag = { start: { ...this.panels[k] }, p };
    $("#lcv").setPointerCapture(ev.pointerId);
  },
  move(ev) {
    const d = this.drag;
    if (!d) return;
    const p = this.rel(ev), r = this.panels[this.sel], s = d.start, c = (v) => Math.min(1, Math.max(0, v));
    if (!d.corner) {
      r.x = Math.min(Math.max(0, s.x + p.x - d.p.x), 1 - s.w);
      r.y = Math.min(Math.max(0, s.y + p.y - d.p.y), 1 - s.h);
    } else {
      let x0 = s.x, y0 = s.y, x1 = s.x + s.w, y1 = s.y + s.h;
      if (d.corner.includes("w")) x0 = c(p.x); else x1 = c(p.x);
      if (d.corner.includes("n")) y0 = c(p.y); else y1 = c(p.y);
      Object.assign(r, { x: Math.min(x0, x1), y: Math.min(y0, y1), w: Math.abs(x1 - x0), h: Math.abs(y1 - y0) });
    }
    this.draw();
  },
  async save() {
    const name = $("#layout-name").value.trim();
    if (!name) { $("#layout-name").focus(); return toast("배치 이름을 넣어 주세요"); }
    const r = await api().layout_save(name, this.panels);
    if (!r.ok) return toast(r.error, 6000);
    $("#layout-dlg").close();
    Blur.loaded = false;
    fillLayouts(r);
    toast(`'${r.current}' 배치를 저장했습니다. 이 배치로 분석합니다`);
  },
};
$("#layout-new").onclick = () => Lay.open();
$("#layout-cancel").onclick = () => $("#layout-dlg").close();
$("#layout-save").onclick = () => Lay.save();
$("#layout-legend").addEventListener("click", (ev) => {
  const b = ev.target.closest("button");
  if (b) Lay.pick(b.dataset.panel);
});
$("#lthumbs").addEventListener("click", (ev) => {
  const i = ev.target.dataset.i;
  if (i === undefined) return;
  Lay.cur = +i;
  $$("#lthumbs img").forEach((im) => im.classList.toggle("on", im === ev.target));
  Lay.draw();
});
const lcv = $("#lcv");
lcv.addEventListener("pointerdown", (e) => Lay.down(e));
lcv.addEventListener("pointermove", (e) => Lay.move(e));
lcv.addEventListener("pointerup", () => { Lay.drag = null; });
new ResizeObserver(() => Lay.draw()).observe(lcv);

// ------------------------------------------------------------------ 2. review
const JROWS = ["tap", "hold", "slide", "touch", "break"], JCOLS = ["critical", "perfect", "great", "good", "miss"];
async function toReviewOrBlur() {     // nothing to check: straight on to the blur regions
  const s = await api().summary();
  if (s.ok !== false && s.doubtful === 0) {
    S.reached.review = true;
    go("blur");
    toast("확인할 값이 없어 바로 블러 단계로 넘어왔습니다");
  } else go("review");
}

function setSummary(s) {
  $("#n-songs").innerHTML = `${s.songs}<small>곡</small>`;
  $("#n-doubt").innerHTML = `${s.doubtful}<small>개</small>`;
  $("#n-skip").innerHTML = `${s.skipped}<small>곡</small>`;
  const tile = $("#doubt-tile");
  tile.classList.toggle("blue", s.doubtful > 0);
  $("#doubt-note").textContent = s.doubtful ? `${s.doubtful_songs}곡에서 직접 확인해 주세요` : "모두 확실합니다";
  $("#to-blur-note").textContent = s.doubtful ? "확인하지 않은 값은 읽은 그대로 씁니다" : "값이 맞으면 다음으로";
  showRentals(s.rentals || []);   // a fixed rating value changes "마지막 결과"
}

function songHTML(r) {
  const fixes = r.doubtful.map((d) => `
    <div class="fix" data-name="${esc(d.name)}">
      <span>${esc(d.label)}</span>
      <input value="${esc(d.value)}" aria-label="${esc(d.label)}" placeholder="?">
      <button class="ok">확인</button><em class="msg"></em>
    </div>`).join("");
  return `
    <div class="song${r.doubtful.length ? " doubt" : ""}" data-gi="${r.gi}" data-si="${r.si}">
      <div class="trk">${r.track ?? "?"}</div>
      <div style="min-width:0"><div class="name">${esc(r.title)}</div><div class="sub">${esc(r.when)}</div></div>
      ${r.chart ? `<span class="chart" style="background:${esc(r.colour)};color:${/^#(E|F|ff8|FF8)/i.test(r.colour) ? "#1D1D1F" : "#fff"}">${esc(r.chart)}</span>` : `<span class="sub">보면 미상</span>`}
      <div class="ach">${esc(r.achievement ?? "–")}</div>
      <div class="rank">${esc(r.rank ?? "")}</div>
      <button class="more" title="다른 값 고치기" aria-label="다른 값 고치기">✎</button>
      ${fixes ? `<div class="fixes">${fixes}<button class="srcbtn">원본 보기</button></div>` : ""}
    </div>`;
}

async function loadReview() {
  const [games, s] = await Promise.all([api().records(), api().summary()]);
  if (!s.ok) return;
  setSummary(s);
  $("#songs").innerHTML = games.map((g) => `
    <div class="head"><h3>게임 ${g.game}</h3><span class="label">${esc(g.when)} · ${g.songs.length}곡</span></div>
    ${g.songs.map(songHTML).join("")}`).join("") || `<div class="empty" style="padding:40px">찾은 곡이 없습니다.</div>`;
}

async function applyFix(row, name, raw, keep) {
  const gi = +row.dataset.gi, si = +row.dataset.si;
  const r = keep ? await api().keep_value(gi, si, name) : await api().set_value(gi, si, name, raw);
  if (!r.ok) {
    const m = row.querySelector(`.fix[data-name="${CSS.escape(name)}"] .msg`);
    if (m) m.textContent = r.error; else toast(r.error);
    return;
  }
  replaceRow(row, r.record);
  setSummary(r.summary);
}

function replaceRow(row, rec) {             // keeps the source frames open while fixing
  const tmp = document.createElement("div");
  tmp.innerHTML = songHTML(rec);
  const fresh = tmp.firstElementChild, view = row.querySelector(".srcview");
  if (view) fresh.appendChild(view);
  row.replaceWith(fresh);
  return fresh;
}

async function toggleSource(row, force, names) {
  let view = row.querySelector(".srcview");
  if (view && !force) return view.remove();
  if (!view) {
    view = document.createElement("div");
    view.className = "srcview";
    row.appendChild(view);
  }
  view.innerHTML = `<span class="sub">원본 화면 불러오는 중…</span>`;
  const r = await api().record_frames(+row.dataset.gi, +row.dataset.si, names || null);
  view.innerHTML = r.ok
    ? r.frames.map((f) => `<figure><img src="${f.src}" alt="${esc(f.label)}"><figcaption>${esc(f.label)}</figcaption></figure>`).join("")
    : `<span class="sub">${esc(r.error)}</span>`;
}

$("#songs").addEventListener("click", async (ev) => {
  const row = ev.target.closest(".song");
  if (!row) return;
  if (ev.target.matches(".srcview img")) {
    ev.target.classList.toggle("zoom");
  } else if (ev.target.classList.contains("srcbtn")) {
    toggleSource(row);
  } else if (ev.target.classList.contains("ok")) {
    const fix = ev.target.closest(".fix");
    applyFix(row, fix.dataset.name, fix.querySelector("input").value, false);
  } else if (ev.target.classList.contains("more")) {
    if (row.querySelector(".editor-row")) return row.querySelector(".editor-row").remove();
    const recs = await api().records();
    const r = recs.flatMap((g) => g.songs).find((x) => x.gi === +row.dataset.gi && x.si === +row.dataset.si);
    const ed = document.createElement("div");
    ed.className = "editor-row field";
    const plain = r.fields.filter((f) => !f.name.startsWith("judgements."));
    const opts = plain.map((f) => `<option value="${esc(f.name)}">${esc(f.label)}</option>`);
    if (plain.length < r.fields.length) opts.push('<option value="judgements">판정표 (전체)</option>');
    ed.innerHTML = `<select>${opts.join("")}</select>
      <input placeholder="새 값"><button class="btn primary">바꾸기</button><em class="msg" style="color:var(--warn);font-size:12px"></em>
      <table class="jgrid" hidden><thead><tr><th></th>${JCOLS.map((c) => `<th>${c[0].toUpperCase() + c.slice(1)}</th>`).join("")}</tr></thead>
      <tbody>${JROWS.map((rw) => `<tr><th>${rw[0].toUpperCase() + rw.slice(1)}</th>${JCOLS.map((c) =>
        `<td><input inputmode="numeric" data-name="judgements.${rw}.${c}"></td>`).join("")}</tr>`).join("")}</tbody></table>`;
    row.insertBefore(ed, row.querySelector(".srcview"));
    const sel = ed.querySelector("select"), inp = ed.querySelector("input"), grid = ed.querySelector(".jgrid");
    const cells = [...grid.querySelectorAll("input")];
    const isGrid = () => sel.value === "judgements";
    const fill = async () => {
      grid.hidden = !isGrid(); inp.hidden = isGrid();
      if (!isGrid()) return (inp.value = await api().get_value(r.gi, r.si, sel.value));
      const vals = await Promise.all(cells.map((c) => api().get_value(r.gi, r.si, c.dataset.name)));
      cells.forEach((c, i) => { c.value = vals[i]; c.dataset.was = vals[i]; });
    };
    const show = () => toggleSource(row, true, [isGrid() ? "judgements.tap.perfect" : sel.value]);
    sel.onchange = () => { fill(); show(); };
    fill(); show();
    ed.querySelector("button").onclick = async () => {
      const msg = ed.querySelector(".msg");
      msg.textContent = "";
      const todo = isGrid() ? cells.filter((c) => c.value.trim() !== c.dataset.was).map((c) => [c.dataset.name, c.value])
                            : [[sel.value, inp.value]];
      if (!todo.length) return toast("바뀐 값이 없습니다");
      let res;
      for (const [name, raw] of todo) {
        res = await api().set_value(r.gi, r.si, name, raw);
        if (!res.ok) return (msg.textContent = res.error);
      }
      replaceRow(row, res.record);
      setSummary(res.summary);
      toast(isGrid() ? `판정 ${todo.length}칸을 바꿨습니다` : "바꿨습니다");
    };
  }
});
$("#songs").addEventListener("keydown", (ev) => {
  if (ev.key !== "Enter" || !ev.target.closest(".fix")) return;
  const fix = ev.target.closest(".fix");
  applyFix(ev.target.closest(".song"), fix.dataset.name, ev.target.value, false);
});
$("#to-blur").onclick = () => go("blur");

// ------------------------------------------------------------------ 3. blur editor
const HINTS = { rect: "끌어서 사각형을 그립니다", ellipse: "끌어서 원을 그립니다",
                poly: "누른 채로 얼굴이 지나가는 곳을 따라 그립니다" };
const Blur = {
  frames: [], imgs: [], cur: 0, regions: [], sel: -1, aspect: 16 / 9, drag: null, loaded: false,
  tool: "rect", HANDLE: 12,

  async open() {
    if (this.loaded) return this.draw();
    $("#n-regions").textContent = "…";
    const r = await api().blur_init();
    if (!r.ok) return toast(r.error);
    this.loaded = true;
    this.aspect = r.aspect;
    this.regions = r.regions.map((x) => ({ ...x }));
    this.imgs = await Promise.all(r.frames.map((src) => new Promise((ok) => {
      const im = new Image(); im.onload = () => ok(im); im.src = src;
    })));
    $("#thumbs").innerHTML = r.frames.map((src, i) => `<img src="${src}" data-i="${i}" alt="장면 ${i + 1}"${i ? "" : ' class="on"'}>`).join("");
    this.sync();
  },
  setTool(t) {
    this.tool = t;
    $$(".shapes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.shape === t)));
    $("#draw-hint").textContent = HINTS[t];
    const r = this.regions[this.sel];          // a selected box/circle switches shape too
    if (r && t !== "poly" && r.shape !== "poly") { r.shape = t; this.draw(); }
  },
  soft(im) {                                // the camera image ~20 blocks across, once
    if (!im._soft) {
      const c = document.createElement("canvas");
      c.width = 20; c.height = Math.max(1, Math.round(20 * im.naturalHeight / im.naturalWidth));
      const t = document.createElement("canvas");      // two steps: a smooth average
      t.width = c.width * 4; t.height = c.height * 4;
      t.getContext("2d").drawImage(im, 0, 0, t.width, t.height);
      c.getContext("2d").drawImage(t, 0, 0, c.width, c.height);
      im._soft = c;
    }
    return im._soft;
  },
  box() {                                   // where the camera image sits in the canvas
    const cv = $("#cv"), W = cv.clientWidth, H = cv.clientHeight;
    let w = W, h = W / this.aspect;
    if (h > H) { h = H; w = H * this.aspect; }
    return { x: (W - w) / 2, y: (H - h) / 2, w, h };
  },
  path(g, r, b) {                           // the region's outline in canvas pixels
    const x = b.x + r.x * b.w, y = b.y + r.y * b.h, w = r.w * b.w, h = r.h * b.h;
    g.beginPath();
    if (r.shape === "ellipse") g.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
    else if (r.shape === "poly") {
      r.points.forEach(([px, py], i) => g[i ? "lineTo" : "moveTo"](x + px * w, y + py * h));
      g.closePath();
    } else g.rect(x, y, w, h);
    return { x, y, w, h };
  },
  draw() {
    const cv = $("#cv"), dpr = devicePixelRatio || 1;
    cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
    const im = this.imgs[this.cur];
    if (!im) return;
    const b = this.box();
    g.drawImage(im, b.x, b.y, b.w, b.h);
    this.regions.forEach((r, i) => {          // preview: the region as it will look (blurred)
      g.save();
      this.path(g, r, b); g.clip();
      g.imageSmoothingQuality = "high";        // like the export: scaled down and up -
      g.drawImage(this.soft(im), b.x, b.y, b.w, b.h);   // no thin edge as CSS blur() has
      g.restore();
      const { x, y, w, h } = this.path(g, r, b);
      g.lineWidth = i === this.sel ? 2.5 : 1.5;
      g.strokeStyle = i === this.sel ? "#0066FF" : "rgba(255,255,255,.85)";
      g.stroke();
      if (i === this.sel) {
        if (r.shape !== "rect") {
          g.save(); g.setLineDash([5, 4]); g.lineWidth = 1; g.strokeRect(x, y, w, h); g.restore();
        }
        g.fillStyle = "#0066FF";
        [[x, y], [x + w, y], [x, y + h], [x + w, y + h]].forEach(([hx, hy]) => {
          g.beginPath(); g.arc(hx, hy, 5, 0, Math.PI * 2); g.fill();
        });
      }
    });
    const d = this.drag;
    if (d && d.kind === "draw" && d.pts.length > 1) {   // the outline being drawn
      g.beginPath();
      d.pts.forEach(([px, py], i) => g[i ? "lineTo" : "moveTo"](b.x + px * b.w, b.y + py * b.h));
      g.lineWidth = 2.5; g.strokeStyle = "#0066FF"; g.stroke();
    }
  },
  sync() {
    $("#n-regions").innerHTML = `${this.regions.length}<small>개</small>`;
    $("#del-region").disabled = this.sel < 0;
    this.draw();
  },
  rel(ev) {
    const b = this.box(), rect = $("#cv").getBoundingClientRect();
    return { x: (ev.clientX - rect.left - b.x) / b.w, y: (ev.clientY - rect.top - b.y) / b.h, b };
  },
  hit(p) {
    const hx = this.HANDLE / p.b.w, hy = this.HANDLE / p.b.h;
    if (this.sel >= 0) {
      const r = this.regions[this.sel];
      const corners = { nw: [r.x, r.y], ne: [r.x + r.w, r.y], sw: [r.x, r.y + r.h], se: [r.x + r.w, r.y + r.h] };
      for (const [k, [cx, cy]] of Object.entries(corners))
        if (Math.abs(p.x - cx) < hx && Math.abs(p.y - cy) < hy) return { i: this.sel, corner: k };
    }
    for (let i = this.regions.length - 1; i >= 0; i--) {
      const r = this.regions[i];
      if (p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h) return { i };
    }
    return null;
  },
  down(ev) {
    const p = this.rel(ev), h = this.hit(p);
    $("#cv").setPointerCapture(ev.pointerId);
    if (h && h.corner) {
      this.drag = { kind: "resize", corner: h.corner, start: { ...this.regions[h.i] }, p };
    } else if (h) {
      this.sel = h.i;
      this.drag = { kind: "move", start: { ...this.regions[h.i] }, p };
    } else if (this.tool === "poly") {
      this.sel = -1;
      this.drag = { kind: "draw", pts: [[clamp(p.x), clamp(p.y)]] };
    } else {
      const c = { x: clamp(p.x), y: clamp(p.y) };
      this.regions.push({ x: c.x, y: c.y, w: 0, h: 0, shape: this.tool });
      this.sel = this.regions.length - 1;
      this.drag = { kind: "new", origin: c };
    }
    this.sync();
  },
  move(ev) {
    if (!this.drag) return;
    const p = this.rel(ev), r = this.regions[this.sel], d = this.drag;
    if (d.kind === "draw") {
      const [lx, ly] = d.pts[d.pts.length - 1], x = clamp(p.x), y = clamp(p.y);
      if (Math.hypot(x - lx, y - ly) > 0.008) d.pts.push([x, y]);
    } else if (d.kind === "new") {
      const x = clamp(p.x), y = clamp(p.y);
      Object.assign(r, { x: Math.min(x, d.origin.x), y: Math.min(y, d.origin.y),
                         w: Math.abs(x - d.origin.x), h: Math.abs(y - d.origin.y) });
    } else if (d.kind === "move") {
      const s = d.start;
      r.x = Math.min(Math.max(0, s.x + p.x - d.p.x), 1 - s.w);
      r.y = Math.min(Math.max(0, s.y + p.y - d.p.y), 1 - s.h);
    } else {
      const s = d.start;
      let x0 = s.x, y0 = s.y, x1 = s.x + s.w, y1 = s.y + s.h;
      if (d.corner.includes("w")) x0 = clamp(p.x); else x1 = clamp(p.x);
      if (d.corner.includes("n")) y0 = clamp(p.y); else y1 = clamp(p.y);
      Object.assign(r, { x: Math.min(x0, x1), y: Math.min(y0, y1), w: Math.abs(x1 - x0), h: Math.abs(y1 - y0) });
    }
    this.draw();
  },
  up() {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    if (d.kind === "draw") {                  // outline -> its box + points inside the box
      const xs = d.pts.map((q) => q[0]), ys = d.pts.map((q) => q[1]);
      const x = Math.min(...xs), y = Math.min(...ys), w = Math.max(...xs) - x, h = Math.max(...ys) - y;
      if (d.pts.length >= 3 && w >= 0.015 && h >= 0.015) {
        this.regions.push({ x, y, w, h, shape: "poly",
                            points: d.pts.map(([px, py]) => [(px - x) / w, (py - y) / h]) });
        this.sel = this.regions.length - 1;
      }
      return this.sync();
    }
    const r = this.regions[this.sel];
    if (r && (r.w < 0.015 || r.h < 0.015)) { this.regions.splice(this.sel, 1); this.sel = -1; }
    this.sync();
  },
  del() {
    if (this.sel < 0) return;
    this.regions.splice(this.sel, 1);
    this.sel = -1;
    this.sync();
  },
  clear() {
    if (!this.regions.length) return;
    this.regions = [];
    this.sel = -1;
    this.sync();
    toast("영역을 모두 지웠습니다");
  },
};
const clamp = (v) => Math.min(1, Math.max(0, v));
const cv = $("#cv");
cv.addEventListener("pointerdown", (e) => Blur.down(e));
cv.addEventListener("pointermove", (e) => Blur.move(e));
cv.addEventListener("pointerup", () => Blur.up());
new ResizeObserver(() => Blur.draw()).observe($("#stage"));
$("#thumbs").addEventListener("click", (ev) => {
  const i = ev.target.dataset.i;
  if (i === undefined) return;
  Blur.cur = +i;
  $$("#thumbs img").forEach((im) => im.classList.toggle("on", im === ev.target));
  Blur.draw();
});
$("#del-region").onclick = () => Blur.del();
$("#clear-regions").onclick = () => Blur.clear();
$$(".shapes button").forEach((b) => { b.onclick = () => Blur.setTool(b.dataset.shape); });
document.addEventListener("keydown", (ev) => {
  if (S.view !== "blur" || ev.target.matches("input, select")) return;
  if (ev.key === "Delete" || ev.key === "Backspace") Blur.del();
  if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
    const n = Blur.imgs.length;
    if (!n) return;
    Blur.cur = (Blur.cur + (ev.key === "ArrowRight" ? 1 : n - 1)) % n;
    $$("#thumbs img").forEach((im, i) => im.classList.toggle("on", i === Blur.cur));
    Blur.draw();
  }
});
$("#save-blur").onclick = async () => {
  const r = await api().blur_save(Blur.regions);
  if (!r.ok) return toast(r.error, 5000);
  toast(`블러 영역 ${r.count}개를 저장했습니다`);
  go("export");
};

// ------------------------------------------------------------------ 4. export
async function loadExport() {
  const r = await api().export_info();
  $("#ff-state").textContent = r.ffmpeg ? "준비됨" : "설치 필요";
  $("#ff-path").textContent = r.ffmpeg ? r.ffmpeg.split(/[\\/]/).slice(-3).join("/") : "winget install Gyan.FFmpeg";
  if (!S.outDir) S.outDir = r.out;
  $("#out-dir").textContent = S.outDir;
  $("#start-export").disabled = !r.ffmpeg;
}
function showRentals(list) {
  $("#rentals-tile").hidden = !list.length;
  $("#rentals").innerHTML = list.map((x, i) => `<div class="out rental">
    <div><b>${esc(x.name)}</b> <span class="note">${x.games}게임 ${x.songs}곡</span></div>
    <span class="field"><input inputmode="numeric" data-i="${i}" placeholder="시작 레이팅"
      aria-label="${esc(x.name)} 시작 레이팅" value="${x.start_rating ?? ""}"></span>
    <span class="note">${x.last_rating ? `마지막 결과 ${x.last_rating}` : "결과 레이팅 없음"}</span></div>`).join("");
  $$("#rentals input").forEach((inp) => inp.addEventListener("change", async () => {
    const x = list[+inp.dataset.i];
    const r = await api().set_start_rating(x.name, inp.value);
    if (!r.ok) { toast(r.error, 4000); inp.value = x.start_rating ?? ""; return; }
    x.start_rating = r.start_rating;
    inp.value = r.start_rating ?? "";
    toast(r.start_rating ? `${x.name} 시작 레이팅 ${r.start_rating}` : `${x.name} 시작 레이팅을 지웠습니다`);
  }));
}
$$(".seg button").forEach((b) => b.addEventListener("click", () => {
  const on = b.getAttribute("aria-pressed") !== "true";
  const next = $$(".seg button").filter((x) => x === b ? on : x.getAttribute("aria-pressed") === "true");
  if (!next.length) return toast("하나 이상 골라 주세요");
  b.setAttribute("aria-pressed", String(on));
  S.modes = next.map((x) => x.dataset.mode);
}));
$("#pick-out").onclick = async () => {
  const d = await api().pick_folder();
  if (d) { S.outDir = d; $("#out-dir").textContent = d; }
};
$("#cancel-export").onclick = async () => {
  if (!confirm("영상 만들기를 멈출까요?\n지금 만들던 영상은 지워집니다.")) return;
  const r = await api().cancel_export();
  if (!r.ok) return toast(r.error);
  $("#cancel-export").hidden = true;
  $("#ex-state").textContent = "멈추는 중";
};
$("#open-out").onclick = async () => {
  const r = await api().open_path(S.outDir);
  if (!r.ok) toast("아직 만든 영상이 없습니다");
};
$("#start-export").onclick = async () => {
  const r = await api().start_export(S.modes, S.outDir);
  if (!r.ok) return toast(r.error, 5000);
  $("#start-export").disabled = true;
  $("#cancel-export").hidden = false;
  $("#ex-state").textContent = "만드는 중";
  $("#ex-err").textContent = "";
  poll("export", (j) => showProgress("ex", j), (j) => {
    $("#start-export").disabled = false;
    $("#cancel-export").hidden = true;
    if (j.error) {
      $("#ex-state").textContent = j.cancelled ? "멈춤" : "실패";
      $("#ex-err").textContent = j.error;
      return;
    }
    $("#ex-state").textContent = "완료";
    $("#ex-text").textContent = `${j.result.length}개 파일 · ${Math.round(j.elapsed / 60)}분 걸림`;
    $("#outs-tile").hidden = false;
    $("#outs").innerHTML = j.result.map((f) => `
      <div class="out"><span><i class="ok-dot"></i>${esc(f.name)}</span>
      <span class="mono">${(f.size / 1048576).toFixed(0)} MB</span>
      <button class="btn ghost" data-open="${esc(f.path)}">열기</button></div>`).join("");
  });
};
$("#outs").addEventListener("click", (ev) => {
  const p = ev.target.dataset.open;
  if (p) api().open_path(p);
});

window.addEventListener("pywebviewready", () => { go("rec"); fillLayouts(); });
