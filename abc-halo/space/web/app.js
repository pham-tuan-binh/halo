// The episode viewer: recordings on the left, a grid of typed views, the selection on the right and one
// timeline at the bottom. Everything a recording shows comes from its bundle (episode.json, the state
// timeline, the scene); the browser sets each recorded state into MuJoCo and draws it.
import { Scene, GLViews, loadTimeline } from "./engine.js";
import { initBoxes, initPanels, initMaximise, toggleMax } from "./layout.js";
import { TimePanel } from "./timepanel.js";
import { Plots } from "./plots.js";
import { Live } from "./live.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const DATA = (params.get("data") || "./data").replace(/\/$/, "");
const CAMERAS = [
  { stream: "top", model: "top", title: "/camera/top" },
  { stream: "left_wrist", model: "left", title: "/camera/left_wrist" },
  { stream: "right_wrist", model: "right", title: "/camera/right_wrist" },
];
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmtBytes = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`);
const storage = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: fine */ } },
};

const state = {
  index: [], filters: { origin: "", family: "", rung: "", outcome: "", wrist: false },
  rec: null, ep: null, scene: null, timeline: null, images: [], frame: 0,
  playing: false, speed: 1, loop: false, selection: null, cameraMode: {},
  cache: { scenes: new Map(), timelines: new Map(), episodes: new Map() }, loading: null,
};

// --------------------------------------------------------------------------- views
const viewport = $("viewport");
const gl = new GLViews($("gl"), viewport);
const worldBody = document.querySelector('[data-view="world"] .view-body');
gl.attachControls(worldBody);
if (gl.failed) {
  worldBody.insertAdjacentHTML("beforeend", `<div class="empty-view">This browser could not start WebGL, so the 3D view and the live camera views are off.<br>The recorded frames, text, plots and timeline still work. (${gl.failed})</div>`);
}
gl.targets.push({ el: worldBody, camera: "free", enabled: true });

for (const cam of CAMERAS) {
  const view = document.querySelector(`[data-camera="${cam.stream}"]`);
  view.innerHTML = `
    <div class="view-head"><span class="vt">2D</span><span class="vn">${cam.title}</span>
      <div class="vx"><button class="btn cam-toggle" title="Switch between the recorded frame the model saw and this camera drawn live">live</button></div></div>
    <div class="view-body"><img class="cam-frame" alt="" hidden>
      <div class="badge-over"><span class="tag"></span><span class="what"></span></div></div>`;
  state.cameraMode[cam.stream] = "input";
  const body = view.querySelector(".view-body");
  const target = { el: body, camera: cam.model, enabled: false };
  gl.targets.push(target);
  cam.view = view; cam.body = body; cam.img = body.querySelector("img"); cam.target = target;
  cam.tag = body.querySelector(".tag"); cam.what = body.querySelector(".what");
  view.querySelector(".cam-toggle").addEventListener("click", (e) => {
    const m = state.cameraMode[cam.stream] === "live" ? "input" : "live";
    state.cameraMode[cam.stream] = m;
    e.currentTarget.textContent = m === "live" ? "input" : "live";
    renderCameras();
  });
  cam.img.addEventListener("click", () => cam.shown && select({ kind: "image", key: cam.shown.path }));
}

const relayout = () => { gl.request(); plots.draw(); };
initBoxes(viewport, relayout);
initPanels(relayout);
initMaximise(viewport, relayout);

const plots = new Plots($("plot"), (t) => seekTime(t));
const time = new TimePanel($("tp-labels"), $("tp-tracks"), { onSeekTime: (t) => { pause(); seekTime(t); }, onSelect: (s) => select(s) });

// --------------------------------------------------------------------------- recordings
async function loadIndex() {
  // The Space's server says where recorded frames live (the Hub, for the public Space); a static copy has no API.
  state.config = await fetch("./api/config").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  try {
    const res = await fetch(`${DATA}/index.json`);
    if (!res.ok) throw new Error(`index.json: HTTP ${res.status}`);
    state.index = (await res.json()).episodes;
  } catch (e) {
    $("recs").innerHTML = `<li class="empty-note">No recordings found at <code>${esc(DATA)}/index.json</code>.<br>${esc(e.message)}</li>`;
    return;
  }
  const fill = (id, values, all) => { $(id).innerHTML = `<option value="">${all}</option>` + [...new Set(values)].sort().map((v) => `<option>${esc(v)}</option>`).join(""); };
  fill("f-family", state.index.map((e) => e.family), "All families");
  fill("f-rung", state.index.map((e) => e.rung), "All rungs");
  renderRecordings();
  const wanted = params.get("r");
  const first = state.index.find((e) => e.id === wanted) || state.index[0];
  if (first) open(first.id);
}

function filtered() {
  const f = state.filters;
  return state.index.filter((e) => (!f.origin || e.origin === f.origin) && (!f.family || e.family === f.family)
    && (!f.rung || e.rung === f.rung) && (f.outcome === "" || String(Number(Boolean(e.success))) === f.outcome)
    && (!f.wrist || e.tags.includes("wrist_recovery")));
}

function renderRecordings() {
  const list = [...(live.rec ? [live.rec] : []), ...filtered()];
  $("rec-count").textContent = `${list.length - (live.rec ? 1 : 0)} of ${state.index.length}`;
  $("recs").innerHTML = list.length ? list.map((e) => {
    const ok = e.success;
    const loading = state.loading && state.loading.id === e.id;
    const cached = state.cache.episodes.has(e.id);
    return `<li class="rec ${state.rec?.id === e.id ? "on" : ""}" role="option" tabindex="0" data-id="${esc(e.id)}" aria-selected="${state.rec?.id === e.id}">
      <span class="t" title="${esc(e.title)}">${esc(e.title)}</span>
      ${e.improvement == null ? `<span class="chip accent">live</span>` : `<span class="chip ${ok ? "ok" : "bad"}" title="re-executed score">${ok ? "✓" : "✗"} ${Number(e.improvement).toFixed(2)}</span>`}
      <span class="m"><span class="chip ${e.origin === "teacher" ? "" : "accent"}">${e.origin === "teacher" ? "teacher" : esc(e.label)}</span>${esc(e.family)} · ${esc(e.rung)} · ${e.turns} turns${cached ? ' · <span class="cached" title="loaded"></span>' : ""}</span>
      ${loading ? `<span class="bar"><i style="width:${Math.round(100 * state.loading.fraction)}%"></i></span>` : ""}
    </li>`;
  }).join("") : `<li class="empty-note">No recording matches these filters.</li>`;
}

const openAny = (id) => (live.rec && id === live.rec.id ? live.showSession() : open(id));
$("recs").addEventListener("click", (e) => { const li = e.target.closest(".rec"); if (li) openAny(li.dataset.id); });
$("recs").addEventListener("keydown", (e) => {
  const li = e.target.closest(".rec");
  if (!li) return;
  if (e.key === "Enter") openAny(li.dataset.id);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); e.stopPropagation(); (e.key === "ArrowDown" ? li.nextElementSibling : li.previousElementSibling)?.focus(); }
});
$("f-origin").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  state.filters.origin = b.dataset.v;
  $("f-origin").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
  renderRecordings();
});
for (const [id, key] of [["f-family", "family"], ["f-rung", "rung"], ["f-outcome", "outcome"]]) {
  $(id).addEventListener("change", (e) => { state.filters[key] = e.target.value; renderRecordings(); });
}
$("f-wrist").addEventListener("click", () => { state.filters.wrist = !state.filters.wrist; $("f-wrist").classList.toggle("on", state.filters.wrist); renderRecordings(); });

// --------------------------------------------------------------------------- loading a recording
function overlay(which, title, fraction, detail) {
  for (const id of ["state-empty", "state-loading", "state-error"]) $(id).hidden = id !== which;
  if (which === "state-loading") {
    $("load-title").textContent = title;
    $("load-bar").style.width = `${Math.round(100 * fraction)}%`;
    $("load-detail").textContent = detail || "";
  }
}

async function open(id) {
  const rec = state.index.find((e) => e.id === id);
  if (!rec) return;
  pause();
  const token = (state.loading = { id, fraction: 0 });
  const progress = (title, fraction, detail) => {
    if (state.loading !== token) return;
    token.fraction = fraction;
    overlay("state-loading", title, fraction, detail);
    renderRecordings();
  };
  try {
    progress("Loading the recording", 0.02, rec.title);
    const base = `${DATA}/${rec.path}`;
    if (!state.cache.episodes.has(id)) {
      state.cache.episodes.set(id, fetch(`${base}/episode.json`).then((r) => { if (!r.ok) throw new Error(`episode.json: HTTP ${r.status}`); return r.json(); }));
    }
    const ep = await state.cache.episodes.get(id);
    const sceneUrl = `${DATA}/${ep.scene}`;
    if (!state.cache.scenes.has(sceneUrl)) {
      state.cache.scenes.set(sceneUrl, Scene.load(sceneUrl, `${DATA}/assets`, (p) =>
        progress("Loading the scene", 0.05 + 0.8 * (p.done / p.total), `${p.done} of ${p.total} files · ${fmtBytes(p.bytes)} (meshes and textures are shared between recordings)`)));
    }
    const scene = await state.cache.scenes.get(sceneUrl);
    const tlUrl = `${base}/${ep.timeline.file}`;
    if (!state.cache.timelines.has(tlUrl)) {
      let got = 0;
      state.cache.timelines.set(tlUrl, loadTimeline(tlUrl, ep.timeline.nq, (n) => {
        got += n;
        progress("Loading the state timeline", 0.85 + 0.15 * Math.min(1, got / (ep.bytes?.timeline || 1)), `${ep.timeline.frames} states · ${fmtBytes(got)}`);
      }));
    }
    const timeline = await state.cache.timelines.get(tlUrl);
    if (state.loading !== token) return;  // another recording was picked meanwhile
    state.loading = null;
    show({ rec, ep, scene, timeline, base: state.config.data_url ? `${state.config.data_url}/${rec.path}` : base });
    history.replaceState(null, "", `?${new URLSearchParams({ ...(params.get("data") ? { data: params.get("data") } : {}), r: id })}`);
  } catch (e) {
    if (state.loading !== token) return;
    state.loading = null;
    state.cache.episodes.delete(id);
    for (const [k, v] of state.cache.scenes) if (v instanceof Promise) v.catch(() => state.cache.scenes.delete(k));
    $("error-text").textContent = e.message;
    $("error-retry").onclick = () => open(id);
    overlay("state-error");
    renderRecordings();
  }
}

// Every recorded frame the model saw, with when it was taken and the turn that showed it to the model.
// Put a loaded recording (or a live session) on screen.
function show({ rec, ep, scene, timeline, base, frame = 0 }) {
  Object.assign(state, { rec, ep, scene, timeline, base, selection: null });
  gl.setScene(scene);
  scene.setQpos(timeline.row(0));
  if (!gl.failed) gl.frameFrom("top");
  overlay(null);
  $("crumb").innerHTML = `<b>${esc(rec.title)}</b> · ${esc(ep.task)} · seed ${ep.seed} · ${esc(ep.perturbation)}`;
  refresh(frame);
  renderSelection();
  window.__abcLoad = { id: rec.id, sceneBytes: scene.bytes, frames: timeline.n };
}

// Redraw everything that depends on the episode's turns and timeline (a live session grows).
function refresh(frame) {
  const { ep, timeline } = state;
  state.images = collectImages(ep);
  time.setEpisode(timeline.times[timeline.n - 1], timelineItems(ep, timeline));
  plots.setEpisode(timeline.times, ep.series);
  const r = ep.outcome.replayed;
  $("plot-outcome").innerHTML = r
    ? `<span class="chip ${r.success ? "ok" : "bad"}" title="The task's grade, settled at the end of the episode">${r.success ? "success" : "no success"} · ${Number(r.improvement).toFixed(2)}</span>`
    : `<span class="chip" title="Graded when the episode ends">running</span>`;
  renderStreams();
  renderRecordings();
  shown.turn = undefined;
  seek(frame);
}

function collectImages(ep) {
  const out = ep.reset_images.map((im) => ({ ...im, taken: 0, seenAt: 1 }));
  ep.turns.forEach((t) => t.images.forEach((im) => out.push({ ...im, taken: t.turn, seenAt: t.turn + 1 })));
  return out.filter((im) => im.time_s !== null && im.time_s !== undefined);
}

function frameAt(t) {
  const times = state.timeline.times;
  let lo = 0, hi = times.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (times[mid] <= t + 1e-6) lo = mid; else hi = mid - 1; }
  return lo;
}

function timelineItems(ep, tl) {
  const T = (f) => tl.times[Math.max(0, Math.min(tl.n - 1, f))];
  const items = [];
  for (const t of ep.turns) {
    if (!t.frames) continue;
    items.push({ row: "turns", kind: "span", t0: T(t.frames[0]), t1: T(t.frames[1]), label: String(t.turn),
      cls: t.comparison.verdict, title: `Turn ${t.turn} · ${t.status} · re-executed: ${t.comparison.verdict}`, sel: { kind: "turn", key: t.turn } });
    t.events.filter((e) => e.kind === "motion").forEach((e, k) => items.push({ row: "motions", kind: "span", t0: T(e.start), t1: T(e.end),
      cls: `motion ${e.status && e.status !== "ok" ? "bad" : ""}`, title: `Turn ${t.turn}, motion ${k + 1}: ${e.status}`, sel: { kind: "motion", key: `${t.turn}:${k}` } }));
  }
  for (const im of state.images) {
    if (!["top", "left_wrist", "right_wrist"].includes(im.camera)) continue;
    items.push({ row: im.camera, kind: "dotm", cls: "input", t0: im.time_s, title: `${im.camera} · ${im.label} · seen by the model at turn ${im.seenAt}`, sel: { kind: "image", key: im.path } });
  }
  const r = ep.outcome.replayed, last = ep.turns.filter((t) => t.frames).at(-1);
  if (last && r) {
    const label = r.terminal_reason === "agent_done" ? "done()" : r.terminal_reason;
    items.push({ row: "end", kind: "diamond", cls: r.success ? "ok" : "bad", t0: T(last.frames[1]), title: `${label} · ${r.success ? "success" : "no success"} · score ${Number(r.improvement).toFixed(2)}`, sel: { kind: "outcome", key: "end" } });
  }
  return items;
}

// --------------------------------------------------------------------------- seeking
function seekTime(t) { if (state.timeline) seek(frameAt(t)); }

function seek(f) {
  const tl = state.timeline;
  if (!tl) return;
  state.frame = Math.max(0, Math.min(tl.n - 1, Math.round(f)));
  state.scene.setQpos(tl.row(state.frame));
  const t = tl.times[state.frame];
  time.setCursor(t);
  plots.setFrame(state.frame);
  renderCameras();
  renderTurn();
  gl.request();
  const k = turnIndexAt(state.frame);
  $("readout").innerHTML = `${t.toFixed(2)} s <span class="muted">/ ${tl.times[tl.n - 1].toFixed(2)} s · frame ${state.frame + 1}/${tl.n}</span>`;
  $("readout-turn").textContent = k.inTurn >= 0 ? `turn ${k.turn + 1} of ${state.ep.turns.length}` : k.turn >= 0 ? `after turn ${k.turn + 1}` : "before the first cell";
}

function turnIndexAt(f) {
  const turns = state.ep.turns;
  const inTurn = turns.findIndex((t) => t.frames && f > t.frames[0] && f <= t.frames[1]);
  let turn = inTurn;
  if (turn < 0) turns.forEach((t, i) => { if (t.frames && t.frames[0] < f) turn = i; });
  return { inTurn, turn };
}

// --------------------------------------------------------------------------- camera views
function renderCameras() {
  const t = state.timeline ? state.timeline.times[state.frame] : 0;
  for (const cam of CAMERAS) {
    const recorded = state.images.filter((im) => im.camera === cam.stream && im.time_s <= t + 1e-6).at(-1);
    const live = (state.cameraMode[cam.stream] === "live" || !recorded) && !gl.failed;
    cam.shown = live ? null : recorded;
    cam.img.hidden = live || !recorded;
    cam.body.classList.toggle("gl", live);
    cam.target.enabled = live && Boolean(state.scene);
    if (!live && recorded && cam.img.dataset.src !== recorded.path) {
      cam.img.dataset.src = recorded.path;
      cam.img.src = recorded.url || `${state.base}/${recorded.path}`;
      cam.img.alt = `${cam.stream} ${recorded.label}: the frame the model saw at turn ${recorded.seenAt}`;
    }
    cam.tag.className = `tag ${live ? "live" : "input"}`;
    cam.tag.textContent = live ? "live" : "model input";
    if (!live && !recorded) { cam.tag.textContent = "model input"; cam.what.textContent = "the model has not looked through this camera yet"; continue; }
    cam.what.textContent = live
      ? (recorded ? "drawn from the recorded state" : "the model has not looked through this camera yet")
      : `${recorded.source === "re-executed" ? "re-rendered by the re-run · " : ""}${recorded.label} · ${recorded.time_s.toFixed(2)} s · seen at turn ${recorded.seenAt}`;
    cam.what.title = recorded && recorded.source === "re-executed"
      ? "This recording kept no images; the re-run rendered the same moment (its text matched the recording)" : "";
  }
}

// --------------------------------------------------------------------------- text views
const KW = /\b(def|return|if|elif|else|for|while|in|not|and|or|import|from|as|try|except|finally|with|lambda|None|True|False|break|continue|pass|raise|class|is)\b/;
function highlight(line) {
  const out = [];
  const re = /(#.*$)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*(?=\())|(\b[A-Za-z_]\w*\b)|(\s+)|(.)/g;
  let m;
  while ((m = re.exec(line))) {
    if (m[1]) out.push(`<span class="com">${esc(m[1])}</span>`);
    else if (m[2]) out.push(`<span class="str">${esc(m[2])}</span>`);
    else if (m[3]) out.push(`<span class="num">${m[3]}</span>`);
    else if (m[4]) out.push(KW.test(m[4]) ? `<span class="kw">${m[4]}</span>` : `<span class="fn">${m[4]}</span>`);
    else if (m[5]) out.push(KW.test(m[5]) && m[5].match(KW)[0] === m[5] ? `<span class="kw">${m[5]}</span>` : esc(m[5]));
    else out.push(esc(m[0]));
  }
  return out.join("");
}

// Cell lines that issue the k-th motion, when the cell's own robot.* calls match its motions one for one.
const MOTION_CALL = /\brobot\.(move|gripper|wait|home|move_joints)\s*\(/;
function motionLines(code, n) {
  const lines = code.split("\n");
  const calls = lines.map((l, i) => (MOTION_CALL.test(l) && !/^\s*#/.test(l) ? i : -1)).filter((i) => i >= 0);
  return calls.length === n && !/^\s*(for|while)\b/m.test(code) ? calls : null;
}

const shown = { turn: undefined, motion: undefined };
function renderTurn() {
  const { inTurn, turn } = turnIndexAt(state.frame);
  const t = turn >= 0 ? state.ep.turns[turn] : null;
  const motions = t ? t.events.filter((e) => e.kind === "motion") : [];
  const motion = inTurn >= 0 ? motions.findIndex((e) => state.frame >= e.start && state.frame <= e.end) : -1;
  if (shown.turn === turn && shown.motion === motion) return;
  const turnChanged = shown.turn !== turn;
  Object.assign(shown, { turn, motion });
  if (!t) {
    $("plan").innerHTML = `<span class="muted">Before the first cell. The model has the task and the top image; its first reply is turn 1.</span>`;
    $("cell").innerHTML = ""; $("result").innerHTML = ""; $("verdict").innerHTML = ""; $("cell-note").innerHTML = "";
    return;
  }
  if (turnChanged) $("plan").textContent = t.plan || (t.by === "you" ? "(you wrote this cell directly, with no plan)" : "(no plan text)");
  // The recorded line of each motion (the harness reports it); older recordings: the cell's own calls, if they match.
  const exact = t.motion_lines && t.motion_lines.length === motions.length;
  const lines = exact ? t.motion_lines.map((l) => (l ? l - 1 : -1)) : motionLines(t.cell, motions.length);
  const run = lines && motion >= 0 ? lines[motion] : -1;
  $("cell").innerHTML = t.cell.split("\n").map((l, i) => `<span class="l ${i === run ? "run" : ""}"><span>${highlight(l) || " "}</span></span>`).join("");
  $("cell-note").innerHTML = motions.length
    ? `<span class="chip" title="${run >= 0 || (lines && motion < 0) ? "The highlighted line issued the running motion" : "The running motion is marked in the result"}">${motion >= 0 ? `motion ${motion + 1}/${motions.length}` : `${motions.length} motion${motions.length > 1 ? "s" : ""}`}</span>` : "";
  let k = -1;
  $("result").innerHTML = (t.recorded || "").split("\n").map((l) => {
    const m = /^\s+(\d+)\. /.exec(l);
    if (m) k = Number(m[1]) - 1;
    const cls = m && k === motion ? "run" : "";
    const body = /status: ok\b/.test(l) ? `<span class="st-ok">${esc(l)}</span>` : /status: (error|timeout|unreachable|rejected|budget_exhausted)/.test(l)
      ? `<span class="st-bad">${esc(l)}</span>` : /^(stdout|stderr|error|motions \(\d+\)|physics steps|budget|shown images|fresh views)/.test(l) ? `<span class="sec">${esc(l)}</span>` : esc(l);
    return `<span class="l ${cls}">${body || " "}</span>`;
  }).join("");
  const v = t.comparison.verdict;
  const label = { same: "identical", rounding: "rounding", differs: "differs", live: "live" }[v] || v;
  $("verdict").innerHTML = v === "live" ? `<span class="chip accent" title="Executed in this session">live · ${esc(t.by || "you")}</span>` : `<button class="chip ${v === "same" ? "ok" : v === "rounding" ? "warn" : "bad"}" style="cursor:pointer" title="Re-executed here, this turn's ${esc(t.compared_on)} is ${esc(label)} to the recording. Click to compare.">re-run: ${label}</button>`;
  if (v !== "live") $("verdict").firstChild.onclick = () => select({ kind: "turn", key: t.turn });
}

// --------------------------------------------------------------------------- streams and selection
const STREAMS = [
  { key: "world", kind: "3D", view: "world", about: "The scene drawn in your browser: MuJoCo's WebAssembly build places every body from the recorded joint positions; three.js draws it. Not the model's input." },
  ...CAMERAS.map((c) => ({ key: c.title, kind: "2D", view: `cam-${c.stream}`, camera: c.stream, about: `The ${c.stream.replace("_", " ")} camera. Model input: the recorded frame the model saw. Live: the same camera drawn from the recorded state.` })),
  { key: "/turn/plan", kind: "TXT", view: "plan", about: "The text the model wrote before its code in this turn." },
  { key: "/turn/cell", kind: "PY", view: "cell", about: "The Python cell the model wrote; it runs in the harness's sandbox against the simulator." },
  { key: "/turn/result", kind: "LOG", view: "result", about: "What the cell printed and the harness reported, as the model read it in its next turn." },
  { key: "/series", kind: "PLT", view: "plots", about: "Gripper openings, tool heights above the table and the acting gripper's distance to the target, from the recorded state at every control step (34 ms)." },
];

function renderStreams() {
  const counts = {};
  for (const im of state.images) counts[im.camera] = (counts[im.camera] || 0) + 1;
  $("streams").innerHTML = STREAMS.map((s) => `<li class="stream ${state.selection?.kind === "stream" && state.selection.key === s.key ? "on" : ""}" tabindex="0" data-key="${esc(s.key)}">
    <span class="k">${s.kind}</span><span>${esc(s.key === "world" ? "/world" : s.key)}</span>
    <span class="n">${s.camera ? `${counts[s.camera] || 0} frames` : s.key === "/turn/cell" && state.ep ? `${state.ep.turns.length} turns` : ""}</span></li>`).join("");
}
$("streams").addEventListener("click", (e) => { const li = e.target.closest(".stream"); if (li) select({ kind: "stream", key: li.dataset.key }); });

function select(sel) {
  state.selection = sel;
  time.markSelection(sel);
  document.querySelectorAll(".view.selected").forEach((v) => v.classList.remove("selected"));
  if (sel?.kind === "stream") {
    const s = STREAMS.find((x) => x.key === sel.key);
    document.querySelector(`[data-view="${s.view}"]`)?.classList.add("selected");
  }
  renderStreams();
  renderSelection();
}
$("sel-clear").onclick = () => select(null);

const kv = (pairs) => `<dl class="kv">${pairs.filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`;
const thumb = (im) => `<figure data-img="${esc(im.path)}"><img src="${esc(im.url || `${state.base}/${im.path}`)}" alt="${esc(im.camera)} ${esc(im.label)}" loading="lazy"><figcaption>${esc(im.camera)} · ${esc(im.label)}</figcaption></figure>`;

function lineDiff(a, b) {
  const x = (a || "").split("\n"), y = (b || "").split("\n");
  const out = [];
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    if (x[i] === y[i]) out.push(esc(x[i]));
    else { if (x[i] !== undefined) out.push(`<del>- ${esc(x[i])}</del>`); if (y[i] !== undefined) out.push(`<ins>+ ${esc(y[i])}</ins>`); }
  }
  return out.join("\n");
}

function renderSelection() {
  const el = $("sel"), ep = state.ep, rec = state.rec;
  if (!ep) { el.innerHTML = `<p class="muted">Nothing selected.</p>`; return; }
  const sel = state.selection;
  if (!sel || sel.kind === "outcome") {
    const r = ep.outcome.recorded || {}, p = ep.outcome.replayed || {};
    if (ep.origin === "live") { el.innerHTML = live.describe(); return; }
    const verdicts = Object.entries(rec.verdicts).map(([k, n]) => `${n} ${k}`).join(", ");
    el.innerHTML = `
      <div class="kind"><span class="chip">recording</span><span class="chip ${ep.origin === "model" ? "accent" : ""}">${ep.origin === "model" ? esc(ep.label) : "scripted teacher"}</span></div>
      <h3>${esc(rec.title)}</h3><p class="story">${esc(rec.story)}</p>
      <div><h4>Task, as the model read it</h4><p class="quote">${esc(ep.instruction)}</p></div>
      <div><h4>Outcome</h4><table class="cmp"><tr><th></th><th>recorded</th><th>re-executed here</th></tr>
        <tr><td>success</td><td>${esc(r.success)}</td><td>${esc(p.success)}</td></tr>
        <tr><td>score</td><td>${r.improvement == null ? "–" : Number(r.improvement).toFixed(3)}</td><td>${Number(p.improvement).toFixed(3)}</td></tr>
        <tr><td>ended by</td><td>${esc(r.terminal_reason)}</td><td>${esc(p.terminal_reason)}</td></tr></table>
        ${p.done_message ? `<p class="quote" style="margin-top:8px">done(${esc(JSON.stringify(p.done_message))})</p>` : ""}</div>
      <div><h4>Episode</h4>${kv([["task", esc(ep.task)], ["family · rung", `${esc(rec.family)} · ${esc(rec.rung)}`], ["seed", ep.seed], ["perturbation", esc(ep.perturbation)],
        ["SDK profile", esc(ep.sdk_profile)], ["landing offset", ep.execution_offset_m ? `${(ep.execution_offset_m * 100).toFixed(1)} cm σ (training aid)` : "none"], ["turns", ep.turns.length]])}</div>
      <div><h4>Re-execution</h4>${kv([["contract", esc(ep.replay.contract)], ["turn results", esc(verdicts)], ["reset + all cells", `${ep.replay.wall_s} s on one CPU core`]])}</div>
      <div><h4>Download</h4>${kv([["state timeline", fmtBytes(ep.bytes.timeline)], ["scene", `${fmtBytes(ep.bytes.scene_with_assets)} (assets shared)`], ["model-input frames", fmtBytes(rec.bytes.images)]])}</div>`;
  } else if (sel.kind === "turn") {
    const t = ep.turns.find((x) => x.turn === sel.key);
    const seen = state.images.filter((im) => im.seenAt === t.turn);
    const taken = state.images.filter((im) => im.taken === t.turn);
    const v = t.comparison;
    el.innerHTML = `
      <div class="kind"><span class="chip">turn</span><span class="chip ${v.verdict === "same" ? "ok" : v.verdict === "rounding" ? "warn" : "bad"}">re-executed: ${esc(v.verdict)}</span></div>
      <h3>Turn ${t.turn} of ${ep.turns.length}</h3>
      ${kv([["cell status", esc(t.status)], ["sim time", t.frames ? `${state.timeline.times[t.frames[0]].toFixed(2)}–${state.timeline.times[t.frames[1]].toFixed(2)} s` : "–"],
        ["motions", t.events.filter((e) => e.kind === "motion").length],
        ["reply tokens", t.tokens ? `${t.tokens.reply} (Gemma 4 tokenizer)` : "–"],
        ["result text tokens", t.tokens ? `${t.tokens.observation_text} + ${taken.length} image${taken.length === 1 ? "" : "s"}` : "–"]])}
      <div><h4>The model saw (${seen.length})</h4><div class="thumbs">${seen.map(thumb).join("") || '<span class="muted">none</span>'}</div></div>
      <div><h4>This cell's pictures (${taken.length})</h4><div class="thumbs">${taken.map(thumb).join("") || '<span class="muted">none</span>'}</div></div>
      ${v.verdict === "live" ? `<div><h4>Live</h4><p class="muted" style="margin:0">Executed in this session by ${esc(t.by || "you")}.</p></div>` : `<div><h4>Recorded vs re-executed ${esc(t.compared_on)}</h4>${v.verdict === "same" ? `<p class="muted" style="margin:0">Identical, character for character.</p>`
        : `<div class="diff">${lineDiff(t.recorded, t.replayed)}</div>${v.max_number_gap !== undefined ? `<p class="muted">Largest number difference: ${v.max_number_gap.toFixed(4)}</p>` : ""}`}</div>`}`;
  } else if (sel.kind === "motion") {
    const [turn, k] = sel.key.split(":").map(Number);
    const t = ep.turns.find((x) => x.turn === turn), e = t.events.filter((x) => x.kind === "motion")[k];
    const line = (t.recorded || "").split("\n").find((l) => new RegExp(`^\\s+${k + 1}\\. `).test(l));
    el.innerHTML = `<div class="kind"><span class="chip">motion</span></div><h3>Turn ${turn}, motion ${k + 1}</h3>
      ${kv([["status", esc(e.status)], ["sim time", `${state.timeline.times[e.start].toFixed(2)}–${state.timeline.times[e.end].toFixed(2)} s`], ["states", e.end - e.start]])}
      ${line ? `<div><h4>As reported to the model</h4><p class="quote mono">${esc(line.trim())}</p></div>` : ""}`;
  } else if (sel.kind === "image") {
    const im = state.images.find((x) => x.path === sel.key);
    el.innerHTML = `<div class="kind"><span class="chip ok">model input</span></div><h3>${esc(im.camera)} · ${esc(im.label)}</h3>
      <img class="bigimg" src="${esc(im.url || `${state.base}/${im.path}`)}" alt="${esc(im.camera)} ${esc(im.label)}">
      ${kv([["taken", `${im.time_s.toFixed(2)} s, ${im.taken ? `by cell ${im.taken}` : "at reset"}`], ["seen by the model", `at turn ${im.seenAt}`], ["size", "640 × 480"],
        ["source", im.source === "re-executed" ? "rendered by the re-run (the recording kept no images)" : im.source === "live" ? "rendered in this live session" : "the recorded frame"],
        ["re-execution", im.matches_replay ? "took the same picture at this moment" : "took a different picture here"]])}`;
  } else if (sel.kind === "stream") {
    const s = STREAMS.find((x) => x.key === sel.key);
    el.innerHTML = `<div class="kind"><span class="chip">stream</span><span class="chip">${s.kind}</span></div><h3 class="mono">${esc(s.key === "world" ? "/world" : s.key)}</h3><p class="story">${esc(s.about)}</p>`;
  }
  el.querySelectorAll("[data-img]").forEach((f) => { f.onclick = () => { const im = state.images.find((x) => x.path === f.dataset.img); seekTime(im.time_s); select({ kind: "image", key: im.path }); }; });
}

// --------------------------------------------------------------------------- playback
let last = 0, clock = 0;
function tick(now) {
  if (!state.playing) return;
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  clock += dt * state.speed;
  const tl = state.timeline;
  if (clock >= tl.times[tl.n - 1]) {
    if (state.loop) clock = 0; else { seek(tl.n - 1); pause(); return; }
  }
  const f = frameAt(clock);
  if (f !== state.frame) seek(f);
  requestAnimationFrame(tick);
}
function play() {
  if (!state.timeline) return;
  if (state.frame >= state.timeline.n - 1) seek(0);
  state.playing = true; clock = state.timeline.times[state.frame]; last = 0;
  $("i-play").innerHTML = '<path d="M4 3h3v10H4zM9 3h3v10H9z"/>';
  requestAnimationFrame(tick);
}
function pause() { state.playing = false; $("i-play").innerHTML = '<path d="M4 2.5v11L13.5 8z"/>'; }
const toggle = () => (state.playing ? pause() : play());
function stepTurn(dir) {
  pause();
  const starts = state.ep.turns.filter((t) => t.frames).map((t) => t.frames[0] + 1);
  const f = state.frame;
  const next = dir > 0 ? starts.find((s) => s > f) : [0, ...starts].filter((s) => s < f).at(-1);
  seek(next ?? (dir > 0 ? state.timeline.n - 1 : 0));
}

$("b-play").onclick = toggle;
$("b-start").onclick = () => { pause(); seek(0); };
$("b-prev").onclick = () => { pause(); seek(state.frame - 1); };
$("b-next").onclick = () => { pause(); seek(state.frame + 1); };
$("b-prev-turn").onclick = () => stepTurn(-1);
$("b-next-turn").onclick = () => stepTurn(1);
$("speed").onchange = (e) => { state.speed = Number(e.target.value); };
$("b-loop").onclick = () => { state.loop = !state.loop; $("b-loop").classList.toggle("on", state.loop); };
$("wrap-toggle").onclick = () => { const on = $("cell").classList.toggle("wrap"); $("wrap-toggle").classList.toggle("on", on); };
$("reset-cam").onclick = () => { gl.frameFrom("top"); gl.request(); };

document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Escape") { toggleMax(viewport, null); $("help").hidden = true; relayout(); return; }
  if (!state.timeline) return;
  const handled = {
    " ": toggle, ArrowLeft: () => { pause(); seek(state.frame - (e.shiftKey ? 10 : 1)); }, ArrowRight: () => { pause(); seek(state.frame + (e.shiftKey ? 10 : 1)); },
    "[": () => stepTurn(-1), "]": () => stepTurn(1), Home: () => { pause(); seek(0); }, End: () => { pause(); seek(state.timeline.n - 1); },
  }[e.key];
  if (handled) { e.preventDefault(); handled(); }
});

// --------------------------------------------------------------------------- chrome
$("help-btn").onclick = () => { $("help").hidden = !$("help").hidden; };
document.addEventListener("click", (e) => { if (!e.target.closest("#help, #help-btn")) $("help").hidden = true; });
if (storage.get("abc-intro-closed")) $("intro").hidden = true;
$("intro-close").onclick = () => { $("intro").hidden = true; storage.set("abc-intro-closed", "1"); relayout(); };
$("toggle-left").onclick = () => { $("workspace").classList.toggle("left-closed"); relayout(); };
$("toggle-right").onclick = () => { $("workspace").classList.toggle("right-closed"); relayout(); };

const live = new Live({ show, refresh, select, overlay, seek: (f) => seek(f), play: () => play(), get state() { return state; } });
window.__abc = { seek, select, get frame() { return state.frame; }, get n() { return state.timeline?.n; }, state, gl };
renderSelection();
loadIndex();
