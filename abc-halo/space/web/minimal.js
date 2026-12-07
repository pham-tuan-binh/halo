// The default view: the stage (the 3D scene drawn from the recorded state), one reading column (what the model
// saw, its plan, its code, the result) and one timeline row. Everything else is one click away: the episode
// menu, the "..." menu (stepping, speed, the expanded timeline, plots, details, the advanced view), and
// "Take the controls", where the column becomes a code editor run against the real simulator.
import { GLViews } from "./engine.js";
import { LiveClient, Recordings, api, collectImages, esc, frameAt, highlightPython, loadConfig, params, runningMotion, turnAt } from "./data.js";
import { Strip } from "./strip.js";
import { TimePanel } from "./timepanel.js";
import { Plots } from "./plots.js";

const $ = (id) => document.getElementById(id);
const CAPTIONS = {
  free: "Drawn in your browser from the recorded state · not the model's input",
  top: "The top camera, drawn in your browser · the model's own frame is on the right",
  left: "The left wrist camera, drawn in your browser · the model's own frames are on the right",
  right: "The right wrist camera, drawn in your browser · the model's own frames are on the right",
};
const VERDICT = { same: "re-run identical", rounding: "re-run differs only by rounding", differs: "re-run differs", live: "run live" };
const STARTER = "s = robot.state()\nprint(s)";

const state = {
  config: {}, recordings: null, index: [], filter: "all", rec: null, ep: null, scene: null, timeline: null, base: "",
  images: [], frame: 0, playing: false, speed: 1, loop: false, choice: null, mode: "view", busy: false, message: "",
};
const live = new LiveClient();

// --------------------------------------------------------------------------- stage
const stage = $("stage"), stageBody = $("stage-body");
const gl = new GLViews($("gl"), stage);
gl.attachControls(stageBody);
const target = { el: stageBody, camera: "free", enabled: true };
gl.targets.push(target);
if (gl.failed) {
  $("caption").textContent = "This browser could not start WebGL, so the 3D view is off; the frames, plan and code still work.";
}
$("cams").addEventListener("click", (e) => {
  const cam = e.target.closest("button")?.dataset.cam;
  if (!cam) return;
  target.camera = cam;
  $("cams").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.cam === cam));
  $("cams").classList.toggle("pinned", cam !== "free");
  $("caption").textContent = CAPTIONS[cam];
  gl.request();
});

function stageState(text, fraction, detail) {
  const s = $("state");
  s.hidden = text === null;
  if (text === null) return;
  $("state-text").textContent = text;
  $("state-bar").style.width = `${Math.round(100 * (fraction || 0))}%`;
  $("state-bar").parentElement.hidden = fraction === undefined;
  $("state-detail").textContent = detail || "";
}

const strip = new Strip($("track"), (t) => { pause(); seekTime(t); });
const plots = new Plots($("plot"), (t) => seekTime(t));
let expanded = null;  // the multi-row TimePanel, built when first asked for

// --------------------------------------------------------------------------- episodes
async function start() {
  state.config = await loadConfig();
  state.recordings = new Recordings(state.config);
  $("take").disabled = !state.config.live;
  $("take").title = state.config.live ? "Write the next cell yourself, in the real simulator" : "This copy is static: running cells needs the Space's simulator";
  try {
    state.index = await state.recordings.index();
  } catch (e) {
    stageState("No episodes to show here.", undefined, e.message);
    $("pick-title").textContent = "No episodes";
    return;
  }
  const wanted = state.index.find((e) => e.id === params.get("r")) || state.index[0];
  if (wanted) open(wanted.id, Number(params.get("t")) || 0);
}

async function open(id, atTime = 0) {
  const rec = state.index.find((e) => e.id === id);
  if (!rec) return;
  pause();
  closeMenus();
  const token = (state.loading = id);
  try {
    const view = await state.recordings.load(rec, (text, f, detail) => { if (state.loading === token) stageState(text, f, detail); });
    if (state.loading !== token) return;
    state.mode = "view";
    show(view, null, atTime);
    const q = new URLSearchParams({ ...(params.get("data") ? { data: params.get("data") } : {}), r: id });
    history.replaceState(null, "", `?${q}`);
    $("advanced").href = `./advanced.html?${q}`;
  } catch (e) {
    if (state.loading !== token) return;
    stageState("This episode could not be loaded.", undefined, e.message);
  } finally {
    if (state.loading === token) state.loading = null;
  }
}

function show(view, frame = null, atTime = 0) {
  Object.assign(state, view, { choice: null });
  gl.setScene(view.scene);
  view.scene.setQpos(view.timeline.row(0));
  if (!gl.failed) gl.frameFrom("top");
  stageState(null);
  refresh(frame ?? frameAt(view.timeline.times, atTime));
  window.__abcLoad = { id: view.rec.id, frames: view.timeline.n };
}

// Redraw what depends on the episode's turns (a live session grows).
function refresh(frame) {
  const { ep, timeline } = state;
  const T = (f) => timeline.times[Math.max(0, Math.min(timeline.n - 1, f))];
  state.images = collectImages(ep);
  const turns = ep.turns.filter((t) => t.frames).map((t) => ({ t0: T(t.frames[0]), t1: T(t.frames[1]) }));
  const r = ep.outcome.replayed, last = ep.turns.filter((t) => t.frames).at(-1);
  strip.set({
    duration: timeline.times[timeline.n - 1],
    turns,
    ticks: state.images.map((im) => im.time_s),
    end: r && last ? { t: T(last.frames[1]), ok: r.success } : null,
  });
  $("t-end").textContent = `${timeline.times[timeline.n - 1].toFixed(1)} s`;
  if (expanded) expanded.setEpisode(timeline.times[timeline.n - 1], expandedItems());
  if (ep.series) plots.setEpisode(timeline.times, ep.series);
  renderPicker();
  shown = {};
  seek(frame);
}

// --------------------------------------------------------------------------- the episode menu
function who(e) { return e.origin === "teacher" ? "teacher" : e.origin === "live" ? "you" : `model ${e.label}`; }
function mark(e) {
  if (e.improvement == null) return `<span class="mark live">●</span>`;
  return e.success ? `<span class="mark ok" aria-label="succeeded">✓</span>` : `<span class="mark bad" aria-label="failed">✗</span>`;
}

function renderPicker() {
  const rec = state.rec;
  $("pick-mark").outerHTML = `<span class="mark ${rec.improvement == null ? "live" : rec.success ? "ok" : "bad"}" id="pick-mark">${rec.improvement == null ? "●" : rec.success ? "✓" : "✗"}</span>`;
  $("pick-title").textContent = rec.title;
  $("pick-who").textContent = who(rec);
}

function listed() {
  const f = state.filter;
  const all = [...(live.session ? [live.rec] : []), ...state.index];
  return all.filter((e) => f === "all" || (f === "teacher" && e.origin === "teacher") || (f === "model" && e.origin === "model")
    || (f === "ok" && e.success) || (f === "bad" && e.improvement != null && !e.success));
}

function renderMenu() {
  const items = listed();
  $("rec-list").innerHTML = items.length ? items.map((e) => `<li role="option" data-id="${esc(e.id)}" class="${e.id === state.rec?.id ? "on" : ""}" aria-selected="${e.id === state.rec?.id}">
      ${mark(e)}<span class="t">${esc(e.title)}</span><span class="who">${esc(who(e))}</span>
      ${e.story ? `<span class="s">${esc(e.story)}</span>` : ""}</li>`).join("")
    : `<li class="none">No episode matches.</li>`;
}

function openMenu(menu, anchor, align = "left") {
  closeMenus();
  menu.hidden = false;
  const r = anchor.getBoundingClientRect(), m = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(8, Math.min(innerWidth - m.width - 8, align === "left" ? r.left : r.right - m.width))}px`;
  menu.style.top = r.top > innerHeight / 2 ? `${r.top - m.height - 8}px` : `${r.bottom + 6}px`;
  anchor.setAttribute("aria-expanded", "true");
}
function closeMenus() {
  for (const id of ["recmenu", "more"]) $(id).hidden = true;
  for (const id of ["picker", "more-btn"]) $(id).setAttribute("aria-expanded", "false");
}

$("picker").onclick = () => {
  if (!$("recmenu").hidden) return closeMenus();
  renderMenu();
  openMenu($("recmenu"), $("picker"));
  $("rec-list").querySelector("li.on, li")?.classList.add("focus");
};
$("rec-filters").addEventListener("click", (e) => {
  const f = e.target.closest("button")?.dataset.f;
  if (!f) return;
  state.filter = f;
  $("rec-filters").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.f === f));
  renderMenu();
});
$("rec-list").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li) return;
  if (li.dataset.id === "live") { closeMenus(); showLive(); } else open(li.dataset.id);
});
$("recmenu").addEventListener("keydown", (e) => {
  const items = [...$("rec-list").querySelectorAll("li[data-id]")];
  const i = items.findIndex((li) => li.classList.contains("focus"));
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    items[i]?.classList.remove("focus");
    const next = items[Math.max(0, Math.min(items.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
    next?.classList.add("focus"); next?.scrollIntoView({ block: "nearest" });
  }
  if (e.key === "Enter" && items[i]) items[i].click();
});

// --------------------------------------------------------------------------- the "..." menu
$("more-btn").onclick = () => ($("more").hidden ? openMenu($("more"), $("more-btn"), "right") : closeMenus());
$("more").addEventListener("click", (e) => {
  const speed = e.target.closest("[data-s]")?.dataset.s;
  if (speed) {
    state.speed = Number(speed);
    $("speeds").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.s === speed));
    return;
  }
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (!act || !state.timeline) return;
  ({
    "prev-turn": () => stepTurn(-1), "next-turn": () => stepTurn(1),
    prev: () => { pause(); seek(state.frame - 1); }, next: () => { pause(); seek(state.frame + 1); },
    loop: () => { state.loop = !state.loop; $("loop-state").textContent = state.loop ? "on" : "off"; },
    expand: () => toggleExpand(), plots: () => { $("plots").hidden = !$("plots").hidden; plots.draw(); },
    details: () => openDrawer(),
  })[act]();
  if (!["loop", "prev", "next", "prev-turn", "next-turn"].includes(act)) closeMenus();
});
$("plots-close").onclick = () => { $("plots").hidden = true; };

function expandedItems() {
  const { ep, timeline } = state;
  const T = (f) => timeline.times[Math.max(0, Math.min(timeline.n - 1, f))];
  const items = [];
  for (const t of ep.turns.filter((x) => x.frames)) {
    items.push({ row: "turns", kind: "span", t0: T(t.frames[0]), t1: T(t.frames[1]), label: String(t.turn), cls: t.comparison.verdict });
    t.events.filter((e) => e.kind === "motion").forEach((e) => items.push({ row: "motions", kind: "span", t0: T(e.start), t1: T(e.end), cls: `motion ${e.status && e.status !== "ok" ? "bad" : ""}` }));
  }
  for (const im of state.images) items.push({ row: im.camera, kind: "dotm", cls: "input", t0: im.time_s, title: `${im.camera} · ${im.label}` });
  return items;
}

function toggleExpand() {
  const el = $("expand");
  el.hidden = !el.hidden;
  if (!el.hidden && !expanded) {
    expanded = new TimePanel($("tp-labels"), $("tp-tracks"), {
      onSeekTime: (t) => { pause(); seekTime(t); }, onSelect: () => {},
      names: { turns: "Turns", motions: "Motions", top: "Top camera", left_wrist: "Left wrist", right_wrist: "Right wrist", end: "End" },
    });
  }
  if (!el.hidden) { expanded.setEpisode(state.timeline.times[state.timeline.n - 1], expandedItems()); expanded.setCursor(state.timeline.times[state.frame]); }
}

// --------------------------------------------------------------------------- seeking and the column
function seekTime(t) { if (state.timeline) seek(frameAt(state.timeline.times, t)); }

let shown = {};
function seek(f) {
  const tl = state.timeline;
  if (!tl) return;
  state.frame = Math.max(0, Math.min(tl.n - 1, Math.round(f)));
  state.scene.setQpos(tl.row(state.frame));
  gl.request();
  const t = tl.times[state.frame];
  const { inTurn, turn } = turnAt(state.ep, state.frame);
  strip.mark(t, turn);
  $("t-now").textContent = `${t.toFixed(1)} s`;
  plots.setFrame(state.frame);
  if (expanded && !$("expand").hidden) expanded.setCursor(t);
  renderColumn(turn, inTurn >= 0);
}

// The task's first sentence: what to do. The success criteria that follow are in Details.
// Full tasks put the request after "Task:" (and run into the next sentence without a full stop).
function goal(text) {
  const m = text.match(/Task:\s*(.+?)(?:\.(?=\s|$)|\s(?=[A-Z][a-z]))/);
  const g = m ? m[1] : (text.match(/^.*?[.!?](?=\s|$)/) || [text])[0];
  return g.charAt(0).toUpperCase() + g.slice(1).replace(/[^.!?]$/, "$&.");
}
const words = (camera) => ({ top: "top camera", left_wrist: "left wrist camera", right_wrist: "right wrist camera" })[camera] || camera;
function describe(im) {
  const l = im.label || "";
  const when = l === "auto:reset" ? "at the start" : l.startsWith("auto:") ? l.slice(5) : l === "wrist" ? "a look before closing" : `shown by the cell as “${l}”`;
  const how = im.source === "re-executed" ? " · re-rendered by the re-run (this recording kept no images)" : im.source === "live" ? "" : "";
  return `${words(im.camera)} · ${when}${how}`;
}

function renderColumn(turn, running) {
  if (state.mode === "live") return renderLive(turn, running);
  const ep = state.ep;
  const t = turn >= 0 ? ep.turns[turn] : null;
  const atEnd = state.frame >= state.timeline.n - 1 || (!running && turn === ep.turns.length - 1 && ep.outcome.replayed);
  const { k, line } = t ? runningMotion(t, state.frame, running) : { k: -1, line: -1 };
  const key = `${turn}|${k}|${state.choice}|${atEnd}`;
  if (shown.key === key) return;
  shown.key = key;
  // Before writing turn k the model saw the frames with seenAt == k; after its last cell, those that came back.
  const seenAt = t && atEnd && !running ? turn + 2 : Math.max(1, turn + 1);
  const seen = state.images.filter((im) => im.seenAt === seenAt);
  const main = seen.find((im) => im.path === state.choice) || seen.find((im) => /wrist/.test(im.camera)) || seen.at(-1);
  const src = (im) => esc(im.url || `${state.base}/${im.path}`);
  const blocks = [];
  blocks.push(`<section><p class="goal">${esc(goal(ep.instruction))}</p></section>`);
  if (main) {
    blocks.push(`<section class="seen"><p class="label">${t ? (atEnd && !running ? "What the model saw after its last cell" : `What the model saw before turn ${turn + 1} of ${ep.turns.length}`) : "What the model saw first"}</p>
      <img class="main" src="${src(main)}" alt="${esc(describe(main))}">
      ${seen.length > 1 ? `<div class="thumbs">${seen.map((im) => `<button data-path="${esc(im.path)}" class="${im === main ? "on" : ""}" title="${esc(describe(im))}"><img src="${src(im)}" alt=""></button>`).join("")}</div>` : ""}
      <p class="cap">${esc(describe(main))}</p></section>`);
  }
  if (!t) {
    blocks.push(`<section><p class="empty">The model has not written anything yet. Press play, or drag the timeline.</p></section>`);
  } else {
    blocks.push(`<section><p class="label">Plan</p><p class="plan">${esc(t.plan || (t.by === "you" ? "You wrote this cell directly." : "No plan text in this turn."))}</p></section>`);
    blocks.push(`<section><p class="label">Code</p><pre class="code">${t.cell.split("\n").map((l, i) => `<span class="l${i === line ? " run" : ""}">${highlightPython(l) || " "}</span>`).join("")}</pre>
      <details class="result"><summary>Result: ${esc(t.status || "")} · ${esc(VERDICT[t.comparison.verdict] || t.comparison.verdict)}</summary><pre>${esc(t.recorded || "")}</pre></details></section>`);
  }
  if (atEnd && ep.outcome.replayed) {
    const r = ep.outcome.replayed;
    blocks.push(`<section><p class="label">Outcome</p><p class="outcome"><span class="mark ${r.success ? "ok" : "bad"}">${r.success ? "✓" : "✗"}</span>${r.success ? "Success" : "No success"} · score ${Number(r.improvement).toFixed(2)}${r.done_message ? `<br><span class="task">The model ended with done(“${esc(r.done_message)}”).</span>` : ""}</p></section>`);
  }
  $("col").innerHTML = blocks.join("");
  $("col").querySelectorAll(".thumbs button").forEach((b) => { b.onclick = () => { state.choice = b.dataset.path; renderColumn(turn, running); }; });
  // While playing, follow the running line; otherwise a turn is read from its top.
  const run = $("col").querySelector(".l.run");
  if (state.playing && run) run.scrollIntoView({ block: "nearest" });
  else if (shown.turn !== turn) $("col").scrollTop = 0;
  shown.turn = turn;
}

// --------------------------------------------------------------------------- details
function openDrawer() {
  const { ep, rec } = state;
  const { turn } = turnAt(ep, state.frame);
  const t = turn >= 0 ? ep.turns[turn] : null;
  const r = ep.outcome.recorded || {}, p = ep.outcome.replayed || {};
  const fmt = (v) => (v == null ? "–" : typeof v === "number" ? v.toFixed(3) : String(v));
  $("drawer-body").innerHTML = `
    <h3>${esc(rec.title)}</h3>${rec.story ? `<p class="task">${esc(rec.story)}</p>` : ""}
    <h4>Task, as the model read it</h4><p>${esc(ep.instruction)}</p>
    <h4>Episode</h4><dl>
      <dt>Written by</dt><dd>${esc(who(rec))}</dd><dt>Task</dt><dd>${esc(ep.task)}</dd>
      <dt>Seed</dt><dd>${ep.seed}</dd><dt>Perturbation</dt><dd>${esc(ep.perturbation)}</dd>
      <dt>SDK profile</dt><dd>${esc(ep.sdk_profile)}</dd><dt>Turns</dt><dd>${ep.turns.length}</dd></dl>
    ${ep.origin !== "live" ? `<h4>Recorded, and re-executed here</h4><table>
      <tr><th></th><th>recorded</th><th>re-executed</th></tr>
      <tr><td>success</td><td>${fmt(r.success)}</td><td>${fmt(p.success)}</td></tr>
      <tr><td>score</td><td>${fmt(r.improvement)}</td><td>${fmt(p.improvement)}</td></tr>
      <tr><td>ended by</td><td>${fmt(r.terminal_reason)}</td><td>${fmt(p.terminal_reason)}</td></tr></table>
      <p class="task" style="margin-top:8px">Every turn's result: ${esc(Object.entries(rec.verdicts || {}).map(([k, n]) => `${n} ${VERDICT[k] || k}`).join(", "))}.</p>` : ""}
    ${t ? `<h4>Turn ${t.turn}</h4><dl>
      <dt>Cell status</dt><dd>${esc(t.status)}</dd>
      ${t.tokens ? `<dt>Reply</dt><dd>${t.tokens.reply} tokens (Gemma 4 tokenizer)</dd><dt>Result text</dt><dd>${t.tokens.observation_text} tokens + ${t.images.length} image${t.images.length === 1 ? "" : "s"}</dd>` : ""}
      <dt>Re-run</dt><dd>${esc(VERDICT[t.comparison.verdict] || t.comparison.verdict)}</dd></dl>
      ${t.comparison.verdict !== "same" && t.replayed ? `<h4>Re-executed result</h4><pre>${esc(t.replayed)}</pre>` : ""}` : ""}`;
  $("drawer").hidden = false; $("scrim").hidden = false;
}
const closeDrawer = () => { $("drawer").hidden = true; $("scrim").hidden = true; };
$("drawer-close").onclick = closeDrawer;
$("scrim").onclick = () => { closeDrawer(); $("take-dialog").hidden = true; };

// --------------------------------------------------------------------------- take the controls
$("take").onclick = async () => {
  closeMenus();
  const rec = state.mode === "view" ? state.rec : null;
  const { turn } = state.ep ? turnAt(state.ep, state.frame) : { turn: -1 };
  const before = Math.max(1, turn + 1);
  $("from-rec").disabled = !rec;
  $("from-rec-label").innerHTML = !rec ? "From an episode (open one first)" : before === 1
    ? "From the start of this episode's scene: you write turn 1"
    : `From this moment: the recorded turns 1 to ${before - 1} run again, then you write turn ${before}`;
  $("from-rec").checked = Boolean(rec); $("from-fresh").checked = !rec;
  $("from-rec").dataset.turn = before;
  if (!$("fresh-task").options.length) {
    const { tasks } = await api("./api/tasks", null, "GET").catch(() => ({ tasks: [] }));
    $("fresh-task").innerHTML = tasks.map((t) => `<option>${esc(t.name)}</option>`).join("");
  }
  if (rec) $("fresh-task").value = rec.task;
  $("take-err").textContent = "";
  $("take-dialog").hidden = false; $("scrim").hidden = false;
};
$("take-cancel").onclick = () => { $("take-dialog").hidden = true; $("scrim").hidden = true; };
$("take-start").onclick = async () => {
  const body = $("from-rec").checked
    ? { recording: state.rec.id, turn: Number($("from-rec").dataset.turn) }
    : { task: $("fresh-task").value, seed: Number($("fresh-seed").value) || 0, perturbation: "mild" };
  $("take-dialog").hidden = true; $("scrim").hidden = true;
  pause();
  try {
    const view = await live.start(body, (text, f, detail) => stageState(text, f, detail));
    state.mode = "live";
    state.message = "";
    show(view, view.timeline.n - 1);
  } catch (e) {
    stageState("The simulator could not start this session.", undefined, e.message);
  }
};

function showLive() {
  if (!live.session) return;
  state.mode = "live";
  show(live.view(), live.timeline.n - 1);
}

function renderLive(turn, running) {
  const ep = state.ep;
  const t = turn >= 0 ? ep.turns[turn] : null;
  const latest = ep.turns.length - 1;
  const { line } = t ? runningMotion(t, state.frame, running) : { line: -1 };
  const key = `live|${turn}|${line}|${state.busy}|${state.message}|${ep.turns.length}|${live.done}`;
  if (shown.key === key) return;
  const draft = $("editor") ? $("editor").value : STARTER;
  shown.key = key;
  const canTeacher = live.teacherCanPlay(), model = state.config.model || { state: "off" };
  const viewing = t && turn !== latest;
  $("col").innerHTML = `
    <section><p class="status">${state.busy ? `<span class="spin"></span>${esc(state.busy)}` : esc(state.message) || (live.done
      ? `The episode has ended (${esc(ep.outcome.replayed?.terminal_reason)}). Start a new session from Take the controls.`
      : live.session ? `Your session on ${esc(ep.task)}, turn ${ep.turns.length + 1} next. It ends after ${Math.round((state.config.limits?.idle_timeout_s || 300) / 60)} minutes idle.` : "The session has ended.")}</p></section>
    <section><p class="goal">${esc(goal(ep.instruction))}</p></section>
    <section><p class="label">Your next cell</p>
      <textarea id="editor" class="editor" spellcheck="false" autocapitalize="off" aria-label="Python cell">${esc(draft)}</textarea>
      <div class="acts"><button class="primary" id="run" ${!live.session || live.done || state.busy ? "disabled" : ""}>Run</button>
        <button class="quiet" id="run-teacher" ${!canTeacher || state.busy ? "disabled" : ""} title="${canTeacher ? "The scripted teacher writes and runs the next turn" : "The teacher plays an episode only from its start: begin a fresh scene and let it play every turn"}">Let the teacher play</button>
        <button class="quiet" id="run-model" ${!live.session || live.done || state.busy || model.state === "off" ? "disabled" : ""} title="${esc(model.detail || "")}">Ask the model</button></div></section>
    ${t ? `<section><p class="label">${viewing ? `Turn ${turn + 1}` : `Turn ${turn + 1}, by ${esc(t.by)}`}</p>
      ${t.plan ? `<p class="plan">${esc(t.plan)}</p>` : ""}
      <pre class="code">${t.cell.split("\n").map((l, i) => `<span class="l${i === line ? " run" : ""}">${highlightPython(l) || " "}</span>`).join("")}</pre>
      <details class="result" open><summary>Result: ${esc(t.status)}</summary><pre>${esc(t.recorded || "")}</pre></details>
      ${t.images.length ? `<div class="seen"><p class="label">What the model would see next</p><div class="thumbs">${t.images.map((im) => `<a href="${esc(im.url || `${state.base}/${im.path}`)}" target="_blank" rel="noopener" title="${esc(describe(im))}"><img src="${esc(im.url || `${state.base}/${im.path}`)}" alt="${esc(describe(im))}"></a>`).join("")}</div></div>` : ""}</section>` : ""}`;
  const ed = $("editor");
  ed.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); step("cell"); }
    if (e.key === "Tab") { e.preventDefault(); ed.setRangeText("    ", ed.selectionStart, ed.selectionEnd, "end"); }
  });
  $("run").onclick = () => step("cell");
  $("run-teacher").onclick = () => step("teacher");
  $("run-model").onclick = () => step("model");
}

async function step(kind) {
  if (state.busy || !live.session) return;
  const code = $("editor")?.value || "";
  state.busy = { cell: "Running your cell in the sandbox", teacher: "The teacher is writing and running its turn", model: "Asking the model, then running its cell" }[kind];
  state.message = "";
  shown = {};
  renderColumn(state.ep.turns.length - 1, false);
  try {
    const from = await live.step(kind, code);
    state.busy = false;
    refresh(from);
    play();
  } catch (e) {
    state.busy = false;
    state.message = e.message;
    shown = {};
    renderColumn(turnAt(state.ep, state.frame).turn, false);
  }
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
  const f = frameAt(tl.times, clock);
  if (f !== state.frame) seek(f);
  requestAnimationFrame(tick);
}
function play() {
  if (!state.timeline) return;
  if (state.frame >= state.timeline.n - 1) seek(0);
  state.playing = true; clock = state.timeline.times[state.frame]; last = 0;
  $("play-icon").innerHTML = '<path d="M4 3h3v10H4zM9 3h3v10H9z"/>';
  $("play").setAttribute("aria-label", "Pause");
  requestAnimationFrame(tick);
}
function pause() {
  state.playing = false;
  $("play-icon").innerHTML = '<path d="M4 2.5v11L13.5 8z"/>';
  $("play").setAttribute("aria-label", "Play");
}
const toggle = () => (state.playing ? pause() : play());
function stepTurn(dir) {
  pause();
  const starts = state.ep.turns.filter((t) => t.frames).map((t) => t.frames[0] + 1);
  const next = dir > 0 ? starts.find((s) => s > state.frame) : [0, ...starts].filter((s) => s < state.frame).at(-1);
  seek(next ?? (dir > 0 ? state.timeline.n - 1 : 0));
}
$("play").onclick = toggle;

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closeMenus(); closeDrawer(); $("take-dialog").hidden = true; $("scrim").hidden = true; return; }
  if (e.target.closest("input, select, textarea, #recmenu") || e.metaKey || e.ctrlKey || e.altKey || !state.timeline) return;
  const act = {
    " ": toggle, ArrowLeft: () => { pause(); seek(state.frame - (e.shiftKey ? 10 : 1)); }, ArrowRight: () => { pause(); seek(state.frame + (e.shiftKey ? 10 : 1)); },
    "[": () => stepTurn(-1), "]": () => stepTurn(1), Home: () => { pause(); seek(0); }, End: () => { pause(); seek(state.timeline.n - 1); },
  }[e.key];
  if (act) { e.preventDefault(); act(); }
});
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest(".menu, #picker, #more-btn")) closeMenus();
});

window.__abc = { seek, get frame() { return state.frame; }, get n() { return state.timeline?.n; }, state, gl, open };
start();
