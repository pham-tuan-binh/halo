// Episode page: load one episode bundle, scrub its state timeline in the browser, show the turn under the slider.
import { Scene, View, loadTimeline } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const root = params.get("root") || ".";
const episodePath = params.get("episode");

const view = new View($("view"));
const cache = { scenes: new Map(), timelines: new Map() };
let ep = null, scene = null, timeline = null, frame = 0, playing = false, speed = 1;
const stats = { forwardMs: 0, drawMs: 0, fps: 0 };

function showLoading(text, fraction, detail) {
  $("loading").hidden = false;
  $("loading-text").textContent = text;
  $("loading-bar").value = fraction;
  $("loading-detail").textContent = detail || "";
}

function showError(message) {
  $("loading").hidden = true;
  $("error").hidden = false;
  $("error").textContent = `Could not load this episode: ${message}`;
}

const mb = (b) => `${(b / 1e6).toFixed(1)} MB`;

async function open(path) {
  $("error").hidden = true;
  const t0 = performance.now();
  showLoading("Loading episode", 0);
  ep = await (await fetch(`${root}/${path}/episode.json`)).json();
  $("episode-title").textContent = `${ep.task} · seed ${ep.seed} · ${ep.perturbation}`;
  const sceneUrl = `${root}/${ep.scene}`;
  if (!cache.scenes.has(sceneUrl)) {
    cache.scenes.set(sceneUrl, Scene.load(sceneUrl, `${root}/assets`, (p) =>
      showLoading("Loading scene", p.done / p.total, `${p.done} of ${p.total} files · ${mb(p.bytes)}`)));
  }
  const t1 = performance.now();
  scene = await cache.scenes.get(sceneUrl);
  const sceneMs = performance.now() - t1;
  const tlUrl = `${root}/${path}/${ep.timeline.file}`;
  if (!cache.timelines.has(tlUrl)) {
    let got = 0;
    cache.timelines.set(tlUrl, loadTimeline(tlUrl, ep.timeline.nq, (n) => {
      got += n;
      showLoading("Loading state timeline", ep.bytes ? got / ep.bytes.timeline : 0, mb(got));
    }));
  }
  timeline = await cache.timelines.get(tlUrl);
  view.setScene(scene);
  $("loading").hidden = true;
  $("scrub").max = String(timeline.n - 1);
  drawTurnMarks();
  renderOutcome();
  if (!view.framed) { scene.setQpos(timeline.row(0)); view.frameFrom("top"); view.framed = true; }
  window.__abcLoad = { totalMs: performance.now() - t0, sceneMs, sceneBytes: scene.bytes, frames: timeline.n };
  seek(0);
}

// --------------------------------------------------------------------------- timeline
function turnAt(f) {
  return ep.turns.findIndex((t) => t.frames && f >= t.frames[0] && f <= t.frames[1]);
}

function lastTurnBefore(f) {
  let k = -1;
  ep.turns.forEach((t, i) => { if (t.frames && t.frames[0] <= f) k = i; });
  return k;
}

function drawTurnMarks() {
  const box = $("turn-marks");
  box.innerHTML = "";
  ep.turns.forEach((t, i) => {
    if (!t.frames) return;
    const span = document.createElement("div");
    span.className = `turn-span ${t.comparison.verdict}`;
    span.style.left = `${(100 * t.frames[0]) / (timeline.n - 1)}%`;
    span.style.width = `${(100 * (t.frames[1] - t.frames[0])) / (timeline.n - 1)}%`;
    span.title = `Turn ${i + 1}: ${t.comparison.verdict}`;
    span.textContent = String(i + 1);
    span.onclick = () => seek(t.frames[0]);
    box.appendChild(span);
    for (const e of t.events.filter((e) => e.kind === "look")) {
      const tick = document.createElement("div");
      tick.className = "look-tick";
      tick.style.left = `${(100 * e.end) / (timeline.n - 1)}%`;
      tick.title = `Turn ${i + 1}: picture from ${e.camera}`;
      box.appendChild(tick);
    }
  });
}

function seek(f) {
  frame = Math.max(0, Math.min(timeline.n - 1, Math.round(f)));
  $("scrub").value = String(frame);
  stats.forwardMs = scene.setQpos(timeline.row(frame));
  stats.drawMs = view.draw();
  $("clock").textContent = `sim ${timeline.times[frame].toFixed(2)} s · frame ${frame + 1}/${timeline.n}`;
  renderTurn();
  renderStats();
}

// --------------------------------------------------------------------------- panel
const escape = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

let shownTurn = null, shownMotion = null;
function renderTurn() {
  const inTurn = turnAt(frame);
  const k = inTurn >= 0 ? inTurn : lastTurnBefore(frame);
  const motions = k >= 0 ? ep.turns[k].events.filter((e) => e.kind === "motion") : [];
  const motion = inTurn >= 0 ? motions.findIndex((e) => frame >= e.start && frame <= e.end) : -1;
  if (k === shownTurn && motion === shownMotion) return;
  shownTurn = k; shownMotion = motion;
  if (k < 0) {
    $("where").innerHTML = "<b>Reset</b>: the scene before the first cell.";
    renderImages(ep.reset_images);
    $("plan").textContent = ""; $("cell").textContent = ""; $("result").textContent = ""; $("verdict").textContent = "";
    return;
  }
  const t = ep.turns[k];
  const phase = inTurn >= 0 ? (motion >= 0 ? `running motion ${motion + 1} of ${motions.length}` : "running the cell") : "after the cell";
  $("where").innerHTML = `<b>Turn ${k + 1}</b> of ${ep.turns.length} · ${phase}`;
  renderImages(t.seen_images);
  $("plan").textContent = t.plan;
  $("cell").innerHTML = highlightCell(t.cell, motions.length, motion);
  $("result").innerHTML = highlightMotion(t.recorded.feedback, motion);
  const v = t.comparison;
  const label = { same: "re-executed: identical", rounding: `re-executed: numbers differ by rounding (max ${v.max_number_gap?.toFixed(4)})`, differs: "re-executed: DIFFERS from the recording" }[v.verdict] || v.verdict;
  $("verdict").className = `badge ${v.verdict}`;
  $("verdict").textContent = label;
  $("verdict").title = v.verdict === "same" ? "" : `Re-executed result:\n${t.replayed?.feedback ?? ""}`;
}

function renderImages(images) {
  $("seen").innerHTML = images.map((im) => im.path
    ? `<figure><img src="${root}/${episodePath}/${escape(im.path)}" alt="${escape(im.camera)} ${escape(im.label)}"><figcaption>${escape(im.camera)} · ${escape(im.label)}</figcaption></figure>`
    : `<figure class="missing">${escape(im.camera)} · ${escape(im.label)}: not in this bundle</figure>`).join("");
}

// The k-th motion of the result's "motions (N):" list.
function highlightMotion(feedback, k) {
  return escape(feedback).split("\n").map((line) => {
    const m = /^\s+(\d+)\. /.exec(line);
    return m && Number(m[1]) === k + 1 ? `<mark>${line}</mark>` : line;
  }).join("\n");
}

// Code lines are marked only where the cell's own robot.* motion calls match the motions it ran one for one
// (a helper defined in an earlier cell, or a loop, leaves the code unmarked; the result list is always exact).
const MOTION_CALL = /\brobot\.(move|gripper|wait|home|move_joints)\s*\(/;
function highlightCell(code, nMotions, k) {
  const lines = code.split("\n");
  const calls = lines.map((l, i) => (MOTION_CALL.test(l) && !/^\s*#/.test(l) ? i : -1)).filter((i) => i >= 0);
  const exact = calls.length === nMotions && !/^\s*(for|while)\b/m.test(code);
  return lines.map((l, i) => (exact && k >= 0 && calls[k] === i ? `<mark>${escape(l)}</mark>` : escape(l))).join("\n");
}

function renderOutcome() {
  const r = ep.outcome.recorded || {}, p = ep.outcome.replayed || {};
  $("outcome").innerHTML = `<table><tr><th></th><th>recorded</th><th>re-executed here</th></tr>
    <tr><td>success</td><td>${escape(r.settled_success)}</td><td>${escape(p.success)}</td></tr>
    <tr><td>score (improvement)</td><td>${escape(r.improvement)}</td><td>${escape(p.improvement)}</td></tr>
    <tr><td>ended by</td><td>${escape(r.terminal_reason)}</td><td>${escape(p.terminal_reason)}</td></tr></table>
    ${p.done_message ? `<p>done(): “${escape(p.done_message)}”</p>` : ""}`;
}

function renderStats() {
  $("stats").textContent = `mj_forward ${stats.forwardMs.toFixed(2)} ms · draw ${stats.drawMs.toFixed(1)} ms` +
    (playing ? ` · ${stats.fps.toFixed(0)} fps` : "");
}

// --------------------------------------------------------------------------- playback
let last = 0, simClock = 0, frames = 0, fpsT = 0;
function tick(now) {
  if (!playing) return;
  const dt = last ? (now - last) / 1000 : 0;
  last = now;
  simClock += dt * speed;
  let f = frame;
  while (f < timeline.n - 1 && timeline.times[f + 1] <= simClock) f += 1;
  if (f !== frame) seek(f);
  if (frame >= timeline.n - 1) { setPlaying(false); return; }
  frames += 1;
  if (now - fpsT > 500) { stats.fps = (1000 * frames) / (now - fpsT); frames = 0; fpsT = now; }
  requestAnimationFrame(tick);
}

function setPlaying(on) {
  playing = on;
  $("play").textContent = on ? "⏸" : "▶";
  if (on) {
    if (frame >= timeline.n - 1) seek(0);
    simClock = timeline.times[frame]; last = 0; fpsT = performance.now(); frames = 0;
    requestAnimationFrame(tick);
  }
}

$("scrub").addEventListener("input", (e) => { setPlaying(false); seek(Number(e.target.value)); });
$("play").onclick = () => setPlaying(!playing);
$("prev-frame").onclick = () => { setPlaying(false); seek(frame - 1); };
$("next-frame").onclick = () => { setPlaying(false); seek(frame + 1); };
$("prev-turn").onclick = () => {
  setPlaying(false);
  const starts = [0, ...ep.turns.filter((t) => t.frames).map((t) => t.frames[0])].filter((s) => s < frame);
  seek(starts.length ? starts[starts.length - 1] : 0);
};
$("next-turn").onclick = () => {
  setPlaying(false);
  const next = ep.turns.filter((t) => t.frames).map((t) => t.frames[0]).find((s) => s > frame);
  seek(next ?? timeline.n - 1);
};
$("speed").onchange = (e) => { speed = Number(e.target.value); };
document.querySelectorAll("#camera-modes button").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("#camera-modes button").forEach((x) => x.classList.toggle("on", x === b));
    view.setMode(b.dataset.mode);
    drawInsetLabels();
  };
});
function drawInsetLabels() {
  const names = { top: "top", left: "left wrist", right: "right wrist" };
  $("inset-labels").innerHTML = (view.insets || []).map((r) =>
    `<span style="left:${r.x}px;top:${r.y - 18}px">${names[r.name]}</span>`).join("");
}
new ResizeObserver(() => drawInsetLabels()).observe($("view"));

window.__abc = { seek, get frame() { return frame; }, get n() { return timeline?.n; }, view, stats };

if (!episodePath) showError("no episode given (?episode=episodes/<id>)");
else open(episodePath).then(drawInsetLabels).catch((e) => showError(e.message));
