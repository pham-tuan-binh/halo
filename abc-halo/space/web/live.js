// Take the controls: a live session on the server runs each cell through the real harness and sandbox; the
// browser shows it as one more recording that grows turn by turn. Needs the Space's API; a static copy of the
// viewer hides it.
import { Scene, GrowingTimeline } from "./engine.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const STARTER = `# Write the next cell, as the model would. The tools: robot.look, robot.state,
# robot.move, robot.gripper, robot.wait and done(). See "What the model is told".
s = robot.state()
print(s)`;

async function api(path, body, method = "POST") {
  const res = await fetch(path, {
    method, headers: body ? { "content-type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(data.detail || `HTTP ${res.status}`); e.status = res.status; throw e; }
  return data;
}

export class Live {
  constructor(app) {
    this.app = app;
    this.config = null;
    this.session = null;
    this.rec = null;
    this.busy = false;
    this.by = [];  // who wrote each turn of the session
    $("take").onclick = () => this.openDialog();
    $("live-cancel").onclick = () => { $("live-dialog").hidden = true; };
    $("live-start").onclick = () => this.start();
    $("run-cell").onclick = () => this.step("cell");
    $("run-teacher").onclick = () => this.step("teacher");
    $("run-model").onclick = () => this.step("model");
    $("end-session").onclick = () => this.end();
    $("editor").value = STARTER;
    $("editor").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); this.step("cell"); }
      if (e.key === "Tab") { e.preventDefault(); const t = e.target, p = t.selectionStart; t.setRangeText("    ", p, t.selectionEnd, "end"); }
    });
    document.querySelectorAll("[data-tab]").forEach((b) => { b.onclick = () => this.tab(b.dataset.tab); });
    this.loadConfig();
  }

  async loadConfig() {
    try {
      this.config = await api("./api/config", null, "GET");
    } catch {
      this.config = { live: false };
    }
    const on = this.config.live;
    $("take").disabled = !on;
    $("take").title = on ? "Run your own cell in the simulator, from this recording or a fresh scene"
      : "This copy of the viewer is static: running cells needs the Space's simulator";
    if (on) {
      const tasks = await api("./api/tasks", null, "GET").catch(() => ({ tasks: [] }));
      $("live-task").innerHTML = tasks.tasks.map((t) => `<option value="${esc(t.name)}">${esc(t.name)} · ~${t.memory_gb} GB</option>`).join("");
    }
    this.renderControls();
  }

  tab(name) {
    document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
    $("sel").hidden = name !== "selection";
    $("controls").hidden = name !== "controls";
  }

  openDialog() {
    const st = this.app.state;
    const rec = st.rec && st.rec.id !== "live" ? st.rec : null;
    let turn = 1;
    if (rec && st.ep) st.ep.turns.forEach((t) => { if (t.frames && t.frames[0] < st.frame) turn = t.turn; });
    $("live-from-rec").disabled = !rec;
    $("live-from-rec-label").innerHTML = rec
      ? `From <b>${esc(rec.title)}</b>, taking over before turn <input id="live-turn" type="number" min="1" max="${st.ep.turns.length}" value="${turn}"> (the recorded turns before it are run again first)`
      : "From the open recording (open one first)";
    $("live-from-rec").checked = Boolean(rec);
    $("live-fresh").checked = !rec;
    if (rec) $("live-task").value = rec.task;
    $("live-error").textContent = "";
    $("live-dialog").hidden = false;
  }

  async start() {
    const fromRec = $("live-from-rec").checked;
    const st = this.app.state;
    const body = fromRec
      ? { recording: st.rec.id, turn: Number($("live-turn").value) || 1 }
      : { task: $("live-task").value, seed: Number($("live-seed").value) || 0, perturbation: $("live-pert").value };
    $("live-dialog").hidden = true;
    this.app.overlay("state-loading", "Starting the simulator", 0.3,
      fromRec ? `Building the scene and running the ${body.turn - 1} recorded turn(s) before turn ${body.turn} again` : "Building the scene");
    try {
      if (this.session) await api(`./api/sessions/${this.session.id}`, null, "DELETE").catch(() => {});
      const s = await api("./api/sessions", body);
      const scene = await Scene.load(s.scene, s.assets, (p) => this.app.overlay("state-loading", "Loading the scene", 0.4 + 0.5 * p.done / p.total, `${p.done} of ${p.total} files`));
      this.session = s;
      this.by = Array(s.prefix_turns).fill("recording");
      const timeline = new GrowingTimeline(s.nq);
      const ep = {
        origin: "live", label: "you", task: s.task, seed: s.seed, perturbation: s.perturbation, sdk_profile: s.sdk_profile,
        instruction: s.instruction, turns: [], series: null, outcome: { recorded: null, replayed: null },
        reset_images: s.reset_images, system: s.system,
      };
      this.rec = { id: "live", title: `Live: ${s.task}`, task: s.task, family: "", rung: "", origin: "live", label: "you", turns: 0, improvement: null, tags: [], verdicts: {}, bytes: { images: 0 }, story: "" };
      this.ep = ep; this.timeline = timeline; this.scene = scene;
      this.absorb(s.delta);
      this.app.show({ rec: this.rec, ep, scene, timeline, base: `./live/sessions/${s.id}`, frame: timeline.n - 1 });
      this.tab("controls");
      this.renderControls();
    } catch (e) {
      this.app.overlay("state-error");
      $("error-text").textContent = e.message;
      $("error-retry").onclick = () => this.openDialog();
    }
  }

  absorb(delta) {
    this.timeline.append(delta.times, delta.qpos);
    for (const t of delta.turns) {
      const by = this.by[t.turn - 1] || "you";
      this.ep.turns.push({ ...t, by, images: t.images.map((im) => ({ ...im, path: im.path })) });
    }
    this.ep.series = delta.series;
    if (delta.done) this.ep.outcome.replayed = delta.outcome;
    this.rec.turns = this.ep.turns.length;
    this.done = delta.done;
  }

  showSession() {
    if (!this.session) return;
    this.app.show({ rec: this.rec, ep: this.ep, scene: this.scene, timeline: this.timeline, base: `./live/sessions/${this.session.id}`, frame: this.timeline.n - 1 });
    this.tab("controls");
  }

  async step(kind) {
    if (!this.session || this.busy || this.done) return;
    this.busy = true;
    this.renderControls(kind === "cell" ? "Running your cell in the sandbox…" : kind === "teacher" ? "The teacher is writing and running its turn…" : "Asking the model, then running its cell…");
    const turn = this.ep.turns.length + 1;
    this.by[turn - 1] = { cell: "you", teacher: "teacher", model: "model" }[kind];
    try {
      const start = this.timeline.n - 1;
      const delta = await api(`./api/sessions/${this.session.id}/${kind}`, kind === "cell" ? { code: $("editor").value } : null);
      this.absorb(delta);
      if (this.app.state.rec?.id !== "live") this.showSession();
      this.app.refresh(start);
      this.app.select({ kind: "turn", key: turn });
      this.app.play();  // watch what the cell did
      this.message = "";
    } catch (e) {
      this.by.length = turn - 1;
      this.message = e.status === 404 ? `${e.message} Start a new session to continue.` : e.message;
      if (e.status === 404) this.session = null;
    }
    this.busy = false;
    this.renderControls();
  }

  async end() {
    if (this.session) await api(`./api/sessions/${this.session.id}`, null, "DELETE").catch(() => {});
    this.session = null;
    this.message = "Session ended.";
    this.renderControls();
  }

  renderControls(running) {
    const on = Boolean(this.session) && !this.done;
    const model = this.config?.model || { state: "off" };
    const teacherOk = on && this.by.every((b) => b === "teacher");
    $("run-cell").disabled = !on || this.busy;
    $("run-teacher").disabled = !teacherOk || this.busy;
    $("run-teacher").title = teacherOk ? "The scripted teacher writes and runs the next turn"
      : "The teacher plays an episode only from its start: start a fresh scene and let it play every turn";
    $("run-model").disabled = !on || this.busy || model.state === "off";
    $("run-model").title = model.detail || "";
    $("end-session").disabled = !this.session;
    const limits = this.config?.limits;
    $("controls-status").innerHTML = running ? `<span class="spin"></span>${esc(running)}`
      : this.message ? esc(this.message)
      : !this.config?.live ? "This copy of the viewer runs no simulator."
      : !this.session ? `Start a session with <b>Take the controls</b>.`
      : this.done ? `The episode has ended (${esc(this.ep.outcome.replayed?.terminal_reason)}). Start a new session to play again.`
      : `Live session · turn ${this.ep.turns.length + 1} next · ends after ${Math.round(limits.idle_timeout_s / 60)} min idle.`;
    $("model-state").innerHTML = `<span class="chip ${model.state === "ready" ? "ok" : model.state === "cold" ? "warn" : ""}">model: ${esc(model.state)}</span> <span class="muted">${esc(model.detail || "")}</span>`;
    if (this.ep?.system) $("system-text").textContent = this.ep.system;
  }

  describe() {
    const s = this.session, ep = this.ep;
    return `<div class="kind"><span class="chip accent">live session</span></div><h3>${esc(ep.task)} · seed ${ep.seed}</h3>
      <p class="story">Every cell here ran in the real harness on the server: the same sandbox, tools and budgets the model has. The model input views show the frames the server rendered for this session.</p>
      <div><h4>Task, as the model reads it</h4><p class="quote">${esc(ep.instruction)}</p></div>
      ${ep.outcome.replayed ? `<div><h4>Outcome</h4><p class="quote">${ep.outcome.replayed.success ? "success" : "no success"} · score ${Number(ep.outcome.replayed.improvement).toFixed(2)} · ${esc(ep.outcome.replayed.terminal_reason)}</p></div>` : ""}
      ${s && s.from_recording ? `<p class="muted">Started from a recording; ${s.prefix_turns} recorded turn(s) were run again first.</p>` : ""}`;
  }
}
