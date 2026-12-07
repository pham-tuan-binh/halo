// What both views share and none of them draws: the recordings and their caches, the lookups over an episode's
// turns and timeline, the code highlighting, and the client of a live session on the server.
import { Scene, GrowingTimeline, loadTimeline } from "./engine.js";

export const params = new URLSearchParams(location.search);
export const DATA = (params.get("data") || "./data").replace(/\/$/, "");
export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
export const fmtBytes = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`);
export const storage = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: fine */ } },
};

// The Space's server says whether it runs cells and where recorded frames live; a static copy has no API.
export async function loadConfig() {
  return fetch("./api/config").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
}

export async function api(path, body, method = "POST") {
  const res = await fetch(path, {
    method, headers: body ? { "content-type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(data.detail || `HTTP ${res.status}`); e.status = res.status; throw e; }
  return data;
}

// The curated recordings: the index, and each recording's episode, scene and timeline, loaded once.
export class Recordings {
  constructor(config) {
    this.config = config;
    this.episodes = new Map(); this.scenes = new Map(); this.timelines = new Map();
  }

  async index() {
    const res = await fetch(`${DATA}/index.json`);
    if (!res.ok) throw new Error(`no recordings at ${DATA}/index.json (HTTP ${res.status})`);
    return (await res.json()).episodes;
  }

  has(id) { return this.episodes.has(id); }

  // progress(stage, fraction, detail); resolves to what a view shows.
  async load(rec, progress) {
    const base = `${DATA}/${rec.path}`;
    try {
      if (!this.episodes.has(rec.id)) {
        this.episodes.set(rec.id, fetch(`${base}/episode.json`).then((r) => {
          if (!r.ok) throw new Error(`episode.json: HTTP ${r.status}`);
          return r.json();
        }));
      }
      progress("Loading the recording", 0.03, "");
      const ep = await this.episodes.get(rec.id);
      const sceneUrl = `${DATA}/${ep.scene}`;
      if (!this.scenes.has(sceneUrl)) {
        this.scenes.set(sceneUrl, Scene.load(sceneUrl, `${DATA}/assets`, (p) =>
          progress("Loading the scene", 0.05 + 0.8 * (p.done / p.total), `${p.done} of ${p.total} files · ${fmtBytes(p.bytes)}`)));
      }
      const scene = await this.scenes.get(sceneUrl);
      const tlUrl = `${base}/${ep.timeline.file}`;
      if (!this.timelines.has(tlUrl)) {
        let got = 0;
        this.timelines.set(tlUrl, loadTimeline(tlUrl, ep.timeline.nq, (n) => {
          got += n;
          progress("Loading the state timeline", 0.85 + 0.15 * Math.min(1, got / (ep.bytes?.timeline || 1)), fmtBytes(got));
        }));
      }
      const timeline = await this.timelines.get(tlUrl);
      return { rec, ep, scene, timeline, base: this.config.data_url ? `${this.config.data_url}/${rec.path}` : base };
    } catch (e) {
      this.episodes.delete(rec.id);  // a later try starts over
      for (const [k, v] of this.scenes) v.catch(() => this.scenes.delete(k));
      throw e;
    }
  }
}

// --------------------------------------------------------------------------- lookups over an episode
// Every recorded frame the model saw, with when it was taken and the turn that showed it to the model.
export function collectImages(ep) {
  const out = ep.reset_images.map((im) => ({ ...im, taken: 0, seenAt: 1 }));
  ep.turns.forEach((t) => t.images.forEach((im) => out.push({ ...im, taken: t.turn, seenAt: t.turn + 1 })));
  return out.filter((im) => im.time_s !== null && im.time_s !== undefined);
}

// The last frame at or before time t.
export function frameAt(times, t) {
  let lo = 0, hi = times.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (times[mid] <= t + 1e-6) lo = mid; else hi = mid - 1; }
  return lo;
}

// inTurn: the turn whose cell runs at frame f (-1 between cells); turn: that turn or the last one before f.
export function turnAt(ep, f) {
  const inTurn = ep.turns.findIndex((t) => t.frames && f > t.frames[0] && f <= t.frames[1]);
  let turn = inTurn;
  if (turn < 0) ep.turns.forEach((t, i) => { if (t.frames && t.frames[0] < f) turn = i; });
  return { inTurn, turn };
}

// The running motion of a turn at frame f, and the cell line (0-based) that issued it, or -1.
export function runningMotion(t, f, running) {
  const motions = t.events.filter((e) => e.kind === "motion");
  const k = running ? motions.findIndex((e) => f >= e.start && f <= e.end) : -1;
  // The harness reports each motion's line; older recordings: the cell's own robot.* calls, when they match.
  const exact = t.motion_lines && t.motion_lines.length === motions.length;
  const lines = exact ? t.motion_lines.map((l) => (l ? l - 1 : -1)) : motionLines(t.cell, motions.length);
  return { motions, k, line: lines && k >= 0 ? lines[k] : -1 };
}

const MOTION_CALL = /\brobot\.(move|gripper|wait|home|move_joints)\s*\(/;
function motionLines(code, n) {
  const lines = code.split("\n");
  const calls = lines.map((l, i) => (MOTION_CALL.test(l) && !/^\s*#/.test(l) ? i : -1)).filter((i) => i >= 0);
  return calls.length === n && !/^\s*(for|while)\b/m.test(code) ? calls : null;
}

const KW = /^(def|return|if|elif|else|for|while|in|not|and|or|import|from|as|try|except|finally|with|lambda|None|True|False|break|continue|pass|raise|class|is)$/;
export function highlightPython(line) {
  const out = [];
  const re = /(#.*$)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*(?=\())|(\b[A-Za-z_]\w*\b)|(\s+)|(.)/g;
  let m;
  while ((m = re.exec(line))) {
    if (m[1]) out.push(`<span class="com">${esc(m[1])}</span>`);
    else if (m[2]) out.push(`<span class="str">${esc(m[2])}</span>`);
    else if (m[3]) out.push(`<span class="num">${m[3]}</span>`);
    else if (m[4]) out.push(KW.test(m[4]) ? `<span class="kw">${m[4]}</span>` : `<span class="fn">${m[4]}</span>`);
    else if (m[5]) out.push(KW.test(m[5]) ? `<span class="kw">${m[5]}</span>` : esc(m[5]));
    else out.push(esc(m[0]));
  }
  return out.join("");
}

// --------------------------------------------------------------------------- live sessions
// A session on the server, seen as a recording that grows: start, then step("cell" | "teacher" | "model").
export class LiveClient {
  constructor() { this.session = null; this.by = []; this.done = false; }

  async start(body, progress) {
    await this.end();
    progress("Starting the simulator", 0.2, body.recording ? `running the ${body.turn - 1} recorded turn(s) before turn ${body.turn} again` : "building the scene");
    const s = await api("./api/sessions", body);
    const scene = await Scene.load(s.scene, s.assets, (p) => progress("Loading the scene", 0.4 + 0.5 * p.done / p.total, `${p.done} of ${p.total} files`));
    this.session = s;
    this.done = false;
    this.by = Array(s.prefix_turns).fill("recording");
    this.timeline = new GrowingTimeline(s.nq);
    this.ep = {
      origin: "live", label: "you", task: s.task, seed: s.seed, perturbation: s.perturbation, sdk_profile: s.sdk_profile,
      instruction: s.instruction, turns: [], series: null, outcome: { recorded: null, replayed: null },
      reset_images: s.reset_images, system: s.system,
    };
    this.rec = { id: "live", title: `Your session: ${s.task}`, task: s.task, family: "", rung: "", origin: "live", label: "you",
      turns: 0, improvement: null, tags: [], verdicts: {}, bytes: { images: 0 }, story: "" };
    this.scene = scene;
    this.absorb(s.delta);
    return this.view();
  }

  view() {
    return { rec: this.rec, ep: this.ep, scene: this.scene, timeline: this.timeline, base: `./live/sessions/${this.session.id}` };
  }

  absorb(delta) {
    this.timeline.append(delta.times, delta.qpos);
    for (const t of delta.turns) this.ep.turns.push({ ...t, by: this.by[t.turn - 1] || "you" });
    this.ep.series = delta.series;
    if (delta.done) this.ep.outcome.replayed = delta.outcome;
    this.rec.turns = this.ep.turns.length;
    this.done = delta.done;
  }

  // kind: "cell" (code), "teacher" or "model"; returns the frame where the new turn starts.
  async step(kind, code) {
    const turn = this.ep.turns.length + 1;
    this.by[turn - 1] = { cell: "you", teacher: "teacher", model: "model" }[kind];
    const start = this.timeline.n - 1;
    try {
      this.absorb(await api(`./api/sessions/${this.session.id}/${kind}`, kind === "cell" ? { code } : null));
    } catch (e) {
      this.by.length = turn - 1;
      if (e.status === 404) this.session = null;
      throw e;
    }
    return start;
  }

  teacherCanPlay() { return Boolean(this.session) && !this.done && this.by.every((b) => b === "teacher"); }

  async end() {
    if (this.session) await api(`./api/sessions/${this.session.id}`, null, "DELETE").catch(() => {});
    this.session = null;
  }
}
