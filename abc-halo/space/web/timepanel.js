// The time panel: one timeline in simulator seconds with a row per stream (turns, motions, each camera's
// recorded frames, the end of the episode), a cursor, click to seek, and ctrl+scroll zoom / shift+scroll pan.
const STREAMS = [
  { key: "turns", label: "/turn" },
  { key: "motions", label: "/turn/motion" },
  { key: "top", label: "/camera/top" },
  { key: "left_wrist", label: "/camera/left_wrist" },
  { key: "right_wrist", label: "/camera/right_wrist" },
  { key: "end", label: "/episode/end" },
];

const PAD = 14;

export class TimePanel {
  // names: {stream key: label} to replace the stream paths (the default view uses plain words).
  constructor(labels, tracks, { onSeekTime, onSelect, names = {} }) {
    Object.assign(this, { labels, tracks, onSeekTime, onSelect });
    this.window = [0, 1];
    this.items = [];
    labels.innerHTML = `<div class="ruler-l">sim time (s)</div>` + STREAMS.map((s) => `<div>${names[s.key] || s.label}</div>`).join("");
    tracks.innerHTML = `<div class="ruler"></div>` + STREAMS.map((s) => `<div class="row" data-row="${s.key}"></div>`).join("") + `<div class="cursor"></div>`;
    this.ruler = tracks.querySelector(".ruler");
    this.cursor = tracks.querySelector(".cursor");
    tracks.addEventListener("pointerdown", (e) => this.pointer(e));
    tracks.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    new ResizeObserver(() => this.layout()).observe(tracks);
  }

  // items: [{row, kind, t0, t1, label, cls, sel}] in seconds; sel is what onSelect receives.
  setEpisode(duration, items) {
    this.duration = Math.max(duration, 1e-3);
    this.window = [0, this.duration];
    this.items = items;
    this.layout();
  }

  // A margin at both ends keeps the first and last markers whole.
  x(t) { return PAD + ((t - this.window[0]) / (this.window[1] - this.window[0])) * (this.tracks.clientWidth - 2 * PAD); }
  t(x) { return this.window[0] + ((x - PAD) / (this.tracks.clientWidth - 2 * PAD)) * (this.window[1] - this.window[0]); }

  layout() {
    if (!this.duration) return;
    const w = this.tracks.clientWidth;
    const span = this.window[1] - this.window[0];
    const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60].find((s) => (w * s) / span >= 64) || 60;
    let ruler = "";
    for (let t = Math.ceil(this.window[0] / step) * step; t <= this.window[1] + 1e-9; t += step) {
      const x = this.x(t);
      ruler += `<i style="left:${x}px"></i><span style="left:${x}px">${step < 1 ? t.toFixed(1) : t.toFixed(0)}</span>`;
    }
    this.ruler.innerHTML = ruler;
    const rows = Object.fromEntries(STREAMS.map((s) => [s.key, ""]));
    this.items.forEach((it, i) => {
      const x0 = this.x(it.t0);
      if (it.kind === "span") {
        const x1 = this.x(it.t1);
        if (x1 < 0 || x0 > w) return;
        const width = Math.max(2, x1 - x0 - 1);
        rows[it.row] += `<div class="span ${it.cls || ""}" data-i="${i}" style="left:${x0}px;width:${width}px" title="${it.title || ""}">${width > 16 ? it.label || "" : ""}</div>`;
      } else {
        if (x0 < -6 || x0 > w + 6) return;
        rows[it.row] += `<div class="${it.kind} ${it.cls || ""}" data-i="${i}" style="left:${x0}px" title="${it.title || ""}"></div>`;
      }
    });
    for (const s of STREAMS) this.tracks.querySelector(`[data-row="${s.key}"]`).innerHTML = rows[s.key];
    this.markSelection(this.selected);
    this.setCursor(this.cursorT ?? 0);
  }

  setCursor(t) {
    this.cursorT = t;
    const x = this.x(t);
    this.cursor.style.display = x < 0 || x > this.tracks.clientWidth ? "none" : "block";
    this.cursor.style.left = `${x}px`;
  }

  markSelection(sel) {
    this.selected = sel;
    for (const el of this.tracks.querySelectorAll(".sel")) el.classList.remove("sel");
    if (!sel) return;
    this.items.forEach((it, i) => {
      if (it.sel && it.sel.kind === sel.kind && it.sel.key === sel.key) {
        this.tracks.querySelector(`[data-i="${i}"]`)?.classList.add("sel");
      }
    });
  }

  pointer(e) {
    if (e.button !== 0 || !this.duration) return;
    const hit = e.target.closest("[data-i]");
    if (hit) {
      const it = this.items[Number(hit.dataset.i)];
      this.onSeekTime(it.seek ?? it.t0);
      if (it.sel) this.onSelect(it.sel);
      return;
    }
    const rect = this.tracks.getBoundingClientRect();
    const seek = (ev) => this.onSeekTime(Math.max(0, Math.min(this.duration, this.t(ev.clientX - rect.left))));
    seek(e);
    this.tracks.setPointerCapture(e.pointerId);
    const move = (ev) => seek(ev);
    const up = () => { this.tracks.removeEventListener("pointermove", move); this.tracks.removeEventListener("pointerup", up); };
    this.tracks.addEventListener("pointermove", move);
    this.tracks.addEventListener("pointerup", up);
  }

  wheel(e) {
    if (!this.duration) return;
    const span = this.window[1] - this.window[0];
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const at = this.t(e.clientX - this.tracks.getBoundingClientRect().left);
      const next = Math.max(0.5, Math.min(this.duration, span * Math.exp(e.deltaY * 0.002)));
      const k = (at - this.window[0]) / span;
      this.window = [at - k * next, at - k * next + next];
    } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      e.preventDefault();
      const d = ((e.shiftKey ? e.deltaY : e.deltaX) / this.tracks.clientWidth) * span;
      this.window = [this.window[0] + d, this.window[1] + d];
    } else {
      return;
    }
    const s = this.window[1] - this.window[0];
    if (this.window[0] < 0) this.window = [0, s];
    if (this.window[1] > this.duration) this.window = [this.duration - s, this.duration];
    this.layout();
  }
}
