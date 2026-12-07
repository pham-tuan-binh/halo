// The one-row timeline of the default view: a segment per turn (the current one in the accent), a tick where the
// model's cameras took a frame, a dot at the end for the outcome, the cursor. Click or drag to seek.
const PAD = 8;

export class Strip {
  constructor(el, onSeek) {
    Object.assign(this, { el, onSeek });
    this.tip = document.createElement("div");
    this.tip.className = "tip"; this.tip.hidden = true;
    el.addEventListener("pointerdown", (e) => {
      if (!this.duration) return;
      el.setPointerCapture(e.pointerId);
      const move = (ev) => this.onSeek(this.t(ev.clientX));
      move(e);
      const up = () => { el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up); };
      el.addEventListener("pointermove", move);
      el.addEventListener("pointerup", up);
    });
    el.addEventListener("pointermove", (e) => this.hover(e));
    el.addEventListener("pointerleave", () => { this.tip.hidden = true; });
    new ResizeObserver(() => this.draw()).observe(el);
  }

  x(t) { return PAD + (t / this.duration) * (this.el.clientWidth - 2 * PAD); }
  t(clientX) {
    const r = this.el.getBoundingClientRect();
    return Math.max(0, Math.min(this.duration, ((clientX - r.left - PAD) / (r.width - 2 * PAD)) * this.duration));
  }

  // turns: [{t0, t1}]; ticks: [t]; end: {t, ok} or null
  set({ duration, turns, ticks, end }) {
    Object.assign(this, { duration: Math.max(duration, 1e-3), turns, ticks, end });
    this.draw();
  }

  draw() {
    if (!this.duration) { this.el.innerHTML = ""; return; }
    const w = this.el.clientWidth;
    const segs = this.turns.map((s, i) => {
      const x0 = this.x(s.t0), x1 = this.x(s.t1), wide = x1 - x0 > 16;
      return `<div class="turnseg" data-i="${i}" style="left:${x0}px;width:${Math.max(2, x1 - x0 - 2)}px"></div>`
        + (wide ? `<div class="num" data-n="${i}" style="left:${(x0 + x1) / 2}px">${i + 1}</div>` : "");
    }).join("");
    const ticks = this.ticks.map((t) => `<div class="tick" style="left:${this.x(t)}px"></div>`).join("");
    const end = this.end ? `<div class="end ${this.end.ok ? "ok" : "bad"}" style="left:${Math.min(w - 6, this.x(this.end.t))}px"></div>` : "";
    this.el.innerHTML = segs + ticks + end + `<div class="cursor"></div>`;
    this.el.appendChild(this.tip);
    this.cursorEl = this.el.querySelector(".cursor");
    this.mark(this.cur, this.curTurn);
  }

  // The cursor at time t; turn is the index of the turn it falls in (or -1).
  mark(t = 0, turn = -1) {
    this.cur = t; this.curTurn = turn;
    if (!this.cursorEl) return;
    this.cursorEl.style.left = `${this.x(t)}px`;
    this.el.querySelectorAll(".turnseg.cur, .num.cur").forEach((e) => e.classList.remove("cur"));
    this.el.querySelector(`.turnseg[data-i="${turn}"]`)?.classList.add("cur");
    this.el.querySelector(`.num[data-n="${turn}"]`)?.classList.add("cur");
    this.el.setAttribute("aria-valuenow", t.toFixed(2));
  }

  hover(e) {
    if (!this.duration) return;
    const t = this.t(e.clientX);
    const i = this.turns.findIndex((s) => t >= s.t0 && t <= s.t1);
    this.tip.textContent = `${i >= 0 ? `turn ${i + 1} · ` : ""}${t.toFixed(1)} s`;
    this.tip.style.left = `${this.x(t)}px`;
    this.tip.hidden = false;
  }
}
