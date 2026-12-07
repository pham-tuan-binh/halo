// The time-series view: values over the episode from the stored state, two stacked charts sharing the time
// axis (gripper openings; tool heights and the acting gripper's distance to the target), each with its legend
// and the values at the cursor, which follows the timeline. Click or drag to seek.
const CSS = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export class Plots {
  constructor(canvas, onSeekTime) {
    Object.assign(this, { canvas, onSeekTime });
    this.ctx = canvas.getContext("2d");
    this.pad = { l: 34, r: 10, t: 18, b: 16 };
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => {
      const seek = (ev) => {
        const r = canvas.getBoundingClientRect();
        const x = (ev.clientX - r.left - this.pad.l) / (r.width - this.pad.l - this.pad.r);
        if (this.times) this.onSeekTime(Math.max(0, Math.min(1, x)) * this.duration);
      };
      seek(e);
      canvas.setPointerCapture(e.pointerId);
      const up = () => { canvas.removeEventListener("pointermove", seek); canvas.removeEventListener("pointerup", up); };
      canvas.addEventListener("pointermove", seek);
      canvas.addEventListener("pointerup", up);
    });
  }

  setEpisode(times, series) {
    this.times = times;
    this.duration = times[times.length - 1] || 1;
    const acting = series.acting_arm;
    this.charts = [
      { title: "gripper opening", min: -0.06, max: 1.08, ticks: [0, 0.5, 1], digits: 2, lines: [
        { name: "left", color: CSS("--left"), v: series.gripper_left },
        { name: "right", color: CSS("--right"), v: series.gripper_right }] },
      { title: "height · distance (m)", min: 0, max: null, digits: 3, lines: [
        { name: "left z", color: CSS("--left"), v: series.tool_height_left_m, dash: [4, 3] },
        { name: "right z", color: CSS("--right"), v: series.tool_height_right_m, dash: [4, 3] },
        ...(series.distance_m ? [{ name: `${acting} → target`, color: CSS("--target"), v: series.distance_m }] : [])] },
    ];
    const top = Math.max(0.05, ...this.charts[1].lines.flatMap((l) => l.v)) * 1.1;
    this.charts[1].max = top;
    this.charts[1].ticks = [0, top / 2, top].map((v) => Number(v.toFixed(2)));
    this.frame = 0;
    this.draw();
  }

  setFrame(frame) { this.frame = frame; this.draw(); }

  draw() {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!this.times) return;
    const { l, r, t, b } = this.pad;
    const gap = 24, ch = Math.max(20, (H - t - b - gap) / 2);
    const X = (time) => l + (time / this.duration) * (W - l - r);
    const font = CSS("--font"), mono = CSS("--mono");
    this.charts.forEach((c, k) => {
      const top = t + k * (ch + gap);
      const Y = (v) => top + ch - ((v - c.min) / (c.max - c.min)) * ch;
      ctx.lineWidth = 1;
      for (const v of c.ticks) {
        const y = Math.round(Y(v)) + 0.5;
        ctx.strokeStyle = CSS("--line"); ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(W - r, y); ctx.stroke();
        ctx.fillStyle = CSS("--fg-faint"); ctx.font = `10px ${font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText(String(v), l - 5, y);
      }
      // each line's name and value at the cursor, right-aligned; the title on the left when it still fits
      const ty = top - 5;
      ctx.textBaseline = "alphabetic"; ctx.textAlign = "right";
      const parts = [...c.lines].reverse().map((line) => {
        const value = line.v[this.frame].toFixed(c.digits);
        ctx.font = `10.5px ${mono}`; const vw = ctx.measureText(value).width;
        ctx.font = `10.5px ${font}`; const nw = ctx.measureText(line.name).width;
        return { line, value, vw, nw };
      });
      const full = parts.reduce((a, p) => a + p.vw + p.nw + 30, 0);
      const names = full <= W - l - r;
      let x = W - r;
      for (const p of parts) {
        ctx.font = `10.5px ${mono}`; ctx.fillStyle = CSS("--fg");
        ctx.fillText(p.value, x, ty); x -= p.vw + 4;
        if (names) { ctx.font = `10.5px ${font}`; ctx.fillStyle = CSS("--fg-muted"); ctx.fillText(p.line.name, x, ty); x -= p.nw + 4; }
        ctx.strokeStyle = p.line.color; ctx.lineWidth = 2; ctx.setLineDash(p.line.dash || []);
        ctx.beginPath(); ctx.moveTo(x - 12, ty - 4); ctx.lineTo(x, ty - 4); ctx.stroke(); ctx.setLineDash([]);
        x -= 22;
      }
      ctx.font = `10.5px ${font}`;
      if (ctx.measureText(c.title).width < x - l) {
        ctx.textAlign = "left"; ctx.fillStyle = CSS("--fg-muted"); ctx.fillText(c.title, l, ty);
      }
      ctx.save();
      ctx.beginPath(); ctx.rect(l, top - 1, W - l - r, ch + 2); ctx.clip();
      for (const line of c.lines) {
        ctx.strokeStyle = line.color; ctx.lineWidth = 1.5; ctx.setLineDash(line.dash || []);
        ctx.beginPath();
        line.v.forEach((v, i) => { const px = X(this.times[i]), py = Y(v); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
        ctx.stroke();
      }
      ctx.restore();
      ctx.setLineDash([]);
    });
    ctx.fillStyle = CSS("--fg-faint"); ctx.font = `10px ${font}`; ctx.textBaseline = "top"; ctx.textAlign = "center";
    const step = [1, 2, 5, 10, 20, 30].find((s) => ((W - l - r) * s) / this.duration >= 48) || 30;
    for (let s = 0; s <= this.duration + 1e-9; s += step) ctx.fillText(`${s}`, X(s), H - b + 3);
    const cx = Math.round(X(this.times[this.frame])) + 0.5;
    ctx.strokeStyle = CSS("--fg-strong"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx, t); ctx.lineTo(cx, H - b); ctx.stroke();
  }
}
