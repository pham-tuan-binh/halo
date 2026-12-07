// Resizable layout: nested .box containers split their children by fractions (data-sizes), with draggable
// gutters between them; the side panels and the time panel resize through CSS variables; a view's title bar
// maximises it on double-click. No library: a few pointer handlers.

function dragging(gutter, onMove, onEnd) {
  gutter.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    gutter.setPointerCapture(e.pointerId);
    gutter.classList.add("drag");
    const start = { x: e.clientX, y: e.clientY };
    const move = (ev) => onMove(ev.clientX - start.x, ev.clientY - start.y);
    const up = () => {
      gutter.classList.remove("drag");
      gutter.removeEventListener("pointermove", move);
      gutter.removeEventListener("pointerup", up);
      onEnd && onEnd();
    };
    gutter.addEventListener("pointermove", move);
    gutter.addEventListener("pointerup", up);
  });
}

// Split every .box by its data-sizes and put a gutter between neighbours.
export function initBoxes(root, onResize) {
  for (const box of root.querySelectorAll(".box")) {
    const kids = [...box.children].filter((c) => !c.classList.contains("gutter-v") && !c.classList.contains("gutter-h"));
    const sizes = (box.dataset.sizes || "").split(",").map(Number);
    const horizontal = box.classList.contains("h");
    kids.forEach((kid, i) => { kid.style.flex = `${sizes[i] || 1} 1 0`; });
    for (let i = 1; i < kids.length; i++) {
      const g = document.createElement("div");
      g.className = horizontal ? "gutter-v" : "gutter-h";
      box.insertBefore(g, kids[i]);
      const a = kids[i - 1], b = kids[i];
      let base = null;
      dragging(g, (dx, dy) => {
        if (!base) {
          const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
          base = { a: horizontal ? ra.width : ra.height, b: horizontal ? rb.width : rb.height,
            fa: parseFloat(a.style.flex), fb: parseFloat(b.style.flex) };
        }
        const d = horizontal ? dx : dy, total = base.a + base.b, min = 60;
        const na = Math.max(min, Math.min(total - min, base.a + d));
        const sum = base.fa + base.fb;
        a.style.flex = `${(sum * na) / total} 1 0`;
        b.style.flex = `${(sum * (total - na)) / total} 1 0`;
        onResize();
      }, () => { base = null; onResize(); });
    }
  }
}

// Side panels and the time panel: drag their gutters to change --left-w, --right-w and --time-h.
export function initPanels(onResize) {
  const root = document.documentElement;
  const px = (name) => parseFloat(getComputedStyle(root).getPropertyValue(name));
  const specs = {
    left: { v: "--left-w", sign: 1, axis: "x", min: 180, max: 480 },
    right: { v: "--right-w", sign: -1, axis: "x", min: 220, max: 560 },
    time: { v: "--time-h", sign: -1, axis: "y", min: 110, max: 420 },
  };
  for (const g of document.querySelectorAll("[data-drag]")) {
    const s = specs[g.dataset.drag];
    let base = null;
    dragging(g, (dx, dy) => {
      if (base === null) base = px(s.v);
      const d = s.axis === "x" ? dx : dy;
      root.style.setProperty(s.v, `${Math.max(s.min, Math.min(s.max, base + s.sign * d))}px`);
      onResize();
    }, () => { base = null; onResize(); });
  }
}

// Double-click a view's title bar to fill the viewport with it; again, or Esc, to restore.
export function initMaximise(viewport, onResize) {
  viewport.addEventListener("dblclick", (e) => {
    const head = e.target.closest(".view-head");
    if (!head || e.target.closest("button, select, .seg")) return;
    toggleMax(viewport, head.parentElement);
    onResize();
  });
}

export function toggleMax(viewport, view) {
  const current = viewport.querySelector(".view.max");
  if (current) current.classList.remove("max");
  const on = view && view !== current;
  if (on) view.classList.add("max");
  viewport.classList.toggle("has-max", Boolean(on));
}
