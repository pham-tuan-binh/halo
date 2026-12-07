// One icon set for the default view: inline SVG on a 24-unit grid, 1.75 stroke, round joins, currentColor.
// An element with data-icon="<name>" gets the icon; its data-label becomes its aria-label and its tooltip, so an
// icon-only button still says what it does.
const PATHS = {
  play: '<path d="M7 4.5v15l12.5-7.5z"/>',
  pause: '<path d="M8 5v14M16 5v14"/>',
  "turn-back": '<path d="M19 19.5 9.5 12 19 4.5z"/><path d="M5.5 5v14"/>',
  "turn-next": '<path d="M5 4.5 14.5 12 5 19.5z"/><path d="M18.5 5v14"/>',
  "step-back": '<path d="m15 18-6-6 6-6"/>',
  "step-next": '<path d="m9 18 6-6-6-6"/>',
  more: '<circle cx="5" cy="12" r="1.1"/><circle cx="12" cy="12" r="1.1"/><circle cx="19" cy="12" r="1.1"/>',
  help: '<circle cx="12" cy="12" r="9.5"/><path d="M9.3 9.2a2.8 2.8 0 0 1 5.4 1c0 1.9-2.7 2.6-2.7 2.6"/><path d="M12 16.8h.01"/>',
  camera: '<path d="M14.5 4.5h-5L7.5 7H4.5a2 2 0 0 0-2 2v8.5a2 2 0 0 0 2 2h15a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z"/><circle cx="12" cy="13" r="3.2"/>',
  orbit: '<path d="M20.5 16.5v-9L12 3 3.5 7.5v9L12 21z"/><path d="M3.8 7.6 12 12l8.2-4.4M12 21v-9"/>',
  top: '<path d="M12 3.5v11M7 10l5 5 5-5"/><path d="M4.5 20.5h15"/>',
  wrist: '<path d="M8 3.5V10a4 4 0 0 0 8 0V3.5"/><path d="M12 14v6.5M8.5 20.5h7"/>',
  rows: '<path d="M3.5 6h17M3.5 12h17M3.5 18h17"/>',
  chart: '<path d="M3.5 3.5v17h17"/><path d="m7.5 15 3.5-4.5 3.5 3 5-6.5"/>',
  panel: '<rect x="3.5" y="3.5" width="17" height="17" rx="2"/><path d="M14.5 3.5v17"/>',
  grid: '<rect x="3.5" y="3.5" width="7" height="7" rx="1"/><rect x="13.5" y="3.5" width="7" height="7" rx="1"/><rect x="13.5" y="13.5" width="7" height="7" rx="1"/><rect x="3.5" y="13.5" width="7" height="7" rx="1"/>',
  close: '<path d="M18 6 6 18M6 6l12 12"/>',
  check: '<path d="M20 6.5 9.5 17 4 11.5"/>',
  cross: '<path d="M17 7 7 17M7 7l10 10"/>',
  loop: '<path d="m17 2.5 3.5 3.5-3.5 3.5"/><path d="M3.5 11V9.5A3.5 3.5 0 0 1 7 6h13.5"/><path d="M7 21.5 3.5 18 7 14.5"/><path d="M20.5 13v1.5A3.5 3.5 0 0 1 17 18H3.5"/>',
  code: '<path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/>',
  teacher: '<path d="M22 9.5 12 4.5 2 9.5l10 5z"/><path d="M6 11.5v5c3.5 2.5 8.5 2.5 12 0v-5"/>',
  model: '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M19 9h3M19 15h3M2 9h3M2 15h3"/>',
  you: '<circle cx="12" cy="8" r="4"/><path d="M4.5 21a7.5 7.5 0 0 1 15 0"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  result: '<path d="m4.5 17 5.5-5-5.5-5"/><path d="M12.5 19h7"/>',
  flag: '<path d="M5 21.5V4"/><path d="M5 4h12.5l-2.5 4 2.5 4H5"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  all: '<path d="M12 2.5 2.5 7.5 12 12.5l9.5-5z"/><path d="m2.5 16.5 9.5 5 9.5-5M2.5 12l9.5 5 9.5-5"/>',
  live: '<circle cx="12" cy="12" r="4"/>',
  open: '<path d="M14 4.5h5.5V10M19.5 4.5 11 13M10 6H5.5a1 1 0 0 0-1 1v11.5a1 1 0 0 0 1 1H17a1 1 0 0 0 1-1V14"/>',
};

export function icon(name) {
  return `<svg class="ico ico-${name}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${PATHS[name] || ""}</svg>`;
}

// Give el the icon name (replacing any it had) and, when given, the words it stands for.
export function setIcon(el, name, label) {
  el.dataset.icon = name;
  const old = el.querySelector(":scope > svg.ico");
  if (old) old.outerHTML = icon(name); else el.insertAdjacentHTML("afterbegin", icon(name));
  if (label) {
    el.dataset.label = label;
    el.setAttribute("aria-label", label);
    el.title = label;
  }
}

export function applyIcons(root = document) {
  for (const el of root.querySelectorAll("[data-icon]")) setIcon(el, el.dataset.icon, el.dataset.label);
}
