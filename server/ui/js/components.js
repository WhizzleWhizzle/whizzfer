// Shared helpers and UI pieces: formatting, icons, copy buttons, toasts, menus, modals, charts, states.

// ---------------------------------------------------------------- formatting
export const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const LOCALE = new URLSearchParams(location.search).get("locale") || "en-US";
export function fmt(n, d = 0) {
  if (n == null || n === "" || isNaN(n)) return "–";
  return Number(n).toLocaleString(LOCALE, { minimumFractionDigits: d, maximumFractionDigits: d });
}
export const gb = (mb, d = 1) => (mb == null || isNaN(mb) ? "–" : (mb / 1024).toFixed(d));
export function bytes(b) {
  if (b == null || isNaN(b)) return "–";
  if (b >= 1024 ** 4) return (b / 1024 ** 4).toFixed(1) + " TB";
  if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(1) + " GB";
  if (b >= 1024 ** 2) return Math.round(b / 1024 ** 2) + " MB";
  if (b >= 1024) return Math.round(b / 1024) + " KB";
  return b + " B";
}
export function mbStr(mb) { return mb >= 1024 ? gb(mb) + " GB" : fmt(mb) + " MB"; }
export function compact(n) {
  if (n == null || isNaN(n)) return "–";
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 1 : 2).replace(/\.?0+$/, "") + "M";
  if (n >= 1e4) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "K";
  return fmt(n);
}
export const kfmt = (n) => (n >= 1000 ? (n / 1000).toFixed(1).replace(/\.0$/, "") + "K" : String(n));
export const ctxShort = (n) => (n >= 1024 ? Math.round(n / 1024) + "K" : String(n));
export function duration(s) {
  if (s == null || isNaN(s)) return "–";
  s = Math.max(0, Math.round(s));
  if (s < 60) return s + " s";
  const m = Math.floor(s / 60), h = Math.floor(m / 60), d = Math.floor(h / 24);
  if (d) return `${d}d ${h % 24}h`;
  if (h) return `${h}h ${m % 60}m`;
  return `${m}m`;
}
export function ago(t) {
  if (!t) return "Never";
  const s = Date.now() / 1000 - t;
  if (s < 10) return "Now";
  if (s < 60) return Math.round(s) + " s ago";
  if (s < 3600) return Math.round(s / 60) + " min ago";
  if (s < 86400) return Math.round(s / 3600) + " h ago";
  if (s < 86400 * 2) return "Yesterday";
  return dateShort(t);
}
export const dateShort = (t) => new Date(t * 1000).toLocaleDateString(LOCALE, { month: "short", day: "numeric" });
export const timeShort = (t) => new Date(t * 1000).toLocaleTimeString(LOCALE, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
export const shortGpu = (n) => String(n || "GPU").replace(/^(NVIDIA )?(GeForce )?/i, "");
export function same(a, b) {
  if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) < 1e-9;
  return a === b || (a == null && b == null);
}
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];

// ---------------------------------------------------------------- icons and small pieces
export const icon = (n, cls = "") => `<svg class="i ${cls}" aria-hidden="true"><use href="#i-${n}"/></svg>`;
export const copyBtn = (text, { sm = false, title = "Copy", label = "" } = {}) =>
  label
    ? `<button class="btn secondary sm copy" data-copy="${esc(text)}" title="${esc(title)}">${icon("copy", "sm")}${esc(label)}</button>`
    : `<button class="ibtn ${sm ? "sm" : ""} copy" data-copy="${esc(text)}" title="${esc(title)}" aria-label="${esc(title)}">${icon("copy", sm ? "sm" : "")}</button>`;
export function seg(items, value, { attr = "data-v", cls = "", disabled = false } = {}) {
  return `<div class="seg ${cls}" role="radiogroup">${items.map((it) => {
    const v = typeof it === "object" ? it.value : it, l = typeof it === "object" ? it.label : it, c = typeof it === "object" && it.count != null ? `<span class="c">${esc(it.count)}</span>` : "";
    const mono = typeof it === "object" && it.mono ? " mono" : "";
    return `<button type="button" role="radio" aria-checked="${String(v) === String(value)}" class="${String(v) === String(value) ? "on" : ""}${mono}" ${attr}="${esc(v)}"${disabled || (typeof it === "object" && it.disabled) ? " disabled" : ""}${typeof it === "object" && it.title ? ` title="${esc(it.title)}"` : ""}>${esc(l)}${c}</button>`;
  }).join("")}</div>`;
}
export const switchEl = (on, attrs = "", disabled = false) => `<button type="button" role="switch" aria-checked="${!!on}" class="switch ${on ? "on" : ""}" ${attrs}${disabled ? " disabled" : ""}></button>`;
export function setSwitch(el, on) { el.classList.toggle("on", !!on); el.setAttribute("aria-checked", String(!!on)); }
export function rangeEl(v, lo, hi, step, attrs = "") {
  const p = hi > lo ? ((v - lo) / (hi - lo)) * 100 : 0;
  return `<input type="range" class="range" min="${lo}" max="${hi}" step="${step}" value="${v}" style="--p:${p}%" ${attrs}>`;
}
export function syncRange(el) { const lo = +el.min, hi = +el.max; el.style.setProperty("--p", (hi > lo ? ((+el.value - lo) / (hi - lo)) * 100 : 0) + "%"); }
export function mark(letter) { return `<div class="mono-mark">${esc(String(letter || "?").slice(0, 1).toUpperCase())}</div>`; }

// deployment state -> dot + label
export function depState(d) {
  const s = (d && d.status) || {}, st = s.state || "stopped", act = s.activity;
  if (st === "ready" && (act === "generating" || act === "prefill")) return { key: "live", dot: "live", label: act === "prefill" ? "Reading prompt" : "Generating", running: true };
  if (st === "ready") return { key: "idle", dot: "ok", label: "Idle", running: true };
  if (st === "starting") return { key: "starting", dot: "starting", label: "Starting", running: true };
  if (st === "stopping") return { key: "stopping", dot: "starting", label: "Stopping", running: true };
  if (st === "error") return { key: "error", dot: "err", label: "Failed", running: false };
  return { key: "stopped", dot: "", label: "Stopped", running: false };
}
export function stateBadge(d) {
  const x = depState(d);
  if (x.key === "live") return `<span class="badge accent"><span class="dot live"></span>${x.label}</span>`;
  if (x.key === "idle") return `<span class="badge plain"><span class="dot ok"></span>Serving · idle</span>`;
  if (x.key === "starting" || x.key === "stopping") return `<span class="badge warn"><span class="dot starting"></span>${x.label}</span>`;
  if (x.key === "error") return `<span class="badge err"><span class="dot err"></span>Failed</span>`;
  return `<span class="badge plain"><span class="dot"></span>Stopped</span>`;
}

// colour for a running deployment: accent, then its tint, then neutral shades (never a rainbow)
const DEP_COLORS = ["var(--accent)", "var(--chart-2)", "color-mix(in srgb, var(--accent) 45%, var(--fg-3))", "color-mix(in srgb, var(--chart-2) 50%, var(--fg-4))"];
export function depColor(name, servingNames) {
  const i = (servingNames || []).indexOf(name);
  return i < 0 ? "var(--fg-4)" : DEP_COLORS[i % DEP_COLORS.length];
}

// ---------------------------------------------------------------- states
export function emptyState({ icon: ic = "box", title, desc = "", actions = "", sm = false } = {}) {
  return `<div class="empty${sm ? " sm" : ""}"><span class="ei">${icon(ic)}</span><div class="et">${esc(title)}</div>${desc ? `<div class="ed">${desc}</div>` : ""}${actions ? `<div class="ea">${actions}</div>` : ""}</div>`;
}
export const loadingState = (txt = "Loading…") => `<div class="loading"><span class="spinner"></span>${esc(txt)}</div>`;
export function errorState(err, { title = "Something went wrong", retry = true, log = null } = {}) {
  const msg = err && err.message ? err.message : String(err || "");
  return `<div class="errbox"><div class="et">${icon("alert")}${esc(title)}</div><div class="ed">${esc(msg)}</div>${log ? `<pre>${esc(log)}</pre>` : ""}${retry ? `<div><button class="btn secondary sm" data-retry>${icon("refresh", "sm")}Try again</button></div>` : ""}</div>`;
}

// ---------------------------------------------------------------- clipboard + toasts
export function writeClip(t) {
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(t);
  return new Promise((ok, fail) => {  // http://host:port over a private network is not a secure context
    const ta = Object.assign(document.createElement("textarea"), { value: t });
    ta.style.cssText = "position:fixed;top:-1000px;opacity:0";
    document.body.appendChild(ta);
    ta.select();
    const done = document.execCommand("copy");
    ta.remove();
    done ? ok() : fail(new Error("the browser refused"));
  });
}
export function toast(msg, kind = "") {
  const box = document.getElementById("toasts");
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.innerHTML = (kind === "err" ? icon("alert", "sm") : icon("check", "sm")) + `<span class="tx">${esc(msg)}</span>`;
  box.appendChild(t);
  requestAnimationFrame(() => requestAnimationFrame(() => t.classList.add("on")));
  setTimeout(() => { t.classList.remove("on"); setTimeout(() => t.remove(), 220); }, kind === "err" ? 6000 : 1600);
}
export function copyText(text, el, msg = "Copied to clipboard") {
  return writeClip(text).then(() => {
    if (el) {
      const use = el.querySelector("use"), prev = use && use.getAttribute("href");
      if (use) use.setAttribute("href", "#i-check");
      el.classList.add("done");
      clearTimeout(el._t);
      el._t = setTimeout(() => { if (use) use.setAttribute("href", prev); el.classList.remove("done"); }, 1200);
    }
    toast(msg);
  }, (e) => toast("Could not copy: " + e.message, "err"));
}
// one delegated handler for every [data-copy] button
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (!b) return;
  e.preventDefault(); e.stopPropagation();
  let text = b.dataset.copy;
  if (b.dataset.copyFrom) { const src = document.querySelector(b.dataset.copyFrom) || b.closest(".cblock")?.querySelector("code"); text = src ? src.textContent : ""; }
  if (typeof b._copy === "function") text = b._copy();
  copyText(text, b, b.dataset.copyMsg || "Copied to clipboard");
}, true);

// ---------------------------------------------------------------- popover menu
let openMenuEl = null;
export function closeMenu() { if (openMenuEl) { openMenuEl.remove(); openMenuEl = null; } }
/** menu(anchor, items, onPick): items [{value, label (html ok via html:), sub, checked, disabled, danger} | "-" | {label:"..", heading:true}] */
export function menu(anchor, items, onPick, { align = "left", minWidth } = {}) {
  closeMenu();
  const m = document.createElement("div");
  m.className = "menu";
  m.setAttribute("role", "menu");
  m.innerHTML = items.map((it, i) => {
    if (it === "-") return `<div class="msep"></div>`;
    if (it.heading) return `<div class="mlabel">${esc(it.label)}</div>`;
    return `<button role="menuitem" data-i="${i}"${it.disabled ? " disabled" : ""} class="${it.danger ? "danger" : ""}">${it.html || esc(it.label)}${it.sub ? `<span class="mi-sub">${esc(it.sub)}</span>` : ""}${it.checked ? `<span class="mi-check">${icon("check", "sm")}</span>` : ""}</button>`;
  }).join("");
  document.body.appendChild(m);
  const r = anchor.getBoundingClientRect();
  if (minWidth) m.style.minWidth = minWidth + "px"; else m.style.minWidth = Math.max(200, r.width) + "px";
  const mw = m.offsetWidth, mh = m.offsetHeight;
  let left = align === "right" ? r.right - mw : r.left;
  left = Math.max(8, Math.min(left, innerWidth - mw - 8));
  let top = r.bottom + 4;
  if (top + mh > innerHeight - 8) top = Math.max(8, r.top - mh - 4);
  m.style.left = left + "px"; m.style.top = top + "px";
  m.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-i]");
    if (!b || b.disabled) return;
    const it = items[+b.dataset.i];
    closeMenu();
    onPick(it.value, it);
  });
  const btns = $$("button[data-i]:not([disabled])", m);
  let k = btns.findIndex((b) => items[+b.dataset.i].checked);
  m.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); k = (k + (e.key === "ArrowDown" ? 1 : -1) + btns.length) % btns.length; btns[k].focus(); }
  });
  openMenuEl = m;
  (btns[Math.max(0, k)] || m).focus({ preventScroll: true });
  return m;
}
document.addEventListener("mousedown", (e) => { if (openMenuEl && !openMenuEl.contains(e.target)) closeMenu(); }, true);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });
window.addEventListener("resize", closeMenu);
window.addEventListener("hashchange", closeMenu);

// ---------------------------------------------------------------- modal / confirm
export function modal({ title, body, footer = "", wide = false, onClose } = {}) {
  const s = document.createElement("div");
  s.className = "scrim";
  s.innerHTML = `<div class="modal${wide ? " wide" : ""}" role="dialog" aria-modal="true" aria-label="${esc(title)}"><div class="mh"><h3>${esc(title)}</h3><button class="ibtn" data-close aria-label="Close">${icon("x")}</button></div><div class="mb">${body}</div>${footer ? `<div class="mf">${footer}</div>` : ""}</div>`;
  document.body.appendChild(s);
  const close = () => { s.remove(); document.removeEventListener("keydown", key); if (onClose) onClose(); };
  const key = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", key);
  s.addEventListener("mousedown", (e) => { if (e.target === s) close(); });
  s.querySelector("[data-close]").addEventListener("click", close);
  const first = s.querySelector(".mf .primary, .mb input, .mb textarea, .mf button");
  if (first) setTimeout(() => first.focus(), 30);
  return { el: s, close };
}
export function confirmDialog({ title, message, ok = "OK", cancel = "Cancel", danger = false }) {
  return new Promise((resolve) => {
    let done = false;
    const m = modal({
      title, body: `<div>${message}</div>`,
      footer: `<button class="btn ghost" data-no>${esc(cancel)}</button><button class="btn ${danger ? "secondary danger" : "primary"}" data-yes>${esc(ok)}</button>`,
      onClose: () => { if (!done) resolve(false); },
    });
    m.el.querySelector("[data-no]").onclick = () => { done = true; resolve(false); m.close(); };
    m.el.querySelector("[data-yes]").onclick = () => { done = true; resolve(true); m.close(); };
  });
}
export function promptDialog({ title, message = "", label = "", value = "", placeholder = "", ok = "OK", mono = false }) {
  return new Promise((resolve) => {
    let done = false;
    const m = modal({
      title, body: `${message ? `<div>${message}</div>` : ""}<div class="field">${label ? `<div class="fl"><span>${esc(label)}</span></div>` : ""}<div class="input-group"><input class="${mono ? "mono" : ""}" value="${esc(value)}" placeholder="${esc(placeholder)}" spellcheck="false"></div></div>`,
      footer: `<button class="btn ghost" data-no>Cancel</button><button class="btn primary" data-yes>${esc(ok)}</button>`,
      onClose: () => { if (!done) resolve(null); },
    });
    const inp = m.el.querySelector("input");
    setTimeout(() => { inp.focus(); inp.select(); }, 30);
    const yes = () => { done = true; resolve(inp.value.trim()); m.close(); };
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") yes(); });
    m.el.querySelector("[data-no]").onclick = () => { done = true; resolve(null); m.close(); };
    m.el.querySelector("[data-yes]").onclick = yes;
  });
}

// ---------------------------------------------------------------- charts
export function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
/** sparkline SVG markup. vals: numbers. */
export function sparkline(vals, { w = 52, h = 18, color = "var(--accent)", area = false, min: mn, max: mx } = {}) {
  vals = (vals || []).filter((v) => v != null && !isNaN(v));
  if (vals.length < 2) return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><path d="M2 ${h - 2} L ${w - 2} ${h - 2}" stroke="var(--line-strong)" stroke-width="1.5" stroke-linecap="round" fill="none"/></svg>`;
  const min = mn != null ? mn : Math.min(...vals), max = mx != null ? mx : Math.max(...vals), pad = 2;
  const pts = vals.map((v, i) => [pad + (i * (w - 2 * pad)) / (vals.length - 1), h - pad - ((v - min) / (max - min || 1)) * (h - 2 * pad)]);
  const d = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">` +
    (area ? `<path d="${d} L ${pts[pts.length - 1][0].toFixed(1)} ${h} L ${pts[0][0].toFixed(1)} ${h} Z" fill="var(--accent-soft)"/>` : "") +
    `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}
/**
 * Line chart in the mockup style (520 x 190 viewBox, right-side y labels, 4 x labels).
 * series: [{name, color, area, pts: [[x, y], ...]}]; x is numeric (time or index).
 * opts: {yMax, yMin, unit, xLabels: [strings] | xFmt(x), x0, x1, yFmt, tip(x) }
 */
export function lineChart(el, series, opts = {}) {
  const live = series.filter((s) => s.pts && s.pts.length);
  if (!live.length) { el.innerHTML = `<div class="chart-empty">${esc(opts.empty || "No data yet")}</div>`; return; }
  const W = 520, H = 190, padB = 22, padT = 8, padR = 40;
  const xs = live.flatMap((s) => s.pts.map((p) => p[0])), ys = live.flatMap((s) => s.pts.map((p) => p[1]));
  let x0 = opts.x0 != null ? opts.x0 : Math.min(...xs), x1 = opts.x1 != null ? opts.x1 : Math.max(...xs);
  if (x1 === x0) { x0 -= 1; x1 += 1; }
  const min = opts.yMin || 0, max = opts.yMax || niceMax(Math.max(1, ...ys) * 1.1);
  const X = (x) => ((x - x0) / (x1 - x0)) * (W - padR), Y = (y) => padT + (H - padT - padB) * (1 - (Math.min(max, Math.max(min, y)) - min) / (max - min || 1));
  const yFmt = opts.yFmt || ((v) => (max <= 4 && !Number.isInteger(v) ? fmt(v, 1) : fmt(v)) + (opts.unit || ""));
  let out = "";
  for (let g = 0; g <= 4; g++) {
    const y = padT + ((H - padT - padB) * g) / 4, v = max - ((max - min) * g) / 4;
    out += `<line x1="0" x2="${W - padR}" y1="${y}" y2="${y}" stroke="var(--line)"/><text x="${W}" y="${y + 4}" text-anchor="end" font-size="11" fill="var(--fg-3)" font-family="var(--font-sans)">${esc(yFmt(v))}</text>`;
  }
  const labels = opts.xLabels || [0, 1, 2, 3].map((i) => (opts.xFmt ? opts.xFmt(x0 + ((x1 - x0) * i) / 3) : ""));
  labels.forEach((t, i) => out += `<text x="${(i * (W - padR)) / (labels.length - 1)}" y="${H - 4}" text-anchor="${i === 0 ? "start" : i === labels.length - 1 ? "end" : "middle"}" font-size="11" fill="var(--fg-3)" font-family="var(--font-sans)">${esc(t)}</text>`);
  for (const s of live) {
    const pts = s.pts.map((p) => [X(p[0]), Y(p[1])]);
    const d = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    if (s.area && pts.length > 1) out += `<path d="${d} L ${pts[pts.length - 1][0].toFixed(1)} ${H - padB} L ${pts[0][0].toFixed(1)} ${H - padB} Z" fill="var(--accent-soft)"/>`;
    if (pts.length === 1) out += `<circle cx="${pts[0][0]}" cy="${pts[0][1]}" r="2.5" fill="${s.color}"/>`;
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.5" stroke-linejoin="round"/>`;
  }
  out += `<line class="xh" x1="0" x2="0" y1="${padT}" y2="${H - padB}" stroke="var(--line-strong)" visibility="hidden"/><g class="hd"></g><rect x="0" y="0" width="${W - padR}" height="${H - padB}" fill="transparent"/>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${out}</svg><div class="chart-tip"></div>`;
  // hover readout
  const svg = el.querySelector("svg"), tip = el.querySelector(".chart-tip"), xh = svg.querySelector(".xh"), hd = svg.querySelector(".hd");
  const base = live.reduce((a, s) => (s.pts.length > a.pts.length ? s : a), live[0]).pts;
  const near = (s, xv) => s.pts.reduce((a, q) => (Math.abs(q[0] - xv) < Math.abs(a[0] - xv) ? q : a));
  svg.querySelector("rect").addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(), mx = ((ev.clientX - r.left) / r.width) * W;
    let bi = 0, bd = Infinity;
    base.forEach((p, i) => { const dd = Math.abs(X(p[0]) - mx); if (dd < bd) { bd = dd; bi = i; } });
    const xv = base[bi][0], px = X(xv);
    xh.setAttribute("x1", px); xh.setAttribute("x2", px); xh.setAttribute("visibility", "visible");
    hd.innerHTML = live.map((s) => { const p = near(s, xv); return `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3.5" fill="${s.color}" stroke="var(--surface)" stroke-width="1.5"/>`; }).join("");
    const head = opts.tipX ? opts.tipX(xv) : "";
    tip.innerHTML = (head ? `<div>${esc(head)}</div>` : "") + live.map((s) => `<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${s.color};margin-right:6px"></span>${esc(s.name || "")} <b>${esc(yFmt(near(s, xv)[1]))}</b></div>`).join("");
    tip.style.display = "block";
    const cw = el.clientWidth, left = (px / W) * (r.width) + 18 + 14;
    tip.style.left = Math.min(left, cw - tip.offsetWidth - 4) + "px";
    tip.style.top = "8px";
  });
  svg.querySelector("rect").addEventListener("mouseleave", () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); hd.innerHTML = ""; });
}

/** render html into el only when it changed (keeps hover/focus/scroll stable across polls) */
export function patchHtml(el, html) {
  if (!el) return false;
  if (el._html === html) return false;
  el._html = html;
  el.innerHTML = html;
  return true;
}

/** split the hash's query part (#/x?y=1) */
export function hashQuery() { const i = location.hash.indexOf("?"); return new URLSearchParams(i >= 0 ? location.hash.slice(i + 1) : ""); }

/** debounce */
export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
