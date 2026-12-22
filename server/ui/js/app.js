// App shell: merged desktop chrome (sidebar toggle, history, Ctrl+K palette, breadcrumbs, status pill),
// collapsible icon-rail sidebar (New deployment, nav, Serving, Hardware), inset canvas, polling fan-out.
import { parse, start, NAV_OF, depHref, href, go } from "./router.js";
import { state, on, refresh, servingNames } from "./store.js";
import { esc, fmt, gb, shortGpu, depState, depColor, patchHtml, $, $$, promptDialog, toast, copyText } from "./components.js";
import { setKey } from "./api.js";
import { trackTps, startDeployment, stopDeployment } from "./pages/shared.js";

const PAGES = {
  overview: () => import("./pages/overview.js"),
  deployments: () => import("./pages/deployments.js"),
  deployment: () => import("./pages/deployment.js"),
  new: () => import("./pages/new.js"),
  cluster: () => import("./pages/cluster.js"),
  sessions: () => import("./pages/sessions.js"),
  playground: () => import("./pages/playground.js"),
  models: () => import("./pages/models.js"),
  settings: () => import("./pages/settings.js"),
  system: () => import("./pages/system.js"),
};

const PAGE_LABEL = {
  overview: "Overview",
  deployments: "Deployments",
  deployment: "Deployments",
  new: "Deployments",
  cluster: "Cluster",
  sessions: "Sessions",
  playground: "Playground",
  models: "Models",
  settings: "Settings",
  system: "System",
};

const appEl = $("#app");
const main = $("#main");
const IS_MAC = /mac|darwin/i.test(navigator.platform || navigator.userAgent || "");
const MOD_KEY = IS_MAC ? "⌘" : "Ctrl+";
const ALT_KEY = IS_MAC ? "⌥" : "Alt+";
let cur = null, curPage = null, curRoute = null, seq = 0;

if (IS_MAC) {
  $("#histBack").title = `Back (${ALT_KEY}←)`;
  $("#histFwd").title = `Forward (${ALT_KEY}→)`;
  $("#cmdBtn").title = `Search (${MOD_KEY}K)`;
}

// ---------------------------------------------------------------- history (Back / Forward)
const navHistory = [];
let navIdx = -1;
let steppingHistory = false;

function syncHistoryBtns() {
  $("#histBack").disabled = navIdx <= 0;
  $("#histFwd").disabled = navIdx < 0 || navIdx >= navHistory.length - 1;
}

function recordHistory(hash) {
  if (steppingHistory) { steppingHistory = false; syncHistoryBtns(); return; }
  if (navHistory[navIdx] === hash) { syncHistoryBtns(); return; }
  navHistory.splice(navIdx + 1);
  navHistory.push(hash);
  if (navHistory.length > 50) navHistory.shift();
  navIdx = navHistory.length - 1;
  syncHistoryBtns();
}

function goHistory(delta) {
  const next = navIdx + delta;
  if (next < 0 || next >= navHistory.length) return;
  navIdx = next;
  steppingHistory = true;
  syncHistoryBtns();
  location.hash = navHistory[navIdx];
}

$("#histBack").addEventListener("click", () => goHistory(-1));
$("#histFwd").addEventListener("click", () => goHistory(1));

// ---------------------------------------------------------------- breadcrumbs
function renderCrumbs(r) {
  let list;
  if (r.page === "deployment") {
    list = [{ label: "Deployments", to: "#/deployments" }, { label: r.name || "", mono: true }];
  } else if (r.page === "new") {
    list = [{ label: "Deployments", to: "#/deployments" }, { label: "New deployment" }];
  } else {
    list = [
      { label: "Whizzfer", to: r.page === "overview" ? null : "#/overview" },
      { label: PAGE_LABEL[r.page] || "Overview" },
    ];
  }
  const html = list.map((c, i) => {
    const sep = i > 0 ? `<span class="csep">/</span>` : "";
    if (c.to) return `${sep}<a href="${c.to}">${esc(c.label)}</a>`;
    return `${sep}<span class="ccur${c.mono ? " mono" : ""}">${esc(c.label)}</span>`;
  }).join("");
  patchHtml($("#chromeCrumbs"), html);
}

// ---------------------------------------------------------------- routing
async function onRoute(r) {
  if (r.unknown && /^#\/?cluster(?:\/|\?|$)/i.test(location.hash || "")) {
    r = { page: "cluster", q: r.q };
  }
  curRoute = r;
  recordHistory(location.hash || "#/overview");
  renderCrumbs(r);
  const activeNav = r.page === "cluster" ? "cluster" : NAV_OF[r.page];
  $$(".side .nav a").forEach((a) => a.classList.toggle("on", a.dataset.nav === activeNav));
  if (cur && curPage === r.page && cur.route && cur.route(r) !== false) return;
  const my = ++seq;
  if (cur && cur.destroy) try { cur.destroy(); } catch (e) { console.error(e); }
  cur = null; curPage = r.page;
  let mod;
  try { mod = await PAGES[r.page](); } catch (e) {
    console.error(e);
    main.innerHTML = `<div class="view"><header class="top"><h1>Error</h1></header><div class="scroll"><div class="page"><div class="errbox"><div class="et">This page failed to load</div><div class="ed">${esc(e.message)}</div></div></div></div></div>`;
    return;
  }
  if (my !== seq) return;
  main.innerHTML = "";
  main.scrollTop = 0;
  try {
    cur = mod.mount(main, r) || {};
    if (state.overview && cur.update) cur.update(state.overview);
  } catch (e) {
    console.error(e);
    main.innerHTML = `<div class="view"><header class="top"><h1>Error</h1></header><div class="scroll"><div class="page"><div class="errbox"><div class="et">This page failed to render</div><div class="ed">${esc(e.message)}</div></div></div></div></div>`;
  }
}

// ---------------------------------------------------------------- sidebar collapse
function setCollapsed(on) {
  appEl.classList.toggle("collapsed", on);
  $("#sideToggle").title = on ? `Expand sidebar (${MOD_KEY}B)` : `Collapse sidebar (${MOD_KEY}B)`;
  $("#sideToggle").setAttribute("aria-label", on ? "Expand sidebar" : "Collapse sidebar");
  try { localStorage.setItem("mdl-side-collapsed", on ? "1" : "0"); } catch (e) {}
}
$("#sideToggle").title = `Collapse sidebar (${MOD_KEY}B)`;
try { if (localStorage.getItem("mdl-side-collapsed") === "1") setCollapsed(true); } catch (e) {}
$("#sideToggle").addEventListener("click", () => setCollapsed(!appEl.classList.contains("collapsed")));

// ---------------------------------------------------------------- sidebar + top status pill
function meterLevel(pct) {
  return pct >= 95 ? "err" : pct >= 85 ? "warn" : "";
}

function renderSide(ov) {
  const err = state.overviewError;
  const deps = (ov && ov.deployments) || [];
  const serving = deps.filter((d) => depState(d).running);

  // Top chrome status pill
  const online = !err && ov != null;
  const port = (ov && ov.endpoint && ov.endpoint.port) || 8092;
  const dot = $("#statusDot");
  dot.className = "dot flat " + (online ? "ok" : ov ? "err" : "warn");
  $("#statusText").textContent = online ? `Online · ${port}` : ov ? "Offline" : "Connecting…";
  const verRaw = ov && ov.version ? String(ov.version).replace(/^whizzfer\s*/i, "") : "";
  $("#ver").textContent = verRaw ? `v${verRaw}` : "";
  $("#ver").title = (ov && ov.version) || "";
  $("#statusPill").title = ov && ov.fake ? `Fake engines · ${location.host}` : location.host;

  // Nav counters
  $("#navDeps").textContent = ov ? deps.length : "";
  const cl = ov && ov.cluster;
  const navCl = $("#navCluster");
  if (navCl) navCl.textContent = cl && cl.node_count > 0 ? `${cl.online_count ?? cl.online_nodes ?? cl.node_count}` : "";
  const ns = ov && ov.totals ? ov.totals.sessions : null;
  $("#navSess").textContent = ns ? ns : "";

  // Serving section (flat rows, only visible while something is serving)
  $("#serving").classList.toggle("hidden", !serving.length);
  const servingHtml = serving.map((d) => {
    const s = depState(d), st = d.status || {};
    const rt = s.key === "live" ? `${fmt(st.decode_tps || 0, 0)} tok/s` : s.key === "idle" ? "Idle" : `${s.label}…`;
    return `<button type="button" data-dep="${esc(d.name)}" title="${esc(d.name)} · ${esc(d.model_label || d.model)}">
      <span class="left"><span class="dot-slot"><span class="dot ${s.dot} flat"></span></span><span class="nm">${esc(d.name)}</span></span>
      <span class="rt num">${esc(rt)}</span>
    </button>`;
  }).join("");
  patchHtml($("#servingList"), servingHtml);

  // Hardware meters (Apple Silicon unified memory OR discrete GPU + Memory)
  const names = servingNames();
  const gpus = (ov && ov.gpus) || [];
  const isUnified = !!(gpus[0] && gpus[0].unified);
  let m = "";
  if (isUnified) {
    const g = gpus[0];
    const wiredTot = g.wired_limit_mb || g.mem_total_mb || 1;
    const wiredUsed = g.mem_used_mb || 0;
    const sysRamTot = g.system_ram_mb || (ov && ov.ram && ov.ram.total_mb) || wiredTot;
    let used = 0;
    const segs = (g.allocations || []).filter((a) => a.mb > 0).map((a) => {
      used += a.mb;
      return `<i style="width:${Math.min(100, (100 * a.mb) / wiredTot)}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`;
    }).join("");
    const other = Math.max(0, wiredUsed - used);
    const pct = (100 * wiredUsed) / wiredTot;
    m += `<div class="meter ${meterLevel(pct)}" title="${esc(g.name)} · ${gb(wiredTot)} GB wired budget of ${gb(sysRamTot)} GB unified RAM">
      <div class="row"><span>${esc(shortGpu(g.name))}</span><span class="num">${gb(wiredUsed)} / ${gb(wiredTot)} GB</span></div>
      <div class="bar">${segs}${other > 0 ? `<i class="o" style="width:${Math.min(100, (100 * other) / wiredTot)}%"></i>` : ""}</div>
    </div>`;
    if (ov && ov.ram && ov.ram.total_mb) {
      const r = ov.ram, tot = r.total_mb, usedMb = Math.max(0, tot - r.free_mb);
      const rPct = (100 * usedMb) / tot;
      m += `<div class="meter ${meterLevel(rPct)}" title="Unified system memory">
        <div class="row"><span>Unified RAM</span><span class="num">${gb(usedMb)} / ${gb(tot)} GB</span></div>
        <div class="bar"><i class="o" style="width:${Math.min(100, rPct)}%"></i></div>
      </div>`;
    }
  } else {
    for (const g of gpus) {
      const tot = g.mem_total_mb || 1;
      let used = 0;
      const segs = (g.allocations || []).filter((a) => a.mb > 0).map((a) => {
        used += a.mb;
        return `<i style="width:${(100 * a.mb) / tot}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`;
      }).join("");
      const other = Math.max(0, (g.mem_used_mb || 0) - used);
      const pct = (100 * (g.mem_used_mb || 0)) / tot;
      m += `<div class="meter ${meterLevel(pct)}" title="${esc(g.name)}${g.others && g.others.length ? "\nAlso used by " + esc(g.others.join(", ")) : ""}">
        <div class="row"><span>${esc(shortGpu(g.name))}</span><span class="num">${gb(g.mem_used_mb)} / ${gb(g.mem_total_mb)} GB</span></div>
        <div class="bar">${segs}${other > 0 ? `<i class="o" style="width:${(100 * other) / tot}%"></i>` : ""}</div>
      </div>`;
    }
    if (ov && ov.ram && ov.ram.total_mb) {
      const r = ov.ram, tot = r.total_mb, usedMb = Math.max(0, tot - r.free_mb);
      let alloc = 0;
      const segs = (r.allocations || []).filter((a) => a.mb > 0).map((a) => {
        alloc += a.mb;
        return `<i style="width:${(100 * a.mb) / tot}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`;
      }).join("");
      const other = Math.max(0, usedMb - alloc);
      const pct = (100 * usedMb) / tot;
      m += `<div class="meter ${meterLevel(pct)}">
        <div class="row"><span>Memory</span><span class="num">${gb(usedMb)} / ${gb(tot)} GB</span></div>
        <div class="bar">${segs}${other > 0 ? `<i class="o" style="width:${(100 * other) / tot}%"></i>` : ""}</div>
      </div>`;
    }
  }
  $("#hwSection").classList.toggle("hidden", !m);
  patchHtml($("#meters"), m);
}
$("#servingList").addEventListener("click", (e) => {
  const b = e.target.closest("[data-dep]");
  if (b) go(depHref(b.dataset.dep));
});

// ---------------------------------------------------------------- theme
function renderThemeBtn() {
  const light = document.documentElement.dataset.theme === "light";
  $("#themeBtn use").setAttribute("href", light ? "#i-moon" : "#i-sun");
  $("#themeBtn").title = light ? "Switch to dark theme" : "Switch to light theme";
}
function toggleTheme() {
  const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("mdl-theme", t); } catch (e) {}
  renderThemeBtn();
  window.dispatchEvent(new CustomEvent("mdl-theme", { detail: t }));
}
$("#themeBtn").addEventListener("click", toggleTheme);
matchMedia("(prefers-color-scheme: light)").addEventListener("change", (e) => {
  let saved = null; try { saved = localStorage.getItem("mdl-theme"); } catch (x) {}
  if (!saved) { document.documentElement.dataset.theme = e.matches ? "light" : "dark"; renderThemeBtn(); }
});
renderThemeBtn();

// ---------------------------------------------------------------- Ctrl+K Command Palette
const cmdOverlay = $("#cmdOverlay");
const cmdInput = $("#cmdInput");
const cmdList = $("#cmdList");
let cmdOpen = false;
let cmdFiltered = [];
let cmdSel = 0;

function buildPaletteItems() {
  const items = [];
  const pages = [
    ["overview", "Overview"],
    ["deployments", "Deployments"],
    ["cluster", "Cluster"],
    ["sessions", "Sessions"],
    ["playground", "Playground"],
    ["models", "Models"],
    ["settings", "Settings"],
    ["system", "System"],
  ];
  for (const [id, label] of pages) items.push({ id: `page:${id}`, label, group: "Go to", kw: "page open", hint: "Page" });
  for (const d of (state.overview && state.overview.deployments) || []) {
    const s = depState(d);
    items.push({ id: `open:${d.name}`, label: d.name, group: "Deployments", kw: d.model_label || d.model || "", hint: s.label });
    if (s.running && s.key !== "starting" && s.key !== "stopping") {
      items.push({ id: `chat:${d.name}`, label: `Chat with ${d.name}`, group: "Deployments", kw: "playground", hint: "Playground" });
      items.push({ id: `stop:${d.name}`, label: `Stop ${d.name}`, group: "Deployments", kw: "", hint: "Action" });
    } else if (!s.running && d.installed !== false) {
      items.push({ id: `start:${d.name}`, label: `Start ${d.name}`, group: "Deployments", kw: "run serve", hint: "Action" });
    }
  }
  items.push({ id: "act:new", label: "New deployment", group: "Actions", kw: "create add", hint: "Action" });
  items.push({ id: "act:copy-url", label: "Copy endpoint URL", group: "Actions", kw: "base url api", hint: "Action" });
  const light = document.documentElement.dataset.theme === "light";
  items.push({ id: "act:theme", label: light ? "Switch to dark theme" : "Switch to light theme", group: "Actions", kw: "theme appearance dark light", hint: "Appearance" });
  const collapsed = appEl.classList.contains("collapsed");
  items.push({ id: "act:sidebar", label: collapsed ? "Expand sidebar" : "Collapse sidebar", group: "Actions", kw: "sidebar rail", hint: `${MOD_KEY}B` });
  return items;
}

function renderPalette() {
  const q = cmdInput.value.trim().toLowerCase();
  const all = buildPaletteItems();
  cmdFiltered = q ? all.filter((it) => `${it.label} ${it.kw} ${it.group}`.toLowerCase().includes(q)) : all;
  if (cmdSel >= cmdFiltered.length) cmdSel = Math.max(0, cmdFiltered.length - 1);
  if (!cmdFiltered.length) {
    cmdList.innerHTML = `<div class="cmd-empty">No matches</div>`;
    return;
  }
  let html = "", lastGroup = null;
  cmdFiltered.forEach((it, idx) => {
    if (it.group !== lastGroup) {
      lastGroup = it.group;
      html += `<div class="cmd-group">${esc(it.group)}</div>`;
    }
    html += `<button type="button" class="cmd-item${idx === cmdSel ? " sel" : ""}" data-idx="${idx}"><span>${esc(it.label)}</span><span class="hint">${esc(it.hint)}</span></button>`;
  });
  cmdList.innerHTML = html;
  const selEl = cmdList.querySelector(".cmd-item.sel");
  if (selEl) selEl.scrollIntoView({ block: "nearest" });
}

function openPalette() {
  cmdOpen = true;
  cmdSel = 0;
  cmdInput.value = "";
  cmdOverlay.classList.remove("hidden");
  $("#cmdBtn").classList.add("on");
  renderPalette();
  cmdInput.focus();
}

function closePalette() {
  if (!cmdOpen) return;
  cmdOpen = false;
  cmdOverlay.classList.add("hidden");
  $("#cmdBtn").classList.remove("on");
}

function runPalette(id) {
  closePalette();
  const sep = id.indexOf(":");
  const kind = id.slice(0, sep), arg = id.slice(sep + 1);
  if (kind === "page") go(arg === "settings" ? "#/settings/keys" : href(arg));
  else if (kind === "open") go(depHref(arg));
  else if (kind === "chat") go(href("playground", arg));
  else if (kind === "start") startDeployment(arg);
  else if (kind === "stop") stopDeployment(arg);
  else if (id === "act:new") go("#/new");
  else if (id === "act:copy-url") {
    const ep = (state.overview && state.overview.endpoint) || {};
    const url = (ep.urls && ep.urls[0] && (ep.urls[0].url || ep.urls[0])) || ep.url || `http://127.0.0.1:${ep.port || 8092}/v1`;
    copyText(url, null, "Copied endpoint URL");
  } else if (id === "act:theme") toggleTheme();
  else if (id === "act:sidebar") setCollapsed(!appEl.classList.contains("collapsed"));
}

$("#cmdBtn").addEventListener("click", () => (cmdOpen ? closePalette() : openPalette()));
cmdOverlay.addEventListener("click", (e) => { if (e.target === cmdOverlay) closePalette(); });
cmdInput.addEventListener("input", () => { cmdSel = 0; renderPalette(); });
cmdInput.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.preventDefault(); closePalette(); }
  else if (e.key === "ArrowDown") { e.preventDefault(); if (cmdFiltered.length) { cmdSel = (cmdSel + 1) % cmdFiltered.length; renderPalette(); } }
  else if (e.key === "ArrowUp") { e.preventDefault(); if (cmdFiltered.length) { cmdSel = (cmdSel - 1 + cmdFiltered.length) % cmdFiltered.length; renderPalette(); } }
  else if (e.key === "Enter" && cmdFiltered[cmdSel]) { e.preventDefault(); runPalette(cmdFiltered[cmdSel].id); }
});
cmdList.addEventListener("click", (e) => {
  const b = e.target.closest("[data-idx]");
  if (b && cmdFiltered[+b.dataset.idx]) runPalette(cmdFiltered[+b.dataset.idx].id);
});

// App-wide keyboard shortcuts matching Desktop
document.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); cmdOpen ? closePalette() : openPalette(); return; }
  if (mod && e.key.toLowerCase() === "b") { e.preventDefault(); setCollapsed(!appEl.classList.contains("collapsed")); return; }
  if (e.altKey && e.key === "ArrowLeft") { e.preventDefault(); goHistory(-1); return; }
  if (e.altKey && e.key === "ArrowRight") { e.preventDefault(); goHistory(1); return; }
  if (e.key === "Escape" && cmdOpen) { e.preventDefault(); closePalette(); }
});

// ---------------------------------------------------------------- auth: reached through an allowed host with a key required
let asking = false;
window.addEventListener("mdl-unauthorized", async () => {
  if (asking) return;
  asking = true;
  const k = await promptDialog({ title: "API key required", message: "This Whizzfer requires an API key for access over the network. Paste one of your keys; it is kept in this browser only.", label: "API key", placeholder: "whz_…", ok: "Use key", mono: true });
  asking = false;
  if (k) { setKey(k); toast("Key saved in this browser"); refresh(); if (cur && cur.reload) cur.reload(); }
});

// ---------------------------------------------------------------- start
const qs = new URLSearchParams(location.search);
if (qs.get("key")) setKey(qs.get("key"));
if (qs.get("ask")) {
  try { sessionStorage.setItem("mdl-ask", JSON.stringify({ text: qs.get("ask"), max: qs.get("max"), model: qs.get("model") })); } catch (e) {}
  const u = new URL(location.href); u.searchParams.delete("ask"); u.searchParams.delete("max"); u.hash = "#/playground" + (qs.get("model") ? "/" + encodeURIComponent(qs.get("model")) : "");
  history.replaceState(null, "", u.toString());
}

on("overview", (ov) => { trackTps(ov); renderSide(ov); if (cur && cur.update) try { cur.update(ov); } catch (e) { console.error(e); } });
start(onRoute);
refresh();
