// App shell: sidebar (Serving card, nav, meters, theme), page mounting, polling fan-out.
import { parse, start, NAV_OF, depHref, go } from "./router.js";
import { state, on, refresh, servingNames } from "./store.js";
import { esc, fmt, gb, shortGpu, depState, depColor, patchHtml, $, $$, promptDialog, toast } from "./components.js";
import { setKey } from "./api.js";
import { trackTps } from "./pages/shared.js";

const PAGES = {
  overview: () => import("./pages/overview.js"),
  deployments: () => import("./pages/deployments.js"),
  deployment: () => import("./pages/deployment.js"),
  new: () => import("./pages/new.js"),
  sessions: () => import("./pages/sessions.js"),
  playground: () => import("./pages/playground.js"),
  models: () => import("./pages/models.js"),
  settings: () => import("./pages/settings.js"),
  system: () => import("./pages/system.js"),
};

const main = document.getElementById("main");
let cur = null, curPage = null, seq = 0;

async function onRoute(r) {
  $$("#nav a").forEach((a) => a.classList.toggle("on", a.dataset.nav === NAV_OF[r.page]));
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

// ---------------------------------------------------------------- sidebar
function renderSide(ov) {
  const err = state.overviewError;
  const deps = (ov && ov.deployments) || [];
  const serving = deps.filter((d) => depState(d).running);
  $("#servingCount").textContent = "";
  $("#serving").classList.toggle("hidden", !serving.length && !(err && !ov));
  let html;
  if (!ov && err) html = `<div class="none" style="color:var(--err)">Server not answering</div>`;
  else if (!serving.length) html = "";
  else html = serving.map((d) => {
    const s = depState(d), st = d.status || {};
    const rt = s.key === "live" ? `${fmt(st.decode_tps || 0, 0)} tok/s` : s.key === "idle" ? "Idle" : s.label + "…";
    return `<button data-dep="${esc(d.name)}" title="${esc(d.name)} · ${esc(d.model_label || d.model)}"><span class="dot ${s.dot}"></span><span class="nm">${esc(d.name)}</span><span class="rt num">${esc(rt)}</span></button>`;
  }).join("");
  patchHtml($("#servingList"), html);
  $("#navDeps").textContent = ov ? deps.length : "";
  const ns = ov && ov.totals ? ov.totals.sessions : null;
  $("#navSess").textContent = ns ? ns : "";
  // meters: one per GPU, then system memory, segments coloured by deployment
  const names = servingNames();
  let m = "";
  for (const g of (ov && ov.gpus) || []) {
    const tot = g.mem_total_mb || 1;
    let used = 0;
    const segs = (g.allocations || []).filter((a) => a.mb > 0).map((a) => { used += a.mb; return `<i style="width:${(100 * a.mb) / tot}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`; }).join("");
    const other = Math.max(0, (g.mem_used_mb || 0) - used);
    m += `<div class="meter" title="${esc(g.name)}${g.others && g.others.length ? "\nAlso used by " + esc(g.others.join(", ")) : ""}"><div class="row"><span>${esc(shortGpu(g.name))}</span><span class="num">${gb(g.mem_used_mb)} / ${gb(g.mem_total_mb)} GB</span></div><div class="bar">${segs}<i class="o" style="width:${(100 * other) / tot}%"></i></div></div>`;
  }
  if (ov && ov.ram && ov.ram.total_mb) {
    const r = ov.ram, used = r.total_mb - r.free_mb;
    m += `<div class="meter"><div class="row"><span>Memory</span><span class="num">${gb(used)} / ${gb(r.total_mb)} GB</span></div><div class="bar"><i style="width:${(100 * used) / r.total_mb}%"></i></div></div>`;
  }
  patchHtml($("#meters"), m ? `<div style="display:flex;flex-direction:column;gap:12px">${m}</div>` : "");
  if (ov) {
    $("#ver").textContent = ov.version ? String(ov.version).replace(/^modelator\s*/i, "") : "";
    $("#ver").title = ov.version || "";
    $("#who").textContent = location.host;
    $("#who").title = ov.fake ? "Fake engines (development mode)" : location.host;
    if (ov.fake) $("#who").textContent = location.host + " · fake";
  }
}
$("#servingList").addEventListener("click", (e) => { const b = e.target.closest("[data-dep]"); if (b) go(depHref(b.dataset.dep)); });

// ---------------------------------------------------------------- theme
function renderThemeBtn() {
  const light = document.documentElement.dataset.theme === "light";
  $("#themeBtn use").setAttribute("href", light ? "#i-moon" : "#i-sun");
  $("#themeBtn").title = light ? "Dark theme" : "Light theme";
}
$("#themeBtn").addEventListener("click", () => {
  const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("mdl-theme", t); } catch (e) { /* ignore */ }
  renderThemeBtn();
  window.dispatchEvent(new CustomEvent("mdl-theme", { detail: t }));
});
matchMedia("(prefers-color-scheme: light)").addEventListener("change", (e) => {
  let saved = null; try { saved = localStorage.getItem("mdl-theme"); } catch (x) { /* ignore */ }
  if (!saved) { document.documentElement.dataset.theme = e.matches ? "light" : "dark"; renderThemeBtn(); }
});
renderThemeBtn();

// ---------------------------------------------------------------- auth: reached through an allowed host with a key required
let asking = false;
window.addEventListener("mdl-unauthorized", async () => {
  if (asking) return;
  asking = true;
  const k = await promptDialog({ title: "API key required", message: "This Modelator requires an API key for access over the network. Paste one of your keys; it is kept in this browser only.", label: "API key", placeholder: "mdl_…", ok: "Use key", mono: true });
  asking = false;
  if (k) { setKey(k); toast("Key saved in this browser"); refresh(); if (cur && cur.reload) cur.reload(); }
});

// ---------------------------------------------------------------- start
const qs = new URLSearchParams(location.search);
if (qs.get("key")) setKey(qs.get("key"));
if (qs.get("ask")) {  // ?ask=TEXT (&max=N) (&model=deployment): send this prompt in the playground once it is ready
  try { sessionStorage.setItem("mdl-ask", JSON.stringify({ text: qs.get("ask"), max: qs.get("max"), model: qs.get("model") })); } catch (e) { /* ignore */ }
  const u = new URL(location.href); u.searchParams.delete("ask"); u.searchParams.delete("max"); u.hash = "#/playground" + (qs.get("model") ? "/" + encodeURIComponent(qs.get("model")) : "");
  history.replaceState(null, "", u.toString());
}

on("overview", (ov) => { trackTps(ov); renderSide(ov); if (cur && cur.update) try { cur.update(ov); } catch (e) { console.error(e); } });
start(onRoute);
refresh();
