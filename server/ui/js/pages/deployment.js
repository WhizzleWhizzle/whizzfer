// Deployment detail: tabs Overview / Sessions / Settings / Logs.
import { get, post, patch, del, enc, ApiError } from "../api.js";
import { state, schema as loadSchema, poke, deployment as depFromOv, servingNames } from "../store.js";
import { esc, fmt, gb, icon, copyBtn, sparkline, lineChart, depState, stateBadge, duration, dateShort, timeShort, patchHtml, emptyState, errorState, loadingState, menu, confirmDialog, toast, same, $, $$, syncRange, setSwitch, bytes, kfmt, ago, depColor, mark, copyText } from "../components.js";
import { depHref, href, go } from "../router.js";
import { frame, startDeployment, stopDeployment, restartDeployment, tpsHistory, gpuName, presetLabel, modelLine } from "./shared.js";
import { layout, row, coerce, fmtVal, presetsFor, presetOn, presetCard } from "./settings-form.js";

const TABS = [["overview", "Overview"], ["sessions", "Sessions"], ["settings", "Settings"], ["logs", "Logs"]];

export function logHtml(lines, { src = false } = {}) {
  if (!lines || !lines.length) return `<span class="none">No log lines yet.</span>`;
  return lines.map((l) => {
    if (typeof l === "string") l = { msg: l };
    const lv = l.level === "warn" ? "lv-warn" : l.level === "error" ? "lv-err" : l.level === "ok" ? "lv-ok" : /FAILED|error|Traceback/i.test(l.msg || "") ? "lv-err" : "";
    return `<div><span class="ts">${l.t ? timeShort(l.t) : ""}</span>${src ? `<span class="src">${esc(l.src || "")}</span>` : ""}<span class="${lv}">${esc(l.msg)}</span></div>`;
  }).join("");
}

export function sessionRows(list, { withDep = false } = {}) {
  return list.map((s) => {
    const pct = s.ctx ? Math.max(2, Math.round((100 * (s.n_tokens || 0)) / s.ctx)) : 0;
    const badge = s.state === "generating" ? `<span class="badge accent"><span class="dot live"></span>Generating</span>` : s.where === "gpu" ? `<span class="badge plain"><span class="dot ok"></span>On GPU</span>` : `<span class="badge plain">Parked</span>`;
    return `<tr class="click" data-id="${esc(s.id)}" data-dep="${esc(s.deployment)}">
      <td><div class="title-cell"><span class="tt" style="max-width:260px">${esc(s.preview || "Conversation")}</span><span class="id mono">${esc(s.id)}</span></div></td>
      ${withDep ? `<td><span class="mono" style="color:var(--fg-2)">${esc(s.deployment)}</span></td>` : ""}
      <td>${badge}</td>
      <td><div class="ctx"><div class="bar"><i class="a" style="width:${pct}%"></i></div><span class="lbl num">${kfmt(s.n_tokens || 0)} <span class="faint">/ ${s.ctx ? kfmt(s.ctx) : "–"}</span></span></div></td>
      <td class="r num">${bytes(s.kv_bytes)}<div class="faint" style="font-size:12px;line-height:14px">${s.where === "gpu" ? "On GPU" : "In RAM"}</div></td>
      <td class="r num">${s.decode_tps ? fmt(s.decode_tps, 1) : "–"}</td>
      <td class="r num">${s.prefill_tps ? fmt(s.prefill_tps, 0) : "–"}</td>
      ${withDep ? `<td class="r num">${fmt(s.requests || 0)}</td>` : ""}
      <td class="r muted">${ago(s.last_active)}</td></tr>`;
  }).join("");
}

function splitFromLog(lines) {
  for (let i = (lines || []).length - 1; i >= 0; i--) {
    const m = String((lines[i] && lines[i].msg) || lines[i]).match(/layers 0-(\d+) experts on dev0, (\d+)-(\d+) on dev1/);
    if (m) return { split: +m[2], last: +m[3] };
  }
  return null;
}

export function mount(root, r) {
  let name = r.name, tab = r.tab, det = null, detErr = null, sch = null, models = null;
  let form = {}, meta = {}, showAdv = false, stats = null, logs = null, logTimer = null, detTimer = null, lastRestartNeeded = false, sess = null;

  root.innerHTML = frame({
    top: `<span class="crumb"><a href="#/deployments">Deployments</a>${icon("chev-right", "sm")}</span><h1 class="mono" id="dTitle">${esc(name)}</h1><span class="sp"></span><span id="dActs" style="display:flex;gap:8px;align-items:center"></span>`,
    body: `<div id="dBody">${loadingState()}</div>`,
  });
  const body = $("#dBody", root);

  async function load() {
    try {
      const [d, s] = await Promise.all([get(`/api/deployments/${enc(name)}`), sch ? sch : loadSchema().catch(() => null)]);
      det = d; sch = s; detErr = null;
    } catch (e) { detErr = e; }
  }

  function topActions() {
    const d = det || depFromOv(name);
    if (!d) { patchHtml($("#dActs", root), ""); return; }
    const s = depState(d);
    let h = "";
    if (s.running && s.key !== "starting" && s.key !== "stopping") h += `<a class="btn ghost" href="${href("playground", name)}">${icon("chat")}Open in playground</a><button class="btn ghost" data-act="restart">${icon("refresh")}Restart</button><button class="btn secondary" data-act="stop">${icon("stop")}Stop</button>`;
    else if (s.key === "starting") h += `<button class="btn secondary" data-act="stop">${icon("x")}Cancel start</button>`;
    else if (s.key === "stopping") h += `<span class="faint" style="display:flex;gap:8px;align-items:center"><span class="spinner"></span>Stopping…</span>`;
    else h += `<button class="btn primary" data-act="start"${d.installed === false ? " disabled title=\"Model not installed\"" : ""}>${icon("play", "fill")}Start</button>`;
    h += `<button class="ibtn" data-act="more" title="More">${icon("more")}</button>`;
    patchHtml($("#dActs", root), h);
  }
  $("#dActs", root).addEventListener("click", async (e) => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const a = b.dataset.act;
    if (a === "start") await startDeployment(name, b);
    if (a === "stop") await stopDeployment(name, b, { ask: depState(det || depFromOv(name)).key !== "starting" });
    if (a === "restart") await restartDeployment(name, b);
    if (a === "more") {
      const running = depState(det || depFromOv(name)).running;
      menu(b, [{ value: "copy", label: "Copy name" }, { value: "dup", label: "Duplicate…" }, "-", { value: "delete", label: running ? "Delete (stop it first)" : "Delete deployment", danger: true, disabled: running }], async (v) => {
        if (v === "copy") copyText(name, b, "Copied name");
        if (v === "dup") go(`#/new?from=${encodeURIComponent(name)}`);
        if (v === "delete") {
          if (!(await confirmDialog({ title: `Delete ${name}?`, message: `The deployment and its settings are removed. The model files stay installed.`, ok: "Delete", danger: true }))) return;
          try { await del(`/api/deployments/${enc(name)}`); toast(`Deleted ${name}`); poke(); go("#/deployments"); } catch (err) { toast(err.message, "err"); }
        }
      }, { align: "right" });
      return;
    }
    refreshSoon();
  });

  function refreshSoon() { clearTimeout(detTimer); detTimer = setTimeout(async () => { await load(); render(); }, 600); }

  // ---------------------------------------------------------------- frame
  function render() {
    topActions();
    if (detErr && !det) {
      body.innerHTML = detErr.status === 404
        ? emptyState({ icon: "rocket", title: `No deployment named ${name}`, desc: "It may have been renamed or deleted.", actions: `<a class="btn secondary" href="#/deployments">All deployments</a>` })
        : errorState(detErr, { title: "Could not load this deployment" });
      const rb = $("[data-retry]", body); if (rb) rb.onclick = async () => { await load(); render(); };
      return;
    }
    if (!det) { body.innerHTML = loadingState(); return; }
    const d = mergedDep();
    if (!$("#dHero", body)) {
      body.innerHTML = `<div class="dhero" id="dHero"></div><div class="panel compose" id="dCompose"></div><div class="tabs" id="dTabs"></div><div id="dTab" style="display:flex;flex-direction:column;gap:20px"></div>`;
    }
    renderHead(d);
    renderTab(true);
  }
  function mergedDep() {  // the detail, with live status from the latest overview poll
    const o = depFromOv(name);
    return o ? Object.assign({}, det, { status: o.status, blocked: o.blocked, installed: o.installed }) : det;
  }
  function renderHead(d) {
    const s = depState(d), st = d.status || {};
    patchHtml($("#dHero", body), `<div style="min-width:0"><div style="display:flex;align-items:center;gap:10px"><h2>${esc(d.name)}</h2>${stateBadge(d)}</div>
      <div class="meta">${s.running && st.uptime_s != null ? `<span>Up ${duration(st.uptime_s)}</span><span class="sep">·</span>` : ""}${d.created ? `<span>Created ${dateShort(d.created)}</span><span class="sep">·</span>` : ""}<span class="mono">model: "${esc(d.name)}"</span>${copyBtn(d.name, { sm: true, title: "Copy name" })}</div></div>`);
    const nCh = det.overrides ? Object.keys(det.overrides).length : Object.keys(det.settings || {}).length;
    patchHtml($("#dCompose", body), `
      <div>${mark(d.model_label || d.model)}<div style="min-width:0"><div class="l">Model</div><div class="v" title="${esc(modelLine(d))}">${esc(modelLine(d))}</div></div></div>
      <div><div class="mono-mark">${icon("cpu")}</div><div style="min-width:0"><div class="l">Engine</div><div class="v">${esc(d.engine_label || d.engine)}</div></div></div>
      <div><div class="mono-mark">${icon("sliders")}</div><div style="min-width:0"><div class="l">Settings</div><div class="v">${esc(d.preset ? presetLabel(d) + " preset" : "Default preset")}${nCh ? ` · ${nCh} change${nCh > 1 ? "s" : ""}` : ""}</div></div><a class="link" style="margin-left:auto" href="${depHref(name, "settings")}">Edit</a></div>`);
    patchHtml($("#dTabs", body), TABS.map(([id, l]) => `<a href="${depHref(name, id)}" class="${tab === id ? "on" : ""}">${l}${id === "sessions" && st.sessions ? ` <span class="faint num">${st.sessions}</span>` : ""}</a>`).join(""));
  }

  // ---------------------------------------------------------------- tabs
  function renderTab(full) {
    const el = $("#dTab", body);
    clearInterval(logTimer); logTimer = null;
    if (tab === "overview") renderOverview(el, full);
    else if (tab === "sessions") renderSessions(el);
    else if (tab === "settings") { if (full || !$("#setRoot", el)) renderSettings(el); else updateSettingMarks(); }
    else if (tab === "logs") renderLogs(el);
  }

  // overview tab
  async function loadStats() {
    try { stats = await get(`/api/deployments/${enc(name)}/stats`); } catch (e) { stats = null; }
    if (tab === "overview") renderOverview($("#dTab", body), false);
  }
  function renderOverview(el, full) {
    const d = mergedDep(), s = depState(d), st = d.status || {};
    if (full) { el.innerHTML = `<div id="ovState"></div><div class="panel metrics" id="ovM"></div><div class="two even"><div class="panel" id="ovPlace"></div><div class="panel"><div class="panel-head"><h3>Decode speed</h3><span class="sub">Per request</span><span class="sp"></span><span class="faint num" id="ovAvg"></span></div><div class="chart-wrap" id="ovChart"></div></div></div>`; loadStats(); }
    // state banner
    let banner = "";
    if (s.key === "error") banner = `<div class="errbox"><div class="et">${icon("alert")}The engine stopped with an error${st.exit_code != null ? ` (exit ${st.exit_code})` : ""}</div><div class="ed">${esc(String(st.error || "").split("\n").slice(-1)[0] || "See the log for details.")}</div><pre>${esc(((det.log_tail || []).slice(-14).map((l) => (typeof l === "string" ? l : l.msg)).join("\n")) || st.error || "")}</pre><div style="display:flex;gap:8px"><button class="btn primary sm" data-act2="start">${icon("play", "sm fill")}Start again</button><a class="btn secondary sm" href="${depHref(name, "logs")}">Open log</a></div></div>`;
    else if (s.key === "starting") banner = `<div class="banner"><span class="spinner"></span><span>Starting <span class="mono">${esc(name)}</span> · ${duration(st.uptime_s || 0)}. ${esc(lastLog(det.log_tail))}</span></div>`;
    else if (!s.running && d.installed === false) banner = `<div class="banner warn">${icon("alert")}<span>The model of this deployment is not installed. <a class="link" href="#/models">Open the library</a></span></div>`;
    else if (!s.running && d.blocked) banner = `<div class="banner warn">${icon("alert")}<span>${esc(d.blocked.reason)}</span><span style="flex:1"></span><button class="btn secondary sm" data-act2="start">Stop ${esc((d.blocked.conflicts || []).join(", "))} and start</button></div>`;
    else if (!s.running) banner = `<div class="banner"><span class="dot"></span><span>Stopped. Start it to serve <span class="mono">${esc(name)}</span> on the endpoint.</span><span style="flex:1"></span><button class="btn primary sm" data-act2="start">${icon("play", "sm fill")}Start</button></div>`;
    patchHtml($("#ovState", el), banner);
    const reqs = (stats && stats.engine && stats.engine.requests) || [];
    const last = reqs[reqs.length - 1];
    const tpp = last && last.drafting ? last.drafting.tokens_per_pass : null;
    const ttfts = reqs.map((x) => x.prompt_ms).filter((x) => x != null).sort((a, b) => a - b);
    const p50 = ttfts.length ? ttfts[Math.floor(ttfts.length / 2)] : null;
    const myS = (sess && sess.sessions || []).filter((x) => x.deployment === name);
    const kv = myS.reduce((a, x) => a + (x.kv_bytes || 0), 0), onG = myS.filter((x) => x.where === "gpu").length;
    const run = s.running && s.key !== "starting";
    patchHtml($("#ovM", el), `
      <div class="metric"><div class="lbl">Decode</div><div class="val num ${run && st.decode_tps ? "" : "nil"}">${run && st.decode_tps ? fmt(st.decode_tps, 1) : "–"}<small>tok/s</small></div><div class="foot">${s.key === "live" ? "Live" : run ? "Last request" : "Not running"}${tpp ? ` · ${fmt(tpp, 2)} tokens per pass` : ""}</div>${run ? sparkline(tpsHistory(name), { w: 80, h: 26 }) : ""}</div>
      <div class="metric"><div class="lbl">Prefill</div><div class="val num ${run && st.prefill_tps ? "" : "nil"}">${run && st.prefill_tps ? fmt(st.prefill_tps, 0) : "–"}<small>tok/s</small></div><div class="foot">${last ? `Last prompt · ${fmt(last.prompt_tokens)} tokens` : "No requests yet"}</div></div>
      <div class="metric"><div class="lbl">Sessions</div><div class="val num ${run ? "" : "nil"}">${run ? fmt(st.sessions || myS.length) : "–"}${myS.length ? `<small>${bytes(kv)}</small>` : ""}</div><div class="foot">${myS.length ? `${onG} on GPU · ${myS.length - onG} in RAM` : run ? "No cached conversations" : "Not running"}</div></div>
      <div class="metric"><div class="lbl">Requests</div><div class="val num ${run ? "" : "nil"}">${fmt(st.requests || 0)}<small>since start</small></div><div class="foot">${p50 != null ? `p50 first token ${fmt(p50, 0)} ms` : st.ctx ? `Context ${fmt(st.position || 0)} / ${fmt(st.ctx)}` : "–"}</div></div>`);
    // placement
    const p = st.placement, sp = splitFromLog(det.log_tail), names = servingNames();
    let pl = `<div class="panel-head"><h3>Placement</h3><span class="sub">${d.engine === "qwen4" ? "40 layers + MTP head" : esc(d.engine_label || "")}</span>${p && p.estimate ? `<span class="sp"></span><span class="faint" style="font-size:12px">Estimate</span>` : ""}</div><div style="padding:16px 18px;display:flex;flex-direction:column;gap:16px">`;
    if (d.engine === "qwen4") {
      const cells = Array.from({ length: 40 }, (_, i) => `<i class="${!run ? "off" : sp && i >= sp.split ? "g1" : ""}" title="layer ${i}"></i>`).join("") + `<i class="m" title="MTP head"></i>`;
      const g0 = p && p.gpus && p.gpus[0], g1 = p && p.gpus && p.gpus[1];
      pl += `<div><div class="layers">${cells}</div><div class="legend">${run ? (sp ? `<span><i style="background:var(--accent)"></i>${esc(gpuName(g0 ? g0.index : 0))} · layers 0–${sp.split - 1}</span><span><i style="background:var(--chart-2)"></i>${esc(gpuName(g1 ? g1.index : 1))} · layers ${sp.split}–${sp.last}</span>` : `<span><i style="background:var(--accent)"></i>${esc(gpuName(g0 ? g0.index : 0))}</span>`) : `<span>Not loaded</span>`}</div></div>`;
    }
    const kvr = [];
    if (p && p.gpus) for (const g of p.gpus) kvr.push([gpuName(g.index), `${gb(g.mb)} GB`]);
    if (p && p.ram_mb) kvr.push(["Memory", `${gb(p.ram_mb)} GB`]);
    if (!kvr.length) kvr.push(["GPUs", d.gpus === "auto" || !d.gpus ? "Automatic" : (Array.isArray(d.gpus) ? d.gpus : [d.gpus]).map((i) => gpuName(+i)).join(", ")]);
    if (det.fit && det.fit.need && !run) kvr.push(["Needs", `${gb(det.fit.need.vram_mb || 0)} GB GPU · ${gb(det.fit.need.ram_mb || 0)} GB RAM (estimate)`]);
    pl += `<div class="kv two-col">${kvr.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v num">${esc(v)}</div>`).join("")}</div></div>`;
    patchHtml($("#ovPlace", el), pl);
    // chart
    const pts = reqs.map((x, i) => [i + 1, x.predicted_per_second]).filter((x) => x[1] != null);
    const avg = pts.length ? pts.reduce((a, x) => a + x[1], 0) / pts.length : null;
    $("#ovAvg", el).textContent = avg ? `avg ${fmt(avg, 1)}` : "";
    const key = JSON.stringify(pts) + document.documentElement.dataset.theme;
    const ch = $("#ovChart", el);
    if (ch._key !== key) {
      ch._key = key;
      const n = pts.length;
      const xLabels = n === 0 ? [] : n === 1 ? ["#1"] : n <= 4 ? Array.from({ length: n }, (_, i) => `#${i + 1}`) : [`#1`, `#${Math.round(n / 3)}`, `#${Math.round((2 * n) / 3)}`, `#${n}`];
      lineChart(ch, [{ name: "tok/s", color: depColor(name, names) === "var(--fg-4)" ? "var(--accent)" : depColor(name, names), area: true, pts }], { empty: run ? "No requests yet. Send one from the playground." : "Not running", xLabels, tipX: (x) => `Request #${x}` });
    }
  }
  body.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-act2]");
    if (b && b.dataset.act2 === "start") { await startDeployment(name, b); refreshSoon(); }
  });
  const lastLog = (lines) => { const l = (lines || []).slice(-1)[0]; return l ? (typeof l === "string" ? l : l.msg) : ""; };

  // sessions tab
  async function loadSess() { try { sess = await get("/api/sessions"); } catch (e) { sess = sess || { error: e }; } }
  async function renderSessions(el) {
    if (!$("#sTbl", el)) el.innerHTML = `<div class="panel" id="sTbl">${loadingState()}</div>`;
    await loadSess();
    if (tab !== "sessions") return;
    const list = (sess.sessions || []).filter((s) => s.deployment === name);
    const box = $("#sTbl", el);
    if (!box) return;
    if (sess.error) { patchHtml(box, errorState(sess.error, { title: "Could not load sessions", retry: false })); return; }
    patchHtml(box, list.length
      ? `<table class="t"><thead><tr><th>Conversation</th><th>State</th><th>Context</th><th class="r">KV cache</th><th class="r">Decode</th><th class="r">Prefill</th><th class="r">Last active</th></tr></thead><tbody>${sessionRows(list)}</tbody></table>`
      : emptyState({ icon: "sessions", title: "No cached conversations", desc: depState(mergedDep()).running ? "Each conversation sent to this deployment keeps its KV cache here, so coming back to it skips re-reading the prompt." : "Start the deployment to serve conversations.", actions: depState(mergedDep()).running ? `<a class="btn secondary" href="${href("playground", name)}">${icon("chat")}Open in playground</a>` : "" }));
  }
  body.addEventListener("click", (e) => { const tr = e.target.closest("#sTbl tr[data-id]"); if (tr) go(`#/sessions?id=${encodeURIComponent(tr.dataset.id)}&dep=${encodeURIComponent(name)}`); });

  // logs tab
  async function renderLogs(el) {
    if (!$("#lgBox", el)) el.innerHTML = `<div class="panel"><div class="panel-head"><h3>Log</h3><span class="sub">Engine output of <span class="mono">${esc(name)}</span></span><span class="sp"></span><button class="ibtn" id="lgCopy" title="Copy log" data-copy="">${icon("copy")}</button></div><div class="log nosrc" id="lgBox" style="max-height:calc(100vh - 380px);min-height:240px">${loadingState()}</div></div>`;
    const box = $("#lgBox", el);
    $("#lgCopy", el)._copy = () => (logs || []).map((l) => (typeof l === "string" ? l : `${l.t ? timeShort(l.t) + " " : ""}${l.msg}`)).join("\n");
    const pull = async () => {
      try { const j = await get(`/api/deployments/${enc(name)}/log?n=500`); logs = j.lines || []; } catch (e) { if (!logs) { patchHtml(box, errorState(e, { title: "Could not load the log", retry: false })); return; } }
      const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
      if (patchHtml(box, logHtml(logs)) && (atEnd || !box._init)) { box.scrollTop = box.scrollHeight; box._init = true; }
    };
    await pull();
    clearInterval(logTimer);
    logTimer = setInterval(() => { if (!document.hidden && tab === "logs") pull(); }, 2000);
  }

  // ---------------------------------------------------------------- settings tab
  const global = (k) => (det.overrides && k in det.overrides ? det.overrides[k].global : det.resolved ? det.resolved[k] : undefined);
  const savedVal = (k) => (det.resolved ? det.resolved[k] : undefined);
  const S = (k) => sch.settings.find((s) => s.key === k);
  let lay = null;

  async function renderSettings(el) {
    if (!sch) { el.innerHTML = loadingState(); return; }
    if (!models) {
      get("/api/models").then((m) => {
        models = m;
        if (tab === "settings" && $("#setRoot", body)) {
          const sel = $('select[data-m="variant_key"]', body);
          if (sel) {
            const vs = variantsInstalled();
            patchHtml(sel, vs.map((v) => `<option value="${esc(v.key)}"${v.key === meta.variant_key ? " selected" : ""}>${esc(v.label)}</option>`).join(""));
          }
        }
      }).catch(() => { models = { families: [] }; });
    }
    form = Object.assign({}, det.resolved || {});
    meta = { name: det.name, variant_key: det.variant_key || `${det.model}/${det.variant}`, engine: det.engine, autostart: !!det.autostart, gpus: det.gpus || "auto", preset: det.preset || null };
    paintSettings(el);
  }
  function variantsInstalled() {
    const out = [];
    for (const f of (models && models.families) || []) for (const m of f.models || []) for (const v of m.variants || []) if (v.installed || v.key === meta.variant_key) out.push({ key: v.key, label: `${m.label} · ${v.label}`, engines: v.engines || [], model: m.id, variant: v.id });
    if (!out.some((v) => v.key === meta.variant_key)) out.unshift({ key: meta.variant_key, label: modelLine(det), engines: [{ id: det.engine, label: det.engine_label }], model: det.model, variant: det.variant });
    return out;
  }
  function paintSettings(el) {
    lay = layout(sch, meta.engine);
    const vs = variantsInstalled(), cur = vs.find((v) => v.key === meta.variant_key) || vs[0];
    const engines = (cur && cur.engines && cur.engines.length ? cur.engines : [{ id: meta.engine, label: det.engine_label || meta.engine }]);
    const gpus = (state.overview && state.overview.gpus) || [];
    const gsel = meta.gpus === "auto" || !meta.gpus ? [] : (Array.isArray(meta.gpus) ? meta.gpus : String(meta.gpus).split(",")).map(Number);
    const presets = presetsFor(sch, meta.engine);
    const advHidden = lay.advanced.length;
    el.innerHTML = `<div id="setRoot" style="display:flex;flex-direction:column;gap:20px">
      <div id="setBanner"></div>
      <div class="panel">
        <div class="srow" data-meta="name"><div><div class="sl"><span class="mod hidden"></span>Name</div><div class="sd">Clients send this as <span class="mono">model</span>. Renaming breaks clients that use the old name.</div></div>
          <div class="sc"><div class="input-group" style="width:100%"><input class="mono" data-m="name" value="${esc(meta.name)}" spellcheck="false" aria-label="Name"></div></div></div>
        <div class="srow" data-meta="variant_key"><div><div class="sl"><span class="mod hidden"></span>Model <span class="badge plain">Restart</span></div><div class="sd">Any installed variant of a model this engine supports.</div></div>
          <div class="sc"><select class="select" data-m="variant_key" aria-label="Model">${vs.map((v) => `<option value="${esc(v.key)}"${v.key === meta.variant_key ? " selected" : ""}>${esc(v.label)}</option>`).join("")}</select></div></div>
        <div class="srow" data-meta="engine"><div><div class="sl"><span class="mod hidden"></span>Engine <span class="badge plain">Restart</span></div><div class="sd">${engines.length > 1 ? "Picked from the model. Several engines can run it." : "The only engine that runs this model."}</div></div>
          <div class="sc"><select class="select" data-m="engine" aria-label="Engine"${engines.length < 2 ? " disabled" : ""}>${engines.map((x, i) => `<option value="${esc(x.id)}"${x.id === meta.engine ? " selected" : ""}${x.available === false ? " disabled" : ""}>${esc(x.label || x.id)}${i === 0 && engines.length > 1 ? " · recommended" : ""}</option>`).join("")}</select></div></div>
        <div class="srow" data-meta="autostart"><div><div class="sl"><span class="mod hidden"></span>Start automatically</div><div class="sd">Start this deployment when Modelator opens, if the GPUs have room.</div></div>
          <div class="sc"><button type="button" role="switch" class="switch ${meta.autostart ? "on" : ""}" aria-checked="${meta.autostart}" data-m="autostart" aria-label="Start automatically"></button></div></div>
      </div>
      ${presets.length ? `<div class="presets" id="presets">${presets.map(([id, p]) => presetCard(id, p, presetOn(p, form))).join("")}</div>` : ""}
      ${lay.groups.map((g) => `<div class="group"><h3>${esc(g.title)}</h3>${g.desc ? `<p>${esc(g.desc)}</p>` : ""}<div class="panel">${g.items.map((s) => row(s, form[s.key])).join("")}</div></div>`).join("")}
      <div class="group"><h3>Advanced</h3><p>GPU placement${advHidden ? ", MoE kernels, kernel switches and diagnostics" : ""}. ${advHidden + 1} setting${advHidden ? "s" : ""}.</p><div class="panel" id="advPanel">
        <div class="srow" data-meta="gpus"><div><div class="sl"><span class="mod hidden"></span>GPUs <span class="badge plain">Restart</span></div><div class="sd">Which GPUs this deployment may use. Automatic splits by free memory.</div></div>
          <div class="sc"><div class="seg" id="gpuSeg"><button type="button" data-g="auto" class="${gsel.length ? "" : "on"}">Automatic</button>${gpus.map((g) => `<button type="button" data-g="${g.index}" class="${gsel.includes(g.index) ? "on" : ""}">${esc(g.name.replace(/^(NVIDIA )?(GeForce )?/i, ""))}</button>`).join("")}</div></div></div>
        ${showAdv ? groupedAdvanced() : advHidden ? `<div class="srow single"><button class="link" id="advToggle">Show all advanced settings${icon("chev-down", "sm")}</button></div>` : ""}
      </div></div>
      <div id="saveSlot"></div></div>`;
    $$("input.range", el).forEach(syncRange);
    updateSettingMarks();
  }
  function groupedAdvanced() {
    const byG = {};
    for (const s of lay.advanced) (byG[s.group] = byG[s.group] || []).push(s);
    return Object.entries(byG).map(([g, items]) => {
      const t = (sch.groups.find((x) => x[0] === g) || [g, g])[1];
      return `<div class="srow single" style="background:color-mix(in srgb, var(--surface-2) 45%, transparent);color:var(--fg-3);font-size:12px;font-weight:500;padding:8px 18px">${esc(t)}</div>` + items.map((s) => row(s, form[s.key])).join("");
    }).join("") + `<div class="srow single"><button class="link" id="advToggle">Hide advanced settings<span style="transform:rotate(180deg);display:inline-flex">${icon("chev-down", "sm")}</span></button></div>`;
  }

  function changedSettings() { return Object.keys(form).filter((k) => S(k) && !same(form[k], savedVal(k))); }
  function changedMeta() {
    const ch = [];
    if (meta.name !== det.name) ch.push("name");
    if (meta.variant_key !== (det.variant_key || `${det.model}/${det.variant}`)) ch.push("variant_key");
    if (meta.engine !== det.engine) ch.push("engine");
    if (!!meta.autostart !== !!det.autostart) ch.push("autostart");
    if (JSON.stringify(meta.gpus || "auto") !== JSON.stringify(det.gpus || "auto")) ch.push("gpus");
    return ch;
  }
  function updateSettingMarks() {
    const el = $("#setRoot", body);
    if (!el) return;
    const ch = new Set(changedSettings()), live = det.live || null, running = depState(mergedDep()).running;
    $$("[data-set]", el).forEach((rw) => {
      const k = rw.dataset.set, s = S(k);
      if (!s) return;
      const c = ch.has(k);
      rw.classList.toggle("changed", c);
      $(".mod", rw).classList.toggle("hidden", !c);
      const notes = [];
      if (c) notes.push(`Saved value ${fmtVal(s, savedVal(k))}.`);
      if (running && live && k in live && !same(live[k], form[k]) && s.apply !== "server") notes.push(`Running ${fmtVal(s, live[k])}${s.apply === "load" ? " until restart" : ""}.`);
      if (!c && s.default !== undefined && !same(form[k], s.default)) notes.push(`Default ${fmtVal(s, s.default)}.`);
      $(".st", rw).textContent = notes.length ? " " + notes.join(" ") : "";
    });
    const cm = new Set(changedMeta());
    $$("[data-meta]", el).forEach((rw) => { const c = cm.has(rw.dataset.meta); rw.classList.toggle("changed", c); $(".mod", rw).classList.toggle("hidden", !c); });
    $$(".preset", el).forEach((b) => { const p = sch.presets[b.dataset.preset]; const on = presetOn(p, form); b.classList.toggle("on", on); const pt = $(".pt", b); if (on !== !!pt.querySelector("svg")) pt.innerHTML = `${esc(p.label.replace(/\s*\(.*\)$/, ""))}${on ? `<span style="color:var(--accent)">${icon("check", "sm")}</span>` : ""}`; });
    // save bar
    const n = ch.size + cm.size;
    const liveOnly = ch.size > 0 && cm.size === 0 && [...ch].every((k) => S(k).apply === "live");
    const needsRestart = [...ch].some((k) => S(k).apply === "load") || ["variant_key", "engine", "gpus"].some((k) => cm.has(k));
    const slot = $("#saveSlot", el);
    const html = n ? `<div class="savebar"><span class="mod"></span><span><b style="font-weight:500">${n} unsaved change${n > 1 ? "s" : ""}</b> <span class="faint">· ${liveOnly ? (n > 1 ? "all apply live" : "applies live") : needsRestart ? (running ? "needs a restart" : "applies at the next start") : "saved instantly"}</span></span><span class="sp"></span>
      <button class="btn ghost" data-save="discard">Discard</button>${running && liveOnly ? `<button class="btn secondary" data-save="live">Apply live</button>` : ""}${running && needsRestart ? `<button class="btn secondary" data-save="save">Save</button><button class="btn primary" data-save="restart">Save and restart</button>` : `<button class="btn primary" data-save="save">Save</button>`}</div>` : "";
    patchHtml(slot, html);
    patchHtml($("#setBanner", el), lastRestartNeeded && running ? `<div class="banner warn">${icon("alert")}<span>Saved. Some changes apply after a restart.</span><span style="flex:1"></span><button class="btn secondary sm" data-save="restartonly">${icon("refresh", "sm")}Restart now</button></div>` : "");
  }

  function setVal(k, v, src) {
    const s = S(k);
    form[k] = coerce(s, v);
    const rw = $(`[data-set="${CSS.escape(k)}"]`, body);
    if (rw && src !== "range") {
      $$(`button[data-k][data-v]`, rw).forEach((b) => b.classList.toggle("on", b.dataset.v === String(form[k])));
      const sw = $(".switch[data-k]", rw); if (sw) setSwitch(sw, form[k]);
    }
    const out = rw && $(`[data-out]`, rw); if (out) out.textContent = fmtVal(s, form[k]);
    updateSettingMarks();
  }
  body.addEventListener("input", (e) => {
    const el = e.target;
    if (!$("#setRoot", body) || !$("#setRoot", body).contains(el)) return;
    if (el.dataset.m === "name") { meta.name = el.value.trim(); updateSettingMarks(); return; }
    if (el.dataset.k) {
      if (el.type === "range") { syncRange(el); setVal(el.dataset.k, el.value, "range"); }
      else if (el.type === "number" && el.value === "") return;
      else setVal(el.dataset.k, el.value);
    }
  });
  body.addEventListener("change", (e) => {
    const el = e.target;
    if (!$("#setRoot", body) || !$("#setRoot", body).contains(el)) return;
    if (el.dataset.m === "variant_key") {
      meta.variant_key = el.value;
      const v = variantsInstalled().find((x) => x.key === el.value);
      if (v && v.engines.length && !v.engines.some((x) => x.id === meta.engine)) meta.engine = v.engines[0].id;
      paintSettings($("#dTab", body)); return;
    }
    if (el.dataset.m === "engine") { meta.engine = el.value; paintSettings($("#dTab", body)); return; }
    if (el.tagName === "SELECT" && el.dataset.k) setVal(el.dataset.k, el.value);
  });
  body.addEventListener("click", async (e) => {
    const root2 = $("#setRoot", body);
    if (!root2 || !root2.contains(e.target)) return;
    const segb = e.target.closest("button[data-k][data-v]");
    if (segb && !segb.disabled) { setVal(segb.dataset.k, segb.dataset.v); return; }
    const sw = e.target.closest(".switch[data-k]");
    if (sw && !sw.disabled) { setVal(sw.dataset.k, !form[sw.dataset.k]); return; }
    const msw = e.target.closest(".switch[data-m]");
    if (msw) { meta.autostart = !meta.autostart; setSwitch(msw, meta.autostart); updateSettingMarks(); return; }
    const g = e.target.closest("#gpuSeg button");
    if (g) {
      let sel = meta.gpus === "auto" || !meta.gpus ? [] : (Array.isArray(meta.gpus) ? meta.gpus.slice() : String(meta.gpus).split(",").map(Number));
      if (g.dataset.g === "auto") sel = [];
      else { const i = +g.dataset.g; sel = sel.includes(i) ? sel.filter((x) => x !== i) : [...sel, i].sort(); }
      meta.gpus = sel.length ? sel : "auto";
      $$("#gpuSeg button", body).forEach((b) => b.classList.toggle("on", b.dataset.g === "auto" ? !sel.length : sel.includes(+b.dataset.g)));
      updateSettingMarks(); return;
    }
    const pr = e.target.closest("[data-preset]");
    if (pr) { const p = sch.presets[pr.dataset.preset]; Object.assign(form, p.values); meta.preset = pr.dataset.preset; paintSettings($("#dTab", body)); toast(`Preset: ${p.label.replace(/\s*\(.*\)$/, "")}`); return; }
    if (e.target.closest("#advToggle")) { showAdv = !showAdv; paintSettings($("#dTab", body)); return; }
    const sv = e.target.closest("[data-save]");
    if (sv) await saveAction(sv.dataset.save, sv);
  });

  async function saveAction(kind, btn) {
    if (kind === "discard") { lastRestartNeeded = false; renderSettings($("#dTab", body)); return; }
    if (kind === "restartonly") { lastRestartNeeded = false; await restartDeployment(name, btn); await load(); updateSettingMarks(); return; }
    if (kind === "live") {
      const ch = changedSettings(), b = {};
      for (const k of ch) b[k] = form[k];
      if (["drafts", "p_draft", "p_verify"].some((k) => k in b)) for (const k of ["drafts", "p_draft", "p_verify"]) if (k in form) b[k] = form[k];
      btn.classList.add("busy");
      try { await post(`/api/deployments/${enc(name)}/live`, b); toast("Applied to the running engine (not saved)"); await load(); updateSettingMarks(); }
      catch (e) { toast("Not applied: " + e.message, "err"); }
      finally { btn.classList.remove("busy"); }
      return;
    }
    // save (and maybe restart)
    const ch = changedSettings(), cm = changedMeta();
    const body2 = {};
    if (ch.length) {
      const ov = {};
      for (const [k, o] of Object.entries(det.overrides || {})) ov[k] = o.value;
      for (const k of ch) { if (same(form[k], global(k))) ov[k] = null; else ov[k] = form[k]; }
      body2.settings = ov;
      body2.preset = meta.preset && presetOn(sch.presets[meta.preset] || {}, form) ? meta.preset : null;
    }
    if (cm.includes("name")) {
      if (!/^[a-z0-9][a-z0-9._-]{0,47}$/.test(meta.name)) { toast("Names use a–z, 0–9, dot, dash and underscore, and start with a letter or digit.", "err"); return; }
      body2.name = meta.name;
    }
    if (cm.includes("variant_key")) { const v = variantsInstalled().find((x) => x.key === meta.variant_key); if (v) { body2.model = v.model; body2.variant = v.variant; } }
    if (cm.includes("engine")) body2.engine = meta.engine;
    if (cm.includes("autostart")) body2.autostart = !!meta.autostart;
    if (cm.includes("gpus")) body2.gpus = meta.gpus;
    btn.classList.add("busy");
    try {
      const res = await patch(`/api/deployments/${enc(name)}`, body2);
      const newName = (res.deployment && res.deployment.name) || name;
      toast("Saved");
      if (newName !== name) { name = newName; poke(); go(depHref(newName, "settings")); }
      if (kind === "restart") { lastRestartNeeded = false; await restartDeployment(name, null); }
      else lastRestartNeeded = !!res.restart_needed && depState(mergedDep()).running;
      await load();
      poke(1500);
      renderHead(mergedDep());
      renderSettings($("#dTab", body));
    } catch (e) { toast("Not saved: " + e.message, "err"); }
    finally { btn.classList.remove("busy"); }
  }

  // ---------------------------------------------------------------- lifecycle
  let lastState = null, pollN = 0;
  (async () => { await load(); render(); })();
  return {
    update(ov) {
      if (!det) return;
      const d = mergedDep(), key = d.status && d.status.state;
      topActions();
      renderHead(d);
      if (key !== lastState || ++pollN % 5 === 0) {  // state change (or every few polls): refresh the detail (log tail, live values)
        const changed = key !== lastState && lastState !== null;
        lastState = key;
        load().then(() => { if (tab === "overview") renderOverview($("#dTab", body), false); if (tab === "settings") updateSettingMarks(); if (changed && tab === "overview") loadStats(); });
      }
      if (tab === "overview") { renderOverview($("#dTab", body), false); if (d.status && d.status.activity === "idle" && pollN % 3 === 0) loadStats(); }
      if (tab === "sessions" && pollN % 2 === 0) renderSessions($("#dTab", body));
      if (tab === "overview" && pollN % 4 === 0) loadSess();
    },
    route(r2) {
      if (r2.name !== name) return false;
      tab = r2.tab;
      if (det) { renderHead(mergedDep()); renderTab(true); }
      return true;
    },
    destroy() { clearInterval(logTimer); clearTimeout(detTimer); },
  };
}
