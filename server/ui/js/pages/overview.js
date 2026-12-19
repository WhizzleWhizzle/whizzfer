// Overview: the endpoint, what's serving, GPU allocation.
import { get } from "../api.js";
import { state, servingNames, poke } from "../store.js";
import { esc, fmt, gb, compact, icon, copyBtn, seg, sparkline, depState, depColor, shortGpu, patchHtml, emptyState, menu, $, bytes } from "../components.js";
import { getKey } from "../api.js";
import { depRow, bindDepRows, frame, serverDownBanner } from "./shared.js";

let snipLang = localStorage.getItem("mdl-snip") || "curl";
let snipModel = null;
let revealed = false;
const thru = [];

function endpointUrls(ov) {
  const ep = ov.endpoint || {};
  const local = (ep.urls || []).map((u) => (typeof u === "string" ? { url: u, label: "Local" } : u));
  const base = local[0] ? local[0].url : ep.url || `http://127.0.0.1:${ep.port || 8092}/v1`;
  const rows = [];
  const loop = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  if (!loop) rows.push({ url: `${location.origin}/v1`, label: "This address" });
  for (const h of ep.hosts || []) {
    const host = typeof h === "string" ? h : h.host, label = typeof h === "string" ? "Remote" : h.label || "Remote";
    if (!loop && host === location.hostname) continue;
    rows.push({ url: `http://${host}:${ep.port || 8092}/v1`, label });
  }
  for (const u of local.slice(1)) rows.push(u);
  return { base, rows };
}

function snippet(lang, base, model, keyed) {
  const S = (t) => `<span class="s">${esc(t)}</span>`, K = (t) => `<span class="k">${t}</span>`;
  const m = model || "my-deployment";
  if (lang === "py") return `${K("from")} openai ${K("import")} OpenAI\n\nclient = OpenAI(\n    base_url=${S(`"${base}"`)},\n    api_key=${keyed ? `os.environ[${S('"MODELATOR_API_KEY"')}]` : S('"none"')},\n)\nreply = client.chat.completions.create(\n    model=${S(`"${m}"`)},\n    messages=[{${S('"role"')}: ${S('"user"')}, ${S('"content"')}: ${S('"Hello"')}}],\n)`;
  if (lang === "js") return `${K("import")} OpenAI ${K("from")} ${S('"openai"')};\n\n${K("const")} client = ${K("new")} OpenAI({\n  baseURL: ${S(`"${base}"`)},\n  apiKey: ${keyed ? "process.env.MODELATOR_API_KEY" : S('"none"')},\n});\n${K("const")} reply = ${K("await")} client.chat.completions.create({\n  model: ${S(`"${m}"`)},\n  messages: [{ role: ${S('"user"')}, content: ${S('"Hello"')} }],\n});`;
  return `curl ${esc(base)}/chat/completions \\\n${keyed ? `  -H ${S('"Authorization: Bearer $MODELATOR_API_KEY"')} \\\n` : ""}  -H ${S('"Content-Type: application/json"')} \\\n  -d ${S(`'{\n    "model": "${m}",\n    "messages": [{"role": "user", "content": "Hello"}]\n  }'`)}`;
}

export function mount(root) {
  root.innerHTML = frame({
    top: `<h1>Overview</h1><span class="sp"></span><a class="btn ghost" id="apiRef" target="_blank" rel="noopener" href="https://platform.openai.com/docs/api-reference/chat">${icon("book")}API reference</a><a class="btn primary" href="#/new">${icon("plus")}New deployment</a>`,
    body: `<div id="ovBanner"></div>
      <div class="panel" id="ovEndpoint"><div class="loading"><span class="spinner"></span>Loading…</div></div>
      <div class="panel metrics" id="ovMetrics"></div>
      <div class="two">
        <div class="panel"><div class="panel-head"><h3>Deployments</h3><span class="sp"></span><a class="link" href="#/deployments">View all${icon("chev-right", "sm")}</a></div><div class="deps" id="ovDeps"></div></div>
        <div class="panel"><div class="panel-head"><h3>GPU allocation</h3><span class="sp"></span><a class="link" href="#/system">Details${icon("chev-right", "sm")}</a></div><div class="hw" id="ovHw"></div></div>
      </div>`,
  });
  const epEl = $("#ovEndpoint", root);
  epEl.addEventListener("click", (e) => {
    const t = e.target.closest("[data-snip]");
    if (t) { snipLang = t.dataset.snip; localStorage.setItem("mdl-snip", snipLang); update(state.overview); return; }
    if (e.target.closest("#snipModel")) {
      const names = (state.overview.deployments || []).map((d) => d.name);
      menu(e.target.closest("#snipModel"), names.map((n) => ({ value: n, html: `<span class="mono">${esc(n)}</span>`, checked: n === snipModel, sub: servingNames().includes(n) ? "serving" : "" })), (v) => { snipModel = v; update(state.overview); }, { align: "right" });
      return;
    }
    if (e.target.closest("#reveal")) { revealed = !revealed; update(state.overview); }
  });
  bindDepRows($("#ovDeps", root), () => poke());
  let sess = null, sessT = 0;
  async function loadSessions() {
    if (Date.now() - sessT < 5000) return;
    sessT = Date.now();
    try { sess = await get("/api/sessions"); } catch (e) { sess = null; }
    update(state.overview);
  }

  function update(ov) {
    patchHtml($("#ovBanner", root), serverDownBanner());
    if (!ov) return;
    loadSessions();
    const deps = ov.deployments || [], names = servingNames(), ep = ov.endpoint || {};
    const serving = deps.filter((d) => depState(d).running && d.status.state === "ready");
    if (!snipModel || !deps.some((d) => d.name === snipModel)) snipModel = names[0] || (deps[0] && deps[0].name) || null;
    const { base, rows } = endpointUrls(ov);
    const myKey = getKey();
    const keyed = !!ep.require_api_key;
    const nKeys = Array.isArray(ep.keys) ? ep.keys.length : ep.keys || 0;
    const mask = (k) => k.slice(0, 4) + "•".repeat(Math.max(4, Math.min(20, k.length - 8))) + k.slice(-4);
    const keyRow = myKey
      ? `<div class="k">API key</div><div class="v"><span class="mono">${esc(revealed ? myKey : mask(myKey))}</span><span class="badge plain">This browser</span></div><div class="a"><button class="ibtn" id="reveal" title="${revealed ? "Hide" : "Show"}">${icon(revealed ? "eye-off" : "eye")}</button>${copyBtn(myKey, { title: "Copy key" })}</div>`
      : `<div class="k">API key</div><div class="v"><span class="${keyed ? "" : "faint"}">${keyed ? `Required · ${nKeys} key${nKeys === 1 ? "" : "s"}` : "Not required on this computer"}</span></div><div class="a"><a class="link" href="#/settings/keys">${nKeys ? "Manage" : "Add key"}${icon("chev-right", "sm")}</a></div>`;
    const html = `<div class="gw-head"><span class="dot ${serving.length ? "ok" : ""}"></span><h3>Endpoint</h3><span class="sub">${ep.error ? `<span class="errc">${esc(ep.error)}</span>` : `One URL for every deployment. Pick a deployment with the <span class="mono">model</span> field.`}</span></div>
      <div class="gw"><div class="left"><div class="kv">
        <div class="k">Base URL</div><div class="v"><span class="mono">${esc(base)}</span></div><div class="a">${copyBtn(base, { title: "Copy URL" })}</div>
        ${rows.map((r) => `<div class="k">Network</div><div class="v"><span class="mono" title="${esc(r.url)}">${esc(r.url)}</span><span class="badge plain">${esc(r.label)}</span></div><div class="a">${copyBtn(r.url, { title: "Copy URL" })}</div>`).join("")}
        ${keyRow}
        <div class="k">Models</div><div class="v" style="gap:6px">${names.length ? `<span class="used">${names.map((n) => `<a href="#/deployments/${encodeURIComponent(n)}">${esc(n)}</a>`).join("")}</span><span class="faint" style="font-size:12px">serving</span>` : `<span class="faint">Nothing serving yet</span>`}</div><div class="a"><a class="link" href="#/deployments">Manage${icon("chev-right", "sm")}</a></div>
      </div></div>
      <div class="snip"><div class="snip-head">${seg([{ value: "curl", label: "cURL" }, { value: "py", label: "Python" }, { value: "js", label: "Node.js" }], snipLang, { attr: "data-snip" })}<span class="sp"></span>
        ${snipModel ? `<button class="mini-select" id="snipModel">model <span class="mono">${esc(snipModel)}</span>${icon("chev-down", "sm")}</button>` : ""}
        <button class="ibtn copy" data-copy="" id="snipCopy" title="Copy snippet">${icon("copy")}</button></div>
        <pre class="code" id="snipCode">${snippet(snipLang, base, snipModel, keyed)}</pre></div></div>`;
    if (patchHtml(epEl, html)) $("#snipCopy", epEl)._copy = () => $("#snipCode", epEl).textContent;

    // metrics
    const t = ov.totals || {};
    const gen = deps.filter((d) => depState(d).key === "live").length, idle = deps.filter((d) => depState(d).key === "idle").length, starting = deps.filter((d) => depState(d).key === "starting").length;
    const tps = t.decode_tps != null ? t.decode_tps : deps.reduce((a, d) => a + (depState(d).key === "live" ? d.status.decode_tps || 0 : 0), 0);
    if (!thru.length || thru[thru.length - 1] !== tps || gen) { thru.push(tps); if (thru.length > 40) thru.shift(); }
    const ss = sess && sess.sessions ? sess.sessions : null;
    const kv = ss ? ss.reduce((a, s) => a + (s.kv_bytes || 0), 0) : null;
    const onGpu = ss ? ss.filter((s) => s.where === "gpu").length : 0;
    patchHtml($("#ovMetrics", root), `
      <div class="metric"><div class="lbl">Serving</div><div class="val num">${fmt(names.length)}</div><div class="foot">${[gen ? `${gen} generating` : "", idle ? `${idle} idle` : "", starting ? `${starting} starting` : ""].filter(Boolean).join(" · ") || "Nothing running"}</div></div>
      <div class="metric"><div class="lbl">Throughput</div><div class="val num ${gen ? "" : "nil"}">${fmt(tps, 0)}<small>tok/s</small></div><div class="foot">All deployments, right now</div>${sparkline(thru, { w: 80, h: 26 })}</div>
      <div class="metric"><div class="lbl">Sessions</div><div class="val num">${fmt(t.sessions != null ? t.sessions : ss ? ss.length : 0)}${kv != null ? `<small>${bytes(kv)} cached</small>` : ""}</div><div class="foot">${ss ? `${onGpu} on GPU · ${ss.length - onGpu} in RAM` : "Cached conversations"}</div></div>
      <div class="metric"><div class="lbl">Requests</div><div class="val num">${fmt(t.requests || 0)}<small>since start</small></div><div class="foot">${compact(t.completion_tokens || 0)} tokens out</div></div>`);

    // deployments
    patchHtml($("#ovDeps", root), deps.length ? deps.map((d) => depRow(d, ov, { compact: true })).join("")
      : emptyState({ icon: "rocket", title: "No deployments yet", desc: "A deployment is an installed model, the engine that runs it and its settings, served under one name.", actions: `<a class="btn primary" href="#/new">${icon("plus")}New deployment</a><a class="btn secondary" href="#/models">Browse models</a>` }));

    // GPU allocation
    let hw = "";
    const used = new Set();
    for (const g of ov.gpus || []) {
      const tot = g.mem_total_mb || 1;
      let sum = 0;
      const segs = (g.allocations || []).filter((a) => a.mb > 0).map((a) => { sum += a.mb; used.add(a.deployment); return `<i style="width:${(100 * a.mb) / tot}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`; }).join("");
      const other = Math.max(0, (g.mem_used_mb || 0) - sum);
      hw += `<div class="hw-item"><div class="row"><span class="name">${esc(shortGpu(g.name))}</span><span class="faint num">${gb(g.mem_used_mb)} / ${gb(g.mem_total_mb)} GB${g.util != null ? ` · ${fmt(g.util)}%` : ""}</span></div><div class="bar">${segs}${other > 0 ? `<i class="o" style="width:${(100 * other) / tot}%" title="Other apps${g.others && g.others.length ? ": " + esc(g.others.join(", ")) : ""} · ${gb(other)} GB"></i>` : ""}<i class="free" style="flex:1"></i></div>${g.others && g.others.length ? `<div class="warnline" style="margin-top:8px;color:var(--fg-3)">${icon("alert", "sm")}Also used by ${esc(g.others.slice(0, 3).join(", "))}</div>` : ""}</div>`;
    }
    if (ov.ram && ov.ram.total_mb) {
      const r = ov.ram, tot = r.total_mb, usedMb = tot - r.free_mb;
      let sum = 0;
      const segs = (r.allocations || []).filter((a) => a.mb > 0).map((a) => { sum += a.mb; used.add(a.deployment); return `<i style="width:${(100 * a.mb) / tot}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`; }).join("");
      hw += `<div class="hw-item"><div class="row"><span class="name">System memory</span><span class="faint num">${gb(usedMb)} / ${gb(tot)} GB</span></div><div class="bar">${segs}<i class="o" style="width:${(100 * Math.max(0, usedMb - sum)) / tot}%"></i><i class="free" style="flex:1"></i></div></div>`;
    }
    if (!hw) hw = emptyState({ icon: "cpu", title: "No GPUs found", desc: "nvidia-smi did not answer.", sm: true });
    else hw += `<div class="legend" style="margin-top:12px">${[...used].map((n) => `<span><i style="background:${depColor(n, names)}"></i><span class="mono">${esc(n)}</span></span>`).join("")}<span><i style="background:var(--fg-3)"></i>Other apps</span></div>`;
    patchHtml($("#ovHw", root), hw);
  }
  return { update };
}
