// Overview: matches native Desktop OverviewView (Live speed/TTFT hero + rolling chart, Deployments, Connect).
import { get, getKey } from "../api.js";
import { state, servingNames, poke } from "../store.js";
import { esc, fmt, gb, compact, icon, copyBtn, seg, depState, patchHtml, emptyState, menu, $, bytes } from "../components.js";
import { depRow, bindDepRows, frame, serverDownBanner, totalTpsHistory } from "./shared.js";

let snipLang = localStorage.getItem("mdl-snip") || "curl";
let snipModel = null;
let liveFilter = "";
let showMoreUrls = false;
let revealed = false;

function endpointUrls(ov) {
  const ep = ov.endpoint || {};
  const local = (ep.urls || []).map((u) => (typeof u === "string" ? { url: u, label: "Local" } : u));
  const base = local[0] ? local[0].url : ep.url || `http://127.0.0.1:${ep.port || 8092}/v1`;
  const rows = [];
  const loop = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  if (!loop) rows.push({ url: `${location.origin}/v1`, label: "This address" });
  for (const h of ep.hosts || []) {
    const host = typeof h === "string" ? h : h.host;
    const label = typeof h === "string" ? "Network" : h.label || "Network";
    if (!loop && host === location.hostname) continue;
    rows.push({ url: `http://${host}:${ep.port || 8092}/v1`, label });
  }
  for (const u of local.slice(1)) rows.push(u);
  return { base, rows };
}

function snippet(lang, base, model, keyed) {
  const S = (t) => `<span class="s">${esc(t)}</span>`;
  const K = (t) => `<span class="k">${t}</span>`;
  const m = model || "my-deployment";
  if (lang === "py") {
    return `${K("from")} openai ${K("import")} OpenAI\n${keyed ? `${K("import")} os\n` : ""}\nclient = OpenAI(\n    base_url=${S(`"${base}"`)},\n    api_key=${keyed ? `os.environ[${S('"WHIZZFER_API_KEY"')}]` : S('"none"')},\n)\nreply = client.chat.completions.create(\n    model=${S(`"${m}"`)},\n    messages=[{${S('"role"')}: ${S('"user"')}, ${S('"content"')}: ${S('"Hello"')}}],\n)`;
  }
  if (lang === "js") {
    return `${K("import")} OpenAI ${K("from")} ${S('"openai"')};\n\n${K("const")} client = ${K("new")} OpenAI({\n  baseURL: ${S(`"${base}"`)},\n  apiKey: ${keyed ? "process.env.WHIZZFER_API_KEY" : S('"none"')},\n});\n${K("const")} reply = ${K("await")} client.chat.completions.create({\n  model: ${S(`"${m}"`)},\n  messages: [{ role: ${S('"user"')}, content: ${S('"Hello"')} }],\n});`;
  }
  return `${K("curl")} ${esc(base)}/chat/completions \\\n${keyed ? `  ${K("-H")} ${S('"Authorization: Bearer $WHIZZFER_API_KEY"')} \\\n` : ""}  ${K("-H")} ${S('"Content-Type: application/json"')} \\\n  ${K("-d")} ${S(`'{\n    "model": "${m}",\n    "messages": [{"role": "user", "content": "Hello"}]\n  }'`)}`;
}

function liveAreaChart(values, active) {
  const w = 360, h = 84, padTop = 6, padBot = 6;
  const n = Math.max(2, values.length);
  const peak = Math.max(0, ...values);
  const yMax = peak > 0 ? peak * 1.2 : 1;
  const pts = values.map((v, i) => {
    const x = (i / (n - 1)) * w;
    const y = h - padBot - (Math.max(0, v) / yMax) * (h - padTop - padBot);
    return [x, y];
  });
  let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
    const cx = ((x0 + x1) / 2).toFixed(1);
    d += ` C ${cx} ${y0.toFixed(1)}, ${cx} ${y1.toFixed(1)}, ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  }
  const area = `${d} L ${w} ${h} L 0 ${h} Z`;
  const stroke = active ? "var(--accent)" : "var(--fg-4)";
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <linearGradient id="ovLiveFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--accent)" stop-opacity="${active ? "0.22" : "0"}"/>
        <stop offset="100%" stop-color="var(--accent)" stop-opacity="0"/>
      </linearGradient>
    </defs>
    ${active ? `<path d="${area}" fill="url(#ovLiveFill)"/>` : ""}
    <path d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
  </svg>`;
}

export function mount(root) {
  root.innerHTML = frame({
    topCls: "with-sub",
    top: `<div class="top-title"><h1>Overview</h1><div class="top-sub num" id="ovSub">Connecting to the Whizzfer server…</div></div>`,
    body: `<div id="ovBanner"></div>
      <div id="ovCluster"></div>
      <div class="panel" id="ovLive"></div>
      <div class="ov-grid">
        <div class="panel">
          <div class="panel-head"><h3>Deployments</h3><span class="sub" id="ovDepSub"></span><span class="sp"></span><a class="btn ghost sm" href="#/deployments">View all ›</a></div>
          <div class="deps" id="ovDeps"></div>
        </div>
        <div class="panel" id="ovConnect"></div>
      </div>`,
  });

  const liveEl = $("#ovLive", root);
  liveEl.addEventListener("click", (e) => {
    const b = e.target.closest("[data-scope]");
    if (!b) return;
    liveFilter = b.dataset.scope === "__all" ? "" : b.dataset.scope;
    update(state.overview);
  });

  const connEl = $("#ovConnect", root);
  connEl.addEventListener("click", (e) => {
    const t = e.target.closest("[data-snip]");
    if (t) { snipLang = t.dataset.snip; localStorage.setItem("mdl-snip", snipLang); update(state.overview); return; }
    if (e.target.closest("#ovMoreUrls")) { showMoreUrls = !showMoreUrls; update(state.overview); return; }
    if (e.target.closest("#snipModel")) {
      const names = ((state.overview && state.overview.deployments) || []).map((d) => d.name);
      if (names.length > 1) {
        menu(e.target.closest("#snipModel"), names.map((n) => ({
          value: n,
          html: `<span class="mono">${esc(n)}</span>`,
          checked: n === snipModel,
          sub: servingNames().includes(n) ? "serving" : "",
        })), (v) => { snipModel = v; update(state.overview); }, { align: "right" });
      }
      return;
    }
    if (e.target.closest("#reveal")) { revealed = !revealed; update(state.overview); }
  });

  bindDepRows($("#ovDeps", root), () => poke());

  let sess = null, sessT = 0;
  const NUMERIC_RE = /^-?[\d,]+(\.\d+)?$/;
  const tweens = new Map();
  let tweenRaf = 0;

  function stepTweens() {
    tweenRaf = 0;
    const now = performance.now();
    let active = false;
    for (const [key, st] of tweens) {
      const el = liveEl.querySelector(`[data-tween="${key}"]`);
      if (!el || !el.isConnected) { st.anim = null; continue; }
      if (!st.anim) continue;
      const t = Math.min(1, (now - st.anim.start) / 180);
      if (t >= 1) {
        st.shown = st.target;
        st.anim = null;
        el.textContent = st.shown;
      } else {
        const eased = 1 - Math.pow(1 - t, 3);
        const val = st.anim.from + (st.anim.to - st.anim.from) * eased;
        st.shown = val.toLocaleString("en-US", {
          minimumFractionDigits: st.anim.decimals,
          maximumFractionDigits: st.anim.decimals,
        });
        el.textContent = st.shown;
        active = true;
      }
    }
    if (active) tweenRaf = requestAnimationFrame(stepTweens);
  }

  function tweenText(key, next) {
    const str = String(next);
    let st = tweens.get(key);
    if (!st) {
      st = { target: str, shown: str, anim: null };
      tweens.set(key, st);
      return str;
    }
    if (str !== st.target) {
      const prev = st.shown;
      st.target = str;
      if (NUMERIC_RE.test(str) && NUMERIC_RE.test(prev)) {
        st.anim = {
          from: Number(prev.replace(/,/g, "")),
          to: Number(str.replace(/,/g, "")),
          start: performance.now(),
          decimals: (str.split(".")[1] || "").length,
        };
      } else {
        st.anim = null;
        st.shown = str;
      }
    }
    return st.shown;
  }

  function flushTweens() {
    let any = false;
    for (const [key, st] of tweens) {
      const el = liveEl.querySelector(`[data-tween="${key}"]`);
      if (el) el.textContent = st.shown;
      if (st.anim) any = true;
    }
    if (any && !tweenRaf) tweenRaf = requestAnimationFrame(stepTweens);
  }

  async function loadSessions() {
    if (Date.now() - sessT < 600) return;
    sessT = Date.now();
    try { sess = await get("/api/sessions"); } catch (e) { sess = null; }
    update(state.overview);
  }

  function update(ov) {
    patchHtml($("#ovBanner", root), serverDownBanner());
    if (!ov) return;
    loadSessions();

    const deps = ov.deployments || [];
    const names = servingNames();
    const ep = ov.endpoint || {};
    if (liveFilter && !deps.some((d) => d.name === liveFilter)) liveFilter = "";
    const scope = liveFilter;
    const scopeDeps = scope ? deps.filter((d) => d.name === scope) : deps;

    // 1-line status subtitle under Overview title
    const gpus = ov.gpus || [];
    const isUnified = !!(gpus[0] && gpus[0].unified);
    const gpuFreeMb = gpus.reduce((a, g) => a + Math.max(0, (g.mem_total_mb || 0) - (g.mem_used_mb || 0)), 0);
    const subParts = [
      `${deps.length} deployment${deps.length === 1 ? "" : "s"}`,
      names.length > 0 ? `${names.length} serving` : "None running",
    ];
    if (gpus.length > 0) subParts.push(`${gb(gpuFreeMb)} GB ${isUnified ? "wired budget" : "GPU memory"} free`);
    const totalReqs = (ov.totals && ov.totals.requests) || 0;
    if (totalReqs > 0) subParts.push(`${fmt(totalReqs)} request${totalReqs === 1 ? "" : "s"} since start`);
    $("#ovSub", root).textContent = subParts.join("  ·  ");

    // Compact Whizzfer Cluster summary strip when cluster has >= 1 node
    const cl = ov.cluster;
    const clEl = $("#ovCluster", root);
    if (cl && cl.node_count >= 1) {
      const onlineCount = cl.online_count != null ? cl.online_count : (cl.online_nodes != null ? cl.online_nodes : 0);
      const pooledGb = Number(cl.pooled_wired_gb || 0);
      const fabricBadge = cl.rdma_ready
        ? `<span class="badge accent">TB5 RDMA</span>`
        : `<span class="badge plain">Thunderbolt IP / TCP</span>`;
      const warnBadge = cl.warning_count > 0
        ? `<span class="badge warn">${fmt(cl.warning_count)} warning${cl.warning_count === 1 ? "" : "s"}</span>`
        : "";
      patchHtml(clEl, `<div class="panel ov-cluster">
        <div class="oc-main">
          <span class="dot ${onlineCount > 0 ? "ok" : "warn"} flat"></span>
          <span style="font-weight:600;font-size:13px">Whizzfer Cluster</span>
          ${fabricBadge}${warnBadge}
        </div>
        <div class="oc-meta num">
          <span><b style="color:var(--fg)">${fmt(onlineCount)} / ${fmt(cl.node_count)}</b> Macs online</span>
          ${pooledGb > 0 ? `<span class="faint">·</span><span><b style="color:var(--fg)">${fmt(pooledGb, 1)} GB</b> pooled wired RAM</span>` : ""}
        </div>
        <span style="flex:1"></span>
        <a class="btn secondary sm" href="#/cluster">Manage Cluster ›</a>
      </div>`);
    } else {
      patchHtml(clEl, "");
    }

    // Live hero panel
    const scopeStates = scopeDeps.map((d) => depState(d));
    const scopeGen = scopeStates.filter((s) => s.key === "live").length;
    const scopeTps = scopeDeps.reduce((a, d) => a + (depState(d).key === "live" ? (d.status.decode_tps || 0) : 0), 0);
    const liveHist = totalTpsHistory(scope || undefined);
    const livePeak = Math.max(0, ...liveHist);
    const chartActive = scopeGen > 0 || livePeak > 0;

    let liveDot = "", liveLabel = scope ? "Stopped" : "Nothing running";
    if (scopeStates.some((s) => s.key === "live")) { liveDot = "live"; liveLabel = "Generating"; }
    else if (scopeStates.some((s) => s.key === "starting")) { liveDot = "starting"; liveLabel = "Starting"; }
    else if (scopeStates.some((s) => s.running)) { liveDot = "ok"; liveLabel = "Ready"; }

    let liveFoot;
    if (scopeGen > 0) liveFoot = livePeak > 0 ? `Peak ${fmt(livePeak, 0)} tok/s recently` : "Generating now";
    else if (liveDot && livePeak > 0) liveFoot = `Idle · peak ${fmt(livePeak, 0)} tok/s recently`;
    else if (liveDot) liveFoot = "Waiting for requests";
    else liveFoot = scope ? "Start this deployment to see its speed" : "Start a deployment to see live speed";

    const rs = ov.request_stats || null;
    const reqStats = rs ? (scope ? (rs.by_deployment && rs.by_deployment[scope]) || { requests: 0, avg_ttft_ms: null, avg_decode_tps: null } : rs.all) : null;
    const winMin = Math.round(((rs && rs.window_s) || 900) / 60);
    const avgTps = reqStats && reqStats.avg_decode_tps != null ? fmt(reqStats.avg_decode_tps, 0) : "—";
    const ttftMs = reqStats && reqStats.avg_ttft_ms != null ? reqStats.avg_ttft_ms : null;
    const ttftVal = ttftMs == null ? "—" : (ttftMs >= 1000 ? (ttftMs / 1000).toFixed(2) : fmt(ttftMs, 0));
    const ttftUnit = ttftMs == null ? "" : (ttftMs >= 1000 ? "s" : "ms");
    const rsReqs = (reqStats && reqStats.requests) || 0;

    const prefillVals = scopeDeps.filter((d) => depState(d).running && ((d.status && d.status.prefill_tps) || 0) > 0).map((d) => d.status.prefill_tps);
    const prefillTps = prefillVals.length ? Math.max(...prefillVals) : null;

    const genCount = deps.filter((d) => depState(d).key === "live").length;
    const idleCount = deps.filter((d) => depState(d).key === "idle").length;
    const startCount = deps.filter((d) => depState(d).key === "starting").length;

    const ss = sess && sess.sessions ? sess.sessions : null;
    const kvBytes = ss ? ss.reduce((a, s) => a + (s.kv_bytes || 0), 0) : null;
    const onGpu = ss ? ss.filter((s) => s.where === "gpu").length : 0;
    const onSsd = ss ? ss.filter((s) => s.where === "ssd").length : 0;
    const inRam = ss ? Math.max(0, ss.length - onGpu - onSsd) : 0;
    const totalSess = (ov.totals && ov.totals.sessions != null) ? ov.totals.sessions : (ss ? ss.length : 0);
    const scopeSess = scope ? ((scopeDeps[0] && scopeDeps[0].status && scopeDeps[0].status.sessions) || 0) : totalSess;
    const scopeReqs = scope ? ((scopeDeps[0] && scopeDeps[0].status && scopeDeps[0].status.requests) || 0) : totalReqs;
    const scopeTokOut = scope ? ((scopeDeps[0] && scopeDeps[0].status && scopeDeps[0].status.completion_tokens) || 0) : ((ov.totals && ov.totals.completion_tokens) || 0);
    const sessFoot = scope
      ? "Cached conversations"
      : (ss
        ? `${onGpu} ${isUnified ? "active" : "on GPU"} · ${inRam} in RAM${onSsd ? ` · ${onSsd} on SSD` : ""}`
        : "Cached conversations");

    const scopeSeg = deps.length > 1
      ? seg([{ value: "__all", label: "All" }, ...deps.map((d) => ({ value: d.name, label: d.name }))], scope || "__all", { attr: "data-scope" })
      : "";

    const servingFoot = scope
      ? ((scopeDeps[0] && (scopeDeps[0].model_label || scopeDeps[0].model)) || "")
      : ([genCount ? `${genCount} generating` : "", idleCount ? `${idleCount} idle` : "", startCount ? `${startCount} starting` : ""].filter(Boolean).join(" · ") || `of ${deps.length} deployment${deps.length === 1 ? "" : "s"}`);

    const liveTpsStr = fmt(scopeGen > 0 ? scopeTps : 0, 0);
    const liveTpsDisp = tweenText("liveTps", liveTpsStr);
    const avgTpsDisp = tweenText("avgTps", avgTps);
    const ttftDisp = tweenText("ttft", ttftVal);
    const servingStr = scope ? liveLabel : fmt(names.length);
    const servingDisp = tweenText("serving", servingStr);
    const prefillStr = prefillTps != null ? fmt(prefillTps, 0) : "—";
    const prefillDisp = tweenText("prefill", prefillStr);
    const sessStr = fmt(scopeSess);
    const sessDisp = tweenText("sessions", sessStr);
    const reqsStr = fmt(scopeReqs);
    const reqsDisp = tweenText("requests", reqsStr);

    patchHtml(liveEl, `
      <div class="live-head">
        <h3>Live</h3>
        ${scopeSeg}
        <span class="sp"></span>
        <div class="live-state">
          <span class="dot ${liveDot} flat"></span>
          <span style="color:${liveDot ? "var(--fg)" : "var(--fg-3)"}">${esc(liveLabel)}</span>
        </div>
      </div>
      <div class="live-hero">
        <div class="live-stat first">
          <div class="lbl">Decode speed now</div>
          <div class="big"><span class="n num${scopeGen > 0 ? "" : " nil"}" data-tween="liveTps" data-target="${esc(liveTpsStr)}">${esc(liveTpsDisp)}</span><span class="u">tok/s</span></div>
          <div class="foot">${esc(liveFoot)}</div>
        </div>
        <div class="live-vrule"></div>
        <div class="live-stat">
          <div class="lbl">Avg decode speed</div>
          <div class="big"><span class="n num${avgTps === "—" ? " nil" : ""}" data-tween="avgTps" data-target="${esc(avgTps)}">${esc(avgTpsDisp)}</span>${avgTps !== "—" ? `<span class="u">tok/s</span>` : ""}</div>
          <div class="foot">While generating · last ${winMin} min</div>
        </div>
        <div class="live-vrule"></div>
        <div class="live-stat">
          <div class="lbl">Avg time to first token</div>
          <div class="big"><span class="n num${ttftMs == null ? " nil" : ""}" data-tween="ttft" data-target="${esc(ttftVal)}">${esc(ttftDisp)}</span>${ttftUnit ? `<span class="u">${esc(ttftUnit)}</span>` : ""}</div>
          <div class="foot">${rsReqs > 0 ? `${fmt(rsReqs)} request${rsReqs === 1 ? "" : "s"} · last ${winMin} min` : "No requests yet"}</div>
        </div>
        <div class="live-chart">
          <div class="guides"><i></i><i></i></div>
          ${liveAreaChart(liveHist, chartActive)}
        </div>
      </div>
      <div class="live-metrics">
        <div class="live-cell">
          <div class="lbl">${scope ? "Status" : "Serving"}</div>
          <div class="big"><span class="n num${!liveDot ? " nil" : ""}" data-tween="serving" data-target="${esc(servingStr)}">${esc(servingDisp)}</span></div>
          <div class="foot">${esc(servingFoot)}</div>
        </div>
        <div class="live-cell">
          <div class="lbl">Prompt reading</div>
          <div class="big"><span class="n num${prefillTps == null ? " nil" : ""}" data-tween="prefill" data-target="${esc(prefillStr)}">${esc(prefillDisp)}</span>${prefillTps != null ? `<span class="u">tok/s</span>` : ""}</div>
          <div class="foot">${prefillTps != null ? "Last prompt" : "No prompt yet"}</div>
        </div>
        <div class="live-cell">
          <div class="lbl">Sessions</div>
          <div class="big"><span class="n num${scopeSess === 0 ? " nil" : ""}" data-tween="sessions" data-target="${esc(sessStr)}">${esc(sessDisp)}</span>${!scope && kvBytes ? `<span class="u num">${bytes(kvBytes)} cached</span>` : ""}</div>
          <div class="foot">${esc(sessFoot)}</div>
        </div>
        <div class="live-cell">
          <div class="lbl">Requests</div>
          <div class="big"><span class="n num${scopeReqs === 0 ? " nil" : ""}" data-tween="requests" data-target="${esc(reqsStr)}">${esc(reqsDisp)}</span><span class="u">since start</span></div>
          <div class="foot">${compact(scopeTokOut)} tokens out</div>
        </div>
      </div>`);
    flushTweens();

    // Deployments panel
    $("#ovDepSub", root).textContent = deps.length > 0 ? `${names.length} of ${deps.length} running` : "";
    patchHtml($("#ovDeps", root), deps.length
      ? deps.map((d) => depRow(d, ov, { compact: true })).join("")
      : emptyState({
          icon: "rocket",
          title: "No deployments yet",
          desc: "A deployment pairs an installed model, its engine, and its settings under one name.",
          actions: `<a class="btn primary" href="#/new">${icon("plus")}New deployment</a><a class="btn secondary" href="#/models">Browse models</a>`,
          sm: true,
        }));

    // Connect panel
    if (!snipModel || !deps.some((d) => d.name === snipModel)) snipModel = names[0] || (deps[0] && deps[0].name) || null;
    const { base, rows } = endpointUrls(ov);
    const readyCount = deps.filter((d) => depState(d).running && d.status.state === "ready").length;
    const epDot = ep.error ? "err" : readyCount > 0 ? "ok" : "";
    const myKey = getKey();
    const keyed = !!ep.require_api_key;
    const nKeys = Array.isArray(ep.keys) ? ep.keys.length : ep.keys || 0;
    const mask = (k) => k.slice(0, 4) + "•".repeat(Math.max(4, Math.min(20, k.length - 8))) + k.slice(-4);
    const keyRow = myKey
      ? `<div class="connect-row"><span class="ck">API key</span><div class="cv"><span class="val mono">${esc(revealed ? myKey : mask(myKey))}</span><span class="badge plain">This browser</span></div><div class="ca"><button type="button" class="ibtn sm" id="reveal" title="${revealed ? "Hide" : "Show"}">${icon(revealed ? "eye-off" : "eye", "sm")}</button>${copyBtn(myKey, { sm: true, title: "Copy key" })}</div></div>`
      : `<div class="connect-row"><span class="ck">API key</span><div class="cv"><span class="val">${keyed ? `Required · ${nKeys} key${nKeys === 1 ? "" : "s"}` : "Not required locally"}</span></div><div class="ca"><a class="btn ghost sm" href="#/settings/keys">${nKeys ? "Manage" : "Add key"}</a></div></div>`;

    const moreToggle = rows.length
      ? `<button type="button" class="more-urls-btn" id="ovMoreUrls"><span>${showMoreUrls ? "Hide other addresses" : `${rows.length} more address${rows.length === 1 ? "" : "es"} (${rows.map((r) => r.label).join(", ")})`}</span><span class="tri">${showMoreUrls ? "▲" : "▼"}</span></button>`
      : "";

    const extraRows = showMoreUrls
      ? rows.map((r) => `<div class="connect-row"><span class="ck">${esc(r.label)}</span><div class="cv"><span class="val mono" title="${esc(r.url)}">${esc(r.url)}</span></div><div class="ca">${copyBtn(r.url, { sm: true, title: `Copy ${r.label}` })}</div></div>`).join("")
      : "";

    const connHtml = `
      <div class="panel-head"><h3>Connect</h3><span class="sub">OpenAI-compatible API</span><span class="sp"></span><span class="dot ${epDot} flat"></span></div>
      ${ep.error ? `<div style="padding:0 16px 8px;font-size:12px;color:var(--err)">${esc(ep.error)}</div>` : ""}
      <div class="connect-kv">
        <div class="connect-row"><span class="ck">Base URL</span><div class="cv"><span class="val mono" title="${esc(base)}">${esc(base)}</span></div><div class="ca">${copyBtn(base, { sm: true, title: "Copy Base URL" })}</div></div>
        ${extraRows}
      </div>
      ${moreToggle}
      <div class="connect-kv">${keyRow}</div>
      <div class="connect-snip">
        <div class="connect-snip-bar">
          ${seg([{ value: "curl", label: "cURL" }, { value: "py", label: "Python" }, { value: "js", label: "Node.js" }], snipLang, { attr: "data-snip" })}
          <div class="connect-snip-right">
            ${deps.length > 1 && snipModel ? `<button type="button" class="mini-select" id="snipModel"><span class="mono">${esc(snipModel)}</span></button>` : ""}
            <button type="button" class="ibtn sm copy" data-copy="" id="snipCopy" title="Copy snippet">${icon("copy", "sm")}</button>
          </div>
        </div>
        <pre class="connect-code" id="snipCode">${snippet(snipLang, base, snipModel, keyed)}</pre>
      </div>`;
    if (patchHtml(connEl, connHtml)) {
      const cp = $("#snipCopy", connEl);
      if (cp) cp._copy = () => $("#snipCode", connEl).textContent;
    }
  }

  return { update };
}
