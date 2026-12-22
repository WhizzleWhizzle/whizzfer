// System: GPU load & throughput charts, merged logs, correctness tests, and machine setup checks.
import { get, post, enc } from "../api.js";
import { state, poke, servingNames } from "../store.js";
import { esc, fmt, gb, compact, dateShort, icon, seg, lineChart, depColor, shortGpu, modal, confirmDialog, patchHtml, emptyState, errorState, loadingState, toast, $ } from "../components.js";
import { frame, tpsHistory, serverDownBanner } from "./shared.js";
import { logHtml } from "./deployment.js";

const RANGES = [
  ["300", "5 min"],
  ["900", "15 min"],
  ["3600", "1 h"],
];

function relTime(offsetS) {
  if (offsetS >= -1) return "now";
  const s = Math.round(-offsetS);
  if (s < 120) return `${s}s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  return `${fmt(s / 3600, 1)} h ago`;
}

function resultMetric(id, r) {
  if (!r) return "";
  const m = r.metrics || {}, L = r.lines || [];
  const sum = (re) => { let a = 0, b = 0; for (const l of L) { const x = String(l).match(re); if (x) { a += +x[1]; b += +x[2]; } } return b ? `${fmt(a)} / ${fmt(b)} differ` : ""; };
  if (id.startsWith("spec")) return sum(/(\d+) of (\d+) logit vectors differ/) || r.summary || "";
  if (id === "vcmp") return m.taps ? `${fmt(m.taps)} / ${fmt(m.taps)} identical` : r.summary || "";
  if (id === "moe") return sum(/(\d+) of (\d+) values differ/) || r.summary || "";
  if (id === "mtp_check") { let a = 0, b = 0; for (const l of L) { const x = String(l).match(/(\d+) logit vectors, (\d+) differ/); if (x) { b += +x[1]; a += +x[2]; } } return b ? `${fmt(a)} / ${fmt(b)} differ` : r.summary || ""; }
  if (id === "selftest") return m.worst_rel_err != null ? `max rel. err ${m.worst_rel_err.toExponential(1)}` : "";
  if (m.gen_tok_s && (id === "decode" || id === "decode_plain" || id === "longctx")) return `${fmt(m.gen_tok_s, 1)} tok/s` + (m.prompt_tokens > 1000 ? ` · ${compact(m.prompt_tokens)} prompt` : "");
  if (m.prompt_tok_s) return `${fmt(m.prompt_tok_s, 0)} tok/s prompt`;
  return r.summary || "";
}

function consoleHtml(lines) {
  return (lines || []).map((l) => {
    const s = String(l);
    let c = "";
    if (s.startsWith("== ")) c = "h";
    else if (s.startsWith("$ ")) c = "cmd";
    else if (/FAILED|^error|stopped by|not found|exit [1-9]/i.test(s)) c = "bad";
    else if (/passed|every tap identical|is ready|serving on/i.test(s)) c = "ok";
    else if (s.startsWith("[whizzfer]") || s.startsWith("[tests]")) c = "dim";
    return c ? `<span class="${c}">${esc(s)}</span>` : esc(s);
  }).join("\n");
}

function lastResultFor(testsData, id) {
  if (!testsData) return null;
  const r = testsData.state && testsData.state.results && testsData.state.results[id];
  if (r && r.status) return r;
  const h = (testsData.history || []).filter((x) => x.id === id);
  return h.length ? h[h.length - 1] : null;
}

export function mount(root) {
  let rangeS = 900;
  let logFilter = "all";
  let stats = null, testsData = null, setup = null;
  let logLines = [], showConsole = false, selectedTests = new Set();
  let statsTimer = null, logTimer = null, testTimer = null, alive = true;

  root.innerHTML = frame({
    top: `<h1>System</h1><span class="sp"></span><div id="sysRange"></div>`,
    body: `<div id="sysBanner"></div>
      <div class="two even">
        <div class="panel">
          <div class="panel-head"><h3>GPU load</h3><span class="sp"></span><div class="legend" style="margin:0" id="sysLoadLeg"></div></div>
          <div class="chart-wrap" id="sysLoadChart"><div class="chart-empty">Loading…</div></div>
        </div>
        <div class="panel">
          <div class="panel-head"><h3>Throughput</h3><span class="sp"></span><div class="legend" style="margin:0" id="sysThruLeg"></div></div>
          <div class="chart-wrap" id="sysThruChart"><div class="chart-empty">Loading…</div></div>
        </div>
      </div>
      <div class="two" style="grid-template-columns:minmax(0,1.3fr) minmax(0,1fr)">
        <div class="panel">
          <div class="panel-head"><h3>Log</h3><span class="sp"></span><div id="sysLogSeg"></div><button type="button" class="ibtn sm" id="sysLogCopy" data-copy="" title="Copy log" aria-label="Copy log">${icon("copy", "sm")}</button></div>
          <div class="log" id="sysLog">${loadingState()}</div>
        </div>
        <div class="panel">
          <div class="panel-head"><h3>Correctness</h3><span class="sub" id="sysTestSub"></span><span class="sp"></span><button type="button" class="btn ghost sm" id="sysHistBtn">History</button><button type="button" class="btn secondary sm" id="sysRunBtn">Run tests</button></div>
          <div class="rowlist" id="sysTests">${loadingState()}</div>
          <div id="sysConsoleWrap"></div>
        </div>
      </div>
      <div class="panel" id="sysSetup">${loadingState("Checking machine…")}</div>`,
  });

  $("#sysLogCopy", root)._copy = () => logLines.map((l) => `${l.src ? `[${l.src}] ` : ""}${l.msg || l}`).join("\n");

  function renderRange() {
    patchHtml($("#sysRange", root), seg(RANGES.map(([v, l]) => ({ value: v, label: l })), String(rangeS)));
  }

  function renderCharts() {
    const loadEl = $("#sysLoadChart", root), thruEl = $("#sysThruChart", root);
    const allSamples = (stats && stats.samples) || [];
    const nowT = allSamples.length ? allSamples[allSamples.length - 1].t : Date.now() / 1000;
    const samples = allSamples.filter((s) => s.t >= nowT - rangeS);
    const gpuNames = (stats && stats.gpu_names) || ((state.overview && state.overview.gpus) || []).map((g) => g.name);
    const colors = ["var(--accent)", "var(--chart-2)", "var(--fg-2)", "var(--fg-3)"];

    const gpuSeries = gpuNames.slice(0, 4).map((name, gi) => ({
      name: shortGpu(name),
      color: colors[gi % colors.length],
      area: gi === 0,
      pts: samples.filter((s) => s.gpus && s.gpus[gi] && s.gpus[gi].util != null).map((s) => [s.t - nowT, s.gpus[gi].util]),
    })).filter((s) => s.pts.length);

    patchHtml($("#sysLoadLeg", root), gpuSeries.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join(""));
    const loadKey = JSON.stringify([rangeS, gpuSeries.map((s) => [s.name, s.pts.length, s.pts[s.pts.length - 1]])]) + document.documentElement.dataset.theme;
    if (loadEl._key !== loadKey) {
      loadEl._key = loadKey;
      lineChart(loadEl, gpuSeries, {
        x0: -rangeS, x1: 0, yMin: 0, yMax: 100, unit: "%",
        xFmt: relTime, tipX: relTime, empty: "Collecting GPU samples…",
      });
    }

    // Throughput series: prefer per-deployment samples, fallback to engine requests
    const depSet = new Set();
    for (const s of samples) if (s.deployments) for (const k of Object.keys(s.deployments)) depSet.add(k);
    const names = servingNames();
    let thruSeries = [];
    let thruIsReq = false;
    if (depSet.size) {
      thruSeries = [...depSet].map((dep, i) => ({
        name: dep,
        color: depColor(dep, names) === "var(--fg-4)" ? colors[i % colors.length] : depColor(dep, names),
        area: i === 0,
        pts: samples.filter((s) => s.deployments && s.deployments[dep] && s.deployments[dep].decode_tps != null).map((s) => [s.t - nowT, s.deployments[dep].decode_tps]),
      })).filter((s) => s.pts.length);
    } else if (stats && stats.engine && stats.engine.requests && stats.engine.requests.length) {
      thruIsReq = true;
      const reqs = stats.engine.requests.filter((r) => r.predicted_per_second != null);
      thruSeries = [{ name: "tok/s", color: "var(--accent)", area: true, pts: reqs.map((r, i) => [i + 1, r.predicted_per_second]) }];
    } else {
      const ovDeps = (state.overview && state.overview.deployments) || [];
      thruSeries = ovDeps.map((d) => ({
        name: d.name,
        color: depColor(d.name, names),
        area: true,
        pts: tpsHistory(d.name).map((v, i) => [i + 1, v]),
      })).filter((s) => s.pts.length > 1);
      thruIsReq = true;
    }

    patchHtml($("#sysThruLeg", root), thruSeries.map((s) => `<span><i style="background:${s.color}"></i><span class="mono">${esc(s.name)}</span></span>`).join(""));
    const thruKey = JSON.stringify([rangeS, thruIsReq, thruSeries.map((s) => [s.name, s.pts.length, s.pts[s.pts.length - 1]])]) + document.documentElement.dataset.theme;
    if (thruEl._key !== thruKey) {
      thruEl._key = thruKey;
      if (thruIsReq) {
        lineChart(thruEl, thruSeries, { yMin: 0, unit: " tok/s", yFmt: (v) => fmt(v, 0), xFmt: (x) => `#${Math.round(x)}`, tipX: (x) => `Sample #${Math.round(x)}`, empty: "No throughput samples yet." });
      } else {
        lineChart(thruEl, thruSeries, { x0: -rangeS, x1: 0, yMin: 0, unit: " tok/s", yFmt: (v) => fmt(v, 0), xFmt: relTime, tipX: relTime, empty: "No throughput samples yet." });
      }
    }
  }

  function renderLogSeg() {
    const deps = (state.overview && state.overview.deployments) || [];
    const items = [{ value: "all", label: "All" }, ...deps.map((d) => ({ value: d.name, label: d.name, mono: true }))];
    if (logFilter !== "all" && !deps.some((d) => d.name === logFilter)) logFilter = "all";
    patchHtml($("#sysLogSeg", root), seg(items, logFilter));
  }

  async function pullLogs() {
    if (!alive) return;
    const deps = (state.overview && state.overview.deployments) || [];
    const box = $("#sysLog", root);
    if (!box) return;
    let lines = [];
    if (logFilter === "all") {
      const results = await Promise.allSettled(deps.map((d) => get(`/api/deployments/${enc(d.name)}/log?n=150`).then((j) => ({ name: d.name, lines: j.lines || [] }))));
      for (const r of results) {
        if (r.status === "fulfilled") {
          for (const l of r.value.lines) {
            const obj = typeof l === "string" ? { msg: l } : Object.assign({}, l);
            obj.src = r.value.name;
            lines.push(obj);
          }
        }
      }
      lines.sort((a, b) => (a.t || 0) - (b.t || 0));
      if (lines.length > 300) lines = lines.slice(-300);
    } else {
      try {
        const j = await get(`/api/deployments/${enc(logFilter)}/log?n=300`);
        lines = (j.lines || []).map((l) => (typeof l === "string" ? { msg: l } : l));
      } catch (e) {
        if (!logLines.length) patchHtml(box, errorState(e, { title: "Could not load log", retry: false }));
        return;
      }
    }
    if (!alive) return;
    logLines = lines;
    box.classList.toggle("nosrc", logFilter !== "all");
    const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
    const html = deps.length ? logHtml(lines, { src: logFilter === "all" }) : `<span class="none">No deployments yet.</span>`;
    if (patchHtml(box, html) && (atEnd || !box._init)) { box.scrollTop = box.scrollHeight; box._init = true; }
  }

  function renderTests() {
    const el = $("#sysTests", root), runBtn = $("#sysRunBtn", root), sub = $("#sysTestSub", root), cw = $("#sysConsoleWrap", root);
    if (!testsData) return;
    const running = !!(testsData.state && testsData.state.running);
    const allTests = testsData.tests || [];
    if (!selectedTests.size) {
      for (const t of allTests) if (t.group === "Correctness") selectedTests.add(t.id);
      if (!selectedTests.size) for (const t of allTests) selectedTests.add(t.id);
    }
    const lastFin = (testsData.history || []).reduce((mx, x) => Math.max(mx, x.finished || 0), 0);
    sub.textContent = running ? (testsData.state.current ? `Running ${testsData.state.current}` : "Running…") : (lastFin ? `Last run ${dateShort(lastFin)}` : "Not run yet");
    runBtn.textContent = running ? "Stop tests" : "Run tests";
    runBtn.classList.toggle("danger", running);

    const html = allTests.length ? allTests.map((t) => {
      const r = lastResultFor(testsData, t.id);
      const st = r ? r.status : "";
      const cls = st === "passed" ? "" : (st === "failed" || st === "error") ? "bad" : st === "running" ? "run" : "idle";
      const ic = st === "passed" ? icon("check") : (st === "failed" || st === "error") ? icon("x", "sm") : st === "running" ? `<span class="spinner" style="width:11px;height:11px"></span>` : `<span class="dot flat"></span>`;
      const metric = st === "running" ? "Running…" : (resultMetric(t.id, r) || (t.est_s ? `~${fmt(t.est_s, 0)} s` : t.group || ""));
      const sel = selectedTests.has(t.id);
      return `<div class="ri click" data-tid="${esc(t.id)}" title="${esc(t.about || "")}" style="opacity:${sel || running ? 1 : 0.6}">
        <span class="check ${cls}">${ic}</span>
        <div class="grow"><div class="main-t">${esc(t.name)}</div><div class="sub-t num">${esc(metric)}</div></div>
        <span class="end">${r && r.finished ? esc(dateShort(r.finished)) : sel ? "Selected" : ""}</span>
      </div>`;
    }).join("") : emptyState({ icon: "flask", title: "No tests defined", sm: true });
    patchHtml(el, html);

    const out = (testsData.state && testsData.state.output) || [];
    if (running || showConsole || out.length) {
      patchHtml(cw, `<div style="padding:8px 18px;border-top:1px solid var(--line);display:flex;align-items:center;gap:8px;color:var(--fg-3);font-size:12px">
        <button type="button" class="link" id="sysConTog">${showConsole || running ? "Hide output" : "Show output"}${out.length ? ` (${out.length} lines)` : ""}</button>
      </div>${showConsole || running ? `<pre class="console" id="sysConsole">${out.length ? consoleHtml(out) : "Waiting for output…"}</pre>` : ""}`);
      const pre = $("#sysConsole", cw);
      if (pre && running) pre.scrollTop = pre.scrollHeight;
    } else patchHtml(cw, "");
  }

  function openTestHistory() {
    const hist = ((testsData && testsData.history) || []).slice().reverse();
    const map = new Map(((testsData && testsData.tests) || []).map((t) => [t.id, t.name]));
    modal({
      title: "Test history",
      wide: true,
      body: hist.length
        ? `<table class="t compact"><thead><tr><th>When</th><th>Test</th><th>Result</th><th class="r">Time</th><th>Measured</th></tr></thead><tbody>
            ${hist.map((h) => `<tr>
              <td class="muted">${esc(new Date(h.finished * 1000).toLocaleString())}</td>
              <td style="font-weight:500">${esc(map.get(h.id) || h.id)}</td>
              <td><span class="badge ${h.status === "passed" ? "plain" : "err"}"><span class="dot ${h.status === "passed" ? "ok" : "err"} flat"></span>${esc(h.status)}</span></td>
              <td class="r num">${fmt(h.seconds, 0)} s</td>
              <td class="muted num wrap">${esc(resultMetric(h.id, h) || "–")}</td>
            </tr>`).join("")}
          </tbody></table>`
        : emptyState({ icon: "flask", title: "No test results yet", desc: "Run correctness or speed checks to record results here.", sm: true }),
    });
  }

  async function runTests(extra = {}) {
    if (!selectedTests.size) { toast("Select at least one test row first.", "err"); return; }
    try {
      await post("/api/tests/run", Object.assign({ ids: [...selectedTests] }, extra));
      showConsole = true;
      toast(`Running ${selectedTests.size} test${selectedTests.size === 1 ? "" : "s"}`);
      poke();
      pullTests();
    } catch (e) {
      const d = e.data || {};
      if (d.need_unload) {
        if (await confirmDialog({ title: "Stop running deployment?", message: "The tests load their own copy of the model. Stop the running engine and run them?", ok: "Stop and run" })) {
          return runTests(Object.assign(extra, { unload: true }));
        }
        return;
      }
      if (d.gpu_busy) {
        if (await confirmDialog({ title: "GPU is busy", message: `${esc(e.message)}<br><br>Run anyway?`, ok: "Run anyway" })) {
          return runTests(Object.assign(extra, { force: true }));
        }
        return;
      }
      toast(e.message, "err");
    }
  }

  function renderSetup() {
    const el = $("#sysSetup", root);
    if (!setup) return;
    if (setup.error) { patchHtml(el, errorState(setup.error, { title: "Could not load machine checks", retry: false })); return; }
    const checks = setup.checks || [];
    const cl = state.overview && state.overview.cluster;
    const clRow = cl && cl.node_count > 0
      ? `<div class="ri" style="padding:10px 18px">
          <span class="check ${(cl.online_count ?? cl.online_nodes ?? 0) > 0 ? "" : "bad"}">${icon((cl.online_count ?? cl.online_nodes ?? 0) > 0 ? "check" : "alert", "sm")}</span>
          <div class="grow">
            <div class="main-t">Whizzfer Cluster <span class="badge ${cl.rdma_ready ? "accent" : "plain"}" style="margin-left:6px">${cl.rdma_ready ? "TB5 RDMA · jaccl" : "Ring TCP"}</span></div>
            <div class="sub-t num">${esc(`${cl.online_count ?? cl.online_nodes ?? 0}/${cl.node_count ?? 0} nodes online · ${fmt(cl.pooled_wired_gb || 0, 1)} GB pooled wired RAM`)}</div>
          </div>
          <a class="btn ghost sm" href="#/cluster">Manage</a>
        </div>`
      : "";
    const gpus = setup.gpus || [];
    const isMac = setup.sys_platform === "darwin" || /darwin|macos/i.test(setup.platform || "") || !!(gpus[0] && gpus[0].unified);
    const packages = setup.packages && typeof setup.packages === "object" ? setup.packages : null;
    const pkgEntries = packages ? Object.entries(packages) : [];
    const files = setup.files || {};
    const dll = !isMac ? files.engine_dll : null;
    const feat = dll && dll.features;
    const featText = feat
      ? Object.entries(feat).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v ? "yes" : "no"}`).join(" · ")
      : "";
    const otherFiles = Object.entries(files).filter(([k]) => k !== "engine_dll" || !isMac);
    patchHtml(el, `
      <div class="panel-head">
        <h3>Machine checks</h3>
        <span class="sub">${esc(setup.platform || "")}${setup.python ? ` · Python ${esc(setup.python)}` : ""}</span>
        <span class="sp"></span>
        <button type="button" class="btn ghost sm" id="sysSetupRef">${icon("refresh", "sm")}Refresh</button>
      </div>
      <div class="two even" style="gap:0">
        <div class="rowlist" style="border-right:1px solid var(--line)">
          ${clRow}
          ${checks.map((c) => `<div class="ri" style="padding:10px 18px">
            <span class="check ${c.ok ? "" : "bad"}">${icon(c.ok ? "check" : "x", "sm")}</span>
            <div class="grow"><div class="main-t">${esc(c.name)}</div><div class="sub-t">${esc(c.detail || "")}</div></div>
          </div>`).join("") || `<div class="ri faint">No checks returned.</div>`}
        </div>
        <div style="display:flex;flex-direction:column">
          ${isMac
            ? `<table class="t compact">
                <thead><tr><th>#</th><th>Apple Silicon</th><th class="r">Wired Budget</th><th class="r">Unified RAM</th></tr></thead>
                <tbody>${gpus.length ? gpus.map((g) => `<tr><td class="num">${g.index}</td><td style="font-weight:500">${esc(shortGpu(g.name))} <span class="badge plain">Unified</span></td><td class="r num">${gb(g.wired_limit_mb || g.mem_total_mb)} GB</td><td class="r num">${g.system_ram_mb ? gb(g.system_ram_mb) + " GB" : "–"}</td></tr>`).join("") : `<tr><td colspan="4" class="faint">No unified GPU information available</td></tr>`}</tbody>
              </table>`
            : `<table class="t compact">
                <thead><tr><th>#</th><th>GPU</th><th class="r">Memory</th><th>Compute</th><th>Driver</th></tr></thead>
                <tbody>${gpus.length ? gpus.map((g) => `<tr><td class="num">${g.index}</td><td style="font-weight:500">${esc(shortGpu(g.name))}</td><td class="r num">${gb(g.mem_total_mb)} GB</td><td class="num">${esc(g.compute_cap || "–")}</td><td class="mono muted">${esc(g.driver || "–")}</td></tr>`).join("") : `<tr><td colspan="5" class="faint">nvidia-smi did not answer</td></tr>`}</tbody>
              </table>`}
          ${pkgEntries.length ? `<div class="rowlist" style="border-top:1px solid var(--line)">
            <div class="ri" style="padding:8px 18px;background:color-mix(in srgb, var(--surface-2) 45%, transparent);font-size:12px;color:var(--fg-3);font-weight:500">MLX Runtime Packages</div>
            ${pkgEntries.map(([name, info]) => {
              const ok = typeof info === "object" ? (info.installed !== false && info.ok !== false && !!info.version) : !!info;
              const ver = typeof info === "object" ? (info.version || (ok ? "installed" : "not installed")) : (typeof info === "string" ? info : ok ? "installed" : "not installed");
              return `<div class="ri" style="padding:8px 18px">
                <span class="dot ${ok ? "ok flat" : "warn"}"></span>
                <span class="mono" style="font-size:12px">${esc(name)}</span>
                <span class="sp" style="flex:1"></span>
                <span class="faint mono" style="font-size:12px">${esc(ver)}</span>
              </div>`;
            }).join("")}
          </div>` : ""}
          ${dll ? `<div style="padding:12px 18px;border-top:1px solid var(--line);font-size:12px;color:var(--fg-3)">
            <b style="color:var(--fg-2);font-weight:500">Engine build:</b> ${dll.ok ? `Present${dll.modified ? ` (${esc(dateShort(dll.modified))})` : ""}${featText ? ` · ${esc(featText)}` : ""}` : `Missing${dll.problem ? ` (${esc(dll.problem)})` : ""}`}
          </div>` : ""}
          ${otherFiles.length ? `<div class="rowlist" style="border-top:1px solid var(--line)">
            ${otherFiles.map(([k, f]) => `<div class="ri" style="padding:8px 18px">
              <span class="dot ${f && f.ok ? "ok flat" : "warn"}"></span>
              <span class="mono" style="font-size:12px">${esc(k)}</span>
              <span class="sp" style="flex:1"></span>
              <span class="faint" style="font-size:12px">${f && f.ok ? (f.size_mb ? `${f.size_mb >= 1024 ? gb(f.size_mb) + " GB" : fmt(f.size_mb, 1) + " MB"}` : "Found") : esc((f && f.problem) || "Not set")}</span>
            </div>`).join("")}
          </div>` : ""}
        </div>
      </div>`);
  }

  async function pullStats() {
    if (!alive) return;
    try { stats = await get("/api/stats"); } catch (e) { /* keep old */ }
    if (!alive) return;
    renderCharts();
    clearTimeout(statsTimer);
    statsTimer = setTimeout(() => { if (!document.hidden) pullStats(); }, 2500);
  }

  async function pullTests() {
    if (!alive) return;
    try { testsData = await get("/api/tests"); } catch (e) { /* keep old */ }
    if (!alive) return;
    renderTests();
    clearTimeout(testTimer);
    const running = !!(testsData && testsData.state && testsData.state.running);
    testTimer = setTimeout(() => { if (!document.hidden) pullTests(); }, running ? 1000 : 5000);
  }

  async function pullSetup() {
    try { setup = await get("/api/setup"); } catch (e) { setup = { error: e }; }
    if (alive) renderSetup();
  }

  // Events
  $("#sysRange", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (b) { rangeS = +b.dataset.v; renderRange(); renderCharts(); }
  });
  $("#sysLogSeg", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (b) { logFilter = b.dataset.v; renderLogSeg(); pullLogs(); }
  });
  $("#sysTests", root).addEventListener("click", (e) => {
    const row = e.target.closest("[data-tid]");
    if (!row || (testsData && testsData.state && testsData.state.running)) return;
    const id = row.dataset.tid;
    if (selectedTests.has(id)) selectedTests.delete(id); else selectedTests.add(id);
    renderTests();
  });
  $("#sysConsoleWrap", root).addEventListener("click", (e) => {
    if (e.target.closest("#sysConTog")) { showConsole = !showConsole; renderTests(); }
  });
  $("#sysRunBtn", root).addEventListener("click", async () => {
    if (testsData && testsData.state && testsData.state.running) {
      await post("/api/tests/stop", {}).catch((e) => toast(e.message, "err"));
      pullTests();
    } else runTests();
  });
  $("#sysHistBtn", root).addEventListener("click", openTestHistory);
  $("#sysSetup", root).addEventListener("click", (e) => {
    if (e.target.closest("#sysSetupRef")) { $("#sysSetup", root).innerHTML = loadingState("Refreshing checks…"); pullSetup(); }
  });

  renderRange();
  renderLogSeg();
  pullStats();
  pullLogs();
  pullTests();
  pullSetup();
  logTimer = setInterval(() => { if (!document.hidden) pullLogs(); }, 2500);

  return {
    update() {
      patchHtml($("#sysBanner", root), serverDownBanner());
      renderLogSeg();
    },
    destroy() {
      alive = false;
      clearTimeout(statsTimer);
      clearTimeout(testTimer);
      clearInterval(logTimer);
    },
  };
}
