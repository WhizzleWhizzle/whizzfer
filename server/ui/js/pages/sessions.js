// Sessions: cached conversations across deployments, cache budget summary, detail drawer.
import { get, post } from "../api.js";
import { state, servingNames } from "../store.js";
import { esc, fmt, bytes, compact, icon, copyBtn, seg, ago, depColor, patchHtml, emptyState, errorState, loadingState, toast, $ } from "../components.js";
import { depHref, href } from "../router.js";
import { frame, serverDownBanner } from "./shared.js";
import { sessionRows } from "./deployment.js";

function isUnifiedHw() {
  const gs = (state.overview && state.overview.gpus) || [];
  return !!(gs[0] && gs[0].unified);
}

function whereLabel(where, unified) {
  if (where === "ssd") return "Parked on SSD";
  if (where === "gpu") return unified ? "Active in memory" : "On GPU";
  return "Parked in RAM";
}

function whereShort(where, unified) {
  if (where === "ssd") return "on SSD";
  if (where === "gpu") return unified ? "active" : "on GPU";
  return "in RAM";
}

function sessionBadge(s) {
  const unified = isUnifiedHw();
  if (s.state === "generating") return `<span class="badge accent"><span class="dot live"></span>Generating</span>`;
  if (s.where === "gpu") return `<span class="badge plain"><span class="dot ok"></span>${unified ? "Active" : "On GPU"}</span>`;
  if (s.where === "ssd") return `<span class="badge warn">Parked on SSD</span>`;
  return `<span class="badge plain">Parked in RAM</span>`;
}

export function mount(root, r) {
  let depFilter = (r.q && r.q.get("dep")) || "all";
  let selId = (r.q && r.q.get("id")) || null;
  let selDep = (r.q && r.q.get("dep")) || null;
  let query = "";
  let data = null, loadErr = null, timer = null, alive = true;

  root.innerHTML = frame({
    top: `<h1>Sessions</h1><span class="sp"></span>
      <div class="input-group" style="width:220px;height:30px">${icon("search", "sm faint")}<input id="sQ" placeholder="Filter conversations" aria-label="Filter conversations"></div>
      <button class="btn secondary" id="sEvict" title="Evict all parked sessions from host RAM">Evict idle</button>`,
    body: `<div class="page-head"><div>
        <p id="sDesc">Every conversation keeps its own KV cache, so coming back to one doesn't re-read the prompt. Active sessions run in memory (including concurrent continuous-batching slots on MLX), while idle ones stay parked in RAM or on NVMe SSD.</p>
      </div></div>
      <div id="sBanner"></div>
      <div class="panel metrics" id="sMetrics"></div>
      <div class="toolbar"><div id="sSeg"></div></div>
      <div class="panel" id="sPanel">${loadingState()}</div>
      <div class="faint" style="font-size:12px">Clients don't need to do anything. Requests are matched to the conversation whose cached tokens share the longest prefix. To pin one, send <span class="mono">X-Session-Id</span>.</div>`,
    pageCls: "wide",
  });

  // Append right drawer inside .view (outside .scroll so it overlays cleanly from top:52px)
  const view = $(".view", root);
  const drawer = document.createElement("aside");
  drawer.className = "drawer";
  drawer.id = "sDrawer";
  view.appendChild(drawer);

  async function evictIdle() {
    const payload = { idle: true };
    if (depFilter !== "all") payload.deployment = depFilter;
    try {
      const res = await post("/api/sessions/evict", payload);
      const n = (res && res.evicted ? res.evicted.length : 0);
      if (n > 0) {
        toast(`Evicted ${n} parked session${n === 1 ? "" : "s"} (${bytes(res.freed_bytes || 0)} freed)`);
      } else {
        toast("No parked sessions to evict");
      }
      await load();
    } catch (e) {
      toast(e.message || "Could not evict sessions", "err");
    }
  }

  async function evictSelected() {
    if (!selId) return;
    try {
      const res = await post("/api/sessions/evict", { deployment: selDep || undefined, id: selId });
      const n = (res && res.evicted ? res.evicted.length : 0);
      if (n > 0) {
        toast(`Evicted session ${selId} (${bytes(res.freed_bytes || 0)} freed)`);
        selId = null; selDep = null;
        renderDrawer(false);
      } else {
        toast("Session was already cleared");
      }
      await load();
    } catch (e) {
      toast(e.message || "Could not evict session", "err");
    }
  }

  $("#sEvict", root).addEventListener("click", evictIdle);
  $("#sQ", root).addEventListener("input", (e) => { query = e.target.value.trim().toLowerCase(); renderTable(); });
  $("#sSeg", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (b) { depFilter = b.dataset.v; renderFilters(); renderTable(); }
  });
  $("#sPanel", root).addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-id]");
    if (!tr) return;
    selId = tr.dataset.id;
    selDep = tr.dataset.dep;
    renderTable();
    renderDrawer(true);
  });
  drawer.addEventListener("click", (e) => {
    if (e.target.closest("#sDrawerClose")) { selId = null; selDep = null; renderTable(); renderDrawer(false); return; }
    if (e.target.closest("#sDrawerEvict")) evictSelected();
  });

  function onKey(e) {
    if (e.key === "Escape" && drawer.classList.contains("on")) {
      selId = null; selDep = null; renderTable(); renderDrawer(false);
    }
  }
  document.addEventListener("keydown", onKey);

  function allSessions() { return (data && data.sessions) || []; }

  function renderMetrics() {
    const el = $("#sMetrics", root);
    const list = allSessions();
    const names = servingNames();
    const used = data && data.used_bytes != null ? data.used_bytes : list.reduce((a, s) => a + (s.kv_bytes || 0), 0);
    const budgetGb = data && data.budget_gb != null ? data.budget_gb : 0;
    const budgetBytes = budgetGb * 1024 ** 3;
    const byDep = {};
    for (const s of list) byDep[s.deployment] = (byDep[s.deployment] || 0) + (s.kv_bytes || 0);
    const barSegs = budgetBytes > 0
      ? Object.entries(byDep).map(([dep, b]) => `<i style="width:${Math.min(100, (100 * b) / budgetBytes).toFixed(2)}%;background:${depColor(dep, names)}" title="${esc(dep)} · ${bytes(b)}"></i>`).join("")
      : "";
    const unified = isUnifiedHw();
    const onGpu = list.filter((s) => s.where === "gpu").length;
    const onSsd = list.filter((s) => s.where === "ssd").length;
    const inRam = Math.max(0, list.length - onGpu - onSsd);
    const totals = (state.overview && state.overview.totals) || {};
    const pTok = totals.prompt_tokens || 0, reused = totals.reused_tokens || 0;
    const hitPct = pTok > 0 ? Math.round((100 * reused) / pTok) : null;
    const totalReq = list.reduce((a, s) => a + (s.requests || 0), 0) || totals.requests || 0;
    const totalTokens = list.reduce((a, s) => a + (s.n_tokens || 0), 0);
    const parkedParts = [];
    if (inRam > 0) parkedParts.push(`${fmt(inRam)} in RAM`);
    if (onSsd > 0) parkedParts.push(`${fmt(onSsd)} on SSD`);

    patchHtml(el, `
      <div class="metric">
        <div class="lbl">Session cache</div>
        <div class="val num">${bytes(used)}${budgetGb ? `<small>of ${fmt(budgetGb, budgetGb % 1 ? 1 : 0)} GB</small>` : ""}</div>
        ${budgetBytes > 0 ? `<div class="bar" style="margin-top:8px">${barSegs}</div>` : `<div class="foot">${list.length} conversation${list.length === 1 ? "" : "s"}</div>`}
      </div>
      <div class="metric">
        <div class="lbl">${unified ? "Active in memory" : "On GPU"}</div>
        <div class="val num">${fmt(onGpu)}</div>
        <div class="foot">${parkedParts.length ? `Parked: ${parkedParts.join(" · ")}` : (unified ? "Resident in unified memory" : "One per serving deployment")}</div>
      </div>
      <div class="metric">
        <div class="lbl">Prompt cache hits</div>
        <div class="val num ${hitPct == null ? "nil" : ""}">${hitPct == null ? "–" : `${hitPct}%`}</div>
        <div class="foot">${hitPct == null ? "No prompt reuse data yet" : `${compact(reused)} of ${compact(pTok)} tokens reused`}</div>
      </div>
      <div class="metric">
        <div class="lbl">Requests</div>
        <div class="val num">${fmt(totalReq)}</div>
        <div class="foot">${totalTokens ? `${compact(totalTokens)} tokens cached` : "Across all sessions"}</div>
      </div>`);
  }

  function renderFilters() {
    const list = allSessions();
    const counts = new Map();
    for (const s of list) counts.set(s.deployment, (counts.get(s.deployment) || 0) + 1);
    if (depFilter !== "all" && !counts.has(depFilter)) counts.set(depFilter, 0);
    const items = [{ value: "all", label: "All deployments", count: list.length }];
    for (const [dep, c] of counts) items.push({ value: dep, label: dep, count: c, mono: true });
    patchHtml($("#sSeg", root), seg(items, depFilter));
  }

  function renderTable() {
    const panel = $("#sPanel", root);
    if (loadErr && !data) {
      patchHtml(panel, errorState(loadErr, { title: "Could not load sessions" }));
      const rb = $("[data-retry]", panel); if (rb) rb.onclick = load;
      return;
    }
    if (!data) { patchHtml(panel, loadingState()); return; }
    const all = allSessions();
    let list = depFilter === "all" ? all : all.filter((s) => s.deployment === depFilter);
    if (query) list = list.filter((s) => [s.id, s.deployment, s.preview].join(" ").toLowerCase().includes(query));
    if (!all.length) {
      patchHtml(panel, emptyState({
        icon: "sessions",
        title: "No cached conversations",
        desc: "Conversations sent through the endpoint or playground keep their KV cache here while their deployment is running.",
        actions: `<a class="btn secondary" href="#/playground">${icon("chat")}Open playground</a>`,
      }));
      return;
    }
    if (!list.length) {
      patchHtml(panel, emptyState({ icon: "search", title: "No sessions match", desc: "Try another filter or search term.", sm: true }));
      return;
    }
    const html = `<table class="t"><thead><tr><th>Conversation</th><th>Deployment</th><th>State</th><th>Context</th><th class="r">KV cache</th><th class="r">Decode</th><th class="r">Prefill</th><th class="r">Requests</th><th class="r">Last active</th></tr></thead><tbody>${sessionRows(list, { withDep: true })}</tbody></table>`;
    patchHtml(panel, html);
    panel.querySelectorAll("tbody tr[data-id]").forEach((tr) => {
      const on = drawer.classList.contains("on") && tr.dataset.id === selId && (!selDep || tr.dataset.dep === selDep);
      tr.classList.toggle("sel", on);
    });
  }

  function renderDrawer(open) {
    const list = allSessions();
    const s = selId ? list.find((x) => x.id === selId && (!selDep || x.deployment === selDep)) : null;
    if (!open || !s) {
      drawer.classList.remove("on");
      return;
    }
    drawer.classList.add("on");
    const unified = isUnifiedHw();
    const totalUsed = Math.max(1, (data && data.budget_gb ? data.budget_gb * 1024 ** 3 : data && data.used_bytes ? data.used_bytes : s.kv_bytes || 1));
    const sharePct = Math.min(100, (100 * (s.kv_bytes || 0)) / totalUsed);
    const barCls = s.where === "gpu" ? "a" : s.where === "ssd" ? "o" : "b";
    const barColor = s.where === "gpu" ? "var(--accent)" : s.where === "ssd" ? "var(--warn)" : "var(--chart-2)";
    const html = `
      <div class="dh">
        <span class="mono" style="font-size:12.5px;color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.id)}</span>
        ${sessionBadge(s)}
        <span style="flex:1"></span>
        ${copyBtn(s.id, { sm: true, title: "Copy session ID" })}
        <button class="ibtn sm" id="sDrawerClose" aria-label="Close">${icon("x", "sm")}</button>
      </div>
      <div class="sec">
        <div class="quote">${esc(s.preview || "No preview text recorded for this conversation.")}</div>
        <div style="display:flex;align-items:center;gap:6px;margin-top:10px;color:var(--fg-3);font-size:12px">on <a class="mono link" href="${depHref(s.deployment)}">${esc(s.deployment)}</a></div>
      </div>
      <div class="sec">
        <div class="stat-grid">
          <div><div class="l">Context</div><div class="v num">${fmt(s.n_tokens || 0)}${s.ctx ? `<small>/ ${fmt(s.ctx)}</small>` : ""}</div></div>
          <div><div class="l">KV cache</div><div class="v num">${bytes(s.kv_bytes)}<small>${esc(whereShort(s.where, unified))}</small></div></div>
          <div><div class="l">Decode</div><div class="v num">${s.decode_tps ? `${fmt(s.decode_tps, 1)}<small>tok/s</small>` : "–"}</div></div>
          <div><div class="l">Prefill</div><div class="v num">${s.prefill_tps ? `${fmt(s.prefill_tps, 0)}<small>tok/s</small>` : "–"}</div></div>
          <div><div class="l">Requests</div><div class="v num">${fmt(s.requests || 0)}</div></div>
          <div><div class="l">Last active</div><div class="v">${esc(ago(s.last_active))}</div></div>
        </div>
      </div>
      <div class="sec">
        <h4>Memory</h4>
        <div class="bar" style="height:6px;border-radius:3px;gap:2px;margin:0"><i class="${barCls}" style="width:${Math.max(sharePct, s.kv_bytes ? 2 : 0).toFixed(2)}%;border-radius:2px${s.where === "ssd" ? ";background:var(--warn)" : ""}"></i></div>
        <div class="legend"><span><i style="background:${barColor}"></i>${esc(whereLabel(s.where, unified))} · ${bytes(s.kv_bytes)}</span>${data && data.budget_gb ? `<span>${fmt(sharePct, sharePct < 1 ? 1 : 0)}% of ${fmt(data.budget_gb, data.budget_gb % 1 ? 1 : 0)} GB budget</span>` : ""}</div>
      </div>
      <div class="sec" style="display:flex;gap:8px">
        <a class="btn primary" href="${href("playground", s.deployment)}">${icon("chat")}Open in playground</a>
        <button type="button" class="btn ghost danger" id="sDrawerEvict" title="Evict this session from cache">Evict</button>
      </div>`;
    patchHtml(drawer, html);
  }

  async function load() {
    if (!alive) return;
    try {
      data = await get("/api/sessions");
      loadErr = null;
    } catch (e) {
      loadErr = e;
    }
    if (!alive) return;
    renderMetrics();
    renderFilters();
    renderTable();
    if (selId) renderDrawer(true);
  }

  load();
  timer = setInterval(() => { if (!document.hidden) load(); }, 3000);

  return {
    update() {
      patchHtml($("#sBanner", root), serverDownBanner());
      if (data) renderMetrics();
    },
    route(r2) {
      const nextDep = (r2.q && r2.q.get("dep")) || "all";
      const nextId = (r2.q && r2.q.get("id")) || null;
      if (r2.q && r2.q.get("dep")) depFilter = nextDep;
      selId = nextId;
      selDep = (r2.q && r2.q.get("dep")) || null;
      renderFilters();
      renderTable();
      renderDrawer(!!selId);
      return true;
    },
    destroy() {
      alive = false;
      clearInterval(timer);
      document.removeEventListener("keydown", onKey);
    },
  };
}
