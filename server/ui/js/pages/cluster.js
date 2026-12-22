// Whizzfer Cluster: Apple Silicon distributed MLX fabric management (TB5 RDMA jaccl / Ring TCP),
// node pairing, resource sliders, macOS preflight & LaunchDaemon tuning, 2s link benchmark, and live shard/KV map.
import { get, post, del, enc } from "../api.js";
import { poke } from "../store.js";
import {
  esc, fmt, icon, copyBtn, rangeEl, syncRange, modal, confirmDialog,
  patchHtml, emptyState, errorState, loadingState, toast, $, debounce,
} from "../components.js";
import { depHref, href } from "../router.js";
import { frame, serverDownBanner } from "./shared.js";

function nodeIdOf(n) {
  return (n && (n.node_id || n.id)) || "";
}

function normalizePreflight(raw) {
  const list = Array.isArray(raw)
    ? raw
    : (raw && typeof raw === "object" ? (raw.items || raw.checks || raw.warnings || []) : []);
  return list.filter(Boolean).map((it) => {
    if (typeof it === "string") return { level: "warn", title: it, detail: "", fix_cmd: "" };
    const lvl = it.level || it.severity || (it.ok === false ? "warn" : "info");
    const title = it.title || it.name || it.message || "Preflight check";
    const detail = it.detail || (it.title && it.message ? it.message : "");
    const fix_cmd = it.fix_cmd || it.fix || "";
    return { level: lvl, title, detail, fix_cmd };
  });
}

function shortFp(fp) {
  const s = String(fp || "").replace(/^sha256:/i, "");
  return s.length > 16 ? `${s.slice(0, 8)}…${s.slice(-6)}` : s || "–";
}

function nodeWiredBudgetGb(n) {
  const hw = n.hardware || {};
  const ramGb = Number(hw.ram_gb || 0);
  const pct = Number(n.ram_pct != null ? n.ram_pct : 75);
  if (ramGb > 0) return (ramGb * pct) / 100;
  return Number(hw.wired_limit_gb || 0);
}

function nodeSsdBudgetGb(n) {
  const hw = n.hardware || {};
  const freeGb = Number(hw.ssd_free_gb || hw.ssd_total_gb || 0);
  const pct = Number(n.ssd_pct != null ? n.ssd_pct : 0);
  return freeGb > 0 ? (freeGb * pct) / 100 : 0;
}

function fabricSummary(data) {
  const nodes = (data && data.nodes) || [];
  const online = nodes.filter((n) => n.status === "online");
  const allRdma = online.length > 0 && online.every((n) => n.hardware && n.hardware.rdma_ready);
  const anyRdma = online.some((n) => n.hardware && n.hardware.rdma_ready);
  const hasJaccl = online.some((n) => n.measured_link && String(n.measured_link.backend || "").toLowerCase().includes("jaccl"));
  if (allRdma || hasJaccl) return { label: "TB5 RDMA · jaccl", tone: "accent", detail: "Zero-copy Thunderbolt RDMA" };
  if (anyRdma) return { label: "Mixed RDMA / Ring TCP", tone: "warn", detail: "Some nodes lack RDMA; falling back where needed" };
  return { label: "Ring TCP", tone: "plain", detail: "Ethernet / Thunderbolt IP / Tailscale" };
}

function hasVersionMismatch(node, clusterVer) {
  if (!clusterVer || typeof clusterVer !== "object" || !node) return false;
  const hw = node.hardware || {};
  const nv = (node.versions && typeof node.versions === "object" ? node.versions : null)
    || (node.version && typeof node.version === "object" ? node.version : {});
  const rev = hw.cluster_rev || nv.cluster_rev;
  const mlx = hw.mlx_version || nv.mlx_version;
  const mlxlm = hw.mlx_lm_version || nv.mlx_lm_version;
  if (clusterVer.cluster_rev && rev && rev !== clusterVer.cluster_rev) return true;
  if (clusterVer.mlx_version && mlx && mlx !== clusterVer.mlx_version) return true;
  if (clusterVer.mlx_lm_version && mlxlm && mlxlm !== clusterVer.mlx_lm_version) return true;
  return false;
}

export function mount(root) {
  let data = null, loadErr = null;
  let benchRunning = false;
  let busyNodes = new Set();
  let draftSliders = {}; // node_id -> { ram_pct, ssd_pct, cpu_threads }
  let timer = null, alive = true;

  root.innerHTML = frame({
    top: `<h1>Cluster</h1><span class="sp"></span>
      <button type="button" class="btn secondary" id="clBenchBtn">${icon("activity", "sm")}Run 2s Link Benchmark</button>
      <button type="button" class="btn primary" id="clAddBtn">${icon("plus", "sm")}Add Secondary Mac</button>
      <button type="button" class="ibtn" id="clRefBtn" title="Refresh cluster" aria-label="Refresh cluster">${icon("refresh", "sm")}</button>`,
    body: `<div class="page-head"><div>
        <p>Native Apple Silicon MLX clustering across Thunderbolt 5 RDMA (<span class="mono">jaccl</span>), Thunderbolt IP, LAN, and Tailscale. Tune per-node memory caps, inspect preflight checks, and monitor live shards.</p>
      </div></div>
      <div id="clBanner"></div>
      <div id="clSummary"></div>
      <div id="clPreflight"></div>
      <div id="clNodes">${loadingState("Loading Whizzfer Cluster…")}</div>
      <div id="clShards"></div>`,
  });

  const saveSlidersDebounced = debounce(async (nodeId, patch) => {
    try {
      await post(`/api/cluster/nodes/${enc(nodeId)}`, patch);
      delete draftSliders[nodeId];
      toast("Saved node resource limits");
      poke();
      load(true);
    } catch (e) {
      toast("Could not save limits: " + e.message, "err");
    }
  }, 450);

  function renderSummary() {
    const el = $("#clSummary", root);
    if (!data) { patchHtml(el, ""); return; }
    const nodes = data.nodes || [];
    const online = nodes.filter((n) => n.status === "online");
    const pooledGb = online.reduce((a, n) => a + nodeWiredBudgetGb(n), 0);
    const totalRamGb = online.reduce((a, n) => a + Number((n.hardware && n.hardware.ram_gb) || 0), 0);
    const fab = fabricSummary(data);
    const ver = data.version && typeof data.version === "object" ? data.version : {};
    const verLabel = typeof data.version === "string"
      ? data.version
      : (ver.mlx_version ? `mlx ${ver.mlx_version}` : (ver.whizzfer_version || "mlx"));
    const lastB = data.last_benchmark;
    const benchTxt = lastB && lastB.links && lastB.links.length
      ? `${lastB.links.length} link${lastB.links.length === 1 ? "" : "s"} measured`
      : "Not benchmarked yet";
    patchHtml(el, `<div class="panel cl-sum">
      <div>
        <div class="l">Pooled wired RAM budget</div>
        <div class="v num">${fmt(pooledGb, 1)} GB</div>
        <div class="sub num">of ${fmt(totalRamGb, 0)} GB unified across online Macs</div>
      </div>
      <div>
        <div class="l">Nodes online</div>
        <div class="v num">${online.length} <span class="faint" style="font-size:14px;font-weight:400">/ ${nodes.length}</span></div>
        <div class="sub">Control port <span class="mono">:${esc(data.control_port || 8094)}</span></div>
      </div>
      <div>
        <div class="l">Active fabric</div>
        <div class="v"><span class="badge ${fab.tone}">${esc(fab.label)}</span></div>
        <div class="sub">${esc(fab.detail)}</div>
      </div>
      <div>
        <div class="l">Cluster runtime</div>
        <div class="v mono" style="font-size:14px">${esc(verLabel)}${ver.cluster_rev ? ` <span class="badge plain mono">${esc(ver.cluster_rev)}</span>` : ""}</div>
        <div class="sub">${esc(benchTxt)}</div>
      </div>
    </div>`);
  }

  function renderPreflight() {
    const el = $("#clPreflight", root);
    if (!data) { patchHtml(el, ""); return; }
    const items = normalizePreflight(data.preflight);
    const nodes = data.nodes || [];
    const ver = data.version && typeof data.version === "object" ? data.version : {};
    const mismatched = nodes.filter((n) => n.role !== "primary" && hasVersionMismatch(n, ver));
    const primary = nodes.find((n) => n.role === "primary") || nodes[0];
    const recRamMb = primary ? Math.round(nodeWiredBudgetGb(primary) * 1024) : 0;
    const plistUrl = `/api/cluster/tuning.plist?ram_mb=${encodeURIComponent(recRamMb || 65536)}&disable_bridge0=1`;

    let html = "";
    if (items.length || mismatched.length) {
      html += `<div class="cl-preflight">`;
      for (const it of items) {
        const lvl = (it.level === "err" || it.level === "error") ? "err" : it.level === "warn" ? "warn" : "info";
        const dot = lvl === "err" ? "err" : lvl === "warn" ? "warn" : "live";
        html += `<div class="cl-pf-item ${lvl}">
          <span class="dot ${dot} flat" style="margin-top:6px"></span>
          <div class="cl-pf-body">
            <div class="cl-pf-title">${esc(it.title || "Preflight check")}</div>
            ${it.detail ? `<div class="cl-pf-detail">${esc(it.detail)}</div>` : ""}
            ${it.fix_cmd ? `<div class="cl-pf-cmd"><code>${esc(it.fix_cmd)}</code>${copyBtn(it.fix_cmd, { sm: true, label: "Copy", title: "Copy fix command" })}</div>` : ""}
          </div>
        </div>`;
      }
      for (const n of mismatched) {
        const nid = nodeIdOf(n);
        const hw = n.hardware || {};
        const busy = busyNodes.has(nid);
        html += `<div class="cl-pf-item warn">
          <span class="dot warn flat" style="margin-top:6px"></span>
          <div class="cl-pf-body">
            <div class="cl-pf-title">Version mismatch on <span class="mono">${esc(n.name || nid)}</span></div>
            <div class="cl-pf-detail">Worker reports rev <span class="mono">${esc(hw.cluster_rev || "?")}</span> (mlx ${esc(hw.mlx_version || "?")}, mlx-lm ${esc(hw.mlx_lm_version || "?")}); Primary is <span class="mono">${esc(ver.cluster_rev || "?")}</span> (mlx ${esc(ver.mlx_version || "?")}, mlx-lm ${esc(ver.mlx_lm_version || "?")}).</div>
          </div>
          <button type="button" class="btn secondary sm" data-update-node="${esc(nid)}"${busy ? " disabled" : ""}>${busy ? `<span class="spinner"></span>` : icon("refresh", "sm")}Push Update</button>
        </div>`;
      }
      html += `</div>`;
    }

    // Compact macOS reboot-safe LaunchDaemon tuning bar
    html += `<div class="panel" style="padding:12px 16px;display:flex;align-items:center;gap:12px;flex-wrap:wrap">
      <div style="flex:1;min-width:240px">
        <div style="font-weight:500;font-size:12.5px">macOS Reboot-Safe Cluster Tuning (<span class="mono">com.whizzfer.tuning.plist</span>)</div>
        <div class="faint" style="font-size:12px">Applies <span class="mono">iogpu.wired_limit_mb=${esc(recRamMb || 65536)}</span> and disables <span class="mono">bridge0</span> at boot so Thunderbolt RDMA stays optimal.</div>
      </div>
      <a class="btn secondary sm" href="${plistUrl}" download="com.whizzfer.tuning.plist">${icon("download", "sm")}Download tuning.plist</a>
    </div>`;

    patchHtml(el, html);
  }

  function renderNodes() {
    const el = $("#clNodes", root);
    if (loadErr && !data) {
      patchHtml(el, errorState(loadErr, { title: "Could not load cluster status" }));
      const rb = $("[data-retry]", el); if (rb) rb.onclick = () => load(false);
      return;
    }
    if (!data) { patchHtml(el, loadingState("Loading Whizzfer Cluster…")); return; }
    const nodes = data.nodes || [];
    if (!nodes.length) {
      patchHtml(el, `<div class="panel">${emptyState({
        icon: "cluster",
        title: "No cluster nodes registered yet",
        desc: "Add a Secondary Mac over Thunderbolt 5, LAN, or Tailscale to pool unified memory for distributed MLX inference.",
        actions: `<button type="button" class="btn primary" data-open-add>${icon("plus", "sm")}Add Secondary Mac</button>`,
      })}</div>`);
      return;
    }

    const ver = data.version && typeof data.version === "object" ? data.version : {};
    const cards = nodes.map((n) => {
      const nid = nodeIdOf(n);
      const hw = n.hardware || {};
      const link = n.measured_link || null;
      const draft = draftSliders[nid] || {};
      const ramPct = draft.ram_pct != null ? draft.ram_pct : (n.ram_pct != null ? n.ram_pct : 75);
      const ssdPct = draft.ssd_pct != null ? draft.ssd_pct : (n.ssd_pct != null ? n.ssd_pct : 0);
      const maxThreads = Math.max(1, Number(hw.cpu_cores || 16));
      const cpuThreads = Math.min(maxThreads, Math.max(1, draft.cpu_threads != null ? draft.cpu_threads : (n.cpu_threads != null ? n.cpu_threads : Math.max(1, Math.floor(maxThreads / 2)))));
      const ramGb = Number(hw.ram_gb || 0);
      const wiredCapGb = ramGb > 0 ? (ramGb * ramPct) / 100 : Number(hw.wired_limit_gb || 0);
      const wiredUsedGb = Number(hw.wired_used_gb || 0);
      const ssdTotalGb = Number(hw.ssd_total_gb || 0);
      const ssdFreeGb = Number(hw.ssd_free_gb || 0);
      const ssdCapGb = (ssdFreeGb || ssdTotalGb) * (ssdPct / 100);
      const isPrimary = n.role === "primary";
      const stDot = n.status === "online" ? "ok" : n.status === "pairing" ? "starting" : "err";
      const mismatch = !isPrimary && hasVersionMismatch(n, ver);
      const busy = busyNodes.has(nid);
      const tbStr = Array.isArray(hw.tb_ports)
        ? (hw.tb_ports.length ? hw.tb_ports.join(", ") : "None detected")
        : (hw.tb_ports != null ? String(hw.tb_ports) : "–");
      const rdmaBadge = hw.rdma_ready
        ? `<span class="badge accent">RDMA Ready</span>`
        : `<span class="badge plain">Ring TCP</span>`;
      const bridgeWarn = hw.bridge0_up ? `<span class="badge warn" title="bridge0 is up; disable for Thunderbolt RDMA">bridge0 up</span>` : "";
      const linkBw = link ? (link.bw_gbps != null ? link.bw_gbps : link.bandwidth_gbps) : null;
      const linkLat = link
        ? (link.latency_us != null ? `${fmt(link.latency_us, 0)} µs` : (link.latency_ms != null ? `${fmt(link.latency_ms, 2)} ms` : "–"))
        : "–";
      const linkTxt = link
        ? `${esc(link.backend || "link")} · ${linkLat} · ${linkBw != null ? `${fmt(linkBw, 1)} Gbps` : "–"}`
        : "Not measured";
      const nodePort = n.port || (isPrimary ? (data.control_port || 8094) : 8095);
      const tbIp = n.tb_ip || "";
      const lanIp = n.lan_ip || "";
      const fallbackHost = n.fallback_host || "";
      const activeHost = n.host || "127.0.0.1";
      const tbActive = !!(tbIp && activeHost === tbIp);
      const lanActive = !tbActive && !!(lanIp && activeHost === lanIp);
      let transportBadge = "";
      if (tbActive) {
        transportBadge = `<span class="badge ok" title="Direct Thunderbolt IP link active">Thunderbolt IP active</span>`;
      } else if (lanActive) {
        transportBadge = `<span class="badge plain" title="Connected over LAN">LAN active</span>`;
      } else if (tbIp && !isPrimary) {
        transportBadge = `<span class="badge warn" title="Thunderbolt IP configured (${esc(tbIp)}), currently using ${esc(activeHost)}">LAN fallback</span>`;
      }
      const routeParts = [];
      if (tbIp) routeParts.push(`TB: ${tbIp}`);
      if (lanIp) routeParts.push(`LAN: ${lanIp}`);
      if (fallbackHost && fallbackHost !== lanIp && fallbackHost !== tbIp) routeParts.push(`Fallback: ${fallbackHost}`);
      const latencyBadge = n.latency_ms != null
        ? `<span class="badge plain num">${fmt(n.latency_ms, n.latency_ms < 10 ? 1 : 0)} ms</span>`
        : "";
      const nv = (n.versions && typeof n.versions === "object" ? n.versions : null)
        || (n.version && typeof n.version === "object" ? n.version : {});
      const mlxVer = hw.mlx_version || nv.mlx_version || "–";
      const clRev = hw.cluster_rev || nv.cluster_rev || "–";

      return `<div class="panel cl-node" data-node="${esc(nid)}">
        <div class="cl-node-head">
          <span class="dot ${stDot} flat"></span>
          <div style="flex:1;min-width:0">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span style="font-weight:600;font-size:13.5px">${esc(n.name || nid)}</span>
              <span class="badge ${isPrimary ? "accent" : "plain"}">${isPrimary ? "Primary" : "Secondary"}</span>
              ${rdmaBadge}${transportBadge}${latencyBadge}${bridgeWarn}
            </div>
            <div class="faint mono" style="font-size:11.5px;margin-top:2px">${esc(activeHost)}:${esc(nodePort)}${routeParts.length ? ` · ${esc(routeParts.join(" · "))}` : ""} · fp ${esc(shortFp(n.cert_fp))}</div>
            ${n.error ? `<div class="errc" style="font-size:11.5px;margin-top:4px">${esc(n.error)}</div>` : ""}
          </div>
          <button type="button" class="btn ghost sm" data-toggle-role="${esc(nid)}" data-next-role="${isPrimary ? "secondary" : "primary"}" title="Toggle Primary / Secondary role">Set ${isPrimary ? "Secondary" : "Primary"}</button>
        </div>

        <div class="cl-node-body">
          <div class="cl-specs">
            <div><span class="k">Apple Silicon:</span> <span class="v">${esc(hw.chip || "Unknown")}</span></div>
            <div><span class="k">Memory BW:</span> <span class="v num">${hw.bw_gbps ? `${fmt(hw.bw_gbps, 0)} GB/s` : "–"}</span></div>
            <div><span class="k">Unified RAM:</span> <span class="v num">${ramGb ? `${fmt(wiredUsedGb, 1)} / ${fmt(wiredCapGb, 1)} GB (${fmt(ramGb, 0)} GB)` : "–"}</span></div>
            <div><span class="k">Thunderbolt:</span> <span class="v">${esc(tbStr)}</span></div>
            <div><span class="k">Measured Link:</span> <span class="v num">${linkTxt}</span></div>
            <div><span class="k">MLX / Rev:</span> <span class="v mono">${esc(mlxVer)} / ${esc(clRev)}</span></div>
          </div>

          <div style="height:1px;background:var(--line)"></div>

          <div class="cl-slider-row">
            <div class="cl-slider-top">
              <span class="k">RAM Cap (wired MLX budget)</span>
              <span class="v num" data-ram-out="${esc(nid)}">${ramPct}%${ramGb ? ` · ${fmt(wiredCapGb, 1)} GB` : ""}</span>
            </div>
            ${rangeEl(ramPct, 25, 90, 1, `data-slider="ram_pct" data-node="${esc(nid)}"`)}
            <div class="faint" style="font-size:11.5px;display:${ramPct > 75 ? "block" : "none"}" data-ram-hint="${esc(nid)}">
              <span class="warnc">Above 75% wired RAM:</span> requires macOS <span class="mono">sysctl iogpu.wired_limit_mb=${ramGb ? Math.round(wiredCapGb * 1024) : "..."}</span> (included in <span class="mono">tuning.plist</span>).
            </div>
          </div>

          <div class="cl-slider-row">
            <div class="cl-slider-top">
              <span class="k">SSD Spill / KV Parking Cap</span>
              <span class="v num" data-ssd-out="${esc(nid)}">${ssdPct}%${(ssdFreeGb || ssdTotalGb) ? ` · ${fmt(ssdCapGb, 0)} GB (${fmt(ssdFreeGb, 0)} GB free)` : ""}</span>
            </div>
            ${rangeEl(ssdPct, 0, 80, 5, `data-slider="ssd_pct" data-node="${esc(nid)}"`)}
          </div>

          <div class="cl-slider-row">
            <div class="cl-slider-top">
              <span class="k">CPU Threads</span>
              <span class="v num" data-cpu-out="${esc(nid)}">${cpuThreads} / ${maxThreads} cores</span>
            </div>
            ${rangeEl(cpuThreads, 1, maxThreads, 1, `data-slider="cpu_threads" data-node="${esc(nid)}"`)}
          </div>
        </div>

        <div class="cl-node-foot">
          <button type="button" class="btn secondary sm" data-probe-node="${esc(nid)}"${busy ? " disabled" : ""}>${busy ? `<span class="spinner"></span>` : icon("activity", "sm")}Probe</button>
          ${mismatch ? `<button type="button" class="btn secondary sm" data-update-node="${esc(nid)}"${busy ? " disabled" : ""}>${icon("refresh", "sm")}Update Worker</button>` : ""}
          <span class="sp" style="flex:1"></span>
          ${!isPrimary ? `<button type="button" class="btn ghost sm danger" data-rm-node="${esc(nid)}" data-node-name="${esc(n.name || nid)}">${icon("trash", "sm")}Remove</button>` : `<span class="faint" style="font-size:11.5px">Local Primary</span>`}
        </div>
      </div>`;
    }).join("");

    patchHtml(el, `<div class="cl-grid">${cards}</div>`);
  }

  function renderShards() {
    const el = $("#clShards", root);
    if (!data) { patchHtml(el, ""); return; }
    const shards = data.active_shards || [];
    const kv = data.kv_parking || {};
    const kvNodes = kv.nodes || kv.per_node || [];
    const kvList = Array.isArray(kvNodes)
      ? kvNodes
      : Object.entries(kvNodes).map(([node_id, info]) => Object.assign({ node_id }, info));

    const shardBody = shards.length
      ? shards.map((sh) => {
          const perNode = sh.per_node || sh.nodes || sh.ranks || [];
          const segs = perNode.map((pn, idx) => {
            const pId = nodeIdOf(pn);
            const splitLabel = pn.layers
              ? (Array.isArray(pn.layers) ? `[${pn.layers[0]}..${pn.layers[1]}]` : String(pn.layers))
              : (pn.layer_start != null && pn.layer_end != null
                  ? `[${pn.layer_start}..${pn.layer_end}]`
                  : (pn.tp_rank != null ? `TP ${pn.tp_rank + 1}/${perNode.length}` : (pn.split || pn.shard || `1/${perNode.length}`)));
            const flexW = Math.max(1, Number(pn.weight || pn.wired_gb || pn.ram_gb || 1));
            const wiredVal = pn.wired_gb != null ? pn.wired_gb : (pn.active_wired_gb != null ? pn.active_wired_gb : pn.ram_gb);
            return `<div class="cl-shard-seg${idx % 2 === 1 ? " alt" : ""}" style="flex:${flexW}" title="${esc(pn.name || pId)} · ${esc(splitLabel)} · ${wiredVal != null ? `${fmt(wiredVal, 1)} GB` : ""}">
              ${esc(pn.name || pId)} · ${esc(splitLabel)}
            </div>`;
          }).join("");
          const memRows = perNode.map((pn) => {
            const pId = nodeIdOf(pn);
            const used = Number(pn.wired_gb || pn.active_wired_gb || pn.ram_gb || 0);
            const cap = Math.max(0.1, Number(pn.wired_cap_gb || pn.cap_gb || pn.budget_gb || used || 1));
            const pct = Math.min(100, (100 * used) / cap);
            return `<div class="meter ${pct >= 95 ? "err" : pct >= 85 ? "warn" : ""}" style="min-width:180px;flex:1">
              <div class="row"><span>${esc(pn.name || pId)}</span><span class="num">${fmt(used, 1)} / ${fmt(cap, 1)} GB wired${pn.spill_gb ? ` · ${fmt(pn.spill_gb, 1)} GB SSD` : ""}</span></div>
              <div class="bar"><i class="a" style="width:${pct.toFixed(1)}%"></i></div>
            </div>`;
          }).join("");
          const isSpill = sh.memory_mode === "ssd_spill" || sh.memory_mode === "spill";
          return `<div class="ri" style="flex-direction:column;align-items:stretch;gap:10px">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <a href="${depHref(sh.deployment || sh.name || "")}" class="mono" style="font-weight:600;text-decoration:none">${esc(sh.deployment || sh.name || "cluster-deployment")}</a>
              <span class="badge accent">${esc(sh.parallelism || sh.mode || "PP")}</span>
              <span class="badge plain">${esc(sh.backend || "jaccl")}</span>
              ${isSpill ? `<span class="badge warn">SSD Spill</span>` : `<span class="badge plain">Peak RAM</span>`}
              <span class="sp" style="flex:1"></span>
              <span class="faint mono" style="font-size:12px">${esc(sh.model || "")}</span>
            </div>
            ${segs ? `<div class="cl-shard-bar">${segs}</div>` : ""}
            ${memRows ? `<div style="display:flex;gap:14px;flex-wrap:wrap">${memRows}</div>` : ""}
          </div>`;
        }).join("")
      : emptyState({
          icon: "sessions",
          title: "No active distributed shards",
          desc: "Start an MLX Cluster deployment to view live layer splits, tensor shards, and per-node wired memory usage.",
          actions: `<a class="btn primary sm" href="${href("new")}?engine=mlx-cluster">${icon("plus", "sm")}New Cluster Deployment</a>`,
          sm: true,
        });

    const kvTotalGb = kv.total_used_gb != null
      ? kv.total_used_gb
      : (kv.total_bytes != null ? kv.total_bytes / (1024 ** 3) : null);
    const kvBody = kvList.length
      ? `<div class="rowlist">${kvList.map((k) => {
          const used = Number(k.used_gb || (k.used_bytes ? k.used_bytes / (1024 ** 3) : 0));
          const cap = Math.max(0.1, Number(k.cap_gb || k.budget_gb || 1));
          const pct = Math.min(100, (100 * used) / cap);
          return `<div class="ri">
            <div class="grow">
              <div class="main-t">${esc(k.name || k.node_id || k.id || "Node")}</div>
              <div class="sub-t num">${k.sessions != null ? `${k.sessions} parked session${k.sessions === 1 ? "" : "s"} · ` : ""}${esc(k.path || "NVMe KV cache")}</div>
            </div>
            <div style="width:180px">
              <div class="row" style="display:flex;justify-content:space-between;font-size:12px"><span class="faint">Parked KV</span><span class="num">${fmt(used, 2)} / ${fmt(cap, 1)} GB</span></div>
              <div class="bar"><i class="b" style="width:${pct.toFixed(1)}%"></i></div>
            </div>
          </div>`;
        }).join("")}</div>`
      : `<div style="padding:14px 18px;font-size:12.5px;color:var(--fg-3)">${kvTotalGb != null ? `Total disk-parked KV cache: <b class="num" style="color:var(--fg)">${fmt(kvTotalGb, 2)} GB</b>.` : "No sessions currently parked to node SSDs."}</div>`;

    patchHtml(el, `<div class="two even">
      <div class="panel">
        <div class="panel-head lined"><h3>Live Shard Map</h3><span class="sub">Active PP / TP placement across nodes</span></div>
        <div class="rowlist">${shardBody}</div>
      </div>
      <div class="panel">
        <div class="panel-head lined"><h3>KV Cache Parking</h3><span class="sub">Per-node SSD parked sessions</span></div>
        ${kvBody}
      </div>
    </div>`);
  }

  // ---------------------------------------------------------------- Add Secondary Mac modal
  async function openAddSecondaryModal() {
    let tokData = null, tokErr = null;
    const dlg = modal({
      title: "Add Secondary Mac",
      wide: false,
      body: `<div id="clPairBody">${loadingState("Generating one-time pairing token…")}</div>`,
      footer: `<button type="button" class="btn ghost" data-no>Close</button>`,
    });
    dlg.el.querySelector("[data-no]").onclick = dlg.close;
    const box = dlg.el.querySelector("#clPairBody");

    function renderPairModal() {
      const installCmd = tokData ? (tokData.install_cmd || tokData.install_command || "") : "";
      const joinCmd = tokData ? (tokData.join_cmd || tokData.join_command || "") : "";
      const defaultWorkerPort = (data && data.worker_port) || 8095;
      const tokHtml = tokErr
        ? errorState(tokErr, { title: "Could not generate pairing token", retry: false })
        : tokData
          ? `<div class="callout">
              <div class="ct">${icon("key")}<span>One-time Pairing Token</span><span class="sp" style="flex:1"></span><span class="badge plain mono">${esc(tokData.token)}</span></div>
              <div class="cd">Run this single command on the Secondary Mac to install &amp; pair it with <span class="mono">${esc(tokData.primary_url || "")}</span>${tokData.expires_at ? ` (expires ${esc(new Date(tokData.expires_at * 1000).toLocaleTimeString())})` : ""}.</div>
              ${installCmd ? `<div class="keybox"><span class="mono" title="${esc(installCmd)}">${esc(installCmd)}</span>${copyBtn(installCmd, { sm: true, label: "Copy", title: "Copy one-command installer" })}</div>` : ""}
              ${joinCmd ? `<div class="faint" style="font-size:11.5px;margin-top:2px">Already have Whizzfer installed? Run:</div><div class="keybox"><span class="mono" title="${esc(joinCmd)}">${esc(joinCmd)}</span>${copyBtn(joinCmd, { sm: true, label: "Copy", title: "Copy join command" })}</div>` : ""}
            </div>`
          : loadingState("Generating pairing token…");

      box.innerHTML = `<div style="display:flex;flex-direction:column;gap:16px">
        ${tokHtml}
        <div style="border-top:1px solid var(--line);padding-top:14px;display:flex;flex-direction:column;gap:10px">
          <div style="font-weight:600;color:var(--fg)">Manual IP / Tailscale Pairing</div>
          <div class="faint" style="font-size:12px">If mDNS/Bonjour is unavailable across subnets or Tailscale, enter the Secondary Mac's IP or Tailscale MagicDNS hostname directly.</div>
          <div style="display:grid;grid-template-columns:1fr 100px;gap:8px">
            <div class="field"><div class="fl"><span>Host / IP</span></div><div class="input-group"><input id="clManHost" class="mono" placeholder="192.168.1.42 or mac-studio.tailnet.ts.net" spellcheck="false"></div></div>
            <div class="field"><div class="fl"><span>Port</span></div><div class="input-group"><input id="clManPort" type="number" class="num" value="${esc(defaultWorkerPort)}"></div></div>
          </div>
          <div class="field">
            <div class="fl"><span>Pairing token</span></div>
            <div class="input-group"><input id="clManTok" class="mono" value="${esc((tokData && tokData.token) || "")}" placeholder="One-time pairing token" spellcheck="false"></div>
          </div>
          <div style="display:flex;justify-content:flex-end;gap:8px">
            <button type="button" class="btn secondary sm" id="clRegenTok">${icon("refresh", "sm")}New token</button>
            <button type="button" class="btn primary sm" id="clManGo">${icon("plus", "sm")}Pair node</button>
          </div>
        </div>
      </div>`;
    }

    async function fetchToken() {
      tokErr = null;
      try { tokData = await post("/api/cluster/pair/token", {}); }
      catch (e) { tokErr = e; }
      renderPairModal();
    }

    box.addEventListener("click", async (e) => {
      if (e.target.closest("#clRegenTok")) { fetchToken(); return; }
      const goBtn = e.target.closest("#clManGo");
      if (goBtn) {
        const host = ($("#clManHost", box)?.value || "").trim();
        const port = parseInt($("#clManPort", box)?.value || "8095", 10) || 8095;
        const token = ($("#clManTok", box)?.value || "").trim();
        if (!host) { toast("Enter a host or IP address", "err"); return; }
        goBtn.classList.add("busy"); goBtn.disabled = true;
        try {
          await post("/api/cluster/pair/manual", { host, port, token });
          toast(`Paired ${host}:${port}`);
          dlg.close();
          poke();
          load(true);
        } catch (err) {
          toast("Pairing failed: " + err.message, "err");
        } finally {
          goBtn.classList.remove("busy"); goBtn.disabled = false;
        }
      }
    });

    fetchToken();
  }

  async function runBenchmark() {
    if (benchRunning) return;
    benchRunning = true;
    const btn = $("#clBenchBtn", root);
    if (btn) { btn.classList.add("busy"); btn.disabled = true; }
    try {
      const res = await post("/api/cluster/benchmark", {});
      const nLinks = (res.links || []).length;
      toast(`Link benchmark complete (${nLinks} link${nLinks === 1 ? "" : "s"} measured)`);
      await load(true);
    } catch (e) {
      toast("Benchmark failed: " + e.message, "err");
    } finally {
      benchRunning = false;
      if (btn) { btn.classList.remove("busy"); btn.disabled = false; }
    }
  }

  // ---------------------------------------------------------------- events
  $("#clAddBtn", root).addEventListener("click", openAddSecondaryModal);
  $("#clBenchBtn", root).addEventListener("click", runBenchmark);
  $("#clRefBtn", root).addEventListener("click", () => load(false));

  root.addEventListener("click", async (e) => {
    if (e.target.closest("[data-open-add]")) { openAddSecondaryModal(); return; }

    const toggleRole = e.target.closest("[data-toggle-role]");
    if (toggleRole) {
      const id = toggleRole.dataset.toggleRole;
      const role = toggleRole.dataset.nextRole;
      try {
        await post(`/api/cluster/nodes/${enc(id)}`, { role });
        toast(`Updated node role to ${role}`);
        poke();
        load(true);
      } catch (err) { toast("Could not change role: " + err.message, "err"); }
      return;
    }

    const probeBtn = e.target.closest("[data-probe-node]");
    if (probeBtn) {
      const id = probeBtn.dataset.probeNode;
      busyNodes.add(id); renderNodes();
      try {
        await post(`/api/cluster/nodes/${enc(id)}/probe`, {});
        toast("Node probed");
        await load(true);
      } catch (err) { toast("Probe failed: " + err.message, "err"); }
      finally { busyNodes.delete(id); renderNodes(); }
      return;
    }

    const updBtn = e.target.closest("[data-update-node]");
    if (updBtn) {
      const id = updBtn.dataset.updateNode;
      busyNodes.add(id); renderPreflight(); renderNodes();
      try {
        const res = await post(`/api/cluster/nodes/${enc(id)}/update`, {});
        toast(`Worker update: ${res.status || "started"}`);
        await load(true);
      } catch (err) { toast("Update failed: " + err.message, "err"); }
      finally { busyNodes.delete(id); renderPreflight(); renderNodes(); }
      return;
    }

    const rmBtn = e.target.closest("[data-rm-node]");
    if (rmBtn) {
      const id = rmBtn.dataset.rmNode, nm = rmBtn.dataset.nodeName || id;
      if (!(await confirmDialog({ title: `Remove “${nm}”?`, message: "This Mac will be removed from the cluster until paired again.", ok: "Remove", danger: true }))) return;
      try {
        await del(`/api/cluster/nodes/${enc(id)}`);
        toast(`Removed ${nm}`);
        poke();
        load(true);
      } catch (err) { toast("Could not remove node: " + err.message, "err"); }
    }
  });

  root.addEventListener("input", (e) => {
    const inp = e.target.closest("[data-slider]");
    if (!inp) return;
    syncRange(inp);
    const id = inp.dataset.node;
    const key = inp.dataset.slider;
    const val = Number(inp.value);
    const node = ((data && data.nodes) || []).find((n) => nodeIdOf(n) === id);
    const hw = (node && node.hardware) || {};
    draftSliders[id] = Object.assign({}, draftSliders[id] || {}, { [key]: val });
    if (key === "ram_pct") {
      const ramGb = Number(hw.ram_gb || 0);
      const out = $(`[data-ram-out="${CSS.escape(id)}"]`, root);
      if (out) out.textContent = `${val}%${ramGb ? ` · ${fmt((ramGb * val) / 100, 1)} GB` : ""}`;
      const hint = $(`[data-ram-hint="${CSS.escape(id)}"]`, root);
      if (hint) {
        hint.style.display = val > 75 ? "block" : "none";
        if (ramGb) hint.innerHTML = `<span class="warnc">Above 75% wired RAM:</span> requires macOS <span class="mono">sysctl iogpu.wired_limit_mb=${Math.round((ramGb * val / 100) * 1024)}</span> (included in <span class="mono">tuning.plist</span>).`;
      }
    } else if (key === "ssd_pct") {
      const freeGb = Number(hw.ssd_free_gb || hw.ssd_total_gb || 0);
      const out = $(`[data-ssd-out="${CSS.escape(id)}"]`, root);
      if (out) out.textContent = `${val}%${freeGb ? ` · ${fmt((freeGb * val) / 100, 0)} GB (${fmt(Number(hw.ssd_free_gb || 0), 0)} GB free)` : ""}`;
    } else if (key === "cpu_threads") {
      const maxT = Math.max(1, Number(hw.cpu_cores || 16));
      const out = $(`[data-cpu-out="${CSS.escape(id)}"]`, root);
      if (out) out.textContent = `${val} / ${maxT} cores`;
    }
    saveSlidersDebounced(id, { [key]: val });
  });

  async function load(silent) {
    clearTimeout(timer);
    if (!alive) return;
    try {
      const res = await get("/api/cluster");
      if (!alive) return;
      data = res;
      loadErr = null;
    } catch (e) {
      if (!alive) return;
      if (!silent || !data) loadErr = e;
    }
    renderSummary();
    renderPreflight();
    // Avoid clobbering active range drags while user is moving a slider
    if (!Object.keys(draftSliders).length) renderNodes();
    renderShards();
    if (alive) timer = setTimeout(() => { if (!document.hidden) load(true); }, 3000);
  }

  load(false);

  return {
    update() {
      patchHtml($("#clBanner", root), serverDownBanner());
    },
    reload: () => load(false),
    destroy() { alive = false; clearTimeout(timer); },
  };
}
