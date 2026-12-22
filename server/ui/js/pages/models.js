// Models library: Apple Silicon MLX catalog & local repos + CUDA catalog grouped by family -> model -> variants,
// fit checks (local & cluster), downloads, and add from folder.
import { get, post, del, enc } from "../api.js";
import { state } from "../store.js";
import { esc, fmt, gb, bytes, duration, icon, seg, switchEl, setSwitch, modal, patchHtml, emptyState, errorState, loadingState, toast, $ } from "../components.js";
import { depHref, href } from "../router.js";
import { frame, serverDownBanner } from "./shared.js";

function fitHtml(fit, prefix = "") {
  if (!fit) return `<span class="faint">–</span>`;
  const lvl = fit.level || (fit.fits ? "ok" : "bad");
  const cls = lvl === "ok" ? "" : lvl;
  const dot = lvl === "ok" ? "ok" : lvl === "tight" ? "warn" : "err";
  const txt = fit.reason || (lvl === "ok" ? "Fits" : lvl === "tight" ? "Tight fit" : "Too large");
  return `<span class="fit ${cls}"><span class="dot ${dot} flat"></span>${prefix ? `<span class="faint">${esc(prefix)}</span> ` : ""}${esc(txt)}</span>`;
}

function dlProgressHtml(dl) {
  const pct = dl.progress != null ? Math.round(dl.progress <= 1 && !dl.percent ? dl.progress * 100 : dl.progress)
    : (dl.total_bytes ? Math.round((100 * (dl.downloaded_bytes || dl.bytes || 0)) / dl.total_bytes) : (dl.percent != null ? Math.round(dl.percent) : 0));
  const clamped = Math.max(0, Math.min(100, pct));
  const speed = dl.speed_bps || dl.speed;
  const eta = dl.eta_s;
  const parts = [`${clamped}%`];
  if (speed) parts.push(`${bytes(speed)}/s`);
  if (eta != null && eta > 0) parts.push(`${duration(eta)} left`);
  return `<div style="width:180px">
    <div class="faint num" style="font-size:12px;line-height:16px">${esc(parts.join(" · "))}</div>
    <div class="bar" style="margin-top:5px"><i class="a" style="width:${clamped}%"></i></div>
  </div>`;
}

function isDownloading(dl) {
  if (!dl) return false;
  const st = dl.status || dl.state;
  return !!(st && !["done", "complete", "completed", "error", "failed", "cancelled"].includes(st));
}

function fmtAddonMem(mem, isUnified) {
  if (!mem) return "Optional";
  if (typeof mem === "string") return mem;
  const mb = (mem.main_fixed_mb || 0) + (mem.second_fixed_mb || 0);
  if (mb > 0) return `Optional · ~${gb(mb)} GB ${isUnified ? "unified" : "VRAM"}`;
  if (mem.ram_mb) return `Optional · ~${gb(mem.ram_mb)} GB RAM`;
  return "Optional";
}

function modelSubtitle(m, fam) {
  const parts = [];
  if (m.publisher || fam.publisher) parts.push(m.publisher || fam.publisher);
  if (m.params) parts.push(m.params);
  if (m.modalities && m.modalities.length) parts.push(m.modalities.join(" + "));
  return parts.join(" · ");
}

function deployHref(engine, modelRef, draftRef) {
  const qs = new URLSearchParams();
  qs.set("engine", engine);
  if (modelRef) qs.set("mlx_model", modelRef);
  if (draftRef) qs.set("mlx_draft", draftRef);
  return `${href("new")}?${qs.toString()}`;
}

export function mount(root) {
  let data = null, loadErr = null, ws = null;
  let platformView = null; // null -> auto ("mlx" on darwin, "all" elsewhere)
  let filter = "all", query = "";
  let timer = null, alive = true;

  root.innerHTML = frame({
    top: `<h1>Models</h1><span class="sp"></span><button type="button" class="btn secondary" id="libAddBtn">${icon("folder")}Add from folder</button>`,
    body: `<div class="page-head"><div>
        <p>Curated Apple Silicon MLX models, local Hugging Face caches, and catalog weights. Each model is checked against this machine (and your cluster, when connected) before you download it.</p>
      </div></div>
      <div id="libBanner"></div>
      <div class="panel lib-sum" id="libSum"></div>
      <div class="toolbar">
        <div id="libPlatformSeg"></div>
        <div id="libSeg"></div>
        <span class="sp"></span>
        <div class="input-group" style="width:240px;height:30px">${icon("search", "sm faint")}<input id="libQ" placeholder="Search models" aria-label="Search models"></div>
      </div>
      <div class="panel" id="libMlxPanel"></div>
      <div class="panel" id="libPanel">${loadingState()}</div>`,
  });

  function isUnified() {
    const hw = (data && data.hardware) || {};
    const ov = state.overview || {};
    const gpus = hw.gpus || ov.gpus || [];
    return !!(gpus[0] && gpus[0].unified) || (data && data.platform === "darwin");
  }

  function clusterOnlineCount() {
    const hw = (data && data.hardware) || {};
    const ov = state.overview || {};
    const cl = hw.cluster || ov.cluster;
    if (!cl) return 0;
    return Number(cl.online_count != null ? cl.online_count : (cl.online_nodes || 0));
  }

  function renderSummary() {
    const hw = (data && data.hardware) || {};
    const ov = state.overview || {};
    const gpus = hw.gpus || ov.gpus || [];
    const g0 = gpus[0] || {};
    const gpuTotMb = gpus.reduce((a, g) => a + (g.mem_total_mb || 0), 0);
    const gpuNames = gpus.map((g) => String(g.name || "GPU").replace(/^(NVIDIA )?(GeForce )?/i, "")).join(" + ");
    const ram = hw.ram || ov.ram || {};
    const modelsDir = hw.models_dir || (ws && ws.models_dir) || "Not set";
    const freeMb = hw.models_dir_free_mb != null ? hw.models_dir_free_mb : (ws ? ws.models_dir_free_mb : null);
    const hfCacheDir = hw.hf_cache_dir || "~/.cache/huggingface/hub";
    const hfFreeMb = hw.hf_cache_free_mb;
    const unified = isUnified();
    const cl = hw.cluster || ov.cluster;
    const clOnline = clusterOnlineCount();
    const sumEl = $("#libSum", root);

    if (unified) {
      const wiredMb = g0.wired_limit_mb || g0.mem_total_mb || gpuTotMb;
      const sysRamMb = g0.system_ram_mb || ram.total_mb;
      const cells = [];
      cells.push(`<div>
        <div class="l">Apple Silicon</div>
        <div class="v num" title="${esc(gpuNames || "Apple Silicon")}">${esc(gpuNames || "Apple Silicon")}${wiredMb ? ` <span class="faint" style="font-weight:400">· ${gb(wiredMb)} GB wired${sysRamMb ? ` / ${gb(sysRamMb, 0)} GB unified` : ""}</span>` : ""}</div>
      </div>`);
      if (cl && clOnline >= 2) {
        cells.push(`<div>
          <div class="l">Whizzfer Cluster</div>
          <div class="v num">${fmt(cl.pooled_wired_gb || 0, 1)} GB pooled <span class="faint" style="font-weight:400">(${clOnline} Macs${cl.rdma_ready ? " · RDMA" : ""})</span></div>
        </div>`);
      }
      cells.push(`<div>
        <div class="l">HF MLX cache</div>
        <div class="v"><span class="mono" style="font-size:12px" title="${esc(hfCacheDir)}">${esc(hfCacheDir)}</span>${hfFreeMb != null ? ` <span class="faint num" style="font-weight:400">· ${gb(hfFreeMb, hfFreeMb >= 102400 ? 0 : 1)} GB free</span>` : ""}</div>
      </div>`);
      cells.push(`<div>
        <div class="l">Models folder</div>
        <div class="v"><span class="mono" style="font-size:12px" title="${esc(modelsDir)}">${esc(modelsDir)}</span>${freeMb != null ? ` <span class="faint num" style="font-weight:400">· ${gb(freeMb, freeMb >= 102400 ? 0 : 1)} GB free</span>` : ""}</div>
      </div>`);
      sumEl.classList.toggle("cols-4", cells.length >= 4);
      patchHtml(sumEl, `${cells.join("")}<div style="padding:0 14px"><a class="btn ghost sm" href="#/settings/storage">Change</a></div>`);
    } else {
      sumEl.classList.remove("cols-4");
      patchHtml(sumEl, `
        <div><div class="l">GPU memory</div><div class="v num">${gpuTotMb ? `${gb(gpuTotMb)} GB` : "–"}${gpuNames ? ` <span class="faint" style="font-weight:400">· ${esc(gpuNames)}</span>` : ""}</div></div>
        <div><div class="l">System memory</div><div class="v num">${ram.total_mb ? `${gb(ram.total_mb)} GB` : "–"}</div></div>
        <div><div class="l">Models folder</div><div class="v"><span class="mono" style="font-size:12.5px" title="${esc(modelsDir)}">${esc(modelsDir)}</span>${freeMb != null ? ` <span class="faint num" style="font-weight:400">· ${gb(freeMb, freeMb >= 102400 ? 0 : 1)} GB free</span>` : ""}</div></div>
        <div style="padding:0 14px"><a class="btn ghost sm" href="#/settings/storage">Change</a></div>`);
    }
  }

  function countMlx() {
    const list = (data && data.mlx_models) || [];
    let total = list.length, inst = 0;
    for (const m of list) if (m.installed) inst++;
    return { total, inst, avail: Math.max(0, total - inst) };
  }

  function countCuda() {
    let total = 0, inst = 0;
    for (const f of (data && data.families) || []) {
      for (const m of f.models || []) {
        for (const v of m.variants || []) { total++; if (v.installed) inst++; }
      }
    }
    return { total, inst, avail: Math.max(0, total - inst) };
  }

  function renderToolbars() {
    if (!data) return;
    const mlxC = countMlx();
    const cudaC = countCuda();
    const isDarwin = data.platform === "darwin";
    const pv = platformView || (isDarwin ? "mlx" : "all");
    patchHtml($("#libPlatformSeg", root), seg([
      { value: "mlx", label: "Apple Silicon MLX", count: mlxC.total },
      { value: "cuda", label: isDarwin ? "CUDA / NVIDIA" : "CUDA", count: cudaC.total },
      { value: "all", label: "All" },
    ], pv, { attr: "data-pv" }));

    const counts = pv === "mlx"
      ? mlxC
      : pv === "cuda"
        ? cudaC
        : { total: mlxC.total + cudaC.total, inst: mlxC.inst + cudaC.inst, avail: mlxC.avail + cudaC.avail };

    patchHtml($("#libSeg", root), seg([
      { value: "all", label: "All", count: counts.total },
      { value: "installed", label: "Installed", count: counts.inst },
      { value: "available", label: "Available", count: counts.avail },
    ], filter));
  }

  function renderMlxPanel() {
    const el = $("#libMlxPanel", root);
    if (!el || !data) return;
    const pv = platformView || (data.platform === "darwin" ? "mlx" : "all");
    const show = pv === "mlx" || pv === "all";
    el.classList.toggle("hidden", !show);
    if (!show) return;

    const clOnline = clusterOnlineCount();
    const q = query;
    const allMlx = data.mlx_models || [];
    const list = allMlx.filter((m) => {
      const downloading = isDownloading(m.download);
      if (filter === "installed" && !m.installed && !downloading) return false;
      if (filter === "available" && m.installed) return false;
      if (!q) return true;
      return [m.label, m.name, m.repo_id, m.family, m.publisher, m.params, m.description, m.role, m.draft_model]
        .filter(Boolean).join(" ").toLowerCase().includes(q);
    });

    const rows = list.map((m) => {
      const downloading = isDownloading(m.download);
      const isDraft = m.role === "draft";
      const badges = [
        m.params ? `<span class="badge plain">${esc(m.params)}</span>` : "",
        m.bits ? `<span class="badge plain">${esc(m.bits)}-bit</span>` : "",
        m.is_vlm ? `<span class="badge accent">Vision</span>` : "",
        isDraft ? `<span class="badge plain">Draft model</span>` : "",
        m.installed && m.source === "hf_cache" ? `<span class="badge plain">HF cache</span>` : "",
        m.installed && m.source === "models_dir" ? `<span class="badge plain">Models folder</span>` : "",
      ].filter(Boolean).join(" ");
      const used = m.used_by || [];
      const sizeStr = m.size_bytes
        ? bytes(m.size_bytes)
        : (m.size_mb ? `${gb(m.size_mb)} GB` : "–");
      const fitCell = `${fitHtml(m.fit)}${clOnline >= 2 && m.fit_cluster ? `<div style="margin-top:3px">${fitHtml(m.fit_cluster, "Cluster:")}</div>` : ""}`;
      const dlErr = m.download && (m.download.status === "error" || m.download.state === "error" || m.download.state === "failed");
      const statusHtml = downloading
        ? dlProgressHtml(m.download)
        : dlErr
          ? `<span class="errc" title="${esc(m.download.error || "")}">Download failed</span>`
          : m.installed
            ? (used.length
              ? `<div class="used">${used.map((u) => `<a href="${depHref(u)}">${esc(u)}</a>`).join("")}</div>`
              : `<span class="faint">Installed</span>`)
            : `<span class="faint">Not installed</span>`;

      const targetRef = m.repo_id || m.path || m.key;
      let acts = "";
      if (downloading) {
        acts = `<button type="button" class="btn ghost sm" data-cancel-mlx="${esc(m.repo_id || m.key)}">${icon("x", "sm")}Cancel</button>`;
      } else if (m.installed) {
        const recCluster = m.recommended_engine === "mlx-cluster";
        const mlxCls = isDraft ? "secondary" : (recCluster ? "secondary" : "primary");
        const clCls = isDraft ? "secondary" : (recCluster ? "primary" : "secondary");
        acts = `<a class="btn ${mlxCls} sm" href="${deployHref("mlx", targetRef, m.draft_model)}">Deploy MLX</a>
          <a class="btn ${clCls} sm" href="${deployHref("mlx-cluster", targetRef, m.draft_model)}">Deploy Cluster</a>
          ${m.source === "models_dir" ? `<button type="button" class="ibtn sm" data-rm-mlx="${esc(m.key)}" title="Remove from list (keeps files on disk)">${icon("x", "sm")}</button>` : ""}`;
      } else {
        acts = `<button type="button" class="btn secondary sm" data-dl-mlx="${esc(m.repo_id || m.key)}">${icon("download", "sm")}${dlErr ? "Retry" : "Download"}</button>`;
      }

      const displayTitle = m.label || m.name || m.repo_id || m.key;
      const subBits = [];
      if (m.repo_id && m.repo_id !== displayTitle) subBits.push(`<span class="mono">${esc(m.repo_id)}</span>`);
      else if (m.path && !m.repo_id) subBits.push(`<span class="mono">${esc(m.path)}</span>`);
      if (m.draft_model) subBits.push(`Draft: <span class="mono">${esc(m.draft_model)}</span>`);
      else if (m.draft_for) subBits.push(`Draft for ${esc(Array.isArray(m.draft_for) ? m.draft_for.join(", ") : m.draft_for)}`);

      return `<tr>
        <td class="wrap" style="max-width:380px">
          <div style="display:flex;align-items:flex-start;gap:12px;min-width:0">
            <div class="mono-mark">${esc(String(displayTitle).slice(0, 1).toUpperCase())}</div>
            <div class="title-cell" style="gap:3px">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap"><span class="tt" style="max-width:none">${esc(displayTitle)}</span>${badges}</div>
              ${subBits.length ? `<span class="id" style="white-space:normal;overflow-wrap:anywhere">${subBits.join(" · ")}</span>` : ""}
            </div>
          </div>
        </td>
        <td class="r num">${esc(sizeStr)}</td>
        <td class="wrap" style="max-width:220px">${fitCell}</td>
        <td>${statusHtml}</td>
        <td class="r"><div style="display:flex;justify-content:flex-end;gap:4px">${acts}</div></td>
      </tr>`;
    }).join("");

    patchHtml(el, `
      <div class="panel-head">
        <h3>Apple Silicon MLX Models</h3>
        <span class="sub">Curated catalog, HF cache &amp; local folders</span>
        <span class="sp"></span>
        <a class="btn ghost sm" href="${href("new")}?engine=mlx">New MLX</a>
        <a class="btn ghost sm" href="${href("new")}?engine=mlx-cluster">New Cluster</a>
      </div>
      <div style="padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <div class="input-group" style="flex:1;min-width:260px">
          <input id="mlxRepoIn" class="mono" placeholder="mlx-community/Qwen3.5-9B-MLX-4bit" spellcheck="false" aria-label="Hugging Face MLX repo ID">
        </div>
        <button type="button" class="btn primary sm" id="mlxDlBtn">${icon("download", "sm")}Download HF repo</button>
      </div>
      ${rows
        ? `<div style="overflow-x:auto"><table class="t"><thead><tr><th>Model</th><th class="r">Size</th><th>On this machine</th><th>Status</th><th class="r"></th></tr></thead><tbody>${rows}</tbody></table></div>`
        : emptyState({
            icon: q ? "search" : "box",
            title: q ? "No MLX models match" : filter === "installed" ? "No MLX models installed yet" : "No MLX models available",
            desc: q ? "Try another name or clear your search." : "Download a curated model above, enter any Hugging Face MLX repo ID, or scan a local folder.",
            sm: true,
          })}`);
  }

  function hasActiveDownloads() {
    for (const m of (data && data.mlx_models) || []) {
      if (isDownloading(m.download)) return true;
    }
    for (const f of (data && data.families) || []) {
      for (const m of f.models || []) {
        for (const v of m.variants || []) if (isDownloading(v.download)) return true;
        for (const a of m.addons || []) if (isDownloading(a.download)) return true;
      }
    }
    return false;
  }

  function findEntry({ variantKey, addonId }) {
    for (const f of (data && data.families) || []) {
      for (const m of f.models || []) {
        for (const v of m.variants || []) if (variantKey && v.key === variantKey) return { kind: "variant", family: f, model: m, item: v };
        for (const a of m.addons || []) if (addonId && a.id === addonId) return { kind: "addon", family: f, model: m, item: a };
      }
    }
    return null;
  }

  function renderTable() {
    const panel = $("#libPanel", root);
    if (loadErr && !data) {
      panel.classList.remove("hidden");
      patchHtml(panel, errorState(loadErr, { title: "Could not load model library" }));
      const rb = $("[data-retry]", panel); if (rb) rb.onclick = load;
      return;
    }
    if (!data) {
      panel.classList.remove("hidden");
      patchHtml(panel, loadingState());
      return;
    }

    const pv = platformView || (data.platform === "darwin" ? "mlx" : "all");
    const showCuda = pv === "cuda" || pv === "all";
    panel.classList.toggle("hidden", !showCuda);
    if (!showCuda) return;

    const unified = isUnified();
    let rows = "";
    const q = query;
    for (const f of data.families || []) {
      let famRows = "";
      for (const m of f.models || []) {
        const matchModel = !q || [f.label, f.publisher, m.label, m.publisher, m.description, m.params].join(" ").toLowerCase().includes(q);
        const visVars = (m.variants || []).filter((v) => {
          if (filter === "installed" && !v.installed) return false;
          if (filter === "available" && v.installed) return false;
          return matchModel || [v.label, v.key, v.format, ...(v.engines || []).map((e) => e.label)].join(" ").toLowerCase().includes(q);
        });
        const visAddons = (m.addons || []).filter((a) => {
          if (filter === "installed" && !a.installed) return false;
          if (filter === "available" && a.installed) return false;
          return matchModel || [a.label, a.id].join(" ").toLowerCase().includes(q);
        });
        const totalSub = visVars.length + visAddons.length;
        if (!totalSub) continue;

        let idx = 0;
        for (const v of visVars) {
          const isFirst = idx === 0;
          const hasMore = totalSub > 1 && isFirst;
          const engLabel = ((v.engines || [])[0] && (v.engines[0].label || v.engines[0].id)) || "–";
          const engTitle = (v.engines || []).map((e) => e.label || e.id).join(", ");
          const downloading = isDownloading(v.download);
          let statusHtml = "", actHtml = "";
          if (downloading) {
            statusHtml = dlProgressHtml(v.download);
            actHtml = `<button type="button" class="btn ghost sm" data-cancel-var="${esc(v.key)}">${icon("x", "sm")}Cancel</button>`;
          } else if (v.installed) {
            const used = v.used_by || [];
            const warn = v.problems && v.problems.length ? ` <span class="badge warn" title="${esc(v.problems.join("\n"))}">${icon("alert", "sm")}Issue</span>` : "";
            statusHtml = (used.length
              ? `<div class="used">${used.map((u) => `<a href="${depHref(u)}">${esc(u)}</a>`).join("")}</div>`
              : `<span class="faint">Installed · not deployed</span>`) + warn;
            actHtml = `<a class="btn ${used.length ? "ghost" : "primary"} sm" href="${href("new")}?variant=${encodeURIComponent(v.key)}">Deploy</a>`;
          } else {
            const incompat = !!(v.fit && v.fit.platform_incompatible);
            const bad = incompat || (v.fit && v.fit.level === "bad");
            statusHtml = `<span class="faint">${incompat ? "NVIDIA CUDA only" : (v.download && (v.download.state === "error" || v.download.state === "failed") ? `<span class="errc" title="${esc(v.download.error || "")}">Download failed</span>` : "Not installed")}</span>`;
            actHtml = `<button type="button" class="btn secondary sm" data-dl-var="${esc(v.key)}"${bad ? ` disabled title="${esc((v.fit && v.fit.reason) || "Does not fit on this machine")}"` : ""}>${icon("download", "sm")}Download</button>`;
          }
          famRows += `<tr class="${isFirst ? (hasMore ? "has-variants" : "") : "variant"}">
            <td style="max-width:290px">${isFirst
              ? `<div style="display:flex;align-items:center;gap:12px;min-width:0"><div class="mono-mark">${esc(String(m.label || m.id).slice(0, 1).toUpperCase())}</div><div class="title-cell"><span class="tt" style="max-width:230px">${esc(m.label)}</span><span class="id" style="overflow:hidden;text-overflow:ellipsis;max-width:230px" title="${esc(modelSubtitle(m, f))}">${esc(modelSubtitle(m, f))}</span></div></div>`
              : `<div style="margin-left:15px;width:1px;height:44px;background:var(--line-strong)"></div>`}</td>
            <td class="muted" style="white-space:normal;max-width:140px">${esc(v.label || v.id)}</td>
            <td class="r num">${bytes(v.size_bytes)}</td>
            <td class="muted" style="white-space:normal;max-width:130px" title="${esc(engTitle)}">${esc(engLabel)}</td>
            <td class="wrap" style="max-width:200px">${fitHtml(v.fit)}</td>
            <td>${statusHtml}</td>
            <td class="r"><div style="display:flex;justify-content:flex-end;gap:4px">${actHtml}</div></td>
          </tr>`;
          idx++;
        }

        for (const a of visAddons) {
          const isFirst = idx === 0;
          const hasMore = totalSub > 1 && isFirst;
          const downloading = isDownloading(a.download);
          let statusHtml = "", actHtml = "";
          if (downloading) {
            statusHtml = dlProgressHtml(a.download);
            actHtml = `<button type="button" class="btn ghost sm" data-cancel-addon="${esc(a.id)}" data-model="${esc(m.id)}">${icon("x", "sm")}Cancel</button>`;
          } else if (a.installed) {
            statusHtml = `<span class="faint">Installed · add-on</span>`;
            actHtml = `<span class="faint" style="font-size:12px;padding-right:6px">Ready</span>`;
          } else {
            statusHtml = `<span class="faint">Not installed</span>`;
            actHtml = `<button type="button" class="btn secondary sm" data-dl-addon="${esc(a.id)}" data-model="${esc(m.id)}">${icon("download", "sm")}Download</button>`;
          }
          famRows += `<tr class="${isFirst ? (hasMore ? "has-variants" : "") : "variant"}">
            <td style="max-width:290px">${isFirst
              ? `<div style="display:flex;align-items:center;gap:12px;min-width:0"><div class="mono-mark">${icon("image", "sm")}</div><div class="title-cell"><span class="tt">${esc(m.label)}</span><span class="id">Add-on</span></div></div>`
              : `<div style="margin-left:15px;width:1px;height:44px;background:var(--line-strong)"></div>`}</td>
            <td class="muted" style="white-space:normal;max-width:160px">${esc(a.label || a.id)}</td>
            <td class="r num">${bytes(a.size_bytes)}</td>
            <td class="muted">–</td>
            <td class="wrap"><span class="fit"><span class="dot ok flat"></span>${esc(fmtAddonMem(a.memory, unified))}</span></td>
            <td>${statusHtml}</td>
            <td class="r"><div style="display:flex;justify-content:flex-end;gap:4px">${actHtml}</div></td>
          </tr>`;
          idx++;
        }
      }
      if (famRows) rows += `<tr class="group"><td colspan="7">${esc(f.label || f.id)} ${f.platform === "cuda" ? `<span class="badge plain" style="margin-left:6px">NVIDIA CUDA</span>` : ""}</td></tr>` + famRows;
    }

    if (!rows) {
      patchHtml(panel, emptyState({
        icon: "search",
        title: q ? "No CUDA models match" : filter === "installed" ? "No CUDA models installed" : "Nothing available",
        desc: q ? "Try another name or clear your search." : filter === "installed" ? "Download a model from the catalog or add one from a local folder." : "Every supported CUDA model is already installed.",
        sm: true,
      }));
      return;
    }
    patchHtml(panel, `<div class="panel-head"><h3>CUDA / NVIDIA Catalog</h3><span class="sub">Requires an NVIDIA GPU</span></div>
      <div style="overflow-x:auto"><table class="t"><thead><tr><th>Model</th><th>Variant</th><th class="r">Size</th><th>Engine</th><th>On this machine</th><th>Status</th><th class="r"></th></tr></thead><tbody>${rows}</tbody></table></div>`);
  }

  function renderAll() {
    renderSummary();
    renderToolbars();
    renderMlxPanel();
    renderTable();
  }

  // ---------------------------------------------------------------- download dialog
  async function openDownloadDialog({ variantKey, addonId, modelId }) {
    const found = findEntry({ variantKey, addonId });
    if (!found) return;
    if (!ws) { try { ws = await get("/api/workspace"); } catch (e) { ws = {}; } }
    const defaultDir = ((data && data.hardware && data.hardware.models_dir) || (ws && ws.models_dir) || "");
    const needTok = !(ws && ws.hf_token_set);
    const visAddon = found.kind === "variant"
      ? (found.model.addons || []).find((a) => !a.installed && /vision|mmproj/i.test(`${a.id} ${a.label}`))
      : null;
    let includeVision = !!visAddon, saveTok = false;
    const title = found.kind === "variant"
      ? `Download ${found.model.label} · ${found.item.label}`
      : `Download ${found.item.label}`;
    const pathHint = (data && data.platform === "win32") ? "F:\\LLM" : "~/Models";
    const dlg = modal({
      title,
      body: `<div style="display:flex;flex-direction:column;gap:14px">
        <div class="faint" style="font-size:12.5px">Size: <b class="num" style="color:var(--fg)">${bytes(found.item.size_bytes)}</b>${found.item.fit && found.item.fit.reason ? ` · ${esc(found.item.fit.reason)}` : ""}</div>
        <div class="field">
          <div class="fl"><span>Destination folder</span></div>
          <div class="input-group"><input id="dlDir" class="mono" value="${esc(defaultDir)}" placeholder="${esc(pathHint)}" spellcheck="false"></div>
          <div class="help">Leave as your models folder to keep downloads in one place.</div>
        </div>
        ${visAddon ? `<div style="display:flex;align-items:center;justify-content:space-between;gap:12px">
          <div><div style="font-weight:500;color:var(--fg)">Include vision encoder (${bytes(visAddon.size_bytes)})</div><div class="faint" style="font-size:12px">${esc(visAddon.label)}</div></div>
          ${switchEl(includeVision, `id="dlVis"`)}
        </div>` : ""}
        ${needTok ? `<div class="field">
          <div class="fl"><span>Hugging Face token <span class="faint" style="font-weight:400">(optional)</span></span></div>
          <div class="input-group"><input id="dlTok" type="password" class="mono" placeholder="hf_…" autocomplete="off" spellcheck="false"></div>
          <div class="help">Only needed for gated repositories.</div>
          <div style="display:flex;align-items:center;gap:8px;margin-top:4px">${switchEl(saveTok, `id="dlSaveTok"`)}<span style="font-size:12px">Save token in workspace settings</span></div>
        </div>` : ""}
      </div>`,
      footer: `<button type="button" class="btn ghost" data-no>Cancel</button><button type="button" class="btn primary" data-go>${icon("download", "sm")}Start download</button>`,
    });
    dlg.el.querySelector("#dlVis")?.addEventListener("click", (e) => { includeVision = !includeVision; setSwitch(e.currentTarget, includeVision); });
    dlg.el.querySelector("#dlSaveTok")?.addEventListener("click", (e) => { saveTok = !saveTok; setSwitch(e.currentTarget, saveTok); });
    dlg.el.querySelector("[data-no]").onclick = dlg.close;
    dlg.el.querySelector("[data-go]").onclick = async (e) => {
      const btn = e.currentTarget;
      const dest_dir = dlg.el.querySelector("#dlDir").value.trim() || undefined;
      const hf_token = dlg.el.querySelector("#dlTok")?.value.trim() || undefined;
      const payload = found.kind === "variant"
        ? { variant: variantKey, dest_dir, hf_token, save_token: hf_token ? saveTok : undefined, include_vision: visAddon ? includeVision : undefined }
        : { variant: null, addon: addonId, model_id: modelId || found.model.id, dest_dir, hf_token, save_token: hf_token ? saveTok : undefined };
      btn.classList.add("busy"); btn.disabled = true;
      try {
        await post("/api/models/download", payload);
        toast("Download started");
        dlg.close();
        if (hf_token && saveTok) ws = null;
        await load();
      } catch (err) {
        toast("Could not start download: " + err.message, "err");
        btn.classList.remove("busy"); btn.disabled = false;
      }
    };
  }

  // ---------------------------------------------------------------- add from folder dialog
  function openAddFolder() {
    const defDir = ((data && data.hardware && data.hardware.models_dir) || "");
    const folderHint = (data && data.platform === "win32") ? "F:\\LLM\\my-model" : "~/Models";
    const dlg = modal({
      title: "Add models from folder",
      body: `<div style="display:flex;flex-direction:column;gap:12px">
        <div style="font-size:12.5px">Scan a local directory for downloaded model weights, MLX safetensors, GGUF files, or tokenizers and register anything recognized.</div>
        <div class="field">
          <div class="fl"><span>Folder path</span></div>
          <div class="input-group"><input id="afDir" class="mono" value="${esc(defDir)}" placeholder="${esc(folderHint)}" spellcheck="false"></div>
        </div>
        <div id="afOut"></div>
      </div>`,
      footer: `<button type="button" class="btn ghost" data-no>Close</button><button type="button" class="btn primary" data-go>${icon("folder", "sm")}Scan and add</button>`,
    });
    const out = dlg.el.querySelector("#afOut");
    const inp = dlg.el.querySelector("#afDir");
    const run = async () => {
      const dir = inp.value.trim();
      if (!dir) { out.innerHTML = `<div class="help err">Enter a folder path.</div>`; return; }
      const btn = dlg.el.querySelector("[data-go]");
      btn.classList.add("busy"); btn.disabled = true;
      out.innerHTML = loadingState("Scanning folder…");
      try {
        const res = await post("/api/models/add-folder", { dir });
        const found = res.found || [];
        const reg = res.registered || [];
        let html = `<div class="banner${reg.length ? "" : " warn"}">${icon(reg.length ? "check" : "alert")}<span>${reg.length ? `Registered ${reg.length} item${reg.length === 1 ? "" : "s"}` : `No new models registered`}${found.length ? ` (${found.length} file${found.length === 1 ? "" : "s"} found)` : ""}.</span></div>`;
        const showList = reg.length ? reg : found;
        if (showList.length) {
          html += `<div class="panel" style="margin-top:8px;max-height:180px;overflow:auto"><div class="rowlist">${showList.map((x) => {
            const label = typeof x === "string" ? x : (x.label || x.key || x.path || JSON.stringify(x));
            return `<div class="ri" style="padding:8px 12px"><span class="mono" style="font-size:12px;overflow-wrap:anywhere">${esc(label)}</span></div>`;
          }).join("")}</div></div>`;
        }
        out.innerHTML = html;
        if (reg.length) load();
      } catch (e) {
        out.innerHTML = errorState(e, { title: "Scan failed", retry: false });
      } finally {
        btn.classList.remove("busy"); btn.disabled = false;
      }
    };
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
    dlg.el.querySelector("[data-no]").onclick = dlg.close;
    dlg.el.querySelector("[data-go]").onclick = run;
  }

  // ---------------------------------------------------------------- events
  $("#libAddBtn", root).addEventListener("click", openAddFolder);
  $("#libPlatformSeg", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-pv]");
    if (b) { platformView = b.dataset.pv; renderAll(); }
  });
  $("#libSeg", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (b) { filter = b.dataset.v; renderAll(); }
  });
  $("#libQ", root).addEventListener("input", (e) => { query = e.target.value.trim().toLowerCase(); renderMlxPanel(); renderTable(); });
  $("#libMlxPanel", root).addEventListener("click", async (e) => {
    const dlBtn = e.target.closest("#mlxDlBtn");
    if (dlBtn) {
      const inp = $("#mlxRepoIn", root);
      const repo_id = inp ? inp.value.trim() : "";
      if (!repo_id) { toast("Enter a Hugging Face repo ID (owner/repo)", "err"); return; }
      dlBtn.classList.add("busy"); dlBtn.disabled = true;
      try {
        await post("/api/models/download", { repo_id });
        toast(`Started downloading ${repo_id}`);
        if (inp) inp.value = "";
        await load();
      } catch (err) {
        toast("Download failed: " + err.message, "err");
      } finally {
        dlBtn.classList.remove("busy"); dlBtn.disabled = false;
      }
      return;
    }
    const dlRow = e.target.closest("[data-dl-mlx]");
    if (dlRow) {
      const repo_id = dlRow.dataset.dlMlx;
      dlRow.classList.add("busy"); dlRow.disabled = true;
      try {
        await post("/api/models/download", { repo_id });
        toast(`Started downloading ${repo_id}`);
        await load();
      } catch (err) {
        toast("Download failed: " + err.message, "err");
        dlRow.classList.remove("busy"); dlRow.disabled = false;
      }
      return;
    }
    const canMlx = e.target.closest("[data-cancel-mlx]");
    if (canMlx) {
      try { await post("/api/models/download/cancel", { repo_id: canMlx.dataset.cancelMlx }); toast("Download cancelled"); load(); }
      catch (err) { toast(err.message, "err"); }
      return;
    }
    const rmMlx = e.target.closest("[data-rm-mlx]");
    if (rmMlx) {
      try { await del(`/api/models/mlx/${enc(rmMlx.dataset.rmMlx)}`); toast("Removed from list"); load(); }
      catch (err) { toast(err.message, "err"); }
    }
  });
  $("#libMlxPanel", root).addEventListener("keydown", (e) => {
    if (e.target.id === "mlxRepoIn" && e.key === "Enter") {
      e.preventDefault();
      const b = $("#mlxDlBtn", root);
      if (b) b.click();
    }
  });
  $("#libPanel", root).addEventListener("click", async (e) => {
    const dlVar = e.target.closest("[data-dl-var]");
    if (dlVar && !dlVar.disabled) { openDownloadDialog({ variantKey: dlVar.dataset.dlVar }); return; }
    const dlAdd = e.target.closest("[data-dl-addon]");
    if (dlAdd) { openDownloadDialog({ addonId: dlAdd.dataset.dlAddon, modelId: dlAdd.dataset.model }); return; }
    const canVar = e.target.closest("[data-cancel-var]");
    if (canVar) {
      try { await post("/api/models/download/cancel", { variant: canVar.dataset.cancelVar }); toast("Download cancelled"); load(); }
      catch (err) { toast(err.message, "err"); }
      return;
    }
    const canAdd = e.target.closest("[data-cancel-addon]");
    if (canAdd) {
      try { await post("/api/models/download/cancel", { addon: canAdd.dataset.cancelAddon, model_id: canAdd.dataset.model }); toast("Download cancelled"); load(); }
      catch (err) { toast(err.message, "err"); }
    }
  });

  async function load() {
    clearTimeout(timer);
    if (!alive) return;
    try {
      const m = await get("/api/models");
      if (!alive) return;
      data = m; loadErr = null;
      if (platformView === null) platformView = m.platform === "darwin" ? "mlx" : "all";
    } catch (e) {
      if (!alive) return;
      loadErr = e;
    }
    renderAll();
    if (alive && hasActiveDownloads()) timer = setTimeout(() => { if (!document.hidden) load(); }, 1500);
  }

  get("/api/workspace").then((w) => { ws = w; if (alive) renderSummary(); }).catch(() => {});
  load();

  return {
    update() {
      patchHtml($("#libBanner", root), serverDownBanner());
      if (data) renderSummary();
    },
    reload: load,
    destroy() { alive = false; clearTimeout(timer); },
  };
}
