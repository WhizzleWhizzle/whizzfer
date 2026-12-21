// New deployment: pick installed model variant -> name & engine -> preset -> live /api/fit panel -> create.
import { get, post, ApiError, enc } from "../api.js";
import { state, schema as loadSchema, poke, servingNames } from "../store.js";
import { esc, gb, bytes, icon, depColor, shortGpu, emptyState, errorState, loadingState, confirmDialog, toast, patchHtml, $, $$, debounce } from "../components.js";
import { depHref, go } from "../router.js";
import { frame, gpuName, serverDownBanner } from "./shared.js";
import { presetsFor, presetCard } from "./settings-form.js";

const NAME_RE = /^[a-z0-9][a-z0-9._-]{0,47}$/;

function slugName(v) {
  const dd = v.default_deployment && typeof v.default_deployment === "object" ? v.default_deployment.name : v.default_deployment;
  const raw = String(dd || `${v.model_id}-${v.id || ""}`).toLowerCase();
  return raw.replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "deployment";
}

function uniqueName(base, existing) {
  const used = new Set(existing || []);
  if (!used.has(base)) return base;
  for (let i = 2; i < 100; i++) {
    const suf = "-" + i;
    const cand = base.slice(0, 48 - suf.length) + suf;
    if (!used.has(cand)) return cand;
  }
  return base;
}

function variantMeta(m, v) {
  const parts = [];
  if (v.size_bytes) parts.push(bytes(v.size_bytes));
  if (m.params) parts.push(String(m.params));
  if (v.format) parts.push(String(v.format));
  if (m.modalities && m.modalities.length) parts.push(m.modalities.join(" + "));
  else if (m.description) parts.push(String(m.description));
  return parts.join(" · ");
}

function pickEngine(variant, prefer) {
  const engines = (variant && variant.engines) || [];
  if (prefer && engines.some((e) => e.id === prefer && e.available !== false)) return prefer;
  const avail = engines.find((e) => e.available !== false);
  return (avail || engines[0] || {}).id || "";
}

function formatPlanWarning(w) {
  if (!w) return "";
  if (typeof w === "string") return w;
  const parts = [];
  if (w.message) parts.push(String(w.message));
  if (w.detail) parts.push(String(w.detail));
  if (!parts.length && w.title) parts.push(String(w.title));
  return parts.join(" — ") || "";
}

function normalizeMemMode(v) {
  return v === "ssd_spill" || v === "spill" ? "ssd_spill" : "peak_ram";
}

function nodeIdOf(n) {
  return (n && (n.node_id || n.id)) || "";
}

export function mount(root, r) {
  const fromName = r.q && r.q.get("from");
  const preVariant = r.q && r.q.get("variant");
  const preEngine = r.q && r.q.get("engine");
  const preModel = r.q && r.q.get("model");

  let models = null, sch = null, loadErr = null, srcDep = null;
  let installed = [], mlxModels = [], clusterData = null;
  let sourceMode = "catalog"; // "catalog" | "mlx" | "mlx-cluster"
  let selKey = null, engine = "", presetId = null, customSettings = null, gpus = "auto", autostart = false;
  let mlxModelRef = preModel || "", mlxDraftRef = "", mlxCtx = 32768, mlxKvBits = "none";
  let clusterModelRef = preModel || "", clusterMemMode = "peak_ram", clusterParallelism = "auto", clusterCtx = 32768, clusterKvBits = "none";
  let clusterNodeIds = new Set();
  let clusterPlan = null, clusterPlanErr = null, clusterPlanLoading = false, clusterPlanSeq = 0;
  let depName = "", nameDirty = false, submitting = false;
  let fit = null, fitErr = null, fitLoading = false, fitSeq = 0;

  root.innerHTML = frame({
    top: `<h1>New deployment</h1><span class="sp"></span><a class="ibtn" href="#/deployments" title="Close" aria-label="Close">${icon("x")}</a>`,
    body: `<div id="ndBanner"></div><div id="ndBody">${loadingState("Loading installed models…")}</div>`,
  });

  const body = $("#ndBody", root);
  const existingNames = () => ((state.overview && state.overview.deployments) || []).map((d) => d.name);
  const curVariant = () => installed.find((v) => v.key === selKey) || null;

  function nameIssue() {
    if (!depName) return "Enter a deployment name.";
    if (!NAME_RE.test(depName)) return "Use lowercase a–z, 0–9, dot, dash, or underscore (start with letter or digit, max 48 chars).";
    if (existingNames().includes(depName)) return `A deployment named “${depName}” already exists.`;
    return null;
  }

  function genericSlug(ref) {
    const tail = String(ref || "").trim().replace(/[\\/]+$/, "").split(/[\\/]/).pop() || "mlx-model";
    return tail.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "mlx-model";
  }

  function effectiveSettings() {
    if (sourceMode === "mlx") {
      return {
        mlx_model: mlxModelRef.trim(),
        mlx_draft_model: mlxDraftRef.trim(),
        mlx_ctx: Number(mlxCtx) || 32768,
        mlx_kv_bits: mlxKvBits || "none",
      };
    }
    if (sourceMode === "mlx-cluster") {
      return {
        mlx_model: clusterModelRef.trim(),
        cluster_memory_mode: normalizeMemMode(clusterMemMode),
        cluster_parallelism: clusterParallelism || "auto",
        mlx_ctx: Number(clusterCtx) || 32768,
        mlx_kv_bits: clusterKvBits || "none",
      };
    }
    const base = customSettings ? Object.assign({}, customSettings) : {};
    if (presetId && sch && sch.presets && sch.presets[presetId]) {
      return Object.assign(base, sch.presets[presetId].values || {});
    }
    return base;
  }

  function canSubmit() {
    if (submitting || nameIssue()) return false;
    if (sourceMode === "mlx") return !!mlxModelRef.trim();
    if (sourceMode === "mlx-cluster") return !!clusterModelRef.trim();
    return !!curVariant() && !!engine;
  }

  async function runClusterPlan() {
    if (sourceMode !== "mlx-cluster") return;
    const ref = clusterModelRef.trim();
    if (!ref) { clusterPlan = null; clusterPlanErr = null; clusterPlanLoading = false; renderFit(); return; }
    const my = ++clusterPlanSeq;
    clusterPlanLoading = true; clusterPlanErr = null;
    renderFit();
    try {
      const nodeIds = [...clusterNodeIds];
      const memMode = normalizeMemMode(clusterMemMode);
      const res = await post("/api/cluster/plan", {
        model_ref: ref,
        model: ref,
        memory_mode: memMode,
        parallelism: clusterParallelism || "auto",
        node_ids: nodeIds.length ? nodeIds : undefined,
        cluster_nodes: nodeIds.length ? nodeIds : undefined,
      });
      if (my !== clusterPlanSeq) return;
      clusterPlan = res; clusterPlanErr = null;
    } catch (e) {
      if (my !== clusterPlanSeq) return;
      clusterPlan = null; clusterPlanErr = e;
    } finally {
      if (my === clusterPlanSeq) { clusterPlanLoading = false; renderFit(); }
    }
  }
  const runClusterPlanSoon = debounce(runClusterPlan, 180);

  async function runFit() {
    const my = ++fitSeq;
    let payload = null;
    if (sourceMode === "mlx") {
      if (!mlxModelRef.trim()) { fit = null; fitErr = null; fitLoading = false; renderFit(); return; }
      payload = { model: mlxModelRef.trim(), variant: "mlx", engine: "mlx", settings: effectiveSettings(), gpus: "auto" };
    } else if (sourceMode === "mlx-cluster") {
      runClusterPlanSoon();
      if (!clusterModelRef.trim()) { fit = null; fitErr = null; fitLoading = false; renderFit(); return; }
      const nodeIds = [...clusterNodeIds];
      payload = {
        model: clusterModelRef.trim(),
        variant: "mlx-cluster",
        engine: "mlx-cluster",
        cluster_nodes: nodeIds.length ? nodeIds : "auto",
        parallelism: clusterParallelism || "auto",
        memory_mode: normalizeMemMode(clusterMemMode),
        settings: effectiveSettings(),
        gpus: "auto",
      };
    } else {
      const v = curVariant();
      if (!v) { fit = null; fitErr = null; fitLoading = false; renderFit(); return; }
      payload = { model: v.model_id, variant: v.id, engine: engine || undefined, preset: presetId || undefined, settings: effectiveSettings(), gpus: gpus || "auto" };
    }
    fitLoading = true; fitErr = null;
    renderFit();
    try {
      const res = await post("/api/fit", payload);
      if (my !== fitSeq) return;
      fit = res; fitErr = null;
    } catch (e) {
      if (my !== fitSeq) return;
      fit = null; fitErr = e;
    } finally {
      if (my === fitSeq) { fitLoading = false; renderFit(); }
    }
  }
  const runFitSoon = debounce(runFit, 120);

  async function loadAll() {
    loadErr = null;
    try {
      const [m, s, src, cl] = await Promise.all([
        get("/api/models"),
        loadSchema(),
        fromName ? get(`/api/deployments/${enc(fromName)}`).catch(() => null) : Promise.resolve(null),
        get("/api/cluster").catch(() => null),
      ]);
      models = m; sch = s; srcDep = src; clusterData = cl;
      mlxModels = (m && m.mlx_models) || [];
      clusterNodeIds = new Set(((cl && cl.nodes) || []).filter((n) => n.status === "online").map(nodeIdOf).filter(Boolean));
      if (!clusterNodeIds.size && cl && cl.nodes) {
        for (const n of cl.nodes) {
          const nid = nodeIdOf(n);
          if (nid) clusterNodeIds.add(nid);
        }
      }
      installed = [];
      for (const f of (m && m.families) || []) {
        for (const mod of f.models || []) {
          for (const v of mod.variants || []) {
            if (v.installed) {
              installed.push(Object.assign({}, v, {
                model_id: mod.id,
                model_label: mod.label,
                publisher: mod.publisher || f.publisher,
                params: mod.params,
                modalities: mod.modalities,
                description: mod.description,
              }));
            }
          }
        }
      }
      if (preEngine === "mlx" || preEngine === "mlx-cluster") {
        sourceMode = preEngine;
        engine = preEngine;
        if (preEngine === "mlx") {
          mlxModelRef = preModel || (mlxModels[0] ? (mlxModels[0].repo_id || mlxModels[0].path) : "");
          depName = uniqueName(genericSlug(mlxModelRef || "mlx-local"), existingNames());
        } else {
          clusterModelRef = preModel || (mlxModels[0] ? (mlxModels[0].repo_id || mlxModels[0].path) : "");
          depName = uniqueName(genericSlug(clusterModelRef || "mlx-cluster"), existingNames());
        }
      } else if (src && (src.engine === "mlx" || src.engine === "mlx-cluster")) {
        sourceMode = src.engine;
        engine = src.engine;
        depName = uniqueName(`${src.name}-copy`.slice(0, 48), existingNames());
        const sv = src.resolved || src.settings || {};
        if (src.engine === "mlx") {
          mlxModelRef = sv.mlx_model || src.model || "";
          mlxDraftRef = sv.mlx_draft_model || "";
          mlxCtx = sv.mlx_ctx || 32768;
          mlxKvBits = sv.mlx_kv_bits || "none";
        } else {
          clusterModelRef = sv.mlx_model || src.model || "";
          clusterMemMode = normalizeMemMode(sv.cluster_memory_mode || src.memory_mode || "peak_ram");
          clusterParallelism = sv.cluster_parallelism || src.parallelism || "auto";
          clusterCtx = sv.mlx_ctx || 32768;
          clusterKvBits = sv.mlx_kv_bits || "none";
          const srcNodes = Array.isArray(src.cluster_nodes) ? src.cluster_nodes : (Array.isArray(sv.cluster_nodes) ? sv.cluster_nodes : null);
          if (srcNodes && srcNodes.length) {
            clusterNodeIds = new Set(srcNodes);
          }
        }
      } else if (!installed.length || (m && m.platform === "darwin" && !preVariant)) {
        sourceMode = "mlx";
        engine = "mlx";
        if (!mlxModelRef && mlxModels[0]) mlxModelRef = mlxModels[0].repo_id || mlxModels[0].path;
        depName = uniqueName(genericSlug(mlxModelRef || "mlx-local"), existingNames());
      } else {
        sourceMode = "catalog";
        const srcKey = src ? (src.variant_key || `${src.model}/${src.variant}`) : null;
        const picked = (preVariant && installed.find((v) => v.key === preVariant))
          || (srcKey && installed.find((v) => v.key === srcKey))
          || installed[0];
        selKey = picked.key;
        engine = pickEngine(picked, src ? src.engine : null);
        const presets = presetsFor(sch, engine);
        if (src) {
          depName = uniqueName(`${src.name}-copy`.slice(0, 48), existingNames());
          gpus = src.gpus || "auto";
          autostart = !!src.autostart;
          customSettings = src.overrides
            ? Object.fromEntries(Object.entries(src.overrides).map(([k, o]) => [k, o && typeof o === "object" && "value" in o ? o.value : o]))
            : (src.settings ? Object.assign({}, src.settings) : null);
          presetId = src.preset && presets.some(([id]) => id === src.preset) ? src.preset : null;
          if (!presetId && (!customSettings || !Object.keys(customSettings).length) && presets.length) {
            presetId = presets[0][0];
          }
        } else {
          depName = uniqueName(slugName(picked), existingNames());
          presetId = presets.some(([id]) => id === "default") ? "default" : (presets[0] ? presets[0][0] : null);
        }
      }
      render();
      runFit();
    } catch (e) {
      loadErr = e;
      render();
    }
  }

  function render() {
    if (loadErr) {
      body.innerHTML = errorState(loadErr, { title: "Could not load models" });
      const rb = $("[data-retry]", body); if (rb) rb.onclick = () => { body.innerHTML = loadingState(); loadAll(); };
      return;
    }
    if (!models || !sch) { body.innerHTML = loadingState(); return; }
    const clNodes = (clusterData && clusterData.nodes) || [];
    const clOnline = clNodes.filter((n) => n.status === "online").length;
    const modeTabs = `<div class="seg" id="ndSourceSeg" style="margin-bottom:16px">
      <button type="button" data-src="mlx" class="${sourceMode === "mlx" ? "on" : ""}">Local MLX (macOS)</button>
      <button type="button" data-src="mlx-cluster" class="${sourceMode === "mlx-cluster" ? "on" : ""}">Whizzfer Cluster${clNodes.length ? ` (${clOnline}/${clNodes.length})` : ""}</button>
      <button type="button" data-src="catalog" class="${sourceMode === "catalog" ? "on" : ""}">CUDA Catalog${installed.length ? ` (${installed.length})` : ""}</button>
    </div>`;

    if (sourceMode === "catalog" && !installed.length) {
      body.innerHTML = `${modeTabs}${emptyState({
        icon: "box",
        title: "No CUDA catalog models installed",
        desc: "Switch to Local MLX or Whizzfer Cluster above for generic macOS MLX models, or browse the model library.",
        actions: `<a class="btn primary" href="#/models">${icon("box")}Browse models</a><a class="btn secondary" href="#/deployments">Back to deployments</a>`,
      })}`;
      return;
    }

    const issue = nameIssue();
    const copiedNote = srcDep ? `<div class="banner">${icon("copy")}<span>Duplicating settings from <span class="mono">${esc(srcDep.name)}</span>. Pick a new name to create it.</span></div>` : "";

    if (sourceMode === "mlx") {
      body.innerHTML = `${copiedNote}${modeTabs}<div class="nd">
        <div style="display:flex;flex-direction:column;gap:24px;min-width:0">
          <div>
            <div class="step-h"><span class="n">1</span><h3>MLX Model</h3><span style="flex:1"></span><a class="link" href="#/models">Download / Scan${icon("chev-right", "sm")}</a></div>
            <div class="panel" style="padding:16px 18px;display:flex;flex-direction:column;gap:14px">
              <div class="field">
                <div class="fl"><span>Hugging Face repo ID or local MLX folder</span></div>
                <div class="input-group"><input id="ndMlxModel" class="mono" value="${esc(mlxModelRef)}" placeholder="mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit or ~/Models/..." spellcheck="false"></div>
                <div class="help">Accepts any local MLX safetensors folder or Hugging Face repo ID directly (auto-detects VLM vs LLM).</div>
              </div>
              ${mlxModels.length ? `<div><div class="faint" style="font-size:12px;margin-bottom:6px">Installed / scanned MLX folders:</div>
                <div style="display:flex;flex-wrap:wrap;gap:6px">${mlxModels.map((m) => `<button type="button" class="btn ${mlxModelRef === (m.repo_id || m.path) || mlxModelRef === m.path ? "primary" : "secondary"} sm mono" data-pick-mlx="${esc(m.repo_id || m.path)}">${esc(m.repo_id || m.name)}${m.bits ? ` · ${m.bits}b` : ""}${m.size_bytes ? ` (${bytes(m.size_bytes)})` : ""}</button>`).join("")}</div></div>` : ""}
              <div class="field">
                <div class="fl"><span>Speculative draft model <span class="faint" style="font-weight:400">(optional)</span></span></div>
                <div class="input-group"><input id="ndMlxDraft" class="mono" value="${esc(mlxDraftRef)}" placeholder="Optional smaller MLX draft repo ID or folder" spellcheck="false"></div>
              </div>
            </div>
          </div>
          <div>
            <div class="step-h"><span class="n">2</span><h3>Name and options</h3></div>
            <div class="panel" style="padding:16px 18px;display:grid;grid-template-columns:1fr 1fr;gap:16px">
              <div class="field">
                <div class="fl"><span>Deployment name</span></div>
                <div class="input-group${issue ? " bad" : ""}" id="ndNameBox"><input id="ndName" class="mono" style="font-size:12.5px" value="${esc(depName)}" placeholder="muse-glimmer-mlx" spellcheck="false" autocomplete="off"></div>
                <div class="help${issue ? " err" : ""}" id="ndNameHelp">${issue ? esc(issue) : `Clients send this as <span class="mono">model</span>.`}</div>
              </div>
              <div class="field">
                <div class="fl"><span>Context length</span></div>
                <div class="input-group"><input id="ndMlxCtx" type="number" class="num" min="1024" max="262144" step="1024" value="${esc(mlxCtx)}"><span class="unit">tokens</span></div>
              </div>
              <div class="field">
                <div class="fl"><span>KV cache quantization</span></div>
                <select class="select" id="ndMlxKv">
                  <option value="none"${mlxKvBits === "none" ? " selected" : ""}>FP16 / BF16 (default)</option>
                  <option value="8"${mlxKvBits === "8" ? " selected" : ""}>8-bit KV cache</option>
                  <option value="4"${mlxKvBits === "4" ? " selected" : ""}>4-bit KV cache</option>
                </select>
              </div>
            </div>
          </div>
        </div>
        <div class="panel fit-panel" id="ndFit"></div>
      </div>`;
      renderFit();
      return;
    }

    if (sourceMode === "mlx-cluster") {
      const nodeCards = clNodes.length
        ? clNodes.map((n) => {
            const nid = nodeIdOf(n);
            const on = clusterNodeIds.has(nid);
            const hw = n.hardware || {};
            const ramGb = Number(hw.ram_gb || 0);
            const pct = Number(n.ram_pct != null ? n.ram_pct : 75);
            const capGb = ramGb > 0 ? ((ramGb * pct) / 100).toFixed(0) : (hw.wired_limit_gb || "–");
            return `<button type="button" class="cl-node-pick${on ? " on" : ""}" data-toggle-cl-node="${esc(nid)}">
              <span class="cbx${on ? " on" : ""}">${icon("check", "sm")}</span>
              <span class="dot ${n.status === "online" ? "ok" : "err"} flat"></span>
              <div style="flex:1;min-width:0">
                <div style="font-weight:500;font-size:12.5px">${esc(n.name || nid)} <span class="badge plain">${esc(n.role || "secondary")}</span></div>
                <div class="faint" style="font-size:11.5px">${esc(hw.chip || "Apple Silicon")} · ${esc(capGb)} GB wired cap${hw.rdma_ready ? " · TB5 RDMA" : " · Ring TCP"}</div>
              </div>
            </button>`;
          }).join("")
        : `<div class="banner warn">${icon("alert")}<span>No cluster nodes found yet. Pair Secondary Macs on the <a href="#/cluster" style="text-decoration:underline">Cluster</a> page.</span></div>`;

      body.innerHTML = `${copiedNote}${modeTabs}<div class="nd">
        <div style="display:flex;flex-direction:column;gap:24px;min-width:0">
          <div>
            <div class="step-h"><span class="n">1</span><h3>Whizzfer Cluster Model</h3><span style="flex:1"></span><a class="link" href="#/cluster">Manage Cluster${icon("chev-right", "sm")}</a></div>
            <div class="panel" style="padding:16px 18px;display:flex;flex-direction:column;gap:14px">
              <div class="field">
                <div class="fl"><span>Hugging Face MLX repo ID or local folder</span></div>
                <div class="input-group"><input id="ndClModel" class="mono" value="${esc(clusterModelRef)}" placeholder="mlx-community/DeepSeek-V3-4bit or ~/Models/..." spellcheck="false"></div>
                <div class="help">Distributed across selected Apple Silicon Macs via <span class="mono">mlx.distributed</span> (TB5 RDMA <span class="mono">jaccl</span> or Ring TCP).</div>
              </div>
              ${mlxModels.length ? `<div><div class="faint" style="font-size:12px;margin-bottom:6px">Installed / scanned MLX folders:</div>
                <div style="display:flex;flex-wrap:wrap;gap:6px">${mlxModels.map((m) => `<button type="button" class="btn ${clusterModelRef === (m.repo_id || m.path) || clusterModelRef === m.path ? "primary" : "secondary"} sm mono" data-pick-cl-mlx="${esc(m.repo_id || m.path)}">${esc(m.repo_id || m.name)}${m.bits ? ` · ${m.bits}b` : ""}${m.size_bytes ? ` (${bytes(m.size_bytes)})` : ""}</button>`).join("")}</div></div>` : ""}
            </div>
          </div>

          <div>
            <div class="step-h"><span class="n">2</span><h3>Memory Mode &amp; Parallelism</h3></div>
            <div class="panel" style="padding:16px 18px;display:flex;flex-direction:column;gap:14px">
              <div class="field">
                <div class="fl"><span>Memory Mode</span></div>
                <div class="seg" id="ndClMemMode">
                  <button type="button" data-cl-mem="peak_ram" class="${clusterMemMode === "peak_ram" ? "on" : ""}">Peak RAM/GPU Mode</button>
                  <button type="button" data-cl-mem="ssd_spill" class="${clusterMemMode === "ssd_spill" ? "on" : ""}">Opt-In SSD Spill Mode</button>
                </div>
                <div class="help">${clusterMemMode === "peak_ram"
                  ? "Keeps all model weights strictly inside pooled wired unified RAM for peak decode tok/s."
                  : "Allows overflow shards / cold experts to spill onto node NVMe SSDs when the model exceeds pooled RAM."}</div>
              </div>
              ${clusterMemMode === "ssd_spill" ? `<div class="banner warn">${icon("alert")}<span><b>Dense-spill performance warning:</b> Spilling dense transformer weights to NVMe SSD significantly reduces decode speed (often &lt;1–3 tok/s). Prefer Peak RAM/GPU Mode unless the model cannot fit in pooled wired memory.</span></div>` : ""}
              <div class="field">
                <div class="fl"><span>Parallelism Strategy</span></div>
                <div class="seg" id="ndClPar">
                  <button type="button" data-cl-par="auto" class="${clusterParallelism === "auto" ? "on" : ""}">Auto</button>
                  <button type="button" data-cl-par="tp" class="${clusterParallelism === "tp" ? "on" : ""}">Tensor Parallel (TP)</button>
                  <button type="button" data-cl-par="pp" class="${clusterParallelism === "pp" ? "on" : ""}">Asymmetric Pipeline (PP)</button>
                </div>
                <div class="help">Auto picks Tensor Parallel on homogeneous TB5 RDMA clusters and Asymmetric Pipeline on mixed RAM / Ring TCP Macs.</div>
              </div>
              <div class="field">
                <div class="fl"><span>Participating Nodes</span><span class="faint num">${clusterNodeIds.size} selected</span></div>
                <div style="display:flex;flex-direction:column;gap:6px">${nodeCards}</div>
              </div>
            </div>
          </div>

          <div>
            <div class="step-h"><span class="n">3</span><h3>Name and options</h3></div>
            <div class="panel" style="padding:16px 18px;display:grid;grid-template-columns:1fr 1fr;gap:16px">
              <div class="field">
                <div class="fl"><span>Deployment name</span></div>
                <div class="input-group${issue ? " bad" : ""}" id="ndNameBox"><input id="ndName" class="mono" style="font-size:12.5px" value="${esc(depName)}" placeholder="deepseek-cluster" spellcheck="false" autocomplete="off"></div>
                <div class="help${issue ? " err" : ""}" id="ndNameHelp">${issue ? esc(issue) : `Clients send this as <span class="mono">model</span>.`}</div>
              </div>
              <div class="field">
                <div class="fl"><span>Context length</span></div>
                <div class="input-group"><input id="ndClCtx" type="number" class="num" min="1024" max="262144" step="1024" value="${esc(clusterCtx)}"><span class="unit">tokens</span></div>
              </div>
              <div class="field">
                <div class="fl"><span>KV cache quantization</span></div>
                <select class="select" id="ndClKv">
                  <option value="none"${clusterKvBits === "none" ? " selected" : ""}>FP16 / BF16 (default)</option>
                  <option value="8"${clusterKvBits === "8" ? " selected" : ""}>8-bit KV cache</option>
                  <option value="4"${clusterKvBits === "4" ? " selected" : ""}>4-bit KV cache</option>
                </select>
              </div>
            </div>
          </div>
        </div>
        <div class="panel fit-panel" id="ndFit"></div>
      </div>`;
      renderFit();
      return;
    }

    const v = curVariant();
    const engines = (v && v.engines) || [];
    const presets = presetsFor(sch, engine);
    const engineDisabled = engines.length <= 1 || engines.every((e) => e.available === false);
    const curEng = engines.find((e) => e.id === engine);
    const engHelp = engines.length <= 1
      ? (curEng && curEng.reason ? curEng.reason : "The only engine that runs this model.")
      : "Picked from the model. Several engines can run it.";
    const curPresetObj = presetId && sch.presets ? sch.presets[presetId] : null;

    body.innerHTML = `${copiedNote}${modeTabs}<div class="nd">
      <div style="display:flex;flex-direction:column;gap:28px;min-width:0">
        <div>
          <div class="step-h"><span class="n">1</span><h3>Model</h3><span style="flex:1"></span><a class="link" href="#/models">Browse library${icon("chev-right", "sm")}</a></div>
          <div class="panel" id="pickModels">
            ${installed.map((x) => `<button type="button" class="pick${x.key === selKey ? " on" : ""}" data-key="${esc(x.key)}">
              <span class="radio"></span>
              <div class="mono-mark">${esc(String(x.model_label || x.model_id).slice(0, 1).toUpperCase())}</div>
              <div style="min-width:0"><div class="pt">${esc(x.model_label || x.model_id)} <span class="faint" style="font-weight:400">· ${esc(x.label || x.id)}</span></div><div class="pd">${esc(variantMeta(x, x))}</div></div>
              <span class="faint">Installed</span>
            </button>`).join("")}
          </div>
        </div>

        <div>
          <div class="step-h"><span class="n">2</span><h3>Name and engine</h3></div>
          <div class="panel" style="padding:16px 18px;display:grid;grid-template-columns:1fr 1fr;gap:16px">
            <div class="field">
              <div class="fl"><span>Name</span></div>
              <div class="input-group${issue ? " bad" : ""}" id="ndNameBox"><input id="ndName" class="mono" style="font-size:12.5px" value="${esc(depName)}" placeholder="my-model" spellcheck="false" autocomplete="off" aria-label="Deployment name"></div>
              <div class="help${issue ? " err" : ""}" id="ndNameHelp">${issue ? esc(issue) : `Clients send this as <span class="mono">model</span>.`}</div>
            </div>
            <div class="field">
              <div class="fl"><span>Engine</span></div>
              <select class="select" id="ndEngine" aria-label="Engine"${engineDisabled ? " disabled" : ""}>
                ${engines.map((e, i) => `<option value="${esc(e.id)}"${e.id === engine ? " selected" : ""}${e.available === false ? " disabled" : ""}>${esc(e.label || e.id)}${i === 0 && engines.length > 1 && e.available !== false ? " · recommended" : ""}${e.available === false && e.reason ? ` (${esc(e.reason)})` : ""}</option>`).join("") || `<option value="">No engine available</option>`}
              </select>
              <div class="help">${esc(engHelp)}</div>
            </div>
          </div>
        </div>

        <div>
          <div class="step-h"><span class="n">3</span><h3>Settings</h3><span style="flex:1"></span><span class="faint" style="font-size:12px">You can tune every engine setting after creating it.</span></div>
          ${presets.length
            ? `<div class="presets" id="ndPresets">${presets.map(([id, p]) => presetCard(id, p, id === presetId)).join("")}</div>`
            : `<div class="panel" style="padding:14px 18px;color:var(--fg-3)">This engine uses its default settings. You can adjust them after creation.</div>`}
          ${srcDep && !curPresetObj && customSettings && Object.keys(customSettings).length
            ? `<div class="help faint" style="margin-top:8px">Keeping ${Object.keys(customSettings).length} custom setting${Object.keys(customSettings).length === 1 ? "" : "s"} copied from <span class="mono">${esc(srcDep.name)}</span>. Selecting a preset replaces overlapping values.</div>`
            : ""}
        </div>
      </div>

      <div class="panel fit-panel" id="ndFit"></div>
    </div>`;

    renderFit();
  }

  function renderNameState() {
    const issue = nameIssue();
    const box = $("#ndNameBox", body), help = $("#ndNameHelp", body);
    if (box) box.classList.toggle("bad", !!issue);
    if (help) {
      help.className = "help" + (issue ? " err" : "");
      help.innerHTML = issue ? esc(issue) : `Clients send this as <span class="mono">model</span>.`;
    }
    const startBtn = $("[data-create='start']", body), createBtn = $("[data-create='create']", body);
    const bad = !canSubmit();
    if (startBtn) startBtn.disabled = bad;
    if (createBtn) createBtn.disabled = bad;
  }

  function renderFit() {
    const panel = $("#ndFit", body);
    if (!panel) return;
    const ov = state.overview || {};
    const names = servingNames();
    const gList = (fit && fit.free && fit.free.gpus && fit.free.gpus.length) ? fit.free.gpus : (ov.gpus || []);
    const needGpus = (fit && fit.need && fit.need.gpus) || [];
    const needMap = new Map(needGpus.map((g) => [g.index, g.mb || 0]));
    const ovGpuMap = new Map((ov.gpus || []).map((g) => [g.index, g]));
    const usedNames = new Set();

    let barsHtml = "";
    for (const fg of gList) {
      const og = ovGpuMap.get(fg.index) || {};
      const tot = fg.total_mb || og.mem_total_mb || 1;
      const allocs = (og.allocations || []).filter((a) => a.mb > 0);
      let allocSum = 0;
      const segs = allocs.map((a) => {
        allocSum += a.mb; usedNames.add(a.deployment);
        return `<i style="width:${Math.min(100, (100 * a.mb) / tot).toFixed(2)}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`;
      }).join("");
      const usedTotal = og.mem_used_mb != null ? og.mem_used_mb : Math.max(0, tot - (fg.mb || 0));
      const other = Math.max(0, usedTotal - allocSum);
      const freeMb = fg.mb != null ? fg.mb : Math.max(0, tot - usedTotal);
      const needMb = needMap.get(fg.index) || 0;
      const over = needMb > freeMb;
      const pctUsed = (100 * (allocSum + other)) / tot;
      const reqPct = Math.max(0, Math.min(100 - pctUsed, (100 * needMb) / tot));
      const label = fg.name ? shortGpu(fg.name) : gpuName(fg.index, ov);
      const rightTxt = needMb > 0
        ? `<span class="num" style="color:${over ? "var(--err)" : "var(--fg-3)"}">needs ${gb(needMb)} · ${gb(freeMb)} free</span>`
        : `<span class="faint num">${gb(freeMb)} free</span>`;
      barsHtml += `<div class="hw-item"${barsHtml ? "" : ' style="padding-top:0"'}>
        <div class="row"><span class="name">${esc(label)}</span>${rightTxt}</div>
        <div class="bar">${segs}${other > 0 ? `<i class="o" style="width:${Math.min(100, (100 * other) / tot).toFixed(2)}%"></i>` : ""}${needMb > 0 ? `<i class="req${over ? " bad" : ""}" style="${over ? "flex:1" : `width:${reqPct.toFixed(2)}%`}"></i>` : ""}<i class="free" style="flex:1"></i></div>
      </div>`;
    }

    const ramTotal = (fit && fit.free && fit.free.ram_total_mb) || (ov.ram && ov.ram.total_mb) || 0;
    if (ramTotal) {
      const ovRam = ov.ram || {};
      const ramAllocs = (ovRam.allocations || []).filter((a) => a.mb > 0);
      let ramAllocSum = 0;
      const rSegs = ramAllocs.map((a) => {
        ramAllocSum += a.mb; usedNames.add(a.deployment);
        return `<i style="width:${Math.min(100, (100 * a.mb) / ramTotal).toFixed(2)}%;background:${depColor(a.deployment, names)}" title="${esc(a.deployment)} · ${gb(a.mb)} GB"></i>`;
      }).join("");
      const ramFree = (fit && fit.free && fit.free.ram_mb != null) ? fit.free.ram_mb : (ovRam.free_mb || 0);
      const ramUsed = Math.max(0, ramTotal - ramFree);
      const ramOther = Math.max(0, ramUsed - ramAllocSum);
      const ramNeed = (fit && fit.need && fit.need.ram_mb) || 0;
      const over = ramNeed > ramFree;
      const pctUsed = (100 * (ramAllocSum + ramOther)) / ramTotal;
      const reqPct = Math.max(0, Math.min(100 - pctUsed, (100 * ramNeed) / ramTotal));
      barsHtml += `<div class="hw-item" style="padding-bottom:0">
        <div class="row"><span class="name">Memory</span><span class="num" style="color:${over ? "var(--err)" : "var(--fg-3)"}">${ramNeed > 0 ? `needs ${gb(ramNeed)} · ` : ""}${gb(ramFree)} free</span></div>
        <div class="bar">${rSegs}${ramOther > 0 ? `<i class="o" style="width:${Math.min(100, (100 * ramOther) / ramTotal).toFixed(2)}%"></i>` : ""}${ramNeed > 0 ? `<i class="req${over ? " bad" : ""}" style="${over ? "flex:1" : `width:${reqPct.toFixed(2)}%`}"></i>` : ""}<i class="free" style="flex:1"></i></div>
      </div>`;
    }

    const anyOver = !!(fit && (fit.level === "bad" || !fit.fits));
    const legend = `<div class="legend" style="margin-top:12px">
      ${[...usedNames].map((n) => `<span><i style="background:${depColor(n, names)}"></i><span class="mono">${esc(n)}</span></span>`).join("")}
      <span><i style="background:var(--fg-4)"></i>Other apps</span>
      <span><i class="req${anyOver ? " bad" : ""}"></i>This deployment</span>
    </div>`;

    const conflicts = (fit && fit.conflicts) || [];
    let clusterPlanHtml = "";
    if (sourceMode === "mlx-cluster") {
      if (clusterPlanLoading && !clusterPlan) {
        clusterPlanHtml = `<div class="sec"><div class="loading" style="padding:12px"><span class="spinner"></span>Computing cluster placement…</div></div>`;
      } else if (clusterPlanErr) {
        clusterPlanHtml = `<div class="sec"><div class="verdict bad">${icon("alert")}<div><div class="vt">Placement preview failed</div><div class="vd">${esc(clusterPlanErr.message)}</div></div></div></div>`;
      } else if (clusterPlan) {
        const perNode = clusterPlan.per_node || clusterPlan.ranks || [];
        const pooledGb = clusterPlan.pooled_wired_gb != null ? clusterPlan.pooled_wired_gb : clusterPlan.pooled_ram_gb;
        const warns = (clusterPlan.warnings || []).map(formatPlanWarning).filter(Boolean);
        const planMode = clusterPlan.mode || clusterPlan.parallelism || clusterParallelism;
        clusterPlanHtml = `<div class="sec" style="display:flex;flex-direction:column;gap:10px">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <span class="badge accent">${esc(clusterPlan.backend || "jaccl")}</span>
            <span class="badge plain">${esc(planMode)}</span>
            ${clusterPlan.split ? `<span class="badge plain mono">${esc(clusterPlan.split)}</span>` : ""}
            <span class="sp" style="flex:1"></span>
            <span class="faint num" style="font-size:12px">${pooledGb != null ? `${Number(pooledGb).toFixed(1)} GB pooled` : ""}</span>
          </div>
          ${perNode.length ? `<div style="display:flex;flex-direction:column;gap:6px">${perNode.map((pn) => {
            const splitStr = pn.layers
              ? (Array.isArray(pn.layers) ? `layers [${pn.layers[0]}..${pn.layers[1]}]` : String(pn.layers))
              : (pn.layer_start != null && pn.layer_end != null
                  ? `layers [${pn.layer_start}..${pn.layer_end}]`
                  : (pn.shard || pn.split || (pn.rank != null ? `rank ${pn.rank}` : "shard")));
            const wiredGb = pn.wired_gb != null ? pn.wired_gb : (pn.ram_gb != null ? pn.ram_gb : pn.budget_gb);
            const nodeLabel = pn.name || pn.node_id || pn.id || (pn.rank != null ? `Rank ${pn.rank}` : "Node");
            return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px;padding:6px 8px;border-radius:6px;background:var(--surface-2);border:1px solid var(--line)">
              <span style="font-weight:500">${esc(nodeLabel)}</span>
              <span class="mono faint">${esc(splitStr)}${wiredGb != null ? ` · ${Number(wiredGb).toFixed(1)} GB` : ""}${pn.spill_gb ? ` + ${Number(pn.spill_gb).toFixed(1)} GB SSD` : ""}</span>
            </div>`;
          }).join("")}</div>` : ""}
          ${warns.length ? `<div class="verdict"><svg class="i" style="color:var(--warn);margin-top:2px"><use href="#i-alert"/></svg><div><div class="vt">Cluster plan advisory</div><div class="vd">${warns.map((w) => esc(w)).join("<br>")}</div></div></div>` : ""}
        </div>`;
      }
    }

    let verdictHtml = "";
    if (fitLoading && !fit) {
      verdictHtml = `<div class="verdict" style="border-color:var(--line);background:var(--surface-2)"><span class="spinner" style="margin-top:2px"></span><div><div class="vt">Checking resources…</div><div class="vd">Estimating GPU and RAM usage for this configuration.</div></div></div>`;
    } else if (fitErr) {
      verdictHtml = `<div class="verdict bad">${icon("alert")}<div><div class="vt">Could not estimate fit</div><div class="vd">${esc(fitErr.message)}</div></div></div>`;
    } else if (fit) {
      const v = curVariant();
      const mLabel = sourceMode === "mlx" ? (mlxModelRef || "MLX model") : sourceMode === "mlx-cluster" ? (clusterModelRef || "Cluster model") : (v ? v.model_label : "This deployment");
      const warnList = (fit.warnings || []).filter(Boolean);
      if (fit.fits && warnList.length) {
        verdictHtml = `<div class="verdict"><svg class="i" style="color:var(--warn);margin-top:2px"><use href="#i-alert"/></svg><div><div class="vt">${fit.unified ? "Unified memory advisory" : "Advisory"}</div><div class="vd">${warnList.map((w) => esc(w)).join("<br>")}</div></div></div>`;
      } else if (fit.fits && fit.level === "tight") {
        verdictHtml = `<div class="verdict"><svg class="i" style="color:var(--warn);margin-top:2px"><use href="#i-alert"/></svg><div><div class="vt">Tight fit</div><div class="vd">${esc(fit.reason || `${mLabel} should fit, with little headroom left.`)}</div></div></div>`;
      } else if (fit.fits) {
        verdictHtml = `<div class="verdict ok"><svg class="i" style="color:var(--ok);margin-top:2px"><use href="#i-check"/></svg><div><div class="vt">Fits on this machine</div><div class="vd">${esc(fit.reason || `${mLabel} fits alongside what is running now.`)}</div></div></div>`;
      } else if (conflicts.length) {
        const cTxt = conflicts.map((c) => `<span class="mono">${esc(c)}</span>`).join(", ");
        verdictHtml = `<div class="verdict"><svg class="i" style="color:var(--warn);margin-top:2px"><use href="#i-alert"/></svg><div><div class="vt">Won't fit next to ${esc(conflicts.join(", "))}</div><div class="vd">${esc(fit.reason || `${mLabel} needs room currently held by running deployments.`)} Stop ${cTxt} to start it, or create it now and start it later.</div></div></div>`;
      } else {
        verdictHtml = `<div class="verdict bad"><svg class="i" style="color:var(--err);margin-top:2px"><use href="#i-alert"/></svg><div><div class="vt">May not fit</div><div class="vd">${esc(fit.reason || "Estimated memory exceeds what is currently free.")}</div></div></div>`;
      }
    }

    const disabled = !canSubmit();
    let btnsHtml = "";
    if (conflicts.length) {
      const cLabel = conflicts.length === 1 ? conflicts[0] : `${conflicts.length} deployments`;
      btnsHtml = `<button type="button" class="btn primary block" data-create="conflicts"${disabled ? " disabled" : ""}>${submitting ? `<span class="spinner"></span>` : ""}Stop ${esc(cLabel)} and start</button>
        <button type="button" class="btn secondary block" data-create="create"${disabled ? " disabled" : ""}>Create without starting</button>`;
    } else if (fit && !fit.fits && fit.level === "bad") {
      btnsHtml = `<button type="button" class="btn primary block" data-create="create"${disabled ? " disabled" : ""}>Create without starting</button>
        <button type="button" class="btn secondary block" data-create="start"${disabled ? " disabled" : ""}>Create and try starting</button>`;
    } else {
      btnsHtml = `<button type="button" class="btn primary block" data-create="start"${disabled ? " disabled" : ""}>${submitting ? `<span class="spinner"></span>` : ""}Create and start</button>
        <button type="button" class="btn secondary block" data-create="create"${disabled ? " disabled" : ""}>Create without starting</button>`;
    }

    const html = `<div class="panel-head"><h3>${sourceMode === "mlx-cluster" ? "Cluster Plan & Resources" : "Resources"}</h3><span class="sp"></span><span class="faint" style="font-size:12px">${fit && fit.estimate ? "Estimate · " : ""}If started now</span></div>
      ${clusterPlanHtml}
      <div class="sec">${barsHtml || `<div class="faint">No GPU information available.</div>`}${barsHtml ? legend : ""}</div>
      <div class="sec">${verdictHtml}</div>
      <div class="sec" style="display:flex;flex-direction:column;gap:8px">${btnsHtml}</div>`;
    patchHtml(panel, html);
  }

  async function submit(mode) {
    if (!canSubmit()) return;
    submitting = true;
    renderFit();
    let payload;
    if (sourceMode === "mlx") {
      payload = {
        name: depName,
        model: mlxModelRef.trim(),
        variant: "mlx",
        engine: "mlx",
        settings: effectiveSettings(),
        gpus: "auto",
        autostart,
        start: mode !== "create",
        stop_conflicts: mode === "conflicts",
      };
    } else if (sourceMode === "mlx-cluster") {
      const nodeIds = [...clusterNodeIds];
      payload = {
        name: depName,
        model: clusterModelRef.trim(),
        variant: "mlx-cluster",
        engine: "mlx-cluster",
        cluster_nodes: nodeIds.length ? nodeIds : "auto",
        parallelism: clusterParallelism || "auto",
        memory_mode: normalizeMemMode(clusterMemMode),
        settings: effectiveSettings(),
        gpus: "auto",
        autostart,
        start: mode !== "create",
        stop_conflicts: mode === "conflicts",
      };
    } else {
      const v = curVariant();
      payload = {
        name: depName,
        model: v.model_id,
        variant: v.id,
        engine,
        preset: presetId || undefined,
        settings: effectiveSettings(),
        gpus: gpus || "auto",
        autostart,
        start: mode !== "create",
        stop_conflicts: mode === "conflicts",
      };
    }
    try {
      const res = await post("/api/deployments", payload);
      const created = (res.deployment && res.deployment.name) || depName;
      poke();
      if (res.start_error) toast(`Created ${created}, but failed to start: ${res.start_error}`, "err");
      else if (mode === "create") toast(`Created ${created}`);
      else toast(`Created and starting ${created}`);
      go(depHref(created));
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && e.data && e.data.conflicts && e.data.conflicts.length && mode !== "conflicts") {
        submitting = false;
        renderFit();
        const c = e.data.conflicts;
        const ok = await confirmDialog({
          title: `${depName} won't fit next to ${c.join(", ")}`,
          message: `${esc((e.data.fit && e.data.fit.reason) || e.message)}<br><br>Stop <span class="mono">${c.map(esc).join(", ")}</span> and start <span class="mono">${esc(depName)}</span>?`,
          ok: `Stop ${c.length > 1 ? "them" : c[0]} and start`,
        });
        if (ok) return submit("conflicts");
        return;
      }
      toast(`Could not create deployment: ${e.message}`, "err");
    } finally {
      submitting = false;
      renderFit();
    }
  }

  body.addEventListener("click", (e) => {
    const srcBtn = e.target.closest("#ndSourceSeg [data-src]");
    if (srcBtn) {
      const nxt = srcBtn.dataset.src;
      if (nxt !== sourceMode) {
        sourceMode = nxt;
        if (nxt === "mlx" || nxt === "mlx-cluster") {
          engine = nxt;
          if (!nameDirty) depName = uniqueName(genericSlug(nxt === "mlx" ? (mlxModelRef || "mlx-local") : (clusterModelRef || "mlx-cluster")), existingNames());
        } else if (installed.length) {
          if (!selKey) selKey = installed[0].key;
          const v = curVariant();
          engine = pickEngine(v, null);
          if (!nameDirty && v) depName = uniqueName(slugName(v), existingNames());
        }
        render();
        runFit();
      }
      return;
    }
    const pickMlx = e.target.closest("[data-pick-mlx]");
    if (pickMlx) {
      mlxModelRef = pickMlx.dataset.pickMlx;
      if (!nameDirty) depName = uniqueName(genericSlug(mlxModelRef), existingNames());
      render();
      runFit();
      return;
    }
    const pickClMlx = e.target.closest("[data-pick-cl-mlx]");
    if (pickClMlx) {
      clusterModelRef = pickClMlx.dataset.pickClMlx;
      if (!nameDirty) depName = uniqueName(genericSlug(clusterModelRef), existingNames());
      render();
      runFit();
      return;
    }
    const clMemBtn = e.target.closest("[data-cl-mem]");
    if (clMemBtn) {
      clusterMemMode = clMemBtn.dataset.clMem;
      render();
      runFit();
      return;
    }
    const clParBtn = e.target.closest("[data-cl-par]");
    if (clParBtn) {
      clusterParallelism = clParBtn.dataset.clPar;
      render();
      runFit();
      return;
    }
    const togNode = e.target.closest("[data-toggle-cl-node]");
    if (togNode) {
      const nid = togNode.dataset.toggleClNode;
      if (clusterNodeIds.has(nid)) clusterNodeIds.delete(nid);
      else clusterNodeIds.add(nid);
      render();
      runFit();
      return;
    }
    const pick = e.target.closest("#pickModels .pick");
    if (pick) {
      const key = pick.dataset.key;
      if (key !== selKey) {
        selKey = key;
        const v = curVariant();
        engine = pickEngine(v, engine);
        const presets = presetsFor(sch, engine);
        if (!presets.some(([id]) => id === presetId)) presetId = presets[0] ? presets[0][0] : null;
        if (!nameDirty) depName = uniqueName(slugName(v), existingNames());
        customSettings = null;
        render();
        runFit();
      }
      return;
    }
    const pr = e.target.closest("#ndPresets [data-preset]");
    if (pr) {
      presetId = pr.dataset.preset;
      $$("#ndPresets .preset", body).forEach((b) => {
        const on = b.dataset.preset === presetId;
        b.classList.toggle("on", on);
        const p = sch.presets[b.dataset.preset];
        const pt = $(".pt", b);
        if (pt && p) pt.innerHTML = `${esc(p.label.replace(/\s*\(.*\)$/, ""))}${on ? `<span style="color:var(--accent)">${icon("check", "sm")}</span>` : ""}`;
      });
      runFitSoon();
      return;
    }
    const act = e.target.closest("[data-create]");
    if (act && !act.disabled) submit(act.dataset.create);
  });

  body.addEventListener("input", (e) => {
    if (e.target.id === "ndName") {
      depName = e.target.value.trim();
      nameDirty = true;
      renderNameState();
    } else if (e.target.id === "ndMlxModel") {
      mlxModelRef = e.target.value;
      if (!nameDirty && mlxModelRef.trim()) {
        depName = uniqueName(genericSlug(mlxModelRef), existingNames());
        const ninp = $("#ndName", body); if (ninp) ninp.value = depName;
      }
      renderNameState();
      runFitSoon();
    } else if (e.target.id === "ndMlxDraft") {
      mlxDraftRef = e.target.value;
      runFitSoon();
    } else if (e.target.id === "ndMlxCtx") {
      mlxCtx = Number(e.target.value) || 32768;
      runFitSoon();
    } else if (e.target.id === "ndClModel") {
      clusterModelRef = e.target.value;
      if (!nameDirty && clusterModelRef.trim()) {
        depName = uniqueName(genericSlug(clusterModelRef), existingNames());
        const ninp = $("#ndName", body); if (ninp) ninp.value = depName;
      }
      renderNameState();
      runFitSoon();
    } else if (e.target.id === "ndClCtx") {
      clusterCtx = Number(e.target.value) || 32768;
      runFitSoon();
    }
  });

  body.addEventListener("change", (e) => {
    if (e.target.id === "ndEngine") {
      engine = e.target.value;
      const presets = presetsFor(sch, engine);
      if (!presets.some(([id]) => id === presetId)) presetId = presets[0] ? presets[0][0] : null;
      render();
      runFit();
    } else if (e.target.id === "ndMlxKv") {
      mlxKvBits = e.target.value;
      runFitSoon();
    } else if (e.target.id === "ndClKv") {
      clusterKvBits = e.target.value;
      runFitSoon();
    }
  });

  loadAll();

  return {
    update() {
      patchHtml($("#ndBanner", root), serverDownBanner());
      if (models && sch) { renderNameState(); renderFit(); }
    },
    destroy() { fitSeq++; clusterPlanSeq++; },
  };
}
