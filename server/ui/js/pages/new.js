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

export function mount(root, r) {
  const fromName = r.q && r.q.get("from");
  const preVariant = r.q && r.q.get("variant");
  const preEngine = r.q && r.q.get("engine");
  const preModel = r.q && r.q.get("model");

  let models = null, sch = null, loadErr = null, srcDep = null;
  let installed = [], mlxModels = [];
  let sourceMode = "catalog"; // "catalog" | "mlx" | "exo"
  let selKey = null, engine = "", presetId = null, customSettings = null, gpus = "auto", autostart = false;
  let mlxModelRef = preModel || "", mlxDraftRef = "", mlxCtx = 32768, mlxKvBits = "none";
  let exoUrl = "http://127.0.0.1:52415", exoModelRef = preModel || "", exoSharding = "auto", exoCtx = 32768;
  let exoProbe = null, exoProbing = false;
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
    if (sourceMode === "exo") {
      return {
        exo_url: exoUrl.trim() || "http://127.0.0.1:52415",
        exo_model: exoModelRef.trim(),
        exo_sharding: exoSharding || "auto",
        exo_ctx: Number(exoCtx) || 32768,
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
    if (sourceMode === "exo") return !!exoModelRef.trim() && !!exoUrl.trim();
    return !!curVariant() && !!engine;
  }

  async function probeExo() {
    exoProbing = true;
    renderExoProbeBox();
    try {
      exoProbe = await post("/api/exo/probe", { url: exoUrl.trim() || "http://127.0.0.1:52415" });
    } catch (e) {
      exoProbe = { reachable: false, error: e.message, nodes: [], models: [] };
    } finally {
      exoProbing = false;
      renderExoProbeBox();
      runFitSoon();
    }
  }

  function renderExoProbeBox() {
    const box = $("#exoProbeOut", body);
    if (!box) return;
    if (exoProbing) { patchHtml(box, `<div class="faint" style="font-size:12px">Probing exo cluster…</div>`); return; }
    if (!exoProbe) { patchHtml(box, ""); return; }
    if (!exoProbe.reachable) {
      patchHtml(box, `<div class="banner warn" style="margin-top:8px">${icon("alert")}<span>Not reachable at <span class="mono">${esc(exoProbe.url || exoUrl)}</span>: ${esc(exoProbe.error || "offline")}</span></div>`);
      return;
    }
    const nodesTxt = (exoProbe.nodes || []).map((n) => `${n.name} (${gb(n.memory_mb || 0, 0)} GB)`).join(", ") || `${exoProbe.node_count || 0} node(s)`;
    const modelBtns = (exoProbe.models || []).slice(0, 12).map((mid) => `<button type="button" class="btn ghost sm mono" data-pick-exo-model="${esc(mid)}">${esc(mid)}</button>`).join("");
    patchHtml(box, `<div class="banner" style="margin-top:8px;flex-direction:column;align-items:flex-start;gap:6px">
      <div><b>exo cluster online</b> · ${esc(nodesTxt)} · ${gb(exoProbe.total_memory_mb || 0)} GB total</div>
      ${modelBtns ? `<div style="display:flex;flex-wrap:wrap;gap:4px">${modelBtns}</div>` : ""}
    </div>`);
  }

  async function runFit() {
    const my = ++fitSeq;
    let payload = null;
    if (sourceMode === "mlx") {
      if (!mlxModelRef.trim()) { fit = null; fitErr = null; fitLoading = false; renderFit(); return; }
      payload = { model: mlxModelRef.trim(), variant: "mlx", engine: "mlx", settings: effectiveSettings(), gpus: "auto" };
    } else if (sourceMode === "exo") {
      payload = { model: exoModelRef.trim() || "exo-custom", variant: "exo", engine: "exo", settings: effectiveSettings(), gpus: "auto" };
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
      const [m, s, src] = await Promise.all([
        get("/api/models"),
        loadSchema(),
        fromName ? get(`/api/deployments/${enc(fromName)}`).catch(() => null) : Promise.resolve(null),
      ]);
      models = m; sch = s; srcDep = src;
      mlxModels = (m && m.mlx_models) || [];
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
      if (preEngine === "mlx" || preEngine === "exo") {
        sourceMode = preEngine;
        engine = preEngine;
        if (preEngine === "mlx") {
          mlxModelRef = preModel || (mlxModels[0] ? (mlxModels[0].repo_id || mlxModels[0].path) : "");
          depName = uniqueName(genericSlug(mlxModelRef || "mlx-local"), existingNames());
        } else {
          exoModelRef = preModel || "";
          depName = uniqueName(genericSlug(exoModelRef || "exo-cluster"), existingNames());
        }
      } else if (src && (src.engine === "mlx" || src.engine === "exo")) {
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
          exoUrl = sv.exo_url || "http://127.0.0.1:52415";
          exoModelRef = sv.exo_model || src.model || "";
          exoSharding = sv.exo_sharding || "auto";
          exoCtx = sv.exo_ctx || 32768;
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
    const modeTabs = `<div class="seg" id="ndSourceSeg" style="margin-bottom:16px">
      <button type="button" data-src="mlx" class="${sourceMode === "mlx" ? "on" : ""}">Local MLX (macOS)</button>
      <button type="button" data-src="exo" class="${sourceMode === "exo" ? "on" : ""}">exo Cluster</button>
      <button type="button" data-src="catalog" class="${sourceMode === "catalog" ? "on" : ""}">CUDA Catalog${installed.length ? ` (${installed.length})` : ""}</button>
    </div>`;

    if (sourceMode === "catalog" && !installed.length) {
      body.innerHTML = `${modeTabs}${emptyState({
        icon: "box",
        title: "No CUDA catalog models installed",
        desc: "Switch to Local MLX or exo Cluster above for generic macOS MLX models, or browse the model library.",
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

    if (sourceMode === "exo") {
      body.innerHTML = `${copiedNote}${modeTabs}<div class="nd">
        <div style="display:flex;flex-direction:column;gap:24px;min-width:0">
          <div>
            <div class="step-h"><span class="n">1</span><h3>exo Cluster</h3></div>
            <div class="panel" style="padding:16px 18px;display:flex;flex-direction:column;gap:14px">
              <div class="field">
                <div class="fl"><span>exo node URL</span></div>
                <div style="display:flex;gap:8px">
                  <div class="input-group" style="flex:1"><input id="ndExoUrl" class="mono" value="${esc(exoUrl)}" placeholder="http://127.0.0.1:52415" spellcheck="false"></div>
                  <button type="button" class="btn secondary" id="ndExoProbeBtn">Probe cluster</button>
                </div>
                <div id="exoProbeOut"></div>
              </div>
              <div class="field">
                <div class="fl"><span>Model ID on exo</span></div>
                <div class="input-group"><input id="ndExoModel" class="mono" value="${esc(exoModelRef)}" placeholder="mlx-community/Mistral-5-Nano-95B-MLX-4bit" spellcheck="false"></div>
                <div class="help">Whizzfer places or attaches to this model on your running exo cluster via HTTP.</div>
              </div>
            </div>
          </div>
          <div>
            <div class="step-h"><span class="n">2</span><h3>Name and sharding</h3></div>
            <div class="panel" style="padding:16px 18px;display:grid;grid-template-columns:1fr 1fr;gap:16px">
              <div class="field">
                <div class="fl"><span>Deployment name</span></div>
                <div class="input-group${issue ? " bad" : ""}" id="ndNameBox"><input id="ndName" class="mono" style="font-size:12.5px" value="${esc(depName)}" placeholder="exo-nano5" spellcheck="false" autocomplete="off"></div>
                <div class="help${issue ? " err" : ""}" id="ndNameHelp">${issue ? esc(issue) : `Clients send this as <span class="mono">model</span>.`}</div>
              </div>
              <div class="field">
                <div class="fl"><span>Sharding strategy</span></div>
                <select class="select" id="ndExoShard">
                  <option value="auto"${exoSharding === "auto" ? " selected" : ""}>Auto (best preview)</option>
                  <option value="pipeline"${exoSharding === "pipeline" ? " selected" : ""}>Pipeline sharding</option>
                  <option value="tensor"${exoSharding === "tensor" ? " selected" : ""}>Tensor sharding</option>
                </select>
              </div>
            </div>
          </div>
        </div>
        <div class="panel fit-panel" id="ndFit"></div>
      </div>`;
      renderExoProbeBox();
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
    let verdictHtml = "";
    if (fitLoading && !fit) {
      verdictHtml = `<div class="verdict" style="border-color:var(--line);background:var(--surface-2)"><span class="spinner" style="margin-top:2px"></span><div><div class="vt">Checking resources…</div><div class="vd">Estimating GPU and RAM usage for this configuration.</div></div></div>`;
    } else if (fitErr) {
      verdictHtml = `<div class="verdict bad">${icon("alert")}<div><div class="vt">Could not estimate fit</div><div class="vd">${esc(fitErr.message)}</div></div></div>`;
    } else if (fit) {
      const v = curVariant();
      const mLabel = sourceMode === "mlx" ? (mlxModelRef || "MLX model") : sourceMode === "exo" ? (exoModelRef || "exo model") : (v ? v.model_label : "This deployment");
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

    const html = `<div class="panel-head"><h3>Resources</h3><span class="sp"></span><span class="faint" style="font-size:12px">${fit && fit.estimate ? "Estimate · " : ""}If started now</span></div>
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
    } else if (sourceMode === "exo") {
      payload = {
        name: depName,
        model: exoModelRef.trim(),
        variant: "exo",
        engine: "exo",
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
        if (nxt === "mlx" || nxt === "exo") {
          engine = nxt;
          if (!nameDirty) depName = uniqueName(genericSlug(nxt === "mlx" ? (mlxModelRef || "mlx-local") : (exoModelRef || "exo-cluster")), existingNames());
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
    if (e.target.closest("#ndExoProbeBtn")) { probeExo(); return; }
    const pickExoM = e.target.closest("[data-pick-exo-model]");
    if (pickExoM) {
      exoModelRef = pickExoM.dataset.pickExoModel;
      if (!nameDirty) depName = uniqueName(genericSlug(exoModelRef), existingNames());
      const inp = $("#ndExoModel", body); if (inp) inp.value = exoModelRef;
      const ninp = $("#ndName", body); if (ninp) ninp.value = depName;
      renderNameState();
      runFitSoon();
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
    } else if (e.target.id === "ndExoUrl") {
      exoUrl = e.target.value;
      renderNameState();
    } else if (e.target.id === "ndExoModel") {
      exoModelRef = e.target.value;
      if (!nameDirty && exoModelRef.trim()) {
        depName = uniqueName(genericSlug(exoModelRef), existingNames());
        const ninp = $("#ndName", body); if (ninp) ninp.value = depName;
      }
      renderNameState();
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
    } else if (e.target.id === "ndExoShard") {
      exoSharding = e.target.value;
      runFitSoon();
    }
  });

  loadAll();

  return {
    update() {
      patchHtml($("#ndBanner", root), serverDownBanner());
      if (models && sch) { renderNameState(); renderFit(); }
    },
    destroy() { fitSeq++; },
  };
}
