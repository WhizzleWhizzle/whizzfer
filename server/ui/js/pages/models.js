// Models library: catalog grouped by family -> model -> variants + add-ons, fit checks, downloads, add from folder.
import { get, post, del, enc } from "../api.js";
import { state } from "../store.js";
import { esc, gb, bytes, duration, icon, seg, switchEl, setSwitch, modal, patchHtml, emptyState, errorState, loadingState, toast, $ } from "../components.js";
import { depHref, href } from "../router.js";
import { frame, serverDownBanner } from "./shared.js";

function fitHtml(fit) {
  if (!fit) return `<span class="faint">–</span>`;
  const lvl = fit.level || (fit.fits ? "ok" : "bad");
  const cls = lvl === "ok" ? "" : lvl;
  const dot = lvl === "ok" ? "ok" : lvl === "tight" ? "warn" : "err";
  return `<span class="fit ${cls}"><span class="dot ${dot} flat"></span>${esc(fit.reason || (lvl === "ok" ? "Fits" : lvl === "tight" ? "Tight fit" : "Too large"))}</span>`;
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

function fmtAddonMem(mem) {
  if (!mem) return "Optional";
  if (typeof mem === "string") return mem;
  const mb = (mem.main_fixed_mb || 0) + (mem.second_fixed_mb || 0);
  if (mb > 0) return `Optional · ~${gb(mb)} GB VRAM`;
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

export function mount(root) {
  let data = null, loadErr = null, ws = null;
  let filter = "all", query = "";
  let timer = null, alive = true;

  root.innerHTML = frame({
    top: `<h1>Models</h1><span class="sp"></span><button type="button" class="btn secondary" id="libAddBtn">${icon("folder")}Add from folder</button>`,
    body: `<div class="page-head"><div>
        <p>Supported models and their variants. Each one is checked against this machine before you download it. Installed models can be deployed as many times as you like, with different settings.</p>
      </div></div>
      <div id="libBanner"></div>
      <div class="panel lib-sum" id="libSum"></div>
      <div class="panel" id="libMlxPanel" style="margin-bottom:16px"></div>
      <div class="toolbar">
        <div id="libSeg"></div><span class="sp"></span>
        <div class="input-group" style="width:240px;height:30px">${icon("search", "sm faint")}<input id="libQ" placeholder="Search models" aria-label="Search models"></div>
      </div>
      <div class="panel" id="libPanel">${loadingState()}</div>`,
  });

  function renderSummary() {
    const hw = (data && data.hardware) || {};
    const ov = state.overview || {};
    const gpus = hw.gpus || ov.gpus || [];
    const gpuTotMb = gpus.reduce((a, g) => a + (g.mem_total_mb || 0), 0);
    const gpuNames = gpus.map((g) => String(g.name || "GPU").replace(/^(NVIDIA )?(GeForce )?/i, "")).join(" + ");
    const ram = hw.ram || ov.ram || {};
    const modelsDir = hw.models_dir || (ws && ws.models_dir) || "Not set";
    const freeMb = hw.models_dir_free_mb != null ? hw.models_dir_free_mb : (ws ? ws.models_dir_free_mb : null);
    const isUnified = !!(gpus[0] && gpus[0].unified);
    patchHtml($("#libSum", root), `
      <div><div class="l">${isUnified ? "Unified GPU budget" : "GPU memory"}</div><div class="v num">${gpuTotMb ? `${gb(gpuTotMb)} GB` : "–"}${gpuNames ? ` <span class="faint" style="font-weight:400">· ${esc(gpuNames)}</span>` : ""}</div></div>
      <div><div class="l">System memory</div><div class="v num">${ram.total_mb ? `${gb(ram.total_mb)} GB` : "–"}</div></div>
      <div><div class="l">Models folder</div><div class="v"><span class="mono" style="font-size:12.5px" title="${esc(modelsDir)}">${esc(modelsDir)}</span>${freeMb != null ? ` <span class="faint num" style="font-weight:400">· ${gb(freeMb, freeMb >= 102400 ? 0 : 1)} GB free</span>` : ""}</div></div>
      <div style="padding:0 14px"><a class="btn ghost sm" href="#/settings/storage">Change</a></div>`);
  }

  function renderMlxPanel() {
    const el = $("#libMlxPanel", root);
    if (!el || !data) return;
    const mlxList = data.mlx_models || [];
    const rows = mlxList.map((m) => {
      const downloading = isDownloading(m.download);
      const badges = [
        m.bits ? `<span class="badge plain">${esc(m.bits)}-bit</span>` : "",
        m.is_vlm ? `<span class="badge plain">Vision</span>` : "",
      ].filter(Boolean).join(" ");
      const used = m.used_by || [];
      const statusHtml = downloading
        ? dlProgressHtml(m.download)
        : (m.download && (m.download.status === "error" || m.download.state === "error")
          ? `<span class="errc" title="${esc(m.download.error || "")}">Download failed</span>`
          : (used.length
            ? `<div class="used">${used.map((u) => `<a href="${depHref(u)}">${esc(u)}</a>`).join("")}</div>`
            : `<span class="faint">Ready locally</span>`));
      const targetRef = m.repo_id || m.path || m.key;
      const acts = downloading
        ? `<button type="button" class="btn ghost sm" data-cancel-mlx="${esc(m.repo_id || m.key)}">${icon("x", "sm")}Cancel</button>`
        : (m.installed === false
          ? `<button type="button" class="btn secondary sm" data-retry-mlx="${esc(m.repo_id || m.key)}">${icon("download", "sm")}Retry</button>`
          : `<a class="btn primary sm" href="${href("new")}?engine=mlx&model=${encodeURIComponent(targetRef)}">Deploy MLX</a>
             <a class="btn secondary sm" href="${href("new")}?engine=mlx-cluster&model=${encodeURIComponent(targetRef)}">Cluster</a>
             <button type="button" class="ibtn sm" data-rm-mlx="${esc(m.key)}" title="Remove from list (keeps files on disk)">${icon("x", "sm")}</button>`);
      return `<tr>
        <td><div class="title-cell"><span class="tt">${esc(m.repo_id || m.name)} ${badges}</span><span class="id mono" style="max-width:340px;overflow:hidden;text-overflow:ellipsis" title="${esc(m.path || "")}">${esc(m.path || "")}</span></div></td>
        <td class="r num">${m.size_bytes ? bytes(m.size_bytes) : "–"}</td>
        <td>${statusHtml}</td>
        <td class="r"><div style="display:flex;justify-content:flex-end;gap:4px">${acts}</div></td>
      </tr>`;
    }).join("");
    patchHtml(el, `
      <div class="panel-head">
        <h3>MLX &amp; Hugging Face Models</h3>
        <span class="sub">Generic Apple Silicon MLX &amp; Whizzfer Cluster repos (no fixed catalog)</span>
        <span class="sp"></span>
        <a class="btn ghost sm" href="${href("new")}?engine=mlx">New MLX</a>
        <a class="btn ghost sm" href="${href("new")}?engine=mlx-cluster">New Cluster</a>
      </div>
      <div style="padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <div class="input-group" style="flex:1;min-width:260px">
          <input id="mlxRepoIn" class="mono" placeholder="mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit" spellcheck="false" aria-label="Hugging Face MLX repo ID">
        </div>
        <button type="button" class="btn primary sm" id="mlxDlBtn">${icon("download", "sm")}Download HF repo</button>
      </div>
      ${mlxList.length
        ? `<div style="overflow-x:auto"><table class="t compact"><thead><tr><th>Model</th><th class="r">Size</th><th>Status</th><th class="r"></th></tr></thead><tbody>${rows}</tbody></table></div>`
        : `<div style="padding:14px 18px;font-size:12.5px;color:var(--fg-3)">Enter any Hugging Face MLX repo ID above for a resumable download, scan a local folder with <b>Add from folder</b>, or pass a repo ID directly when creating a deployment.</div>`}`);
  }

  function countVariants() {
    let total = 0, inst = 0;
    for (const f of (data && data.families) || []) {
      for (const m of f.models || []) {
        for (const v of m.variants || []) { total++; if (v.installed) inst++; }
      }
    }
    return { total, inst, avail: Math.max(0, total - inst) };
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
      patchHtml(panel, errorState(loadErr, { title: "Could not load model library" }));
      const rb = $("[data-retry]", panel); if (rb) rb.onclick = load;
      return;
    }
    if (!data) { patchHtml(panel, loadingState()); return; }
    const { total, inst, avail } = countVariants();
    patchHtml($("#libSeg", root), seg([
      { value: "all", label: "All", count: total },
      { value: "installed", label: "Installed", count: inst },
      { value: "available", label: "Available", count: avail },
    ], filter));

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
            const bad = v.fit && v.fit.level === "bad";
            statusHtml = `<span class="faint">${v.download && (v.download.state === "error" || v.download.state === "failed") ? `<span class="errc" title="${esc(v.download.error || "")}">Download failed</span>` : "Not installed"}</span>`;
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
            <td class="wrap"><span class="fit"><span class="dot ok flat"></span>${esc(fmtAddonMem(a.memory))}</span></td>
            <td>${statusHtml}</td>
            <td class="r"><div style="display:flex;justify-content:flex-end;gap:4px">${actHtml}</div></td>
          </tr>`;
          idx++;
        }
      }
      if (famRows) rows += `<tr class="group"><td colspan="7">${esc(f.label || f.id)}</td></tr>` + famRows;
    }

    if (!rows) {
      patchHtml(panel, emptyState({
        icon: "search",
        title: q ? "No models match" : filter === "installed" ? "No models installed yet" : "Nothing available",
        desc: q ? "Try another name or clear your search." : filter === "installed" ? "Download a model from the catalog or add one from a local folder." : "Every supported model is already installed.",
        sm: true,
      }));
      return;
    }
    patchHtml(panel, `<div style="overflow-x:auto"><table class="t"><thead><tr><th>Model</th><th>Variant</th><th class="r">Size</th><th>Engine</th><th>On this machine</th><th>Status</th><th class="r"></th></tr></thead><tbody>${rows}</tbody></table></div>`);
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
  $("#libSeg", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (b) { filter = b.dataset.v; renderTable(); }
  });
  $("#libQ", root).addEventListener("input", (e) => { query = e.target.value.trim().toLowerCase(); renderTable(); });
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
    const canMlx = e.target.closest("[data-cancel-mlx]");
    if (canMlx) {
      try { await post("/api/models/download/cancel", { repo_id: canMlx.dataset.cancelMlx }); toast("Download cancelled"); load(); }
      catch (err) { toast(err.message, "err"); }
      return;
    }
    const retryMlx = e.target.closest("[data-retry-mlx]");
    if (retryMlx) {
      const repo_id = retryMlx.dataset.retryMlx;
      try { await post("/api/models/download", { repo_id }); toast(`Retrying ${repo_id}`); load(); }
      catch (err) { toast(err.message, "err"); }
      return;
    }
    const rmMlx = e.target.closest("[data-rm-mlx]");
    if (rmMlx) {
      try { await del(`/api/models/mlx/${enc(rmMlx.dataset.rmMlx)}`); toast("Removed from list"); load(); }
      catch (err) { toast(err.message, "err"); }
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
    } catch (e) {
      if (!alive) return;
      loadErr = e;
    }
    renderSummary();
    renderMlxPanel();
    renderTable();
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
