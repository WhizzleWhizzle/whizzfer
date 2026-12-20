// Pieces shared by several pages: deployment rows, lifecycle actions with conflict handling, tok/s history.
import { post, ApiError, enc } from "../api.js";
import { state, poke, servingNames } from "../store.js";
import { esc, fmt, gb, icon, sparkline, depState, depColor, duration, shortGpu, confirmDialog, toast } from "../components.js";
import { depHref, href } from "../router.js";

// ---------------------------------------------------------------- client-side tok/s history per deployment + rolling live chart
const hist = {};
const TOTAL_HIST_LEN = 40;
const totalHist = [];
const liveDepHist = {};

export function trackTps(ov) {
  if (!ov) return;
  let total = 0;
  for (const d of ov.deployments || []) {
    const st = d.status || {};
    const v = st.state === "ready" && st.activity === "generating" ? (st.decode_tps || 0) : 0;
    total += v;
    const arr = liveDepHist[d.name] || (liveDepHist[d.name] = []);
    arr.push(v);
    if (arr.length > TOTAL_HIST_LEN) arr.shift();
  }
  totalHist.push(total);
  if (totalHist.length > TOTAL_HIST_LEN) totalHist.shift();

  for (const d of ov.deployments || []) {
    const st = d.status || {};
    if (st.state !== "ready" || !st.decode_tps) continue;
    const h = hist[d.name] = hist[d.name] || [];
    if (!h.length || st.activity === "generating" || Math.abs(h[h.length - 1] - st.decode_tps) > 1e-6) h.push(st.decode_tps);
    if (h.length > 40) h.splice(0, h.length - 40);
  }
}
export const tpsHistory = (name) => hist[name] || [];
export function totalTpsHistory(depName) {
  const src = depName ? (liveDepHist[depName] || []) : totalHist;
  const pad = Math.max(0, TOTAL_HIST_LEN - src.length);
  return [...new Array(pad).fill(0), ...src];
}

// ---------------------------------------------------------------- labels
export function gpuShort(index, ov) {
  const g = ((ov || state.overview || {}).gpus || []).find((x) => x.index === index);
  return g ? shortGpu(g.name).replace(/^RTX\s+/i, "") : "GPU " + index;
}
export function gpuName(index, ov) {
  const g = ((ov || state.overview || {}).gpus || []).find((x) => x.index === index);
  return g ? shortGpu(g.name) : "GPU " + index;
}
export function presetLabel(d) {
  const sc = state.schema;
  if (d.preset && sc && sc.presets && sc.presets[d.preset]) return sc.presets[d.preset].label.replace(/\s*\(.*\)$/, "");
  if (d.preset) return d.preset;
  const n = d.settings ? Object.keys(d.settings).length : 0;
  return n ? `Custom · ${n} change${n > 1 ? "s" : ""}` : "Default";
}
export const modelLine = (d) => [d.model_label || d.model, d.variant_label || d.variant].filter(Boolean).join(" · ");

// ---------------------------------------------------------------- deployment rows (Overview compact, Deployments full)
function whyStopped(d) {
  const st = d.status || {};
  if (st.state === "error") return `<div class="why err" title="${esc(st.error || "")}">${esc(firstLine(st.error) || "Stopped with an error.")}</div>`;
  if (d.installed === false) return `<div class="why">Model files not installed. <a class="link" href="#/models" style="font-size:12px" data-stop>Open library</a></div>`;
  if (d.blocked && d.blocked.reason) return `<div class="why" title="${esc(d.blocked.reason)}">${esc(d.blocked.reason)}</div>`;
  return `<div class="why">Stopped</div>`;
}
const firstLine = (s) => String(s || "").split(/\r?\n/).filter(Boolean).slice(-1)[0] || "";

function placementChips(d, ov, withRam) {
  const p = d.status && d.status.placement;
  if (!p || !p.gpus) return `<div class="faint" style="font-size:12px">${d.status && d.status.state === "starting" ? `Loading · ${duration(d.status.uptime_s || 0)}` : "—"}</div>`;
  return `<div class="place">${p.gpus.filter((g) => g.mb > 0).map((g) => `<span class="chip-gpu">${esc(gpuShort(g.index, ov))} <b class="num">${gb(g.mb)} GB</b></span>`).join("")}${withRam && p.ram_mb ? `<span class="chip-gpu">RAM <b class="num">${gb(p.ram_mb)} GB</b></span>` : ""}</div>`;
}
function placementText(d, ov) {
  const p = d.status && d.status.placement;
  if (!p || !p.gpus || !p.gpus.length) return `<div class="faint" style="font-size:12px">${d.status && d.status.state === "starting" ? `Loading · ${duration(d.status.uptime_s || 0)}` : "—"}</div>`;
  return `<div class="num" style="color:var(--fg-2);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${p.gpus.filter((g) => g.mb > 0).map((g) => `${esc(gpuShort(g.index, ov))} ${gb(g.mb)}`).join(" · ")} GB</div>`;
}
function speedCell(d, names) {
  const s = depState(d), st = d.status || {};
  if (!s.running) return `<div class="spd faint">—</div>`;
  if (s.key === "starting" || s.key === "stopping") return `<div class="spd warnc" style="font-size:12px">${s.key === "starting" ? "Starting…" : "Stopping…"}</div>`;
  const color = s.key === "live" ? depColor(d.name, names) : "var(--fg-3)";
  const val = s.key === "live" || (st.decode_tps && s.key !== "idle")
    ? `${fmt(st.decode_tps || 0, 1)} <span class="faint" style="font-size:12px">tok/s</span>`
    : `<span class="faint">Idle</span>`;
  return `<div class="spd">${sparkline(tpsHistory(d.name), { color, w: 44, h: 16 })}<span class="num" style="min-width:58px;text-align:right;font-size:12px;color:${s.key === "live" ? "var(--fg)" : "var(--fg-3)"}">${val}</span></div>`;
}

export function depRow(d, ov, { compact = false } = {}) {
  const s = depState(d), st = d.status || {}, names = servingNames();
  const running = s.running;
  const playBtn = d.installed === false ? "" : `<button type="button" class="btn secondary sm" data-act="start" data-name="${esc(d.name)}" title="Start">${icon("play", "sm fill")}Start</button>`;
  let acts;
  if (s.key === "starting") acts = `<button type="button" class="btn ghost sm" data-act="stop" data-name="${esc(d.name)}" title="Cancel start">${compact ? icon("x", "sm") : "Cancel"}</button>`;
  else if (s.key === "stopping") acts = "";
  else if (running) acts = compact
    ? `<a class="ibtn sm" href="${href("playground", d.name)}" title="Chat" data-stop>${icon("chat", "sm")}</a><button type="button" class="ibtn sm" data-act="stop" data-name="${esc(d.name)}" title="Stop">${icon("stop", "sm")}</button>`
    : `<a class="btn ghost sm" href="${href("playground", d.name)}" data-stop>Chat</a><button type="button" class="ibtn sm" data-act="stop" data-name="${esc(d.name)}" title="Stop">${icon("stop", "sm")}</button>`;
  else acts = !compact && s.key === "error" ? `<a class="btn ghost sm" href="${depHref(d.name, "logs")}" data-stop>Log</a>${playBtn}` : playBtn;
  const dot = `<span class="dot ${s.dot} flat"></span>`;
  if (compact) {
    return `<div class="dep compact ${running ? "" : "stopped"}" data-href="${depHref(d.name)}" tabindex="0">
      <div style="min-width:0"><div class="dn">${dot}<span class="nm">${esc(d.name)}</span></div><div class="dsub">${esc(d.model_label || d.model)} · ${esc(d.engine_label || d.engine)}</div></div>
      ${running ? placementText(d, ov) : whyStopped(d)}${running ? speedCell(d, names) : ""}<div class="acts">${acts}</div></div>`;
  }
  return `<div class="dep ${running ? "" : "stopped"}" data-href="${depHref(d.name)}" tabindex="0">
    <div style="min-width:0"><div class="dn">${dot}<span class="nm">${esc(d.name)}</span>${s.key === "idle" || s.key === "live" ? `<span class="faint num" style="font-size:11.5px;white-space:nowrap">Up ${duration(st.uptime_s)}</span>` : s.key === "starting" ? `<span class="faint" style="font-size:11.5px">Starting…</span>` : ""}</div>
      <div class="dsub">${esc(modelLine(d))} · ${esc(d.engine_label || d.engine)} · ${esc(presetLabel(d))}</div></div>
    ${running ? placementChips(d, ov, true) : whyStopped(d)}${speedCell(d, names)}
    <div class="num" style="text-align:right;font-size:12.5px;color:${running ? "var(--fg)" : "var(--fg-3)"}">${running && st.sessions != null ? fmt(st.sessions) : "—"}</div>
    <div class="acts">${acts}</div></div>`;
}

/** wire clicks inside a container of .dep rows */
export function bindDepRows(root, after) {
  root.addEventListener("click", async (e) => {
    const a = e.target.closest("[data-act]");
    if (a) {
      e.preventDefault(); e.stopPropagation();
      if (a.dataset.act === "start") await startDeployment(a.dataset.name, a);
      if (a.dataset.act === "stop") await stopDeployment(a.dataset.name, a);
      if (after) after();
      return;
    }
    if (e.target.closest("[data-stop]")) return;
    const row = e.target.closest("[data-href]");
    if (row) location.hash = row.dataset.href;
  });
  root.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.matches("[data-href]")) location.hash = e.target.dataset.href; });
}

// ---------------------------------------------------------------- lifecycle with conflict handling
function busyBtn(el, on) { if (el) { el.classList.toggle("busy", on); el.disabled = on; } }
export async function startDeployment(name, el, { stopConflicts = false } = {}) {
  busyBtn(el, true);
  try {
    await post(`/api/deployments/${enc(name)}/start`, stopConflicts ? { stop_conflicts: true } : {});
    toast(`Starting ${name}`);
    poke();
    return true;
  } catch (e) {
    if (e instanceof ApiError && e.status === 409 && e.data && e.data.conflicts && e.data.conflicts.length) {
      const c = e.data.conflicts;
      const ok = await confirmDialog({
        title: `${name} won't fit next to ${c.join(", ")}`,
        message: `${esc((e.data.fit && e.data.fit.reason) || e.message)}<br><br>Stop <span class="mono">${c.map(esc).join(", ")}</span> and start <span class="mono">${esc(name)}</span>?`,
        ok: `Stop ${c.length > 1 ? "them" : c[0]} and start`,
      });
      busyBtn(el, false);
      if (ok) return startDeployment(name, el, { stopConflicts: true });
      return false;
    }
    toast(`Could not start ${name}: ${e.message}`, "err");
    return false;
  } finally { busyBtn(el, false); }
}
export async function stopDeployment(name, el, { ask = false } = {}) {
  if (ask && !(await confirmDialog({ title: `Stop ${name}?`, message: `Clients using <span class="mono">${esc(name)}</span> will get errors until it is started again. Its cached sessions are dropped.`, ok: "Stop", danger: true }))) return false;
  busyBtn(el, true);
  try { await post(`/api/deployments/${enc(name)}/stop`, {}); toast(`Stopping ${name}`); poke(); return true; }
  catch (e) { toast(`Could not stop ${name}: ${e.message}`, "err"); return false; }
  finally { busyBtn(el, false); }
}
export async function restartDeployment(name, el) {
  busyBtn(el, true);
  try { await post(`/api/deployments/${enc(name)}/restart`, {}); toast(`Restarting ${name}`); poke(); return true; }
  catch (e) { toast(`Could not restart ${name}: ${e.message}`, "err"); return false; }
  finally { busyBtn(el, false); }
}

// ---------------------------------------------------------------- page frame
export function frame({ top, body, pageCls = "", topCls = "", noScroll = false }) {
  const hdrCls = ["top", topCls, noScroll && !topCls ? "bordered" : ""].filter(Boolean).join(" ");
  return `<section class="view"><header class="${hdrCls}">${top}</header>${noScroll ? body : `<div class="scroll"><div class="page ${pageCls}">${body}</div></div>`}</section>`;
}

/** an overview-level error / empty banner, or "" */
export function serverDownBanner() {
  const e = state.overviewError;
  if (!e) return "";
  return `<div class="banner err">${icon("alert")}<span>The Whizzfer server is not answering (${esc(e.message)}). Retrying…</span></div>`;
}
