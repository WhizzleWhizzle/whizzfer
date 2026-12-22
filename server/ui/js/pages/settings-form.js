// Engine settings form generated from /api/schema (kinds -> controls), shared by the deployment Settings tab.
import { esc, fmt, same, seg, switchEl, rangeEl, ctxShort, icon } from "../components.js";

export const WORKSPACE_KEYS = new Set(["engine_port", "ui_port", "allowed_hosts", "engine_base_port", "hf_token", "models_dir", "session_cache_gb"]);
const CTX_STEPS = [8192, 16384, 32768, 65536, 102400, 131072, 262144];
const GROUP_DESC = {
  context: "How much a conversation can hold, and what it costs.",
  drafting: "Speculative decoding with the model's own MTP head. Every setting gives the same text. Only the speed changes.",
  m5: "Settings of the Mistral 5 engine.",
  mg: "Settings of the Muse Glimmer 1.5 engine (NVFP4 + DFlash-2).",
  mlx: "Apple Silicon local MLX engine — dual-cache speculative drafting, 0-RAM n-gram lookup, continuous batching, and vision.",
  "mlx-cluster": "Whizzfer Cluster distributed Apple Silicon MLX engine — Thunderbolt 5 RDMA / Ring TCP, TP & asymmetric PP, and SSD KV parking.",
  cluster: "Whizzfer Cluster placement, memory mode, and parallelism settings.",
  server: "Defaults used when a request does not set them.",
};
const GROUP_TITLE = { server: "Request defaults", context: "Context and memory" };
const ADV_GROUPS = new Set(["gpus", "moe", "kernels"]);

export function settingsFor(schema, engine) {
  const groups = (schema.engine_groups && schema.engine_groups[engine])
    || schema.groups.map((g) => g[0]).filter((g) => !["m5", "mg", "mlx", "mlx-cluster", "cluster"].includes(g) || g === engine || (engine === "mlx-cluster" && g === "cluster"));
  return schema.settings.filter((s) => s.group !== "files" && groups.includes(s.group) && (!s.engines || s.engines.includes(engine)) && !WORKSPACE_KEYS.has(s.key) && !(s.group === "server" && s.kind === "path"));
}

/** groups for display: [{id, title, desc, items, advanced}] */
export function layout(schema, engine) {
  const items = settingsFor(schema, engine);
  const out = [], adv = [];
  for (const [g, title] of schema.groups) {
    const gi = items.filter((s) => s.group === g);
    if (!gi.length) continue;
    if (ADV_GROUPS.has(g)) { adv.push(...gi); continue; }
    const basic = gi.filter((s) => !s.advanced), more = gi.filter((s) => s.advanced);
    adv.push(...more);
    if (basic.length) out.push({ id: g, title: GROUP_TITLE[g] || title.replace(/\s*\(.*\)$/, ""), desc: GROUP_DESC[g] || "", items: basic });
  }
  return { groups: out, advanced: adv };
}

export function fmtVal(s, v) {
  if (v === undefined) return "–";
  if (s.kind === "bool") return v ? "on" : "off";
  if (s.kind === "choice") { const c = (s.choices || []).find((c) => String(c.value) === String(v)); return c ? c.label : String(v); }
  if (s.key === "split" && v === -1) return "automatic";
  if ((s.key === "drafts" || s.key === "mlx_num_draft_tokens" || s.key === "mlx_ngram_draft_tokens") && Number(v) === 0) return "Off";
  if (s.key === "ctx") return fmt(v);
  if (s.kind === "float") return fmt(v, Math.max(0, Math.min(3, (String(s.step || 0.01).split(".")[1] || "").length)));
  if (v === "" || v == null) return "(none)";
  return String(v) + (s.unit && s.kind !== "text" && s.kind !== "path" ? " " + s.unit : "");
}

export function badges(s) {
  return (s.apply === "live" ? `<span class="badge plain">Live</span>` : s.apply === "load" ? `<span class="badge plain">Restart</span>` : "") +
    (s.experimental ? `<span class="badge plain">Experimental</span>` : "") + (s.available === false ? `<span class="badge plain">Not available</span>` : "");
}

export function control(s, v) {
  const dis = s.available === false, k = esc(s.key);
  if (s.kind === "bool") return switchEl(v, `data-k="${k}"`, dis);
  if (s.kind === "choice") {
    const ch = s.choices || [];
    if (ch.length <= 4 && ch.reduce((a, c) => a + String(c.label).length, 0) <= 34) return seg(ch.map((c) => ({ value: c.value, label: c.label })), v, { attr: `data-k="${k}" data-v`, disabled: dis });
    return `<select class="select" data-k="${k}"${dis ? " disabled" : ""}>${ch.map((c) => `<option value="${esc(c.value)}"${String(c.value) === String(v) ? " selected" : ""}>${esc(c.label)}</option>`).join("")}</select>`;
  }
  if (s.key === "ctx") {
    const opts = CTX_STEPS.filter((n) => (s.lo == null || n >= s.lo) && (s.hi == null || n <= s.hi)).slice(0, 5);
    const items = opts.map((n) => ({ value: n, label: ctxShort(n) }));
    if (!opts.includes(v)) items.push({ value: v, label: ctxShort(v) });
    return seg(items, v, { attr: `data-k="${k}" data-v`, disabled: dis });
  }
  if (s.kind === "int" && s.lo != null && s.hi != null && s.hi - s.lo <= 7 && (s.step || 1) === 1) {
    const items = [];
    const zeroOff = s.key === "drafts" || s.key === "mlx_num_draft_tokens" || s.key === "mlx_ngram_draft_tokens";
    for (let n = s.lo; n <= s.hi; n++) items.push({ value: n, label: n === 0 && zeroOff ? "Off" : String(n) });
    return seg(items, v, { attr: `data-k="${k}" data-v`, disabled: dis });
  }
  if (s.kind === "float" && s.lo != null && s.hi != null) return `<div style="display:flex;align-items:center;gap:10px;width:100%;max-width:240px">${rangeEl(v, s.lo, s.hi, s.step || 0.01, `data-k="${k}"${dis ? " disabled" : ""}`)}<span class="val num" data-out="${k}">${fmtVal(s, v)}</span></div>`;
  if (s.kind === "int" || s.kind === "float")
    return `<div class="input-group" style="width:${s.unit ? 150 : 120}px"><input type="number" class="num" data-k="${k}" value="${esc(v)}"${s.lo != null ? ` min="${s.lo}"` : ""}${s.hi != null ? ` max="${s.hi}"` : ""}${s.step != null ? ` step="${s.step}"` : ""}${dis ? " disabled" : ""}>${s.unit ? `<span class="unit">${esc(s.unit)}</span>` : ""}</div>`;
  return `<div class="input-group" style="width:100%"><input type="text" class="mono" data-k="${k}" value="${esc(v)}" spellcheck="false"${dis ? " disabled" : ""}></div>`;
}

export function row(s, v) {
  const wide = s.kind === "path" || s.kind === "text";
  return `<div class="srow${wide ? " wide" : ""}${s.available === false ? " na" : ""}" data-set="${esc(s.key)}">
    <div><div class="sl"><span class="mod hidden"></span>${esc(s.label)} ${badges(s)}</div><div class="sd"><span>${esc(s.help || "")}${s.note ? " " + esc(s.note) : ""}</span><span class="st"></span></div></div>
    <div class="sc">${control(s, v)}</div></div>`;
}

export function coerce(s, raw) {
  if (s.kind === "int") { const n = parseInt(raw, 10); return isNaN(n) ? raw : n; }
  if (s.kind === "float") { const n = parseFloat(raw); return isNaN(n) ? raw : n; }
  if (s.kind === "bool") return raw === true || raw === "true";
  if (s.kind === "choice") { const c = (s.choices || []).find((c) => String(c.value) === String(raw)); return c ? c.value : raw; }
  return raw;
}

/** a preset is "on" when every value it sets matches */
export function presetOn(p, form) { return Object.entries(p.values || {}).every(([k, v]) => !(k in form) || same(form[k], v)); }
export function presetsFor(schema, engine) {
  const keys = new Set(settingsFor(schema, engine).map((s) => s.key));
  return Object.entries(schema.presets || {}).filter(([, p]) => (!p.engines || p.engines.includes(engine)) && Object.keys(p.values || {}).every((k) => keys.has(k)));
}
export function presetCard(id, p, on) {
  return `<button type="button" class="preset${on ? " on" : ""}" data-preset="${esc(id)}"><div class="pt">${esc(p.label.replace(/\s*\(.*\)$/, ""))}${on ? `<span style="color:var(--accent)">${icon("check", "sm")}</span>` : ""}</div><div class="pd">${esc(p.desc || "")}</div></button>`;
}
