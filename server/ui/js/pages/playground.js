// Playground: streaming multi-turn chat, deployment picker, sessions list, markdown-lite, reasoning, x_spans, images, run card, compare modes.
import { get, post, streamChat, enc } from "../api.js";
import { state, schema as loadSchema, poke } from "../store.js";
import { esc, fmt, shortGpu, depState, ago, patchHtml, menu, modal, seg, switchEl, setSwitch, rangeEl, syncRange, sparkline, niceMax, icon, toast, copyText, $, $$ } from "../components.js";
import { href, go } from "../router.js";
import { frame } from "./shared.js";

const EXAMPLES = [
  ["Code", "Write a Python LRU cache class with get/put/delete, type hints, docstrings and pytest tests for the eviction order."],
  ["Prose", "Write a short essay on why the sky is blue and sunsets are red."],
  ["中文", "用中文写一篇三段的短文，描写秋天的城市。"],
  ["Counting", "Count from 1 to 300, separated by commas."],
];
const MAX_PRESETS = [256, 512, 1024, 2048, 4096, 8192];
const REASON_OPTS = [["off", "Off"], ["low", "Low"], ["high", "High"]];

// Module-level store so chats survive navigating between pages without blowing localStorage quota on images
const threadsByDep = new Map();
let threadSeq = 1;
let savedParams = (() => {
  try { return JSON.parse(localStorage.getItem("mdl-pg-params") || "{}"); } catch (e) { return {}; }
})();

function saveParams(p) {
  try { localStorage.setItem("mdl-pg-params", JSON.stringify(p)); } catch (e) { /* ignore */ }
}

function getThreads(dep) {
  if (!threadsByDep.has(dep)) threadsByDep.set(dep, []);
  return threadsByDep.get(dep);
}

// ---------------------------------------------------------------- markdown-lite (HTML escaped safely)
function inlineMd(text) {
  const tokens = [];
  const stash = (html) => `\u0000${tokens.push(html) - 1}\u0000`;
  let s = String(text || "");
  s = s.replace(/`([^`\n]+)`/g, (_, c) => stash(`<code class="ic">${esc(c)}</code>`));
  s = esc(s);
  s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?![*\w])/g, "$1<em>$2</em>");
  s = s.replace(/\u0000(\d+)\u0000/g, (_, i) => tokens[+i]);
  return s;
}

function renderMdBlocks(src) {
  const lines = src.replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  const isTblRow = (l) => /^\s*\|.*\|\s*$/.test(l);
  const isTblSep = (l) => /^\s*\|?[\s:|-]*-{3,}[\s:|-]*$/.test(l);
  const splitCells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  let para = [];
  const flushPara = () => {
    if (!para.length) return;
    const t = para.join("\n").replace(/^\n+|\n+$/g, "");
    if (t) out.push(`<p>${inlineMd(t)}</p>`);
    para = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (!l.trim()) { flushPara(); continue; }
    // Table
    if (isTblRow(l) && i + 1 < lines.length && isTblSep(lines[i + 1])) {
      flushPara();
      const head = splitCells(l).map((c) => `<th>${inlineMd(c)}</th>`).join("");
      let rows = "";
      i += 2;
      while (i < lines.length && isTblRow(lines[i])) {
        rows += `<tr>${splitCells(lines[i]).map((c) => `<td>${inlineMd(c)}</td>`).join("")}</tr>`;
        i++;
      }
      i--;
      out.push(`<div class="tblwrap"><table class="mdt"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`);
      continue;
    }
    // Heading
    const hm = l.match(/^(#{1,4})\s+(.*)$/);
    if (hm) { flushPara(); const lvl = hm[1].length; out.push(`<h${lvl}>${inlineMd(hm[2])}</h${lvl}>`); continue; }
    // Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(l)) { flushPara(); out.push(`<hr>`); continue; }
    // Blockquote
    if (/^\s*>\s?/.test(l)) {
      flushPara();
      const bq = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) { bq.push(lines[i].replace(/^\s*>\s?/, "")); i++; }
      i--;
      out.push(`<blockquote>${inlineMd(bq.join("\n"))}</blockquote>`);
      continue;
    }
    // Unordered list
    if (/^\s*[-*]\s+/.test(l)) {
      flushPara();
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { items.push(`<li>${inlineMd(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`); i++; }
      i--;
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    // Ordered list
    if (/^\s*\d+\.\s+/.test(l)) {
      flushPara();
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { items.push(`<li>${inlineMd(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`); i++; }
      i--;
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    para.push(l);
  }
  flushPara();
  return out.join("");
}

function renderMd(src) {
  const parts = String(src || "").split("```");
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0) {
      if (parts[i]) html += renderMdBlocks(parts[i]);
    } else {
      const nl = parts[i].indexOf("\n");
      const lang = nl >= 0 ? parts[i].slice(0, nl).trim() : "";
      const code = (nl >= 0 ? parts[i].slice(nl + 1) : parts[i]).replace(/\n$/, "");
      html += `<div class="cblock"><div class="ch"><span>${esc(lang || "code")}</span><span class="sp"></span><button type="button" class="ibtn sm" data-copy-code title="Copy code" aria-label="Copy code">${icon("copy", "sm")}</button></div><pre class="code"><code>${esc(code)}</code></pre></div>`;
    }
  }
  return `<div class="md">${html}</div>`;
}

// Extract reasoning from reasoning_content delta or inline <think>...</think> / [THINK]...[/THINK]
function splitReasoning(text, extraReasoning) {
  let think = extraReasoning || "";
  let rest = String(text || "");
  let thinkingNow = false;
  const pairs = [["<think>", "</think>"], ["[THINK]", "[/THINK]"]];
  for (const [op, cl] of pairs) {
    const oi = rest.indexOf(op);
    if (oi >= 0) {
      const ci = rest.indexOf(cl, oi + op.length);
      if (ci >= 0) {
        const inner = rest.slice(oi + op.length, ci);
        think = think ? think + "\n" + inner : inner;
        rest = (rest.slice(0, oi) + rest.slice(ci + cl.length)).replace(/^\s+/, "");
      } else {
        const inner = rest.slice(oi + op.length);
        think = think ? think + "\n" + inner : inner;
        rest = rest.slice(0, oi);
        thinkingNow = true;
      }
    }
  }
  return { think: think.trim(), rest, thinkingNow };
}

// ---------------------------------------------------------------- x_spans drafting view
function originCounts(spans) {
  const c = { d: 0, m: 0, p: 0 };
  for (const s of spans || []) c[s[1]] = (c[s[1]] || 0) + 1;
  return c;
}
function passHist(spans) {
  const per = new Map();
  for (const [, o, p] of spans || []) if (o !== "p") per.set(p, (per.get(p) || 0) + 1);
  const h = {};
  for (const n of per.values()) h[n] = (h[n] || 0) + 1;
  return { h, passes: per.size };
}
function renderTokens(spans) {
  let h = "", code = false;
  for (const [t, o, p] of spans || []) {
    if (!t) continue;
    const fence = (t.match(/```/g) || []).length % 2 === 1;
    const mk = fence || (!code && /^\s*(#{1,4}|\*{1,2}|`{1,3}|\|)\s*$/.test(t)) ? " mk" : "";
    if (fence && !code) h += `<span class="tkcode">`;
    h += `<span class="tk ${esc(o || "p")}${mk}" data-p="${esc(p)}">${esc(t)}</span>`;
    if (fence && code) h += `</span>`;
    if (fence) code = !code;
  }
  return `<div class="tokens">${h}${code ? "</span>" : ""}</div>`;
}

// ---------------------------------------------------------------- run card helpers
function verificationFromTests(testsData) {
  if (!testsData || !testsData.history) return [];
  const last = (id) => {
    const h = testsData.history.filter((x) => x.id === id && (x.status === "passed" || x.status === "failed"));
    return h.length ? h[h.length - 1] : null;
  };
  const sumOf = (r, re) => { let a = 0, b = 0; for (const l of (r && r.lines) || []) { const m = l.match(re); if (m) { a += +m[1]; b += +m[2]; } } return [a, b]; };
  const rows = [];
  const s1 = last("spec_short"), s2 = last("spec_long");
  if (s1 || s2) {
    const [a1, b1] = sumOf(s1, /(\d+) of (\d+) logit vectors differ/), [a2, b2] = sumOf(s2, /(\d+) of (\d+) logit vectors differ/);
    rows.push({ ok: (!s1 || s1.status === "passed") && (!s2 || s2.status === "passed"), name: "Drafting ≡ greedy", val: `${fmt(a1 + a2)} / ${fmt(b1 + b2)}`, sub: "logit vectors differ" });
  }
  const v = last("vcmp");
  if (v) { const n = (v.metrics && v.metrics.taps) || 0; rows.push({ ok: v.status === "passed", name: "Verify ≡ step", val: v.status === "passed" ? `${fmt(n)} / ${fmt(n)}` : "differs", sub: "intermediates identical" }); }
  const m = last("mtp_check");
  if (m) {
    let a = 0, b = 0;
    for (const l of m.lines || []) { const x = l.match(/(\d+) logit vectors, (\d+) differ/); if (x) { b += +x[1]; a += +x[2]; } }
    rows.push({ ok: m.status === "passed", name: "MTP verify ≡ step", val: `${fmt(a)} / ${fmt(b)}`, sub: "logit vectors differ" });
  }
  const mo = last("moe");
  if (mo) { const [a, b] = sumOf(mo, /(\d+) of (\d+) values differ/); rows.push({ ok: mo.status === "passed", name: "MoE kernels", val: `${fmt(a)} / ${fmt(b)}`, sub: "values differ" }); }
  return rows;
}

function splitFromTail(lines) {
  for (let i = (lines || []).length - 1; i >= 0; i--) {
    const msg = String((lines[i] && lines[i].msg) || lines[i] || "");
    const m = msg.match(/layers 0-(\d+) experts on dev0, (\d+)-(\d+) on dev1/);
    if (m) return +m[2];
  }
  return null;
}

function cardSvg(x) {
  const dark = document.documentElement.dataset.theme !== "light";
  const W = 1200, H = 675;
  const C = dark
    ? { bg: "#12161B", ink: "#EEF1F5", ink2: "#9FAAB8", ink3: "#768292", line: "#262D37", grid: "#191E25", live: "#DCE3EC", d: "#DCE3EC", m: "#384250", g0: "#CFD7E2", g1: "#A8B7C8", ok: "#58B994" }
    : { bg: "#F0F3F6", ink: "#13181E", ink2: "#4B5663", ink3: "#687482", line: "#D7DEE6", grid: "#E4E9EF", live: "#1A212A", d: "#1A212A", m: "#C0C9D4", g0: "#2A3542", g1: "#8795A6", ok: "#1E7C5B" };
  const sans = "Inter, Segoe UI, system-ui, sans-serif", mono = "JetBrains Mono, Cascadia Mono, Consolas, monospace", e = (s) => esc(String(s));
  let g = `<rect width="${W}" height="${H}" fill="${C.bg}"/>`;
  for (let gx = 0; gx <= W; gx += 24) g += `<line x1="${gx}" x2="${gx}" y1="0" y2="${H}" stroke="${C.grid}" stroke-width="1"/>`;
  for (let gy = 0; gy <= H; gy += 24) g += `<line x1="0" x2="${W}" y1="${gy}" y2="${gy}" stroke="${C.grid}" stroke-width="1"/>`;
  const lbl = (x0, y0, t, fill = C.ink3, anchor = "start") => `<text x="${x0}" y="${y0}" font-family="${mono}" font-size="13" letter-spacing="1.6" fill="${fill}" text-anchor="${anchor}">${e(t.toUpperCase())}</text>`;
  g += lbl(56, 64, "whizzfer · run card") + lbl(W - 56, 64, x.date, C.ink3, "end");
  g += `<text x="56" y="112" font-family="${sans}" font-size="34" font-weight="700" fill="${C.ink}">${e(x.model)} <tspan fill="${C.ink3}" font-weight="500">on ${e(x.gpus)}</tspan></text>`;
  g += lbl(56, 178, x.temperature === 0 ? "generation · greedy" : `generation · temp ${fmt(x.temperature, 2)}`);
  g += `<text x="52" y="282" font-family="${sans}" font-size="120" font-weight="700" fill="${C.live}" letter-spacing="-4">${e(fmt(x.tps, 1))}<tspan dx="16" font-size="30" font-weight="500" fill="${C.ink2}" letter-spacing="0">tok/s</tspan></text>`;
  if (x.rates.length > 1) {
    const mx = niceMax(Math.max(...x.rates) * 1.1), x0 = 56, w = 520, y0 = 300, h = 56;
    const pts = x.rates.map((v, i) => `${(x0 + (i / (x.rates.length - 1)) * w).toFixed(1)},${(y0 + h - (v / mx) * h).toFixed(1)}`).join(" ");
    g += `<line x1="${x0}" x2="${x0 + w}" y1="${y0 + h}" y2="${y0 + h}" stroke="${C.line}"/><polyline points="${pts}" fill="none" stroke="${C.live}" stroke-width="2" stroke-linejoin="round"/>`;
  }
  const mets = [
    ["reply", `${fmt(x.tokens)} tok`],
    ["first token", x.ttft != null ? `${fmt(x.ttft, 0)} ms` : "–"],
    ["prompt", `${fmt(x.prompt)} tok`],
    ["drafting", x.mode.toLowerCase()],
    ["tokens / pass", fmt(x.tpp, 2)],
    ["drafts kept", x.kept == null ? "–" : `${fmt(x.kept, 0)}%`],
  ];
  mets.forEach(([k, v], i) => {
    const cx = 660 + (i % 2) * 250, cy = 176 + Math.floor(i / 2) * 66;
    g += lbl(cx, cy, k) + `<text x="${cx}" y="${cy + 30}" font-family="${sans}" font-size="28" font-weight="600" fill="${C.ink}">${e(v)}</text>`;
  });
  const hk = Object.keys(x.hist.h).map(Number).filter((k) => x.hist.h[k] > 0).sort((a, b) => a - b).slice(0, 6);
  const hmax = Math.max(1, ...Object.values(x.hist.h));
  if (hk.length) {
    g += lbl(56, 404, "tokens per verify pass");
    hk.forEach((k, i) => {
      const y = 418 + i * 22, w = (360 * x.hist.h[k]) / hmax, pct = x.hist.passes ? (100 * x.hist.h[k]) / x.hist.passes : 0;
      g += `<text x="56" y="${y + 14}" font-family="${mono}" font-size="14" fill="${C.ink2}">${k}</text><rect x="80" y="${y + 3}" width="${w.toFixed(1)}" height="14" rx="2" fill="${C.d}"/>` +
        `<text x="${86 + w}" y="${y + 15}" font-family="${mono}" font-size="13" fill="${C.ink2}">${e(fmt(pct, 0))}%</text>`;
    });
  }
  if (x.split != null) {
    g += lbl(660, 404, "placement · 40 layers + mtp");
    for (let i = 0; i < 41; i++) g += `<rect x="${660 + i * 11.7}" y="418" width="9.7" height="26" rx="1.5" fill="${i === 40 ? "none" : i >= x.split ? C.g1 : C.g0}" ${i === 40 ? `stroke="${C.ink3}" stroke-dasharray="3 2"` : ""}/>`;
    const gs = x.gpus.split(" + ");
    g += `<text x="660" y="466" font-family="${mono}" font-size="13" fill="${C.ink2}"><tspan fill="${C.g0}">■</tspan> ${e(gs[0] || "GPU 0")}  <tspan dx="12" fill="${C.g1}">■</tspan> ${e(gs[1] || "GPU 1")}</text>`;
  } else if (x.engineMeta) {
    g += lbl(660, 404, x.engineMeta.title || "engine");
    g += `<text x="660" y="442" font-family="${sans}" font-size="22" font-weight="600" fill="${C.ink}">${e(x.engineMeta.line1 || "")}</text>`;
    if (x.engineMeta.line2) g += `<text x="660" y="468" font-family="${mono}" font-size="13" fill="${C.ink2}">${e(x.engineMeta.line2)}</text>`;
  }
  const sp = (x.spans || []).filter((s) => s[1]);
  if (sp.length) {
    const per = Math.min(300, Math.max(100, Math.ceil(sp.length / 5))), step = Math.max(1, Math.ceil(sp.length / (per * 5))), cells = [];
    for (let i = 0; i < sp.length; i += step) { const b = sp.slice(i, i + step); cells.push(2 * b.filter((s) => s[1] === "d").length >= b.length); }
    const cw = (W - 112) / per;
    g += lbl(56, 512, `the reply · ${fmt(x.tokens)} tokens · ${fmt(x.drafted, 0)}% drafted`);
    cells.forEach((d, i) => { const r = Math.floor(i / per), c = i % per; g += `<rect x="${(56 + c * cw).toFixed(2)}" y="${524 + r * 13}" width="${Math.max(1, cw - (cw > 6 ? 2 : 1)).toFixed(2)}" height="10" rx="1" fill="${d ? C.d : C.m}"/>`; });
  }
  g += `<line x1="56" x2="${W - 56}" y1="604" y2="604" stroke="${C.line}"/>`;
  const v = x.verified.slice(0, 3).map((r) => `${r.name} ${r.val} ${r.sub.split(" ·")[0]}`).join("   ·   ");
  g += `<text x="56" y="630" font-family="${mono}" font-size="12.5" fill="${x.verified.length ? C.ok : C.ink3}">${e(v || "exactness not measured on this machine yet")}</text>`;
  g += `<text x="56" y="652" font-family="${mono}" font-size="13" fill="${C.ink3}">${e(x.repo ? x.repo.replace(/^https:\/\//, "") : "whizzfer")}${x.commit ? " @ " + e(x.commit) : ""}</text>`;
  g += `<text x="${W - 56}" y="652" font-family="${mono}" font-size="13" fill="${C.ink3}" text-anchor="end">${e(x.ctx ? fmt(x.ctx) + " ctx" : "")}${x.kv8 ? " · int8 kv" : ""}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${g}</svg>`;
}

function cardMarkdown(x) {
  const rows = [
    ["Deployment", `\`${x.deployment}\` (${x.model})`],
    ["Generation", `**${fmt(x.tps, 1)} tok/s** · ${fmt(x.tokens)} tokens · ${x.temperature === 0 ? "greedy" : `temp ${fmt(x.temperature, 2)}`}`],
    ["Drafting", `${x.mode} · ${fmt(x.tpp, 2)} tokens/pass · ${x.kept == null ? "–" : fmt(x.kept, 0) + "%"} drafts kept`],
    ["Prompt", `${fmt(x.prompt)} tokens · first token ${x.ttft != null ? fmt(x.ttft, 0) + " ms" : "–"}`],
    ["Hardware", x.gpus + (x.split != null ? ` (layers 0–${x.split - 1} / ${x.split}–39)` : "")],
    ["Context", `${fmt(x.ctx)}${x.kv8 ? " · int8 KV" : ""}`],
  ];
  const ver = x.verified.map((r) => `| ${r.name} | ${r.val} ${r.sub} |`).join("\n");
  return `**whizzfer** · ${x.model}\n\n| | |\n|---|---|\n` + rows.map(([k, v]) => `| ${k} | ${v} |`).join("\n") +
    (ver ? `\n\n**Exactness (measured on this machine)**\n\n| Check | Result |\n|---|---|\n${ver}` : "") +
    `\n\n${x.repo || "whizzfer"}${x.commit ? ` @ ${x.commit}` : ""}\n`;
}

// ---------------------------------------------------------------- page mount
export function mount(root, r) {
  let depName = r.name || null;
  let depDet = null, sch = null, testsData = null, sessionsData = null;
  let sideOpen = localStorage.getItem("mdl-pg-side") !== "0";
  let sideTab = "params";
  let highlightDrafts = localStorage.getItem("mdl-dview") !== "0";
  let params = Object.assign({ system: "", temperature: 0, top_p: 1, max_tokens: 1024, reasoning: "off" }, savedParams);
  let activeThread = null, activeServerSession = null, pendingImgs = [];
  let busy = false, ctrl = null, stick = true, alive = true;
  let live = { pts: [], rates: [], t0: null, n: 0, ttft: null };
  let sessTimer = null;

  const tipbox = document.getElementById("tipbox");

  function allDeps() { return (state.overview && state.overview.deployments) || []; }
  function servingDeps() { return allDeps().filter((d) => depState(d).running); }
  function curDepObj() {
    const o = depName ? allDeps().find((d) => d.name === depName) : null;
    if (o && depDet && depDet.name === depName) return Object.assign({}, depDet, { status: o.status, installed: o.installed, blocked: o.blocked });
    return o || (depDet && depDet.name === depName ? depDet : null);
  }
  function isReady() { const d = curDepObj(); return !!(d && d.status && d.status.state === "ready"); }
  function visionOn() {
    const d = curDepObj();
    return !!(d && d.status && d.status.engine_features && d.status.engine_features.vision);
  }
  function modesMapFor(d) {
    const st = (d && d.status) || {};
    if (st.modes && Object.keys(st.modes).length) return st.modes;
    if (sch && sch.engine_modes && d && d.engine && sch.engine_modes[d.engine]) return sch.engine_modes[d.engine];
    if (d && d.engine === "mlx") return { auto: "Auto", spec: "Draft", ngram: "N-gram", plain: "Plain" };
    if (d && d.engine === "mlx-cluster") return { auto: "Auto", draft: "Draft", ngram: "N-gram", dflash2: "DFlash-2", mtp: "MTP", off: "Plain" };
    return (sch && sch.modes) || {};
  }
  function modeName(id) {
    const map = modesMapFor(curDepObj());
    if (map && map[id]) return typeof map[id] === "string" ? map[id] : (map[id].label || String(id));
    if (sch && sch.modes && sch.modes[id]) return sch.modes[id].label;
    return id ? String(id) : "Custom";
  }

  function ensureThread() {
    if (!depName) { activeThread = null; return null; }
    const list = getThreads(depName);
    if (activeThread && list.includes(activeThread)) return activeThread;
    if (list.length) { activeThread = list[0]; return activeThread; }
    activeThread = { id: "local_" + threadSeq++, title: "New chat", msgs: [], created: Date.now() / 1000 };
    list.unshift(activeThread);
    return activeThread;
  }

  function newThread() {
    if (!depName || busy) return;
    activeServerSession = null;
    const t = { id: "local_" + threadSeq++, title: "New chat", msgs: [], created: Date.now() / 1000 };
    getThreads(depName).unshift(t);
    activeThread = t;
    pendingImgs = [];
    renderAttach();
    renderConvList();
    renderThread();
    renderSide();
    const ta = $("#pgInput", root); if (ta) ta.focus();
  }

  function pickDep(name, pushHash = false) {
    if (busy && ctrl) ctrl.abort();
    depName = name;
    depDet = null;
    activeThread = null;
    activeServerSession = null;
    pendingImgs = [];
    if (name) {
      ensureThread();
      loadDepDetail(name);
      if (pushHash) go(href("playground", name));
    }
    renderTop();
    renderConvList();
    renderThread();
    renderAttach();
    renderComposerState();
    renderSide();
  }

  async function loadDepDetail(name) {
    try {
      const d = await get(`/api/deployments/${enc(name)}`);
      if (!alive || depName !== name) return;
      depDet = d;
      renderTop();
      renderSide();
    } catch (e) { /* keep overview data */ }
  }

  async function loadSessions() {
    try {
      const j = await get("/api/sessions");
      if (!alive) return;
      sessionsData = j;
      renderConvList();
    } catch (e) { /* ignore */ }
  }

  root.innerHTML = frame({
    top: `<h1>Playground</h1><span class="sp"></span>
      <button type="button" class="select" id="pgDepBtn" style="height:30px;width:auto;max-width:340px;gap:10px"></button>
      <button type="button" class="btn ghost" id="pgCurl">${icon("copy")}Copy as cURL</button>
      <button type="button" class="ibtn" id="pgSideToggle" title="Toggle inspector panel" aria-label="Toggle inspector panel">${icon("panel")}</button>`,
    noScroll: true,
    body: `<div class="pg${sideOpen ? "" : " noside"}" id="pgGrid">
      <div class="pg-list">
        <div class="head"><span id="pgListHead" style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Conversations</span><span class="sp"></span><button type="button" class="ibtn sm" id="pgNew" title="New conversation" aria-label="New conversation">${icon("plus", "sm")}</button></div>
        <div class="conv" id="pgConv"></div>
      </div>
      <div class="pg-chat">
        <div class="thread" id="pgThreadScroll"><div class="thread-inner" id="pgThread"></div></div>
        <div class="composer-wrap">
          <div class="composer" id="pgComposer">
            <div class="attach-row hidden" id="pgAttach"></div>
            <input type="file" id="pgFile" accept="image/*" multiple hidden>
            <textarea id="pgInput" placeholder="Select a serving deployment…" rows="1"></textarea>
            <div class="bar2">
              <button type="button" class="ibtn" id="pgAttachBtn" title="Attach image" aria-label="Attach image">${icon("clip")}</button>
              <button type="button" class="chip" id="pgReasonChip">Reasoning <b>Off</b>${icon("chev-down", "sm")}</button>
              <button type="button" class="chip" id="pgMaxChip">Max <b class="num">1,024</b>${icon("chev-down", "sm")}</button>
              <span style="flex:1"></span>
              <span class="hint" id="pgHint"></span>
              <button type="button" class="send" id="pgSend" title="Send (Enter)" aria-label="Send">${icon("send", "sm")}</button>
            </div>
          </div>
        </div>
      </div>
      <aside class="pg-side">
        <div class="tabs" id="pgSideTabs">
          <button type="button" data-tab="params" class="${sideTab === "params" ? "on" : ""}">Parameters</button>
          <button type="button" data-tab="inspect" class="${sideTab === "inspect" ? "on" : ""}">Inspect</button>
        </div>
        <div class="body" id="pgSideBody"></div>
      </aside>
    </div>`,
  });

  function renderTop() {
    const d = curDepObj();
    const btn = $("#pgDepBtn", root);
    if (!d) {
      btn.innerHTML = `<span class="dot"></span><span class="faint">No deployment</span>${icon("chev-down", "sm chev")}`;
      $("#pgListHead", root).textContent = "Conversations";
      return;
    }
    const s = depState(d);
    btn.innerHTML = `<span class="dot ${s.dot}"></span><span class="mono">${esc(d.name)}</span><span class="faint" style="font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(d.model_label || d.model || "")}</span>${icon("chev-down", "sm chev")}`;
    $("#pgListHead", root).innerHTML = `Conversations on <span class="mono">${esc(d.name)}</span>`;
  }

  function renderConvList() {
    const box = $("#pgConv", root);
    if (!depName) { patchHtml(box, `<div class="faint" style="padding:12px 10px;font-size:12px">Pick a deployment to start chatting.</div>`); return; }
    const locals = getThreads(depName);
    const srv = ((sessionsData && sessionsData.sessions) || []).filter((s) => s.deployment === depName);
    let html = locals.map((t) => {
      const active = !activeServerSession && activeThread && activeThread.id === t.id;
      const n = t.msgs.length;
      return `<button type="button" data-local="${esc(t.id)}" class="${active ? "on" : ""}">
        <span class="ct">${busy && active ? `<span class="dot live"></span>` : ""}<span class="t">${esc(t.title || "New chat")}</span></span>
        <span class="cm num">${n ? `${n} message${n === 1 ? "" : "s"}` : "Empty draft"}</span>
      </button>`;
    }).join("");
    if (srv.length) {
      html += `<div class="clabel">Cached on engine</div>`;
      html += srv.map((s) => {
        const active = activeServerSession && activeServerSession.id === s.id;
        return `<button type="button" data-srv="${esc(s.id)}" class="${active ? "on" : ""}">
          <span class="ct">${s.state === "generating" ? `<span class="dot live"></span>` : s.where === "gpu" ? `<span class="dot ok flat"></span>` : ""}<span class="t">${esc(s.preview || s.id)}</span></span>
          <span class="cm num">${fmt(s.n_tokens || 0)} tok · ${esc(ago(s.last_active))}</span>
        </button>`;
      }).join("");
    }
    patchHtml(box, html);
  }

  function apiContent(m) {
    if (!m.images || !m.images.length) return m.content;
    return [...m.images.map((u) => ({ type: "image_url", image_url: { url: u } })), ...(m.content ? [{ type: "text", text: m.content }] : [])];
  }

  function requestBody(messages, maxTokens, stream) {
    const body = {
      model: depName,
      messages,
      max_tokens: maxTokens,
      stream,
      temperature: Number(params.temperature) || 0,
      top_p: Number(params.top_p == null ? 1 : params.top_p),
    };
    if (stream) body.x_spans = true;
    if (params.reasoning === "off") {
      body.chat_template_kwargs = { enable_thinking: false };
      body.reasoning_effort = "off";
    } else {
      body.chat_template_kwargs = { enable_thinking: true };
      body.reasoning_effort = params.reasoning;
    }
    return body;
  }

  function metaHtml(m) {
    if (m.error) return `<span class="err">${esc(m.error)}</span>`;
    if (m.stopped) return `<span>Stopped · ${fmt(m.nTokens || 0)} tokens</span>`;
    if (m.streaming) {
      const elapsed = live.t0 != null ? performance.now() - live.t0 : 0;
      const tps = live.n > 1 && elapsed > 0 ? ((live.n - 1) * 1000) / elapsed : null;
      return `<span class="dot live"></span>${tps ? `<span class="num"><b>${fmt(tps, 1)}</b> tok/s</span>` : ""}<span class="num">${fmt(m.nTokens || 0)} tokens</span>`;
    }
    if (!m.final) return "";
    const t = m.final.timings || {}, u = m.final.usage || {}, d = t.drafting;
    const acc = d ? (d.accept_rate != null ? d.accept_rate : d.drafts_kept) : null;
    const kept = acc != null ? Math.round(acc <= 1 ? 100 * acc : acc) : null;
    const hasSpans = !!(m.spans && m.spans.length);
    const modeTag = t.mode === "batch" ? "Batch" : (t.mode && t.mode !== "plain" && t.mode !== "off" ? modeName(t.mode) : "");
    return `${t.predicted_per_second != null ? `<span class="num"><b>${fmt(t.predicted_per_second, 1)}</b> tok/s</span>` : ""}
      ${u.completion_tokens != null ? `<span class="num">${fmt(u.completion_tokens)} tokens</span>` : ""}
      ${m.ttft != null ? `<span class="num">${fmt(m.ttft, 0)} ms to first token</span>` : ""}
      ${modeTag ? `<span class="badge plain" style="height:18px;font-size:11px">${esc(modeTag)}</span>` : ""}
      ${d && d.tokens_per_pass != null ? `<span class="num">${fmt(d.tokens_per_pass, 2)} tok/pass${kept != null ? ` · ${kept}% kept` : ""}</span>` : ""}
      ${d && d.ngram_accepted ? `<span class="num">n-gram ${fmt(d.ngram_accepted)}</span>` : ""}
      ${d && d.draft_accepted ? `<span class="num">draft ${fmt(d.draft_accepted)}</span>` : ""}
      ${d && d.zero_replay_commits ? `<span class="num">0-replay ${fmt(d.zero_replay_commits)}</span>` : ""}
      <span class="sp"></span>
      <span class="acts">
        ${hasSpans ? `<span class="seg" style="margin-right:4px"><button type="button" data-view="text" class="${m.view !== "draft" ? "on" : ""}" style="height:20px;padding:0 7px;font-size:11.5px">Text</button><button type="button" data-view="draft" class="${m.view === "draft" ? "on" : ""}" style="height:20px;padding:0 7px;font-size:11.5px">Tokens</button></span>` : ""}
        <button type="button" class="ibtn sm" data-card title="Export run card" aria-label="Export run card">${icon("share", "sm")}</button>
        <button type="button" class="ibtn sm" data-copy-reply title="Copy reply" aria-label="Copy reply">${icon("copy", "sm")}</button>
        <button type="button" class="ibtn sm" data-regen title="Regenerate" aria-label="Regenerate">${icon("retry", "sm")}</button>
      </span>`;
  }

  function renderMsgHtml(m, idx) {
    if (m.role === "compare") {
      return `<div class="panel" data-midx="${idx}"><div class="panel-head"><h3>Drafting modes</h3><span class="sub">Last prompt comparison</span></div><div style="padding:14px 18px" class="cmp-body">${m.html || ""}</div></div>`;
    }
    if (m.role === "user") {
      const imgs = m.images && m.images.length ? `<div class="uimgs">${m.images.map((u) => `<img src="${esc(u)}" alt="Attachment">`).join("")}</div>` : "";
      return `<div class="msg-user-wrap">${imgs}${m.content ? `<div class="msg-user">${esc(m.content)}</div>` : ""}</div>`;
    }
    const { think, rest, thinkingNow } = splitReasoning(m.content, m.reasoning);
    const thinkOpen = m.thinkPinned != null ? m.thinkPinned : (m.streaming && (thinkingNow || !rest));
    let thinkHtml = "";
    if (think) {
      const dur = m.thinkMs != null ? `Thought for ${fmt(m.thinkMs / 1000, 1)} s` : (m.streaming && (thinkingNow || !rest) ? "Thinking…" : "Thought process");
      thinkHtml = `<button type="button" class="think${thinkOpen ? " open" : ""}" data-think-toggle>${icon("chev-right", "sm")}${esc(dur)}</button>${thinkOpen ? `<div class="think-body">${esc(think)}</div>` : ""}`;
    }
    const useDraft = m.view === "draft" && m.spans && m.spans.length;
    let bodyHtml = "";
    if (useDraft) {
      const c = originCounts(m.spans), n = c.d + c.m + c.p;
      const keyHtml = c.p
        ? `<div class="dkey"><span>Plain decoding · no drafts</span></div>`
        : `<div class="dkey"><span><i></i>Draft accepted ${n ? fmt((100 * c.d) / n, 0) : 0}%</span><span><i class="m"></i>Model token ${n ? fmt((100 * c.m) / n, 0) : 0}%</span><span>Hover to inspect pass</span></div>`;
      bodyHtml = `${keyHtml}${renderTokens(m.spans)}${m.streaming ? `<span class="caret"></span>` : ""}`;
    } else {
      bodyHtml = rest ? renderMd(rest) : (m.streaming && !think ? `<div class="md"><p><span class="caret"></span></p></div>` : "");
      if (m.streaming && rest) {
        if (bodyHtml.endsWith("</p></div>")) bodyHtml = bodyHtml.slice(0, -10) + `<span class="caret"></span></p></div>`;
        else bodyHtml = bodyHtml.replace(/<\/div>$/, `<span class="caret"></span></div>`);
      }
    }
    return `<div class="msg-ai" data-midx="${idx}">${thinkHtml}${bodyHtml}<div class="mmeta">${metaHtml(m)}</div></div>`;
  }

  function renderThread() {
    const box = $("#pgThread", root);
    if (!depName) {
      box.innerHTML = `<div class="pg-empty"><h3>No serving deployments</h3><div style="max-width:420px">Start a deployment from Deployments to chat with it here.</div><div style="margin-top:8px"><a class="btn primary" href="#/deployments">Open deployments</a></div></div>`;
      return;
    }
    if (activeServerSession) {
      const s = activeServerSession;
      box.innerHTML = `<div class="pg-empty">
        <h3>Cached session</h3>
        <div class="mono faint">${esc(s.id)}</div>
        <div class="quote" style="max-width:520px;margin-top:6px;text-align:left">${esc(s.preview || "No preview text recorded.")}</div>
        <div style="max-width:460px;font-size:12.5px">This conversation is cached as KV state on <span class="mono">${esc(depName)}</span> (${fmt(s.n_tokens || 0)} tokens). The server does not persist full message transcripts, so start a new message below to continue talking to this deployment.</div>
        <div style="display:flex;gap:8px;margin-top:8px"><button type="button" class="btn primary" id="pgStartFromSrv">New chat on ${esc(depName)}</button></div>
      </div>`;
      return;
    }
    const t = ensureThread();
    if (!t || !t.msgs.length) {
      const d = curDepObj();
      const ready = isReady();
      const label = d ? (d.model_label || d.model || d.name) : depName;
      box.innerHTML = `<div class="pg-empty">
        <div class="faint" style="font-size:12px">${esc(depName)} · ${ready ? "Ready" : esc(d ? depState(d).label : "Stopped")}</div>
        <h3>${esc(label)}</h3>
        ${!ready ? `<div>This deployment is not serving yet. <a class="link" href="#/deployments/${encodeURIComponent(depName)}">Open deployment</a></div>` : `<div>Send a prompt below or try an example.</div>`}
        <div class="tries">${EXAMPLES.map(([k, txt]) => `<button type="button" class="try" data-try="${esc(txt)}"${!ready || busy ? " disabled" : ""}><b>${esc(k)}</b><span>${esc(txt)}</span></button>`).join("")}</div>
      </div>`;
      return;
    }
    box.innerHTML = t.msgs.map((m, i) => renderMsgHtml(m, i)).join("");
    if (stick) { const sc = $("#pgThreadScroll", root); sc.scrollTop = sc.scrollHeight; }
  }

  function updateOneMsg(idx) {
    const t = activeThread;
    if (!t || !t.msgs[idx]) return;
    const old = $(`#pgThread [data-midx="${idx}"]`, root);
    if (!old) { renderThread(); return; }
    const tmp = document.createElement("div");
    tmp.innerHTML = renderMsgHtml(t.msgs[idx], idx);
    if (tmp.firstElementChild) old.replaceWith(tmp.firstElementChild);
    if (stick) { const sc = $("#pgThreadScroll", root); sc.scrollTop = sc.scrollHeight; }
  }

  function renderAttach() {
    const row = $("#pgAttach", root);
    if (!row) return;
    row.classList.toggle("hidden", !pendingImgs.length);
    row.innerHTML = pendingImgs.map((u, i) => `<div class="att"><img src="${esc(u)}" alt=""><button type="button" data-rm="${i}" title="Remove" aria-label="Remove image">${icon("x", "sm")}</button></div>`).join("");
  }

  function addFiles(files) {
    const imgs = [...(files || [])].filter((f) => f.type && f.type.startsWith("image/"));
    if (!imgs.length) return false;
    if (!visionOn()) {
      toast(isReady() ? "This deployment was loaded without a vision encoder." : "Select a ready deployment with vision support first.", "err");
      return true;
    }
    for (const f of imgs) {
      if (f.size > 32 * 1024 * 1024) { toast(`${f.name}: larger than 32 MB`, "err"); continue; }
      const rd = new FileReader();
      rd.onload = () => { pendingImgs.push(rd.result); renderAttach(); };
      rd.readAsDataURL(f);
    }
    return true;
  }

  function renderComposerState() {
    const ta = $("#pgInput", root), send = $("#pgSend", root), hint = $("#pgHint", root);
    const rChip = $("#pgReasonChip", root), mChip = $("#pgMaxChip", root);
    if (ta) ta.placeholder = depName ? `Message ${depName}…` : "Select a serving deployment…";
    if (rChip) {
      const rl = (REASON_OPTS.find(([v]) => v === params.reasoning) || REASON_OPTS[0])[1];
      rChip.innerHTML = `Reasoning <b>${esc(rl)}</b>${icon("chev-down", "sm")}`;
    }
    if (mChip) mChip.innerHTML = `Max <b class="num">${fmt(params.max_tokens || 1024)}</b>${icon("chev-down", "sm")}`;
    if (send) {
      send.innerHTML = icon(busy ? "stop" : "send", busy ? "sm fill" : "sm");
      send.title = busy ? "Stop" : "Send (Enter)";
      send.disabled = busy ? !ctrl : !isReady();
    }
    if (hint) hint.textContent = busy ? "Generating…" : isReady() ? "Enter to send" : "Not serving";
  }

  function lastAssistantMsg() {
    const t = activeThread;
    if (!t) return null;
    for (let i = t.msgs.length - 1; i >= 0; i--) if (t.msgs[i].role === "assistant" && (t.msgs[i].final || (t.msgs[i].spans && t.msgs[i].spans.length))) return t.msgs[i];
    return null;
  }

  function renderSide() {
    const body = $("#pgSideBody", root);
    if (!body) return;
    $$("#pgSideTabs button", root).forEach((b) => b.classList.toggle("on", b.dataset.tab === sideTab));
    if (sideTab === "params") {
      body.innerHTML = `
        <div class="field"><div class="fl"><span>System prompt</span></div><textarea class="input" id="pgSys" placeholder="You are a helpful assistant.">${esc(params.system || "")}</textarea></div>
        <div class="field"><div class="fl"><span>Temperature</span><span class="num" id="pgTempVal">${fmt(params.temperature, 2)}</span></div>${rangeEl(params.temperature, 0, 2, 0.05, `id="pgTemp"`)}<div class="help">0 is greedy and fully repeatable.</div></div>
        <div class="field"><div class="fl"><span>Top-p</span><span class="num" id="pgTopPVal">${fmt(params.top_p, 2)}</span></div>${rangeEl(params.top_p, 0, 1, 0.05, `id="pgTopP"`)}</div>
        <div class="field"><div class="fl"><span>Max tokens</span></div><div class="input-group"><input id="pgMaxTok" type="number" min="1" max="32768" step="64" value="${esc(params.max_tokens)}" class="num"><span class="unit">tokens</span></div></div>
        <div class="field"><div class="fl"><span>Reasoning</span></div>${seg(REASON_OPTS.map(([v, l]) => ({ value: v, label: l })), params.reasoning, { attr: "data-reason" })}</div>`;
      $$("input.range", body).forEach(syncRange);
      return;
    }
    // Inspect tab
    const m = lastAssistantMsg();
    const d = curDepObj();
    const st = (d && d.status) || {};
    const rates = busy && live.rates.length ? live.rates : (m && m.rates) || [];
    const lastTps = busy && live.n > 1 && live.t0 != null
      ? ((live.n - 1) * 1000) / Math.max(1, performance.now() - live.t0)
      : (m && m.final && m.final.timings ? m.final.timings.predicted_per_second : st.decode_tps);
    let h = {}, passes = 0, tpp = null, kept = null;
    if (m && m.spans && m.spans.length) {
      const ph = passHist(m.spans);
      h = ph.h; passes = ph.passes;
      const n = m.spans.filter((x) => x[1] !== "p").length;
      tpp = passes ? n / passes : null;
    }
    if (m && m.final && m.final.timings && m.final.timings.drafting) {
      const dr = m.final.timings.drafting;
      if (dr.tokens_per_pass != null) tpp = dr.tokens_per_pass;
      if (dr.passes != null) passes = dr.passes;
      if (dr.drafts_kept != null) kept = dr.drafts_kept;
    }
    const hTotal = Object.values(h).reduce((a, b) => a + b, 0);
    const maxK = Math.max(3, ...Object.keys(h).map(Number));
    const hKeys = [];
    for (let k = 1; k <= Math.min(8, maxK); k++) if (h[k] || k <= 4) hKeys.push(k);
    const hMax = Math.max(1, ...Object.values(h));

    const ctxMax = st.ctx || (d && d.resolved && (d.resolved.ctx || d.resolved.mlx_ctx)) || 0;
    const ctxUsed = st.position || (m && m.final && m.final.usage ? (m.final.usage.prompt_tokens || 0) + (m.final.usage.completion_tokens || 0) : 0);
    const ctxPct = ctxMax ? Math.min(100, (100 * ctxUsed) / ctxMax) : 0;

    const modeMap = modesMapFor(d);
    const hasModes = Object.keys(modeMap).length > 0;
    const canSwitch = !!(st.can_switch && isReady() && hasModes && !busy);
    const curMode = st.mode || (d && d.engine === "mlx" ? "auto" : d && d.engine === "mlx-cluster" ? "auto" : "confidence");
    const modeOpts = Object.entries(modeMap).map(([id, mo]) => {
      const lbl = typeof mo === "string" ? mo : (mo && mo.label ? mo.label : id);
      return `<option value="${esc(id)}"${id === curMode ? " selected" : ""}>${esc(lbl)}</option>`;
    }).join("");
    const hasUser = !!(activeThread && activeThread.msgs.some((x) => x.role === "user"));

    const isMlx = !!(d && (d.engine === "mlx" || d.engine === "mlx-cluster"));
    const dr = (m && m.final && m.final.timings && m.final.timings.drafting) || st.drafting || {};
    const batch = st.batching || {};
    const ef = st.engine_features || {};
    const accRate = dr.accept_rate != null ? dr.accept_rate : (kept != null ? kept : dr.drafts_kept);
    const accStr = accRate != null ? `${fmt(accRate <= 1 ? 100 * accRate : accRate, 0)}%` : "–";

    const featBadges = [];
    if (ef.dual_cache_spec) featBadges.push(`<span class="badge accent">Dual-cache Spec</span>`);
    if (ef.ngram_lookup) featBadges.push(`<span class="badge plain">0-RAM N-gram</span>`);
    if (ef.continuous_batching) featBadges.push(`<span class="badge accent">Batching</span>`);
    if (ef.vision) featBadges.push(`<span class="badge plain">Vision</span>`);
    if (ef.ssd_kv_park) featBadges.push(`<span class="badge plain">SSD KV</span>`);

    const liveMlx = (depDet && depDet.live) || (d && d.resolved) || {};
    const numDraftVal = liveMlx.mlx_num_draft_tokens != null ? liveMlx.mlx_num_draft_tokens : 5;
    const ngramVal = liveMlx.mlx_ngram_draft_tokens != null ? liveMlx.mlx_ngram_draft_tokens : 8;
    const contBatchOn = liveMlx.mlx_continuous_batching != null ? !!liveMlx.mlx_continuous_batching : !!ef.continuous_batching;
    const mlxLiveHtml = d && d.engine === "mlx" && isReady()
      ? `<div class="field" style="padding-top:10px;border-top:1px solid var(--line);gap:10px">
          <div class="fl"><span>Live MLX controls</span></div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
            <div class="field" style="gap:4px">
              <div class="faint" style="font-size:11.5px">Draft tokens</div>
              <div class="input-group" style="height:28px"><input id="pgMlxDraftN" type="number" min="0" max="16" step="1" class="num" value="${esc(numDraftVal)}"${busy ? " disabled" : ""}></div>
            </div>
            <div class="field" style="gap:4px">
              <div class="faint" style="font-size:11.5px">N-gram tokens</div>
              <div class="input-group" style="height:28px"><input id="pgMlxNgramN" type="number" min="0" max="16" step="1" class="num" value="${esc(ngramVal)}"${busy ? " disabled" : ""}></div>
            </div>
          </div>
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
            <span style="font-size:12px;color:var(--fg-2)">Continuous batching</span>
            ${switchEl(contBatchOn, `id="pgMlxBatch"`, busy)}
          </div>
        </div>`
      : "";

    const mlxStatsHtml = isMlx
      ? `<div class="field" style="padding-top:10px;border-top:1px solid var(--line);gap:8px">
          <div class="fl"><span>MLX telemetry</span><span class="faint mono" style="font-size:11.5px">${esc(dr.mode || st.last_mode || curMode)}</span></div>
          <div class="stat-grid" style="gap:8px 12px">
            <div><div class="l">Accept rate</div><div class="v num" style="font-size:13px">${esc(accStr)}</div></div>
            <div><div class="l">Peak batch</div><div class="v num" style="font-size:13px">${batch.peak_batch_size ? `×${fmt(batch.peak_batch_size)}` : (m && m.final && m.final.timings && m.final.timings.mode === "batch" ? "Batch" : "×1")}</div></div>
            <div><div class="l">N-gram acc / hits</div><div class="v num" style="font-size:13px">${fmt(dr.ngram_accepted || 0)}<small>/ ${fmt(dr.ngram_hits || 0)}</small></div></div>
            <div><div class="l">Draft / 0-replay</div><div class="v num" style="font-size:13px">${fmt(dr.draft_accepted || 0)}<small>· ${fmt(dr.zero_replay_commits || 0)}</small></div></div>
          </div>
          ${featBadges.length ? `<div class="feat-chips" style="margin-top:2px">${featBadges.join("")}</div>` : ""}
        </div>`
      : "";

    body.innerHTML = `
      <div class="field">
        <div class="fl"><span>Speed, this reply</span><span class="num">${lastTps ? `${fmt(lastTps, 1)} tok/s` : "–"}</span></div>
        ${sparkline(rates, { w: 262, h: 56, area: true })}
      </div>
      <div class="field">
        <div class="fl"><span>Tokens per verify pass</span><span class="num">${tpp != null ? fmt(tpp, 2) : "–"}</span></div>
        <div class="hist">${hKeys.map((k) => `<div class="hr"><span>${k} token${k > 1 ? "s" : ""}</span><div class="hb"><i style="width:${((100 * (h[k] || 0)) / hMax).toFixed(1)}%"></i></div><span class="num">${hTotal ? fmt((100 * (h[k] || 0)) / hTotal, 0) + "%" : "–"}</span></div>`).join("")}</div>
        ${passes || accRate != null ? `<div class="help">${passes ? `${fmt(passes)} passes` : ""}${passes && accRate != null ? " · " : ""}${accRate != null ? `${accStr} drafts kept` : ""}</div>` : ""}
      </div>
      <div class="field">
        <div class="fl"><span>Context</span><span class="num">${ctxMax ? `${fmt(ctxUsed)} / ${fmt(ctxMax)}` : "–"}</span></div>
        <div class="bar" style="margin:0;height:6px;border-radius:3px"><i class="a" style="width:${ctxPct.toFixed(1)}%"></i></div>
      </div>
      <div class="field" style="flex-direction:row;align-items:center;justify-content:space-between;gap:12px">
        <div><div style="font-weight:500;font-size:12.5px;color:var(--fg-2)">Highlight drafted tokens</div><div class="help">Tokens drafted and kept by the verify pass</div></div>
        ${switchEl(highlightDrafts, `id="pgDview"`)}
      </div>
      ${hasModes ? `<div class="field">
        <div class="fl"><span>Drafting mode</span></div>
        <select class="select" id="pgMode"${canSwitch ? "" : " disabled"}>${modeOpts}${!(curMode in modeMap) ? `<option value="${esc(curMode)}" selected>${esc(modeName(curMode))}</option>` : ""}</select>
        ${!st.can_switch && depName ? `<div class="help">Live mode switching is not available on this deployment.</div>` : ""}
      </div>` : ""}
      ${mlxStatsHtml}
      ${mlxLiveHtml}
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button type="button" class="btn secondary sm" id="pgCompare"${canSwitch && hasUser ? "" : " disabled"}>Compare modes</button>
        <button type="button" class="btn secondary sm" id="pgExportCard"${m && m.final ? "" : " disabled"}>${icon("download", "sm")}Export run card</button>
      </div>`;
  }

  // ---------------------------------------------------------------- streaming chat send
  function liveTick(now, n) {
    if (n <= 0) return;
    if (live.t0 === null) live.t0 = now;
    live.n = n;
    live.pts.push([now, n]);
    let j = live.pts.length - 1;
    while (j > 0 && now - live.pts[j - 1][0] < 500) j--;
    const a = live.pts[Math.max(0, j - 1)];
    if (now - a[0] > 40) live.rates.push(((n - a[1]) * 1000) / (now - a[0]));
    if (live.rates.length > 120) live.rates.shift();
  }

  async function sendMessage(overrideText, opts = {}) {
    if (busy) { if (ctrl) ctrl.abort(); return; }
    if (!depName || !isReady()) { toast("Start or select a serving deployment first.", "err"); return; }
    const ta = $("#pgInput", root);
    const text = overrideText != null ? String(overrideText).trim() : ta.value.trim();
    const imgs = opts.regen ? [] : pendingImgs.slice();
    if (!opts.regen && !text && !imgs.length) return;
    const t = ensureThread();
    activeServerSession = null;
    if (!opts.regen) {
      ta.value = ""; autosize();
      pendingImgs = []; renderAttach();
      t.msgs.push({ role: "user", content: text, images: imgs });
      if (t.title === "New chat") t.title = (text || "Image prompt").slice(0, 60);
    }
    const history = [];
    if (params.system && params.system.trim()) history.push({ role: "system", content: params.system.trim() });
    for (const m of t.msgs) {
      if (m.role === "user") history.push({ role: "user", content: apiContent(m) });
      else if (m.role === "assistant" && m.content) history.push({ role: "assistant", content: m.content });
    }
    const lastUserText = [...t.msgs].reverse().find((x) => x.role === "user")?.content || "";
    const aiMsg = {
      role: "assistant", content: "", reasoning: "", spans: [], nTokens: 0,
      streaming: true, view: highlightDrafts ? "draft" : "text", prompt: lastUserText,
      final: null, ttft: null, rates: [], thinkMs: null,
    };
    const idx = t.msgs.push(aiMsg) - 1;
    stick = true;
    renderConvList();
    renderThread();

    busy = true;
    ctrl = new AbortController();
    live = { pts: [], rates: [], t0: null, n: 0, ttft: null };
    renderComposerState();
    const t0 = performance.now();
    let tFirst = null, thinkStart = null, lastPaint = 0;

    try {
      const out = await streamChat(requestBody(history, Number(params.max_tokens) || 1024, true), {
        signal: ctrl.signal,
        onEvent(j, acc) {
          const c = j.choices && j.choices[0];
          const delta = c && c.delta;
          if (delta && delta.reasoning_content && thinkStart === null) thinkStart = performance.now();
          if (delta && delta.content && tFirst === null) {
            tFirst = performance.now();
            live.ttft = tFirst - t0;
            if (thinkStart !== null) aiMsg.thinkMs = tFirst - thinkStart;
          }
          aiMsg.content = acc.content;
          aiMsg.reasoning = acc.reasoning;
          aiMsg.spans = acc.spans;
          aiMsg.nTokens = acc.nTokens || aiMsg.nTokens;
          const now = performance.now();
          liveTick(now, aiMsg.nTokens);
          if (now - lastPaint > 55) {
            lastPaint = now;
            updateOneMsg(idx);
            if (sideTab === "inspect") renderSide();
          }
        },
      });
      aiMsg.content = out.content;
      aiMsg.reasoning = out.reasoning;
      aiMsg.spans = out.spans;
      aiMsg.nTokens = out.nTokens;
      aiMsg.final = out.final;
      aiMsg.ttft = tFirst === null ? null : tFirst - t0;
      aiMsg.rates = live.rates.slice();
    } catch (e) {
      if (e.name === "AbortError") aiMsg.stopped = true;
      else aiMsg.error = e.message || String(e);
    } finally {
      aiMsg.streaming = false;
      busy = false;
      ctrl = null;
      updateOneMsg(idx);
      renderConvList();
      renderComposerState();
      renderSide();
      poke();
      loadSessions();
    }
  }

  // ---------------------------------------------------------------- compare drafting modes
  async function runCompare() {
    if (busy || !isReady() || !activeThread) return;
    const lastUser = activeThread.msgs.map((m) => m.role).lastIndexOf("user");
    if (lastUser < 0) return;
    const convo = [];
    if (params.system && params.system.trim()) convo.push({ role: "system", content: params.system.trim() });
    for (const m of activeThread.msgs.slice(0, lastUser + 1)) {
      if (m.role === "user") convo.push({ role: "user", content: apiContent(m) });
      else if (m.role === "assistant" && m.content) convo.push({ role: "assistant", content: m.content });
    }
    const maxTokens = Math.min(Number(params.max_tokens) || 512, 512);
    const dep = curDepObj() || {};
    const st = dep.status || {};
    const prev = st.mode ? { mode: st.mode } : (st.spec != null ? { drafts: st.spec, p_draft: st.p_draft, p_verify: st.p_verify } : null);
    let modesToRun, baseMode;
    if (dep.engine === "mlx") {
      const hasDraft = !!(st.mlx_draft_model || (st.engine_features && st.engine_features.draft_model));
      modesToRun = hasDraft ? ["plain", "ngram", "spec", "auto"] : ["plain", "ngram", "auto"];
      baseMode = "plain";
    } else if (dep.engine === "mlx-cluster") {
      const hasDraft = !!(st.mlx_draft_model || (st.engine_features && st.engine_features.draft_model));
      modesToRun = hasDraft ? ["off", "ngram", "draft", "auto"] : ["off", "ngram", "auto"];
      baseMode = "off";
    } else {
      modesToRun = ["off", "draft1", "draft2", "confidence"];
      baseMode = "off";
    }
    const cmpMsg = { role: "compare", html: `<div class="faint mono">Starting…</div>` };
    const idx = activeThread.msgs.push(cmpMsg) - 1;
    stick = true;
    renderThread();
    busy = true;
    renderComposerState();
    const rows = [];
    try {
      for (const mode of modesToRun) {
        cmpMsg.html = `<div class="faint mono">${esc(modeName(mode))} · warm-up…</div>`;
        updateOneMsg(idx);
        await post(`/api/deployments/${enc(depName)}/live`, { mode });
        await post("/v1/chat/completions", requestBody(convo, 48, false));
        cmpMsg.html = `<div class="faint mono">${esc(modeName(mode))} · running…</div>`;
        updateOneMsg(idx);
        const res = await post("/v1/chat/completions", requestBody(convo, maxTokens, false));
        rows.push({ m: mode, t: res.timings || {}, u: res.usage || {}, text: res.choices && res.choices[0] && res.choices[0].message ? res.choices[0].message.content : "" });
      }
      const best = Math.max(...rows.map((r) => r.t.predicted_per_second || 0));
      const base = rows.find((r) => r.m === baseMode);
      const sameText = rows.every((r) => r.text === rows[0].text);
      cmpMsg.html = `<table class="cmp-tbl"><thead><tr><th>Mode</th><th>tok/s</th><th>vs ${esc(modeName(baseMode).toLowerCase())}</th><th>tok/pass</th><th>Kept</th></tr></thead><tbody>` +
        rows.map((r) => {
          const d = r.t.drafting, tps = r.t.predicted_per_second || 0;
          const acc = d ? (d.accept_rate != null ? d.accept_rate : d.drafts_kept) : null;
          const diff = base && base.t.predicted_per_second ? `${tps >= base.t.predicted_per_second ? "+" : ""}${fmt(100 * (tps / base.t.predicted_per_second - 1), 0)}%` : "–";
          return `<tr class="${tps === best ? "best" : ""}"><td>${esc(modeName(r.m))}</td><td class="num">${fmt(tps, 1)}</td><td class="num">${diff}</td><td class="num">${d ? fmt(d.tokens_per_pass, 2) : "1.00"}</td><td class="num">${acc != null ? fmt(acc <= 1 ? 100 * acc : acc, 0) + "%" : "–"}</td></tr>`;
        }).join("") + `</tbody></table><div class="faint mono" style="margin-top:10px;font-size:11.5px">${fmt(rows[0].u.completion_tokens || 0)} tok each · ${sameText ? `<span class="okc">Replies identical across all ${rows.length} modes</span>` : `<span class="errc">Replies differ</span>`}</div>`;
    } catch (e) {
      cmpMsg.html = `<span class="errc">${esc(e.message)}</span>`;
    } finally {
      if (prev) try { await post(`/api/deployments/${enc(depName)}/live`, prev); } catch (e) { /* ignore */ }
      busy = false;
      updateOneMsg(idx);
      renderComposerState();
      poke();
    }
  }

  // ---------------------------------------------------------------- export run card modal
  async function openRunCard(m) {
    if (!m || !m.final) return;
    if (!testsData) { try { testsData = await get("/api/tests"); } catch (e) { testsData = null; } }
    const d = curDepObj() || {};
    const t = m.final.timings || {}, u = m.final.usage || {}, dr = t.drafting;
    const ev = (depDet && depDet.resolved) || {};
    const st = d.status || {};
    const gpusRaw = (state.overview && state.overview.gpus) || [];
    const gpus = gpusRaw.map((g) => shortGpu(g.name));
    const cl = st.cluster || {};
    const hwLabel = d.engine === "mlx-cluster" && cl.world_size
      ? `${cl.world_size} Macs (${cl.transport || cl.backend || "MLX Cluster"})`
      : (gpus.join(" + ") || "Apple Silicon");
    const c = originCounts(m.spans), n = c.d + c.m + c.p, ph = passHist(m.spans);
    const repo = (sch && sch.repo) || {};
    const acc = dr ? (dr.accept_rate != null ? dr.accept_rate : dr.drafts_kept) : null;
    const engineMeta = d.engine === "mlx"
      ? { title: "apple silicon · local mlx", line1: hwLabel, line2: [st.mlx_draft_model ? `draft: ${st.mlx_draft_model}` : "0-RAM n-gram", st.engine_features && st.engine_features.continuous_batching ? "continuous batching" : ""].filter(Boolean).join(" · ") }
      : d.engine === "mlx-cluster"
        ? { title: "whizzfer cluster · distributed mlx", line1: `${cl.mode || d.parallelism || "auto"} · ${cl.backend || "mlx.distributed"}`, line2: cl.pooled_ram_gb ? `${fmt(cl.pooled_ram_gb, 1)} GB pooled wired RAM` : "" }
        : null;
    const data = {
      deployment: depName,
      model: d.model_label || d.model || depName,
      gpus: hwLabel,
      tps: t.predicted_per_second || 0,
      tokens: u.completion_tokens || 0,
      prompt: u.prompt_tokens || 0,
      ttft: m.ttft,
      tpp: dr ? dr.tokens_per_pass : ph.passes ? (n - c.p) / ph.passes : 1,
      kept: acc != null ? (acc <= 1 ? 100 * acc : acc) : null,
      mode: modeName(t.mode || st.mode),
      ctx: ev.ctx || ev.mlx_ctx || st.ctx || 0,
      kv8: !!ev.kv8 || ev.mlx_kv_bits === "8",
      temperature: Number(params.temperature) || 0,
      drafted: n ? (100 * c.d) / n : 0,
      hist: ph,
      rates: m.rates || [],
      verified: verificationFromTests(testsData),
      commit: repo.commit ? repo.commit.slice(0, 7) : null,
      repo: repo.repo_url || null,
      split: d.engine === "qwen4" ? splitFromTail(depDet && depDet.log_tail) : null,
      engineMeta,
      spans: m.spans || [],
      date: new Date().toLocaleDateString("sv-SE"),
    };
    const svgStr = cardSvg(data);
    const mdStr = cardMarkdown(data);
    const dlg = modal({
      title: "Export run card",
      wide: true,
      body: `<div class="card-preview">${svgStr}</div><div class="faint mono" style="font-size:11.5px">${document.documentElement.dataset.theme === "light" ? "LIGHT" : "DARK"} · 1200 × 675 · FOLLOWS CURRENT THEME</div>`,
      footer: `<button type="button" class="btn ghost" id="rcMd">Copy Markdown</button><button type="button" class="btn secondary" id="rcClip">Copy image</button><button type="button" class="btn primary" id="rcPng">${icon("download", "sm")}Download PNG</button>`,
    });
    const makeBlob = async () => {
      const img = new Image();
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svgStr);
      await img.decode();
      const cv = document.createElement("canvas");
      cv.width = 2400; cv.height = 1350;
      cv.getContext("2d").drawImage(img, 0, 0, 2400, 1350);
      return new Promise((res) => cv.toBlob(res, "image/png"));
    };
    dlg.el.querySelector("#rcMd").onclick = () => copyText(mdStr, null, "Markdown copied");
    dlg.el.querySelector("#rcClip").onclick = async () => {
      if (!window.isSecureContext) { toast("Copying an image needs https or 127.0.0.1; download PNG instead.", "err"); return; }
      try { await navigator.clipboard.write([new ClipboardItem({ "image/png": makeBlob() })]); toast("Image copied"); }
      catch (e) { toast("Could not copy image: " + e.message, "err"); }
    };
    dlg.el.querySelector("#rcPng").onclick = async () => {
      const b = await makeBlob(), a = document.createElement("a");
      a.href = URL.createObjectURL(b);
      a.download = `whizzfer-run-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    };
  }

  // ---------------------------------------------------------------- autosize & events
  function autosize() {
    const ta = $("#pgInput", root);
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = Math.min(260, Math.max(52, ta.scrollHeight)) + "px";
  }

  $("#pgDepBtn", root).addEventListener("click", (e) => {
    const btn = e.currentTarget;
    const deps = allDeps();
    const srv = deps.filter((d) => depState(d).running);
    const stp = deps.filter((d) => !depState(d).running);
    const items = [];
    if (srv.length) {
      items.push({ heading: true, label: "Serving" });
      for (const d of srv) items.push({
        value: d.name,
        html: `<span class="dot ${depState(d).dot}"></span><span class="mono">${esc(d.name)}</span>`,
        sub: d.model_label || d.model,
        checked: d.name === depName,
      });
    }
    if (stp.length) {
      if (srv.length) items.push("-");
      items.push({ heading: true, label: "Stopped" });
      for (const d of stp) items.push({
        value: d.name,
        html: `<span class="dot"></span><span class="mono">${esc(d.name)}</span>`,
        sub: "Stopped",
        checked: d.name === depName,
      });
    }
    if (!items.length) items.push({ value: "__new", label: "Create a deployment…" });
    menu(btn, items, (v) => { if (v === "__new") go("#/new"); else pickDep(v, true); }, { align: "right", minWidth: 260 });
  });

  $("#pgCurl", root).addEventListener("click", (e) => {
    const ep = (state.overview && state.overview.endpoint) || {};
    const base = ep.url || `${location.origin}/v1`;
    const msgs = [];
    if (params.system && params.system.trim()) msgs.push({ role: "system", content: params.system.trim() });
    if (activeThread && activeThread.msgs.length) {
      for (const m of activeThread.msgs) if (m.role === "user" || (m.role === "assistant" && m.content)) msgs.push({ role: m.role, content: m.content });
    } else msgs.push({ role: "user", content: $("#pgInput", root).value.trim() || "Hello" });
    const payload = requestBody(msgs, Number(params.max_tokens) || 1024, false);
    const json = JSON.stringify(payload, null, 2).replace(/'/g, "'\\''");
    const cmd = `curl ${base}/chat/completions \\\n${ep.require_api_key ? `  -H "Authorization: Bearer $WHIZZFER_API_KEY" \\\n` : ""}  -H "Content-Type: application/json" \\\n  -d '${json}'`;
    copyText(cmd, e.currentTarget, "Copied cURL command");
  });

  $("#pgSideToggle", root).addEventListener("click", () => {
    sideOpen = !sideOpen;
    try { localStorage.setItem("mdl-pg-side", sideOpen ? "1" : "0"); } catch (e) { /* ignore */ }
    $("#pgGrid", root).classList.toggle("noside", !sideOpen);
  });

  $("#pgNew", root).addEventListener("click", newThread);

  $("#pgConv", root).addEventListener("click", (e) => {
    const loc = e.target.closest("[data-local]");
    if (loc) {
      if (busy) return;
      activeServerSession = null;
      activeThread = getThreads(depName).find((t) => t.id === loc.dataset.local) || null;
      renderConvList(); renderThread(); renderSide();
      return;
    }
    const srv = e.target.closest("[data-srv]");
    if (srv) {
      if (busy) return;
      activeServerSession = ((sessionsData && sessionsData.sessions) || []).find((s) => s.id === srv.dataset.srv && s.deployment === depName) || null;
      renderConvList(); renderThread();
    }
  });

  $("#pgThreadScroll", root).addEventListener("wheel", (e) => {
    const sc = e.currentTarget;
    if (e.deltaY < 0) stick = false;
    else if (sc.scrollHeight - sc.scrollTop - sc.clientHeight < 60) stick = true;
  }, { passive: true });

  $("#pgThread", root).addEventListener("click", (e) => {
    if (e.target.closest("#pgStartFromSrv")) { newThread(); return; }
    const tr = e.target.closest("[data-try]");
    if (tr && !tr.disabled) { sendMessage(tr.dataset.try); return; }
    const copyCode = e.target.closest("[data-copy-code]");
    if (copyCode) {
      const code = copyCode.closest(".cblock")?.querySelector("code");
      if (code) copyText(code.textContent, copyCode, "Code copied");
      return;
    }
    const msgEl = e.target.closest("[data-midx]");
    if (!msgEl || !activeThread) return;
    const idx = +msgEl.dataset.midx;
    const m = activeThread.msgs[idx];
    if (!m) return;
    if (e.target.closest("[data-think-toggle]")) {
      const curOpen = m.thinkPinned != null ? m.thinkPinned : (m.streaming && !splitReasoning(m.content, m.reasoning).rest);
      m.thinkPinned = !curOpen;
      updateOneMsg(idx);
      return;
    }
    const vBtn = e.target.closest("[data-view]");
    if (vBtn) { m.view = vBtn.dataset.view; updateOneMsg(idx); return; }
    if (e.target.closest("[data-card]")) { openRunCard(m); return; }
    if (e.target.closest("[data-copy-reply]")) { copyText(m.content || "", e.target.closest("[data-copy-reply]"), "Reply copied"); return; }
    if (e.target.closest("[data-regen]") && !busy) {
      activeThread.msgs.splice(idx);
      sendMessage(null, { regen: true });
    }
  });

  // Token pass hover tooltip
  $("#pgThread", root).addEventListener("mouseover", (e) => {
    const tk = e.target.closest(".tk");
    $$(".tk.hl", root).forEach((x) => x.classList.remove("hl"));
    if (!tk) { tipbox.classList.remove("on"); return; }
    const wrap = tk.closest(".tokens");
    const grp = wrap ? $$(".tk", wrap).filter((x) => x.dataset.p === tk.dataset.p) : [tk];
    grp.forEach((x) => x.classList.add("hl"));
    tipbox.textContent = tk.classList.contains("p")
      ? `token ${tk.dataset.p}`
      : `pass ${tk.dataset.p} · ${grp.length} token${grp.length > 1 ? "s" : ""} · ${tk.classList.contains("d") ? "draft accepted" : "model token"}`;
    const rect = tk.getBoundingClientRect();
    tipbox.style.left = Math.min(innerWidth - 260, Math.max(8, rect.left)) + "px";
    tipbox.style.top = Math.max(8, rect.top - 26) + "px";
    tipbox.classList.add("on");
  });
  $("#pgThread", root).addEventListener("mouseleave", () => {
    tipbox.classList.remove("on");
    $$(".tk.hl", root).forEach((x) => x.classList.remove("hl"));
  });

  // Composer events
  const ta = $("#pgInput", root);
  ta.addEventListener("input", autosize);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) sendMessage(); }
  });
  ta.addEventListener("paste", (e) => { if (e.clipboardData && addFiles(e.clipboardData.files)) e.preventDefault(); });
  $("#pgSend", root).addEventListener("click", () => sendMessage());
  $("#pgAttachBtn", root).addEventListener("click", () => {
    if (!visionOn()) { addFiles([{ type: "image/" }]); return; }
    $("#pgFile", root).click();
  });
  $("#pgFile", root).addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  $("#pgAttach", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-rm]");
    if (b) { pendingImgs.splice(+b.dataset.rm, 1); renderAttach(); }
  });
  const composer = $("#pgComposer", root);
  composer.addEventListener("dragover", (e) => { if ([...e.dataTransfer.items].some((i) => i.kind === "file")) { e.preventDefault(); composer.classList.add("drag"); } });
  composer.addEventListener("dragleave", () => composer.classList.remove("drag"));
  composer.addEventListener("drop", (e) => { composer.classList.remove("drag"); if (e.dataTransfer.files.length) { e.preventDefault(); addFiles(e.dataTransfer.files); } });

  $("#pgReasonChip", root).addEventListener("click", (e) => {
    menu(e.currentTarget, REASON_OPTS.map(([v, l]) => ({ value: v, label: l, checked: params.reasoning === v })), (v) => {
      params.reasoning = v; saveParams(params); renderComposerState(); if (sideTab === "params") renderSide();
    });
  });
  $("#pgMaxChip", root).addEventListener("click", (e) => {
    menu(e.currentTarget, MAX_PRESETS.map((n) => ({ value: n, label: `${fmt(n)} tokens`, checked: Number(params.max_tokens) === n })), (v) => {
      params.max_tokens = v; saveParams(params); renderComposerState(); if (sideTab === "params") renderSide();
    });
  });

  // Right panel events
  $("#pgSideTabs", root).addEventListener("click", (e) => {
    const b = e.target.closest("[data-tab]");
    if (b) { sideTab = b.dataset.tab; renderSide(); }
  });
  const sideBody = $("#pgSideBody", root);
  sideBody.addEventListener("input", (e) => {
    const el = e.target;
    if (el.id === "pgSys") { params.system = el.value; saveParams(params); }
    else if (el.id === "pgTemp") { syncRange(el); params.temperature = +el.value; $("#pgTempVal", sideBody).textContent = fmt(params.temperature, 2); saveParams(params); }
    else if (el.id === "pgTopP") { syncRange(el); params.top_p = +el.value; $("#pgTopPVal", sideBody).textContent = fmt(params.top_p, 2); saveParams(params); }
    else if (el.id === "pgMaxTok") { const n = parseInt(el.value, 10); if (n > 0) { params.max_tokens = n; saveParams(params); renderComposerState(); } }
  });
  sideBody.addEventListener("click", (e) => {
    const rb = e.target.closest("[data-reason]");
    if (rb) { params.reasoning = rb.dataset.reason; saveParams(params); renderComposerState(); renderSide(); return; }
    const dv = e.target.closest("#pgDview");
    if (dv) {
      highlightDrafts = !highlightDrafts;
      setSwitch(dv, highlightDrafts);
      try { localStorage.setItem("mdl-dview", highlightDrafts ? "1" : "0"); } catch (x) { /* ignore */ }
      if (activeThread) for (const m of activeThread.msgs) if (m.role === "assistant" && m.spans && m.spans.length) m.view = highlightDrafts ? "draft" : "text";
      renderThread();
      return;
    }
    const mb = e.target.closest("#pgMlxBatch");
    if (mb && !mb.disabled && depName) {
      const next = !mb.classList.contains("on");
      setSwitch(mb, next);
      post(`/api/deployments/${enc(depName)}/live`, { mlx_continuous_batching: next })
        .then(() => { toast(`Continuous batching: ${next ? "on" : "off"}`); poke(); loadDepDetail(depName); })
        .catch((err) => { toast("Could not update batching: " + err.message, "err"); renderSide(); });
      return;
    }
    if (e.target.closest("#pgCompare")) { runCompare(); return; }
    if (e.target.closest("#pgExportCard")) { openRunCard(lastAssistantMsg()); }
  });
  sideBody.addEventListener("change", async (e) => {
    if (e.target.id === "pgMode" && depName) {
      const m = e.target.value;
      try { await post(`/api/deployments/${enc(depName)}/live`, { mode: m }); toast(`Drafting: ${modeName(m)}`); poke(); loadDepDetail(depName); }
      catch (err) { toast("Could not switch mode: " + err.message, "err"); renderSide(); }
    } else if (e.target.id === "pgMlxDraftN" && depName) {
      const n = Math.max(0, Math.min(16, parseInt(e.target.value, 10) || 0));
      try { await post(`/api/deployments/${enc(depName)}/live`, { mlx_num_draft_tokens: n }); toast(`Draft tokens: ${n === 0 ? "Off" : n}`); poke(); loadDepDetail(depName); }
      catch (err) { toast("Could not update draft tokens: " + err.message, "err"); renderSide(); }
    } else if (e.target.id === "pgMlxNgramN" && depName) {
      const n = Math.max(0, Math.min(16, parseInt(e.target.value, 10) || 0));
      try { await post(`/api/deployments/${enc(depName)}/live`, { mlx_ngram_draft_tokens: n }); toast(`N-gram tokens: ${n === 0 ? "Off" : n}`); poke(); loadDepDetail(depName); }
      catch (err) { toast("Could not update n-gram tokens: " + err.message, "err"); renderSide(); }
    }
  });

  // ---------------------------------------------------------------- initial load & ?ask= consumer
  let pendingAsk = null;
  try {
    const raw = sessionStorage.getItem("mdl-ask");
    if (raw) { pendingAsk = JSON.parse(raw); sessionStorage.removeItem("mdl-ask"); }
  } catch (e) { /* ignore */ }
  if (pendingAsk) {
    if (pendingAsk.max && +pendingAsk.max > 0) { params.max_tokens = +pendingAsk.max; saveParams(params); }
    if (pendingAsk.model) depName = pendingAsk.model;
  }

  function autoPickDep() {
    if (depName) return;
    const srv = servingDeps(), all = allDeps();
    if (srv.length) pickDep(srv[0].name);
    else if (all.length) pickDep(all[0].name);
  }

  async function tryRunAsk() {
    if (!pendingAsk || !pendingAsk.text) return;
    if (isReady()) {
      const txt = pendingAsk.text;
      pendingAsk = null;
      await sendMessage(txt);
    } else if (ta && !ta.value) {
      ta.value = pendingAsk.text;
      autosize();
    }
  }

  (async () => {
    sch = await loadSchema().catch(() => null);
    autoPickDep();
    if (depName) { ensureThread(); loadDepDetail(depName); }
    renderTop(); renderConvList(); renderThread(); renderComposerState(); renderSide();
    await loadSessions();
    if (pendingAsk) tryRunAsk();
  })();
  sessTimer = setInterval(() => { if (!document.hidden && depName) loadSessions(); }, 5000);

  let lastReady = null;
  return {
    update() {
      autoPickDep();
      renderTop();
      renderComposerState();
      const rd = isReady();
      if (rd !== lastReady) {
        lastReady = rd;
        if (!busy && activeThread && !activeThread.msgs.length && !activeServerSession) renderThread();
      }
      if (pendingAsk && rd) tryRunAsk();
      if (sideTab === "inspect" && !busy) renderSide();
    },
    route(r2) {
      if (r2.name && r2.name !== depName) pickDep(r2.name, false);
      return true;
    },
    destroy() {
      alive = false;
      clearInterval(sessTimer);
      if (ctrl) try { ctrl.abort(); } catch (e) { /* ignore */ }
      tipbox.classList.remove("on");
    },
  };
}
