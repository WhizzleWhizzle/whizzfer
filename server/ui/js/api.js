// Fetch wrapper for the control API (/api) and the OpenAI routes (/v1) on this origin.
// An API key (Settings > API keys, or ?key=) is sent as a Bearer token when one is stored: the UI needs no key on
// loopback, but does when it is reached through an allowed host with "require an API key" on.

const KEY_STORE = "mdl-key";

export function getKey() { try { return localStorage.getItem(KEY_STORE) || ""; } catch (e) { return ""; } }
export function setKey(k) { try { k ? localStorage.setItem(KEY_STORE, k) : localStorage.removeItem(KEY_STORE); } catch (e) { /* private mode */ } }

export class ApiError extends Error {
  constructor(message, status, data) { super(message); this.status = status; this.data = data || {}; }
}

function headers(json) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  const k = getKey();
  if (k) h.Authorization = "Bearer " + k;
  return h;
}

function errMessage(j, r) {
  if (!j) return r.statusText || "HTTP " + r.status;
  if (j.error) return typeof j.error === "string" ? j.error : j.error.message || JSON.stringify(j.error);
  return j.message || r.statusText || "HTTP " + r.status;
}

/** request(path, {method, body, signal}) -> parsed JSON; throws ApiError with .status and .data (the JSON body) */
export async function request(path, opts = {}) {
  const method = opts.method || (opts.body === undefined ? "GET" : "POST");
  let r;
  try {
    r = await fetch(path, { method, headers: headers(opts.body !== undefined), body: opts.body === undefined ? undefined : JSON.stringify(opts.body), signal: opts.signal, cache: "no-store" });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("The Modelator server did not answer (" + e.message + ")", 0, { network: true });
  }
  const txt = await r.text();
  let j = null;
  try { j = txt ? JSON.parse(txt) : {}; } catch (e) { j = { raw: txt }; }
  if (!r.ok) {
    const err = new ApiError(errMessage(j, r), r.status, j);
    if (r.status === 401) window.dispatchEvent(new CustomEvent("mdl-unauthorized", { detail: err }));
    throw err;
  }
  return j;
}

export const get = (p, o) => request(p, Object.assign({ method: "GET" }, o));
export const post = (p, body, o) => request(p, Object.assign({ method: "POST", body: body || {} }, o));
export const patch = (p, body, o) => request(p, Object.assign({ method: "PATCH", body: body || {} }, o));
export const del = (p, o) => request(p, Object.assign({ method: "DELETE" }, o));
export const enc = encodeURIComponent;

/**
 * Stream /v1/chat/completions. onEvent(j) gets every parsed SSE JSON chunk (choices[0].delta.content,
 * reasoning_content, x_spans: [[text, origin, pass], ...], n_tokens, and the final chunk's usage + timings).
 * Resolves with {final, content, reasoning, spans, nTokens}. Throws ApiError on HTTP errors, AbortError on abort.
 */
export async function streamChat(body, { signal, onEvent } = {}) {
  let r;
  try {
    r = await fetch("/v1/chat/completions", { method: "POST", headers: headers(true), body: JSON.stringify(Object.assign({ stream: true }, body)), signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("The Modelator server did not answer (" + e.message + ")", 0, { network: true });
  }
  if (!r.ok) {
    const j = await r.json().catch(() => null);
    throw new ApiError(errMessage(j, r), r.status, j);
  }
  const out = { final: null, content: "", reasoning: "", spans: [], nTokens: 0, model: null };
  const rd = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  const handle = (block) => {
    // an SSE event: one or more "data:" lines (other fields ignored)
    const data = block.split(/\r?\n/).filter((l) => l.startsWith("data:")).map((l) => l.slice(5).replace(/^ /, "")).join("\n").trim();
    if (!data || data === "[DONE]") return;
    let j;
    try { j = JSON.parse(data); } catch (e) { return; }
    if (j.error) throw new ApiError(errMessage(j, { statusText: "stream error" }), 500, j);
    const c = j.choices && j.choices[0];
    if (c && c.delta) {
      if (c.delta.content) out.content += c.delta.content;
      if (c.delta.reasoning_content) out.reasoning += c.delta.reasoning_content;
    }
    if (j.x_spans) out.spans.push(...j.x_spans);
    if (j.n_tokens) out.nTokens = j.n_tokens;
    if (j.model) out.model = j.model;
    if (j.usage || j.timings) out.final = j;
    if (onEvent) onEvent(j, out);
  };
  for (;;) {
    const { value, done } = await rd.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.search(/\r?\n\r?\n/)) >= 0) {
      const m = buf.match(/\r?\n\r?\n/);
      const block = buf.slice(0, i);
      buf = buf.slice(i + m[0].length);
      handle(block);
    }
  }
  if (buf.trim()) handle(buf);
  return out;
}
