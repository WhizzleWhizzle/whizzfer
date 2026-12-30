// Global state: one adaptive poller for /api/overview, plus cached schema. Pages subscribe with on("overview", fn).
import { get } from "./api.js";

const subs = {};
export const state = { overview: null, overviewError: null, schema: null, lastOk: 0 };

export function on(ev, fn) { (subs[ev] = subs[ev] || new Set()).add(fn); return () => subs[ev].delete(fn); }
export function emit(ev, data) { (subs[ev] || []).forEach((fn) => { try { fn(data); } catch (e) { console.error(e); } }); }

let timer = null, inflight = null, boost = 0;

function interval(ov) {
  if (document.hidden) return null;  // paused; resumed by visibilitychange
  if (!ov) return 3000;
  const deps = ov.deployments || [];
  const busy = deps.some((d) => d.status && (d.status.state === "starting" || d.status.state === "stopping" || d.status.activity === "generating" || d.status.activity === "prefill"));
  if (busy || Date.now() < boost) return 200;
  const serving = deps.some((d) => d.status && d.status.state === "ready");
  if (serving) return 400;
  return 4000;
}

export async function refresh() {
  if (inflight) return inflight;
  inflight = (async () => {
    try {
      const ov = await get("/api/overview");
      state.overview = ov; state.overviewError = null; state.lastOk = Date.now();
    } catch (e) {
      state.overviewError = e;
    } finally {
      inflight = null;
    }
    emit("overview", state.overview);
    schedule();
    return state.overview;
  })();
  return inflight;
}

function schedule() {
  clearTimeout(timer);
  const ms = interval(state.overview);
  if (ms != null) timer = setTimeout(refresh, ms);
}

/** poll fast for a while (after start/stop/sending a message) */
export function poke(ms = 8000) { boost = Date.now() + ms; refresh(); }

document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); else clearTimeout(timer); });

export async function schema() {
  if (state.schema) return state.schema;
  state.schema = await get("/api/schema");
  return state.schema;
}

export function deployment(name) { return ((state.overview && state.overview.deployments) || []).find((d) => d.name === name) || null; }
export function servingNames() { const ov = state.overview; return (ov && (ov.serving || (ov.deployments || []).filter((d) => d.status && d.status.state !== "stopped" && d.status.state !== "error").map((d) => d.name))) || []; }
