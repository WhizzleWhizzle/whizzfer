export interface GpuInfo {
  index: number;
  name: string;
  mem_used_mb: number;
  mem_total_mb: number;
  util: number;
  temp_c?: number | null;
  others?: string[];
}

export interface RamInfo {
  total_mb: number;
  free_mb: number;
}

export interface ActiveReq {
  endpoint: string;
  phase: string;
  prompt_tokens: number;
  prefill_ms: number | null;
  completion_tokens: number;
  tok_s: number | null;
  rates: number[];
  pass_hist: Record<string, number>;
  drafting: {
    proposed: number;
    accepted: number;
    passes: number;
    accept_rate: number | null;
    tokens_per_pass: number | null;
  } | null;
}

export interface EngineStatus {
  engine?: string;
  model?: string;
  backend?: string;
  ctx?: number;
  position?: number;
  loaded_s?: number;
  mtp?: boolean;
  spec?: number;
  mode?: string;
  drafts?: number;
  p_draft?: number;
  p_verify?: number;
  m5_effort?: string;
  active?: ActiveReq | null;
  last?: any;
}

export interface UiState {
  engine: "stopped" | "loading" | "ready" | "error";
  external: boolean;
  pid: number | null;
  since_s: number | null;
  port: number;
  loaded_s: number | null;
  loaded_model: "qwen4" | "m5" | null;
  exit_code: number | null;
  log: string[];
  gpus: GpuInfo[];
  engine_ram_mb: number | null;
  ram: RamInfo | null;
  status: EngineStatus | null;
  engine_values: Record<string, any> | null;
  tests_running: boolean;
}

export interface DownloadJob {
  model_id: string;
  dest_dir: string;
  include_vision: boolean;
  status: "preparing" | "downloading" | "completed" | "error" | "cancelled";
  downloaded_bytes: number;
  total_bytes: number;
  speed_bps: number;
  eta_s: number | null;
  current_file: string;
  files_done: number;
  files_total: number;
  error: string | null;
}

export interface ModelCatalogItem {
  id: "qwen4" | "m5";
  name: string;
  subtitle: string;
  source: string;
  size_gb: number;
  vision_gb: number;
  format: string;
  gated: boolean;
  ready: boolean;
  dll_ok: boolean;
  paths: Record<string, string>;
  checks: Record<string, boolean>;
  download: DownloadJob | null;
}

export interface ModelsCatalog {
  active_model: "qwen4" | "m5";
  models: ModelCatalogItem[];
  downloads: Record<string, DownloadJob>;
}

export interface SettingDef {
  key: string;
  label: string;
  group: string;
  kind: "bool" | "int" | "float" | "path" | "text" | "choice";
  default: any;
  help: string;
  apply: "live" | "load" | "server";
  choices?: { value: any; label: string }[];
  lo?: number;
  hi?: number;
  step?: number;
  unit?: string;
  experimental?: boolean;
  advanced?: boolean;
}

export interface SchemaResp {
  groups: [string, string][];
  settings: SettingDef[];
  modes: Record<string, { drafts: number; p_draft: number; p_verify: number; label: string; help: string }>;
  presets: Record<string, { label: string; desc: string; values: Record<string, any> }>;
  config_path: string;
}

export interface StatsSample {
  t: number;
  gpus: { util: number; mem_mb: number }[];
  engine_ram_mb: number | null;
}

export interface StatsResp {
  engine: {
    model?: string;
    requests?: any[];
    totals?: {
      requests: number;
      prompt_tokens: number;
      completion_tokens: number;
      draft_proposed: number;
      draft_accepted: number;
      verify_passes: number;
    };
    active?: ActiveReq | null;
  } | null;
  samples: StatsSample[];
  gpu_names: string[];
  gpu_totals_mb: number[];
}

export interface SpanToken {
  text: string;
  origin: "m" | "d" | "p";
  pass: number;
}

export interface ChatChunkMeta {
  delta: string;
  spans: SpanToken[];
  timings?: any;
  usage?: any;
  origins?: { m: number; d: number; p: number };
  done?: boolean;
}

export class ApiClient {
  baseUrl: string;

  constructor(baseUrl = "http://127.0.0.1:8093") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  private async req<T>(method: string, path: string, body?: any): Promise<T> {
    const init: RequestInit = {
      method,
      headers: method === "POST" ? { "Content-Type": "application/json" } : undefined,
      body: method === "POST" ? JSON.stringify(body ?? {}) : undefined,
    };
    const r = await fetch(this.baseUrl + path, init);
    const txt = await r.text();
    let parsed: any = {};
    try {
      parsed = txt ? JSON.parse(txt) : {};
    } catch {
      parsed = { error: { message: txt || `HTTP ${r.status}` } };
    }
    if (!r.ok) {
      throw new Error(parsed?.error?.message || `HTTP ${r.status}`);
    }
    return parsed as T;
  }

  getState() { return this.req<UiState>("GET", "/api/state"); }
  getSchema() { return this.req<SchemaResp>("GET", "/api/schema"); }
  getConfig() { return this.req<{ saved: Record<string, any>; values: Record<string, any>; error: string | null; path: string }>("GET", "/api/config"); }
  saveConfig(values: Record<string, any>) { return this.req<{ saved: Record<string, any>; values: Record<string, any> }>("POST", "/api/config", { values }); }
  loadEngine(model?: "qwen4" | "m5", settings?: Record<string, any>) {
    return this.req<{ ok: boolean; active_model: string }>("POST", "/api/load", { model, settings });
  }
  unloadEngine() { return this.req<{ ok: boolean }>("POST", "/api/unload", {}); }
  setLive(body: Record<string, any>) { return this.req<any>("POST", "/api/live", body); }

  getModelsCatalog() { return this.req<ModelsCatalog>("GET", "/api/models/catalog"); }
  scanFolder(dir: string, apply = true) { return this.req<any>("POST", "/api/models/scan", { dir, apply }); }
  startDownload(opts: { model_id: "qwen4" | "m5"; dest_dir: string; include_vision?: boolean; hf_token?: string; save_token?: boolean }) {
    return this.req<{ ok: boolean; job: DownloadJob }>("POST", "/api/models/download", opts);
  }
  cancelDownload(model_id: "qwen4" | "m5") {
    return this.req<{ ok: boolean }>("POST", "/api/models/download/cancel", { model_id });
  }

  getStats() { return this.req<StatsResp>("GET", "/api/stats"); }
  getSetup() { return this.req<any>("GET", "/api/setup"); }
  getTests() { return this.req<any>("GET", "/api/tests"); }
  runTests(ids: string[], unload = true) { return this.req<any>("POST", "/api/tests/run", { ids, unload }); }
  stopTests() { return this.req<any>("POST", "/api/tests/stop", {}); }

  async streamChat(
    payload: Record<string, any>,
    onChunk: (c: ChatChunkMeta) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const resp = await fetch(this.baseUrl + "/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, stream: true, x_spans: true }),
      signal,
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      try {
        const j = JSON.parse(errTxt);
        throw new Error(j?.error?.message || `HTTP ${resp.status}`);
      } catch {
        throw new Error(errTxt || `HTTP ${resp.status}`);
      }
    }
    const reader = resp.body?.getReader();
    if (!reader) {
      const full = await resp.text();
      this.parseSseLines(full, onChunk);
      return;
    }
    const dec = new TextDecoder("utf-8");
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const idx = buf.lastIndexOf("\n");
      if (idx !== -1) {
        const ready = buf.slice(0, idx + 1);
        buf = buf.slice(idx + 1);
        this.parseSseLines(ready, onChunk);
      }
    }
    if (buf.trim()) this.parseSseLines(buf, onChunk);
  }

  private parseSseLines(chunk: string, onChunk: (c: ChatChunkMeta) => void) {
    for (const raw of chunk.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line.startsWith("data:")) continue;
      const body = line.slice(5).trim();
      if (!body || body === "[DONE]") {
        if (body === "[DONE]") onChunk({ delta: "", spans: [], done: true });
        continue;
      }
      try {
        const obj = JSON.parse(body);
        const delta = obj?.choices?.[0]?.delta?.content ?? "";
        const rawSpans: any[] = Array.isArray(obj.x_spans) ? obj.x_spans : [];
        const spans: SpanToken[] = rawSpans.map((s) => ({
          text: String(s[0] ?? ""),
          origin: (s[1] === "d" || s[1] === "p" ? s[1] : "m"),
          pass: Number(s[2] ?? 0),
        }));
        onChunk({
          delta,
          spans,
          timings: obj.timings,
          usage: obj.usage,
          origins: obj.x_origins,
        });
      } catch {
        // Ignore partial lines
      }
    }
  }
}
