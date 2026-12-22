export class ApiError extends Error {
  status: number;
  data: Record<string, any>;

  constructor(message: string, status: number, data?: Record<string, any>) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data ?? {};
  }
}

export interface GpuAllocation {
  deployment: string;
  mb: number;
}

export interface GpuInfo {
  index: number;
  name: string;
  mem_used_mb: number;
  mem_total_mb: number;
  util: number;
  temp_c?: number | null;
  unified?: boolean;
  system_ram_mb?: number;
  wired_limit_mb?: number;
  others?: string[];
  allocations?: GpuAllocation[];
}

export interface RamInfo {
  total_mb: number;
  free_mb: number;
  allocations?: GpuAllocation[];
}

export interface PlacementGpu {
  index: number;
  mb: number;
}

export interface DeploymentPlacement {
  gpus: PlacementGpu[];
  ram_mb?: number;
}

export interface EngineFeatures {
  mlx?: boolean;
  vision?: boolean;
  draft_model?: boolean;
  ngram_lookup?: boolean;
  dual_cache_spec?: boolean;
  continuous_batching?: boolean;
  distributed?: boolean;
  cluster?: boolean;
  ssd_kv_park?: boolean;
  multi_session?: boolean;
}

export interface BatchingStats {
  active?: number;
  batches?: number;
  peak_batch_size?: number;
  last_batch_size?: number;
}

export interface DraftingStats {
  mode?: string;
  proposed?: number;
  accepted?: number;
  passes?: number;
  accept_rate?: number | null;
  drafts_kept?: number | null;
  tokens_per_pass?: number | null;
  ngram_hits?: number;
  ngram_accepted?: number;
  draft_accepted?: number;
  rollbacks?: number;
  replays?: number;
  zero_replay_commits?: number;
}

export interface DeploymentClusterStatus {
  mode?: string;
  backend?: string;
  transport?: string;
  world_size?: number;
  split?: string;
  memory_mode?: ClusterMemoryMode | string;
  fast_synch?: boolean;
  degraded?: boolean;
  pooled_ram_gb?: number;
  pooled_ssd_gb?: number;
  ranks?: ClusterShardNode[];
  kv_park?: Record<string, any> | null;
}

export interface DeploymentStatus {
  state: "stopped" | "starting" | "ready" | "stopping" | "error";
  activity: "idle" | "generating" | "prefill" | null;
  uptime_s: number | null;
  loaded_s: number | null;
  decode_tps: number | null;
  prefill_tps: number | null;
  sessions: number;
  requests: number;
  completion_tokens: number;
  prompt_tokens: number;
  reused_tokens: number;
  position: number;
  ctx: number | null;
  exit_code: number | null;
  error: string | null;
  port: number | null;
  placement: DeploymentPlacement | null;
  mode?: string | null;
  modes?: Record<string, string>;
  can_switch?: boolean;
  spec?: boolean;
  drafts?: number | null;
  mtp?: boolean;
  mlx_active_mb?: number | null;
  mlx_draft_model?: string | null;
  engine_features?: EngineFeatures | null;
  batching?: BatchingStats | null;
  drafting?: DraftingStats | null;
  last_mode?: string | null;
  last_batch_size?: number | null;
  cluster?: DeploymentClusterStatus | null;
}

export interface BlockedInfo {
  reason: string;
  conflicts: string[];
}

export interface DeploymentSummary {
  name: string;
  model: string;
  model_label: string;
  variant: string;
  variant_label: string;
  variant_key: string;
  engine: string;
  engine_label: string;
  preset: string | null;
  settings: Record<string, any>;
  gpus: string | number[];
  cluster_nodes?: string[] | "auto";
  parallelism?: string;
  memory_mode?: ClusterMemoryMode | string;
  autostart: boolean;
  created?: number | string | null;
  installed: boolean;
  blocked: BlockedInfo | null;
  status: DeploymentStatus;
}

export interface OverviewClusterSummary {
  enabled?: boolean;
  running?: boolean;
  control_port?: number;
  node_count: number;
  online_count: number;
  online_nodes?: number;
  total_ram_gb?: number;
  pooled_wired_gb: number;
  rdma_ready: boolean;
  warning_count?: number;
}

export interface ClusterHardware {
  chip?: string;
  ram_gb?: number;
  wired_limit_gb?: number;
  wired_used_gb?: number;
  ssd_total_gb?: number;
  ssd_free_gb?: number;
  cpu_cores?: number;
  bw_gbps?: number;
  tb_ports?: string[] | number;
  rdma_devices?: string[];
  rdma_ready?: boolean;
  bridge0_up?: boolean;
  mlx_version?: string;
  mlx_lm_version?: string;
  cluster_rev?: string;
}

export type ClusterMemoryMode = "peak_ram" | "ssd_spill";

export interface ClusterMeasuredLink {
  backend?: string;
  latency_us?: number;
  latency_ms?: number;
  bw_gbps?: number;
  bandwidth_gbps?: number;
  ts?: number;
}

export interface ClusterNode {
  node_id?: string;
  id?: string;
  name: string;
  role: "primary" | "secondary" | string;
  host: string;
  port: number;
  tb_ip?: string | null;
  lan_ip?: string | null;
  fallback_host?: string | null;
  online?: boolean;
  cert_fp?: string;
  status: "online" | "offline" | "pairing" | string;
  latency_ms?: number | null;
  error?: string | null;
  ram_pct?: number;
  ssd_pct?: number;
  cpu_threads?: number;
  hardware?: ClusterHardware;
  version?: {
    cluster_rev?: string;
    mlx_version?: string;
    mlx_lm_version?: string;
  };
  versions?: {
    cluster_rev?: string;
    mlx_version?: string;
    mlx_lm_version?: string;
  };
  measured_link?: ClusterMeasuredLink | null;
}

export interface ClusterPreflightItem {
  level?: "info" | "warn" | "err" | "error" | string;
  severity?: string;
  ok?: boolean;
  title?: string;
  name?: string;
  message?: string;
  detail?: string;
  fix_cmd?: string;
  fix?: string;
}

export interface ClusterShardNode {
  node_id?: string;
  id?: string;
  name?: string;
  layers?: [number, number] | string;
  layer_start?: number;
  layer_end?: number;
  tp_rank?: number;
  split?: string;
  shard?: string;
  weight?: number;
  wired_gb?: number;
  active_wired_gb?: number;
  ram_gb?: number;
  wired_cap_gb?: number;
  cap_gb?: number;
  budget_gb?: number;
  spill_gb?: number;
}

export interface ClusterActiveShard {
  deployment?: string;
  name?: string;
  model?: string;
  parallelism?: string;
  mode?: string;
  backend?: string;
  memory_mode?: ClusterMemoryMode | string;
  per_node?: ClusterShardNode[];
  nodes?: ClusterShardNode[];
  ranks?: ClusterShardNode[];
}

export interface ClusterKvNode {
  node_id?: string;
  id?: string;
  name?: string;
  used_gb?: number;
  used_bytes?: number;
  cap_gb?: number;
  budget_gb?: number;
  sessions?: number;
  path?: string;
}

export interface ClusterKvParking {
  total_used_gb?: number;
  total_bytes?: number;
  nodes?: ClusterKvNode[] | Record<string, ClusterKvNode>;
  per_node?: ClusterKvNode[] | Record<string, ClusterKvNode>;
}

export interface ClusterBenchmarkLink {
  src?: string;
  dst?: string;
  backend?: string;
  latency_us?: number;
  bw_gbps?: number;
}

export interface ClusterResp {
  enabled: boolean;
  control_port: number;
  worker_port?: number;
  version?:
    | string
    | {
        cluster_rev?: string;
        mlx_version?: string;
        mlx_lm_version?: string;
        whizzfer_version?: string;
      };
  nodes: ClusterNode[];
  preflight?:
    | ClusterPreflightItem[]
    | { items?: ClusterPreflightItem[]; checks?: ClusterPreflightItem[]; warnings?: (ClusterPreflightItem | string)[] };
  active_shards?: ClusterActiveShard[];
  kv_parking?: ClusterKvParking;
  last_benchmark?: {
    ts?: number;
    links?: ClusterBenchmarkLink[];
  } | null;
}

export interface ClusterPairTokenResp {
  ok: boolean;
  token: string;
  expires_at?: number;
  primary_url?: string;
  install_cmd?: string;
  install_command?: string;
  join_cmd?: string;
  join_command?: string;
}

export interface ClusterPlanWarningObj {
  level?: "info" | "warn" | "err" | "error" | string;
  title?: string;
  message?: string;
  detail?: string;
}

export type ClusterPlanWarning = string | ClusterPlanWarningObj;

export interface ClusterPlanNode {
  node_id?: string;
  id?: string;
  name?: string;
  rank?: number;
  host?: string;
  layers?: [number, number] | string;
  layer_start?: number;
  layer_end?: number;
  shard?: string;
  split?: string;
  wired_gb?: number;
  ram_gb?: number;
  budget_gb?: number;
  spill_gb?: number;
}

export interface ClusterPlanResp {
  ok?: boolean;
  backend?: string;
  mode?: string;
  parallelism?: string;
  split?: string;
  pooled_wired_gb?: number;
  pooled_ram_gb?: number;
  warnings?: ClusterPlanWarning[];
  per_node?: ClusterPlanNode[];
  ranks?: ClusterPlanNode[];
}

export interface BonjourPeer {
  name: string;
  type?: string;
  domain?: string;
  host?: string;
  port?: number;
  interfaces?: { name: string; type: string }[];
  txt?: Record<string, string>;
}

export interface BonjourPollResp {
  ok: boolean;
  supported?: boolean;
  running?: boolean;
  denied?: boolean;
  peers?: BonjourPeer[];
  error?: string;
}

export interface FitResp {
  fits: boolean;
  estimate?: boolean;
  level: "ok" | "tight" | "bad";
  unified?: boolean;
  wired_budget_mb?: number;
  warnings?: string[];
  need: {
    gpus: PlacementGpu[];
    vram_mb: number;
    ram_mb: number;
    kv_mb?: number;
    ctx?: number;
  };
  free: {
    gpus: { index: number; mb: number; total_mb: number; name: string; unified?: boolean }[];
    ram_mb: number;
    ram_total_mb: number;
  };
  conflicts: string[];
  assigned_gpus: number[];
  reason: string;
}

export interface LogEntry {
  t?: number;
  level?: string;
  src?: string;
  msg: string;
}

export interface DeploymentAddon {
  id: string;
  label: string;
  installed: boolean;
}

export interface DeploymentDetail extends DeploymentSummary {
  resolved: Record<string, any>;
  overrides: Record<string, { value: any; global: any }>;
  live: Record<string, any> | null;
  fit: FitResp | null;
  log_tail: (LogEntry | string)[];
  addons: DeploymentAddon[];
}

export interface EndpointHost {
  host: string;
  label: string;
}

export interface EndpointInfo {
  url: string;
  urls: { url: string; label: string }[];
  port: number;
  hosts: EndpointHost[];
  require_api_key: boolean;
  keys: number;
  error?: string;
}

export interface OverviewTotals {
  sessions: number;
  decode_tps: number;
  requests: number;
  completion_tokens: number;
  prompt_tokens: number;
  reused_tokens: number;
}

/** Gateway-measured averages over recent completed requests. */
export interface RequestStatsAgg {
  requests: number;
  /** Wall-clock time to first token at the gateway (queueing and prompt reading included). */
  avg_ttft_ms: number | null;
  /** Token-weighted decode speed while generating (idle time excluded). */
  avg_decode_tps: number | null;
}

export interface RequestStats {
  window_s: number;
  all: RequestStatsAgg;
  by_deployment: Record<string, RequestStatsAgg>;
}

export interface OverviewResp {
  version: string;
  fake: boolean;
  endpoint: EndpointInfo;
  serving: string[];
  deployments: DeploymentSummary[];
  gpus: GpuInfo[];
  ram: RamInfo | null;
  totals: OverviewTotals;
  /** Absent on older servers. */
  request_stats?: RequestStats;
  cluster?: OverviewClusterSummary;
  tests_running: boolean;
}

export interface EngineMeta {
  id: string;
  label: string;
  available?: boolean;
  description?: string;
}

export interface DownloadJob {
  model_id?: string;
  dest_dir?: string;
  status?: "preparing" | "downloading" | "completed" | "error" | "cancelled" | string;
  state?: string;
  downloaded_bytes?: number;
  bytes?: number;
  total_bytes?: number;
  progress?: number;
  percent?: number;
  speed_bps?: number;
  speed?: number;
  eta_s?: number | null;
  current_file?: string;
  files_done?: number;
  files_total?: number;
  error?: string | null;
}

export interface LibraryVariant {
  id: string;
  key: string;
  label: string;
  format: string;
  size_bytes: number;
  dest_subdir: string;
  engines: EngineMeta[];
  installed: boolean;
  install_paths: Record<string, string>;
  problems: string[];
  used_by: string[];
  fit: {
    fits: boolean;
    level: "ok" | "tight" | "bad";
    reason: string;
    platform_incompatible?: boolean;
    need: FitResp["need"];
  };
  download: DownloadJob | null;
  default_deployment?: { name?: string } | string | null;
}

export interface LibraryAddon {
  id: string;
  key: string;
  label: string;
  size_bytes: number;
  installed: boolean;
  install_paths: Record<string, string>;
  download: DownloadJob | null;
  memory?: Record<string, any> | null;
}

export interface LibraryModel {
  id: string;
  label: string;
  publisher: string;
  license: string;
  modalities: string[];
  params: string;
  context_max: number | null;
  description: string;
  variants: LibraryVariant[];
  addons: LibraryAddon[];
}

export interface LibraryFamily {
  id: string;
  label: string;
  publisher: string;
  platform?: string;
  models: LibraryModel[];
}

export interface MlxModelFit {
  fits: boolean;
  level: "ok" | "tight" | "bad";
  est_gb?: number;
  reason: string;
}

export interface MlxModelInfo {
  id: string;
  key: string;
  repo_id: string;
  label?: string;
  name: string;
  family?: string;
  publisher?: string;
  license?: string;
  params?: string;
  modalities?: string[];
  context_max?: number | null;
  description?: string;
  path: string;
  model_type?: string;
  bits?: number | null;
  is_vlm?: boolean;
  has_tokenizer?: boolean;
  installed?: boolean;
  shards?: number;
  size_bytes: number;
  size_mb?: number;
  role?: "chat" | "draft" | string;
  draft_model?: string | null;
  draft_for?: string[] | string | null;
  recommended_engine?: "mlx" | "mlx-cluster" | string;
  curated?: boolean;
  source?: "models_dir" | "hf_cache" | "download" | "catalog" | string;
  fit?: MlxModelFit | null;
  fit_cluster?: MlxModelFit | null;
  engines: string[];
  used_by?: string[];
  download?: DownloadJob | null;
}

export interface ModelsLibraryResp {
  platform?: string;
  families: LibraryFamily[];
  mlx_models?: MlxModelInfo[];
  hardware: {
    gpus: GpuInfo[];
    ram: RamInfo | null;
    models_dir: string;
    models_dir_free_mb: number | null;
    hf_cache_dir?: string | null;
    hf_cache_free_mb?: number | null;
    cluster?: OverviewClusterSummary | null;
  };
  engines: Record<string, EngineMeta>;
}

export interface SessionInfo {
  id: string;
  deployment: string;
  preview?: string;
  state?: "generating" | "idle" | string;
  where?: "gpu" | "ram" | "ssd" | string;
  n_tokens?: number;
  ctx?: number;
  kv_bytes?: number;
  decode_tps?: number | null;
  prefill_tps?: number | null;
  requests?: number;
  last_active?: number | null;
}

export interface SessionsResp {
  sessions: SessionInfo[];
  budget_gb: number;
  used_bytes: number;
}

export interface ApiKeyRecord {
  id: string;
  label: string;
  masked: string;
  created?: number | string | null;
  last_used?: number | string | null;
}

export interface KeysResp {
  keys: ApiKeyRecord[];
  require_api_key: boolean;
}

export interface WorkspaceResp {
  require_api_key: boolean;
  models_dir: string;
  models_dir_free_mb: number | null;
  session_cache_gb: number;
  engine_base_port: number;
  engine_port: number;
  ui_port: number;
  allowed_hosts: string[];
  hf_token_set: boolean;
  hf_token_masked: string;
  config_path: string;
  restart_needed?: boolean;
}

export interface SettingDef {
  key: string;
  label: string;
  group: string;
  kind: "bool" | "int" | "float" | "path" | "text" | "choice";
  default: any;
  help: string;
  note?: string;
  apply: "live" | "load" | "server";
  choices?: { value: any; label: string }[];
  lo?: number;
  hi?: number;
  step?: number;
  unit?: string;
  experimental?: boolean;
  advanced?: boolean;
  available?: boolean;
  engines?: string[];
}

export interface SchemaResp {
  platform?: string;
  groups: [string, string][];
  settings: SettingDef[];
  modes: Record<string, { drafts: number; p_draft: number; p_verify: number; label: string; help: string }>;
  engine_modes?: Record<string, Record<string, { label: string; help?: string }>>;
  presets: Record<string, { label: string; desc: string; values: Record<string, any>; engines?: string[] }>;
  config_path: string;
  engine_groups?: Record<string, string[]>;
  engines?: Record<string, EngineMeta>;
  repo?: { commit: string | null; repo_url: string | null };
}

export interface StatsSample {
  t: number;
  gpus: { util: number; mem_mb: number }[];
  engine_ram_mb: number | null;
  deployments?: Record<string, { decode_tps: number; mem_mb: number }>;
}

export interface StatsResp {
  engine: {
    model?: string;
    mode?: string;
    mlx_active_mb?: number | null;
    engine_features?: EngineFeatures | null;
    batching?: BatchingStats | null;
    cluster?: DeploymentClusterStatus | null;
    requests?: any[];
    totals?: {
      requests: number;
      prompt_tokens: number;
      completion_tokens: number;
      draft_proposed: number;
      draft_accepted: number;
      verify_passes: number;
    };
    active?: {
      phase?: string;
      predicted_per_second?: number | null;
      tok_s?: number | null;
      rates?: number[];
      pass_hist?: Record<string, number>;
      drafting?: DraftingStats | null;
    } | null;
    drafting?: DraftingStats | null;
  } | null;
  samples: StatsSample[];
  gpu_names?: string[];
  gpu_totals_mb?: number[];
}

export interface SetupResp {
  platform?: string;
  sys_platform?: string;
  python?: string;
  nvidia_smi?: boolean;
  gpus?: { index: number; name: string; mem_total_mb: number; mem_used_mb: number; driver?: string; compute_cap?: string; unified?: boolean; system_ram_mb?: number }[];
  ram?: RamInfo | null;
  packages?: Record<string, string | null>;
  files?: Record<string, { path: string; ok: boolean; problem?: string | null; size_mb?: number; features?: Record<string, boolean> }>;
  checks?: { name: string; ok: boolean; detail: string }[];
}

export interface TestDef {
  id: string;
  name?: string;
  label?: string;
  desc?: string;
  group?: string;
  est_s?: number;
}

export interface TestResult {
  id?: string;
  status?: string;
  summary?: string;
  duration_s?: number;
  metrics?: Record<string, any>;
  lines?: string[];
  t?: number;
}

export interface TestsResp {
  tests: TestDef[];
  state: {
    running: boolean;
    current?: string | null;
    results?: Record<string, TestResult>;
    log?: string[];
  };
  history: TestResult[];
}

export interface SpanToken {
  text: string;
  origin: "m" | "d" | "p";
  pass: number;
}

export interface ChatChunkMeta {
  delta: string;
  reasoningDelta: string;
  spans: SpanToken[];
  nTokens?: number;
  model?: string;
  sessionId?: string;
  timings?: Record<string, any>;
  usage?: Record<string, any>;
  origins?: { m: number; d: number; p: number };
  done?: boolean;
}

function errMsg(j: any, status: number, fallbackText: string): string {
  if (j && j.error) {
    return typeof j.error === "string" ? j.error : j.error.message || JSON.stringify(j.error);
  }
  return j?.message || fallbackText || `HTTP ${status}`;
}

export class ApiClient {
  baseUrl: string;
  apiKey: string;

  constructor(baseUrl = "http://127.0.0.1:8093", apiKey = "") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
  }

  private headers(hasBody: boolean, extra?: Record<string, string>): Record<string, string> {
    const h: Record<string, string> = {};
    if (hasBody) h["Content-Type"] = "application/json";
    if (this.apiKey) h["Authorization"] = `Bearer ${this.apiKey}`;
    if (extra) Object.assign(h, extra);
    return h;
  }

  private async req<T>(method: string, path: string, body?: any): Promise<T> {
    const hasBody = body !== undefined && (method === "POST" || method === "PATCH" || method === "PUT");
    const r = await fetch(this.baseUrl + path, {
      method,
      headers: this.headers(hasBody),
      body: hasBody ? JSON.stringify(body) : undefined,
    });
    const txt = await r.text();
    let parsed: any = {};
    try {
      parsed = txt ? JSON.parse(txt) : {};
    } catch {
      parsed = { error: { message: txt || `HTTP ${r.status}` } };
    }
    if (!r.ok) {
      throw new ApiError(errMsg(parsed, r.status, txt), r.status, parsed);
    }
    return parsed as T;
  }

  // ---- Control plane
  getOverview() {
    return this.req<OverviewResp>("GET", "/api/overview");
  }

  getDeployments() {
    return this.req<{ deployments: DeploymentSummary[]; serving: string[] }>("GET", "/api/deployments");
  }

  getDeployment(name: string) {
    return this.req<DeploymentDetail>("GET", `/api/deployments/${encodeURIComponent(name)}`);
  }

  createDeployment(payload: Record<string, any>) {
    return this.req<{ deployment: DeploymentDetail; started?: boolean; start_error?: string; conflicts?: string[]; fit?: FitResp }>(
      "POST",
      "/api/deployments",
      payload,
    );
  }

  patchDeployment(name: string, payload: Record<string, any>) {
    return this.req<{ deployment: DeploymentDetail; restart_needed: boolean }>(
      "PATCH",
      `/api/deployments/${encodeURIComponent(name)}`,
      payload,
    );
  }

  deleteDeployment(name: string) {
    return this.req<{ ok: boolean }>("DELETE", `/api/deployments/${encodeURIComponent(name)}`);
  }

  startDeployment(name: string, stopConflicts = false) {
    return this.req<{ ok: boolean; deployment: DeploymentSummary }>(
      "POST",
      `/api/deployments/${encodeURIComponent(name)}/start`,
      stopConflicts ? { stop_conflicts: true } : {},
    );
  }

  stopDeployment(name: string) {
    return this.req<{ ok: boolean }>("POST", `/api/deployments/${encodeURIComponent(name)}/stop`, {});
  }

  restartDeployment(name: string) {
    return this.req<{ ok: boolean; deployment: DeploymentSummary }>(
      "POST",
      `/api/deployments/${encodeURIComponent(name)}/restart`,
      {},
    );
  }

  setDeploymentLive(name: string, body: Record<string, any>) {
    return this.req<any>("POST", `/api/deployments/${encodeURIComponent(name)}/live`, body);
  }

  getDeploymentStats(name: string) {
    return this.req<StatsResp>("GET", `/api/deployments/${encodeURIComponent(name)}/stats`);
  }

  getDeploymentLog(name: string, n = 500) {
    return this.req<{ lines: (LogEntry | string)[] }>(
      "GET",
      `/api/deployments/${encodeURIComponent(name)}/log?n=${n}`,
    );
  }

  fitCheck(body: {
    model: string;
    variant: string;
    engine?: string;
    settings?: Record<string, any>;
    preset?: string | null;
    gpus?: string | number[];
    cluster_nodes?: string[] | "auto";
    parallelism?: string;
    memory_mode?: ClusterMemoryMode | string;
    exclude?: string;
  }) {
    return this.req<FitResp>("POST", "/api/fit", body);
  }

  // ---- Library & downloads
  getModels() {
    return this.req<ModelsLibraryResp>("GET", "/api/models");
  }

  startDownload(opts: {
    variant?: string;
    model_id?: string;
    repo_id?: string;
    addon?: string;
    dest_dir?: string;
    include_vision?: boolean;
    hf_token?: string;
    save_token?: boolean;
  }) {
    return this.req<{ ok: boolean; job: DownloadJob }>("POST", "/api/models/download", opts);
  }

  cancelDownload(variantOrId: string, addon?: string, repoId?: string) {
    return this.req<{ ok: boolean }>(
      "POST",
      "/api/models/download/cancel",
      repoId
        ? { repo_id: repoId }
        : addon
        ? { variant: variantOrId, addon }
        : { variant: variantOrId, model_id: variantOrId },
    );
  }

  deleteMlxModel(key: string) {
    return this.req<{ ok: boolean }>("DELETE", `/api/models/mlx/${encodeURIComponent(key)}`);
  }

  // ---- Whizzfer Cluster
  getCluster() {
    return this.req<ClusterResp>("GET", "/api/cluster");
  }

  createClusterPairToken() {
    return this.req<ClusterPairTokenResp>("POST", "/api/cluster/pair/token", {});
  }

  pairClusterManual(body: { host: string; port: number; token: string }) {
    return this.req<{ ok: boolean; node: ClusterNode }>("POST", "/api/cluster/pair/manual", body);
  }

  updateClusterNode(
    nodeId: string,
    body: { role?: string; ram_pct?: number; ssd_pct?: number; cpu_threads?: number; name?: string },
  ) {
    return this.req<{ ok: boolean; node: ClusterNode }>(
      "POST",
      `/api/cluster/nodes/${encodeURIComponent(nodeId)}`,
      body,
    );
  }

  deleteClusterNode(nodeId: string) {
    return this.req<{ ok: boolean }>("DELETE", `/api/cluster/nodes/${encodeURIComponent(nodeId)}`);
  }

  probeClusterNode(nodeId: string) {
    return this.req<{ ok: boolean; node: ClusterNode }>(
      "POST",
      `/api/cluster/nodes/${encodeURIComponent(nodeId)}/probe`,
      {},
    );
  }

  updateClusterNodeWorker(nodeId: string) {
    return this.req<{ ok: boolean; status: string }>(
      "POST",
      `/api/cluster/nodes/${encodeURIComponent(nodeId)}/update`,
      {},
    );
  }

  runClusterBenchmark(nodeIds?: string[]) {
    return this.req<{ ok: boolean; links: ClusterBenchmarkLink[]; ts: number }>(
      "POST",
      "/api/cluster/benchmark",
      nodeIds && nodeIds.length > 0 ? { node_ids: nodeIds } : {},
    );
  }

  planCluster(body: {
    model_ref: string;
    model?: string;
    memory_mode: ClusterMemoryMode | string;
    parallelism: string;
    node_ids?: string[];
    cluster_nodes?: string[] | "auto";
  }) {
    return this.req<ClusterPlanResp>("POST", "/api/cluster/plan", body);
  }

  clusterTuningPlistUrl(ramMb: number, disableBridge0 = true): string {
    return `${this.baseUrl}/api/cluster/tuning.plist?ram_mb=${encodeURIComponent(String(ramMb))}&disable_bridge0=${disableBridge0 ? "1" : "0"}`;
  }

  async getClusterTuningPlist(ramMb: number, disableBridge0 = true): Promise<string> {
    const r = await fetch(this.clusterTuningPlistUrl(ramMb, disableBridge0), {
      method: "GET",
      headers: this.headers(false),
    });
    const txt = await r.text();
    if (!r.ok) {
      throw new ApiError(txt || `HTTP ${r.status}`, r.status);
    }
    return txt;
  }

  addModelsFolder(dir: string) {
    return this.req<{ found: { key: string; label: string; complete: boolean; problems: string[]; paths: Record<string, string> }[]; registered: string[] }>(
      "POST",
      "/api/models/add-folder",
      { dir },
    );
  }

  // ---- Sessions
  getSessions() {
    return this.req<SessionsResp>("GET", "/api/sessions");
  }

  // ---- Keys & workspace
  getKeys() {
    return this.req<KeysResp>("GET", "/api/keys");
  }

  createKey(label: string, key?: string) {
    return this.req<{ id: string; label: string; masked: string; secret: string; created?: number }>(
      "POST",
      "/api/keys",
      key ? { label, key } : { label },
    );
  }

  deleteKey(id: string) {
    return this.req<{ ok: boolean }>("DELETE", `/api/keys/${encodeURIComponent(id)}`);
  }

  getWorkspace() {
    return this.req<WorkspaceResp>("GET", "/api/workspace");
  }

  saveWorkspace(patch: Record<string, any>) {
    return this.req<WorkspaceResp>("POST", "/api/workspace", patch);
  }

  // ---- Schema, stats, setup, tests
  getSchema() {
    return this.req<SchemaResp>("GET", "/api/schema");
  }

  getStats() {
    return this.req<StatsResp>("GET", "/api/stats");
  }

  getSetup() {
    return this.req<SetupResp>("GET", "/api/setup");
  }

  getTests() {
    return this.req<TestsResp>("GET", "/api/tests");
  }

  runTests(ids: string[], unload = true, force = false) {
    return this.req<TestsResp["state"]>("POST", "/api/tests/run", { ids, unload, force });
  }

  stopTests() {
    return this.req<TestsResp["state"]>("POST", "/api/tests/stop", {});
  }

  // ---- Streaming chat over /v1/chat/completions
  async streamChat(
    payload: Record<string, any>,
    onChunk: (c: ChatChunkMeta) => void,
    signal?: AbortSignal,
    sessionId?: string,
    onSessionId?: (id: string) => void,
  ): Promise<void> {
    const extra: Record<string, string> = {};
    if (sessionId) extra["X-Session-Id"] = sessionId;
    const resp = await fetch(this.baseUrl + "/v1/chat/completions", {
      method: "POST",
      headers: this.headers(true, extra),
      body: JSON.stringify({ ...payload, stream: true, x_spans: true }),
      signal,
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      let parsed: any = null;
      try {
        parsed = JSON.parse(errTxt);
      } catch {
        // non-JSON
      }
      throw new ApiError(errMsg(parsed, resp.status, errTxt), resp.status, parsed ?? {});
    }
    const respSessionId = resp.headers?.get?.("X-Session-Id") || resp.headers?.get?.("x-session-id") || "";
    if (respSessionId && onSessionId) {
      onSessionId(respSessionId);
    }
    const reader = resp.body?.getReader();
    if (!reader) {
      const full = await resp.text();
      this.parseSseBlock(full, onChunk);
      return;
    }
    const dec = new TextDecoder("utf-8");
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      for (;;) {
        const sep = buf.match(/\r?\n\r?\n/);
        if (!sep || sep.index == null) break;
        const block = buf.slice(0, sep.index);
        buf = buf.slice(sep.index + sep[0].length);
        this.parseSseBlock(block, onChunk);
      }
    }
    if (buf.trim()) this.parseSseBlock(buf, onChunk);
  }

  private parseSseBlock(block: string, onChunk: (c: ChatChunkMeta) => void) {
    const dataLines: string[] = [];
    for (const raw of block.split(/\r?\n/)) {
      if (raw.startsWith("data:")) {
        dataLines.push(raw.slice(5).replace(/^ /, ""));
      }
    }
    if (dataLines.length === 0) return;
    const body = dataLines.join("\n").trim();
    if (!body) return;
    if (body === "[DONE]") {
      onChunk({ delta: "", reasoningDelta: "", spans: [], done: true });
      return;
    }
    let obj: any;
    try {
      obj = JSON.parse(body);
    } catch {
      return;
    }
    if (obj.error) {
      throw new ApiError(errMsg(obj, 500, "stream error"), 500, obj);
    }
    const d = obj?.choices?.[0]?.delta;
    const delta = typeof d?.content === "string" ? d.content : "";
    const reasoningDelta = typeof d?.reasoning_content === "string" ? d.reasoning_content : "";
    const rawSpans: any[] = Array.isArray(obj.x_spans) ? obj.x_spans : [];
    const spans: SpanToken[] = rawSpans.map((s) => ({
      text: String(s[0] ?? ""),
      origin: s[1] === "d" || s[1] === "p" ? s[1] : "m",
      pass: Number(s[2] ?? 0),
    }));
    onChunk({
      delta,
      reasoningDelta,
      spans,
      nTokens: typeof obj.n_tokens === "number" ? obj.n_tokens : undefined,
      model: typeof obj.model === "string" ? obj.model : undefined,
      timings: obj.timings,
      usage: obj.usage,
      origins: obj.x_origins,
    });
  }
}
