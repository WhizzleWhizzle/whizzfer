import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import {
  ApiClient,
  ApiError,
  ClusterMemoryMode,
  ClusterNode,
  ClusterPlanResp,
  ClusterPlanWarning,
  EngineMeta,
  FitResp,
  LibraryModel,
  LibraryVariant,
  MlxModelInfo,
  OverviewResp,
  SchemaResp,
} from "../api";
import { showToast } from "../components/Shared";
import { PresetCard, presetsForEngine } from "../components/SettingsForm";
import {
  Badge,
  Banner,
  Btn,
  Dot,
  EmptyState,
  MeterBar,
  MeterSegment,
  PageTop,
  Panel,
  PanelHead,
  Segmented,
  ToggleSwitch,
} from "../components/Ui";
import {
  depColor,
  fmtBytes,
  fmtGbNum,
  fmtNum,
  FONT_MONO,
  FONT_SANS,
  MOTION,
  P,
  RADIUS,
  shortGpu,
} from "../theme";

interface InstalledOption {
  key: string;
  model_id: string;
  model_label: string;
  family_label: string;
  params: string;
  variant: LibraryVariant;
  model: LibraryModel;
}

const NAME_RE = /^[a-z0-9][a-z0-9._-]{0,47}$/;

function slugName(modelId: string, variant: LibraryVariant): string {
  const def = typeof variant.default_deployment === "string"
    ? variant.default_deployment
    : variant.default_deployment?.name;
  const raw = String(def || `${modelId}-${variant.id}`).toLowerCase();
  return raw.replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "deployment";
}

function nodeIdOf(n: { node_id?: string; id?: string }): string {
  return n.node_id || n.id || "";
}

function formatPlanWarning(w: ClusterPlanWarning): string {
  if (!w) return "";
  if (typeof w === "string") return w;
  const parts: string[] = [];
  if (w.message) parts.push(String(w.message));
  if (w.detail) parts.push(String(w.detail));
  if (parts.length === 0 && w.title) parts.push(String(w.title));
  return parts.join(" — ");
}

function uniqueName(base: string, existing: string[]): string {
  const set = new Set(existing);
  if (!set.has(base)) return base;
  for (let i = 2; i < 100; i++) {
    const suf = `-${i}`;
    const cand = base.slice(0, 48 - suf.length) + suf;
    if (!set.has(cand)) return cand;
  }
  return base;
}

export function NewDeploymentView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  schema: () => SchemaResp | null;
  preselectVariantKey?: string;
  initialMlxDraft?: string;
  onCancel: () => void;
  onModels: () => void;
  onCluster?: () => void;
  onCreated: (name: string) => void;
  onRefresh: () => void;
}) {
  const installed = signal<InstalledOption[]>([]);
  const mlxModels = signal<MlxModelInfo[]>([]);
  const clusterNodes = signal<ClusterNode[]>([]);
  const libPlatform = signal<string>("");
  const sourceMode = signal<"mlx" | "mlx-cluster" | "catalog">("catalog");
  const loading = signal(true);
  const loadErr = signal("");

  const selKey = signal("");
  const depName = signal("");
  const nameDirty = signal(false);
  const engine = signal("");
  const presetId = signal<string | null>(null);
  const autostart = signal(false);

  const mlxModelRef = signal("");
  const mlxDraftRef = signal(props.initialMlxDraft || "");
  const mlxSpecMode = signal<"auto" | "spec" | "ngram" | "plain">("auto");
  const mlxNumDraftTokens = signal("5");
  const mlxNgramDraftTokens = signal("8");
  const mlxContinuousBatching = signal(true);
  const mlxCtx = signal("32768");
  const mlxKvBits = signal("none");

  const clusterModelRef = signal("");
  const clusterDraftRef = signal(props.initialMlxDraft || "");
  const clusterSpecMode = signal<"auto" | "spec" | "ngram" | "dflash" | "mtp" | "plain">("auto");
  const clusterMemMode = signal<ClusterMemoryMode>("peak_ram");
  const clusterParallelism = signal<"auto" | "tp" | "pp" | "solo">("auto");
  const clusterCtx = signal("32768");
  const clusterKvBits = signal("none");
  const selectedNodeIds = signal<string[]>([]);
  const clusterPlan = signal<ClusterPlanResp | null>(null);
  const clusterPlanLoading = signal(false);
  const clusterPlanErr = signal("");

  const isDarwin = computed(() => libPlatform() === "darwin" || Boolean(props.ov()?.gpus?.[0]?.unified));
  const installedMlx = computed(() =>
    mlxModels().filter((m) => m.installed === true || m.source === "models_dir" || m.source === "hf_cache"),
  );
  const installedChatMlx = computed(() => {
    const nonDraft = installedMlx().filter((m) => m.role !== "draft");
    return nonDraft.length > 0 ? nonDraft : installedMlx();
  });
  const installedDraftMlx = computed(() => installedMlx().filter((m) => m.role === "draft"));

  const fit = signal<FitResp | null>(null);
  const fitLoading = signal(false);
  const fitErr = signal("");
  const submitting = signal(false);
  const submitErr = signal("");

  const selectedOption = computed(() => installed().find((x) => x.key === selKey()) ?? null);

  const canSubmit = computed(() => {
    if (submitting() || Boolean(nameIssue())) return false;
    if (sourceMode() === "mlx") return Boolean(mlxModelRef().trim());
    if (sourceMode() === "mlx-cluster") return Boolean(clusterModelRef().trim());
    return Boolean(selectedOption() && engine());
  });

  function genericSlug(ref: string): string {
    const tail = String(ref || "").trim().replace(/[\\/]+$/, "").split(/[\\/]/).pop() || "mlx-model";
    return tail.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "mlx-model";
  }

  let planSeq = 0;
  async function runClusterPlan() {
    if (sourceMode() !== "mlx-cluster") return;
    const ref = clusterModelRef().trim();
    if (!ref) {
      clusterPlan.set(null);
      clusterPlanErr.set("");
      return;
    }
    const my = ++planSeq;
    clusterPlanLoading.set(true);
    clusterPlanErr.set("");
    try {
      const ids = selectedNodeIds();
      const res = await props.api().planCluster({
        model_ref: ref,
        model: ref,
        memory_mode: clusterMemMode(),
        parallelism: clusterParallelism(),
        node_ids: ids.length > 0 ? ids : undefined,
        cluster_nodes: ids.length > 0 ? ids : undefined,
      });
      if (my === planSeq) clusterPlan.set(res);
    } catch (e: any) {
      if (my === planSeq) {
        clusterPlan.set(null);
        clusterPlanErr.set(String(e?.message || e));
      }
    } finally {
      if (my === planSeq) clusterPlanLoading.set(false);
    }
  }

  const existingNames = computed(() => (props.ov()?.deployments ?? []).map((d) => d.name));

  const nameIssue = computed(() => {
    const n = depName().trim();
    if (!n) return "Enter a deployment name.";
    if (!NAME_RE.test(n)) return "Use lowercase a–z, 0–9, dot, dash, or underscore (max 48 chars).";
    if (existingNames().includes(n)) return `A deployment named "${n}" already exists.`;
    return "";
  });

  const presets = computed(() => {
    const sc = props.schema();
    const eng = engine();
    if (!sc || !eng) return [];
    return presetsForEngine(sc, eng);
  });

  let fitSeq = 0;
  async function runFit() {
    const mode = sourceMode();
    let payload: any = null;
    if (mode === "mlx") {
      if (!mlxModelRef().trim()) { fit.set(null); return; }
      payload = {
        model: mlxModelRef().trim(),
        variant: "mlx",
        engine: "mlx",
        settings: {
          mlx_model: mlxModelRef().trim(),
          mlx_draft_model: mlxDraftRef().trim(),
          mlx_spec_mode: mlxSpecMode(),
          mlx_num_draft_tokens: Math.max(0, Math.min(16, parseInt(mlxNumDraftTokens(), 10) || 0)),
          mlx_ngram_draft_tokens: Math.max(0, Math.min(16, parseInt(mlxNgramDraftTokens(), 10) || 0)),
          mlx_continuous_batching: mlxContinuousBatching(),
          mlx_ctx: parseInt(mlxCtx(), 10) || 32768,
          mlx_kv_bits: mlxKvBits(),
        },
      };
    } else if (mode === "mlx-cluster") {
      setTimeout(runClusterPlan, 0);
      if (!clusterModelRef().trim()) { fit.set(null); return; }
      const ids = selectedNodeIds();
      payload = {
        model: clusterModelRef().trim(),
        variant: "mlx-cluster",
        engine: "mlx-cluster",
        cluster_nodes: ids.length > 0 ? ids : "auto",
        parallelism: clusterParallelism(),
        memory_mode: clusterMemMode(),
        settings: {
          mlx_model: clusterModelRef().trim(),
          mlx_draft_model: clusterDraftRef().trim(),
          cluster_draft_model: clusterDraftRef().trim(),
          cluster_spec_mode: clusterSpecMode(),
          cluster_memory_mode: clusterMemMode(),
          cluster_parallelism: clusterParallelism(),
          mlx_ctx: parseInt(clusterCtx(), 10) || 32768,
          mlx_kv_bits: clusterKvBits(),
        },
      };
    } else {
      const opt = selectedOption();
      if (!opt) { fit.set(null); return; }
      const sc = props.schema();
      const settings = presetId() && sc?.presets?.[presetId()!] ? { ...sc.presets[presetId()!].values } : {};
      payload = {
        model: opt.model_id,
        variant: opt.variant.id,
        engine: engine() || undefined,
        preset: presetId() || undefined,
        settings,
      };
    }
    const my = ++fitSeq;
    fitLoading.set(true);
    fitErr.set("");
    try {
      const res = await props.api().fitCheck(payload);
      if (my === fitSeq) fit.set(res);
    } catch (e: any) {
      if (my === fitSeq) fitErr.set(String(e?.message || e));
    } finally {
      if (my === fitSeq) fitLoading.set(false);
    }
  }

  function pickOption(opt: InstalledOption) {
    selKey.set(opt.key);
    const engines = opt.variant.engines || [];
    const avail = engines.find((e) => e.available !== false) ?? engines[0];
    engine.set(avail?.id ?? "");
    presetId.set(null);
    if (!nameDirty()) {
      depName.set(uniqueName(slugName(opt.model_id, opt.variant), existingNames()));
    }
    setTimeout(runFit, 0);
  }

  async function loadLibrary() {
    loading.set(true);
    loadErr.set("");
    try {
      const [lib, cl] = await Promise.all([
        props.api().getModels(),
        props.api().getCluster().catch(() => null),
      ]);
      libPlatform.set(lib.platform || "");
      mlxModels.set(lib.mlx_models ?? []);
      const clNodes = cl?.nodes ?? [];
      clusterNodes.set(clNodes);
      const onlineIds = clNodes.filter((n) => n.status === "online").map(nodeIdOf).filter(Boolean);
      selectedNodeIds.set(onlineIds.length > 0 ? onlineIds : clNodes.map(nodeIdOf).filter(Boolean));
      const list: InstalledOption[] = [];
      for (const fam of lib.families || []) {
        for (const m of fam.models || []) {
          for (const v of m.variants || []) {
            if (!v.installed) continue;
            list.push({
              key: v.key,
              model_id: m.id,
              model_label: m.label,
              family_label: fam.label,
              params: m.params,
              variant: v,
              model: m,
            });
          }
        }
      }
      installed.set(list);
      const defaultInstalledMlx =
        (lib.mlx_models ?? []).find((m) => (m.installed === true || m.source === "models_dir" || m.source === "hf_cache") && m.role !== "draft") ||
        (lib.mlx_models ?? []).find((m) => m.installed === true || m.source === "models_dir" || m.source === "hf_cache") ||
        lib.mlx_models?.[0];
      const defaultRef = defaultInstalledMlx?.repo_id || defaultInstalledMlx?.path || "";
      const pre = props.preselectVariantKey || "";
      if (pre.startsWith("mlx:")) {
        sourceMode.set("mlx");
        engine.set("mlx");
        const ref = pre.slice(4) || defaultRef;
        mlxModelRef.set(ref);
        if (props.initialMlxDraft) mlxDraftRef.set(props.initialMlxDraft);
        depName.set(uniqueName(genericSlug(ref || "mlx-local"), existingNames()));
        setTimeout(runFit, 0);
      } else if (pre.startsWith("mlx-cluster:")) {
        sourceMode.set("mlx-cluster");
        engine.set("mlx-cluster");
        const ref = pre.slice("mlx-cluster:".length) || defaultRef;
        clusterModelRef.set(ref);
        if (props.initialMlxDraft) clusterDraftRef.set(props.initialMlxDraft);
        depName.set(uniqueName(genericSlug(ref || "mlx-cluster"), existingNames()));
        setTimeout(runFit, 0);
      } else if (list.length === 0 || (lib.platform === "darwin" && !pre)) {
        sourceMode.set("mlx");
        engine.set("mlx");
        mlxModelRef.set(defaultRef);
        if (props.initialMlxDraft) mlxDraftRef.set(props.initialMlxDraft);
        depName.set(uniqueName(genericSlug(defaultRef || "mlx-local"), existingNames()));
        setTimeout(runFit, 0);
      } else {
        sourceMode.set("catalog");
        const preferred = (pre && list.find((x) => x.key === pre)) || list[0];
        if (preferred) pickOption(preferred);
      }
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    } finally {
      loading.set(false);
    }
  }

  setTimeout(loadLibrary, 0);

  async function submit(start: boolean, stopConflicts: boolean) {
    if (!canSubmit()) return;
    submitting.set(true);
    submitErr.set("");
    try {
      let payload: Record<string, any>;
      if (sourceMode() === "mlx") {
        payload = {
          name: depName().trim(),
          model: mlxModelRef().trim(),
          variant: "mlx",
          engine: "mlx",
          settings: {
            mlx_model: mlxModelRef().trim(),
            mlx_draft_model: mlxDraftRef().trim(),
            mlx_spec_mode: mlxSpecMode(),
            mlx_num_draft_tokens: Math.max(0, Math.min(16, parseInt(mlxNumDraftTokens(), 10) || 0)),
            mlx_ngram_draft_tokens: Math.max(0, Math.min(16, parseInt(mlxNgramDraftTokens(), 10) || 0)),
            mlx_continuous_batching: mlxContinuousBatching(),
            mlx_ctx: parseInt(mlxCtx(), 10) || 32768,
            mlx_kv_bits: mlxKvBits(),
          },
          autostart: autostart(),
          gpus: "auto",
          start,
          stop_conflicts: stopConflicts,
        };
      } else if (sourceMode() === "mlx-cluster") {
        const ids = selectedNodeIds();
        payload = {
          name: depName().trim(),
          model: clusterModelRef().trim(),
          variant: "mlx-cluster",
          engine: "mlx-cluster",
          cluster_nodes: ids.length > 0 ? ids : "auto",
          parallelism: clusterParallelism(),
          memory_mode: clusterMemMode(),
          settings: {
            mlx_model: clusterModelRef().trim(),
            mlx_draft_model: clusterDraftRef().trim(),
            cluster_draft_model: clusterDraftRef().trim(),
            cluster_spec_mode: clusterSpecMode(),
            cluster_memory_mode: clusterMemMode(),
            cluster_parallelism: clusterParallelism(),
            mlx_ctx: parseInt(clusterCtx(), 10) || 32768,
            mlx_kv_bits: clusterKvBits(),
          },
          autostart: autostart(),
          gpus: "auto",
          start,
          stop_conflicts: stopConflicts,
        };
      } else {
        const opt = selectedOption()!;
        const sc = props.schema();
        const settings = presetId() && sc?.presets?.[presetId()!] ? { ...sc.presets[presetId()!].values } : {};
        payload = {
          name: depName().trim(),
          model: opt.model_id,
          variant: opt.variant.id,
          engine: engine(),
          preset: presetId(),
          settings,
          autostart: autostart(),
          gpus: "auto",
          start,
          stop_conflicts: stopConflicts,
        };
      }
      const res = await props.api().createDeployment(payload);
      showToast(start ? `Created and starting ${res.deployment.name}` : `Created ${res.deployment.name}`);
      props.onRefresh();
      props.onCreated(res.deployment.name);
    } catch (e: any) {
      if (e instanceof ApiError && e.status === 409 && e.data?.deployment?.name) {
        showToast(`Created ${e.data.deployment.name}, not started`, "err");
        props.onRefresh();
        props.onCreated(e.data.deployment.name);
        return;
      }
      submitErr.set(String(e?.message || e));
    } finally {
      submitting.set(false);
    }
  }

  function fitGpuSegments(gpuIdx: number, totalMb: number): MeterSegment[] {
    const tot = totalMb || 1;
    const names = props.ov()?.serving ?? [];
    const liveGpu = props.ov()?.gpus.find((g) => g.index === gpuIdx);
    const segs: MeterSegment[] = [];
    for (const a of liveGpu?.allocations ?? []) {
      if (a.mb <= 0) continue;
      segs.push({ key: a.deployment, pct: (100 * a.mb) / tot, color: depColor(a.deployment, names) });
    }
    const needMb = fit()?.need?.gpus?.find((g) => g.index === gpuIdx)?.mb ?? 0;
    if (needMb > 0) {
      segs.push({
        key: "__new",
        pct: (100 * needMb) / tot,
        color: fit()?.fits ? P().accent : P().warn,
        hatched: true,
      });
    }
    return segs;
  }

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        crumb="Deployments"
        onCrumb={props.onCancel}
        title="New deployment"
        right={<Btn label="Cancel" variant="ghost" onPress={props.onCancel} />}
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>
          <If when={Boolean(submitErr())}>
            <Banner tone="err" text={submitErr()} />
          </If>

          <Segmented
            value={sourceMode()}
            onChange={(v) => {
              const mode = v as "mlx" | "mlx-cluster" | "catalog";
              sourceMode.set(mode);
              if (mode === "mlx" || mode === "mlx-cluster") {
                engine.set(mode);
                if (!nameDirty()) {
                  const ref = mode === "mlx" ? (mlxModelRef() || "mlx-local") : (clusterModelRef() || "mlx-cluster");
                  depName.set(uniqueName(genericSlug(ref), existingNames()));
                }
              } else if (installed().length > 0 && !selectedOption()) {
                pickOption(installed()[0]);
              }
              setTimeout(runFit, 0);
            }}
            options={
              isDarwin()
                ? [
                    { value: "mlx", label: "Local MLX", count: installedChatMlx().length || undefined },
                    { value: "mlx-cluster", label: "Whizzfer Cluster", count: clusterNodes().length > 0 ? clusterNodes().filter((n) => n.status === "online").length : undefined },
                    { value: "catalog", label: "CUDA (NVIDIA)", count: installed().length },
                  ]
                : [
                    { value: "catalog", label: "CUDA (NVIDIA)", count: installed().length },
                    { value: "mlx", label: "Local MLX (macOS)" },
                    { value: "mlx-cluster", label: "Whizzfer Cluster", count: clusterNodes().length > 0 ? clusterNodes().filter((n) => n.status === "online").length : undefined },
                  ]
            }
          />

          <If
            when={!loading() && sourceMode() === "catalog" && installed().length === 0}
            else={
              <View style={{ flexDirection: "row", alignItems: "flex-start", gap: 18 }}>
                {/* Left configuration column */}
                <View style={{ flex: 1.35, gap: 16, minWidth: 0 }}>
                  <If when={sourceMode() === "mlx"}>
                    <Panel>
                      <PanelHead title="1. MLX Model" sub="Any Hugging Face MLX repo ID or local folder" />
                      <View style={{ padding: 16, gap: 12 }}>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Hugging Face repo ID or local path
                          </Text>
                          <Input
                            value={mlxModelRef()}
                            onChange={(e) => {
                              mlxModelRef.set(e.value);
                              if (!nameDirty() && e.value.trim()) depName.set(uniqueName(genericSlug(e.value), existingNames()));
                              setTimeout(runFit, 150);
                            }}
                            placeholder="mlx-community/Qwen3.5-9B-MLX-4bit"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                        </View>
                        <If when={installedChatMlx().length > 0}>
                          <View style={{ gap: 5 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                              Installed MLX models
                            </Text>
                            <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
                              <Each of={installedChatMlx()} key={(m) => m.key || m.repo_id}>
                                {(m) => (
                                  <Btn
                                    label={m().label || m().repo_id || m().name}
                                    variant={mlxModelRef() === (m().repo_id || m().path) ? "primary" : "secondary"}
                                    compact={true}
                                    onPress={() => {
                                      const ref = m().repo_id || m().path;
                                      mlxModelRef.set(ref);
                                      if (m().draft_model && !mlxDraftRef()) mlxDraftRef.set(m().draft_model!);
                                      if (!nameDirty()) depName.set(uniqueName(genericSlug(ref), existingNames()));
                                      setTimeout(runFit, 0);
                                    }}
                                  />
                                )}
                              </Each>
                            </View>
                          </View>
                        </If>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Speculative draft model (optional)
                          </Text>
                          <Input
                            value={mlxDraftRef()}
                            onChange={(e) => {
                              mlxDraftRef.set(e.value);
                              setTimeout(runFit, 150);
                            }}
                            placeholder="Optional smaller MLX draft model (e.g. mlx-community/Qwen3.5-0.8B-4bit)"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                          <If when={installedDraftMlx().length > 0}>
                            <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Draft models:</Text>
                              <Each of={installedDraftMlx()} key={(m) => m.key || m.repo_id}>
                                {(m) => {
                                  const ref = () => m().repo_id || m().path;
                                  const active = () => mlxDraftRef() === ref();
                                  return (
                                    <Btn
                                      label={m().label || m().repo_id || m().name}
                                      variant={active() ? "primary" : "secondary"}
                                      compact={true}
                                      onPress={() => {
                                        mlxDraftRef.set(active() ? "" : ref());
                                        setTimeout(runFit, 0);
                                      }}
                                    />
                                  );
                                }}
                              </Each>
                            </View>
                          </If>
                        </View>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Speculative decoding mode
                          </Text>
                          <Segmented
                            value={mlxSpecMode()}
                            onChange={(v) => {
                              mlxSpecMode.set(v as "auto" | "spec" | "ngram" | "plain");
                              setTimeout(runFit, 0);
                            }}
                            options={[
                              { value: "auto", label: "Auto" },
                              { value: "spec", label: "Draft" },
                              { value: "ngram", label: "N-gram (0 RAM)" },
                              { value: "plain", label: "Plain" },
                            ]}
                          />
                        </View>

                        <View style={{ flexDirection: "row", gap: 12 }}>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              Draft tokens (0–16)
                            </Text>
                            <Input
                              value={mlxNumDraftTokens()}
                              onChange={(e) => mlxNumDraftTokens.set(e.value)}
                              placeholder="5"
                              style={{
                                height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                                backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                                color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                              }}
                            />
                          </View>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              N-gram lookup tokens (0–16)
                            </Text>
                            <Input
                              value={mlxNgramDraftTokens()}
                              onChange={(e) => mlxNgramDraftTokens.set(e.value)}
                              placeholder="8"
                              style={{
                                height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                                backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                                color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                              }}
                            />
                          </View>
                        </View>

                        <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
                          <View style={{ gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>
                              Continuous batching
                            </Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                              Batch concurrent decode requests together on Apple Silicon.
                            </Text>
                          </View>
                          <ToggleSwitch checked={mlxContinuousBatching()} onChange={(v) => mlxContinuousBatching.set(v)} />
                        </View>
                        <View style={{ flexDirection: "row", gap: 12 }}>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              Context length
                            </Text>
                            <Input
                              value={mlxCtx()}
                              onChange={(e) => { mlxCtx.set(e.value); setTimeout(runFit, 150); }}
                              placeholder="32768"
                              style={{
                                height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                                backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                                color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                              }}
                            />
                          </View>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              KV cache quantization
                            </Text>
                            <Segmented
                              value={mlxKvBits()}
                              onChange={(v) => { mlxKvBits.set(v); setTimeout(runFit, 0); }}
                              options={[
                                { value: "none", label: "FP16" },
                                { value: "8", label: "8-bit" },
                                { value: "4", label: "4-bit" },
                              ]}
                            />
                          </View>
                        </View>
                      </View>
                    </Panel>
                  </If>

                  <If when={sourceMode() === "mlx-cluster"}>
                    <Panel>
                      <PanelHead
                        title="1. Whizzfer Cluster"
                        sub="Distributed Apple Silicon MLX across Thunderbolt 5 RDMA / Ring TCP"
                        right={
                          <If when={Boolean(props.onCluster)}>
                            <Btn label="Manage Cluster" variant="ghost" compact={true} onPress={() => props.onCluster?.()} />
                          </If>
                        }
                      />
                      <View style={{ padding: 16, gap: 14 }}>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Hugging Face MLX repo ID or local path
                          </Text>
                          <Input
                            value={clusterModelRef()}
                            onChange={(e) => {
                              clusterModelRef.set(e.value);
                              if (!nameDirty() && e.value.trim()) depName.set(uniqueName(genericSlug(e.value), existingNames()));
                              setTimeout(runFit, 180);
                            }}
                            placeholder="mlx-community/DeepSeek-V3-4bit"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                        </View>

                        <If when={installedChatMlx().length > 0}>
                          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
                            <Each of={installedChatMlx()} key={(m) => m.key || m.repo_id}>
                              {(m) => (
                                <Btn
                                  label={m().label || m().repo_id || m().name}
                                  variant={clusterModelRef() === (m().repo_id || m().path) ? "primary" : "secondary"}
                                  compact={true}
                                  onPress={() => {
                                    const ref = m().repo_id || m().path;
                                    clusterModelRef.set(ref);
                                    if (m().draft_model && !clusterDraftRef()) clusterDraftRef.set(m().draft_model!);
                                    if (!nameDirty()) depName.set(uniqueName(genericSlug(ref), existingNames()));
                                    setTimeout(runFit, 0);
                                  }}
                                />
                              )}
                            </Each>
                          </View>
                        </If>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Cluster speculative draft model (optional)
                          </Text>
                          <Input
                            value={clusterDraftRef()}
                            onChange={(e) => {
                              clusterDraftRef.set(e.value);
                              setTimeout(runFit, 180);
                            }}
                            placeholder="Optional smaller MLX draft model"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                          <If when={installedDraftMlx().length > 0}>
                            <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Draft models:</Text>
                              <Each of={installedDraftMlx()} key={(m) => m.key || m.repo_id}>
                                {(m) => {
                                  const ref = () => m().repo_id || m().path;
                                  const active = () => clusterDraftRef() === ref();
                                  return (
                                    <Btn
                                      label={m().label || m().repo_id || m().name}
                                      variant={active() ? "primary" : "secondary"}
                                      compact={true}
                                      onPress={() => {
                                        clusterDraftRef.set(active() ? "" : ref());
                                        setTimeout(runFit, 0);
                                      }}
                                    />
                                  );
                                }}
                              </Each>
                            </View>
                          </If>
                        </View>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Cluster speculative mode
                          </Text>
                          <Segmented
                            value={clusterSpecMode()}
                            onChange={(v) => {
                              clusterSpecMode.set(v as "auto" | "spec" | "ngram" | "dflash" | "mtp" | "plain");
                              setTimeout(runFit, 0);
                            }}
                            options={[
                              { value: "auto", label: "Auto" },
                              { value: "spec", label: "Draft" },
                              { value: "ngram", label: "N-gram" },
                              { value: "dflash", label: "DFlash-2" },
                              { value: "mtp", label: "MTP" },
                              { value: "plain", label: "Plain" },
                            ]}
                          />
                        </View>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Memory Mode
                          </Text>
                          <Segmented
                            value={clusterMemMode()}
                            onChange={(v) => {
                              clusterMemMode.set(v as ClusterMemoryMode);
                              setTimeout(runFit, 0);
                            }}
                            options={[
                              { value: "peak_ram", label: "Peak RAM/GPU Mode" },
                              { value: "ssd_spill", label: "Opt-In SSD Spill Mode" },
                            ]}
                          />
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                            {clusterMemMode() === "peak_ram"
                              ? "Keeps all weights strictly in pooled wired unified RAM for maximum tok/s."
                              : "Allows overflow layers / cold experts to spill onto NVMe SSD when exceeding pooled RAM."}
                          </Text>
                        </View>

                        <If when={clusterMemMode() === "ssd_spill"}>
                          <Banner
                            tone="warn"
                            text="Dense-spill performance warning: Spilling dense weights to NVMe SSD drastically reduces decode speed (often <1–3 tok/s). Prefer Peak RAM/GPU Mode unless the model exceeds pooled wired memory."
                          />
                        </If>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Parallelism
                          </Text>
                          <Segmented
                            value={clusterParallelism()}
                            onChange={(v) => {
                              clusterParallelism.set(v as "auto" | "tp" | "pp" | "solo");
                              setTimeout(runFit, 0);
                            }}
                            options={[
                              { value: "auto", label: "Auto" },
                              { value: "tp", label: "Tensor Parallel (TP)" },
                              { value: "pp", label: "Asymmetric Pipeline (PP)" },
                              { value: "solo", label: "Solo" },
                            ]}
                          />
                        </View>

                        <View style={{ flexDirection: "row", gap: 12 }}>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              Context length
                            </Text>
                            <Input
                              value={clusterCtx()}
                              onChange={(e) => { clusterCtx.set(e.value); setTimeout(runFit, 180); }}
                              placeholder="32768"
                              style={{
                                height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                                backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                                color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                              }}
                            />
                          </View>
                          <View style={{ flex: 1, gap: 6 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                              KV cache quantization
                            </Text>
                            <Segmented
                              value={clusterKvBits()}
                              onChange={(v) => { clusterKvBits.set(v); setTimeout(runFit, 0); }}
                              options={[
                                { value: "none", label: "FP16" },
                                { value: "8", label: "8-bit" },
                                { value: "4", label: "4-bit" },
                              ]}
                            />
                          </View>
                        </View>

                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            {`Cluster Nodes (${selectedNodeIds().length} selected)`}
                          </Text>
                          <If
                            when={clusterNodes().length > 0}
                            else={
                              <Banner
                                tone="warn"
                                text="No cluster nodes found yet. Pair Secondary Macs in the Cluster tab."
                                right={
                                  <If when={Boolean(props.onCluster)}>
                                    <Btn label="Open Cluster" variant="secondary" compact={true} onPress={() => props.onCluster?.()} />
                                  </If>
                                }
                              />
                            }
                          >
                            <View style={{ gap: 6 }}>
                              <Each of={clusterNodes()} key={(n, i) => nodeIdOf(n) || String(i)}>
                                {(node) => {
                                  const nid = () => nodeIdOf(node());
                                  const checked = () => selectedNodeIds().includes(nid());
                                  const ramGb = () => Number(node().hardware?.ram_gb || 0);
                                  const pct = () => Number(node().ram_pct ?? 75);
                                  const capGb = () => (ramGb() > 0 ? ((ramGb() * pct()) / 100).toFixed(0) : String(node().hardware?.wired_limit_gb ?? "—"));
                                  return (
                                    <Button
                                      onPress={() => {
                                        const id = nid();
                                        selectedNodeIds.update((prev) =>
                                          prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
                                        );
                                        setTimeout(runFit, 0);
                                      }}
                                      hoverStyle={{ backgroundColor: checked() ? P()["accent-soft"] : P()["surface-2"] }}
                                      style={{
                                        flexDirection: "row",
                                        alignItems: "center",
                                        justifyContent: "space-between",
                                        gap: 10,
                                        paddingHorizontal: 12,
                                        paddingVertical: 9,
                                        borderRadius: RADIUS.md,
                                        backgroundColor: checked() ? P()["accent-soft"] : "transparent",
                                        borderWidth: 1,
                                        borderColor: checked() ? P()["accent-line"] : P().line,
                                      }}
                                    >
                                      <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flex: 1, minWidth: 0 }}>
                                        <Dot kind={node().status === "online" ? "ok" : "err"} size={6} />
                                        <View style={{ gap: 1, minWidth: 0 }}>
                                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                                            {`${node().name || nid()} (${node().role})`}
                                          </Text>
                                          <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                                            {`${node().hardware?.chip || "Apple Silicon"} · ${capGb()} GB wired cap · ${node().hardware?.rdma_ready ? "TB5 RDMA" : "Ring TCP"}`}
                                          </Text>
                                          <If when={Boolean(node().tb_ip || node().lan_ip || node().fallback_host)}>
                                            <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: P()["fg-3"], numberOfLines: 1 }}>
                                              {[
                                                node().tb_ip ? `TB ${node().tb_ip}` : "",
                                                node().lan_ip ? `LAN ${node().lan_ip}` : "",
                                                node().fallback_host ? `Fallback ${node().fallback_host}` : "",
                                              ]
                                                .filter(Boolean)
                                                .join(" · ")}
                                            </Text>
                                          </If>
                                        </View>
                                      </View>
                                      <Badge label={checked() ? "Selected" : "Off"} tone={checked() ? "accent" : "plain"} />
                                    </Button>
                                  );
                                }}
                              </Each>
                            </View>
                          </If>
                        </View>
                      </View>
                    </Panel>
                  </If>

                  {/* Catalog Model picker */}
                  <If when={sourceMode() === "catalog"}>
                    <Panel>
                      <PanelHead title="1. Model" sub="Choose an installed variant" />
                      <View style={{ padding: 12, gap: 6 }}>
                        <Each of={installed()} key={(x) => x.key}>
                          {(opt) => {
                            const active = () => selKey() === opt().key;
                            return (
                              <Button
                                onPress={() => pickOption(opt())}
                                hoverStyle={{ backgroundColor: active() ? P()["accent-soft"] : P()["surface-2"] }}
                                style={{
                                  flexDirection: "row",
                                  alignItems: "center",
                                  justifyContent: "space-between",
                                  paddingHorizontal: 14,
                                  paddingVertical: 10,
                                  borderRadius: RADIUS.md,
                                  backgroundColor: active() ? P()["accent-soft"] : "transparent",
                                  borderWidth: 1,
                                  borderColor: active() ? P()["accent-line"] : P().line,
                                  transitionProperty: "background-color, border-color",
                                  transitionDuration: MOTION.dur_ms,
                                }}
                              >
                                <View style={{ gap: 2, alignItems: "flex-start" }}>
                                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                                    {`${opt().model_label} · ${opt().variant.label}`}
                                  </Text>
                                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                                    {[
                                      opt().family_label,
                                      opt().params,
                                      opt().variant.format,
                                      opt().variant.size_bytes ? fmtBytes(opt().variant.size_bytes) : "",
                                    ]
                                      .filter(Boolean)
                                      .join(" · ")}
                                  </Text>
                                </View>
                                <If when={active()}>
                                  <Badge label="Selected" tone="accent" />
                                </If>
                              </Button>
                            );
                          }}
                        </Each>
                      </View>
                    </Panel>
                  </If>

                  {/* Name & Engine */}
                  <Panel>
                    <PanelHead title="2. Name and engine" />
                    <View style={{ padding: 16, gap: 14 }}>
                      <View style={{ gap: 6 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                          Deployment name
                        </Text>
                        <Input
                          value={depName()}
                          onChange={(e) => {
                            depName.set(e.value);
                            nameDirty.set(true);
                          }}
                          placeholder="e.g. qwen4-35b"
                          style={{
                            height: 34,
                            paddingHorizontal: 11,
                            borderRadius: RADIUS.md,
                            backgroundColor: P().input,
                            borderWidth: 1,
                            borderColor: nameIssue() && nameDirty() ? P().err : P()["line-strong"],
                            color: P().fg,
                            placeholderColor: P()["fg-3"],
                            fontFamily: FONT_MONO,
                            fontSize: 12.5,
                          }}
                        />
                        <Text
                          style={{
                            fontFamily: FONT_SANS,
                            fontSize: 11.5,
                            color: nameIssue() && nameDirty() ? P().err : P()["fg-3"],
                          }}
                        >
                          {nameIssue() && nameDirty()
                            ? nameIssue()
                            : "Clients pass this exact string as the model field."}
                        </Text>
                      </View>

                      <If when={sourceMode() === "catalog" && (selectedOption()?.variant.engines.length ?? 0) > 0}>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Engine
                          </Text>
                          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>
                            <Each of={selectedOption()?.variant.engines ?? []} key={(e) => e.id}>
                              {(eng: () => EngineMeta) => {
                                const on = () => engine() === eng().id;
                                return (
                                  <Button
                                    disabled={eng().available === false}
                                    onPress={() => {
                                      engine.set(eng().id);
                                      presetId.set(null);
                                      runFit();
                                    }}
                                    style={{
                                      paddingHorizontal: 12,
                                      height: 32,
                                      borderRadius: RADIUS.md,
                                      backgroundColor: on() ? P()["accent-soft"] : P()["surface-2"],
                                      borderWidth: 1,
                                      borderColor: on() ? P()["accent-line"] : P().line,
                                      justifyContent: "center",
                                      opacity: eng().available === false ? 0.45 : 1,
                                    }}
                                  >
                                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: on() ? 600 : 500, color: on() ? P().accent : P().fg }}>
                                      {eng().label}
                                    </Text>
                                  </Button>
                                );
                              }}
                            </Each>
                          </View>
                        </View>
                      </If>

                      <View style={{ height: 1, backgroundColor: P().line }} />
                      <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
                        <View style={{ gap: 2 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                            Start automatically
                          </Text>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                            Start this deployment when Whizzfer launches.
                          </Text>
                        </View>
                        <ToggleSwitch checked={autostart()} onChange={(v) => autostart.set(v)} />
                      </View>
                    </View>
                  </Panel>

                  {/* Presets */}
                  <If when={presets().length > 0}>
                    <View style={{ gap: 8 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                        3. Preset
                      </Text>
                      <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10 }}>
                        <Each of={presets()} key={([id]) => id}>
                          {(entry) => (
                            <PresetCard
                              label={entry()[1].label}
                              desc={entry()[1].desc || ""}
                              active={presetId() === entry()[0]}
                              onPress={() => {
                                presetId.set(presetId() === entry()[0] ? null : entry()[0]);
                                runFit();
                              }}
                            />
                          )}
                        </Each>
                      </View>
                    </View>
                  </If>
                </View>

                {/* Right Resources & Action column */}
                <View style={{ flex: 0.9, minWidth: 300 }}>
                  <Panel>
                    <PanelHead
                      title={sourceMode() === "mlx-cluster" ? "Cluster Plan & Resources" : "Resources"}
                      sub={fitLoading() || clusterPlanLoading() ? "Checking…" : "Live fit estimate"}
                    />
                    <View style={{ padding: 16, gap: 14 }}>
                      <If when={sourceMode() === "mlx-cluster"}>
                        <View style={{ gap: 10 }}>
                          <If when={Boolean(clusterPlanErr())}>
                            <Banner tone="err" text={clusterPlanErr()} />
                          </If>
                          <If when={clusterPlan() != null}>
                            <View style={{ gap: 8 }}>
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                                <Badge label={clusterPlan()!.backend || "jaccl"} tone="accent" />
                                <Badge label={clusterPlan()!.mode || clusterPlan()!.parallelism || clusterParallelism()} tone="plain" />
                                <If when={Boolean(clusterPlan()!.split)}>
                                  <Badge label={clusterPlan()!.split!} tone="plain" mono={true} />
                                </If>
                                <If when={(clusterPlan()!.pooled_wired_gb ?? clusterPlan()!.pooled_ram_gb) != null}>
                                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                                    {`${fmtNum(clusterPlan()!.pooled_wired_gb ?? clusterPlan()!.pooled_ram_gb, 1)} GB pooled`}
                                  </Text>
                                </If>
                              </View>
                              <If when={((clusterPlan()!.per_node ?? clusterPlan()!.ranks)?.length ?? 0) > 0}>
                                <View style={{ gap: 5 }}>
                                  <Each
                                    of={clusterPlan()!.per_node ?? clusterPlan()!.ranks ?? []}
                                    key={(pn, i) => pn.node_id || pn.id || String(pn.rank ?? i)}
                                  >
                                    {(pn) => {
                                      const splitStr = () => {
                                        const ly = pn().layers;
                                        if (Array.isArray(ly)) return `layers [${ly[0]}..${ly[1]}]`;
                                        if (ly) return String(ly);
                                        if (pn().layer_start != null && pn().layer_end != null) {
                                          return `layers [${pn().layer_start}..${pn().layer_end}]`;
                                        }
                                        return pn().shard || pn().split || (pn().rank != null ? `rank ${pn().rank}` : "shard");
                                      };
                                      const wiredGb = () => pn().wired_gb ?? pn().ram_gb ?? pn().budget_gb;
                                      const label = () => pn().name || pn().node_id || pn().id || (pn().rank != null ? `Rank ${pn().rank}` : "Node");
                                      return (
                                        <View
                                          style={{
                                            flexDirection: "row",
                                            justifyContent: "space-between",
                                            alignItems: "center",
                                            paddingHorizontal: 9,
                                            paddingVertical: 6,
                                            borderRadius: RADIUS.sm,
                                            backgroundColor: P()["surface-2"],
                                            borderWidth: 1,
                                            borderColor: P().line,
                                          }}
                                        >
                                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P().fg }}>
                                            {label()}
                                          </Text>
                                          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                                            {`${splitStr()}${wiredGb() != null ? ` · ${fmtNum(wiredGb(), 1)} GB` : ""}${pn().spill_gb ? ` + ${fmtNum(pn().spill_gb, 1)} GB SSD` : ""}`}
                                          </Text>
                                        </View>
                                      );
                                    }}
                                  </Each>
                                </View>
                              </If>
                              <If when={(clusterPlan()!.warnings?.map(formatPlanWarning).filter(Boolean).length ?? 0) > 0}>
                                <Banner
                                  tone={
                                    clusterPlan()!.warnings!.some(
                                      (w) => typeof w === "object" && w != null && (w.level === "err" || w.level === "error"),
                                    )
                                      ? "err"
                                      : "warn"
                                  }
                                  text={clusterPlan()!.warnings!.map(formatPlanWarning).filter(Boolean).join(" ")}
                                />
                              </If>
                            </View>
                          </If>
                        </View>
                      </If>

                      <If when={Boolean(fitErr())}>
                        <Banner tone="err" text={fitErr()} />
                      </If>

                      <If when={fit() != null}>
                        <View
                          style={{
                            flexDirection: "row",
                            alignItems: "flex-start",
                            gap: 8,
                            padding: 12,
                            borderRadius: RADIUS.md,
                            backgroundColor:
                              fit()!.fits && fit()!.level !== "tight" && !(fit()!.warnings?.length)
                                ? P()["ok-soft"]
                                : fit()!.fits || fit()!.level === "tight"
                                ? P()["warn-soft"]
                                : P()["err-soft"],
                            borderWidth: 1,
                            borderColor:
                              fit()!.fits && fit()!.level !== "tight" && !(fit()!.warnings?.length)
                                ? P()["ok-line"]
                                : fit()!.fits || fit()!.level === "tight"
                                ? P()["warn-line"]
                                : P()["err-line"],
                          }}
                        >
                          <View style={{ marginTop: 5 }}>
                            <Dot
                              kind={
                                fit()!.fits && fit()!.level !== "tight" && !(fit()!.warnings?.length)
                                  ? "ok"
                                  : fit()!.fits || fit()!.level === "tight"
                                  ? "warn"
                                  : "err"
                              }
                              size={7}
                            />
                          </View>
                          <View style={{ flex: 1, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                              {fit()!.fits
                                ? ((fit()!.warnings?.length ?? 0) > 0
                                  ? (fit()!.unified ? "Unified memory advisory" : "Advisory")
                                  : "Fits alongside running deployments")
                                : fit()!.conflicts.length > 0
                                ? `Conflicts with ${fit()!.conflicts.join(", ")}`
                                : "Does not fit"}
                            </Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], lineHeight: 17 }}>
                              {(fit()!.warnings && fit()!.warnings!.length > 0) ? fit()!.warnings!.join(" ") : fit()!.reason}
                            </Text>
                          </View>
                        </View>

                        <View style={{ gap: 12 }}>
                          <Each of={fit()!.free.gpus} key={(g) => String(g.index)}>
                            {(g) => {
                              const needMb = () => fit()?.need?.gpus?.find((x) => x.index === g().index)?.mb ?? 0;
                              return (
                                <MeterBar
                                  label={shortGpu(g().name)}
                                  rightText={`+${fmtGbNum(needMb())} GB · ${fmtGbNum(g().mb)} free`}
                                  segments={fitGpuSegments(g().index, g().total_mb)}
                                />
                              );
                            }}
                          </Each>
                          <If when={!fit()!.unified && fit()!.free.ram_total_mb > 0}>
                            <MeterBar
                              label="System memory"
                              rightText={`+${fmtGbNum(fit()!.need.ram_mb)} GB · ${fmtGbNum(fit()!.free.ram_mb)} free`}
                              segments={[
                                {
                                  key: "used",
                                  pct: (100 * Math.max(0, fit()!.free.ram_total_mb - fit()!.free.ram_mb)) / fit()!.free.ram_total_mb,
                                  color: P()["fg-3"],
                                },
                                {
                                  key: "need",
                                  pct: (100 * fit()!.need.ram_mb) / fit()!.free.ram_total_mb,
                                  color: P().accent,
                                  hatched: true,
                                },
                              ]}
                            />
                          </If>
                        </View>

                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                          {fit()!.unified
                            ? `Estimated need: ${fmtGbNum(fit()!.need.vram_mb)} GB unified${fit()!.need.kv_mb ? ` (incl. ${fmtGbNum(fit()!.need.kv_mb)} GB KV)` : ""}${fit()!.wired_budget_mb ? ` · ${fmtGbNum(fit()!.wired_budget_mb)} GB wired budget` : ""}${fit()!.need.ctx ? ` · ${fmtNum(fit()!.need.ctx)} ctx` : ""}`
                            : `Estimated need: ${fmtGbNum(fit()!.need.vram_mb)} GB VRAM · ${fmtGbNum(fit()!.need.ram_mb)} GB RAM${fit()!.need.ctx ? ` · ${fmtNum(fit()!.need.ctx)} ctx` : ""}`}
                        </Text>
                      </If>

                      <View style={{ height: 1, backgroundColor: P().line }} />

                      <View style={{ gap: 8 }}>
                        <If
                          when={fit() && !fit()!.fits && fit()!.conflicts.length > 0}
                          else={
                            <Btn
                              label={submitting() ? "Creating…" : "Create and start"}
                              variant="primary"
                              disabled={!canSubmit() || (fit() != null && !fit()!.fits)}
                              onPress={() => submit(true, false)}
                            />
                          }
                        >
                          <Btn
                            label={
                              submitting()
                                ? "Starting…"
                                : `Stop ${fit()!.conflicts.length > 1 ? "conflicts" : fit()!.conflicts[0]} and start`
                            }
                            variant="primary"
                            disabled={!canSubmit()}
                            onPress={() => submit(true, true)}
                          />
                        </If>
                        <Btn
                          label="Create without starting"
                          variant="secondary"
                          disabled={!canSubmit()}
                          onPress={() => submit(false, false)}
                        />
                      </View>
                    </View>
                  </Panel>
                </View>
              </View>
            }
          >
            <Panel>
              <EmptyState
                title="No installed models"
                desc="Download a model or register an existing folder in the Models library first."
                action={<Btn label="Open models" variant="primary" onPress={props.onModels} />}
              />
            </Panel>
          </If>
        </View>
      </Scroll>
    </View>
  );
}
