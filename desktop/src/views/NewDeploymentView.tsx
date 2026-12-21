import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import {
  ApiClient,
  ApiError,
  EngineMeta,
  ExoProbeResp,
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
  onCancel: () => void;
  onModels: () => void;
  onCreated: (name: string) => void;
  onRefresh: () => void;
}) {
  const installed = signal<InstalledOption[]>([]);
  const mlxModels = signal<MlxModelInfo[]>([]);
  const sourceMode = signal<"mlx" | "exo" | "catalog">("catalog");
  const loading = signal(true);
  const loadErr = signal("");

  const selKey = signal("");
  const depName = signal("");
  const nameDirty = signal(false);
  const engine = signal("");
  const presetId = signal<string | null>(null);
  const autostart = signal(false);

  const mlxModelRef = signal("");
  const mlxDraftRef = signal("");
  const mlxCtx = signal("32768");
  const mlxKvBits = signal("none");
  const exoUrl = signal("http://127.0.0.1:52415");
  const exoModelRef = signal("");
  const exoSharding = signal("auto");
  const exoProbe = signal<ExoProbeResp | null>(null);
  const exoProbing = signal(false);

  const fit = signal<FitResp | null>(null);
  const fitLoading = signal(false);
  const fitErr = signal("");
  const submitting = signal(false);
  const submitErr = signal("");

  const selectedOption = computed(() => installed().find((x) => x.key === selKey()) ?? null);

  const canSubmit = computed(() => {
    if (submitting() || Boolean(nameIssue())) return false;
    if (sourceMode() === "mlx") return Boolean(mlxModelRef().trim());
    if (sourceMode() === "exo") return Boolean(exoModelRef().trim() && exoUrl().trim());
    return Boolean(selectedOption() && engine());
  });

  function genericSlug(ref: string): string {
    const tail = String(ref || "").trim().replace(/[\\/]+$/, "").split(/[\\/]/).pop() || "mlx-model";
    return tail.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "mlx-model";
  }

  async function runExoProbe() {
    exoProbing.set(true);
    try {
      const res = await props.api().probeExo(exoUrl().trim() || "http://127.0.0.1:52415");
      exoProbe.set(res);
    } catch (e: any) {
      exoProbe.set({ reachable: false, url: exoUrl(), nodes: [], node_count: 0, total_memory_mb: 0, available_memory_mb: 0, instances: [], models: [], error: String(e?.message || e) });
    } finally {
      exoProbing.set(false);
      setTimeout(runFit, 0);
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
          mlx_ctx: parseInt(mlxCtx(), 10) || 32768,
          mlx_kv_bits: mlxKvBits(),
        },
      };
    } else if (mode === "exo") {
      payload = {
        model: exoModelRef().trim() || "exo-custom",
        variant: "exo",
        engine: "exo",
        settings: {
          exo_url: exoUrl().trim() || "http://127.0.0.1:52415",
          exo_model: exoModelRef().trim(),
          exo_sharding: exoSharding(),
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
      const lib = await props.api().getModels();
      mlxModels.set(lib.mlx_models ?? []);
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
      const pre = props.preselectVariantKey || "";
      if (pre.startsWith("mlx:")) {
        sourceMode.set("mlx");
        engine.set("mlx");
        const ref = pre.slice(4) || (lib.mlx_models?.[0]?.repo_id || lib.mlx_models?.[0]?.path || "");
        mlxModelRef.set(ref);
        depName.set(uniqueName(genericSlug(ref || "mlx-local"), existingNames()));
        setTimeout(runFit, 0);
      } else if (pre.startsWith("exo:")) {
        sourceMode.set("exo");
        engine.set("exo");
        const ref = pre.slice(4);
        exoModelRef.set(ref);
        depName.set(uniqueName(genericSlug(ref || "exo-cluster"), existingNames()));
        setTimeout(runFit, 0);
      } else if (list.length === 0 || (lib.platform === "darwin" && !pre)) {
        sourceMode.set("mlx");
        engine.set("mlx");
        const ref = lib.mlx_models?.[0]?.repo_id || lib.mlx_models?.[0]?.path || "";
        mlxModelRef.set(ref);
        depName.set(uniqueName(genericSlug(ref || "mlx-local"), existingNames()));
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
            mlx_ctx: parseInt(mlxCtx(), 10) || 32768,
            mlx_kv_bits: mlxKvBits(),
          },
          autostart: autostart(),
          gpus: "auto",
          start,
          stop_conflicts: stopConflicts,
        };
      } else if (sourceMode() === "exo") {
        payload = {
          name: depName().trim(),
          model: exoModelRef().trim(),
          variant: "exo",
          engine: "exo",
          settings: {
            exo_url: exoUrl().trim() || "http://127.0.0.1:52415",
            exo_model: exoModelRef().trim(),
            exo_sharding: exoSharding(),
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
              const mode = v as "mlx" | "exo" | "catalog";
              sourceMode.set(mode);
              if (mode === "mlx" || mode === "exo") {
                engine.set(mode);
                if (!nameDirty()) {
                  const ref = mode === "mlx" ? (mlxModelRef() || "mlx-local") : (exoModelRef() || "exo-cluster");
                  depName.set(uniqueName(genericSlug(ref), existingNames()));
                }
              } else if (installed().length > 0 && !selectedOption()) {
                pickOption(installed()[0]);
              }
              setTimeout(runFit, 0);
            }}
            options={[
              { value: "mlx", label: "Local MLX (macOS)" },
              { value: "exo", label: "exo Cluster" },
              { value: "catalog", label: "CUDA Catalog", count: installed().length },
            ]}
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
                            placeholder="mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                        </View>
                        <If when={mlxModels().length > 0}>
                          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
                            <Each of={mlxModels()} key={(m) => m.key}>
                              {(m) => (
                                <Btn
                                  label={m().repo_id || m().name}
                                  variant={mlxModelRef() === (m().repo_id || m().path) ? "primary" : "secondary"}
                                  compact={true}
                                  onPress={() => {
                                    const ref = m().repo_id || m().path;
                                    mlxModelRef.set(ref);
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
                            Speculative draft model (optional)
                          </Text>
                          <Input
                            value={mlxDraftRef()}
                            onChange={(e) => mlxDraftRef.set(e.value)}
                            placeholder="Optional smaller MLX draft model"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, placeholderColor: P()["fg-3"], fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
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

                  <If when={sourceMode() === "exo"}>
                    <Panel>
                      <PanelHead title="1. exo Cluster" sub="Connect to a running exo node over HTTP" />
                      <View style={{ padding: 16, gap: 12 }}>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            exo node URL
                          </Text>
                          <View style={{ flexDirection: "row", gap: 8 }}>
                            <Input
                              value={exoUrl()}
                              onChange={(e) => exoUrl.set(e.value)}
                              placeholder="http://127.0.0.1:52415"
                              style={{
                                flex: 1, height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                                backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                                color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                              }}
                            />
                            <Btn label={exoProbing() ? "Probing…" : "Probe cluster"} variant="secondary" compact={true} onPress={runExoProbe} />
                          </View>
                        </View>
                        <If when={exoProbe() != null}>
                          <Banner
                            tone={exoProbe()!.reachable ? "ok" : "warn"}
                            text={
                              exoProbe()!.reachable
                                ? `Online · ${exoProbe()!.node_count} node(s) · ${fmtGbNum(exoProbe()!.total_memory_mb)} GB total`
                                : `Offline (${exoProbe()!.error || "unreachable"})`
                            }
                          />
                        </If>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Model ID on exo
                          </Text>
                          <Input
                            value={exoModelRef()}
                            onChange={(e) => {
                              exoModelRef.set(e.value);
                              if (!nameDirty() && e.value.trim()) depName.set(uniqueName(genericSlug(e.value), existingNames()));
                            }}
                            placeholder="mlx-community/Mistral-5-Nano-95B-MLX-4bit"
                            style={{
                              height: 34, paddingHorizontal: 11, borderRadius: RADIUS.md,
                              backgroundColor: P().input, borderWidth: 1, borderColor: P()["line-strong"],
                              color: P().fg, fontFamily: FONT_MONO, fontSize: 12.5,
                            }}
                          />
                        </View>
                        <View style={{ gap: 6 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P()["fg-2"] }}>
                            Sharding
                          </Text>
                          <Segmented
                            value={exoSharding()}
                            onChange={(v) => exoSharding.set(v)}
                            options={[
                              { value: "auto", label: "Auto" },
                              { value: "pipeline", label: "Pipeline" },
                              { value: "tensor", label: "Tensor" },
                            ]}
                          />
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
                      title="Resources"
                      sub={fitLoading() ? "Checking…" : "Live fit estimate"}
                    />
                    <View style={{ padding: 16, gap: 14 }}>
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
                          <If when={fit()!.free.ram_total_mb > 0}>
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
                          {`Estimated need: ${fmtGbNum(fit()!.need.vram_mb)} GB VRAM · ${fmtGbNum(fit()!.need.ram_mb)} GB RAM${fit()!.need.ctx ? ` · ${fmtNum(fit()!.need.ctx)} ctx` : ""}`}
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
