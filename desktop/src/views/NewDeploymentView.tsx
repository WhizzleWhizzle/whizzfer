import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import {
  ApiClient,
  ApiError,
  EngineMeta,
  FitResp,
  LibraryModel,
  LibraryVariant,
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
  const loading = signal(true);
  const loadErr = signal("");

  const selKey = signal("");
  const depName = signal("");
  const nameDirty = signal(false);
  const engine = signal("");
  const presetId = signal<string | null>(null);
  const autostart = signal(false);

  const fit = signal<FitResp | null>(null);
  const fitLoading = signal(false);
  const fitErr = signal("");
  const submitting = signal(false);
  const submitErr = signal("");

  const selectedOption = computed(() => installed().find((x) => x.key === selKey()) ?? null);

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
    const opt = selectedOption();
    if (!opt) {
      fit.set(null);
      return;
    }
    const my = ++fitSeq;
    fitLoading.set(true);
    fitErr.set("");
    try {
      const sc = props.schema();
      const settings = presetId() && sc?.presets?.[presetId()!] ? { ...sc.presets[presetId()!].values } : {};
      const res = await props.api().fitCheck({
        model: opt.model_id,
        variant: opt.variant.id,
        engine: engine() || undefined,
        preset: presetId() || undefined,
        settings,
      });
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
      const preferred =
        (props.preselectVariantKey && list.find((x) => x.key === props.preselectVariantKey)) || list[0];
      if (preferred) pickOption(preferred);
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    } finally {
      loading.set(false);
    }
  }

  setTimeout(loadLibrary, 0);

  async function submit(start: boolean, stopConflicts: boolean) {
    const opt = selectedOption();
    if (!opt || nameIssue()) return;
    submitting.set(true);
    submitErr.set("");
    try {
      const sc = props.schema();
      const settings = presetId() && sc?.presets?.[presetId()!] ? { ...sc.presets[presetId()!].values } : {};
      const res = await props.api().createDeployment({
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
      });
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

          <If
            when={!loading() && installed().length === 0}
            else={
              <View style={{ flexDirection: "row", alignItems: "flex-start", gap: 18 }}>
                {/* Left configuration column */}
                <View style={{ flex: 1.35, gap: 16, minWidth: 0 }}>
                  {/* Model picker */}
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

                      <If when={(selectedOption()?.variant.engines.length ?? 0) > 0}>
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
                            Start this deployment when Modelator launches.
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
                              fit()!.fits
                                ? P()["ok-soft"]
                                : fit()!.level === "tight"
                                ? P()["warn-soft"]
                                : P()["err-soft"],
                            borderWidth: 1,
                            borderColor:
                              fit()!.fits
                                ? P()["ok-line"]
                                : fit()!.level === "tight"
                                ? P()["warn-line"]
                                : P()["err-line"],
                          }}
                        >
                          <View style={{ marginTop: 5 }}>
                            <Dot kind={fit()!.fits ? "ok" : fit()!.level === "tight" ? "warn" : "err"} size={7} />
                          </View>
                          <View style={{ flex: 1, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                              {fit()!.fits ? "Fits alongside running deployments" : fit()!.conflicts.length > 0 ? `Conflicts with ${fit()!.conflicts.join(", ")}` : "Does not fit"}
                            </Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], lineHeight: 17 }}>
                              {fit()!.reason}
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
                              disabled={submitting() || Boolean(nameIssue()) || !selectedOption() || (fit() != null && !fit()!.fits)}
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
                            disabled={submitting() || Boolean(nameIssue()) || !selectedOption()}
                            onPress={() => submit(true, true)}
                          />
                        </If>
                        <Btn
                          label="Create without starting"
                          variant="secondary"
                          disabled={submitting() || Boolean(nameIssue()) || !selectedOption()}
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
