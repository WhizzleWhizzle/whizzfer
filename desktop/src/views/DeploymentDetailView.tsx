import { cleanup, computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { Line, Plot } from "nsh/base/plot";
import { ApiClient, DeploymentDetail, LogEntry, OverviewResp, SchemaResp, SessionsResp } from "../api";
import {
  getTpsHistory,
  presetLabelOf,
  restartDeploymentAction,
  showToast,
  startDeploymentAction,
  stopDeploymentAction,
} from "../components/Shared";
import {
  isPresetActive,
  layoutSettings,
  PresetCard,
  presetsForEngine,
  SettingRow,
  settingsForEngine,
} from "../components/SettingsForm";
import {
  Badge,
  Banner,
  Btn,
  CopyBtn,
  Dot,
  EmptyState,
  MeterBar,
  MetricCell,
  PageTop,
  Panel,
  PanelHead,
  Segmented,
  ToggleSwitch,
} from "../components/Ui";
import {
  depColor,
  depStateInfo,
  firstLine,
  fmtAgo,
  fmtBytes,
  fmtCtxShort,
  fmtDuration,
  fmtGbNum,
  fmtK,
  fmtNum,
  fmtTimeShort,
  FONT_MONO,
  FONT_SANS,
  gpuShortChip,
  isSameVal,
  P,
  RADIUS,
  shortGpu,
  TABULAR,
} from "../theme";

export type DetailTab = "overview" | "sessions" | "settings" | "logs";

export function DeploymentDetailView(props: {
  api: () => ApiClient;
  name: () => string;
  initialTab?: DetailTab;
  ov: () => OverviewResp | null;
  schema: () => SchemaResp | null;
  sessions: () => SessionsResp | null;
  onBack: () => void;
  onRefresh: () => void;
  onRenamed: (nextName: string) => void;
  onDeleted: () => void;
  onChat: (name: string) => void;
}) {
  const tab = signal<DetailTab>(props.initialTab ?? "overview");
  const detail = signal<DeploymentDetail | null>(null);
  const loadErr = signal("");
  const logs = signal<(LogEntry | string)[]>([]);
  const confirmDelete = signal(false);

  // Settings form state
  const formName = signal("");
  const formAutostart = signal(false);
  const formPreset = signal<string | null>(null);
  const formValues = signal<Record<string, any>>({});
  const origValues = signal<Record<string, any>>({});
  const origName = signal("");
  const origAutostart = signal(false);
  const origPreset = signal<string | null>(null);
  const showAdvanced = signal(false);
  const saving = signal(false);
  const saveMsg = signal("");
  const saveErr = signal("");

  function seedForm(d: DeploymentDetail) {
    formName.set(d.name);
    origName.set(d.name);
    formAutostart.set(Boolean(d.autostart));
    origAutostart.set(Boolean(d.autostart));
    formPreset.set(d.preset ?? null);
    origPreset.set(d.preset ?? null);
    const merged: Record<string, any> = {};
    const sc = props.schema();
    if (sc) {
      for (const s of settingsForEngine(sc, d.engine)) {
        merged[s.key] = d.resolved?.[s.key] ?? d.settings?.[s.key] ?? s.default;
      }
    } else {
      Object.assign(merged, d.resolved || {}, d.settings || {});
    }
    formValues.set(merged);
    origValues.set({ ...merged });
  }

  let initializedFor = "";
  async function loadDetail(forceSeed = false) {
    const n = props.name();
    if (!n) return;
    try {
      const d = await props.api().getDeployment(n);
      detail.set(d);
      loadErr.set("");
      if (forceSeed || initializedFor !== n) {
        initializedFor = n;
        seedForm(d);
      }
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    }
  }

  async function loadLogs() {
    const n = props.name();
    if (!n) return;
    try {
      const res = await props.api().getDeploymentLog(n, 500);
      logs.set(res.lines || []);
    } catch {
      // ignore
    }
  }

  setTimeout(() => {
    loadDetail(true);
    loadLogs();
  }, 0);

  const poll = setInterval(() => {
    loadDetail(false);
    if (tab() === "logs") loadLogs();
  }, 2000);

  cleanup(() => clearInterval(poll));

  const dep = computed(() => {
    const d = detail();
    const fromOv = props.ov()?.deployments.find((x) => x.name === props.name());
    if (d && fromOv) {
      return { ...d, status: fromOv.status, blocked: fromOv.blocked, installed: fromOv.installed };
    }
    return d ?? (fromOv as DeploymentDetail | undefined) ?? null;
  });

  const stInfo = computed(() => depStateInfo(dep()));
  const depSessions = computed(() => (props.sessions()?.sessions ?? []).filter((s) => s.deployment === props.name()));

  const layout = computed(() => {
    const sc = props.schema();
    const d = dep();
    if (!sc || !d) return { groups: [], advanced: [] };
    return layoutSettings(sc, d.engine);
  });

  const presets = computed(() => {
    const sc = props.schema();
    const d = dep();
    if (!sc || !d) return [];
    return presetsForEngine(sc, d.engine);
  });

  const changedKeys = computed(() => {
    const cur = formValues();
    const orig = origValues();
    const out: string[] = [];
    for (const k of new Set([...Object.keys(cur), ...Object.keys(orig)])) {
      if (!isSameVal(cur[k], orig[k])) out.push(k);
    }
    return out;
  });

  const dirty = computed(
    () =>
      changedKeys().length > 0 ||
      formName().trim() !== origName() ||
      formAutostart() !== origAutostart() ||
      formPreset() !== origPreset(),
  );

  const restartKeysChanged = computed(() => {
    const sc = props.schema();
    if (!sc) return false;
    if (formName().trim() !== origName() || formPreset() !== origPreset()) return true;
    return changedKeys().some((k) => sc.settings.find((s) => s.key === k)?.apply === "load");
  });

  const liveKeysChanged = computed(() => {
    const sc = props.schema();
    if (!sc) return false;
    return changedKeys().some((k) => sc.settings.find((s) => s.key === k)?.apply === "live");
  });

  function updateSetting(key: string, val: any) {
    formValues.update((prev) => ({ ...prev, [key]: val }));
    saveMsg.set("");
    saveErr.set("");
  }

  function applyPreset(id: string) {
    const sc = props.schema();
    const p = sc?.presets?.[id];
    if (!p) return;
    formPreset.set(id);
    formValues.update((prev) => ({ ...prev, ...(p.values || {}) }));
    saveMsg.set("");
    saveErr.set("");
  }

  function discard() {
    const d = detail();
    if (d) seedForm(d);
    saveMsg.set("");
    saveErr.set("");
  }

  async function save(mode: "save" | "restart" | "live") {
    const d = detail();
    if (!d) return;
    saving.set(true);
    saveMsg.set("");
    saveErr.set("");
    try {
      if (mode === "live") {
        const sc = props.schema();
        const patch: Record<string, any> = {};
        for (const k of changedKeys()) {
          if (sc?.settings.find((s) => s.key === k)?.apply === "live") {
            patch[k] = formValues()[k];
          }
        }
        if (Object.keys(patch).length > 0) {
          await props.api().setDeploymentLive(d.name, patch);
          showToast("Applied live settings");
          saveMsg.set("Applied live settings to the running engine.");
          props.onRefresh();
        }
        return;
      }

      const settingsPatch: Record<string, any> = { ...(d.settings || {}) };
      for (const k of changedKeys()) {
        settingsPatch[k] = formValues()[k];
      }
      const nextName = formName().trim() || d.name;
      const res = await props.api().patchDeployment(d.name, {
        name: nextName,
        autostart: formAutostart(),
        preset: formPreset(),
        settings: settingsPatch,
      });
      detail.set(res.deployment);
      initializedFor = res.deployment.name;
      seedForm(res.deployment);
      if (res.deployment.name !== d.name) {
        props.onRenamed(res.deployment.name);
      }
      if (mode === "restart") {
        await restartDeploymentAction(props.api(), res.deployment.name, props.onRefresh);
        saveMsg.set("Saved and restarting deployment.");
      } else {
        showToast("Settings saved");
        saveMsg.set(res.restart_needed ? "Saved. Restart the deployment to apply changes." : "Settings saved.");
      }
      props.onRefresh();
    } catch (e: any) {
      saveErr.set(String(e?.message || e));
    } finally {
      saving.set(false);
    }
  }

  async function doDelete() {
    const n = props.name();
    try {
      await props.api().deleteDeployment(n);
      showToast(`Deleted ${n}`);
      props.onRefresh();
      props.onDeleted();
    } catch (e: any) {
      showToast(String(e?.message || e), "err");
    }
  }

  const logPlainText = computed(() =>
    logs()
      .map((l) => (typeof l === "string" ? l : `${l.t ? `${fmtTimeShort(l.t)} ` : ""}${l.msg}`))
      .join("\n"),
  );

  const histData = computed(() => {
    const h = getTpsHistory(props.name());
    if (h.length === 0) return [{ i: 0, v: 0 }, { i: 1, v: 0 }];
    if (h.length === 1) return [{ i: 0, v: h[0] }, { i: 1, v: h[0] }];
    return h.map((v, i) => ({ i, v }));
  });

  const histMax = computed(() => {
    const h = getTpsHistory(props.name());
    const mx = h.length ? Math.max(...h) : 10;
    return Math.max(10, Math.ceil(mx * 1.15));
  });

  function stateBadgeTone(): "plain" | "accent" | "warn" | "err" {
    const k = stInfo().key;
    if (k === "live") return "accent";
    if (k === "starting" || k === "stopping") return "warn";
    if (k === "error") return "err";
    return "plain";
  }

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        crumb="Deployments"
        onCrumb={props.onBack}
        title={props.name()}
        monoTitle={true}
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <Badge
              label={
                stInfo().key === "idle"
                  ? "Serving · idle"
                  : stInfo().label
              }
              tone={stateBadgeTone()}
              dot={stInfo().dot}
            />
            <If when={stInfo().running && stInfo().key !== "starting" && stInfo().key !== "stopping"}>
              <Btn label="Playground" variant="ghost" onPress={() => props.onChat(props.name())} />
              <Btn
                label="Restart"
                variant="ghost"
                onPress={() => restartDeploymentAction(props.api(), props.name(), props.onRefresh)}
              />
              <Btn
                label="Stop"
                variant="secondary"
                onPress={() => stopDeploymentAction(props.api(), props.name(), props.onRefresh)}
              />
            </If>
            <If when={stInfo().key === "starting"}>
              <Btn
                label="Cancel start"
                variant="secondary"
                onPress={() => stopDeploymentAction(props.api(), props.name(), props.onRefresh)}
              />
            </If>
            <If when={!stInfo().running}>
              <Btn
                label="Start"
                glyph="▸"
                variant="primary"
                disabled={dep()?.installed === false}
                onPress={() => startDeploymentAction(props.api(), props.name(), false, props.onRefresh)}
              />
            </If>
          </View>
        }
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>

          {/* 3-cell compose card */}
          <If when={dep() != null}>
            <Panel>
              <View style={{ flexDirection: "row" }}>
                <View style={{ flex: 1, paddingHorizontal: 16, paddingVertical: 13, gap: 3, borderRightWidth: 1, borderColor: P().line }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Model</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                    {dep()!.model_label || dep()!.model}
                  </Text>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                    {dep()!.variant_label || dep()!.variant}
                  </Text>
                </View>
                <View style={{ flex: 1, paddingHorizontal: 16, paddingVertical: 13, gap: 3, borderRightWidth: 1, borderColor: P().line }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Engine</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                    {dep()!.engine_label || dep()!.engine}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                    {dep()!.gpus === "auto" ? "Automatic placement" : `GPUs: ${Array.isArray(dep()!.gpus) ? (dep()!.gpus as number[]).join(", ") : String(dep()!.gpus)}`}
                  </Text>
                </View>
                <View style={{ flex: 1, paddingHorizontal: 16, paddingVertical: 13, gap: 3 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Settings</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                    {presetLabelOf(dep()!, props.schema())}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                    {`${dep()!.resolved?.ctx ? `${fmtCtxShort(dep()!.resolved.ctx)} context` : "Default context"}${dep()!.autostart ? " · Autostart" : ""}`}
                  </Text>
                </View>
              </View>
            </Panel>
          </If>

          {/* Tabs */}
          <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
            <Segmented
              value={tab()}
              onChange={(v) => {
                tab.set(v as DetailTab);
                if (v === "logs") loadLogs();
              }}
              options={[
                { value: "overview", label: "Overview" },
                { value: "sessions", label: "Sessions", count: depSessions().length },
                { value: "settings", label: "Settings", count: changedKeys().length || undefined },
                { value: "logs", label: "Logs" },
              ]}
            />
            <CopyBtn text={() => props.name()} label="Copy name" compact={true} onCopied={() => showToast("Copied deployment name")} />
          </View>

          {/* ---- Overview tab ---- */}
          <If when={tab() === "overview" && dep() != null}>
            <View style={{ gap: 16 }}>
              <If when={dep()!.status.state === "error" && Boolean(dep()!.status.error)}>
                <Banner tone="err" text={firstLine(dep()!.status.error) || "Engine stopped with an error."} />
              </If>
              <If when={!stInfo().running && dep()!.blocked?.reason}>
                <Banner
                  tone="warn"
                  text={dep()!.blocked!.reason}
                  right={
                    <Btn
                      label="Start anyway"
                      variant="secondary"
                      compact={true}
                      onPress={() => startDeploymentAction(props.api(), props.name(), false, props.onRefresh)}
                    />
                  }
                />
              </If>

              <Panel>
                <View style={{ flexDirection: "row" }}>
                  <MetricCell
                    label="Decode speed"
                    value={dep()!.status.decode_tps ? fmtNum(dep()!.status.decode_tps, 1) : "—"}
                    unit={dep()!.status.decode_tps ? "tok/s" : undefined}
                    muted={!dep()!.status.decode_tps}
                    foot={stInfo().running ? `Up ${fmtDuration(dep()!.status.uptime_s)}` : "Stopped"}
                    borderRight={true}
                  />
                  <MetricCell
                    label="Prefill speed"
                    value={dep()!.status.prefill_tps ? fmtNum(dep()!.status.prefill_tps, 0) : "—"}
                    unit={dep()!.status.prefill_tps ? "tok/s" : undefined}
                    muted={!dep()!.status.prefill_tps}
                    foot={dep()!.status.position ? `Pos ${fmtK(dep()!.status.position)}` : "No active prompt"}
                    borderRight={true}
                  />
                  <MetricCell
                    label="Requests"
                    value={fmtNum(dep()!.status.requests)}
                    foot={`${fmtK(dep()!.status.completion_tokens)} out · ${fmtK(dep()!.status.prompt_tokens)} in`}
                    borderRight={true}
                  />
                  <MetricCell
                    label="Sessions"
                    value={fmtNum(dep()!.status.sessions)}
                    foot={dep()!.status.ctx ? `${fmtCtxShort(dep()!.status.ctx)} max context` : "Cached conversations"}
                  />
                </View>
              </Panel>

              <View style={{ flexDirection: "row", gap: 16 }}>
                <View style={{ flex: 1.3 }}>
                  <Panel>
                    <PanelHead title="Throughput history" sub="Recent decode tok/s" />
                    <View style={{ padding: 16, height: 180, justifyContent: "center" }}>
                      <If
                        when={getTpsHistory(props.name()).length > 1}
                        else={
                          <EmptyState
                            compact={true}
                            title={stInfo().running ? "Waiting for the first request" : "No throughput yet"}
                            desc={
                              stInfo().running
                                ? "Send a request to this deployment to see live decode speed here."
                                : "Start this deployment to see live decode speed here."
                            }
                          />
                        }
                      >
                        <Plot
                          data={histData()}
                          x="i"
                          y="v"
                          xScale={{ type: "linear", domain: [0, Math.max(1, histData().length - 1)] }}
                          yScale={{ type: "linear", domain: [0, histMax()] }}
                          style={{ flex: 1, width: "100%", height: 148 }}
                        >
                          <Line style={{ stroke: P().accent, strokeWidth: 2 }} curve="natural" />
                        </Plot>
                      </If>
                    </View>
                  </Panel>
                </View>

                <View style={{ flex: 0.9 }}>
                  <Panel>
                    <PanelHead title="Placement" />
                    <View style={{ padding: 16, gap: 12 }}>
                      <If
                        when={Boolean(dep()!.status.placement?.gpus?.length)}
                        else={
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-3"] }}>
                            {dep()!.fit?.reason || "Not currently running."}
                          </Text>
                        }
                      >
                        <Each of={dep()!.status.placement?.gpus ?? []} key={(g) => String(g.index)}>
                          {(pg) => {
                            const gpu = () => props.ov()?.gpus.find((x) => x.index === pg().index);
                            const tot = () => gpu()?.mem_total_mb || Math.max(pg().mb, 1);
                            return (
                              <MeterBar
                                label={gpu() ? shortGpu(gpu()!.name) : `GPU ${pg().index}`}
                                rightText={`${fmtGbNum(pg().mb)} / ${fmtGbNum(tot())} GB`}
                                segments={[
                                  {
                                    key: props.name(),
                                    pct: (100 * pg().mb) / tot(),
                                    color: depColor(props.name(), props.ov()?.serving ?? []),
                                  },
                                ]}
                              />
                            );
                          }}
                        </Each>
                      </If>
                    </View>
                  </Panel>
                </View>
              </View>
            </View>
          </If>

          {/* ---- Sessions tab ---- */}
          <If when={tab() === "sessions"}>
            <Panel>
              <PanelHead title="Sessions" sub={`Cached conversations for ${props.name()}`} />
              <If
                when={depSessions().length > 0}
                else={
                  <EmptyState
                    compact={true}
                    title="No cached sessions"
                    desc="Send a request to this deployment from the Playground or API to cache its KV state."
                    action={<Btn label="Open in playground" variant="secondary" onPress={() => props.onChat(props.name())} />}
                  />
                }
              >
                <Each of={depSessions()} key={(s) => s.id}>
                  {(s, idx) => {
                    const pct = () => (s().ctx ? Math.min(100, Math.round((100 * (s().n_tokens || 0)) / s().ctx!)) : 0);
                    return (
                      <View
                        style={{
                          flexDirection: "row",
                          alignItems: "center",
                          gap: 12,
                          paddingHorizontal: 16,
                          paddingVertical: 11,
                          borderBottomWidth: idx() < depSessions().length - 1 ? 1 : 0,
                          borderColor: P().line,
                        }}
                      >
                        <View style={{ flex: 1.5, minWidth: 160, gap: 2 }}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, numberOfLines: 1 }}>
                            {s().preview || "Conversation"}
                          </Text>
                          <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"], numberOfLines: 1 }}>
                            {s().id}
                          </Text>
                        </View>
                        <Badge
                          label={s().state === "generating" ? "Generating" : s().where === "gpu" ? "On GPU" : "Parked"}
                          tone={s().state === "generating" ? "accent" : "plain"}
                          dot={s().state === "generating" ? "live" : s().where === "gpu" ? "ok" : undefined}
                        />
                        <View style={{ width: 120 }}>
                          <MeterBar
                            rightText={`${fmtK(s().n_tokens || 0)} / ${s().ctx ? fmtK(s().ctx) : "—"}`}
                            segments={[{ key: "kv", pct: pct(), color: P().accent }]}
                          />
                        </View>
                        <Text style={{ width: 82, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], fontVariant: TABULAR }}>
                          {fmtBytes(s().kv_bytes)}
                        </Text>
                        <Text style={{ width: 76, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                          {fmtAgo(s().last_active)}
                        </Text>
                      </View>
                    );
                  }}
                </Each>
              </If>
            </Panel>
          </If>

          {/* ---- Settings tab ---- */}
          <If when={tab() === "settings"}>
            <View style={{ gap: 16, paddingBottom: dirty() ? 76 : 12 }}>
              <If when={Boolean(saveMsg())}>
                <Banner tone="ok" text={saveMsg()} />
              </If>
              <If when={Boolean(saveErr())}>
                <Banner tone="err" text={saveErr()} />
              </If>

              {/* Identity */}
              <Panel>
                <PanelHead title="Identity" sub="How clients address this deployment" />
                <View style={{ padding: 16, gap: 14 }}>
                  <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
                    <View style={{ gap: 2 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>Name</Text>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                        Sent as the model field in OpenAI requests.
                      </Text>
                    </View>
                    <Input
                      value={formName()}
                      onChange={(e) => formName.set(e.value)}
                      style={{
                        width: 240,
                        height: 32,
                        paddingHorizontal: 10,
                        borderRadius: RADIUS.md,
                        backgroundColor: P().input,
                        borderWidth: 1,
                        borderColor: P()["line-strong"],
                        color: P().fg,
                        fontFamily: FONT_MONO,
                        fontSize: 12,
                      }}
                    />
                  </View>
                  <View style={{ height: 1, backgroundColor: P().line }} />
                  <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
                    <View style={{ gap: 2 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                        Start automatically
                      </Text>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                        Launch this deployment when Modelator starts.
                      </Text>
                    </View>
                    <ToggleSwitch checked={formAutostart()} onChange={(v) => formAutostart.set(v)} />
                  </View>
                </View>
              </Panel>

              {/* Presets */}
              <If when={presets().length > 0}>
                <View style={{ gap: 8 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                    Presets
                  </Text>
                  <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10 }}>
                    <Each of={presets()} key={([id]) => id}>
                      {(entry) => (
                        <PresetCard
                          label={entry()[1].label}
                          desc={entry()[1].desc || ""}
                          active={isPresetActive(entry()[1], formValues())}
                          onPress={() => applyPreset(entry()[0])}
                        />
                      )}
                    </Each>
                  </View>
                </View>
              </If>

              {/* Schema-driven groups */}
              <Each of={layout().groups} key={(g) => g.id}>
                {(grp) => (
                  <Panel>
                    <PanelHead title={grp().title} sub={grp().desc} />
                    <Each of={grp().items} key={(s) => s.key}>
                      {(s, idx) => (
                        <SettingRow
                          def={s()}
                          value={formValues()[s().key]}
                          changed={!isSameVal(formValues()[s().key], origValues()[s().key])}
                          borderBottom={idx() < grp().items.length - 1}
                          onChange={(next) => updateSetting(s().key, next)}
                        />
                      )}
                    </Each>
                  </Panel>
                )}
              </Each>

              {/* Collapsed Advanced section */}
              <If when={layout().advanced.length > 0}>
                <Panel>
                  <Button
                    onPress={() => showAdvanced.update((v) => !v)}
                    hoverStyle={{ backgroundColor: P()["surface-2"] }}
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      justifyContent: "space-between",
                      paddingHorizontal: 16,
                      height: 44,
                      borderBottomWidth: showAdvanced() ? 1 : 0,
                      borderColor: P().line,
                    }}
                  >
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                      {`Advanced settings (${layout().advanced.length})`}
                    </Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                      {showAdvanced() ? "Hide ▴" : "Show ▾"}
                    </Text>
                  </Button>
                  <If when={showAdvanced()}>
                    <Each of={layout().advanced} key={(s) => s.key}>
                      {(s, idx) => (
                        <SettingRow
                          def={s()}
                          value={formValues()[s().key]}
                          changed={!isSameVal(formValues()[s().key], origValues()[s().key])}
                          borderBottom={idx() < layout().advanced.length - 1}
                          onChange={(next) => updateSetting(s().key, next)}
                        />
                      )}
                    </Each>
                  </If>
                </Panel>
              </If>

              {/* Delete deployment (kept out of the primary header) */}
              <Panel>
                <View
                  style={{
                    flexDirection: "row",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 16,
                    paddingHorizontal: 16,
                    paddingVertical: 14,
                  }}
                >
                  <View style={{ gap: 2, flex: 1, minWidth: 0 }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                      Delete deployment
                    </Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                      {stInfo().running
                        ? "Stop this deployment before deleting it."
                        : "Removes this deployment configuration. Installed model files are kept."}
                    </Text>
                  </View>
                  <If
                    when={confirmDelete()}
                    else={
                      <Btn
                        label="Delete"
                        variant="danger"
                        compact={true}
                        disabled={stInfo().running}
                        onPress={() => confirmDelete.set(true)}
                      />
                    }
                  >
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <Btn label="Cancel" variant="ghost" compact={true} onPress={() => confirmDelete.set(false)} />
                      <Btn label="Confirm delete" variant="danger" compact={true} onPress={doDelete} />
                    </View>
                  </If>
                </View>
              </Panel>
            </View>
          </If>

          {/* ---- Logs tab ---- */}
          <If when={tab() === "logs"}>
            <Panel>
              <PanelHead
                title="Engine log"
                sub={`${logs().length} lines`}
                right={
                  <CopyBtn
                    text={() => logPlainText()}
                    label="Copy log"
                    compact={true}
                    onCopied={() => showToast("Copied log")}
                  />
                }
              />
              <View style={{ backgroundColor: P().input, padding: 14, minHeight: 280 }}>
                <If
                  when={logs().length > 0}
                  else={
                    <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P()["fg-3"] }}>
                      No log lines yet.
                    </Text>
                  }
                >
                  <View style={{ gap: 2 }}>
                    <Each of={logs().slice(-250)} key={(_, idx) => String(idx)}>
                      {(line) => {
                        const msg = () => (typeof line() === "string" ? String(line()) : (line() as LogEntry).msg);
                        const ts = () => (typeof line() === "string" ? "" : fmtTimeShort((line() as LogEntry).t));
                        const lv = () => {
                          if (typeof line() !== "string") {
                            const l = (line() as LogEntry).level;
                            if (l === "error") return P().err;
                            if (l === "warn") return P().warn;
                            if (l === "ok") return P().ok;
                          }
                          if (/FAILED|error|Traceback/i.test(msg())) return P().err;
                          return P()["fg-2"];
                        };
                        return (
                          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: lv(), lineHeight: 17, userSelect: "text" }}>
                            {ts() ? `${ts()}  ${msg()}` : msg()}
                          </Text>
                        );
                      }}
                    </Each>
                  </View>
                </If>
              </View>
            </Panel>
          </If>
        </View>
      </Scroll>

      {/* Floating save bar on Settings tab when dirty */}
      <If when={tab() === "settings" && dirty()}>
        <View
          style={{
            position: "fixed",
            bottom: 18,
            left: 260,
            right: 28,
            alignItems: "center",
            pointerEvents: "box-none",
          }}
        >
          <View
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 12,
              paddingHorizontal: 16,
              paddingVertical: 10,
              borderRadius: RADIUS.lg,
              backgroundColor: P()["surface-2"],
              borderWidth: 1,
              borderColor: P()["line-strong"],
              boxShadow: P()["shadow-pop"],
            }}
          >
            <Dot kind="live" size={6} />
            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P().fg }}>
              {changedKeys().length > 0
                ? `${changedKeys().length} setting${changedKeys().length === 1 ? "" : "s"} changed`
                : "Unsaved changes"}
            </Text>
            <Btn label="Discard" variant="ghost" compact={true} onPress={discard} />
            <If when={stInfo().running && liveKeysChanged()}>
              <Btn
                label="Apply live"
                variant="secondary"
                compact={true}
                disabled={saving()}
                onPress={() => save("live")}
              />
            </If>
            <Btn
              label={saving() ? "Saving…" : "Save"}
              variant={stInfo().running && restartKeysChanged() ? "secondary" : "primary"}
              compact={true}
              disabled={saving()}
              onPress={() => save("save")}
            />
            <If when={stInfo().running && restartKeysChanged()}>
              <Btn
                label="Save and restart"
                variant="primary"
                compact={true}
                disabled={saving()}
                onPress={() => save("restart")}
              />
            </If>
          </View>
        </View>
      </If>
    </View>
  );
}
