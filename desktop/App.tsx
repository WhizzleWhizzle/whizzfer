import { cleanup, computed, mount, setColorScheme, signal, Text, View } from "nsh";
import { Button } from "nsh/base";
import { Application, Window } from "nsh/desktop";
import { ServerHost } from "modelator-native";
import { ApiClient, ModelsCatalog, SchemaResp, StatsResp, UiState } from "./src/api";
import { ActionButton, MetricBar, Pill } from "./src/components/Ui";
import { C, FONT_MONO, FONT_SANS, fmtMbToGb } from "./src/theme";
import { ChatView } from "./src/views/ChatView";
import { DiagnosticsView } from "./src/views/DiagnosticsView";
import { ModelsView } from "./src/views/ModelsView";
import { SettingsView } from "./src/views/SettingsView";
import { TelemetryView } from "./src/views/TelemetryView";

type NavPage = "chat" | "models" | "settings" | "telemetry" | "diagnostics";

const NAV_ITEMS: { id: NavPage; label: string; glyph: string }[] = [
  { id: "chat", label: "Chat", glyph: "▸" },
  { id: "models", label: "Models & Downloads", glyph: "⬇" },
  { id: "settings", label: "Engine Settings", glyph: "⚙" },
  { id: "telemetry", label: "Live Telemetry", glyph: "◈" },
  { id: "diagnostics", label: "Diagnostics & Logs", glyph: "⌘" },
];

export function ModelatorApp() {
  function startHostOnce(): { ok: boolean; url: string; bundled: boolean; error: string } {
    try {
      const raw = ServerHost.startBundledServer(8093);
      const res = JSON.parse(raw || "{}");
      if (res.ok && res.url) {
        return { ok: true, url: res.url, bundled: Boolean(res.bundled), error: "" };
      }
      return { ok: false, url: "http://127.0.0.1:8093", bundled: false, error: res.error || "Failed to start bundled Modelator server." };
    } catch (e: any) {
      return { ok: false, url: "http://127.0.0.1:8093", bundled: false, error: String(e?.message || e) };
    }
  }

  const initialHost = startHostOnce();

  const page = signal<NavPage>("chat");
  const apiUrl = signal(initialHost.url);
  const api = computed(() => new ApiClient(apiUrl()));

  const hostReady = signal(initialHost.ok);
  const hostError = signal(initialHost.error);
  const hostBundled = signal(initialHost.bundled);

  const uiState = signal<UiState | null>(null);
  const catalog = signal<ModelsCatalog | null>(null);
  const schema = signal<SchemaResp | null>(null);
  const configValues = signal<Record<string, any>>({});
  const stats = signal<StatsResp | null>(null);
  const selectedModel = signal<"qwen4" | "m5">("m5");
  const actionError = signal("");
  const copiedApi = signal(false);
  const switching = signal(false);

  function bootHost() {
    const res = startHostOnce();
    apiUrl.set(res.url);
    hostBundled.set(res.bundled);
    hostReady.set(res.ok);
    hostError.set(res.error);
  }

  async function refreshStatic() {
    try {
      const client = api();
      const [sc, cfg, cat] = await Promise.all([
        client.getSchema(),
        client.getConfig(),
        client.getModelsCatalog(),
      ]);
      schema.set(sc);
      configValues.set(cfg.values || {});
      catalog.set(cat);
      if (cat.active_model === "qwen4" || cat.active_model === "m5") {
        selectedModel.set(cat.active_model);
      }
    } catch {
      // Server may still be warming up
    }
  }

  let polling = false;
  async function pollTick() {
    if (polling) return;
    polling = true;
    try {
      const client = api();
      const st = await client.getState();
      uiState.set(st);
      if (!hostReady()) hostReady.set(true);
      if (hostError()) hostError.set("");

      // Sync active model if engine is already running
      if (st.loaded_model && st.engine === "ready" && !switching()) {
        selectedModel.set(st.loaded_model);
      }

      // Refresh catalog frequently while on Models page or downloading
      const curCat = catalog();
      const hasActiveDl = Object.values(curCat?.downloads ?? {}).some(
        (d) => d.status === "downloading" || d.status === "preparing",
      );
      if (page() === "models" || hasActiveDl || !curCat) {
        try {
          catalog.set(await client.getModelsCatalog());
        } catch {
          // ignore
        }
      }

      // Refresh telemetry stats on Telemetry view
      if (page() === "telemetry") {
        try {
          stats.set(await client.getStats());
        } catch {
          // ignore
        }
      }

      if (!schema()) {
        refreshStatic();
      }
    } catch {
      // Wait for next poll
    } finally {
      polling = false;
    }
  }

  // Initial fetch & background polling
  setTimeout(() => {
    refreshStatic();
    pollTick();
  }, 0);

  const timer = setInterval(pollTick, 1500);
  const unsubQuit = Application.on("quit", () => {
    ServerHost.stopBundledServer();
  });

  cleanup(() => {
    clearInterval(timer);
    unsubQuit();
  });

  async function loadModel(target?: "qwen4" | "m5") {
    const model = target ?? selectedModel();
    selectedModel.set(model);
    actionError.set("");
    switching.set(true);
    try {
      const st = uiState();
      if (st && (st.engine === "ready" || st.engine === "loading")) {
        await api().unloadEngine();
      }
      await api().saveConfig({ active_model: model });
      await api().loadEngine(model);
      await pollTick();
      await refreshStatic();
    } catch (e: any) {
      actionError.set(String(e?.message || e));
    } finally {
      switching.set(false);
    }
  }

  async function unloadModel() {
    actionError.set("");
    try {
      await api().unloadEngine();
      await pollTick();
    } catch (e: any) {
      actionError.set(String(e?.message || e));
    }
  }

  function restartHost() {
    ServerHost.stopBundledServer();
    hostReady.set(false);
    setTimeout(() => {
      bootHost();
      refreshStatic();
      pollTick();
    }, 300);
  }

  const engineState = computed(() => uiState()?.engine ?? "stopped");
  const loadedModel = computed(() => uiState()?.loaded_model ?? null);
  const selectedReady = computed(() => {
    const cat = catalog();
    const item = cat?.models.find((m) => m.id === selectedModel());
    return item ? item.ready : true;
  });
  const anyDownloading = computed(() =>
    Object.values(catalog()?.downloads ?? {}).some(
      (d) => d.status === "downloading" || d.status === "preparing",
    ),
  );

  const openAiUrl = computed(() => `http://127.0.0.1:${uiState()?.port ?? 8092}/v1`);

  function copyApiEndpoint() {
    ServerHost.copyText(openAiUrl());
    copiedApi.set(true);
    setTimeout(() => copiedApi.set(false), 1400);
  }

  return (
    <View style={{ flex: 1, flexDirection: "row", backgroundColor: C.bg }}>
      {/* Persistent Dark Sidebar */}
      <View
        style={{
          width: 268,
          backgroundColor: C.bgSide,
          borderRightWidth: 1,
          borderColor: C.border,
          padding: 16,
          justifyContent: "space-between",
          gap: 14,
        }}
      >
        <View style={{ gap: 16 }}>
          {/* Brand Header */}
          <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
            <View style={{ flexDirection: "row", alignItems: "center", gap: 9 }}>
              <View
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 8,
                  backgroundColor: C.mintBg,
                  borderWidth: 1,
                  borderColor: C.borderMint,
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <Text style={{ fontFamily: FONT_MONO, fontSize: 14, fontWeight: 700, color: C.mint }}>M</Text>
              </View>
              <View>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 14, fontWeight: 700, letterSpacing: 1.4, color: C.text }}>
                  MODELATOR
                </Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 10, color: C.textMuted }}>
                  {hostBundled() ? "PORTABLE DESKTOP" : "LOCAL INFERENCE"}
                </Text>
              </View>
            </View>
            <Pill
              label={engineState() === "ready" ? "LIVE" : engineState() === "loading" ? "LOAD" : "IDLE"}
              tone={engineState() === "ready" ? "mint" : engineState() === "loading" ? "blue" : "muted"}
              dot={true}
            />
          </View>

          {/* Navigation */}
          <View style={{ gap: 4 }}>
            <Each of={NAV_ITEMS} key={(n) => n.id}>
              {(item) => {
                const active = () => page() === item().id;
                return (
                  <Button
                    onPress={() => {
                      const next = item().id;
                      page.set(next);
                      if (next === "telemetry" || next === "models") {
                        setTimeout(() => pollTick(), 0);
                      }
                    }}
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      justifyContent: "space-between",
                      paddingHorizontal: 11,
                      paddingVertical: 9,
                      borderRadius: 9,
                      backgroundColor: active() ? C.bgCard2 : "transparent",
                      borderWidth: 1,
                      borderColor: active() ? C.borderMint : "transparent",
                    }}
                  >
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 9 }}>
                      <Text
                        style={{
                          fontFamily: FONT_MONO,
                          fontSize: 12.5,
                          color: active() ? C.mint : C.textMuted,
                        }}
                      >
                        {item().glyph}
                      </Text>
                      <Text
                        style={{
                          fontFamily: FONT_SANS,
                          fontSize: 13.5,
                          fontWeight: active() ? 700 : 500,
                          color: active() ? C.text : C.textSub,
                        }}
                      >
                        {item().label}
                      </Text>
                    </View>
                    <If when={item().id === "models" && anyDownloading()}>
                      <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: C.blue }} />
                    </If>
                  </Button>
                );
              }}
            </Each>
          </View>

          {/* Active Model Switcher & Engine Control */}
          <View
            style={{
              backgroundColor: C.bgCard,
              borderRadius: 11,
              borderWidth: 1,
              borderColor: C.border,
              padding: 12,
              gap: 10,
            }}
          >
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, letterSpacing: 1.2, color: C.textMuted }}>
                ENGINE &amp; MODEL
              </Text>
              <If when={uiState()?.loaded_s != null && engineState() === "ready"}>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>
                  {`${uiState()!.loaded_s!.toFixed(1)}s`}
                </Text>
              </If>
            </View>

            {/* Segmented switcher */}
            <View style={{ flexDirection: "row", gap: 6 }}>
              <Each
                of={[
                  { id: "m5" as const, label: "Mistral 5", sub: "95B-A7B" },
                  { id: "qwen4" as const, label: "Qwen4", sub: "35B-A3B" },
                ]}
                key={(m) => m.id}
              >
                {(opt) => {
                  const sel = () => selectedModel() === opt().id;
                  const loaded = () => engineState() === "ready" && loadedModel() === opt().id;
                  return (
                    <Button
                      onPress={() => selectedModel.set(opt().id)}
                      style={{
                        flex: 1,
                        paddingVertical: 7,
                        paddingHorizontal: 8,
                        borderRadius: 8,
                        backgroundColor: sel() ? C.mintBg : C.bgInput,
                        borderWidth: 1,
                        borderColor: sel() ? C.borderMint : C.border,
                        alignItems: "center",
                        gap: 2,
                      }}
                    >
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 700, color: sel() ? C.mint : C.text }}>
                        {opt().label}
                      </Text>
                      <Text style={{ fontFamily: FONT_MONO, fontSize: 10, color: loaded() ? C.green : C.textMuted }}>
                        {loaded() ? "● ACTIVE" : opt().sub}
                      </Text>
                    </Button>
                  );
                }}
              </Each>
            </View>

            {/* Load / Switch / Unload Buttons */}
            <View style={{ flexDirection: "row", gap: 6 }}>
              <If
                when={engineState() === "ready" && loadedModel() === selectedModel()}
                else={
                  <View style={{ flex: 1 }}>
                    <ActionButton
                      label={
                        engineState() === "loading" || switching()
                          ? "Loading…"
                          : engineState() === "ready"
                          ? `Switch to ${selectedModel() === "m5" ? "M5" : "Qwen4"}`
                          : `Load ${selectedModel() === "m5" ? "Mistral 5" : "Qwen4"}`
                      }
                      variant="primary"
                      compact={true}
                      disabled={engineState() === "loading" || switching() || !selectedReady()}
                      onPress={() => loadModel(selectedModel())}
                    />
                  </View>
                }
              >
                <View style={{ flex: 1 }}>
                  <ActionButton
                    label="Unload GPU"
                    variant="danger"
                    compact={true}
                    onPress={unloadModel}
                  />
                </View>
              </If>
              <If when={engineState() === "loading"}>
                <ActionButton label="Stop" variant="danger" compact={true} onPress={unloadModel} />
              </If>
            </View>

            <If when={!selectedReady()}>
              <Button onPress={() => page.set("models")} style={{ paddingVertical: 2 }}>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.amber }}>
                  Files missing → Download or locate in Models
                </Text>
              </Button>
            </If>

            <If when={Boolean(actionError())}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.red, numberOfLines: 3 }}>
                {actionError()}
              </Text>
            </If>

            {/* Local OpenAI API Pill */}
            <View
              style={{
                flexDirection: "row",
                alignItems: "center",
                justifyContent: "space-between",
                paddingHorizontal: 9,
                paddingVertical: 6,
                borderRadius: 7,
                backgroundColor: C.bgInput,
                borderWidth: 1,
                borderColor: C.border,
              }}
            >
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textSub, numberOfLines: 1 }}>
                {openAiUrl().replace("http://", "")}
              </Text>
              <Button onPress={copyApiEndpoint}>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, fontWeight: 700, color: C.mint }}>
                  {copiedApi() ? "COPIED" : "COPY"}
                </Text>
              </Button>
            </View>
          </View>
        </View>

        {/* Bottom Live Hardware Monitor */}
        <View
          style={{
            backgroundColor: C.bgCard,
            borderRadius: 11,
            borderWidth: 1,
            borderColor: C.border,
            padding: 12,
            gap: 10,
          }}
        >
          <Text style={{ fontFamily: FONT_MONO, fontSize: 10, letterSpacing: 1.2, color: C.textMuted }}>
            HARDWARE TELEMETRY
          </Text>

          <If
            when={(uiState()?.gpus?.length ?? 0) > 0}
            else={
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textMuted }}>
                {hostReady() ? "Polling NVIDIA GPUs…" : "Starting bundled server…"}
              </Text>
            }
          >
            <View style={{ gap: 9 }}>
              <Each of={uiState()?.gpus ?? []} key={(g) => String(g.index)}>
                {(gpu) => {
                  const pct = () => (gpu().mem_total_mb > 0 ? (100 * gpu().mem_used_mb) / gpu().mem_total_mb : 0);
                  const shortName = () => gpu().name.replace("NVIDIA GeForce ", "");
                  const color = () => (gpu().index === 0 ? C.mint : C.blue);
                  return (
                    <MetricBar
                      label={shortName()}
                      rightText={`${fmtMbToGb(gpu().mem_used_mb)} / ${fmtMbToGb(gpu().mem_total_mb)}`}
                      pct={pct()}
                      color={color()}
                      subText={`Compute ${Math.round(gpu().util)}%${gpu().temp_c != null ? ` · ${Math.round(gpu().temp_c!)}°C` : ""}`}
                    />
                  );
                }}
              </Each>
            </View>
          </If>

          <If when={Boolean(uiState()?.ram)}>
            <MetricBar
              label="System RAM"
              rightText={`${fmtMbToGb((uiState()?.ram?.total_mb ?? 0) - (uiState()?.ram?.free_mb ?? 0))} / ${fmtMbToGb(uiState()?.ram?.total_mb ?? 0)}`}
              pct={
                uiState()?.ram?.total_mb
                  ? (100 * (uiState()!.ram!.total_mb - uiState()!.ram!.free_mb)) / uiState()!.ram!.total_mb
                  : 0
              }
              color={C.purple}
              subText={
                uiState()?.engine_ram_mb != null
                  ? `Engine process: ${fmtMbToGb(uiState()!.engine_ram_mb!)}`
                  : "Engine idle"
              }
            />
          </If>
        </View>
      </View>

      {/* Main Content Area */}
      <View style={{ flex: 1, backgroundColor: C.bg }}>
        {/* Bundled server boot/error banner */}
        <If when={Boolean(hostError())}>
          <View
            style={{
              paddingHorizontal: 20,
              paddingVertical: 10,
              backgroundColor: C.redBg,
              borderBottomWidth: 1,
              borderColor: "rgba(248,81,73,0.35)",
              flexDirection: "row",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.red }}>
              {`Bundled server error: ${hostError()}`}
            </Text>
            <ActionButton label="Retry Start" compact={true} onPress={bootHost} />
          </View>
        </If>

        <If when={page() === "chat"}>
          <ChatView
            api={api}
            uiState={uiState}
            activeModel={selectedModel}
            onLoadModel={(m) => loadModel(m)}
            onGoModels={() => page.set("models")}
          />
        </If>
        <If when={page() === "models"}>
          <ModelsView
            api={api}
            catalog={catalog}
            uiState={uiState}
            configValues={configValues}
            onRefresh={() => {
              refreshStatic();
              pollTick();
            }}
            onLoadModel={(id) => {
              loadModel(id);
              page.set("chat");
            }}
          />
        </If>
        <If when={page() === "settings"}>
          <SettingsView
            api={api}
            schema={schema}
            configValues={configValues}
            uiState={uiState}
            onRefresh={() => {
              refreshStatic();
              pollTick();
            }}
            onReloadModel={(m) => loadModel(m)}
          />
        </If>
        <If when={page() === "telemetry"}>
          <TelemetryView uiState={uiState} stats={stats} />
        </If>
        <If when={page() === "diagnostics"}>
          <DiagnosticsView api={api} uiState={uiState} onRestartHost={restartHost} />
        </If>
      </View>
    </View>
  );
}

setColorScheme("dark");

mount(() => (
  <Window
    id="main"
    title="Modelator — Dual-GPU Local LLM Engine"
    defaultSize={{ width: 1400, height: 880 }}
    minSize={{ width: 1080, height: 700 }}
    defaultPosition="center"
    restoreBounds={true}
    onClosePress={() => {
      ServerHost.stopBundledServer();
    }}
  >
    {ModelatorApp}
  </Window>
));
