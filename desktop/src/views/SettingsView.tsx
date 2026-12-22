import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { ServerHost } from "whizzfer-native";
import { ApiClient, KeysResp, WorkspaceResp } from "../api";
import { showToast } from "../components/Shared";
import {
  Banner,
  Btn,
  CopyBtn,
  EmptyState,
  PageTop,
  Panel,
  PanelHead,
  ToggleSwitch,
} from "../components/Ui";
import {
  fmtAgo,
  fmtGbNum,
  FONT_MONO,
  FONT_SANS,
  MOTION,
  P,
  RADIUS,
  TABULAR,
} from "../theme";

export type SettingsTab = "keys" | "network" | "storage";

export function SettingsView(props: {
  api: () => ApiClient;
  initialTab?: SettingsTab;
  onRefreshOverview: () => void;
  onOpenCluster?: () => void;
}) {
  const tab = signal<SettingsTab>(props.initialTab ?? "keys");
  const ws = signal<WorkspaceResp | null>(null);
  const keysData = signal<KeysResp | null>(null);
  const loadErr = signal("");
  const statusMsg = signal("");
  const statusErr = signal("");
  const restartNeeded = signal(false);

  // API keys state
  const showAddKey = signal(false);
  const newKeyLabel = signal("");
  const newKeyCustom = signal("");
  const newSecret = signal<{ label: string; secret: string } | null>(null);

  // Network form
  const endpointPort = signal("8092");
  const uiPort = signal("8093");
  const allowedHosts = signal("");

  // Storage form
  const modelsDir = signal("");
  const sessionCacheGb = signal("10");
  const hfToken = signal("");
  const hfTouched = signal(false);

  function syncForms(w: WorkspaceResp) {
    endpointPort.set(String(w.engine_port ?? 8092));
    uiPort.set(String(w.ui_port ?? 8093));
    allowedHosts.set((w.allowed_hosts || []).join(", "));
    modelsDir.set(w.models_dir || "");
    sessionCacheGb.set(String(w.session_cache_gb ?? 10));
    hfToken.set("");
    hfTouched.set(false);
  }

  async function loadAll() {
    try {
      const [w, k] = await Promise.all([props.api().getWorkspace(), props.api().getKeys()]);
      ws.set(w);
      keysData.set(k);
      syncForms(w);
      loadErr.set("");
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    }
  }

  setTimeout(loadAll, 0);

  async function toggleRequireKey(checked: boolean) {
    statusErr.set("");
    try {
      const res = await props.api().saveWorkspace({ require_api_key: checked });
      ws.set(res);
      keysData.update((prev) => (prev ? { ...prev, require_api_key: checked } : prev));
      showToast(checked ? "API key required for clients" : "API key disabled");
      props.onRefreshOverview();
    } catch (e: any) {
      statusErr.set(String(e?.message || e));
    }
  }

  async function createKey() {
    const label = newKeyLabel().trim() || "Client key";
    const custom = newKeyCustom().trim() || undefined;
    statusErr.set("");
    try {
      const rec = await props.api().createKey(label, custom);
      newSecret.set({ label: rec.label, secret: rec.secret });
      newKeyLabel.set("");
      newKeyCustom.set("");
      showAddKey.set(false);
      await loadAll();
      props.onRefreshOverview();
      showToast("API key created");
    } catch (e: any) {
      statusErr.set(String(e?.message || e));
    }
  }

  async function revokeKey(id: string) {
    statusErr.set("");
    try {
      await props.api().deleteKey(id);
      await loadAll();
      props.onRefreshOverview();
      showToast("Key revoked");
    } catch (e: any) {
      statusErr.set(String(e?.message || e));
    }
  }

  async function saveNetwork() {
    statusMsg.set("");
    statusErr.set("");
    try {
      const hosts = allowedHosts()
        .split(/[,\n]/)
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await props.api().saveWorkspace({
        engine_port: parseInt(endpointPort(), 10) || 8092,
        ui_port: parseInt(uiPort(), 10) || 8093,
        allowed_hosts: hosts,
      });
      ws.set(res);
      syncForms(res);
      restartNeeded.set(Boolean(res.restart_needed));
      statusMsg.set(res.restart_needed ? "Saved. Restart Whizzfer to rebind ports or hosts." : "Network settings saved.");
      showToast("Saved network settings");
      props.onRefreshOverview();
    } catch (e: any) {
      statusErr.set(String(e?.message || e));
    }
  }

  async function saveStorage() {
    statusMsg.set("");
    statusErr.set("");
    try {
      const patch: Record<string, any> = {
        models_dir: modelsDir().trim(),
        session_cache_gb: parseFloat(sessionCacheGb()) || 10,
      };
      if (hfTouched()) patch.hf_token = hfToken().trim();
      const res = await props.api().saveWorkspace(patch);
      ws.set(res);
      syncForms(res);
      statusMsg.set("Storage settings saved.");
      showToast("Saved storage settings");
    } catch (e: any) {
      statusErr.set(String(e?.message || e));
    }
  }

  function pickModelsFolder() {
    const picked = ServerHost.pickFolder("Select models folder", modelsDir());
    if (picked) modelsDir.set(picked);
  }

  const keysList = computed(() => keysData()?.keys ?? []);
  const requireKey = computed(() => Boolean(keysData()?.require_api_key ?? ws()?.require_api_key));

  const subTabs: { id: SettingsTab; label: string }[] = [
    { id: "keys", label: "API keys" },
    { id: "network", label: "Network" },
    { id: "storage", label: "Storage" },
  ];

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop title="Settings" />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1080, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>
          <If when={Boolean(statusErr())}>
            <Banner tone="err" text={statusErr()} />
          </If>
          <If when={Boolean(statusMsg())}>
            <Banner tone={restartNeeded() ? "warn" : "ok"} text={statusMsg()} />
          </If>

          <View style={{ flexDirection: "row", alignItems: "flex-start", gap: 24 }}>
            {/* Subnav */}
            <View style={{ width: 176, gap: 3, flexShrink: 0 }}>
              <Each of={subTabs} key={(t) => t.id}>
                {(t) => {
                  const on = () => tab() === t().id;
                  return (
                    <Button
                      onPress={() => {
                        tab.set(t().id);
                        statusMsg.set("");
                        statusErr.set("");
                      }}
                      hoverStyle={{ backgroundColor: P()["surface-2"] }}
                      style={{
                        paddingHorizontal: 12,
                        height: 32,
                        borderRadius: RADIUS.md,
                        backgroundColor: on() ? P()["surface-2"] : "transparent",
                        justifyContent: "center",
                        alignItems: "flex-start",
                        transitionProperty: "background-color",
                        transitionDuration: MOTION.dur_ms,
                      }}
                    >
                      <Text
                        style={{
                          fontFamily: FONT_SANS,
                          fontSize: 13,
                          fontWeight: on() ? 600 : 500,
                          color: on() ? P().fg : P()["fg-2"],
                        }}
                      >
                        {t().label}
                      </Text>
                    </Button>
                  );
                }}
              </Each>
            </View>

            {/* Body */}
            <View style={{ flex: 1, gap: 16, minWidth: 0 }}>
              {/* ---- API keys ---- */}
              <If when={tab() === "keys"}>
                <View style={{ gap: 16 }}>
                  <If when={newSecret() != null}>
                    <View
                      style={{
                        padding: 16,
                        borderRadius: RADIUS.lg,
                        borderWidth: 1,
                        borderColor: P()["accent-line"],
                        backgroundColor: P()["accent-soft"],
                        gap: 8,
                      }}
                    >
                      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                          {`Key created: "${newSecret()!.label}"`}
                        </Text>
                        <Btn label="Dismiss" variant="ghost" compact={true} onPress={() => newSecret.set(null)} />
                      </View>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
                        Copy this secret now. For security, it will not be shown in full again.
                      </Text>
                      <View
                        style={{
                          flexDirection: "row",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 10,
                          paddingHorizontal: 12,
                          paddingVertical: 8,
                          borderRadius: RADIUS.md,
                          backgroundColor: P().input,
                          borderWidth: 1,
                          borderColor: P()["line-strong"],
                        }}
                      >
                        <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 12.5, color: P().fg, userSelect: "text" }}>
                          {newSecret()!.secret}
                        </Text>
                        <CopyBtn text={() => newSecret()!.secret} label="Copy" compact={true} onCopied={() => showToast("Copied API key")} />
                      </View>
                    </View>
                  </If>

                  <Panel>
                    <PanelHead
                      title="API keys"
                      sub="Single gate enforced on the OpenAI endpoint"
                      right={
                        <Btn
                          label="Add key"
                          glyph="+"
                          variant="primary"
                          compact={true}
                          onPress={() => showAddKey.update((v) => !v)}
                        />
                      }
                    />
                    <View
                      style={{
                        flexDirection: "row",
                        alignItems: "center",
                        justifyContent: "space-between",
                        paddingHorizontal: 16,
                        paddingVertical: 13,
                        borderBottomWidth: 1,
                        borderColor: P().line,
                      }}
                    >
                      <View style={{ gap: 2 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                          Require an API key
                        </Text>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                          Require Authorization: Bearer on /v1/* and remote /api/* requests.
                        </Text>
                      </View>
                      <ToggleSwitch checked={requireKey()} onChange={toggleRequireKey} />
                    </View>

                    <If when={showAddKey()}>
                      <View
                        style={{
                          padding: 16,
                          gap: 10,
                          backgroundColor: P()["surface-2"],
                          borderBottomWidth: 1,
                          borderColor: P().line,
                        }}
                      >
                        <View style={{ flexDirection: "row", gap: 10 }}>
                          <View style={{ flex: 1, gap: 4 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"] }}>Label</Text>
                            <Input
                              value={newKeyLabel()}
                              onChange={(e) => newKeyLabel.set(e.value)}
                              placeholder="e.g. Laptop CLI"
                              style={{
                                height: 32,
                                paddingHorizontal: 10,
                                borderRadius: RADIUS.md,
                                backgroundColor: P().input,
                                borderWidth: 1,
                                borderColor: P()["line-strong"],
                                color: P().fg,
                                placeholderColor: P()["fg-3"],
                                fontFamily: FONT_SANS,
                                fontSize: 12.5,
                              }}
                            />
                          </View>
                          <View style={{ flex: 1.2, gap: 4 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"] }}>
                              Custom key (optional)
                            </Text>
                            <Input
                              value={newKeyCustom()}
                              onChange={(e) => newKeyCustom.set(e.value)}
                              placeholder="Leave blank to generate whz_…"
                              style={{
                                height: 32,
                                paddingHorizontal: 10,
                                borderRadius: RADIUS.md,
                                backgroundColor: P().input,
                                borderWidth: 1,
                                borderColor: P()["line-strong"],
                                color: P().fg,
                                placeholderColor: P()["fg-3"],
                                fontFamily: FONT_MONO,
                                fontSize: 12,
                              }}
                            />
                          </View>
                        </View>
                        <View style={{ flexDirection: "row", justifyContent: "flex-end", gap: 8 }}>
                          <Btn label="Cancel" variant="ghost" compact={true} onPress={() => showAddKey.set(false)} />
                          <Btn label="Create key" variant="primary" compact={true} onPress={createKey} />
                        </View>
                      </View>
                    </If>

                    <If
                      when={keysList().length > 0}
                      else={
                        <EmptyState
                          compact={true}
                          title="No API keys yet"
                          desc="Add a key to protect remote access over Tailscale or your local network."
                        />
                      }
                    >
                      <Each of={keysList()} key={(k) => k.id}>
                        {(k, idx) => (
                          <View
                            style={{
                              flexDirection: "row",
                              alignItems: "center",
                              gap: 12,
                              paddingHorizontal: 16,
                              paddingVertical: 11,
                              borderBottomWidth: idx() < keysList().length - 1 ? 1 : 0,
                              borderColor: P().line,
                            }}
                          >
                            <View style={{ flex: 1, gap: 2 }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                                {k().label || "API key"}
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                                {k().masked}
                              </Text>
                            </View>
                            <Text style={{ width: 96, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                              {fmtAgo(k().created)}
                            </Text>
                            <Btn label="Revoke" variant="danger" compact={true} onPress={() => revokeKey(k().id)} />
                          </View>
                        )}
                      </Each>
                    </If>
                  </Panel>
                </View>
              </If>

              {/* ---- Network ---- */}
              <If when={tab() === "network"}>
                <Panel>
                  <PanelHead title="Network" sub="Ports and allowed hostnames" />
                  <View style={{ padding: 16, gap: 14 }}>
                    <View style={{ flexDirection: "row", gap: 14 }}>
                      <View style={{ flex: 1, gap: 5 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>Endpoint port (/v1)</Text>
                        <Input
                          value={endpointPort()}
                          onChange={(e) => endpointPort.set(e.value)}
                          style={{
                            height: 32,
                            paddingHorizontal: 10,
                            borderRadius: RADIUS.md,
                            backgroundColor: P().input,
                            borderWidth: 1,
                            borderColor: P()["line-strong"],
                            color: P().fg,
                            fontFamily: FONT_MONO,
                            fontSize: 12,
                            fontVariant: TABULAR,
                          }}
                        />
                      </View>
                      <View style={{ flex: 1, gap: 5 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>Console port</Text>
                        <Input
                          value={uiPort()}
                          onChange={(e) => uiPort.set(e.value)}
                          style={{
                            height: 32,
                            paddingHorizontal: 10,
                            borderRadius: RADIUS.md,
                            backgroundColor: P().input,
                            borderWidth: 1,
                            borderColor: P()["line-strong"],
                            color: P().fg,
                            fontFamily: FONT_MONO,
                            fontSize: 12,
                            fontVariant: TABULAR,
                          }}
                        />
                      </View>
                    </View>

                    <View style={{ gap: 5 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
                        Allowed remote hosts
                      </Text>
                      <Input
                        value={allowedHosts()}
                        onChange={(e) => allowedHosts.set(e.value)}
                        placeholder="e.g. mac-studio.tail1234.ts.net"
                        style={{
                          height: 32,
                          paddingHorizontal: 10,
                          borderRadius: RADIUS.md,
                          backgroundColor: P().input,
                          borderWidth: 1,
                          borderColor: P()["line-strong"],
                          color: P().fg,
                          placeholderColor: P()["fg-3"],
                          fontFamily: FONT_MONO,
                          fontSize: 12,
                        }}
                      />
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                        Comma-separated hostnames allowed to access the gateway and console.
                      </Text>
                    </View>

                    <View
                      style={{
                        padding: 12,
                        borderRadius: RADIUS.md,
                        backgroundColor: P().input,
                        borderWidth: 1,
                        borderColor: P().line,
                        gap: 8,
                      }}
                    >
                      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>
                          Tailscale serve snippet
                        </Text>
                        <CopyBtn
                          text={() => `tailscale serve --bg --https=8443 http://127.0.0.1:${endpointPort() || "8092"}`}
                          compact={true}
                          onCopied={() => showToast("Copied command")}
                        />
                      </View>
                      <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["syn-key"], userSelect: "text" }}>
                        {`tailscale serve --bg --https=8443 http://127.0.0.1:${endpointPort() || "8092"}`}
                      </Text>
                    </View>

                    <View
                      style={{
                        padding: 12,
                        borderRadius: RADIUS.md,
                        backgroundColor: P()["surface-2"],
                        borderWidth: 1,
                        borderColor: P().line,
                        flexDirection: "row",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 12,
                      }}
                    >
                      <View style={{ flex: 1, gap: 4 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>
                          Whizzfer Cluster (Apple Silicon)
                        </Text>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                          Manage Thunderbolt 5 RDMA, Bonjour peer discovery, pairing tokens, and per-node wired RAM limits from the Cluster tab.
                        </Text>
                      </View>
                      <If when={Boolean(props.onOpenCluster)}>
                        <Btn label="Manage Cluster" variant="secondary" compact={true} onPress={() => props.onOpenCluster?.()} />
                      </If>
                    </View>

                    <View style={{ flexDirection: "row", justifyContent: "flex-end" }}>
                      <Btn label="Save network settings" variant="primary" onPress={saveNetwork} />
                    </View>
                  </View>
                </Panel>
              </If>

              {/* ---- Storage ---- */}
              <If when={tab() === "storage"}>
                <Panel>
                  <PanelHead title="Storage" sub="Downloads, Hugging Face token, and session budget" />
                  <View style={{ padding: 16, gap: 14 }}>
                    <View style={{ gap: 5 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>Models folder</Text>
                      <View style={{ flexDirection: "row", gap: 8 }}>
                        <Input
                          value={modelsDir()}
                          onChange={(e) => modelsDir.set(e.value)}
                          placeholder={ServerHost.defaultModelsDir() || "~/Models"}
                          style={{
                            flex: 1,
                            height: 32,
                            paddingHorizontal: 10,
                            borderRadius: RADIUS.md,
                            backgroundColor: P().input,
                            borderWidth: 1,
                            borderColor: P()["line-strong"],
                            color: P().fg,
                            placeholderColor: P()["fg-3"],
                            fontFamily: FONT_MONO,
                            fontSize: 12,
                          }}
                        />
                        <Btn label="Browse…" variant="secondary" onPress={pickModelsFolder} />
                      </View>
                      <If when={ws()?.models_dir_free_mb != null}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR }}>
                          {`${fmtGbNum(ws()!.models_dir_free_mb!, 0)} GB free on this drive`}
                        </Text>
                      </If>
                    </View>

                    <View style={{ gap: 5 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
                        Hugging Face token
                      </Text>
                      <Input
                        value={hfToken()}
                        masked={true}
                        onChange={(e) => {
                          hfToken.set(e.value);
                          hfTouched.set(true);
                        }}
                        placeholder={ws()?.hf_token_set ? `Saved (${ws()!.hf_token_masked})` : "hf_… (required for gated repos)"}
                        style={{
                          height: 32,
                          paddingHorizontal: 10,
                          borderRadius: RADIUS.md,
                          backgroundColor: P().input,
                          borderWidth: 1,
                          borderColor: P()["line-strong"],
                          color: P().fg,
                          placeholderColor: P()["fg-3"],
                          fontFamily: FONT_MONO,
                          fontSize: 12,
                        }}
                      />
                    </View>

                    <View style={{ gap: 5 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
                        Session cache budget (GB)
                      </Text>
                      <Input
                        value={sessionCacheGb()}
                        onChange={(e) => sessionCacheGb.set(e.value)}
                        style={{
                          width: 120,
                          height: 32,
                          paddingHorizontal: 10,
                          borderRadius: RADIUS.md,
                          backgroundColor: P().input,
                          borderWidth: 1,
                          borderColor: P()["line-strong"],
                          color: P().fg,
                          fontFamily: FONT_MONO,
                          fontSize: 12,
                          fontVariant: TABULAR,
                        }}
                      />
                    </View>

                    <If when={Boolean(ws()?.config_path)}>
                      <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingTop: 4, borderTopWidth: 1, borderColor: P().line }}>
                        <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1, flexShrink: 1 }}>
                          {ws()!.config_path}
                        </Text>
                        <CopyBtn text={() => ws()!.config_path} compact={true} onCopied={() => showToast("Copied config path")} />
                      </View>
                    </If>

                    <View style={{ flexDirection: "row", justifyContent: "flex-end" }}>
                      <Btn label="Save storage settings" variant="primary" onPress={saveStorage} />
                    </View>
                  </View>
                </Panel>
              </If>
            </View>
          </View>
        </View>
      </Scroll>
    </View>
  );
}
