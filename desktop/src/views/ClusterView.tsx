import { cleanup, computed, Scroll, signal, Text, View } from "nsh";
import { Input, Slider } from "nsh/base";
import { ServerHost } from "whizzfer-native";
import {
  ApiClient,
  BonjourPeer,
  BonjourPollResp,
  ClusterActiveShard,
  ClusterKvNode,
  ClusterNode,
  ClusterPairTokenResp,
  ClusterResp,
} from "../api";
import { showToast } from "../components/Shared";
import {
  Badge,
  BadgeTone,
  Banner,
  Btn,
  CopyBtn,
  Dot,
  EmptyState,
  MeterBar,
  PageTop,
  Panel,
  PanelHead,
  SectionTitle,
} from "../components/Ui";
import { fmtNum, FONT_MONO, FONT_SANS, P, RADIUS, TABULAR } from "../theme";

function nodeIdOf(n: { node_id?: string; id?: string }): string {
  return n.node_id || n.id || "";
}

function normalizePreflight(raw: ClusterResp["preflight"]): { level: string; title: string; detail: string; fix_cmd: string }[] {
  const list = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object"
    ? raw.items ?? raw.checks ?? raw.warnings ?? []
    : [];
  return list
    .filter(Boolean)
    .map((it: any) => {
      if (typeof it === "string") return { level: "warn", title: it, detail: "", fix_cmd: "" };
      const level = it.level || it.severity || (it.ok === false ? "warn" : "info");
      const title = it.title || it.name || it.message || "Preflight check";
      const detail = it.detail || (it.title && it.message ? it.message : "");
      const fix_cmd = it.fix_cmd || it.fix || "";
      return { level, title, detail, fix_cmd };
    });
}

function shortFp(fp?: string): string {
  const s = String(fp || "").replace(/^sha256:/i, "");
  return s.length > 16 ? `${s.slice(0, 8)}…${s.slice(-6)}` : s || "—";
}

function nodeWiredBudgetGb(n: ClusterNode): number {
  const ramGb = Number(n.hardware?.ram_gb || 0);
  const pct = Number(n.ram_pct ?? 75);
  if (ramGb > 0) return (ramGb * pct) / 100;
  return Number(n.hardware?.wired_limit_gb || 0);
}

function hasVersionMismatch(node: ClusterNode, ver?: ClusterResp["version"]): boolean {
  if (!ver || typeof ver !== "object") return false;
  const hw = node.hardware || {};
  const nv = node.versions || node.version || {};
  const rev = hw.cluster_rev || nv.cluster_rev;
  const mlx = hw.mlx_version || nv.mlx_version;
  const mlxlm = hw.mlx_lm_version || nv.mlx_lm_version;
  if (ver.cluster_rev && rev && rev !== ver.cluster_rev) return true;
  if (ver.mlx_version && mlx && mlx !== ver.mlx_version) return true;
  if (ver.mlx_lm_version && mlxlm && mlxlm !== ver.mlx_lm_version) return true;
  return false;
}

function sliderValNum(v: number | [number, number]): number {
  return Array.isArray(v) ? v[0] : v;
}

export function ClusterView(props: {
  api: () => ApiClient;
  onNewClusterDeployment: () => void;
  onOpenDeployment: (name: string) => void;
  onRefreshOverview: () => void;
}) {
  const data = signal<ClusterResp | null>(null);
  const loadErr = signal("");
  const actionErr = signal("");

  const showAddPanel = signal(false);
  const pairToken = signal<ClusterPairTokenResp | null>(null);
  const pairTokenLoading = signal(false);
  const manualHost = signal("");
  const manualPort = signal("8095");
  const manualToken = signal("");
  const manualPairing = signal(false);

  const benchRunning = signal(false);
  const busyNodeId = signal("");

  // Local slider drafts while dragging so UI updates smoothly before committing on release
  const ramDraft = signal<Record<string, number>>({});
  const ssdDraft = signal<Record<string, number>>({});
  const cpuDraft = signal<Record<string, number>>({});

  // Native macOS NWBrowser Bonjour discovery state
  const bonjour = signal<BonjourPollResp | null>(null);

  function startAndPollBonjour() {
    try {
      const hostAny = ServerHost as any;
      if (typeof hostAny.startBonjourScan === "function") {
        hostAny.startBonjourScan();
      }
      pollBonjourOnce();
    } catch {
      // Non-macOS or unsupported build
    }
  }

  function pollBonjourOnce() {
    try {
      const hostAny = ServerHost as any;
      if (typeof hostAny.pollBonjourPeers === "function") {
        const raw = hostAny.pollBonjourPeers();
        const parsed = JSON.parse(raw || "{}") as BonjourPollResp;
        bonjour.set(parsed);
      }
    } catch {
      // ignore
    }
  }

  function openLocalNetworkSettings() {
    try {
      const hostAny = ServerHost as any;
      if (typeof hostAny.openLocalNetworkSettings === "function") {
        hostAny.openLocalNetworkSettings();
        showToast("Opened macOS Local Network privacy settings");
      }
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function load(silent = false) {
    try {
      const res = await props.api().getCluster();
      data.set(res);
      loadErr.set("");
      if (!manualPort()) manualPort.set(String(res.worker_port || 8095));
    } catch (e: any) {
      if (!silent || !data()) loadErr.set(String(e?.message || e));
    }
  }

  setTimeout(() => {
    load(false);
    startAndPollBonjour();
  }, 0);

  const pollTimer = setInterval(() => {
    load(true);
    pollBonjourOnce();
  }, 2500);
  cleanup(() => clearInterval(pollTimer));

  const nodes = computed(() => data()?.nodes ?? []);
  const onlineNodes = computed(() => nodes().filter((n) => n.status === "online"));
  const pooledWiredGb = computed(() => onlineNodes().reduce((a, n) => a + nodeWiredBudgetGb(n), 0));
  const totalRamGb = computed(() => onlineNodes().reduce((a, n) => a + Number(n.hardware?.ram_gb || 0), 0));

  const fabricInfo = computed((): { label: string; tone: BadgeTone; detail: string } => {
    const on = onlineNodes();
    const allRdma = on.length > 0 && on.every((n) => Boolean(n.hardware?.rdma_ready));
    const anyRdma = on.some((n) => Boolean(n.hardware?.rdma_ready));
    const hasJaccl = on.some((n) => String(n.measured_link?.backend || "").toLowerCase().includes("jaccl"));
    if (allRdma || hasJaccl) return { label: "TB5 RDMA · jaccl", tone: "accent", detail: "Zero-copy Thunderbolt RDMA" };
    if (anyRdma) return { label: "Mixed RDMA / Ring TCP", tone: "warn", detail: "Partial RDMA availability" };
    return { label: "Ring TCP", tone: "plain", detail: "Ethernet / Thunderbolt IP / Tailscale" };
  });

  const mismatchedNodes = computed(() => {
    const ver = data()?.version;
    return nodes().filter((n) => n.role !== "primary" && hasVersionMismatch(n, ver));
  });

  const primaryWiredMb = computed(() => {
    const prim = nodes().find((n) => n.role === "primary") ?? nodes()[0];
    if (!prim) return 65536;
    return Math.max(4096, Math.round(nodeWiredBudgetGb(prim) * 1024));
  });

  const preflightItems = computed(() => normalizePreflight(data()?.preflight));

  const versionLabel = computed(() => {
    const v = data()?.version;
    if (!v) return "mlx";
    if (typeof v === "string") return v;
    const base = v.mlx_version ? `mlx ${v.mlx_version}` : v.whizzfer_version || "mlx";
    return v.cluster_rev ? `${base} · ${v.cluster_rev}` : base;
  });

  const installCmd = computed(() => pairToken()?.install_cmd || pairToken()?.install_command || "");
  const joinCmd = computed(() => pairToken()?.join_cmd || pairToken()?.join_command || "");

  const kvTotalUsedGb = computed(() => {
    const kv = data()?.kv_parking;
    if (!kv) return null;
    if (kv.total_used_gb != null) return kv.total_used_gb;
    if (kv.total_bytes != null) return kv.total_bytes / 1024 ** 3;
    return null;
  });

  const kvNodesList = computed((): ClusterKvNode[] => {
    const kv = data()?.kv_parking;
    if (!kv) return [];
    const raw = kv.nodes ?? kv.per_node;
    if (!raw) return [];
    if (Array.isArray(raw)) return raw;
    return Object.entries(raw).map(([node_id, info]) => ({ node_id, ...info }));
  });

  const discoveredPeers = computed((): BonjourPeer[] => bonjour()?.peers ?? []);
  const bonjourDenied = computed(() => Boolean(bonjour()?.denied));

  async function generateToken() {
    pairTokenLoading.set(true);
    actionErr.set("");
    try {
      const res = await props.api().createClusterPairToken();
      pairToken.set(res);
      manualToken.set(res.token || "");
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    } finally {
      pairTokenLoading.set(false);
    }
  }

  function openAddSecondary() {
    const next = !showAddPanel();
    showAddPanel.set(next);
    if (next && !pairToken()) generateToken();
  }

  async function submitManualPair(hostOverride?: string, portOverride?: number) {
    const host = (hostOverride ?? manualHost()).trim();
    const port = portOverride ?? (parseInt(manualPort(), 10) || data()?.worker_port || 8095);
    let token = manualToken().trim();
    if (!host) {
      actionErr.set("Enter a host, IP, or Tailscale hostname.");
      return;
    }
    if (!token && pairToken()?.token) token = pairToken()!.token;
    manualPairing.set(true);
    actionErr.set("");
    try {
      await props.api().pairClusterManual({ host, port, token });
      showToast(`Paired ${host}:${port}`);
      manualHost.set("");
      showAddPanel.set(false);
      await load(false);
      props.onRefreshOverview();
    } catch (e: any) {
      actionErr.set(`Pairing failed: ${String(e?.message || e)}`);
    } finally {
      manualPairing.set(false);
    }
  }

  async function pairDiscoveredPeer(peer: BonjourPeer) {
    const host = peer.host || `${peer.name}.local`;
    const port = peer.port || data()?.worker_port || 8095;
    manualHost.set(host);
    manualPort.set(String(port));
    if (!pairToken()) {
      await generateToken();
    }
    showAddPanel.set(true);
    await submitManualPair(host, port);
  }

  async function runBenchmark() {
    if (benchRunning()) return;
    benchRunning.set(true);
    actionErr.set("");
    try {
      const res = await props.api().runClusterBenchmark();
      const count = (res.links || []).length;
      showToast(`Benchmark complete (${count} link${count === 1 ? "" : "s"} measured)`);
      await load(false);
    } catch (e: any) {
      actionErr.set(`Benchmark failed: ${String(e?.message || e)}`);
    } finally {
      benchRunning.set(false);
    }
  }

  async function saveNodePatch(nodeId: string, patch: { role?: string; ram_pct?: number; ssd_pct?: number; cpu_threads?: number }) {
    actionErr.set("");
    try {
      await props.api().updateClusterNode(nodeId, patch);
      showToast("Saved cluster node settings");
      await load(true);
      props.onRefreshOverview();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function probeNode(nodeId: string) {
    busyNodeId.set(nodeId);
    actionErr.set("");
    try {
      await props.api().probeClusterNode(nodeId);
      showToast("Node probed");
      await load(true);
    } catch (e: any) {
      actionErr.set(`Probe failed: ${String(e?.message || e)}`);
    } finally {
      busyNodeId.set("");
    }
  }

  async function updateWorker(nodeId: string) {
    busyNodeId.set(nodeId);
    actionErr.set("");
    try {
      const res = await props.api().updateClusterNodeWorker(nodeId);
      showToast(`Worker update: ${res.status || "triggered"}`);
      await load(true);
    } catch (e: any) {
      actionErr.set(`Update failed: ${String(e?.message || e)}`);
    } finally {
      busyNodeId.set("");
    }
  }

  async function removeNode(node: ClusterNode) {
    const nid = nodeIdOf(node);
    busyNodeId.set(nid);
    actionErr.set("");
    try {
      await props.api().deleteClusterNode(nid);
      showToast(`Removed ${node.name || nid}`);
      await load(false);
      props.onRefreshOverview();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    } finally {
      busyNodeId.set("");
    }
  }

  async function copyTuningPlist() {
    try {
      const xml = await props.api().getClusterTuningPlist(primaryWiredMb(), true);
      ServerHost.copyText(xml);
      showToast("Copied com.whizzfer.tuning.plist");
    } catch (e: any) {
      actionErr.set(`Could not fetch tuning.plist: ${String(e?.message || e)}`);
    }
  }

  function downloadTuningPlist() {
    ServerHost.openUrl(props.api().clusterTuningPlistUrl(primaryWiredMb(), true));
  }

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        title="Cluster"
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <Btn
              label={benchRunning() ? "Benchmarking…" : "Run 2s Link Benchmark"}
              variant="secondary"
              disabled={benchRunning()}
              onPress={runBenchmark}
            />
            <Btn
              label={showAddPanel() ? "Close Pair Panel" : "Add Secondary Mac"}
              glyph={showAddPanel() ? undefined : "+"}
              variant="primary"
              onPress={openAddSecondary}
            />
            <Btn label="Refresh" variant="ghost" compact={true} onPress={() => { load(false); pollBonjourOnce(); }} />
          </View>
        }
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <SectionTitle
            title=""
            desc="Native Apple Silicon MLX clustering over Thunderbolt 5 RDMA (jaccl), Thunderbolt IP, LAN, and Tailscale. Manage wired memory caps, preflight checks, and live distributed shards."
          />

          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>
          <If when={Boolean(actionErr())}>
            <Banner tone="err" text={actionErr()} />
          </If>

          {/* macOS Local Network Privacy TCC denial alert */}
          <If when={bonjourDenied()}>
            <Banner
              tone="warn"
              text="macOS Local Network access is denied for Whizzfer. Automatic Thunderbolt / LAN peer discovery (_whizzfer._tcp) is blocked until enabled in Privacy & Security -> Local Network."
              right={
                <Btn
                  label="Open Local Network Settings"
                  variant="primary"
                  compact={true}
                  onPress={openLocalNetworkSettings}
                />
              }
            />
          </If>

          {/* Cluster Summary Bar */}
          <Panel>
            <View style={{ flexDirection: "row", alignItems: "stretch" }}>
              <View style={{ flex: 1, paddingHorizontal: 16, paddingVertical: 14, gap: 3, borderRightWidth: 1, borderColor: P().line }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Pooled wired RAM budget</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 19, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                  {`${fmtNum(pooledWiredGb(), 1)} GB`}
                </Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR }}>
                  {`of ${fmtNum(totalRamGb(), 0)} GB unified across online Macs`}
                </Text>
              </View>
              <View style={{ flex: 0.85, paddingHorizontal: 16, paddingVertical: 14, gap: 3, borderRightWidth: 1, borderColor: P().line }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Nodes online</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 19, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                  {`${onlineNodes().length} / ${nodes().length}`}
                </Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                  {`Control :${data()?.control_port ?? 8093}`}
                </Text>
              </View>
              <View style={{ flex: 1, paddingHorizontal: 16, paddingVertical: 14, gap: 5, borderRightWidth: 1, borderColor: P().line }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Active fabric</Text>
                <View style={{ flexDirection: "row" }}>
                  <Badge label={fabricInfo().label} tone={fabricInfo().tone} />
                </View>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                  {fabricInfo().detail}
                </Text>
              </View>
              <View style={{ flex: 0.9, paddingHorizontal: 16, paddingVertical: 14, gap: 3 }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Cluster runtime</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                  {versionLabel()}
                </Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                  {(data()?.last_benchmark?.links?.length ?? 0) > 0
                    ? `${data()!.last_benchmark!.links!.length} link(s) benchmarked`
                    : "Not benchmarked yet"}
                </Text>
              </View>
            </View>
          </Panel>

          {/* Expandable Add Secondary Mac & Manual IP/Tailscale Pair Panel */}
          <If when={showAddPanel()}>
            <Panel>
              <PanelHead
                title="Add Secondary Mac"
                sub="One-command Thunderbolt / LAN installer or manual IP / Tailscale pairing"
                right={
                  <Btn
                    label={pairTokenLoading() ? "Generating…" : "New token"}
                    variant="secondary"
                    compact={true}
                    disabled={pairTokenLoading()}
                    onPress={generateToken}
                  />
                }
              />
              <View style={{ padding: 16, gap: 14, borderTopWidth: 1, borderColor: P().line }}>
                <If when={pairToken() != null}>
                  <View
                    style={{
                      padding: 14,
                      borderRadius: RADIUS.md,
                      backgroundColor: P()["accent-soft"],
                      borderWidth: 1,
                      borderColor: P()["accent-line"],
                      gap: 10,
                    }}
                  >
                    <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                        One-command Secondary installer
                      </Text>
                      <Badge label={`Token ${pairToken()!.token}`} tone="accent" mono={true} />
                    </View>
                    <If when={Boolean(installCmd())}>
                      <View
                        style={{
                          flexDirection: "row",
                          alignItems: "center",
                          gap: 8,
                          paddingHorizontal: 10,
                          paddingVertical: 7,
                          borderRadius: RADIUS.sm,
                          backgroundColor: P().input,
                          borderWidth: 1,
                          borderColor: P()["line-strong"],
                        }}
                      >
                        <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: P().fg, userSelect: "text" }}>
                          {installCmd()}
                        </Text>
                        <CopyBtn
                          text={() => installCmd()}
                          label="Copy"
                          compact={true}
                          onCopied={() => showToast("Copied installer command")}
                        />
                      </View>
                    </If>
                    <If when={Boolean(joinCmd())}>
                      <View style={{ gap: 4 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"] }}>
                          Already have Whizzfer installed? Join directly:
                        </Text>
                        <View
                          style={{
                            flexDirection: "row",
                            alignItems: "center",
                            gap: 8,
                            paddingHorizontal: 10,
                            paddingVertical: 7,
                            borderRadius: RADIUS.sm,
                            backgroundColor: P().input,
                            borderWidth: 1,
                            borderColor: P()["line-strong"],
                          }}
                        >
                          <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: P().fg, userSelect: "text" }}>
                            {joinCmd()}
                          </Text>
                          <CopyBtn
                            text={() => joinCmd()}
                            label="Copy"
                            compact={true}
                            onCopied={() => showToast("Copied join command")}
                          />
                        </View>
                      </View>
                    </If>
                  </View>
                </If>

                <View style={{ gap: 8 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                    Manual IP / Tailscale Pairing
                  </Text>
                  <View style={{ flexDirection: "row", gap: 8, alignItems: "center" }}>
                    <Input
                      value={manualHost()}
                      onChange={(e) => manualHost.set(e.value)}
                      placeholder="192.168.1.42 or mac-studio.tailnet.ts.net"
                      style={{
                        flex: 1.5,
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
                    <Input
                      value={manualPort()}
                      onChange={(e) => manualPort.set(e.value)}
                      placeholder="8095"
                      style={{
                        width: 82,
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
                    <Input
                      value={manualToken()}
                      onChange={(e) => manualToken.set(e.value)}
                      placeholder="Pairing token"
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
                    <Btn
                      label={manualPairing() ? "Pairing…" : "Pair node"}
                      variant="primary"
                      compact={true}
                      disabled={manualPairing()}
                      onPress={() => submitManualPair()}
                    />
                  </View>
                </View>
              </View>
            </Panel>
          </If>

          {/* Native macOS NWBrowser Discovered Peers */}
          <If when={Boolean(bonjour()?.supported) && (discoveredPeers().length > 0 || !bonjourDenied())}>
            <Panel>
              <PanelHead
                title="Discovered Nearby Macs"
                sub="Native macOS NWBrowser (_whizzfer._tcp over LAN & Thunderbolt)"
                right={
                  <Badge
                    label={bonjour()?.running ? `${discoveredPeers().length} found` : "Scanning…"}
                    tone={discoveredPeers().length > 0 ? "accent" : "plain"}
                  />
                }
              />
              <If
                when={discoveredPeers().length > 0}
                else={
                  <View style={{ paddingHorizontal: 16, paddingBottom: 14 }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                      Listening for Whizzfer Secondary Macs advertising _whizzfer._tcp on local network &amp; Thunderbolt links.
                    </Text>
                  </View>
                }
              >
                <View style={{ borderTopWidth: 1, borderColor: P().line }}>
                  <Each of={discoveredPeers()} key={(p) => `${p.name}:${p.host || ""}`}>
                    {(peer, idx) => {
                      const ifaces = () => (peer().interfaces ?? []).map((i) => i.name).filter(Boolean).join(", ");
                      const chipTxt = () => peer().txt?.chip || "";
                      const ramTxt = () => (peer().txt?.ram_gb ? `${peer().txt!.ram_gb} GB` : "");
                      return (
                        <View
                          style={{
                            flexDirection: "row",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 12,
                            paddingHorizontal: 16,
                            paddingVertical: 10,
                            borderBottomWidth: idx() < discoveredPeers().length - 1 ? 1 : 0,
                            borderColor: P().line,
                          }}
                        >
                          <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flex: 1, minWidth: 0 }}>
                            <Dot kind="ok" size={7} />
                            <View style={{ gap: 2, minWidth: 0 }}>
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                                  {peer().name}
                                </Text>
                                <If when={Boolean(chipTxt())}>
                                  <Badge label={chipTxt()} tone="plain" />
                                </If>
                                <If when={Boolean(ramTxt())}>
                                  <Badge label={ramTxt()} tone="plain" />
                                </If>
                                <If when={Boolean(ifaces())}>
                                  <Badge label={ifaces()} tone="plain" mono={true} />
                                </If>
                              </View>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                                {`${peer().host || `${peer().name}.local`}:${peer().port ?? 8095}`}
                              </Text>
                            </View>
                          </View>
                          <Btn
                            label="Pair"
                            variant="primary"
                            compact={true}
                            onPress={() => pairDiscoveredPeer(peer())}
                          />
                        </View>
                      );
                    }}
                  </Each>
                </View>
              </If>
            </Panel>
          </If>

          {/* Preflight & macOS LaunchDaemon Tuning */}
          <View style={{ gap: 8 }}>
            <Each of={preflightItems()} key={(p, i) => `${p.title}:${i}`}>
              {(pf) => {
                const tone = () => (pf().level === "err" || pf().level === "error" ? "err" : pf().level === "warn" ? "warn" : "info");
                return (
                  <Banner
                    tone={tone()}
                    text={`${pf().title}${pf().detail ? ` — ${pf().detail}` : ""}`}
                    right={
                      <If when={Boolean(pf().fix_cmd)}>
                        <CopyBtn
                          text={() => pf().fix_cmd || ""}
                          label="Copy fix"
                          compact={true}
                          onCopied={() => showToast("Copied fix command")}
                        />
                      </If>
                    }
                  />
                );
              }}
            </Each>

            <Each of={mismatchedNodes()} key={(n, i) => nodeIdOf(n) || String(i)}>
              {(n) => {
                const nid = () => nodeIdOf(n());
                return (
                  <Banner
                    tone="warn"
                    text={`Version mismatch on ${n().name || nid()} (rev ${n().hardware?.cluster_rev || "?"}, mlx ${n().hardware?.mlx_version || "?"}). Push an update to match Primary.`}
                    right={
                      <Btn
                        label={busyNodeId() === nid() ? "Updating…" : "Push Update"}
                        variant="secondary"
                        compact={true}
                        disabled={busyNodeId() === nid()}
                        onPress={() => updateWorker(nid())}
                      />
                    }
                  />
                );
              }}
            </Each>

            <Panel>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  paddingHorizontal: 16,
                  paddingVertical: 12,
                }}
              >
                <View style={{ flex: 1, gap: 2 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                    macOS Reboot-Safe Tuning (com.whizzfer.tuning.plist)
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                    {`Applies sysctl iogpu.wired_limit_mb=${primaryWiredMb()} and disables bridge0 at boot for Thunderbolt RDMA.`}
                  </Text>
                </View>
                <View style={{ flexDirection: "row", gap: 6 }}>
                  <Btn label="Copy plist" variant="secondary" compact={true} onPress={copyTuningPlist} />
                  <Btn label="Download plist" variant="ghost" compact={true} onPress={downloadTuningPlist} />
                </View>
              </View>
            </Panel>
          </View>

          {/* Node Cards */}
          <If
            when={nodes().length > 0}
            else={
              <Panel>
                <EmptyState
                  title="No cluster nodes registered yet"
                  desc="Add a Secondary Mac over Thunderbolt 5 RDMA, LAN, or Tailscale to pool Apple Silicon memory."
                  action={<Btn label="Add Secondary Mac" variant="primary" onPress={openAddSecondary} />}
                />
              </Panel>
            }
          >
            <View style={{ gap: 12 }}>
              <Each of={nodes()} key={(n, i) => nodeIdOf(n) || String(i)}>
                {(n) => {
                  const id = () => nodeIdOf(n());
                  const hw = () => n().hardware || {};
                  const isPrimary = () => n().role === "primary";
                  const ramGb = () => Number(hw().ram_gb || 0);
                  const ssdFreeGb = () => Number(hw().ssd_free_gb || hw().ssd_total_gb || 0);
                  const maxCores = () => Math.max(1, Number(hw().cpu_cores || 16));
                  const ramPct = () => ramDraft()[id()] ?? n().ram_pct ?? 75;
                  const ssdPct = () => ssdDraft()[id()] ?? n().ssd_pct ?? 0;
                  const cpuThreads = () =>
                    Math.min(maxCores(), Math.max(1, cpuDraft()[id()] ?? n().cpu_threads ?? Math.max(1, Math.floor(maxCores() / 2))));
                  const wiredCapGb = () => (ramGb() > 0 ? (ramGb() * ramPct()) / 100 : Number(hw().wired_limit_gb || 0));
                  const ssdCapGb = () => (ssdFreeGb() * ssdPct()) / 100;
                  const mismatch = () => !isPrimary() && hasVersionMismatch(n(), data()?.version);
                  const busy = () => busyNodeId() === id();
                  const dotKind = () => (n().status === "online" ? "ok" : n().status === "pairing" ? "warn" : "err");
                  const tbText = () => {
                    const tp = hw().tb_ports;
                    if (Array.isArray(tp)) return tp.length > 0 ? tp.join(", ") : "None";
                    return tp != null ? String(tp) : "—";
                  };
                  const linkText = () => {
                    const lk = n().measured_link;
                    if (!lk) return "Not measured";
                    const bw = lk.bw_gbps ?? lk.bandwidth_gbps;
                    const lat = lk.latency_us != null
                      ? `${fmtNum(lk.latency_us, 0)} µs`
                      : lk.latency_ms != null
                      ? `${fmtNum(lk.latency_ms, 2)} ms`
                      : "—";
                    return `${lk.backend || "link"} · ${lat} · ${bw != null ? `${fmtNum(bw, 1)} Gbps` : "—"}`;
                  };

                  return (
                    <Panel>
                      <View
                        style={{
                          flexDirection: "row",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 10,
                          paddingHorizontal: 16,
                          paddingVertical: 12,
                          borderBottomWidth: 1,
                          borderColor: P().line,
                        }}
                      >
                        <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flex: 1, minWidth: 0 }}>
                          <Dot kind={dotKind()} size={8} />
                          <View style={{ gap: 2, minWidth: 0 }}>
                            <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 14, fontWeight: 600, color: P().fg }}>
                                {n().name || id()}
                              </Text>
                              <Badge label={isPrimary() ? "Primary" : "Secondary"} tone={isPrimary() ? "accent" : "plain"} />
                              <Badge label={hw().rdma_ready ? "RDMA Ready" : "Ring TCP"} tone={hw().rdma_ready ? "accent" : "plain"} />
                              <If when={(Boolean(n().tb_ip) && n().host === n().tb_ip) || Boolean(n().host && n().host.startsWith("169.254."))}>
                                <Badge label="Thunderbolt IP" tone="accent" />
                              </If>
                              <If when={Boolean(n().lan_ip) && n().host !== n().tb_ip && !(n().host && n().host.startsWith("169.254."))}>
                                <Badge label="LAN" tone="plain" />
                              </If>
                              <If when={Boolean(n().fallback_host)}>
                                <Badge label="Fallback configured" tone="plain" />
                              </If>
                              <If when={n().latency_ms != null}>
                                <Badge label={`${fmtNum(n().latency_ms, 1)} ms`} tone="plain" mono={true} />
                              </If>
                              <If when={Boolean(hw().bridge0_up)}>
                                <Badge label="bridge0 up" tone="warn" />
                              </If>
                            </View>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"] }}>
                              {`${n().host || "127.0.0.1"}:${n().port || (isPrimary() ? (data()?.control_port ?? 8094) : 8095)} · fp ${shortFp(n().cert_fp)}`}
                            </Text>
                            <If when={Boolean(n().tb_ip || n().lan_ip || n().fallback_host)}>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"] }}>
                                {[
                                  n().tb_ip ? `TB IP: ${n().tb_ip}` : "",
                                  n().lan_ip ? `LAN IP: ${n().lan_ip}` : "",
                                  n().fallback_host ? `Fallback: ${n().fallback_host}` : "",
                                ]
                                  .filter(Boolean)
                                  .join("  ·  ")}
                              </Text>
                            </If>
                            <If when={Boolean(n().error)}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P().err }}>
                                {n().error!}
                              </Text>
                            </If>
                          </View>
                        </View>
                        <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                          <Btn
                            label={`Set ${isPrimary() ? "Secondary" : "Primary"}`}
                            variant="ghost"
                            compact={true}
                            onPress={() => saveNodePatch(id(), { role: isPrimary() ? "secondary" : "primary" })}
                          />
                          <Btn
                            label={busy() ? "Probing…" : "Probe"}
                            variant="secondary"
                            compact={true}
                            disabled={busy()}
                            onPress={() => probeNode(id())}
                          />
                          <If when={mismatch()}>
                            <Btn
                              label="Update Worker"
                              variant="secondary"
                              compact={true}
                              disabled={busy()}
                              onPress={() => updateWorker(id())}
                            />
                          </If>
                          <If when={!isPrimary()}>
                            <Btn
                              label="Remove"
                              variant="danger"
                              compact={true}
                              disabled={busy()}
                              onPress={() => removeNode(n())}
                            />
                          </If>
                        </View>
                      </View>

                      <View style={{ padding: 16, gap: 14 }}>
                        {/* Specs grid */}
                        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 16 }}>
                          <View style={{ minWidth: 160, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Apple Silicon</Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>
                              {hw().chip || "Unknown"}
                            </Text>
                          </View>
                          <View style={{ minWidth: 130, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Memory BW</Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, fontVariant: TABULAR }}>
                              {hw().bw_gbps ? `${fmtNum(hw().bw_gbps, 0)} GB/s` : "—"}
                            </Text>
                          </View>
                          <View style={{ minWidth: 180, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Wired / Unified RAM</Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, fontVariant: TABULAR }}>
                              {ramGb() > 0 ? `${fmtNum(hw().wired_used_gb ?? 0, 1)} / ${fmtNum(wiredCapGb(), 1)} GB (${fmtNum(ramGb(), 0)} GB)` : "—"}
                            </Text>
                          </View>
                          <View style={{ minWidth: 140, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Thunderbolt</Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>
                              {tbText()}
                            </Text>
                          </View>
                          <View style={{ minWidth: 180, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Measured Link</Text>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg }}>
                              {linkText()}
                            </Text>
                          </View>
                          <View style={{ minWidth: 160, gap: 2 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>MLX Runtime</Text>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg }}>
                              {(() => {
                                const mv = hw().mlx_version || n().versions?.mlx_version || n().version?.mlx_version;
                                const mlm = hw().mlx_lm_version || n().versions?.mlx_lm_version || n().version?.mlx_lm_version;
                                if (!mv && !mlm) return "—";
                                return [mv ? `mlx ${mv}` : "", mlm ? `mlx-lm ${mlm}` : ""].filter(Boolean).join(" · ");
                              })()}
                            </Text>
                          </View>
                        </View>

                        <View style={{ height: 1, backgroundColor: P().line }} />

                        {/* Interactive Sliders */}
                        <View style={{ flexDirection: "row", gap: 18 }}>
                          {/* RAM % Slider */}
                          <View style={{ flex: 1, gap: 6 }}>
                            <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>
                                RAM Cap
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 12, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                                {`${ramPct()}%${ramGb() > 0 ? ` · ${fmtNum(wiredCapGb(), 1)} GB` : ""}`}
                              </Text>
                            </View>
                            <Slider
                              value={ramPct()}
                              min={25}
                              max={90}
                              step={1}
                              accessibilityLabel={`RAM percentage cap for ${n().name || id()}`}
                              onChange={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                ramDraft.update((prev) => ({ ...prev, [id()]: v }));
                              }}
                              onChangeEnd={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                ramDraft.update((prev) => {
                                  const next = { ...prev };
                                  delete next[id()];
                                  return next;
                                });
                                saveNodePatch(id(), { ram_pct: v });
                              }}
                              trackStyle={{ height: 18, justifyContent: "center" }}
                              indicatorStyle={{ height: 4, borderRadius: 2, backgroundColor: P()["surface-3"] }}
                              rangeStyle={{ borderRadius: 2, backgroundColor: ramPct() > 75 ? P().warn : P()["accent-solid"] }}
                              thumbStyle={{ width: 14, height: 14, borderRadius: 7, backgroundColor: P().surface, borderWidth: 1.5, borderColor: P()["accent-solid"] }}
                            />
                            <If when={ramPct() > 75}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P().warn }}>
                                {`>75% requires sysctl iogpu.wired_limit_mb=${Math.round(wiredCapGb() * 1024)} (use tuning.plist)`}
                              </Text>
                            </If>
                          </View>

                          {/* SSD % Slider */}
                          <View style={{ flex: 1, gap: 6 }}>
                            <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>
                                SSD Spill / KV Cap
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 12, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                                {`${ssdPct()}%${ssdFreeGb() > 0 ? ` · ${fmtNum(ssdCapGb(), 0)} GB` : ""}`}
                              </Text>
                            </View>
                            <Slider
                              value={ssdPct()}
                              min={0}
                              max={80}
                              step={5}
                              accessibilityLabel={`SSD spill percentage cap for ${n().name || id()}`}
                              onChange={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                ssdDraft.update((prev) => ({ ...prev, [id()]: v }));
                              }}
                              onChangeEnd={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                ssdDraft.update((prev) => {
                                  const next = { ...prev };
                                  delete next[id()];
                                  return next;
                                });
                                saveNodePatch(id(), { ssd_pct: v });
                              }}
                              trackStyle={{ height: 18, justifyContent: "center" }}
                              indicatorStyle={{ height: 4, borderRadius: 2, backgroundColor: P()["surface-3"] }}
                              rangeStyle={{ borderRadius: 2, backgroundColor: P()["chart-2"] }}
                              thumbStyle={{ width: 14, height: 14, borderRadius: 7, backgroundColor: P().surface, borderWidth: 1.5, borderColor: P()["accent-solid"] }}
                            />
                          </View>

                          {/* CPU Threads Slider */}
                          <View style={{ flex: 1, gap: 6 }}>
                            <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>
                                CPU Threads
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 12, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                                {`${cpuThreads()} / ${maxCores()}`}
                              </Text>
                            </View>
                            <Slider
                              value={cpuThreads()}
                              min={1}
                              max={maxCores()}
                              step={1}
                              accessibilityLabel={`CPU threads for ${n().name || id()}`}
                              onChange={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                cpuDraft.update((prev) => ({ ...prev, [id()]: v }));
                              }}
                              onChangeEnd={(e) => {
                                const v = Math.round(sliderValNum(e.value));
                                cpuDraft.update((prev) => {
                                  const next = { ...prev };
                                  delete next[id()];
                                  return next;
                                });
                                saveNodePatch(id(), { cpu_threads: v });
                              }}
                              trackStyle={{ height: 18, justifyContent: "center" }}
                              indicatorStyle={{ height: 4, borderRadius: 2, backgroundColor: P()["surface-3"] }}
                              rangeStyle={{ borderRadius: 2, backgroundColor: P()["accent-solid"] }}
                              thumbStyle={{ width: 14, height: 14, borderRadius: 7, backgroundColor: P().surface, borderWidth: 1.5, borderColor: P()["accent-solid"] }}
                            />
                          </View>
                        </View>
                      </View>
                    </Panel>
                  );
                }}
              </Each>
            </View>
          </If>

          {/* Live Shard & KV Map */}
          <View style={{ flexDirection: "row", alignItems: "flex-start", gap: 16 }}>
            <View style={{ flex: 1.25, minWidth: 0 }}>
              <Panel>
                <PanelHead
                  title="Live Shard Map"
                  sub="Per-node PP / TP splits and active wired memory"
                  right={
                    <Btn label="New Cluster Deployment" variant="ghost" compact={true} onPress={props.onNewClusterDeployment} />
                  }
                />
                <If
                  when={(data()?.active_shards?.length ?? 0) > 0}
                  else={
                    <EmptyState
                      compact={true}
                      title="No active distributed shards"
                      desc="Create and start an MLX Cluster deployment to inspect live per-node layer splits and wired memory."
                      action={<Btn label="New Cluster Deployment" variant="primary" compact={true} onPress={props.onNewClusterDeployment} />}
                    />
                  }
                >
                  <View style={{ borderTopWidth: 1, borderColor: P().line }}>
                    <Each of={data()?.active_shards ?? []} key={(s, i) => `${s.deployment || s.name || i}`}>
                      {(sh: () => ClusterActiveShard, idx) => {
                        const perNode = () => sh().per_node ?? sh().nodes ?? sh().ranks ?? [];
                        const depName = () => sh().deployment || sh().name || "cluster";
                        const isSpill = () => sh().memory_mode === "ssd_spill" || sh().memory_mode === "spill";
                        return (
                          <View
                            style={{
                              padding: 14,
                              gap: 10,
                              borderBottomWidth: idx() < (data()?.active_shards?.length ?? 0) - 1 ? 1 : 0,
                              borderColor: P().line,
                            }}
                          >
                            <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                                <Btn
                                  label={depName()}
                                  variant="ghost"
                                  compact={true}
                                  onPress={() => props.onOpenDeployment(depName())}
                                />
                                <Badge label={sh().parallelism || sh().mode || "PP"} tone="accent" />
                                <Badge label={sh().backend || "jaccl"} tone="plain" />
                                <Badge
                                  label={isSpill() ? "SSD Spill" : "Peak RAM"}
                                  tone={isSpill() ? "warn" : "plain"}
                                />
                              </View>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1 }}>
                                {sh().model || ""}
                              </Text>
                            </View>

                            <View style={{ gap: 8 }}>
                              <Each of={perNode()} key={(pn, i) => nodeIdOf(pn) || String(i)}>
                                {(pn) => {
                                  const pId = () => nodeIdOf(pn());
                                  const used = () => Number(pn().wired_gb ?? pn().active_wired_gb ?? pn().ram_gb ?? 0);
                                  const cap = () => Math.max(0.1, Number(pn().wired_cap_gb ?? pn().cap_gb ?? pn().budget_gb ?? used()) || 1);
                                  const pct = () => Math.min(100, (100 * used()) / cap());
                                  const splitTxt = () => {
                                    const ly = pn().layers;
                                    if (Array.isArray(ly)) return `PP [${ly[0]}..${ly[1]}]`;
                                    if (ly) return String(ly);
                                    if (pn().layer_start != null && pn().layer_end != null) {
                                      return `PP [${pn().layer_start}..${pn().layer_end}]`;
                                    }
                                    if (pn().tp_rank != null) return `TP ${pn().tp_rank! + 1}/${perNode().length}`;
                                    return pn().split || pn().shard || `1/${Math.max(1, perNode().length)}`;
                                  };
                                  return (
                                    <MeterBar
                                      label={`${pn().name || pId()} · ${splitTxt()}`}
                                      rightText={`${fmtNum(used(), 1)} / ${fmtNum(cap(), 1)} GB wired${pn().spill_gb ? ` · ${fmtNum(pn().spill_gb, 1)} GB SSD` : ""}`}
                                      segments={[{ key: pId() || "shard", pct: pct(), color: P().accent }]}
                                      height={6}
                                    />
                                  );
                                }}
                              </Each>
                            </View>
                          </View>
                        );
                      }}
                    </Each>
                  </View>
                </If>
              </Panel>
            </View>

            <View style={{ flex: 0.85, minWidth: 280 }}>
              <Panel>
                <PanelHead title="KV Cache Parking" sub="Disk-parked sessions per node" />
                <If
                  when={kvNodesList().length > 0}
                  else={
                    <View style={{ padding: 16, borderTopWidth: 1, borderColor: P().line }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-3"] }}>
                        {kvTotalUsedGb() != null
                          ? `Total disk-parked KV cache: ${fmtNum(kvTotalUsedGb(), 2)} GB.`
                          : "No sessions currently parked on cluster node SSDs."}
                      </Text>
                    </View>
                  }
                >
                  <View style={{ padding: 14, gap: 12, borderTopWidth: 1, borderColor: P().line }}>
                    <Each of={kvNodesList()} key={(k, i) => `${k.node_id || k.id || k.name || i}`}>
                      {(kv) => {
                        const used = () => Number(kv().used_gb ?? (kv().used_bytes ? kv().used_bytes! / 1024 ** 3 : 0));
                        const cap = () => Math.max(0.1, Number(kv().cap_gb ?? kv().budget_gb ?? 1));
                        const pct = () => Math.min(100, (100 * used()) / cap());
                        return (
                          <MeterBar
                            label={kv().name || kv().node_id || kv().id || "Node"}
                            rightText={`${fmtNum(used(), 2)} / ${fmtNum(cap(), 1)} GB`}
                            subText={kv().sessions != null ? `${kv().sessions} parked session(s)` : kv().path}
                            segments={[{ key: kv().node_id || kv().id || "kv", pct: pct(), color: P()["chart-2"] }]}
                            height={5}
                          />
                        );
                      }}
                    </Each>
                  </View>
                </If>
              </Panel>
            </View>
          </View>
        </View>
      </Scroll>
    </View>
  );
}
