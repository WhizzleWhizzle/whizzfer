import { computed, Scroll, signal, Text, View } from "nsh";
import { Button } from "nsh/base";
import { Area, Line, Plot } from "nsh/base/plot";
import { ApiClient, OverviewResp, SchemaResp, SessionsResp } from "../api";
import {
  DeploymentRow,
  getTotalTpsHistory,
  showToast,
  startDeploymentAction,
  stopDeploymentAction,
} from "../components/Shared";
import {
  Badge,
  Banner,
  Btn,
  CodeBlock,
  CopyBtn,
  Dot,
  EmptyState,
  KvRow,
  MetricCell,
  PageTop,
  Panel,
  PanelHead,
  Segmented,
  useTweenedText,
} from "../components/Ui";
import {
  depStateInfo,
  fmtBytes,
  fmtGbNum,
  fmtK,
  fmtNum,
  FONT_MONO,
  FONT_SANS,
  P,
  RADIUS,
  TABULAR,
} from "../theme";

type SnipLang = "curl" | "py" | "js";

function buildSnippet(lang: SnipLang, base: string, model: string, keyed: boolean): string {
  const m = model || "my-deployment";
  if (lang === "py") {
    return [
      "from openai import OpenAI",
      ...(keyed ? ["import os"] : []),
      "",
      "client = OpenAI(",
      `    base_url="${base}",`,
      `    api_key=${keyed ? 'os.environ["WHIZZFER_API_KEY"]' : '"none"'},`,
      ")",
      "reply = client.chat.completions.create(",
      `    model="${m}",`,
      '    messages=[{"role": "user", "content": "Hello"}],',
      ")",
    ].join("\n");
  }
  if (lang === "js") {
    return [
      'import OpenAI from "openai";',
      "",
      "const client = new OpenAI({",
      `  baseURL: "${base}",`,
      `  apiKey: ${keyed ? "process.env.WHIZZFER_API_KEY" : '"none"'},`,
      "});",
      "const reply = await client.chat.completions.create({",
      `  model: "${m}",`,
      '  messages: [{ role: "user", content: "Hello" }],',
      "});",
    ].join("\n");
  }
  return [
    `curl ${base}/chat/completions \\`,
    ...(keyed ? ['  -H "Authorization: Bearer $WHIZZFER_API_KEY" \\'] : []),
    '  -H "Content-Type: application/json" \\',
    "  -d '{",
    `    "model": "${m}",`,
    '    "messages": [{"role": "user", "content": "Hello"}]',
    "  }'",
  ].join("\n");
}

export function OverviewView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  schema: () => SchemaResp | null;
  sessions: () => SessionsResp | null;
  serverError: () => string;
  onRefresh: () => void;
  onNavigate: (page: "deployments" | "new" | "settings" | "system" | "models" | "cluster") => void;
  onOpenDeployment: (name: string, tab?: "overview" | "logs") => void;
  onChatDeployment: (name: string) => void;
  onOpenSettingsTab: (tab: "keys" | "network" | "storage") => void;
}) {
  const snipLang = signal<SnipLang>("curl");
  const snipModel = signal<string>("");

  const deps = computed(() => props.ov()?.deployments ?? []);
  const servingNames = computed(() => props.ov()?.serving ?? []);
  const ep = computed(() => props.ov()?.endpoint ?? null);
  const baseUrl = computed(() => ep()?.urls?.[0]?.url || ep()?.url || `http://127.0.0.1:${ep()?.port ?? 8092}/v1`);

  const activeSnipModel = computed(() => {
    const cur = snipModel();
    const list = deps();
    if (cur && list.some((d) => d.name === cur)) return cur;
    return servingNames()[0] || list[0]?.name || "";
  });

  const networkRows = computed(() => {
    const e = ep();
    if (!e) return [];
    const out: { url: string; label: string }[] = [];
    for (const h of e.hosts || []) {
      out.push({ url: `http://${h.host}:${e.port}/v1`, label: h.label || "Network" });
    }
    for (const extra of (e.urls || []).slice(1)) {
      out.push(extra);
    }
    return out;
  });

  const readyCount = computed(() => deps().filter((d) => depStateInfo(d).running && d.status.state === "ready").length);
  const genCount = computed(() => deps().filter((d) => depStateInfo(d).key === "live").length);
  const idleCount = computed(() => deps().filter((d) => depStateInfo(d).key === "idle").length);
  const startingCount = computed(() => deps().filter((d) => depStateInfo(d).key === "starting").length);

  const kvBytes = computed(() => {
    const list = props.sessions()?.sessions;
    if (!list) return null;
    return list.reduce((a, s) => a + (s.kv_bytes ?? 0), 0);
  });

  const onGpuSessions = computed(() => (props.sessions()?.sessions ?? []).filter((s) => s.where === "gpu").length);
  const onSsdSessions = computed(() => (props.sessions()?.sessions ?? []).filter((s) => s.where === "ssd").length);
  const inRamSessions = computed(() =>
    Math.max(0, (props.sessions()?.sessions?.length ?? 0) - onGpuSessions() - onSsdSessions()),
  );
  const totalSessionsCount = computed(() => props.ov()?.totals?.sessions ?? props.sessions()?.sessions?.length ?? 0);

  const snippetText = computed(() =>
    buildSnippet(snipLang(), baseUrl(), activeSnipModel(), Boolean(ep()?.require_api_key)),
  );

  const isUnified = computed(() => Boolean(props.ov()?.gpus?.[0]?.unified));
  const gpuFreeMb = computed(() =>
    (props.ov()?.gpus ?? []).reduce((a, g) => a + Math.max(0, (g.mem_total_mb || 0) - (g.mem_used_mb || 0)), 0),
  );

  // One-line status under the page title: replaces the old idle banner.
  const statusLine = computed(() => {
    if (!props.ov()) return "Connecting to the Whizzfer server…";
    const n = deps().length;
    const serving = servingNames().length;
    const parts = [
      `${n} deployment${n === 1 ? "" : "s"}`,
      serving > 0 ? `${serving} serving` : "None running",
    ];
    if ((props.ov()?.gpus?.length ?? 0) > 0) {
      parts.push(`${fmtGbNum(gpuFreeMb())} GB ${isUnified() ? "wired budget free" : "GPU memory free"}`);
    }
    const reqs = props.ov()?.totals?.requests ?? 0;
    if (reqs > 0) parts.push(`${fmtNum(reqs)} request${reqs === 1 ? "" : "s"} since start`);
    return parts.join("  ·  ");
  });

  const showMoreUrls = signal(false);

  // Live panel data, scoped by the deployment filter ("" = all deployments)
  const liveFilter = signal("");
  const liveScope = computed(() => {
    const f = liveFilter();
    return f && deps().some((d) => d.name === f) ? f : "";
  });
  const scopeDeps = computed(() => (liveScope() ? deps().filter((d) => d.name === liveScope()) : deps()));
  const scopeGenerating = computed(() => scopeDeps().filter((d) => depStateInfo(d).key === "live").length);
  const scopeTps = computed(() =>
    scopeDeps().reduce((a, d) => a + (depStateInfo(d).key === "live" ? d.status.decode_tps ?? 0 : 0), 0),
  );
  const liveHist = computed(() => getTotalTpsHistory(liveScope() || undefined));
  const liveChartData = computed(() => liveHist().map((v, i) => ({ i, v })));
  const livePeak = computed(() => Math.max(0, ...liveHist()));
  const liveChartMax = computed(() => (livePeak() > 0 ? livePeak() * 1.2 : 1));
  const liveTpsText = useTweenedText(() => (scopeGenerating() > 0 ? fmtNum(scopeTps(), 0) : "0"));
  const chartActive = computed(() => scopeGenerating() > 0 || livePeak() > 0);

  const reqStats = computed(() => {
    const rs = props.ov()?.request_stats;
    if (!rs) return null;
    return liveScope() ? rs.by_deployment[liveScope()] ?? { requests: 0, avg_ttft_ms: null, avg_decode_tps: null } : rs.all;
  });
  const statsWindowMin = computed(() => Math.round((props.ov()?.request_stats?.window_s ?? 900) / 60));
  const avgTpsText = useTweenedText(() => (reqStats()?.avg_decode_tps != null ? fmtNum(reqStats()!.avg_decode_tps, 0) : "—"));
  const ttftDisplay = computed<{ value: string; unit: string }>(() => {
    const ms = reqStats()?.avg_ttft_ms;
    if (ms == null) return { value: "—", unit: "" };
    return ms >= 1000 ? { value: (ms / 1000).toFixed(2), unit: "s" } : { value: fmtNum(ms, 0), unit: "ms" };
  });
  const ttftText = useTweenedText(() => ttftDisplay().value);

  const prefillTps = computed<number | null>(() => {
    const vals = scopeDeps()
      .filter((d) => depStateInfo(d).running && (d.status.prefill_tps ?? 0) > 0)
      .map((d) => d.status.prefill_tps as number);
    return vals.length ? Math.max(...vals) : null;
  });
  const liveState = computed<{ dot: "live" | "ok" | "warn" | "off"; label: string }>(() => {
    const ds = scopeDeps().map((d) => depStateInfo(d));
    if (ds.some((s) => s.key === "live")) return { dot: "live", label: "Generating" };
    if (ds.some((s) => s.key === "starting")) return { dot: "warn", label: "Starting" };
    if (ds.some((s) => s.running)) return { dot: "ok", label: "Ready" };
    return { dot: "off", label: liveScope() ? "Stopped" : "Nothing running" };
  });
  const liveFoot = computed(() => {
    if (scopeGenerating() > 0) return livePeak() > 0 ? `Peak ${fmtNum(livePeak(), 0)} tok/s recently` : "Generating now";
    if (liveState().dot !== "off" && livePeak() > 0) return `Idle · peak ${fmtNum(livePeak(), 0)} tok/s recently`;
    if (liveState().dot !== "off") return "Waiting for requests";
    return liveScope() ? "Start this deployment to see its speed" : "Start a deployment to see live speed";
  });
  const scopeRequests = computed(() =>
    liveScope() ? scopeDeps()[0]?.status.requests ?? 0 : props.ov()?.totals?.requests ?? 0,
  );
  const scopeTokensOut = computed(() =>
    liveScope() ? scopeDeps()[0]?.status.completion_tokens ?? 0 : props.ov()?.totals?.completion_tokens ?? 0,
  );
  const scopeSessions = computed(() => (liveScope() ? scopeDeps()[0]?.status.sessions ?? 0 : totalSessionsCount()));

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop title="Overview" subtitle={statusLine()} />

      <Scroll style={{ flex: 1 }}>
        <View style={{ paddingHorizontal: 24, paddingTop: 8, paddingBottom: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(props.serverError())}>
            <Banner tone="err" text={`The Whizzfer server is not answering (${props.serverError()}). Retrying…`} />
          </If>

          {/* Whizzfer Cluster summary banner when nodes are registered */}
          <If when={(props.ov()?.cluster?.node_count ?? 0) > 0}>
            <Panel>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  paddingHorizontal: 16,
                  paddingVertical: 11,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flexWrap: "wrap", flex: 1, minWidth: 0 }}>
                  <Dot kind={(props.ov()?.cluster?.online_count ?? props.ov()?.cluster?.online_nodes ?? 0) > 0 ? "ok" : "warn"} size={7} />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg }}>
                    Whizzfer Cluster
                  </Text>
                  <Badge
                    label={props.ov()?.cluster?.rdma_ready ? "TB5 RDMA · jaccl" : "Thunderbolt / Ring TCP"}
                    tone={props.ov()?.cluster?.rdma_ready ? "accent" : "plain"}
                  />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                    {`${props.ov()!.cluster!.online_count ?? props.ov()!.cluster!.online_nodes ?? 0} / ${props.ov()!.cluster!.node_count} Macs online · ${fmtNum(props.ov()!.cluster!.pooled_wired_gb, 1)} GB pooled wired`}
                  </Text>
                </View>
                <Btn label="Open Cluster ›" variant="ghost" compact={true} onPress={() => props.onNavigate("cluster")} />
              </View>
            </Panel>
          </If>

          {/* Live panel: always present so its place is familiar before anything runs */}
          <Panel>
            <View style={{ flexDirection: "row", alignItems: "center", gap: 12, height: 52, paddingHorizontal: 16 }}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, letterSpacing: -0.1, color: P().fg }}>Live</Text>
              <If when={deps().length > 1}>
                <Segmented
                  value={liveScope() || "__all"}
                  onChange={(v) => liveFilter.set(v === "__all" ? "" : v)}
                  options={[{ value: "__all", label: "All" }, ...deps().map((d) => ({ value: d.name, label: d.name }))]}
                />
              </If>
              <View style={{ flex: 1 }} />
              <View style={{ flexDirection: "row", alignItems: "center", gap: 7 }}>
                <Dot kind={liveState().dot} size={7} />
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: liveState().dot === "off" ? P()["fg-3"] : P().fg }}>
                  {liveState().label}
                </Text>
              </View>
            </View>

            <View style={{ flexDirection: "row", alignItems: "stretch", gap: 20, paddingHorizontal: 20, paddingTop: 4, paddingBottom: 20 }}>
              {/* Current speed */}
              <View style={{ width: 180, gap: 6, flexShrink: 0 }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-3"] }}>Decode speed now</Text>
                <View style={{ flexDirection: "row", alignItems: "baseline", gap: 6 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 36, fontWeight: 600, letterSpacing: -1.2, color: scopeGenerating() > 0 ? P().fg : P()["fg-3"], fontVariant: TABULAR }}>
                    {liveTpsText()}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P()["fg-3"] }}>tok/s</Text>
                </View>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 2, lineHeight: 17 }}>{liveFoot()}</Text>
              </View>

              {/* Averages over recent requests (gateway-measured) */}
              <View style={{ width: 1, backgroundColor: P().line }} />
              <View style={{ width: 170, gap: 6, flexShrink: 0 }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-3"] }}>Avg decode speed</Text>
                <View style={{ flexDirection: "row", alignItems: "baseline", gap: 6 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 36, fontWeight: 600, letterSpacing: -1.2, color: reqStats()?.avg_decode_tps != null ? P().fg : P()["fg-3"], fontVariant: TABULAR }}>
                    {avgTpsText()}
                  </Text>
                  <If when={reqStats()?.avg_decode_tps != null}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P()["fg-3"] }}>tok/s</Text>
                  </If>
                </View>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 2, lineHeight: 17 }}>
                  {`While generating · last ${statsWindowMin()} min`}
                </Text>
              </View>
              <View style={{ width: 1, backgroundColor: P().line }} />
              <View style={{ width: 170, gap: 6, flexShrink: 0 }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-3"] }}>Avg time to first token</Text>
                <View style={{ flexDirection: "row", alignItems: "baseline", gap: 6 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 36, fontWeight: 600, letterSpacing: -1.2, color: reqStats()?.avg_ttft_ms != null ? P().fg : P()["fg-3"], fontVariant: TABULAR }}>
                    {ttftText()}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P()["fg-3"] }}>{ttftDisplay().unit}</Text>
                </View>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 2, lineHeight: 17 }}>
                  {(reqStats()?.requests ?? 0) > 0
                    ? `${fmtNum(reqStats()!.requests)} request${reqStats()!.requests === 1 ? "" : "s"} · last ${statsWindowMin()} min`
                    : "No requests yet"}
                </Text>
              </View>

              {/* Short rolling chart of decode speed (flat while idle) */}
              <View
                style={{
                  flex: 1,
                  minWidth: 200,
                  maxWidth: 420,
                  marginLeft: "auto",
                  height: 96,
                  alignSelf: "center",
                  borderRadius: RADIUS.md,
                  backgroundColor: P().input,
                  borderWidth: 1,
                  borderColor: P().line,
                  paddingHorizontal: 4,
                  paddingTop: 10,
                  overflow: "hidden",
                }}
              >
                <View style={{ position: "absolute", left: 0, right: 0, top: 0, bottom: 0, justifyContent: "space-evenly" }}>
                  <View style={{ height: 1, backgroundColor: P().line, opacity: 0.55 }} />
                  <View style={{ height: 1, backgroundColor: P().line, opacity: 0.55 }} />
                </View>
                <Plot
                  data={liveChartData()}
                  x="i"
                  y="v"
                  xScale={{ type: "linear", domain: [0, Math.max(1, liveChartData().length - 1)] }}
                  yScale={{ type: "linear", domain: [-liveChartMax() * 0.06, liveChartMax()] }}
                  style={{ flex: 1, width: "100%", height: 84 }}
                >
                  <Area
                    curve="natural"
                    backgroundStyle={{
                      backgroundImage: `linear-gradient(180deg, ${chartActive() ? P()["accent-soft"] : "transparent"} 0%, transparent 100%)`,
                    }}
                  />
                  <Line style={{ stroke: chartActive() ? P().accent : P()["fg-4"], strokeWidth: 2 }} curve="natural" />
                </Plot>
              </View>
            </View>

            <View style={{ flexDirection: "row", borderTopWidth: 1, borderColor: P().line }}>
              <MetricCell
                label={liveScope() ? "Status" : "Serving"}
                value={liveScope() ? liveState().label : fmtNum(servingNames().length)}
                muted={liveState().dot === "off"}
                foot={
                  liveScope()
                    ? scopeDeps()[0]?.model_label || scopeDeps()[0]?.model || ""
                    : [
                        genCount() ? `${genCount()} generating` : "",
                        idleCount() ? `${idleCount()} idle` : "",
                        startingCount() ? `${startingCount()} starting` : "",
                      ]
                        .filter(Boolean)
                        .join(" · ") || `of ${deps().length} deployment${deps().length === 1 ? "" : "s"}`
                }
                borderRight={true}
              />
              <MetricCell
                label="Prompt reading"
                value={prefillTps() != null ? fmtNum(prefillTps(), 0) : "—"}
                unit={prefillTps() != null ? "tok/s" : undefined}
                muted={prefillTps() == null}
                foot={prefillTps() != null ? "Last prompt" : "No prompt yet"}
                borderRight={true}
              />
              <MetricCell
                label="Sessions"
                value={fmtNum(scopeSessions())}
                muted={scopeSessions() === 0}
                unit={!liveScope() && kvBytes() ? `${fmtBytes(kvBytes())} cached` : undefined}
                foot={
                  liveScope()
                    ? "Cached conversations"
                    : props.sessions()
                    ? [
                        `${onGpuSessions()} ${isUnified() ? "active" : "on GPU"}`,
                        inRamSessions() > 0 ? `${inRamSessions()} in RAM` : "",
                        onSsdSessions() > 0 ? `${onSsdSessions()} on SSD` : "",
                      ]
                        .filter(Boolean)
                        .join(" · ")
                    : "Cached conversations"
                }
                borderRight={true}
              />
              <MetricCell
                label="Requests"
                value={fmtNum(scopeRequests())}
                muted={scopeRequests() === 0}
                unit="since start"
                foot={`${fmtK(scopeTokensOut())} tokens out`}
              />
            </View>
          </Panel>

          <View style={{ flexDirection: "row", flexWrap: "wrap", alignItems: "flex-start", gap: 16 }}>
            {/* Main column: what is deployed */}
            <View style={{ flex: 1.3, minWidth: 440, gap: 16 }}>
              <Panel>
                <PanelHead
                  title="Deployments"
                  sub={deps().length > 0 ? `${servingNames().length} of ${deps().length} running` : undefined}
                  right={<Btn label="View all ›" variant="ghost" compact={true} onPress={() => props.onNavigate("deployments")} />}
                />
                <If
                  when={deps().length > 0}
                  else={
                    <EmptyState
                      compact={true}
                      title="No deployments yet"
                      desc="A deployment pairs an installed model, its engine, and its settings under one name."
                      action={
                        <>
                          <Btn label="New deployment" glyph="+" variant="primary" onPress={() => props.onNavigate("new")} />
                          <Btn label="Browse models" variant="secondary" onPress={() => props.onNavigate("models")} />
                        </>
                      }
                    />
                  }
                >
                  <Each of={deps()} key={(d) => d.name}>
                    {(dep, idx) => (
                      <DeploymentRow
                        dep={dep()}
                        ov={props.ov()}
                        schema={props.schema()}
                        compact={true}
                        borderBottom={idx() < deps().length - 1}
                        onOpen={(n) => props.onOpenDeployment(n)}
                        onChat={(n) => props.onChatDeployment(n)}
                        onStart={(n) => startDeploymentAction(props.api(), n, false, props.onRefresh)}
                        onStop={(n) => stopDeploymentAction(props.api(), n, props.onRefresh)}
                      />
                    )}
                  </Each>
                </If>
              </Panel>
            </View>

            {/* Side column: how clients connect */}
            <View style={{ flex: 1, minWidth: 400 }}>
              <Panel>
                <PanelHead
                  title="Connect"
                  sub="OpenAI-compatible API"
                  right={<Dot kind={ep()?.error ? "err" : readyCount() > 0 ? "ok" : "off"} size={7} />}
                />
                <If when={Boolean(ep()?.error)}>
                  <View style={{ paddingHorizontal: 16, paddingBottom: 8 }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().err }}>{ep()?.error ?? ""}</Text>
                  </View>
                </If>

                <KvRow label="Base URL" value={baseUrl()} mono={true} copyText={baseUrl()} />
                <If when={showMoreUrls()}>
                  <Each of={networkRows()} key={(r) => r.url}>
                    {(row) => <KvRow label={row().label} value={row().url} mono={true} copyText={row().url} />}
                  </Each>
                </If>
                <If when={networkRows().length > 0}>
                  <Button
                    onPress={() => showMoreUrls.set(!showMoreUrls())}
                    hoverStyle={{ backgroundColor: P()["surface-2"] }}
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      gap: 6,
                      paddingHorizontal: 6,
                      height: 26,
                      borderRadius: RADIUS.sm,
                      alignSelf: "flex-start",
                      // Line the toggle's text up with the URL values (16 inset + 92 label + 12 gap).
                      marginLeft: 114,
                    }}
                  >
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>
                      {showMoreUrls()
                        ? "Hide other addresses"
                        : `${networkRows().length} more address${networkRows().length === 1 ? "" : "es"} (${networkRows()
                            .map((r) => r.label)
                            .join(", ")})`}
                    </Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 10, color: P()["fg-3"] }}>{showMoreUrls() ? "▲" : "▼"}</Text>
                  </Button>
                </If>
                <KvRow
                  label="API key"
                  value={ep()?.require_api_key ? `Required · ${ep()?.keys ?? 0} key${ep()?.keys === 1 ? "" : "s"}` : "Not required locally"}
                  right={
                    <Btn
                      label={(ep()?.keys ?? 0) > 0 ? "Manage" : "Add key"}
                      variant="ghost"
                      compact={true}
                      onPress={() => props.onOpenSettingsTab("keys")}
                    />
                  }
                />

                {/* Snippet */}
                <View style={{ margin: 16, marginTop: 8, gap: 10 }}>
                  <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <Segmented
                      value={snipLang()}
                      onChange={(v) => snipLang.set(v as SnipLang)}
                      options={[
                        { value: "curl", label: "cURL" },
                        { value: "py", label: "Python" },
                        { value: "js", label: "Node.js" },
                      ]}
                    />
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                      <If when={deps().length > 1}>
                        <Button
                          onPress={() => {
                            const list = deps().map((d) => d.name);
                            const i = list.indexOf(activeSnipModel());
                            snipModel.set(list[(i + 1) % list.length]);
                          }}
                          hoverStyle={{ backgroundColor: P()["surface-2"] }}
                          style={{
                            paddingHorizontal: 8,
                            height: 26,
                            borderRadius: RADIUS.sm,
                            borderWidth: 1,
                            borderColor: P().line,
                            justifyContent: "center",
                          }}
                        >
                          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-2"] }}>{activeSnipModel()}</Text>
                        </Button>
                      </If>
                      <CopyBtn text={() => snippetText()} compact={true} title="Copy snippet" onCopied={() => showToast("Copied snippet")} />
                    </View>
                  </View>
                  <View style={{ backgroundColor: P().input, borderRadius: RADIUS.md, borderWidth: 1, borderColor: P().line, padding: 14 }}>
                    <CodeBlock code={snippetText()} />
                  </View>
                </View>
              </Panel>
            </View>
          </View>
        </View>
      </Scroll>
    </View>
  );
}
