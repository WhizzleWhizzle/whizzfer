import { cleanup, computed, Scroll, signal, Text, View } from "nsh";
import { Grid, Line, Plot, PlotAxis } from "nsh/base/plot";
import { ServerHost } from "whizzfer-native";
import {
  ApiClient,
  LogEntry,
  OverviewResp,
  SetupResp,
  StatsResp,
  TestsResp,
} from "../api";
import { showToast } from "../components/Shared";
import {
  Badge,
  Banner,
  Btn,
  CopyBtn,
  Dot,
  EmptyState,
  PageTop,
  Panel,
  PanelHead,
  Segmented,
} from "../components/Ui";
import {
  depColor,
  fmtAgo,
  fmtGbNum,
  fmtNum,
  fmtTimeShort,
  FONT_MONO,
  FONT_SANS,
  P,
  shortGpu,
  TABULAR,
} from "../theme";

interface SysLogLine {
  src: string;
  msg: string;
  t?: number;
  level?: string;
}

export function SystemView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  onRestartHost: () => void;
}) {
  const rangeS = signal("900");
  const logFilter = signal("all");
  const stats = signal<StatsResp | null>(null);
  const setup = signal<SetupResp | null>(null);
  const testsData = signal<TestsResp | null>(null);
  const depLogs = signal<SysLogLine[]>([]);
  const loadErr = signal("");
  const testErr = signal("");

  async function refreshAll() {
    try {
      const [st, se, te] = await Promise.all([
        props.api().getStats(),
        setup() ? Promise.resolve(setup()!) : props.api().getSetup(),
        props.api().getTests(),
      ]);
      stats.set(st);
      setup.set(se);
      testsData.set(te);
      loadErr.set("");
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    }
    await refreshLogs();
  }

  async function refreshLogs() {
    const f = logFilter();
    const out: SysLogLine[] = [];
    if (f === "all" || f === "host") {
      try {
        const raw = ServerHost.serverStatus();
        const status = JSON.parse(raw || "{}");
        for (const msg of status.logs || []) {
          out.push({ src: "host", msg: String(msg) });
        }
      } catch {
        // ignore
      }
    }
    const deps = (props.ov()?.deployments ?? []).filter((d) => f === "all" || d.name === f);
    for (const d of deps.slice(0, 6)) {
      if (d.status.state === "stopped" && f === "all") continue;
      try {
        const res = await props.api().getDeploymentLog(d.name, 120);
        for (const entry of res.lines || []) {
          if (typeof entry === "string") out.push({ src: d.name, msg: entry });
          else out.push({ src: d.name, msg: (entry as LogEntry).msg, t: entry.t, level: entry.level });
        }
      } catch {
        // ignore
      }
    }
    depLogs.set(out.slice(-240));
  }

  setTimeout(refreshAll, 0);
  const poll = setInterval(() => {
    props.api().getStats().then((s) => stats.set(s)).catch(() => {});
    props.api().getTests().then((t) => testsData.set(t)).catch(() => {});
    refreshLogs();
  }, 2500);
  cleanup(() => clearInterval(poll));

  const samples = computed(() => {
    const all = stats()?.samples ?? [];
    const cutoff = Date.now() / 1000 - (parseInt(rangeS(), 10) || 900);
    const filtered = all.filter((s) => !s.t || s.t >= cutoff);
    return filtered.length > 0 ? filtered.slice(-120) : all.slice(-120);
  });

  const isUnified = computed(() => Boolean(props.ov()?.gpus?.[0]?.unified));

  const unifiedMemTotalGb = computed(() => {
    const g = props.ov()?.gpus?.[0];
    const totMb = g?.mem_total_mb || props.ov()?.ram?.total_mb || 16384;
    return Math.max(1, Math.ceil(totMb / 1024));
  });

  const unifiedMemData = computed(() => {
    const list = samples();
    if (list.length === 0) {
      const g0 = props.ov()?.gpus?.[0];
      const usedGb = (g0?.mem_used_mb ?? 0) / 1024;
      return [
        { i: 0, gb: usedGb },
        { i: 1, gb: usedGb },
      ];
    }
    const pts = list.map((s, i) => ({
      i,
      gb: (s.gpus?.[0]?.mem_mb ?? s.engine_ram_mb ?? 0) / 1024,
    }));
    return pts.length === 1 ? [pts[0], { ...pts[0], i: 1 }] : pts;
  });

  const mlxPackages = computed(() => {
    const pkgs = setup()?.packages ?? {};
    return (["mlx", "mlx-lm", "mlx-vlm"] as const)
      .filter((k) => k in pkgs || isUnified())
      .map((k) => ({ name: k, version: pkgs[k] ?? null }));
  });

  const engineTelemetry = computed(() => {
    const eng = stats()?.engine;
    if (!eng) return null;
    if (!eng.drafting && !eng.batching && !eng.engine_features && !eng.mode) return null;
    return eng;
  });

  const gpuLoadData = computed(() => {
    const list = samples();
    if (list.length === 0) {
      const gs = props.ov()?.gpus ?? [];
      return [
        { i: 0, u0: gs[0]?.util ?? 0, u1: gs[1]?.util ?? 0 },
        { i: 1, u0: gs[0]?.util ?? 0, u1: gs[1]?.util ?? 0 },
      ];
    }
    const pts = list.map((s, i) => ({
      i,
      u0: s.gpus?.[0]?.util ?? 0,
      u1: s.gpus?.[1]?.util ?? 0,
    }));
    return pts.length === 1 ? [pts[0], { ...pts[0], i: 1 }] : pts;
  });

  const thruData = computed(() => {
    const list = samples();
    if (list.length === 0) return [{ i: 0, tps: 0 }, { i: 1, tps: 0 }];
    const pts = list.map((s, i) => {
      const sum = Object.values(s.deployments ?? {}).reduce((a, d) => a + (d.decode_tps || 0), 0);
      return { i, tps: sum };
    });
    return pts.length === 1 ? [pts[0], { ...pts[0], i: 1 }] : pts;
  });

  const thruMax = computed(() => {
    const mx = Math.max(10, ...thruData().map((p) => p.tps));
    return Math.ceil(mx * 1.15);
  });

  const logOptions = computed(() => {
    const opts = [
      { value: "all", label: "All" },
      { value: "host", label: "Host" },
    ];
    for (const d of props.ov()?.deployments ?? []) {
      opts.push({ value: d.name, label: d.name });
    }
    return opts.slice(0, 6);
  });

  const logPlainText = computed(() =>
    depLogs().map((l) => `[${l.src}] ${l.t ? `${fmtTimeShort(l.t)} ` : ""}${l.msg}`).join("\n"),
  );

  async function runAllTests() {
    testErr.set("");
    const ids = (testsData()?.tests ?? []).map((t) => t.id);
    if (ids.length === 0) return;
    try {
      await props.api().runTests(ids, true);
      showToast("Started correctness tests");
      const te = await props.api().getTests();
      testsData.set(te);
    } catch (e: any) {
      testErr.set(String(e?.message || e));
    }
  }

  async function stopTests() {
    try {
      await props.api().stopTests();
      showToast("Stopping tests");
      const te = await props.api().getTests();
      testsData.set(te);
    } catch (e: any) {
      testErr.set(String(e?.message || e));
    }
  }

  function lastResultFor(id: string) {
    const td = testsData();
    const cur = td?.state?.results?.[id];
    if (cur && cur.status) return cur;
    const hist = (td?.history ?? []).filter((h) => h.id === id);
    return hist.length > 0 ? hist[hist.length - 1] : null;
  }

  const servingNames = computed(() => props.ov()?.serving ?? []);
  const gpu0Name = computed(() => {
    const g = props.ov()?.gpus?.[0];
    if (!g) return "GPU 0";
    return g.unified ? `${shortGpu(g.name)} (Unified)` : shortGpu(g.name);
  });
  const gpu1Name = computed(() => shortGpu(props.ov()?.gpus?.[1]?.name || "GPU 1"));

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        title="System"
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <Segmented
              value={rangeS()}
              onChange={(v) => rangeS.set(v)}
              options={[
                { value: "300", label: "5 min" },
                { value: "900", label: "15 min" },
                { value: "3600", label: "1 h" },
              ]}
            />
            <Btn label="Restart host" variant="ghost" compact={true} onPress={props.onRestartHost} />
          </View>
        }
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>

          {/* Charts */}
          <View style={{ flexDirection: "row", gap: 16 }}>
            <View style={{ flex: 1, minWidth: 0 }}>
              <Panel>
                <PanelHead
                  title={isUnified() ? "Unified memory" : "GPU load"}
                  sub={isUnified() ? "Wired / active GB over time" : undefined}
                  right={
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
                      <View style={{ flexDirection: "row", alignItems: "center", gap: 5 }}>
                        <View style={{ width: 8, height: 2, backgroundColor: P().accent }} />
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-3"] }}>{gpu0Name()}</Text>
                      </View>
                      <If when={!isUnified() && (props.ov()?.gpus?.length ?? 0) > 1}>
                        <View style={{ flexDirection: "row", alignItems: "center", gap: 5 }}>
                          <View style={{ width: 8, height: 2, backgroundColor: P()["chart-2"] }} />
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-3"] }}>{gpu1Name()}</Text>
                        </View>
                      </If>
                    </View>
                  }
                />
                <View style={{ padding: 14, paddingLeft: 32, height: 200 }}>
                  <If
                    when={isUnified()}
                    else={
                      <Plot
                        data={gpuLoadData()}
                        x="i"
                        xScale={{ type: "linear", domain: [0, Math.max(1, gpuLoadData().length - 1)] }}
                        yScale={{ type: "linear", domain: [0, 100] }}
                        style={{ flex: 1, width: "100%", height: 172 }}
                      >
                        <Grid style={{ stroke: P().line, strokeWidth: 1 }} ticks={4} />
                        <PlotAxis placement="left" ticks={4} labelStyle={{ color: P()["fg-3"], fontSize: 10 }} />
                        <Line y="u0" style={{ stroke: P().accent, strokeWidth: 1.8 }} curve="natural" />
                        <If when={(props.ov()?.gpus?.length ?? 0) > 1}>
                          <Line y="u1" style={{ stroke: P()["chart-2"], strokeWidth: 1.8 }} curve="natural" />
                        </If>
                      </Plot>
                    }
                  >
                    <Plot
                      data={unifiedMemData()}
                      x="i"
                      y="gb"
                      xScale={{ type: "linear", domain: [0, Math.max(1, unifiedMemData().length - 1)] }}
                      yScale={{ type: "linear", domain: [0, unifiedMemTotalGb()] }}
                      style={{ flex: 1, width: "100%", height: 172 }}
                    >
                      <Grid style={{ stroke: P().line, strokeWidth: 1 }} ticks={4} />
                      <PlotAxis placement="left" ticks={4} labelStyle={{ color: P()["fg-3"], fontSize: 10 }} />
                      <Line style={{ stroke: P().accent, strokeWidth: 1.8 }} curve="natural" />
                    </Plot>
                  </If>
                </View>
              </Panel>
            </View>

            <View style={{ flex: 1, minWidth: 0 }}>
              <Panel>
                <PanelHead title="Throughput" sub="Combined decode tok/s" />
                <View style={{ padding: 14, paddingLeft: 32, height: 200 }}>
                  <Plot
                    data={thruData()}
                    x="i"
                    y="tps"
                    xScale={{ type: "linear", domain: [0, Math.max(1, thruData().length - 1)] }}
                    yScale={{ type: "linear", domain: [0, thruMax()] }}
                    style={{ flex: 1, width: "100%", height: 172 }}
                  >
                    <Grid style={{ stroke: P().line, strokeWidth: 1 }} ticks={4} />
                    <PlotAxis placement="left" ticks={4} labelStyle={{ color: P()["fg-3"], fontSize: 10 }} />
                    <Line
                      style={{
                        stroke: servingNames().length > 0 ? depColor(servingNames()[0], servingNames()) : P().accent,
                        strokeWidth: 1.8,
                      }}
                      curve="natural"
                    />
                  </Plot>
                </View>
              </Panel>
            </View>
          </View>

          {/* Active MLX Engine Acceleration Summary */}
          <If when={engineTelemetry() != null}>
            <Panel>
              <PanelHead
                title="Active Engine Telemetry"
                sub={engineTelemetry()!.model || "Current serving engine"}
                right={
                  <If when={Boolean(engineTelemetry()!.mode)}>
                    <Badge label={`Mode: ${engineTelemetry()!.mode}`} tone="accent" />
                  </If>
                }
              />
              <View style={{ paddingHorizontal: 16, paddingVertical: 12, flexDirection: "row", flexWrap: "wrap", gap: 18 }}>
                <If when={engineTelemetry()!.mlx_active_mb != null}>
                  <View style={{ gap: 2 }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>MLX Active Memory</Text>
                    <Text style={{ fontFamily: FONT_MONO, fontSize: 13.5, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                      {`${fmtGbNum(engineTelemetry()!.mlx_active_mb!)} GB`}
                    </Text>
                  </View>
                </If>
                <View style={{ gap: 2 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Tokens / pass</Text>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 13.5, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                    {engineTelemetry()!.drafting?.tokens_per_pass != null
                      ? fmtNum(engineTelemetry()!.drafting!.tokens_per_pass, 2)
                      : "—"}
                  </Text>
                </View>
                <View style={{ gap: 2 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Zero-replay commits</Text>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 13.5, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                    {engineTelemetry()!.drafting?.zero_replay_commits != null
                      ? fmtNum(engineTelemetry()!.drafting!.zero_replay_commits)
                      : "—"}
                  </Text>
                </View>
                <View style={{ gap: 2 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Continuous batching</Text>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 13.5, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                    {engineTelemetry()!.batching
                      ? `Active ${fmtNum(engineTelemetry()!.batching!.active ?? 0)} · Peak ${fmtNum(engineTelemetry()!.batching!.peak_batch_size ?? 0)} · ${fmtNum(engineTelemetry()!.batching!.batches ?? 0)} batches`
                      : "—"}
                  </Text>
                </View>
              </View>
            </Panel>
          </If>

          {/* Logs & Correctness */}
          <View style={{ flexDirection: "row", alignItems: "flex-start", gap: 16 }}>
            <View style={{ flex: 1.3, minWidth: 0 }}>
              <Panel>
                <PanelHead
                  title="Log"
                  right={
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                      <Segmented
                        value={logFilter()}
                        onChange={(v) => {
                          logFilter.set(v);
                          refreshLogs();
                        }}
                        options={logOptions()}
                      />
                      <CopyBtn
                        text={() => logPlainText()}
                        compact={true}
                        title="Copy logs"
                        onCopied={() => showToast("Copied log")}
                      />
                    </View>
                  }
                />
                <View style={{ backgroundColor: P().input, padding: 12, maxHeight: 340, minHeight: 220 }}>
                  <Scroll style={{ maxHeight: 316 }}>
                    <If
                      when={depLogs().length > 0}
                      else={
                        <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P()["fg-3"] }}>
                          No log lines yet.
                        </Text>
                      }
                    >
                      <View style={{ gap: 2 }}>
                        <Each of={depLogs()} key={(_, idx) => String(idx)}>
                          {(l) => {
                            const col = () => {
                              if (l().level === "error" || /FAILED|error|Traceback/i.test(l().msg)) return P().err;
                              if (l().level === "warn") return P().warn;
                              if (l().level === "ok") return P().ok;
                              return P()["fg-2"];
                            };
                            return (
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, lineHeight: 17, color: col(), userSelect: "text" }}>
                                {`[${l().src}] ${l().t ? `${fmtTimeShort(l().t)} ` : ""}${l().msg}`}
                              </Text>
                            );
                          }}
                        </Each>
                      </View>
                    </If>
                  </Scroll>
                </View>
              </Panel>
            </View>

            <View style={{ flex: 0.95, minWidth: 300 }}>
              <Panel>
                <PanelHead
                  title="Correctness"
                  sub={testsData()?.state.running ? `Running ${testsData()!.state.current || ""}…` : undefined}
                  right={
                    <If
                      when={Boolean(testsData()?.state.running)}
                      else={<Btn label="Run tests" variant="secondary" compact={true} onPress={runAllTests} />}
                    >
                      <Btn label="Stop" variant="danger" compact={true} onPress={stopTests} />
                    </If>
                  }
                />
                <If when={Boolean(testErr())}>
                  <View style={{ padding: 12 }}>
                    <Banner tone="err" text={testErr()} />
                  </View>
                </If>
                <If
                  when={(testsData()?.tests.length ?? 0) > 0}
                  else={
                    <EmptyState compact={true} title="No tests available" desc="Start the server to load correctness checks." />
                  }
                >
                  <Each of={testsData()?.tests ?? []} key={(t) => t.id}>
                    {(t, idx) => {
                      const res = () => lastResultFor(t().id);
                      const status = () => res()?.status || "";
                      const dotKind = () => (status() === "pass" || status() === "passed" || status() === "ok" ? "ok" : status() === "fail" || status() === "failed" || status() === "error" ? "err" : status() === "running" ? "live" : "off");
                      return (
                        <View
                          style={{
                            flexDirection: "row",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 10,
                            paddingHorizontal: 14,
                            paddingVertical: 10,
                            borderBottomWidth: idx() < (testsData()?.tests.length ?? 0) - 1 ? 1 : 0,
                            borderColor: P().line,
                          }}
                        >
                          <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flex: 1, minWidth: 0 }}>
                            <Dot kind={dotKind()} size={6} />
                            <View style={{ gap: 1, minWidth: 0, flexShrink: 1 }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, numberOfLines: 1 }}>
                                {t().label || t().name || t().id}
                              </Text>
                              <If when={Boolean(res()?.summary)}>
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1 }}>
                                  {res()!.summary!}
                                </Text>
                              </If>
                            </View>
                          </View>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
                            {res()?.duration_s != null ? `${fmtNum(res()!.duration_s, 1)} s` : res()?.t ? fmtAgo(res()!.t) : "—"}
                          </Text>
                        </View>
                      );
                    }}
                  </Each>
                </If>
              </Panel>
            </View>
          </View>

          {/* Setup / machine checks */}
          <Panel>
            <PanelHead
              title="Machine checks"
              sub={setup() ? `${setup()!.platform || ""} · Python ${setup()!.python || ""}` : "Checking…"}
            />
            <If when={(props.ov()?.cluster?.node_count ?? 0) > 0}>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  paddingHorizontal: 16,
                  paddingVertical: 11,
                  borderBottomWidth: 1,
                  borderColor: P().line,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", gap: 9, flex: 1 }}>
                  <Dot kind={(props.ov()?.cluster?.online_count ?? props.ov()?.cluster?.online_nodes ?? 0) > 0 ? "ok" : "warn"} size={6} />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                    Whizzfer Cluster
                  </Text>
                  <Badge
                    label={props.ov()?.cluster?.rdma_ready ? "TB5 RDMA · jaccl" : "Ring TCP"}
                    tone={props.ov()?.cluster?.rdma_ready ? "accent" : "plain"}
                  />
                </View>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR }}>
                  {`${props.ov()!.cluster!.online_count ?? props.ov()!.cluster!.online_nodes ?? 0}/${props.ov()!.cluster!.node_count} online · ${fmtNum(props.ov()!.cluster!.pooled_wired_gb, 1)} GB pooled wired`}
                </Text>
              </View>
            </If>
            <If when={mlxPackages().length > 0}>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  paddingHorizontal: 16,
                  paddingVertical: 11,
                  borderBottomWidth: 1,
                  borderColor: P().line,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", gap: 9 }}>
                  <Dot kind={mlxPackages().some((p) => p.version) ? "ok" : "warn"} size={6} />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                    MLX Packages
                  </Text>
                </View>
                <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
                  <Each of={mlxPackages()} key={(p) => p.name}>
                    {(pkg) => (
                      <Badge
                        label={pkg().version ? `${pkg().name} ${pkg().version}` : `${pkg().name}: missing`}
                        tone={pkg().version ? "plain" : "warn"}
                        mono={true}
                      />
                    )}
                  </Each>
                </View>
              </View>
            </If>
            <If
              when={(setup()?.checks?.length ?? 0) > 0}
              else={
                <EmptyState compact={true} title="Checking hardware and dependencies…" />
              }
            >
              <Each of={setup()?.checks ?? []} key={(c) => c.name}>
                {(chk, idx) => (
                  <View
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 12,
                      paddingHorizontal: 16,
                      paddingVertical: 11,
                      borderBottomWidth: idx() < (setup()?.checks?.length ?? 0) - 1 ? 1 : 0,
                      borderColor: P().line,
                    }}
                  >
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 9, flex: 1 }}>
                      <Dot kind={chk().ok ? "ok" : "warn"} size={6} />
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
                        {chk().name}
                      </Text>
                    </View>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 1, flexShrink: 1 }}>
                      {chk().detail}
                    </Text>
                    <Badge label={chk().ok ? "OK" : "Check"} tone={chk().ok ? "plain" : "warn"} />
                  </View>
                )}
              </Each>
            </If>
          </Panel>
        </View>
      </Scroll>
    </View>
  );
}
