import { computed, Scroll, signal, Text, View } from "nsh";
import { Button } from "nsh/base";
import { ServerHost } from "modelator-native";
import { ApiClient, UiState } from "../api";
import { ActionButton, Pill, SectionCard } from "../components/Ui";
import { C, FONT_MONO, FONT_SANS } from "../theme";

interface HostStatus {
  running: boolean;
  external: boolean;
  bundled: boolean;
  port: number;
  pid: number;
  root: string;
  python: string;
  logs: string[];
}

export function DiagnosticsView(props: {
  api: () => ApiClient;
  uiState: () => UiState | null;
  onRestartHost: () => void;
}) {
  const setup = signal<any>(null);
  const testsData = signal<any>(null);
  const refreshTick = signal(0);
  const logFilter = signal<"all" | "engine" | "host">("all");
  const copied = signal(false);
  const notice = signal("");

  const hostStatus = computed<HostStatus | null>(() => {
    props.uiState();
    refreshTick();
    try {
      const raw = ServerHost.serverStatus();
      return raw ? (JSON.parse(raw) as HostStatus) : null;
    } catch {
      return null;
    }
  });

  async function refreshAll() {
    refreshTick.update((n) => n + 1);
    try {
      const [s, t] = await Promise.all([props.api().getSetup(), props.api().getTests()]);
      setup.set(s);
      testsData.set(t);
    } catch (e: any) {
      notice.set(String(e?.message || e));
    }
  }

  // Initial fetch
  setTimeout(() => {
    refreshAll();
  }, 0);

  const mergedLogs = computed<string[]>(() => {
    const f = logFilter();
    const hLogs = (hostStatus()?.logs ?? []).map((l) => (l.startsWith("[host]") ? l : `[host] ${l}`));
    const eLogs = (props.uiState()?.log ?? []).map((l) => `[engine] ${l}`);
    if (f === "host") return hLogs.slice(-180);
    if (f === "engine") return eLogs.slice(-180);
    return [...hLogs.slice(-90), ...eLogs.slice(-120)];
  });

  function copyLogs() {
    ServerHost.copyText(mergedLogs().join("\n"));
    copied.set(true);
    setTimeout(() => copied.set(false), 1400);
  }

  async function runSingleTest(id: string) {
    notice.set("");
    try {
      await props.api().runTests([id], true);
      setTimeout(refreshAll, 500);
    } catch (e: any) {
      notice.set(String(e?.message || e));
    }
  }

  async function stopAllTests() {
    try {
      await props.api().stopTests();
      setTimeout(refreshAll, 400);
    } catch (e: any) {
      notice.set(String(e?.message || e));
    }
  }

  const setupChecks = computed<{ name: string; ok: boolean; detail: string }[]>(() => {
    const raw = setup()?.checks;
    if (!Array.isArray(raw)) return [];
    return raw.map((c: any) =>
      Array.isArray(c)
        ? { name: String(c[0] ?? ""), ok: Boolean(c[1]), detail: String(c[2] ?? "") }
        : { name: String(c.name ?? ""), ok: Boolean(c.ok), detail: String(c.detail ?? "") },
    );
  });

  const testList = computed<any[]>(() => testsData()?.tests ?? []);
  const testResults = computed<Record<string, any>>(() => testsData()?.state?.results ?? {});
  const testsRunning = computed(() => Boolean(testsData()?.state?.running || props.uiState()?.tests_running));

  return (
    <Scroll style={{ flex: 1, backgroundColor: C.bg }} contentStyle={{ padding: 24, gap: 18 }}>
      {/* Header */}
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end", gap: 12 }}>
        <View style={{ gap: 4 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, letterSpacing: 1.5, color: C.mint }}>
            SYSTEM &amp; LOGS
          </Text>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 26, fontWeight: 700, color: C.text }}>
            Diagnostics &amp; Console
          </Text>
        </View>
        <View style={{ flexDirection: "row", gap: 8 }}>
          <ActionButton label="Refresh" compact={true} onPress={refreshAll} />
          <ActionButton label="Restart Bundled Server" compact={true} variant="secondary" onPress={() => props.onRestartHost()} />
        </View>
      </View>

      <If when={Boolean(notice())}>
        <View style={{ padding: 11, borderRadius: 9, backgroundColor: C.redBg, borderWidth: 1, borderColor: "rgba(248,81,73,0.35)" }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.red }}>{notice()}</Text>
        </View>
      </If>

      {/* Bundled Server Supervisor Card */}
      <SectionCard
        title="Bundled Server Host (Win32 Job Supervised)"
        accent={C.mint}
        right={
          <Pill
            label={hostStatus()?.running ? (hostStatus()?.bundled ? "PORTABLE RUNTIME" : hostStatus()?.external ? "EXTERNAL SERVER" : "DEV VENV") : "STOPPED"}
            tone={hostStatus()?.running ? "mint" : "red"}
            dot={true}
          />
        }
      >
        <View style={{ gap: 6 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.text }}>
            {`UI Control API: http://127.0.0.1:${hostStatus()?.port || 8093}  ·  OpenAI API: http://127.0.0.1:${props.uiState()?.port || 8092}/v1  ·  Host PID: ${hostStatus()?.pid || "—"}`}
          </Text>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub, numberOfLines: 1 }}>
            {`Server Root: ${hostStatus()?.root || "(attached to external process)"}`}
          </Text>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textMuted, numberOfLines: 1 }}>
            {`Python Runtime: ${hostStatus()?.python || setup()?.python || "—"}`}
          </Text>
        </View>
      </SectionCard>

      {/* System Readiness Checks */}
      <SectionCard title="Hardware & Environment Readiness" accent={C.blue}>
        <If
          when={setupChecks().length > 0}
          else={<Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.textMuted }}>Loading system readiness checks…</Text>}
        >
          <View style={{ gap: 8 }}>
            <Each of={setupChecks()} key={(c) => c.name}>
              {(chk) => (
                <View
                  style={{
                    flexDirection: "row",
                    alignItems: "center",
                    gap: 10,
                    padding: 10,
                    borderRadius: 8,
                    backgroundColor: C.bgInput,
                    borderWidth: 1,
                    borderColor: chk().ok ? "rgba(63,185,80,0.22)" : "rgba(227,179,65,0.28)",
                  }}
                >
                  <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: chk().ok ? C.green : C.amber }} />
                  <Text style={{ width: 250, fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: C.text }}>
                    {chk().name}
                  </Text>
                  <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub }}>
                    {chk().detail}
                  </Text>
                </View>
              )}
            </Each>
          </View>
        </If>
      </SectionCard>

      {/* Live Console */}
      <SectionCard
        title="Live Server & Engine Console"
        accent={C.purple}
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
            <Each of={["all", "engine", "host"] as const} key={(f) => f}>
              {(f) => (
                <Button
                  onPress={() => logFilter.set(f())}
                  style={{
                    paddingHorizontal: 9,
                    paddingVertical: 4,
                    borderRadius: 6,
                    backgroundColor: logFilter() === f() ? C.mintBg : C.bgInput,
                    borderWidth: 1,
                    borderColor: logFilter() === f() ? C.borderMint : C.border,
                  }}
                >
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: logFilter() === f() ? C.mint : C.textSub }}>
                    {f().toUpperCase()}
                  </Text>
                </Button>
              )}
            </Each>
            <ActionButton label={copied() ? "Copied" : "Copy Logs"} compact={true} onPress={copyLogs} />
          </View>
        }
      >
        <View
          style={{
            backgroundColor: "#06080D",
            borderRadius: 9,
            borderWidth: 1,
            borderColor: C.borderStrong,
            padding: 12,
            minHeight: 200,
            maxHeight: 320,
          }}
        >
          <Scroll style={{ flex: 1 }}>
            <If
              when={mergedLogs().length > 0}
              else={<Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textMuted }}>Waiting for server output…</Text>}
            >
              <View style={{ gap: 2 }}>
                <Each of={mergedLogs()} key="index">
                  {(line) => (
                    <Text
                      style={{
                        fontFamily: FONT_MONO,
                        fontSize: 11.5,
                        color:
                          line().includes("ERROR") || line().includes("[stderr]")
                            ? C.amber
                            : line().includes("[host]")
                            ? C.blue
                            : C.textSub,
                      }}
                    >
                      {line()}
                    </Text>
                  )}
                </Each>
              </View>
            </If>
          </Scroll>
        </View>
      </SectionCard>

      {/* Built-in Verification Tests */}
      <If when={testList().length > 0}>
        <SectionCard
          title="Engine Verification Tests (CLI)"
          accent={C.orange}
          right={
            <If when={testsRunning()}>
              <ActionButton label="Stop Tests" compact={true} variant="danger" onPress={stopAllTests} />
            </If>
          }
        >
          <View style={{ gap: 8 }}>
            <Each of={testList()} key={(t) => t.id}>
              {(t) => {
                const res = () => testResults()[t().id];
                const st = () => res()?.status ?? "idle";
                return (
                  <View
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 12,
                      padding: 10,
                      borderRadius: 8,
                      backgroundColor: C.bgInput,
                      borderWidth: 1,
                      borderColor: C.border,
                    }}
                  >
                    <View style={{ flex: 1, gap: 3 }}>
                      <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: C.text }}>
                          {t().name}
                        </Text>
                        <Pill label={t().group} tone="muted" />
                        <If when={st() !== "idle"}>
                          <Pill
                            label={st().toUpperCase()}
                            tone={st() === "passed" ? "green" : st() === "failed" || st() === "error" ? "red" : "blue"}
                          />
                        </If>
                      </View>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: C.textSub }}>
                        {res()?.summary || t().about}
                      </Text>
                    </View>
                    <ActionButton
                      label={st() === "running" ? "Running…" : "Run"}
                      compact={true}
                      disabled={testsRunning()}
                      onPress={() => runSingleTest(t().id)}
                    />
                  </View>
                );
              }}
            </Each>
          </View>
        </SectionCard>
      </If>
    </Scroll>
  );
}
