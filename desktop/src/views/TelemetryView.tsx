import { computed, Scroll, Text, View } from "nsh";
import { Area, Grid, Line, Plot, PlotAxis } from "nsh/base/plot";
import { StatsResp, UiState } from "../api";
import { Pill, SectionCard } from "../components/Ui";
import { C, FONT_MONO, FONT_SANS, fmtMbToGb, fmtTokS } from "../theme";

interface ChartPoint {
  i: number;
  u0: number;
  u1: number;
  m0: number;
  m1: number;
}

export function TelemetryView(props: {
  uiState: () => UiState | null;
  stats: () => StatsResp | null;
}) {
  const chartData = computed<ChartPoint[]>(() => {
    const samples = props.stats()?.samples ?? [];
    if (samples.length === 0) {
      const gs = props.uiState()?.gpus ?? [];
      const pt: ChartPoint = {
        i: 0,
        u0: gs[0]?.util ?? 0,
        u1: gs[1]?.util ?? 0,
        m0: (gs[0]?.mem_used_mb ?? 0) / 1024,
        m1: (gs[1]?.mem_used_mb ?? 0) / 1024,
      };
      return [pt, { ...pt, i: 1 }];
    }
    const sliced = samples.slice(-90);
    const out = sliced.map((s, idx) => ({
      i: idx,
      u0: s.gpus?.[0]?.util ?? 0,
      u1: s.gpus?.[1]?.util ?? 0,
      m0: (s.gpus?.[0]?.mem_mb ?? 0) / 1024,
      m1: (s.gpus?.[1]?.mem_mb ?? 0) / 1024,
    }));
    return out.length === 1 ? [out[0], { ...out[0], i: 1 }] : out;
  });

  const maxVramGb = computed(() => {
    const totals = props.stats()?.gpu_totals_mb ?? [];
    const uiTotals = (props.uiState()?.gpus ?? []).map((g) => g.mem_total_mb);
    const all = [...totals, ...uiTotals];
    const m = all.length > 0 ? Math.max(...all) / 1024 : 16;
    return Math.max(8, Math.ceil(m / 4) * 4);
  });

  const totals = computed(() => props.stats()?.engine?.totals ?? null);
  const requests = computed(() => [...(props.stats()?.engine?.requests ?? [])].reverse().slice(0, 25));

  const acceptPct = computed(() => {
    const eng = props.stats()?.engine as any;
    if (eng?.drafting?.drafts_kept != null) return 100 * Number(eng.drafting.drafts_kept);
    const t = totals();
    if (t && t.draft_proposed) return (100 * t.draft_accepted) / t.draft_proposed;
    const reqs = requests();
    const d0 = reqs[0]?.drafting;
    if (d0?.drafts_kept != null) return 100 * Number(d0.drafts_kept);
    if (d0?.accept_rate != null) return 100 * Number(d0.accept_rate);
    return null;
  });

  const tokPerPass = computed(() => {
    const eng = props.stats()?.engine as any;
    if (eng?.drafting?.tokens_per_pass != null) return Number(eng.drafting.tokens_per_pass);
    const t = totals();
    if (t && t.verify_passes) return (t.verify_passes + t.draft_accepted) / t.verify_passes;
    const reqs = requests();
    if (reqs[0]?.drafting?.tokens_per_pass != null) return Number(reqs[0].drafting.tokens_per_pass);
    return null;
  });

  const totalPasses = computed(() => {
    const eng = props.stats()?.engine as any;
    return eng?.drafting?.passes ?? totals()?.verify_passes ?? 0;
  });

  const latestTokS = computed(() => {
    const active = props.uiState()?.status?.active?.tok_s;
    if (active) return active;
    const reqs = requests();
    if (reqs.length > 0) return reqs[0]?.predicted_per_second ?? reqs[0]?.decode_tok_s ?? reqs[0]?.tok_s ?? null;
    return props.uiState()?.status?.last?.predicted_per_second ?? props.uiState()?.status?.last?.decode_tok_s ?? null;
  });

  const totalVramUsedGb = computed(() => {
    const gs = props.uiState()?.gpus ?? [];
    return gs.reduce((acc, g) => acc + g.mem_used_mb, 0) / 1024;
  });
  const totalVramCapGb = computed(() => {
    const gs = props.uiState()?.gpus ?? [];
    return gs.reduce((acc, g) => acc + g.mem_total_mb, 0) / 1024;
  });

  const gpus = computed(() => props.uiState()?.gpus ?? []);

  function kpiCard(label: string, value: () => string, sub: () => string, accent: string) {
    return (
      <View
        style={{
          flex: 1,
          minWidth: 210,
          backgroundColor: C.bgCard,
          borderRadius: 12,
          borderWidth: 1,
          borderColor: C.border,
          overflow: "hidden",
        }}
      >
        <View style={{ height: 2, backgroundColor: accent, width: "100%" }} />
        <View style={{ padding: 16, gap: 6 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, letterSpacing: 1.2, color: C.textMuted }}>
            {label}
          </Text>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 26, fontWeight: 700, color: C.text }}>
            {value()}
          </Text>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textSub, numberOfLines: 1 }}>
            {sub()}
          </Text>
        </View>
      </View>
    );
  }

  return (
    <Scroll style={{ flex: 1, backgroundColor: C.bg }} contentStyle={{ padding: 24, gap: 18 }}>
      {/* Header */}
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end", gap: 12 }}>
        <View style={{ gap: 4 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, letterSpacing: 1.5, color: C.mint }}>
            HARDWARE &amp; ENGINE TELEMETRY
          </Text>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 26, fontWeight: 700, color: C.text }}>
            Live Performance
          </Text>
        </View>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
          <Pill
            label={props.uiState()?.engine === "ready" ? `${props.uiState()?.status?.model || props.uiState()?.loaded_model || "READY"}` : "ENGINE IDLE"}
            tone={props.uiState()?.engine === "ready" ? "mint" : "muted"}
            dot={true}
          />
          <If when={Boolean(props.uiState()?.status?.mode)}>
            <Pill label={`MTP: ${props.uiState()?.status?.mode ?? ""}`} tone="blue" />
          </If>
        </View>
      </View>

      {/* KPI Row */}
      <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
        {kpiCard(
          "DECODE THROUGHPUT",
          () => (latestTokS() ? `${fmtTokS(latestTokS())} tok/s` : "—"),
          () => (props.uiState()?.status?.active ? "Active generation stream" : "Last completed turn"),
          C.mint,
        )}
        {kpiCard(
          "MTP SPECULATION",
          () => (acceptPct() != null ? `${acceptPct()!.toFixed(1)}%` : "—"),
          () => (tokPerPass() != null ? `${tokPerPass()!.toFixed(2)} tok/pass · ${totalPasses()} passes` : "No verified drafts yet"),
          C.blue,
        )}
        {kpiCard(
          "SESSION TOKENS",
          () => `${((totals()?.completion_tokens ?? 0) + (totals()?.prompt_tokens ?? 0)).toLocaleString()}`,
          () => `${totals()?.requests ?? 0} req · ${totals()?.prompt_tokens ?? 0} in / ${totals()?.completion_tokens ?? 0} out`,
          C.purple,
        )}
        {kpiCard(
          "COMBINED VRAM",
          () => `${totalVramUsedGb().toFixed(1)} GB`,
          () =>
            `${totalVramCapGb().toFixed(1)} GB total` +
            (props.uiState()?.engine_ram_mb != null ? ` · Engine RAM ${fmtMbToGb(props.uiState()!.engine_ram_mb!)}` : ""),
          C.orange,
        )}
      </View>

      {/* GPU Utilization Chart */}
      <SectionCard
        title="GPU Compute Utilization (%)"
        accent={C.mint}
        right={
          <View style={{ flexDirection: "row", gap: 8 }}>
            <If when={Boolean(gpus()[0])}>
              <Pill
                label={`GPU 0: ${Math.round(gpus()[0]?.util ?? 0)}%${gpus()[0]?.temp_c != null ? ` · ${Math.round(gpus()[0]!.temp_c!)}°C` : ""}`}
                tone="mint"
                dot={true}
              />
            </If>
            <If when={Boolean(gpus()[1])}>
              <Pill
                label={`GPU 1: ${Math.round(gpus()[1]?.util ?? 0)}%${gpus()[1]?.temp_c != null ? ` · ${Math.round(gpus()[1]!.temp_c!)}°C` : ""}`}
                tone="blue"
                dot={true}
              />
            </If>
          </View>
        }
      >
        <View style={{ paddingLeft: 34, paddingTop: 4, paddingBottom: 6 }}>
          <Plot
            data={chartData()}
            x="i"
            y="u0"
            yScale={{ type: "linear", domain: [0, 100] }}
            style={{ width: "100%", height: 185 }}
          >
            <Grid y={[0, 25, 50, 75, 100]} style={{ stroke: "rgba(148,163,184,0.14)", strokeWidth: 1 }} />
            <PlotAxis
              placement="left"
              tickValues={[0, 50, 100]}
              format={(v) => `${Math.round(v)}%`}
              labelStyle={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted, paddingRight: 6 }}
            />
            <Area y1="u0" y0={0} curve="linear" style={{ fill: "rgba(69,227,192,0.14)" }} />
            <Line y="u0" curve="linear" style={{ stroke: C.mint, strokeWidth: 2 }} />
            <If when={gpus().length > 1}>
              <Area y1="u1" y0={0} curve="linear" style={{ fill: "rgba(88,166,255,0.10)" }} />
              <Line y="u1" curve="linear" style={{ stroke: C.blue, strokeWidth: 2 }} />
            </If>
          </Plot>
        </View>
      </SectionCard>

      {/* GPU VRAM Chart */}
      <SectionCard
        title="GPU VRAM Allocation (GB)"
        accent={C.orange}
        right={
          <View style={{ flexDirection: "row", gap: 8 }}>
            <If when={Boolean(gpus()[0])}>
              <Pill
                label={`${(gpus()[0]?.name ?? "GPU 0").replace("NVIDIA GeForce ", "")}: ${fmtMbToGb(gpus()[0]?.mem_used_mb ?? 0)} / ${fmtMbToGb(gpus()[0]?.mem_total_mb ?? 0)}`}
                tone="orange"
                dot={true}
              />
            </If>
            <If when={Boolean(gpus()[1])}>
              <Pill
                label={`${(gpus()[1]?.name ?? "GPU 1").replace("NVIDIA GeForce ", "")}: ${fmtMbToGb(gpus()[1]?.mem_used_mb ?? 0)} / ${fmtMbToGb(gpus()[1]?.mem_total_mb ?? 0)}`}
                tone="purple"
                dot={true}
              />
            </If>
          </View>
        }
      >
        <View style={{ paddingLeft: 38, paddingTop: 4, paddingBottom: 6 }}>
          <Plot
            data={chartData()}
            x="i"
            y="m0"
            yScale={{ type: "linear", domain: [0, maxVramGb()] }}
            style={{ width: "100%", height: 185 }}
          >
            <Grid
              y={[0, maxVramGb() * 0.25, maxVramGb() * 0.5, maxVramGb() * 0.75, maxVramGb()]}
              style={{ stroke: "rgba(148,163,184,0.14)", strokeWidth: 1 }}
            />
            <PlotAxis
              placement="left"
              tickValues={[0, maxVramGb() * 0.5, maxVramGb()]}
              format={(v) => `${Math.round(v)}G`}
              labelStyle={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted, paddingRight: 6 }}
            />
            <Area y1="m0" y0={0} curve="linear" style={{ fill: "rgba(240,113,58,0.14)" }} />
            <Line y="m0" curve="linear" style={{ stroke: C.orange, strokeWidth: 2 }} />
            <If when={gpus().length > 1}>
              <Area y1="m1" y0={0} curve="linear" style={{ fill: "rgba(183,139,250,0.12)" }} />
              <Line y="m1" curve="linear" style={{ stroke: C.purple, strokeWidth: 2 }} />
            </If>
          </Plot>
        </View>
      </SectionCard>

      {/* Recent Requests Table */}
      <SectionCard title="Recent Inference Requests">
        <If
          when={requests().length > 0}
          else={
            <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.textMuted }}>
              No completed requests recorded for the active engine session yet. Send a prompt in Chat or via the local OpenAI API.
            </Text>
          }
        >
          <View style={{ gap: 6 }}>
            <View
              style={{
                flexDirection: "row",
                paddingHorizontal: 10,
                paddingVertical: 6,
                borderBottomWidth: 1,
                borderColor: C.borderStrong,
              }}
            >
              <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>ENDPOINT</Text>
              <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>PROMPT</Text>
              <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>OUTPUT</Text>
              <Text style={{ width: 120, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>PREFILL</Text>
              <Text style={{ width: 120, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>DECODE</Text>
              <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>MTP SPECULATION</Text>
            </View>
            <Each of={requests()} key="index">
              {(req) => {
                const prefillS = () => req().prompt_per_second ?? req().prefill_tok_s ?? req().prompt_tok_s ?? null;
                const decodeS = () => req().predicted_per_second ?? req().decode_tok_s ?? req().tok_s ?? null;
                const acc = () => req().drafting?.drafts_kept ?? req().drafting?.accept_rate ?? req().accept_rate ?? null;
                const tpp = () => req().drafting?.tokens_per_pass ?? req().tokens_per_pass ?? null;
                return (
                  <View
                    style={{
                      flexDirection: "row",
                      alignItems: "center",
                      paddingHorizontal: 10,
                      paddingVertical: 7,
                      borderRadius: 6,
                      backgroundColor: C.bgInput,
                    }}
                  >
                    <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub, numberOfLines: 1 }}>
                      {String(req().endpoint ?? "chat").replace("/v1/", "")}
                    </Text>
                    <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 11.5, color: C.text }}>
                      {`${req().prompt_tokens ?? 0} tok`}
                    </Text>
                    <Text style={{ width: 90, fontFamily: FONT_MONO, fontSize: 11.5, color: C.text }}>
                      {`${req().completion_tokens ?? 0} tok`}
                    </Text>
                    <Text style={{ width: 120, fontFamily: FONT_MONO, fontSize: 11.5, color: C.blue }}>
                      {prefillS() ? `${fmtTokS(prefillS())} tok/s` : req().prefill_ms ? `${Math.round(req().prefill_ms)} ms` : "—"}
                    </Text>
                    <Text style={{ width: 120, fontFamily: FONT_MONO, fontSize: 11.5, fontWeight: 700, color: C.mint }}>
                      {decodeS() ? `${fmtTokS(decodeS())} tok/s` : "—"}
                    </Text>
                    <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub, numberOfLines: 1 }}>
                      {tpp() ? `${Number(tpp()).toFixed(2)} tok/pass${acc() != null ? ` (${(100 * Number(acc())).toFixed(0)}%)` : ""}` : "—"}
                    </Text>
                  </View>
                );
              }}
            </Each>
          </View>
        </If>
      </SectionCard>
    </Scroll>
  );
}
