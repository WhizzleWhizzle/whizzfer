import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { OverviewResp, SessionInfo, SessionsResp } from "../api";
import { showToast } from "../components/Shared";
import {
  Badge,
  Btn,
  CopyBtn,
  EmptyState,
  IconBtn,
  MeterBar,
  MeterSegment,
  MetricCell,
  PageTop,
  Panel,
  SectionTitle,
  Segmented,
} from "../components/Ui";
import {
  depColor,
  fmtAgo,
  fmtBytes,
  fmtK,
  fmtNum,
  FONT_MONO,
  FONT_SANS,
  MOTION,
  P,
  RADIUS,
  TABULAR,
} from "../theme";

export function SessionsView(props: {
  ov: () => OverviewResp | null;
  sessions: () => SessionsResp | null;
  onOpenPlayground: (deployment: string, sessionId?: string) => void;
}) {
  const depFilter = signal("all");
  const query = signal("");
  const selectedKey = signal<string | null>(null);

  const allSessions = computed(() => props.sessions()?.sessions ?? []);
  const servingNames = computed(() => props.ov()?.serving ?? []);

  const depOptions = computed(() => {
    const counts = new Map<string, number>();
    for (const s of allSessions()) {
      counts.set(s.deployment, (counts.get(s.deployment) ?? 0) + 1);
    }
    const items = [{ value: "all", label: "All deployments", count: allSessions().length }];
    for (const [dep, c] of counts) {
      items.push({ value: dep, label: dep, count: c, mono: true } as any);
    }
    return items;
  });

  const filtered = computed(() => {
    const df = depFilter();
    const q = query().trim().toLowerCase();
    return allSessions().filter((s) => {
      if (df !== "all" && s.deployment !== df) return false;
      if (!q) return true;
      return [s.id, s.deployment, s.preview || ""].join(" ").toLowerCase().includes(q);
    });
  });

  const selected = computed<SessionInfo | null>(() => {
    const key = selectedKey();
    if (!key) return null;
    return allSessions().find((s) => `${s.deployment}:${s.id}` === key) ?? null;
  });

  const usedBytes = computed(() => {
    const data = props.sessions();
    if (data?.used_bytes != null) return data.used_bytes;
    return allSessions().reduce((a, s) => a + (s.kv_bytes ?? 0), 0);
  });

  const budgetGb = computed(() => props.sessions()?.budget_gb ?? 0);
  const budgetSegments = computed<MeterSegment[]>(() => {
    const bgb = budgetGb();
    const bBytes = bgb * 1024 ** 3;
    if (bBytes <= 0) return [];
    const byDep = new Map<string, number>();
    for (const s of allSessions()) {
      byDep.set(s.deployment, (byDep.get(s.deployment) ?? 0) + (s.kv_bytes ?? 0));
    }
    const out: MeterSegment[] = [];
    for (const [dep, b] of byDep) {
      out.push({ key: dep, pct: Math.min(100, (100 * b) / bBytes), color: depColor(dep, servingNames()) });
    }
    return out;
  });

  const isUnified = computed(() => Boolean(props.ov()?.gpus?.[0]?.unified));
  const onGpuCount = computed(() => allSessions().filter((s) => s.where === "gpu").length);
  const onSsdCount = computed(() => allSessions().filter((s) => s.where === "ssd").length);
  const inRamCount = computed(() => Math.max(0, allSessions().length - onGpuCount() - onSsdCount()));
  const promptTok = computed(() => props.ov()?.totals?.prompt_tokens ?? 0);
  const reusedTok = computed(() => props.ov()?.totals?.reused_tokens ?? 0);
  const hitPct = computed(() => (promptTok() > 0 ? Math.round((100 * reusedTok()) / promptTok()) : null));
  const totalReq = computed(
    () => allSessions().reduce((a, s) => a + (s.requests ?? 0), 0) || props.ov()?.totals?.requests || 0,
  );
  const totalCachedTok = computed(() => allSessions().reduce((a, s) => a + (s.n_tokens ?? 0), 0));

  function badgeOf(s: SessionInfo) {
    if (s.state === "generating") return { label: "Generating", tone: "accent" as const, dot: "live" as const };
    if (s.where === "gpu") return { label: isUnified() ? "Active" : "On GPU", tone: "plain" as const, dot: "ok" as const };
    if (s.where === "ssd") return { label: "Parked on SSD", tone: "plain" as const, dot: undefined };
    return { label: "Parked in RAM", tone: "plain" as const, dot: undefined };
  }

  function whereShort(where?: string) {
    if (where === "gpu") return isUnified() ? "Unified" : "On GPU";
    if (where === "ssd") return "On SSD";
    return "In RAM";
  }

  function whereLong(where?: string) {
    if (where === "gpu") return isUnified() ? "Active in unified memory" : "On GPU VRAM";
    if (where === "ssd") return "Parked on SSD";
    return "Parked in system RAM";
  }

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        title="Sessions"
        right={
          <Input
            value={query()}
            onChange={(e) => query.set(e.value)}
            placeholder="Filter conversations"
            style={{
              width: 220,
              height: 30,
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
        }
      />

      <View style={{ flex: 1, flexDirection: "row", minHeight: 0 }}>
        <Scroll style={{ flex: 1 }}>
          <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
            <SectionTitle
              title=""
              desc={
                isUnified()
                  ? "Each conversation keeps its own KV cache so follow-ups reuse the prompt. MLX supports continuous batching across active sessions and parks idle sessions in unified RAM or on SSD."
                  : "Each conversation keeps its own KV cache so follow-ups reuse the prompt. Deployments keep active sessions on the GPU and park idle sessions in memory or on SSD."
              }
            />

            {/* Metrics strip */}
            <Panel>
              <View style={{ flexDirection: "row" }}>
                <MetricCell
                  label="Session cache"
                  value={fmtBytes(usedBytes())}
                  unit={budgetGb() > 0 ? `of ${fmtNum(budgetGb(), budgetGb() % 1 ? 1 : 0)} GB` : undefined}
                  borderRight={true}
                  bar={
                    budgetGb() > 0 ? (
                      <MeterBar segments={budgetSegments()} height={5} />
                    ) : undefined
                  }
                  foot={budgetGb() === 0 ? `${allSessions().length} conversation${allSessions().length === 1 ? "" : "s"}` : undefined}
                />
                <MetricCell
                  label={isUnified() ? "Active (Unified)" : "On GPU"}
                  value={fmtNum(onGpuCount())}
                  foot={
                    inRamCount() > 0 || onSsdCount() > 0
                      ? [
                          inRamCount() > 0 ? `${fmtNum(inRamCount())} in RAM` : "",
                          onSsdCount() > 0 ? `${fmtNum(onSsdCount())} on SSD` : "",
                        ]
                          .filter(Boolean)
                          .join(" · ")
                      : isUnified()
                      ? "Continuous batching ready"
                      : "One per serving deployment"
                  }
                  borderRight={true}
                />
                <MetricCell
                  label="Prompt cache hits"
                  value={hitPct() == null ? "—" : `${hitPct()}%`}
                  muted={hitPct() == null}
                  foot={
                    hitPct() == null
                      ? "No prompt reuse data yet"
                      : `${fmtK(reusedTok())} of ${fmtK(promptTok())} tokens reused`
                  }
                  borderRight={true}
                />
                <MetricCell
                  label="Requests"
                  value={fmtNum(totalReq())}
                  foot={totalCachedTok() > 0 ? `${fmtK(totalCachedTok())} tokens cached` : "Across all sessions"}
                />
              </View>
            </Panel>

            <View style={{ flexDirection: "row", alignItems: "center" }}>
              <Segmented
                value={depFilter()}
                onChange={(v) => depFilter.set(v)}
                options={depOptions()}
              />
            </View>

            {/* Sessions table */}
            <Panel>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  gap: 10,
                  paddingHorizontal: 16,
                  height: 36,
                  borderBottomWidth: 1,
                  borderColor: P().line,
                }}
              >
                <Text style={{ flex: 1.5, minWidth: 150, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Conversation
                </Text>
                <Text style={{ width: 120, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Deployment
                </Text>
                <Text style={{ width: 88, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  State
                </Text>
                <Text style={{ width: 120, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Context
                </Text>
                <Text style={{ width: 78, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  KV cache
                </Text>
                <Text style={{ width: 58, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Decode
                </Text>
                <Text style={{ width: 54, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Prefill
                </Text>
                <Text style={{ width: 42, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Req
                </Text>
                <Text style={{ width: 72, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                  Active
                </Text>
              </View>

              <If
                when={allSessions().length > 0}
                else={
                  <EmptyState
                    title="No cached conversations"
                    desc="Conversations sent through the endpoint or playground keep their KV cache here while their deployment is running."
                    action={
                      <Btn
                        label="Open playground"
                        variant="secondary"
                        onPress={() => props.onOpenPlayground(servingNames()[0] || props.ov()?.deployments[0]?.name || "")}
                      />
                    }
                  />
                }
              >
                <If
                  when={filtered().length > 0}
                  else={
                    <EmptyState compact={true} title="No sessions match" desc="Try another filter or search term." />
                  }
                >
                  <Each of={filtered()} key={(s) => `${s.deployment}:${s.id}`}>
                    {(s, idx) => {
                      const key = () => `${s().deployment}:${s().id}`;
                      const active = () => selectedKey() === key();
                      const b = () => badgeOf(s());
                      const pct = () => (s().ctx ? Math.min(100, Math.round((100 * (s().n_tokens || 0)) / s().ctx!)) : 0);
                      return (
                        <Button
                          onPress={() => selectedKey.set(active() ? null : key())}
                          hoverStyle={{ backgroundColor: active() ? P()["accent-soft"] : P()["surface-2"] }}
                          style={{
                            flexDirection: "row",
                            alignItems: "center",
                            gap: 10,
                            paddingHorizontal: 16,
                            paddingVertical: 11,
                            backgroundColor: active() ? P()["accent-soft"] : "transparent",
                            borderBottomWidth: idx() < filtered().length - 1 ? 1 : 0,
                            borderColor: P().line,
                            transitionProperty: "background-color",
                            transitionDuration: MOTION.dur_ms,
                          }}
                        >
                          <View style={{ flex: 1.5, minWidth: 150, gap: 2, alignItems: "flex-start" }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, numberOfLines: 1 }}>
                              {s().preview || "Conversation"}
                            </Text>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"], numberOfLines: 1 }}>
                              {s().id}
                            </Text>
                          </View>
                          <Text style={{ width: 120, fontFamily: FONT_MONO, fontSize: 11.5, color: P()["fg-2"], numberOfLines: 1 }}>
                            {s().deployment}
                          </Text>
                          <View style={{ width: 88, alignItems: "flex-start" }}>
                            <Badge label={b().label} tone={b().tone} dot={b().dot} />
                          </View>
                          <View style={{ width: 120 }}>
                            <MeterBar
                              rightText={`${fmtK(s().n_tokens || 0)} / ${s().ctx ? fmtK(s().ctx) : "—"}`}
                              segments={[{ key: "ctx", pct: pct(), color: P().accent }]}
                              height={5}
                            />
                          </View>
                          <View style={{ width: 78, alignItems: "flex-end" }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().fg, fontVariant: TABULAR }}>
                              {fmtBytes(s().kv_bytes)}
                            </Text>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-3"] }}>
                              {whereShort(s().where)}
                            </Text>
                          </View>
                          <Text style={{ width: 58, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], fontVariant: TABULAR }}>
                            {s().decode_tps ? fmtNum(s().decode_tps, 1) : "—"}
                          </Text>
                          <Text style={{ width: 54, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], fontVariant: TABULAR }}>
                            {s().prefill_tps ? fmtNum(s().prefill_tps, 0) : "—"}
                          </Text>
                          <Text style={{ width: 42, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], fontVariant: TABULAR }}>
                            {fmtNum(s().requests ?? 0)}
                          </Text>
                          <Text style={{ width: 72, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                            {fmtAgo(s().last_active)}
                          </Text>
                        </Button>
                      );
                    }}
                  </Each>
                </If>
              </If>
            </Panel>

            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
              Requests match the conversation sharing the longest cached prefix automatically. To pin a session explicitly, send the X-Session-Id header.
            </Text>
          </View>
        </Scroll>

        {/* Right detail drawer */}
        <If when={selected() != null}>
          <View
            style={{
              width: 320,
              borderLeftWidth: 1,
              borderColor: P().line,
              backgroundColor: P().surface,
              padding: 18,
              gap: 16,
              flexShrink: 0,
            }}
          >
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
              <View style={{ flex: 1, gap: 3 }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 14, fontWeight: 600, color: P().fg, numberOfLines: 2 }}>
                  {selected()!.preview || "Conversation"}
                </Text>
                <Badge
                  label={badgeOf(selected()!).label}
                  tone={badgeOf(selected()!).tone}
                  dot={badgeOf(selected()!).dot}
                />
              </View>
              <IconBtn glyph="✕" compact={true} title="Close" onPress={() => selectedKey.set(null)} />
            </View>

            <View style={{ gap: 6 }}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Session ID</Text>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  paddingHorizontal: 10,
                  paddingVertical: 7,
                  borderRadius: RADIUS.md,
                  backgroundColor: P().input,
                  borderWidth: 1,
                  borderColor: P().line,
                }}
              >
                <Text style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: P().fg, numberOfLines: 1 }}>
                  {selected()!.id}
                </Text>
                <CopyBtn text={() => selected()!.id} compact={true} onCopied={() => showToast("Copied session ID")} />
              </View>
            </View>

            <View style={{ gap: 8, paddingTop: 4, borderTopWidth: 1, borderColor: P().line }}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 600, color: P().fg }}>
                Memory placement
              </Text>
              <MeterBar
                label={whereLong(selected()!.where)}
                rightText={fmtBytes(selected()!.kv_bytes)}
                segments={[
                  {
                    key: "where",
                    pct: 100,
                    color: selected()!.where === "gpu" ? depColor(selected()!.deployment, servingNames()) : P()["fg-3"],
                  },
                ]}
              />
              <MeterBar
                label="Context usage"
                rightText={`${fmtNum(selected()!.n_tokens ?? 0)} / ${selected()!.ctx ? fmtNum(selected()!.ctx) : "—"}`}
                segments={[
                  {
                    key: "ctx",
                    pct: selected()!.ctx ? Math.min(100, (100 * (selected()!.n_tokens ?? 0)) / selected()!.ctx!) : 0,
                    color: P().accent,
                  },
                ]}
              />
            </View>

            <View style={{ gap: 6, paddingTop: 4, borderTopWidth: 1, borderColor: P().line }}>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>Deployment</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg }}>{selected()!.deployment}</Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>Decode speed</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().fg, fontVariant: TABULAR }}>
                  {selected()!.decode_tps ? `${fmtNum(selected()!.decode_tps, 1)} tok/s` : "—"}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>Prefill speed</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().fg, fontVariant: TABULAR }}>
                  {selected()!.prefill_tps ? `${fmtNum(selected()!.prefill_tps, 0)} tok/s` : "—"}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>Requests</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().fg, fontVariant: TABULAR }}>
                  {fmtNum(selected()!.requests ?? 0)}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>Last active</Text>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().fg }}>
                  {fmtAgo(selected()!.last_active)}
                </Text>
              </View>
            </View>

            <View style={{ marginTop: "auto" }}>
              <Btn
                label="Open in playground"
                variant="primary"
                onPress={() => props.onOpenPlayground(selected()!.deployment, selected()!.id)}
              />
            </View>
          </View>
        </If>
      </View>
    </View>
  );
}
