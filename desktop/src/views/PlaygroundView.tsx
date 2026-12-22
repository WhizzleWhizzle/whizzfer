import { computed, Image, Scroll, signal, Text, View } from "nsh";
import { Button, Input, Popover } from "nsh/base";
import settingsIcon from "../../assets/icons/settings.svg";
import { ApiClient, OverviewResp, SessionsResp, SpanToken } from "../api";
import { showToast, startDeploymentAction } from "../components/Shared";
import { Badge, Banner, Btn, CopyBtn, Dot, PageTop, Segmented, ToggleSwitch } from "../components/Ui";
import {
  depStateInfo,
  fmtCtxShort,
  fmtK,
  fmtNum,
  fmtTokS,
  FONT_MONO,
  FONT_SANS,
  MOTION,
  P,
  RADIUS,
  splitThinking,
  TABULAR,
} from "../theme";

interface ChatMsg {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  spans?: SpanToken[];
  nTokens?: number;
  timings?: Record<string, any>;
  usage?: Record<string, any>;
  origins?: { m: number; d: number; p: number };
  ttftMs?: number;
  error?: string;
}

interface MdSegment {
  kind: "text" | "code";
  lang?: string;
  body: string;
}

function splitCodeBlocks(src: string): MdSegment[] {
  const out: MdSegment[] = [];
  const re = /```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src)) !== null) {
    if (m.index > last) {
      const txt = src.slice(last, m.index).trim();
      if (txt) out.push({ kind: "text", body: txt });
    }
    out.push({ kind: "code", lang: m[1] || "code", body: m[2].replace(/\n$/, "") });
    last = m.index + m[0].length;
  }
  const tail = src.slice(last).trim();
  if (tail) out.push({ kind: "text", body: tail });
  return out;
}

const EXAMPLES = [
  { label: "Write an LRU cache", prompt: "Write a Python LRU cache class with get/put/delete, type hints, and pytest tests." },
  { label: "Why is the sky blue?", prompt: "Explain concisely why the sky is blue and sunsets are red." },
  { label: "Count to 150", prompt: "Count from 1 to 150, separated by commas." },
];

const DEFAULTS = { maxTokens: "1024", temperature: "0.0", effort: "low" as "off" | "low" | "high" };

/** A small labelled field for the settings popover. */
function Field(props: { label: string; hint?: string; children?: any }) {
  return (
    <View style={{ gap: 6 }}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "baseline" }}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>{props.label}</Text>
        <If when={Boolean(props.hint)}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-4"] }}>{props.hint ?? ""}</Text>
        </If>
      </View>
      {props.children}
    </View>
  );
}

export function PlaygroundView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  sessions: () => SessionsResp | null;
  initialDeployment?: string;
  initialSessionId?: string;
  onRefresh: () => void;
}) {
  const deployments = computed(() => props.ov()?.deployments ?? []);
  const servingNames = computed(() => props.ov()?.serving ?? []);

  const selectedDep = signal(props.initialDeployment || "");
  const activeDepName = computed(() => {
    const cur = selectedDep();
    const list = deployments();
    if (cur && list.some((d) => d.name === cur)) return cur;
    return servingNames()[0] || list[0]?.name || "";
  });
  const activeDep = computed(() => deployments().find((d) => d.name === activeDepName()) ?? null);
  const depSt = computed(() => depStateInfo(activeDep()));

  // One conversation per deployment; "New chat" starts over (cached server sessions live on the Sessions page).
  const initialChats: Record<string, { sessionId?: string; messages: ChatMsg[] }> =
    props.initialDeployment && props.initialSessionId
      ? { [props.initialDeployment]: { sessionId: props.initialSessionId, messages: [] } }
      : {};
  const chats = signal<Record<string, { sessionId?: string; messages: ChatMsg[] }>>(initialChats);
  const messages = computed<ChatMsg[]>(() => chats()[activeDepName()]?.messages ?? []);
  const activeSessionId = computed(() => chats()[activeDepName()]?.sessionId || "");
  const msgSeq = signal(1);

  const inputText = signal("");
  const generating = signal(false);
  const streamErr = signal("");
  const pickerOpen = signal(false);
  const settingsOpen = signal(false);
  const modeSwitching = signal(false);

  // Settings
  const maxTokens = signal(DEFAULTS.maxTokens);
  const temperature = signal(DEFAULTS.temperature);
  const systemPrompt = signal("");
  const reasoningEffort = signal<"off" | "low" | "high">(DEFAULTS.effort);
  const showDraftHighlight = signal(true);
  const openThinkIds = signal<Record<string, boolean>>({});

  const isM5 = computed(() => activeDep()?.engine === "m5");
  const isMlx = computed(() => activeDep()?.engine === "mlx" || activeDep()?.engine === "mlx-cluster");
  const currentMlxMode = computed(() => activeDep()?.status.mode || "auto");
  const hasContinuousBatching = computed(() => Boolean(activeDep()?.status.engine_features?.continuous_batching));

  async function switchMlxMode(mode: string) {
    const depName = activeDepName();
    if (!depName || modeSwitching() || !depSt().running) return;
    modeSwitching.set(true);
    try {
      await props.api().setDeploymentLive(depName, { mode });
      showToast(`Mode set to ${mode}`);
      props.onRefresh();
    } catch (e: any) {
      showToast(`Could not switch mode: ${e?.message || e}`, "err");
    } finally {
      modeSwitching.set(false);
    }
  }
  const settingsSummary = computed(() => {
    const parts = [`${fmtNum(parseInt(maxTokens(), 10) || 0)} tok`, `temp ${parseFloat(temperature()) || 0}`];
    if (isM5()) parts.push(`reasoning ${reasoningEffort()}`);
    if (systemPrompt().trim()) parts.push("system prompt");
    return parts.join(" · ");
  });
  const settingsChanged = computed(
    () =>
      maxTokens() !== DEFAULTS.maxTokens ||
      temperature() !== DEFAULTS.temperature ||
      reasoningEffort() !== DEFAULTS.effort ||
      Boolean(systemPrompt().trim()),
  );

  let abortCtrl: AbortController | null = null;

  function updateMessages(depName: string, updater: (msgs: ChatMsg[]) => ChatMsg[]) {
    chats.update((m) => ({ ...m, [depName]: { ...(m[depName] ?? { messages: [] }), messages: updater(m[depName]?.messages ?? []) } }));
  }

  function newChat() {
    const name = activeDepName();
    if (!name || generating()) return;
    streamErr.set("");
    chats.update((m) => ({ ...m, [name]: { messages: [] } }));
  }

  function selectDeployment(name: string) {
    pickerOpen.set(false);
    if (name === activeDepName()) return;
    stopGeneration();
    selectedDep.set(name);
    streamErr.set("");
  }

  function stopGeneration() {
    if (abortCtrl) {
      abortCtrl.abort();
      abortCtrl = null;
    }
    generating.set(false);
  }

  async function sendPrompt(overrideText?: string) {
    const text = (overrideText ?? inputText()).trim();
    const depName = activeDepName();
    if (!text || !depName || generating() || !depSt().running) return;
    if (!overrideText) inputText.set("");
    streamErr.set("");
    settingsOpen.set(false);

    const prior = messages();
    const uId = `u_${msgSeq()}`;
    const aId = `a_${msgSeq()}`;
    msgSeq.update((n) => n + 1);

    const historyMsgs = [
      ...(systemPrompt().trim() ? [{ role: "system", content: systemPrompt().trim() }] : []),
      ...prior.filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: text },
    ];
    updateMessages(depName, (prev) => [...prev, { id: uId, role: "user", content: text }, { id: aId, role: "assistant", content: "", spans: [] }]);

    const payload: Record<string, any> = {
      model: depName,
      messages: historyMsgs,
      max_tokens: Math.max(16, parseInt(maxTokens(), 10) || 1024),
      temperature: Math.max(0, Math.min(2, parseFloat(temperature()) || 0)),
    };
    if (isM5()) payload.reasoning_effort = reasoningEffort();

    generating.set(true);
    abortCtrl = new AbortController();
    const startedAt = Date.now();
    let firstAt = 0;
    let tokCount = 0;

    try {
      await props.api().streamChat(
        payload,
        (chunk) => {
          if (chunk.done) return;
          if (chunk.nTokens != null) tokCount = chunk.nTokens;
          else if (chunk.delta || chunk.reasoningDelta) tokCount++;
          if (!firstAt && (chunk.delta || chunk.reasoningDelta)) firstAt = Date.now();
          updateMessages(depName, (prev) =>
            prev.map((m) => {
              if (m.id !== aId) return m;
              return {
                ...m,
                content: m.content + chunk.delta,
                reasoning: (m.reasoning || "") + chunk.reasoningDelta,
                spans: chunk.spans.length > 0 ? [...(m.spans || []), ...chunk.spans] : m.spans,
                nTokens: chunk.nTokens ?? tokCount,
                timings: chunk.timings ?? m.timings,
                usage: chunk.usage ?? m.usage,
                origins: chunk.origins ?? m.origins,
                ttftMs: firstAt ? firstAt - startedAt : m.ttftMs,
              };
            }),
          );
        },
        abortCtrl.signal,
        chats()[depName]?.sessionId,
        (sid) => {
          if (!sid) return;
          chats.update((m) => ({
            ...m,
            [depName]: { ...(m[depName] ?? { messages: [] }), sessionId: sid },
          }));
        },
      );
      props.onRefresh();
    } catch (e: any) {
      if (e?.name !== "AbortError") {
        const msg = String(e?.message || e);
        streamErr.set(msg);
        updateMessages(depName, (prev) => prev.map((m) => (m.id === aId ? { ...m, error: msg } : m)));
      }
    } finally {
      generating.set(false);
      abortCtrl = null;
    }
  }

  const inputStyle = () => ({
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
  });

  const chipStyle = (open: boolean) => ({
    flexDirection: "row" as const,
    alignItems: "center" as const,
    gap: 7,
    height: 30,
    paddingHorizontal: 10,
    borderRadius: RADIUS.md,
    borderWidth: 1,
    borderColor: open ? P()["line-strong"] : P().line,
    backgroundColor: open ? P()["surface-2"] : "transparent",
    transitionProperty: "colors",
    transitionDuration: MOTION.dur_ms,
  });

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        title="Playground"
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <If when={Boolean(activeSessionId())}>
              <Badge label={`Session ${activeSessionId().slice(0, 8)}`} tone="plain" mono={true} />
            </If>
            <If when={isMlx() && depSt().running && hasContinuousBatching()}>
              <Badge
                label={
                  (activeDep()?.status.batching?.active ?? 0) > 1
                    ? `Batching · ${activeDep()!.status.batching!.active} active`
                    : "Continuous Batching"
                }
                tone={(activeDep()?.status.batching?.active ?? 0) > 1 ? "accent" : "plain"}
              />
            </If>
            <If when={isMlx() && depSt().running}>
              <Segmented
                disabled={modeSwitching()}
                value={currentMlxMode()}
                onChange={(v) => switchMlxMode(v)}
                options={[
                  { value: "auto", label: "Auto" },
                  { value: "spec", label: "Draft" },
                  { value: "ngram", label: "N-gram" },
                  { value: "plain", label: "Plain" },
                ]}
              />
            </If>
            <Btn label="New chat" glyph="+" variant="ghost" compact={true} disabled={messages().length === 0 || generating()} onPress={newChat} />
          </View>
        }
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ paddingHorizontal: 24, paddingTop: 8, paddingBottom: 24, gap: 20, maxWidth: 780, width: "100%", alignSelf: "center" }}>
          <If when={Boolean(streamErr())}>
            <Banner tone="err" text={streamErr()} />
          </If>

          <If
            when={messages().length > 0}
            else={
              <View style={{ paddingTop: 72, gap: 18, alignItems: "center" }}>
                <View style={{ gap: 6, alignItems: "center" }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 22, fontWeight: 600, letterSpacing: -0.5, color: P().fg }}>
                    {activeDep() ? (depSt().running ? `Chat with ${activeDepName()}` : `${activeDepName()} is stopped`) : "No deployments yet"}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-3"], textAlign: "center" }}>
                    {activeDep()
                      ? depSt().running
                        ? `${activeDep()!.model_label || activeDep()!.model} · ${activeDep()!.engine_label || activeDep()!.engine}`
                        : "Start it to send messages, or pick another deployment below."
                      : "Create a deployment first, then come back to chat with it."}
                  </Text>
                </View>
                <If
                  when={depSt().running}
                  else={
                    <If when={Boolean(activeDep()) && Boolean(activeDep()?.installed)}>
                      <Btn
                        label={`Start ${activeDepName()}`}
                        glyph="▸"
                        variant="primary"
                        onPress={() => startDeploymentAction(props.api(), activeDepName(), false, props.onRefresh)}
                      />
                    </If>
                  }
                >
                  <View style={{ flexDirection: "row", flexWrap: "wrap", justifyContent: "center", gap: 8 }}>
                    <Each of={EXAMPLES} key={(e) => e.label}>
                      {(ex) => <Btn label={ex().label} variant="secondary" compact={true} disabled={generating()} onPress={() => sendPrompt(ex().prompt)} />}
                    </Each>
                  </View>
                </If>
              </View>
            }
          >
            <Each of={messages()} key={(m) => m.id}>
              {(m) => {
                const isUser = () => m().role === "user";
                const split = () => splitThinking(m().content || "");
                const reasoning = () => m().reasoning || split().thinking;
                const answerText = () => (m().reasoning ? m().content : split().answer);
                const thinkOpen = () => Boolean(openThinkIds()[m().id]);
                const hasSpans = () => Boolean(showDraftHighlight() && m().spans && m().spans!.length > 0 && !isUser());
                const replyTokS = () => m().timings?.predicted_per_second ?? null;
                const replyDrafting = () => m().timings?.drafting ?? null;
                const replyTpp = () => replyDrafting()?.tokens_per_pass ?? m().timings?.tokens_per_pass ?? null;
                const replyToks = () => m().usage?.completion_tokens ?? m().nTokens ?? 0;
                const replyAcceptPct = () => {
                  const r = replyDrafting()?.accept_rate ?? replyDrafting()?.drafts_kept;
                  if (r == null) return null;
                  return Math.round(r <= 1 ? r * 100 : r);
                };
                const draftedPct = () => {
                  const o = m().origins;
                  const tot = o ? o.m + o.d + o.p : 0;
                  return tot > 0 ? Math.round((100 * o!.d) / tot) : null;
                };
                const isStreaming = () => generating() && !isUser() && m().id === messages()[messages().length - 1]?.id;
                const meta = () => {
                  const dr = replyDrafting();
                  const batchMode = m().timings?.mode === "batch";
                  const batchSz = m().timings?.batch_size;
                  return [
                    m().ttftMs != null ? `${m().ttftMs! >= 1000 ? `${(m().ttftMs! / 1000).toFixed(2)} s` : `${fmtNum(m().ttftMs!)} ms`} to first token` : "",
                    replyTokS() != null ? `${fmtTokS(replyTokS())} tok/s` : "",
                    replyToks() > 0 ? `${fmtNum(replyToks())} tokens` : "",
                    batchMode ? `batch${batchSz ? ` ×${batchSz}` : ""}` : "",
                    dr?.mode ? `mode ${dr.mode}` : "",
                    replyTpp() != null ? `${fmtNum(replyTpp(), 2)} tok/pass` : "",
                    replyAcceptPct() != null ? `${replyAcceptPct()}% accept` : draftedPct() != null ? `${draftedPct()}% drafted` : "",
                    dr?.draft_accepted ? `${fmtNum(dr.draft_accepted)} draft` : "",
                    dr?.ngram_accepted || dr?.ngram_hits ? `${fmtNum(dr.ngram_accepted ?? 0)}/${fmtNum(dr.ngram_hits ?? 0)} n-gram` : "",
                    dr?.zero_replay_commits ? `${fmtNum(dr.zero_replay_commits)} zero-replay` : "",
                  ]
                    .filter(Boolean)
                    .join("  ·  ");
                };

                return (
                  <View style={{ alignSelf: isUser() ? "flex-end" : "stretch", maxWidth: isUser() ? "80%" : "100%", gap: 8 }}>
                    <If when={isUser()}>
                      <View
                        style={{
                          paddingHorizontal: 14,
                          paddingVertical: 10,
                          borderRadius: RADIUS.lg,
                          backgroundColor: P()["surface-2"],
                          borderWidth: 1,
                          borderColor: P().line,
                        }}
                      >
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, color: P().fg, lineHeight: 20, userSelect: "text" }}>{m().content}</Text>
                      </View>
                    </If>

                    <If when={!isUser()}>
                      <View style={{ gap: 10 }}>
                        {/* Collapsible reasoning */}
                        <If when={Boolean(reasoning())}>
                          <View style={{ borderRadius: RADIUS.md, borderWidth: 1, borderColor: P().line, backgroundColor: P().surface, overflow: "hidden" }}>
                            <Button
                              onPress={() => openThinkIds.update((prev) => ({ ...prev, [m().id]: !prev[m().id] }))}
                              hoverStyle={{ backgroundColor: P()["surface-2"] }}
                              style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingHorizontal: 12, height: 32 }}
                            >
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>{split().inThink ? "Thinking…" : "Reasoning"}</Text>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-3"] }}>{thinkOpen() ? "Hide ▴" : "Show ▾"}</Text>
                            </Button>
                            <If when={thinkOpen()}>
                              <View style={{ paddingHorizontal: 12, paddingBottom: 10, borderTopWidth: 1, borderColor: P().line, paddingTop: 8 }}>
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"], lineHeight: 19, userSelect: "text" }}>{reasoning()}</Text>
                              </View>
                            </If>
                          </View>
                        </If>

                        {/* Answer: drafted-token highlight, or plain text with code blocks */}
                        <If when={hasSpans()}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, color: P().fg, lineHeight: 21, userSelect: "text" }}>
                            <Each of={m().spans ?? []} key={(_, idx) => String(idx)}>
                              {(sp) => (
                                <Text
                                  style={{
                                    backgroundColor: sp().origin === "d" ? P()["draft-bg"] : sp().origin === "p" ? P()["ok-soft"] : "transparent",
                                    color: sp().origin === "d" ? P()["draft-fg"] : P().fg,
                                  }}
                                >
                                  {sp().text}
                                </Text>
                              )}
                            </Each>
                          </Text>
                        </If>
                        <If when={!hasSpans() && Boolean(answerText())}>
                          <View style={{ gap: 10 }}>
                            <Each of={splitCodeBlocks(answerText())} key={(_, idx) => String(idx)}>
                              {(seg) => (
                                <If
                                  when={seg().kind === "code"}
                                  else={
                                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, color: P().fg, lineHeight: 21, userSelect: "text" }}>{seg().body}</Text>
                                  }
                                >
                                  <View style={{ borderRadius: RADIUS.md, borderWidth: 1, borderColor: P().line, backgroundColor: P().input, overflow: "hidden" }}>
                                    <View
                                      style={{
                                        flexDirection: "row",
                                        justifyContent: "space-between",
                                        alignItems: "center",
                                        paddingHorizontal: 10,
                                        height: 30,
                                        borderBottomWidth: 1,
                                        borderColor: P().line,
                                        backgroundColor: P().surface,
                                      }}
                                    >
                                      <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"] }}>{seg().lang || "code"}</Text>
                                      <CopyBtn text={() => seg().body} label="Copy" compact={true} onCopied={() => showToast("Copied code")} />
                                    </View>
                                    <View style={{ padding: 12 }}>
                                      <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg, lineHeight: 18, userSelect: "text" }}>{seg().body}</Text>
                                    </View>
                                  </View>
                                </If>
                              )}
                            </Each>
                          </View>
                        </If>
                        <If when={isStreaming() && !answerText() && !reasoning()}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-3"] }}>Reading the prompt…</Text>
                        </If>
                        <If when={Boolean(m().error)}>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P().err }}>{m().error ?? ""}</Text>
                        </If>

                        {/* One quiet stats line per reply */}
                        <If when={!isStreaming() && Boolean(meta())}>
                          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR }}>{meta()}</Text>
                            <View style={{ flex: 1 }} />
                            <CopyBtn text={() => answerText()} compact={true} title="Copy reply" onCopied={() => showToast("Copied reply")} />
                          </View>
                        </If>
                      </View>
                    </If>
                  </View>
                );
              }}
            </Each>
          </If>
        </View>
      </Scroll>

      {/* Composer: deployment, settings and message in one place */}
      <View style={{ paddingHorizontal: 24, paddingBottom: 16, paddingTop: 4 }}>
        <View
          style={{
            maxWidth: 780,
            width: "100%",
            alignSelf: "center",
            borderRadius: RADIUS.lg + 2,
            backgroundColor: P().surface,
            borderWidth: 1,
            borderColor: P()["line-strong"],
            boxShadow: P()["shadow-card"],
            paddingTop: 6,
            paddingHorizontal: 8,
            paddingBottom: 8,
            gap: 4,
          }}
        >
          <Input
            value={inputText()}
            onChange={(e) => inputText.set(e.value)}
            onSubmit={() => sendPrompt()}
            multiline={true}
            submitBehavior="submit"
            placeholder={depSt().running ? `Message ${activeDepName()}…` : activeDep() ? `Start ${activeDepName()} to send messages` : "No deployment to chat with"}
            style={{
              minHeight: 44,
              maxHeight: 180,
              paddingHorizontal: 8,
              paddingVertical: 8,
              color: P().fg,
              placeholderColor: P()["fg-3"],
              fontFamily: FONT_SANS,
              fontSize: 14,
              backgroundColor: "transparent",
              borderWidth: 0,
            }}
          />

          <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
            {/* Deployment picker */}
            <Popover
              open={pickerOpen()}
              onOpenChange={(e) => pickerOpen.set(e.open)}
              placement="top"
              align="start"
              offset={8}
              popupStyle={{
                width: 320,
                padding: 6,
                borderRadius: RADIUS.lg,
                backgroundColor: P().surface,
                borderWidth: 1,
                borderColor: P()["line-strong"],
                boxShadow: P()["shadow-pop"],
              }}
              trigger={
                <Button accessibilityLabel="Choose deployment" hoverStyle={{ backgroundColor: P()["surface-2"] }} style={chipStyle(pickerOpen())}>
                  <Dot kind={depSt().dot} size={7} />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>{activeDepName() || "No deployment"}</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 9, color: P()["fg-3"] }}>▼</Text>
                </Button>
              }
            >
              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"], paddingHorizontal: 10, paddingTop: 6, paddingBottom: 6 }}>
                Deployments
              </Text>
              <Each of={deployments()} key={(d) => d.name}>
                {(d) => {
                  const st = () => depStateInfo(d());
                  const on = () => d().name === activeDepName();
                  return (
                    <Button
                      onPress={() => selectDeployment(d().name)}
                      hoverStyle={{ backgroundColor: P()["surface-2"] }}
                      style={{
                        flexDirection: "row",
                        alignItems: "center",
                        gap: 10,
                        paddingHorizontal: 10,
                        paddingVertical: 8,
                        borderRadius: RADIUS.md,
                        backgroundColor: on() ? P()["surface-2"] : "transparent",
                      }}
                    >
                      <Dot kind={st().dot} size={7} />
                      <View style={{ flex: 1, minWidth: 0, gap: 1 }}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg, numberOfLines: 1 }}>{d().name}</Text>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1 }}>
                          {d().model_label || d().model}
                        </Text>
                      </View>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: st().running ? P()["fg-2"] : P()["fg-4"] }}>
                        {on() ? "✓" : st().label}
                      </Text>
                    </Button>
                  );
                }}
              </Each>
            </Popover>

            {/* Settings */}
            <Popover
              open={settingsOpen()}
              onOpenChange={(e) => settingsOpen.set(e.open)}
              placement="top"
              align="start"
              offset={8}
              popupStyle={{
                width: 340,
                padding: 16,
                gap: 14,
                borderRadius: RADIUS.lg,
                backgroundColor: P().surface,
                borderWidth: 1,
                borderColor: P()["line-strong"],
                boxShadow: P()["shadow-pop"],
              }}
              trigger={
                <Button accessibilityLabel="Chat settings" hoverStyle={{ backgroundColor: P()["surface-2"] }} style={chipStyle(settingsOpen())}>
                  <Image src={settingsIcon} style={{ width: 14, height: 14, tintColor: settingsChanged() ? P().accent : P()["fg-3"] }} />
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], numberOfLines: 1, fontVariant: TABULAR }}>{settingsSummary()}</Text>
                </Button>
              }
            >
              <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>Settings</Text>
                <If when={settingsChanged()}>
                  <Btn
                    label="Reset"
                    variant="ghost"
                    compact={true}
                    onPress={() => {
                      maxTokens.set(DEFAULTS.maxTokens);
                      temperature.set(DEFAULTS.temperature);
                      reasoningEffort.set(DEFAULTS.effort);
                      systemPrompt.set("");
                    }}
                  />
                </If>
              </View>
              <View style={{ flexDirection: "row", gap: 12 }}>
                <View style={{ flex: 1 }}>
                  <Field label="Max tokens">
                    <Input value={maxTokens()} onChange={(e) => maxTokens.set(e.value)} style={inputStyle()} />
                  </Field>
                </View>
                <View style={{ flex: 1 }}>
                  <Field label="Temperature" hint="0–2">
                    <Input value={temperature()} onChange={(e) => temperature.set(e.value)} style={inputStyle()} />
                  </Field>
                </View>
              </View>
              <If when={isM5()}>
                <Field label="Reasoning effort">
                  <Segmented
                    value={reasoningEffort()}
                    onChange={(v) => reasoningEffort.set(v as "off" | "low" | "high")}
                    options={[
                      { value: "off", label: "Off" },
                      { value: "low", label: "Low" },
                      { value: "high", label: "High" },
                    ]}
                  />
                </Field>
              </If>
              <If when={isMlx() && depSt().running}>
                <Field label="MLX speed mode" hint="Applies live">
                  <Segmented
                    disabled={modeSwitching()}
                    value={currentMlxMode()}
                    onChange={(v) => switchMlxMode(v)}
                    options={[
                      { value: "auto", label: "Auto" },
                      { value: "spec", label: "Draft" },
                      { value: "ngram", label: "N-gram" },
                      { value: "plain", label: "Plain" },
                    ]}
                  />
                </Field>
              </If>
              <Field label="System prompt" hint="Optional">
                <Input
                  value={systemPrompt()}
                  onChange={(e) => systemPrompt.set(e.value)}
                  multiline={true}
                  placeholder="You are a helpful assistant…"
                  style={{ ...inputStyle(), height: undefined, minHeight: 80, paddingVertical: 8, fontFamily: FONT_SANS, fontSize: 12.5, placeholderColor: P()["fg-4"] }}
                />
              </Field>
              <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingTop: 4, borderTopWidth: 1, borderColor: P().line }}>
                <View style={{ gap: 2, paddingTop: 10 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-2"] }}>Highlight drafted tokens</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-4"] }}>Shows which words speculative drafting produced</Text>
                </View>
                <View style={{ paddingTop: 10 }}>
                  <ToggleSwitch checked={showDraftHighlight()} onChange={(v) => showDraftHighlight.set(v)} />
                </View>
              </View>
            </Popover>

            <View style={{ flex: 1 }} />

            <If when={depSt().running && Boolean(activeDep()?.status.ctx)}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-4"], fontVariant: TABULAR, marginRight: 4 }}>
                {`${fmtK(activeDep()?.status.position ?? 0)} / ${fmtCtxShort(activeDep()?.status.ctx ?? 0)} context`}
              </Text>
            </If>
            <If
              when={generating()}
              else={<Btn label="Send" variant="primary" compact={true} disabled={!depSt().running || !inputText().trim()} onPress={() => sendPrompt()} />}
            >
              <Btn label="Stop" variant="secondary" compact={true} glyph="■" onPress={stopGeneration} />
            </If>
          </View>
        </View>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-4"], textAlign: "center", paddingTop: 8 }}>
          Enter to send · Shift+Enter for a new line
        </Text>
      </View>
    </View>
  );
}
