import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { Area, Grid, Line, Plot } from "nsh/base/plot";
import { ServerHost } from "modelator-native";
import { ApiClient, SpanToken, UiState } from "../api";
import { ActionButton, Pill } from "../components/Ui";
import { C, FONT_MONO, FONT_SANS, fmtTokS, splitThinking } from "../theme";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  spans?: SpanToken[];
  timings?: any;
  usage?: any;
  origins?: { m: number; d: number; p: number };
  model?: string;
  error?: string;
}

const STARTERS = [
  { label: "Explain GPU Matmul", prompt: "Explain why GPUs outperform CPUs on matrix multiplication in 3 crisp paragraphs." },
  { label: "Fast Rust Ring Buffer", prompt: "Write a clean, lock-free single-producer single-consumer ring buffer in Rust with brief explanation." },
  { label: "Math Reasoning", prompt: "A server processes 129 tokens/sec on decode and 2,456 tokens/sec on prefill. How long for a 1,600-token prompt + 512-token reply?" },
  { label: "Short Sci-Fi Flash", prompt: "Write a vivid 150-word sci-fi scene set inside a silent orbital data center." },
];

export function ChatView(props: {
  api: () => ApiClient;
  uiState: () => UiState | null;
  activeModel: () => "qwen4" | "m5";
  onLoadModel: (m?: "qwen4" | "m5") => void;
  onGoModels: () => void;
}) {
  const messages = signal<ChatMessage[]>([]);
  const draftText = signal("");
  const busy = signal(false);
  const showInspector = signal(true);
  const showMtpTokens = signal(true);
  const showThinking = signal(false);
  const maxTokens = signal(512);
  const qwenThinking = signal(false);
  const m5Effort = signal<"low" | "high" | "max">("low");
  const liveTokS = signal<number | null>(null);
  const liveRates = signal<{ i: number; v: number }[]>([]);
  const copiedId = signal("");

  let abortCtrl: AbortController | null = null;

  const isReady = computed(() => props.uiState()?.engine === "ready");
  const isLoading = computed(() => props.uiState()?.engine === "loading");
  const loadedBackend = computed(() => {
    const st = props.uiState();
    if (st?.engine === "ready" || st?.engine === "loading") {
      return st?.status?.backend === "m5" || st?.loaded_model === "m5" ? "m5" : "qwen4";
    }
    return props.activeModel();
  });
  const currentMode = computed(() => props.uiState()?.status?.mode ?? "confidence");
  const lastAssistant = computed(() => {
    const list = messages();
    for (let i = list.length - 1; i >= 0; i--) {
      if (list[i].role === "assistant") return list[i];
    }
    return null;
  });

  async function switchMode(mode: string) {
    if (!isReady()) return;
    try {
      await props.api().setLive({ mode });
    } catch {
      // ignore
    }
  }

  async function sendPrompt(overrideText?: string) {
    const text = (overrideText ?? draftText()).trim();
    if (!text || busy() || !isReady()) return;
    if (!overrideText) draftText.set("");

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", content: text };
    const asstId = `a-${Date.now() + 1}`;
    const asstMsg: ChatMessage = {
      id: asstId,
      role: "assistant",
      content: "",
      spans: [],
      model: props.uiState()?.status?.model || loadedBackend(),
    };
    const history = [...messages(), userMsg];
    messages.set([...history, asstMsg]);
    busy.set(true);
    liveTokS.set(null);
    liveRates.set([]);

    const apiMessages = history.map((m) => ({
      role: m.role,
      content: m.role === "assistant" ? splitThinking(m.content).answer : m.content,
    }));

    const payload: Record<string, any> = {
      model: props.uiState()?.status?.model || (loadedBackend() === "m5" ? "mistral5-nano" : "qwen4-35b-a3b"),
      messages: apiMessages,
      max_tokens: maxTokens(),
    };
    if (loadedBackend() === "m5") {
      payload.reasoning_effort = m5Effort();
    } else {
      payload.chat_template_kwargs = { enable_thinking: qwenThinking() };
    }

    abortCtrl = new AbortController();
    let accText = "";
    let accSpans: SpanToken[] = [];
    let tokCount = 0;
    let firstTokAt = 0;
    const rateSamples: { i: number; v: number }[] = [];

    try {
      await props.api().streamChat(
        payload,
        (chunk) => {
          if (chunk.delta) {
            if (!firstTokAt) firstTokAt = performance.now();
            accText += chunk.delta;
            if (chunk.spans.length > 0) {
              accSpans = [...accSpans, ...chunk.spans];
              tokCount += chunk.spans.length;
            } else {
              tokCount += 1;
            }
            const dt = (performance.now() - firstTokAt) / 1000;
            if (dt > 0.05 && tokCount > 1) {
              const spd = (tokCount - 1) / dt;
              liveTokS.set(spd);
              if (rateSamples.length === 0 || tokCount % 4 === 0) {
                rateSamples.push({ i: rateSamples.length, v: Number(spd.toFixed(1)) });
                if (rateSamples.length > 60) rateSamples.shift();
                liveRates.set([...rateSamples]);
              }
            }
          }
          messages.set(
            messages().map((m) =>
              m.id === asstId
                ? {
                    ...m,
                    content: accText,
                    spans: accSpans,
                    timings: chunk.timings ?? m.timings,
                    usage: chunk.usage ?? m.usage,
                    origins: chunk.origins ?? m.origins,
                  }
                : m,
            ),
          );
          if (chunk.timings?.predicted_per_second) {
            liveTokS.set(chunk.timings.predicted_per_second);
          }
        },
        abortCtrl.signal,
      );
    } catch (err: any) {
      if (err?.name !== "AbortError") {
        messages.set(
          messages().map((m) =>
            m.id === asstId ? { ...m, error: String(err?.message || err) } : m,
          ),
        );
      }
    } finally {
      abortCtrl = null;
      busy.set(false);
    }
  }

  function stopGeneration() {
    abortCtrl?.abort();
  }

  function clearChat() {
    if (busy()) stopGeneration();
    messages.set([]);
    liveTokS.set(null);
    liveRates.set([]);
  }

  return (
    <View style={{ flex: 1, flexDirection: "column", backgroundColor: C.bg }}>
      {/* Top Toolbar */}
      <View
        style={{
          height: 54,
          paddingHorizontal: 20,
          borderBottomWidth: 1,
          borderColor: C.border,
          backgroundColor: C.bgSide,
          flexDirection: "row",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 15, fontWeight: 700, color: C.text }}>
            {() => (loadedBackend() === "m5" ? "Mistral 5 Nano" : "Qwen4-35B-A3B")}
          </Text>
          <Pill
            label={
              isReady()
                ? `${props.uiState()?.status?.position ?? 0} / ${props.uiState()?.status?.ctx ?? 0} ctx`
                : isLoading()
                ? "LOADING WEIGHTS…"
                : "ENGINE STOPPED"
            }
            tone={isReady() ? "mint" : isLoading() ? "amber" : "muted"}
            dot={true}
          />
        </View>

        <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
          {/* Live Drafting Mode Pills */}
          <View
            style={{
              flexDirection: "row",
              backgroundColor: C.bgInput,
              borderRadius: 8,
              borderWidth: 1,
              borderColor: C.border,
              padding: 2,
              gap: 2,
            }}
          >
            <Each
              of={[
                { id: "confidence", label: "Confidence" },
                { id: "draft1", label: "1-Draft" },
                { id: "draft2", label: "2-Draft" },
                { id: "off", label: "Off" },
              ]}
              key={(m) => m.id}
            >
              {(m) => (
                <Button
                  disabled={!isReady()}
                  onPress={() => switchMode(m().id)}
                  style={{
                    paddingHorizontal: 9,
                    paddingVertical: 4,
                    borderRadius: 6,
                    backgroundColor: currentMode() === m().id ? C.mintBg : "transparent",
                  }}
                >
                  <Text
                    style={{
                      fontFamily: FONT_MONO,
                      fontSize: 11,
                      fontWeight: currentMode() === m().id ? 700 : 500,
                      color: currentMode() === m().id ? C.mint : C.textSub,
                    }}
                  >
                    {m().label}
                  </Text>
                </Button>
              )}
            </Each>
          </View>

          <Button
            onPress={() => showMtpTokens.set(!showMtpTokens())}
            style={{
              paddingHorizontal: 9,
              paddingVertical: 5,
              borderRadius: 7,
              backgroundColor: showMtpTokens() ? C.blueBg : C.bgCard2,
              borderWidth: 1,
              borderColor: showMtpTokens() ? C.borderBlue : C.border,
            }}
          >
            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: showMtpTokens() ? C.blue : C.textSub }}>
              MTP Colors
            </Text>
          </Button>

          <Button
            onPress={() => showInspector.set(!showInspector())}
            style={{
              paddingHorizontal: 9,
              paddingVertical: 5,
              borderRadius: 7,
              backgroundColor: showInspector() ? C.bgCard2 : "transparent",
              borderWidth: 1,
              borderColor: C.border,
            }}
          >
            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textSub }}>
              Inspector
            </Text>
          </Button>

          <ActionButton label="New Chat" onPress={clearChat} compact={true} variant="secondary" />
        </View>
      </View>

      {/* Main Split: Messages + Optional Live Inspector */}
      <View style={{ flex: 1, flexDirection: "row" }}>
        {/* Chat Column */}
        <View style={{ flex: 1, flexDirection: "column" }}>
          <Scroll style={{ flex: 1 }} contentStyle={{ padding: 24, gap: 18, flexGrow: 1 }}>
            <If
              when={messages().length === 0}
              else={
                <View style={{ gap: 16 }}>
                  <Each of={messages()} key={(m) => m.id}>
                    {(msg) => {
                      const parsed = () => splitThinking(msg().content);
                      const isUser = () => msg().role === "user";
                      return (
                        <View
                          style={{
                            alignSelf: isUser() ? "flex-end" : "stretch",
                            maxWidth: isUser() ? "76%" : "100%",
                            backgroundColor: isUser() ? C.bgCard2 : C.bgCard,
                            borderRadius: 12,
                            borderWidth: 1,
                            borderColor: isUser() ? C.borderStrong : C.border,
                            padding: 16,
                            gap: 10,
                          }}
                        >
                          <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                            <Text
                              style={{
                                fontFamily: FONT_MONO,
                                fontSize: 11,
                                fontWeight: 700,
                                letterSpacing: 1,
                                color: isUser() ? C.blue : C.mint,
                              }}
                            >
                              {isUser() ? "YOU" : (msg().model || "ASSISTANT").toUpperCase()}
                            </Text>
                            <If when={!isUser() && msg().content.length > 0}>
                              <Button
                                onPress={() => {
                                  ServerHost.copyText(parsed().answer || msg().content);
                                  copiedId.set(msg().id);
                                  setTimeout(() => { if (copiedId() === msg().id) copiedId.set(""); }, 1500);
                                }}
                                style={{ paddingHorizontal: 8, paddingVertical: 2, borderRadius: 5, backgroundColor: C.bgCard2 }}
                              >
                                <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: copiedId() === msg().id ? C.mint : C.textSub }}>
                                  {copiedId() === msg().id ? "Copied" : "Copy"}
                                </Text>
                              </Button>
                            </If>
                          </View>

                          {/* Collapsible Reasoning Block */}
                          <If when={!isUser() && parsed().thinking.length > 0}>
                            <View
                              style={{
                                backgroundColor: C.bgInput,
                                borderRadius: 8,
                                borderWidth: 1,
                                borderColor: C.border,
                                padding: 10,
                                gap: 6,
                              }}
                            >
                              <Button
                                onPress={() => showThinking.set(!showThinking())}
                                style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}
                              >
                                <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.purple }}>
                                  {parsed().inThink ? "THINKING…" : `REASONING (${parsed().thinking.length} chars)`}
                                </Text>
                                <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textMuted }}>
                                  {showThinking() ? "Hide" : "Show"}
                                </Text>
                              </Button>
                              <If when={showThinking() || parsed().inThink}>
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: C.textSub, lineHeight: 19 }}>
                                  {parsed().thinking}
                                </Text>
                              </If>
                            </View>
                          </If>

                          {/* Message Body (with optional MTP token draft coloring!) */}
                          <If
                            when={!isUser() && showMtpTokens() && (msg().spans?.length ?? 0) > 0 && parsed().thinking.length === 0}
                            else={
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 14.5, color: C.text, lineHeight: 22, userSelect: "text" }}>
                                {isUser() ? msg().content : (parsed().answer || (busy() ? "…" : ""))}
                              </Text>
                            }
                          >
                            <View style={{ flexDirection: "row", flexWrap: "wrap", alignItems: "baseline" }}>
                              <Each of={msg().spans ?? []} key="index">
                                {(sp) => (
                                  <Text
                                    style={{
                                      fontFamily: FONT_SANS,
                                      fontSize: 14.5,
                                      lineHeight: 22,
                                      color: sp().origin === "d" ? C.blue : C.text,
                                    }}
                                  >
                                    {sp().text}
                                  </Text>
                                )}
                              </Each>
                            </View>
                          </If>

                          <If when={msg().error}>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: C.red }}>
                              Error: {msg().error ?? ""}
                            </Text>
                          </If>

                          {/* Per-Reply Telemetry Footer */}
                          <If when={!isUser() && msg().timings}>
                            <View
                              style={{
                                flexDirection: "row",
                                flexWrap: "wrap",
                                gap: 14,
                                paddingTop: 8,
                                borderTopWidth: 1,
                                borderColor: C.border,
                              }}
                            >
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, fontWeight: 700, color: C.mint }}>
                                {`${fmtTokS(msg().timings?.predicted_per_second)} tok/s decode`}
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.blue }}>
                                {`${fmtTokS(msg().timings?.prompt_per_second)} tok/s prompt`}
                              </Text>
                              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub }}>
                                {`${msg().usage?.completion_tokens ?? 0} tok`}
                              </Text>
                              <If when={msg().timings?.drafting?.tokens_per_pass}>
                                <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.purple }}>
                                  {`${Number(msg().timings?.drafting?.tokens_per_pass ?? 0).toFixed(2)} tok/pass (${Math.round((msg().timings?.drafting?.accept_rate ?? 0) * 100)}% kept)`}
                                </Text>
                              </If>
                            </View>
                          </If>
                        </View>
                      );
                    }}
                  </Each>
                </View>
              }
            >
              {/* Clean Empty State */}
              <View style={{ flex: 1, justifyContent: "center", alignItems: "center", gap: 22, paddingVertical: 20 }}>
                <View style={{ alignItems: "center", gap: 8 }}>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 12, letterSpacing: 2, color: C.mint }}>
                    MODELATOR LOCAL INFERENCE
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 28, fontWeight: 700, color: C.text }}>
                    {() => (props.activeModel() === "m5" ? "Mistral 5 Nano · 95B-A7B" : "Qwen4-35B-A3B")}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 14, color: C.textSub }}>
                    {() =>
                      props.activeModel() === "m5"
                        ? "129 tok/s decode · 2,456 tok/s prefill · Original MXFP4/MXFP8/12.25-bit BF16"
                        : "209–254 tok/s decode · Vision + 32K–100K ctx · OpenAI Chat & Responses API"
                    }
                  </Text>
                </View>

                <If when={!isReady() && !isLoading()}>
                  <View style={{ flexDirection: "row", gap: 10 }}>
                    <ActionButton
                      label={`Load ${props.activeModel() === "m5" ? "Mistral 5 Nano" : "Qwen4-35B-A3B"}`}
                      variant="primary"
                      onPress={() => props.onLoadModel(props.activeModel())}
                    />
                    <ActionButton label="Manage Models & Downloads" variant="secondary" onPress={props.onGoModels} />
                  </View>
                </If>

                <If when={isLoading()}>
                  <Pill label="Loading model weights onto RTX 5070 Ti + RTX 3070 + RAM…" tone="amber" dot={true} />
                </If>

                <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10, maxWidth: 680, justifyContent: "center" }}>
                  <Each of={STARTERS} key={(s) => s.label}>
                    {(s) => (
                      <Button
                        disabled={!isReady()}
                        onPress={() => sendPrompt(s().prompt)}
                        style={{
                          width: 320,
                          padding: 13,
                          borderRadius: 10,
                          backgroundColor: C.bgCard,
                          borderWidth: 1,
                          borderColor: C.border,
                          opacity: isReady() ? 1 : 0.45,
                          gap: 4,
                        }}
                      >
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: C.text }}>
                          {s().label}
                        </Text>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: C.textMuted, numberOfLines: 2 }}>
                          {s().prompt}
                        </Text>
                      </Button>
                    )}
                  </Each>
                </View>
              </View>
            </If>
          </Scroll>

          {/* Bottom Composer */}
          <View
            style={{
              paddingHorizontal: 20,
              paddingVertical: 14,
              borderTopWidth: 1,
              borderColor: C.border,
              backgroundColor: C.bgSide,
              gap: 10,
            }}
          >
            <View style={{ flexDirection: "row", gap: 10, alignItems: "flex-end" }}>
              <Input
                value={draftText()}
                placeholder={isReady() ? "Ask anything… (Enter to send, Shift+Enter for newline)" : "Load a model in the sidebar to start chatting…"}
                multiline={true}
                submitBehavior="submit"
                onChange={(e) => draftText.set(e.value)}
                onSubmit={() => sendPrompt()}
                style={{
                  flex: 1,
                  minHeight: 46,
                  maxHeight: 140,
                  paddingHorizontal: 14,
                  paddingVertical: 11,
                  borderRadius: 10,
                  backgroundColor: C.bgInput,
                  borderWidth: 1,
                  borderColor: C.borderStrong,
                  color: C.text,
                  fontFamily: FONT_SANS,
                  fontSize: 14,
                }}
              />
              <If
                when={busy()}
                else={
                  <ActionButton
                    label="Send"
                    variant="primary"
                    disabled={!isReady() || draftText().trim().length === 0}
                    onPress={() => sendPrompt()}
                  />
                }
              >
                <ActionButton label="Stop" variant="danger" onPress={stopGeneration} />
              </If>
            </View>

            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
                <If
                  when={loadedBackend() === "m5"}
                  else={
                    <Button
                      onPress={() => qwenThinking.set(!qwenThinking())}
                      style={{
                        paddingHorizontal: 8,
                        paddingVertical: 3,
                        borderRadius: 6,
                        backgroundColor: qwenThinking() ? C.purpleBg : C.bgCard2,
                        borderWidth: 1,
                        borderColor: qwenThinking() ? "rgba(183,139,250,0.4)" : C.border,
                      }}
                    >
                      <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: qwenThinking() ? C.purple : C.textSub }}>
                        {`Thinking: ${qwenThinking() ? "ON" : "OFF"}`}
                      </Text>
                    </Button>
                  }
                >
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 4 }}>
                    <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textMuted }}>Effort:</Text>
                    <Each of={["low", "high", "max"] as const} key={(e) => e}>
                      {(ef) => (
                        <Button
                          onPress={() => m5Effort.set(ef())}
                          style={{
                            paddingHorizontal: 7,
                            paddingVertical: 2,
                            borderRadius: 5,
                            backgroundColor: m5Effort() === ef() ? C.purpleBg : C.bgCard2,
                          }}
                        >
                          <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: m5Effort() === ef() ? C.purple : C.textSub }}>
                            {ef()}
                          </Text>
                        </Button>
                      )}
                    </Each>
                  </View>
                </If>

                <View style={{ flexDirection: "row", alignItems: "center", gap: 4 }}>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textMuted }}>Max tokens:</Text>
                  <Each of={[256, 512, 1024, 2048]} key={(n) => n}>
                    {(n) => (
                      <Button
                        onPress={() => maxTokens.set(n())}
                        style={{
                          paddingHorizontal: 7,
                          paddingVertical: 2,
                          borderRadius: 5,
                          backgroundColor: maxTokens() === n() ? C.mintBg : C.bgCard2,
                        }}
                      >
                        <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: maxTokens() === n() ? C.mint : C.textSub }}>
                          {String(n())}
                        </Text>
                      </Button>
                    )}
                  </Each>
                </View>
              </View>

              <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: C.textMuted }}>
                Blue tokens = accepted MTP speculative drafts (bit-identical)
              </Text>
            </View>
          </View>
        </View>

        {/* Right Live Run Inspector */}
        <If when={showInspector()}>
          <View
            style={{
              width: 280,
              borderLeftWidth: 1,
              borderColor: C.border,
              backgroundColor: C.bgSide,
              padding: 16,
              gap: 16,
            }}
          >
            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, letterSpacing: 1.4, color: C.textMuted }}>
              LIVE TELEMETRY
            </Text>

            <View style={{ backgroundColor: C.bgCard, borderRadius: 10, borderWidth: 1, borderColor: C.border, padding: 14, gap: 4 }}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, letterSpacing: 1.2, color: C.textSub }}>
                GENERATION SPEED
              </Text>
              <View style={{ flexDirection: "row", alignItems: "baseline", gap: 6 }}>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 38, fontWeight: 800, color: C.mint }}>
                  {fmtTokS(liveTokS() ?? lastAssistant()?.timings?.predicted_per_second ?? props.uiState()?.status?.last?.predicted_per_second)}
                </Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 13, color: C.textSub }}>tok/s</Text>
              </View>
              <If when={liveRates().length >= 2}>
                <View style={{ height: 68, marginTop: 6 }}>
                  <Plot data={liveRates()} x="i" y="v" style={{ width: "100%", height: 68 }}>
                    <Grid />
                    <Area y1="v" style={{ fill: "rgba(69, 227, 192, 0.14)" }} />
                    <Line y="v" style={{ stroke: C.mint, strokeWidth: 2 }} />
                  </Plot>
                </View>
              </If>
            </View>

            <View style={{ backgroundColor: C.bgCard, borderRadius: 10, borderWidth: 1, borderColor: C.border, padding: 14, gap: 10 }}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, letterSpacing: 1.2, color: C.textSub }}>
                LAST VERIFY RUN
              </Text>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: C.textSub }}>Prompt speed</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 12.5, fontWeight: 700, color: C.blue }}>
                  {`${fmtTokS(lastAssistant()?.timings?.prompt_per_second ?? props.uiState()?.status?.last?.prompt_per_second)} tok/s`}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: C.textSub }}>Tokens / pass</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 12.5, fontWeight: 700, color: C.purple }}>
                  {(() => {
                    const v = lastAssistant()?.timings?.drafting?.tokens_per_pass ?? props.uiState()?.status?.last?.drafting?.tokens_per_pass;
                    return v ? Number(v).toFixed(2) : "—";
                  })()}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: C.textSub }}>Drafts accepted</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 12.5, fontWeight: 700, color: C.mint }}>
                  {(() => {
                    const d = lastAssistant()?.timings?.drafting ?? props.uiState()?.status?.last?.drafting;
                    if (!d) return "—";
                    if (d.proposed) return `${d.accepted}/${d.proposed} (${Math.round((d.accept_rate ?? 0) * 100)}%)`;
                    if (d.drafts_kept != null) return `${Math.round(Number(d.drafts_kept) * 100)}% kept`;
                    return "—";
                  })()}
                </Text>
              </View>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: C.textSub }}>Drafting mode</Text>
                <Text style={{ fontFamily: FONT_MONO, fontSize: 12.5, color: C.text }}>
                  {currentMode()}
                </Text>
              </View>
            </View>

            <View style={{ backgroundColor: C.bgCard, borderRadius: 10, borderWidth: 1, borderColor: C.border, padding: 14, gap: 6 }}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, letterSpacing: 1.2, color: C.textSub }}>
                EXACTNESS GUARANTEE
              </Text>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.green, lineHeight: 17 }}>
                Speculative MTP decoding is bit-identical to plain 1-token decoding on every logit vector.
              </Text>
            </View>
          </View>
        </If>
      </View>
    </View>
  );
}
