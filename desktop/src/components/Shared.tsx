import { signal, Text, View } from "nsh";
import { Button } from "nsh/base";
import { Line, Plot } from "nsh/base/plot";
import { ApiClient, ApiError, DeploymentSummary, FitResp, OverviewResp, SchemaResp } from "../api";
import {
  depColor,
  depStateInfo,
  firstLine,
  fmtDuration,
  fmtGbNum,
  fmtNum,
  FONT_MONO,
  FONT_SANS,
  gpuShortChip,
  MOTION,
  P,
  RADIUS,
  TABULAR,
} from "../theme";
import { Badge, Btn, Dot, IconBtn } from "./Ui";

export interface ToastMsg {
  text: string;
  tone: "ok" | "err";
}

export const toastState = signal<ToastMsg | null>(null);
let toastTimer: ReturnType<typeof setTimeout> | null = null;

export function showToast(text: string, tone: "ok" | "err" = "ok") {
  toastState.set({ text, tone });
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastState.set(null), tone === "err" ? 4500 : 1800);
}

// Client-side tok/s sparkline history per deployment
const tpsHistMap = new Map<string, number[]>();
export const tpsTick = signal(0);

// Combined decode tok/s across deployments, one sample per poll (zeros included) for the Overview's live chart.
const TOTAL_HIST_LEN = 40;
const totalTpsHist: number[] = [];
// The same, per deployment (the Overview's deployment filter).
const liveDepHist = new Map<string, number[]>();

export function recordTpsHistory(ov: OverviewResp | null) {
  if (!ov) return;
  let changed = false;
  let total = 0;
  for (const d of ov.deployments || []) {
    const v = d.status.state === "ready" && d.status.activity === "generating" ? d.status.decode_tps ?? 0 : 0;
    total += v;
    const arr = liveDepHist.get(d.name) ?? [];
    arr.push(v);
    if (arr.length > TOTAL_HIST_LEN) arr.shift();
    liveDepHist.set(d.name, arr);
  }
  totalTpsHist.push(total);
  if (totalTpsHist.length > TOTAL_HIST_LEN) totalTpsHist.shift();
  changed = true;
  for (const d of ov.deployments || []) {
    const st = d.status;
    if (st.state !== "ready" || !st.decode_tps) continue;
    const arr = tpsHistMap.get(d.name) ?? [];
    if (arr.length === 0 || st.activity === "generating" || Math.abs(arr[arr.length - 1] - st.decode_tps) > 1e-6) {
      arr.push(st.decode_tps);
      if (arr.length > 40) arr.shift();
      tpsHistMap.set(d.name, arr);
      changed = true;
    }
  }
  if (changed) tpsTick.update((n) => n + 1);
}

export function getTpsHistory(name: string): number[] {
  tpsTick();
  return tpsHistMap.get(name) ?? [];
}

/** Combined (or one deployment's) decode tok/s, oldest first, zero-padded to a full chart width. */
export function getTotalTpsHistory(deployment?: string): number[] {
  tpsTick();
  const src = deployment ? liveDepHist.get(deployment) ?? [] : totalTpsHist;
  const pad = Math.max(0, TOTAL_HIST_LEN - src.length);
  return [...new Array(pad).fill(0), ...src];
}

export function Sparkline(props: { values: number[]; color: string; width?: number; height?: number }) {
  const w = props.width ?? 52;
  const h = props.height ?? 18;
  const data = () => {
    const vals = (props.values || []).filter((v) => Number.isFinite(v));
    if (vals.length === 0) return [{ i: 0, v: 0 }, { i: 1, v: 0 }];
    if (vals.length === 1) return [{ i: 0, v: vals[0] }, { i: 1, v: vals[0] }];
    return vals.map((v, i) => ({ i, v }));
  };
  const yMax = () => {
    const vals = (props.values || []).filter((v) => Number.isFinite(v));
    const mx = vals.length ? Math.max(...vals) : 1;
    return mx <= 0 ? 1 : mx * 1.15;
  };
  return (
    <View style={{ width: w, height: h, flexShrink: 0 }}>
      <Plot
        data={data()}
        x="i"
        y="v"
        xScale={{ type: "linear", domain: [0, Math.max(1, data().length - 1)] }}
        yScale={{ type: "linear", domain: [0, yMax()] }}
        style={{ width: w, height: h }}
      >
        <Line style={{ stroke: props.color, strokeWidth: 1.5 }} curve="natural" />
      </Plot>
    </View>
  );
}

export function presetLabelOf(d: DeploymentSummary, schema: SchemaResp | null): string {
  if (d.preset && schema?.presets?.[d.preset]) {
    return schema.presets[d.preset].label.replace(/\s*\(.*\)$/, "");
  }
  if (d.preset) return d.preset;
  const n = d.settings ? Object.keys(d.settings).length : 0;
  return n > 0 ? `Custom · ${n} change${n === 1 ? "" : "s"}` : "Default";
}

export interface ConflictRequest {
  name: string;
  conflicts: string[];
  reason: string;
  fit?: FitResp;
}

export const conflictDialog = signal<ConflictRequest | null>(null);

export async function startDeploymentAction(
  api: ApiClient,
  name: string,
  stopConflicts: boolean,
  onAfter: () => void,
): Promise<boolean> {
  try {
    await api.startDeployment(name, stopConflicts);
    showToast(`Starting ${name}`);
    onAfter();
    return true;
  } catch (e: any) {
    if (e instanceof ApiError && e.status === 409 && Array.isArray(e.data?.conflicts) && e.data.conflicts.length > 0) {
      conflictDialog.set({
        name,
        conflicts: e.data.conflicts,
        reason: e.data?.fit?.reason || e.message,
        fit: e.data?.fit,
      });
      return false;
    }
    showToast(`Could not start ${name}: ${e?.message || e}`, "err");
    return false;
  }
}

export async function stopDeploymentAction(api: ApiClient, name: string, onAfter: () => void): Promise<boolean> {
  try {
    await api.stopDeployment(name);
    showToast(`Stopping ${name}`);
    onAfter();
    return true;
  } catch (e: any) {
    showToast(`Could not stop ${name}: ${e?.message || e}`, "err");
    return false;
  }
}

export async function restartDeploymentAction(api: ApiClient, name: string, onAfter: () => void): Promise<boolean> {
  try {
    await api.restartDeployment(name);
    showToast(`Restarting ${name}`);
    onAfter();
    return true;
  } catch (e: any) {
    showToast(`Could not restart ${name}: ${e?.message || e}`, "err");
    return false;
  }
}

export function ConflictModal(props: { api: () => ApiClient; onAfter: () => void }) {
  const busy = signal(false);
  async function confirmStopAndStart() {
    const req = conflictDialog();
    if (!req) return;
    busy.set(true);
    try {
      await startDeploymentAction(props.api(), req.name, true, props.onAfter);
      conflictDialog.set(null);
    } finally {
      busy.set(false);
    }
  }
  return (
    <If when={conflictDialog() != null}>
      <View
        style={{
          position: "fixed",
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          backgroundColor: P().scrim,
          alignItems: "center",
          justifyContent: "center",
          zIndex: 900,
          padding: 24,
        }}
      >
        <View
          style={{
            width: 440,
            maxWidth: "100%",
            backgroundColor: P().surface,
            borderRadius: RADIUS.lg,
            borderWidth: 1,
            borderColor: P()["line-strong"],
            boxShadow: P()["shadow-pop"],
            overflow: "hidden",
          }}
        >
          <View
            style={{
              paddingHorizontal: 18,
              paddingVertical: 14,
              borderBottomWidth: 1,
              borderColor: P().line,
              flexDirection: "row",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <Text style={{ fontFamily: FONT_SANS, fontSize: 14, fontWeight: 600, color: P().fg }}>
              {`${conflictDialog()!.name} won't fit next to ${conflictDialog()!.conflicts.join(", ")}`}
            </Text>
            <IconBtn glyph="✕" compact={true} title="Close" onPress={() => conflictDialog.set(null)} />
          </View>
          <View style={{ padding: 18, gap: 10 }}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-2"], lineHeight: 19 }}>
              {conflictDialog()!.reason}
            </Text>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P().fg, lineHeight: 19 }}>
              {`Stop ${conflictDialog()!.conflicts.join(", ")} and start ${conflictDialog()!.name}?`}
            </Text>
          </View>
          <View
            style={{
              paddingHorizontal: 18,
              paddingVertical: 12,
              borderTopWidth: 1,
              borderColor: P().line,
              flexDirection: "row",
              justifyContent: "flex-end",
              gap: 8,
            }}
          >
            <Btn label="Cancel" variant="ghost" onPress={() => conflictDialog.set(null)} />
            <Btn
              label={
                busy()
                  ? "Starting…"
                  : `Stop ${conflictDialog()!.conflicts.length > 1 ? "them" : conflictDialog()!.conflicts[0]} and start`
              }
              variant="primary"
              disabled={busy()}
              onPress={confirmStopAndStart}
            />
          </View>
        </View>
      </View>
    </If>
  );
}

export function DeploymentRow(props: {
  dep: DeploymentSummary;
  ov: OverviewResp | null;
  schema: SchemaResp | null;
  compact?: boolean;
  borderBottom?: boolean;
  onOpen: (name: string) => void;
  onChat: (name: string) => void;
  onStart: (name: string) => void;
  onStop: (name: string) => void;
  onOpenLogs?: (name: string) => void;
}) {
  const s = () => depStateInfo(props.dep);
  const st = () => props.dep.status;
  const servingNames = () => props.ov?.serving ?? [];
  const gpuLabel = (idx: number) => {
    const g = props.ov?.gpus?.find((x) => x.index === idx);
    return g ? gpuShortChip(g.name) : `GPU ${idx}`;
  };
  const whyText = () => {
    if (st().state === "error") return firstLine(st().error) || "Stopped with an error.";
    if (!props.dep.installed) return "Model files not installed.";
    if (props.dep.blocked?.reason) return props.dep.blocked!.reason;
    return "Stopped";
  };
  const isMlx = () => props.dep.engine === "mlx" || props.dep.engine === "mlx-cluster";
  const isCluster = () => props.dep.engine === "mlx-cluster";
  const placementText = () => {
    if (isCluster() && st().cluster) {
      const cl = st().cluster!;
      const parts = [
        cl.world_size ? `${cl.world_size} Macs` : "",
        cl.mode || props.dep.parallelism || "",
        cl.pooled_ram_gb ? `${fmtNum(cl.pooled_ram_gb, 1)} GB pooled` : "",
      ].filter(Boolean);
      if (parts.length > 0) return parts.join(" · ");
    }
    const pl = st().placement;
    const activeGpus = (pl?.gpus ?? []).filter((g) => g.mb > 0);
    if (activeGpus.length === 0) {
      if (st().mlx_active_mb && st().mlx_active_mb! > 0) {
        return `${fmtGbNum(st().mlx_active_mb!)} GB unified`;
      }
      return st().state === "starting" ? `Loading · ${fmtDuration(st().uptime_s ?? 0)}` : "—";
    }
    return (
      activeGpus
        .map((g) => {
          const gpu = props.ov?.gpus?.find((x) => x.index === g.index);
          return `${gpuLabel(g.index)} ${fmtGbNum(g.mb)} GB${gpu?.unified ? " wired" : ""}`;
        })
        .join(" · ")
    );
  };
  const modeBadgeLabel = () => {
    const m = st().mode;
    if (!m || !isMlx()) return "";
    return m === "spec" ? "Draft" : m === "ngram" ? "N-gram" : m === "auto" ? "Auto" : m === "plain" ? "Plain" : m;
  };
  const tppVal = () => st().drafting?.tokens_per_pass ?? null;
  const batchActive = () => st().batching?.active ?? 0;

  return (
    <View
      hoverStyle={{ backgroundColor: P()["surface-2"] }}
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: 12,
        paddingHorizontal: 16,
        paddingVertical: props.compact ? 12 : 14,
        borderBottomWidth: props.borderBottom ? 1 : 0,
        borderColor: P().line,
        opacity: s().running ? 1 : 0.88,
        transitionProperty: "background-color",
        transitionDuration: MOTION.dur_ms,
      }}
    >
      {/* Clickable name/model area */}
      <Button
        onPress={() => props.onOpen(props.dep.name)}
        style={{ flex: props.compact ? 1.25 : 1.5, minWidth: 150, gap: 2, alignItems: "flex-start" }}
      >
        <View style={{ flexDirection: "row", alignItems: "center", gap: 6, width: "100%", flexWrap: "wrap" }}>
          <Dot kind={s().dot} size={6} />
          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, letterSpacing: -0.1, color: P().fg, numberOfLines: 1 }}>
            {props.dep.name}
          </Text>
          <If when={!props.compact && (s().key === "idle" || s().key === "live")}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR }}>
              {`Up ${fmtDuration(st().uptime_s)}`}
            </Text>
          </If>
          <If when={s().running && Boolean(modeBadgeLabel())}>
            <Badge label={modeBadgeLabel()} tone={st().mode === "plain" ? "plain" : "accent"} />
          </If>
          <If when={s().running && isMlx() && (batchActive() > 1 || Boolean(st().engine_features?.continuous_batching))}>
            <Badge
              label={batchActive() > 1 ? `Batch ${batchActive()}` : "Batching"}
              tone={batchActive() > 1 ? "accent" : "plain"}
            />
          </If>
          <If when={s().running && isMlx() && tppVal() != null && tppVal()! > 1.05}>
            <Badge label={`${fmtNum(tppVal(), 2)} tok/pass`} tone="plain" mono={true} />
          </If>
          <If when={isCluster() && Boolean(props.dep.parallelism || st().cluster?.mode)}>
            <Badge label={(st().cluster?.mode || props.dep.parallelism || "PP").toUpperCase()} tone="plain" />
          </If>
          <If when={isCluster() && Boolean(st().cluster?.world_size)}>
            <Badge label={`${st().cluster!.world_size} Macs`} tone="plain" />
          </If>
          <If when={isCluster() && (props.dep.memory_mode === "ssd_spill" || st().cluster?.memory_mode === "ssd_spill")}>
            <Badge label="SSD Spill" tone="warn" />
          </If>
        </View>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 1 }}>
          {props.compact
            ? `${props.dep.model_label || props.dep.model} · ${props.dep.engine_label || props.dep.engine}`
            : `${props.dep.model_label || props.dep.model} · ${props.dep.variant_label || props.dep.variant} · ${props.dep.engine_label || props.dep.engine} · ${presetLabelOf(props.dep, props.schema)}`}
        </Text>
      </Button>

      {/* Placement / why stopped */}
      <View style={{ flex: props.compact ? 1.45 : 1.3, minWidth: 120 }}>
        <If
          when={s().running}
          else={
            <Text
              style={{
                fontFamily: FONT_SANS,
                fontSize: 12,
                color: st().state === "error" ? P().err : P()["fg-3"],
                numberOfLines: 1,
              }}
            >
              {whyText()}
            </Text>
          }
        >
          <If
            when={props.compact}
            else={
              <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 5 }}>
                <If when={isCluster() && Boolean(st().cluster)}>
                  <View
                    style={{
                      paddingHorizontal: 7,
                      paddingVertical: 2,
                      borderRadius: RADIUS.sm,
                      backgroundColor: P()["surface-2"],
                      borderWidth: 1,
                      borderColor: P().line,
                    }}
                  >
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                      {placementText()}
                    </Text>
                  </View>
                </If>
                <If when={!isCluster() || !st().cluster}>
                  <Each of={(st().placement?.gpus ?? []).filter((g) => g.mb > 0)} key={(g) => String(g.index)}>
                    {(g) => {
                      const gpu = () => props.ov?.gpus?.find((x) => x.index === g().index);
                      return (
                        <View
                          style={{
                            paddingHorizontal: 7,
                            paddingVertical: 2,
                            borderRadius: RADIUS.sm,
                            backgroundColor: P()["surface-2"],
                            borderWidth: 1,
                            borderColor: P().line,
                          }}
                        >
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                            {`${gpuLabel(g().index)} ${fmtGbNum(g().mb)} GB${gpu()?.unified ? " wired" : ""}`}
                          </Text>
                        </View>
                      );
                    }}
                  </Each>
                  <If when={(st().placement?.gpus ?? []).filter((g) => g.mb > 0).length === 0 && Boolean(st().mlx_active_mb)}>
                    <View
                      style={{
                        paddingHorizontal: 7,
                        paddingVertical: 2,
                        borderRadius: RADIUS.sm,
                        backgroundColor: P()["surface-2"],
                        borderWidth: 1,
                        borderColor: P().line,
                      }}
                    >
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                        {`${fmtGbNum(st().mlx_active_mb!)} GB unified`}
                      </Text>
                    </View>
                  </If>
                  <If when={Boolean(st().placement?.ram_mb)}>
                    <View
                      style={{
                        paddingHorizontal: 7,
                        paddingVertical: 2,
                        borderRadius: RADIUS.sm,
                        backgroundColor: P()["surface-2"],
                        borderWidth: 1,
                        borderColor: P().line,
                      }}
                    >
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                        {`RAM ${fmtGbNum(st().placement?.ram_mb ?? 0)} GB`}
                      </Text>
                    </View>
                  </If>
                </If>
              </View>
            }
          >
            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], fontVariant: TABULAR, numberOfLines: 1 }}>
              {placementText()}
            </Text>
          </If>
        </If>
      </View>

      {/* Speed (hidden for stopped rows in compact mode so the reason text gets the room) */}
      <If when={!props.compact || s().running}>
      <View style={{ width: props.compact ? 118 : 130, flexDirection: "row", alignItems: "center", justifyContent: "flex-end", gap: 8, flexShrink: 0 }}>
        <If when={s().running && s().key !== "starting" && s().key !== "stopping"}>
          <Sparkline
            values={getTpsHistory(props.dep.name)}
            color={s().key === "live" ? depColor(props.dep.name, servingNames()) : P()["fg-3"]}
            width={44}
            height={16}
          />
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: s().key === "live" ? P().fg : P()["fg-3"], fontVariant: TABULAR, width: 62, textAlign: "right" }}>
            {s().key === "live" || st().decode_tps ? `${fmtNum(st().decode_tps ?? 0, 1)} tok/s` : "Idle"}
          </Text>
        </If>
        <If when={s().key === "starting" || s().key === "stopping"}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P().warn }}>
            {s().key === "starting" ? "Starting…" : "Stopping…"}
          </Text>
        </If>
        <If when={!s().running && !props.compact}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>—</Text>
        </If>
      </View>
      </If>

      {/* Sessions (full mode only) */}
      <If when={!props.compact}>
        <Text style={{ width: 52, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12.5, color: s().running ? P().fg : P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
          {s().running ? fmtNum(st().sessions) : "—"}
        </Text>
      </If>

      {/* Actions */}
      <View style={{ minWidth: props.compact ? 72 : 112, flexDirection: "row", justifyContent: "flex-end", alignItems: "center", gap: 6, flexShrink: 0 }}>
        <If when={s().key === "starting"}>
          <Btn label={props.compact ? "✕" : "Cancel"} variant="ghost" compact={true} onPress={() => props.onStop(props.dep.name)} />
        </If>
        <If when={s().running && s().key !== "starting" && s().key !== "stopping"}>
          <If
            when={props.compact}
            else={<Btn label="Chat" variant="ghost" compact={true} onPress={() => props.onChat(props.dep.name)} />}
          >
            <IconBtn glyph="↗" compact={true} title="Chat" onPress={() => props.onChat(props.dep.name)} />
          </If>
          <IconBtn glyph="■" compact={true} title="Stop" onPress={() => props.onStop(props.dep.name)} />
        </If>
        <If when={!s().running}>
          <If when={!props.compact && s().key === "error" && Boolean(props.onOpenLogs)}>
            <Btn label="Log" variant="ghost" compact={true} onPress={() => props.onOpenLogs?.(props.dep.name)} />
          </If>
          <If when={props.dep.installed}>
            <Btn label="Start" glyph="▸" variant="secondary" compact={true} onPress={() => props.onStart(props.dep.name)} />
          </If>
        </If>
      </View>
    </View>
  );
}

export function ToastHost() {
  return (
    <If when={toastState() != null}>
      <View
        style={{
          position: "fixed",
          bottom: 18,
          right: 22,
          paddingHorizontal: 14,
          paddingVertical: 9,
          borderRadius: RADIUS.md,
          backgroundColor: P()["surface-2"],
          borderWidth: 1,
          borderColor: toastState()?.tone === "err" ? P()["err-line"] : P()["line-strong"],
          boxShadow: P()["shadow-pop"],
          zIndex: 999,
          flexDirection: "row",
          alignItems: "center",
          gap: 8,
        }}
      >
        <Dot kind={toastState()?.tone === "err" ? "err" : "ok"} size={6} />
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P().fg }}>
          {toastState()?.text ?? ""}
        </Text>
      </View>
    </If>
  );
}
