import { Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { SchemaResp, SettingDef } from "../api";
import { Badge, Segmented, ToggleSwitch } from "./Ui";
import { fmtCtxShort, fmtNum, FONT_MONO, FONT_SANS, isSameVal, MOTION, P, RADIUS, TABULAR } from "../theme";

export const WORKSPACE_KEYS = new Set([
  "engine_port",
  "ui_port",
  "allowed_hosts",
  "engine_base_port",
  "hf_token",
  "models_dir",
  "session_cache_gb",
]);
const CTX_STEPS = [8192, 16384, 32768, 65536, 102400, 131072];
const ADV_GROUPS = new Set(["gpus", "moe", "kernels"]);
const GROUP_TITLE: Record<string, string> = {
  server: "Request defaults",
  context: "Context and memory",
};
const GROUP_DESC: Record<string, string> = {
  context: "How much a conversation can hold, and what it costs.",
  drafting: "Speculative decoding with the model's own MTP head. Output text stays identical; only speed changes.",
  m5: "Settings of the Mistral 5 engine.",
  mg: "Settings of the Muse Glimmer 1.5 engine (NVFP4 + DFlash-2).",
  mlx: "Apple Silicon local MLX engine (dual-cache draft speculation, 0-RAM n-gram lookup, zero-replay GDN, continuous batching, and vision).",
  "mlx-cluster": "Whizzfer Cluster distributed Apple Silicon MLX engine (Thunderbolt 5 RDMA jaccl / Ring TCP, TP & asymmetric PP, SSD KV parking).",
  server: "Defaults used when a request does not set them.",
};

export function settingsForEngine(schema: SchemaResp, engine: string): SettingDef[] {
  const groups =
    schema.engine_groups?.[engine] ??
    schema.groups
      .map((g) => g[0])
      .filter((g) => !["m5", "mg", "mlx", "mlx-cluster", "cluster"].includes(g) || g === engine || (engine === "mlx-cluster" && g === "cluster"));
  return schema.settings.filter(
    (s) =>
      s.group !== "files" &&
      groups.includes(s.group) &&
      (!s.engines || s.engines.includes(engine)) &&
      !WORKSPACE_KEYS.has(s.key) &&
      !(s.group === "server" && s.kind === "path"),
  );
}

export function layoutSettings(schema: SchemaResp, engine: string) {
  const items = settingsForEngine(schema, engine);
  const groups: { id: string; title: string; desc: string; items: SettingDef[] }[] = [];
  const advanced: SettingDef[] = [];
  for (const [g, title] of schema.groups) {
    const gi = items.filter((s) => s.group === g);
    if (!gi.length) continue;
    if (ADV_GROUPS.has(g)) {
      advanced.push(...gi);
      continue;
    }
    const basic = gi.filter((s) => !s.advanced);
    const more = gi.filter((s) => s.advanced);
    advanced.push(...more);
    if (basic.length) {
      groups.push({
        id: g,
        title: GROUP_TITLE[g] || title.replace(/\s*\(.*\)$/, ""),
        desc: GROUP_DESC[g] || "",
        items: basic,
      });
    }
  }
  return { groups, advanced };
}

export function presetsForEngine(schema: SchemaResp, engine: string): [string, SchemaResp["presets"][string]][] {
  const keys = new Set(settingsForEngine(schema, engine).map((s) => s.key));
  return Object.entries(schema.presets || {}).filter(
    ([, p]) =>
      (!p.engines || p.engines.includes(engine)) &&
      Object.keys(p.values || {}).every((k) => keys.has(k)),
  );
}

export function isPresetActive(p: SchemaResp["presets"][string], form: Record<string, any>): boolean {
  return Object.entries(p.values || {}).every(([k, v]) => !(k in form) || isSameVal(form[k], v));
}

export function coerceSettingValue(s: SettingDef, raw: any): any {
  if (s.kind === "int") {
    const n = parseInt(String(raw), 10);
    return Number.isNaN(n) ? raw : n;
  }
  if (s.kind === "float") {
    const n = parseFloat(String(raw));
    return Number.isNaN(n) ? raw : n;
  }
  if (s.kind === "bool") return raw === true || raw === "true";
  if (s.kind === "choice") {
    const c = (s.choices || []).find((x) => String(x.value) === String(raw));
    return c ? c.value : raw;
  }
  return raw;
}

export function fmtSettingVal(s: SettingDef, v: any): string {
  if (v === undefined) return "—";
  if (s.kind === "bool") return v ? "on" : "off";
  if (s.kind === "choice") {
    const c = (s.choices || []).find((x) => String(x.value) === String(v));
    return c ? c.label : String(v);
  }
  if (s.key === "split" && v === -1) return "automatic";
  if (s.key === "ctx") return fmtNum(Number(v));
  if (s.kind === "float") {
    const dec = Math.max(0, Math.min(3, (String(s.step || 0.01).split(".")[1] || "").length));
    return fmtNum(Number(v), dec);
  }
  if (v === "" || v == null) return "(none)";
  return `${v}${s.unit && s.kind !== "text" && s.kind !== "path" ? ` ${s.unit}` : ""}`;
}

export function PresetCard(props: {
  label: string;
  desc: string;
  active: boolean;
  onPress: () => void;
}) {
  return (
    <Button
      onPress={() => props.onPress()}
      hoverStyle={{ backgroundColor: props.active ? P()["accent-soft"] : P()["surface-2"] }}
      style={{
        flex: 1,
        minWidth: 160,
        padding: 12,
        borderRadius: RADIUS.md,
        backgroundColor: props.active ? P()["accent-soft"] : P().surface,
        borderWidth: 1,
        borderColor: props.active ? P()["accent-line"] : P().line,
        boxShadow: P()["shadow-card"],
        alignItems: "flex-start",
        gap: 4,
        transitionProperty: "background-color, border-color",
        transitionDuration: MOTION.dur_ms,
      }}
    >
      <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", width: "100%" }}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
          {props.label.replace(/\s*\(.*\)$/, "")}
        </Text>
        <If when={props.active}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 700, color: P().accent }}>✓</Text>
        </If>
      </View>
      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], lineHeight: 16 }}>
        {props.desc}
      </Text>
    </Button>
  );
}

export function SettingRow(props: {
  def: SettingDef;
  value: any;
  changed: boolean;
  borderBottom?: boolean;
  onChange: (next: any) => void;
}) {
  const s = () => props.def;
  const dis = () => s().available === false;

  const isCtx = () => s().key === "ctx";
  const isDraftStepper = () =>
    s().key === "mlx_num_draft_tokens" || s().key === "mlx_ngram_draft_tokens";
  const isSmallInt = () => {
    const d = s();
    return !isDraftStepper() && d.kind === "int" && d.lo != null && d.hi != null && d.hi - d.lo <= 7 && (d.step || 1) === 1;
  };
  const isCompactChoice = () => {
    const ch = s().choices || [];
    return (
      s().kind === "choice" &&
      ch.length > 0 &&
      ch.length <= 6 &&
      (s().key === "mlx_spec_mode" || ch.reduce((a, c) => a + String(c.label).length, 0) <= 52)
    );
  };

  return (
    <View
      style={{
        flexDirection: s().kind === "path" || s().kind === "text" ? "column" : "row",
        alignItems: s().kind === "path" || s().kind === "text" ? "stretch" : "center",
        justifyContent: "space-between",
        gap: 14,
        paddingHorizontal: 16,
        paddingVertical: 12,
        borderBottomWidth: props.borderBottom ? 1 : 0,
        borderColor: P().line,
        opacity: dis() ? 0.5 : 1,
      }}
    >
      <View style={{ flex: 1, gap: 3, minWidth: 200 }}>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <If when={props.changed}>
            <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: P().accent }} />
          </If>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>
            {s().label}
          </Text>
          <If when={s().apply === "live"}>
            <Badge label="Live" />
          </If>
          <If when={s().apply === "load"}>
            <Badge label="Restart" />
          </If>
          <If when={Boolean(s().experimental)}>
            <Badge label="Experimental" />
          </If>
          <If when={s().available === false}>
            <Badge label="Not available" />
          </If>
        </View>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], lineHeight: 17 }}>
          {`${s().help || ""}${s().note ? ` ${s().note}` : ""}`}
        </Text>
      </View>

      <View style={{ flexShrink: 0, alignItems: "flex-end", justifyContent: "center" }}>
        <If when={s().kind === "bool"}>
          <ToggleSwitch checked={Boolean(props.value)} disabled={dis()} onChange={(v) => props.onChange(v)} />
        </If>

        <If when={isCompactChoice()}>
          <Segmented
            disabled={dis()}
            value={String(props.value ?? "")}
            onChange={(raw) => props.onChange(coerceSettingValue(s(), raw))}
            options={(s().choices || []).map((c) => ({ value: String(c.value), label: c.label }))}
          />
        </If>

        <If when={s().kind === "choice" && !isCompactChoice()}>
          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 4, maxWidth: 320, justifyContent: "flex-end" }}>
            <Each of={s().choices || []} key={(c) => String(c.value)}>
              {(c) => {
                const active = () => String(c().value) === String(props.value);
                return (
                  <Button
                    disabled={dis()}
                    onPress={() => props.onChange(c().value)}
                    style={{
                      paddingHorizontal: 9,
                      height: 26,
                      borderRadius: RADIUS.sm,
                      backgroundColor: active() ? P()["accent-soft"] : P()["surface-2"],
                      borderWidth: 1,
                      borderColor: active() ? P()["accent-line"] : P().line,
                      justifyContent: "center",
                    }}
                  >
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: active() ? P().accent : P()["fg-2"] }}>
                      {c().label}
                    </Text>
                  </Button>
                );
              }}
            </Each>
          </View>
        </If>

        <If when={isCtx()}>
          <Segmented
            disabled={dis()}
            value={String(props.value ?? "")}
            onChange={(raw) => props.onChange(coerceSettingValue(s(), raw))}
            options={(() => {
              const opts = CTX_STEPS.filter(
                (n) => (s().lo == null || n >= s().lo!) && (s().hi == null || n <= s().hi!),
              ).slice(0, 5);
              const cur = Number(props.value);
              const list = opts.map((n) => ({ value: String(n), label: fmtCtxShort(n) }));
              if (Number.isFinite(cur) && !opts.includes(cur)) {
                list.push({ value: String(cur), label: fmtCtxShort(cur) });
              }
              return list;
            })()}
          />
        </If>

        <If when={!isCtx() && isSmallInt()}>
          <Segmented
            disabled={dis()}
            value={String(props.value ?? "")}
            onChange={(raw) => props.onChange(coerceSettingValue(s(), raw))}
            options={(() => {
              const out: { value: string; label: string }[] = [];
              for (let n = s().lo!; n <= s().hi!; n++) {
                out.push({ value: String(n), label: n === 0 && s().key === "drafts" ? "Off" : String(n) });
              }
              return out;
            })()}
          />
        </If>

        <If when={isDraftStepper()}>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
            <Button
              disabled={dis() || Number(props.value ?? 0) <= (s().lo ?? 0)}
              onPress={() => props.onChange(Math.max(s().lo ?? 0, (Number(props.value ?? 0) || 0) - 1))}
              hoverStyle={{ backgroundColor: P()["surface-2"] }}
              style={{
                width: 28,
                height: 28,
                borderRadius: RADIUS.sm,
                borderWidth: 1,
                borderColor: P()["line-strong"],
                backgroundColor: P().surface,
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Text style={{ fontFamily: FONT_MONO, fontSize: 13, color: P().fg }}>−</Text>
            </Button>
            <View
              style={{
                minWidth: 58,
                height: 28,
                paddingHorizontal: 8,
                borderRadius: RADIUS.sm,
                borderWidth: 1,
                borderColor: P().line,
                backgroundColor: P().input,
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: Number(props.value ?? 0) === 0 ? P()["fg-3"] : P().fg, fontVariant: TABULAR }}>
                {Number(props.value ?? 0) === 0 ? "Off" : String(props.value ?? 0)}
              </Text>
            </View>
            <Button
              disabled={dis() || Number(props.value ?? 0) >= (s().hi ?? 16)}
              onPress={() => props.onChange(Math.min(s().hi ?? 16, (Number(props.value ?? 0) || 0) + 1))}
              hoverStyle={{ backgroundColor: P()["surface-2"] }}
              style={{
                width: 28,
                height: 28,
                borderRadius: RADIUS.sm,
                borderWidth: 1,
                borderColor: P()["line-strong"],
                backgroundColor: P().surface,
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Text style={{ fontFamily: FONT_MONO, fontSize: 13, color: P().fg }}>+</Text>
            </Button>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-3"] }}>0 = Off</Text>
          </View>
        </If>

        <If when={!isCtx() && !isSmallInt() && !isDraftStepper() && (s().kind === "int" || s().kind === "float")}>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
            <Input
              value={props.value == null ? "" : String(props.value)}
              onChange={(e) => props.onChange(coerceSettingValue(s(), e.value))}
              style={{
                width: 96,
                height: 30,
                paddingHorizontal: 9,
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
            <If when={Boolean(s().unit)}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>{s().unit ?? ""}</Text>
            </If>
          </View>
        </If>

        <If when={s().kind === "text" || s().kind === "path"}>
          <Input
            value={props.value == null ? "" : String(props.value)}
            onChange={(e) => props.onChange(e.value)}
            style={{
              width: "100%",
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
        </If>
      </View>
    </View>
  );
}
