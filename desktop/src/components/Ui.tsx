import { cleanup, computed, createMotion, signal, Text, untracked, View } from "nsh";
import type { JSX } from "nsh";
import { Button, Switch } from "nsh/base";
import { ServerHost } from "modelator-native";
import { FONT_MONO, FONT_SANS, MOTION, P, RADIUS, TABULAR } from "../theme";

export type DotKind = "ok" | "warn" | "err" | "live" | "off";
export type BadgeTone = "plain" | "accent" | "warn" | "err";
export type BtnVariant = "primary" | "secondary" | "ghost" | "danger";

export function Dot(props: { kind: DotKind; size?: number }) {
  const s = props.size ?? 6;
  const color = () => {
    const p = P();
    switch (props.kind) {
      case "ok":
        return p.ok;
      case "warn":
        return p.warn;
      case "err":
        return p.err;
      case "live":
        return p.accent;
      default:
        return p["fg-4"];
    }
  };
  return (
    <View
      style={{
        width: s,
        height: s,
        borderRadius: s / 2,
        backgroundColor: color(),
        flexShrink: 0,
      }}
    />
  );
}

export function Badge(props: { label: string; tone?: BadgeTone; dot?: DotKind; mono?: boolean }) {
  const bg = () => {
    const p = P();
    switch (props.tone ?? "plain") {
      case "accent":
        return p["accent-soft"];
      case "warn":
        return p["warn-soft"];
      case "err":
        return p["err-soft"];
      default:
        return p["surface-2"];
    }
  };
  const fg = () => {
    const p = P();
    switch (props.tone ?? "plain") {
      case "accent":
        return p.accent;
      case "warn":
        return p.warn;
      case "err":
        return p.err;
      default:
        return p["fg-2"];
    }
  };
  const bd = () => {
    const p = P();
    switch (props.tone ?? "plain") {
      case "accent":
        return p["accent-line"];
      case "warn":
        return p["warn-line"];
      case "err":
        return p["err-line"];
      default:
        return p.line;
    }
  };
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: 6,
        paddingHorizontal: 8,
        paddingVertical: 2,
        borderRadius: 999,
        backgroundColor: bg(),
        borderWidth: 1,
        borderColor: bd(),
        flexShrink: 0,
      }}
    >
      <If when={Boolean(props.dot)}>
        <Dot kind={props.dot ?? "off"} size={6} />
      </If>
      <Text
        style={{
          fontFamily: props.mono ? FONT_MONO : FONT_SANS,
          fontSize: 11.5,
          fontWeight: 500,
          color: fg(),
        }}
      >
        {props.label}
      </Text>
    </View>
  );
}

export function Btn(props: {
  label: string;
  onPress: () => void;
  variant?: BtnVariant;
  compact?: boolean;
  disabled?: boolean;
  glyph?: string;
  testID?: string;
}) {
  const variant = () => props.variant ?? "secondary";
  const bg = () => {
    const p = P();
    switch (variant()) {
      case "primary":
        return p["accent-solid"];
      case "danger":
        return "transparent";
      case "ghost":
        return "transparent";
      default:
        return p["surface-2"];
    }
  };
  const hoverBg = () => {
    const p = P();
    switch (variant()) {
      case "primary":
        return p.accent;
      case "danger":
        return p["err-soft"];
      case "ghost":
        return p["surface-2"];
      default:
        return p["surface-3"];
    }
  };
  const bd = () => {
    const p = P();
    switch (variant()) {
      case "primary":
        return p["accent-solid"];
      case "danger":
        return p.line;
      case "ghost":
        return "transparent";
      default:
        return p["line-strong"];
    }
  };
  const fg = () => {
    const p = P();
    switch (variant()) {
      case "primary":
        return p["accent-fg"];
      case "danger":
        return p.err;
      case "ghost":
        return p["fg-2"];
      default:
        return p.fg;
    }
  };

  return (
    <Button
      testID={props.testID}
      disabled={props.disabled}
      onPress={() => props.onPress()}
      hoverStyle={{ backgroundColor: hoverBg(), opacity: variant() === "primary" ? 0.9 : 1 }}
      activeStyle={{ opacity: 0.85 }}
      style={{
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "center",
        gap: 6,
        paddingHorizontal: props.compact ? 10 : 12,
        height: props.compact ? 28 : 32,
        borderRadius: RADIUS.md,
        backgroundColor: bg(),
        borderWidth: 1,
        borderColor: bd(),
        boxShadow: variant() === "secondary" ? P()["shadow-card"] : undefined,
        opacity: props.disabled ? 0.45 : 1,
        flexShrink: 0,
        transitionProperty: "background-color, border-color, opacity",
        transitionDuration: MOTION.dur_ms,
      }}
    >
      <If when={Boolean(props.glyph)}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: props.compact ? 11.5 : 12.5, color: fg() }}>
          {props.glyph ?? ""}
        </Text>
      </If>
      <Text
        style={{
          fontFamily: FONT_SANS,
          fontSize: props.compact ? 12 : 12.5,
          fontWeight: variant() === "primary" ? 600 : 500,
          color: fg(),
        }}
      >
        {props.label}
      </Text>
    </Button>
  );
}

export function IconBtn(props: {
  glyph: string;
  onPress: () => void;
  title?: string;
  compact?: boolean;
  disabled?: boolean;
  active?: boolean;
  danger?: boolean;
}) {
  const size = props.compact ? 26 : 30;
  return (
    <Button
      accessibilityLabel={props.title ?? props.glyph}
      disabled={props.disabled}
      onPress={() => props.onPress()}
      hoverStyle={{ backgroundColor: props.danger ? P()["err-soft"] : P()["surface-3"] }}
      activeStyle={{ opacity: 0.8 }}
      style={{
        width: size,
        height: size,
        borderRadius: RADIUS.md,
        alignItems: "center",
        justifyContent: "center",
        backgroundColor: props.active ? P()["accent-soft"] : "transparent",
        borderWidth: 1,
        borderColor: props.active ? P()["accent-line"] : "transparent",
        opacity: props.disabled ? 0.4 : 1,
        flexShrink: 0,
        transitionProperty: "background-color, border-color, opacity",
        transitionDuration: MOTION.dur_ms,
      }}
    >
      <Text
        style={{
          fontFamily: FONT_SANS,
          fontSize: props.compact ? 12 : 13.5,
          color: props.danger ? P().err : props.active ? P().accent : P()["fg-2"],
        }}
      >
        {props.glyph}
      </Text>
    </Button>
  );
}

export function CopyBtn(props: { text: () => string; label?: string; compact?: boolean; title?: string; onCopied?: () => void }) {
  const copied = signal(false);
  let timer: ReturnType<typeof setTimeout> | null = null;
  function handleCopy() {
    const val = props.text();
    if (!val) return;
    ServerHost.copyText(val);
    copied.set(true);
    props.onCopied?.();
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => copied.set(false), 1200);
  }
  return (
    <If
      when={Boolean(props.label)}
      else={
        <IconBtn
          glyph={copied() ? "✓" : "⧉"}
          compact={props.compact}
          active={copied()}
          title={props.title ?? "Copy"}
          onPress={handleCopy}
        />
      }
    >
      <Btn
        label={copied() ? "Copied" : props.label ?? "Copy"}
        glyph={copied() ? "✓" : "⧉"}
        variant="secondary"
        compact={props.compact}
        onPress={handleCopy}
      />
    </If>
  );
}

export function Panel(props: { children?: JSX.Element; padding?: number; gap?: number }) {
  return (
    <View
      style={{
        backgroundColor: P().surface,
        borderRadius: RADIUS.lg,
        borderWidth: 1,
        borderColor: P().line,
        boxShadow: P()["shadow-card"],
        overflow: "hidden",
        padding: props.padding ?? 0,
        gap: props.gap ?? 0,
      }}
    >
      {props.children}
    </View>
  );
}

export function PanelHead(props: { title: string; sub?: string; right?: JSX.Element }) {
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
        paddingHorizontal: 16,
        height: 48,
      }}
    >
      <View style={{ flexDirection: "row", alignItems: "center", gap: 8, minWidth: 0, flexShrink: 1 }}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, letterSpacing: -0.1, color: P().fg }}>
          {props.title}
        </Text>
        <If when={Boolean(props.sub)}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 1 }}>
            {props.sub ?? ""}
          </Text>
        </If>
      </View>
      <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flexShrink: 0 }}>
        {props.right ?? null}
      </View>
    </View>
  );
}

/** Pass an empty title when the page header already names the page; only the description shows. */
export function SectionTitle(props: { title: string; desc?: string; right?: JSX.Element }) {
  return (
    <View style={{ flexDirection: "row", alignItems: "flex-end", justifyContent: "space-between", gap: 12 }}>
      <View style={{ gap: 3, flexShrink: 1 }}>
        <If when={Boolean(props.title)}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 18, fontWeight: 600, letterSpacing: -0.35, color: P().fg }}>
            {props.title}
          </Text>
        </If>
        <If when={Boolean(props.desc)}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-2"], lineHeight: 19 }}>
            {props.desc ?? ""}
          </Text>
        </If>
      </View>
      <If when={Boolean(props.right)}>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flexShrink: 0 }}>
          {props.right}
        </View>
      </If>
    </View>
  );
}

export function KvRow(props: {
  label: string;
  value: string;
  mono?: boolean;
  copyText?: string;
  badge?: string;
  right?: JSX.Element;
  borderBottom?: boolean;
}) {
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
        paddingVertical: 9,
        marginHorizontal: 16,
        borderBottomWidth: props.borderBottom ? 1 : 0,
        borderColor: P().line,
      }}
    >
      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-3"], width: 92, flexShrink: 0 }}>
        {props.label}
      </Text>
      <View style={{ flex: 1, flexDirection: "row", alignItems: "center", gap: 8, minWidth: 0 }}>
        <Text
          style={{
            fontFamily: props.mono ? FONT_MONO : FONT_SANS,
            fontSize: props.mono ? 12 : 12.5,
            color: P().fg,
            numberOfLines: 1,
            textOverflow: props.mono ? "ellipsis-middle" : "ellipsis",
            flexShrink: 1,
          }}
        >
          {props.value}
        </Text>
        <If when={Boolean(props.badge)}>
          <Badge label={props.badge ?? ""} />
        </If>
      </View>
      <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexShrink: 0 }}>
        {props.right ?? null}
        <If when={props.copyText !== undefined && props.copyText !== ""}>
          <CopyBtn text={() => props.copyText ?? ""} compact={true} title={`Copy ${props.label}`} />
        </If>
      </View>
    </View>
  );
}

export function MetricCell(props: {
  label: string;
  value: string;
  unit?: string;
  foot?: string;
  muted?: boolean;
  right?: JSX.Element;
  borderRight?: boolean;
  bar?: JSX.Element;
}) {
  const shown = useTweenedText(() => props.value);
  return (
    <View
      style={{
        position: "relative",
        flex: 1,
        paddingHorizontal: 20,
        paddingVertical: 18,
        gap: 6,
        minWidth: 0,
      }}
    >
      {/* Inset divider: softer than a full-height rule */}
      <If when={Boolean(props.borderRight)}>
        <View style={{ position: "absolute", right: 0, top: 18, bottom: 18, width: 1, backgroundColor: P().line }} />
      </If>
      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P()["fg-3"] }}>{props.label}</Text>
      <View style={{ flexDirection: "row", alignItems: "flex-end", justifyContent: "space-between", gap: 8 }}>
        <View style={{ flexDirection: "row", alignItems: "baseline", gap: 6, flexShrink: 1 }}>
          <Text
            style={{
              fontFamily: FONT_SANS,
              fontSize: 28,
              fontWeight: 600,
              letterSpacing: -0.9,
              color: props.muted ? P()["fg-3"] : P().fg,
              fontVariant: TABULAR,
            }}
          >
            {shown()}
          </Text>
          <If when={Boolean(props.unit)}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR }}>
              {props.unit ?? ""}
            </Text>
          </If>
        </View>
        {props.right ?? null}
      </View>
      <If when={Boolean(props.bar)}>
        <View style={{ marginTop: 4 }}>{props.bar}</View>
      </If>
      <If when={Boolean(props.foot)}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], numberOfLines: 1 }}>
          {props.foot ?? ""}
        </Text>
      </If>
    </View>
  );
}

export interface SegOption {
  value: string;
  label: string;
  count?: number;
  mono?: boolean;
  disabled?: boolean;
}

export function Segmented(props: {
  options: SegOption[];
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
}) {
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        padding: 2,
        borderRadius: RADIUS.md,
        backgroundColor: P()["seg-track"],
        borderWidth: 1,
        borderColor: P().line,
        gap: 2,
        flexShrink: 0,
      }}
    >
      <Each of={props.options} key={(o) => o.value}>
        {(opt) => {
          const active = () => opt().value === props.value;
          const dis = () => Boolean(props.disabled || opt().disabled);
          return (
            <Button
              disabled={dis()}
              onPress={() => props.onChange(opt().value)}
              hoverStyle={{ backgroundColor: active() ? P()["seg-active"] : P()["surface-3"] }}
              style={{
                flexDirection: "row",
                alignItems: "center",
                gap: 5,
                paddingHorizontal: 10,
                height: 24,
                borderRadius: RADIUS.sm,
                borderWidth: 1,
                borderColor: active() ? P().line : "transparent",
                backgroundColor: active() ? P()["seg-active"] : "transparent",
                boxShadow: active() ? P()["shadow-card"] : undefined,
                opacity: dis() ? 0.45 : 1,
                transitionProperty: "background-color",
                transitionDuration: MOTION.dur_ms,
              }}
            >
              <Text
                style={{
                  fontFamily: opt().mono ? FONT_MONO : FONT_SANS,
                  fontSize: opt().mono ? 11.5 : 12,
                  fontWeight: active() ? 600 : 500,
                  color: active() ? P().fg : P()["fg-2"],
                }}
              >
                {opt().label}
              </Text>
              <If when={opt().count != null}>
                <Text
                  style={{
                    fontFamily: FONT_SANS,
                    fontSize: 11,
                    color: active() ? P()["fg-2"] : P()["fg-3"],
                    fontVariant: TABULAR,
                  }}
                >
                  {String(opt().count ?? 0)}
                </Text>
              </If>
            </Button>
          );
        }}
      </Each>
    </View>
  );
}

export function ToggleSwitch(props: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <Switch
      checked={props.checked}
      disabled={props.disabled}
      onChange={(e) => props.onChange(e.checked)}
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: 8,
        opacity: props.disabled ? 0.45 : 1,
      }}
      trackStyle={{
        width: 34,
        height: 20,
        borderRadius: 10,
        padding: 2,
        justifyContent: "center",
        backgroundColor: props.checked ? P()["accent-solid"] : P()["surface-3"],
        borderWidth: 1,
        borderColor: props.checked ? P()["accent-solid"] : P()["line-strong"],
      }}
      thumbStyle={{
        width: 14,
        height: 14,
        borderRadius: 7,
        backgroundColor: props.checked ? P()["accent-fg"] : P()["fg-2"],
        transform: [{ translateX: props.checked ? 14 : 0 }],
      }}
    >
      <If when={Boolean(props.label)}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
          {props.label ?? ""}
        </Text>
      </If>
    </Switch>
  );
}

export interface MeterSegment {
  key: string;
  pct: number;
  color: string;
  hatched?: boolean;
}

export function MeterBar(props: {
  label?: string;
  rightText?: string;
  subText?: string;
  segments: MeterSegment[];
  height?: number;
}) {
  const h = props.height ?? 6;
  const clamped = (v: number) => Math.max(0, Math.min(100, Number.isFinite(v) ? v : 0));
  const totalPct = () => props.segments.reduce((a, s) => a + clamped(s.pct), 0);
  // Usage level drives the readout colour so a nearly full device stands out.
  const level = () => (totalPct() >= 95 ? "err" : totalPct() >= 85 ? "warn" : "ok");
  return (
    <View style={{ gap: 6 }}>
      <If when={Boolean(props.label || props.rightText)}>
        <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 500, color: P().fg, numberOfLines: 1, flexShrink: 1 }}>
            {props.label ?? ""}
          </Text>
          <Text
            style={{
              fontFamily: FONT_SANS,
              fontSize: 11.5,
              fontWeight: level() === "ok" ? 400 : 600,
              color: level() === "err" ? P().err : level() === "warn" ? P().warn : P()["fg-3"],
              fontVariant: TABULAR,
              flexShrink: 0,
            }}
          >
            {props.rightText ?? ""}
          </Text>
        </View>
      </If>
      <View
        style={{
          height: h,
          borderRadius: h / 2,
          backgroundColor: level() === "err" ? P()["err-soft"] : level() === "warn" ? P()["warn-soft"] : P()["surface-3"],
          flexDirection: "row",
          overflow: "hidden",
        }}
      >
        <Each of={props.segments} key={(s) => s.key}>
          {(seg) => (
            <View
              style={{
                height: h,
                width: `${clamped(seg().pct)}%`,
                backgroundColor: seg().color,
                opacity: seg().hatched ? 0.58 : 1,
                transitionProperty: "colors",
                transitionDuration: MOTION.dur_ms,
                backgroundImage: seg().hatched
                  ? `repeating-linear-gradient(45deg, ${seg().color}, ${seg().color} 3px, rgba(255,255,255,0.22) 3px, rgba(255,255,255,0.22) 6px)`
                  : undefined,
              }}
            />
          )}
        </Each>
      </View>
      <If when={Boolean(props.subText)}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1 }}>
          {props.subText ?? ""}
        </Text>
      </If>
    </View>
  );
}

export function Banner(props: {
  tone?: "neutral" | "info" | "warn" | "err" | "ok";
  text: string;
  right?: JSX.Element;
}) {
  const tone = () => props.tone ?? "info";
  const dotKind = (): DotKind => {
    switch (tone()) {
      case "err":
        return "err";
      case "warn":
        return "warn";
      case "ok":
        return "ok";
      case "neutral":
        return "off";
      default:
        return "live";
    }
  };
  const stripe = () => {
    const p = P();
    switch (tone()) {
      case "err":
        return p.err;
      case "warn":
        return p.warn;
      case "ok":
        return p.ok;
      default:
        return p.line;
    }
  };
  const hasAccent = () => tone() === "err" || tone() === "warn" || tone() === "ok";
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
        paddingHorizontal: 16,
        paddingVertical: 8,
        borderRadius: RADIUS.md,
        borderWidth: 1,
        borderColor: P().line,
        borderLeftWidth: hasAccent() ? 2 : 1,
        borderLeftColor: stripe(),
        backgroundColor: P().surface,
        boxShadow: P()["shadow-card"],
      }}
    >
      <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flex: 1, minWidth: 0 }}>
        <Dot kind={dotKind()} size={6} />
        <Text
          style={{
            fontFamily: FONT_SANS,
            fontSize: 12.5,
            color: tone() === "err" ? P().fg : P()["fg-2"],
            flex: 1,
          }}
        >
          {props.text}
        </Text>
      </View>
      {props.right ?? null}
    </View>
  );
}

export function EmptyState(props: {
  title: string;
  desc?: string;
  action?: JSX.Element;
  compact?: boolean;
}) {
  return (
    <View
      style={{
        paddingVertical: props.compact ? 26 : 44,
        paddingHorizontal: 24,
        alignItems: "center",
        justifyContent: "center",
        gap: 8,
      }}
    >
      <Text style={{ fontFamily: FONT_SANS, fontSize: 14, fontWeight: 600, color: P().fg }}>
        {props.title}
      </Text>
      <If when={Boolean(props.desc)}>
        <Text
          style={{
            fontFamily: FONT_SANS,
            fontSize: 12.5,
            color: P()["fg-3"],
            textAlign: "center",
            maxWidth: 420,
            lineHeight: 18,
          }}
        >
          {props.desc ?? ""}
        </Text>
      </If>
      <If when={Boolean(props.action)}>
        <View style={{ marginTop: 6, flexDirection: "row", gap: 8 }}>{props.action}</View>
      </If>
    </View>
  );
}

/** Page header inside the canvas. The breadcrumb lives in the app's top bar, so `crumb` is not repeated here. */
export function PageTop(props: {
  title: string;
  /** One quiet line under the title: a live status summary. */
  subtitle?: string;
  crumb?: string;
  onCrumb?: () => void;
  monoTitle?: boolean;
  right?: JSX.Element;
}) {
  return (
    <View
      style={{
        minHeight: 64,
        paddingHorizontal: 24,
        paddingTop: props.subtitle ? 20 : 0,
        paddingBottom: props.subtitle ? 12 : 0,
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
        borderBottomWidth: 0,
        backgroundColor: "transparent",
        flexShrink: 0,
      }}
    >
      <View style={{ gap: 4, minWidth: 0, flexShrink: 1 }}>
        <Text
          style={{
            fontFamily: props.monoTitle ? FONT_MONO : FONT_SANS,
            fontSize: props.monoTitle ? 18 : 20,
            fontWeight: 600,
            letterSpacing: props.monoTitle ? -0.2 : -0.45,
            color: P().fg,
            numberOfLines: 1,
          }}
        >
          {props.title}
        </Text>
        <If when={Boolean(props.subtitle)}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-3"], numberOfLines: 1, fontVariant: TABULAR }}>
            {props.subtitle ?? ""}
          </Text>
        </If>
      </View>
      <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flexShrink: 0 }}>
        {props.right ?? null}
      </View>
    </View>
  );
}

/** Height of the app's top bar (merged with the sidebar chrome); the hidden system title bar matches it. */
export const TITLEBAR_H = 40;

const NUMERIC_RE = /^-?[\d,]+(\.\d+)?$/;

/**
 * Animates a numeric display string ("1,234", "12.5") towards each new value with an ease-out count.
 * Non-numeric values ("—", "0 B") switch instantly.
 */
export function useTweenedText(target: () => string, durationMs = 450): () => string {
  // Signals are only written from the timer; the displayed value is derived in a computed.
  const tick = signal(0);
  let lastTarget = untracked(target);
  let lastShown = lastTarget;
  let anim: { from: number; to: number; start: number; decimals: number } | null = null;
  let timer: ReturnType<typeof setInterval> | null = null;
  const stop = () => {
    if (timer) clearInterval(timer);
    timer = null;
  };
  const display = computed(() => {
    tick();
    const next = target();
    if (next !== lastTarget) {
      const prev = lastShown;
      lastTarget = next;
      if (NUMERIC_RE.test(next) && NUMERIC_RE.test(prev)) {
        anim = {
          from: Number(prev.replace(/,/g, "")),
          to: Number(next.replace(/,/g, "")),
          start: Date.now(),
          decimals: (next.split(".")[1] ?? "").length,
        };
        if (!timer) timer = setInterval(() => tick.update((n) => n + 1), 16);
      } else {
        anim = null;
        stop();
      }
    }
    let out = next;
    if (anim) {
      const t = Math.min(1, (Date.now() - anim.start) / durationMs);
      if (t >= 1) {
        anim = null;
        stop();
      } else {
        const eased = 1 - Math.pow(1 - t, 3);
        out = (anim.from + (anim.to - anim.from) * eased).toLocaleString("en-US", {
          minimumFractionDigits: anim.decimals,
          maximumFractionDigits: anim.decimals,
        });
      }
    }
    lastShown = out;
    return out;
  });
  cleanup(stop);
  return display;
}

/** Fades and lifts a page in when it mounts (each page mounts on navigation). */
export function PageEnter(props: { children?: JSX.Element }) {
  const motion = createMotion({
    enter: { keyframes: { opacity: [0, 1], translateY: [6, 0] }, duration: 200, easing: "easeOut" },
  });
  return <View style={{ flex: 1, minWidth: 0, ...motion.style }}>{props.children}</View>;
}

type CodeTok = { text: string; kind: "str" | "kw" | "flag" | "punct" | "com" | "plain" };

const CODE_RE = /("(?:[^"\\\n]|\\.)*")|(\b(?:from|import|const|await|new|curl)\b)|((?:\B)-[A-Za-z]\b)|(\\$)|([{}\[\](),:=])/gm;

function tokenizeCode(src: string): CodeTok[] {
  const out: CodeTok[] = [];
  let last = 0;
  for (const m of src.matchAll(CODE_RE)) {
    const idx = m.index ?? 0;
    if (idx > last) out.push({ text: src.slice(last, idx), kind: "plain" });
    const kind: CodeTok["kind"] = m[1] ? "str" : m[2] ? "kw" : m[3] ? "flag" : m[4] ? "com" : "punct";
    out.push({ text: m[0], kind });
    last = idx + m[0].length;
  }
  if (last < src.length) out.push({ text: src.slice(last), kind: "plain" });
  return out;
}

/** Monospace snippet with light syntax colouring (strings, keywords, flags, punctuation). */
export function CodeBlock(props: { code: string }) {
  const color = (kind: CodeTok["kind"]) => {
    const p = P();
    switch (kind) {
      case "str":
        return p["syn-str"];
      case "kw":
      case "flag":
        return p.fg;
      case "punct":
        return p["fg-3"];
      case "com":
        return p["syn-com"];
      default:
        return p["syn-key"];
    }
  };
  const toks = () => tokenizeCode(props.code).map((t, i) => ({ ...t, key: `${i}` }));
  return (
    <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, lineHeight: 18, color: P()["syn-key"], userSelect: "text" }}>
      <Each of={toks()} key={(t) => `${t.key}:${t.text}`}>
        {(t) => (
          <Text style={{ color: color(t().kind), fontWeight: t().kind === "kw" || t().kind === "flag" ? 500 : 400 }}>
            {t().text}
          </Text>
        )}
      </Each>
    </Text>
  );
}
