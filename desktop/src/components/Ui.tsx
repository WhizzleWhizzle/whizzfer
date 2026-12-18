import { Text, View } from "nsh";
import type { JSX } from "nsh";
import { Button, Switch } from "nsh/base";
import { C, FONT_MONO, FONT_SANS } from "../theme";

export type Tone = "mint" | "blue" | "orange" | "purple" | "green" | "amber" | "red" | "muted";

const TONE_MAP: Record<Tone, { fg: string; bg: string; bd: string }> = {
  mint:   { fg: C.mint,    bg: C.mintBg,   bd: "rgba(69,227,192,0.34)" },
  blue:   { fg: C.blue,    bg: C.blueBg,   bd: "rgba(88,166,255,0.34)" },
  orange: { fg: C.orange,  bg: C.orangeBg, bd: "rgba(240,113,58,0.34)" },
  purple: { fg: C.purple,  bg: C.purpleBg, bd: "rgba(183,139,250,0.34)" },
  green:  { fg: C.green,   bg: C.greenBg,  bd: "rgba(63,185,80,0.34)" },
  amber:  { fg: C.amber,   bg: C.amberBg,  bd: "rgba(227,179,65,0.34)" },
  red:    { fg: C.red,     bg: C.redBg,    bd: "rgba(248,81,73,0.34)" },
  muted:  { fg: C.textSub, bg: "rgba(148,163,184,0.10)", bd: C.border },
};

function toneOf(t?: Tone) {
  return TONE_MAP[t ?? "muted"];
}

export function Pill(props: { label: string; tone?: Tone; dot?: boolean }) {
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: 6,
        paddingHorizontal: 9,
        paddingVertical: 3,
        borderRadius: 999,
        backgroundColor: toneOf(props.tone).bg,
        borderWidth: 1,
        borderColor: toneOf(props.tone).bd,
      }}
    >
      <If when={props.dot}>
        <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: toneOf(props.tone).fg }} />
      </If>
      <Text style={{ fontFamily: FONT_MONO, fontSize: 11, fontWeight: 600, color: toneOf(props.tone).fg }}>
        {props.label}
      </Text>
    </View>
  );
}

export function ActionButton(props: {
  label: string;
  onPress: () => void;
  variant?: "primary" | "secondary" | "danger" | "ghost";
  disabled?: boolean;
  compact?: boolean;
}) {
  const bg = () => {
    const v = props.variant ?? "secondary";
    return v === "primary" ? C.mint : v === "danger" ? C.redBg : v === "ghost" ? "transparent" : C.bgCard2;
  };
  const fg = () => {
    const v = props.variant ?? "secondary";
    return v === "primary" ? "#061411" : v === "danger" ? C.red : C.text;
  };
  const bd = () => {
    const v = props.variant ?? "secondary";
    return v === "primary" ? C.mint : v === "danger" ? "rgba(248,81,73,0.36)" : v === "ghost" ? "transparent" : C.borderStrong;
  };

  return (
    <Button
      disabled={props.disabled}
      onPress={() => props.onPress()}
      style={{
        paddingHorizontal: props.compact ? 11 : 15,
        paddingVertical: props.compact ? 6 : 8,
        borderRadius: 8,
        backgroundColor: bg(),
        borderWidth: 1,
        borderColor: bd(),
        opacity: props.disabled ? 0.45 : 1,
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <Text
        style={{
          fontFamily: FONT_SANS,
          fontSize: props.compact ? 12.5 : 13.5,
          fontWeight: (props.variant ?? "secondary") === "primary" ? 700 : 600,
          color: fg(),
        }}
      >
        {props.label}
      </Text>
    </Button>
  );
}

export function SectionCard(props: {
  title: string;
  right?: JSX.Element;
  accent?: string;
  children?: JSX.Element;
  padding?: number;
}) {
  return (
    <View
      style={{
        backgroundColor: C.bgCard,
        borderRadius: 12,
        borderWidth: 1,
        borderColor: C.border,
        overflow: "hidden",
      }}
    >
      <If when={props.accent}>
        <View style={{ height: 2, backgroundColor: props.accent ?? C.mint, width: "100%" }} />
      </If>
      <View style={{ padding: props.padding ?? 18, gap: 14 }}>
        <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <Text
            style={{
              fontFamily: FONT_MONO,
              fontSize: 11.5,
              fontWeight: 600,
              letterSpacing: 1.2,
              color: C.textSub,
            }}
          >
            {props.title.toUpperCase()}
          </Text>
          {props.right ?? null}
        </View>
        {props.children}
      </View>
    </View>
  );
}

export function MetricBar(props: {
  label: string;
  rightText: string;
  pct: number;
  color: string;
  subText?: string;
}) {
  const clamped = () => Math.max(0, Math.min(100, props.pct || 0));
  return (
    <View style={{ gap: 4 }}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 600, color: C.text }}>
          {props.label}
        </Text>
        <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textSub }}>
          {props.rightText}
        </Text>
      </View>
      <View
        style={{
          height: 6,
          borderRadius: 3,
          backgroundColor: "rgba(255,255,255,0.06)",
          overflow: "hidden",
        }}
      >
        <View
          style={{
            height: 6,
            width: `${clamped()}%`,
            borderRadius: 3,
            backgroundColor: props.color,
          }}
        />
      </View>
      <If when={props.subText}>
        <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>
          {props.subText ?? ""}
        </Text>
      </If>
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
        gap: 10,
        opacity: props.disabled ? 0.45 : 1,
      }}
      trackStyle={{
        width: 38,
        height: 22,
        borderRadius: 11,
        padding: 2,
        justifyContent: "center",
        backgroundColor: props.checked ? C.mint : "rgba(148,163,184,0.22)",
        borderWidth: 1,
        borderColor: props.checked ? C.mint : C.borderStrong,
      }}
      thumbStyle={{
        width: 16,
        height: 16,
        borderRadius: 8,
        backgroundColor: props.checked ? "#061411" : C.text,
        transform: [{ translateX: props.checked ? 16 : 0 }],
      }}
    >
      <If when={Boolean(props.label)}>
        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: C.textSub }}>
          {props.label ?? ""}
        </Text>
      </If>
    </Switch>
  );
}

export function ChoiceChips(props: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
}) {
  return (
    <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
      <Each of={props.options} key={(o) => o.value}>
        {(opt) => {
          const active = () => opt().value === props.value;
          return (
            <Button
              disabled={props.disabled}
              onPress={() => props.onChange(opt().value)}
              style={{
                paddingHorizontal: 11,
                paddingVertical: 6,
                borderRadius: 7,
                backgroundColor: active() ? C.mintBg : C.bgInput,
                borderWidth: 1,
                borderColor: active() ? C.borderMint : C.borderStrong,
                opacity: props.disabled ? 0.45 : 1,
              }}
            >
              <Text
                style={{
                  fontFamily: FONT_MONO,
                  fontSize: 11.5,
                  fontWeight: active() ? 700 : 500,
                  color: active() ? C.mint : C.textSub,
                }}
              >
                {opt().label}
              </Text>
            </Button>
          );
        }}
      </Each>
    </View>
  );
}
