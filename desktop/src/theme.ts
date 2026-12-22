import { computed, setColorScheme, signal } from "nsh";
import InterFont from "../assets/fonts/InterVariable.woff2";
import JetBrainsMonoFont from "../assets/fonts/JetBrainsMono-Regular.woff2";
import JetBrainsMonoMediumFont from "../assets/fonts/JetBrainsMono-Medium.woff2";
import { Palette, TOKENS } from "./tokens";

export type ThemeMode = "dark" | "light";
export type AccentMode = "titanium" | "ice";

export const themeMode = signal<ThemeMode>("dark");
// Default to crisp greyscale monochrome ("titanium"), matching the Web UI.
export const accentMode = signal<AccentMode>("titanium");

// Keep nsh native controls and CSS vars synchronized with our reactive theme mode.
export function setThemeMode(mode: ThemeMode) {
  themeMode.set(mode);
  setColorScheme(mode);
}

export function toggleThemeMode() {
  setThemeMode(themeMode() === "dark" ? "light" : "dark");
}

export function setAccentMode(mode: AccentMode) {
  accentMode.set(mode);
}

export function toggleAccentMode() {
  accentMode.set(accentMode() === "titanium" ? "ice" : "titanium");
}

export const palette = computed<Palette>(() => {
  const mode = themeMode();
  const accent = accentMode();
  if (mode === "light") return accent === "ice" ? TOKENS.lightIce : TOKENS.light;
  return accent === "ice" ? TOKENS.darkIce : TOKENS.dark;
});

// Direct reactive accessor (recommended inside JSX styles / computed expressions).
export const P = (): Palette => palette();

export const RADIUS = TOKENS.radius;
export const MOTION = TOKENS.motion;

// Bundled fonts registered by nsh before first frame, with clean macOS and Windows fallbacks.
export const FONT_SANS = `${InterFont}, -apple-system, 'SF Pro Text', 'Segoe UI Variable Text', 'Segoe UI', sans-serif`;
export const FONT_MONO = `${JetBrainsMonoFont}, ${JetBrainsMonoMediumFont}, 'SF Mono', 'Menlo', 'Cascadia Mono', 'Cascadia Code', monospace`;

export const TABULAR: ("tabular-nums")[] = ["tabular-nums"];

function parseHex(hex: string): [number, number, number] {
  const h = hex.replace("#", "").trim();
  if (h.length === 3) {
    return [
      parseInt(h[0] + h[0], 16),
      parseInt(h[1] + h[1], 16),
      parseInt(h[2] + h[2], 16),
    ];
  }
  return [
    parseInt(h.slice(0, 2), 16) || 0,
    parseInt(h.slice(2, 4), 16) || 0,
    parseInt(h.slice(4, 6), 16) || 0,
  ];
}

export function mixHex(hexA: string, hexB: string, ratioA: number): string {
  const [r1, g1, b1] = parseHex(hexA);
  const [r2, g2, b2] = parseHex(hexB);
  const t = Math.max(0, Math.min(1, ratioA));
  const r = Math.round(r1 * t + r2 * (1 - t));
  const g = Math.round(g1 * t + g2 * (1 - t));
  const b = Math.round(b1 * t + b2 * (1 - t));
  return `#${[r, g, b].map((x) => x.toString(16).padStart(2, "0")).join("")}`;
}

/** Accent and accent tints only (no rainbow) for telling running deployments apart. */
export function depColor(name: string, servingNames: string[]): string {
  const p = P();
  const idx = servingNames.indexOf(name);
  if (idx < 0) return p["fg-4"];
  const colors = [
    p.accent,
    p["chart-2"],
    mixHex(p.accent, p["fg-3"], 0.45),
    mixHex(p["chart-2"], p["fg-4"], 0.5),
  ];
  return colors[idx % colors.length];
}

export type DepStateKey = "live" | "idle" | "starting" | "stopping" | "error" | "stopped";

export interface DepStateInfo {
  key: DepStateKey;
  dot: "ok" | "warn" | "err" | "live" | "off";
  label: string;
  running: boolean;
}

export function depStateInfo(d: { status?: { state?: string; activity?: string | null } } | null | undefined): DepStateInfo {
  const st = d?.status?.state || "stopped";
  const act = d?.status?.activity;
  if (st === "ready" && (act === "generating" || act === "prefill")) {
    return {
      key: "live",
      dot: "live",
      label: act === "prefill" ? "Reading prompt" : "Generating",
      running: true,
    };
  }
  if (st === "ready") return { key: "idle", dot: "ok", label: "Idle", running: true };
  if (st === "starting") return { key: "starting", dot: "warn", label: "Starting", running: true };
  if (st === "stopping") return { key: "stopping", dot: "warn", label: "Stopping", running: true };
  if (st === "error") return { key: "error", dot: "err", label: "Failed", running: false };
  return { key: "stopped", dot: "off", label: "Stopped", running: false };
}

export function fmtNum(n: number | null | undefined, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return Number(n).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes === 0) return "0 B";
  if (bytes >= 1024 ** 4) return `${(bytes / 1024 ** 4).toFixed(1)} TB`;
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${Math.round(bytes)} B`;
}

export function fmtMbToGb(mb: number | null | undefined, digits = 1): string {
  if (mb == null || !Number.isFinite(mb) || mb < 0) return "—";
  return `${(mb / 1024).toFixed(digits)} GB`;
}

export function fmtGbNum(mb: number | null | undefined, digits = 1): string {
  if (mb == null || !Number.isFinite(mb) || mb < 0) return "—";
  return (mb / 1024).toFixed(digits);
}

export function fmtSpeed(bps: number | null | undefined): string {
  if (bps == null || !Number.isFinite(bps) || bps <= 0) return "—";
  return `${fmtBytes(bps)}/s`;
}

export function fmtEta(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "—";
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function fmtTokS(v: number | null | undefined, digits = 1): string {
  if (v == null || !Number.isFinite(v) || v <= 0) return "—";
  return v >= 1000 ? `${Math.round(v).toLocaleString("en-US")}` : v.toFixed(digits);
}

export function fmtK(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 1 : 2).replace(/\.?0+$/, "")}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1).replace(/\.0$/, "")}K`;
  return String(Math.round(n));
}

export function fmtCtxShort(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
}

export function fmtDuration(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec)) return "—";
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const h = Math.floor(m / 60);
  const d = Math.floor(h / 24);
  if (d > 0) return `${d}d ${h % 24}h`;
  if (h > 0) return `${h}h ${m % 60}m`;
  return `${m}m`;
}

export function fmtAgo(ts: number | string | null | undefined): string {
  if (ts == null || ts === "") return "Never";
  const num = typeof ts === "number" ? ts : Date.parse(ts) / 1000;
  if (!Number.isFinite(num)) return String(ts);
  const s = Date.now() / 1000 - num;
  if (s < 10) return "Now";
  if (s < 60) return `${Math.round(s)} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 2) return "Yesterday";
  return new Date(num * 1000).toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export function fmtTimeShort(ts: number | null | undefined): string {
  if (!ts || !Number.isFinite(ts)) return "";
  return new Date(ts * 1000).toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function shortGpu(name: string | null | undefined): string {
  return String(name || "GPU").replace(/^(NVIDIA\s+)?(GeForce\s+)?/i, "");
}

export function gpuShortChip(name: string | null | undefined): string {
  return shortGpu(name).replace(/^RTX\s+/i, "");
}

export function maskKey(key: string): string {
  const s = String(key || "");
  if (s.length <= 8) return "••••";
  return `${s.slice(0, 4)}${"•".repeat(Math.max(4, Math.min(18, s.length - 8)))}${s.slice(-4)}`;
}

export function isSameVal(a: unknown, b: unknown): boolean {
  if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) < 1e-9;
  return a === b || (a == null && b == null);
}

export function splitThinking(raw: string): { thinking: string; answer: string; inThink: boolean } {
  for (const [open, close] of [
    ["[THINK]", "[/THINK]"],
    ["<think>", "</think>"],
  ] as const) {
    const a = raw.indexOf(open);
    if (a !== -1) {
      const b = raw.indexOf(close, a + open.length);
      if (b !== -1) {
        const thinking = raw.slice(a + open.length, b).trim();
        const answer = (raw.slice(0, a) + raw.slice(b + close.length)).trim();
        return { thinking, answer, inThink: false };
      }
      return {
        thinking: raw.slice(a + open.length).trim(),
        answer: raw.slice(0, a).trim(),
        inThink: true,
      };
    }
  }
  return { thinking: "", answer: raw, inThink: false };
}

export function firstLine(s: string | null | undefined): string {
  const parts = String(s || "").split(/\r?\n/).filter((x) => x.trim().length > 0);
  return parts.length > 0 ? parts[parts.length - 1] : "";
}
