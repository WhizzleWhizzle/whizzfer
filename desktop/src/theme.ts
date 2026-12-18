export const C = {
  bg: "#090C11",
  bgSide: "#0D1118",
  bgElev: "#111722",
  bgCard: "#111722",
  bgCard2: "#161E2C",
  bgInput: "#0B0F17",
  border: "rgba(148, 163, 184, 0.14)",
  borderStrong: "rgba(148, 163, 184, 0.24)",
  borderMint: "rgba(69, 227, 192, 0.42)",
  borderBlue: "rgba(88, 166, 255, 0.42)",
  borderOrange: "rgba(240, 113, 58, 0.42)",

  text: "#F0F5FA",
  textSub: "#9AA8BD",
  textMuted: "#68768C",

  mint: "#45E3C0",
  mintBg: "rgba(69, 227, 192, 0.13)",
  blue: "#58A6FF",
  blueBg: "rgba(88, 166, 255, 0.14)",
  orange: "#F0713A",
  orangeBg: "rgba(240, 113, 58, 0.14)",
  purple: "#B78BFA",
  purpleBg: "rgba(183, 139, 250, 0.14)",
  green: "#3FB950",
  greenBg: "rgba(63, 185, 80, 0.14)",
  amber: "#E3B341",
  amberBg: "rgba(227, 179, 65, 0.14)",
  red: "#F85149",
  redBg: "rgba(248, 81, 73, 0.14)",
} as const;

export const FONT_SANS = "'Segoe UI', system-ui, sans-serif";
export const FONT_MONO = "'Cascadia Code', 'Consolas', monospace";

export function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${units[i]}`;
}

export function fmtMbToGb(mb: number): string {
  if (!Number.isFinite(mb) || mb < 0) return "0.0 GB";
  return `${(mb / 1024).toFixed(1)} GB`;
}

export function fmtSpeed(bps: number): string {
  if (!Number.isFinite(bps) || bps <= 0) return "—";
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

export function fmtTokS(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v) || v <= 0) return "—";
  return v >= 1000 ? `${Math.round(v).toLocaleString()}` : v.toFixed(1);
}

export function splitThinking(raw: string): { thinking: string; answer: string; inThink: boolean } {
  // Supports both Qwen4 (<think>...</think>) and Mistral 5 Nano ([THINK]...[/THINK])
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
      return { thinking: raw.slice(a + open.length).trim(), answer: raw.slice(0, a).trim(), inThink: true };
    }
  }
  return { thinking: "", answer: raw, inThink: false };
}
