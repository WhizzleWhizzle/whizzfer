"""Generates CSS variables (server/ui/tokens.css), desktop tokens (desktop/src/tokens.ts), and nsh.json theme cssVars
from design/tokens.json."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "design", "tokens.json")


def css_vars_block(selector, mapping):
    lines = [f"  --{k}: {v};" for k, v in mapping.items()]
    return f"{selector} {{\n" + "\n".join(lines) + "\n}"


def generate():
    with open(SRC, encoding="utf-8") as f:
        tok = json.load(f)

    # 1. server/ui/tokens.css
    sans_css = ", ".join(f'"{x}"' if " " in x else x for x in tok["fonts"]["sans"])
    mono_css = ", ".join(f'"{x}"' if " " in x else x for x in tok["fonts"]["mono"])
    css_parts = [
        "/* Generated from design/tokens.json — run: python design/generate.py */",
        css_vars_block(":root", {
            "font-sans": sans_css,
            "font-mono": mono_css,
            "r-sm": f"{tok['radius']['sm']}px",
            "r-md": f"{tok['radius']['md']}px",
            "r-lg": f"{tok['radius']['lg']}px",
            "dur": f"{tok['motion']['dur_ms']}ms",
        }),
        css_vars_block(':root, :root[data-theme="dark"]', {**tok["themes"]["dark"], "color-scheme": "dark"}),
        css_vars_block(':root[data-theme="light"]', {**tok["themes"]["light"], "color-scheme": "light"}),
    ]
    for acc_name, modes in tok["accents"].items():
        if acc_name == "titanium":
            css_parts.append(css_vars_block(
                ':root, :root[data-theme="dark"], :root[data-theme="dark"][data-accent="titanium"], '
                ':root:not([data-theme="light"])[data-accent="titanium"]', modes["dark"]))
            css_parts.append(css_vars_block(
                ':root[data-theme="light"], :root[data-theme="light"][data-accent="titanium"]', modes["light"]))
        else:
            css_parts.append(css_vars_block(f':root[data-theme="dark"][data-accent="{acc_name}"]', modes["dark"]))
            css_parts.append(css_vars_block(f':root[data-theme="light"][data-accent="{acc_name}"]', modes["light"]))
    out_css = os.path.join(ROOT, "server", "ui", "tokens.css")
    with open(out_css, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(css_parts) + "\n")

    # 2. desktop/src/tokens.ts
    def merge(mode, accent="titanium"):
        return {**tok["themes"][mode], **tok["accents"][accent][mode]}

    ts = {
        "dark": merge("dark", "titanium"),
        "light": merge("light", "titanium"),
        "darkIce": merge("dark", "ice"),
        "lightIce": merge("light", "ice"),
        "radius": tok["radius"],
        "motion": tok["motion"],
        "fontSans": tok["fonts"]["sans"][0],
        "fontMono": tok["fonts"]["mono"][0],
    }
    ts_lines = [
        "// Generated from design/tokens.json — run: python design/generate.py",
        "export interface Palette {",
    ]
    for k in ts["dark"]:
        ts_lines.append(f'  "{k}": string;')
    ts_lines += [
        "}",
        f"export const TOKENS = {json.dumps(ts, indent=2)} as const;",
        "",
    ]
    out_ts = os.path.join(ROOT, "desktop", "src", "tokens.ts")
    os.makedirs(os.path.dirname(out_ts), exist_ok=True)
    with open(out_ts, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(ts_lines))

    # 3. desktop/nsh.json theme cssVars (shadcn mapping for nsh native widgets)
    nsh_path = os.path.join(ROOT, "desktop", "nsh.json")
    with open(nsh_path, encoding="utf-8") as f:
        nsh = json.load(f)

    def nsh_vars(mode):
        t = merge(mode, "titanium")
        return {
            "background": t["bg"],
            "foreground": t["fg"],
            "card": t["surface"],
            "card-foreground": t["fg"],
            "popover": t["surface"],
            "popover-foreground": t["fg"],
            "primary": t["accent-solid"],
            "primary-foreground": t["accent-fg"],
            "secondary": t["surface-2"],
            "secondary-foreground": t["fg"],
            "muted": t["surface-2"],
            "muted-foreground": t["fg-2"],
            "accent": t["surface-3"],
            "accent-foreground": t["fg"],
            "destructive": t["err"],
            "border": t["line"],
            "input": t["line-strong"],
            "ring": t["accent"],
            "radius": f"{tok['radius']['md']}px",
            "sidebar": t["bg-side"],
            "sidebar-foreground": t["fg"],
            "sidebar-primary": t["accent-solid"],
            "sidebar-primary-foreground": t["accent-fg"],
            "sidebar-accent": t["surface-3"],
            "sidebar-accent-foreground": t["fg"],
            "sidebar-border": t["line"],
            "sidebar-ring": t["accent"],
            "chart-1": t["accent"],
            "chart-2": t["chart-2"],
            "chart-3": t["ok"],
            "chart-4": t["warn"],
            "chart-5": t["err"],
        }

    nsh["theme"] = {"cssVars": {"light": nsh_vars("light"), "dark": nsh_vars("dark")}}
    with open(nsh_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nsh, f, indent=2)
        f.write("\n")

    print("Generated:", out_css, out_ts, nsh_path)


if __name__ == "__main__":
    generate()
