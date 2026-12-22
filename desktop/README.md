# Whizzfer Desktop (Native Shell / `nsh`)

Native desktop application for `whizzfer` on **macOS (Apple Silicon)**, **Windows x64**, and **Linux x64**, built with [Native Shell (`nsh`)](https://nsh.dev) (Rust + GPUI + TypeScript/TSX) in full visual and functional parity with the Web UI (`server/ui/`).

## Layout

- `App.tsx` — main desktop shell (collapsible sidebar, unified Apple Silicon / multi-GPU hardware meters, live cluster badge, command palette `⌘K` / `Ctrl+K`, clean shutdown).
- `src/views/` — 10 views:
  - `OverviewView.tsx` — live decode/prefill telemetry, cluster status strip, deployments list, and OpenAI client snippets.
  - `DeploymentsView.tsx` & `DeploymentDetailView.tsx` — deployment lifecycle, live MLX speculative mode switcher (`auto`/`spec`/`ngram`/`plain`), drafting/n-gram/zero-replay/batching telemetry, cluster placement, live settings, and logs.
  - `NewDeploymentView.tsx` — macOS-first Local MLX & Whizzfer Cluster wizard (installed HF model & draft pickers, speculative & batching controls, live cluster planner) plus CUDA catalog support.
  - `ClusterView.tsx` — native multi-Mac pairing, Bonjour (`NWBrowser`) discovery, Thunderbolt link-local IP vs LAN fallback status, wired RAM / SSD caps, reboot-safe `tuning.plist`, and link micro-benchmarks.
  - `ModelsView.tsx` — Apple Silicon MLX catalog + automatic `~/.cache/huggingface/hub` discovery, local & pooled cluster fit checks, resumable HF downloads, and optional CUDA catalog tab.
  - `SessionsView.tsx` & `PlaygroundView.tsx` — active / RAM / SSD-parked KV session management, streaming chat with live MLX mode switching and per-reply speculative/batching metrics.
  - `SettingsView.tsx` & `SystemView.tsx` — API keys, network/Tailscale hosts, storage, unified memory / throughput charts, MLX package versions, and machine checks.
- `src/api.ts`, `src/theme.ts`, `src/components/` — typed HTTP/SSE client, native macOS/Windows font & theme tokens, `SettingsForm`, `Shared`, `CommandPalette`, and `Ui` primitives.
- `ext/whizzfer-native/` — native Rust + Objective-C host module (`ServerHost`) managing bundled server lifecycle (`WHIZZFER_UI_PORT` override, default `8093`), native macOS `NWBrowser` Bonjour peer discovery (`_whizzfer._tcp`), file/folder pickers, clipboard, and disk checks.

## Development & Packaging

From `desktop/`:

```bash
nsh check      # Rust cargo check + TypeScript type-check
nsh test       # Headless UI tests (App.test.tsx)
nsh run        # Live dev window (uses repo .venv Python)
```

From the repository root:

- **macOS (Apple Silicon):** `./build_desktop_macos.sh` → `dist/Whizzfer-macOS/Whizzfer.app` (bundles `server/` including `server/cluster/`, injects Local Network & Bonjour `Info.plist` keys, ad-hoc codesigns).
- **Windows x64:** `.\build_desktop.bat` → `dist\WhizzferDesktop\Whizzfer.exe` (bundles server, CUDA engine DLLs, and portable Python runtime).
- **Linux x64:** `./build_desktop.sh` → portable GTK 4 desktop + headless server archive.
