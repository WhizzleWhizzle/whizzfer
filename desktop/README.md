# Modelator Desktop (Native Shell / `nsh`)

Native Windows desktop application for `modelator` built with [Native Shell (`nsh`)](https://nsh.dev) (Rust + Direct3D11/GPUI + TypeScript/TSX).

## Layout

- `App.tsx` — main desktop shell (persistent sidebar, dual-model switcher, live GPU/RAM telemetry strip, clean window/app shutdown).
- `src/views/` — `ChatView.tsx`, `ModelsView.tsx`, `SettingsView.tsx`, `TelemetryView.tsx`, `DiagnosticsView.tsx`.
- `src/api.ts`, `src/theme.ts`, `src/components/Ui.tsx` — typed HTTP/SSE client, dark engineering design tokens, and reactive UI primitives.
- `ext/modelator-native/src/lib.rs` — native Rust host module (`ServerHost`) managing the bundled server lifecycle (`CREATE_NO_WINDOW` + Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), native Windows Explorer folder/file pickers (`rfd`), clipboard, Explorer/URL openers, and target-drive free-space checks.
- `assets/icon.svg` — embedded Windows app icon.

## Development & Packaging

From `desktop/`:

```powershell
nsh check      # Rust cargo check + TypeScript 7 type-check
nsh test       # Headless UI tests (App.test.tsx)
nsh run        # Live dev window (uses repo .venv/Scripts/python.exe)
```

From the repository root, to assemble the self-contained portable Windows bundle (`dist\ModelatorDesktop\Modelator.exe` with bundled server, engine DLLs, data tables, and isolated portable Python runtime):

```powershell
.\build_desktop.bat
```
