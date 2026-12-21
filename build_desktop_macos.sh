#!/usr/bin/env bash
# Build the lightweight native macOS Whizzfer.app bundle (Apple Silicon / arm64).
# Uses a local .venv / uv-managed Python environment rather than bundling a portable Python runtime.
#
# Usage:
#   ./build_desktop_macos.sh [--version 1.2.0] [--sign "-"] [--skip-venv]
set -euo pipefail
cd "$(dirname "$0")"

REPO="$(pwd)"
VERSION="${WHIZZFER_VERSION:-}"
SIGN_ID="-"
SKIP_VENV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --sign) SIGN_ID="$2"; shift 2 ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "build_desktop_macos.sh: must be run on macOS" >&2
  exit 1
fi

if ! command -v nsh >/dev/null 2>&1; then
  echo "build_desktop_macos.sh: 'nsh' CLI not found on PATH (install from https://nsh.dev)" >&2
  exit 1
fi

if [[ -z "$VERSION" ]]; then
  VERSION="$(python3 -c 'import json; print(json.load(open("desktop/nsh.json"))["version"])')"
fi

STAGE="$REPO/dist/_nsh_stage_macos"
OUT_DIR="$REPO/dist/Whizzfer-macOS"
rm -rf "$STAGE" "$OUT_DIR"
mkdir -p "$STAGE" "$OUT_DIR"

echo "==> Packaging Whizzfer.app v$VERSION via nsh..."
ICON_ARGS=()
# nsh package expects a PNG icon on macOS if available; generate a temporary 1024x1024 PNG if rsvg-convert/sips/qlmanage is available
ICON_PNG="$STAGE/icon_1024.png"
if [[ -f desktop/assets/icon.png ]]; then
  ICON_ARGS=(--icon "$REPO/desktop/assets/icon.png")
elif command -v rsvg-convert >/dev/null 2>&1; then
  rsvg-convert -w 1024 -h 1024 "$REPO/desktop/assets/icon.svg" -o "$ICON_PNG"
  ICON_ARGS=(--icon "$ICON_PNG")
elif command -v qlmanage >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
  qlmanage -t -s 1024 -o "$STAGE" "$REPO/desktop/assets/icon.svg" >/dev/null 2>&1 || true
  if [[ -f "$STAGE/icon.svg.png" ]]; then
    mv "$STAGE/icon.svg.png" "$ICON_PNG"
    ICON_ARGS=(--icon "$ICON_PNG")
  fi
fi

(
  cd "$REPO/desktop"
  nsh package --target macos --app-version "$VERSION" --sign "$SIGN_ID" ${ICON_ARGS[@]+"${ICON_ARGS[@]}"} --out "$STAGE" .
)

APP_SRC="$(find "$STAGE" -maxdepth 3 -name '*.app' -type d | head -n 1)"
if [[ -z "$APP_SRC" || ! -d "$APP_SRC" ]]; then
  echo "build_desktop_macos.sh: could not locate packaged .app under $STAGE" >&2
  exit 1
fi

APP_DST="$OUT_DIR/Whizzfer.app"
cp -R "$APP_SRC" "$APP_DST"

RES_DIR="$APP_DST/Contents/Resources"
mkdir -p "$RES_DIR"

echo "==> Copying Whizzfer server & lightweight .venv launcher into $RES_DIR..."
rm -rf "$RES_DIR/server"
cp -R "$REPO/server" "$RES_DIR/server"
rm -f "$RES_DIR/server/serve_exo.py"
find "$RES_DIR/server" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$RES_DIR/server" -name "*.pyc" -delete 2>/dev/null || true

if [[ -d "$RES_DIR/server/cluster" && -f "$RES_DIR/server/serve_mlx_cluster.py" ]]; then
  echo "==> Bundled Whizzfer Cluster modules (server/cluster/ and server/serve_mlx_cluster.py)."
else
  echo "==> Note: server/cluster/ or server/serve_mlx_cluster.py not yet present in $RES_DIR/server."
fi

INFO_PLIST="$APP_DST/Contents/Info.plist"
if [[ -f "$INFO_PLIST" ]]; then
  echo "==> Injecting Local Network Privacy, Bonjour, and bundle ID keys into Info.plist..."
  python3 - "$INFO_PLIST" "$VERSION" <<'PYEOF'
import plistlib
import sys

plist_path = sys.argv[1]
version = sys.argv[2]
with open(plist_path, "rb") as f:
    data = plistlib.load(f)

data["CFBundleIdentifier"] = "com.whizzfer.desktop"
data["CFBundleShortVersionString"] = version
data["NSLocalNetworkUsageDescription"] = (
    "Whizzfer discovers and connects to Apple Silicon Macs on your local network "
    "and Thunderbolt links for distributed MLX inference."
)
bonjour = list(data.get("NSBonjourServices") or [])
if "_whizzfer._tcp" not in bonjour:
    bonjour.append("_whizzfer._tcp")
data["NSBonjourServices"] = bonjour

with open(plist_path, "wb") as f:
    plistlib.dump(data, f, sort_keys=True)
PYEOF
else
  echo "build_desktop_macos.sh: warning: Info.plist not found at $INFO_PLIST" >&2
fi

cp "$REPO/requirements.txt" "$RES_DIR/requirements.txt"
if [[ -f "$REPO/requirements-mlx.txt" ]]; then
  cp "$REPO/requirements-mlx.txt" "$RES_DIR/requirements-mlx.txt"
fi
cp "$REPO/start-whizzfer.sh" "$OUT_DIR/start-whizzfer.sh"
chmod +x "$OUT_DIR/start-whizzfer.sh"

cat > "$OUT_DIR/setup-venv.sh" <<'EOF'
#!/usr/bin/env bash
# Set up the local .venv for Whizzfer.app (run once on Apple Silicon macOS).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
RES="$DIR/Whizzfer.app/Contents/Resources"
VENV="$RES/.venv"

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV"
  REQ=(-r "$RES/requirements.txt")
  [[ -f "$RES/requirements-mlx.txt" ]] && REQ+=(-r "$RES/requirements-mlx.txt")
  uv pip install --python "$VENV/bin/python3" "${REQ[@]}"
else
  python3 -m venv "$VENV"
  "$VENV/bin/python3" -m pip install --upgrade pip
  REQ=(-r "$RES/requirements.txt")
  [[ -f "$RES/requirements-mlx.txt" ]] && REQ+=(-r "$RES/requirements-mlx.txt")
  "$VENV/bin/python3" -m pip install "${REQ[@]}"
fi
echo "Whizzfer macOS .venv ready at $VENV"
EOF
chmod +x "$OUT_DIR/setup-venv.sh"

# Re-sign ad-hoc after copying resources into Contents/Resources so Gatekeeper/local launch is valid
if [[ -n "$SIGN_ID" ]]; then
  codesign --force --deep --sign "$SIGN_ID" "$APP_DST"
fi

if [[ "$SKIP_VENV" == "0" ]]; then
  echo "==> Verifying .venv layout hook (use ./dist/Whizzfer-macOS/setup-venv.sh or repo .venv)..."
fi

ARCHIVE="$REPO/dist/Whizzfer-v${VERSION}-macOS-arm64.tar.gz"
tar -C "$OUT_DIR" -czf "$ARCHIVE" Whizzfer.app setup-venv.sh start-whizzfer.sh
shasum -a 256 "$ARCHIVE" > "${ARCHIVE}.sha256"

echo "==> Built macOS bundle:"
echo "    App:     $APP_DST"
echo "    Archive: $ARCHIVE"
cat "${ARCHIVE}.sha256"
