#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained portable Linux x64 bundle for Modelator (Desktop GUI + Headless Server).
#
# Usage:
#   ./build_desktop.sh [--release] [--version 1.0.0] [--keep-python] [--server-only]
#
# Output:
#   dist/Modelator-Linux/                          (portable directory)
#   dist/release/Modelator-v<ver>-Linux-x64-Portable.tar.gz  (with --release)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_NAME="Modelator-Linux"
DIST="$REPO/dist/$DIST_NAME"
STAGE="$REPO/dist/_nsh_stage_linux"
OUT_RELEASE="$REPO/dist/release"

KEEP_PY=0
RELEASE_MODE=0
SERVER_ONLY=0
APP_VERSION=""

while [ $# -gt 0 ]; do
    case "$1" in
        --keep-python) KEEP_PY=1; shift ;;
        --release)     RELEASE_MODE=1; shift ;;
        --server-only) SERVER_ONLY=1; shift ;;
        --version)     APP_VERSION="${2:-}"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--release] [--version X.Y.Z] [--keep-python] [--server-only]"
            exit 0
            ;;
        *) shift ;;
    esac
done

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$HOME/.nsh/bin:$PATH"
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    export CARGO_TARGET_DIR="$HOME/.cache/modelator-linux-target"
fi

# Resolve version from desktop/nsh.json when --version is not given
if [ -z "$APP_VERSION" ]; then
    APP_VERSION="$(python3 -c 'import json; print(json.load(open("'"$REPO/desktop/nsh.json"'"))["version"])')"
fi
NSH_VER="${APP_VERSION%%-*}"

# Verify engine shared libraries exist
if [ ! -f "$REPO/build/libmodelator.so" ] || [ ! -f "$REPO/build_m5/libm5.so" ] || [ ! -f "$REPO/build_mg/libmg.so" ]; then
    echo "[error] Linux CUDA engine binaries not found (build/libmodelator.so, build_m5/libm5.so, and/or build_mg/libmg.so)."
    echo "        Build them first with: ./build.sh && ./build_m5.sh && ./build_mg.sh"
    exit 1
fi

if [ "$SERVER_ONLY" -eq 0 ]; then
    if ! command -v nsh >/dev/null 2>&1; then
        echo "[error] nsh CLI not found. Install from https://nsh.dev (or pass --server-only for headless bundle)."
        exit 1
    fi

    echo "=== [1/5] Packaging Native Shell Linux Desktop App (v$APP_VERSION) ==="
    rm -rf "$STAGE"
    # Clean stale cross-OS generated .nsh/rust manifests if present (e.g. shared WSL2 checkout)
    if [ -d "$REPO/desktop/.nsh/rust" ] && grep -rnE '[A-Za-z]:\\' "$REPO/desktop/.nsh/rust" >/dev/null 2>&1; then
        echo "Cleaning stale Windows paths from desktop/.nsh/rust..."
        rm -rf "$REPO/desktop/.nsh/rust"
    fi
    (
        cd "$REPO/desktop"
        nsh package --target linux --app-version "$NSH_VER" --out "$STAGE"
    )
    if [ ! -f "$STAGE/Modelator/Modelator" ]; then
        echo "[error] nsh package did not produce $STAGE/Modelator/Modelator"
        exit 1
    fi
else
    echo "=== [1/5] Skipping GTK4 Desktop Packaging (--server-only) ==="
fi

echo "=== [2/5] Assembling Self-Contained Portable Folder: $DIST ==="
if [ "$RELEASE_MODE" -eq 1 ] && [ "$KEEP_PY" -eq 0 ]; then
    rm -rf "$DIST"
fi
mkdir -p "$DIST"

if [ "$SERVER_ONLY" -eq 0 ]; then
    cp -a "$STAGE/Modelator/." "$DIST/"
    chmod +x "$DIST/Modelator"
    mkdir -p "$DIST/nsh"
    if [ -f "$REPO/desktop/assets/icon.svg" ] && [ ! -f "$DIST/nsh/icon.svg" ]; then
        cp -f "$REPO/desktop/assets/icon.svg" "$DIST/nsh/icon.svg"
    fi
fi

echo "=== [3/5] Copying Bundled Server, CUDA Engine Libraries, and Data Tables ==="
rm -rf "$DIST/server"
mkdir -p "$DIST/server"
tar -C "$REPO/server" \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    -cf - . | tar -C "$DIST/server" -xf -

mkdir -p "$DIST/build" "$DIST/build_m5" "$DIST/build_mg" "$DIST/data"
cp -f "$REPO/build/libmodelator.so" "$DIST/build/"
[ -f "$REPO/build/modelator" ] && cp -f "$REPO/build/modelator" "$DIST/build/" && chmod +x "$DIST/build/modelator"

cp -f "$REPO/build_m5/libm5.so" "$DIST/build_m5/"
[ -f "$REPO/build_m5/m5" ] && cp -f "$REPO/build_m5/m5" "$DIST/build_m5/" && chmod +x "$DIST/build_m5/m5"

cp -f "$REPO/build_mg/libmg.so" "$DIST/build_mg/"
[ -f "$REPO/build_mg/mg" ] && cp -f "$REPO/build_mg/mg" "$DIST/build_mg/" && chmod +x "$DIST/build_mg/mg"

[ -f "$REPO/data/m5_hot_counts.bin" ] && cp -f "$REPO/data/m5_hot_counts.bin" "$DIST/data/"
[ -f "$REPO/data/m5_draft_vocab.bin" ] && cp -f "$REPO/data/m5_draft_vocab.bin" "$DIST/data/"

[ -f "$REPO/LICENSE" ] && cp -f "$REPO/LICENSE" "$DIST/"
[ -f "$REPO/THIRD_PARTY_NOTICES.md" ] && cp -f "$REPO/THIRD_PARTY_NOTICES.md" "$DIST/"

if [ "$RELEASE_MODE" -eq 1 ]; then
    rm -f "$DIST/modelator.json"
fi

# Generate headless server launcher (works without GTK4 / display server)
cat > "$DIST/modelator-server" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

# Resolve symlinks so ~/.local/bin/modelator-server locates its installation directory
SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
    DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null 2>&1 && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    [[ "$SOURCE" != /* ]] && SOURCE="$DIR/$SOURCE"
done
DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null 2>&1 && pwd)"

export PYTHONUNBUFFERED=1
if [ -z "${MODELATOR_CONFIG:-}" ]; then
    if [ -f "$DIR/.installed" ] || [ ! -w "$DIR" ]; then
        CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/modelator"
        mkdir -p "$CFG_DIR"
        export MODELATOR_CONFIG="$CFG_DIR/modelator.json"
    else
        export MODELATOR_CONFIG="$DIR/modelator.json"
    fi
fi

exec "$DIR/runtime/python/bin/python3" -I -u "$DIR/server/ui_server.py" "$@"
EOF
chmod +x "$DIST/modelator-server"

# Generate optional 1-command per-user installer & uninstaller
cat > "$DIST/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${HOME}/.local"
UNINSTALL=0

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)    PREFIX="${2:-}"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--prefix ~/.local] [--uninstall]"
            exit 0
            ;;
        *) shift ;;
    esac
done

APP_DIR="$PREFIX/share/modelator"
BIN_DIR="$PREFIX/bin"
DESKTOP_DIR="$PREFIX/share/applications"
ICON_DIR="$PREFIX/share/icons/hicolor/scalable/apps"
APP_ID="com.miyurusagarage.modelator"

if [ "$UNINSTALL" -eq 1 ]; then
    echo "Removing Modelator from $PREFIX..."
    rm -rf "$APP_DIR"
    rm -f "$BIN_DIR/modelator" "$BIN_DIR/modelator-server"
    rm -f "$DESKTOP_DIR/$APP_ID.desktop" "$ICON_DIR/$APP_ID.svg"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
    echo "Done. Your config remains untouched at ${XDG_CONFIG_HOME:-$HOME/.config}/modelator/modelator.json"
    exit 0
fi

echo "Installing Modelator into $APP_DIR..."
mkdir -p "$PREFIX/share" "$BIN_DIR"
rm -rf "$APP_DIR"
cp -a "$SRC_DIR" "$APP_DIR"
touch "$APP_DIR/.installed"
chmod +x "$APP_DIR/modelator-server"
ln -sfn "$APP_DIR/modelator-server" "$BIN_DIR/modelator-server"

if [ -f "$APP_DIR/Modelator" ]; then
    chmod +x "$APP_DIR/Modelator"
    ln -sfn "$APP_DIR/Modelator" "$BIN_DIR/modelator"
    mkdir -p "$DESKTOP_DIR" "$ICON_DIR"
    if [ -f "$APP_DIR/nsh/icon.svg" ]; then
        cp -f "$APP_DIR/nsh/icon.svg" "$ICON_DIR/$APP_ID.svg"
    fi
    cat > "$DESKTOP_DIR/$APP_ID.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Modelator
Comment=Local GPU LLM Inference Server & Control Plane
Exec=$APP_DIR/Modelator
Icon=$APP_ID
StartupWMClass=$APP_ID
Terminal=false
Categories=Development;Utility;
DESK
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
    command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$PREFIX/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo ""
echo "Modelator installed successfully!"
echo "  Config file : ${XDG_CONFIG_HOME:-$HOME/.config}/modelator/modelator.json"
if [ -f "$APP_DIR/Modelator" ]; then
    echo "  Desktop GUI : modelator  (or launch 'Modelator' from your application menu)"
fi
echo "  Headless UI : modelator-server [--host 0.0.0.0 --port 8093]"
echo "  Uninstall   : $APP_DIR/install.sh --uninstall"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
        echo ""
        echo "Note: $BIN_DIR is not in your PATH yet. Add this to ~/.bashrc or ~/.zshrc:"
        echo "  export PATH=\"$BIN_DIR:\$PATH\""
        ;;
esac
EOF
chmod +x "$DIST/install.sh"

# Generate quick-start README inside the portable bundle
cat > "$DIST/README-Linux.txt" <<EOF
Modelator v${APP_VERSION} (Linux x64 Portable)
==============================================

No Python or CUDA Toolkit installation is required — only an NVIDIA Linux driver
(and GTK 4.14+ for the native desktop window; headless server mode needs no GUI).

1. Run immediately (portable, zero installation)
   - Desktop App : ./Modelator
   - Headless/Web: ./modelator-server --port 8093
     (Then open http://127.0.0.1:8093 in a browser, or pass --host 0.0.0.0 for LAN)

2. Optional: Install to your app launcher & ~/.local/bin
   ./install.sh
   (Config is then stored in ~/.config/modelator/modelator.json so upgrades keep your settings.)
   To uninstall later:
   ~/.local/share/modelator/install.sh --uninstall

3. Requirements
   - Linux x86_64 (glibc 2.39+ / Ubuntu 24.04+, Fedora 40+, Debian 13+, Arch, Mint 22+)
   - NVIDIA GPU driver (RTX 30xx / 40xx / 50xx)
   - For ./Modelator GUI: GTK 4.14+ (standard on modern GNOME/Ubuntu/Fedora/Arch desktops)
EOF

echo "=== [4/5] Building Isolated Portable Linux Python 3.12 Runtime ==="
if [ "$KEEP_PY" -eq 1 ] && [ -x "$DIST/runtime/python/bin/python3" ]; then
    echo "Keeping existing portable Python runtime (--keep-python)."
else
    python3 "$REPO/server/pack_portable_python.py" \
        "$DIST/runtime/python" \
        --requirements "$REPO/requirements.txt"
fi

echo "=== [5/5] Verifying Portable Bundle ==="
PY_BIN="$DIST/runtime/python/bin/python3"
env -i PATH=/usr/bin:/bin HOME=/tmp LANG=C.UTF-8 \
    "$PY_BIN" -I -u -c "
import sys, ctypes
sys.path.insert(0, '$DIST/server')
import settings, hf_download, httpguard, serve, serve_m5, serve_mg, ui_server
q = ctypes.CDLL('$DIST/build/libmodelator.so')
m = ctypes.CDLL('$DIST/build_m5/libm5.so')
g = ctypes.CDLL('$DIST/build_mg/libmg.so')
assert q.mdl_version() >= 10, f'unexpected qwen version {q.mdl_version()}'
assert m.m5_version() >= 2, f'unexpected m5 version {m.m5_version()}'
assert g.mg_version() >= 1, f'unexpected mg version {g.mg_version()}'
print('BUNDLE_VERIFY_OK', 'qwen_api=' + str(q.mdl_version()), 'm5_api=' + str(m.m5_version()), 'mg_api=' + str(g.mg_version()))
"

rm -rf "$STAGE"

if [ "$RELEASE_MODE" -eq 1 ]; then
    mkdir -p "$OUT_RELEASE"
    if [ "$SERVER_ONLY" -eq 1 ]; then
        ARCHIVE_NAME="Modelator-v${APP_VERSION}-Linux-x64-Server.tar.gz"
    else
        ARCHIVE_NAME="Modelator-v${APP_VERSION}-Linux-x64-Portable.tar.gz"
    fi
    ARCHIVE_PATH="$OUT_RELEASE/$ARCHIVE_NAME"
    echo "Creating release archive: $ARCHIVE_PATH ..."
    tar -C "$REPO/dist" -czf "$ARCHIVE_PATH" "$DIST_NAME"
    (
        cd "$OUT_RELEASE"
        sha256sum "$ARCHIVE_NAME" > SHA256SUMS-linux.txt
    )
    ls -lh "$ARCHIVE_PATH"
    cat "$OUT_RELEASE/SHA256SUMS-linux.txt"
fi

echo ""
echo "[ok] Portable Linux Modelator bundle built at:"
echo "     $DIST"
if [ "$SERVER_ONLY" -eq 0 ]; then
    echo "     Desktop GUI : $DIST/Modelator"
fi
echo "     Server CLI  : $DIST/modelator-server"
