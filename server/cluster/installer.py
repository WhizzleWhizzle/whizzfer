"""Worker one-liner installer script, optional macOS tuning plist, and runtime bundle packager."""
from __future__ import annotations

import hashlib
import io
import os
import shlex
import tarfile
from xml.sax.saxutils import escape as xml_escape

BUNDLE_SERVER_FILES = (
    "serve_mlx_cluster.py",
    "mlx_spec.py",
    "mlx_gdn_checkpoint.py",
    "mlx_batch.py",
    "chat_parse.py",
    "responses_api.py",
    "settings.py",
    "httpguard.py",
)


def render_installer_script(
    primary_url: str,
    token: str = "",
    mlx_version: str = "0.33.0",
    mlx_lm_version: str = "0.32.2",
) -> str:
    """Render a POSIX/bash `curl | bash` installer script for a Secondary Mac worker."""
    q_url = shlex.quote(str(primary_url or "").rstrip("/"))
    q_tok = shlex.quote(str(token or "").strip())
    q_mlx = shlex.quote(str(mlx_version or "0.33.0").strip())
    q_mlx_lm = shlex.quote(str(mlx_lm_version or "0.32.2").strip())

    return f"""#!/usr/bin/env bash
set -euo pipefail

PRIMARY_URL={q_url}
PAIR_TOKEN={q_tok}
MLX_VERSION={q_mlx}
MLX_LM_VERSION={q_mlx_lm}

WORKER_HOME="${{WHIZZFER_WORKER_HOME:-$HOME/.whizzfer-worker}}"
VENV_DIR="$WORKER_HOME/.venv"
RUNTIME_DIR="$WORKER_HOME/runtime"
BIN_DIR="$WORKER_HOME/bin"
APP_DIR="$HOME/Applications/WhizzferWorker.app"

echo "==> Installing Whizzfer Cluster Worker into $WORKER_HOME"
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Warning: Whizzfer MLX Cluster Worker is optimized for Apple Silicon (macOS arm64)." >&2
fi

mkdir -p "$WORKER_HOME" "$RUNTIME_DIR" "$BIN_DIR" "$HOME/Applications"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${{PATH:-}}"
if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "==> Creating Python virtualenv pinned to mlx==$MLX_VERSION mlx-lm==$MLX_LM_VERSION"
if [ ! -d "$VENV_DIR" ]; then
  uv venv --python 3.12 "$VENV_DIR" || uv venv "$VENV_DIR"
fi
uv pip install --python "$VENV_DIR/bin/python" --upgrade \\
  "mlx==$MLX_VERSION" \\
  "mlx-lm==$MLX_LM_VERSION"

echo "==> Downloading worker runtime bundle from $PRIMARY_URL"
TMP_BUNDLE="$(mktemp /tmp/whizzfer-bundle.XXXXXX.tar.gz)"
TMP_HDR="$(mktemp /tmp/whizzfer-hdr.XXXXXX)"
trap 'rm -f "$TMP_BUNDLE" "$TMP_HDR"' EXIT

curl -fsSLk -D "$TMP_HDR" "$PRIMARY_URL/cluster/worker-bundle.tar.gz" -o "$TMP_BUNDLE"

EXPECTED_SHA="$(awk 'tolower($1)=="x-whizzfer-bundle-sha256:" {{gsub(/\\r/,"",$2); print tolower($2)}}' "$TMP_HDR" | tail -n1)"
if [ -n "$EXPECTED_SHA" ] && command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "$TMP_BUNDLE" | awk '{{print tolower($1)}}')"
  if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "Error: worker bundle SHA-256 mismatch ($ACTUAL_SHA != $EXPECTED_SHA)" >&2
    exit 1
  fi
fi

STAGE_DIR="$WORKER_HOME/runtime.new.$$"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
tar -xzf "$TMP_BUNDLE" -C "$STAGE_DIR"
rm -rf "$RUNTIME_DIR"
mv "$STAGE_DIR" "$RUNTIME_DIR"

cat > "$BIN_DIR/whizzfer-worker" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${{PATH:-}}"
WORKER_HOME="${{WHIZZFER_WORKER_HOME:-$HOME/.whizzfer-worker}}"
export PYTHONPATH="$WORKER_HOME/runtime:${{PYTHONPATH:-}}"
exec "$WORKER_HOME/.venv/bin/python" -m server.cluster.worker "$@"
EOF
chmod +x "$BIN_DIR/whizzfer-worker"

echo "==> Creating ad-hoc signed helper app bundle at $APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS"
cat > "$APP_DIR/Contents/MacOS/WhizzferWorker" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${{PATH:-}}"
WORKER_HOME="${{WHIZZFER_WORKER_HOME:-$HOME/.whizzfer-worker}}"
export PYTHONPATH="$WORKER_HOME/runtime:${{PYTHONPATH:-}}"
exec "$WORKER_HOME/.venv/bin/python" -m server.cluster.worker serve
EOF
chmod +x "$APP_DIR/Contents/MacOS/WhizzferWorker"

cat > "$APP_DIR/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>WhizzferWorker</string>
  <key>CFBundleIdentifier</key>
  <string>com.whizzfer.worker</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>WhizzferWorker</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSLocalNetworkUsageDescription</key>
  <string>Whizzfer Worker communicates with your Primary Mac over Thunderbolt and local network to run distributed MLX models.</string>
  <key>NSBonjourServices</key>
  <array>
    <string>_whizzfer._tcp</string>
  </array>
</dict>
</plist>
EOF

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
fi

if [ -n "$PAIR_TOKEN" ]; then
  echo "==> Pairing with Primary ($PRIMARY_URL) and starting worker..."
  "$BIN_DIR/whizzfer-worker" join "$PRIMARY_URL" --token "$PAIR_TOKEN" --serve
else
  echo "==> Installed! Run the following command with a 6-digit pairing code from Whizzfer:"
  echo "    $BIN_DIR/whizzfer-worker join $PRIMARY_URL --token <6-DIGIT-CODE> --serve"
fi
"""


def render_worker_launch_agent_plist(home_dir: str) -> str:
    """Render a user LaunchAgent plist for WhizzferWorker.app with /usr/sbin:/sbin in PATH."""
    home = xml_escape(str(home_dir or "").rstrip("/"))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>Label</key>\n"
        "  <string>com.whizzfer.worker</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"    <string>{home}/Applications/WhizzferWorker.app/Contents/MacOS/WhizzferWorker</string>\n"
        "  </array>\n"
        "  <key>EnvironmentVariables</key>\n"
        "  <dict>\n"
        "    <key>PATH</key>\n"
        "    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>\n"
        "  </dict>\n"
        "  <key>RunAtLoad</key>\n"
        "  <true/>\n"
        "  <key>KeepAlive</key>\n"
        "  <true/>\n"
        "  <key>StandardOutPath</key>\n"
        f"  <string>{home}/.whizzfer-worker/logs/worker.out.log</string>\n"
        "  <key>StandardErrorPath</key>\n"
        f"  <string>{home}/.whizzfer-worker/logs/worker.err.log</string>\n"
        "</dict>\n"
        "</plist>\n"
    )


def render_tuning_plist(wired_limit_mb: int = 0, disable_bridge0: bool = False) -> str:
    """Render an optional `/Library/LaunchDaemons/com.whizzfer.tuning.plist` for dedicated Macs."""
    cmds: list[str] = []
    limit_mb = int(wired_limit_mb or 0)
    if limit_mb > 0:
        cmds.append(f"/usr/sbin/sysctl -w iogpu.wired_limit_mb={limit_mb}")
    if disable_bridge0:
        cmds.append("/sbin/ifconfig bridge0 down || true")
    if not cmds:
        cmds.append("/usr/bin/true")
    shell_cmd = xml_escape(" && ".join(cmds))

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>Label</key>\n"
        "  <string>com.whizzfer.tuning</string>\n"
        "  <key>RunAtLoad</key>\n"
        "  <true/>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        "    <string>/bin/sh</string>\n"
        "    <string>-c</string>\n"
        f"    <string>{shell_cmd}</string>\n"
        "  </array>\n"
        "  <key>StandardOutPath</key>\n"
        "  <string>/var/log/whizzfer-tuning.log</string>\n"
        "  <key>StandardErrorPath</key>\n"
        "  <string>/var/log/whizzfer-tuning.log</string>\n"
        "</dict>\n"
        "</plist>\n"
    )


def build_worker_bundle_tarball(repo_root: str) -> tuple[bytes, str]:
    """Package `server/cluster/` and core MLX worker modules into a deterministic `.tar.gz`."""
    root = os.path.abspath(repo_root)
    server_dir = os.path.join(root, "server")
    cluster_dir = os.path.join(server_dir, "cluster")

    entries: list[tuple[str, bytes]] = []

    # Ensure `server` is importable as a package inside `~/.whizzfer-worker/runtime`
    server_init = os.path.join(server_dir, "__init__.py")
    if os.path.isfile(server_init):
        with open(server_init, "rb") as f:
            entries.append(("server/__init__.py", f.read()))
    else:
        entries.append(("server/__init__.py", b""))

    if os.path.isdir(cluster_dir):
        for dirpath, dirnames, filenames in os.walk(cluster_dir):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not d.startswith("."))
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                with open(full, "rb") as f:
                    entries.append((rel, f.read()))

    for fname in BUNDLE_SERVER_FILES:
        full = os.path.join(server_dir, fname)
        if os.path.isfile(full):
            with open(full, "rb") as f:
                entries.append((f"server/{fname}", f.read()))

    entries.sort(key=lambda item: item[0])

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for arcname, data in entries:
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mtime = 0
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))

    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()
