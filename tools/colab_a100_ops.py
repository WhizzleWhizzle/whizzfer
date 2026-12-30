#!/usr/bin/env python3
"""Endpoint-pinned Colab A100 keepalive + headless executor + chunked uploader.
Uses google-colab-cli's official client and holds a real Jupyter channels WebSocket
so Colab NEVER fires its 60-minute disconnect recycle.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("PYTHON_KEYRING_BACKEND", "keyrings.alt.file.PlaintextKeyring")

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

STATE_PATH = Path("/mnt/d/Repos/modelator_bench/colab_a100_kernel.json")


def get_pinned(endpoint: str):
    for a in state.client.list_assignments():
        if a.endpoint == endpoint:
            return a
    return None


def ensure_kernel(endpoint: str, preferred_kernel_id: str | None = None):
    import requests
    a = get_pinned(endpoint)
    if a is None:
        raise RuntimeError(f"Pinned endpoint {endpoint} not found in active assignments!")
    base = a.runtime_proxy_info.url.rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": a.runtime_proxy_info.token}
    headers = {"X-Colab-Runtime-Proxy-Token": a.runtime_proxy_info.token}

    # Check existing kernels first (retry on brief proxy slowdowns during heavy disk/GPU load)
    r = None
    for _att in range(4):
        try:
            r = requests.get(f"{base}/api/kernels", params=params, headers=headers, timeout=60)
            r.raise_for_status()
            break
        except Exception:
            if _att == 3:
                raise
            time.sleep(3)
    kernels = r.json()
    if preferred_kernel_id and any(k.get("id") == preferred_kernel_id for k in kernels):
        kid = preferred_kernel_id
    elif kernels:
        kid = kernels[0]["id"]
    else:
        cr = requests.post(f"{base}/api/kernels", params=params, headers=headers, json={"name": "python3"}, timeout=30)
        cr.raise_for_status()
        kid = cr.json()["id"]

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    d = {"endpoint": endpoint, "kernel_id": kid, "session_id": uuid.uuid4().hex}
    if STATE_PATH.exists():
        try:
            old = json.loads(STATE_PATH.read_text())
            if old.get("endpoint") == endpoint and old.get("kernel_id") == kid and old.get("session_id"):
                d["session_id"] = old["session_id"]
        except Exception:
            pass
    STATE_PATH.write_text(json.dumps(d, indent=2))
    return a, d


def cmd_keepalive(args):
    import requests
    import websocket

    a, ks = ensure_kernel(args.endpoint, args.kernel_id)
    kid = ks["kernel_id"]
    print(f"[A100-HOLD] Holding {args.endpoint} ({a.accelerator.value}) | kernel={kid}", flush=True)
    stop_ev = threading.Event()

    def ws_loop():
        sid = uuid.uuid4().hex
        while not stop_ev.is_set():
            try:
                cur = get_pinned(args.endpoint)
                if cur is None:
                    print(f"[A100-HOLD WS] Endpoint {args.endpoint} gone; stopping.", flush=True)
                    stop_ev.set()
                    break
                base_ws = cur.runtime_proxy_info.url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
                tok = cur.runtime_proxy_info.token
                ws_url = f"{base_ws}/api/kernels/{kid}/channels?session_id={sid}&authuser=0&colab-runtime-proxy-token={tok}"
                ws = websocket.create_connection(
                    ws_url,
                    header=[f"X-Colab-Runtime-Proxy-Token: {tok}"],
                    timeout=30,
                )
                print(f"[A100-HOLD WS] Live channels WebSocket connected ({args.endpoint}/{kid})!", flush=True)
                ws.settimeout(15)
                while not stop_ev.is_set():
                    try:
                        ws.recv()
                    except websocket.WebSocketTimeoutException:
                        ws.ping()
                ws.close()
            except Exception as e:
                if not stop_ev.is_set():
                    print(f"[A100-HOLD WS] Reconnecting in 5s ({e})", flush=True)
                    stop_ev.wait(5)

    t = threading.Thread(target=ws_loop, daemon=True)
    t.start()
    try:
        while not stop_ev.is_set():
            try:
                cur = get_pinned(args.endpoint)
                if cur is None:
                    print(f"[A100-HOLD] Endpoint {args.endpoint} disappeared.", flush=True)
                    break
                base = cur.runtime_proxy_info.url.rstrip("/")
                params = {"authuser": "0", "colab-runtime-proxy-token": cur.runtime_proxy_info.token}
                kr = requests.get(f"{base}/api/kernels/{kid}", params=params, timeout=20)
                kstate = kr.json().get("execution_state", "unknown") if kr.status_code == 200 else f"http_{kr.status_code}"
                print(f"[A100-HOLD {time.strftime('%H:%M:%S')}] ep={args.endpoint} kernel={kstate}", flush=True)
            except Exception as e:
                print(f"[A100-HOLD] Poll err (retry): {e}", flush=True)
            stop_ev.wait(60)
    finally:
        stop_ev.set()


def cmd_upload(args):
    import requests
    a = get_pinned(args.endpoint)
    if a is None:
        raise RuntimeError(f"Endpoint {args.endpoint} not found")
    data = Path(args.local).read_bytes()
    remote_clean = args.remote.lstrip("/")
    chunk_sz = 4 * 1024 * 1024
    n_chunks = max(1, (len(data) + chunk_sz - 1) // chunk_sz)
    filename = remote_clean.split("/")[-1]
    url = f"{a.runtime_proxy_info.url.rstrip('/')}/api/contents/{quote(remote_clean, safe='/')}"
    params = {"authuser": "0", "colab-runtime-proxy-token": a.runtime_proxy_info.token}
    for ci in range(n_chunks):
        part = data[ci * chunk_sz : (ci + 1) * chunk_sz]
        payload = {
            "name": filename,
            "path": remote_clean,
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(part).decode("ascii"),
        }
        if n_chunks > 1:
            payload["chunk"] = -1 if ci == n_chunks - 1 else (ci + 1)
        r = requests.put(url, params=params, json=payload, timeout=(30, 300))
        r.raise_for_status()
    print(f"[A100-UP] Uploaded {args.local} -> /{remote_clean} ({len(data):,} bytes)", flush=True)


def cmd_exec(args):
    a, ks = ensure_kernel(args.endpoint, args.kernel_id)
    code = Path(args.file).read_text(encoding="utf-8") if args.file else args.code
    rt = ColabRuntime(
        a.runtime_proxy_info.url,
        a.runtime_proxy_info.token,
        kernel_id=ks["kernel_id"],
        session_id=ks["session_id"],
    )
    had_err = {"flag": False}

    def hook(out):
        ot = out.get("output_type")
        if ot == "stream":
            s = sys.stderr if out.get("name") == "stderr" else sys.stdout
            s.write(out.get("text", ""))
            s.flush()
        elif ot == "error":
            had_err["flag"] = True
            tb = out.get("traceback")
            sys.stderr.write(("\n".join(tb) if tb else f"{out.get('ename')}: {out.get('evalue')}") + "\n")
            sys.stderr.flush()
        elif ot in ("execute_result", "display_data"):
            txt = out.get("data", {}).get("text/plain")
            if txt:
                sys.stdout.write(txt + "\n")
                sys.stdout.flush()

    try:
        rt.execute_code(code, output_hook=hook, timeout=args.timeout)
        if had_err["flag"]:
            sys.exit(1)
    finally:
        rt.stop()


def cmd_stop(args):
    a = get_pinned(args.endpoint)
    if a is None:
        print(f"[A100-STOP] {args.endpoint} already stopped.", flush=True)
        return
    subprocess.run(["/home/homeserver/.local/share/uv/tools/google-colab-cli/bin/colab", "stop", "-s", args.endpoint], check=False)
    rem = [x.endpoint for x in state.client.list_assignments()]
    print("VERIFY_STOP:", {"target": args.endpoint, "still_present": args.endpoint in rem, "remaining": rem}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="gpu-a100-hm-ass1c0-1m42l5b4wf4o")
    ap.add_argument("--kernel-id", default="6b420d62-6271-49bf-b8fa-90bbe1cf2221")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keepalive")
    up = sub.add_parser("upload")
    up.add_argument("local")
    up.add_argument("remote")
    ex = sub.add_parser("exec")
    ex.add_argument("-c", "--code")
    ex.add_argument("-f", "--file")
    ex.add_argument("--timeout", type=float, default=None)
    sub.add_parser("stop")
    args = ap.parse_args()
    {"keepalive": cmd_keepalive, "upload": cmd_upload, "exec": cmd_exec, "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
