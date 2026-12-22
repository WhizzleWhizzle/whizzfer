"""Whizzfer Cluster Worker CLI and mTLS HTTPS daemon (`whizzfer-worker`).

Usage:
  python -m server.cluster.worker join <primary_url> --token <6digit> [--name ...] [--port 8095] [--serve]
  python -m server.cluster.worker serve [--host 0.0.0.0] [--port 8095]
  python -m server.cluster.worker probe
  python -m server.cluster.worker status
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import platform
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler

from .probes import CLUSTER_REV, probe_disk, probe_local_node, probe_versions
from .tls import (
    ThreadingTLSHTTPServer,
    build_bootstrap_client_ssl_context,
    build_client_ssl_context,
    build_server_ssl_context,
    cert_fingerprint,
    discover_local_ips,
)

DEFAULT_WORKER_PORT = 8095
MAX_JSON_BODY = 32 * 1024 * 1024   # 32 MiB (covers runtime tarballs)
MAX_BENCH_BODY = 16 * 1024 * 1024  # 16 MiB
STOP_GRACE_S = 3.0


def default_worker_home() -> str:
    env = os.environ.get("WHIZZFER_WORKER_HOME", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.join(os.path.expanduser("~"), ".whizzfer-worker")


def _chmod_private(path: str) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _chmod_dir_private(path: str) -> None:
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


class _WorkerPaths:
    def __init__(self, home: str | None = None):
        self.home = os.path.abspath(home or default_worker_home())
        self.pki_dir = os.path.join(self.home, "pki")
        self.ca_cert = os.path.join(self.pki_dir, "ca.crt")
        self.worker_cert = os.path.join(self.pki_dir, "worker.crt")
        self.worker_key = os.path.join(self.pki_dir, "worker.key")
        self.config_path = os.path.join(self.home, "config.json")
        self.runtime_dir = os.path.join(self.home, "runtime")
        self.jobs_dir = os.path.join(self.home, "jobs")
        self.cache_dir = os.path.join(self.home, "models")

    def ensure_dirs(self) -> None:
        os.makedirs(self.home, exist_ok=True)
        os.makedirs(self.pki_dir, exist_ok=True)
        _chmod_dir_private(self.pki_dir)
        os.makedirs(self.jobs_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def load_config(self) -> dict:
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save_config(self, data: dict) -> None:
        self.ensure_dirs()
        tmp = self.config_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, self.config_path)


def _safe_extract_tarball(tar_bytes: bytes, dest_dir: str) -> list[str]:
    """Safely extract a gzipped tar archive into dest_dir rejecting path traversal."""
    dest_abs = os.path.abspath(dest_dir)
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"disallowed tar member type: {m.name}")
            if os.path.isabs(m.name) or ".." in m.name.split("/"):
                raise ValueError(f"unsafe tar member path: {m.name}")
            target = os.path.abspath(os.path.join(dest_abs, m.name))
            if not (target == dest_abs or target.startswith(dest_abs + os.sep)):
                raise ValueError(f"tar member escapes destination: {m.name}")
        for m in members:
            target = os.path.abspath(os.path.join(dest_abs, m.name))
            if m.isdir():
                os.makedirs(target, exist_ok=True)
            elif m.isfile():
                os.makedirs(os.path.dirname(target), exist_ok=True)
                src = tf.extractfile(m)
                if src is not None:
                    with open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
                    extracted.append(m.name)
    return extracted


def _resolve_cluster_script(paths: _WorkerPaths, script_name: str = "serve_mlx_cluster.py") -> str:
    clean = os.path.basename(script_name or "serve_mlx_cluster.py")
    candidates = [
        os.path.join(paths.runtime_dir, "server", clean),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), clean),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def _kill_process_group(proc: subprocess.Popen, grace_s: float = STOP_GRACE_S) -> int | None:
    """Terminate a spawned rank's entire process group cleanly so RDMA MRs never leak."""
    if proc.poll() is not None:
        return proc.returncode
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass

    deadline = time.monotonic() + max(0.1, grace_s)
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return rc
        time.sleep(0.05)

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass

    try:
        return proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        return None


def join_cluster(
    primary_url: str,
    token: str,
    name: str | None = None,
    port: int = DEFAULT_WORKER_PORT,
    home: str | None = None,
    expected_ca_fingerprint: str | None = None,
) -> dict:
    """Exchange a one-time 6-digit token with Primary for pinned mTLS certs and save locally."""
    paths = _WorkerPaths(home)
    paths.ensure_dirs()

    base_url = str(primary_url or "").strip().rstrip("/")
    if not base_url:
        raise ValueError("primary_url is required")
    if "://" not in base_url:
        base_url = "https://" + base_url

    tok = str(token or "").strip()
    if not tok:
        raise ValueError("6-digit pairing token is required")

    probe = probe_local_node(paths.cache_dir)
    worker_name = (name or socket.gethostname() or "whizzfer-worker").strip()
    payload = {
        "token": tok,
        "name": worker_name,
        "hostname": socket.gethostname(),
        "port": int(port),
        "ips": discover_local_ips(),
        "probe": probe,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/cluster/pair/bootstrap",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    ctx = build_bootstrap_client_ssl_context() if base_url.startswith("https://") else None
    try:
        with urllib.request.urlopen(req, timeout=15.0, context=ctx) as resp:
            raw = resp.read()
            res = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            msg = err_json.get("error") or err_body
        except json.JSONDecodeError:
            msg = err_body or str(exc)
        raise RuntimeError(f"Pairing failed (HTTP {exc.code}): {msg}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Primary at {base_url}: {exc.reason}") from exc

    if not res.get("ok"):
        raise RuntimeError(f"Pairing rejected: {res.get('error') or 'unknown error'}")

    ca_pem = str(res["ca_pem"])
    cert_pem = str(res["cert_pem"])
    key_pem = str(res["key_pem"])
    ca_fp = cert_fingerprint(ca_pem)
    if expected_ca_fingerprint:
        want = expected_ca_fingerprint.replace(":", "").strip().lower()
        if ca_fp.lower() != want:
            raise RuntimeError(f"CA fingerprint mismatch: got {ca_fp}, expected {want}")

    with open(paths.ca_cert, "w", encoding="utf-8") as f:
        f.write(ca_pem)
    with open(paths.worker_cert, "w", encoding="utf-8") as f:
        f.write(cert_pem)
    with open(paths.worker_key, "w", encoding="utf-8") as f:
        f.write(key_pem)
    _chmod_private(paths.worker_key)

    cfg = {
        "node_id": res["node_id"],
        "name": res.get("name") or worker_name,
        "primary_url": base_url,
        "port": int(port),
        "ca_fingerprint": ca_fp,
        "cert_fingerprint": cert_fingerprint(cert_pem),
        "joined_at": time.time(),
        "models_cache_dir": paths.cache_dir,
    }
    paths.save_config(cfg)
    return cfg


class WorkerDaemon:
    """mTLS HTTPS daemon exposing worker lifecycle, probe, benchmark, update, and shard-sync APIs."""

    def __init__(
        self,
        home: str | None = None,
        host: str = "0.0.0.0",
        port: int | None = None,
        advertise_mdns: bool = True,
        allow_self_restart: bool = True,
    ):
        self.paths = _WorkerPaths(home)
        self.paths.ensure_dirs()
        self.config = self.paths.load_config()
        self.host = host
        self.port = int(port if port is not None else (self.config.get("port") or DEFAULT_WORKER_PORT))
        self.advertise_mdns = bool(advertise_mdns)
        self.allow_self_restart = bool(allow_self_restart)

        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._probe_cache: dict | None = None
        self._probe_ts: float = 0.0
        self._started_at: float = time.time()
        self._server: ThreadingTLSHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._mdns_proc: subprocess.Popen | None = None
        self._stop_event = threading.Event()
        self._blocking: bool = False
        self._restart_requested: bool = False
        self.actual_port: int = self.port

    def _get_probe(self, force: bool = False) -> dict:
        now = time.time()
        with self._lock:
            if not force and self._probe_cache is not None and (now - self._probe_ts) < 15.0:
                return dict(self._probe_cache)
        fresh = probe_local_node(self.paths.cache_dir)
        with self._lock:
            self._probe_cache = fresh
            self._probe_ts = time.time()
        return dict(fresh)

    def _jobs_snapshot(self) -> dict:
        out = {}
        with self._lock:
            for deploy_id, rec in list(self._jobs.items()):
                proc: subprocess.Popen = rec["proc"]
                rc = proc.poll()
                out[deploy_id] = {
                    "deploy_id": deploy_id,
                    "rank": rec["rank"],
                    "pid": proc.pid,
                    "alive": rc is None,
                    "exit_code": rc,
                    "started_at": rec["started_at"],
                }
        return out

    def health_payload(self) -> dict:
        probe = self._get_probe(force=False)
        return {
            "ok": True,
            "node_id": self.config.get("node_id") or "unpaired",
            "name": self.config.get("name") or socket.gethostname(),
            "rev": CLUSTER_REV,
            "versions": probe.get("versions") or probe_versions(),
            "uptime_s": round(time.time() - self._started_at, 2),
            "probe": probe,
            "jobs": self._jobs_snapshot(),
        }

    def spawn_rank(self, payload: dict) -> dict:
        deploy_id = str(payload.get("deploy_id") or "").strip()
        if not deploy_id:
            raise ValueError("deploy_id is required")
        rank = int(payload.get("rank", 1))
        extra_args = [str(a) for a in (payload.get("args") or [])]
        script_path = _resolve_cluster_script(self.paths, str(payload.get("script") or "serve_mlx_cluster.py"))

        job_dir = os.path.join(self.paths.jobs_dir, deploy_id)
        os.makedirs(job_dir, exist_ok=True)

        env = os.environ.copy()
        req_env = payload.get("env") or {}
        if not isinstance(req_env, dict):
            raise ValueError("env must be an object")

        # Write topology JSON files & optional cluster plan if provided
        topo_files = dict(payload.get("topology_files") or {})
        plan_obj = payload.get("plan")
        plan_path = None
        if isinstance(plan_obj, dict):
            if plan_obj.get("ibv_devices") and "ibv_devices.json" not in topo_files:
                topo_files["ibv_devices.json"] = plan_obj["ibv_devices"]
            if plan_obj.get("hostfile") and "hostfile.json" not in topo_files:
                topo_files["hostfile.json"] = plan_obj["hostfile"]
        if "ibv_devices" in payload and "ibv_devices.json" not in topo_files:
            topo_files["ibv_devices.json"] = payload["ibv_devices"]
        if "hostfile" in payload and "hostfile.json" not in topo_files:
            topo_files["hostfile.json"] = payload["hostfile"]

        written_files: dict[str, str] = {}
        if isinstance(plan_obj, dict):
            plan_path = os.path.join(job_dir, "plan.json")
            with open(plan_path, "w", encoding="utf-8") as pf:
                json.dump(plan_obj, pf, indent=2)
            written_files["plan.json"] = plan_path
        for fname, content in topo_files.items():
            safe_name = os.path.basename(str(fname))
            if not safe_name:
                continue
            fpath = os.path.join(job_dir, safe_name)
            if isinstance(content, (dict, list)):
                with open(fpath, "w", encoding="utf-8") as f:
                    json.dump(content, f, indent=2)
            else:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(str(content))
            written_files[safe_name] = fpath

        # Apply caller-specified env vars
        for k, v in req_env.items():
            if v is not None:
                env[str(k)] = str(v)

        env["MLX_RANK"] = str(rank)
        if "ibv_devices.json" in written_files and not env.get("MLX_IBV_DEVICES"):
            env["MLX_IBV_DEVICES"] = written_files["ibv_devices.json"]
        if "hostfile.json" in written_files and not env.get("MLX_HOSTFILE"):
            env["MLX_HOSTFILE"] = written_files["hostfile.json"]

        # Pass worker PKI paths so rank process can talk to Primary's mTLS RDMA exchange / shard proxy
        env["WHIZZFER_WORKER_CA_PATH"] = self.paths.ca_cert
        env["WHIZZFER_WORKER_CERT_PATH"] = self.paths.worker_cert
        env["WHIZZFER_WORKER_KEY_PATH"] = self.paths.worker_key
        env["WHIZZFER_TLS_CA"] = self.paths.ca_cert
        env["WHIZZFER_TLS_CERT"] = self.paths.worker_cert
        env["WHIZZFER_TLS_KEY"] = self.paths.worker_key
        env["WHIZZFER_WORKER_CACHE_DIR"] = self.paths.cache_dir
        if os.path.isdir(self.paths.runtime_dir):
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self.paths.runtime_dir}:{prev_pp}" if prev_pp else self.paths.runtime_dir

        # Ensure any previous process for this deploy_id is terminated cleanly
        self.stop_rank({"deploy_id": deploy_id})

        if payload.get("command"):
            cmd = [str(c) for c in payload["command"]]
        else:
            if not os.path.isfile(script_path):
                raise FileNotFoundError(f"worker engine script not found: {script_path}")
            if plan_path and "--cluster-plan" not in extra_args:
                extra_args = ["--cluster-plan", plan_path, *extra_args]
            ws = payload.get("world_size") or (plan_obj.get("world_size") if isinstance(plan_obj, dict) else None)
            if ws and "--world-size" not in extra_args:
                extra_args = [*extra_args, "--world-size", str(int(ws))]
            backend = payload.get("backend") or (plan_obj.get("backend") if isinstance(plan_obj, dict) else None)
            if backend and "--backend" not in extra_args:
                extra_args = [*extra_args, "--backend", str(backend)]
            model_ref = payload.get("model") or (
                (plan_obj.get("model") or {}).get("path") or (plan_obj.get("model") or {}).get("name")
                if isinstance(plan_obj, dict) else None
            )
            if model_ref and "--model" not in extra_args:
                extra_args = [*extra_args, "--model", str(model_ref)]
            cmd = [sys.executable, script_path, "--worker-rank", str(rank), *extra_args]

        log_path = os.path.join(job_dir, f"rank_{rank}.log")
        log_fh = open(log_path, "ab")
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            log_fh.close()
            raise

        with self._lock:
            self._jobs[deploy_id] = {
                "deploy_id": deploy_id,
                "rank": rank,
                "proc": proc,
                "log_fh": log_fh,
                "log_path": log_path,
                "started_at": time.time(),
            }

        return {
            "ok": True,
            "deploy_id": deploy_id,
            "rank": rank,
            "pid": proc.pid,
            "topology_files": written_files,
            "log_path": log_path,
        }

    def stop_rank(self, payload: dict) -> dict:
        stop_all = bool(payload.get("all"))
        deploy_id = str(payload.get("deploy_id") or "").strip()
        stopped: list[dict] = []

        with self._lock:
            if stop_all:
                targets = list(self._jobs.items())
                self._jobs.clear()
            elif deploy_id and deploy_id in self._jobs:
                targets = [(deploy_id, self._jobs.pop(deploy_id))]
            else:
                targets = []

        for did, rec in targets:
            rc = _kill_process_group(rec["proc"], grace_s=STOP_GRACE_S)
            try:
                rec["log_fh"].close()
            except Exception:
                pass
            stopped.append({"deploy_id": did, "pid": rec["proc"].pid, "exit_code": rc})

        return {"ok": True, "stopped": stopped}

    def apply_update(self, tar_bytes: bytes, expected_sha256: str | None = None, restart: bool = True) -> dict:
        actual_sha = hashlib.sha256(tar_bytes).hexdigest()
        if expected_sha256:
            want = str(expected_sha256).strip().lower()
            if actual_sha.lower() != want:
                raise ValueError(f"SHA-256 mismatch: got {actual_sha}, expected {want}")

        stage_dir = tempfile.mkdtemp(prefix="runtime_stage_", dir=self.paths.home)
        backup_dir = os.path.join(self.paths.home, f"runtime.bak.{int(time.time())}")
        try:
            files = _safe_extract_tarball(tar_bytes, stage_dir)
            if os.path.exists(self.paths.runtime_dir):
                os.replace(self.paths.runtime_dir, backup_dir)
            os.replace(stage_dir, self.paths.runtime_dir)
            shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            if not os.path.exists(self.paths.runtime_dir) and os.path.exists(backup_dir):
                try:
                    os.replace(backup_dir, self.paths.runtime_dir)
                except OSError:
                    pass
            raise

        will_restart = bool(restart and self.allow_self_restart)
        if will_restart:
            self._restart_requested = True
            threading.Thread(target=self._delayed_restart, daemon=False).start()

        return {
            "ok": True,
            "sha256": actual_sha,
            "files_count": len(files),
            "restarting": will_restart,
        }

    def _restart_argv(self) -> list[str]:
        return [
            sys.executable,
            "-m",
            "server.cluster.worker",
            "--home",
            str(self.paths.home),
            "serve",
            "--host",
            str(self.host),
            "--port",
            str(self.port),
        ]

    def _delayed_restart(self) -> None:
        time.sleep(0.5)
        if self._blocking:
            # Trigger serve_forever() to return so the main thread executes os.execv cleanly.
            self.stop()
            return
        try:
            self.stop()
        finally:
            os.execv(sys.executable, self._restart_argv())

    def sync_shards(self, payload: dict) -> dict:
        """Download assigned model shards from HF or Primary's LAN Range proxy with SSD quota checks."""
        model_id = str(payload.get("model_id") or "").strip()
        files = payload.get("files") or []
        source = str(payload.get("source") or "primary").strip().lower()
        primary_url = str(payload.get("primary_url") or self.config.get("primary_url") or "").rstrip("/")
        hf_token = str(payload.get("hf_token") or "").strip()
        stagger_s = max(0.0, min(float(payload.get("stagger_s") or 0.0), 30.0))
        ssd_limit_bytes = int(payload.get("ssd_limit_bytes") or 0)
        ssd_pct = float(payload.get("ssd_pct") or 80.0)
        timeout_s = max(5.0, min(float(payload.get("timeout_s") or 120.0), 600.0))

        if not model_id or not isinstance(files, list):
            raise ValueError("model_id and files list are required")

        safe_model_dir = re.sub(r"[^A-Za-z0-9._/-]", "_", model_id).strip("/")
        if ".." in safe_model_dir.split("/"):
            raise ValueError("invalid model_id")
        dest_root = os.path.abspath(os.path.join(self.paths.cache_dir, safe_model_dir))
        os.makedirs(dest_root, exist_ok=True)

        if stagger_s > 0:
            time.sleep(stagger_s)

        def _dir_bytes(path: str) -> int:
            tot = 0
            for dp, _, fns in os.walk(path):
                for fn in fns:
                    try:
                        tot += os.path.getsize(os.path.join(dp, fn))
                    except OSError:
                        pass
            return tot

        du = shutil.disk_usage(dest_root)
        cur_cache_bytes = _dir_bytes(self.paths.cache_dir)
        pct_clamped = min(95.0, max(10.0, ssd_pct))
        avail_pool = du.free + cur_cache_bytes
        effective_budget = int(avail_pool * (pct_clamped / 100.0))
        if ssd_limit_bytes > 0:
            effective_budget = min(effective_budget, ssd_limit_bytes) if effective_budget > 0 else ssd_limit_bytes
        hard_min_free = min(1024 ** 3, int(du.total * 0.02))  # keep at least 1 GiB (or 2% on tiny volumes) free

        downloaded: list[str] = []
        skipped: list[str] = []
        bytes_written = 0

        client_ctx = (
            build_client_ssl_context(self.paths.worker_cert, self.paths.worker_key, self.paths.ca_cert)
            if source == "primary" and primary_url.startswith("https://")
            else None
        )

        for entry in files:
            if isinstance(entry, str):
                fname = entry
                expected_size = 0
                expected_sha = ""
            elif isinstance(entry, dict):
                fname = str(entry.get("filename") or "").strip()
                expected_size = int(entry.get("size") or 0)
                expected_sha = str(entry.get("sha256") or "").strip().lower()
            else:
                continue

            if not fname or os.path.isabs(fname) or ".." in fname.split("/"):
                raise ValueError(f"unsafe shard filename: {fname!r}")

            dst_path = os.path.abspath(os.path.join(dest_root, fname))
            if not dst_path.startswith(dest_root + os.sep):
                raise ValueError(f"shard escapes destination: {fname!r}")
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)

            if os.path.isfile(dst_path):
                cur_sz = os.path.getsize(dst_path)
                if expected_size <= 0 or cur_sz == expected_size:
                    skipped.append(fname)
                    continue

            # Enforce SSD quota before downloading
            du_now = shutil.disk_usage(dest_root)
            need_bytes = max(expected_size, 0)
            if du_now.free - need_bytes < hard_min_free:
                raise RuntimeError(
                    f"SSD free-space safety floor reached on worker ({du_now.free / (1024**3):.2f} GB free)"
                )
            if effective_budget > 0 and (_dir_bytes(self.paths.cache_dir) + need_bytes) > effective_budget:
                raise RuntimeError(
                    f"Worker SSD quota ({effective_budget / (1024**3):.2f} GB at {pct_clamped:.0f}%) exceeded for {fname}"
                )

            part_path = dst_path + ".part"
            existing_offset = os.path.getsize(part_path) if os.path.isfile(part_path) else 0

            headers: dict[str, str] = {"User-Agent": f"whizzfer-worker/{CLUSTER_REV}"}
            if existing_offset > 0:
                headers["Range"] = f"bytes={existing_offset}-"

            if source == "hf":
                quoted_file = urllib.parse.quote(fname, safe="/")
                url = f"https://huggingface.co/{model_id}/resolve/main/{quoted_file}"
                if hf_token:
                    headers["Authorization"] = f"Bearer {hf_token}"
                ctx = None
            else:
                if not primary_url:
                    raise ValueError("primary_url required when source='primary'")
                q_model = urllib.parse.quote(model_id, safe="")
                q_file = urllib.parse.quote(fname, safe="/")
                url = f"{primary_url}/cluster/shards/{q_model}/{q_file}"
                ctx = client_ctx

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (status == 206 and existing_offset > 0) else "wb"
                    hasher = hashlib.sha256() if expected_sha else None
                    if mode == "ab" and hasher is not None:
                        with open(part_path, "rb") as prev_f:
                            while True:
                                blk = prev_f.read(1024 * 1024)
                                if not blk:
                                    break
                                hasher.update(blk)
                    with open(part_path, mode) as out_f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            bytes_written += len(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                    if hasher is not None and hasher.hexdigest().lower() != expected_sha:
                        os.remove(part_path)
                        raise RuntimeError(f"SHA-256 mismatch for shard {fname}")
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f"Shard download failed for {fname} (HTTP {exc.code})") from exc

            os.replace(part_path, dst_path)
            downloaded.append(fname)

        return {
            "ok": True,
            "cache_dir": dest_root,
            "downloaded": downloaded,
            "skipped": skipped,
            "bytes_written": bytes_written,
            "disk": probe_disk(dest_root),
        }

    def _start_mdns(self) -> None:
        if not self.advertise_mdns or platform.system() != "Darwin":
            return
        dns_sd = shutil.which("dns-sd")
        if not dns_sd:
            return
        svc_name = str(self.config.get("name") or socket.gethostname() or "whizzfer-worker")[:60]
        node_id = str(self.config.get("node_id") or "unpaired")
        try:
            self._mdns_proc = subprocess.Popen(
                [dns_sd, "-R", svc_name, "_whizzfer._tcp", "local", str(self.actual_port),
                 f"node_id={node_id}", f"rev={CLUSTER_REV}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._mdns_proc = None

    def _stop_mdns(self) -> None:
        proc = self._mdns_proc
        self._mdns_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass

    def _make_handler(self):
        daemon = self

        class WorkerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _send_json(self, status: int, data: dict):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self, limit: int = MAX_JSON_BODY) -> bytes:
                cl = self.headers.get("Content-Length", "0").strip()
                try:
                    length = int(cl)
                except ValueError:
                    length = 0
                if length < 0 or length > limit:
                    raise ValueError(f"body size {length} exceeds limit {limit}")
                return self.rfile.read(length) if length > 0 else b""

            def _read_json(self) -> dict:
                raw = self._read_body(MAX_JSON_BODY)
                if not raw:
                    return {}
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                return obj

            def do_GET(self):
                path = urllib.parse.urlparse(self.path).path
                if path == "/worker/health":
                    self._send_json(200, daemon.health_payload())
                    return
                self._send_json(404, {"ok": False, "error": "not_found"})

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                try:
                    if path == "/worker/probe":
                        self._send_json(200, {"ok": True, "probe": daemon._get_probe(force=True)})
                        return
                    if path == "/worker/spawn":
                        body = self._read_json()
                        self._send_json(200, daemon.spawn_rank(body))
                        return
                    if path == "/worker/stop":
                        body = self._read_json()
                        self._send_json(200, daemon.stop_rank(body))
                        return
                    if path == "/worker/bench-echo":
                        raw = self._read_body(MAX_BENCH_BODY)
                        if self.headers.get("X-Bench-Echo") == "1":
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Length", str(len(raw)))
                            self.end_headers()
                            if raw:
                                self.wfile.write(raw)
                        else:
                            self._send_json(200, {"ok": True, "bytes": len(raw), "ts": time.monotonic()})
                        return
                    if path == "/worker/update":
                        ctype = (self.headers.get("Content-Type") or "").lower()
                        expected_sha = self.headers.get("X-Whizzfer-Bundle-SHA256")
                        restart = self.headers.get("X-Whizzfer-No-Restart") != "1"
                        if "application/json" in ctype:
                            obj = self._read_json()
                            tar_bytes = base64.b64decode(obj["tarball_b64"])
                            expected_sha = obj.get("sha256") or expected_sha
                            if "restart" in obj:
                                restart = bool(obj["restart"])
                        else:
                            tar_bytes = self._read_body(MAX_JSON_BODY)
                        res = daemon.apply_update(tar_bytes, expected_sha256=expected_sha, restart=restart)
                        self._send_json(200, res)
                        return
                    if path == "/worker/sync-shards":
                        body = self._read_json()
                        self._send_json(200, daemon.sync_shards(body))
                        return
                    self._send_json(404, {"ok": False, "error": "not_found"})
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})

        return WorkerHandler

    def start(self, blocking: bool = False) -> int:
        if not (os.path.isfile(self.paths.worker_cert) and os.path.isfile(self.paths.worker_key) and os.path.isfile(self.paths.ca_cert)):
            raise RuntimeError(
                f"Worker PKI missing in {self.paths.pki_dir}. Run `whizzfer-worker join <primary_url> --token <6digit>` first."
            )
        ssl_ctx = build_server_ssl_context(
            self.paths.worker_cert,
            self.paths.worker_key,
            self.paths.ca_cert,
            require_client_cert=True,
        )
        self._server = ThreadingTLSHTTPServer((self.host, self.port), self._make_handler(), ssl_ctx)
        self.actual_port = int(self._server.server_address[1])
        self._stop_event.clear()
        self._start_mdns()

        if blocking:
            self._blocking = True
            try:
                self._server.serve_forever(poll_interval=0.25)
            finally:
                self.stop()
            if self._restart_requested:
                os.execv(sys.executable, self._restart_argv())
        else:
            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="whizzfer-worker-https",
                daemon=True,
            )
            self._server_thread.start()
        return self.actual_port

    def stop(self) -> None:
        self._stop_event.set()
        self._stop_mdns()
        try:
            self.stop_rank({"all": True})
        except Exception:
            pass
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        th = self._server_thread
        self._server_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)


def _cmd_status(args) -> int:
    paths = _WorkerPaths(args.home)
    cfg = paths.load_config()
    if not cfg:
        print(json.dumps({"paired": False, "home": paths.home}, indent=2))
        return 0
    port = int(cfg.get("port") or DEFAULT_WORKER_PORT)
    out = {"paired": True, "home": paths.home, "config": cfg, "daemon_running": False}
    if os.path.isfile(paths.worker_cert) and os.path.isfile(paths.worker_key) and os.path.isfile(paths.ca_cert):
        try:
            ctx = build_client_ssl_context(paths.worker_cert, paths.worker_key, paths.ca_cert)
            conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=2.0, context=ctx)
            conn.request("GET", "/worker/health")
            resp = conn.getresponse()
            if resp.status == 200:
                out["daemon_running"] = True
                out["health"] = json.loads(resp.read().decode("utf-8"))
            conn.close()
        except Exception:
            pass
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whizzfer-worker", description="Whizzfer Cluster Worker CLI & mTLS daemon")
    parser.add_argument("--home", default=None, help="Worker state directory (default: ~/.whizzfer-worker)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_join = sub.add_parser("join", help="Pair this Mac with a Primary node using a 6-digit token")
    p_join.add_argument("primary_url", help="Primary control URL (e.g. https://192.168.1.10:8094)")
    p_join.add_argument("--token", required=True, help="One-time 6-digit pairing code from Primary")
    p_join.add_argument("--name", default=None, help="Friendly node name (default: hostname)")
    p_join.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT, help="Worker mTLS port (default: 8095)")
    p_join.add_argument("--ca-fingerprint", default=None, help="Optional expected SHA-256 CA fingerprint")
    p_join.add_argument("--serve", action="store_true", help="Start serving immediately after joining")

    p_serve = sub.add_parser("serve", help="Run the mTLS worker daemon")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=None, help="Listen port (default: configured or 8095)")
    p_serve.add_argument("--no-mdns", action="store_true", help="Disable _whizzfer._tcp Bonjour advertisement")

    sub.add_parser("probe", help="Print local hardware, Thunderbolt, and RDMA probe JSON")
    sub.add_parser("status", help="Show worker pairing and daemon status")

    args = parser.parse_args(argv)
    if args.command == "probe":
        print(json.dumps(probe_local_node(), indent=2))
        return 0
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "join":
        cfg = join_cluster(
            args.primary_url,
            token=args.token,
            name=args.name,
            port=args.port,
            home=args.home,
            expected_ca_fingerprint=args.ca_fingerprint,
        )
        print(f"Paired as {cfg['node_id']} ({cfg['name']}) with CA {cfg['ca_fingerprint'][:16]}...")
        if not args.serve:
            return 0
        daemon = WorkerDaemon(home=args.home, host="0.0.0.0", port=args.port)
        signal.signal(signal.SIGTERM, lambda *_: daemon.stop())
        try:
            daemon.start(blocking=True)
        except KeyboardInterrupt:
            daemon.stop()
        return 0
    if args.command == "serve":
        daemon = WorkerDaemon(
            home=args.home,
            host=args.host,
            port=args.port,
            advertise_mdns=not args.no_mdns,
        )
        signal.signal(signal.SIGTERM, lambda *_: daemon.stop())
        try:
            print(f"whizzfer-worker listening on https://{args.host}:{daemon.port} (mTLS required)", flush=True)
            daemon.start(blocking=True)
        except KeyboardInterrupt:
            daemon.stop()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
