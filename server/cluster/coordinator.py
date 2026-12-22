"""Whizzfer Cluster Coordinator: PKI, mTLS control listener, heartbeats, RDMA barrier, and orchestration."""
from __future__ import annotations

import base64
import concurrent.futures
import http.client
import ipaddress
import json
import os
import re
import secrets
import socket
import ssl
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler
from typing import Callable

from .installer import (
    build_worker_bundle_tarball,
    render_installer_script,
    render_tuning_plist,
    render_worker_launch_agent_plist,
)
from .probes import (
    CLUSTER_REV,
    extract_thunderbolt_ipv4,
    preflight_warnings,
    probe_local_node,
    run_link_microbenchmark,
)
from .tls import (
    ClusterPKI,
    PairingTokenStore,
    ThreadingTLSHTTPServer,
    build_client_ssl_context,
    build_server_ssl_context,
    discover_local_ips,
    pick_primary_lan_ip,
)

DEFAULT_WORKER_PORT = 8095
DEFAULT_CONTROL_PORT = 8094
DEFAULT_NODE_LIMITS = {
    "ram_pct": 85,
    "wired_pct": 80,
    "ssd_pct": 80,
    "cpu_threads": 0,
}
RDMA_EXCHANGE_MAX_TIMEOUT_S = 10.0
HEARTBEAT_INTERVAL_S = 2.0
HEARTBEAT_HTTP_TIMEOUT_S = 1.6
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _default_cluster_state(control_port: int) -> dict:
    return {
        "cluster_id": "cls_" + secrets.token_hex(4),
        "control_port": int(control_port),
        "primary_id": "node_primary",
        "nodes": {},
        "last_benchmark": None,
    }


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _is_link_local_ipv4(host: str | None) -> bool:
    raw = str(host or "").strip()
    if not raw:
        return False
    try:
        addr = ipaddress.ip_address(raw)
        return addr.version == 4 and addr.is_link_local
    except ValueError:
        return False


def _tcp_reachable(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((str(host), int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _validate_limits(patch: dict, base: dict | None = None) -> dict:
    cur = dict(DEFAULT_NODE_LIMITS, **(base or {}))
    for k in ("ram_pct", "wired_pct"):
        if k in patch:
            v = int(patch[k])
            if not 10 <= v <= 95:
                raise ValueError(f"{k}: must be between 10 and 95")
            cur[k] = v
    if "ssd_pct" in patch:
        v = int(patch["ssd_pct"])
        if not 0 <= v <= 95:
            raise ValueError("ssd_pct: must be between 0 and 95")
        cur["ssd_pct"] = v
    if "cpu_threads" in patch:
        v = int(patch["cpu_threads"])
        if not 0 <= v <= 256:
            raise ValueError("cpu_threads: must be between 0 and 256")
        cur["cpu_threads"] = v
    return cur


class _RdmaBarrier:
    """Single-use N-rank byte exchange barrier with strict bounded timeout and fast-fail."""

    def __init__(self, job_id: str, size: int):
        self.job_id = job_id
        self.size = size
        self.cond = threading.Condition()
        self.payloads: dict[int, str] = {}
        self.done = False
        self.aborted = False
        self.error: str | None = None
        self.waiters_remaining = size
        self.created_at = time.monotonic()


class ClusterCoordinator:
    """Primary control plane for Whizzfer Cluster."""

    def __init__(
        self,
        store,
        models_dir_fn: Callable[[], str] | None = None,
        work_dir_fn: Callable[[], str] | None = None,
        control_port: int | None = None,
        bind_host: str = "0.0.0.0",
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
    ):
        self.store = store
        self.models_dir_fn = models_dir_fn
        self.work_dir_fn = work_dir_fn
        self.bind_host = bind_host
        self.heartbeat_interval_s = max(0.25, float(heartbeat_interval_s))
        self._explicit_control_port = control_port

        self._lock = threading.RLock()
        self._store_fallback_lock = threading.RLock()
        self._in_memory_cluster: dict | None = None

        self._pki = ClusterPKI(os.path.join(self._resolve_work_dir(), "cluster_pki"))
        self._pki_info = self._pki.ensure_initialized()

        self.tokens = PairingTokenStore(ttl_s=600.0)
        self._client_ssl_ctx: ssl.SSLContext | None = None

        # Live runtime status keyed by node_id
        self._live: dict[str, dict] = {}
        self._deploy_nodes: dict[str, list[str]] = {}  # deploy_id -> list of secondary node_ids
        self._failover_callbacks: list[Callable[[str, dict], None]] = []

        # RDMA exchange barriers keyed by job_id
        self._rdma_lock = threading.Lock()
        self._rdma_barriers: dict[str, _RdmaBarrier] = {}

        # Control listener & heartbeat thread
        self._server: ThreadingTLSHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self.actual_port: int = int(control_port if control_port is not None else DEFAULT_CONTROL_PORT)

        self._ensure_primary_registered()

    # ---- work dir / store persistence helpers
    def _resolve_work_dir(self) -> str:
        if self.work_dir_fn is not None:
            wd = self.work_dir_fn()
            if wd:
                os.makedirs(wd, exist_ok=True)
                return wd
        store_path = getattr(self.store, "path", None)
        if store_path:
            wd = os.path.join(os.path.dirname(os.path.abspath(store_path)), ".work")
            os.makedirs(wd, exist_ok=True)
            return wd
        wd = os.path.join(_repo_root(), ".work")
        os.makedirs(wd, exist_ok=True)
        return wd

    def _resolve_models_dir(self) -> str:
        if self.models_dir_fn is not None:
            md = self.models_dir_fn()
            if md:
                return md
        if self.store is not None and hasattr(self.store, "workspace"):
            try:
                ws = self.store.workspace()
                if isinstance(ws, dict) and ws.get("models_dir"):
                    return str(ws["models_dir"])
            except Exception:
                pass
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")

    def _read_cluster_state(self) -> dict:
        default_port = int(self._explicit_control_port if self._explicit_control_port is not None else DEFAULT_CONTROL_PORT)
        if self.store is not None and hasattr(self.store, "raw"):
            try:
                raw = self.store.raw()
                if isinstance(raw, dict) and isinstance(raw.get("cluster"), dict):
                    st = dict(raw["cluster"])
                    st.setdefault("nodes", {})
                    st.setdefault("primary_id", "node_primary")
                    st.setdefault("control_port", default_port)
                    return st
            except Exception:
                pass
        with self._store_fallback_lock:
            if self._in_memory_cluster is None:
                self._in_memory_cluster = _default_cluster_state(default_port)
            return json.loads(json.dumps(self._in_memory_cluster))

    def _edit_cluster_state(self, fn: Callable[[dict], object]):
        default_port = int(self._explicit_control_port if self._explicit_control_port is not None else DEFAULT_CONTROL_PORT)
        if self.store is not None and hasattr(self.store, "_edit"):
            # Ensure backing file exists before Store._edit reads it
            store_path = getattr(self.store, "path", None)
            if store_path and not os.path.exists(store_path) and hasattr(self.store, "ensure_migrated"):
                try:
                    self.store.ensure_migrated()
                except Exception:
                    pass

            def _wrapped(raw: dict):
                cl = raw.get("cluster")
                if not isinstance(cl, dict):
                    cl = _default_cluster_state(default_port)
                    raw["cluster"] = cl
                cl.setdefault("nodes", {})
                cl.setdefault("primary_id", "node_primary")
                cl.setdefault("control_port", default_port)
                return fn(cl)

            try:
                return self.store._edit(_wrapped)
            except FileNotFoundError:
                # Fresh workspace where config file doesn't exist yet
                if hasattr(self.store, "_write"):
                    raw = {}
                    cl = _default_cluster_state(default_port)
                    raw["cluster"] = cl
                    res = fn(cl)
                    self.store._write(raw)
                    return res

        with self._store_fallback_lock:
            if self._in_memory_cluster is None:
                self._in_memory_cluster = _default_cluster_state(default_port)
            return fn(self._in_memory_cluster)

    def _ensure_primary_registered(self) -> None:
        probe = probe_local_node(self._resolve_models_dir())
        primary_ip = pick_primary_lan_ip(probe.get("ips"))
        hostname = probe.get("hostname") or socket.gethostname() or "Primary Mac"
        configured_port = self._explicit_control_port

        def _init(cl: dict):
            pid = cl.get("primary_id") or "node_primary"
            cl["primary_id"] = pid
            if configured_port is not None:
                cl["control_port"] = int(configured_port)
            nodes = cl.setdefault("nodes", {})
            existing = nodes.get(pid) or {}
            nodes[pid] = {
                "id": pid,
                "name": existing.get("name") or hostname,
                "role": "primary",
                "host": existing.get("host") or primary_ip,
                "port": int(cl.get("control_port") or DEFAULT_CONTROL_PORT),
                "enabled": bool(existing.get("enabled", True)),
                "limits": dict(DEFAULT_NODE_LIMITS, **(existing.get("limits") or {})),
                "cert_fingerprint": self._pki_info["primary_fingerprint"],
                "added_at": existing.get("added_at") or time.time(),
            }
            return cl["control_port"], pid

        cport, pid = self._edit_cluster_state(_init)
        self.actual_port = int(cport)
        with self._lock:
            self._live[pid] = {
                "online": True,
                "status": "online",
                "last_seen": time.time(),
                "latency_ms": 0.0,
                "probe": probe,
                "jobs": {},
                "error": None,
            }

    def _get_client_ssl_ctx(self) -> ssl.SSLContext:
        with self._lock:
            if self._client_ssl_ctx is None:
                self._client_ssl_ctx = build_client_ssl_context(
                    self._pki.primary_cert_path,
                    self._pki.primary_key_path,
                    self._pki.ca_cert_path,
                    check_hostname=False,
                )
            return self._client_ssl_ctx

    # ---- lifecycle
    def register_failover_callback(self, fn: Callable[[str, dict], None]) -> None:
        with self._lock:
            if fn not in self._failover_callbacks:
                self._failover_callbacks.append(fn)

    def unregister_failover_callback(self, fn: Callable[[str, dict], None]) -> None:
        with self._lock:
            if fn in self._failover_callbacks:
                self._failover_callbacks.remove(fn)

    def start(self) -> int:
        """Start the mTLS + bootstrap HTTPS control listener and 2-second heartbeat thread."""
        with self._lock:
            if self._server is not None:
                return self.actual_port

            cl = self._read_cluster_state()
            listen_port = int(
                self._explicit_control_port
                if self._explicit_control_port is not None
                else cl.get("control_port", DEFAULT_CONTROL_PORT)
            )
            ssl_ctx = build_server_ssl_context(
                self._pki.primary_cert_path,
                self._pki.primary_key_path,
                self._pki.ca_cert_path,
                require_client_cert=False,  # CERT_OPTIONAL: bootstrap uses token; privileged endpoints require peer cert
            )
            self._server = ThreadingTLSHTTPServer(
                (self.bind_host, listen_port),
                self._make_control_handler(),
                ssl_ctx,
            )
            self.actual_port = int(self._server.server_address[1])
            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="whizzfer-cluster-control",
                daemon=True,
            )
            self._server_thread.start()

            self._hb_stop.clear()
            self._hb_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="whizzfer-cluster-heartbeat",
                daemon=True,
            )
            self._hb_thread.start()
            return self.actual_port

    def stop(self) -> None:
        """Stop the heartbeat thread and HTTPS control listener cleanly."""
        self._hb_stop.set()
        hb = self._hb_thread
        self._hb_thread = None
        if hb is not None and hb.is_alive() and hb is not threading.current_thread():
            hb.join(timeout=2.5)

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

    def _probe_tcp_reachable(self, host: str, port: int, timeout: float = 0.5) -> bool:
        return _tcp_reachable(host, port, timeout=timeout)

    def _primary_tb_ipv4(self) -> str | None:
        cl = self._read_cluster_state()
        primary_id = cl.get("primary_id") or "node_primary"
        with self._lock:
            probe = (self._live.get(primary_id) or {}).get("probe")
        return extract_thunderbolt_ipv4(probe)

    def _maybe_prefer_thunderbolt_host(
        self,
        current_host: str,
        port: int,
        probe: dict | None,
        fallback_host: str | None = None,
    ) -> tuple[str, str | None]:
        cur = str(current_host or "").strip()
        fb = str(fallback_host or "").strip() or None
        if cur and not _is_link_local_ipv4(cur) and not fb:
            fb = cur
        tb_ip = extract_thunderbolt_ipv4(probe)
        if not tb_ip or tb_ip == cur:
            return cur, fb
        if not self._primary_tb_ipv4():
            return cur, fb
        if self._probe_tcp_reachable(tb_ip, port, timeout=0.5):
            if cur and not _is_link_local_ipv4(cur):
                fb = cur
            return tb_ip, fb
        return cur, fb

    def _persist_node_host(self, nid: str, host: str, fallback_host: str | None = None) -> None:
        def _upd(cl: dict):
            nd = (cl.get("nodes") or {}).get(nid)
            if not isinstance(nd, dict):
                return
            nd = dict(nd)
            nd["host"] = host
            if fallback_host:
                nd["fallback_host"] = fallback_host
            cl["nodes"][nid] = nd

        self._edit_cluster_state(_upd)

    # ---- mTLS HTTP client to Secondary workers
    def worker_request(
        self,
        node_id: str,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        headers: dict | None = None,
        timeout: float = 5.0,
        raw_response: bool = False,
    ) -> tuple[int, dict | bytes]:
        cl = self._read_cluster_state()
        node = (cl.get("nodes") or {}).get(node_id)
        if not node:
            raise KeyError(f"unknown node_id: {node_id}")
        if node.get("role") == "primary":
            raise ValueError("cannot make remote worker_request to primary node")
        host = str(node["host"])
        port = int(node["port"])
        fallback_host = str(node.get("fallback_host") or "").strip()
        try:
            return self._raw_mtls_request(
                host,
                port,
                method,
                path,
                body=body,
                headers=headers,
                timeout=timeout,
                raw_response=raw_response,
            )
        except OSError:
            if _is_link_local_ipv4(host) and fallback_host and fallback_host != host:
                res = self._raw_mtls_request(
                    fallback_host,
                    port,
                    method,
                    path,
                    body=body,
                    headers=headers,
                    timeout=timeout,
                    raw_response=raw_response,
                )
                self._persist_node_host(node_id, fallback_host, fallback_host=fallback_host)
                return res
            raise

    def _raw_mtls_request(
        self,
        host: str,
        port: int,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        headers: dict | None = None,
        timeout: float = 5.0,
        raw_response: bool = False,
    ) -> tuple[int, dict | bytes]:
        hdrs = dict(headers or {})
        if isinstance(body, dict):
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        else:
            payload = None

        conn = http.client.HTTPSConnection(
            host,
            int(port),
            timeout=timeout,
            context=self._get_client_ssl_ctx(),
        )
        try:
            conn.request(method.upper(), path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            if raw_response:
                return resp.status, data
            if not data:
                return resp.status, {}
            try:
                return resp.status, json.loads(data.decode("utf-8"))
            except json.JSONDecodeError:
                return resp.status, {"raw": data.decode("utf-8", errors="replace")}
        finally:
            try:
                conn.close()
            except Exception:
                pass

    # ---- heartbeat loop (2s fast offline detection)
    def _heartbeat_loop(self) -> None:
        last_primary_probe = time.monotonic()
        while not self._hb_stop.is_set():
            cl = self._read_cluster_state()
            primary_id = cl.get("primary_id") or "node_primary"
            nodes = dict(cl.get("nodes") or {})

            # Refresh primary probe every 15s in background
            now_m = time.monotonic()
            if now_m - last_primary_probe >= 15.0:
                last_primary_probe = now_m
                try:
                    p = probe_local_node(self._resolve_models_dir())
                    with self._lock:
                        self._live[primary_id] = {
                            "online": True,
                            "status": "online",
                            "last_seen": time.time(),
                            "latency_ms": 0.0,
                            "probe": p,
                            "jobs": {},
                            "error": None,
                        }
                except Exception:
                    pass

            secondaries = [
                (nid, nd)
                for nid, nd in nodes.items()
                if nid != primary_id and nd.get("role") != "primary"
            ]
            for nid, nd in secondaries:
                if self._hb_stop.is_set():
                    break
                self._poll_secondary(nid, nd)

            self._hb_stop.wait(self.heartbeat_interval_s)

    def _poll_secondary(self, nid: str, node: dict) -> None:
        t0 = time.perf_counter()
        was_online = bool((self._live.get(nid) or {}).get("online"))
        active_host = str(node["host"])
        port = int(node["port"])
        fallback_host = str(node.get("fallback_host") or "").strip() or None
        err = ""
        code = 0
        data: dict | bytes = {}

        try:
            code, data = self._raw_mtls_request(
                active_host,
                port,
                "GET",
                "/worker/health",
                timeout=HEARTBEAT_HTTP_TIMEOUT_S,
            )
        except Exception as exc:
            err = str(exc)
            # If the Thunderbolt link-local IP dropped, fail back seamlessly to LAN/fallback_host.
            if _is_link_local_ipv4(active_host) and fallback_host and fallback_host != active_host:
                try:
                    t0 = time.perf_counter()
                    code, data = self._raw_mtls_request(
                        fallback_host,
                        port,
                        "GET",
                        "/worker/health",
                        timeout=HEARTBEAT_HTTP_TIMEOUT_S,
                    )
                    if code == 200 and isinstance(data, dict) and data.get("ok"):
                        active_host = fallback_host
                        self._persist_node_host(nid, fallback_host, fallback_host=fallback_host)
                        err = ""
                except Exception as fb_exc:
                    err = f"{err}; fallback {fallback_host}: {fb_exc}"

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if code == 200 and isinstance(data, dict) and data.get("ok"):
            probe = data.get("probe") or (self._live.get(nid) or {}).get("probe") or {}
            # Auto-upgrade Secondary from Wi-Fi/LAN to direct Thunderbolt IPv4 when reachable.
            if not _is_link_local_ipv4(active_host):
                new_host, new_fb = self._maybe_prefer_thunderbolt_host(
                    active_host, port, probe, fallback_host=fallback_host
                )
                if new_host != active_host:
                    self._persist_node_host(nid, new_host, fallback_host=new_fb)
            with self._lock:
                self._live[nid] = {
                    "online": True,
                    "status": "online",
                    "last_seen": time.time(),
                    "latency_ms": lat_ms,
                    "probe": probe,
                    "jobs": data.get("jobs") or {},
                    "versions": data.get("versions") or {},
                    "error": None,
                }
            return

        if not err:
            err = f"HTTP {code}"

        with self._lock:
            prev = dict(self._live.get(nid) or {})
            prev.update({
                "online": False,
                "status": "offline",
                "latency_ms": None,
                "error": err,
            })
            self._live[nid] = prev
            callbacks = list(self._failover_callbacks)

        if was_online:
            for cb in callbacks:
                try:
                    cb(nid, dict(node))
                except Exception:
                    pass

    # ---- topology inference & status views
    def _infer_topology(self, enriched_nodes: list[dict]) -> list[dict]:
        """Match Thunderbolt `domain_uuid` <-> `connected_to` across nodes to build link edges."""
        uuid_to_node: dict[str, tuple[str, dict]] = {}
        for n in enriched_nodes:
            probe = n.get("probe") or {}
            for port in probe.get("thunderbolt") or []:
                du = port.get("domain_uuid")
                if du:
                    uuid_to_node[str(du).upper()] = (n["id"], port)

        links: list[dict] = []
        seen_pairs: set[tuple[str, str, str]] = set()
        for n in enriched_nodes:
            probe = n.get("probe") or {}
            rdma_ready = bool((probe.get("rdma") or {}).get("rdma_ready"))
            for port in probe.get("thunderbolt") or []:
                peer_uuid = port.get("connected_to")
                if not peer_uuid:
                    continue
                target = uuid_to_node.get(str(peer_uuid).upper())
                peer_id = target[0] if target else f"external:{peer_uuid[:8]}"
                key = tuple(sorted([n["id"], peer_id])) + (str(port.get("interface") or ""),)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                links.append({
                    "src": n["id"],
                    "dst": peer_id,
                    "src_interface": port.get("interface") or "",
                    "generation": port.get("generation") or "TB4",
                    "speed_gbps": int(port.get("speed_gbps") or 40),
                    "transport": "rdma" if (rdma_ready and target) else "thunderbolt_ip",
                    "peer_name": port.get("peer_name") or "",
                    "paired": bool(target),
                })
        return links

    def status(self) -> dict:
        cl = self._read_cluster_state()
        primary_id = cl.get("primary_id") or "node_primary"
        stored_nodes = cl.get("nodes") or {}
        raw_bench = cl.get("last_benchmark")
        last_bench = None
        bench_links_by_node: dict[str, dict] = {}
        if isinstance(raw_bench, dict):
            b_ts = raw_bench.get("ts") or raw_bench.get("ran_at")
            norm_links = []
            for lk in (raw_bench.get("links") or []):
                if not isinstance(lk, dict):
                    continue
                nlk = dict(lk)
                nlk.setdefault("backend", nlk.get("transport") or "ring")
                if "latency_us" not in nlk and nlk.get("rtt_us") is not None:
                    nlk["latency_us"] = nlk["rtt_us"]
                if "bw_gbps" not in nlk:
                    if nlk.get("throughput_gbps") is not None:
                        nlk["bw_gbps"] = nlk["throughput_gbps"]
                    elif nlk.get("throughput_gbs") is not None:
                        nlk["bw_gbps"] = round(float(nlk["throughput_gbs"]) * 8.0, 2)
                norm_links.append(nlk)
                dst_id = str(nlk.get("dst") or "")
                src_id = str(nlk.get("src") or "")
                measured = {
                    "backend": nlk.get("backend"),
                    "latency_us": nlk.get("latency_us"),
                    "bw_gbps": nlk.get("bw_gbps"),
                    "ts": b_ts,
                }
                if dst_id:
                    bench_links_by_node[dst_id] = measured
                if src_id and src_id not in bench_links_by_node:
                    bench_links_by_node[src_id] = measured
            last_bench = dict(raw_bench)
            last_bench["ts"] = b_ts
            last_bench["links"] = norm_links

        enriched: list[dict] = []

        with self._lock:
            live_copy = {k: dict(v) for k, v in self._live.items()}

        for nid, nd in stored_nodes.items():
            lv = live_copy.get(nid) or {}
            is_primary = (nid == primary_id) or (nd.get("role") == "primary")
            probe = lv.get("probe") or (probe_local_node(self._resolve_models_dir()) if is_primary else {})
            online = True if is_primary else bool(lv.get("online", False))
            limits = dict(DEFAULT_NODE_LIMITS, **(nd.get("limits") or {}))
            mem = probe.get("memory") or {}
            disk = probe.get("disk") or {}
            rdma = probe.get("rdma") or {}
            ram_gb = float(mem.get("total_gb") or probe.get("ram_total_gb") or 0.0)
            wired_gb = float(mem.get("wired_limit_gb") or probe.get("wired_limit_gb") or 0.0)
            wired_used_gb = float(mem.get("wired_used_gb") or probe.get("wired_used_gb") or 0.0)
            ssd_total_gb = float(disk.get("total_gb") or probe.get("ssd_total_gb") or 0.0)
            ssd_free_gb = float(disk.get("free_gb") or probe.get("ssd_free_gb") or 0.0)
            bw_gbs = float(probe.get("bandwidth_gbs") or 0.0)
            vers = probe.get("versions") or lv.get("versions") or {}

            raw_tb = probe.get("thunderbolt") or []
            tb_labels: list[str] = []
            if isinstance(raw_tb, dict):
                raw_tb = raw_tb.get("ports") or []
            if isinstance(raw_tb, list):
                for tp in raw_tb:
                    if isinstance(tp, dict):
                        iface = str(tp.get("interface") or tp.get("port") or tp.get("bus") or "").strip()
                        gen = str(tp.get("generation") or "").strip()
                        spd = tp.get("speed_gbps")
                        lbl = iface or gen
                        if iface and gen and gen not in iface:
                            lbl = f"{iface} ({gen}{f' {spd}Gb/s' if spd else ''})"
                        if lbl:
                            tb_labels.append(lbl)
                    elif tp:
                        tb_labels.append(str(tp))

            raw_rdma_devs = rdma.get("devices") or []
            rdma_dev_names = [
                str(d.get("name") or "").strip() if isinstance(d, dict) else str(d).strip()
                for d in raw_rdma_devs
                if d
            ]
            rdma_dev_names = [d for d in rdma_dev_names if d]

            hardware = {
                "chip": probe.get("chip") or "",
                "ram_gb": round(ram_gb, 2),
                "wired_limit_gb": round(wired_gb, 2),
                "wired_used_gb": round(wired_used_gb, 2),
                "ssd_total_gb": round(ssd_total_gb, 2),
                "ssd_free_gb": round(ssd_free_gb, 2),
                "cpu_cores": int(probe.get("cpu_cores") or 0),
                "bw_gbps": round(bw_gbs, 2),
                "tb_ports": tb_labels,
                "rdma_devices": rdma_dev_names,
                "rdma_ready": bool(rdma.get("rdma_ready")),
                "bridge0_up": bool(rdma.get("bridge0_up")),
                "mlx_version": vers.get("mlx_version") or probe.get("mlx_version"),
                "mlx_lm_version": vers.get("mlx_lm_version") or probe.get("mlx_lm_version"),
                "cluster_rev": vers.get("cluster_rev") or probe.get("cluster_rev") or CLUSTER_REV,
            }
            cert_fp = nd.get("cert_fingerprint") or ""
            node_host = str(nd.get("host") or ("127.0.0.1" if is_primary else ""))
            node_tb_ip = extract_thunderbolt_ipv4(probe) or ""
            node_fb_host = str(nd.get("fallback_host") or "")
            if node_fb_host and not _is_link_local_ipv4(node_fb_host):
                node_lan_ip = node_fb_host
            elif node_host and not _is_link_local_ipv4(node_host):
                node_lan_ip = node_host
            else:
                picked_lan = pick_primary_lan_ip(probe.get("ips") or [])
                node_lan_ip = picked_lan if picked_lan != "127.0.0.1" else node_host

            enriched.append({
                "id": nid,
                "node_id": nid,
                "name": nd.get("name") or nid,
                "role": "primary" if is_primary else "secondary",
                "host": node_host,
                "tb_ip": node_tb_ip,
                "lan_ip": node_lan_ip,
                "fallback_host": node_fb_host,
                "port": int(self.actual_port if is_primary else (nd.get("port") or DEFAULT_WORKER_PORT)),
                "enabled": bool(nd.get("enabled", True)),
                "online": online,
                "status": "online" if online else "offline",
                "last_seen": lv.get("last_seen"),
                "latency_ms": lv.get("latency_ms"),
                "error": lv.get("error"),
                "limits": limits,
                "ram_pct": limits["ram_pct"],
                "ssd_pct": limits["ssd_pct"],
                "cpu_threads": limits["cpu_threads"],
                "cert_fingerprint": cert_fp,
                "cert_fp": cert_fp,
                "added_at": nd.get("added_at"),
                "jobs": lv.get("jobs") or {},
                "probe": probe,
                "hardware": hardware,
                "measured_link": bench_links_by_node.get(nid),
                # Convenience aggregates
                "chip": probe.get("chip") or "",
                "ram_total_gb": round(ram_gb, 2),
                "wired_limit_gb": round(wired_gb, 2),
                "effective_ram_gb": round(ram_gb * (limits["ram_pct"] / 100.0), 2),
                "effective_wired_gb": round(min(wired_gb, ram_gb * (limits["wired_pct"] / 100.0)), 2),
                "bandwidth_gbs": round(bw_gbs, 2),
                "rdma_ready": bool(rdma.get("rdma_ready")),
                "versions": vers,
            })

        enriched.sort(key=lambda x: (0 if x["role"] == "primary" else 1, x["name"].lower()))
        warnings = preflight_warnings(enriched)
        lvl_map = {"error": "err", "err": "err", "warning": "warn", "warn": "warn", "info": "info"}
        preflight = [
            {
                "level": lvl_map.get(str(w.get("severity") or w.get("level") or "info").lower(), "info"),
                "title": str(w.get("title") or "Preflight check"),
                "detail": str(w.get("message") or w.get("detail") or ""),
                "fix_cmd": str(w.get("fix") or w.get("fix_cmd") or ""),
                "code": w.get("code"),
                "node_id": w.get("node_id"),
            }
            for w in warnings
        ]
        topology = self._infer_topology(enriched)
        online_enabled = [n for n in enriched if n["online"] and n["enabled"]]
        primary_node = next((n for n in enriched if n["role"] == "primary"), enriched[0] if enriched else {})
        p_hw = primary_node.get("hardware") or {}
        version_info = {
            "cluster_rev": p_hw.get("cluster_rev") or CLUSTER_REV,
            "mlx_version": p_hw.get("mlx_version"),
            "mlx_lm_version": p_hw.get("mlx_lm_version"),
        }

        return {
            "enabled": True,
            "cluster_id": cl.get("cluster_id") or "",
            "rev": CLUSTER_REV,
            "version": version_info,
            "control_port": self.actual_port,
            "ca_fingerprint": self._pki.ca_fingerprint(),
            "primary_id": primary_id,
            "nodes": enriched,
            "preflight": preflight,
            "warnings": warnings,
            "active_shards": [],
            "kv_parking": {"total_used_gb": 0.0, "nodes": []},
            "topology": topology,
            "last_benchmark": last_bench,
            "totals": {
                "total_nodes": len(enriched),
                "online_nodes": len([n for n in enriched if n["online"]]),
                "enabled_online_nodes": len(online_enabled),
                "total_ram_gb": round(sum(n["ram_total_gb"] for n in online_enabled), 2),
                "total_wired_gb": round(sum(n["effective_wired_gb"] for n in online_enabled), 2),
                "total_bandwidth_gbs": round(sum(n["bandwidth_gbs"] for n in online_enabled), 2),
                "rdma_ready": all(n["rdma_ready"] for n in online_enabled) if len(online_enabled) > 1 else any(n["rdma_ready"] for n in online_enabled),
            },
        }

    def overview_summary(self) -> dict:
        st = self.status()
        t = st["totals"]
        return {
            "enabled": True,
            "cluster_id": st["cluster_id"],
            "rev": st["rev"],
            "primary_id": st["primary_id"],
            "control_port": st["control_port"],
            "node_count": t["total_nodes"],
            "online_count": t["online_nodes"],
            "online_nodes": t["online_nodes"],
            "total_nodes": t["total_nodes"],
            "total_ram_gb": t["total_ram_gb"],
            "pooled_wired_gb": t["total_wired_gb"],
            "total_wired_gb": t["total_wired_gb"],
            "total_bandwidth_gbs": t["total_bandwidth_gbs"],
            "rdma_ready": t["rdma_ready"],
            "warning_count": len(st["warnings"]),
            "nodes": st["nodes"],
            "nodes_brief": [
                {
                    "id": n["id"],
                    "node_id": n["node_id"],
                    "name": n["name"],
                    "role": n["role"],
                    "status": n["status"],
                    "chip": n["chip"],
                    "ram_total_gb": n["ram_total_gb"],
                    "rdma_ready": n["rdma_ready"],
                }
                for n in st["nodes"]
            ],
        }

    # ---- pairing & node CRUD
    def _default_primary_url(self) -> str:
        ip = pick_primary_lan_ip(discover_local_ips())
        return f"https://{ip}:{self.actual_port}"

    def create_pairing_token(self, primary_url: str | None = None) -> dict:
        url = (primary_url or self._default_primary_url()).rstrip("/")
        rec = self.tokens.create(ttl_s=600.0, metadata={"primary_url": url})
        tok = rec["token"]
        install_cmd = f"curl -fsSLk '{url}/cluster/installer.sh?token={tok}' | bash"
        join_cmd = f"whizzfer-worker join {url} --token {tok}"
        return {
            "ok": True,
            "token": tok,
            "created_at": rec["created_at"],
            "expires_at": rec["expires_at"],
            "ttl_s": rec["ttl_s"],
            "primary_url": url,
            "ca_fingerprint": self._pki.ca_fingerprint(),
            "install_cmd": install_cmd,
            "install_command": install_cmd,
            "join_cmd": join_cmd,
        }

    def accept_worker_join(self, payload: dict, client_ip: str = "unknown") -> dict:
        token = str(payload.get("token") or "").strip()
        ok, meta_or_err = self.tokens.consume(token, client_ip=client_ip)
        if not ok:
            return {"ok": False, "error": str(meta_or_err)}

        name = str(payload.get("name") or payload.get("hostname") or "whizzfer-worker").strip()[:64]
        hostname = str(payload.get("hostname") or name).strip()
        port = int(payload.get("port") or DEFAULT_WORKER_PORT)
        if not 1024 <= port <= 65535:
            return {"ok": False, "error": "invalid worker port"}

        ips = [str(ip) for ip in (payload.get("ips") or []) if ip]
        if client_ip and client_ip != "unknown" and client_ip not in ips:
            ips.insert(0, client_ip)
        host = str(payload.get("host") or "").strip()
        if not host:
            host = client_ip if (client_ip and client_ip not in ("unknown", "")) else pick_primary_lan_ip(ips)

        probe = payload.get("probe") if isinstance(payload.get("probe"), dict) else {}
        tb_ip = extract_thunderbolt_ipv4(probe)
        if tb_ip and tb_ip not in ips:
            ips.append(tb_ip)

        node_id = "node_" + secrets.token_hex(4)
        issued = self._pki.issue_node_cert(
            node_id=node_id,
            common_name=hostname or name,
            ips=ips,
            dns_names=[hostname, name],
        )

        preferred_host, fallback_host = self._maybe_prefer_thunderbolt_host(host, port, probe)

        def _add(cl: dict):
            rec = {
                "id": node_id,
                "name": name,
                "role": "secondary",
                "host": preferred_host,
                "port": port,
                "enabled": True,
                "limits": dict(DEFAULT_NODE_LIMITS),
                "cert_fingerprint": issued["fingerprint"],
                "added_at": time.time(),
            }
            if fallback_host:
                rec["fallback_host"] = fallback_host
            cl.setdefault("nodes", {})[node_id] = rec

        self._edit_cluster_state(_add)

        with self._lock:
            self._live[node_id] = {
                "online": True,
                "status": "online",
                "last_seen": time.time(),
                "latency_ms": None,
                "probe": probe,
                "jobs": {},
                "error": None,
            }

        return {
            "ok": True,
            "node_id": node_id,
            "name": name,
            "control_port": self.actual_port,
            "ca_pem": issued["ca_pem"],
            "cert_pem": issued["cert_pem"],
            "key_pem": issued["key_pem"],
            "ca_fingerprint": issued["ca_fingerprint"],
            "cert_fingerprint": issued["fingerprint"],
        }

    def pair_manual(self, host: str, port: int = DEFAULT_WORKER_PORT, token: str = "") -> dict:
        """Manually connect/verify a Secondary worker by host:port over mTLS (or register if valid)."""
        host = str(host or "").strip()
        port = int(port or DEFAULT_WORKER_PORT)
        token = str(token or "").strip()
        if not host:
            raise ValueError("host is required")
        if not 1024 <= port <= 65535:
            raise ValueError("port must be between 1024 and 65535")

        hdrs = {"X-Whizzfer-Pairing-Token": token} if token else None
        # Probe the target over mTLS (works when worker already holds certs signed by our CA)
        code, data = self._raw_mtls_request(host, port, "GET", "/worker/health", headers=hdrs, timeout=4.0)
        if code != 200 or not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"Worker at {host}:{port} failed mTLS health check (HTTP {code})")

        node_id = str(data.get("node_id") or ("node_" + secrets.token_hex(4)))
        name = str(data.get("name") or host)
        probe = data.get("probe") if isinstance(data.get("probe"), dict) else {}

        existing_fb = str(((self._read_cluster_state().get("nodes") or {}).get(node_id) or {}).get("fallback_host") or "")
        preferred_host, fallback_host = self._maybe_prefer_thunderbolt_host(
            host, port, probe, fallback_host=existing_fb or None
        )

        def _upsert(cl: dict):
            existing = cl.setdefault("nodes", {}).get(node_id) or {}
            rec = {
                "id": node_id,
                "name": existing.get("name") or name,
                "role": "secondary",
                "host": preferred_host,
                "port": port,
                "enabled": True,
                "limits": dict(DEFAULT_NODE_LIMITS, **(existing.get("limits") or {})),
                "cert_fingerprint": existing.get("cert_fingerprint") or "",
                "added_at": existing.get("added_at") or time.time(),
            }
            if fallback_host:
                rec["fallback_host"] = fallback_host
            cl["nodes"][node_id] = rec
            return cl["nodes"][node_id]

        rec = self._edit_cluster_state(_upsert)
        with self._lock:
            self._live[node_id] = {
                "online": True,
                "status": "online",
                "last_seen": time.time(),
                "latency_ms": None,
                "probe": probe,
                "jobs": data.get("jobs") or {},
                "error": None,
            }
        node_out = dict(rec, node_id=node_id, status="online")
        return {"ok": True, "node": node_out}

    def update_node(self, node_id: str, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise ValueError("patch must be an object")

        def _upd(cl: dict):
            nodes = cl.setdefault("nodes", {})
            if node_id not in nodes:
                raise KeyError(f"unknown node: {node_id}")
            nd = dict(nodes[node_id])
            if "name" in patch:
                nm = str(patch["name"] or "").strip()[:64]
                if not nm:
                    raise ValueError("name cannot be empty")
                nd["name"] = nm
            if "role" in patch:
                role = str(patch["role"] or "").strip().lower()
                if role not in ("primary", "secondary"):
                    raise ValueError("role must be 'primary' or 'secondary'")
                if role == "primary":
                    for other_id, other_nd in list(nodes.items()):
                        if other_id != node_id and other_nd.get("role") == "primary":
                            o = dict(other_nd)
                            o["role"] = "secondary"
                            nodes[other_id] = o
                    cl["primary_id"] = node_id
                elif cl.get("primary_id") == node_id:
                    other = next((oid for oid in nodes if oid != node_id), None)
                    if other is not None:
                        o = dict(nodes[other])
                        o["role"] = "primary"
                        nodes[other] = o
                        cl["primary_id"] = other
                nd["role"] = role
            if "enabled" in patch:
                nd["enabled"] = bool(patch["enabled"])
            if "host" in patch and nd.get("role") != "primary":
                h = str(patch["host"] or "").strip()
                if not h:
                    raise ValueError("host cannot be empty")
                nd["host"] = h
                if not _is_link_local_ipv4(h):
                    nd["fallback_host"] = h
            if "port" in patch and nd.get("role") != "primary":
                p = int(patch["port"])
                if not 1024 <= p <= 65535:
                    raise ValueError("port must be between 1024 and 65535")
                nd["port"] = p
            if "limits" in patch:
                if not isinstance(patch["limits"], dict):
                    raise ValueError("limits must be an object")
                nd["limits"] = _validate_limits(patch["limits"], nd.get("limits"))
            else:
                # Allow top-level limit keys for convenience
                lim_keys = {k: patch[k] for k in ("ram_pct", "wired_pct", "ssd_pct", "cpu_threads") if k in patch}
                if lim_keys:
                    nd["limits"] = _validate_limits(lim_keys, nd.get("limits"))
            nodes[node_id] = nd
            return nd

        updated = self._edit_cluster_state(_upd)
        node_out = dict(
            updated,
            node_id=updated["id"],
            ram_pct=updated["limits"]["ram_pct"],
            ssd_pct=updated["limits"]["ssd_pct"],
            cpu_threads=updated["limits"]["cpu_threads"],
        )
        return dict(node_out, ok=True, node=node_out)

    def remove_node(self, node_id: str) -> bool:
        cl = self._read_cluster_state()
        primary_id = cl.get("primary_id") or "node_primary"
        if node_id == primary_id:
            raise ValueError("cannot remove the Primary node")
        if node_id not in (cl.get("nodes") or {}):
            return False

        # Best-effort stop any running jobs on the removed worker
        try:
            self.worker_request(node_id, "POST", "/worker/stop", body={"all": True}, timeout=3.0)
        except Exception:
            pass

        def _rm(state: dict):
            return state.setdefault("nodes", {}).pop(node_id, None) is not None

        removed = bool(self._edit_cluster_state(_rm))
        with self._lock:
            self._live.pop(node_id, None)
        return removed

    def probe_node(self, node_id: str) -> dict:
        cl = self._read_cluster_state()
        primary_id = cl.get("primary_id") or "node_primary"
        if node_id == primary_id:
            probe = probe_local_node(self._resolve_models_dir())
            with self._lock:
                self._live[primary_id] = {
                    "online": True,
                    "status": "online",
                    "last_seen": time.time(),
                    "latency_ms": 0.0,
                    "probe": probe,
                    "jobs": {},
                    "error": None,
                }
            return probe

        if node_id not in (cl.get("nodes") or {}):
            raise KeyError(f"unknown node: {node_id}")

        t0 = time.perf_counter()
        code, data = self.worker_request(node_id, "POST", "/worker/probe", body={}, timeout=6.0)
        if code != 200 or not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"probe failed on {node_id} (HTTP {code})")
        probe = data.get("probe") or {}
        with self._lock:
            self._live[node_id] = {
                "online": True,
                "status": "online",
                "last_seen": time.time(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "probe": probe,
                "jobs": (self._live.get(node_id) or {}).get("jobs") or {},
                "error": None,
            }
        return probe

    def run_link_benchmark(self, node_ids: list[str] | None = None, duration_s: float = 2.0) -> dict:
        res = run_link_microbenchmark(self, node_ids=node_ids, duration_s=duration_s)
        if isinstance(res, dict):
            res["ok"] = True
            res["ts"] = res.get("ran_at") or time.time()
            for lk in (res.get("links") or []):
                if isinstance(lk, dict):
                    lk.setdefault("backend", lk.get("transport") or "ring")
                    if "latency_us" not in lk and lk.get("rtt_us") is not None:
                        lk["latency_us"] = lk["rtt_us"]
                    if "bw_gbps" not in lk:
                        if lk.get("throughput_gbps") is not None:
                            lk["bw_gbps"] = lk["throughput_gbps"]
                        elif lk.get("throughput_gbs") is not None:
                            lk["bw_gbps"] = round(float(lk["throughput_gbs"]) * 8.0, 2)

        def _save(cl: dict):
            cl["last_benchmark"] = res

        self._edit_cluster_state(_save)
        return res

    # ---- installer, tuning plist, bundle & push updates
    def worker_bundle_bytes(self) -> tuple[bytes, str]:
        return build_worker_bundle_tarball(_repo_root())

    def installer_script(self, primary_url: str, token: str = "") -> str:
        st = self.status()
        primary_node = next((n for n in st["nodes"] if n["role"] == "primary"), {})
        vers = primary_node.get("versions") or {}
        mlx_v = str(vers.get("mlx_version") or "0.33.0")
        mlx_lm_v = str(vers.get("mlx_lm_version") or "0.32.2")
        return render_installer_script(
            primary_url=primary_url or self._default_primary_url(),
            token=token,
            mlx_version=mlx_v,
            mlx_lm_version=mlx_lm_v,
        )

    def tuning_plist(self, ram_mb: int = 0, disable_bridge0: bool = False) -> str:
        return render_tuning_plist(wired_limit_mb=int(ram_mb or 0), disable_bridge0=bool(disable_bridge0))

    def worker_launch_agent_plist(self, home_dir: str) -> str:
        return render_worker_launch_agent_plist(home_dir)

    def push_worker_update(self, node_id: str, restart: bool = True) -> dict:
        tar_bytes, digest = self.worker_bundle_bytes()
        headers = {
            "Content-Type": "application/gzip",
            "X-Whizzfer-Bundle-SHA256": digest,
        }
        if not restart:
            headers["X-Whizzfer-No-Restart"] = "1"
        code, data = self.worker_request(
            node_id,
            "POST",
            "/worker/update",
            body=tar_bytes,
            headers=headers,
            timeout=30.0,
        )
        if code != 200 or not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"Worker update failed on {node_id} (HTTP {code}): {data}")
        return data

    # ---- distributed rank spawn / stop orchestration
    def _extract_remote_ranks(self, plan: dict) -> list[dict]:
        """Normalize rank assignments from a planner dict into remote-rank specs."""
        cl = self._read_cluster_state()
        primary_id = cl.get("primary_id") or "node_primary"
        raw_ranks = plan.get("ranks") or plan.get("assignments") or plan.get("nodes") or []
        out: list[dict] = []
        for idx, item in enumerate(raw_ranks):
            if not isinstance(item, dict):
                continue
            nid = str(item.get("node_id") or item.get("id") or "")
            rank = int(item.get("rank", idx))
            if not nid or nid == primary_id or rank == 0:
                continue
            out.append({
                "node_id": nid,
                "rank": rank,
                "env": dict(item.get("env") or {}),
                "args": list(item.get("args") or []),
                "topology_files": dict(item.get("topology_files") or {}),
                "script": item.get("script") or plan.get("script") or "serve_mlx_cluster.py",
                "command": item.get("command"),
            })
        return out

    def spawn_remote_ranks(self, deploy_id: str, plan: dict, worker_args: list[str] | None = None) -> dict:
        """Spawn all Secondary worker ranks in parallel with automatic rollback on failure."""
        remote_ranks = self._extract_remote_ranks(plan)
        if not remote_ranks:
            return {"ok": True, "deploy_id": deploy_id, "spawned": []}

        st = self.status()
        nodes_by_id = {n["id"]: n for n in st["nodes"]}
        primary_url = self._default_primary_url()
        rdma_exchange_url = f"{primary_url}/cluster/rdma-exchange"
        shared_env = dict(plan.get("env") or {})
        shared_topo = dict(plan.get("topology_files") or {})
        if plan.get("ibv_devices") and "ibv_devices.json" not in shared_topo:
            shared_topo["ibv_devices.json"] = plan["ibv_devices"]
        if plan.get("hostfile") and "hostfile.json" not in shared_topo:
            shared_topo["hostfile.json"] = plan["hostfile"]
        if plan.get("mlx_jaccl_ring"):
            shared_env.setdefault("MLX_JACCL_RING", "1")
        if str(plan.get("backend") or "").lower() == "jaccl" and plan.get("coordinator_host"):
            shared_env.setdefault(
                "MLX_JACCL_COORDINATOR",
                f"{plan['coordinator_host']}:{int(plan.get('coordinator_port') or 32320)}",
            )
        world_size = int(plan.get("world_size") or (len(remote_ranks) + 1))
        plan_backend = str(plan.get("backend") or ("solo" if world_size <= 1 else "ring")).lower()
        plan_model = ""
        if isinstance(plan.get("model"), dict):
            plan_model = str(plan["model"].get("path") or plan["model"].get("name") or "")

        def _spawn_one(spec: dict) -> dict:
            nid = spec["node_id"]
            nd = nodes_by_id.get(nid)
            if not nd:
                raise KeyError(f"unknown node_id in plan: {nid}")
            if not nd.get("online"):
                raise RuntimeError(f"node {nd['name']} ({nid}) is offline")

            limits = nd.get("limits") or DEFAULT_NODE_LIMITS
            probe = nd.get("probe") or {}
            mem = probe.get("memory") or {}
            disk = probe.get("disk") or {}
            ram_bytes = int(float(mem.get("total_gb") or 0) * (1024 ** 3) * (limits["ram_pct"] / 100.0))
            wired_bytes = int(float(mem.get("wired_limit_gb") or 0) * (1024 ** 3) * (limits["wired_pct"] / 100.0))
            ssd_bytes = int(float(disk.get("total_gb") or 0) * (1024 ** 3) * (limits["ssd_pct"] / 100.0))

            env = dict(shared_env)
            env.update(spec["env"])
            env["MLX_RANK"] = str(spec["rank"])
            env.setdefault("WHIZZFER_RDMA_EXCHANGE_URL", rdma_exchange_url)
            env.setdefault("WHIZZFER_PRIMARY_URL", primary_url)
            env.setdefault("WHIZZFER_DEPLOY_ID", deploy_id)
            env.setdefault("WHIZZFER_WORLD_SIZE", str(world_size))
            if ram_bytes > 0:
                env.setdefault("WHIZZFER_RAM_LIMIT_BYTES", str(ram_bytes))
            if wired_bytes > 0:
                env.setdefault("WHIZZFER_WIRED_LIMIT_BYTES", str(wired_bytes))
            if ssd_bytes > 0:
                env.setdefault("WHIZZFER_SSD_LIMIT_BYTES", str(ssd_bytes))
            if int(limits.get("cpu_threads") or 0) > 0:
                env.setdefault("WHIZZFER_CPU_THREADS", str(int(limits["cpu_threads"])))

            topo = dict(shared_topo)
            topo.update(spec["topology_files"])
            args = list(worker_args or []) + list(spec["args"] or [])

            req_body = {
                "deploy_id": deploy_id,
                "rank": spec["rank"],
                "world_size": world_size,
                "backend": plan_backend,
                "model": plan_model,
                "plan": plan,
                "env": env,
                "args": args,
                "topology_files": topo,
                "script": spec["script"],
            }
            if spec.get("command"):
                req_body["command"] = spec["command"]

            code, resp = self.worker_request(nid, "POST", "/worker/spawn", body=req_body, timeout=15.0)
            if code != 200 or not isinstance(resp, dict) or not resp.get("ok"):
                raise RuntimeError(f"spawn failed on {nid} (HTTP {code}): {resp}")
            return {"node_id": nid, "rank": spec["rank"], "pid": resp.get("pid"), "response": resp}

        spawned: list[dict] = []
        errors: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(remote_ranks))) as ex:
            futs = {ex.submit(_spawn_one, spec): spec for spec in remote_ranks}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    spawned.append(fut.result())
                except Exception as exc:
                    errors.append(str(exc))

        if errors:
            # Roll back any ranks that already spawned
            with self._lock:
                self._deploy_nodes[deploy_id] = [s["node_id"] for s in spawned]
            self.stop_remote_ranks(deploy_id)
            raise RuntimeError("Failed to spawn remote ranks: " + "; ".join(errors))

        with self._lock:
            self._deploy_nodes[deploy_id] = [s["node_id"] for s in spawned]

        spawned.sort(key=lambda x: x["rank"])
        return {"ok": True, "deploy_id": deploy_id, "spawned": spawned}

    def stop_remote_ranks(self, deploy_id: str) -> dict:
        with self._lock:
            tracked = list(self._deploy_nodes.pop(deploy_id, []))

        if not tracked:
            cl = self._read_cluster_state()
            primary_id = cl.get("primary_id") or "node_primary"
            tracked = [
                nid for nid, nd in (cl.get("nodes") or {}).items()
                if nid != primary_id and nd.get("role") != "primary"
            ]

        results: dict[str, dict] = {}
        if not tracked:
            return {"ok": True, "deploy_id": deploy_id, "results": results}

        def _stop_one(nid: str):
            try:
                code, resp = self.worker_request(
                    nid,
                    "POST",
                    "/worker/stop",
                    body={"deploy_id": deploy_id},
                    timeout=6.0,
                )
                return nid, {"ok": code == 200, "status": code, "response": resp}
            except Exception as exc:
                return nid, {"ok": False, "error": str(exc)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tracked))) as ex:
            for nid, res in ex.map(_stop_one, tracked):
                results[nid] = res

        return {"ok": True, "deploy_id": deploy_id, "results": results}

    # ---- RDMA out-of-band barrier (strict <= 10s timeout)
    def handle_rdma_exchange(
        self,
        job_id: str,
        rank: int,
        size: int,
        payload_b64: str,
        timeout_s: float = RDMA_EXCHANGE_MAX_TIMEOUT_S,
    ) -> dict:
        """Thread-safe N-rank barrier gathering `size` base64 payloads with strict <=10s timeout."""
        job_id = str(job_id or "").strip()
        rank = int(rank)
        size = int(size)
        timeout = max(0.1, min(float(timeout_s or RDMA_EXCHANGE_MAX_TIMEOUT_S), RDMA_EXCHANGE_MAX_TIMEOUT_S))

        if not job_id:
            return {"ok": False, "error": "job_id is required"}
        if size < 1 or size > 64:
            return {"ok": False, "error": f"invalid size: {size}"}
        if not (0 <= rank < size):
            return {"ok": False, "error": f"rank {rank} out of range [0, {size})"}
        if not isinstance(payload_b64, str):
            return {"ok": False, "error": "payload_b64 must be a string"}

        with self._rdma_lock:
            barrier = self._rdma_barriers.get(job_id)
            if barrier is None or barrier.done or barrier.aborted or barrier.size != size:
                barrier = _RdmaBarrier(job_id, size)
                self._rdma_barriers[job_id] = barrier

        deadline = time.monotonic() + timeout
        with barrier.cond:
            barrier.payloads[rank] = payload_b64
            if len(barrier.payloads) >= barrier.size:
                barrier.done = True
                barrier.cond.notify_all()
            else:
                while not barrier.done and not barrier.aborted:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        barrier.aborted = True
                        barrier.error = "timeout"
                        barrier.cond.notify_all()
                        break
                    barrier.cond.wait(timeout=rem)

            if barrier.done and not barrier.aborted:
                ordered = [barrier.payloads[i] for i in range(barrier.size)]
                result = {"ok": True, "job_id": job_id, "size": barrier.size, "payloads": ordered}
            else:
                result = {
                    "ok": False,
                    "error": barrier.error or "timeout",
                    "job_id": job_id,
                    "arrived": sorted(barrier.payloads.keys()),
                    "expected": barrier.size,
                }

            barrier.waiters_remaining -= 1
            cleanup = barrier.waiters_remaining <= 0 or barrier.aborted

        if cleanup:
            with self._rdma_lock:
                if self._rdma_barriers.get(job_id) is barrier:
                    self._rdma_barriers.pop(job_id, None)

        return result

    # ---- LAN HTTP Range shard proxy
    def _resolve_shard_path(self, repo_or_path: str, filename: str) -> str | None:
        raw_file = str(filename or "").strip().lstrip("/")
        if not raw_file or ".." in raw_file.split("/") or os.path.isabs(raw_file):
            return None

        target = str(repo_or_path or "").strip()
        if not target:
            return None

        candidate_roots: list[str] = []
        if os.path.isdir(target):
            candidate_roots.append(os.path.abspath(target))
        else:
            models_dir = self._resolve_models_dir()
            if models_dir:
                candidate_roots.append(os.path.abspath(os.path.join(models_dir, target)))
                # HF hub cache convention: models--org--repo/snapshots/<rev>
                hf_dir = os.path.join(models_dir, "models--" + target.replace("/", "--"), "snapshots")
                if os.path.isdir(hf_dir):
                    snaps = sorted(os.listdir(hf_dir), reverse=True)
                    for s in snaps:
                        candidate_roots.append(os.path.abspath(os.path.join(hf_dir, s)))
                leaf = target.split("/")[-1]
                candidate_roots.append(os.path.abspath(os.path.join(models_dir, leaf)))

        for root in candidate_roots:
            if not os.path.isdir(root):
                continue
            full = os.path.abspath(os.path.join(root, raw_file))
            if (full == root or full.startswith(root + os.sep)) and os.path.isfile(full):
                return full
        return None

    def stream_shard_file(self, repo_or_path: str, filename: str, range_hdr: str | None = None) -> dict:
        """Resolve a local model shard and compute HTTP Range slice metadata for streaming."""
        path = self._resolve_shard_path(repo_or_path, filename)
        if not path:
            return {"status": 404, "headers": {"Content-Type": "application/json"}, "error": "shard_not_found"}

        size = os.path.getsize(path)
        base_headers = {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
        }

        if not range_hdr:
            return {
                "status": 200,
                "headers": {**base_headers, "Content-Length": str(size)},
                "path": path,
                "offset": 0,
                "length": size,
                "total_size": size,
            }

        m = RANGE_RE.match(str(range_hdr).strip())
        if not m or size == 0:
            return {
                "status": 416,
                "headers": {**base_headers, "Content-Range": f"bytes */{size}"},
                "error": "invalid_range",
            }

        start_s, end_s = m.group(1), m.group(2)
        if not start_s and not end_s:
            return {
                "status": 416,
                "headers": {**base_headers, "Content-Range": f"bytes */{size}"},
                "error": "invalid_range",
            }

        if not start_s:
            suffix = int(end_s)
            start = max(0, size - suffix)
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else (size - 1)

        if start >= size or end < start:
            return {
                "status": 416,
                "headers": {**base_headers, "Content-Range": f"bytes */{size}"},
                "error": "range_not_satisfiable",
            }

        end = min(end, size - 1)
        length = (end - start) + 1
        return {
            "status": 206,
            "headers": {
                **base_headers,
                "Content-Length": str(length),
                "Content-Range": f"bytes {start}-{end}/{size}",
            },
            "path": path,
            "offset": start,
            "length": length,
            "total_size": size,
        }

    # ---- Primary mTLS + pairing bootstrap HTTP handler
    def _make_control_handler(self):
        coord = self

        class ControlHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _peer_authenticated(self) -> bool:
                try:
                    cert = self.connection.getpeercert()
                    return bool(cert)
                except Exception:
                    return False

            def _send_json(self, status: int, data: dict):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self, limit: int = 2 * 1024 * 1024) -> dict:
                cl = self.headers.get("Content-Length", "0").strip()
                length = int(cl) if cl.isdigit() else 0
                if length < 0 or length > limit:
                    raise ValueError("request body too large")
                raw = self.rfile.read(length) if length > 0 else b""
                if not raw:
                    return {}
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("body must be JSON object")
                return obj

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path == "/cluster/ping":
                    self._send_json(200, {
                        "ok": True,
                        "rev": CLUSTER_REV,
                        "ca_fingerprint": coord._pki.ca_fingerprint(),
                    })
                    return

                if path == "/cluster/installer.sh":
                    qs = urllib.parse.parse_qs(parsed.query)
                    tok = (qs.get("token") or [""])[0]
                    host_hdr = self.headers.get("Host") or ""
                    primary_url = f"https://{host_hdr}" if host_hdr else coord._default_primary_url()
                    script = coord.installer_script(primary_url=primary_url, token=tok).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/x-shellscript; charset=utf-8")
                    self.send_header("Content-Length", str(len(script)))
                    self.end_headers()
                    self.wfile.write(script)
                    return

                if path == "/cluster/worker-bundle.tar.gz":
                    tar_bytes, digest = coord.worker_bundle_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("X-Whizzfer-Bundle-SHA256", digest)
                    self.send_header("Content-Length", str(len(tar_bytes)))
                    self.end_headers()
                    self.wfile.write(tar_bytes)
                    return

                if path.startswith("/cluster/shards/"):
                    if not self._peer_authenticated():
                        self._send_json(403, {"ok": False, "error": "client_cert_required"})
                        return
                    rest = path[len("/cluster/shards/"):]
                    parts = rest.split("/", 1)
                    if len(parts) != 2:
                        self._send_json(400, {"ok": False, "error": "expected /cluster/shards/<model>/<file>"})
                        return
                    model_id = urllib.parse.unquote(parts[0])
                    fname = urllib.parse.unquote(parts[1])
                    info = coord.stream_shard_file(model_id, fname, self.headers.get("Range"))
                    status = info["status"]
                    if status not in (200, 206):
                        self._send_json(status, {"ok": False, "error": info.get("error", "error")})
                        return
                    self.send_response(status)
                    for k, v in info["headers"].items():
                        self.send_header(k, v)
                    self.end_headers()
                    with open(info["path"], "rb") as fh:
                        fh.seek(info["offset"])
                        remaining = info["length"]
                        while remaining > 0:
                            chunk = fh.read(min(1024 * 1024, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    return

                self._send_json(404, {"ok": False, "error": "not_found"})

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                try:
                    if path == "/cluster/pair/bootstrap":
                        body = self._read_json()
                        client_ip = self.client_address[0] if self.client_address else "unknown"
                        res = coord.accept_worker_join(body, client_ip=client_ip)
                        status = 200 if res.get("ok") else (429 if res.get("error") == "rate_limited" else 401)
                        self._send_json(status, res)
                        return

                    if not self._peer_authenticated():
                        self._send_json(403, {"ok": False, "error": "client_cert_required"})
                        return

                    if path == "/cluster/rdma-exchange":
                        body = self._read_json()
                        res = coord.handle_rdma_exchange(
                            job_id=body.get("job_id", ""),
                            rank=body.get("rank", -1),
                            size=body.get("size", 0),
                            payload_b64=body.get("payload_b64", ""),
                            timeout_s=body.get("timeout_s", RDMA_EXCHANGE_MAX_TIMEOUT_S),
                        )
                        self._send_json(200 if res.get("ok") else 408, res)
                        return

                    self._send_json(404, {"ok": False, "error": "not_found"})
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})

        return ControlHandler
