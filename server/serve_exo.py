"""Whizzfer exo cluster adapter server (stdlib only).

Connects Whizzfer to an existing exo node/cluster (default http://127.0.0.1:52415) and speaks Whizzfer's
backend HTTP/SSE/telemetry contract:
  - Discovers cluster topology via GET /state and /v1/models
  - Attaches to an already-running instance for exo_model, or selects a placement via GET /instance/previews
    and creates one via POST /instance (awaiting readiness via /instance/await or /state polling)
  - Proxies /v1/chat/completions and /v1/responses (streaming + non-streaming), injecting Whizzfer timings
    and translating cluster topology into /api/status and /api/stats
  - Cleans up owned instances on SIGTERM/SIGINT via DELETE /instance/{id} unless exo_keep_instance is True
"""
import argparse
import collections
import http.client
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import settings as cfg  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

MODEL_ID = "exo-cluster"
LIVE_KEYS = ["exo_temp", "exo_top_p"]


def _validate_exo_url(url):
    base = str(url or "http://127.0.0.1:52415").strip().rstrip("/")
    u = urlparse(base)
    if u.scheme not in ("http", "https") or not u.netloc:
        raise ValueError(f"invalid exo_url {url!r} (expected http://host:port)")
    return base


def _http_json(url, method="GET", payload=None, timeout=10.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8") or "{}"
        return resp.status, json.loads(raw)


def _parse_cluster_state(st, base_url, instance_id=None, sharding="auto"):
    """Normalize exo /state payload into Whizzfer's exo_cluster summary dict."""
    nodes_out = []
    if isinstance(st, dict):
        raw_profiles = st.get("nodeProfiles") or st.get("node_profiles") or {}
        raw_identities = st.get("nodeIdentities") or st.get("node_identities") or {}
        raw_nodes = st.get("nodes") or {}
        if isinstance(raw_profiles, dict) and raw_profiles:
            for nid, prof in raw_profiles.items():
                if not isinstance(prof, dict):
                    continue
                ident = raw_identities.get(nid) if isinstance(raw_identities, dict) else {}
                mem = prof.get("memory") if isinstance(prof.get("memory"), dict) else {}
                ram_tot = float(mem.get("ramTotal") or mem.get("ram_total") or prof.get("memory_bytes") or 0)
                ram_avail = float(mem.get("ramAvailable") or mem.get("ram_available") or 0)
                tot_mb = ram_tot / (1024 * 1024) if ram_tot > 10_000_000 else ram_tot
                avail_mb = ram_avail / (1024 * 1024) if ram_avail > 10_000_000 else ram_avail
                nodes_out.append({
                    "id": nid,
                    "name": (ident or {}).get("friendlyName") or prof.get("modelId") or prof.get("chipId") or nid[:12],
                    "chip": prof.get("chipId") or prof.get("chip") or "",
                    "memory_mb": round(tot_mb),
                    "available_mb": round(avail_mb),
                })
        elif isinstance(raw_nodes, list):
            for idx, nd in enumerate(raw_nodes):
                if isinstance(nd, dict):
                    tot_mb = float(nd.get("memory_mb") or 0)
                    avail_mb = float(nd.get("available_mb") or tot_mb)
                    nodes_out.append({"id": str(nd.get("id") or idx), "name": str(nd.get("name") or f"node-{idx}"),
                                      "chip": str(nd.get("chip") or ""), "memory_mb": round(tot_mb),
                                      "available_mb": round(avail_mb)})
        elif isinstance(raw_nodes, dict):
            for nid, nd in raw_nodes.items():
                if isinstance(nd, dict):
                    tot_mb = float(nd.get("memory_mb") or 0)
                    avail_mb = float(nd.get("available_mb") or tot_mb)
                    nodes_out.append({"id": str(nid), "name": str(nd.get("name") or nid[:12]),
                                      "chip": str(nd.get("chip") or ""), "memory_mb": round(tot_mb),
                                      "available_mb": round(avail_mb)})
    return {
        "url": base_url,
        "reachable": True,
        "nodes": nodes_out,
        "node_count": len(nodes_out),
        "total_memory_mb": round(sum(n["memory_mb"] for n in nodes_out)),
        "available_memory_mb": round(sum(n["available_mb"] for n in nodes_out)),
        "instance_id": instance_id,
        "sharding": sharding,
    }


def _extract_instance_model(inst_obj):
    """Extract the model id from various exo instance JSON representations."""
    if not isinstance(inst_obj, dict):
        return ""
    # Nested tagged union e.g. {"MlxRingInstance": {"shardAssignments": {"modelId": "..."}}}
    for val in inst_obj.values():
        if isinstance(val, dict):
            sa = val.get("shardAssignments") or val.get("shard_assignments")
            if isinstance(sa, dict) and (sa.get("modelId") or sa.get("model_id")):
                return str(sa.get("modelId") or sa.get("model_id"))
            if val.get("modelId") or val.get("model_id") or val.get("model"):
                return str(val.get("modelId") or val.get("model_id") or val.get("model"))
    sa = inst_obj.get("shardAssignments") or inst_obj.get("shard_assignments")
    if isinstance(sa, dict) and (sa.get("modelId") or sa.get("model_id")):
        return str(sa.get("modelId") or sa.get("model_id"))
    return str(inst_obj.get("modelId") or inst_obj.get("model_id") or inst_obj.get("model") or "")


def _extract_instance_id(inst_obj, fallback=""):
    if isinstance(inst_obj, dict):
        if inst_obj.get("instanceId") or inst_obj.get("instance_id") or inst_obj.get("id"):
            return str(inst_obj.get("instanceId") or inst_obj.get("instance_id") or inst_obj.get("id"))
        for val in inst_obj.values():
            if isinstance(val, dict) and (val.get("instanceId") or val.get("instance_id") or val.get("id")):
                return str(val.get("instanceId") or val.get("instance_id") or val.get("id"))
    return str(fallback or "")


def _instance_runner_ids(inst_obj):
    """Extract runner IDs referenced by an exo instance object (if present)."""
    out = set()
    if not isinstance(inst_obj, dict):
        return out
    for src in [inst_obj] + [v for v in inst_obj.values() if isinstance(v, dict)]:
        sa = src.get("shardAssignments") or src.get("shard_assignments")
        if isinstance(sa, dict):
            ntor = sa.get("nodeToRunner") or sa.get("node_to_runner")
            if isinstance(ntor, dict):
                out.update(str(v) for v in ntor.values() if v)
            rtos = sa.get("runnerToShard") or sa.get("runner_to_shard")
            if isinstance(rtos, dict):
                out.update(str(k) for k in rtos.keys() if k)
    return out


def _instance_is_ready(st, instance_id):
    """Best-effort readiness check from exo /state scoped strictly to instance_id."""
    if not isinstance(st, dict) or not instance_id:
        return False
    insts = st.get("instances") or {}
    if isinstance(insts, dict) and instance_id in insts:
        obj = insts[instance_id]
        runners = st.get("runners") or {}
        target_rids = _instance_runner_ids(obj)
        if isinstance(runners, dict) and runners and target_rids:
            statuses = []
            for rid in target_rids:
                r = runners.get(rid)
                if isinstance(r, dict):
                    s = str(r.get("status") or r.get("state") or "").lower()
                    if s:
                        statuses.append(s)
                    elif len(r) == 1:
                        statuses.append(next(iter(r.keys())).lower())
            if statuses:
                if any("failed" in s or "error" in s for s in statuses):
                    raise RuntimeError(f"exo runner failed while loading instance {instance_id}")
                if len(statuses) == len(target_rids) and all("ready" in s or "running" in s or "loaded" in s for s in statuses):
                    return True
                return False
        if isinstance(obj, dict):
            s = str(obj.get("status") or obj.get("state") or "").lower()
            if s in ("ready", "running", "loaded"):
                return True
            if s in ("failed", "error"):
                raise RuntimeError(f"exo instance {instance_id} failed")
            if not s and not target_rids:
                return True
    elif isinstance(insts, list):
        for it in insts:
            if _extract_instance_id(it) == instance_id:
                s = str((it or {}).get("status") or (it or {}).get("state") or "ready").lower()
                if s in ("ready", "running", "loaded"):
                    return True
                if s in ("failed", "error"):
                    raise RuntimeError(f"exo instance {instance_id} failed")
    return False


def _pick_preview(previews_raw, sharding_pref="auto"):
    """Pick the best valid preview from GET /instance/previews response."""
    items = []
    if isinstance(previews_raw, list):
        items = previews_raw
    elif isinstance(previews_raw, dict):
        items = previews_raw.get("previews") or previews_raw.get("data") or []
    valid = [p for p in items if isinstance(p, dict) and not p.get("error") and p.get("instance")]
    if not valid:
        valid = [p for p in items if isinstance(p, dict) and not p.get("error")]
    if not valid:
        return None
    pref = str(sharding_pref or "auto").lower()
    if pref in ("pipeline", "tensor"):
        for p in valid:
            s = str(p.get("sharding") or json.dumps(p)).lower()
            if pref in s:
                return p
    return valid[0]


class ExoAdapter:
    """Manages exo instance lifecycle, proxying, and live Whizzfer telemetry."""

    def __init__(self, values, exo_url=None, exo_model=None):
        self.values = dict(values)
        self.exo_url = _validate_exo_url(exo_url or values.get("exo_url") or "http://127.0.0.1:52415")
        self.exo_model = str(exo_model or values.get("exo_model") or "").strip()
        if not self.exo_model:
            raise ValueError("exo_model is required (specify a model ID or HF repo ID)")
        self.ctx = int(values.get("exo_ctx") or 32768)
        self.sharding = str(values.get("exo_sharding") or "auto").lower()
        self.keep_instance = bool(values.get("exo_keep_instance", False))
        self.temp = float(values.get("exo_temp") if values.get("exo_temp") is not None else 0.7)
        self.top_p = float(values.get("exo_top_p") if values.get("exo_top_p") is not None else 0.95)

        self.instance_id = None
        self.owns_instance = False
        self.proxy_only = False
        self.started = time.time()
        self.loaded_s = 0.0
        self.state_lock = threading.Lock()
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0}
        self._cluster_cache = (0.0, None)

    def set_live(self, patch):
        with self.state_lock:
            if "exo_temp" in patch and patch["exo_temp"] is not None:
                self.temp = max(0.0, min(2.0, float(patch["exo_temp"])))
                self.values["exo_temp"] = self.temp
            if "exo_top_p" in patch and patch["exo_top_p"] is not None:
                self.top_p = max(0.0, min(1.0, float(patch["exo_top_p"])))
                self.values["exo_top_p"] = self.top_p

    def connect_and_place(self, wait_timeout=300.0):
        """Connect to exo, attach to an existing instance or place a new one, and await readiness."""
        st = None
        try:
            _, st = _http_json(self.exo_url + "/state", timeout=5.0)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise RuntimeError(f"exo /state returned HTTP {e.code}")
        except Exception as e:
            # Try /v1/models fallback before failing
            try:
                _http_json(self.exo_url + "/v1/models", timeout=5.0)
                self.proxy_only = True
                print(f"exo adapter connected in direct OpenAI proxy mode to {self.exo_url}", flush=True)
                return
            except Exception:
                raise RuntimeError(f"cannot reach exo at {self.exo_url}: {e}")

        if isinstance(st, dict):
            self._cluster_cache = (time.time(), _parse_cluster_state(st, self.exo_url, sharding=self.sharding))
            # 1. Check if an instance for exo_model already exists
            insts = st.get("instances") or {}
            items = list(insts.items()) if isinstance(insts, dict) else [(_extract_instance_id(x), x) for x in (insts if isinstance(insts, list) else [])]
            for iid, iobj in items:
                if _extract_instance_model(iobj) == self.exo_model:
                    self.instance_id = str(iid or _extract_instance_id(iobj))
                    self.owns_instance = False
                    print(f"attached to existing exo instance {self.instance_id} for {self.exo_model}", flush=True)
                    return

        # 2. Request placement previews
        q = urllib.parse.urlencode({"model_id": self.exo_model})
        try:
            _, previews = _http_json(f"{self.exo_url}/instance/previews?{q}", timeout=15.0)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                self.proxy_only = True
                print(f"exo does not expose /instance/previews; using direct OpenAI proxy mode", flush=True)
                return
            raise RuntimeError(f"exo /instance/previews failed (HTTP {e.code})")

        chosen = _pick_preview(previews, self.sharding)
        if not chosen:
            raise RuntimeError(f"exo returned no valid placement preview for {self.exo_model}")

        inst_payload = {"instance": chosen["instance"]} if "instance" in chosen else chosen
        print(f"placing {self.exo_model} on exo cluster ({self.sharding})...", flush=True)
        _, created = _http_json(self.exo_url + "/instance", method="POST", payload=inst_payload, timeout=30.0)
        self.instance_id = _extract_instance_id(created) or _extract_instance_id(inst_payload.get("instance"))
        self.owns_instance = True

        # 3. Wait for readiness via /state polling (or /instance/await)
        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            try:
                _, cur_st = _http_json(self.exo_url + "/state", timeout=5.0)
                self._cluster_cache = (time.time(), _parse_cluster_state(cur_st, self.exo_url, self.instance_id, self.sharding))
                if not self.instance_id:
                    insts = cur_st.get("instances") or {}
                    if isinstance(insts, dict):
                        for iid, iobj in insts.items():
                            if _extract_instance_model(iobj) == self.exo_model:
                                self.instance_id = str(iid)
                                break
                if self.instance_id and _instance_is_ready(cur_st, self.instance_id):
                    print(f"exo instance {self.instance_id} is ready", flush=True)
                    return
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(0.5)
        print(f"exo instance {self.instance_id or '?'} placement still warming up; continuing to serve", flush=True)

    def cleanup(self):
        if self.owns_instance and not self.keep_instance and self.instance_id:
            try:
                url = f"{self.exo_url}/instance/{urllib.parse.quote(self.instance_id, safe='')}"
                req = urllib.request.Request(url, method="DELETE")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    resp.read()
                print(f"deleted exo instance {self.instance_id}", flush=True)
            except Exception as e:
                print(f"exo cleanup warning ({self.instance_id}): {e}", file=sys.stderr, flush=True)
            self.owns_instance = False

    def cluster_snapshot(self):
        now = time.time()
        if self._cluster_cache[1] is not None and (now - self._cluster_cache[0]) < 2.0:
            return self._cluster_cache[1]
        try:
            _, st = _http_json(self.exo_url + "/state", timeout=1.5)
            snap = _parse_cluster_state(st, self.exo_url, self.instance_id, self.sharding)
        except Exception:
            snap = {
                "url": self.exo_url, "reachable": False, "nodes": [], "node_count": 0,
                "total_memory_mb": 0, "available_memory_mb": 0,
                "instance_id": self.instance_id, "sharding": self.sharding,
            }
        self._cluster_cache = (now, snap)
        return snap

    def status_dict(self):
        with self.state_lock:
            act = dict(self.active) if self.active else None
            last = dict(self.history[-1]) if self.history else None
            totals = dict(self.totals)
        return {
            "engine": "ready",
            "model": MODEL_ID,
            "backend": "exo",
            "exo_model": self.exo_model,
            "ctx": self.ctx,
            "position": 0,
            "loaded_s": round(self.loaded_s, 2),
            "uptime_s": round(time.time() - self.started, 1),
            "mtp": False,
            "can_switch": False,
            "mode": "exo",
            "spec": 0,
            "drafts": 0,
            "active": act,
            "last": last,
            "sessions": [],
            "totals": totals,
            "engine_features": {"exo": True, "distributed": True, "responses_api": True},
            "exo_cluster": self.cluster_snapshot(),
        }

    def stats_dict(self):
        with self.state_lock:
            return {
                "model": MODEL_ID,
                "backend": "exo",
                "requests": list(self.history),
                "totals": dict(self.totals),
                "active": dict(self.active) if self.active else None,
                "ctx": self.ctx,
                "uptime_s": round(time.time() - self.started, 1),
                "loaded_s": round(self.loaded_s, 2),
            }

    def record(self, rec):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
            self.totals["reused_tokens"] += int(rec.get("reused_tokens") or 0)
            self.totals["completion_tokens"] += int(rec.get("completion_tokens") or 0)


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def _open_exo_conn(base_url, timeout=3600):
    u = urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    prefix = u.path.rstrip("/")
    if u.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout), prefix
    return http.client.HTTPConnection(host, port, timeout=timeout), prefix


def make_handler(adp, port, defaults):
    hosts = cfg.allowed_hosts(defaults)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode("utf-8"))

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ}})

        def _guard(self):
            bad = local_request_ok(self, port, hosts)
            if bad:
                self._err(403, bad, "forbidden")
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            p = urlparse(self.path).path
            if p == "/health":
                return self._json(200, {"status": "ok", "model": MODEL_ID, "backend": "exo",
                                        "exo_url": adp.exo_url, "instance_id": adp.instance_id})
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model", "owned_by": "whizzfer",
                              "context_window": adp.ctx}],
                })
            if p == "/api/status":
                return self._json(200, adp.status_dict())
            if p == "/api/settings":
                return self._json(200, {"values": adp.values, "live": LIVE_KEYS, "mode": "exo"})
            if p == "/api/stats":
                return self._json(200, adp.stats_dict())
            if p.startswith("/v1/responses/"):
                return self._proxy_get(self.path)
            self._err(404, "not found", "not_found_error")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = json.loads(read_body(self) or b"{}")
            except ValueError:
                return self._err(400, "invalid JSON")
            p = urlparse(self.path).path
            if p == "/api/sessions/evict":
                return self._json(200, {"evicted": [], "freed_bytes": 0})
            if p in ("/api/settings", "/api/mode"):
                adp.set_live(body)
                return self._json(200, {"ok": True, "status": adp.status_dict(), "values": adp.values})
            if p in ("/v1/chat/completions", "/v1/responses"):
                return self._proxy_post(p, body)
            self._err(404, "not found", "not_found_error")

        def _proxy_get(self, path):
            conn, prefix = _open_exo_conn(adp.exo_url, timeout=30)
            try:
                conn.request("GET", prefix + path, headers={"Accept": "application/json", "Connection": "close"})
                resp = conn.getresponse()
                raw = resp.read()
                ctype = resp.getheader("Content-Type", "application/json")
                if "application/json" in ctype:
                    try:
                        obj = json.loads(raw.decode("utf-8") or "{}")
                        if isinstance(obj, dict) and "model" in obj:
                            obj["model"] = MODEL_ID
                        return self._json(resp.status, obj)
                    except ValueError:
                        pass
                self._send(resp.status, raw, ctype=ctype)
            except OSError as e:
                self._err(502, f"exo unreachable at {adp.exo_url}: {e}", "bad_gateway")
            finally:
                conn.close()

        def _proxy_post(self, path, body):
            out_body = dict(body)
            out_body["model"] = adp.exo_model
            if path == "/v1/chat/completions":
                if out_body.get("temperature") is None:
                    out_body["temperature"] = adp.temp
                if out_body.get("top_p") is None:
                    out_body["top_p"] = adp.top_p
            stream = bool(out_body.get("stream"))
            payload = json.dumps(out_body).encode("utf-8")

            t0 = time.perf_counter()
            with adp.state_lock:
                adp.active = {
                    "endpoint": path, "phase": "prefill", "started": time.time(),
                    "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
                    "predicted_per_second": None, "tok_s": None, "rates": [],
                    "pass_hist": {}, "drafting": None, "mode": "exo", "spec": 0,
                }

            conn, prefix = _open_exo_conn(adp.exo_url, timeout=3600)
            headers_sent = False
            try:
                conn.request("POST", prefix + path, body=payload, headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream" if stream else "application/json",
                    "Content-Length": str(len(payload)),
                    "Connection": "close",
                })
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "application/json")
                is_sse = "text/event-stream" in ctype.lower()

                if not is_sse:
                    raw = resp.read()
                    t2 = time.perf_counter()
                    if resp.status >= 400:
                        headers_sent = True
                        return self._send(resp.status, raw, ctype=ctype)
                    try:
                        obj = json.loads(raw.decode("utf-8") or "{}")
                    except ValueError:
                        headers_sent = True
                        return self._send(resp.status, raw, ctype=ctype)
                    if isinstance(obj, dict):
                        if "model" in obj:
                            obj["model"] = MODEL_ID
                        u = obj.get("usage") or {}
                        p_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
                        c_tok = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
                        elapsed = max(t2 - t0, 1e-6)
                        tps = c_tok / elapsed if c_tok else 0.0
                        timings = obj.get("timings") or {
                            "prompt_ms": 0.0, "predicted_ms": elapsed * 1e3,
                            "prompt_per_second": p_tok / elapsed if p_tok else 0.0,
                            "predicted_per_second": tps,
                            "mode": "exo", "spec": 0, "drafting": None,
                            "sampling": {"temperature": out_body.get("temperature"), "top_p": out_body.get("top_p")},
                        }
                        obj["timings"] = timings
                        fin = ((obj.get("choices") or [{}])[0].get("finish_reason") or obj.get("status") or "stop")
                        adp.record(dict(timings, t=time.time(), endpoint=path, prompt_tokens=p_tok,
                                        reused_tokens=0, completion_tokens=c_tok, finish=fin, stream=False))
                    headers_sent = True
                    return self._json(resp.status, obj)

                # SSE streaming proxy with model rewrite, live tok/s tracking & timings injection
                headers_sent = True
                self.send_response(resp.status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_raw(b):
                    self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                    self.wfile.flush()

                t_first = None
                chunks_seen = 0
                usage_seen = {}
                timings_seen = None
                last_finish = "stop"
                rates = []
                buf = b""
                stream_done = False
                while not stream_done:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    buf += chunk.replace(b"\r\n", b"\n")
                    while b"\n\n" in buf:
                        ev, buf = buf.split(b"\n\n", 1)
                        out_lines = []
                        is_done = False
                        for ln in ev.split(b"\n"):
                            if not ln.startswith(b"data:"):
                                out_lines.append(ln)
                                continue
                            payload_s = ln[5:].strip()
                            if payload_s == b"[DONE]":
                                is_done = True
                                out_lines.append(ln)
                                continue
                            try:
                                obj = json.loads(payload_s.decode("utf-8"))
                            except ValueError:
                                out_lines.append(ln)
                                continue
                            if isinstance(obj, dict):
                                if "model" in obj:
                                    obj["model"] = MODEL_ID
                                if isinstance(obj.get("response"), dict) and "model" in obj["response"]:
                                    obj["response"]["model"] = MODEL_ID
                                now = time.perf_counter()
                                if t_first is None:
                                    t_first = now
                                choices = obj.get("choices") or []
                                got_delta = False
                                if choices and isinstance(choices[0], dict):
                                    d = choices[0].get("delta") or {}
                                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                                        got_delta = True
                                    if choices[0].get("finish_reason"):
                                        last_finish = choices[0]["finish_reason"]
                                elif obj.get("type") in ("response.output_text.delta", "response.reasoning_text.delta") and obj.get("delta"):
                                    got_delta = True
                                if got_delta:
                                    chunks_seen += 1
                                    cur_tps = chunks_seen / max(now - t_first, 1e-6)
                                    rates.append(round(cur_tps, 1))
                                    del rates[:-120]
                                    with adp.state_lock:
                                        if adp.active:
                                            adp.active.update(
                                                phase="generating",
                                                completion_tokens=chunks_seen,
                                                predicted_per_second=round(cur_tps, 1),
                                                tok_s=round(cur_tps, 1),
                                                rates=list(rates),
                                            )
                                if isinstance(obj.get("usage"), dict):
                                    usage_seen = obj["usage"]
                                elif isinstance(obj.get("response"), dict) and isinstance(obj["response"].get("usage"), dict):
                                    usage_seen = obj["response"]["usage"]
                                if isinstance(obj.get("timings"), dict):
                                    timings_seen = obj["timings"]
                                # Inject Whizzfer timings onto the final finish_reason chunk if missing
                                if (path == "/v1/chat/completions" and choices and isinstance(choices[0], dict)
                                        and choices[0].get("finish_reason") and "timings" not in obj):
                                    t_end = time.perf_counter()
                                    p_tok = int(usage_seen.get("prompt_tokens") or 0)
                                    c_tok = int(usage_seen.get("completion_tokens") or chunks_seen)
                                    dt_p = max((t_first or t_end) - t0, 1e-6)
                                    dt_g = max(t_end - (t_first or t0), 1e-6)
                                    timings_seen = {
                                        "prompt_ms": dt_p * 1e3,
                                        "predicted_ms": dt_g * 1e3,
                                        "prompt_per_second": p_tok / dt_p if p_tok else 0.0,
                                        "predicted_per_second": c_tok / dt_g if c_tok else 0.0,
                                        "mode": "exo", "spec": 0, "drafting": None,
                                        "sampling": {"temperature": out_body.get("temperature"), "top_p": out_body.get("top_p")},
                                    }
                                    obj["timings"] = timings_seen
                                out_lines.append(b"data: " + json.dumps(obj).encode("utf-8"))
                            else:
                                out_lines.append(ln)
                        send_raw(b"\n".join(out_lines) + b"\n\n")
                        if is_done:
                            stream_done = True
                            break
                if buf.strip() and not stream_done:
                    send_raw(buf)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

                t2 = time.perf_counter()
                p_tok = int(usage_seen.get("prompt_tokens") or usage_seen.get("input_tokens") or 0)
                c_tok = int(usage_seen.get("completion_tokens") or usage_seen.get("output_tokens") or chunks_seen)
                dt_p = max((t_first or t2) - t0, 1e-6)
                dt_g = max(t2 - (t_first or t0), 1e-6)
                rec_timings = timings_seen or {
                    "prompt_ms": dt_p * 1e3, "predicted_ms": dt_g * 1e3,
                    "prompt_per_second": p_tok / dt_p if p_tok else 0.0,
                    "predicted_per_second": c_tok / dt_g if c_tok else 0.0,
                    "mode": "exo", "spec": 0, "drafting": None,
                }
                adp.record(dict(rec_timings, t=time.time(), endpoint=path, prompt_tokens=p_tok,
                                reused_tokens=0, completion_tokens=c_tok, finish=last_finish, stream=True, rates=rates))
            except OSError as e:
                if not headers_sent:
                    self._err(502, f"exo unreachable at {adp.exo_url}: {e}", "bad_gateway")
            finally:
                with adp.state_lock:
                    adp.active = None
                conn.close()

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="whizzfer exo cluster adapter server (OpenAI-compatible, local only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--exo-url", default=None)
    ap.add_argument("--exo-model", default=None)
    a = ap.parse_args()
    if a.model_id:
        MODEL_ID = a.model_id
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    if a.exo_url:
        over["exo_url"] = a.exo_url
    if a.exo_model:
        over["exo_model"] = a.exo_model
    v = cfg.resolve(over, a.config)
    t0 = time.time()
    try:
        adp = ExoAdapter(v, exo_url=a.exo_url or v.get("exo_url"), exo_model=a.exo_model or v.get("exo_model"))
        adp.connect_and_place()
    except Exception as e:
        print("exo error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    adp.loaded_s = time.time() - t0
    port = int(v["engine_port"])
    srv = Server((a.host, port), make_handler(adp, port, v))

    def _shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"whizzfer exo serving on http://{a.host}:{port}/v1 (loaded in {adp.loaded_s:.1f} s; "
          f"exo: {adp.exo_url}; model: {adp.exo_model}; instance: {adp.instance_id or 'proxy'})", flush=True)
    try:
        srv.serve_forever()
    finally:
        adp.cleanup()


if __name__ == "__main__":
    main()
