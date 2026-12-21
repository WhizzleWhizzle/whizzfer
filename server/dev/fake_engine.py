"""A stand-in for serve.py / serve_m5.py that needs no GPU: the same CLI and HTTP API with made-up text at a realistic
speed. The control plane starts it instead of the real engines when WHIZZFER_FAKE_ENGINES=1.

python server/dev/fake_engine.py --port 8101 --settings-file F [--model-id NAME] [--engine qwen4|m5]

Endpoints: GET /health, /v1/models, /api/status, /api/settings, /api/stats; POST /api/settings, /api/mode,
/v1/chat/completions (stream or not, x_spans). Conversations are tracked as sessions by the longest prefix of the
message list, so several show up (the most recent one "on the GPU", the others parked in RAM).
Env: WHIZZFER_FAKE_LOAD_S (load time, default 1.5), WHIZZFER_FAKE_TPS (decode speed, default 150-250 random).
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import settings as cfg  # noqa: E402
from httpguard import local_request_ok  # noqa: E402

WORDS = ("the model reads the prompt once and then writes one token at a time while the draft head guesses the next "
         "few tokens and a single verify pass checks them all so the reply comes out faster without changing a "
         "single word of it memory on both cards holds the weights and the cache of this conversation which is why "
         "a longer context needs more room here is a short answer with a few details and an example").split()
M5_LIVE = ["m5_max_drafts", "m5_draft_thresh", "m5_draft_joint", "m5_draft1_thresh", "m5_effort"]
MG_LIVE = ["mg_max_drafts", "mg_effort", "mg_temperature", "mg_top_p", "mg_top_k"]
MLX_LIVE = ["mlx_num_draft_tokens", "mlx_kv_bits", "mlx_kv_group_size", "mlx_max_kv_size",
            "mlx_temp", "mlx_top_p", "mlx_top_k", "mlx_min_p", "mlx_repeat_penalty"]
MLX_CLUSTER_LIVE = MLX_LIVE + ["cluster_chunk_size", "cluster_spec_mode", "cluster_kv_park_ssd"]
QWEN_LIVE = ["drafts", "p_draft", "p_verify"]


def n_tokens(msgs):
    """rough token count of a message list"""
    n = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        n += len(str(c or "")) // 4 + 4
    return n


def canon(m):
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return [m.get("role") or "user", str(c or "").strip()]


class Fake:
    def __init__(self, v, engine, model_id, cluster_plan=None):
        self.v, self.engine, self.model_id = dict(v), engine, model_id
        self.cluster_plan = dict(cluster_plan) if isinstance(cluster_plan, dict) else None
        ctx_map = {"m5": "m5_ctx", "mg": "mg_ctx", "mlx": "mlx_ctx", "mlx-cluster": "mlx_ctx"}
        self.ctx = int(v.get(ctx_map.get(engine, "ctx"), 32768))
        self.lock = threading.Lock()       # one request at a time, like the real engines
        self.state_lock = threading.Lock()
        self.sessions = []                 # [{id, msgs, n_tokens, requests, last_active, decode_tps, prefill_tps, preview}]
        self.current = None                # id of the session in the "engine"
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
                       "prompt_s": 0.0, "gen_s": 0.0}
        self.pass_hist = {}
        self.started = time.time()
        self.loaded_s = None

    def mode(self):
        if self.engine == "m5":
            return {3: "confidence", 1: "draft1", 2: "draft2", 0: "off"}.get(int(self.v["m5_max_drafts"]), "custom")
        if self.engine == "mg":
            return "dflash2" if int(self.v.get("mg_max_drafts", 15)) > 0 else "off"
        if self.engine == "mlx":
            return "spec" if (self.v.get("mlx_draft_model") and int(self.v.get("mlx_num_draft_tokens", 0)) > 0) else "plain"
        if self.engine == "mlx-cluster":
            par = (self.cluster_plan or {}).get("mode") or self.v.get("cluster_parallelism") or "tp"
            return f"cluster-{par}"
        return cfg.mode_of(self.v)

    def drafts(self):
        if self.engine == "m5":
            return int(self.v["m5_max_drafts"])
        if self.engine == "mg":
            return int(self.v.get("mg_max_drafts", 15))
        if self.engine == "mlx":
            return int(self.v.get("mlx_num_draft_tokens", 0)) if self.v.get("mlx_draft_model") else 0
        if self.engine == "mlx-cluster":
            if self.v.get("cluster_draft_model") or self.v.get("mlx_draft_model"):
                return int(self.v.get("mlx_num_draft_tokens", 3))
            return 0
        return int(self.v["drafts"])

    def match(self, msgs):
        """(session, reused tokens): the session whose conversation is the longest prefix of msgs"""
        c = [canon(m) for m in msgs]
        best, blen = None, 0
        for s in self.sessions:
            k = len(s["msgs"])
            if blen < k <= len(c) and c[:k] == s["msgs"]:
                best, blen = s, k
        return best, (n_tokens(msgs[:blen]) if best else 0)

    def kv_bytes(self, n):
        if self.engine == "m5":
            return 6320 * n + 33187020
        if self.engine == "mg":
            return 3744 * n + 215000000
        per = 26752 - (9626 if self.v.get("kv8") else 0) - (666 if self.v.get("pool16") else 0)
        return per * n + (67403776 if self.v.get("mtp", True) else 0)

    def session_rows(self):
        with self.state_lock:
            out = []
            for s in sorted(self.sessions, key=lambda s: -s["last_active"]):
                gen = self.active is not None and self.active.get("session") == s["id"]
                out.append({"id": s["id"], "n_tokens": s["n_tokens"], "ctx": self.ctx,
                            "kv_bytes": self.kv_bytes(s["n_tokens"]),
                            "where": "gpu" if s["id"] == self.current else "ram",
                            "state": "generating" if gen else "ready",
                            "decode_tps": (self.active or {}).get("predicted_per_second") if gen else s["decode_tps"],
                            "prefill_tps": s["prefill_tps"], "requests": s["requests"],
                            "last_active": time.time() if gen else s["last_active"], "preview": s["preview"]})
            return out

    def position(self):
        s = next((s for s in self.sessions if s["id"] == self.current), None)
        return s["n_tokens"] if s else 0

    def drafting_summary(self, hist):
        passes = sum(hist.values())
        if not passes:
            return None
        toks = sum(int(k) * c for k, c in hist.items())
        return {"passes": passes, "tokens_per_pass": toks / passes, "drafts_per_pass": (toks - passes) / passes + 0.4,
                "draft_rows_per_pass": (toks - passes) / passes + 0.9, "drafts_kept": 0.78}

    def status(self):
        with self.state_lock:
            last = self.history[-1] if self.history else None
            active = dict(self.active) if self.active else None
        mode = self.mode()
        base = {"fake": True, "ctx": self.ctx, "position": self.position(), "mode": mode, "spec": self.drafts(),
                "drafts": self.drafts(), "loaded_s": self.loaded_s, "uptime_s": time.time() - self.started,
                "active": active, "last": last, "sessions": self.session_rows()}
        if self.engine == "m5":
            return dict(base, engine="ready", model=self.model_id, backend="m5", mtp=True, totals=dict(self.totals),
                        p_draft=self.v["m5_draft_thresh"], p_verify=self.v["m5_draft_joint"],
                        m5_draft1_thresh=self.v["m5_draft1_thresh"], m5_effort=self.v["m5_effort"])
        if self.engine == "mlx":
            has_draft = bool(self.v.get("mlx_draft_model"))
            return dict(base, engine="ready", model=self.model_id, backend="mlx", mtp=has_draft,
                        can_switch=has_draft, totals=dict(self.totals),
                        engine_features={"mlx": True, "vision": True, "draft_model": has_draft,
                                         "responses_api": True, "kv_cache": True})
        if self.engine == "mlx-cluster":
            plan = self.cluster_plan or {}
            ranks = plan.get("ranks") or [
                {"rank": 0, "node_id": "fake-primary", "name": "Fake M4 Pro (Primary)", "role": "primary",
                 "effective_ram_gb": 17.5, "est_ram_gb": 9.2, "layer_range": [16, 32], "num_layers": 16,
                 "kv_park_bytes": 4 * 1024 ** 3, "shard_files": ["model-00002-of-00002.safetensors"]},
                {"rank": 1, "node_id": "fake-worker-1", "name": "Fake M4 Pro (Worker)", "role": "worker",
                 "effective_ram_gb": 17.5, "est_ram_gb": 9.2, "layer_range": [0, 16], "num_layers": 16,
                 "kv_park_bytes": 4 * 1024 ** 3, "shard_files": ["model-00001-of-00002.safetensors"]},
            ]
            has_draft = bool(self.v.get("cluster_draft_model") or self.v.get("mlx_draft_model"))
            return dict(base, engine="ready", model=self.model_id, backend="mlx-cluster", mtp=has_draft,
                        can_switch=has_draft, totals=dict(self.totals),
                        engine_features={"mlx": True, "distributed": True, "cluster": True,
                                         "draft_model": has_draft, "responses_api": True, "kv_cache": True},
                        cluster={
                            "mode": plan.get("mode") or self.v.get("cluster_parallelism") or "tp",
                            "backend": plan.get("backend") or "jaccl",
                            "transport": plan.get("transport") or "tb5_rdma_mesh",
                            "world_size": len(ranks),
                            "rank": 0,
                            "memory_mode": plan.get("memory_mode") or self.v.get("cluster_memory_mode") or "peak_ram",
                            "fast_synch": bool(plan.get("fast_synch", True)),
                            "degraded": False,
                            "degraded_reason": None,
                            "pooled_ram_gb": plan.get("pooled_ram_gb") or sum(r.get("effective_ram_gb", 0) for r in ranks),
                            "ranks": ranks,
                            "kv_park": {"sessions_parked": 0, "used_bytes": 0, "max_bytes": 4 * 1024 ** 3},
                        })
        return dict(base, loaded=True, p_draft=self.v["p_draft"], p_verify=self.v["p_verify"], mtp=self.v["mtp"],
                    can_switch=self.v["mtp"], checkpoints=0,
                    modes={k: m["label"] for k, m in cfg.DRAFT_MODES.items()},
                    session={"totals": dict(self.totals), "pass_hist": dict(self.pass_hist),
                             "drafting": self.drafting_summary(self.pass_hist), "raw_spec": None,
                             "recent_tps": [round(r["predicted_per_second"], 1) for r in list(self.history)[-80:]]},
                    engine_features={"switch_drafting": True, "long_context_options": True,
                                     "vision": bool(self.v.get("mmproj")), "prefix_rollback": True})

    def stats(self):
        with self.state_lock:
            return {"requests": list(self.history), "totals": dict(self.totals), "pass_hist": dict(self.pass_hist),
                    "drafting": self.drafting_summary(self.pass_hist),
                    "active": dict(self.active) if self.active else None, "position": self.position(),
                    "ctx": self.ctx, "uptime_s": time.time() - self.started, "loaded_s": self.loaded_s,
                    "model": self.model_id, "backend": self.engine}


def make_handler(fk, port, hosts):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)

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
                return self._json(200, {"status": "ok", "model": fk.model_id, "fake": True})
            if p == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": fk.model_id, "object": "model",
                                                                    "owned_by": "whizzfer", "context_window": fk.ctx}]})
            if p == "/api/status":
                return self._json(200, fk.status())
            if p == "/api/settings":
                live_map = {"m5": M5_LIVE, "mg": MG_LIVE, "mlx": MLX_LIVE, "mlx-cluster": MLX_CLUSTER_LIVE}
                return self._json(200, {"values": fk.v, "live": live_map.get(fk.engine, QWEN_LIVE),
                                        "mode": fk.mode()})
            if p == "/api/stats":
                return self._json(200, fk.stats())
            self._err(404, "not found", "not_found")

        def do_POST(self):
            if not self._guard():
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self._err(400, "the body is not valid JSON")
            p = urlparse(self.path).path
            if p == "/api/sessions/evict":
                with fk.lock, fk.state_lock:
                    evicted, freed = [], 0
                    if body.get("idle"):
                        keep = []
                        for s in fk.sessions:
                            if s["id"] != fk.current:
                                evicted.append(s["id"])
                                freed += fk.kv_bytes(s["n_tokens"])
                            else:
                                keep.append(s)
                        fk.sessions = keep
                    elif body.get("id"):
                        sid = body["id"]
                        keep = []
                        for s in fk.sessions:
                            if s["id"] == sid:
                                evicted.append(s["id"])
                                freed += fk.kv_bytes(s["n_tokens"])
                                if fk.current == sid:
                                    fk.current = None
                            else:
                                keep.append(s)
                        fk.sessions = keep
                return self._json(200, {"evicted": evicted, "freed_bytes": freed})
            if p in ("/api/settings", "/api/mode"):
                if "mode" in body:
                    m = cfg.DRAFT_MODES.get(body["mode"])
                    if m is None:
                        return self._err(400, f"unknown mode {body['mode']!r}")
                    if fk.engine == "m5":
                        fk.v["m5_max_drafts"] = {"confidence": 3, "draft1": 1, "draft2": 2, "off": 0}[body["mode"]]
                    else:
                        fk.v.update(drafts=m["drafts"], p_draft=m["p_draft"], p_verify=m["p_verify"])
                else:
                    live_map = {"m5": M5_LIVE, "mg": MG_LIVE, "mlx": MLX_LIVE, "mlx-cluster": MLX_CLUSTER_LIVE}
                    live = live_map.get(fk.engine, QWEN_LIVE)
                    extra = [k for k in body if k not in live]
                    if extra:
                        return self._err(400, f"not changeable while running: {', '.join(extra)} (reload the engine)")
                    vals, errs = cfg.validate(body, partial=True)
                    if errs:
                        return self._err(400, "; ".join(errs))
                    fk.v.update(vals)
                return self._json(200, fk.status())
            if p == "/v1/chat/completions":
                return self._chat(body)
            self._err(404, "not found", "not_found")

        def _chat(self, body):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._err(400, "messages must be a non-empty list")
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or fk.v["max_tokens"])
            n_prompt = n_tokens(msgs)
            if n_prompt + max_tokens > fk.ctx:
                max_tokens = fk.ctx - n_prompt
                if max_tokens <= 0:
                    return self._err(400, f"prompt ({n_prompt}) exceeds the context ({fk.ctx})")
            stream = bool(body.get("stream"))
            want_spans = stream and bool(body.get("x_spans"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]
            tps = float(os.environ.get("WHIZZFER_FAKE_TPS") or random.uniform(150, 250))
            rng = random.Random(json.dumps(msgs[-1:], sort_keys=True))
            with fk.lock:
                req_sid = self.headers.get("X-Session-Id") or body.get("x_session") or body.get("session_id")
                if isinstance(req_sid, str) and req_sid.strip():
                    req_sid = req_sid.strip()[:64]
                    sess = next((s for s in fk.sessions if s["id"] == req_sid), None)
                    c_msgs = [canon(m) for m in msgs]
                    if sess is not None and len(sess["msgs"]) <= len(c_msgs) and c_msgs[:len(sess["msgs"])] == sess["msgs"]:
                        reused = n_tokens(msgs[:len(sess["msgs"])])
                    else:
                        reused = 0
                else:
                    req_sid = None
                    sess, reused = fk.match(msgs)
                with fk.state_lock:
                    if sess is None:
                        first = next((canon(m)[1] for m in msgs if m.get("role") == "user"), "")
                        sid = req_sid or ("s_" + hashlib.sha1(json.dumps([canon(m) for m in msgs[:2]]).encode())
                                          .hexdigest()[:10] + uuid.uuid4().hex[:2])
                        sess = {"id": sid,
                                "msgs": [], "n_tokens": 0, "requests": 0, "last_active": time.time(),
                                "decode_tps": None, "prefill_tps": None, "preview": first[:80]}
                        fk.sessions.append(sess)
                    fk.current = sess["id"]
                    fk.active = {"endpoint": "/v1/chat/completions", "phase": "prefill", "started": time.time(),
                                 "prompt_tokens": n_prompt, "reused_tokens": reused, "completion_tokens": 0,
                                 "predicted_per_second": None, "rates": [], "pass_hist": {}, "drafting": None,
                                 "mode": fk.mode() or "custom", "spec": fk.drafts(), "session": sess["id"]}
                t0 = time.perf_counter()
                new_prompt = max(n_prompt - reused, 1)
                time.sleep(min(new_prompt / 2500.0, 1.5))
                t1 = time.perf_counter()
                with fk.state_lock:
                    fk.active.update(phase="generating", prompt_ms=(t1 - t0) * 1e3)
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                def send(obj):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                out, origins, pass_hist, rates = [], {"m": 0, "d": 0, "p": 0}, {}, []
                passno, finish = 0, "length"
                drafts = fk.drafts()
                try:
                    while len(out) < max_tokens:
                        k = 1 + (rng.randint(0, drafts) if drafts else 0)
                        k = min(k, max_tokens - len(out))
                        passno += 1
                        pass_hist[str(k)] = pass_hist.get(str(k), 0) + 1
                        toks = []
                        for j in range(k):
                            w = rng.choice(WORDS)
                            toks.append(((" " if out or toks else "") + w, ("m" if j == 0 else "d") if drafts else "p"))
                        time.sleep(k / tps)
                        out.extend(t for t, _ in toks)
                        for _, o in toks:
                            origins[o] += 1
                        now = time.perf_counter()
                        cur = len(out) / max(now - t1, 1e-6)
                        rates.append(round(cur, 1))
                        del rates[:-120]
                        with fk.state_lock:
                            fk.active.update(completion_tokens=len(out), predicted_per_second=cur, rates=list(rates),
                                             pass_hist=dict(pass_hist), drafting=fk.drafting_summary(pass_hist))
                        if stream:
                            piece = "".join(t for t, _ in toks)
                            chunk = {"id": cid, "object": "chat.completion.chunk", "model": fk.model_id,
                                     "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                     "n_tokens": len(out)}
                            if want_spans:
                                chunk["x_spans"] = [[t, o, passno] for t, o in toks]
                            send(chunk)
                        if len(out) >= 24 and rng.random() < 0.02:
                            finish = "stop"
                            break
                except OSError:
                    with fk.state_lock:
                        fk.active = None
                    return  # the client went away
                t2 = time.perf_counter()
                text = "".join(out)
                usage = {"prompt_tokens": n_prompt, "completion_tokens": len(out),
                         "total_tokens": n_prompt + len(out), "prompt_tokens_details": {"cached_tokens": reused}}
                timings = {"prompt_ms": (t1 - t0) * 1e3, "predicted_ms": (t2 - t1) * 1e3,
                           "prompt_per_second": new_prompt / max(t1 - t0, 1e-9),
                           "predicted_per_second": len(out) / max(t2 - t1, 1e-9),
                           "mode": fk.mode() or "custom", "spec": drafts,
                           "drafting": fk.drafting_summary(pass_hist) if drafts else None,
                           "sampling": {"temperature": 0.0}}
                with fk.state_lock:
                    sess["msgs"] = [canon(m) for m in msgs] + [["assistant", text.strip()]]
                    sess["n_tokens"] = n_prompt + len(out)
                    sess["requests"] += 1
                    sess["last_active"] = time.time()
                    sess["decode_tps"] = timings["predicted_per_second"]
                    sess["prefill_tps"] = timings["prompt_per_second"]
                    rec = dict(timings, t=time.time(), endpoint="/v1/chat/completions", prompt_tokens=n_prompt,
                               reused_tokens=reused, matched_tokens=reused, prev_seq_tokens=0,
                               completion_tokens=len(out), finish=finish, stream=stream,
                               position=sess["n_tokens"], pass_hist=pass_hist, rates=rates)
                    fk.history.append(rec)
                    t = fk.totals
                    t["requests"] += 1
                    t["prompt_tokens"] += n_prompt
                    t["reused_tokens"] += reused
                    t["completion_tokens"] += len(out)
                    t["prompt_s"] += (t1 - t0)
                    t["gen_s"] += (t2 - t1)
                    for kk, c in pass_hist.items():
                        fk.pass_hist[kk] = fk.pass_hist.get(kk, 0) + c
                    fk.active = None
                try:
                    if stream:
                        last = {"id": cid, "object": "chat.completion.chunk", "model": fk.model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage,
                                "timings": timings}
                        if want_spans:
                            last["x_origins"] = origins
                        send(last)
                        send(b"[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    else:
                        self._json(200, {"id": cid, "object": "chat.completion", "model": fk.model_id,
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                      "finish_reason": finish}], "usage": usage, "timings": timings})
                except OSError:
                    pass
    return H


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser(description="fake whizzfer engine (no GPU)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--engine", default=None, choices=["qwen4", "m5", "mg", "mlx", "mlx-cluster"])
    ap.add_argument("--cluster-plan", default=None)
    ap.add_argument("--control-url", default=None)
    ap.add_argument("--deploy-id", default=None)
    ap.add_argument("--memory-mode", default=None)
    ap.add_argument("--parallelism", default=None)
    ap.add_argument("--worker-rank", type=int, default=0)
    a = ap.parse_args()
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    if a.memory_mode:
        over["cluster_memory_mode"] = a.memory_mode
    if a.parallelism:
        over["cluster_parallelism"] = a.parallelism
    plan_obj = None
    if a.cluster_plan:
        try:
            if os.path.isfile(a.cluster_plan):
                with open(a.cluster_plan, encoding="utf-8") as pf:
                    plan_obj = json.load(pf)
            else:
                plan_obj = json.loads(a.cluster_plan)
        except Exception:
            plan_obj = None
    v = cfg.resolve(over, a.config)
    engine = a.engine or v.get("active_model") or "qwen4"
    model_id = a.model_id or ("mistral5-nano" if engine == "m5" else "muse-glimmer-1.5-30b" if engine == "mg" else "qwen4-35b-a3b")
    t0 = time.time()
    print(f"fake {engine} engine: loading {model_id} (no GPU used)", flush=True)
    time.sleep(float(os.environ.get("WHIZZFER_FAKE_LOAD_S") or 1.5))
    fk = Fake(v, engine, model_id, cluster_plan=plan_obj)
    fk.loaded_s = time.time() - t0
    port = int(v["engine_port"])
    srv = Server(("127.0.0.1", port), make_handler(fk, port, cfg.allowed_hosts(v)))
    print(f"loaded in {fk.loaded_s:.1f} s", flush=True)
    print(f"whizzfer (fake {engine}) serving on http://127.0.0.1:{port}/v1 as {model_id}; context {fk.ctx}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
