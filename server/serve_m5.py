"""OpenAI-compatible server for the Mistral 5 Nano engine (m5.dll), matching serve.py's API and telemetry protocol.

python serve_m5.py [--config modelator.json] [--settings-file FILE] [--port 8092]

Endpoints (local only):
  GET  /health, GET /v1/models, POST /v1/chat/completions (stream or non-stream, x_spans supported)
  GET  /api/status      engine state, active model, current drafting config, live request & last request
  GET  /api/settings    resolved settings and live-switchable keys
  POST /api/settings    live switching of drafting mode/thresholds (m5_max_drafts, m5_draft_thresh, ...)
  POST /api/mode        same, preset name ("confidence", "draft1", "draft2", "off")
  GET  /api/stats       recent request history and session totals
"""
import argparse
import collections
import ctypes
import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import settings as cfg  # noqa: E402
from httpguard import local_request_ok  # noqa: E402

MODEL_ID = "mistral5-nano"

M5_DRAFT_MODES = {
    "confidence": {"m5_max_drafts": 3, "m5_draft_thresh": 0.88, "m5_draft_joint": 0.76, "m5_draft1_thresh": 0.30},
    "draft1":     {"m5_max_drafts": 1, "m5_draft_thresh": 1.00, "m5_draft_joint": 1.00, "m5_draft1_thresh": 0.30},
    "draft2":     {"m5_max_drafts": 2, "m5_draft_thresh": 0.85, "m5_draft_joint": 0.72, "m5_draft1_thresh": 0.30},
    "off":        {"m5_max_drafts": 0, "m5_draft_thresh": 1.00, "m5_draft_joint": 1.00, "m5_draft1_thresh": 1.00},
}

LIVE_KEYS = ["m5_max_drafts", "m5_draft_thresh", "m5_draft_joint", "m5_draft1_thresh", "m5_effort"]


class M5Chat:
    """Mistral tekken v15 tokenizer & chat prompt builder via mistral_common."""

    def __init__(self, model_dir):
        tekken = os.path.join(model_dir, "tekken.json")
        if not os.path.exists(tekken):
            raise RuntimeError(f"tekken.json not found in {model_dir}")
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        self.SpecialTokenPolicy = SpecialTokenPolicy
        self.tok = MistralTokenizer.from_file(tekken)
        self.inner = self.tok.instruct_tokenizer.tokenizer
        self.eos_id = int(self.inner.eos_id)
        self.bos_id = int(self.inner.bos_id)

    def encode_messages(self, messages, effort="low"):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage, AssistantMessage
        out = []
        for m in messages:
            role = (m.get("role") or "user").lower()
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                        parts.append(str(p.get("text", "")))
                    elif isinstance(p, str):
                        parts.append(p)
                content = "\n".join(parts)
            else:
                content = "" if content is None else str(content)
            if role == "system":
                out.append(SystemMessage(content=content))
            elif role == "assistant":
                out.append(AssistantMessage(content=content))
            else:
                out.append(UserMessage(content=content))
        if not out:
            out = [UserMessage(content="")]
        req = ChatCompletionRequest(messages=out, reasoning_effort=effort or "low")
        return list(self.tok.encode_chat_completion(req).tokens)

    def decode(self, ids):
        if not ids:
            return ""
        return self.inner.decode(list(ids), special_token_policy=self.SpecialTokenPolicy.KEEP)


class M5Model:
    """ctypes wrapper around build_m5/m5.dll."""

    def __init__(self, v, eos_id=2):
        dll = cfg.abspath(v["m5_dll"])
        if not os.path.exists(dll):
            raise RuntimeError(f"m5 DLL not found: {dll} (build it with build_m5.bat)")
        model_dir = cfg.abspath(v["m5_model"])
        if not model_dir or not os.path.exists(os.path.join(model_dir, "consolidated.safetensors.index.json")):
            raise RuntimeError(f"Mistral 5 Nano safetensors folder not found: {model_dir or '(not set)'}")
        self.lib = L = ctypes.CDLL(dll)
        L.m5_version.restype = ctypes.c_int
        L.m5_last_error.restype = ctypes.c_char_p
        L.m5_create.restype = ctypes.c_void_p
        L.m5_create.argtypes = [ctypes.c_char_p]
        L.m5_destroy.argtypes = [ctypes.c_void_p]
        L.m5_reset.argtypes = [ctypes.c_void_p]
        L.m5_max_ctx.restype = ctypes.c_int
        L.m5_max_ctx.argtypes = [ctypes.c_void_p]
        L.m5_has_mtp.restype = ctypes.c_int
        L.m5_has_mtp.argtypes = [ctypes.c_void_p]
        L.m5_pos.restype = ctypes.c_int
        L.m5_pos.argtypes = [ctypes.c_void_p]
        L.m5_set_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
        L.m5_prefill.restype = ctypes.c_int
        L.m5_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.m5_decode_step.restype = ctypes.c_int
        L.m5_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]

        hot_file = cfg.abspath(v["m5_hot_file"])
        draft_file = cfg.abspath(v["m5_draft_file"])
        kv = {
            "model": model_dir,
            "ctx": int(v["m5_ctx"]),
            "threads": int(v["m5_threads"]),
            "pf_cpu_mb": int(v["m5_pf_cpu_mb"]),
            "max_drafts": int(v["m5_max_drafts"]),
            "draft_thresh": float(v["m5_draft_thresh"]),
            "draft_joint": float(v["m5_draft_joint"]),
            "draft1_thresh": float(v["m5_draft1_thresh"]),
            "hot_file": hot_file if os.path.exists(hot_file) else "",
            "draft_file": draft_file if os.path.exists(draft_file) else "",
            "eos_id": int(eos_id),
            "verbose": 1,
        }
        kv_text = "\n".join(f"{k}={val}" for k, val in kv.items()).encode("utf-8")
        self.h = L.m5_create(kv_text)
        if not self.h:
            err = L.m5_last_error().decode("utf-8", "replace")
            raise RuntimeError(f"m5_create failed: {err}")

        self.ctx = int(L.m5_max_ctx(self.h))
        self.has_mtp = bool(L.m5_has_mtp(self.h))
        self.max_drafts = int(v["m5_max_drafts"])
        self.draft_thresh = float(v["m5_draft_thresh"])
        self.draft_joint = float(v["m5_draft_joint"])
        self.draft1_thresh = float(v["m5_draft1_thresh"])
        self.effort = v.get("m5_effort") or "low"
        self.mode = self._mode_of()
        self.values = dict(v)
        self.loaded_s = 0.0
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                       "reused_tokens": 0, "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0}

    def _mode_of(self):
        for name, m in M5_DRAFT_MODES.items():
            if self.max_drafts == m["m5_max_drafts"] and (
                self.max_drafts == 0 or (
                    abs(self.draft_thresh - m["m5_draft_thresh"]) < 1e-4 and
                    abs(self.draft_joint - m["m5_draft_joint"]) < 1e-4 and
                    abs(self.draft1_thresh - m["m5_draft1_thresh"]) < 1e-4
                )
            ):
                return name
        return None

    def set_drafting(self, max_drafts=None, thresh=None, joint=None, d1_thresh=None, effort=None):
        with self.lock:
            if max_drafts is not None:
                self.max_drafts = max(0, min(3, int(max_drafts)))
            if thresh is not None:
                self.draft_thresh = float(thresh)
            if joint is not None:
                self.draft_joint = float(joint)
            if d1_thresh is not None:
                self.draft1_thresh = float(d1_thresh)
            if effort is not None:
                self.effort = str(effort)
            self.lib.m5_set_draft(self.h, self.max_drafts, self.draft_thresh, self.draft_joint, self.draft1_thresh)
            self.mode = self._mode_of()
            self.values.update(
                m5_max_drafts=self.max_drafts,
                m5_draft_thresh=self.draft_thresh,
                m5_draft_joint=self.draft_joint,
                m5_draft1_thresh=self.draft1_thresh,
                m5_effort=self.effort,
            )

    @contextmanager
    def run_guard(self):
        try:
            yield
        finally:
            with self.state_lock:
                self.active = None

    def begin_request(self, endpoint, n_prompt):
        with self.state_lock:
            self.active = {
                "endpoint": endpoint, "phase": "prefill", "started": time.time(),
                "prompt_tokens": n_prompt, "reused_tokens": 0, "matched_tokens": 0, "prev_seq_tokens": 0,
                "prefill_ms": None, "completion_tokens": 0, "tok_s": None, "rates": [],
                "pass_hist": {}, "drafting": None,
            }

    def update_prefill(self, prefill_ms):
        with self.state_lock:
            if self.active:
                self.active.update(phase="decode", prefill_ms=round(prefill_ms, 1))

    def update_progress(self, n_tok, avg, rates, pass_hist, prop, acc, passes):
        with self.state_lock:
            if self.active:
                self.active.update(
                    completion_tokens=n_tok,
                    tok_s=round(avg, 1) if avg else None,
                    rates=list(rates),
                    pass_hist=dict(pass_hist),
                    drafting={
                        "proposed": prop, "accepted": acc, "passes": passes,
                        "accept_rate": (acc / prop) if prop else None,
                        "tokens_per_pass": ((acc + passes) / passes) if passes else None,
                    } if passes else None,
                )

    def record(self, rec):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += rec["prompt_tokens"]
            self.totals["completion_tokens"] += rec["completion_tokens"]
            dr = rec.get("drafting") or {}
            self.totals["draft_proposed"] += dr.get("proposed", 0)
            self.totals["draft_accepted"] += dr.get("accepted", 0)
            self.totals["verify_passes"] += dr.get("passes", 0)

    def status_dict(self):
        with self.state_lock:
            act = dict(self.active) if self.active else None
            last = dict(self.history[-1]) if self.history else None
        return {
            "engine": "ready", "model": MODEL_ID, "backend": "m5",
            "ctx": self.ctx, "position": int(self.lib.m5_pos(self.h)),
            "loaded_s": round(self.loaded_s, 2),
            "mtp": self.has_mtp, "spec": self.max_drafts, "mode": self.mode or "custom",
            "drafts": self.max_drafts, "p_draft": self.draft_thresh, "p_verify": self.draft_joint,
            "m5_draft1_thresh": self.draft1_thresh, "m5_effort": self.effort,
            "active": act, "last": last,
        }

    def stats_dict(self):
        with self.state_lock:
            hist = list(self.history)
            tot = dict(self.totals)
            act = dict(self.active) if self.active else None
        return {"model": MODEL_ID, "backend": "m5", "requests": hist, "totals": tot, "active": act}


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(model, chat, port, defaults):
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

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return self.rfile.read(n) if n else b""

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
                return self._json(200, {"status": "ok", "model": MODEL_ID, "backend": "m5"})
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model", "owned_by": "modelator",
                              "context_window": model.ctx}],
                })
            if p == "/api/status":
                return self._json(200, model.status_dict())
            if p == "/api/settings":
                return self._json(200, {"values": model.values, "live": LIVE_KEYS})
            if p == "/api/stats":
                return self._json(200, model.stats_dict())
            self._err(404, "not found", "not_found")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = json.loads(self._body() or b"{}")
            except ValueError:
                return self._err(400, "invalid JSON")
            p = urlparse(self.path).path
            if p in ("/api/settings", "/api/mode"):
                mode = body.get("mode")
                if mode is not None:
                    if mode not in M5_DRAFT_MODES:
                        return self._err(400, f"unknown mode {mode!r}")
                    m = M5_DRAFT_MODES[mode]
                    model.set_drafting(m["m5_max_drafts"], m["m5_draft_thresh"], m["m5_draft_joint"], m["m5_draft1_thresh"])
                else:
                    md = body.get("m5_max_drafts", body.get("drafts"))
                    th = body.get("m5_draft_thresh", body.get("p_draft"))
                    jt = body.get("m5_draft_joint", body.get("p_verify"))
                    d1 = body.get("m5_draft1_thresh")
                    ef = body.get("m5_effort")
                    model.set_drafting(md, th, jt, d1, ef)
                return self._json(200, {"ok": True, "status": model.status_dict(), "values": model.values})
            if p == "/v1/chat/completions":
                return self._chat(body)
            self._err(404, "not found", "not_found")

        def _chat(self, body):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._err(400, "messages must be a non-empty list")
            effort = body.get("reasoning_effort") or model.effort or "low"
            if effort not in ("low", "high", "max"):
                effort = "low"
            try:
                ids = chat.encode_messages(msgs, effort=effort)
            except Exception as e:
                return self._err(400, f"tokenization failed: {e}")

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or defaults["max_tokens"])
            avail = model.ctx - len(ids) - 1
            if avail <= 0:
                return self._err(400, f"prompt ({len(ids)} tokens) exceeds context ({model.ctx})")
            max_tokens = min(max_tokens, avail)

            stream = bool(body.get("stream"))
            want_spans = stream and bool(body.get("x_spans"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]

            with model.lock, model.run_guard():
                model.begin_request("/v1/chat/completions", len(ids))
                t0 = time.perf_counter()
                arr = (ctypes.c_int * len(ids))(*ids)
                first = int(model.lib.m5_prefill(model.h, arr, len(ids)))
                if first < 0:
                    err = model.lib.m5_last_error().decode("utf-8", "replace")
                    return self._err(500, err, "server_error")
                t1 = time.perf_counter()
                model.update_prefill((t1 - t0) * 1e3)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                def send(obj):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")) + b"\n\n"
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                out, origin, pass_of = [], [], []
                pass_hist = {}
                tot_prop = tot_acc = tot_passes = 0
                rate_pts, rates = [], []
                last_pub = 0.0
                prev_decoded = ""
                emitted_n = 0
                finish = "length"

                def emit_delta():
                    nonlocal prev_decoded, emitted_n
                    if not stream or len(out) <= emitted_n:
                        return
                    cur_text = chat.decode(out)
                    if len(cur_text) > len(prev_decoded) and not cur_text.endswith("\ufffd"):
                        piece = cur_text[len(prev_decoded):]
                        chunk = {
                            "id": cid, "object": "chat.completion.chunk", "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            "n_tokens": len(out),
                        }
                        if want_spans:
                            spans = []
                            p_prev = prev_decoded
                            for j in range(emitted_n, len(out)):
                                s_cur = chat.decode(out[:j + 1])
                                if s_cur.endswith("\ufffd") and j < len(out) - 1:
                                    spans.append(["", origin[j], pass_of[j]])
                                    continue
                                seg = s_cur[len(p_prev):] if s_cur.startswith(p_prev) else ""
                                spans.append([seg, origin[j], pass_of[j]])
                                p_prev = s_cur
                            if "".join(s[0] for s in spans) != piece:
                                spans = [[piece, origin[-1], pass_of[-1]]]
                            chunk["x_spans"] = spans
                        prev_decoded = cur_text
                        emitted_n = len(out)
                        send(chunk)

                def tick_live():
                    nonlocal last_pub
                    n_tok = len(out)
                    if n_tok <= 0:
                        return
                    now = time.perf_counter()
                    rate_pts.append((now, n_tok))
                    while len(rate_pts) > 2 and now - rate_pts[1][0] >= 0.5:
                        rate_pts.pop(0)
                    a_t, a_n = rate_pts[0]
                    if now - a_t > 0.04 and n_tok > a_n:
                        rates.append(round((n_tok - a_n) / (now - a_t), 1))
                        if len(rates) > 120:
                            del rates[0]
                    if now - last_pub >= 0.15:
                        last_pub = now
                        avg = (n_tok - 1) / (now - t1) if n_tok > 1 and now > t1 else None
                        model.update_progress(n_tok, avg, rates, pass_hist, tot_prop, tot_acc, tot_passes)

                try:
                    if first == chat.eos_id:
                        finish = "stop"
                    else:
                        out.append(first)
                        origin.append("m" if model.max_drafts > 0 else "p")
                        pass_of.append(0)
                        emit_delta()
                        tick_live()

                        buf_toks = (ctypes.c_int * 4)()
                        buf_dr = (ctypes.c_int * 4)()
                        c_prop = ctypes.c_int(0)
                        c_acc = ctypes.c_int(0)
                        c_eos = ctypes.c_int(0)

                        while len(out) < max_tokens:
                            rem = max_tokens - len(out)
                            got = int(model.lib.m5_decode_step(
                                model.h, min(4, rem), buf_toks, buf_dr,
                                ctypes.byref(c_prop), ctypes.byref(c_acc), ctypes.byref(c_eos)
                            ))
                            tot_passes += 1
                            tot_prop += c_prop.value
                            tot_acc += c_acc.value
                            pk = str(max(1, got))
                            pass_hist[pk] = pass_hist.get(pk, 0) + 1
                            for k in range(got):
                                out.append(int(buf_toks[k]))
                                origin.append("d" if buf_dr[k] else ("m" if model.max_drafts > 0 else "p"))
                                pass_of.append(tot_passes)
                            emit_delta()
                            tick_live()
                            if c_eos.value or got == 0:
                                finish = "stop" if c_eos.value else "length"
                                break
                except OSError:
                    # Client disconnected (Stop button)
                    return

                t2 = time.perf_counter()
                drafting = {
                    "proposed": tot_prop, "accepted": tot_acc, "passes": tot_passes,
                    "accept_rate": (tot_acc / tot_prop) if tot_prop else None,
                    "tokens_per_pass": ((tot_acc + tot_passes) / tot_passes) if tot_passes else None,
                } if tot_passes else None
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(out),
                         "total_tokens": len(ids) + len(out), "prompt_tokens_details": {"cached_tokens": 0}}
                timings = {
                    "prompt_ms": (t1 - t0) * 1e3,
                    "predicted_ms": (t2 - t1) * 1e3,
                    "prompt_per_second": len(ids) / max(t1 - t0, 1e-9),
                    "predicted_per_second": len(out) / max(t2 - t1, 1e-9),
                    "mode": model.mode or "custom",
                    "spec": model.max_drafts,
                    "drafting": drafting,
                    "sampling": {"temperature": 0.0},
                }
                model.record(dict(
                    timings, t=time.time(), endpoint="/v1/chat/completions",
                    prompt_tokens=len(ids), reused_tokens=0, matched_tokens=0, prev_seq_tokens=0,
                    completion_tokens=len(out), finish=finish, stream=stream,
                    position=int(model.lib.m5_pos(model.h)),
                    p_draft=model.draft_thresh, p_verify=model.draft_joint,
                    pass_hist=pass_hist, rates=rates,
                ))
                text = chat.decode(out)
                if stream:
                    last = {
                        "id": cid, "object": "chat.completion.chunk", "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": usage, "timings": timings,
                    }
                    if want_spans:
                        last["x_origins"] = {k: origin.count(k) for k in ("m", "d", "p")}
                    send(last)
                    send(b"[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    self._json(200, {
                        "id": cid, "object": "chat.completion", "model": MODEL_ID,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": finish}],
                        "usage": usage, "timings": timings,
                    })

    return H


def main():
    ap = argparse.ArgumentParser(description="modelator Mistral 5 Nano server (OpenAI-compatible, local only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    v = cfg.resolve(over, a.config)
    t0 = time.time()
    try:
        model_dir = cfg.abspath(v["m5_model"])
        chat = M5Chat(model_dir)
        m = M5Model(v, eos_id=chat.eos_id)
    except Exception as e:
        print("m5 error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    m.loaded_s = time.time() - t0
    port = int(v["engine_port"])
    srv = Server(("127.0.0.1", port), make_handler(m, chat, port, v))
    print(f"modelator m5 serving on http://127.0.0.1:{port}/v1 (loaded in {m.loaded_s:.1f} s; "
          f"drafting: {m.mode or 'custom'}; context {m.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
