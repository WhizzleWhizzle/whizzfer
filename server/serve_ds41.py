"""OpenAI-compatible server for DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) + DSpark + Dual-NVMe (ds41.dll).

python server/serve_ds41.py [--port 8094] [--host 127.0.0.1] [--host-skip 0.18] [--allow-docker]

Endpoints:
  GET  /health, GET /v1/models, POST /v1/chat/completions (streaming SSE & non-streaming, DSML tool calls)
  GET  /api/status      engine state, host_skip, DSpark, expert tier hits, H2D BW, active & last request
  GET  /api/stats       recent request history and cumulative totals
  POST /api/settings    live switching of host_skip, use_dspark, conf_thresh, temperature, top_p, top_k, effort
  POST /api/reset       clear live KV cache and turn history
"""
import argparse
import collections
import ctypes
import json
import os
import random
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_parse as cparse  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ID = "deepseek-v4.1-flash"

DEFAULT_MAIN_DIR = r"D:\LLM\ds41-maya-s"
DEFAULT_ENGRAM = r"F:\LLM\ds41-maya-s\DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00005.gguf"
DEFAULT_STRIPE_F = r"F:\LLM\ds41-maya-s\cold_stripe_f.bin"
DEFAULT_DLL = os.path.join(ROOT, "build_ds41", "ds41.dll")
CUDA_BIN_DIRS = (r"D:\Tools\cuda-13.4-win\bin", r"D:\Tools\cuda-13.4-win\bin\x64")


class DS41Chat:
    """DeepSeek-V4.1 tokenizer + official chat_template.jinja renderer."""

    def __init__(self, model_dir):
        tok_path = os.path.join(model_dir, "tokenizer.json")
        tpl_path = os.path.join(model_dir, "chat_template.jinja")
        if not os.path.exists(tok_path):
            raise RuntimeError(f"tokenizer.json not found in {model_dir}")
        if not os.path.exists(tpl_path):
            raise RuntimeError(f"chat_template.jinja not found in {model_dir}")

        from tokenizers import Tokenizer
        import jinja2

        self.tok = Tokenizer.from_file(tok_path)
        with open(tpl_path, "r", encoding="utf-8") as f:
            src = f.read()

        env = jinja2.Environment()

        def _raise_exc(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exc
        # Non-HTML-escaping tojson so tool schemas and JSON arguments keep literal '<', '>', '&', "'"
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
        self.tpl = env.from_string(src)

        self.bos_token = "<｜begin▁of▁sentence｜>"
        self.eos_token = "<｜end▁of▁sentence｜>"
        self.bos_id = self.tok.token_to_id(self.bos_token)
        self.eos_id = self.tok.token_to_id(self.eos_token)
        if self.bos_id is None:
            self.bos_id = 0
        if self.eos_id is None:
            self.eos_id = 1
        self.eos_ids = (int(self.eos_id),)

    def render(self, messages, thinking_mode="thinking", reasoning_effort="high", tools=None, response_format=None):
        norm_msgs = cparse.normalize_ds41_messages(messages)
        if response_format:
            if norm_msgs and (norm_msgs[0].get("role") or "").lower() == "system":
                norm_msgs[0] = dict(norm_msgs[0], response_format=response_format)
            else:
                norm_msgs = [{"role": "system", "content": "", "response_format": response_format}] + norm_msgs
        kwargs = {
            "messages": norm_msgs,
            "add_generation_prompt": True,
            "thinking_mode": thinking_mode,
            "reasoning_effort": reasoning_effort,
            "drop_thinking": True,  # template auto-disables drop_thinking whenever tools are present
        }
        if tools:
            kwargs["tools"] = tools
        return self.tpl.render(**kwargs)

    def encode_messages(self, messages, thinking_mode="thinking", reasoning_effort="high", tools=None, response_format=None):
        prompt = self.render(
            messages,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            tools=tools,
            response_format=response_format,
        )
        return list(self.tok.encode(prompt, add_special_tokens=False).ids)

    def decode(self, ids):
        if not ids:
            return ""
        return self.tok.decode(list(ids), skip_special_tokens=False)


class DS41Model:
    """ctypes wrapper around build_ds41/ds41.dll with append-only KV prefix reuse."""

    def __init__(self, opts, eos_ids=(1,)):
        dll = os.path.abspath(opts["dll"])
        if not os.path.exists(dll):
            raise RuntimeError(f"ds41 library not found: {dll} (build it with build_ds41.bat)")

        self._dll_dir_handles = []
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            for d in CUDA_BIN_DIRS:
                if os.path.isdir(d):
                    self._dll_dir_handles.append(os.add_dll_directory(d))

        self.lib = L = ctypes.CDLL(dll)
        L.ds41_version.restype = ctypes.c_int
        L.ds41_last_error.restype = ctypes.c_char_p
        L.ds41_create.restype = ctypes.c_void_p
        L.ds41_create.argtypes = [ctypes.c_char_p]
        L.ds41_destroy.argtypes = [ctypes.c_void_p]
        L.ds41_reset.argtypes = [ctypes.c_void_p]
        L.ds41_max_ctx.restype = ctypes.c_int
        L.ds41_max_ctx.argtypes = [ctypes.c_void_p]
        L.ds41_has_dspark.restype = ctypes.c_int
        L.ds41_has_dspark.argtypes = [ctypes.c_void_p]
        L.ds41_pos.restype = ctypes.c_int
        L.ds41_pos.argtypes = [ctypes.c_void_p]
        L.ds41_cur_tok.restype = ctypes.c_int
        L.ds41_cur_tok.argtypes = [ctypes.c_void_p]
        L.ds41_history.restype = ctypes.c_int
        L.ds41_history.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.ds41_set_host_skip.argtypes = [ctypes.c_void_p, ctypes.c_float]
        L.ds41_set_tail_skip.argtypes = [ctypes.c_void_p, ctypes.c_float]
        L.ds41_set_dspark.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        L.ds41_set_shadow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ds41_set_sampling.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint32]
        L.ds41_prefill.restype = ctypes.c_int
        L.ds41_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.ds41_extend.restype = ctypes.c_int
        L.ds41_extend.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.ds41_decode_step.restype = ctypes.c_int
        L.ds41_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.ds41_get_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        L.ds41_get_timings.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
        ]

        kv = {
            "main_dir": opts["main_dir"],
            "engram_path": opts["engram_path"],
            "stripe_f_path": opts["stripe_f_path"],
            "hot_file": opts.get("hot_file") or "",
            "max_ctx": int(opts["max_ctx"]),
            "ram_gb": float(opts["ram_gb"]),
            "reserve0": int(opts["reserve0"]),
            "reserve1": int(opts["reserve1"]),
            "dense_q4": int(opts.get("dense_q4", 1)),
            "threads": int(opts["threads"]),
            "use_gpu1": 1 if opts["use_gpu1"] else 0,
            "use_dspark": 1 if opts["use_dspark"] else 0,
            "conf_thresh": float(opts["conf_thresh"]),
            "host_skip": float(opts["host_skip"]),
            "tail_skip": float(opts["tail_skip"]),
            "use_vram_swap": 1 if opts["use_vram_swap"] else 0,
            "use_shadow": 1 if opts.get("use_shadow") else 0,
            "temperature": float(opts["temperature"]),
            "top_p": float(opts["top_p"]),
            "top_k": int(opts["top_k"]),
            "eos_ids": ",".join(str(int(x)) for x in eos_ids),
            "verbose": 1,
        }
        kv_text = "\n".join(f"{k}={val}" for k, val in kv.items()).encode("utf-8")
        self.h = L.ds41_create(kv_text)
        if not self.h:
            err = (L.ds41_last_error() or b"unknown error").decode("utf-8", "replace")
            raise RuntimeError(f"ds41_create failed: {err}")

        self.ctx = int(L.ds41_max_ctx(self.h))
        self.has_dspark = bool(L.ds41_has_dspark(self.h))
        self.use_dspark = bool(opts["use_dspark"]) and self.has_dspark
        self.conf_thresh = float(opts["conf_thresh"])
        self.host_skip = float(opts["host_skip"])
        self.tail_skip = float(opts["tail_skip"])
        self.use_shadow = bool(opts.get("use_shadow"))
        self.dense_q4 = int(opts.get("dense_q4", 1))
        self.effort = str(opts["effort"])
        self.temperature = float(opts["temperature"])
        self.top_p = float(opts["top_p"])
        self.top_k = int(opts["top_k"])
        self.default_max_tokens = int(opts["max_tokens"])
        self.trace_file = opts.get("trace_file") or ""
        self.loaded_s = 0.0

        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.active = None
        self.turns = collections.deque(maxlen=16)
        self.history = collections.deque(maxlen=200)
        self.totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "reused_tokens": 0,
            "completion_tokens": 0,
            "draft_proposed": 0,
            "draft_accepted": 0,
            "verify_passes": 0,
            "prefill_s": 0.0,
            "decode_s": 0.0,
        }

    def _engine_history(self):
        n = int(self.lib.ds41_history(self.h, None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.ds41_history(self.h, buf, n)
        return list(buf[:n])

    def _engine_stats(self):
        bw = ctypes.c_double(0.0)
        lookups = ctypes.c_uint64(0)
        g0 = ctypes.c_uint64(0)
        g1 = ctypes.c_uint64(0)
        ram = ctypes.c_uint64(0)
        ssd = ctypes.c_uint64(0)
        skip = ctypes.c_uint64(0)
        self.lib.ds41_get_stats(
            self.h,
            ctypes.byref(bw),
            ctypes.byref(lookups),
            ctypes.byref(g0),
            ctypes.byref(g1),
            ctypes.byref(ram),
            ctypes.byref(ssd),
            ctypes.byref(skip),
        )
        tot = max(1, lookups.value)
        return {
            "h2d_bw_gbs": round(bw.value, 2),
            "lookups": lookups.value,
            "gpu0_pct": round(100.0 * g0.value / tot, 1),
            "gpu1_pct": round(100.0 * g1.value / tot, 1),
            "ram_pct": round(100.0 * ram.value / tot, 1),
            "ssd_pct": round(100.0 * ssd.value / tot, 1),
            "skipped": skip.value,
        }

    def align_prefix_tokens(self, raw_ids, msgs, tools, effort_key, eos_id):
        with self.state_lock:
            tlist = list(self.turns)
        return cparse.splice_turn_continuation([tlist], raw_ids, msgs, tools, effort_key, eos_id, self.ctx)

    def record_turn_continuation(self, msgs, tools, effort_key, prompt_ids, out_ids, eos_id, content, tool_calls):
        lt = cparse.make_turn_record(msgs, tools, effort_key, prompt_ids, out_ids, eos_id, content, tool_calls)
        with self.state_lock:
            self.turns.append(lt)

    def start_prompt(self, ids):
        """Reuse live KV prefix if `ids` strictly extends `ds41_history()`, else fresh prefill."""
        hist = self._engine_history()
        prev_n = len(hist)
        m = 0
        lim = min(len(ids), prev_n)
        while m < lim and ids[m] == hist[m]:
            m += 1

        if prev_n > 0 and m == prev_n and len(ids) > prev_n:
            suffix = ids[prev_n:]
            arr = (ctypes.c_int * len(suffix))(*suffix)
            first = int(self.lib.ds41_extend(self.h, arr, len(suffix)))
            if first < 0:
                err = (self.lib.ds41_last_error() or b"ds41_extend failed").decode("utf-8", "replace")
                raise RuntimeError(err)
            return first, prev_n, m, prev_n

        arr = (ctypes.c_int * len(ids))(*ids)
        first = int(self.lib.ds41_prefill(self.h, arr, len(ids)))
        if first < 0:
            err = (self.lib.ds41_last_error() or b"ds41_prefill failed").decode("utf-8", "replace")
            raise RuntimeError(err)
        return first, 0, m, prev_n

    def reset_cache(self):
        with self.lock:
            self.lib.ds41_reset(self.h)
            with self.state_lock:
                self.turns.clear()

    def _engine_timings(self):
        steps = ctypes.c_uint64(0)
        tokens = ctypes.c_uint64(0)
        dense = ctypes.c_double(0.0)
        engram = ctypes.c_double(0.0)
        gpu_exp = ctypes.c_double(0.0)
        cpu_exp = ctypes.c_double(0.0)
        ssd_wait = ctypes.c_double(0.0)
        dspark = ctypes.c_double(0.0)
        total = ctypes.c_double(0.0)
        sh_hit = ctypes.c_uint64(0)
        sh_tot = ctypes.c_uint64(0)
        shadow_ms = ctypes.c_double(0.0)
        g0_ram_ms = ctypes.c_double(0.0)
        rel_ms = ctypes.c_double(0.0)
        swap_ms = ctypes.c_double(0.0)
        ram_unpin = ctypes.c_uint64(0)
        self.lib.ds41_get_timings(
            self.h,
            ctypes.byref(steps), ctypes.byref(tokens),
            ctypes.byref(dense), ctypes.byref(engram), ctypes.byref(gpu_exp),
            ctypes.byref(cpu_exp), ctypes.byref(ssd_wait), ctypes.byref(dspark),
            ctypes.byref(total), ctypes.byref(sh_hit), ctypes.byref(sh_tot),
            ctypes.byref(shadow_ms), ctypes.byref(g0_ram_ms), ctypes.byref(rel_ms), ctypes.byref(swap_ms),
            ctypes.byref(ram_unpin),
        )
        ns = max(1, steps.value)
        return {
            "steps": steps.value,
            "tokens_verified": tokens.value,
            "ms_per_step": {
                "total": round(total.value / ns, 2),
                "dense": round(dense.value / ns, 2),
                "engram": round(engram.value / ns, 2),
                "shadow": round(shadow_ms.value / ns, 2),
                "g0_ram": round(g0_ram_ms.value / ns, 2),
                "cpu_exp": round(cpu_exp.value / ns, 2),
                "ssd_wait": round(ssd_wait.value / ns, 2),
                "gpu_wait": round(gpu_exp.value / ns, 2),
                "release": round(rel_ms.value / ns, 2),
                "swap": round(swap_ms.value / ns, 2),
                "dspark": round(dspark.value / ns, 2),
            },
            "shadow_hit_pct": round(100.0 * sh_hit.value / sh_tot.value, 1) if sh_tot.value else None,
            "ram_unpinned_hits": ram_unpin.value,
        }

    def set_live(self, host_skip=None, tail_skip=None, use_dspark=None, conf_thresh=None,
                 use_shadow=None, effort=None, temperature=None, top_p=None, top_k=None):
        with self.lock:
            if host_skip is not None:
                self.host_skip = max(0.0, float(host_skip))
                self.lib.ds41_set_host_skip(self.h, self.host_skip)
            if tail_skip is not None:
                self.tail_skip = max(0.0, float(tail_skip))
                self.lib.ds41_set_tail_skip(self.h, self.tail_skip)
            if use_shadow is not None:
                self.use_shadow = bool(use_shadow)
                self.lib.ds41_set_shadow(self.h, 1 if self.use_shadow else 0)
            if use_dspark is not None or conf_thresh is not None:
                if use_dspark is not None:
                    self.use_dspark = bool(use_dspark)
                if conf_thresh is not None:
                    self.conf_thresh = max(0.0, float(conf_thresh))
                self.lib.ds41_set_dspark(self.h, 1 if self.use_dspark else 0, self.conf_thresh)
                self.has_dspark = bool(self.lib.ds41_has_dspark(self.h))
            if effort is not None:
                self.effort = str(effort)
            if temperature is not None:
                self.temperature = max(0.0, float(temperature))
            if top_p is not None:
                self.top_p = max(0.01, min(1.0, float(top_p)))
            if top_k is not None:
                self.top_k = max(0, int(top_k))

    @contextmanager
    def run_guard(self):
        try:
            yield
        finally:
            with self.state_lock:
                self.active = None

    def begin_request(self, n_prompt):
        with self.state_lock:
            self.active = {
                "phase": "prefill",
                "started": time.time(),
                "prompt_tokens": n_prompt,
                "reused_tokens": 0,
                "completion_tokens": 0,
                "tok_s": None,
            }

    def update_prefill(self, prefill_ms, reused):
        with self.state_lock:
            if self.active:
                self.active.update(phase="decode", prefill_ms=round(prefill_ms, 1), reused_tokens=reused)

    def update_progress(self, n_tok, avg):
        with self.state_lock:
            if self.active:
                self.active.update(completion_tokens=n_tok, tok_s=round(avg, 2) if avg else None)

    def record(self, rec):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += rec["prompt_tokens"]
            self.totals["reused_tokens"] += rec.get("reused_tokens", 0)
            self.totals["completion_tokens"] += rec["completion_tokens"]
            self.totals["prefill_s"] += rec["prompt_ms"] / 1000.0
            self.totals["decode_s"] += rec["predicted_ms"] / 1000.0
            dr = rec.get("drafting") or {}
            self.totals["draft_proposed"] += dr.get("proposed", 0)
            self.totals["draft_accepted"] += dr.get("accepted", 0)
            self.totals["verify_passes"] += dr.get("passes", 0)

    def status_dict(self):
        pos = int(self.lib.ds41_pos(self.h))
        est = self._engine_stats()
        with self.state_lock:
            act = dict(self.active) if self.active else None
            last = dict(self.history[-1]) if self.history else None
            totals = dict(self.totals)
        return {
            "engine": "ready",
            "model": MODEL_ID,
            "backend": "ds41",
            "ctx": self.ctx,
            "position": pos,
            "loaded_s": round(self.loaded_s, 2),
            "host_skip": self.host_skip,
            "tail_skip": self.tail_skip,
            "use_shadow": self.use_shadow,
            "dense_q4": self.dense_q4,
            "dspark": self.has_dspark,
            "conf_thresh": self.conf_thresh,
            "effort": self.effort,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "engine_stats": est,
            "engine_timings": self._engine_timings(),
            "active": act,
            "last": last,
            "totals": totals,
        }

    def stats_dict(self):
        with self.state_lock:
            hist = list(self.history)
            tot = dict(self.totals)
            act = dict(self.active) if self.active else None
        return {
            "model": MODEL_ID,
            "backend": "ds41",
            "host_skip": self.host_skip,
            "engine_stats": self._engine_stats(),
            "requests": hist,
            "totals": tot,
            "active": act,
        }


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(model, chat, port, allowed_hosts):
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
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ}})

        def _guard(self):
            bad = local_request_ok(self, port, allowed_hosts)
            if bad:
                self._err(403, bad, "forbidden")
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            p = urlparse(self.path).path
            if p == "/health":
                return self._json(200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "backend": "ds41",
                    "host_skip": model.host_skip,
                    "tail_skip": model.tail_skip,
                    "dspark": model.has_dspark,
                })
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "owned_by": "whizzfer",
                        "context_window": model.ctx,
                    }],
                })
            if p == "/api/status":
                return self._json(200, model.status_dict())
            if p == "/api/stats":
                return self._json(200, model.stats_dict())
            self._err(404, "not found", "not_found")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = json.loads(read_body(self) or b"{}")
            except ValueError as e:
                return self._err(400, f"invalid JSON: {e}")
            p = urlparse(self.path).path
            if p == "/api/reset":
                model.reset_cache()
                return self._json(200, {"ok": True, "position": 0})
            if p == "/api/settings":
                model.set_live(
                    host_skip=body.get("host_skip"),
                    tail_skip=body.get("tail_skip"),
                    use_dspark=body.get("use_dspark"),
                    conf_thresh=body.get("conf_thresh"),
                    use_shadow=body.get("use_shadow"),
                    effort=body.get("reasoning_effort", body.get("effort")),
                    temperature=body.get("temperature"),
                    top_p=body.get("top_p"),
                    top_k=body.get("top_k"),
                )
                return self._json(200, {"ok": True, "status": model.status_dict()})
            if p == "/v1/chat/completions":
                return self._chat(body)
            self._err(404, "not found", "not_found")

        def _chat(self, body):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._err(400, "messages must be a non-empty list")

            kw_tpl = body.get("chat_template_kwargs") or {}
            reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
            raw_eff = (
                body.get("reasoning_effort")
                or reasoning_obj.get("effort")
                or kw_tpl.get("reasoning_effort")
                or model.effort
            )
            en_think = kw_tpl.get("enable_thinking", kw_tpl.get("thinking"))
            thinking_mode, effort = cparse.normalize_ds41_effort(raw_eff, enable_thinking=en_think)
            if kw_tpl.get("thinking_mode") in ("thinking", "chat"):
                thinking_mode = kw_tpl["thinking_mode"]

            tools = body.get("tools") or None
            resp_fmt = body.get("response_format") or None
            try:
                ids = chat.encode_messages(
                    msgs,
                    thinking_mode=thinking_mode,
                    reasoning_effort=effort,
                    tools=tools,
                    response_format=resp_fmt,
                )
            except Exception as e:
                return self._err(400, f"tokenization failed: {e}")

            effort_key = f"{thinking_mode}:{effort}"
            ids = model.align_prefix_tokens(ids, msgs, tools, effort_key, chat.eos_id)

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or model.default_max_tokens)
            avail = model.ctx - len(ids) - 2
            if avail <= 0:
                return self._err(400, f"prompt ({len(ids)} tokens) exceeds context ({model.ctx})")
            max_tokens = min(max_tokens, avail)

            temp = float(body["temperature"]) if body.get("temperature") is not None else model.temperature
            top_p = float(body["top_p"]) if body.get("top_p") is not None else model.top_p
            top_k = int(body["top_k"]) if body.get("top_k") is not None else model.top_k
            if body.get("seed") is not None:
                seed = int(body["seed"]) & 0xFFFFFFFF
            else:
                seed = random.getrandbits(32) if temp > 0 else 42

            stream = bool(body.get("stream"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            req_model = str(body.get("model") or MODEL_ID)

            # Prompt ends with `<｜Assistant｜><think>` when thinking_mode == "thinking"
            parser = cparse.ChatStreamParser(
                "ds41",
                in_think=(thinking_mode == "thinking"),
                tools=tools,
                stop=body.get("stop"),
            )

            with model.lock, model.run_guard():
                model.lib.ds41_set_sampling(model.h, temp, top_p, top_k, seed)
                model.begin_request(len(ids))
                t0 = time.perf_counter()
                try:
                    first, reused, matched, prev_n = model.start_prompt(ids)
                except RuntimeError as e:
                    return self._err(500, str(e), "server_error")
                t1 = time.perf_counter()
                model.update_prefill((t1 - t0) * 1e3, reused=reused)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                def send(obj):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")) + b"\n\n"
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                out = []
                tot_prop = tot_acc = tot_passes = 0
                prev_decoded = ""
                emitted_n = 0
                last_pub = 0.0
                finish = "length"

                def send_parsed_events(events):
                    if not stream:
                        return
                    for ev in events:
                        if ev["kind"] == "reasoning":
                            delta = {"reasoning_content": ev["text"]}
                        elif ev["kind"] == "content":
                            delta = {"content": ev["text"]}
                        elif ev["kind"] == "tool_call":
                            delta = {"tool_calls": [ev["tool_call"]]}
                        else:
                            continue
                        send({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })

                def emit_delta(force=False):
                    nonlocal prev_decoded, emitted_n
                    if (not stream and not parser.stops) or len(out) <= emitted_n:
                        return
                    cur_text = chat.decode(out)
                    if len(cur_text) > len(prev_decoded) and (force or not cur_text.endswith("\ufffd")):
                        piece = cur_text[len(prev_decoded):]
                        prev_decoded = cur_text
                        emitted_n = len(out)
                        events = parser.feed(piece)
                        send_parsed_events(events)

                try:
                    if first in chat.eos_ids:
                        finish = "stop"
                    else:
                        out.append(first)
                        emit_delta()

                        buf_toks = (ctypes.c_int * 8)()
                        c_prop = ctypes.c_int(0)
                        c_acc = ctypes.c_int(0)
                        c_eos = ctypes.c_int(0)

                        while len(out) < max_tokens and not parser.stopped:
                            rem = max_tokens - len(out)
                            got = int(model.lib.ds41_decode_step(
                                model.h,
                                min(6, rem),
                                buf_toks,
                                ctypes.byref(c_prop),
                                ctypes.byref(c_acc),
                                ctypes.byref(c_eos),
                            ))
                            tot_passes += 1
                            tot_prop += c_prop.value
                            tot_acc += c_acc.value
                            hit_eos = bool(c_eos.value)
                            for k in range(got):
                                tk = int(buf_toks[k])
                                if tk in chat.eos_ids:
                                    hit_eos = True
                                    break
                                out.append(tk)
                            emit_delta()
                            now = time.perf_counter()
                            if now - last_pub >= 0.25 and len(out) > 1 and now > t1:
                                last_pub = now
                                model.update_progress(len(out), (len(out) - 1) / (now - t1))
                            if parser.stopped:
                                finish = "stop"
                                break
                            if hit_eos or got <= 0:
                                finish = "stop" if hit_eos else "length"
                                break
                        emit_delta(force=True)
                except OSError:
                    return

                t2 = time.perf_counter()
                text = chat.decode(out)
                if not stream and not parser.stops:
                    parser.feed(text)
                tail_events = parser.finish()
                if stream and tail_events:
                    try:
                        send_parsed_events(tail_events)
                    except OSError:
                        return
                final_finish = parser.finish_reason(finish)

                new_prompt = max(0, len(ids) - reused)
                pf_s = max(t1 - t0, 1e-9)
                dc_s = max(t2 - t1, 1e-9)
                pf_tps = new_prompt / pf_s
                dc_tps = len(out) / dc_s
                drafting = {
                    "proposed": tot_prop,
                    "accepted": tot_acc,
                    "passes": tot_passes,
                    "accept_rate": (tot_acc / tot_prop) if tot_prop else None,
                    "tokens_per_pass": ((tot_acc + tot_passes) / tot_passes) if tot_passes else None,
                } if tot_passes else None
                usage = {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(out),
                    "total_tokens": len(ids) + len(out),
                    "prompt_tokens_details": {"cached_tokens": reused},
                }
                timings = {
                    "prompt_ms": round(pf_s * 1e3, 1),
                    "predicted_ms": round(dc_s * 1e3, 1),
                    "prompt_per_second": round(pf_tps, 1),
                    "predicted_per_second": round(dc_tps, 2),
                    "host_skip": model.host_skip,
                    "tail_skip": model.tail_skip,
                    "drafting": drafting,
                }
                model.record(dict(
                    timings,
                    t=time.time(),
                    prompt_tokens=len(ids),
                    reused_tokens=reused,
                    matched_tokens=matched,
                    prev_seq_tokens=prev_n,
                    completion_tokens=len(out),
                    finish=final_finish,
                    n_tool_calls=len(parser.tool_calls),
                    stream=stream,
                    position=int(model.lib.ds41_pos(model.h)),
                ))
                if final_finish in ("stop", "tool_calls") and not parser.stopped:
                    model.record_turn_continuation(
                        msgs, tools, effort_key, ids, out, chat.eos_id, parser.content, parser.tool_calls
                    )

                tc_names = [tc["function"]["name"] for tc in parser.tool_calls]
                print(
                    f"[ds41] req#{model.totals['requests']} prompt={len(ids)} (cached={reused}, new={new_prompt}) "
                    f"pf={pf_s:.2f}s ({pf_tps:.1f} t/s) | gen={len(out)} dc={dc_s:.2f}s ({dc_tps:.1f} t/s) | "
                    f"finish={final_finish} tools={tc_names}",
                    file=sys.stderr,
                    flush=True,
                )
                if model.trace_file:
                    try:
                        r_txt = parser.reasoning
                        trace_rec = {
                            "req": model.totals["requests"],
                            "prompt_tokens": len(ids),
                            "cached_tokens": reused,
                            "completion_tokens": len(out),
                            "finish": final_finish,
                            "host_skip": model.host_skip,
                            "effort": effort_key,
                            "pf_s": round(pf_s, 2),
                            "dc_s": round(dc_s, 2),
                            "dc_tps": round(dc_tps, 2),
                            "reasoning_len": len(r_txt),
                            "reasoning_head": r_txt[:400],
                            "reasoning_tail": r_txt[-400:] if len(r_txt) > 400 else "",
                            "content": parser.content[:1000],
                            "tool_calls": parser.tool_calls,
                        }
                        with open(model.trace_file, "a", encoding="utf-8") as tf:
                            tf.write(json.dumps(trace_rec, ensure_ascii=False) + "\n")
                    except OSError:
                        pass

                if stream:
                    last_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                        "usage": usage,
                        "timings": timings,
                    }
                    try:
                        send(last_chunk)
                        send(b"[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        return
                else:
                    self._json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "message": parser.openai_message(),
                            "finish_reason": final_finish,
                        }],
                        "usage": usage,
                        "timings": timings,
                    })

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="Whizzfer DeepSeek-V4.1-Flash (ds41.dll) OpenAI server")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8094, help="Port (default 8094)")
    ap.add_argument("--model-id", default=MODEL_ID, help=f"Model ID reported in /v1/models (default {MODEL_ID})")
    ap.add_argument("--main-dir", default=DEFAULT_MAIN_DIR)
    ap.add_argument("--engram", default=DEFAULT_ENGRAM)
    ap.add_argument("--stripe-f", default=DEFAULT_STRIPE_F)
    ap.add_argument("--hot-file", default="")
    ap.add_argument("--dll", default=DEFAULT_DLL)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--ram-gb", type=float, default=34.0)
    ap.add_argument("--reserve0", type=int, default=680)
    ap.add_argument("--reserve1", type=int, default=280)
    ap.add_argument("--dense-q4", type=int, default=1, choices=[0, 1, 2],
                    help="Dense weight compression: 0=Q8R, 1=Q4R(5.0bpw) large dense+DSpark (default), 2=+output.weight Q4R")
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--no-gpu1", action="store_true")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--no-vram-swap", action="store_true")
    ap.add_argument("--shadow", action="store_true", help="Enable async overlapped cross-layer shadow SSD prefetch")
    ap.add_argument("--conf-thresh", type=float, default=0.25)
    ap.add_argument("--host-skip", type=float, default=0.0)
    ap.add_argument("--tail-skip", type=float, default=0.16)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--allow-docker", action="store_true", help="Allow WSL2/Docker bridge Host headers")
    ap.add_argument("--allow-host", action="append", default=[], help="Additional allowed Host header names")
    ap.add_argument("--trace-file", default="", help="Optional JSONL path to log per-turn reasoning/content/tool_calls")
    a = ap.parse_args()

    MODEL_ID = a.model_id
    allowed = [h.strip().lower() for h in a.allow_host if h.strip()]
    if a.allow_docker:
        for h in ("172.17.0.1", "172.20.96.1", "host.docker.internal"):
            if h not in allowed:
                allowed.append(h)

    opts = {
        "dll": a.dll,
        "main_dir": a.main_dir,
        "engram_path": a.engram,
        "stripe_f_path": a.stripe_f,
        "hot_file": a.hot_file,
        "max_ctx": a.max_ctx,
        "ram_gb": a.ram_gb,
        "reserve0": a.reserve0,
        "reserve1": a.reserve1,
        "dense_q4": a.dense_q4,
        "threads": a.threads,
        "use_gpu1": not a.no_gpu1,
        "use_dspark": not a.no_dspark,
        "use_vram_swap": not a.no_vram_swap,
        "use_shadow": bool(a.shadow),
        "conf_thresh": a.conf_thresh,
        "host_skip": a.host_skip,
        "tail_skip": a.tail_skip,
        "effort": a.effort,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "top_k": a.top_k,
        "max_tokens": a.max_tokens,
        "trace_file": a.trace_file,
    }

    t0 = time.time()
    try:
        chat = DS41Chat(a.main_dir)
        model = DS41Model(opts, eos_ids=chat.eos_ids)
    except Exception as e:
        print(f"ds41 server init error: {e}", file=sys.stderr, flush=True)
        sys.exit(3)
    model.loaded_s = time.time() - t0

    srv = Server((a.host, a.port), make_handler(model, chat, a.port, tuple(allowed)))
    print(
        f"whizzfer ds41 serving on http://{a.host}:{a.port}/v1 "
        f"(loaded in {model.loaded_s:.1f} s; ctx={model.ctx}; dense_q4={model.dense_q4}; "
        f"conf_thresh={model.conf_thresh}; host_skip={model.host_skip}; "
        f"tail_skip={model.tail_skip}; temp={model.temperature}; top_p={model.top_p}; "
        f"dspark={'ON' if model.has_dspark else 'OFF'}; allowed_hosts={allowed})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
