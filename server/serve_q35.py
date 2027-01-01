#!/usr/bin/env python3
r"""Cross-platform (Linux & Windows) OpenAI-compatible HTTP server for Whizzfer q35
(Qwen3.5-9B / pewdsiepie/Ajax-9B — Option A GGUF & Option B EXL3 + Composable Multi-LoRA + Continuous Batching).

Supports:
  - Both Option A (GGUF, e.g., ajax-base-Q4_K_M.gguf) and Option B (EXL3 safetensors folder)
  - Up to 2 simultaneous hot-toggleable LoRA adapters (e.g. ajax-adapter + S2S-OPSD r=16 LoRA)
    with live zero-reload scale adjustment via POST /api/settings {"lora0_scale": 1.0, "lora1_scale": 1.0}!
  - Concurrent continuous batching (B = 1..64 via --max-slots) + GPU-to-GPU shared-prefix fork
  - POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls)
  - POST /v1/responses         (OpenAI Responses API: reasoning, message, function_call, previous_response_id)
  - GET  /v1/responses/<id>, GET /v1/models, GET /health, GET /api/status, GET /api/stats, GET/POST /api/settings

Example (GPU 1 RTX 3070 with Ajax-9B Q4_K_M + Ajax LoRA + S2S-OPSD LoRA):
  CUDA_VISIBLE_DEVICES=1 python server/serve_q35.py \
      --model F:\LLM\ajax-9b-gguf\ajax-base-Q4_K_M.gguf \
      --tokenizer F:\LLM\ajax-9b-gguf \
      --lora0 F:\LLM\ajax-9b-gguf\ajax-adapter-f32.gguf --lora0-scale 1.0 \
      --lora1 F:\LLM\lora_q35_s2s_opsd_r1.bin --lora1-scale 1.0 \
      --ctx 8192 --max-slots 4 --port 8095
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import batch_http  # noqa: E402
import batch_scheduler as bsched  # noqa: E402
import responses_api as rapi  # noqa: E402
import settings as cfg  # noqa: E402
from httpguard import extract_api_key, local_request_ok, read_body  # noqa: E402

_WIN = os.name == "nt"
MODEL_ID = "ajax-9b-q35"
LIVE_KEYS = ["q35_temperature", "q35_top_p", "q35_top_k", "q35_thinking", "lora0_scale", "lora1_scale"]

_TOOLS_PREAMBLE = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    "{tools_lines}\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "</function>\n</tool_call>\n"
)


def default_q35_lib():
    return os.path.join(_ROOT, "build_q35", "q35.dll" if _WIN else "libq35.so")


class Q35Chat:
    """Zero-PyTorch Qwen3.5 / Ajax-9B tokenizer & chat formatter using HuggingFace tokenizers."""

    def __init__(self, tok_dir: str):
        from tokenizers import Tokenizer
        tok_path = tok_dir if os.path.isfile(tok_dir) else os.path.join(tok_dir, "tokenizer.json")
        if not os.path.isfile(tok_path):
            raise RuntimeError(f"tokenizer.json not found in {tok_dir!r}")
        self.tok = Tokenizer.from_file(tok_path)
        im_end = self.tok.token_to_id("<|im_end|>")
        eot = self.tok.token_to_id("<|endoftext|>")
        eids = [x for x in (im_end, eot) if x is not None and x >= 0]
        self.eos_ids = tuple(eids) if eids else (248046, 248044)

    @staticmethod
    def _text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for it in content:
                if isinstance(it, dict) and "text" in it:
                    parts.append(str(it["text"]))
                elif isinstance(it, str):
                    parts.append(it)
            return "".join(parts)
        return str(content)

    def render_prompt(self, messages, tools=None, enable_thinking=True) -> str:
        out = []
        idx0 = 0
        sys_txt = ""
        if messages and messages[0].get("role") == "system":
            sys_txt = self._text(messages[0].get("content")).strip()
            idx0 = 1
        if tools:
            t_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            s = _TOOLS_PREAMBLE.format(tools_lines=t_lines)
            if sys_txt:
                s = s + "\n\n" + sys_txt
            out.append(f"<|im_start|>system\n{s}<|im_end|>\n")
        elif sys_txt:
            out.append(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")

        for msg in messages[idx0:]:
            role = msg.get("role", "user")
            content = self._text(msg.get("content")).strip()
            if role == "user":
                out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                rc = (msg.get("reasoning_content") or "").strip()
                if rc:
                    out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}")
                else:
                    out.append(f"<|im_start|>assistant\n{content}")
                tcs = msg.get("tool_calls") or []
                for tc in tcs:
                    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"input": args}
                    out.append(f"\n<tool_call>\n<function={name}>\n")
                    if isinstance(args, dict):
                        for k, v in args.items():
                            vs = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                            out.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
                    out.append("</function>\n</tool_call>")
                out.append("<|im_end|>\n")
            elif role == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")

        out.append("<|im_start|>assistant\n")
        if enable_thinking:
            out.append("<think>\n")
        else:
            out.append("<think>\n\n</think>\n\n")
        return "".join(out)

    def encode_messages(self, messages, tools=None, enable_thinking=True):
        prompt = self.render_prompt(messages, tools=tools, enable_thinking=enable_thinking)
        return list(self.tok.encode(prompt, add_special_tokens=False).ids)

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)


class Q35Model:
    """ctypes wrapper + ContinuousBatchScheduler over build_q35/q35.dll (or libq35.so)."""

    def __init__(self, opts, eos_ids=(248046, 248044)):
        dll = os.path.abspath(opts.get("q35_dll") or default_q35_lib())
        if not os.path.exists(dll):
            raise RuntimeError(f"q35 shared library not found: {dll} (build with build_q35.bat / build_q35.sh)")
        model_path = os.path.abspath(opts["model"])
        if not os.path.exists(model_path):
            raise RuntimeError(f"q35 model not found: {model_path!r}")

        self.lib = L = ctypes.CDLL(dll)
        L.q35_version.restype = ctypes.c_int
        L.q35_last_error.restype = ctypes.c_char_p
        L.q35_create.restype = ctypes.c_void_p
        L.q35_create.argtypes = [ctypes.c_char_p]
        L.q35_destroy.argtypes = [ctypes.c_void_p]
        L.q35_backend.restype = ctypes.c_int
        L.q35_backend.argtypes = [ctypes.c_void_p]
        L.q35_max_ctx.restype = ctypes.c_int
        L.q35_max_ctx.argtypes = [ctypes.c_void_p]
        L.q35_max_slots.restype = ctypes.c_int
        L.q35_max_slots.argtypes = [ctypes.c_void_p]
        L.q35_num_loras.restype = ctypes.c_int
        L.q35_num_loras.argtypes = [ctypes.c_void_p]
        L.q35_set_lora_scale.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        L.q35_get_lora_scale.restype = ctypes.c_float
        L.q35_get_lora_scale.argtypes = [ctypes.c_void_p, ctypes.c_int]

        kv = {
            "model": model_path,
            "ctx": int(opts.get("ctx", 8192)),
            "max_slots": max(1, min(64, int(opts.get("max_slots", 4)))),
            "gpu": int(opts.get("gpu", 0)),
            "kv_q8": int(opts.get("kv_q8", 1)),
            "pf_chunk": int(opts.get("pf_chunk", 256)),
            "temperature": float(opts.get("temperature", 0.6)),
            "top_p": float(opts.get("top_p", 0.95)),
            "top_k": int(opts.get("top_k", 20)),
            "eos_ids": ",".join(str(int(x)) for x in eos_ids),
            "verbose": int(opts.get("verbose", 1)),
        }
        if opts.get("gdn_interleaved") is not None:
            kv["gdn_interleaved"] = int(opts["gdn_interleaved"])
        for idx in (0, 1):
            lp = opts.get(f"lora{idx}") or (opts.get("lora") if idx == 0 else "")
            if lp:
                kv[f"lora{idx}"] = os.path.abspath(lp)
                kv[f"lora{idx}_scale"] = float(opts.get(f"lora{idx}_scale", 1.0))

        kv_text = "\n".join(f"{k}={val}" for k, val in kv.items()).encode("utf-8")
        self.h = L.q35_create(kv_text)
        if not self.h:
            err = (L.q35_last_error() or b"q35_create failed").decode("utf-8", "replace")
            raise RuntimeError(f"q35_create failed: {err}")

        self.backend_kind = "exl3" if int(L.q35_backend(self.h)) == 1 else "gguf"
        self.ctx = int(L.q35_max_ctx(self.h))
        self.max_slots = int(L.q35_max_slots(self.h))
        self.n_loras = int(L.q35_num_loras(self.h))
        self.temperature = float(opts.get("temperature", 0.6))
        self.top_p = float(opts.get("top_p", 0.95))
        self.top_k = int(opts.get("top_k", 20))
        self.thinking = bool(opts.get("thinking", True))
        self.lora_scales = [float(L.q35_get_lora_scale(self.h, 0)), float(L.q35_get_lora_scale(self.h, 1))]
        self.values = dict(opts)
        self.loaded_s = 0.0
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "reused_tokens": 0}

        self.adapter = bsched.Q35BatchAdapter(self.lib, self.h, eos_ids=eos_ids, lock=self.lock)
        self.scheduler = bsched.ContinuousBatchScheduler(
            self.adapter, pf_chunk=int(opts.get("pf_chunk", 256)), max_batch=self.max_slots
        )
        self.scheduler.start()

    def set_live(self, temperature=None, top_p=None, top_k=None, thinking=None, lora0_scale=None, lora1_scale=None):
        with self.lock:
            if temperature is not None:
                self.temperature = max(0.0, float(temperature))
            if top_p is not None:
                self.top_p = max(0.01, min(1.0, float(top_p)))
            if top_k is not None:
                self.top_k = max(0, int(top_k))
            if thinking is not None:
                self.thinking = bool(thinking)
            if lora0_scale is not None:
                self.lora_scales[0] = float(lora0_scale)
                self.lib.q35_set_lora_scale(self.h, 0, self.lora_scales[0])
            if lora1_scale is not None:
                self.lora_scales[1] = float(lora1_scale)
                self.lib.q35_set_lora_scale(self.h, 1, self.lora_scales[1])
            self.values.update(
                q35_temperature=self.temperature,
                q35_top_p=self.top_p,
                q35_top_k=self.top_k,
                q35_thinking=self.thinking,
                lora0_scale=self.lora_scales[0],
                lora1_scale=self.lora_scales[1],
            )

    def record(self, rec):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += rec["prompt_tokens"]
            self.totals["reused_tokens"] += rec.get("reused_tokens", 0)
            self.totals["completion_tokens"] += rec["completion_tokens"]

    def status_dict(self):
        with self.state_lock:
            last = dict(self.history[-1]) if self.history else None
            totals = dict(self.totals)
        return {
            "engine": "ready",
            "model": MODEL_ID,
            "backend": f"q35-{self.backend_kind}",
            "ctx": self.ctx,
            "max_slots": self.max_slots,
            "n_loras": self.n_loras,
            "lora0_scale": self.lora_scales[0],
            "lora1_scale": self.lora_scales[1],
            "loaded_s": round(self.loaded_s, 2),
            "q35_temperature": self.temperature,
            "q35_top_p": self.top_p,
            "q35_top_k": self.top_k,
            "q35_thinking": self.thinking,
            "batch": self.scheduler.stats(),
            "last": last,
            "totals": totals,
            "engine_features": {
                "continuous_batching": self.max_slots > 1,
                "shared_prefix_fork": True,
                "multi_lora": True,
                "responses_api": True,
            },
        }

    def stats_dict(self):
        with self.state_lock:
            hist = list(self.history)
            tot = dict(self.totals)
        return {
            "model": MODEL_ID,
            "backend": f"q35-{self.backend_kind}",
            "requests": hist,
            "totals": tot,
            "batch": self.scheduler.stats(),
        }

    def close(self):
        if self.scheduler:
            self.scheduler.stop()
        if getattr(self, "h", None):
            self.lib.q35_destroy(self.h)
            self.h = None


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(model, chat, port, defaults, model_id=None, api_key=None):
    hosts = cfg.allowed_hosts(defaults)
    rstore = rapi.Store()
    mid = model_id or MODEL_ID
    default_max_tokens = int(defaults.get("max_tokens", 8192))

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json", extra_headers=None):
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj, extra_headers=None):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), extra_headers=extra_headers)

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ}})

        def _body(self):
            return read_body(self)

        def _guard(self):
            bad = local_request_ok(self, port, hosts)
            if bad:
                self._err(403, bad, "forbidden")
                return False
            if api_key:
                p = urlparse(self.path).path
                if p != "/health" and extract_api_key(self) != api_key:
                    self._err(401, "invalid or missing API key", "authentication_error")
                    return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            p = urlparse(self.path).path
            if p == "/health":
                return self._json(200, {"status": "ok", "model": mid, "backend": f"q35-{model.backend_kind}", "max_slots": model.max_slots})
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": mid,
                        "object": "model",
                        "owned_by": "whizzfer",
                        "context_window": model.ctx,
                        "max_slots": model.max_slots,
                    }],
                })
            if p == "/api/status":
                return self._json(200, model.status_dict())
            if p == "/api/settings":
                return self._json(200, {"values": model.values, "live": LIVE_KEYS})
            if p == "/api/stats":
                return self._json(200, model.stats_dict())
            if p.startswith("/v1/responses/"):
                rid = p[len("/v1/responses/"):].strip("/")
                try:
                    return self._json(200, rstore.get(rid)[0])
                except rapi.NotFound as e:
                    return self._err(404, str(e), "not_found")
            self._err(404, "not found", "not_found")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = json.loads(self._body() or b"{}")
            except ValueError:
                return self._err(400, "invalid JSON")
            p = urlparse(self.path).path.rstrip("/")
            if p == "/api/settings":
                model.set_live(
                    temperature=body.get("q35_temperature", body.get("temperature")),
                    top_p=body.get("q35_top_p", body.get("top_p")),
                    top_k=body.get("q35_top_k", body.get("top_k")),
                    thinking=body.get("q35_thinking", body.get("enable_thinking")),
                    lora0_scale=body.get("lora0_scale", body.get("lora_scale")),
                    lora1_scale=body.get("lora1_scale"),
                )
                return self._json(200, {"ok": True, "status": model.status_dict(), "values": model.values})
            if p == "/v1/chat/completions":
                return self._generate(body, resp=None)
            if p == "/v1/responses":
                try:
                    resp = rapi.Request(body, rstore, default_max_tokens, backend="qwen")
                except rapi.BadRequest as e:
                    return self._err(400, str(e))
                except rapi.NotFound as e:
                    return self._err(404, str(e), "not_found")
                return self._generate(resp.chat, resp=resp)
            self._err(404, "not found", "not_found")

        def _generate(self, body, resp=None):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._err(400, "messages must be a non-empty list")
            kw_tpl = body.get("chat_template_kwargs") or {}
            thinking = kw_tpl.get("enable_thinking")
            if thinking is None:
                thinking = body.get("enable_thinking", model.thinking)
            thinking = bool(thinking)

            try:
                ids = chat.encode_messages(msgs, tools=body.get("tools"), enable_thinking=thinking)
            except Exception as e:
                return self._err(400, f"tokenization failed: {e}")

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or default_max_tokens)
            avail = model.ctx - len(ids) - 1
            if avail <= 0:
                return self._err(400, f"prompt ({len(ids)} tokens) exceeds context ({model.ctx})")
            max_tokens = min(max_tokens, avail)

            temp = float(body["temperature"]) if body.get("temperature") is not None else model.temperature
            top_p = float(body["top_p"]) if body.get("top_p") is not None else model.top_p
            top_k = int(body["top_k"]) if body.get("top_k") is not None else model.top_k
            seed = (int(body["seed"]) & 0xFFFFFFFF) if body.get("seed") is not None else (random.getrandbits(32) if temp > 0 else 42)
            stream = bool(body.get("stream"))

            return batch_http.serve_batched_generation(
                self,
                model.scheduler,
                chat.decode,
                ids,
                max_tokens,
                chat.eos_ids,
                fmt="qwen",
                model_id=mid,
                stream=stream,
                body=body,
                want_spans=False,
                resp=resp,
                rstore=rstore,
                thinking=thinking,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                record_fn=model.record,
            )

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="Whizzfer q35 OpenAI & Responses server (Qwen3.5-9B / Ajax-9B GGUF & EXL3 + Multi-LoRA)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--lib", default=None, help="Path to q35.dll / libq35.so")
    ap.add_argument("--model", required=True, help="GGUF file (Option A) OR EXL3 model folder (Option B)")
    ap.add_argument("--tokenizer", default="", help="Tokenizer folder or tokenizer.json (defaults to model dir)")
    ap.add_argument("--lora0", "--lora", dest="lora0", default="", help="First LoRA (.gguf or .bin, e.g. ajax-adapter)")
    ap.add_argument("--lora0-scale", "--lora-scale", dest="lora0_scale", type=float, default=1.0)
    ap.add_argument("--lora1", default="", help="Second composable LoRA (.bin or .gguf, e.g. S2S-OPSD LoRA)")
    ap.add_argument("--lora1-scale", type=float, default=1.0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-slots", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--kv-q8", type=int, default=1)
    ap.add_argument("--pf-chunk", type=int, default=256)
    ap.add_argument("--gdn-interleaved", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--api-key", default=os.environ.get("WHIZZFER_API_KEY", ""))
    ap.add_argument("--allowed-hosts", default="")
    args = ap.parse_args()

    MODEL_ID = args.model_id
    tok_dir = args.tokenizer or (args.model if os.path.isdir(args.model) else os.path.dirname(os.path.abspath(args.model)))
    allowed = args.allowed_hosts or ("*" if args.host not in ("127.0.0.1", "localhost", "::1") else "")
    opts = {
        "q35_dll": args.lib or default_q35_lib(),
        "model": args.model,
        "lora0": args.lora0,
        "lora0_scale": args.lora0_scale,
        "lora1": args.lora1,
        "lora1_scale": args.lora1_scale,
        "ctx": args.ctx,
        "max_slots": args.max_slots,
        "gpu": args.gpu,
        "kv_q8": args.kv_q8,
        "pf_chunk": args.pf_chunk,
        "gdn_interleaved": args.gdn_interleaved,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "thinking": not args.no_thinking,
        "allowed_hosts": allowed,
    }

    t0 = time.time()
    try:
        chat = Q35Chat(tok_dir)
        m = Q35Model(opts, eos_ids=chat.eos_ids)
    except Exception as e:
        print("q35 error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    m.loaded_s = time.time() - t0
    srv = Server((args.host, args.port), make_handler(m, chat, args.port, opts, model_id=MODEL_ID, api_key=args.api_key or None))
    print(
        f"[whizzfer q35-{m.backend_kind}] Serving {MODEL_ID} on http://{args.host}:{args.port}/v1 "
        f"(/v1/chat/completions + /v1/responses) | slots={m.max_slots} ctx={m.ctx} loras={m.n_loras} | loaded in {m.loaded_s:.1f}s",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        m.close()


if __name__ == "__main__":
    main()
