#!/usr/bin/env python3
"""Cross-platform (Linux & Windows) OpenAI-compatible HTTP server for Whizzfer mg2
(Muse Glimmer 1.5 EXL3 + DFlash-2 + Fused LoRA + Continuous Batching).

Supports:
  - Concurrent continuous batching (B = 1..64 via --max-slots) with auto DFlash-2 speculation at B == 1
    and shared-prefix GPU KV fork across requests!
  - POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls, x_spans)
  - POST /v1/responses         (OpenAI Responses API: reasoning, message, function_call, JSON mode, previous_response_id)
  - GET  /v1/responses/<id>
  - GET  /v1/models, GET /health, GET /api/status, GET /api/stats, GET/POST /api/settings, POST /api/mode

Linux / A100 example:
  ./build_mg2.sh
  python3 server/serve_mg2.py \
      --model /models/ember-glimmer-1.5-30b \
      --draft /models/mg-assistant-exl3-2.8bpw \
      --ctx 65536 --max-slots 16 --kv tq3 \
      --host 0.0.0.0 --port 8094 --allowed-hosts "*"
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
import chat_parse as cparse  # noqa: E402
import responses_api as rapi  # noqa: E402
import settings as cfg  # noqa: E402
from httpguard import extract_api_key, local_request_ok, read_body  # noqa: E402
from serve_mg import MGChat, MG_DRAFT_MODES, LIVE_KEYS  # noqa: E402

_WIN = os.name == "nt"
MODEL_ID = "muse-glimmer-1.5-30b-exl3"


def default_mg2_lib():
    return os.path.join(_ROOT, "build_mg2", "mg2.dll" if _WIN else "libmg2.so")


class MG2Model:
    """ctypes wrapper + ContinuousBatchScheduler over build_mg2/libmg2.so (or mg2.dll)."""

    def __init__(self, opts, eos_ids=(200001, 200008)):
        dll = os.path.abspath(opts.get("mg2_dll") or default_mg2_lib())
        if not os.path.exists(dll):
            raise RuntimeError(f"mg2 shared library not found: {dll} (build it with build_mg2.sh / build_mg2.bat)")
        model_dir = os.path.abspath(opts["model"])
        if not model_dir or not os.path.isdir(model_dir):
            raise RuntimeError(f"mg2 model folder not found: {model_dir!r}")

        self.lib = L = ctypes.CDLL(dll)
        L.mg_version.restype = ctypes.c_int
        L.mg_last_error.restype = ctypes.c_char_p
        L.mg_create.restype = ctypes.c_void_p
        L.mg_create.argtypes = [ctypes.c_char_p]
        L.mg_destroy.argtypes = [ctypes.c_void_p]
        L.mg_max_ctx.restype = ctypes.c_int
        L.mg_max_ctx.argtypes = [ctypes.c_void_p]
        L.mg_max_slots.restype = ctypes.c_int
        L.mg_max_slots.argtypes = [ctypes.c_void_p]
        L.mg_has_dflash.restype = ctypes.c_int
        L.mg_has_dflash.argtypes = [ctypes.c_void_p]
        L.mg_set_draft.argtypes = [ctypes.c_void_p, ctypes.c_int]

        kv = {
            "model": model_dir,
            "ctx": int(opts.get("ctx", 32768)),
            "max_slots": max(1, min(64, int(opts.get("max_slots", 16)))),
            "kv": str(opts.get("kv", "tq3")),
            "swa_q8": int(opts.get("swa_q8", 1)),
            "tree_width": int(opts.get("tree", 16)),
            "pf_chunk": int(opts.get("pf_chunk", 256)),
            "max_drafts": int(opts.get("max_drafts", 15)),
            "temperature": float(opts.get("temperature", 1.0)),
            "top_p": float(opts.get("top_p", 0.95)),
            "top_k": int(opts.get("top_k", 64)),
            "eos_ids": ",".join(str(int(x)) for x in eos_ids),
            "use_1b_head": int(opts.get("use_1b_head", 1)),
            "verbose": int(opts.get("verbose", 1)),
        }
        draft_dir = opts.get("draft") or ""
        if draft_dir and opts.get("dflash", True):
            kv["draft"] = os.path.abspath(draft_dir)
            kv["dflash"] = 1
        else:
            kv["dflash"] = 0
        lora_path = opts.get("lora") or ""
        lora_scale = float(opts.get("lora_scale", 1.0))
        if lora_path and lora_scale != 0.0:
            kv["lora"] = os.path.abspath(lora_path)
            kv["lora_scale"] = lora_scale

        kv_text = "\n".join(f"{k}={val}" for k, val in kv.items()).encode("utf-8")
        self.h = L.mg_create(kv_text)
        if not self.h:
            err = (L.mg_last_error() or b"mg_create failed").decode("utf-8", "replace")
            raise RuntimeError(f"mg_create failed: {err}")

        self.ctx = int(L.mg_max_ctx(self.h))
        self.max_slots = int(L.mg_max_slots(self.h))
        self.has_dflash = bool(L.mg_has_dflash(self.h))
        self.max_drafts = int(opts.get("max_drafts", 15)) if self.has_dflash else 0
        self.effort = opts.get("effort") or "medium"
        self.temperature = float(opts.get("temperature", 1.0))
        self.top_p = float(opts.get("top_p", 0.95))
        self.top_k = int(opts.get("top_k", 64))
        self.kv_mode = str(opts.get("kv", "tq3"))
        self.swa_q8 = int(opts.get("swa_q8", 1))
        self.mode = self._mode_of()
        self.values = dict(opts)
        self.loaded_s = 0.0
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.history = collections.deque(maxlen=200)
        self.totals = {
            "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "reused_tokens": 0, "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0,
        }

        self.adapter = bsched.MG2BatchAdapter(self.lib, self.h, eos_ids=eos_ids, lock=self.lock)
        self.scheduler = bsched.ContinuousBatchScheduler(
            self.adapter, pf_chunk=int(opts.get("pf_chunk", 256)), max_batch=self.max_slots
        )
        self.scheduler.start()

    def _mode_of(self):
        for name, m in MG_DRAFT_MODES.items():
            if self.max_drafts == m["mg_max_drafts"]:
                return name
        return None

    def set_live(self, max_drafts=None, effort=None, temperature=None, top_p=None, top_k=None):
        with self.lock:
            if max_drafts is not None:
                self.max_drafts = max(0, min(15, int(max_drafts))) if self.has_dflash else 0
                self.lib.mg_set_draft(self.h, self.max_drafts)
            if effort is not None:
                e = cparse.normalize_mg_effort(effort)
                if e:
                    self.effort = e
            if temperature is not None:
                self.temperature = max(0.0, float(temperature))
            if top_p is not None:
                self.top_p = max(0.01, min(1.0, float(top_p)))
            if top_k is not None:
                self.top_k = max(0, int(top_k))
            self.mode = self._mode_of()
            self.values.update(
                mg_max_drafts=self.max_drafts,
                mg_effort=self.effort,
                mg_temperature=self.temperature,
                mg_top_p=self.top_p,
                mg_top_k=self.top_k,
            )

    def record(self, rec):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += rec["prompt_tokens"]
            self.totals["reused_tokens"] += rec.get("reused_tokens", 0)
            self.totals["completion_tokens"] += rec["completion_tokens"]
            dr = rec.get("drafting") or {}
            self.totals["draft_proposed"] += dr.get("proposed", 0)
            self.totals["draft_accepted"] += dr.get("accepted", 0)
            self.totals["verify_passes"] += dr.get("passes", 0)

    def status_dict(self):
        with self.state_lock:
            last = dict(self.history[-1]) if self.history else None
            totals = dict(self.totals)
        return {
            "engine": "ready",
            "model": MODEL_ID,
            "backend": "mg2",
            "ctx": self.ctx,
            "max_slots": self.max_slots,
            "kv": self.kv_mode,
            "swa_q8": self.swa_q8,
            "loaded_s": round(self.loaded_s, 2),
            "mtp": self.has_dflash,
            "dflash": self.has_dflash,
            "spec": self.max_drafts,
            "mode": self.mode or "custom",
            "drafts": self.max_drafts,
            "mg_effort": self.effort,
            "mg_temperature": self.temperature,
            "mg_top_p": self.top_p,
            "mg_top_k": self.top_k,
            "batch": self.scheduler.stats(),
            "last": last,
            "totals": totals,
            "engine_features": {
                "continuous_batching": self.max_slots > 1,
                "shared_prefix_fork": True,
                "dflash2": self.has_dflash,
                "responses_api": True,
            },
        }

    def stats_dict(self):
        with self.state_lock:
            hist = list(self.history)
            tot = dict(self.totals)
        return {
            "model": MODEL_ID,
            "backend": "mg2",
            "requests": hist,
            "totals": tot,
            "batch": self.scheduler.stats(),
        }

    def close(self):
        if self.scheduler:
            self.scheduler.stop()
        if getattr(self, "h", None):
            self.lib.mg_destroy(self.h)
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
    default_max_tokens = int(defaults.get("max_tokens", 16384))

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
                return self._json(200, {"status": "ok", "model": mid, "backend": "mg2", "max_slots": model.max_slots})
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
            if p in ("/api/settings", "/api/mode"):
                mode = body.get("mode")
                if mode is not None:
                    if mode not in MG_DRAFT_MODES:
                        return self._err(400, f"unknown mode {mode!r}")
                    model.set_live(max_drafts=MG_DRAFT_MODES[mode]["mg_max_drafts"])
                else:
                    model.set_live(
                        max_drafts=body.get("mg_max_drafts", body.get("drafts")),
                        effort=body.get("mg_effort"),
                        temperature=body.get("mg_temperature"),
                        top_p=body.get("mg_top_p"),
                        top_k=body.get("mg_top_k"),
                    )
                return self._json(200, {"ok": True, "status": model.status_dict(), "values": model.values})
            if p == "/v1/chat/completions":
                return self._generate(body, resp=None)
            if p == "/v1/responses":
                try:
                    resp = rapi.Request(body, rstore, default_max_tokens, backend="mg2")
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
            reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
            raw_eff = (
                body.get("reasoning_effort")
                or reasoning_obj.get("effort")
                or kw_tpl.get("reasoning_effort")
                or kw_tpl.get("reasoning_strength")
                or model.effort
                or "medium"
            )
            effort = cparse.normalize_mg_effort(raw_eff, enable_thinking=kw_tpl.get("enable_thinking")) or "medium"
            cur_date = kw_tpl.get("current_date")
            try:
                ids = chat.encode_messages(
                    msgs,
                    effort=effort,
                    tools=body.get("tools"),
                    response_format=body.get("response_format"),
                    current_date=cur_date,
                )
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
            if body.get("seed") is not None:
                seed = int(body["seed"]) & 0xFFFFFFFF
            else:
                seed = random.getrandbits(32) if temp > 0 else 42

            stream = bool(body.get("stream"))
            want_spans = stream and bool(body.get("x_spans"))

            return batch_http.serve_batched_generation(
                self,
                model.scheduler,
                chat.decode,
                ids,
                max_tokens,
                chat.eos_ids,
                fmt="mg",
                model_id=mid,
                stream=stream,
                body=body,
                want_spans=want_spans,
                resp=resp,
                rstore=rstore,
                thinking=False,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                record_fn=model.record,
            )

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="Whizzfer mg2 OpenAI & Responses server (Linux & Windows)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1; use 0.0.0.0 for remote)")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--lib", default=None, help="Path to libmg2.so / mg2.dll")
    ap.add_argument("--model", required=True, help="EXL3 model directory (with tokenizer.json & chat_template.jinja)")
    ap.add_argument("--draft", default="", help="Optional EXL3 DFlash-2 assistant directory")
    ap.add_argument("--no-dflash", action="store_true", help="Disable DFlash-2 drafter")
    ap.add_argument("--lora", default="", help="Optional fused LoRA .bin file")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--max-slots", type=int, default=16, help="Concurrent continuous-batching slots (1..64)")
    ap.add_argument("--kv", default="tq3", choices=["tq3", "q4", "fp16"])
    ap.add_argument("--swa-q8", type=int, default=1)
    ap.add_argument("--tree", type=int, default=16)
    ap.add_argument("--pf-chunk", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--api-key", default=os.environ.get("WHIZZFER_API_KEY", ""), help="Optional API key auth")
    ap.add_argument("--allowed-hosts", default="", help="Extra allowed Host headers (comma-separated, or '*')")
    args = ap.parse_args()

    MODEL_ID = args.model_id
    allowed = args.allowed_hosts or ("*" if args.host not in ("127.0.0.1", "localhost", "::1") else "")
    opts = {
        "mg2_dll": args.lib or default_mg2_lib(),
        "model": args.model,
        "draft": args.draft,
        "dflash": not args.no_dflash,
        "lora": args.lora,
        "lora_scale": args.lora_scale,
        "ctx": args.ctx,
        "max_slots": args.max_slots,
        "kv": args.kv,
        "swa_q8": args.swa_q8,
        "tree": args.tree,
        "pf_chunk": args.pf_chunk,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "allowed_hosts": allowed,
    }

    t0 = time.time()
    try:
        chat = MGChat(args.model)
        m = MG2Model(opts, eos_ids=chat.eos_ids)
    except Exception as e:
        print("mg2 error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    m.loaded_s = time.time() - t0
    srv = Server((args.host, args.port), make_handler(m, chat, args.port, opts, model_id=MODEL_ID, api_key=args.api_key or None))
    print(
        f"[whizzfer mg2] Serving {MODEL_ID} on http://{args.host}:{args.port}/v1 "
        f"(/v1/chat/completions + /v1/responses) | slots={m.max_slots} ctx={m.ctx} "
        f"kv={m.kv_mode}+swa8={m.swa_q8} dflash={m.has_dflash} | loaded in {m.loaded_s:.1f}s",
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
