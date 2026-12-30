#!/usr/bin/env python3
"""
Local WSL2 OpenAI streaming proxy for remote Colab A100 vLLM behind Cloudflare quick-tunnel.
- Forces stream=True upstream so Cloudflare's 100s idle timeout NEVER triggers on long 16K-token turns.
- Injects Muse Glimmer chat_template_kwargs={"reasoning_effort": ...} cleanly.
- Automatically parses Muse Glimmer recipient tags (to=self / to=user / <|message|> / <|eom|> / <|eot|>)
  via server/chat_parse.py if vLLM returns raw unparsed text, or passes through native reasoning_content.
- Retries transient 502/503/504/network blips automatically and exposes /stats for live throughput monitoring.
"""
import argparse
import json
import os
import select
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, "/mnt/d/Repos/modelator/server")
import chat_parse  # noqa: E402


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.peak_active = 0
        self.reqs = 0
        self.errs = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.t_start = time.time()

    def snap(self):
        with self.lock:
            dt = max(1e-3, time.time() - self.t_start)
            return {
                "active": self.active,
                "peak_active": self.peak_active,
                "reqs": self.reqs,
                "errs": self.errs,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_pct": round(100.0 * self.cached_tokens / max(1, self.prompt_tokens), 1),
                "completion_tokens": self.completion_tokens,
                "wall_sec": round(dt, 1),
                "agg_out_tps": round(self.completion_tokens / dt, 1),
            }


def _client_disconnected(sock) -> bool:
    if sock is None:
        return False
    try:
        r, _, _ = select.select([sock], [], [], 0)
        if r:
            peek = sock.recv(1, socket.MSG_PEEK)
            if not peek:
                return True
    except OSError:
        return True
    return False


def _stream_upstream(upstream_base: str, payload: dict, api_key: str, raw_mg_parse: bool,
                     timeout_s: float = 1200.0, client_sock=None):
    url = upstream_base.rstrip("/") + "/chat/completions"
    up_body = dict(payload)
    up_body["stream"] = True
    up_body["stream_options"] = {"include_usage": True}
    # Muse Glimmer 1.5 uses BOTH 200001 (<|end_of_text|>) and 200008 (<|eot|>) as EOS!
    stids = set(up_body.get("stop_token_ids") or [])
    stids.update((200001, 200008))
    up_body["stop_token_ids"] = sorted(stids)
    if raw_mg_parse:
        up_body["skip_special_tokens"] = False
    data = json.dumps(up_body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "modelator-a100-proxy/1.0",
    }

    last_err = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_content = []
                raw_reasoning = []
                tool_calls_map = {}
                finish_reason = "stop"
                usage = None
                resp_id = f"chatcmpl-{int(time.time()*1000)}"
                resp_model = payload.get("model", "muse-glimmer-1.5-30b-s2s-opsd")

                chunk_i = 0
                for raw_line in resp:
                    chunk_i += 1
                    if (chunk_i & 15) == 0 and _client_disconnected(client_sock):
                        resp.close()
                        return 499, {"error": {"message": "client disconnected", "type": "client_closed"}}
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_s = line[5:].strip()
                    if chunk_s == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk_s)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("id"):
                        resp_id = obj["id"]
                    if obj.get("model"):
                        resp_model = obj["model"]
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    if delta.get("content"):
                        raw_content.append(delta["content"])
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        raw_reasoning.append(rc)
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        cur = tool_calls_map.setdefault(
                            idx,
                            {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            cur["function"]["arguments"] += fn["arguments"]

                content_str = "".join(raw_content)
                reasoning_str = "".join(raw_reasoning)
                tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)] if tool_calls_map else None

                # If upstream returned raw Muse Glimmer channel tokens, parse with official chat_parse!
                if not reasoning_str and ("<|message|>" in content_str or content_str.lstrip().startswith("to=self")):
                    parser = chat_parse.ChatStreamParser(fmt="mg")
                    parser.feed(content_str)
                    parser.finish()
                    reasoning_str = "".join(parser.reasoning_parts)
                    content_str = "".join(parser.content_parts)
                    if parser.tool_calls and not tool_calls:
                        tool_calls = parser.tool_calls

                msg = {"role": "assistant", "content": content_str}
                if reasoning_str:
                    msg["reasoning_content"] = reasoning_str
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                out = {
                    "id": resp_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": resp_model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
                return 200, out
        except urllib.error.HTTPError as e:
            body_err = e.read().decode("utf-8", errors="replace")[:500]
            last_err = f"HTTP {e.code}: {body_err}"
            if e.code in (429, 500, 502, 503, 504, 524) and attempt < 4:
                time.sleep(min(15, 2 ** attempt))
                continue
            return e.code, {"error": {"message": last_err, "type": "upstream_http_error"}}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < 4:
                time.sleep(min(15, 2 ** attempt))
                continue
            return 502, {"error": {"message": last_err, "type": "upstream_conn_error"}}
    return 502, {"error": {"message": str(last_err), "type": "upstream_failed"}}


def make_handler(upstream: str, model_id: str, default_effort: str, api_key: str, raw_mg_parse: bool, stats: Stats):
    frozen_date = time.strftime("%Y-%m-%d")
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._send_json(200, {"status": "ok", "model": model_id, "upstream": upstream, **stats.snap()})
            if self.path.startswith("/stats"):
                return self._send_json(200, stats.snap())
            if self.path.startswith("/v1/models"):
                return self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "a100-vllm"}]},
                )
            return self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            clen = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}

            # Normalize Muse Glimmer messages & move reasoning_effort -> chat_template_kwargs
            effort = chat_parse.normalize_mg_effort(body.pop("reasoning_effort", None)) or default_effort
            ctk = dict(body.get("chat_template_kwargs") or {})
            ctk.setdefault("reasoning_effort", effort)
            ctk.setdefault("current_date", frozen_date)
            body["chat_template_kwargs"] = ctk
            body["model"] = model_id
            if "messages" in body:
                body["messages"] = chat_parse.normalize_mg_messages(body["messages"])

            with stats.lock:
                stats.active += 1
                stats.peak_active = max(stats.peak_active, stats.active)
            try:
                code, out = _stream_upstream(upstream, body, api_key, raw_mg_parse, client_sock=self.connection)
            finally:
                with stats.lock:
                    stats.active -= 1
                    stats.reqs += 1
                    if code != 200:
                        stats.errs += 1
                    else:
                        u = out.get("usage") or {}
                        stats.prompt_tokens += int(u.get("prompt_tokens") or 0)
                        stats.completion_tokens += int(u.get("completion_tokens") or 0)
                        ptd = u.get("prompt_tokens_details") or {}
                        stats.cached_tokens += int(ptd.get("cached_tokens") or 0)
            return self._send_json(code, out)

    return H


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--upstream", required=True, help="Remote vLLM /v1 base URL (e.g. https://xxx.trycloudflare.com/v1)")
    ap.add_argument("--model-id", default="muse-glimmer-1.5-30b-s2s-opsd")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--api-key", default="local-a100")
    ap.add_argument("--raw-mg-parse", action="store_true")
    ap.add_argument("--resolve-ip", default="", help="Optional IPv4 override for upstream host (bypasses local DNS cache)")
    args = ap.parse_args()

    if args.resolve_ip:
        up_host = urlparse(args.upstream).hostname
        orig_getaddrinfo = socket.getaddrinfo

        def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
            if host == up_host:
                return orig_getaddrinfo(args.resolve_ip, port, socket.AF_INET, type, proto, flags)
            return orig_getaddrinfo(host, port, family, type, proto, flags)

        socket.getaddrinfo = _patched_getaddrinfo
        print(f"[a100-proxy] DNS override: {up_host} -> {args.resolve_ip}", flush=True)

    stats = Stats()
    srv = Server(("127.0.0.1", args.port), make_handler(args.upstream, args.model_id, args.effort, args.api_key, args.raw_mg_parse, stats))
    print(f"[a100-proxy] Listening on http://127.0.0.1:{args.port}/v1 -> {args.upstream} (effort={args.effort}, raw_mg={args.raw_mg_parse})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
