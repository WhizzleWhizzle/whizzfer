#!/usr/bin/env python3
"""
Local OpenAI-compatible HTTP server for Whizzfer mg2 (build_mg2/mg2.dll) + fused S2S-OPSD FP16 LoRA!
Reuses server/serve_mg.py's official Muse Glimmer chat_template.jinja, tool-call parser (chat_parse.py),
and multi-turn KV prefix/checkpoint caching WITHOUT modifying server/serve_mg.py.
Binds strictly to 127.0.0.1 (WSL2 reaches it via tools/wsl_http_bridge.py over WSL interop — zero firewall rules!).
"""
import argparse
import ctypes
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WIN = os.name == "nt"
sys.path.insert(0, os.path.join(REPO, "server"))
import serve_mg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Whizzfer mg2 + S2S-OPSD LoRA OpenAI server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--model", default=r"F:\LLM\ember-glimmer-1.5-30b")
    ap.add_argument("--draft", default=r"F:\LLM\mg-assistant-exl3-2.8bpw")
    ap.add_argument("--lora", default=r"F:\LLM\lora_s2s_opsd_mg2.bin")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--max-slots", type=int, default=1)
    ap.add_argument("--kv", default="tq3", choices=["tq3", "q4", "fp16"])
    ap.add_argument("--swa-q8", type=int, default=1)
    ap.add_argument("--tree", type=int, default=16)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--model-id", default="muse-glimmer-1.5-30b-s2s-opsd")
    args = ap.parse_args()

    serve_mg.MODEL_ID = args.model_id

    # Patch ctypes.CDLL wrapper only for mg_create so mg2.dll receives our LoRA + TQ3 + SWA8 + tree options!
    orig_cdll = ctypes.CDLL

    class _MG2CDLLProxy:
        def __init__(self, real_lib):
            self._real = real_lib
            real_lib.mg_create.restype = ctypes.c_void_p
            real_lib.mg_create.argtypes = [ctypes.c_char_p]

            def _wrapped_create(kv_bytes):
                extra = [
                    f"kv={args.kv}",
                    f"swa_q8={args.swa_q8}",
                    f"tree_width={args.tree}",
                    "use_1b_head=1",
                ]
                if args.lora and args.lora_scale != 0.0:
                    extra.append(f"lora={args.lora}")
                    extra.append(f"lora_scale={args.lora_scale}")
                merged = kv_bytes.decode("utf-8") + "\n" + "\n".join(extra)
                return self._real.mg_create(merged.encode("utf-8"))

            self.mg_create = _wrapped_create

        def __getattr__(self, name):
            return getattr(self._real, name)

    def _patched_cdll(path, *a, **kw):
        lib = orig_cdll(path, *a, **kw)
        bn = os.path.basename(str(path)).lower()
        if bn in ("mg2.dll", "libmg2.so"):
            return _MG2CDLLProxy(lib)
        return lib

    serve_mg.ctypes.CDLL = _patched_cdll

    v = {
        "mg_dll": os.path.join(REPO, "build_mg2", "mg2.dll" if _WIN else "libmg2.so"),
        "mg_model": args.model,
        "mg_draft": args.draft,
        "mg_ctx": args.ctx,
        "mg_max_slots": args.max_slots,
        "mg_kv_fp4": 1 if args.kv == "tq3" else 0,
        "mg_dflash": 1,
        "mg_gpu0_layers": 52,
        "mg_pf_chunk": 256,
        "mg_max_drafts": 15,
        "mg_effort": args.effort,
        "mg_temperature": args.temperature,
        "mg_top_p": args.top_p,
        "mg_top_k": args.top_k,
        "max_tokens": 16384,
        "session_cache_gb": 6,
        "engine_port": args.port,
        "allowed_hosts": "*" if args.host not in ("127.0.0.1", "localhost", "::1") else "127.0.0.1,localhost",
    }

    t0 = time.time()
    chat = serve_mg.MGChat(args.model)
    m = serve_mg.MGModel(v, eos_ids=chat.eos_ids)
    m.loaded_s = time.time() - t0
    srv = serve_mg.Server((args.host, args.port), serve_mg.make_handler(m, chat, args.port, v))
    lora_tag = f"S2S-OPSD LoRA(scale={args.lora_scale})" if (args.lora and args.lora_scale != 0.0) else "Base(no-LoRA)"
    print(
        f"[mg2-server] Serving {args.model_id} ({lora_tag}) on http://{args.host}:{args.port}/v1 "
        f"| slots={m.max_slots} ctx={m.ctx} kv={args.kv}+swa8={args.swa_q8} effort={args.effort} "
        f"T={args.temperature} p={args.top_p} k={args.top_k} | loaded in {m.loaded_s:.1f}s",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
