#!/usr/bin/env python3
"""Programmatic Python Batch API and CLI offline batch runner for all 4 Whizzfer engines
(`mg2`, `mg`, `qwen4`, `m5`) on Linux and Windows.

Python usage:
    from server.whizzfer_batch import BatchEngine

    with BatchEngine.open(
        backend="mg2",
        model="/models/muse-glimmer-1.5-30b-exl3",
        draft="/models/mg-assistant-exl3",
        ctx=32768,
        max_slots=16,
    ) as eng:
        replies = eng.generate_chat_batch(
            [
                [{"role": "user", "content": "Explain CUDA warp divergence in 3 bullets."}],
                [{"role": "user", "content": "Explain FlashAttention tiling in 3 bullets."}],
            ],
            max_tokens=512,
            temperature=0.7,
        )
        for r in replies:
            print(r["index"], r["text"])

CLI usage:
    python server/whizzfer_batch.py --backend mg2 --model /path/to/model \
        --prompts-file prompts.jsonl --max-slots 16 --max-tokens 512 --out results.jsonl
"""
import argparse
import ctypes
import json
import os
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import batch_scheduler as bsched  # noqa: E402
import chat_parse as cparse  # noqa: E402

_WIN = os.name == "nt"


def default_lib_path(backend):
    """Cross-platform default shared library path for each Whizzfer engine."""
    mapping = {
        "mg2": ("build_mg2", "mg2.dll" if _WIN else "libmg2.so"),
        "mg": ("build_mg", "mg.dll" if _WIN else "libmg.so"),
        "qwen4": ("build", "whizzfer.dll" if _WIN else "libwhizzfer.so"),
        "m5": ("build_m5", "m5.dll" if _WIN else "libm5.so"),
    }
    if backend not in mapping:
        raise ValueError(f"unknown backend {backend!r} (expected one of {', '.join(mapping)})")
    sub, name = mapping[backend]
    return os.path.join(_ROOT, sub, name)


class BatchEngine:
    """High-level continuous-batching Python API over any Whizzfer backend (or custom EngineAdapter)."""

    def __init__(self, adapter, encode_text, decode_tokens, eos_ids, encode_chat=None,
                 fmt="mg", pf_chunk=512, close_fn=None):
        self.adapter = adapter
        self.encode_text = encode_text
        self.decode_tokens = decode_tokens
        self.encode_chat = encode_chat
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.fmt = "mg" if fmt == "mg2" else fmt
        self._close_fn = close_fn
        self.scheduler = bsched.ContinuousBatchScheduler(adapter, pf_chunk=pf_chunk)
        self.scheduler.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.scheduler is not None:
            self.scheduler.stop()
            self.scheduler = None
        if self._close_fn is not None:
            fn, self._close_fn = self._close_fn, None
            fn()

    def stats(self):
        return self.scheduler.stats() if self.scheduler else {}

    @classmethod
    def from_adapter(cls, adapter, encode_text, decode_tokens, eos_ids, encode_chat=None, fmt="mg", pf_chunk=512):
        return cls(
            adapter=adapter,
            encode_text=encode_text,
            decode_tokens=decode_tokens,
            eos_ids=eos_ids,
            encode_chat=encode_chat,
            fmt=fmt,
            pf_chunk=pf_chunk,
        )

    @classmethod
    def open(
        cls,
        backend,
        model,
        lib_path=None,
        draft="",
        ngram="",
        tokenizer="",
        ctx=32768,
        max_slots=8,
        pf_chunk=512,
        kv="tq3",
        swa_q8=1,
        lora="",
        lora_scale=1.0,
        kv_fp4=True,
        kv8=False,
        pool16=False,
        gpu0=0,
        gpu1=-1,
        split=40,
        threads=14,
        verbose=1,
        extra_kv=None,
    ):
        """Load a native Whizzfer engine library (`mg2`, `mg`, `qwen4`, or `m5`) and return a BatchEngine."""
        b = backend.lower()
        dll = os.path.abspath(lib_path or default_lib_path(b))
        if not os.path.exists(dll):
            raise FileNotFoundError(f"{b} shared library not found: {dll}")
        lib = ctypes.CDLL(dll)

        if b in ("mg2", "mg"):
            import serve_mg
            chat = serve_mg.MGChat(model)
            lib.mg_create.restype = ctypes.c_void_p
            lib.mg_create.argtypes = [ctypes.c_char_p]
            lib.mg_destroy.argtypes = [ctypes.c_void_p]
            lib.mg_last_error.restype = ctypes.c_char_p

            kv_map = {
                "model": os.path.abspath(model),
                "ctx": int(ctx),
                "max_slots": int(max_slots),
                "pf_chunk": min(512, int(pf_chunk)),
                "eos_ids": ",".join(str(x) for x in chat.eos_ids),
                "verbose": int(verbose),
            }
            if draft:
                kv_map["draft"] = os.path.abspath(draft)
                kv_map["dflash"] = 1
            else:
                kv_map["dflash"] = 0
            if b == "mg2":
                kv_map["kv"] = kv
                kv_map["swa_q8"] = int(swa_q8)
                if lora and lora_scale != 0.0:
                    kv_map["lora"] = os.path.abspath(lora)
                    kv_map["lora_scale"] = float(lora_scale)
            else:
                kv_map["kv_fp4"] = 1 if kv_fp4 else 0
            if extra_kv:
                kv_map.update(extra_kv)

            h = lib.mg_create("\n".join(f"{k}={v}" for k, v in kv_map.items()).encode("utf-8"))
            if not h:
                err = (lib.mg_last_error() or b"mg_create failed").decode("utf-8", "replace")
                raise RuntimeError(err)

            adapter = (bsched.MG2BatchAdapter if b == "mg2" else bsched.MGBatchAdapter)(
                lib, h, eos_ids=chat.eos_ids
            )
            return cls(
                adapter=adapter,
                encode_text=lambda s: list(chat.tok.encode(s, add_special_tokens=False).ids),
                decode_tokens=chat.decode,
                eos_ids=chat.eos_ids,
                encode_chat=lambda msgs, effort=None, tools=None: chat.encode_messages(
                    msgs, effort=effort or "medium", tools=tools
                ),
                fmt="mg",
                pf_chunk=pf_chunk,
                close_fn=lambda: lib.mg_destroy(h),
            )

        if b == "qwen4":
            import serve as serve_q4
            tok_dir = tokenizer or os.path.dirname(os.path.abspath(model))
            chat = serve_q4.Chat(tok_dir)
            lib.mdl_create_kv.restype = ctypes.c_void_p
            lib.mdl_create_kv.argtypes = [ctypes.c_char_p]
            lib.mdl_destroy.argtypes = [ctypes.c_void_p]
            lib.mdl_last_error.restype = ctypes.c_char_p
            kv_map = {
                "model": os.path.abspath(model),
                "ngram": os.path.abspath(ngram),
                "ctx": int(ctx),
                "max_slots": int(max_slots),
                "split": int(split),
                "gpu0": int(gpu0),
                "gpu1": int(gpu1),
                "graphs": 1,
                "prefill_chunk": int(pf_chunk),
                "kv8": 1 if kv8 else 0,
                "pool16": 1 if pool16 else 0,
                "mtp": 1,
            }
            if extra_kv:
                kv_map.update(extra_kv)
            h = lib.mdl_create_kv("\n".join(f"{k}={v}" for k, v in kv_map.items()).encode("utf-8"))
            if not h:
                err = (lib.mdl_last_error() or b"mdl_create_kv failed").decode("utf-8", "replace")
                raise RuntimeError(err)

            adapter = bsched.Qwen4BatchAdapter(lib, h, max_ctx=ctx, eos_ids=serve_q4.EOS)
            return cls(
                adapter=adapter,
                encode_text=lambda s: list(chat.tok.encode(s, add_special_tokens=False).ids),
                decode_tokens=lambda ids: chat.tok.decode(list(ids), skip_special_tokens=False),
                eos_ids=serve_q4.EOS,
                encode_chat=lambda msgs, effort=None, tools=None: chat.prompt_ids({
                    "messages": msgs,
                    "tools": tools,
                    **({"reasoning_effort": effort} if effort else {}),
                }),
                fmt="qwen4",
                pf_chunk=pf_chunk,
                close_fn=lambda: lib.mdl_destroy(h),
            )

        if b == "m5":
            import serve_m5
            chat = serve_m5.M5Chat(model)
            lib.m5_create.restype = ctypes.c_void_p
            lib.m5_create.argtypes = [ctypes.c_char_p]
            lib.m5_destroy.argtypes = [ctypes.c_void_p]
            lib.m5_last_error.restype = ctypes.c_char_p
            kv_map = {
                "model": os.path.abspath(model),
                "ctx": int(ctx),
                "max_slots": int(max_slots),
                "threads": int(threads),
                "eos_id": int(chat.eos_id),
                "verbose": int(verbose),
            }
            if extra_kv:
                kv_map.update(extra_kv)
            h = lib.m5_create("\n".join(f"{k}={v}" for k, v in kv_map.items()).encode("utf-8"))
            if not h:
                err = (lib.m5_last_error() or b"m5_create failed").decode("utf-8", "replace")
                raise RuntimeError(err)

            adapter = bsched.M5BatchAdapter(lib, h, eos_ids=(chat.eos_id,))
            return cls(
                adapter=adapter,
                encode_text=lambda s: list(chat.inner.encode(s, bos=False, eos=False)),
                decode_tokens=chat.decode,
                eos_ids=(chat.eos_id,),
                encode_chat=lambda msgs, effort=None, tools=None: chat.encode_messages(
                    msgs, effort=effort or "low", tools=tools
                ),
                fmt="m5",
                pf_chunk=pf_chunk,
                close_fn=lambda: lib.m5_destroy(h),
            )

        raise ValueError(f"unsupported backend {backend!r}")

    def _run_token_batches(self, prompt_id_lists, max_tokens=512, temperature=0.0, top_p=0.95, top_k=64,
                           seed=None, stop=None, tools=None, parse_chat=False, in_think_flags=None):
        handles = []
        for idx, pids in enumerate(prompt_id_lists):
            s = (seed + idx) if (seed is not None) else None
            h = self.scheduler.submit(
                pids,
                max_tokens=max_tokens,
                eos_ids=self.eos_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=s,
            )
            handles.append(h)

        results = [None] * len(handles)
        errors = []

        def _collect_one(i, h):
            try:
                out_ids = []
                in_think = bool(in_think_flags[i]) if in_think_flags else False
                parser = (
                    cparse.ChatStreamParser(self.fmt, in_think=in_think, tools=tools, stop=stop)
                    if parse_chat
                    else None
                )
                prev_dec = ""
                for tid, _, _ in h.iter_tokens():
                    out_ids.append(tid)
                    if parser is not None and (parser.stops or self.fmt == "mg"):
                        cur = self.decode_tokens(out_ids)
                        if len(cur) > len(prev_dec) and not cur.endswith("\ufffd"):
                            parser.feed(cur[len(prev_dec):])
                            prev_dec = cur
                            if parser.stopped or getattr(parser, "mg_eot", False):
                                h.cancel()
                                break
                st = h.stats or {}
                raw_text = self.decode_tokens(out_ids)
                if parser is not None:
                    if len(raw_text) > len(prev_dec):
                        parser.feed(raw_text[len(prev_dec):])
                    parser.finish()
                    text = parser.content
                    reasoning = parser.reasoning or None
                    tool_calls = list(parser.tool_calls)
                    finish_reason = parser.finish_reason(st.get("finish_reason", "stop"))
                else:
                    text = raw_text
                    reasoning = None
                    tool_calls = []
                    finish_reason = st.get("finish_reason", "stop")
                results[i] = {
                    "index": i,
                    "text": text,
                    "reasoning": reasoning,
                    "tool_calls": tool_calls,
                    "raw_text": raw_text,
                    "token_ids": out_ids,
                    "finish_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": len(h.prompt_ids),
                        "cached_tokens": st.get("cached_tokens", 0),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(h.prompt_ids) + len(out_ids),
                    },
                    "stats": st,
                }
            except Exception as exc:
                errors.append((i, exc))

        threads = [threading.Thread(target=_collect_one, args=(i, h)) for i, h in enumerate(handles)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            i, exc = errors[0]
            raise RuntimeError(f"batch item {i} failed: {exc}") from exc
        return results

    def generate_batch(self, prompts, max_tokens=512, temperature=0.0, top_p=0.95, top_k=64, seed=None, stop=None):
        """Generate completions concurrently for a list of raw string prompts (or pre-tokenized list[int])."""
        pid_lists = [
            list(p) if isinstance(p, (list, tuple)) else self.encode_text(str(p))
            for p in prompts
        ]
        return self._run_token_batches(
            pid_lists, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
            seed=seed, stop=stop, parse_chat=False,
        )

    def generate_chat_batch(self, conversations, max_tokens=512, effort=None, tools=None,
                            temperature=0.0, top_p=0.95, top_k=64, seed=None, stop=None):
        """Generate chat completions concurrently for a list of OpenAI `messages` lists."""
        if self.encode_chat is None:
            raise RuntimeError("this BatchEngine was created without a chat template encoder")
        pid_lists = []
        in_think_flags = []
        for msgs in conversations:
            ids = self.encode_chat(msgs, effort=effort, tools=tools)
            pid_lists.append(ids)
            if self.fmt == "qwen4":
                tail = self.decode_tokens(ids[-3:]) if len(ids) >= 3 else self.decode_tokens(ids)
                in_think_flags.append(tail.endswith("<think>"))
            else:
                in_think_flags.append(False)
        return self._run_token_batches(
            pid_lists, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
            seed=seed, stop=stop, tools=tools, parse_chat=True, in_think_flags=in_think_flags,
        )


def _load_prompts_file(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if path.endswith(".jsonl") or s.startswith("{"):
                obj = json.loads(s)
                items.append(obj)
            else:
                items.append({"prompt": s})
    return items


def main():
    ap = argparse.ArgumentParser(description="Whizzfer offline continuous-batching runner (Linux & Windows)")
    ap.add_argument("--backend", required=True, choices=["mg2", "mg", "qwen4", "m5"])
    ap.add_argument("--model", required=True, help="Model directory (mg2/mg/m5) or GGUF path (qwen4)")
    ap.add_argument("--lib", default=None, help="Path to engine shared library (.so / .dll)")
    ap.add_argument("--draft", default="", help="Optional DFlash-2 draft directory (mg2/mg)")
    ap.add_argument("--ngram", default="", help="Engram GGUF path (qwen4)")
    ap.add_argument("--tokenizer", default="", help="Tokenizer directory (qwen4)")
    ap.add_argument("--prompts-file", required=True, help="Text file (1 prompt/line) or JSONL ({prompt|messages})")
    ap.add_argument("--out", default="-", help="Output JSONL path (default stdout)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--kv", default="tq3", choices=["tq3", "q4", "fp16"])
    args = ap.parse_args()

    items = _load_prompts_file(args.prompts_file)
    if not items:
        print("no prompts found in", args.prompts_file, file=sys.stderr)
        sys.exit(1)

    t0 = time.perf_counter()
    with BatchEngine.open(
        backend=args.backend,
        model=args.model,
        lib_path=args.lib,
        draft=args.draft,
        ngram=args.ngram,
        tokenizer=args.tokenizer,
        ctx=args.ctx,
        max_slots=args.max_slots,
        kv=args.kv,
    ) as eng:
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        if all("messages" in it for it in items):
            res = eng.generate_chat_batch(
                [it["messages"] for it in items],
                max_tokens=args.max_tokens,
                effort=args.effort,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
            )
        else:
            prompts = [
                it["prompt"] if "prompt" in it else it["messages"][-1]["content"]
                for it in items
            ]
            res = eng.generate_batch(
                prompts,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
            )
        dt = time.perf_counter() - t1
        tot_out = sum(r["usage"]["completion_tokens"] for r in res)
        st = eng.stats()

    out_f = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    try:
        for r in res:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    finally:
        if out_f is not sys.stdout:
            out_f.close()

    print(
        f"[whizzfer-batch] backend={args.backend} n={len(res)} slots={args.max_slots} "
        f"peak_batch={st.get('peak_batch_size')} forks={st.get('fork_hits')} "
        f"cached_tok={st.get('cached_tokens_total')} out_tok={tot_out} "
        f"load={t_load:.1f}s run={dt:.2f}s ({tot_out / max(dt, 1e-9):.1f} tok/s)",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
