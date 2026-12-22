"""Continuous batching runner over `mlx_lm.generate.BatchGenerator` for Whizzfer MLX.

Shares a single target-model weight read across all concurrently active requests
(`B = 2..32`), multiplying aggregate Apple Silicon throughput while single-request
traffic continues to use Whizzfer's zero-replay `mlx_spec` fast-path with zero overhead.

Also wraps `mlx_vlm` `LanguageModel` instances so `BatchGenerator` works seamlessly
on multimodal models (e.g. `Qwen3.5-9B-MLX-4bit`, `Qwen3.5-35B-A3B`) for text turns.
"""
from __future__ import annotations

import importlib
import queue
import threading
import time
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx

try:
    import mlx_spec as _mlx_spec
except ImportError:
    from server import mlx_spec as _mlx_spec


class _RawLogitsModelProxy:
    """Forwards attributes to an MLX model while unwrapping `LanguageModelOutput.logits`."""

    def __init__(self, model: Any):
        self._model = model

    def __call__(self, *args, **kwargs):
        out = self._model(*args, **kwargs)
        return out.logits if hasattr(out, "logits") else out

    def __getattr__(self, name: str):
        return getattr(self._model, name)


class ContinuousBatchRunner:
    """Thread-safe continuous batching engine backed by `mlx_lm.generate.BatchGenerator`."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        engine_lock: threading.Lock,
        *,
        completion_batch_size: int = 16,
        prefill_batch_size: int = 8,
        prefill_step_size: int = 1024,
        max_kv_size: Optional[int] = None,
    ):
        self._model = _RawLogitsModelProxy(model)
        self._tokenizer = tokenizer
        self._engine_lock = engine_lock
        self.completion_batch_size = max(2, int(completion_batch_size))
        self.prefill_batch_size = max(1, int(prefill_batch_size))
        self.prefill_step_size = max(128, int(prefill_step_size))
        self.max_kv_size = max_kv_size if (max_kv_size and max_kv_size > 0) else None
        self._eos_ids = sorted(_mlx_spec._eos_id_set(tokenizer))
        self._stop_tokens = [[tid] for tid in self._eos_ids] if self._eos_ids else None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: List[Dict[str, Any]] = []
        self._active_reqs: Dict[int, Dict[str, Any]] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self._total_batches = 0
        self._peak_batch_size = 0
        self._last_batch_size = 0

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._pending or self._active_reqs)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._pending) + len(self._active_reqs)

    def stats_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": len(self._pending) + len(self._active_reqs),
                "batches": self._total_batches,
                "peak_batch_size": self._peak_batch_size,
                "last_batch_size": self._last_batch_size,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._stop = True
            self._cond.notify_all()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def _ensure_worker_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop,
            name="whizzfer-mlx-batch",
            daemon=True,
        )
        self._thread.start()

    def stream_request(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        sampler: Optional[Any] = None,
        logits_processors: Optional[List[Any]] = None,
    ) -> Generator[Tuple[str, Optional[int], bool, Any], None, None]:
        """Submit a request into the shared continuous batch and stream `(piece, tok_id, False, info)`."""
        out_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        req = {
            "prompt_ids": [int(t) for t in prompt_ids],
            "max_tokens": max(1, int(max_tokens)),
            "sampler": sampler,
            "logits_processors": list(logits_processors or []),
            "queue": out_q,
            "cancelled": False,
        }
        with self._lock:
            self._pending.append(req)
            self._ensure_worker_started()
            self._cond.notify_all()

        detok = getattr(self._tokenizer, "detokenizer", None)
        # Note: each concurrent request needs its own detokenizer instance so tokens don't interleave!
        req_detok = None
        if detok is not None:
            try:
                req_detok = type(detok)(self._tokenizer._tokenizer) if hasattr(self._tokenizer, "_tokenizer") else None
            except Exception:
                req_detok = None
        if req_detok is not None and hasattr(req_detok, "reset"):
            req_detok.reset()

        try:
            while True:
                kind, payload = out_q.get()
                if kind == "tok":
                    tok_id, batch_sz = payload
                    if req_detok is not None:
                        req_detok.add_token(tok_id)
                        piece = req_detok.last_segment
                    elif hasattr(self._tokenizer, "decode"):
                        piece = self._tokenizer.decode([tok_id])
                    else:
                        piece = ""
                    yield piece, tok_id, False, {"batched": True, "batch_size": batch_sz}
                elif kind == "done":
                    if req_detok is not None and hasattr(req_detok, "finalize"):
                        req_detok.finalize()
                        if req_detok.last_segment:
                            yield req_detok.last_segment, None, False, {"batched": True}
                    return
                elif kind == "err":
                    raise payload
        finally:
            req["cancelled"] = True

    def _loop(self) -> None:
        gen_mod = importlib.import_module("mlx_lm.generate")
        BatchGenerator = gen_mod.BatchGenerator

        while True:
            with self._lock:
                while not self._pending and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop and not self._pending:
                    return

            # Acquire the shared MLX engine lock for the duration of the active batch wave
            with self._engine_lock:
                # Brief coalescing pause (4 ms) so simultaneous burst requests enter prefill together
                time.sleep(0.004)
                bg = None
                try:
                    try:
                        mx.clear_cache()
                    except Exception:
                        pass
                    bg = BatchGenerator(
                        self._model,
                        max_tokens=4096,
                        stop_tokens=self._stop_tokens,
                        completion_batch_size=self.completion_batch_size,
                        prefill_batch_size=self.prefill_batch_size,
                        prefill_step_size=self.prefill_step_size,
                        max_kv_size=self.max_kv_size,
                    )
                    active: Dict[int, Dict[str, Any]] = {}
                    in_flight_new: List[Dict[str, Any]] = []

                    while True:
                        # Drain any newly arrived requests into BatchGenerator
                        with self._lock:
                            in_flight_new = list(self._pending)
                            self._pending.clear()

                        if in_flight_new:
                            prompts = [r["prompt_ids"] for r in in_flight_new]
                            max_toks = [r["max_tokens"] for r in in_flight_new]
                            samplers = [r["sampler"] for r in in_flight_new]
                            lps = [r["logits_processors"] for r in in_flight_new]
                            uids = bg.insert(
                                prompts,
                                max_tokens=max_toks,
                                samplers=samplers,
                                logits_processors=lps,
                            )
                            with self._lock:
                                for uid, r in zip(uids, in_flight_new):
                                    active[uid] = r
                                    self._active_reqs[uid] = r
                                in_flight_new = []
                                cur_sz = len(active)
                                if cur_sz > self._peak_batch_size:
                                    self._peak_batch_size = cur_sz
                                self._last_batch_size = cur_sz

                        if not active:
                            break

                        # Drop any cancelled clients
                        cancelled_uids = [uid for uid, r in active.items() if r.get("cancelled")]
                        if cancelled_uids and hasattr(bg, "remove"):
                            try:
                                bg.remove(cancelled_uids)
                            except Exception:
                                pass
                            with self._lock:
                                for uid in cancelled_uids:
                                    active.pop(uid, None)
                                    self._active_reqs.pop(uid, None)
                            if not active:
                                break

                        _p_resps, g_resps = bg.next()
                        if g_resps:
                            batch_sz = len(g_resps)
                            with self._lock:
                                self._total_batches += 1
                                self._last_batch_size = batch_sz
                                if batch_sz > self._peak_batch_size:
                                    self._peak_batch_size = batch_sz

                            for resp in g_resps:
                                uid = resp.uid
                                req = active.get(uid)
                                if req is None:
                                    continue
                                if resp.finish_reason == "stop":
                                    # Don't emit EOS token as text; signal completion
                                    req["queue"].put(("done", None))
                                    active.pop(uid, None)
                                    with self._lock:
                                        self._active_reqs.pop(uid, None)
                                else:
                                    req["queue"].put(("tok", (int(resp.token), batch_sz)))
                                    if resp.finish_reason is not None:
                                        req["queue"].put(("done", None))
                                        active.pop(uid, None)
                                        with self._lock:
                                            self._active_reqs.pop(uid, None)
                except Exception as exc:
                    with self._lock:
                        failed = list(in_flight_new) + list(self._pending) + list(self._active_reqs.values())
                        in_flight_new = []
                        self._pending.clear()
                        self._active_reqs.clear()
                    for r in failed:
                        try:
                            r["queue"].put(("err", exc))
                        except Exception:
                            pass
                finally:
                    if bg is not None:
                        try:
                            bg.close()
                        except Exception:
                            pass
                    try:
                        mx.clear_cache()
                    except Exception:
                        pass
