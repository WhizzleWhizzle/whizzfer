"""High-throughput inference fast paths and MoE SSD spill engine for Whizzfer Cluster.

Implements six production inference subsystems:
  1. ``ArraysCache`` Snapshot & Checkpoint Rollback (``snapshot_caches``,
     ``restore_caches``, ``can_rollback_caches``) enabling lossless speculative
     decoding on hybrid SSM/GDN models (``qwen3_5``, ``qwen3_5_moe``, ``kimi_k3``)
     alongside zero-copy ``KVCache``/``QuantizedKVCache`` offset rewind.
  2. Distributed Draft-on-Primary Speculative Decoding over TP
     (``distributed_speculative_generate``) with lockstep CPU-stream broadcasts,
     lossless greedy + rejection sampling, and automatic yield to
     ``BatchGenerator`` when concurrent requests arrive.
  3. DFlash-2 Block-Diffusion Runner (``DFlash2Runner``) supporting single-node
     and TP-distributed ``muse_glimmer`` with lightweight target hidden-state
     tap hooks and adaptive fallback.
  4. MTP Multi-Token Prediction Runner (``MTPRunner``, ``detect_mtp_support``)
     with a stateless logits-processor snapshot guard preventing stale
     ``prev_tokens`` / processor state corruption (``mlx-lm#1175``).
  5. Async ``send``/``recv`` Overlapping Chunked Prefill for PP
     (``async_chunked_prefill_pp``) eliminating the per-chunk ``all_gather``
     pipeline bubble while keeping chunks well below macOS's 5s Metal watchdog.
  6. SlotStream-Style Managed MoE SSD Spill Engine (``MoESlotPool``,
     ``check_dense_spill_guardrail``) with bounded GPU-wired LRU slot cache,
     frequency-weighted hot-expert pinning, safetensors byte-slice mmap loading,
     and router-lookahead background prefetching.
"""

from __future__ import annotations

import concurrent.futures
import copy
import inspect
import json
import math
import mmap
import os
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import (
    ArraysCache,
    ChunkedKVCache,
    ConcatenateKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    can_trim_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)
from mlx_lm.sample_utils import LogitsProcessor, Sampler, greedy_sampler

from .adapters import (
    _anchor_send_to_cache,
    _dist_recv,
    _dist_send,
    _get_embed_dtype,
    _get_hidden_size,
    _has_tied_embeddings,
    _resolve_inner_backbone,
)


# ===========================================================================
# 1. ArraysCache Snapshot & Checkpoint Rollback
# ===========================================================================


def _cow_handle(arr: Optional[mx.array]) -> Optional[mx.array]:
    """Create a zero-copy isolated ``mx.array`` handle.

    In MLX Python bindings, ``arr[i] = v`` and ``arr -= k`` rebind the Python
    ``mx.array`` wrapper in place. Slicing ``arr[...]`` produces a new wrapper
    sharing the same Metal buffer without copying data, isolating the snapshot
    from subsequent in-place rebinding on the live cache wrapper.
    """
    if arr is None:
        return None
    if isinstance(arr, mx.array):
        return arr[...]
    if isinstance(arr, tuple):
        return tuple(_cow_handle(x) for x in arr)
    if isinstance(arr, list):
        return [_cow_handle(x) for x in arr]
    return arr


@dataclass
class CacheSnapshot:
    """Lightweight checkpoint of a model's layer caches for speculative rollback."""

    entries: List[Dict[str, Any]]
    has_recurrent: bool = False
    has_non_trimmable: bool = False


def can_rollback_caches(caches: Sequence[Any]) -> bool:
    """Return True if all layer caches support either zero-copy trim or snapshot rollback."""
    for c in caches:
        if c is None:
            continue
        if isinstance(
            c,
            (
                KVCache,
                QuantizedKVCache,
                RotatingKVCache,
                ConcatenateKVCache,
                ChunkedKVCache,
                ArraysCache,
            ),
        ):
            continue
        if callable(getattr(c, "is_trimmable", None)) and c.is_trimmable():
            continue
        if hasattr(c, "state"):
            continue
        return False
    return True


def snapshot_caches(caches: Sequence[Any]) -> CacheSnapshot:
    """Capture a lightweight snapshot of layer caches before speculative verification.

    - For ``KVCache`` / ``QuantizedKVCache`` / ``ChunkedKVCache`` /
      ``ConcatenateKVCache``: records only ``offset`` (zero tensor allocation).
    - For ``RotatingKVCache``: records ``offset`` + ``_idx`` AND isolated COW
      handles of ``keys``/``values`` in case the verification batch wraps
      ``max_size``.
    - For ``ArraysCache`` (SSM / GatedDeltaNet): captures isolated COW handles
      of ``cache.cache`` elements, ``left_padding``, and ``lengths``.
    """
    entries: List[Dict[str, Any]] = []
    has_recurrent = False
    has_non_trimmable = False

    for c in caches:
        if c is None:
            entries.append({"kind": "none"})
        elif isinstance(c, ArraysCache) or (type(c).__name__ == "ArraysCache" and hasattr(c, "cache")):
            has_recurrent = True
            has_non_trimmable = True
            entries.append(
                {
                    "kind": "arrays_cache",
                    "cache": [_cow_handle(a) for a in c.cache],
                    "left_padding": _cow_handle(getattr(c, "left_padding", None)),
                    "lengths": _cow_handle(getattr(c, "lengths", None)),
                }
            )
        elif isinstance(c, RotatingKVCache):
            trimmable = bool(c.is_trimmable())
            if not trimmable:
                has_non_trimmable = True
            entries.append(
                {
                    "kind": "rotating_kv",
                    "offset": int(c.offset),
                    "_idx": int(c._idx),
                    "keep": int(c.keep),
                    "max_size": int(c.max_size),
                    "keys": _cow_handle(c.keys),
                    "values": _cow_handle(c.values),
                }
            )
        elif isinstance(c, (KVCache, QuantizedKVCache, ChunkedKVCache, ConcatenateKVCache)):
            entries.append(
                {
                    "kind": "kv_offset",
                    "offset": int(c.offset),
                }
            )
        elif callable(getattr(c, "is_trimmable", None)) and c.is_trimmable():
            entries.append(
                {
                    "kind": "trimmable_generic",
                    "offset": int(getattr(c, "offset", 0)),
                }
            )
        else:
            has_recurrent = True
            has_non_trimmable = True
            entries.append(
                {
                    "kind": "generic_state",
                    "state": _cow_handle(c.state),
                }
            )

    return CacheSnapshot(
        entries=entries,
        has_recurrent=has_recurrent,
        has_non_trimmable=has_non_trimmable,
    )


def restore_caches(
    caches: Sequence[Any],
    snapshot: CacheSnapshot,
    trim_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Roll back caches after speculative verification.

    Args:
        caches: Live list of per-layer caches.
        snapshot: Checkpoint captured before the speculative verification step.
        trim_tokens: If provided AND all caches are purely trimmable (no
            ``ArraysCache`` or wrapped ``RotatingKVCache``), performs fast
            in-place ``trim_prompt_cache(caches, trim_tokens)`` and returns
            ``needs_replay=False``. If ``trim_tokens`` is ``None`` or any
            non-trimmable/recurrent cache is present (or a ``RotatingKVCache``
            wrapped past ``max_size``), restores the exact pre-verify snapshot
            and returns ``needs_replay=True`` so callers replay the accepted
            prefix.
    """
    if len(caches) != len(snapshot.entries):
        raise ValueError(
            f"Cache length mismatch: live={len(caches)} vs snapshot={len(snapshot.entries)}"
        )

    # Fast path: zero-copy offset rewind when all caches are still trimmable
    if (
        trim_tokens is not None
        and not snapshot.has_recurrent
        and not snapshot.has_non_trimmable
        and can_trim_prompt_cache(list(caches))
    ):
        trimmed = trim_prompt_cache(list(caches), int(trim_tokens)) if trim_tokens > 0 else 0
        return {
            "mode": "trim",
            "trimmed": int(trimmed),
            "restored_layers": len(caches),
            "needs_replay": False,
        }

    # Full snapshot restoration (handles ArraysCache + wrapped RotatingKVCache + KVCache)
    restored = 0
    for c, entry in zip(caches, snapshot.entries):
        kind = entry["kind"]
        if kind == "none" or c is None:
            continue
        elif kind == "arrays_cache":
            c.cache = [_cow_handle(a) for a in entry["cache"]]
            if hasattr(c, "left_padding"):
                c.left_padding = _cow_handle(entry["left_padding"])
            if hasattr(c, "lengths"):
                c.lengths = _cow_handle(entry["lengths"])
            restored += 1
        elif kind == "rotating_kv":
            c.keys = _cow_handle(entry["keys"])
            c.values = _cow_handle(entry["values"])
            c.offset = entry["offset"]
            c.keep = entry["keep"]
            c.max_size = entry["max_size"]
            c._idx = entry["_idx"]
            restored += 1
        elif kind in ("kv_offset", "trimmable_generic"):
            cur_offset = int(getattr(c, "offset", 0))
            delta = cur_offset - int(entry["offset"])
            if delta > 0:
                c.trim(delta)
            elif delta < 0:
                c.offset = int(entry["offset"])
            restored += 1
        elif kind == "generic_state":
            c.state = _cow_handle(entry["state"])
            restored += 1

    return {
        "mode": "snapshot_restore",
        "trimmed": 0,
        "restored_layers": restored,
        "needs_replay": True,
    }


# ===========================================================================
# Stateless Logits-Processor Guard (fixes mlx-lm#1175 stale prev_tokens bug)
# ===========================================================================


class StatelessLogitsProcessorGuard:
    """Isolates stateful logits processors and token history during speculative drafting.

    Prevents ``mlx-lm#1175`` stale ``prev_tokens`` / mutated processor state
    corruption when draft steps generate tokens that are later rejected.
    """

    def __init__(self, processors: Optional[Sequence[LogitsProcessor]] = None):
        self._processors: List[LogitsProcessor] = list(processors or [])

    @staticmethod
    def _clone_processor(proc: LogitsProcessor) -> LogitsProcessor:
        try:
            return copy.deepcopy(proc)
        except Exception:
            # Pure closures / C callables that cannot be deep-copied are stateless
            # or hold immutable captured arrays.
            return proc

    def fork(self) -> List[LogitsProcessor]:
        """Return isolated processor clones safe for speculative draft calls."""
        return [self._clone_processor(p) for p in self._processors]

    def apply(
        self,
        tokens: Optional[mx.array],
        logits: mx.array,
        *,
        isolated: bool = False,
    ) -> mx.array:
        """Apply processors to ``logits`` without mutating caller's ``tokens`` or live state."""
        if not self._processors:
            return logits
        procs = self.fork() if isolated else self._processors
        safe_tokens = _cow_handle(tokens) if tokens is not None else mx.array([], dtype=mx.uint32)
        out = logits
        for proc in procs:
            out = proc(safe_tokens, out)
        return out

    def apply_verify_sequence(
        self,
        base_history: mx.array,
        verify_tokens: mx.array,
        logits: mx.array,
    ) -> Tuple[mx.array, Callable[[int], None]]:
        """Process a ``(K+1, V)`` verify batch on forked clones and commit only up to ``n_acc``.

        Prevents rejected verify positions from mutating live stateful logits
        processors (``mlx-lm#1175``).
        """
        if not self._processors:
            return logits, (lambda _n_acc: None)

        working = self.fork()
        snapshots_after: List[List[LogitsProcessor]] = []
        rows: List[mx.array] = []
        run_hist = _cow_handle(base_history)
        n_pos = int(logits.shape[0])

        for pos in range(n_pos):
            step_tok = verify_tokens[pos : pos + 1]
            run_hist = (
                mx.concatenate([run_hist, step_tok])
                if run_hist.size > 0
                else step_tok
            )
            row = logits[pos : pos + 1, :]
            for proc in working:
                row = proc(run_hist, row)
            rows.append(row)
            snapshots_after.append([self._clone_processor(p) for p in working])

        def _commit(accepted_index: int) -> None:
            idx = max(0, min(int(accepted_index), len(snapshots_after) - 1))
            self._processors = snapshots_after[idx]

        return mx.concatenate(rows, axis=0), _commit


# ===========================================================================
# 2. Distributed Draft-on-Primary Speculative Decoding over TP
# ===========================================================================


@dataclass
class SpeculativeStats:
    """Telemetry counters for speculative / DFlash-2 / MTP decoding."""

    draft_tokens: int = 0
    accepted_tokens: int = 0
    verify_steps: int = 0
    rollbacks: int = 0
    yielded_to_batch: bool = False

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens <= 0:
            return 0.0
        return float(self.accepted_tokens) / float(self.draft_tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "draft_tokens": self.draft_tokens,
            "accepted_tokens": self.accepted_tokens,
            "acceptance_rate": self.acceptance_rate,
            "verify_steps": self.verify_steps,
            "rollbacks": self.rollbacks,
            "yielded_to_batch": self.yielded_to_batch,
        }


def _broadcast_int32_from_rank0(
    values: Sequence[int],
    length: int,
    group: Any,
) -> List[int]:
    """Broadcast a fixed-length int32 vector from Rank 0 to all ranks on ``mx.cpu``."""
    world_size = int(group.size()) if group is not None else 1
    rank = int(group.rank()) if group is not None else 0
    if world_size <= 1:
        padded = list(values[:length]) + [0] * max(0, length - len(values))
        return [int(v) for v in padded]

    if rank == 0:
        padded = list(values[:length]) + [0] * max(0, length - len(values))
        buf = mx.array(padded, dtype=mx.int32)
    else:
        buf = mx.zeros((length,), dtype=mx.int32)

    if isinstance(group, mx.distributed.Group):
        synced = mx.distributed.all_sum(buf, group=group, stream=mx.cpu)
    elif hasattr(group, "all_sum"):
        synced = group.all_sum(buf)
    else:
        synced = buf
    mx.eval(synced)
    return [int(v) for v in synced.tolist()]


def _evaluate_speculative_acceptance(
    target_logprobs: mx.array,
    draft_tokens: List[int],
    draft_logprobs: Optional[List[mx.array]],
    *,
    sampler: Optional[Sampler],
    greedy: bool,
    rng: np.random.Generator,
) -> Tuple[int, int, mx.array]:
    """Lossless speculative acceptance (greedy or rejection sampling).

    Args:
        target_logprobs: Shape ``(K + 1, V)`` log-probabilities from target verify pass.
        draft_tokens: Length ``K`` drafted token ids.
        draft_logprobs: Optional length ``K`` list of draft log-probability vectors ``(V,)``.
        sampler: Target sampler callable.
        greedy: True if greedy decoding (``temp == 0``).
        rng: Seeded NumPy PRNG for deterministic/lossless rejection sampling.

    Returns:
        ``(accept_count, bonus_token, bonus_logprobs)``
    """
    k = len(draft_tokens)
    if greedy or draft_logprobs is None:
        target_preds = mx.argmax(target_logprobs, axis=-1)
        mx.eval(target_preds)
        pred_list = [int(t) for t in target_preds.tolist()]
        n_acc = 0
        while n_acc < k and pred_list[n_acc] == draft_tokens[n_acc]:
            n_acc += 1
        return n_acc, pred_list[n_acc], target_logprobs[n_acc]

    # Standard lossless Leviathan et al. rejection sampling
    n_acc = 0
    for i in range(k):
        d_tok = draft_tokens[i]
        p_t = math.exp(float(target_logprobs[i, d_tok].item()))
        p_d = max(math.exp(float(draft_logprobs[i][d_tok].item())), 1e-12)
        accept_prob = min(1.0, p_t / p_d)
        if float(rng.random()) <= accept_prob:
            n_acc += 1
        else:
            # Sample from adjusted residual distribution: norm(max(0, p_target - p_draft))
            pt_vec = mx.exp(target_logprobs[i].astype(mx.float32))
            pd_vec = mx.exp(draft_logprobs[i].astype(mx.float32))
            residual = mx.maximum(pt_vec - pd_vec, 0.0)
            res_sum = float(mx.sum(residual).item())
            if res_sum > 1e-8:
                res_logp = mx.log(mx.maximum(residual / res_sum, 1e-12))
                bonus_arr = (sampler or greedy_sampler)(res_logp[None])
            else:
                bonus_arr = (sampler or greedy_sampler)(target_logprobs[i : i + 1])
            mx.eval(bonus_arr)
            return n_acc, int(bonus_arr.item()), target_logprobs[i]

    # All K draft tokens accepted: sample bonus token from position K
    bonus_arr = (sampler or greedy_sampler)(target_logprobs[k : k + 1])
    mx.eval(bonus_arr)
    return k, int(bonus_arr.item()), target_logprobs[k]


def distributed_speculative_generate(
    prompt: mx.array,
    model: nn.Module,
    draft_model: Optional[nn.Module],
    group: Optional[Any] = None,
    *,
    num_draft_tokens: int = 4,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[Sequence[LogitsProcessor]] = None,
    prompt_cache: Optional[List[Any]] = None,
    draft_cache: Optional[List[Any]] = None,
    prefill_step_size: int = 512,
    seed: int = 42,
    greedy: Optional[bool] = None,
    active_requests_fn: Optional[Callable[[], int]] = None,
    batch_yield_threshold: int = 2,
    stats: Optional[SpeculativeStats] = None,
) -> Generator[Tuple[int, mx.array, bool], None, SpeculativeStats]:
    """Distributed Draft-on-Primary speculative decoding over Tensor Parallelism.

    - Rank 0 executes the compact local ``draft_model`` (0 network hops) and
      broadcasts ``(K, draft_tokens)`` to Ranks ``1..N-1`` over ``mx.cpu``.
    - All TP ranks execute a single batched verification forward pass on the
      distributed target ``model`` after taking a ``snapshot_caches`` checkpoint.
    - Rank 0 evaluates lossless acceptance, broadcasts ``(accept_count,
      bonus_token, done_flag)`` on ``mx.cpu``, and all ranks rewind/restore
      caches in lockstep (supporting both ``KVCache`` and ``ArraysCache``).
    - Automatically yields back to ``BatchGenerator`` if ``active_requests_fn()``
      reaches ``batch_yield_threshold`` so single-stream speculation never starves
      concurrent multi-request throughput.
    """
    rank = int(group.rank()) if group is not None else 0
    stats = stats if stats is not None else SpeculativeStats()
    is_greedy = (sampler is None or sampler is greedy_sampler) if greedy is None else bool(greedy)
    active_sampler = sampler or greedy_sampler
    lp_guard = StatelessLogitsProcessorGuard(logits_processors)
    rng = np.random.default_rng(seed)

    if rank == 0 and draft_model is None:
        raise ValueError("Rank 0 requires a local draft_model for distributed speculative decoding.")

    y = prompt.astype(mx.uint32)
    if prompt_cache is None:
        model_cache = make_prompt_cache(model)
    else:
        model_cache = prompt_cache

    if rank == 0:
        if draft_cache is None:
            draft_cache = make_prompt_cache(draft_model)
    else:
        draft_cache = None

    if not can_rollback_caches(model_cache):
        raise ValueError("Target model cache does not support rollback.")

    # Prefill target model on all ranks (all prompt tokens except final anchor token)
    def _prefill_target(tokens_arr: mx.array) -> mx.array:
        rem = tokens_arr
        while rem.size > 1:
            step = min(prefill_step_size, int(rem.size) - 1)
            model(rem[:step][None], cache=model_cache)
            mx.eval([c.state for c in model_cache])
            rem = rem[step:]
        return rem

    def _prefill_draft(tokens_arr: mx.array) -> mx.array:
        rem = tokens_arr
        while rem.size > 1:
            step = min(prefill_step_size, int(rem.size) - 1)
            draft_model(rem[:step][None], cache=draft_cache)
            mx.eval([c.state for c in draft_cache])
            rem = rem[step:]
        return rem

    history_tokens: mx.array = y[:-1] if y.size > 1 else mx.array([], dtype=mx.uint32)
    draft_y = _prefill_draft(y) if rank == 0 else None
    y = _prefill_target(y)

    ntoks = 0
    max_k = max(1, int(num_draft_tokens))
    # Broadcast wire layout: [yield_flag, k, d_0, ..., d_{max_k-1}]
    draft_wire_len = 2 + max_k
    # Accept wire layout: [accept_count, bonus_token, stop_flag]
    accept_wire_len = 3

    while ntoks < max_tokens:
        # Check whether concurrent load requires yielding to BatchGenerator
        should_yield = 0
        if rank == 0 and active_requests_fn is not None:
            if int(active_requests_fn()) >= int(batch_yield_threshold):
                should_yield = 1

        k = min(max_k, max_tokens - ntoks)
        draft_ids: List[int] = []
        draft_lps: List[mx.array] = []
        draft_snap: Optional[CacheSnapshot] = None

        if rank == 0 and not should_yield and k > 0:
            draft_snap = snapshot_caches(draft_cache)
            cur_dy = draft_y
            draft_hist = _cow_handle(history_tokens)
            for _ in range(k):
                d_logits = draft_model(cur_dy[None], cache=draft_cache)[:, -1, :]
                draft_hist = (
                    mx.concatenate([draft_hist, cur_dy])
                    if draft_hist.size > 0
                    else cur_dy
                )
                d_logits = lp_guard.apply(draft_hist, d_logits, isolated=True)
                d_lp = d_logits - mx.logsumexp(d_logits, axis=-1, keepdims=True)
                d_tok = active_sampler(d_lp)
                mx.eval(d_tok, d_lp)
                tok_int = int(d_tok.item())
                draft_ids.append(tok_int)
                draft_lps.append(d_lp.squeeze(0))
                cur_dy = mx.array([tok_int], dtype=mx.uint32)

        # Broadcast (should_yield, k, draft_ids...) from Rank 0 to Ranks 1..N-1 on CPU stream
        wire_in = [should_yield, len(draft_ids)] + draft_ids
        synced_draft = _broadcast_int32_from_rank0(wire_in, draft_wire_len, group)
        if synced_draft[0] != 0:
            stats.yielded_to_batch = True
            return stats

        k_synced = synced_draft[1]
        synced_draft_ids = synced_draft[2 : 2 + k_synced]
        draft_arr = mx.array(synced_draft_ids, dtype=mx.uint32)

        # All TP ranks snapshot caches before batched target verification
        target_snap = snapshot_caches(model_cache)
        verify_input = mx.concatenate([y, draft_arr]) if k_synced > 0 else y
        logits = model(verify_input[None], cache=model_cache)
        logits = logits[:, -(k_synced + 1) :, :].squeeze(0)  # (K+1, V)

        # Apply logits processors deterministically across the K+1 positions on Rank 0
        if rank == 0:
            logits, commit_lp = lp_guard.apply_verify_sequence(
                history_tokens, verify_input, logits
            )

            target_logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            n_acc, bonus_tok, bonus_lp = _evaluate_speculative_acceptance(
                target_logprobs,
                synced_draft_ids,
                draft_lps if not is_greedy else None,
                sampler=active_sampler,
                greedy=is_greedy,
                rng=rng,
            )
            commit_lp(n_acc)
            stats.draft_tokens += k_synced
            stats.accepted_tokens += n_acc
            stats.verify_steps += 1
            if n_acc < k_synced:
                stats.rollbacks += 1
            stop_flag = 1 if (ntoks + n_acc + 1) >= max_tokens else 0
            accept_payload = [n_acc, bonus_tok, stop_flag]
        else:
            mx.eval(logits)
            target_logprobs = None
            bonus_lp = None
            accept_payload = [0, 0, 0]

        # Broadcast acceptance result from Rank 0 to all TP ranks
        n_acc, bonus_tok, stop_flag = _broadcast_int32_from_rank0(
            accept_payload, accept_wire_len, group
        )

        # Lockstep cache rewind / rollback on ALL ranks
        if n_acc < k_synced:
            rb = restore_caches(
                model_cache,
                target_snap,
                trim_tokens=k_synced - n_acc,
            )
            if rb["needs_replay"]:
                # Recurrent ArraysCache: replay exact accepted prefix [y, d_0, ..., d_{n_acc-1}]
                accepted_prefix = verify_input[: n_acc + 1]
                model(accepted_prefix[None], cache=model_cache)
                mx.eval([c.state for c in model_cache])

        # Rewind draft cache on Rank 0
        if rank == 0 and draft_snap is not None:
            if n_acc < k_synced:
                d_trim = max(k_synced - n_acc - 1, 0)
                drb = restore_caches(draft_cache, draft_snap, trim_tokens=d_trim)
                if drb["needs_replay"]:
                    # Replay draft_y + all accepted draft tokens so recurrent draft state stays exact
                    if n_acc > 0:
                        d_replay = mx.concatenate(
                            [draft_y, mx.array(synced_draft_ids[:n_acc], dtype=mx.uint32)]
                        )
                    else:
                        d_replay = draft_y
                    draft_model(d_replay[None], cache=draft_cache)
                    mx.eval([c.state for c in draft_cache])

        # Emit accepted draft tokens + bonus token on Rank 0 (and advance history)
        accepted_list = synced_draft_ids[:n_acc]
        for idx, tok in enumerate(accepted_list):
            if ntoks >= max_tokens:
                break
            ntoks += 1
            if rank == 0:
                lp = target_logprobs[idx]
                yield tok, lp, True

        if ntoks < max_tokens:
            ntoks += 1
            if rank == 0:
                yield bonus_tok, bonus_lp, False

        # Update token history & next anchor token across all ranks
        consumed = mx.concatenate(
            [y, mx.array(accepted_list, dtype=mx.uint32)]
        ) if accepted_list else y
        history_tokens = (
            mx.concatenate([history_tokens, consumed])
            if history_tokens.size > 0
            else consumed
        )
        y = mx.array([bonus_tok], dtype=mx.uint32)
        if rank == 0:
            if n_acc == k_synced and k_synced > 0:
                draft_y = mx.array([synced_draft_ids[-1], bonus_tok], dtype=mx.uint32)
            else:
                draft_y = y

        if stop_flag:
            break

    return stats


# ===========================================================================
# 3. DFlash-2 Block-Diffusion Runner (Single-Node & TP Muse Glimmer)
# ===========================================================================


class _DFlash2DraftModule(nn.Module):
    """Lightweight block-diffusion draft head conditioned on target hidden-state taps."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        num_taps: int = 4,
        num_layers: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_taps = max(1, num_taps)
        self.fc = nn.Linear(hidden_size * self.num_taps, hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(hidden_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.blocks = [
            nn.Sequential(
                nn.RMSNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size, bias=False),
            )
            for _ in range(max(1, num_layers))
        ]
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def __call__(
        self,
        block_tokens: mx.array,
        tapped_hidden: List[mx.array],
    ) -> mx.array:
        """Predict parallel logits for ``block_tokens`` ``(B, block_size)``."""
        # Extract last-token tapped context from each tap layer -> (B, 1, H * num_taps)
        feats = [h[:, -1:, :] for h in tapped_hidden[: self.num_taps]]
        while len(feats) < self.num_taps:
            feats.append(feats[-1])
        ctx = self.hidden_norm(self.fc(mx.concatenate(feats, axis=-1)))
        h = self.embed_tokens(block_tokens) + ctx
        for blk in self.blocks:
            h = h + blk(h)
        return self.lm_head(self.norm(h))


class DFlash2Runner:
    """DFlash-2 Block-Diffusion speculative runner for single-node & TP ``muse_glimmer``.

    Captures intermediate hidden states locally on Rank 0 via lightweight,
    reversible forward hooks (avoiding cross-stage PP bubbles), drafts a parallel
    ``block_size`` token block conditioned on tapped hidden states, verifies in
    one batched target forward pass, and falls back gracefully to standard
    decoding if weights are absent/incompatible or acceptance drops below threshold.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_path: Optional[Union[str, Path]] = None,
        *,
        block_size: int = 16,
        tap_layers: Optional[Sequence[int]] = None,
        min_acceptance_rate: float = 0.15,
        warmup_steps: int = 4,
        mask_token_id: int = 0,
    ):
        self.target_model = target_model
        self.draft_path = Path(draft_path) if draft_path is not None else None
        self.block_size = max(2, int(block_size))
        self.min_acceptance_rate = float(min_acceptance_rate)
        self.warmup_steps = max(1, int(warmup_steps))
        self.mask_token_id = int(mask_token_id)

        self.draft_config: Dict[str, Any] = {}
        self.draft_module: Optional[_DFlash2DraftModule] = None
        self.tap_layers: List[int] = list(tap_layers) if tap_layers is not None else []
        self._tapped_states: Dict[int, mx.array] = {}
        self._hook_originals: List[Tuple[nn.Module, Type]] = []
        self.available: bool = False
        self.fallback_reason: str = ""
        self.stats = SpeculativeStats()

        self._check_target_topology()
        if self.draft_path is not None:
            self._load_draft_checkpoint(self.draft_path)
        else:
            self.fallback_reason = "No DFlash-2 draft checkpoint path provided."

    def _check_target_topology(self) -> None:
        inner = _resolve_inner_backbone(self.target_model)
        pipeline_size = int(getattr(inner, "pipeline_size", 1) or 1)
        if pipeline_size > 1:
            self.available = False
            self.fallback_reason = (
                "DFlash-2 requires all target layers on Rank 0 (single-node or TP); "
                "disabled under multi-stage PP to avoid cross-stage tap bubbles."
            )

    def _load_draft_checkpoint(self, path: Path) -> None:
        if self.fallback_reason:
            return
        cfg_path = path / "config.json"
        if not cfg_path.is_file():
            self.available = False
            self.fallback_reason = f"DFlash-2 config.json not found at {cfg_path}."
            return

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as exc:
            self.available = False
            self.fallback_reason = f"Failed to parse DFlash-2 config.json: {exc}"
            return

        self.draft_config = cfg
        target_args = getattr(self.target_model, "args", None)
        target_hidden = getattr(target_args, "hidden_size", None)
        target_vocab = getattr(target_args, "vocab_size", None)

        draft_hidden = int(cfg.get("hidden_size", target_hidden or 0))
        draft_vocab = int(cfg.get("vocab_size", target_vocab or 0))
        if target_hidden and draft_hidden != int(target_hidden):
            self.available = False
            self.fallback_reason = (
                f"DFlash-2 hidden_size mismatch: draft={draft_hidden} vs target={target_hidden}."
            )
            return
        if target_vocab and draft_vocab != int(target_vocab):
            self.available = False
            self.fallback_reason = (
                f"DFlash-2 vocab_size mismatch: draft={draft_vocab} vs target={target_vocab}."
            )
            return

        if "block_size" in cfg:
            self.block_size = max(2, int(cfg["block_size"]))
        if "mask_token_id" in cfg:
            self.mask_token_id = int(cfg["mask_token_id"])

        inner = _resolve_inner_backbone(self.target_model)
        num_target_layers = len(getattr(inner, "layers", []))
        raw_taps = cfg.get("target_layer_ids") or cfg.get("tap_layers")
        if raw_taps:
            self.tap_layers = [int(i) for i in raw_taps if 0 <= int(i) < num_target_layers]
        elif not self.tap_layers and num_target_layers > 0:
            # Default 4 evenly spaced tap layers across the target backbone
            step = max(1, num_target_layers // 4)
            self.tap_layers = sorted({min(num_target_layers - 1, i * step) for i in range(4)})

        if not self.tap_layers:
            self.available = False
            self.fallback_reason = "No valid DFlash-2 target tap layers resolved."
            return

        # Load safetensors weights if present
        weight_files = sorted(path.glob("*.safetensors"))
        if not weight_files:
            self.available = False
            self.fallback_reason = f"No .safetensors draft weights found in {path}."
            return

        weights: Dict[str, mx.array] = {}
        try:
            for wf in weight_files:
                loaded = mx.load(str(wf))
                if isinstance(loaded, dict):
                    weights.update(loaded)
        except Exception as exc:
            self.available = False
            self.fallback_reason = f"Failed to load DFlash-2 safetensors weights: {exc}"
            return

        draft_mod = _DFlash2DraftModule(
            hidden_size=draft_hidden,
            vocab_size=draft_vocab,
            num_taps=len(self.tap_layers),
            num_layers=int(cfg.get("num_hidden_layers", 2)),
            num_heads=int(cfg.get("num_attention_heads", 8)),
        )
        try:
            draft_mod.load_weights(list(weights.items()), strict=False)
        except Exception as exc:
            self.available = False
            self.fallback_reason = f"Incompatible DFlash-2 draft weights: {exc}"
            return

        self.draft_module = draft_mod
        self.available = True
        self.fallback_reason = ""

    def attach_hooks(self) -> None:
        """Attach lightweight forward tap hooks to target layers (idempotent)."""
        if self._hook_originals or not self.tap_layers:
            return
        inner = _resolve_inner_backbone(self.target_model)
        layers = getattr(inner, "layers", [])
        runner = self

        for idx in self.tap_layers:
            if not (0 <= idx < len(layers)) or layers[idx] is None:
                continue
            layer = layers[idx]
            orig_cls = type(layer)

            def _make_call(layer_idx: int, base_cls: Type):
                def _hooked_call(self_layer, *args, **kwargs):
                    out = base_cls.__call__(self_layer, *args, **kwargs)
                    hidden = out[0] if isinstance(out, tuple) else out
                    runner._tapped_states[layer_idx] = hidden
                    return out

                return _hooked_call

            hooked_cls = type(
                f"{orig_cls.__name__}DFlashTap",
                (orig_cls,),
                {"__call__": _make_call(idx, orig_cls)},
            )
            layer.__class__ = hooked_cls
            self._hook_originals.append((layer, orig_cls))

    def detach_hooks(self) -> None:
        """Restore all hooked target layers to their original classes."""
        for layer, orig_cls in self._hook_originals:
            layer.__class__ = orig_cls
        self._hook_originals.clear()
        self._tapped_states.clear()

    def __enter__(self) -> "DFlash2Runner":
        self.attach_hooks()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach_hooks()

    def should_fallback(self) -> bool:
        """Return True if DFlash-2 is unavailable or acceptance fell below threshold."""
        if not self.available or self.draft_module is None:
            return True
        if (
            self.stats.verify_steps >= self.warmup_steps
            and self.stats.acceptance_rate < self.min_acceptance_rate
        ):
            self.fallback_reason = (
                f"DFlash-2 acceptance rate {self.stats.acceptance_rate:.2f} "
                f"< threshold {self.min_acceptance_rate:.2f}; falling back to standard decoding."
            )
            return True
        return False

    def draft_block(self, anchor_token: int) -> List[int]:
        """Generate ``block_size - 1`` parallel draft tokens conditioned on tapped hidden states."""
        if self.draft_module is None:
            return []
        taps = [
            self._tapped_states[i]
            for i in self.tap_layers
            if i in self._tapped_states
        ]
        if not taps:
            return []
        block_in = mx.array(
            [[anchor_token] + [self.mask_token_id] * (self.block_size - 1)],
            dtype=mx.uint32,
        )
        draft_logits = self.draft_module(block_in, taps)  # (1, block_size, V)
        preds = mx.argmax(draft_logits[0, 1:, :], axis=-1)
        mx.eval(preds)
        return [int(t) for t in preds.tolist()]

    def generate(
        self,
        prompt: mx.array,
        *,
        max_tokens: int = 128,
        sampler: Optional[Sampler] = None,
        logits_processors: Optional[Sequence[LogitsProcessor]] = None,
        prompt_cache: Optional[List[Any]] = None,
    ) -> Generator[Tuple[int, mx.array, bool], None, SpeculativeStats]:
        """Run DFlash-2 block-diffusion decoding with graceful fallback to standard decode."""
        active_sampler = sampler or greedy_sampler
        lp_guard = StatelessLogitsProcessorGuard(logits_processors)
        cache = prompt_cache if prompt_cache is not None else make_prompt_cache(self.target_model)

        y = prompt.astype(mx.uint32)
        history = _cow_handle(y[:-1]) if y.size > 1 else mx.array([], dtype=mx.uint32)
        if y.size > 1:
            self.target_model(y[:-1][None], cache=cache)
            mx.eval([c.state for c in cache])
            y = y[-1:]

        with self:
            ntoks = 0
            # Prime anchor step (captures initial hidden-state taps!)
            logits = self.target_model(y[None], cache=cache)[:, -1, :]
            history = mx.concatenate([history, y]) if history.size > 0 else y
            logits = lp_guard.apply(history, logits, isolated=False)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            next_tok_arr = active_sampler(logprobs)
            mx.eval(next_tok_arr, logprobs)
            next_tok = int(next_tok_arr.item())
            ntoks += 1
            yield next_tok, logprobs.squeeze(0), False
            y = mx.array([next_tok], dtype=mx.uint32)

            while ntoks < max_tokens:
                if self.should_fallback():
                    # Standard 1-token autoregressive fallback
                    logits = self.target_model(y[None], cache=cache)[:, -1, :]
                    history = mx.concatenate([history, y])
                    logits = lp_guard.apply(history, logits, isolated=False)
                    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    tok_arr = active_sampler(lp)
                    mx.eval(tok_arr, lp)
                    tok = int(tok_arr.item())
                    ntoks += 1
                    yield tok, lp.squeeze(0), False
                    y = mx.array([tok], dtype=mx.uint32)
                    continue

                max_draft = min(self.block_size - 1, max_tokens - ntoks)
                draft_ids = self.draft_block(int(y.item()))[:max_draft]
                if not draft_ids:
                    self.available = False
                    self.fallback_reason = "No tapped hidden states available for DFlash-2 draft."
                    continue

                snap = snapshot_caches(cache)
                verify_in = mx.concatenate([y, mx.array(draft_ids, dtype=mx.uint32)])
                v_logits = self.target_model(verify_in[None], cache=cache)[0]  # (K+1, V)

                v_logits, commit_lp = lp_guard.apply_verify_sequence(
                    history, verify_in, v_logits
                )

                v_lps = v_logits - mx.logsumexp(v_logits, axis=-1, keepdims=True)
                preds = mx.argmax(v_lps, axis=-1)
                mx.eval(preds)
                pred_list = [int(t) for t in preds.tolist()]

                n_acc = 0
                while n_acc < len(draft_ids) and pred_list[n_acc] == draft_ids[n_acc]:
                    n_acc += 1
                commit_lp(n_acc)

                self.stats.draft_tokens += len(draft_ids)
                self.stats.accepted_tokens += n_acc
                self.stats.verify_steps += 1

                if n_acc < len(draft_ids):
                    self.stats.rollbacks += 1
                    rb = restore_caches(cache, snap, trim_tokens=len(draft_ids) - n_acc)
                    if rb["needs_replay"]:
                        self.target_model(verify_in[: n_acc + 1][None], cache=cache)
                        mx.eval([c.state for c in cache])

                for i in range(n_acc):
                    if ntoks >= max_tokens:
                        break
                    ntoks += 1
                    yield draft_ids[i], v_lps[i], True

                bonus_tok = pred_list[n_acc]
                if ntoks < max_tokens:
                    ntoks += 1
                    yield bonus_tok, v_lps[n_acc], False

                consumed = verify_in[: n_acc + 1]
                history = mx.concatenate([history, consumed])
                y = mx.array([bonus_tok], dtype=mx.uint32)

        return self.stats


# ===========================================================================
# 4. MTP Multi-Token Prediction Runner (with Stateless Logits-Processor Guard)
# ===========================================================================


def detect_mtp_support(
    model: nn.Module,
    config: Optional[Dict[str, Any]] = None,
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Detect Multi-Token Prediction (MTP) heads on ``qwen3_5`` / ``nemochonk`` / ``kimi_k3``."""
    num_nextn = 0
    source = "none"

    if config:
        text_cfg = config.get("text_config", config)
        if isinstance(text_cfg, dict):
            for key in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers"):
                val = text_cfg.get(key) or config.get(key)
                if isinstance(val, int) and val > 0:
                    num_nextn = int(val)
                    source = f"config:{key}"
                    break

    for obj in (model, getattr(model, "language_model", None), _resolve_inner_backbone(model)):
        if obj is None:
            continue
        for attr in ("mtp", "mtp_layers", "mtp_head", "mtp_heads"):
            mod = getattr(obj, attr, None)
            if mod is not None:
                n = len(mod) if isinstance(mod, (list, tuple)) else max(num_nextn, 1)
                return {
                    "supported": True,
                    "num_predict_layers": max(num_nextn, n),
                    "source": f"module:{attr}",
                    "reason": f"Found attached MTP module '{attr}' on {type(obj).__name__}.",
                }
        args = getattr(obj, "args", None)
        if args is not None and num_nextn == 0:
            for key in ("num_nextn_predict_layers", "mtp_num_hidden_layers"):
                val = getattr(args, key, 0)
                if isinstance(val, int) and val > 0:
                    num_nextn = int(val)
                    source = f"args:{key}"
                    break

    has_checkpoint_mtp = False
    if model_path is not None:
        p = Path(model_path)
        index_file = p / "model.safetensors.index.json"
        if index_file.is_file():
            try:
                with open(index_file, "r", encoding="utf-8") as f:
                    wmap = json.load(f).get("weight_map", {})
                has_checkpoint_mtp = any("mtp." in k for k in wmap.keys())
            except Exception:
                has_checkpoint_mtp = False

    if num_nextn > 0:
        return {
            "supported": True,
            "num_predict_layers": num_nextn,
            "source": source + ("+safetensors" if has_checkpoint_mtp else ""),
            "reason": f"Detected {num_nextn} MTP prediction layer(s) via {source}.",
        }

    return {
        "supported": False,
        "num_predict_layers": 0,
        "source": "none",
        "reason": "Model config and modules do not advertise MTP prediction layers.",
    }


class MTPRunner:
    """Speculative Multi-Token Prediction runner with stateless logits-processor guard.

    Guards against ``mlx-lm#1175`` by cloning stateful logits processors and
    isolating ``prev_tokens`` during speculative MTP drafting.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
        *,
        mtp_predictors: Optional[Sequence[Callable[[mx.array, int], mx.array]]] = None,
        model_path: Optional[Union[str, Path]] = None,
    ):
        self.model = model
        self.config = config or {}
        self.detection = detect_mtp_support(model, config=config, model_path=model_path)
        self.num_predict_layers = int(self.detection["num_predict_layers"])
        self.mtp_predictors: List[Callable] = list(mtp_predictors or [])
        self.stats = SpeculativeStats()

        # Discover attached MTP modules on the model if predictors were not supplied
        if not self.mtp_predictors:
            for obj in (model, getattr(model, "language_model", None), _resolve_inner_backbone(model)):
                if obj is None:
                    continue
                for attr in ("mtp_layers", "mtp_heads", "mtp"):
                    mod = getattr(obj, attr, None)
                    if isinstance(mod, (list, tuple)) and len(mod) > 0:
                        self.mtp_predictors = list(mod)
                        self.num_predict_layers = len(self.mtp_predictors)
                        break
                    if callable(mod):
                        self.mtp_predictors = [mod]
                        self.num_predict_layers = max(1, self.num_predict_layers)
                        break
                if self.mtp_predictors:
                    break

    @property
    def available(self) -> bool:
        return bool(self.detection["supported"]) and len(self.mtp_predictors) > 0

    def _draft_mtp_tokens(
        self,
        hidden_state: mx.array,
        seed_token: int,
        history: mx.array,
        lp_guard: StatelessLogitsProcessorGuard,
        sampler: Sampler,
        max_k: int,
    ) -> List[int]:
        """Run MTP heads sequentially using isolated logits-processor clones."""
        draft_ids: List[int] = []
        draft_hist = mx.concatenate(
            [history, mx.array([seed_token], dtype=mx.uint32)]
        ) if history.size > 0 else mx.array([seed_token], dtype=mx.uint32)
        cur_tok = seed_token
        cur_h = hidden_state

        for head in self.mtp_predictors[:max_k]:
            out = head(cur_h, cur_tok)
            if isinstance(out, tuple):
                mtp_logits, cur_h = out[0], out[1]
            else:
                mtp_logits = out
            if mtp_logits.ndim == 3:
                mtp_logits = mtp_logits[:, -1, :]
            elif mtp_logits.ndim == 1:
                mtp_logits = mtp_logits[None, :]
            # Stateless guard: NEVER mutates verifier's processors or history!
            mtp_logits = lp_guard.apply(draft_hist, mtp_logits, isolated=True)
            lp = mtp_logits - mx.logsumexp(mtp_logits, axis=-1, keepdims=True)
            tok_arr = sampler(lp)
            mx.eval(tok_arr)
            cur_tok = int(tok_arr.item())
            draft_ids.append(cur_tok)
            draft_hist = mx.concatenate([draft_hist, mx.array([cur_tok], dtype=mx.uint32)])

        return draft_ids

    def _forward_with_hidden(
        self,
        inputs: mx.array,
        cache: List[Any],
    ) -> Tuple[mx.array, mx.array]:
        """Run target model returning ``(logits, last_hidden_state)``."""
        inner = _resolve_inner_backbone(self.model)
        # Try backbone + head split so MTP receives exact pre-lm_head hidden states
        if inner is not self.model and callable(inner):
            hidden = inner(inputs, cache=cache)
            lm_owner = getattr(self.model, "language_model", self.model)
            if _has_tied_embeddings(lm_owner):
                logits = inner.embed_tokens.as_linear(hidden)
            elif hasattr(lm_owner, "lm_head"):
                logits = lm_owner.lm_head(hidden)
            else:
                logits = self.model(inputs, cache=cache)
            return logits, hidden
        logits = self.model(inputs, cache=cache)
        return logits, logits

    def generate(
        self,
        prompt: mx.array,
        *,
        max_tokens: int = 128,
        sampler: Optional[Sampler] = None,
        logits_processors: Optional[Sequence[LogitsProcessor]] = None,
        prompt_cache: Optional[List[Any]] = None,
    ) -> Generator[Tuple[int, mx.array, bool], None, SpeculativeStats]:
        """Generate tokens using MTP speculative verification with rollback safety."""
        active_sampler = sampler or greedy_sampler
        lp_guard = StatelessLogitsProcessorGuard(logits_processors)
        cache = prompt_cache if prompt_cache is not None else make_prompt_cache(self.model)

        y = prompt.astype(mx.uint32)
        history = _cow_handle(y[:-1]) if y.size > 1 else mx.array([], dtype=mx.uint32)
        if y.size > 1:
            self.model(y[:-1][None], cache=cache)
            mx.eval([c.state for c in cache])
            y = y[-1:]

        ntoks = 0
        # Initial forward step to obtain first token and hidden state
        logits, last_hidden = self._forward_with_hidden(y[None], cache=cache)
        logits = logits[:, -1, :]
        history = mx.concatenate([history, y]) if history.size > 0 else y
        logits = lp_guard.apply(history, logits, isolated=False)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tok_arr = active_sampler(lp)
        mx.eval(tok_arr, lp)
        cur_tok = int(tok_arr.item())
        ntoks += 1
        yield cur_tok, lp.squeeze(0), False
        y = mx.array([cur_tok], dtype=mx.uint32)

        while ntoks < max_tokens:
            if not self.available:
                logits, last_hidden = self._forward_with_hidden(y[None], cache=cache)
                logits = logits[:, -1, :]
                history = mx.concatenate([history, y])
                logits = lp_guard.apply(history, logits, isolated=False)
                lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                tok_arr = active_sampler(lp)
                mx.eval(tok_arr, lp)
                cur_tok = int(tok_arr.item())
                ntoks += 1
                yield cur_tok, lp.squeeze(0), False
                y = mx.array([cur_tok], dtype=mx.uint32)
                continue

            max_k = min(len(self.mtp_predictors), max_tokens - ntoks)
            draft_ids = self._draft_mtp_tokens(
                last_hidden[:, -1:, :],
                cur_tok,
                history,
                lp_guard,
                active_sampler,
                max_k,
            )

            snap = snapshot_caches(cache)
            verify_in = mx.concatenate([y, mx.array(draft_ids, dtype=mx.uint32)])
            v_logits, v_hidden = self._forward_with_hidden(verify_in[None], cache=cache)
            v_logits = v_logits[0]  # (K+1, V)

            v_logits, commit_lp = lp_guard.apply_verify_sequence(
                history, verify_in, v_logits
            )

            v_lps = v_logits - mx.logsumexp(v_logits, axis=-1, keepdims=True)
            preds = mx.argmax(v_lps, axis=-1)
            mx.eval(preds)
            pred_list = [int(t) for t in preds.tolist()]

            n_acc = 0
            while n_acc < len(draft_ids) and pred_list[n_acc] == draft_ids[n_acc]:
                n_acc += 1
            commit_lp(n_acc)

            self.stats.draft_tokens += len(draft_ids)
            self.stats.accepted_tokens += n_acc
            self.stats.verify_steps += 1

            if n_acc < len(draft_ids):
                self.stats.rollbacks += 1
                rb = restore_caches(cache, snap, trim_tokens=len(draft_ids) - n_acc)
                if rb["needs_replay"]:
                    _, v_hidden = self._forward_with_hidden(
                        verify_in[: n_acc + 1][None], cache=cache
                    )
                    mx.eval([c.state for c in cache])
                last_hidden = v_hidden[:, n_acc : n_acc + 1, :]
            else:
                last_hidden = v_hidden[:, -1:, :]

            for i in range(n_acc):
                if ntoks >= max_tokens:
                    break
                ntoks += 1
                yield draft_ids[i], v_lps[i], True

            bonus_tok = pred_list[n_acc]
            if ntoks < max_tokens:
                ntoks += 1
                yield bonus_tok, v_lps[n_acc], False

            consumed = verify_in[: n_acc + 1]
            history = mx.concatenate([history, consumed])
            cur_tok = bonus_tok
            y = mx.array([bonus_tok], dtype=mx.uint32)

        return self.stats


# ===========================================================================
# 5. Async send/recv Overlapping Chunked Prefill for PP
# ===========================================================================


def _supports_stage_layer_prefill(inner: nn.Module) -> Tuple[bool, str]:
    """Check if ``inner`` exposes clean ``pipeline_layers`` for async micro-chunked PP."""
    if not hasattr(inner, "pipeline_layers"):
        return False, "Backbone does not expose pipeline_layers."
    if getattr(inner, "use_attn_res", False):
        return False, "Backbone uses cross-block attention residuals (use_attn_res)."
    stage_layers = inner.pipeline_layers
    if not stage_layers:
        return False, "Backbone pipeline_layers is empty."
    first_layer = stage_layers[0]
    try:
        sig = inspect.signature(first_layer.__call__)
        if "attn_input" in sig.parameters or "blocks" in sig.parameters:
            return False, "Layer __call__ requires non-standard inter-layer state."
    except (TypeError, ValueError):
        return False, "Cannot inspect layer signature."
    return True, "ok"


def _compute_stage_masks(
    inner: nn.Module,
    h: mx.array,
    cache: Sequence[Any],
) -> List[Any]:
    """Build per-layer masks matching ``qwen3_5``, ``muse_glimmer``, ``llama``, and ``qwen3``."""
    stage_layers = inner.pipeline_layers
    # Muse Glimmer style heterogeneous sliding/full masks
    if hasattr(inner, "window") and hasattr(stage_layers[0], "self_attn") and hasattr(
        stage_layers[0].self_attn, "layer_type"
    ):
        made: Dict[str, Any] = {}
        masks: List[Any] = []
        for layer, c in zip(stage_layers, cache):
            lt = layer.self_attn.layer_type
            if lt not in made:
                if lt == "sliding_attention":
                    made[lt] = create_attention_mask(h, c, window_size=inner.window)
                else:
                    made[lt] = create_attention_mask(h, c)
            masks.append(made[lt])
        return masks

    # Hybrid SSM/GDN + full attention (qwen3_5, qwen3_5_moe, qwen3_next)
    has_linear = any(getattr(l, "is_linear", False) for l in stage_layers)
    if has_linear:
        ssm_idx = next((i for i, l in enumerate(stage_layers) if getattr(l, "is_linear", False)), None)
        fa_idx = next((i for i, l in enumerate(stage_layers) if not getattr(l, "is_linear", False)), None)
        ssm_mask = create_ssm_mask(h, cache[ssm_idx]) if ssm_idx is not None else None
        fa_mask = create_attention_mask(h, cache[fa_idx]) if fa_idx is not None else None
        return [ssm_mask if getattr(l, "is_linear", False) else fa_mask for l in stage_layers]

    # Llama sliding/full attention
    has_sliding = any(getattr(l, "use_sliding", False) for l in stage_layers)
    if has_sliding:
        fa_idx = next((i for i, l in enumerate(stage_layers) if not getattr(l, "use_sliding", False)), None)
        swa_idx = next((i for i, l in enumerate(stage_layers) if getattr(l, "use_sliding", False)), None)
        fa_mask = create_attention_mask(h, cache[fa_idx]) if fa_idx is not None else None
        swa_mask = (
            create_attention_mask(
                h, cache[swa_idx], window_size=getattr(inner, "sliding_window", None)
            )
            if swa_idx is not None
            else None
        )
        return [swa_mask if getattr(l, "use_sliding", False) else fa_mask for l in stage_layers]

    # Standard causal attention
    mask = create_attention_mask(h, cache[0])
    return [mask] * len(stage_layers)


def async_chunked_prefill_pp(
    model: nn.Module,
    prompt: mx.array,
    cache: List[Any],
    group: Any,
    *,
    chunk_size: int = 512,
    compute_last_logits: bool = False,
) -> Dict[str, Any]:
    """Overlapping micro-chunked PP prefill avoiding per-chunk ``all_gather`` barriers.

    Executes local ``pipeline_layers`` in a micro-batched loop:
      - Stage ``N-1`` embeds chunk ``i`` -> runs local layers -> ``send`` to ``N-2`` -> ``async_eval``
      - Intermediate stages ``recv`` from ``r+1`` -> run local layers -> ``send`` to ``r-1`` -> ``async_eval``
      - Stage ``0`` ``recv`` from ``1`` -> runs local layers -> evaluates chunk ``i`` while
        upstream stages already process chunk ``i+1``!

    Falls back cleanly to standard chunked ``model(chunk, cache=cache)`` if the
    model does not expose standard ``pipeline_layers`` stage execution.
    """
    inner = _resolve_inner_backbone(model)
    chunk_size = max(1, int(chunk_size))
    tokens = prompt if prompt.ndim == 2 else prompt[None, :]
    B, total_len = int(tokens.shape[0]), int(tokens.shape[1])

    if total_len == 0:
        return {"mode": "empty", "chunks": 0, "tokens_processed": 0, "logits": None}

    pipeline_size = int(getattr(inner, "pipeline_size", group.size() if group is not None else 1))
    pipeline_rank = int(getattr(inner, "pipeline_rank", group.rank() if group is not None else 0))

    can_overlap, reason = _supports_stage_layer_prefill(inner)
    if not can_overlap or pipeline_size <= 1:
        # Clean fallback to standard chunked prefill
        last_logits = None
        chunks = 0
        for start in range(0, total_len, chunk_size):
            end = min(total_len, start + chunk_size)
            out = model(tokens[:, start:end], cache=cache)
            mx.eval([c.state for c in cache])
            if compute_last_logits and end == total_len:
                last_logits = out
                mx.eval(last_logits)
            chunks += 1
        return {
            "mode": "standard_chunked" if pipeline_size <= 1 else "fallback_chunked",
            "reason": reason if not can_overlap else "single_rank",
            "chunks": chunks,
            "tokens_processed": total_len,
            "logits": last_logits,
        }

    embed_dtype = getattr(inner, "_pp_embed_dtype", None) or _get_embed_dtype(inner)
    hidden_size = getattr(inner, "_pp_hidden_size", None) or _get_hidden_size(model, inner)
    stage_layers = inner.pipeline_layers
    embed_eps = getattr(inner, "embed_eps", None)

    chunks = 0
    last_h: Optional[mx.array] = None
    last_logits: Optional[mx.array] = None

    for start in range(0, total_len, chunk_size):
        end = min(total_len, start + chunk_size)
        chunk_tokens = tokens[:, start:end]
        cur_len = end - start

        # 1. Stage input: embed on Rank N-1, or recv from upstream Rank r+1
        if pipeline_rank == pipeline_size - 1:
            h = inner.embed_tokens(chunk_tokens)
            if embed_eps is not None:
                # Preserve muse_glimmer scaleless embedding RMSNorm
                h = mx.fast.rms_norm(h, None, embed_eps)
        else:
            h = _dist_recv(
                (B, cur_len, hidden_size),
                embed_dtype,
                src=pipeline_rank + 1,
                group=group,
            )

        # 2. Local Metal stage compute (zero all_gather barrier!)
        masks = _compute_stage_masks(inner, h, cache)
        for layer, c, mask in zip(stage_layers, cache, masks):
            h = layer(h, mask, c)

        # 3. Async send to downstream stage r-1 (non-zero ranks) or hold final h (Rank 0)
        if pipeline_rank != 0:
            sent = _dist_send(h, dst=pipeline_rank - 1, group=group)
            _anchor_send_to_cache(cache, sent)
            # Launch asynchronously so upstream & downstream overlap across chunks
            mx.async_eval(sent, [c.state for c in cache])
        else:
            last_h = h
            mx.async_eval(h, [c.state for c in cache])

        chunks += 1

    # Final synchronization after all micro-chunks have entered the pipeline
    mx.eval([c.state for c in cache])

    if compute_last_logits and pipeline_rank == 0 and last_h is not None:
        normed = inner.norm(last_h)
        lm_owner = getattr(model, "language_model", model)
        if _has_tied_embeddings(lm_owner):
            logits = inner.embed_tokens.as_linear(normed)
        else:
            logits = lm_owner.lm_head(normed)
        args = getattr(model, "args", None)
        out_mult = getattr(args, "output_multiplier", None)
        if out_mult is not None:
            logits = logits * out_mult
        cap = getattr(args, "final_logit_softcapping", None)
        if cap:
            logits = mx.tanh(logits / cap) * cap
        mx.eval(logits)
        last_logits = logits

    return {
        "mode": "async_overlap_pp",
        "chunks": chunks,
        "tokens_processed": total_len,
        "logits": last_logits,
    }


# ===========================================================================
# 6. SlotStream-Style Managed MoE SSD Spill Engine + Dense Spill Guardrail
# ===========================================================================


_SAFETENSORS_DTYPE_MAP: Dict[str, Tuple[Any, int, Optional[mx.Dtype]]] = {
    "F32": (np.float32, 4, mx.float32),
    "F16": (np.float16, 2, mx.float16),
    "BF16": (np.uint16, 2, mx.bfloat16),
    "U32": (np.uint32, 4, mx.uint32),
    "I32": (np.int32, 4, mx.int32),
    "U16": (np.uint16, 2, mx.uint16),
    "U8": (np.uint8, 1, mx.uint8),
    "I8": (np.int8, 1, mx.int8),
}


def check_dense_spill_guardrail(
    config: Optional[Dict[str, Any]],
    memory_mode: str,
    pooled_ram_bytes: int,
) -> Dict[str, Any]:
    """Detect MoE vs Dense architecture and guard against catastrophic dense SSD spill.

    Streaming a dense model's full weights from SSD on every token yields
    ``< 2 tok/s`` even on 7 GB/s NVMe; MoE models only activate 2–8 experts
    per token and benefit dramatically from SlotStream-style expert caching.
    """
    cfg = config or {}
    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    if not isinstance(text_cfg, dict):
        text_cfg = {}

    num_experts = 0
    for key in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"):
        val = text_cfg.get(key) or cfg.get(key)
        if isinstance(val, int) and val > num_experts:
            num_experts = int(val)

    is_moe = num_experts > 1
    mode_norm = (memory_mode or "ram_only").strip().lower()
    wants_spill = any(
        tok in mode_norm for tok in ("spill", "ssd", "offload", "slotstream")
    )

    if not wants_spill:
        return {
            "is_moe": is_moe,
            "num_experts": num_experts,
            "allowed": True,
            "warning": "",
            "pooled_ram_bytes": int(pooled_ram_bytes),
        }

    if is_moe:
        return {
            "is_moe": True,
            "num_experts": num_experts,
            "allowed": True,
            "warning": "",
            "pooled_ram_bytes": int(pooled_ram_bytes),
        }

    return {
        "is_moe": False,
        "num_experts": num_experts,
        "allowed": False,
        "warning": (
            "Dense model SSD spill blocked/discouraged: streaming 100% of dense weights "
            "from SSD per token degrades generation to < 2 tok/s. Use pooled RAM across "
            "cluster nodes or a smaller quantization instead."
        ),
        "pooled_ram_bytes": int(pooled_ram_bytes),
    }


@dataclass
class _ExpertSliceMeta:
    """Byte-range descriptor for a single expert tensor slice inside a safetensors file."""

    file_path: str
    data_start: int
    data_end: int
    dtype_str: str
    shape: Tuple[int, ...]


class _SafetensorsExpertIndex:
    """Pre-indexed mmap reader that loads individual ``(layer, expert)`` slices from SSD."""

    def __init__(self) -> None:
        # (layer_idx, expert_idx) -> {proj_name: _ExpertSliceMeta}
        self._index: Dict[Tuple[int, int], Dict[str, _ExpertSliceMeta]] = {}
        self._files: Dict[str, Tuple[Any, mmap.mmap]] = {}
        self._lock = threading.Lock()

    def register_safetensors_file(
        self,
        file_path: Union[str, Path],
        layer_idx: int,
        proj_keys: Dict[str, str],
    ) -> int:
        """Parse safetensors header and index per-expert byte slices without loading tensors.

        Args:
            file_path: Path to ``.safetensors`` file on SSD.
            layer_idx: Transformer layer index.
            proj_keys: Mapping of logical projection name (e.g. ``"gate_proj"``,
                ``"up_proj"``, ``"down_proj"``) to safetensors tensor key whose
                axis 0 is ``num_experts``.

        Returns:
            Number of indexed experts.
        """
        path_str = str(file_path)
        with open(path_str, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        base_offset = 8 + header_len

        num_indexed = 0
        for proj_name, tensor_key in proj_keys.items():
            meta = header.get(tensor_key)
            if not meta:
                continue
            shape = tuple(int(d) for d in meta["shape"])
            if len(shape) < 2:
                continue
            num_experts = shape[0]
            expert_shape = shape[1:]
            dtype_str = str(meta["dtype"])
            dtype_info = _SAFETENSORS_DTYPE_MAP.get(dtype_str)
            if dtype_info is None:
                continue
            elem_bytes = dtype_info[1]
            per_expert_elems = 1
            for d in expert_shape:
                per_expert_elems *= d
            per_expert_bytes = per_expert_elems * elem_bytes
            tensor_start = base_offset + int(meta["data_offsets"][0])

            for e_idx in range(num_experts):
                e_start = tensor_start + e_idx * per_expert_bytes
                e_end = e_start + per_expert_bytes
                slot = self._index.setdefault((layer_idx, e_idx), {})
                slot[proj_name] = _ExpertSliceMeta(
                    file_path=path_str,
                    data_start=e_start,
                    data_end=e_end,
                    dtype_str=dtype_str,
                    shape=expert_shape,
                )
            num_indexed = max(num_indexed, num_experts)
        return num_indexed

    def _get_mmap(self, path_str: str) -> mmap.mmap:
        with self._lock:
            entry = self._files.get(path_str)
            if entry is not None:
                return entry[1]
            f = open(path_str, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[path_str] = (f, mm)
            return mm

    def has_expert(self, layer_idx: int, expert_idx: int) -> bool:
        return (layer_idx, expert_idx) in self._index

    def read_expert(self, layer_idx: int, expert_idx: int) -> Tuple[Dict[str, mx.array], int]:
        """Read ONLY the requested expert's byte slices from SSD mmap into MLX arrays."""
        meta_map = self._index.get((layer_idx, expert_idx))
        if not meta_map:
            raise KeyError(f"Expert ({layer_idx}, {expert_idx}) not found in SSD index.")

        tensors: Dict[str, mx.array] = {}
        bytes_read = 0
        for proj_name, meta in meta_map.items():
            mm = self._get_mmap(meta.file_path)
            raw = mm[meta.data_start : meta.data_end]
            bytes_read += len(raw)
            np_dtype, _, mx_dtype = _SAFETENSORS_DTYPE_MAP[meta.dtype_str]
            arr_np = np.frombuffer(raw, dtype=np_dtype).reshape(meta.shape).copy()
            arr_mx = mx.array(arr_np)
            if mx_dtype is mx.bfloat16:
                arr_mx = arr_mx.view(mx.bfloat16)
            tensors[proj_name] = arr_mx
        return tensors, bytes_read

    def close(self) -> None:
        with self._lock:
            for f, mm in self._files.values():
                try:
                    mm.close()
                except Exception:
                    pass
                try:
                    f.close()
                except Exception:
                    pass
            self._files.clear()


class MoESlotPool:
    """SlotStream-style GPU-wired MoE expert slot cache with SSD spill & router lookahead.

    Features:
      - Fixed-capacity GPU-wired slot cache (``max_slots``, bounded by ``ram_pct``).
      - Bounded SSD backing storage (``ssd_budget_bytes``, bounded by ``ssd_pct``).
      - LRU eviction with frequency-weighted hot-expert pinning so hot experts
        stay resident in GPU RAM while cold experts stream from SSD.
      - Background thread pool (``cpu_threads``) for **router lookahead**
        (prefetching layer ``L+1``'s predicted top-K experts while layer ``L``
        computes on Metal).
    """

    def __init__(
        self,
        *,
        max_slots: int = 64,
        ram_budget_bytes: Optional[int] = None,
        ssd_budget_bytes: Optional[int] = None,
        ram_pct: float = 0.70,
        ssd_pct: float = 0.50,
        pin_fraction: float = 0.25,
        pin_min_hits: int = 4,
        cpu_threads: int = 4,
        loader_fn: Optional[Callable[[int, int], Tuple[Dict[str, mx.array], int]]] = None,
    ):
        self.max_slots = max(1, int(max_slots))
        self.ram_pct = float(ram_pct)
        self.ssd_pct = float(ssd_pct)
        self.ram_budget_bytes = int(ram_budget_bytes) if ram_budget_bytes is not None else None
        self.ssd_budget_bytes = int(ssd_budget_bytes) if ssd_budget_bytes is not None else None
        self.pin_limit = max(0, int(self.max_slots * float(pin_fraction)))
        self.pin_min_hits = max(1, int(pin_min_hits))
        self.cpu_threads = max(1, int(cpu_threads))

        self.index = _SafetensorsExpertIndex()
        self._custom_loader = loader_fn
        # Registered in-memory / mock backing store fallback when loader_fn is omitted
        self._backing_store: Dict[Tuple[int, int], Dict[str, mx.array]] = {}

        # Resident LRU cache: key=(layer_idx, expert_idx) -> {proj_name: mx.array}
        self._slots: "OrderedDict[Tuple[int, int], Dict[str, mx.array]]" = OrderedDict()
        self._slot_bytes: Dict[Tuple[int, int], int] = {}
        self._freq: Dict[Tuple[int, int], int] = {}
        self._pinned: set[Tuple[int, int]] = set()
        self._inflight: Dict[Tuple[int, int], concurrent.futures.Future] = {}
        self._prefetched_keys: set[Tuple[int, int]] = set()
        self._resident_bytes: int = 0

        # Telemetry
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._prefetches: int = 0
        self._prefetch_hits: int = 0
        self._ssd_bytes_read: int = 0

        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.cpu_threads,
            thread_name_prefix="whizzfer-moe-prefetch",
        )
        self._attached_originals: List[Tuple[nn.Module, Type]] = []

    def register_safetensors_layer(
        self,
        file_path: Union[str, Path],
        layer_idx: int,
        proj_keys: Dict[str, str],
    ) -> int:
        """Index a safetensors file on SSD for per-expert byte-slice streaming."""
        if self.ssd_budget_bytes is not None:
            fsize = os.path.getsize(file_path)
            if fsize > self.ssd_budget_bytes:
                raise ValueError(
                    f"SSD shard {file_path} ({fsize} bytes) exceeds ssd_budget_bytes "
                    f"({self.ssd_budget_bytes} bytes)."
                )
        return self.index.register_safetensors_file(file_path, layer_idx, proj_keys)

    def register_expert_tensors(
        self,
        layer_idx: int,
        expert_idx: int,
        tensors: Dict[str, mx.array],
    ) -> None:
        """Register an expert's weights directly into the backing store (for testing / spill staging)."""
        with self._lock:
            self._backing_store[(layer_idx, expert_idx)] = tensors

    def _load_from_backing(self, key: Tuple[int, int]) -> Tuple[Dict[str, mx.array], int]:
        layer_idx, expert_idx = key
        if self._custom_loader is not None:
            return self._custom_loader(layer_idx, expert_idx)
        if self.index.has_expert(layer_idx, expert_idx):
            return self.index.read_expert(layer_idx, expert_idx)
        if key in self._backing_store:
            tensors = self._backing_store[key]
            nbytes = sum(int(t.nbytes) for t in tensors.values() if isinstance(t, mx.array))
            return tensors, nbytes
        raise KeyError(f"Expert {key} not registered in MoESlotPool.")

    def _maybe_update_pins_locked(self) -> None:
        """Promote high-frequency experts into the pinned hot set up to ``pin_limit``."""
        if self.pin_limit <= 0:
            return
        candidates = [
            (self._freq.get(k, 0), k)
            for k in self._slots.keys()
            if self._freq.get(k, 0) >= self.pin_min_hits
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        self._pinned = {k for _, k in candidates[: self.pin_limit]}

    def _evict_if_needed_locked(self, incoming_bytes: int) -> None:
        """Evict least-recently-used non-pinned experts until capacity & RAM budgets hold."""
        def _over_budget() -> bool:
            if len(self._slots) >= self.max_slots:
                return True
            if (
                self.ram_budget_bytes is not None
                and len(self._slots) > 0
                and (self._resident_bytes + incoming_bytes) > self.ram_budget_bytes
            ):
                return True
            return False

        while _over_budget():
            victim = None
            for k in self._slots.keys():
                if k not in self._pinned:
                    victim = k
                    break
            if victim is None:
                # All slots pinned: evict the least-frequent pinned slot
                victim = min(self._slots.keys(), key=lambda k: self._freq.get(k, 0))
                self._pinned.discard(victim)
            self._slots.pop(victim, None)
            self._resident_bytes -= self._slot_bytes.pop(victim, 0)
            self._prefetched_keys.discard(victim)
            self._evictions += 1

    def _insert_slot_locked(
        self,
        key: Tuple[int, int],
        tensors: Dict[str, mx.array],
        nbytes: int,
        *,
        from_prefetch: bool = False,
    ) -> None:
        if key in self._slots:
            self._slots.move_to_end(key)
            return
        self._evict_if_needed_locked(nbytes)
        self._slots[key] = tensors
        self._slot_bytes[key] = nbytes
        self._resident_bytes += nbytes
        if from_prefetch:
            self._prefetched_keys.add(key)
        self._maybe_update_pins_locked()

    def prefetch_experts(self, layer_idx: int, expert_ids: Iterable[int]) -> int:
        """Submit asynchronous background SSD loads for predicted upcoming experts."""
        submitted = 0
        for e_id in expert_ids:
            key = (int(layer_idx), int(e_id))
            with self._lock:
                if key in self._slots or key in self._inflight:
                    continue
                self._prefetches += 1

                def _job(k: Tuple[int, int] = key) -> Tuple[Dict[str, mx.array], int]:
                    tensors, nbytes = self._load_from_backing(k)
                    with self._lock:
                        self._ssd_bytes_read += nbytes
                        self._insert_slot_locked(k, tensors, nbytes, from_prefetch=True)
                        self._inflight.pop(k, None)
                    return tensors, nbytes

                self._inflight[key] = self._executor.submit(_job)
                submitted += 1
        return submitted

    def predict_and_prefetch_next_layer(
        self,
        next_layer_idx: int,
        next_router_gate: Callable[[mx.array], mx.array],
        hidden_states: mx.array,
        top_k: int,
    ) -> List[int]:
        """Router lookahead: predict layer ``L+1`` top-K experts and prefetch them on CPU."""
        # Use current hidden state as fast lookahead proxy into next layer's router
        gate_logits = next_router_gate(hidden_states)
        k = min(int(top_k), int(gate_logits.shape[-1]))
        top_inds = mx.argpartition(gate_logits, kth=-k, axis=-1)[..., -k:]
        mx.eval(top_inds)
        flat = [int(i) for i in top_inds.reshape(-1).tolist()]
        unique_ids = sorted(set(flat))
        self.prefetch_experts(next_layer_idx, unique_ids)
        return unique_ids

    def get_expert(self, layer_idx: int, expert_idx: int) -> Dict[str, mx.array]:
        """Fetch an expert's weights from GPU slot cache, awaiting prefetch or reading SSD."""
        key = (int(layer_idx), int(expert_idx))
        inflight_fut: Optional[concurrent.futures.Future] = None

        with self._lock:
            self._freq[key] = self._freq.get(key, 0) + 1
            if key in self._slots:
                self._hits += 1
                if key in self._prefetched_keys:
                    self._prefetch_hits += 1
                    self._prefetched_keys.discard(key)
                self._slots.move_to_end(key)
                self._maybe_update_pins_locked()
                return self._slots[key]
            inflight_fut = self._inflight.get(key)

        if inflight_fut is not None:
            tensors, _ = inflight_fut.result()
            with self._lock:
                self._hits += 1
                self._prefetch_hits += 1
                self._prefetched_keys.discard(key)
                if key in self._slots:
                    self._slots.move_to_end(key)
                self._maybe_update_pins_locked()
            return tensors

        # Synchronous cache miss: read expert byte slice from SSD
        tensors, nbytes = self._load_from_backing(key)
        with self._lock:
            self._misses += 1
            self._ssd_bytes_read += nbytes
            self._insert_slot_locked(key, tensors, nbytes, from_prefetch=False)
        return tensors

    def attach_to_switch_mlp(
        self,
        model: nn.Module,
        *,
        enable_lookahead: bool = True,
    ) -> int:
        """Attach this slot pool to ``SwitchGLU`` / ``SwitchMLP`` modules in ``model``.

        Wraps MoE layer calls so routed expert indices are served through the
        slot pool and (when ``enable_lookahead=True``) triggers background
        router-lookahead prefetching for layer ``L+1`` while layer ``L`` runs.
        """
        inner = _resolve_inner_backbone(model)
        layers = getattr(inner, "layers", [])
        pool = self

        # Identify MoE blocks and their routers across layers
        moe_entries: List[Tuple[int, nn.Module, nn.Module]] = []
        for idx, layer in enumerate(layers):
            if layer is None:
                continue
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            sw = getattr(mlp, "switch_mlp", None) or getattr(mlp, "experts", None)
            if sw is not None and hasattr(sw, "gate_proj") and hasattr(sw, "down_proj"):
                moe_entries.append((idx, mlp, sw))

        # Map each MoE layer to the next MoE layer's router for lookahead
        next_router_map: Dict[int, Tuple[int, Callable, int]] = {}
        for pos in range(len(moe_entries) - 1):
            cur_idx, _, _ = moe_entries[pos]
            nxt_idx, nxt_mlp, _ = moe_entries[pos + 1]
            gate = getattr(nxt_mlp, "gate", None)
            top_k = int(getattr(nxt_mlp, "top_k", 2))
            if callable(gate):
                next_router_map[cur_idx] = (nxt_idx, gate, top_k)

        attached = 0
        for layer_idx, _, sw in moe_entries:
            orig_cls = type(sw)
            lookahead_info = next_router_map.get(layer_idx) if enable_lookahead else None

            def _make_sw_call(
                l_idx: int,
                base_cls: Type,
                la_info: Optional[Tuple[int, Callable, int]],
            ):
                def _spilled_call(self_sw, x: mx.array, indices: mx.array) -> mx.array:
                    # 1. Trigger router lookahead for layer L+1 while layer L executes
                    if la_info is not None:
                        nxt_idx, nxt_gate, nxt_k = la_info
                        try:
                            pool.predict_and_prefetch_next_layer(nxt_idx, nxt_gate, x, nxt_k)
                        except Exception:
                            pass

                    # 2. Ensure routed experts for this layer are resident in the slot pool
                    mx.eval(indices)
                    routed_ids = sorted(set(int(i) for i in indices.reshape(-1).tolist()))
                    have_all_in_pool = all(
                        pool.index.has_expert(l_idx, e_id)
                        or (l_idx, e_id) in pool._backing_store
                        or pool._custom_loader is not None
                        for e_id in routed_ids
                    )

                    if not have_all_in_pool:
                        return base_cls.__call__(self_sw, x, indices)

                    # Compute exact SwiGLU output directly from resident GPU slot tensors
                    # x: (B, L, D), indices: (B, L, K) -> out: (B, L, K, D)
                    expert_weights = {e_id: pool.get_expert(l_idx, e_id) for e_id in routed_ids}
                    B, L, D = x.shape
                    K = indices.shape[-1]
                    ind_list = indices.tolist()
                    rows_out = []
                    for b in range(B):
                        seq_out = []
                        for t in range(L):
                            tok_x = x[b : b + 1, t, :]  # (1, D)
                            k_outs = []
                            for k_i in range(K):
                                e_id = int(ind_list[b][t][k_i])
                                ew = expert_weights[e_id]
                                gate_v = tok_x @ ew["gate_proj"].T
                                up_v = tok_x @ ew["up_proj"].T
                                act = nn.silu(gate_v) * up_v
                                down_v = act @ ew["down_proj"].T
                                k_outs.append(down_v)
                            seq_out.append(mx.stack(k_outs, axis=1))  # (1, K, D)
                        rows_out.append(mx.concatenate(seq_out, axis=0))  # (L, K, D)
                    return mx.stack(rows_out, axis=0)  # (B, L, K, D)

                return _spilled_call

            wrapped_cls = type(
                f"{orig_cls.__name__}SlotSpill",
                (orig_cls,),
                {"__call__": _make_sw_call(layer_idx, orig_cls, lookahead_info)},
            )
            sw.__class__ = wrapped_cls
            self._attached_originals.append((sw, orig_cls))
            attached += 1

        return attached

    def detach(self) -> None:
        """Restore all wrapped ``SwitchGLU`` / ``SwitchMLP`` modules."""
        for sw, orig_cls in self._attached_originals:
            sw.__class__ = orig_cls
        self._attached_originals.clear()

    def wait_prefetches(self) -> None:
        """Block until all currently queued background prefetches finish."""
        with self._lock:
            futs = list(self._inflight.values())
        for f in futs:
            f.result()

    def stats(self) -> Dict[str, Any]:
        """Return live SlotStream cache and SSD telemetry."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = float(self._hits) / float(total) if total > 0 else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "resident_slots": len(self._slots),
                "max_slots": self.max_slots,
                "pinned_slots": len(self._pinned),
                "evictions": self._evictions,
                "prefetches": self._prefetches,
                "prefetch_hits": self._prefetch_hits,
                "ssd_bytes_read": self._ssd_bytes_read,
                "resident_bytes": self._resident_bytes,
            }

    def close(self) -> None:
        """Detach model hooks, shut down prefetch workers, and close SSD mmaps."""
        self.detach()
        self._executor.shutdown(wait=True)
        self.index.close()

    def __enter__(self) -> "MoESlotPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "CacheSnapshot",
    "can_rollback_caches",
    "snapshot_caches",
    "restore_caches",
    "StatelessLogitsProcessorGuard",
    "SpeculativeStats",
    "distributed_speculative_generate",
    "DFlash2Runner",
    "detect_mtp_support",
    "MTPRunner",
    "async_chunked_prefill_pp",
    "check_dense_spill_guardrail",
    "MoESlotPool",
]
