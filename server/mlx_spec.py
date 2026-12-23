"""Dual-cache speculative decoding & zero-RAM prompt-lookup n-gram engine for Whizzfer MLX.

Breaks past the single-token Apple Silicon memory-bandwidth ceiling by producing
multiple lossless tokens per target forward pass via:
  1. ``PromptLookupNgram``: O(1) incremental CPU suffix index over prompt + generated
     tokens (0 extra GPU RAM, <0.05 ms lookup). Massive speedups on code edits,
     refactoring, RAG, JSON, and multi-turn chat.
  2. Dual-cache draft-model speculation (e.g. ``Qwen3.5-0.8B-4bit`` -> ``Qwen3.5-9B-MLX-4bit``
     or ``Qwen3.5-35B-A3B``) with:
       - Zero-replay ``GatedDeltaNet`` / ``ArraysCache`` speculative transactions
         (``mlx_gdn_checkpoint.py``) eliminating the 2nd target/draft replay pass.
       - Zero-sync GPU-pipelined draft + target verify bursts with ``@mx.compile``
         reductions (one single ``mx.eval`` across K draft steps + target verify!).
       - Full multi-turn prefix cache reuse for BOTH target and draft models.
  3. Hybrid cascade (``auto``): tries instant zero-RAM n-gram spans first, lazily
     batch-syncing the draft cache when falling back to the neural draft model.

All modes are 100% lossless:
  - ``temp == 0`` (greedy): exact argmax verification.
  - ``temp > 0``: Leviathan et al. residual rejection sampling for draft models, and
    exact per-position target draw verification for n-gram candidates.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    RotatingKVCache,
    can_trim_prompt_cache,
    make_prompt_cache,
)
from mlx_lm.sample_utils import LogitsProcessor, Sampler, greedy_sampler

try:
    from mlx_lm.generate import maybe_quantize_kv_cache as _maybe_quantize_kv_cache
except Exception:
    _maybe_quantize_kv_cache = None

try:
    from cluster.fastpaths import (
        CacheSnapshot,
        StatelessLogitsProcessorGuard,
        _cow_handle,
        _evaluate_speculative_acceptance,
        can_rollback_caches,
        restore_caches,
        snapshot_caches,
    )
except ImportError:
    from server.cluster.fastpaths import (
        CacheSnapshot,
        StatelessLogitsProcessorGuard,
        _cow_handle,
        _evaluate_speculative_acceptance,
        can_rollback_caches,
        restore_caches,
        snapshot_caches,
    )

try:
    import mlx_gdn_checkpoint as _gdn_ckpt
except ImportError:
    from server import mlx_gdn_checkpoint as _gdn_ckpt


@mx.compile
def _compiled_argmax_u32(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1).astype(mx.uint32)


@mx.compile
def _compiled_log_softmax(logits: mx.array) -> mx.array:
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


DEFAULT_PREFILL_STEP_SIZE = 2048
DEFAULT_DRAFT_PREFILL_MAX_TOKENS = 16384


@dataclass
class SpecDecodeReport:
    """Per-request telemetry for speculative / n-gram decoding."""

    mode: str = "plain"
    proposed: int = 0
    accepted: int = 0
    passes: int = 0
    ngram_proposed: int = 0
    ngram_accepted: int = 0
    ngram_hits: int = 0
    draft_proposed: int = 0
    draft_accepted: int = 0
    draft_steps: int = 0
    rollbacks: int = 0
    replays: int = 0
    zero_replay_commits: int = 0
    skipped_low_conf: int = 0
    draft_skipped_large_prefill: bool = False
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    committed_gen_tokens: List[int] = field(default_factory=list)

    @property
    def accept_rate(self) -> float:
        return (self.accepted / self.proposed) if self.proposed > 0 else 0.0

    def to_drafting_dict(self, total_out: int) -> Dict[str, Any]:
        rate = self.accept_rate
        out: Dict[str, Any] = {
            "mode": self.mode,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "passes": self.passes,
            "accept_rate": rate,
            "drafts_kept": rate,
            "tokens_per_pass": (total_out / max(self.passes, 1)) if total_out > 0 else 0.0,
            "ngram_hits": self.ngram_hits,
            "ngram_accepted": self.ngram_accepted,
            "draft_accepted": self.draft_accepted,
            "rollbacks": self.rollbacks,
            "replays": self.replays,
            "zero_replay_commits": self.zero_replay_commits,
        }
        if self.draft_skipped_large_prefill:
            out["draft_skipped_large_prefill"] = True
        return out


class PromptLookupNgram:
    """Zero-RAM incremental suffix/n-gram table over prompt + generated token IDs.

    Maintains `(latest_end, prev_end)` for each n-gram length `n` in `[min_n, max_n]`.
    Appending a token is O(max_n - min_n + 1), and proposing up to `k` candidate
    continuation tokens is an O(1) dictionary lookup (< 0.05 ms on CPU).
    """

    def __init__(
        self,
        tokens: Optional[Sequence[int]] = None,
        *,
        min_n: int = 2,
        max_n: int = 4,
    ):
        self.min_n = max(1, int(min_n))
        self.max_n = max(self.min_n, int(max_n))
        self.tokens: List[int] = []
        self._idx: Dict[int, Dict[Tuple[int, ...], Tuple[int, int]]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }
        if tokens:
            self.extend(tokens)

    def _record_end(self, end_pos: int) -> None:
        toks = self.tokens
        for n in range(self.min_n, self.max_n + 1):
            if end_pos >= n:
                key = tuple(toks[end_pos - n : end_pos])
                table = self._idx[n]
                prev = table.get(key)
                if prev is None:
                    table[key] = (end_pos, -1)
                elif prev[0] != end_pos:
                    table[key] = (end_pos, prev[0])

    def append(self, tok: int) -> None:
        self.tokens.append(int(tok))
        self._record_end(len(self.tokens))

    def extend(self, new_tokens: Iterable[int]) -> None:
        for t in new_tokens:
            self.tokens.append(int(t))
            self._record_end(len(self.tokens))

    def propose(
        self,
        k: int,
        *,
        min_match_n: Optional[int] = None,
        exclude_tokens: Optional[Set[int]] = None,
    ) -> Tuple[List[int], int]:
        """Return `(candidate_tokens, matched_ngram_len)` from the most recent prior match."""
        k = int(k)
        cur_len = len(self.tokens)
        floor_n = max(self.min_n, int(min_match_n)) if min_match_n is not None else self.min_n
        if k <= 0 or cur_len < floor_n:
            return [], 0

        toks = self.tokens
        for n in range(self.max_n, floor_n - 1, -1):
            if cur_len < n:
                continue
            key = tuple(toks[cur_len - n : cur_len])
            hit = self._idx[n].get(key)
            if hit is None:
                continue
            latest, prev = hit
            start = latest if latest < cur_len else prev
            if start < 0 or start >= cur_len:
                continue
            end = min(cur_len, start + k)
            cand = toks[start:end]
            if exclude_tokens:
                trimmed: List[int] = []
                for t in cand:
                    if t in exclude_tokens:
                        break
                    trimmed.append(t)
                cand = trimmed
            if cand:
                return cand, n
        return [], 0


def _extract_logits(out: Any) -> mx.array:
    """Support both mlx-lm (raw mx.array) and mlx-vlm LanguageModel (LanguageModelOutput.logits)."""
    return out.logits if hasattr(out, "logits") else out


def _cache_has_recurrent(caches: Sequence[Any]) -> bool:
    for c in caches:
        if c is None:
            continue
        if isinstance(c, ArraysCache) or type(c).__name__ == "ArraysCache":
            return True
        is_trim = getattr(c, "is_trimmable", None)
        if callable(is_trim) and not is_trim():
            return True
    return False


def _eos_id_set(tokenizer: Any, explicit: Optional[Iterable[int]] = None) -> Set[int]:
    out: Set[int] = set()
    if explicit is not None:
        for x in explicit:
            if x is not None:
                out.add(int(x))
    for attr in ("eos_token_ids",):
        v = getattr(tokenizer, attr, None)
        if v:
            for x in v:
                if x is not None:
                    out.add(int(x))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        if isinstance(eos_id, (list, tuple, set)):
            out.update(int(x) for x in eos_id if x is not None)
        else:
            out.add(int(eos_id))
    return out


def _prefill_chunks(
    model: nn.Module,
    tokens: mx.array,
    cache: List[Any],
    *,
    step_size: int = DEFAULT_PREFILL_STEP_SIZE,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = 0,
    on_progress: Optional[Callable[[int, int], None]] = None,
    on_checkpoint: Optional[Callable[[List[Any]], None]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
) -> mx.array:
    """Prefill `tokens[:-1]` into `cache` in bounded chunks and return final anchor `tokens[-1:]`."""
    total = max(0, int(tokens.size) - 1)
    # The next turn can replace the generation suffix (e.g. Qwen's
    # <think> and newline). Leave four tokens, including the decode anchor,
    # outside a single recurrent checkpoint. Pure KV caches can trim directly.
    checkpoint_at = 0
    if on_checkpoint and any(type(c).__name__ == "ArraysCache" for c in cache):
        checkpoint_at = max(0, int(tokens.size) - 4)
        if checkpoint_at == 0:
            # A repeated prompt may have only the suffix left. Save the
            # restored prefix again before the first step advances it.
            on_checkpoint(cache)
    done = 0
    rem = tokens
    while rem.size > 1:
        if should_abort is not None and should_abort():
            break
        step = min(step_size, int(rem.size) - 1)
        if done < checkpoint_at:
            step = min(step, checkpoint_at - done)
        model(rem[:step][None], cache=cache)
        if kv_bits is not None and _maybe_quantize_kv_cache is not None:
            _maybe_quantize_kv_cache(
                cache,
                quantized_kv_start=quantized_kv_start,
                kv_group_size=kv_group_size,
                kv_bits=kv_bits,
            )
        mx.eval([c.state for c in cache])
        rem = rem[step:]
        done += step
        if done == checkpoint_at and on_checkpoint:
            on_checkpoint(cache)
        if on_progress is not None:
            on_progress(done, total)
    return rem


def _verify_ngram_candidates(
    target_logits: mx.array,
    cand_ids: List[int],
    *,
    sampler: Sampler,
    is_greedy: bool,
) -> Tuple[int, int]:
    """100% lossless verification for distribution-free prompt-lookup n-gram candidates."""
    k = len(cand_ids)
    if is_greedy:
        preds = _compiled_argmax_u32(target_logits)
        mx.eval(preds)
        pred_list = [int(t) for t in preds.tolist()]
        n_acc = 0
        while n_acc < k and pred_list[n_acc] == cand_ids[n_acc]:
            n_acc += 1
        return n_acc, pred_list[n_acc]

    logprobs = _compiled_log_softmax(target_logits)
    sampled_list: List[int] = []
    try:
        sampled = sampler(logprobs)
        mx.eval(sampled)
        s_py = sampled.tolist()
        if isinstance(s_py, list) and len(s_py) == k + 1:
            sampled_list = [int(t) for t in s_py]
    except Exception:
        sampled_list = []

    if not sampled_list:
        for i in range(k + 1):
            s_i = sampler(logprobs[i : i + 1])
            mx.eval(s_i)
            sampled_list.append(int(s_i.item()))

    n_acc = 0
    while n_acc < k and sampled_list[n_acc] == cand_ids[n_acc]:
        n_acc += 1
    return n_acc, sampled_list[n_acc]


def speculative_generate_tokens(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    tail_ids: Optional[Sequence[int]] = None,
    prompt_cache: Optional[List[Any]] = None,
    draft_model: Optional[nn.Module] = None,
    draft_cache: Optional[List[Any]] = None,
    draft_tail_ids: Optional[Sequence[int]] = None,
    mode: str = "auto",
    num_draft_tokens: int = 5,
    ngram_draft_tokens: int = 8,
    min_ngram: int = 2,
    max_ngram: int = 5,
    draft_confidence_threshold: Optional[float] = None,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[Sequence[LogitsProcessor]] = None,
    temp: float = 0.0,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    prefill_step_size: int = DEFAULT_PREFILL_STEP_SIZE,
    draft_prefill_max_tokens: int = DEFAULT_DRAFT_PREFILL_MAX_TOKENS,
    on_prefill_progress: Optional[Callable[[int, int], None]] = None,
    on_prefill_done: Optional[Callable[[], None]] = None,
    on_checkpoint: Optional[Callable[[List[Any]], None]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    seed: Optional[int] = None,
    eos_token_ids: Optional[Iterable[int]] = None,
    report: Optional[SpecDecodeReport] = None,
) -> Generator[Tuple[int, bool, str], None, SpecDecodeReport]:
    """Generate `(token_id, from_draft, source)` tuples using zero-replay spec &/or n-gram lookup.

    Both `prompt_cache` and `draft_cache` are updated in place and left strictly synced
    with the emitted token stream (so multi-turn session caching remains exact).
    """
    rep = report if report is not None else SpecDecodeReport()
    is_greedy = (float(temp) <= 1e-6) or (sampler is None) or (sampler is greedy_sampler)
    active_sampler = greedy_sampler if is_greedy else sampler
    lp_guard = StatelessLogitsProcessorGuard(logits_processors)
    has_lp = bool(lp_guard._processors)
    rng = np.random.default_rng(int(seed) if seed is not None else int(time.time_ns() & 0xFFFFFFFF))
    eos_set = _eos_id_set(tokenizer, eos_token_ids)

    full_prompt = [int(t) for t in prompt_ids]
    target_tail = [int(t) for t in (tail_ids if tail_ids is not None else full_prompt)]
    if not target_tail:
        return rep

    mode_l = str(mode or "auto").strip().lower()
    use_draft = (draft_model is not None) and (int(num_draft_tokens) > 0) and mode_l in ("auto", "hybrid", "spec", "draft")
    use_ngram = (int(ngram_draft_tokens) > 0) and mode_l in ("auto", "hybrid", "ngram")

    model_cache = prompt_cache if prompt_cache is not None else make_prompt_cache(model)
    if not can_rollback_caches(model_cache):
        raise ValueError("Target model cache does not support rollback.")
    target_recurrent = _cache_has_recurrent(model_cache)
    target_zero_replay = _gdn_ckpt.supports_zero_replay_speculation(model_cache)
    # Needs costly 2nd replay pass ONLY if recurrent AND zero-replay checkpointing is unavailable
    target_replay_costly = target_recurrent and not target_zero_replay

    d_cache = None
    d_tail: List[int] = []
    if use_draft:
        d_tail = [int(t) for t in (draft_tail_ids if draft_tail_ids is not None else target_tail)]
        max_dp = int(draft_prefill_max_tokens)
        if max_dp > 0 and (len(target_tail) > max_dp or len(d_tail) > max_dp):
            # Skip redundant neural draft prefill on large cold prompts and fall back to zero-RAM n-gram lookup
            use_draft = False
            d_cache = None
            d_tail = []
            rep.draft_skipped_large_prefill = True
            if int(ngram_draft_tokens) > 0:
                use_ngram = True
        else:
            d_cache = draft_cache if draft_cache is not None else make_prompt_cache(draft_model)
            if not can_rollback_caches(d_cache):
                use_draft = False
                d_cache = None
                d_tail = []

    if use_draft and use_ngram:
        rep.mode = "hybrid"
    elif use_draft:
        rep.mode = "spec"
    elif use_ngram:
        rep.mode = "ngram"
    else:
        rep.mode = "plain"

    # Seed zero-RAM n-gram lookup with the FULL prompt (including reused prefix!)
    ngram_index: Optional[PromptLookupNgram] = None
    if use_ngram:
        eff_min_n = max(int(min_ngram), 4 if target_replay_costly else (3 if target_recurrent else 2))
        eff_max_n = max(eff_min_n, max(int(max_ngram), 5 if target_recurrent else 4))
        ngram_index = PromptLookupNgram(full_prompt, min_n=eff_min_n, max_n=eff_max_n)

    # When zero-replay is active on greedy mode without stateful logits processors, we run the
    # zero-sync GPU-pipelined draft + verify fast-path (ZERO CPU<->GPU stalls inside the draft loop!).
    use_pipelined_greedy = (
        is_greedy
        and not has_lp
        and not target_replay_costly
        and (draft_confidence_threshold is None or float(draft_confidence_threshold) <= 0.0)
    )

    if draft_confidence_threshold is None:
        chain_conf_thresh = 0.65 if target_replay_costly else 0.0
        first_conf_thresh = 0.72 if target_replay_costly else 0.0
    else:
        chain_conf_thresh = float(draft_confidence_threshold)
        first_conf_thresh = float(draft_confidence_threshold) if target_replay_costly else 0.0

    # Prefill un-cached prompt tails into target (and draft) caches
    t_pf0 = time.perf_counter()
    target_prefill_total = max(0, len(target_tail) - 1)
    y = _prefill_chunks(
        model,
        mx.array(target_tail, dtype=mx.uint32),
        model_cache,
        step_size=prefill_step_size,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        on_progress=on_prefill_progress,
        on_checkpoint=on_checkpoint,
        should_abort=should_abort,
    )
    if should_abort is not None and should_abort():
        return rep

    draft_pending: List[int] = []
    if use_draft and d_cache is not None:
        if d_tail:
            draft_cb = (
                (lambda _d, _t: on_prefill_progress(target_prefill_total, target_prefill_total))
                if on_prefill_progress is not None
                else None
            )
            dy_arr = _prefill_chunks(
                draft_model,
                mx.array(d_tail, dtype=mx.uint32),
                d_cache,
                step_size=prefill_step_size,
                on_progress=draft_cb,
                on_checkpoint=on_checkpoint,
                should_abort=should_abort,
            )
            if should_abort is not None and should_abort():
                return rep
            draft_pending = [int(dy_arr.item())]
        else:
            draft_pending = [int(y.item())]
    t_pf1 = time.perf_counter()
    rep.prompt_tps = max(1, len(target_tail)) / max(t_pf1 - t_pf0, 1e-6)
    if on_prefill_done is not None:
        on_prefill_done()
    if should_abort is not None and should_abort():
        return rep

    y_tok_id = target_tail[-1]
    y_is_generated = False

    history_tokens = mx.array(full_prompt[:-1], dtype=mx.uint32) if len(full_prompt) > 1 else mx.array([], dtype=mx.uint32)
    max_draft_k = max(0, int(num_draft_tokens))
    max_ngram_k = max(0, int(ngram_draft_tokens))
    cur_draft_k = max_draft_k
    hybrid_min_ngram_span = 3 if target_recurrent else 2
    draft_cooldown = 0
    consec_draft_replays = 0

    ntoks = 0
    t_gen0: Optional[float] = None

    while ntoks < max_tokens:
        rem_budget = max_tokens - ntoks
        cand_ids: List[int] = []
        cand_vec: Optional[mx.array] = None
        cand_source = "target"
        draft_lps: Optional[List[mx.array]] = None
        draft_snap: Optional[CacheSnapshot] = None
        draft_step_snaps: Optional[List[CacheSnapshot]] = None
        draft_step_pending: Optional[mx.array] = None
        d_fed_tokens = 0
        pipelined_k = 0

        # ---- Step A: Try zero-RAM prompt-lookup n-gram first (< 0.05 ms CPU)
        if ngram_index is not None and max_ngram_k > 0 and rem_budget > 1:
            k_ng = min(max_ngram_k, rem_budget - 1)
            ng_cands, _matched_n = ngram_index.propose(k_ng, exclude_tokens=eos_set)
            if ng_cands and (not use_draft or len(ng_cands) >= hybrid_min_ngram_span):
                cand_ids = ng_cands
                cand_source = "ngram"
                rep.ngram_hits += 1

        # ---- Step B: Neural draft model
        if draft_cooldown > 0:
            draft_cooldown -= 1
        if not cand_ids and draft_cooldown == 0 and use_draft and d_cache is not None and cur_draft_k > 0 and rem_budget > 1:
            k_dr = min(cur_draft_k, rem_budget - 1)
            draft_snap = snapshot_caches(d_cache)
            draft_step_pending = mx.array(draft_pending, dtype=mx.uint32)
            cur_dy = draft_step_pending

            if use_pipelined_greedy:
                # ZERO-SYNC GPU-PIPELINED DRAFT BURST:
                # No mx.eval() inside this loop! All K draft steps + lazy COW per-step cache
                # snapshots queue directly onto Metal ahead of the target verification pass.
                d_tok_arrs: List[mx.array] = []
                step_snaps: List[CacheSnapshot] = []
                for _step_i in range(k_dr):
                    d_logits = _extract_logits(draft_model(cur_dy[None], cache=d_cache))[:, -1, :]
                    d_fed_tokens += int(cur_dy.size)
                    step_snaps.append(snapshot_caches(d_cache))
                    d_tok = _compiled_argmax_u32(d_logits)  # shape (1,) uint32 on GPU
                    d_tok_arrs.append(d_tok)
                    cur_dy = d_tok
                cand_vec = mx.concatenate(d_tok_arrs, axis=0)  # shape (k_dr,) uint32 on GPU
                mx.async_eval(cand_vec)
                draft_step_snaps = step_snaps
                cand_source = "draft"
                pipelined_k = k_dr
                rep.draft_steps += 1
            else:
                draft_hist = _cow_handle(history_tokens)
                chain_p = 1.0
                d_ids: List[int] = []
                d_lps: List[mx.array] = []
                step_snaps = []

                for step_i in range(k_dr):
                    d_logits = _extract_logits(draft_model(cur_dy[None], cache=d_cache))[:, -1, :]
                    d_fed_tokens += int(cur_dy.size)
                    step_snaps.append(snapshot_caches(d_cache))
                    if has_lp:
                        draft_hist = (
                            mx.concatenate([draft_hist, cur_dy])
                            if draft_hist.size > 0
                            else cur_dy
                        )
                        d_logits = lp_guard.apply(draft_hist, d_logits, isolated=True)

                    if is_greedy:
                        if chain_conf_thresh > 0.0 or first_conf_thresh > 0.0:
                            d_lp = _compiled_log_softmax(d_logits)
                            d_tok = _compiled_argmax_u32(d_lp)
                            top_p_arr = mx.exp(mx.max(d_lp, axis=-1))
                            mx.eval(d_tok, top_p_arr)
                            p_i = float(top_p_arr.item())
                        else:
                            d_tok = _compiled_argmax_u32(d_logits)
                            mx.eval(d_tok)
                            p_i = 1.0
                        tok_int = int(d_tok.item())
                        if step_i == 0 and p_i < first_conf_thresh:
                            rep.skipped_low_conf += 1
                            break
                        chain_p *= p_i
                        if step_i > 0 and chain_p < chain_conf_thresh:
                            break
                        d_ids.append(tok_int)
                        if tok_int in eos_set:
                            break
                        cur_dy = mx.array([tok_int], dtype=mx.uint32)
                    else:
                        d_lp = _compiled_log_softmax(d_logits)
                        d_tok = active_sampler(d_lp)
                        if chain_conf_thresh > 0.0 or first_conf_thresh > 0.0:
                            tok_p_arr = mx.exp(d_lp[0, d_tok[0]])
                            mx.eval(d_tok, d_lp, tok_p_arr)
                            p_i = float(tok_p_arr.item())
                        else:
                            mx.eval(d_tok, d_lp)
                            p_i = 1.0
                        tok_int = int(d_tok.item())
                        if step_i == 0 and p_i < first_conf_thresh:
                            rep.skipped_low_conf += 1
                            break
                        chain_p *= p_i
                        if step_i > 0 and chain_p < chain_conf_thresh:
                            break
                        d_ids.append(tok_int)
                        d_lps.append(d_lp.squeeze(0))
                        if tok_int in eos_set:
                            break
                        cur_dy = mx.array([tok_int], dtype=mx.uint32)

                if d_ids:
                    cand_ids = d_ids
                    cand_source = "draft"
                    draft_lps = d_lps if not is_greedy else None
                    draft_step_snaps = step_snaps
                    rep.draft_steps += 1
                else:
                    restore_caches(d_cache, draft_snap, trim_tokens=d_fed_tokens)
                    draft_snap = None
                    draft_step_pending = None

        # ---- Step C: Target forward pass (plain 1-token OR zero-replay K+1 verification!)
        k_prop = pipelined_k if cand_vec is not None else len(cand_ids)
        if k_prop > 0:
            if cand_vec is not None:
                verify_input = mx.concatenate([y, cand_vec])
            else:
                verify_input = mx.concatenate([y, mx.array(cand_ids, dtype=mx.uint32)])
        else:
            verify_input = y

        target_snap: Optional[CacheSnapshot] = None
        verify_tx: Optional[_gdn_ckpt.ZeroReplayTransaction] = None

        if k_prop > 0 and target_zero_replay:
            verify_tx = _gdn_ckpt.ZeroReplayTransaction(model_cache, block_len=k_prop + 1)
            if not target_recurrent:
                # Pure KVCache still fast-paths inside verify_tx.commit(); keep snapshot only if needed
                target_snap = None
            else:
                # Lightweight COW fallback snapshot only in case a non-GDN ArraysCache wasn't hooked
                target_snap = snapshot_caches(model_cache)
            with verify_tx:
                logits = _extract_logits(model(verify_input[None], cache=model_cache))
                logits = logits[:, -(k_prop + 1) :, :].squeeze(0)
        else:
            target_snap = snapshot_caches(model_cache) if k_prop > 0 else None
            logits = _extract_logits(model(verify_input[None], cache=model_cache))
            logits = logits[:, -(k_prop + 1) :, :].squeeze(0)

        if kv_bits is not None and _maybe_quantize_kv_cache is not None:
            _maybe_quantize_kv_cache(
                model_cache,
                quantized_kv_start=0,
                kv_group_size=kv_group_size,
                kv_bits=kv_bits,
            )

        if has_lp:
            logits, commit_lp = lp_guard.apply_verify_sequence(history_tokens, verify_input, logits)
        else:
            commit_lp = None

        # ---- Step D: Lossless acceptance evaluation (SINGLE mx.eval for pipelined greedy!)
        rep.passes += 1
        if k_prop == 0:
            if is_greedy:
                tok_arr = _compiled_argmax_u32(logits[0:1])
                mx.eval(tok_arr)
                bonus_tok = int(tok_arr.item())
            else:
                lp0 = _compiled_log_softmax(logits[0:1])
                tok_arr = active_sampler(lp0)
                mx.eval(tok_arr)
                bonus_tok = int(tok_arr.item())
            n_acc = 0
        elif cand_vec is not None:
            # Zero-sync pipelined greedy: evaluate draft_vec AND target_preds in ONE GPU sync!
            target_preds = _compiled_argmax_u32(logits)
            mx.eval(target_preds, cand_vec)
            cand_ids = [int(t) for t in cand_vec.tolist()]
            pred_list = [int(t) for t in target_preds.tolist()]
            n_acc = 0
            while n_acc < k_prop and pred_list[n_acc] == cand_ids[n_acc]:
                n_acc += 1
            bonus_tok = pred_list[n_acc]
            rep.proposed += k_prop
            rep.accepted += n_acc
            rep.draft_proposed += k_prop
            rep.draft_accepted += n_acc
        elif cand_source == "ngram":
            n_acc, bonus_tok = _verify_ngram_candidates(
                logits, cand_ids, sampler=active_sampler, is_greedy=is_greedy
            )
            rep.proposed += k_prop
            rep.accepted += n_acc
            rep.ngram_proposed += k_prop
            rep.ngram_accepted += n_acc
        else:
            target_logprobs = _compiled_log_softmax(logits)
            n_acc, bonus_tok, _ = _evaluate_speculative_acceptance(
                target_logprobs,
                cand_ids,
                draft_lps,
                sampler=active_sampler,
                greedy=is_greedy,
                rng=rng,
            )
            rep.proposed += k_prop
            rep.accepted += n_acc
            rep.draft_proposed += k_prop
            rep.draft_accepted += n_acc

        if commit_lp is not None:
            commit_lp(n_acc)

        if t_gen0 is None:
            t_gen0 = time.perf_counter()

        # ---- Step E: Determine exact tokens emitted (respect EOS & max_tokens)
        accepted_list = cand_ids[:n_acc]
        hit_eos = False
        emitted_count = 0
        emitted_pairs: List[Tuple[int, bool, str]] = []
        for tok in accepted_list:
            if ntoks + emitted_count >= max_tokens:
                break
            emitted_pairs.append((tok, True, cand_source))
            emitted_count += 1
            if tok in eos_set:
                hit_eos = True
                break
        if not hit_eos and (ntoks + emitted_count) < max_tokens:
            emitted_pairs.append((bonus_tok, False, "target"))
            emitted_count += 1
            if bonus_tok in eos_set:
                hit_eos = True

        emitted_acc = sum(1 for _, is_fd, _ in emitted_pairs if is_fd)
        keep_acc = min(n_acc, emitted_acc)
        emitted_bonus = any(not is_fd for _, is_fd, _ in emitted_pairs)
        kept_accepted = cand_ids[:keep_acc]

        # ---- Step F: O(1) Zero-Replay Target Commit / Rollback!
        if verify_tx is not None:
            ok_zero = verify_tx.commit(keep_acc + 1)
            if keep_acc < k_prop:
                rep.rollbacks += 1
                if ok_zero:
                    rep.zero_replay_commits += 1
                elif target_snap is not None:
                    rb = restore_caches(model_cache, target_snap, trim_tokens=k_prop - keep_acc)
                    if rb["needs_replay"]:
                        rep.replays += 1
                        accepted_prefix = verify_input[: keep_acc + 1]
                        model(accepted_prefix[None], cache=model_cache)
                        mx.eval([c.state for c in model_cache])
        elif k_prop > 0 and keep_acc < k_prop and target_snap is not None:
            rep.rollbacks += 1
            rb = restore_caches(model_cache, target_snap, trim_tokens=k_prop - keep_acc)
            if rb["needs_replay"]:
                rep.replays += 1
                accepted_prefix = verify_input[: keep_acc + 1]
                model(accepted_prefix[None], cache=model_cache)
                mx.eval([c.state for c in model_cache])

        if y_is_generated:
            rep.committed_gen_tokens.append(y_tok_id)
        if kept_accepted:
            rep.committed_gen_tokens.extend(kept_accepted)

        # ---- Step G: O(1) Zero-Replay Draft Cache Sync!
        if use_draft and d_cache is not None:
            if cand_source == "draft" and draft_snap is not None and draft_step_pending is not None:
                want_kept = int(draft_step_pending.size) + keep_acc
                if d_fed_tokens >= want_kept:
                    d_trim = d_fed_tokens - want_kept
                    if d_trim > 0:
                        if draft_step_snaps is not None and keep_acc < len(draft_step_snaps):
                            # O(1) zero-replay COW restore directly to post-step `keep_acc`!
                            restore_caches(d_cache, draft_step_snaps[keep_acc])
                        else:
                            drb = restore_caches(d_cache, draft_snap, trim_tokens=d_trim)
                            if drb["needs_replay"]:
                                if keep_acc > 0:
                                    d_replay = mx.concatenate(
                                        [draft_step_pending, mx.array(kept_accepted, dtype=mx.uint32)]
                                    )
                                else:
                                    d_replay = draft_step_pending
                                draft_model(d_replay[None], cache=d_cache)
                                mx.eval([c.state for c in d_cache])
                    draft_pending = [bonus_tok] if emitted_bonus else []
                else:
                    draft_pending = [cand_ids[-1], bonus_tok] if emitted_bonus else [cand_ids[-1]]
            else:
                if kept_accepted:
                    draft_pending.extend(kept_accepted)
                if emitted_bonus:
                    draft_pending.append(bonus_tok)

        # ---- Step H: Adaptive draft length (and replay cooldown ONLY when replays are costly)
        if cand_source == "draft" and max_draft_k >= 2:
            if keep_acc == k_prop:
                consec_draft_replays = 0
                if k_prop == cur_draft_k and cur_draft_k < max_draft_k:
                    cur_draft_k = min(max_draft_k, cur_draft_k + 1)
            elif target_replay_costly and keep_acc <= 1:
                consec_draft_replays += 1
                if consec_draft_replays >= 2:
                    draft_cooldown = min(6, 2 * consec_draft_replays)
                if cur_draft_k > 2:
                    cur_draft_k = max(2, cur_draft_k - 1)
            elif keep_acc == 0 and cur_draft_k > 2:
                cur_draft_k = max(2, cur_draft_k - 1)
            elif keep_acc >= 2 and cur_draft_k < max_draft_k:
                cur_draft_k = min(max_draft_k, cur_draft_k + 1)

        # Yield tokens to caller & update incremental n-gram table
        for tok, is_from_draft, src in emitted_pairs:
            ntoks += 1
            if ngram_index is not None:
                ngram_index.append(tok)
            yield tok, is_from_draft, src

        if kept_accepted:
            consumed = mx.concatenate([y, mx.array(kept_accepted, dtype=mx.uint32)])
        else:
            consumed = y
        history_tokens = (
            mx.concatenate([history_tokens, consumed])
            if history_tokens.size > 0
            else consumed
        )
        y = mx.array([bonus_tok], dtype=mx.uint32)
        y_tok_id = bonus_tok
        y_is_generated = True

        if hit_eos or ntoks >= max_tokens:
            break

    # Flush any buffered draft tokens except the final anchor so d_cache matches model_cache offset for next turn
    if use_draft and d_cache is not None and len(draft_pending) > 1:
        flush_arr = mx.array(draft_pending[:-1], dtype=mx.uint32)
        draft_model(flush_arr[None], cache=d_cache)
        mx.eval([c.state for c in d_cache])

    if t_gen0 is not None and ntoks > 0:
        rep.generation_tps = ntoks / max(time.perf_counter() - t_gen0, 1e-6)
    return rep
