"""Model sharding capability detection and flagship TP/PP adapters for Whizzfer Cluster.

Inspects runtime ``mlx-lm`` model instances (via MRO and signatures rather than
brittle string grepping) and provides:
  - Flagship Tensor Parallelism (TP) and Asymmetric Pipeline Parallelism (PP)
    for ``muse_glimmer`` (preserving scaleless embedding RMSNorm, gated
    attention output projection, per-layer heterogeneous sliding/global masks,
    tied embeddings across rank N-1 and rank 0, output_multiplier, and
    final_logit_softcapping).
  - Flagship Asymmetric PP for ``qwen3`` and ``llama`` (which already ship
    native TP ``.shard()`` in ``mlx-lm 0.32.2``).
  - Signature-aware native PP patching (handling models such as ``kimi_k3``
    whose ``pipeline(self, group)`` omits ``split=``).
  - Structurally validated generic PP fallback that refuses exotic/hybrid
    architectures instead of silently corrupting outputs.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_linear

from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, RotatingKVCache


# ---------------------------------------------------------------------------
# Distributed transport helpers (real mx.distributed.Group + mockable groups)
# ---------------------------------------------------------------------------


def _dist_send(x: mx.array, dst: int, group: Any) -> mx.array:
    """Send ``x`` to ``dst`` using ``mx.distributed.send`` or a custom mock group."""
    if group is not None and not isinstance(group, mx.distributed.Group) and hasattr(group, "send"):
        return group.send(x, dst)
    if group is not None:
        return mx.distributed.send(x, dst, group=group)
    return mx.distributed.send(x, dst)


def _dist_recv(
    shape: Tuple[int, ...],
    dtype: mx.Dtype,
    src: int,
    group: Any,
) -> mx.array:
    """Receive tensor of ``(shape, dtype)`` from ``src``."""
    if group is not None and not isinstance(group, mx.distributed.Group) and hasattr(group, "recv"):
        return group.recv(shape, dtype, src)
    if group is not None:
        return mx.distributed.recv(shape, dtype, src, group=group)
    return mx.distributed.recv(shape, dtype, src)


def _anchor_send_to_cache(cache: Optional[Sequence[Any]], sent: mx.array) -> None:
    """Tie the last local layer's cache state to ``sent`` so MLX evaluates the send."""
    if not cache:
        return
    last = cache[-1]
    if last is None:
        return
    if hasattr(last, "keys") and last.keys is not None:
        if isinstance(last.keys, tuple):
            # QuantizedKVCache stores a tuple of (q, scales, biases)
            last.keys = tuple(
                mx.depends(k, sent) if i == 0 else k
                for i, k in enumerate(last.keys)
            )
        else:
            last.keys = mx.depends(last.keys, sent)
    elif hasattr(last, "cache") and isinstance(last.cache, list) and len(last.cache) > 0:
        if last.cache[0] is not None:
            last.cache[0] = mx.depends(last.cache[0], sent)


def _anchor_dummy_output(
    batch_size: int,
    seq_len: int,
    dtype: mx.Dtype,
    sent: mx.array,
) -> mx.array:
    """Return a tiny placeholder tensor anchored to ``sent`` so ``mx.eval(out)`` flushes send."""
    dummy = mx.zeros((batch_size, seq_len, 1), dtype=dtype)
    return mx.depends(dummy, sent)


def _compute_reverse_split(
    num_layers: int,
    pipeline_size: int,
    pipeline_rank: int,
    split: Optional[Sequence[int]] = None,
) -> Tuple[int, int, List[int]]:
    """Compute ``PipelineMixin``-identical reverse-rank layer bounds.

    Rank ``pipeline_size - 1`` receives the earliest layers ``[0, split[-1])``
    and Rank ``0`` receives the final layers ``[num_layers - split[0], num_layers)``.
    """
    if pipeline_size <= 0:
        raise ValueError(f"pipeline_size must be positive, got {pipeline_size}")
    if not (0 <= pipeline_rank < pipeline_size):
        raise ValueError(
            f"pipeline_rank {pipeline_rank} out of bounds for size {pipeline_size}"
        )
    if split is None:
        base, extra = divmod(num_layers, pipeline_size)
        resolved_split = [base + (1 if r < extra else 0) for r in range(pipeline_size)]
    else:
        resolved_split = [int(s) for s in split]

    if len(resolved_split) != pipeline_size:
        raise ValueError(
            f"split has {len(resolved_split)} entries for group size {pipeline_size}"
        )
    if any(s <= 0 for s in resolved_split) or sum(resolved_split) != num_layers:
        raise ValueError(
            f"split {resolved_split} must be positive and sum to {num_layers} layers"
        )

    start_idx = sum(resolved_split[pipeline_rank + 1 :])
    end_idx = start_idx + resolved_split[pipeline_rank]
    return start_idx, end_idx, resolved_split


# ---------------------------------------------------------------------------
# Runtime model introspection helpers (MRO + signature based, no string grep)
# ---------------------------------------------------------------------------


def _safe_import_model_classes(module_path: str, class_names: Tuple[str, ...]) -> Tuple[Type, ...]:
    try:
        mod = __import__(module_path, fromlist=list(class_names))
    except Exception:
        return ()
    out: List[Type] = []
    for name in class_names:
        cls = getattr(mod, name, None)
        if isinstance(cls, type):
            out.append(cls)
    return tuple(out)


def _resolve_inner_backbone(model: nn.Module) -> nn.Module:
    """Return the transformer backbone holding ``embed_tokens`` / ``layers`` / ``pipeline``."""
    inner = getattr(model, "model", None)
    if inner is not None:
        # e.g. muse_spark: model.model.language_model holds layers & pipeline,
        # while model.model also proxies pipeline.
        if hasattr(inner, "pipeline") and callable(inner.pipeline):
            return inner
        lm_sub = getattr(inner, "language_model", None)
        if lm_sub is not None and (hasattr(lm_sub, "layers") or hasattr(lm_sub, "pipeline")):
            return lm_sub
        if hasattr(inner, "layers"):
            return inner

    lm = getattr(model, "language_model", None)
    if lm is not None:
        lm_inner = getattr(lm, "model", None)
        if lm_inner is not None:
            return lm_inner
        if hasattr(lm, "layers"):
            return lm

    return inner if inner is not None else model


def _resolve_pipeline_target(model: nn.Module) -> Optional[nn.Module]:
    """Return the module implementing native ``.pipeline(group, ...)`` if any."""
    candidates: List[Any] = []
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
        if hasattr(inner, "language_model"):
            candidates.append(inner.language_model)
    lm = getattr(model, "language_model", None)
    if lm is not None:
        if hasattr(lm, "model"):
            candidates.append(lm.model)
        candidates.append(lm)
    candidates.append(model)

    for cand in candidates:
        if cand is not None and callable(getattr(cand, "pipeline", None)):
            return cand
    return None


def _get_total_num_layers(
    model: nn.Module,
    inner: nn.Module,
    config: Optional[Dict[str, Any]] = None,
) -> int:
    """Infer total layer count before or after pipelining."""
    if config:
        text_cfg = config.get("text_config", config)
        if isinstance(text_cfg, dict) and isinstance(text_cfg.get("num_hidden_layers"), int):
            return int(text_cfg["num_hidden_layers"])

    for obj in (model, inner, getattr(model, "language_model", None)):
        if obj is None:
            continue
        args = getattr(obj, "args", None)
        if args is not None:
            if hasattr(args, "num_hidden_layers") and isinstance(args.num_hidden_layers, int):
                return int(args.num_hidden_layers)
            text = getattr(args, "text", None)
            if text is not None and isinstance(getattr(text, "num_hidden_layers", None), int):
                return int(text.num_hidden_layers)
            text_cfg = getattr(args, "text_config", None)
            if isinstance(text_cfg, dict) and isinstance(text_cfg.get("num_hidden_layers"), int):
                return int(text_cfg["num_hidden_layers"])

    layers = getattr(inner, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        return len(layers)
    model_layers = getattr(model, "layers", None)
    if isinstance(model_layers, (list, tuple)):
        return len(model_layers)
    return 0


def _get_embed_dtype(inner: nn.Module) -> mx.Dtype:
    embed = getattr(inner, "embed_tokens", None)
    if embed is not None and hasattr(embed, "weight") and isinstance(embed.weight, mx.array):
        return embed.weight.dtype
    norm = getattr(inner, "norm", None)
    if norm is not None and hasattr(norm, "weight") and isinstance(norm.weight, mx.array):
        return norm.weight.dtype
    return mx.float16


def _get_hidden_size(model: nn.Module, inner: nn.Module) -> int:
    for obj in (inner, model, getattr(model, "language_model", None)):
        if obj is None:
            continue
        args = getattr(obj, "args", None)
        if args is not None and isinstance(getattr(args, "hidden_size", None), int):
            return int(args.hidden_size)
    embed = getattr(inner, "embed_tokens", None)
    if embed is not None and hasattr(embed, "weight") and isinstance(embed.weight, mx.array):
        return int(embed.weight.shape[-1])
    raise ValueError("Cannot determine hidden_size for pipeline stage communication.")


def _has_tied_embeddings(model: nn.Module) -> bool:
    if hasattr(model, "tie_word_embeddings"):
        return bool(model.tie_word_embeddings)
    args = getattr(model, "args", None)
    if args is not None and hasattr(args, "tie_word_embeddings"):
        return bool(args.tie_word_embeddings)
    return not hasattr(model, "lm_head")


def _detect_flagship_kind(model: nn.Module, inner: nn.Module) -> Optional[str]:
    """Identify our flagship adapter architectures via runtime class MRO."""
    glimmer_outer = _safe_import_model_classes("mlx_lm.models.muse_glimmer", ("Model",))
    glimmer_inner = _safe_import_model_classes("mlx_lm.models.muse_glimmer", ("MuseGlimmerModel",))
    if (glimmer_outer and isinstance(model, glimmer_outer)) or (
        glimmer_inner and isinstance(inner, glimmer_inner)
    ):
        return "flagship_muse_glimmer"

    qwen3_outer = _safe_import_model_classes("mlx_lm.models.qwen3", ("Model",))
    qwen3_inner = _safe_import_model_classes("mlx_lm.models.qwen3", ("Qwen3Model",))
    if (qwen3_outer and isinstance(model, qwen3_outer)) or (
        qwen3_inner and isinstance(inner, qwen3_inner)
    ):
        return "flagship_qwen3"

    llama_outer = _safe_import_model_classes("mlx_lm.models.llama", ("Model",))
    llama_inner = _safe_import_model_classes("mlx_lm.models.llama", ("LlamaModel",))
    if (llama_outer and isinstance(model, llama_outer)) or (
        llama_inner and isinstance(inner, llama_inner)
    ):
        return "flagship_llama"

    return None


def _validate_generic_pp_structure(model: nn.Module, inner: nn.Module) -> Tuple[bool, str]:
    """Strictly validate whether an unknown model qualifies for generic PP fallback.

    Rejects hybrid SSM/GDN, heterogeneous sliding-window, residual-block, or
    custom post-logit models so outputs are never silently corrupted.
    """
    if inner is model:
        return False, "Rejected for generic PP: missing separate inner backbone (model.model)."

    embed = getattr(inner, "embed_tokens", None)
    if embed is None or not callable(embed):
        return False, "Rejected for generic PP: inner backbone lacks callable embed_tokens."

    layers = getattr(inner, "layers", None)
    if not isinstance(layers, (list, tuple)) or len(layers) == 0:
        return False, "Rejected for generic PP: inner backbone lacks non-empty layers list."

    norm = getattr(inner, "norm", None)
    if norm is None or not callable(norm):
        return False, "Rejected for generic PP: inner backbone lacks callable final norm."

    tied = _has_tied_embeddings(model)
    if tied:
        if not callable(getattr(embed, "as_linear", None)):
            return (
                False,
                "Rejected for generic PP: tied embeddings declared but embed_tokens.as_linear missing.",
            )
    else:
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None or not callable(lm_head):
            return False, "Rejected for generic PP: missing callable lm_head."

    # Reject non-standard inner attributes (hybrid SSM/sliding/residual/scaling)
    exotic_inner_attrs = (
        ("ssm_idx", "hybrid SSM/linear attention (ssm_idx)"),
        ("swa_idx", "sliding-window attention (swa_idx)"),
        ("use_attn_res", "attention-residual cross-layer blocks (use_attn_res)"),
        ("embed_scale", "custom embedding scaling (embed_scale)"),
        ("embed_eps", "custom embedding RMSNorm (embed_eps)"),
    )
    for attr, desc in exotic_inner_attrs:
        val = getattr(inner, attr, None)
        if val is not None and val is not False:
            return False, f"Rejected for generic PP: backbone uses {desc}."

    if getattr(inner, "sliding_window", None) is not None:
        return False, "Rejected for generic PP: backbone defines sliding_window."

    layer_types = getattr(inner, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and len(set(layer_types)) > 1:
        return (
            False,
            f"Rejected for generic PP: heterogeneous layer_types ({sorted(set(layer_types))}).",
        )

    args = getattr(model, "args", None)
    if args is not None:
        for attr in ("final_logit_softcapping", "output_multiplier", "attn_logit_softcapping"):
            val = getattr(args, attr, None)
            if val is not None and val != 0 and val != 1.0:
                return (
                    False,
                    f"Rejected for generic PP: model args specify custom logit transform ({attr}={val}).",
                )
        arg_lt = getattr(args, "layer_types", None)
        if isinstance(arg_lt, (list, tuple)) and len(set(arg_lt)) > 1:
            return (
                False,
                f"Rejected for generic PP: heterogeneous args.layer_types ({sorted(set(arg_lt))}).",
            )

    # Validate each layer block signature and reject hybrid/sliding/custom blocks
    for idx, layer in enumerate(layers):
        if layer is None:
            continue
        if getattr(layer, "is_linear", False) or hasattr(layer, "linear_attn") or hasattr(layer, "ssm") or hasattr(layer, "mamba"):
            return (
                False,
                f"Rejected for generic PP: layer {idx} is a hybrid linear/SSM block.",
            )
        if getattr(layer, "use_sliding", False) or getattr(
            getattr(layer, "self_attn", None), "is_sliding", False
        ):
            return (
                False,
                f"Rejected for generic PP: layer {idx} uses sliding-window attention.",
            )
        try:
            sig = inspect.signature(layer.__call__)
        except (TypeError, ValueError):
            return False, f"Rejected for generic PP: cannot inspect layer {idx} __call__ signature."

        params = list(sig.parameters.values())
        param_names = {p.name for p in params}
        if not params:
            return False, f"Rejected for generic PP: layer {idx} __call__ takes no input."
        if "mask" not in param_names or "cache" not in param_names:
            return (
                False,
                f"Rejected for generic PP: layer {idx} __call__ missing (mask, cache) parameters.",
            )
        # Reject extra required parameters beyond (x, mask, cache)
        for p in params[1:]:
            if (
                p.name not in ("mask", "cache")
                and p.default is inspect.Parameter.empty
                and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ):
                return (
                    False,
                    f"Rejected for generic PP: layer {idx} requires non-standard argument '{p.name}'.",
                )
        # Reject blocks with extra state args like KimiK3's `blocks` or MuseSpark's `attn_input`
        for forbidden_param in ("blocks", "attn_input", "next_norm", "position_embeddings"):
            if forbidden_param in param_names:
                return (
                    False,
                    f"Rejected for generic PP: layer {idx} expects specialized state parameter '{forbidden_param}'.",
                )

    # Check custom make_cache if defined (must produce uniform KVCache-compatible caches)
    if callable(getattr(model, "make_cache", None)):
        try:
            sample_cache = model.make_cache()
            if not isinstance(sample_cache, list) or len(sample_cache) != len(layers):
                return False, "Rejected for generic PP: make_cache() length does not match layers."
            for c in sample_cache:
                if not isinstance(c, KVCache):
                    return (
                        False,
                        f"Rejected for generic PP: make_cache() uses non-standard cache type {type(c).__name__}.",
                    )
        except Exception as exc:
            return False, f"Rejected for generic PP: make_cache() check failed ({exc})."

    return True, "Structurally validated standard decoder-only transformer for generic PP."


# ---------------------------------------------------------------------------
# Public Capability Detection
# ---------------------------------------------------------------------------


def detect_sharding_capabilities(
    model: nn.Module,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inspect a runtime ``mlx-lm`` model and return its TP/PP sharding capabilities.

    Returns a dictionary:
      ``{"supports_tp", "supports_pp", "supports_split", "adapter_kind",
         "num_layers", "reason"}``
    """
    inner = _resolve_inner_backbone(model)
    num_layers = _get_total_num_layers(model, inner, config=config)

    has_native_tp = callable(getattr(model, "shard", None)) or callable(
        getattr(inner, "shard", None)
    )
    pipeline_target = _resolve_pipeline_target(model)
    has_native_pp = pipeline_target is not None
    native_supports_split = False
    if has_native_pp:
        try:
            sig = inspect.signature(pipeline_target.pipeline)
            native_supports_split = "split" in sig.parameters
        except (TypeError, ValueError):
            native_supports_split = False

    flagship = _detect_flagship_kind(model, inner)
    if flagship == "flagship_muse_glimmer":
        return {
            "supports_tp": True,
            "supports_pp": True,
            "supports_split": True,
            "adapter_kind": "flagship_muse_glimmer",
            "num_layers": num_layers,
            "reason": "Flagship Muse Glimmer adapter provides TP (including gated attention) and asymmetric PP.",
        }
    if flagship == "flagship_qwen3":
        return {
            "supports_tp": bool(has_native_tp),
            "supports_pp": True,
            "supports_split": True,
            "adapter_kind": "flagship_qwen3",
            "num_layers": num_layers,
            "reason": "Native Qwen3 TP (.shard) + flagship asymmetric PP adapter.",
        }
    if flagship == "flagship_llama":
        return {
            "supports_tp": bool(has_native_tp),
            "supports_pp": True,
            "supports_split": True,
            "adapter_kind": "flagship_llama",
            "num_layers": num_layers,
            "reason": "Native Llama TP (.shard) + flagship asymmetric PP adapter.",
        }

    if has_native_pp:
        reason = (
            "Native mlx-lm pipeline() with split= support"
            if native_supports_split
            else "Native mlx-lm pipeline() without split= parameter (asymmetric split patched via apply_native_pipeline)"
        )
        if has_native_tp:
            reason += " + native .shard() TP."
        else:
            reason += "."
        return {
            "supports_tp": bool(has_native_tp),
            "supports_pp": True,
            "supports_split": bool(native_supports_split),
            "adapter_kind": "native",
            "num_layers": num_layers,
            "reason": reason,
        }

    generic_ok, generic_reason = _validate_generic_pp_structure(model, inner)
    if generic_ok:
        return {
            "supports_tp": bool(has_native_tp),
            "supports_pp": True,
            "supports_split": True,
            "adapter_kind": "generic_pp",
            "num_layers": num_layers,
            "reason": (
                f"Native .shard() TP + {generic_reason}"
                if has_native_tp
                else generic_reason
            ),
        }

    if has_native_tp:
        return {
            "supports_tp": True,
            "supports_pp": False,
            "supports_split": False,
            "adapter_kind": "native",
            "num_layers": num_layers,
            "reason": f"Native .shard() TP supported; PP unavailable ({generic_reason})",
        }

    return {
        "supports_tp": False,
        "supports_pp": False,
        "supports_split": False,
        "adapter_kind": "unsupported",
        "num_layers": num_layers,
        "reason": f"No native TP/PP and {generic_reason}",
    }


# ---------------------------------------------------------------------------
# Flagship Adapter 1: Muse Glimmer (TP + Asymmetric PP)
# ---------------------------------------------------------------------------


def shard_muse_glimmer(
    model: nn.Module,
    group: Optional[mx.distributed.Group] = None,
) -> nn.Module:
    """Apply Tensor Parallelism to ``muse_glimmer.Model`` using ``shard_linear``.

    Shards attention (``q_proj``, ``k_proj``, ``v_proj``, ``gate_proj`` as
    ``all-to-sharded``, ``o_proj`` as ``sharded-to-all``) with explicit head
    divisibility assertions, and MLP (``gate_proj``, ``up_proj`` as
    ``all-to-sharded``, ``down_proj`` as ``sharded-to-all``).
    """
    group = group or mx.distributed.init()
    world_size = group.size()
    if world_size <= 1:
        return model

    for idx, layer in enumerate(model.model.layers):
        if layer is None:
            continue
        attn = layer.self_attn
        if attn.n_heads % world_size != 0:
            raise ValueError(
                f"muse_glimmer layer {idx}: num_attention_heads ({attn.n_heads}) "
                f"must be divisible by TP world_size ({world_size})."
            )
        if attn.n_kv_heads % world_size != 0:
            raise ValueError(
                f"muse_glimmer layer {idx}: num_key_value_heads ({attn.n_kv_heads}) "
                f"must be divisible by TP world_size ({world_size})."
            )

        attn.q_proj = shard_linear(attn.q_proj, "all-to-sharded", group=group)
        attn.k_proj = shard_linear(attn.k_proj, "all-to-sharded", group=group)
        attn.v_proj = shard_linear(attn.v_proj, "all-to-sharded", group=group)
        if hasattr(attn, "gate_proj"):
            # Glimmer's output gate: out * sigmoid(gate_proj(x)) before o_proj
            attn.gate_proj = shard_linear(attn.gate_proj, "all-to-sharded", group=group)
        attn.o_proj = shard_linear(attn.o_proj, "sharded-to-all", group=group)
        attn.n_heads //= world_size
        attn.n_kv_heads //= world_size

        mlp = layer.mlp
        mlp.gate_proj = shard_linear(mlp.gate_proj, "all-to-sharded", group=group)
        mlp.up_proj = shard_linear(mlp.up_proj, "all-to-sharded", group=group)
        mlp.down_proj = shard_linear(mlp.down_proj, "sharded-to-all", group=group)

    return model


def _bind_pipeline_outer_class(
    model: nn.Module,
    call_fn: Callable,
    make_cache_fn: Optional[Callable] = None,
) -> None:
    """Dynamically subclass ``type(model)`` to override ``layers``, ``__call__``, and ``make_cache``.

    Preserves ``isinstance(model, OriginalModel)`` while overriding properties
    cleanly on this instance only.
    """
    orig_cls = type(model)
    attrs: Dict[str, Any] = {
        "__call__": call_fn,
        "layers": property(lambda self: self.model.pipeline_layers),
    }
    if make_cache_fn is not None:
        attrs["make_cache"] = make_cache_fn
    patched_cls = type(f"{orig_cls.__name__}ClusterPP", (orig_cls,), attrs)
    model.__class__ = patched_cls


def _bind_pipeline_inner_class(inner: nn.Module, call_fn: Callable) -> None:
    """Dynamically subclass ``type(inner)`` to expose ``pipeline_layers`` and override ``__call__``."""
    orig_cls = type(inner)
    attrs: Dict[str, Any] = {
        "__call__": call_fn,
        "pipeline_layers": property(lambda self: self.layers[self.start_idx : self.end_idx]),
    }
    patched_cls = type(f"{orig_cls.__name__}ClusterPP", (orig_cls,), attrs)
    inner.__class__ = patched_cls


def pipeline_muse_glimmer(
    model: nn.Module,
    group: Any,
    split: Optional[Sequence[int]] = None,
    *,
    drop_unused_weights: bool = True,
) -> nn.Module:
    """Apply Asymmetric Pipeline Parallelism to ``muse_glimmer.Model``.

    Exact ``muse_glimmer`` architectural preservation:
      - Reverse rank ordering matching ``PipelineMixin``:
        * Rank ``N-1`` runs ``embed_tokens`` + scaleless RMSNorm + layers ``[0, end)``.
        * Intermediate ranks receive hidden states from ``rank + 1``, run local layers, send to ``rank - 1``.
        * Rank ``0`` runs final layers + ``norm`` + tied ``embed_tokens.as_linear`` or ``lm_head``
          + ``output_multiplier`` + ``final_logit_softcapping``.
      - Keeps ``embed_tokens`` on BOTH Rank ``N-1`` and Rank ``0`` when ``tie_word_embeddings`` is True.
      - Per-layer heterogeneous masks (sliding vs global) indexed by true global layer index ``[start_idx, end_idx)``.
      - Overrides ``model.layers`` and ``model.make_cache()`` so KV caches allocate ONLY for local layers.
    """
    inner = model.model
    num_layers = len(inner.layers)
    pipeline_rank = group.rank()
    pipeline_size = group.size()
    start_idx, end_idx, resolved_split = _compute_reverse_split(
        num_layers, pipeline_size, pipeline_rank, split=split
    )

    embed_dtype = _get_embed_dtype(inner)
    hidden_size = _get_hidden_size(model, inner)
    tied = _has_tied_embeddings(model)

    inner.pipeline_rank = pipeline_rank
    inner.pipeline_size = pipeline_size
    inner.start_idx = start_idx
    inner.end_idx = end_idx
    inner.pipeline_split = resolved_split
    inner._pp_group = group
    inner._pp_embed_dtype = embed_dtype
    inner._pp_hidden_size = hidden_size
    inner._pp_local_layer_types = list(model.args.layer_types[start_idx:end_idx])

    # Slice layers using PipelineMixin convention (leading Nones keep layer indices intact)
    inner.layers = [None] * start_idx + list(inner.layers[start_idx:end_idx])

    # Drop unused head / embedding weights cleanly while preserving tied embeddings on Rank 0 & N-1
    if drop_unused_weights and pipeline_size > 1:
        is_first = pipeline_rank == pipeline_size - 1
        is_last = pipeline_rank == 0
        if not is_first and not (is_last and tied):
            inner.embed_tokens = None
        if not is_last and not tied and hasattr(model, "lm_head"):
            model.lm_head = None

    def _glimmer_masks(self_inner, h: mx.array, cache: Sequence[Any]) -> List[Any]:
        made: Dict[str, Any] = {}
        out: List[Any] = []
        for layer, lt, c in zip(self_inner.pipeline_layers, self_inner._pp_local_layer_types, cache):
            layer_type = getattr(layer.self_attn, "layer_type", lt)
            if layer_type not in made:
                if layer_type == "sliding_attention":
                    made[layer_type] = create_attention_mask(
                        h, c, window_size=self_inner.window
                    )
                else:
                    made[layer_type] = create_attention_mask(h, c)
            out.append(made[layer_type])
        return out

    def _inner_call(self_inner, inputs: mx.array, cache=None) -> mx.array:
        rank = self_inner.pipeline_rank
        size = self_inner.pipeline_size
        B, L = inputs.shape[0], inputs.shape[1]

        if rank == size - 1:
            h = self_inner.embed_tokens(inputs)
            # Scaleless RMSNorm on embeddings (exact muse_glimmer.py behavior)
            h = mx.fast.rms_norm(h, None, self_inner.embed_eps)
        else:
            h = _dist_recv(
                (B, L, self_inner._pp_hidden_size),
                self_inner._pp_embed_dtype,
                src=rank + 1,
                group=self_inner._pp_group,
            )

        local_layers = self_inner.pipeline_layers
        if cache is None:
            cache = [None] * len(local_layers)

        masks = _glimmer_masks(self_inner, h, cache)
        for layer, c, mask in zip(local_layers, cache, masks):
            h = layer(h, mask, c)

        if rank != 0:
            h = _dist_send(h, dst=rank - 1, group=self_inner._pp_group)
            _anchor_send_to_cache(cache, h)
            return h

        return self_inner.norm(h)

    def _outer_call(self_outer, inputs: mx.array, cache=None) -> mx.array:
        out = self_outer.model(inputs, cache=cache)
        if self_outer.model.pipeline_rank != 0:
            return _anchor_dummy_output(inputs.shape[0], inputs.shape[1], out.dtype, out)

        if self_outer.tie_word_embeddings:
            out = self_outer.model.embed_tokens.as_linear(out)
        else:
            out = self_outer.lm_head(out)
        out = out * self_outer.args.output_multiplier
        cap = self_outer.args.final_logit_softcapping
        if cap:
            out = mx.tanh(out / cap) * cap
        return out

    def _make_cache(self_outer) -> List[Any]:
        caches: List[Any] = []
        for lt in self_outer.model._pp_local_layer_types:
            if lt == "sliding_attention":
                caches.append(
                    RotatingKVCache(max_size=self_outer.args.sliding_window, keep=0)
                )
            else:
                caches.append(KVCache())
        return caches

    _bind_pipeline_inner_class(inner, _inner_call)
    _bind_pipeline_outer_class(model, _outer_call, make_cache_fn=_make_cache)
    return model


# ---------------------------------------------------------------------------
# Flagship Adapter 2: Qwen3 & Llama Asymmetric PP
# ---------------------------------------------------------------------------


def pipeline_qwen3_or_llama(
    model: nn.Module,
    group: Any,
    split: Optional[Sequence[int]] = None,
    *,
    drop_unused_weights: bool = True,
) -> nn.Module:
    """Apply ``PipelineMixin``-compatible asymmetric PP to ``qwen3.Model`` or ``llama.Model``.

    Handles both homogeneous full-attention (``qwen3`` / standard ``llama``)
    and hybrid sliding/full-attention ``llama`` variants, preserving tied
    embeddings on Rank ``N-1`` and Rank ``0`` and scoping ``model.layers`` /
    cache allocation strictly to local layers.
    """
    inner = model.model
    num_layers = len(inner.layers)
    pipeline_rank = group.rank()
    pipeline_size = group.size()
    start_idx, end_idx, resolved_split = _compute_reverse_split(
        num_layers, pipeline_size, pipeline_rank, split=split
    )

    embed_dtype = _get_embed_dtype(inner)
    hidden_size = _get_hidden_size(model, inner)
    tied = _has_tied_embeddings(model)

    inner.pipeline_rank = pipeline_rank
    inner.pipeline_size = pipeline_size
    inner.start_idx = start_idx
    inner.end_idx = end_idx
    inner.pipeline_split = resolved_split
    inner._pp_group = group
    inner._pp_embed_dtype = embed_dtype
    inner._pp_hidden_size = hidden_size

    inner.layers = [None] * start_idx + list(inner.layers[start_idx:end_idx])
    local_layers = inner.layers[start_idx:end_idx]

    # Recompute local attention mask indices (for llama sliding-window variants)
    fa_idx = next((i for i, l in enumerate(local_layers) if not getattr(l, "use_sliding", False)), None)
    swa_idx = next((i for i, l in enumerate(local_layers) if getattr(l, "use_sliding", False)), None)
    inner.fa_idx = fa_idx
    inner.swa_idx = swa_idx

    if drop_unused_weights and pipeline_size > 1:
        is_first = pipeline_rank == pipeline_size - 1
        is_last = pipeline_rank == 0
        if not is_first and not (is_last and tied):
            inner.embed_tokens = None
        if not is_last and not tied and hasattr(model, "lm_head"):
            model.lm_head = None

    def _inner_call(
        self_inner,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        rank = self_inner.pipeline_rank
        size = self_inner.pipeline_size
        B = input_embeddings.shape[0] if input_embeddings is not None else inputs.shape[0]
        L = input_embeddings.shape[1] if input_embeddings is not None else inputs.shape[1]

        if rank == size - 1:
            h = input_embeddings if input_embeddings is not None else self_inner.embed_tokens(inputs)
        else:
            dtype = input_embeddings.dtype if input_embeddings is not None else self_inner._pp_embed_dtype
            h = _dist_recv(
                (B, L, self_inner._pp_hidden_size),
                dtype,
                src=rank + 1,
                group=self_inner._pp_group,
            )

        stage_layers = self_inner.pipeline_layers
        if cache is None:
            cache = [None] * len(stage_layers)

        fa_mask = (
            create_attention_mask(h, cache[self_inner.fa_idx])
            if self_inner.fa_idx is not None
            else None
        )
        swa_mask = (
            create_attention_mask(
                h,
                cache[self_inner.swa_idx],
                window_size=getattr(self_inner, "sliding_window", None),
            )
            if self_inner.swa_idx is not None
            else None
        )

        for layer, c in zip(stage_layers, cache):
            mask = swa_mask if getattr(layer, "use_sliding", False) else fa_mask
            h = layer(h, mask, c)

        if rank != 0:
            h = _dist_send(h, dst=rank - 1, group=self_inner._pp_group)
            _anchor_send_to_cache(cache, h)
            return h

        return self_inner.norm(h)

    def _outer_call(
        self_outer,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        out = self_outer.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self_outer.model.pipeline_rank != 0:
            B = input_embeddings.shape[0] if input_embeddings is not None else inputs.shape[0]
            L = input_embeddings.shape[1] if input_embeddings is not None else inputs.shape[1]
            return _anchor_dummy_output(B, L, out.dtype, out)

        if self_outer.args.tie_word_embeddings:
            return self_outer.model.embed_tokens.as_linear(out)
        return self_outer.lm_head(out)

    _bind_pipeline_inner_class(inner, _inner_call)
    _bind_pipeline_outer_class(model, _outer_call)
    return model


# ---------------------------------------------------------------------------
# Signature-Aware Native PP Patching (handles kimi_k3 without split=)
# ---------------------------------------------------------------------------


def apply_native_pipeline(
    model: nn.Module,
    group: Any,
    split: Optional[Sequence[int]] = None,
) -> nn.Module:
    """Invoke a model's native ``.pipeline()``, patching asymmetric ``split`` if omitted.

    When ``target.pipeline`` accepts ``split``, calls ``target.pipeline(group, split=split)``.
    For models like ``kimi_k3`` whose ``pipeline(self, group)`` omits ``split=``,
    cleanly applies ``PipelineMixin``'s exact reverse-rank slicing math and refreshes
    model-specific stage metadata (``num_layers``, ``in_blocks``, ``_set_cache_indices``).
    """
    target = _resolve_pipeline_target(model)
    if target is None:
        raise ValueError(f"Model {type(model).__name__} does not implement native pipeline().")

    sig = inspect.signature(target.pipeline)
    if "split" in sig.parameters:
        target.pipeline(group, split=split)
        return model

    if split is None:
        target.pipeline(group)
        return model

    # Native pipeline() omits `split`: apply exact PipelineMixin reverse-rank math
    # BEFORE slicing so layers are never lost.
    num_layers = len(target.layers)
    pipeline_rank = group.rank()
    pipeline_size = group.size()
    start_idx, end_idx, _ = _compute_reverse_split(
        num_layers, pipeline_size, pipeline_rank, split=split
    )

    target.pipeline_rank = pipeline_rank
    target.pipeline_size = pipeline_size
    target.start_idx = start_idx
    target.end_idx = end_idx
    if hasattr(target, "num_layers"):
        target.num_layers = end_idx - start_idx
    target.layers = target.layers[:end_idx]
    target.layers[:start_idx] = [None] * start_idx

    # Refresh kimi_k3 / hybrid stage metadata if present
    if getattr(target, "use_attn_res", False):
        args = getattr(target, "args", None)
        block_size = getattr(args, "attn_res_block_size", None)
        if block_size:
            target.in_blocks = (start_idx + block_size - 1) // block_size

    if callable(getattr(target, "_set_cache_indices", None)):
        target._set_cache_indices()
    else:
        local_layers = target.layers[start_idx:end_idx]
        if hasattr(target, "ssm_idx"):
            target.ssm_idx = next(
                (i for i, l in enumerate(local_layers) if getattr(l, "is_linear", False)),
                None,
            )
        if hasattr(target, "fa_idx"):
            target.fa_idx = next(
                (i for i, l in enumerate(local_layers) if not getattr(l, "is_linear", False)),
                None,
            )
    return model


# ---------------------------------------------------------------------------
# Structurally Validated Generic PP Wrapper
# ---------------------------------------------------------------------------


def apply_generic_pp(
    model: nn.Module,
    group: Any,
    split: Optional[Sequence[int]] = None,
    *,
    drop_unused_weights: bool = True,
) -> nn.Module:
    """Wrap a structurally validated standard decoder-only model for asymmetric PP.

    Raises ``ValueError`` with a diagnostic reason if the model fails structural
    validation, refusing silent corruption on exotic/hybrid architectures.
    """
    inner = _resolve_inner_backbone(model)
    ok, reason = _validate_generic_pp_structure(model, inner)
    if not ok:
        raise ValueError(reason)

    num_layers = len(inner.layers)
    pipeline_rank = group.rank()
    pipeline_size = group.size()
    start_idx, end_idx, resolved_split = _compute_reverse_split(
        num_layers, pipeline_size, pipeline_rank, split=split
    )

    embed_dtype = _get_embed_dtype(inner)
    hidden_size = _get_hidden_size(model, inner)
    tied = _has_tied_embeddings(model)

    inner.pipeline_rank = pipeline_rank
    inner.pipeline_size = pipeline_size
    inner.start_idx = start_idx
    inner.end_idx = end_idx
    inner.pipeline_split = resolved_split
    inner._pp_group = group
    inner._pp_embed_dtype = embed_dtype
    inner._pp_hidden_size = hidden_size
    inner._pp_tied = tied

    inner.layers = [None] * start_idx + list(inner.layers[start_idx:end_idx])

    if drop_unused_weights and pipeline_size > 1:
        is_first = pipeline_rank == pipeline_size - 1
        is_last = pipeline_rank == 0
        if not is_first and not (is_last and tied):
            inner.embed_tokens = None
        if not is_last and not tied and hasattr(model, "lm_head"):
            model.lm_head = None

    def _inner_call(self_inner, inputs: mx.array, cache=None) -> mx.array:
        rank = self_inner.pipeline_rank
        size = self_inner.pipeline_size
        B, L = inputs.shape[0], inputs.shape[1]

        if rank == size - 1:
            h = self_inner.embed_tokens(inputs)
        else:
            h = _dist_recv(
                (B, L, self_inner._pp_hidden_size),
                self_inner._pp_embed_dtype,
                src=rank + 1,
                group=self_inner._pp_group,
            )

        stage_layers = self_inner.pipeline_layers
        if cache is None:
            cache = [None] * len(stage_layers)

        mask = create_attention_mask(h, cache[0]) if stage_layers else None
        for layer, c in zip(stage_layers, cache):
            h = layer(h, mask, c)

        if rank != 0:
            h = _dist_send(h, dst=rank - 1, group=self_inner._pp_group)
            _anchor_send_to_cache(cache, h)
            return h

        return self_inner.norm(h)

    def _outer_call(self_outer, inputs: mx.array, cache=None) -> mx.array:
        out = self_outer.model(inputs, cache=cache)
        if self_outer.model.pipeline_rank != 0:
            return _anchor_dummy_output(inputs.shape[0], inputs.shape[1], out.dtype, out)

        if self_outer.model._pp_tied:
            return self_outer.model.embed_tokens.as_linear(out)
        return self_outer.lm_head(out)

    _bind_pipeline_inner_class(inner, _inner_call)
    _bind_pipeline_outer_class(model, _outer_call)
    return model


# ---------------------------------------------------------------------------
# Unified Sharding Entry Point
# ---------------------------------------------------------------------------


def apply_cluster_sharding(
    model: nn.Module,
    group: Any,
    mode: str,
    split: Optional[Sequence[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified entry point to shard a loaded ``mlx-lm`` model for TP or PP.

    Args:
        model: Loaded ``mlx-lm`` model instance.
        group: Distributed group (``mx.distributed.Group`` or compatible test group).
        mode: ``"tp"`` / ``"tensor"`` / ``"pp"`` / ``"pipeline"`` / ``"none"``.
        split: Optional asymmetric per-rank layer counts (reverse-rank order,
            matching ``PipelineMixin``: index 0 is Rank 0's final layers,
            index N-1 is Rank N-1's earliest layers).
        config: Optional Hugging Face ``config.json`` dict.

    Returns:
        ``{"adapter", "mode", "start_idx", "end_idx", "num_layers", "rank", "world_size"}``
    """
    norm_mode = (mode or "none").strip().lower()
    if norm_mode in ("tensor", "tensor_parallel"):
        norm_mode = "tp"
    elif norm_mode in ("pipeline", "pipeline_parallel"):
        norm_mode = "pp"
    elif norm_mode in ("single", "local"):
        norm_mode = "none"

    caps = detect_sharding_capabilities(model, config=config)
    num_layers = int(caps["num_layers"])
    rank = int(group.rank()) if group is not None else 0
    world_size = int(group.size()) if group is not None else 1

    if norm_mode == "none" or world_size <= 1 and norm_mode == "tp":
        return {
            "adapter": caps["adapter_kind"],
            "mode": norm_mode,
            "start_idx": 0,
            "end_idx": num_layers,
            "num_layers": num_layers,
            "rank": rank,
            "world_size": world_size,
        }

    if norm_mode == "tp":
        if caps["adapter_kind"] == "flagship_muse_glimmer":
            shard_muse_glimmer(model, group)
            adapter_used = "flagship_muse_glimmer"
        elif caps["supports_tp"]:
            if callable(getattr(model, "shard", None)):
                model.shard(group)
            else:
                _resolve_inner_backbone(model).shard(group)
            adapter_used = "native"
        else:
            raise ValueError(
                f"TP sharding unsupported for {type(model).__name__}: {caps['reason']}"
            )
        return {
            "adapter": adapter_used,
            "mode": "tp",
            "start_idx": 0,
            "end_idx": num_layers,
            "num_layers": num_layers,
            "rank": rank,
            "world_size": world_size,
        }

    if norm_mode == "pp":
        kind = caps["adapter_kind"]
        if kind == "flagship_muse_glimmer":
            pipeline_muse_glimmer(model, group, split=split)
            adapter_used = "flagship_muse_glimmer"
        elif kind in ("flagship_qwen3", "flagship_llama"):
            pipeline_qwen3_or_llama(model, group, split=split)
            adapter_used = kind
        elif kind == "native" and caps["supports_pp"]:
            apply_native_pipeline(model, group, split=split)
            adapter_used = "native"
        elif kind == "generic_pp":
            apply_generic_pp(model, group, split=split)
            adapter_used = "generic_pp"
        else:
            raise ValueError(
                f"PP sharding unsupported for {type(model).__name__}: {caps['reason']}"
            )

        target = _resolve_pipeline_target(model) or _resolve_inner_backbone(model)
        start_idx = int(getattr(target, "start_idx", 0) or 0)
        end_idx_raw = getattr(target, "end_idx", None)
        end_idx = num_layers if end_idx_raw is None else int(end_idx_raw)
        return {
            "adapter": adapter_used,
            "mode": "pp",
            "start_idx": start_idx,
            "end_idx": end_idx,
            "num_layers": num_layers,
            "rank": rank,
            "world_size": world_size,
        }

    raise ValueError(f"Unknown cluster sharding mode: {mode!r}")


__all__ = [
    "detect_sharding_capabilities",
    "shard_muse_glimmer",
    "pipeline_muse_glimmer",
    "pipeline_qwen3_or_llama",
    "apply_native_pipeline",
    "apply_generic_pp",
    "apply_cluster_sharding",
]
