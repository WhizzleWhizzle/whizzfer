"""Zero-replay speculative state checkpointing for Qwen3.5 GatedDeltaNet (ArraysCache).

Eliminates the costly 2nd target/draft replay pass whenever speculative verification
rejects a draft token on hybrid SSM/GatedDeltaNet models:

  1. Native ``mlx_vlm`` path: uses ``ArraysCache.start_speculation(length)`` and
     ``commit_speculation(keep_len)`` / ``abort_speculation()`` directly.
  2. ``mlx_lm`` path: installs a zero-overhead thread-local trajectory recorder on
     ``GatedDeltaNet.__call__`` backed by a custom ``mx.fast.metal_kernel`` that writes
     all ``T`` intermediate recurrent states ``state_traj[t]`` directly from GPU
     registers during the short verification pass (and captures ``conv_input`` for
     O(1) zero-copy ``conv_state`` slicing). Falls back to exact per-step MLX ops
     when Metal is unavailable or ``Dk`` is not a multiple of 32 (e.g. tiny unit tests).

Both paths yield O(1) zero-replay rollback with exact numerical parity.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache, RotatingKVCache

_TLS = threading.local()
_PATCH_LOCK = threading.Lock()
_PATCHED_LM_GDN = False
_TRAJ_KERNEL: Any = None
_TRAJ_KERNEL_INIT = False


def _get_traj_kernel():
    """Lazily compile the Metal kernel that outputs (y, final_state, state_traj[T, B, Hv, Dv, Dk])."""
    global _TRAJ_KERNEL, _TRAJ_KERNEL_INIT
    if _TRAJ_KERNEL_INIT:
        return _TRAJ_KERNEL
    _TRAJ_KERNEL_INIT = True
    if not mx.metal.is_available():
        _TRAJ_KERNEL = None
        return None

    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        // g: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        auto bhv = B * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          // Store post-step recurrent state directly from registers into state_traj[t, b, hv, dv, dk]
          auto t_state = state_traj + ((t * bhv + n) * Dv + dv_idx) * Dk;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            t_state[s_idx] = static_cast<StT>(state[i]);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    _TRAJ_KERNEL = mx.fast.metal_kernel(
        name="whizzfer_gated_delta_traj",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out", "state_traj"],
        source=source,
    )
    return _TRAJ_KERNEL


def _gated_delta_with_trajectory(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array],
) -> Tuple[mx.array, mx.array, mx.array]:
    """Compute gated delta recurrence and return `(y, final_state, state_traj[T, B, Hv, Dv, Dk])`."""
    from mlx_lm.models import gated_delta as gd

    beta = mx.sigmoid(b)
    g = gd.compute_g(A_log, a, dt_bias)
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    kernel = _get_traj_kernel()
    if (
        kernel is not None
        and mx.default_device() == mx.gpu
        and Dk >= 32
        and (Dk % 32 == 0)
        and g.ndim == 3
    ):
        input_type = q.dtype
        state_type = state.dtype
        outs = kernel(
            inputs=[q, k, v, g, beta, state, T],
            template=[
                ("InT", input_type),
                ("StT", state_type),
                ("B", B),
                ("Hk", Hk),
                ("Hv", Hv),
                ("Dk", Dk),
                ("Dv", Dv),
            ],
            grid=(32, Dv, B * Hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(B, T, Hv, Dv), state.shape, (T, B, Hv, Dv, Dk)],
            output_dtypes=[input_type, state_type, state_type],
        )
        return outs[0], outs[1], outs[2]

    # Exact MLX fallback for CPU or small synthetic Dk (< 32)
    cur = state
    ys: List[mx.array] = []
    trajs: List[mx.array] = []
    for t in range(T):
        y_t, cur = gd.gated_delta_ops(
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            g[:, t : t + 1],
            beta[:, t : t + 1],
            cur,
            None,
        )
        ys.append(y_t)
        trajs.append(cur)
    return mx.concatenate(ys, axis=1), cur, mx.stack(trajs, axis=0)


def ensure_lm_gdn_hook_installed() -> bool:
    """Install a zero-overhead thread-local hook on `mlx_lm.models.qwen3_5.GatedDeltaNet.__call__`."""
    global _PATCHED_LM_GDN
    if _PATCHED_LM_GDN:
        return True
    with _PATCH_LOCK:
        if _PATCHED_LM_GDN:
            return True
        try:
            from mlx.nn.layers.distributed import sum_gradients
            from mlx_lm.models import gated_delta as gd
            from mlx_lm.models import qwen3_5 as lm_q35
        except Exception:
            return False

        gdn_cls = getattr(lm_q35, "GatedDeltaNet", None)
        if gdn_cls is None:
            return False
        orig_call = gdn_cls.__call__

        def _wrapped_call(self, inputs: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None):
            rec = getattr(_TLS, "gdn_recorder", None)
            if rec is None or cache is None or mask is not None:
                return orig_call(self, inputs, mask=mask, cache=cache)
            B, S, _ = inputs.shape
            if B != 1 or S <= 1 or id(cache) not in rec["targets"]:
                return orig_call(self, inputs, mask=mask, cache=cache)

            if self.sharding_group is not None:
                inputs = sum_gradients(self.sharding_group)(inputs)

            qkv = self.in_proj_qkv(inputs)
            z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)

            if cache[0] is not None:
                conv_state = cache[0]
            else:
                conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)

            conv_input = mx.concatenate([conv_state, qkv], axis=1)
            n_keep = self.conv_kernel_size - 1
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            conv_out = nn.silu(self.conv1d(conv_input))

            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                    [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                    [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                )
            ]
            state = cache[1]
            q, k = gd.normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)

            out, final_state, state_traj = _gated_delta_with_trajectory(
                q, k, v, a, b, self.A_log, self.dt_bias, state
            )

            cache[1] = final_state
            cache.advance(S)
            rec["entries"][id(cache)] = {
                "conv_input": conv_input,
                "conv_kernel": self.conv_kernel_size,
                "state_traj": state_traj,
                "total_steps": S,
            }

            out = self.norm(out, z)
            out = self.out_proj(out.reshape(B, S, -1))
            if self.sharding_group is not None:
                out = mx.distributed.all_sum(out, group=self.sharding_group)
            return out

        gdn_cls.__call__ = _wrapped_call
        _PATCHED_LM_GDN = True
        return True


def _is_native_spec_arrays_cache(c: Any) -> bool:
    return (
        c is not None
        and callable(getattr(c, "start_speculation", None))
        and callable(getattr(c, "commit_speculation", None))
        and callable(getattr(c, "abort_speculation", None))
    )


def _is_lm_arrays_cache(c: Any) -> bool:
    return (
        c is not None
        and not _is_native_spec_arrays_cache(c)
        and (isinstance(c, ArraysCache) or type(c).__name__ == "ArraysCache")
    )


def supports_zero_replay_speculation(caches: Sequence[Any]) -> bool:
    """Return True if EVERY layer cache supports zero-replay rollback (KVCache trim or GDN trajectory)."""
    has_lm_arrays = False
    for c in caches:
        if c is None:
            continue
        if _is_native_spec_arrays_cache(c):
            continue
        if _is_lm_arrays_cache(c):
            has_lm_arrays = True
            continue
        is_trim = getattr(c, "is_trimmable", None)
        if callable(is_trim) and is_trim():
            continue
        if isinstance(c, (KVCache, QuantizedKVCache)):
            continue
        return False
    if has_lm_arrays:
        return ensure_lm_gdn_hook_installed()
    return True


class ZeroReplayTransaction:
    """Tracks one speculative verification block across mixed KVCache + ArraysCache layers."""

    def __init__(self, caches: Sequence[Any], block_len: int):
        self.caches = list(caches)
        self.block_len = int(block_len)
        self._native_gens: Dict[int, int] = {}
        self._lm_targets: Dict[int, Any] = {}
        self._lm_init_meta: Dict[int, Tuple[Any, Any]] = {}
        self._recorder: Optional[Dict[str, Any]] = None
        self._prev_recorder: Any = None
        self._active = False
        self.committed = False

    def __enter__(self) -> "ZeroReplayTransaction":
        for c in self.caches:
            if _is_native_spec_arrays_cache(c):
                self._native_gens[id(c)] = c.start_speculation(self.block_len)
            elif _is_lm_arrays_cache(c):
                self._lm_targets[id(c)] = c
                self._lm_init_meta[id(c)] = (
                    c.left_padding[...] if isinstance(c.left_padding, mx.array) else c.left_padding,
                    c.lengths[...] if isinstance(c.lengths, mx.array) else c.lengths,
                )
        if self._lm_targets:
            ensure_lm_gdn_hook_installed()
            self._recorder = {"targets": set(self._lm_targets.keys()), "entries": {}}
            self._prev_recorder = getattr(_TLS, "gdn_recorder", None)
            _TLS.gdn_recorder = self._recorder
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._recorder is not None:
            _TLS.gdn_recorder = self._prev_recorder
        self._active = False
        if exc_type is not None and not self.committed:
            self.abort()

    def commit(self, keep_tokens: int) -> bool:
        """Keep the first `keep_tokens` (1..block_len) of the verified block with ZERO replay.

        Returns True if all recurrent layers committed cleanly without needing replay.
        """
        keep = max(0, min(int(keep_tokens), self.block_len))
        trim_kv = self.block_len - keep
        all_ok = True

        for c in self.caches:
            if c is None:
                continue
            cid = id(c)
            if cid in self._native_gens:
                if keep == 0:
                    c.abort_speculation(self._native_gens[cid])
                else:
                    c.commit_speculation(keep, self._native_gens[cid])
            elif cid in self._lm_targets:
                entry = (self._recorder or {}).get("entries", {}).get(cid)
                if entry is None:
                    # Layer wasn't hit by our GDN hook (e.g. non-GDN ArraysCache); caller can fall back
                    all_ok = False
                    continue
                if keep == 0:
                    conv_k = entry["conv_kernel"]
                    c[0] = mx.contiguous(entry["conv_input"][:, : conv_k - 1, :])
                    all_ok = False  # no pre-token-0 state recorded in state_traj
                elif keep < entry["total_steps"]:
                    conv_k = entry["conv_kernel"]
                    c[0] = mx.contiguous(entry["conv_input"][:, keep : keep + conv_k - 1, :])
                    c[1] = entry["state_traj"][keep - 1]
                    lp0, len0 = self._lm_init_meta[cid]
                    c.left_padding = lp0[...] if isinstance(lp0, mx.array) else lp0
                    c.lengths = len0[...] if isinstance(len0, mx.array) else len0
                    c.advance(keep)
                # else keep == total_steps: cache[0] & cache[1] already hold the exact final state!
            elif trim_kv > 0:
                is_trim = getattr(c, "is_trimmable", None)
                if callable(is_trim) and is_trim():
                    c.trim(trim_kv)
                elif hasattr(c, "trim"):
                    c.trim(trim_kv)

        self.committed = True
        return all_ok

    def abort(self) -> None:
        for c in self.caches:
            if c is None:
                continue
            cid = id(c)
            if cid in self._native_gens:
                try:
                    c.abort_speculation(self._native_gens[cid])
                except Exception:
                    pass
        self.committed = True


@contextmanager
def zero_replay_verify(caches: Sequence[Any], block_len: int):
    """Context manager wrapping a single verification forward pass of length `block_len`."""
    tx = ZeroReplayTransaction(caches, block_len)
    with tx:
        yield tx
