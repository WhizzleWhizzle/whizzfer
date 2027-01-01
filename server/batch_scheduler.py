"""Unified continuous-batching scheduler and multi-slot ctypes adapters for all 4 Whizzfer engines:
  - mg2   (Muse Glimmer 1.5 EXL3 + DFlash-2, libmg2.so / mg2.dll, API v3)
  - mg    (Muse Glimmer 1.5 NVFP4 + DFlash-2, libmg.so / mg.dll, API v3)
  - qwen4 (Qwen4-35B-A3B GGUF + MTP, libwhizzfer.so / whizzfer.dll, API v11)
  - m5    (Mistral 5 Nano 95B-A7B + MTP, libm5.so / m5.dll, API v4)

Features:
  - True continuous batching (iteration-level slot admission & retirement for B = 1..64)
  - Automatic speculative decoding (DFlash-2 / MTP) when B == 1, seamless switch to batched decode when B >= 2
  - Chunked prefill interleaving so long prompts never stall active streaming clients
  - Shared-prefix KV/state reuse via fast GPU-to-GPU slot_fork (both co-arriving batches & idle slot reuse;
    works on SWA engines mg/mg2 AND recurrent engines qwen4/m5!)
  - Per-request sampling parameters, EOS sets, max_tokens, cancellation, and live scheduler telemetry.
"""
import collections
import ctypes
import queue
import random
import threading
import time
import uuid


# ------------------------------------------------------------------ abstract adapter interface
class EngineAdapter:
    """Minimal multi-slot backend contract consumed by ContinuousBatchScheduler."""

    backend = "generic"
    lock = None  # optional external mutex shared with single-stream / live-settings endpoints

    def max_slots(self):
        raise NotImplementedError

    def max_ctx(self):
        raise NotImplementedError

    def supports_sampling(self):
        return True

    def supports_spec(self):
        return False

    def slot_reset(self, slot):
        raise NotImplementedError

    def slot_pos(self, slot):
        raise NotImplementedError

    def slot_history(self, slot):
        raise NotImplementedError

    def slot_has_spec(self, slot):
        return False

    def slot_set_sampling(self, slot, temperature, top_p, top_k, seed):
        pass

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        """Copy prefix [0..n_prefix) from src_slot to dst_slot. Returns n_prefix on success, < 0 if unsupported."""
        return -1

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        """Feed toks at pos0 into slot. Returns first generated token if compute_logits else 0; < 0 on error."""
        raise NotImplementedError

    def slot_decode_spec(self, slot, max_emit, eos_ids):
        """Run one speculative (or single-token) decode step on slot.
        Returns (emitted_toks, drafted_flags, proposed, accepted, hit_eos)."""
        toks, eos = self.decode_batch([slot], eos_ids)
        t = toks[0] if toks else -1
        if t < 0 or (eos and eos[0]) or t in eos_ids:
            return [], [], 0, 0, True
        return [t], [0], 0, 0, False

    def decode_batch(self, slots, eos_ids):
        """Advance all `slots` by 1 token in lockstep. Returns (next_toks, eos_flags)."""
        raise NotImplementedError

    def last_error(self):
        return ""


# ------------------------------------------------------------------ ctypes adapters for all 4 C APIs
class _MGBaseBatchAdapter(EngineAdapter):
    """Shared ctypes adapter for mg2 (EXL3) and mg (NVFP4), both exporting mg_* v3."""

    def __init__(self, lib, handle, eos_ids=(200001, 200008), lock=None, backend="mg"):
        self.lib = L = lib
        self.h = handle
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.lock = lock
        self.backend = backend

        L.mg_last_error.restype = ctypes.c_char_p
        L.mg_max_ctx.restype = ctypes.c_int
        L.mg_max_ctx.argtypes = [ctypes.c_void_p]
        L.mg_max_slots.restype = ctypes.c_int
        L.mg_max_slots.argtypes = [ctypes.c_void_p]
        L.mg_has_dflash.restype = ctypes.c_int
        L.mg_has_dflash.argtypes = [ctypes.c_void_p]
        L.mg_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mg_slot_pos.restype = ctypes.c_int
        L.mg_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mg_slot_cur_tok.restype = ctypes.c_int
        L.mg_slot_cur_tok.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mg_slot_has_dflash.restype = ctypes.c_int
        L.mg_slot_has_dflash.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mg_slot_history.restype = ctypes.c_int
        L.mg_slot_history.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.mg_slot_set_sampling.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint32
        ]
        L.mg_slot_fork.restype = ctypes.c_int
        L.mg_slot_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.mg_slot_prefill_chunk.restype = ctypes.c_int
        L.mg_slot_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        L.mg_slot_decode_spec.restype = ctypes.c_int
        L.mg_slot_decode_spec.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.mg_decode_batch.restype = ctypes.c_int
        L.mg_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]

        self._max_slots = int(L.mg_max_slots(self.h))
        self._max_ctx = int(L.mg_max_ctx(self.h))
        self._has_dflash = bool(L.mg_has_dflash(self.h))
        self._spec_toks = (ctypes.c_int * 32)()
        self._spec_dr = (ctypes.c_int * 32)()

    def max_slots(self):
        return self._max_slots

    def max_ctx(self):
        return self._max_ctx

    def supports_sampling(self):
        return True

    def supports_spec(self):
        return self._has_dflash

    def last_error(self):
        raw = self.lib.mg_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def slot_reset(self, slot):
        self.lib.mg_slot_reset(self.h, int(slot))

    def slot_pos(self, slot):
        return int(self.lib.mg_slot_pos(self.h, int(slot)))

    def slot_history(self, slot):
        n = int(self.lib.mg_slot_history(self.h, int(slot), None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.mg_slot_history(self.h, int(slot), buf, n)
        return list(buf[:n])

    def slot_has_spec(self, slot):
        return self._has_dflash and bool(self.lib.mg_slot_has_dflash(self.h, int(slot)))

    def slot_set_sampling(self, slot, temperature, top_p, top_k, seed):
        self.lib.mg_slot_set_sampling(
            self.h, int(slot), float(temperature), float(top_p), int(top_k), int(seed) & 0xFFFFFFFF
        )

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        return int(self.lib.mg_slot_fork(self.h, int(src_slot), int(dst_slot), int(n_prefix)))

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        n = len(toks)
        arr = (ctypes.c_int * n)(*toks)
        return int(self.lib.mg_slot_prefill_chunk(
            self.h, int(slot), arr, n, int(pos0), 1 if compute_logits else 0, 1 if claim_spec else 0
        ))

    def slot_decode_spec(self, slot, max_emit, eos_ids):
        cap = max(1, min(32, int(max_emit)))
        c_prop = ctypes.c_int(0)
        c_acc = ctypes.c_int(0)
        c_eos = ctypes.c_int(0)
        got = int(self.lib.mg_slot_decode_spec(
            self.h, int(slot), cap, self._spec_toks, self._spec_dr,
            ctypes.byref(c_prop), ctypes.byref(c_acc), ctypes.byref(c_eos),
        ))
        toks = [int(self._spec_toks[k]) for k in range(max(0, got))]
        dr = [int(self._spec_dr[k]) for k in range(max(0, got))]
        return toks, dr, int(c_prop.value), int(c_acc.value), bool(c_eos.value)

    def decode_batch(self, slots, eos_ids):
        b = len(slots)
        s_arr = (ctypes.c_int * b)(*[int(s) for s in slots])
        out_t = (ctypes.c_int * b)()
        out_e = (ctypes.c_int * b)()
        r = int(self.lib.mg_decode_batch(self.h, s_arr, b, out_t, out_e))
        if r < 0:
            raise RuntimeError(f"mg_decode_batch failed: {self.last_error()}")
        return [int(out_t[i]) for i in range(b)], [bool(out_e[i]) for i in range(b)]


class MG2BatchAdapter(_MGBaseBatchAdapter):
    def __init__(self, lib, handle, eos_ids=(200001, 200008), lock=None):
        super().__init__(lib, handle, eos_ids=eos_ids, lock=lock, backend="mg2")


class MGBatchAdapter(_MGBaseBatchAdapter):
    def __init__(self, lib, handle, eos_ids=(200001, 200008), lock=None):
        super().__init__(lib, handle, eos_ids=eos_ids, lock=lock, backend="mg")


class Qwen4BatchAdapter(EngineAdapter):
    """ctypes adapter for Qwen4-35B-A3B (libwhizzfer.so / whizzfer.dll, API v11)."""

    backend = "qwen4"

    def __init__(self, lib, handle, max_ctx, eos_ids=(248046, 248044), lock=None, spec_enabled=True):
        self.lib = L = lib
        self.h = handle
        self._max_ctx = int(max_ctx)
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.lock = lock
        self._spec_enabled = bool(spec_enabled)

        if hasattr(L, "mdl_last_error"):
            L.mdl_last_error.restype = ctypes.c_char_p
        L.mdl_max_slots.restype = ctypes.c_int
        L.mdl_max_slots.argtypes = [ctypes.c_void_p]
        L.mdl_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_slot_pos.restype = ctypes.c_int
        L.mdl_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_slot_cur_tok.restype = ctypes.c_int
        L.mdl_slot_cur_tok.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_slot_history.restype = ctypes.c_int
        L.mdl_slot_history.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.mdl_slot_has_spec.restype = ctypes.c_int
        L.mdl_slot_has_spec.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_slot_set_sampling.restype = ctypes.c_int
        L.mdl_slot_set_sampling.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64
        ]
        L.mdl_slot_fork.restype = ctypes.c_int
        L.mdl_slot_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.mdl_slot_prefill_chunk.restype = ctypes.c_int
        L.mdl_slot_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        L.mdl_slot_decode_spec.restype = ctypes.c_int
        L.mdl_slot_decode_spec.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.mdl_decode_batch.restype = ctypes.c_int
        L.mdl_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]

        self._max_slots = int(L.mdl_max_slots(self.h))
        self._spec_buf = (ctypes.c_int * 16)()

    def max_slots(self):
        return self._max_slots

    def max_ctx(self):
        return self._max_ctx

    def supports_sampling(self):
        return True

    def supports_spec(self):
        return self._spec_enabled

    def last_error(self):
        if hasattr(self.lib, "mdl_last_error"):
            raw = self.lib.mdl_last_error()
            return raw.decode("utf-8", "replace") if raw else ""
        return ""

    def slot_reset(self, slot):
        self.lib.mdl_slot_reset(self.h, int(slot))

    def slot_pos(self, slot):
        return int(self.lib.mdl_slot_pos(self.h, int(slot)))

    def slot_history(self, slot):
        n = int(self.lib.mdl_slot_history(self.h, int(slot), None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.mdl_slot_history(self.h, int(slot), buf, n)
        return list(buf[:n])

    def slot_has_spec(self, slot):
        return self._spec_enabled and bool(self.lib.mdl_slot_has_spec(self.h, int(slot)))

    def slot_set_sampling(self, slot, temperature, top_p, top_k, seed):
        r = int(self.lib.mdl_slot_set_sampling(
            self.h, int(slot), float(temperature), float(top_p), int(top_k), int(seed) & ((1 << 64) - 1)
        ))
        if r < 0:
            raise RuntimeError(f"mdl_slot_set_sampling failed: {self.last_error()}")

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        return int(self.lib.mdl_slot_fork(self.h, int(src_slot), int(dst_slot), int(n_prefix)))

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        n = len(toks)
        arr = (ctypes.c_int * n)(*toks)
        return int(self.lib.mdl_slot_prefill_chunk(
            self.h, int(slot), arr, n, int(pos0), 1 if compute_logits else 0, 1 if claim_spec else 0
        ))

    def slot_decode_spec(self, slot, max_emit, eos_ids):
        cap = max(1, min(16, int(max_emit)))
        n = int(self.lib.mdl_slot_decode_spec(self.h, int(slot), self._spec_buf, cap))
        if n <= 0:
            return [], [], 0, 0, True
        toks, dr = [], []
        hit_eos = False
        for k in range(n):
            t = int(self._spec_buf[k])
            if t in eos_ids:
                hit_eos = True
                break
            toks.append(t)
            dr.append(1 if k < n - 1 else 0)
        acc = max(0, n - 1)
        return toks, dr, acc, acc, hit_eos

    def decode_batch(self, slots, eos_ids):
        b = len(slots)
        s_arr = (ctypes.c_int * b)(*[int(s) for s in slots])
        out_t = (ctypes.c_int * b)()
        r = int(self.lib.mdl_decode_batch(self.h, s_arr, b, out_t))
        if r < 0:
            raise RuntimeError(f"mdl_decode_batch failed: {self.last_error()}")
        toks = [int(out_t[i]) for i in range(b)]
        eos = [(t < 0 or t in eos_ids) for t in toks]
        return toks, eos


class M5BatchAdapter(EngineAdapter):
    """ctypes adapter for Mistral 5 Nano (libm5.so / m5.dll, API v4)."""

    backend = "m5"

    def __init__(self, lib, handle, eos_ids=(2,), lock=None):
        self.lib = L = lib
        self.h = handle
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.lock = lock

        L.m5_last_error.restype = ctypes.c_char_p
        L.m5_max_ctx.restype = ctypes.c_int
        L.m5_max_ctx.argtypes = [ctypes.c_void_p]
        L.m5_max_slots.restype = ctypes.c_int
        L.m5_max_slots.argtypes = [ctypes.c_void_p]
        L.m5_has_mtp.restype = ctypes.c_int
        L.m5_has_mtp.argtypes = [ctypes.c_void_p]
        L.m5_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5_slot_pos.restype = ctypes.c_int
        L.m5_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5_slot_cur_tok.restype = ctypes.c_int
        L.m5_slot_cur_tok.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5_slot_has_spec.restype = ctypes.c_int
        L.m5_slot_has_spec.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.m5_slot_history.restype = ctypes.c_int
        L.m5_slot_history.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.m5_slot_fork.restype = ctypes.c_int
        L.m5_slot_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.m5_slot_prefill_chunk.restype = ctypes.c_int
        L.m5_slot_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        L.m5_slot_decode_spec.restype = ctypes.c_int
        L.m5_slot_decode_spec.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.m5_decode_batch.restype = ctypes.c_int
        L.m5_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]

        self._max_slots = int(L.m5_max_slots(self.h))
        self._max_ctx = int(L.m5_max_ctx(self.h))
        self._has_mtp = bool(L.m5_has_mtp(self.h))
        self._spec_toks = (ctypes.c_int * 8)()
        self._spec_dr = (ctypes.c_int * 8)()

    def max_slots(self):
        return self._max_slots

    def max_ctx(self):
        return self._max_ctx

    def supports_sampling(self):
        return False

    def supports_spec(self):
        return self._has_mtp

    def last_error(self):
        raw = self.lib.m5_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def slot_reset(self, slot):
        self.lib.m5_slot_reset(self.h, int(slot))

    def slot_pos(self, slot):
        return int(self.lib.m5_slot_pos(self.h, int(slot)))

    def slot_history(self, slot):
        n = int(self.lib.m5_slot_history(self.h, int(slot), None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.m5_slot_history(self.h, int(slot), buf, n)
        return list(buf[:n])

    def slot_has_spec(self, slot):
        return self._has_mtp and bool(self.lib.m5_slot_has_spec(self.h, int(slot)))

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        return int(self.lib.m5_slot_fork(self.h, int(src_slot), int(dst_slot), int(n_prefix)))

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        n = len(toks)
        arr = (ctypes.c_int * n)(*toks)
        return int(self.lib.m5_slot_prefill_chunk(
            self.h, int(slot), arr, n, int(pos0), 1 if compute_logits else 0, 1 if claim_spec else 0
        ))

    def slot_decode_spec(self, slot, max_emit, eos_ids):
        cap = max(1, min(8, int(max_emit)))
        c_prop = ctypes.c_int(0)
        c_acc = ctypes.c_int(0)
        c_eos = ctypes.c_int(0)
        got = int(self.lib.m5_slot_decode_spec(
            self.h, int(slot), cap, self._spec_toks, self._spec_dr,
            ctypes.byref(c_prop), ctypes.byref(c_acc), ctypes.byref(c_eos),
        ))
        toks = [int(self._spec_toks[k]) for k in range(max(0, got))]
        dr = [int(self._spec_dr[k]) for k in range(max(0, got))]
        return toks, dr, int(c_prop.value), int(c_acc.value), bool(c_eos.value)

    def decode_batch(self, slots, eos_ids):
        b = len(slots)
        s_arr = (ctypes.c_int * b)(*[int(s) for s in slots])
        out_t = (ctypes.c_int * b)()
        out_e = (ctypes.c_int * b)()
        r = int(self.lib.m5_decode_batch(self.h, s_arr, b, out_t, out_e))
        if r < 0:
            raise RuntimeError(f"m5_decode_batch failed: {self.last_error()}")
        return [int(out_t[i]) for i in range(b)], [bool(out_e[i]) for i in range(b)]


class Q35BatchAdapter(EngineAdapter):
    """ctypes adapter for Whizzfer q35 (Qwen3.5-9B / Ajax-9B GGUF & EXL3 + Multi-LoRA, libq35.so / q35.dll)."""

    backend = "q35"

    def __init__(self, lib, handle, eos_ids=(248046, 248044), lock=None):
        self.lib = L = lib
        self.h = handle
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.lock = lock

        L.q35_last_error.restype = ctypes.c_char_p
        L.q35_max_ctx.restype = ctypes.c_int
        L.q35_max_ctx.argtypes = [ctypes.c_void_p]
        L.q35_max_slots.restype = ctypes.c_int
        L.q35_max_slots.argtypes = [ctypes.c_void_p]
        L.q35_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q35_slot_pos.restype = ctypes.c_int
        L.q35_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q35_slot_cur_tok.restype = ctypes.c_int
        L.q35_slot_cur_tok.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q35_slot_history.restype = ctypes.c_int
        L.q35_slot_history.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.q35_slot_set_sampling.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint32
        ]
        L.q35_slot_fork.restype = ctypes.c_int
        L.q35_slot_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.q35_slot_prefill_chunk.restype = ctypes.c_int
        L.q35_slot_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        L.q35_decode_batch.restype = ctypes.c_int
        L.q35_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]

        self._max_slots = int(L.q35_max_slots(self.h))
        self._max_ctx = int(L.q35_max_ctx(self.h))

    def max_slots(self):
        return self._max_slots

    def max_ctx(self):
        return self._max_ctx

    def supports_sampling(self):
        return True

    def supports_spec(self):
        return False

    def last_error(self):
        raw = self.lib.q35_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def slot_reset(self, slot):
        self.lib.q35_slot_reset(self.h, int(slot))

    def slot_pos(self, slot):
        return int(self.lib.q35_slot_pos(self.h, int(slot)))

    def slot_history(self, slot):
        n = int(self.lib.q35_slot_history(self.h, int(slot), None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.q35_slot_history(self.h, int(slot), buf, n)
        return list(buf[:n])

    def slot_set_sampling(self, slot, temperature, top_p, top_k, seed):
        self.lib.q35_slot_set_sampling(
            self.h, int(slot), float(temperature), float(top_p), int(top_k), int(seed) & 0xFFFFFFFF
        )

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        return int(self.lib.q35_slot_fork(self.h, int(src_slot), int(dst_slot), int(n_prefix)))

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        n = len(toks)
        arr = (ctypes.c_int * n)(*toks)
        return int(self.lib.q35_slot_prefill_chunk(
            self.h, int(slot), arr, n, int(pos0), 1 if compute_logits else 0
        ))

    def decode_batch(self, slots, eos_ids):
        b = len(slots)
        s_arr = (ctypes.c_int * b)(*[int(s) for s in slots])
        out_t = (ctypes.c_int * b)()
        out_e = (ctypes.c_int * b)()
        r = int(self.lib.q35_decode_batch(self.h, s_arr, b, out_t, out_e))
        if r < 0:
            raise RuntimeError(f"q35_decode_batch failed: {self.last_error()}")
        return [int(out_t[i]) for i in range(b)], [bool(out_e[i]) for i in range(b)]


# ------------------------------------------------------------------ request handle & scheduler
def _common_prefix_len(a, b):
    m = min(len(a), len(b))
    k = 0
    while k < m and a[k] == b[k]:
        k += 1
    return k


class BatchRequestHandle:
    """Thread-safe stream handle returned by ContinuousBatchScheduler.submit()."""

    def __init__(self, req_id, prompt_ids, max_tokens, eos_ids, temperature, top_p, top_k, seed, cancel_event, wake_fn):
        self.req_id = req_id
        self.prompt_ids = list(prompt_ids)
        self.max_tokens = int(max_tokens)
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.cancel_event = cancel_event or threading.Event()
        self._wake = wake_fn
        self.queue = queue.Queue()
        self.stats = None

        # Scheduler-owned mutable state
        self.slot = -1
        self.submitted_t = time.perf_counter()
        self.prefill_start_t = 0.0
        self.prefill_done_t = 0.0
        self.prefill_pos = 0
        self.cached_tokens = 0
        self.shared_prefix_len = 0
        self.fork_peers = []
        self.generated = 0
        self.spec_passes = 0
        self.batch_passes = 0
        self.draft_proposed = 0
        self.draft_accepted = 0
        self.pass_hist = {}
        self._closed = False

    def cancel(self):
        self.cancel_event.set()
        self._wake()

    def iter_tokens(self):
        """Yields (token_id, is_drafted, pass_no) until completion; sets self.stats on return."""
        while True:
            item = self.queue.get()
            kind = item[0]
            if kind == "tok":
                yield item[1], item[2], item[3]
            elif kind == "done":
                self.stats = item[1]
                return
            elif kind == "error":
                raise item[1]

    def collect(self):
        """Synchronously collect all generated token ids and return (token_ids, stats_dict)."""
        toks = []
        for tid, _, _ in self.iter_tokens():
            toks.append(tid)
        return toks, self.stats or {}


class ContinuousBatchScheduler:
    """Background continuous-batching scheduler driving any EngineAdapter."""

    def __init__(self, adapter, pf_chunk=512, max_batch=None, min_prefix_fork=32):
        self.adapter = adapter
        self.pf_chunk = max(16, int(pf_chunk))
        self.min_prefix_fork = max(8, int(min_prefix_fork))
        cap = int(adapter.max_slots())
        self.max_slots = max(1, min(cap, int(max_batch))) if max_batch else max(1, cap)
        self.max_ctx = int(adapter.max_ctx())

        self._cv = threading.Condition()
        self._waiting = collections.deque()
        self._prefilling = []
        self._decoding = []
        self._idle_slots = list(range(self.max_slots))
        self._slot_hist = {s: [] for s in range(self.max_slots)}
        self._slot_lru = {s: 0.0 for s in range(self.max_slots)}
        self._stop = False
        self._thread = None

        self._stats_lock = threading.Lock()
        self._stats = {
            "max_slots": self.max_slots,
            "total_requests": 0,
            "completed_requests": 0,
            "canceled_requests": 0,
            "peak_batch_size": 0,
            "active_decode_slots": 0,
            "active_prefill_slots": 0,
            "queued_requests": 0,
            "batch_steps": 0,
            "spec_steps": 0,
            "fork_hits": 0,
            "in_place_hits": 0,
            "cached_tokens_total": 0,
            "prompt_tokens_total": 0,
            "completion_tokens_total": 0,
            "draft_proposed_total": 0,
            "draft_accepted_total": 0,
        }

    def start(self):
        with self._cv:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._run, name=f"whizzfer-batch-{self.adapter.backend}", daemon=True)
            self._thread.start()

    def stop(self, timeout=5.0):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)

    def _wake(self):
        with self._cv:
            self._cv.notify_all()

    def submit(self, prompt_ids, max_tokens=512, eos_ids=(), temperature=0.0, top_p=0.95, top_k=64,
               seed=None, cancel_event=None):
        """Enqueue a prompt for continuous-batched generation and return a BatchRequestHandle."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        avail = self.max_ctx - len(prompt_ids) - 1
        if avail <= 0:
            raise ValueError(f"prompt ({len(prompt_ids)} tokens) exceeds context ({self.max_ctx})")
        max_tok = max(1, min(int(max_tokens), avail))
        temp = float(temperature)
        if seed is None:
            seed_v = random.getrandbits(32) if temp > 0.0 else 42
        else:
            seed_v = int(seed) & ((1 << 64) - 1)
        if not eos_ids:
            eos_ids = getattr(self.adapter, "eos_ids", ())
        handle = BatchRequestHandle(
            req_id="breq_" + uuid.uuid4().hex[:12],
            prompt_ids=prompt_ids,
            max_tokens=max_tok,
            eos_ids=eos_ids,
            temperature=temp,
            top_p=float(top_p),
            top_k=int(top_k),
            seed=seed_v,
            cancel_event=cancel_event,
            wake_fn=self._wake,
        )
        self.start()
        with self._cv:
            self._waiting.append(handle)
            with self._stats_lock:
                self._stats["total_requests"] += 1
                self._stats["queued_requests"] = len(self._waiting)
            self._cv.notify_all()
        return handle

    def stats(self):
        with self._stats_lock:
            return dict(self._stats)

    def _call(self, fn, *args, **kwargs):
        lk = self.adapter.lock
        if lk is not None:
            with lk:
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    def _finish_req(self, req, finish_reason, error=None):
        if req._closed:
            return
        req._closed = True
        now = time.perf_counter()
        if req.slot >= 0:
            s = req.slot
            req.slot = -1
            try:
                self._slot_hist[s] = self._call(self.adapter.slot_history, s)
            except Exception:
                self._slot_hist[s] = []
            self._slot_lru[s] = now
            if s not in self._idle_slots:
                self._idle_slots.append(s)

        pf_ms = ((req.prefill_done_t - req.prefill_start_t) * 1e3) if (req.prefill_done_t and req.prefill_start_t) else 0.0
        dec_ms = ((now - req.prefill_done_t) * 1e3) if req.prefill_done_t else 0.0
        total_passes = req.spec_passes + req.batch_passes
        drafting = None
        if req.spec_passes > 0:
            drafting = {
                "proposed": req.draft_proposed,
                "accepted": req.draft_accepted,
                "passes": req.spec_passes,
                "accept_rate": (req.draft_accepted / req.draft_proposed) if req.draft_proposed else None,
                "tokens_per_pass": ((req.draft_accepted + req.spec_passes) / req.spec_passes),
            }
        st = {
            "req_id": req.req_id,
            "prompt_tokens": len(req.prompt_ids),
            "cached_tokens": req.cached_tokens,
            "completion_tokens": req.generated,
            "finish_reason": finish_reason,
            "prefill_ms": pf_ms,
            "decode_ms": dec_ms,
            "queue_ms": ((req.prefill_start_t - req.submitted_t) * 1e3) if req.prefill_start_t else 0.0,
            "spec_passes": req.spec_passes,
            "batch_passes": req.batch_passes,
            "total_passes": total_passes,
            "pass_hist": dict(req.pass_hist),
            "drafting": drafting,
        }
        with self._stats_lock:
            if finish_reason == "cancelled":
                self._stats["canceled_requests"] += 1
            elif error is None:
                self._stats["completed_requests"] += 1
            self._stats["prompt_tokens_total"] += len(req.prompt_ids)
            self._stats["completion_tokens_total"] += req.generated
            self._stats["draft_proposed_total"] += req.draft_proposed
            self._stats["draft_accepted_total"] += req.draft_accepted
        if error is not None:
            req.queue.put(("error", error))
        else:
            req.queue.put(("done", st))

    def _pick_free_slot(self, avoid_slots=()):
        """Pick an idle slot, preferring slot 0 when completely idle (for MTP/DFlash) else LRU idle slot."""
        cands = [s for s in self._idle_slots if s not in avoid_slots]
        if not cands:
            return -1
        if 0 in cands and not self._decoding and not self._prefilling:
            self._idle_slots.remove(0)
            return 0
        # Prefer slots with empty history first, otherwise oldest LRU slot
        cands.sort(key=lambda s: (1 if self._slot_hist.get(s) else 0, self._slot_lru.get(s, 0.0), s))
        chosen = cands[0]
        self._idle_slots.remove(chosen)
        return chosen

    def _try_reuse_existing_slot(self, req):
        """Try matching req.prompt_ids against any idle or active slot's resident prefix.
        Returns (slot_id, reused_len) or (-1, 0)."""
        p = req.prompt_ids
        best_idle = None  # (matched, exact_match_flag, slot)
        for s in self._idle_slots:
            h = self._slot_hist.get(s)
            if not h:
                continue
            m = _common_prefix_len(p, h)
            # Need at least 1 new token to compute logits for first generated token
            m = min(m, len(p) - 1)
            if m >= self.min_prefix_fork:
                exact = 1 if m == len(h) else 0
                cand = (m, exact, s)
                if best_idle is None or cand > best_idle:
                    best_idle = cand

        if best_idle is not None:
            m, exact, s = best_idle
            if exact:
                self._idle_slots.remove(s)
                with self._stats_lock:
                    self._stats["in_place_hits"] += 1
                    self._stats["cached_tokens_total"] += m
                return s, m
            # Partial prefix match on idle slot: try in-place fork/rollback (works on mg/mg2 within SWA window)
            fk = self._call(self.adapter.slot_fork, s, s, m)
            if fk == m:
                self._idle_slots.remove(s)
                self._slot_hist[s] = list(p[:m])
                with self._stats_lock:
                    self._stats["fork_hits"] += 1
                    self._stats["cached_tokens_total"] += m
                return s, m

        # Try GPU D2D fork from any other slot (active or idle) into a free slot
        best_src = None  # (matched, src_slot)
        for s in range(self.max_slots):
            h = self._slot_hist.get(s)
            if not h:
                continue
            m = min(_common_prefix_len(p, h), len(p) - 1)
            if m >= self.min_prefix_fork:
                if best_src is None or m > best_src[0]:
                    best_src = (m, s)
        if best_src is not None:
            m, src = best_src
            dst = self._pick_free_slot(avoid_slots=(src,))
            if dst >= 0:
                fk = self._call(self.adapter.slot_fork, src, dst, m)
                if fk == m:
                    self._slot_hist[dst] = list(p[:m])
                    with self._stats_lock:
                        self._stats["fork_hits"] += 1
                        self._stats["cached_tokens_total"] += m
                    return dst, m
                # Fork unsupported (e.g. recurrent engine with src_pos > m): return dst to idle
                self._idle_slots.append(dst)
        return -1, 0

    def _admit_waiting(self):
        # Pull waiting requests under lock
        while self._idle_slots:
            with self._cv:
                while self._waiting and self._waiting[0].cancel_event.is_set():
                    c = self._waiting.popleft()
                    self._finish_req(c, "cancelled")
                if not self._waiting:
                    break
                req = self._waiting.popleft()

            # 0. Check if an already-prefilling leader shares a longer prefix than any idle slot!
            best_idle_m = 0
            for s in range(self.max_slots):
                h = self._slot_hist.get(s)
                if h:
                    best_idle_m = max(best_idle_m, min(_common_prefix_len(req.prompt_ids, h), len(req.prompt_ids) - 1))
            piggy_lead = None
            piggy_lcp = 0
            for lead in self._prefilling:
                lcp = min(_common_prefix_len(req.prompt_ids, lead.prompt_ids),
                          len(req.prompt_ids) - 1, len(lead.prompt_ids) - 1)
                if lcp >= self.min_prefix_fork and lcp > best_idle_m + 16 and lead.prefill_pos < lcp:
                    if lead.shared_prefix_len == 0 or lead.shared_prefix_len == lcp:
                        if lcp > piggy_lcp:
                            piggy_lead, piggy_lcp = lead, lcp
            if piggy_lead is not None:
                pslot = self._pick_free_slot()
                if pslot >= 0:
                    req.slot = pslot
                    req.prefill_start_t = time.perf_counter()
                    piggy_lead.shared_prefix_len = piggy_lcp
                    piggy_lead.fork_peers.append(req)
                    continue

            # 1. Try reusing an existing resident slot or GPU-forking from one, else allocate a fresh slot
            slot, reused = self._try_reuse_existing_slot(req)
            if slot < 0:
                slot = self._pick_free_slot()
                if slot < 0:
                    with self._cv:
                        self._waiting.appendleft(req)
                    break
                reused = 0

            req.slot = slot
            req.prefill_pos = reused
            req.cached_tokens = reused
            req.prefill_start_t = time.perf_counter()

            # 2. Group co-arriving waiting peers sharing a longer prefix L > reused so we prefill [reused..L) ONCE
            #    and GPU-fork at exact pos == L (works on BOTH SWA mg/mg2 and recurrent qwen4/m5!).
            if self._idle_slots:
                peers = []
                min_lcp = max(self.min_prefix_fork, reused + 16)
                common_l = len(req.prompt_ids) - 1
                with self._cv:
                    rem_q = collections.deque()
                    while self._waiting:
                        cand = self._waiting.popleft()
                        if cand.cancel_event.is_set():
                            self._finish_req(cand, "cancelled")
                            continue
                        if len(peers) < len(self._idle_slots):
                            lcp = min(_common_prefix_len(req.prompt_ids, cand.prompt_ids),
                                      len(req.prompt_ids) - 1, len(cand.prompt_ids) - 1)
                            if lcp >= min_lcp:
                                common_l = min(common_l, lcp)
                                peers.append(cand)
                                continue
                        rem_q.append(cand)
                    self._waiting = rem_q
                if peers and common_l >= min_lcp:
                    req.shared_prefix_len = common_l
                    for peer in peers:
                        pslot = self._pick_free_slot()
                        if pslot < 0:
                            with self._cv:
                                self._waiting.appendleft(peer)
                            continue
                        peer.slot = pslot
                        peer.prefill_start_t = time.perf_counter()
                        req.fork_peers.append(peer)

            self._prefilling.append(req)

    def _prune_canceled(self):
        # Cancel any prefilling requests (releasing forked peers safely if leader cancels!)
        still_pf = []
        for r in self._prefilling:
            if r.cancel_event.is_set():
                peers = r.fork_peers
                r.fork_peers = []
                self._finish_req(r, "cancelled")
                for p in peers:
                    if p.cancel_event.is_set():
                        self._finish_req(p, "cancelled")
                    else:
                        p.prefill_pos = 0
                        still_pf.append(p)
            else:
                # Also drop any individually canceled fork_peers
                live_peers = []
                for p in r.fork_peers:
                    if p.cancel_event.is_set():
                        self._finish_req(p, "cancelled")
                    else:
                        live_peers.append(p)
                r.fork_peers = live_peers
                still_pf.append(r)
        self._prefilling = still_pf

        still_dec = []
        for r in self._decoding:
            if r.cancel_event.is_set():
                self._finish_req(r, "cancelled")
            else:
                still_dec.append(r)
        self._decoding = still_dec

    def _step_one_prefill_chunk(self):
        if not self._prefilling:
            return
        # Prioritize any request that has fork_peers waiting to unblock them immediately
        idx = 0
        for i, r in enumerate(self._prefilling):
            if r.fork_peers:
                idx = i
                break
        req = self._prefilling[idx]

        p = req.prompt_ids
        if req.shared_prefix_len > req.prefill_pos:
            chunk_end = min(req.prefill_pos + self.pf_chunk, req.shared_prefix_len)
        else:
            chunk_end = min(req.prefill_pos + self.pf_chunk, len(p))

        is_final = (chunk_end == len(p))
        with self._cv:
            waiting_n = len(self._waiting)
        solo = (len(self._decoding) == 0 and len(self._prefilling) == 1 and waiting_n == 0 and not req.fork_peers)
        claim_spec = solo and self.adapter.supports_spec()

        try:
            if is_final and self.adapter.supports_sampling():
                self._call(
                    self.adapter.slot_set_sampling,
                    req.slot, req.temperature, req.top_p, req.top_k, req.seed,
                )
            seg = p[req.prefill_pos:chunk_end]
            res = self._call(
                self.adapter.slot_prefill_chunk,
                req.slot, seg, req.prefill_pos, is_final, claim_spec,
            )
            if res < 0:
                raise RuntimeError(f"slot_prefill_chunk failed: {self.adapter.last_error()}")
        except Exception as exc:
            self._prefilling.pop(idx)
            peers = req.fork_peers
            req.fork_peers = []
            self._finish_req(req, "error", error=exc)
            for peer in peers:
                if peer.cancel_event.is_set():
                    self._finish_req(peer, "cancelled")
                else:
                    peer.prefill_pos = 0
                    self._prefilling.append(peer)
            return

        req.prefill_pos = chunk_end
        self._slot_hist[req.slot] = list(p[:chunk_end])

        # Unblock co-arriving fork_peers as soon as shared prefix completes (exact pos == shared_prefix_len!)
        if req.shared_prefix_len > 0 and req.prefill_pos == req.shared_prefix_len and req.fork_peers:
            peers = req.fork_peers
            req.fork_peers = []
            for peer in peers:
                if peer.cancel_event.is_set():
                    self._finish_req(peer, "cancelled")
                    continue
                fk = self._call(self.adapter.slot_fork, req.slot, peer.slot, req.shared_prefix_len)
                if fk == req.shared_prefix_len:
                    peer.prefill_pos = fk
                    peer.cached_tokens = fk
                    self._slot_hist[peer.slot] = list(p[:fk])
                    with self._stats_lock:
                        self._stats["fork_hits"] += 1
                        self._stats["cached_tokens_total"] += fk
                else:
                    peer.prefill_pos = 0
                self._prefilling.append(peer)

        if is_final:
            self._prefilling.pop(idx)
            req.prefill_done_t = time.perf_counter()
            if res in req.eos_ids:
                self._finish_req(req, "stop")
                return
            req.generated = 1
            req.queue.put(("tok", int(res), 0, 0))
            if req.generated >= req.max_tokens:
                self._finish_req(req, "length")
            else:
                self._decoding.append(req)

    def _step_decode(self):
        if not self._decoding:
            return
        b = len(self._decoding)
        with self._stats_lock:
            if b > self._stats["peak_batch_size"]:
                self._stats["peak_batch_size"] = b

        # Fast path A: Solo B == 1 with synced speculative decoding (DFlash-2 / MTP)
        with self._cv:
            waiting_n = len(self._waiting)
        if (
            b == 1
            and not self._prefilling
            and waiting_n == 0
            and self.adapter.supports_spec()
            and self._decoding[0].max_tokens - self._decoding[0].generated > 1
            and self._call(self.adapter.slot_has_spec, self._decoding[0].slot)
        ):
            req = self._decoding[0]
            rem = req.max_tokens - req.generated
            try:
                toks, dr, prop, acc, hit_eos = self._call(
                    self.adapter.slot_decode_spec, req.slot, rem, req.eos_ids
                )
            except Exception as exc:
                self._decoding.clear()
                self._finish_req(req, "error", error=exc)
                return
            req.spec_passes += 1
            req.draft_proposed += prop
            req.draft_accepted += acc
            pk = str(max(1, len(toks)))
            req.pass_hist[pk] = req.pass_hist.get(pk, 0) + 1
            with self._stats_lock:
                self._stats["spec_steps"] += 1

            stopped_eos = hit_eos
            for k, tok in enumerate(toks):
                if tok in req.eos_ids:
                    stopped_eos = True
                    break
                if req.generated >= req.max_tokens:
                    break
                req.generated += 1
                self._slot_hist[req.slot].append(tok)
                req.queue.put(("tok", tok, int(dr[k]) if k < len(dr) else 0, req.spec_passes))
            if stopped_eos:
                self._decoding.clear()
                self._finish_req(req, "stop")
            elif req.generated >= req.max_tokens or not toks:
                self._decoding.clear()
                self._finish_req(req, "length")
            return

        # Fast path B: Continuous-batched lockstep decode across all active decoding slots
        active = list(self._decoding)
        slots = [r.slot for r in active]
        eos_union = set()
        for r in active:
            eos_union.update(r.eos_ids)
        try:
            next_toks, eos_flags = self._call(self.adapter.decode_batch, slots, eos_union)
        except Exception as exc:
            self._decoding.clear()
            for r in active:
                self._finish_req(r, "error", error=exc)
            return

        with self._stats_lock:
            self._stats["batch_steps"] += 1

        still = []
        for req, tok, is_eos in zip(active, next_toks, eos_flags):
            if req.cancel_event.is_set():
                self._finish_req(req, "cancelled")
                continue
            if tok < 0 or is_eos or tok in req.eos_ids:
                self._finish_req(req, "stop" if (is_eos or tok in req.eos_ids) else "length")
                continue
            req.generated += 1
            req.batch_passes += 1
            req.pass_hist["1"] = req.pass_hist.get("1", 0) + 1
            self._slot_hist[req.slot].append(tok)
            req.queue.put(("tok", tok, 0, req.batch_passes))
            if req.generated >= req.max_tokens:
                self._finish_req(req, "length")
            else:
                still.append(req)
        self._decoding = still

    def _update_gauges(self):
        with self._cv:
            qn = len(self._waiting)
        with self._stats_lock:
            self._stats["active_decode_slots"] = len(self._decoding)
            self._stats["active_prefill_slots"] = len(self._prefilling)
            self._stats["queued_requests"] = qn

    def _run(self):
        while True:
            with self._cv:
                while not self._stop and not self._waiting and not self._prefilling and not self._decoding:
                    self._cv.wait()
                if self._stop and not self._waiting and not self._prefilling and not self._decoding:
                    break
            if self._stop:
                # Drain/cancel everything cleanly on stop
                with self._cv:
                    while self._waiting:
                        self._finish_req(self._waiting.popleft(), "cancelled")
                for r in list(self._prefilling):
                    self._finish_req(r, "cancelled")
                self._prefilling.clear()
                for r in list(self._decoding):
                    self._finish_req(r, "cancelled")
                self._decoding.clear()
                self._update_gauges()
                break

            self._prune_canceled()
            self._admit_waiting()
            self._prune_canceled()
            # Interleave 1 prefill chunk with 1 decode step for low streaming latency under concurrency
            self._step_one_prefill_chunk()
            self._prune_canceled()
            self._step_decode()
            self._update_gauges()
