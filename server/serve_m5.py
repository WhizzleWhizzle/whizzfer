"""OpenAI-compatible server for the Mistral 5 Nano engine (m5.dll), matching serve.py's API and telemetry protocol.

python serve_m5.py [--config whizzfer.json] [--settings-file FILE] [--port 8092]

Endpoints (local only):
  GET  /health, GET /v1/models, POST /v1/chat/completions (stream or non-stream, x_spans supported)
  GET  /api/status      engine state, active model, current drafting config, live request & last request
  GET  /api/settings    resolved settings and live-switchable keys
  POST /api/settings    live switching of drafting mode/thresholds (m5_max_drafts, m5_draft_thresh, ...)
  POST /api/mode        same, preset name ("confidence", "draft1", "draft2", "off")
  GET  /api/stats       recent request history and session totals
"""
import argparse
import collections
import ctypes
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_http  # noqa: E402
import batch_scheduler as bsched  # noqa: E402
import settings as cfg  # noqa: E402
import chat_parse as cparse  # noqa: E402
import responses_api as rapi  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

MODEL_ID = "mistral5-nano"

M5_DRAFT_MODES = {
    "confidence": {"m5_max_drafts": 3, "m5_draft_thresh": 0.88, "m5_draft_joint": 0.76, "m5_draft1_thresh": 0.30},
    "draft1":     {"m5_max_drafts": 1, "m5_draft_thresh": 1.00, "m5_draft_joint": 1.00, "m5_draft1_thresh": 0.30},
    "draft2":     {"m5_max_drafts": 2, "m5_draft_thresh": 0.85, "m5_draft_joint": 0.72, "m5_draft1_thresh": 0.30},
    "off":        {"m5_max_drafts": 0, "m5_draft_thresh": 1.00, "m5_draft_joint": 1.00, "m5_draft1_thresh": 1.00},
}

LIVE_KEYS = ["m5_max_drafts", "m5_draft_thresh", "m5_draft_joint", "m5_draft1_thresh", "m5_effort"]


class M5Chat:
    """Mistral tekken v15 tokenizer & chat prompt builder via mistral_common."""

    def __init__(self, model_dir):
        tekken = os.path.join(model_dir, "tekken.json")
        if not os.path.exists(tekken):
            raise RuntimeError(f"tekken.json not found in {model_dir}")
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        self.SpecialTokenPolicy = SpecialTokenPolicy
        self.tok = MistralTokenizer.from_file(tekken)
        self.inner = self.tok.instruct_tokenizer.tokenizer
        self.eos_id = int(self.inner.eos_id)
        self.bos_id = int(self.inner.bos_id)

    def encode_messages(self, messages, effort="low", tools=None):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.messages import (
            SystemMessage, UserMessage, AssistantMessage, ToolMessage, ThinkChunk, TextChunk,
        )
        from mistral_common.protocol.instruct.tool_calls import Tool, Function, ToolCall, FunctionCall

        m_tools = None
        if tools:
            m_tools = []
            for t in tools:
                if not isinstance(t, dict):
                    continue
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                name = fn.get("name")
                if not name:
                    continue
                params = fn.get("parameters")
                if not isinstance(params, dict):
                    params = {"type": "object", "properties": {}}
                f_kw = {"name": str(name), "description": str(fn.get("description") or ""), "parameters": params}
                if "strict" in fn and fn["strict"] is not None:
                    f_kw["strict"] = bool(fn["strict"])
                m_tools.append(Tool(function=Function(**f_kw)))
            if not m_tools:
                m_tools = None

        out = []
        seen_non_system = False
        for idx_m, m in enumerate(messages):
            role = (m.get("role") or "user").lower()
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                        parts.append(str(p.get("text", "")))
                    elif isinstance(p, str):
                        parts.append(p)
                content = "\n".join(parts)
            else:
                content = "" if content is None else str(content)
            if role in ("system", "developer"):
                if not seen_non_system:
                    out.append(SystemMessage(content=content))
                else:
                    # mistral_common rejects SystemMessage after non-system turns; fold into UserMessage.
                    out.append(UserMessage(content=content))
            elif role == "tool":
                seen_non_system = True
                tid = str(m.get("tool_call_id") or "")
                tname = m.get("name")
                t_kw = {"content": content, "tool_call_id": tid}
                if tname:
                    t_kw["name"] = str(tname)
                out.append(ToolMessage(**t_kw))
            elif role == "assistant":
                seen_non_system = True
                is_prefix = (idx_m == len(messages) - 1)
                tcs = None
                raw_tcs = m.get("tool_calls")
                if isinstance(raw_tcs, list) and raw_tcs:
                    tcs = []
                    for ti, tc in enumerate(raw_tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fname = str(fn.get("name") or "")
                        if not fname:
                            continue
                        fargs = fn.get("arguments")
                        if not isinstance(fargs, str):
                            fargs = json.dumps(fargs if fargs is not None else {}, ensure_ascii=False)
                        tcs.append(ToolCall(
                            id=str(tc.get("id") or f"call_{ti}"),
                            function=FunctionCall(name=fname, arguments=fargs),
                        ))
                    if not tcs:
                        tcs = None
                rc = m.get("reasoning_content")
                if rc is None and isinstance(m.get("reasoning"), str):
                    rc = m.get("reasoning")
                if isinstance(rc, str) and rc:
                    chunks = [ThinkChunk(thinking=rc)]
                    if content:
                        chunks.append(TextChunk(text=content))
                    out.append(AssistantMessage(content=chunks, tool_calls=tcs, prefix=is_prefix))
                elif content.startswith("[THINK]") and "[/THINK]" in content:
                    think_txt, rest = content[len("[THINK]"):].split("[/THINK]", 1)
                    chunks = [ThinkChunk(thinking=think_txt)]
                    if rest:
                        chunks.append(TextChunk(text=rest))
                    out.append(AssistantMessage(content=chunks, tool_calls=tcs, prefix=is_prefix))
                elif content.startswith("[THINK]"):
                    out.append(AssistantMessage(
                        content=[ThinkChunk(thinking=content[len("[THINK]"):], closed=False)],
                        tool_calls=tcs,
                        prefix=is_prefix,
                    ))
                else:
                    out.append(AssistantMessage(
                        content=(content if content else (None if tcs else "")),
                        tool_calls=tcs,
                        prefix=is_prefix,
                    ))
            else:
                seen_non_system = True
                out.append(UserMessage(content=content))
        if not out:
            out = [UserMessage(content="")]
        req = ChatCompletionRequest(messages=out, tools=m_tools, reasoning_effort=effort or "low")
        return list(self.tok.encode_chat_completion(req).tokens)

    def sys_prefix_len(self, messages, full_ids, effort="low"):
        """token length of the leading model-settings + system prefix (before the first user turn)"""
        k = 0
        while k < len(messages) and isinstance(messages[k], dict) and (messages[k].get("role") or "").lower() in ("system", "developer"):
            k += 1
        # Token 3 is [INST], which opens the first user message after [MODEL_SETTINGS]...[/MODEL_SETTINGS] (+ system)
        try:
            idx = full_ids.index(3)
            return idx + 1  # include [INST] so shared system prompt doesn't cross-match two different user turns
        except ValueError:
            return 0

    def stable_sys_prefix_len(self, messages, full_ids, effort="low", tools=None, sys_end=0):
        """Token length of the stable leading system/tools prefix before any volatile timestamp line
        (e.g. pi's 'Current date and time: ...'), or 0 if none applies."""
        trimmed = cparse.stable_system_prefix_messages(messages)
        if not trimmed:
            return 0
        try:
            probe = self.encode_messages(trimmed + [{"role": "user", "content": "X"}], effort=effort, tools=tools)
        except Exception:
            return 0
        m = min(len(full_ids), len(probe))
        k = 0
        while k < m and full_ids[k] == probe[k]:
            k += 1
        cap = sys_end if sys_end > 0 else len(full_ids)
        if 64 <= k < cap and k < len(full_ids) - 4:
            return k
        return 0

    def decode(self, ids):
        if not ids:
            return ""
        return self.inner.decode(list(ids), special_token_policy=self.SpecialTokenPolicy.KEEP)


class M5Model:
    """ctypes wrapper around build_m5/m5.dll."""

    def __init__(self, v, eos_id=2):
        dll = cfg.abspath(v["m5_dll"])
        if not os.path.exists(dll):
            raise RuntimeError(f"m5 DLL not found: {dll} (build it with build_m5.bat)")
        model_dir = cfg.abspath(v["m5_model"])
        if not model_dir or not os.path.exists(os.path.join(model_dir, "consolidated.safetensors.index.json")):
            raise RuntimeError(f"Mistral 5 Nano safetensors folder not found: {model_dir or '(not set)'}")
        self.lib = L = ctypes.CDLL(dll)
        L.m5_version.restype = ctypes.c_int
        L.m5_last_error.restype = ctypes.c_char_p
        L.m5_create.restype = ctypes.c_void_p
        L.m5_create.argtypes = [ctypes.c_char_p]
        L.m5_destroy.argtypes = [ctypes.c_void_p]
        L.m5_reset.argtypes = [ctypes.c_void_p]
        L.m5_max_ctx.restype = ctypes.c_int
        L.m5_max_ctx.argtypes = [ctypes.c_void_p]
        L.m5_has_mtp.restype = ctypes.c_int
        L.m5_has_mtp.argtypes = [ctypes.c_void_p]
        L.m5_pos.restype = ctypes.c_int
        L.m5_pos.argtypes = [ctypes.c_void_p]
        L.m5_set_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
        L.m5_prefill.restype = ctypes.c_int
        L.m5_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.m5_decode_step.restype = ctypes.c_int
        L.m5_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.has_sess = hasattr(L, "m5_sess_save") and hasattr(L, "m5_extend")
        if self.has_sess:
            L.m5_history.restype = ctypes.c_int
            L.m5_history.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.m5_extend.restype = ctypes.c_int
            L.m5_extend.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.m5_sess_save.restype = ctypes.c_int
            L.m5_sess_save.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.m5_sess_load.restype = ctypes.c_int
            L.m5_sess_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.m5_sess_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.m5_sess_clear.argtypes = [ctypes.c_void_p]
            L.m5_sess_bytes.restype = ctypes.c_longlong
            L.m5_sess_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.has_ckpt = hasattr(L, "m5_ckpt_save") and hasattr(L, "m5_ckpt_restore")
        if self.has_ckpt:
            L.m5_ckpt_save.restype = ctypes.c_int
            L.m5_ckpt_save.argtypes = [ctypes.c_void_p]
            L.m5_ckpt_restore.restype = ctypes.c_int
            L.m5_ckpt_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.m5_ckpt_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.m5_ckpt_clear.argtypes = [ctypes.c_void_p]
            L.m5_cur_tok.restype = ctypes.c_int
            L.m5_cur_tok.argtypes = [ctypes.c_void_p]

        hot_file = cfg.abspath(v["m5_hot_file"])
        draft_file = cfg.abspath(v["m5_draft_file"])
        kv = {
            "model": model_dir,
            "ctx": int(v["m5_ctx"]),
            "max_slots": max(1, min(64, int(v.get("m5_max_slots", 1)))),
            "threads": int(v["m5_threads"]),
            "pf_cpu_mb": int(v["m5_pf_cpu_mb"]),
            "max_drafts": int(v["m5_max_drafts"]),
            "draft_thresh": float(v["m5_draft_thresh"]),
            "draft_joint": float(v["m5_draft_joint"]),
            "draft1_thresh": float(v["m5_draft1_thresh"]),
            "hot_file": hot_file if os.path.exists(hot_file) else "",
            "draft_file": draft_file if os.path.exists(draft_file) else "",
            "eos_id": int(eos_id),
            "verbose": 1,
        }
        kv_text = "\n".join(f"{k}={val}" for k, val in kv.items()).encode("utf-8")
        self.h = L.m5_create(kv_text)
        if not self.h:
            err = L.m5_last_error().decode("utf-8", "replace")
            raise RuntimeError(f"m5_create failed: {err}")

        self.ctx = int(L.m5_max_ctx(self.h))
        self.max_slots = int(L.m5_max_slots(self.h)) if hasattr(L, "m5_max_slots") else 1
        self.has_mtp = bool(L.m5_has_mtp(self.h))
        self.max_drafts = int(v["m5_max_drafts"])
        self.draft_thresh = float(v["m5_draft_thresh"])
        self.draft_joint = float(v["m5_draft_joint"])
        self.draft1_thresh = float(v["m5_draft1_thresh"])
        self.effort = v.get("m5_effort") or "low"
        self.mode = self._mode_of()
        self.values = dict(v)
        self.loaded_s = 0.0
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.adapter = None
        self.scheduler = None
        if self.max_slots > 1 and hasattr(L, "m5_decode_batch"):
            self.adapter = bsched.M5BatchAdapter(self.lib, self.h, eos_ids=(eos_id,), lock=self.lock)
            self.scheduler = bsched.ContinuousBatchScheduler(
                self.adapter, pf_chunk=512, max_batch=self.max_slots
            )
            self.scheduler.start()
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                       "reused_tokens": 0, "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0}
        try:
            _gb = float(os.environ.get("WHIZZFER_SESSION_CACHE_GB") or v.get("session_cache_gb") or 10)
        except (TypeError, ValueError):
            _gb = 10.0
        self.session_budget_bytes = max(0, int(_gb * (1024 ** 3)))
        self.prefix_budget_bytes = min(1 << 30, self.session_budget_bytes // 4)
        self.prefix_cache = {}   # sha1(prefix_ids) -> {"slot", "seq", "bytes", "last_used"}
        self.ckpts = []          # [(ckpt_id, pos, pinned)] along resident sequence, ascending by pos
        self.max_ckpts = 10      # ~317 MiB RAM budget (10 x ~31.7 MiB GDP checkpoints)
        self.ckpt_stride = 4096  # periodic checkpoint interval during long prefills
        self.sess_table = {}     # str id -> session dict
        self.resident_id = None  # str id currently resident on GPU, or None

    def _engine_history(self):
        """exact token sequence resident in engine [0, pos); call with self.lock held"""
        if not self.has_sess:
            return []
        n = int(self.lib.m5_history(self.h, None, 0))
        if n <= 0:
            return []
        buf = (ctypes.c_int * n)()
        self.lib.m5_history(self.h, buf, n)
        return list(buf[:n])

    def _live_kv_bytes(self, pos=None):
        if self.has_sess:
            return int(self.lib.m5_sess_bytes(self.h, 0))
        p = int(self.lib.m5_pos(self.h)) if pos is None else int(pos)
        return 6313 * p + 31703040 if p > 0 else 0

    def _sync_resident_locked(self):
        """sync resident session's exact committed token history & bytes; call with self.lock held"""
        rid = self.resident_id
        if not rid:
            return
        hist = self._engine_history() if self.has_sess else None
        pos = len(hist) if hist is not None else int(self.lib.m5_pos(self.h))
        kv_b = self._live_kv_bytes(pos) if pos > 0 else 0
        with self.state_lock:
            s = self.sess_table.get(rid)
            if not s:
                self.resident_id = None
                return
            if pos <= 0:
                self.sess_table.pop(rid, None)
                self.resident_id = None
                return
            if hist is not None:
                s["seq"] = hist
            s["n_tokens"] = pos
            s["kv_bytes"] = kv_b
            s["where"] = "gpu"

    def _park_resident_locked(self, exclude_id=None):
        """save the current GPU session to host RAM and enforce LRU cache budget; call with self.lock held"""
        rid = self.resident_id
        if not rid or rid not in self.sess_table:
            self.resident_id = None
            return
        pos = int(self.lib.m5_pos(self.h))
        if pos <= 0 or not self.has_sess:
            with self.state_lock:
                self.sess_table.pop(rid, None)
                self.resident_id = None
            return
        cur = self.sess_table[rid]
        hist = self._engine_history()
        t0 = time.perf_counter()
        slot = int(self.lib.m5_sess_save(self.h, cur.get("slot") or 0))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if slot <= 0:
            print(f"[m5 session] park failed for {rid}; dropping", file=sys.stderr, flush=True)
            with self.state_lock:
                self.sess_table.pop(rid, None)
                self.resident_id = None
            return
        kv_b = int(self.lib.m5_sess_bytes(self.h, slot))
        # Mirror C++ m5_sess_save's 3-checkpoint preservation (earliest + 2 most recent <= pos)
        valid_ck = sorted((c for c in self.ckpts if c[1] <= len(hist)), key=lambda x: x[1])
        kept_ck = valid_ck if len(valid_ck) <= 3 else [valid_ck[0], valid_ck[-2], valid_ck[-1]]
        with self.state_lock:
            cur["slot"] = slot
            cur["seq"] = hist
            cur["ckpts"] = list(kept_ck)
            cur["n_tokens"] = len(hist)
            cur["kv_bytes"] = kv_b
            cur["where"] = "ram"
            self.resident_id = None
        print(f"[m5 session] parked {rid} ({len(hist)} tok, {kv_b / (1024 * 1024):.1f} MiB) in {dt_ms:.1f} ms",
              file=sys.stderr, flush=True)
        self._enforce_budget_locked(exclude_id=exclude_id)

    def _enforce_budget_locked(self, exclude_id=None):
        while True:
            with self.state_lock:
                parked = [s for s in self.sess_table.values() if s["where"] == "ram"]
                total = sum(s["kv_bytes"] for s in parked)
                if total <= self.session_budget_bytes:
                    return
                cands = [s for s in parked if s["id"] != exclude_id]
                if not cands:
                    return
                victim = min(cands, key=lambda x: x["last_active"])
                vid, vslot, vbytes = victim["id"], victim.get("slot"), victim["kv_bytes"]
                self.sess_table.pop(vid, None)
            if self.has_sess and vslot:
                self.lib.m5_sess_drop(self.h, vslot)
            print(f"[m5 session] budget-evicted {vid} ({vbytes / (1024 * 1024):.1f} MiB)", file=sys.stderr, flush=True)

    def evict_sessions(self, sid=None, idle=False):
        with self.lock:
            evicted = []
            freed = 0
            if idle:
                with self.state_lock:
                    targets = [s for s in self.sess_table.values() if s["where"] == "ram"]
                for s in targets:
                    if self.has_sess and s.get("slot"):
                        self.lib.m5_sess_drop(self.h, s["slot"])
                    with self.state_lock:
                        self.sess_table.pop(s["id"], None)
                    evicted.append(s["id"])
                    freed += int(s.get("kv_bytes") or 0)
                return {"evicted": evicted, "freed_bytes": freed}
            if sid:
                with self.state_lock:
                    s = self.sess_table.get(sid)
                if not s:
                    return {"evicted": [], "freed_bytes": 0}
                freed = int(s.get("kv_bytes") or 0)
                if s["where"] == "ram":
                    if self.has_sess and s.get("slot"):
                        self.lib.m5_sess_drop(self.h, s["slot"])
                    with self.state_lock:
                        self.sess_table.pop(sid, None)
                    return {"evicted": [sid], "freed_bytes": freed}
                if self.has_sess and s.get("slot"):
                    self.lib.m5_sess_drop(self.h, s["slot"])
                self.lib.m5_reset(self.h)
                if self.has_ckpt:
                    self.lib.m5_ckpt_clear(self.h)
                self.ckpts = []
                with self.state_lock:
                    self.sess_table.pop(sid, None)
                    if self.resident_id == sid:
                        self.resident_id = None
                return {"evicted": [sid], "freed_bytes": freed}
            return {"evicted": [], "freed_bytes": 0}

    @staticmethod
    def _common_prefix(a, b):
        m = min(len(a), len(b))
        k = 0
        while k < m and a[k] == b[k]:
            k += 1
        return k

    def _new_session_id(self, ids):
        base = "s_" + hashlib.sha1(",".join(map(str, ids[:256])).encode()).hexdigest()[:10]
        if base not in self.sess_table:
            return base
        return base[:9] + uuid.uuid4().hex[:3]

    def save_ckpt(self, pinned=False):
        """Snapshot GDP recurrent state at current m5_pos for fast prefix rollback / exact retry."""
        if not self.has_ckpt:
            return None
        pos = int(self.lib.m5_pos(self.h))
        if pos <= 0:
            return None
        for i, (cid, p, pin) in enumerate(self.ckpts):
            if p == pos:
                if pinned and not pin:
                    self.ckpts[i] = (cid, p, True)
                return cid
        cid = int(self.lib.m5_ckpt_save(self.h))
        if cid <= 0:
            return None
        self.ckpts.append((cid, pos, pinned))
        self.ckpts.sort(key=lambda x: x[1])
        while len(self.ckpts) > self.max_ckpts:
            best_i, best_gap = None, 1 << 60
            for i in range(len(self.ckpts) - 2):
                if self.ckpts[i][2]:
                    continue
                lo = self.ckpts[i - 1][1] if i > 0 else 0
                hi = self.ckpts[i + 1][1]
                if hi - lo < best_gap:
                    best_gap, best_i = hi - lo, i
            if best_i is None:
                best_i = 0
            drop_id, _, _ = self.ckpts.pop(best_i)
            self.lib.m5_ckpt_drop(self.h, drop_id)
        return cid

    def _save_prefix_snapshot_locked(self, seq_prefix):
        """Save a reusable system/tools prefix snapshot in RAM for cross-session warm starts."""
        if not self.has_sess or self.prefix_budget_bytes <= 0 or len(seq_prefix) < 64 or len(seq_prefix) > 16384:
            return
        key = hashlib.sha1(",".join(map(str, seq_prefix)).encode()).hexdigest()
        if key in self.prefix_cache:
            self.prefix_cache[key]["last_used"] = time.time()
            return
        slot = int(self.lib.m5_sess_save(self.h, 0))
        if slot <= 0:
            return
        nb = int(self.lib.m5_sess_bytes(self.h, slot))
        if nb <= 0 or nb > self.prefix_budget_bytes:
            self.lib.m5_sess_drop(self.h, slot)
            return
        self.prefix_cache[key] = {"slot": slot, "seq": list(seq_prefix), "bytes": nb, "last_used": time.time()}
        while len(self.prefix_cache) > 4 or sum(e["bytes"] for e in self.prefix_cache.values()) > self.prefix_budget_bytes:
            vict_k = min((k for k in self.prefix_cache if k != key), key=lambda k: self.prefix_cache[k]["last_used"], default=None)
            if vict_k is None:
                break
            ve = self.prefix_cache.pop(vict_k)
            self.lib.m5_sess_drop(self.h, ve["slot"])

    def _try_load_prefix_snapshot_locked(self, ids):
        """For a brand-new session, load the longest matching cached system/tools prefix from RAM."""
        if not self.has_sess or not self.prefix_cache:
            return 0
        best = None
        for e in self.prefix_cache.values():
            pseq = e["seq"]
            pn = len(pseq)
            if pn < len(ids) and ids[:pn] == pseq:
                if best is None or pn > len(best["seq"]):
                    best = e
        if best is None:
            return 0
        rpos = int(self.lib.m5_sess_load(self.h, best["slot"]))
        if rpos != len(best["seq"]):
            return 0
        best["last_used"] = time.time()
        self.ckpts = []
        if self.has_ckpt:
            self.lib.m5_ckpt_clear(self.h)
            self.save_ckpt(pinned=True)
        return rpos

    def _feed_with_ckpts(self, ids, base, sys_end=0, stable_sys_end=0):
        """Prefill/extend ids[base:] in segments, saving GDP checkpoints at system prefix, periodic strides, and prompt end."""
        total = len(ids)
        if not self.has_ckpt:
            seg = ids[base:]
            arr = (ctypes.c_int * len(seg))(*seg)
            fn = self.lib.m5_prefill if base == 0 else self.lib.m5_extend
            first = int(fn(self.h, arr, len(seg)))
            if first < 0:
                raise RuntimeError(self.lib.m5_last_error().decode("utf-8", "replace"))
            return first
        cuts = set()
        if base < stable_sys_end < total:
            cuts.add(stable_sys_end)
        if base < sys_end < total and (not stable_sys_end or sys_end - stable_sys_end >= 32):
            cuts.add(sys_end)
        p = ((base // self.ckpt_stride) + 1) * self.ckpt_stride
        while p < total:
            if (not sys_end or abs(p - sys_end) >= 256) and total - p >= 256:
                cuts.add(p)
            p += self.ckpt_stride
        safe_cuts = sorted(cuts) + [total]
        cur, first = base, -1
        for end in safe_cuts:
            seg = ids[cur:end]
            arr = (ctypes.c_int * len(seg))(*seg)
            if cur == 0:
                self.ckpts = []
                first = int(self.lib.m5_prefill(self.h, arr, len(seg)))
            else:
                first = int(self.lib.m5_extend(self.h, arr, len(seg)))
            if first < 0:
                raise RuntimeError(self.lib.m5_last_error().decode("utf-8", "replace"))
            cur = end
            if end < total:
                is_sys = (end == sys_end or end == stable_sys_end)
                self.save_ckpt(pinned=is_sys)
                if is_sys and base == 0:
                    self._save_prefix_snapshot_locked(ids[:end])
            elif total >= 16:
                self.save_ckpt(pinned=False)
        return first

    def _pick_session(self, ids, sys_end=0, session_id=None):
        if session_id:
            return session_id
        best_ext = None
        best_cont = None
        for s in self.sess_table.values():
            seq = s.get("seq") or []
            n = len(seq)
            if not n:
                continue
            m = self._common_prefix(ids, seq)
            if m <= 0:
                continue
            is_gpu = 1 if s["id"] == self.resident_id else 0
            la = s.get("last_active") or 0.0
            if m == n and len(ids) > n:
                cand = (m, is_gpu, la, s["id"])
                if best_ext is None or cand > best_ext:
                    best_ext = cand
                continue
            ckpts = self.ckpts if is_gpu else (s.get("ckpts") or ())
            if self.has_ckpt and ckpts:
                if any(sys_end < cpos <= m and cpos <= len(ids) for _, cpos, _ in ckpts):
                    cand = (m, is_gpu, la, s["id"])
                    if best_cont is None or cand > best_cont:
                        best_cont = cand
                    continue
            fp = int(s.get("first_prompt_len") or 0)
            floor = max(sys_end + 4, 8)
            if (fp > floor and m >= fp - 4) or (m == len(ids) and m > floor):
                cand = (m, is_gpu, la, s["id"])
                if best_cont is None or cand > best_cont:
                    best_cont = cand
        if best_ext is not None:
            return best_ext[3]
        if best_cont is not None:
            return best_cont[3]
        return None

    def align_prefix_tokens(self, raw_ids, msgs, tools, effort, eos_id, session_id=None):
        """Preserve exact prior token prefix across multi-turn continuations even when OpenAI clients
        strip reasoning_content or reformat tool-call JSON spacing. Enables 100% m5_extend KV+SSM hits."""
        with self.state_lock:
            turn_lists = []
            if session_id and session_id in self.sess_table:
                turn_lists.append(self.sess_table[session_id].get("turns"))
            if self.resident_id and self.resident_id in self.sess_table and self.resident_id != session_id:
                turn_lists.append(self.sess_table[self.resident_id].get("turns"))
            for sid, s in self.sess_table.items():
                if sid not in (session_id, self.resident_id):
                    turn_lists.append(s.get("turns"))
        return cparse.splice_turn_continuation(turn_lists, raw_ids, msgs, tools, effort, eos_id, self.ctx)

    def record_turn_continuation(self, sid, msgs, tools, effort, prompt_ids, out_ids, eos_id, content, tool_calls):
        if not sid:
            return
        lt = cparse.make_turn_record(msgs, tools, effort, prompt_ids, out_ids, eos_id, content, tool_calls)
        with self.state_lock:
            s = self.sess_table.get(sid)
            if s is not None:
                turns = s.setdefault("turns", collections.deque(maxlen=8))
                turns.append(lt)

    def start_prompt(self, ids, sys_end=0, stable_sys_end=0, session_id=None, preview=""):
        """routes to matching/pinned session (swapping from RAM if parked), then extends, rolls back, or prefills ids.
        Returns (first_tok, reused, matched, prev_n, active_sid)."""
        self._sync_resident_locked()
        target_id = self._pick_session(ids, sys_end=sys_end, session_id=session_id)

        if target_id is None or target_id != self.resident_id or target_id not in self.sess_table:
            if self.resident_id and int(self.lib.m5_pos(self.h)) > 0:
                self._park_resident_locked(exclude_id=target_id)
            self.ckpts = []
            if self.has_ckpt:
                self.lib.m5_ckpt_clear(self.h)
            if target_id is not None and target_id in self.sess_table:
                ts = self.sess_table[target_id]
                slot = ts.get("slot")
                loaded = False
                if self.has_sess and slot:
                    t0 = time.perf_counter()
                    rpos = int(self.lib.m5_sess_load(self.h, slot))
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    self.lib.m5_sess_drop(self.h, slot)
                    if rpos == len(ts["seq"]):
                        self.ckpts = list(ts.get("ckpts") or [])
                        with self.state_lock:
                            ts["slot"] = None
                            ts["where"] = "gpu"
                            ts["last_active"] = time.time()
                            if preview and not ts.get("preview"):
                                ts["preview"] = preview
                            self.resident_id = target_id
                        print(f"[m5 session] restored {target_id} ({rpos} tok, {len(self.ckpts)} ckpts) in {dt_ms:.1f} ms",
                              file=sys.stderr, flush=True)
                        loaded = True
                if not loaded:
                    self.lib.m5_reset(self.h)
                    with self.state_lock:
                        ts["slot"] = None
                        ts["seq"] = []
                        ts["ckpts"] = []
                        ts["n_tokens"] = 0
                        ts["kv_bytes"] = 0
                        ts["where"] = "gpu"
                        ts["first_prompt_len"] = len(ids)
                        if preview and not ts.get("preview"):
                            ts["preview"] = preview
                        self.resident_id = target_id
            else:
                self.lib.m5_reset(self.h)
                sid = target_id or self._new_session_id(ids)
                entry = {
                    "id": sid, "pinned": bool(session_id), "slot": None,
                    "seq": [], "ckpts": [], "first_prompt_len": len(ids),
                    "preview": preview or "", "requests": 0, "last_active": time.time(),
                    "decode_tps": None, "prefill_tps": None, "kv_bytes": 0,
                    "n_tokens": 0, "where": "gpu",
                }
                with self.state_lock:
                    self.sess_table[sid] = entry
                    self.resident_id = sid
        else:
            s = self.sess_table[target_id]
            if preview and not s.get("preview"):
                with self.state_lock:
                    s["preview"] = preview

        active_sid = self.resident_id
        with self.state_lock:
            if self.active:
                self.active["session_id"] = active_sid
        cur_seq = self._engine_history() if self.has_sess else []
        prev_n = len(cur_seq)
        # Brand-new session: try shared system/tools prefix snapshot before prefilling from 0
        if prev_n == 0:
            pre = self._try_load_prefix_snapshot_locked(ids)
            if pre > 0:
                first = self._feed_with_ckpts(ids, pre, sys_end=sys_end, stable_sys_end=stable_sys_end)
                return first, pre, pre, 0, active_sid
        matched = self._common_prefix(ids, cur_seq) if prev_n else 0
        if self.has_sess and prev_n > 0 and matched == prev_n and len(ids) > prev_n:
            first = self._feed_with_ckpts(ids, prev_n, sys_end=sys_end, stable_sys_end=stable_sys_end)
            return first, prev_n, matched, prev_n, active_sid
        if self.has_ckpt and matched > 0 and self.ckpts:
            # Exact-same-prompt retry: restore prompt-end GDP checkpoint directly in ~1 ms!
            if matched == len(ids):
                for cid, cpos, _ in reversed(self.ckpts):
                    if cpos == len(ids):
                        rpos = int(self.lib.m5_ckpt_restore(self.h, cid))
                        if rpos == cpos:
                            self.ckpts = [(i, p, pin) for i, p, pin in self.ckpts if p <= cpos]
                            first = int(self.lib.m5_cur_tok(self.h))
                            if first >= 0:
                                return first, cpos, matched, prev_n, active_sid
            best = None
            for cid, cpos, _ in self.ckpts:
                if cpos <= matched and cpos < len(ids):
                    best = (cid, cpos)
            if best is not None:
                cid, cpos = best
                rpos = int(self.lib.m5_ckpt_restore(self.h, cid))
                if rpos == cpos:
                    self.ckpts = [(i, p, pin) for i, p, pin in self.ckpts if p <= cpos]
                    print(f"[m5 cache] rollback: reused {cpos}/{len(ids)} tok "
                          f"(matched {matched}/{prev_n} cached) -> extend {len(ids) - cpos}",
                          file=sys.stderr, flush=True)
                    first = self._feed_with_ckpts(ids, cpos, sys_end=sys_end, stable_sys_end=stable_sys_end)
                    return first, cpos, matched, prev_n, active_sid

        self.lib.m5_reset(self.h)
        self.ckpts = []
        if active_sid in self.sess_table:
            self.sess_table[active_sid]["first_prompt_len"] = len(ids)
        pre = self._try_load_prefix_snapshot_locked(ids)
        first = self._feed_with_ckpts(ids, pre, sys_end=sys_end, stable_sys_end=stable_sys_end)
        return first, pre, matched, prev_n, active_sid

    def sessions(self, pos, act, last):
        """all cached conversations (resident on GPU + parked in RAM); call with self.state_lock held"""
        out = []
        for s in self.sess_table.values():
            is_gpu = (s["id"] == self.resident_id and s["where"] == "gpu")
            n = pos if is_gpu else int(s.get("n_tokens") or len(s.get("seq") or ()))
            if n <= 0 and not (is_gpu and act):
                continue
            kv_b = int(s.get("kv_bytes") or 0)
            if is_gpu and n > 0 and kv_b <= 0:
                kv_b = 6313 * n + 31703040
            out.append({
                "id": s["id"],
                "n_tokens": n,
                "ctx": self.ctx,
                "kv_bytes": kv_b,
                "where": "gpu" if is_gpu else "ram",
                "state": ("generating" if act else "ready") if is_gpu else "parked",
                "decode_tps": ((act or {}).get("tok_s") if is_gpu else None) or s.get("decode_tps"),
                "prefill_tps": s.get("prefill_tps"),
                "requests": int(s.get("requests") or 0),
                "last_active": time.time() if (is_gpu and act) else s.get("last_active"),
                "preview": s.get("preview") or "",
            })
        out.sort(key=lambda x: (0 if x["where"] == "gpu" else 1, -(x.get("last_active") or 0)))
        return out

    def _mode_of(self):
        for name, m in M5_DRAFT_MODES.items():
            if self.max_drafts == m["m5_max_drafts"] and (
                self.max_drafts == 0 or (
                    abs(self.draft_thresh - m["m5_draft_thresh"]) < 1e-4 and
                    abs(self.draft_joint - m["m5_draft_joint"]) < 1e-4 and
                    abs(self.draft1_thresh - m["m5_draft1_thresh"]) < 1e-4
                )
            ):
                return name
        return None

    def set_drafting(self, max_drafts=None, thresh=None, joint=None, d1_thresh=None, effort=None):
        with self.lock:
            if max_drafts is not None:
                self.max_drafts = max(0, min(3, int(max_drafts)))
            if thresh is not None:
                self.draft_thresh = float(thresh)
            if joint is not None:
                self.draft_joint = float(joint)
            if d1_thresh is not None:
                self.draft1_thresh = float(d1_thresh)
            if effort is not None:
                self.effort = str(effort)
            self.lib.m5_set_draft(self.h, self.max_drafts, self.draft_thresh, self.draft_joint, self.draft1_thresh)
            self.mode = self._mode_of()
            self.values.update(
                m5_max_drafts=self.max_drafts,
                m5_draft_thresh=self.draft_thresh,
                m5_draft_joint=self.draft_joint,
                m5_draft1_thresh=self.draft1_thresh,
                m5_effort=self.effort,
            )

    @contextmanager
    def run_guard(self):
        try:
            yield
        finally:
            if self.resident_id:
                self._sync_resident_locked()
            with self.state_lock:
                self.active = None

    def begin_request(self, endpoint, n_prompt):
        with self.state_lock:
            self.active = {
                "endpoint": endpoint, "phase": "prefill", "started": time.time(),
                "prompt_tokens": n_prompt, "reused_tokens": 0, "matched_tokens": 0, "prev_seq_tokens": 0,
                "prefill_ms": None, "completion_tokens": 0, "tok_s": None, "rates": [],
                "pass_hist": {}, "drafting": None,
            }

    def update_prefill(self, prefill_ms, reused=0, matched=0, prev_n=0):
        with self.state_lock:
            if self.active:
                self.active.update(phase="decode", prefill_ms=round(prefill_ms, 1),
                                   reused_tokens=reused, matched_tokens=matched, prev_seq_tokens=prev_n)

    def update_progress(self, n_tok, avg, rates, pass_hist, prop, acc, passes):
        with self.state_lock:
            if self.active:
                self.active.update(
                    completion_tokens=n_tok,
                    tok_s=round(avg, 1) if avg else None,
                    rates=list(rates),
                    pass_hist=dict(pass_hist),
                    drafting={
                        "proposed": prop, "accepted": acc, "passes": passes,
                        "accept_rate": (acc / prop) if prop else None,
                        "tokens_per_pass": ((acc + passes) / passes) if passes else None,
                    } if passes else None,
                )

    def record(self, rec):
        if self.scheduler is not None:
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
            return
        hist = self._engine_history() if self.has_sess else None
        pos = len(hist) if hist is not None else int(self.lib.m5_pos(self.h))
        kv_b = self._live_kv_bytes(pos) if pos > 0 else 0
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
            s = self.sess_table.get(self.resident_id) if self.resident_id else None
            if s is not None:
                if hist is not None:
                    s["seq"] = hist
                s["n_tokens"] = pos
                s["kv_bytes"] = kv_b
                s["where"] = "gpu"
                s["requests"] = int(s.get("requests") or 0) + 1
                s["last_active"] = rec["t"]
                if rec.get("completion_tokens", 0) > 0 and rec.get("predicted_per_second"):
                    s["decode_tps"] = rec["predicted_per_second"]
                if rec.get("prompt_tokens", 0) > rec.get("reused_tokens", 0) and rec.get("prompt_per_second"):
                    s["prefill_tps"] = rec["prompt_per_second"]

    def status_dict(self):
        pos = 0 if self.scheduler is not None else int(self.lib.m5_pos(self.h))
        with self.state_lock:
            act = dict(self.active) if self.active else None
            last = dict(self.history[-1]) if self.history else None
            sessions = self.sessions(pos, act, last)
            totals = dict(self.totals)
        return {
            "engine": "ready", "model": MODEL_ID, "backend": "m5",
            "ctx": self.ctx, "max_slots": self.max_slots, "position": pos, "checkpoints": len(self.ckpts),
            "loaded_s": round(self.loaded_s, 2),
            "mtp": self.has_mtp, "spec": self.max_drafts, "mode": self.mode or "custom",
            "drafts": self.max_drafts, "p_draft": self.draft_thresh, "p_verify": self.draft_joint,
            "m5_draft1_thresh": self.draft1_thresh, "m5_effort": self.effort,
            "batch": self.scheduler.stats() if self.scheduler is not None else None,
            "active": act, "last": last, "sessions": sessions, "totals": totals,
            "engine_features": {
                "multi_session": self.has_sess, "prefix_rollback": self.has_ckpt,
                "continuous_batching": self.scheduler is not None, "responses_api": True,
            },
        }

    def stats_dict(self):
        with self.state_lock:
            hist = list(self.history)
            tot = dict(self.totals)
            act = dict(self.active) if self.active else None
        return {
            "model": MODEL_ID, "backend": "m5", "requests": hist, "totals": tot, "active": act,
            "batch": self.scheduler.stats() if self.scheduler is not None else None,
        }


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def _preview_of(msgs):
    for role_pref in ("user", None):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = (m.get("role") or "").lower()
            if role_pref and role != role_pref:
                continue
            if not role_pref and role in ("system", "developer"):
                continue
            c = m.get("content")
            if isinstance(c, list):
                txt = " ".join(str(p.get("text", "")) for p in c
                               if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
            else:
                txt = "" if c is None else str(c)
            txt = " ".join(txt.split()).strip()
            if txt:
                return txt[:120] + ("…" if len(txt) > 120 else "")
    return ""


def make_handler(model, chat, port, defaults):
    hosts = cfg.allowed_hosts(defaults)
    rstore = rapi.Store()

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
            self._send(code, json.dumps(obj).encode("utf-8"), extra_headers=extra_headers)

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ}})

        def _body(self):
            return read_body(self)

        def _guard(self):
            bad = local_request_ok(self, port, hosts)
            if bad:
                self._err(403, bad, "forbidden")
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            p = urlparse(self.path).path
            if p == "/health":
                return self._json(200, {"status": "ok", "model": MODEL_ID, "backend": "m5"})
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model", "owned_by": "whizzfer",
                              "context_window": model.ctx}],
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
            p = urlparse(self.path).path
            if p == "/api/sessions/evict":
                res = model.evict_sessions(sid=body.get("id") or None, idle=bool(body.get("idle")))
                return self._json(200, res)
            if p in ("/api/settings", "/api/mode"):
                mode = body.get("mode")
                if mode is not None:
                    if mode not in M5_DRAFT_MODES:
                        return self._err(400, f"unknown mode {mode!r}")
                    m = M5_DRAFT_MODES[mode]
                    model.set_drafting(m["m5_max_drafts"], m["m5_draft_thresh"], m["m5_draft_joint"], m["m5_draft1_thresh"])
                else:
                    md = body.get("m5_max_drafts", body.get("drafts"))
                    th = body.get("m5_draft_thresh", body.get("p_draft"))
                    jt = body.get("m5_draft_joint", body.get("p_verify"))
                    d1 = body.get("m5_draft1_thresh")
                    ef = body.get("m5_effort")
                    model.set_drafting(md, th, jt, d1, ef)
                return self._json(200, {"ok": True, "status": model.status_dict(), "values": model.values})
            if p == "/v1/chat/completions":
                return self._chat(body, resp=None)
            if p.rstrip("/") == "/v1/responses":
                try:
                    resp = rapi.Request(body, rstore, defaults["max_tokens"], backend="m5")
                except rapi.BadRequest as e:
                    return self._err(400, str(e))
                except rapi.NotFound as e:
                    return self._err(404, str(e), "not_found")
                return self._chat(resp.chat, resp=resp)
            self._err(404, "not found", "not_found")

        def _chat(self, body, resp=None):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._err(400, "messages must be a non-empty list")
            kw_tpl = body.get("chat_template_kwargs") or {}
            effort = cparse.normalize_m5_effort(
                body.get("reasoning_effort") or kw_tpl.get("reasoning_effort") or model.effort or "low",
                enable_thinking=kw_tpl.get("enable_thinking"),
            ) or "low"
            try:
                ids = chat.encode_messages(msgs, effort=effort, tools=body.get("tools"))
            except Exception as e:
                return self._err(400, f"tokenization failed: {e}")

            raw_sid = self.headers.get("X-Session-Id") or body.get("x_session") or body.get("session_id")
            req_sid = raw_sid.strip()[:64] if isinstance(raw_sid, str) and raw_sid.strip() else None
            ids = model.align_prefix_tokens(ids, msgs, body.get("tools"), effort, chat.eos_id, session_id=req_sid)

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or defaults["max_tokens"])
            avail = model.ctx - len(ids) - 1
            if avail <= 0:
                return self._err(400, f"prompt ({len(ids)} tokens) exceeds context ({model.ctx})")
            max_tokens = min(max_tokens, avail)

            stream = bool(body.get("stream"))
            want_spans = stream and bool(body.get("x_spans"))

            if getattr(model, "scheduler", None) is not None:
                return batch_http.serve_batched_generation(
                    self,
                    model.scheduler,
                    chat.decode,
                    ids,
                    max_tokens,
                    (chat.eos_id,),
                    fmt="m5",
                    model_id=MODEL_ID,
                    stream=stream,
                    body=body,
                    want_spans=want_spans,
                    resp=resp,
                    rstore=rstore,
                    thinking=False,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    seed=0,
                    record_fn=model.record,
                )

            cid = resp.id if resp is not None else ("chatcmpl-" + uuid.uuid4().hex[:12])
            created = int(time.time())
            preview = _preview_of(msgs)
            endpoint = "/v1/responses" if resp is not None else "/v1/chat/completions"
            sys_end = chat.sys_prefix_len(msgs, ids, effort=effort)
            stable_sys_end = chat.stable_sys_prefix_len(msgs, ids, effort=effort, tools=body.get("tools"), sys_end=sys_end) if model.has_ckpt else 0
            parser = None if resp is not None else cparse.ChatStreamParser("m5", in_think=False, tools=body.get("tools"), stop=body.get("stop"))

            with model.lock, model.run_guard():
                model.begin_request(endpoint, len(ids))
                t0 = time.perf_counter()
                try:
                    first, reused, matched, prev_n, active_sid = model.start_prompt(
                        ids, sys_end=sys_end, stable_sys_end=stable_sys_end, session_id=req_sid, preview=preview
                    )
                except RuntimeError as e:
                    return self._err(500, str(e), "server_error")
                t1 = time.perf_counter()
                model.update_prefill((t1 - t0) * 1e3, reused=reused, matched=matched, prev_n=prev_n)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    if active_sid:
                        self.send_header("X-Session-Id", active_sid)
                    self.end_headers()

                def send(obj, event=None):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")) + b"\n\n"
                    if event:
                        data = b"event: " + event.encode("utf-8") + b"\n" + data
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                rstream = None
                if resp is not None:
                    rstream = rapi.Stream(
                        resp,
                        (lambda typ, payload: send(payload, typ)) if stream else (lambda typ, payload: None),
                        thinking=False,
                        model_id=MODEL_ID,
                        fmt="m5",
                        tools=body.get("tools"),
                        stop=body.get("stop"),
                    )
                    rstream.begin()

                out, origin, pass_of = [], [], []
                pass_hist = {}
                tot_prop = tot_acc = tot_passes = 0
                rate_pts, rates = [], []
                last_pub = 0.0
                prev_decoded = ""
                emitted_n = 0
                finish = "length"
                closed_at = None

                def json_stop():
                    nonlocal closed_at
                    if not (rstream and rstream.done):
                        return False
                    if closed_at is None:
                        closed_at = len(out)
                    return len(out) - closed_at >= batch_http.JSON_TAIL

                def send_parsed_events(events, sp=None):
                    if not stream:
                        return
                    used_sp = False
                    for ev in events:
                        if ev["kind"] == "reasoning":
                            delta = {"reasoning_content": ev["text"]}
                        elif ev["kind"] == "content":
                            delta = {"content": ev["text"]}
                        elif ev["kind"] == "tool_call":
                            delta = {"tool_calls": [ev["tool_call"]]}
                        else:
                            continue
                        chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            "n_tokens": len(out),
                        }
                        if sp is not None and not used_sp and ev["kind"] in ("reasoning", "content"):
                            chunk["x_spans"] = sp
                            used_sp = True
                        send(chunk)

                def emit_delta(force=False):
                    nonlocal prev_decoded, emitted_n
                    if (not stream and rstream is None and not (parser and parser.stops)) or len(out) <= emitted_n:
                        return
                    cur_text = chat.decode(out)
                    if len(cur_text) > len(prev_decoded) and (force or not cur_text.endswith("\ufffd")):
                        piece = cur_text[len(prev_decoded):]
                        n_new = len(out) - emitted_n
                        sp = None
                        if want_spans and rstream is None:
                            spans = []
                            p_prev = prev_decoded
                            for j in range(emitted_n, len(out)):
                                s_cur = chat.decode(out[:j + 1])
                                if s_cur.endswith("\ufffd") and j < len(out) - 1:
                                    spans.append(["", origin[j], pass_of[j]])
                                    continue
                                seg = s_cur[len(p_prev):] if s_cur.startswith(p_prev) else ""
                                spans.append([seg, origin[j], pass_of[j]])
                                p_prev = s_cur
                            if "".join(s[0] for s in spans) != piece:
                                spans = [[piece, origin[-1], pass_of[-1]]]
                            sp = spans
                        prev_decoded = cur_text
                        emitted_n = len(out)
                        if rstream is not None:
                            rstream.piece(piece, n_tokens=n_new)
                        else:
                            events = parser.feed(piece)
                            send_parsed_events(events, sp=sp)

                def tick_live():
                    nonlocal last_pub
                    n_tok = len(out)
                    if n_tok <= 0:
                        return
                    now = time.perf_counter()
                    rate_pts.append((now, n_tok))
                    while len(rate_pts) > 2 and now - rate_pts[1][0] >= 0.5:
                        rate_pts.pop(0)
                    a_t, a_n = rate_pts[0]
                    if now - a_t > 0.04 and n_tok > a_n:
                        rates.append(round((n_tok - a_n) / (now - a_t), 1))
                        if len(rates) > 120:
                            del rates[0]
                    if now - last_pub >= 0.15:
                        last_pub = now
                        avg = (n_tok - 1) / (now - t1) if n_tok > 1 and now > t1 else None
                        model.update_progress(n_tok, avg, rates, pass_hist, tot_prop, tot_acc, tot_passes)

                def is_stopped():
                    if rstream is not None:
                        return rstream.stopped or json_stop()
                    return parser.stopped

                try:
                    if first == chat.eos_id:
                        finish = "stop"
                    else:
                        out.append(first)
                        origin.append("m" if model.max_drafts > 0 else "p")
                        pass_of.append(0)
                        emit_delta()
                        tick_live()

                        buf_toks = (ctypes.c_int * 4)()
                        buf_dr = (ctypes.c_int * 4)()
                        c_prop = ctypes.c_int(0)
                        c_acc = ctypes.c_int(0)
                        c_eos = ctypes.c_int(0)
                        last_gen_ckpt = 0

                        while len(out) < max_tokens and not is_stopped():
                            rem = max_tokens - len(out)
                            got = int(model.lib.m5_decode_step(
                                model.h, min(4, rem), buf_toks, buf_dr,
                                ctypes.byref(c_prop), ctypes.byref(c_acc), ctypes.byref(c_eos)
                            ))
                            tot_passes += 1
                            tot_prop += c_prop.value
                            tot_acc += c_acc.value
                            pk = str(max(1, got))
                            pass_hist[pk] = pass_hist.get(pk, 0) + 1
                            for k in range(got):
                                out.append(int(buf_toks[k]))
                                origin.append("d" if buf_dr[k] else ("m" if model.max_drafts > 0 else "p"))
                                pass_of.append(tot_passes)
                            emit_delta()
                            tick_live()
                            if model.has_ckpt and len(out) - last_gen_ckpt >= 2048:
                                model.save_ckpt(pinned=False)
                                last_gen_ckpt = len(out)
                            if is_stopped():
                                finish = "stop"
                                break
                            if c_eos.value or got == 0:
                                finish = "stop" if c_eos.value else "length"
                                break
                        emit_delta(force=True)
                except OSError:
                    # Client disconnected (Stop button)
                    return

                t2 = time.perf_counter()
                text = chat.decode(out)
                if parser is not None:
                    if not stream and not parser.stops:
                        parser.feed(text)
                    tail_events = parser.finish()
                    if stream and tail_events:
                        try:
                            send_parsed_events(tail_events)
                        except OSError:
                            return
                    final_finish = parser.finish_reason(finish)
                else:
                    final_finish = finish

                drafting = {
                    "proposed": tot_prop, "accepted": tot_acc, "passes": tot_passes,
                    "accept_rate": (tot_acc / tot_prop) if tot_prop else None,
                    "tokens_per_pass": ((tot_acc + tot_passes) / tot_passes) if tot_passes else None,
                } if tot_passes else None
                new_prompt = max(0, len(ids) - reused)
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(out),
                         "total_tokens": len(ids) + len(out), "prompt_tokens_details": {"cached_tokens": reused}}
                timings = {
                    "prompt_ms": (t1 - t0) * 1e3,
                    "predicted_ms": (t2 - t1) * 1e3,
                    "prompt_per_second": new_prompt / max(t1 - t0, 1e-9),
                    "predicted_per_second": len(out) / max(t2 - t1, 1e-9),
                    "mode": model.mode or "custom",
                    "spec": model.max_drafts,
                    "drafting": drafting,
                    "sampling": {"temperature": 0.0},
                }
                model.record(dict(
                    timings, t=time.time(), endpoint=endpoint,
                    prompt_tokens=len(ids), reused_tokens=reused, matched_tokens=matched, prev_seq_tokens=prev_n,
                    completion_tokens=len(out), finish=final_finish, stream=stream,
                    position=int(model.lib.m5_pos(model.h)),
                    p_draft=model.draft_thresh, p_verify=model.draft_joint,
                    pass_hist=pass_hist, rates=rates,
                ))
                if parser is not None and final_finish in ("stop", "tool_calls") and not parser.stopped and active_sid:
                    model.record_turn_continuation(
                        active_sid, msgs, body.get("tools"), effort, ids, out, chat.eos_id,
                        parser.content, parser.tool_calls,
                    )
                if resp is not None:
                    u = rapi.usage(len(ids), reused, len(out), min(len(out), rstream.reasoning_tokens))
                    done = (finish == "stop") or rstream.done
                    status = "completed" if done else "incomplete"
                    incomplete = None if done else "max_output_tokens"
                    r, _, _ = rstream.finish(status, u, incomplete)
                    if resp.store:
                        rstore.put(resp.id, r, resp.messages + [rstream.assistant_message()])
                    if stream:
                        try:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except OSError:
                            return
                    else:
                        self._json(200, dict(r, timings=timings),
                                   extra_headers={"X-Session-Id": active_sid} if active_sid else None)
                elif stream:
                    last = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                        "usage": usage, "timings": timings,
                    }
                    if want_spans:
                        last["x_origins"] = {k: origin.count(k) for k in ("m", "d", "p")}
                    try:
                        send(last)
                        send(b"[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        return
                else:
                    self._json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "message": parser.openai_message(),
                                     "finish_reason": final_finish}],
                        "usage": usage, "timings": timings,
                    }, extra_headers={"X-Session-Id": active_sid} if active_sid else None)

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="whizzfer Mistral 5 Nano server (OpenAI & Responses API)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--max-slots", type=int, default=None, help="Concurrent continuous-batching slots (1..64)")
    ap.add_argument("--allowed-hosts", default=None, help="Extra allowed Host headers (comma-separated, or '*')")
    ap.add_argument("--model-id", default=None, help=f"model name in /v1/models and replies (default {MODEL_ID})")
    a = ap.parse_args()
    if a.model_id:
        MODEL_ID = a.model_id
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    if a.max_slots is not None:
        over["m5_max_slots"] = a.max_slots
    if a.allowed_hosts is not None:
        over["allowed_hosts"] = a.allowed_hosts
    elif a.host not in ("127.0.0.1", "localhost", "::1"):
        over.setdefault("allowed_hosts", "*")
    v = cfg.resolve(over, a.config)
    t0 = time.time()
    try:
        model_dir = cfg.abspath(v["m5_model"])
        chat = M5Chat(model_dir)
        m = M5Model(v, eos_id=chat.eos_id)
    except Exception as e:
        print("m5 error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    m.loaded_s = time.time() - t0
    port = int(v["engine_port"])
    srv = Server((a.host, port), make_handler(m, chat, port, v))
    print(f"whizzfer m5 serving on http://{a.host}:{port}/v1 (loaded in {m.loaded_s:.1f} s; "
          f"slots: {m.max_slots}; drafting: {m.mode or 'custom'}; context {m.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
