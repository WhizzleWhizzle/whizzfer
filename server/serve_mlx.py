"""Whizzfer local MLX inference server for Apple Silicon (mlx-lm & mlx-vlm).

Implements Whizzfer's backend HTTP/SSE/telemetry contract:
  - GET  /health, /v1/models, /api/status, /api/settings, /api/stats, /v1/responses/<id>
  - POST /v1/chat/completions (streaming + non-streaming, tools, x_spans, vision),
         /v1/responses (via responses_api.py), /api/settings, /api/mode, /api/sessions/evict

Features:
  - Auto-detects text LLM (mlx-lm) vs vision-language model (mlx-vlm) from config.json
  - Multi-session prompt/KV prefix caching with LRU eviction and optional quantized KV cache
  - Speculative decoding via optional mlx_draft_model + mlx_num_draft_tokens
  - Reuses Whizzfer's chat_parse.py and responses_api.py helpers
"""
import argparse
import base64
import collections
import hashlib
import inspect
import io
import json
import os
import random
import re
import signal
import sys
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import chat_parse as cparse  # noqa: E402
import mlx_batch  # noqa: E402
import mlx_spec  # noqa: E402
import responses_api as rapi  # noqa: E402
import settings as cfg  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

MODEL_ID = "mlx-local"
PREFILL_KEEPALIVE_S = 10.0
DRAFT_PREFILL_MAX_TOKENS = mlx_spec.DEFAULT_DRAFT_PREFILL_MAX_TOKENS
LIVE_KEYS = [
    "mlx_spec_mode",
    "mlx_num_draft_tokens",
    "mlx_ngram_draft_tokens",
    "mlx_continuous_batching",
    "mlx_kv_bits",
    "mlx_kv_group_size",
    "mlx_max_kv_size",
    "mlx_temp",
    "mlx_top_p",
    "mlx_top_k",
    "mlx_min_p",
    "mlx_repeat_penalty",
]
MLX_MODES = {
    "auto": {"label": "Auto (draft + n-gram)"},
    "spec": {"label": "Speculative (draft model)"},
    "ngram": {"label": "Prompt lookup (n-gram, 0 RAM)"},
    "plain": {"label": "Plain decoding"},
    "off": {"label": "Plain decoding"},
}


def _mx_clear_cache():
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _mx_active_bytes():
    try:
        import mlx.core as mx
        if hasattr(mx, "get_active_memory"):
            return int(mx.get_active_memory())
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
            return int(mx.metal.get_active_memory())
    except Exception:
        pass
    return 0


def _read_model_config(model_ref, hf_token=None):
    """Read config.json from a local directory or Hugging Face repo to detect VLM & architecture."""
    p = os.path.abspath(os.path.expanduser(str(model_ref or "")))
    if os.path.isdir(p):
        cfg_path = os.path.join(p, "config.json")
        has_pre = os.path.exists(os.path.join(p, "preprocessor_config.json"))
        cobj = {}
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cobj = json.load(f)
            except Exception:
                pass
        return cobj, has_pre, p
    # Remote Hugging Face repo ID
    cobj = {}
    has_pre = False
    try:
        from huggingface_hub import hf_hub_download
        tok = (hf_token or os.environ.get("HF_TOKEN") or None)
        cfg_file = hf_hub_download(repo_id=str(model_ref), filename="config.json", token=tok)
        with open(cfg_file, "r", encoding="utf-8") as f:
            cobj = json.load(f)
        try:
            hf_hub_download(repo_id=str(model_ref), filename="preprocessor_config.json", token=tok)
            has_pre = True
        except Exception:
            pass
    except Exception:
        pass
    return cobj, has_pre, str(model_ref)


def _detect_parse_fmt(config_obj, model_ref):
    mt = str((config_obj or {}).get("model_type") or "").lower()
    ref_l = str(model_ref or "").lower()
    if "muse_glimmer" in mt or "glimmer" in ref_l:
        return "mg"
    if "mistral" in mt or "nemochonk" in ref_l or "ministral" in mt:
        return "m5"
    return "qwen4"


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


def _extract_images_and_text(msgs):
    """Split OpenAI messages into (normalized_msgs, list_of_PIL_images_or_paths, temp_files)."""
    images = []
    temp_files = []
    out_msgs = []
    try:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if not isinstance(c, list):
                out_msgs.append(dict(m))
                continue
            text_parts = []
            for part in c:
                if not isinstance(part, dict):
                    continue
                pt = part.get("type")
                if pt in ("text", "input_text"):
                    text_parts.append(str(part.get("text") or ""))
                elif pt in ("image_url", "input_image"):
                    u = part.get("image_url")
                    if isinstance(u, dict):
                        u = u.get("url")
                    if not isinstance(u, str) or not u.strip():
                        continue
                    u = u.strip()
                    if u.startswith("data:image/"):
                        hdr, _, b64 = u.partition(",")
                        raw = base64.b64decode(b64)
                        ext = ".png"
                        if "jpeg" in hdr or "jpg" in hdr:
                            ext = ".jpg"
                        elif "webp" in hdr:
                            ext = ".webp"
                        fd, tmp_p = tempfile.mkstemp(prefix="whizzfer_mlx_", suffix=ext)
                        os.close(fd)
                        with open(tmp_p, "wb") as tf:
                            tf.write(raw)
                        temp_files.append(tmp_p)
                        images.append(tmp_p)
                    elif u.startswith("file://"):
                        images.append(u[7:])
                    elif os.path.isfile(os.path.expanduser(u)):
                        images.append(os.path.abspath(os.path.expanduser(u)))
                    else:
                        raise ValueError("unsupported image_url (send data:image/...;base64,... or a local file path)")
            nm = dict(m)
            nm["content"] = "\n".join(t for t in text_parts if t)
            out_msgs.append(nm)
    except Exception:
        for tf in temp_files:
            try:
                os.remove(tf)
            except OSError:
                pass
        raise
    return out_msgs, images, temp_files


def _filter_kwargs(fn, kwargs):
    """Filter kwargs to only parameters accepted by fn (handles mlx-lm / mlx-vlm version drift)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _make_sampler(temp, top_p, top_k, min_p):
    """Build an mlx_lm sampler callable across mlx_lm versions."""
    try:
        from mlx_lm.sample_utils import make_sampler
        kw = _filter_kwargs(make_sampler, {
            "temp": float(temp),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "min_p": float(min_p),
        })
        return make_sampler(**kw)
    except Exception:
        return None


def _make_logits_processors(repeat_penalty):
    if repeat_penalty is None or abs(float(repeat_penalty) - 1.0) < 1e-6:
        return None
    try:
        from mlx_lm.sample_utils import make_logits_processors
        return make_logits_processors(repetition_penalty=float(repeat_penalty))
    except Exception:
        return None


def _cache_len(prompt_cache):
    if not prompt_cache:
        return 0
    for layer in prompt_cache:
        off = getattr(layer, "offset", None)
        if isinstance(off, int):
            return off
    return 0


def _cache_bytes_estimate(prompt_cache, n_tokens):
    if prompt_cache:
        tot = 0
        try:
            for layer in prompt_cache:
                for attr in ("keys", "values", "state"):
                    arr = getattr(layer, attr, None)
                    if arr is not None and hasattr(arr, "nbytes"):
                        tot += int(arr.nbytes)
            if tot > 0:
                return tot
        except Exception:
            pass
    # Fallback rough estimate (~48 KB/token)
    return int(n_tokens) * 49152


def _lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _PrefillKeepalive:
    """Thread-safe chunked SSE writer with periodic `: keepalive` heartbeats during long prefills."""

    def __init__(self, wfile, enabled, interval=PREFILL_KEEPALIVE_S):
        self.wfile = wfile
        self.enabled = bool(enabled)
        self.interval = float(interval)
        self.lock = threading.Lock()
        self.last_write_t = time.monotonic()
        self.client_closed = False
        self._stop = threading.Event()
        self._thread = None

    def send_chunk(self, data_bytes):
        with self.lock:
            self.wfile.write(f"{len(data_bytes):x}\r\n".encode() + data_bytes + b"\r\n")
            self.wfile.flush()
            self.last_write_t = time.monotonic()

    def finish_chunked(self):
        with self.lock:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    def maybe_send_keepalive(self, force=False):
        if not self.enabled or self.client_closed or self._stop.is_set():
            return False
        with self.lock:
            if self.client_closed or self._stop.is_set():
                return False
            now_m = time.monotonic()
            if not force and (now_m - self.last_write_t) < self.interval:
                return False
            try:
                data_bytes = b": keepalive\n\n"
                self.wfile.write(f"{len(data_bytes):x}\r\n".encode() + data_bytes + b"\r\n")
                self.wfile.flush()
                self.last_write_t = now_m
                return True
            except OSError:
                self.client_closed = True
                self._stop.set()
                return False

    def start(self):
        if not self.enabled or self.interval <= 0:
            return
        self._stop.clear()
        poll_s = min(1.0, max(0.01, self.interval))

        def _loop():
            while not self._stop.wait(timeout=poll_s):
                self.maybe_send_keepalive()

        self._thread = threading.Thread(target=_loop, daemon=True, name="mlx-prefill-keepalive")
        self._thread.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)


class MLXEngine:
    """Thread-safe wrapper around mlx-lm / mlx-vlm with multi-session KV caching & live telemetry."""

    def __init__(self, values, model_ref=None, draft_ref=None):
        self.values = dict(values)
        self.model_ref = (model_ref or values.get("mlx_model") or "").strip()
        if not self.model_ref:
            raise ValueError("mlx_model is required (set a Hugging Face repo ID or local MLX folder)")
        self.draft_ref = (draft_ref if draft_ref is not None else values.get("mlx_draft_model") or "").strip()
        self.ctx = int(values.get("mlx_ctx") or 32768)
        self.spec_mode = str(values.get("mlx_spec_mode") or "auto").strip().lower()
        self.num_draft_tokens = int(values.get("mlx_num_draft_tokens") if values.get("mlx_num_draft_tokens") is not None else 5)
        self.ngram_draft_tokens = int(values.get("mlx_ngram_draft_tokens") if values.get("mlx_ngram_draft_tokens") is not None else 8)
        self.continuous_batching = bool(values.get("mlx_continuous_batching", True))
        self.kv_bits_raw = str(values.get("mlx_kv_bits") or "none").lower()
        self.kv_group_size = int(values.get("mlx_kv_group_size") or 64)
        self.max_kv_size = int(values.get("mlx_max_kv_size") or 0)
        self.temp = float(values.get("mlx_temp") if values.get("mlx_temp") is not None else 0.7)
        self.top_p = float(values.get("mlx_top_p") if values.get("mlx_top_p") is not None else 0.95)
        self.top_k = int(values.get("mlx_top_k") or 0)
        self.min_p = float(values.get("mlx_min_p") or 0.0)
        self.repeat_penalty = float(values.get("mlx_repeat_penalty") or 1.0)
        self.trust_remote_code = bool(values.get("mlx_trust_remote_code", False))

        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self._inflight = 0
        self.started = time.time()
        self.loaded_s = 0.0
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {
            "requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
            "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0,
        }
        self.sessions_map = collections.OrderedDict()  # sid -> session dict
        self.max_sessions = 8
        self.current_sid = None
        self.resp_store = rapi.Store()
        self.resp_sessions = {}

        # Load model (auto-detect VLM vs text LLM)
        self.config_obj, has_pre, resolved_ref = _read_model_config(self.model_ref, hf_token=values.get("hf_token"))
        self.resolved_ref = resolved_ref
        self.parse_fmt = _detect_parse_fmt(self.config_obj, self.model_ref)
        wants_vlm = bool(isinstance(self.config_obj.get("vision_config"), dict) or isinstance(self.config_obj.get("visual"), dict) or has_pre)
        self.is_vlm = False
        self.model = None
        self.text_model = None
        self.tokenizer = None
        self.text_tokenizer = None
        self.processor = None
        self.draft_model = None
        self._mlx_lm = None
        self._mlx_vlm = None

        tok_cfg = {"trust_remote_code": True} if self.trust_remote_code else {}
        if wants_vlm:
            try:
                import mlx_vlm
                self._mlx_vlm = mlx_vlm
                loaded = mlx_vlm.load(resolved_ref, **_filter_kwargs(mlx_vlm.load, {"trust_remote_code": self.trust_remote_code}))
                self.model, self.processor = loaded[0], loaded[1]
                self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
                self.is_vlm = True
                lm_sub = getattr(self.model, "language_model", None)
                if lm_sub is not None and callable(lm_sub):
                    self.text_model = lm_sub
            except Exception as e:
                print(f"mlx-vlm load skipped ({e}); falling back to mlx-lm text mode", flush=True)

        import mlx_lm
        self._mlx_lm = mlx_lm
        load_kw = _filter_kwargs(mlx_lm.load, {"tokenizer_config": tok_cfg} if tok_cfg else {})

        if not self.is_vlm:
            loaded = mlx_lm.load(resolved_ref, **load_kw)
            self.model, self.tokenizer = loaded[0], loaded[1]
            self.text_model = self.model
            self.text_tokenizer = self.tokenizer
        elif self.text_model is not None:
            try:
                from mlx_lm.tokenizer_utils import TokenizerWrapper
                self.text_tokenizer = (
                    self.tokenizer if isinstance(self.tokenizer, TokenizerWrapper) else TokenizerWrapper(self.tokenizer)
                )
            except Exception:
                self.text_tokenizer = self.tokenizer

        if self.draft_ref and self.text_model is not None:
            d_path = os.path.abspath(os.path.expanduser(self.draft_ref))
            d_ref = d_path if os.path.isdir(d_path) else self.draft_ref
            d_loaded = mlx_lm.load(d_ref, **load_kw)
            self.draft_model = d_loaded[0]

        self._cache_mod = None
        if self.text_model is not None:
            try:
                from mlx_lm.models import cache as cache_mod
                self._cache_mod = cache_mod
            except Exception:
                self._cache_mod = None

        self.batch_runner = None
        if self.text_model is not None:
            try:
                self.batch_runner = mlx_batch.ContinuousBatchRunner(
                    self.text_model,
                    self.text_tokenizer or self.tokenizer,
                    self.lock,
                    max_kv_size=self.max_kv_size if self.max_kv_size > 0 else None,
                )
            except Exception:
                self.batch_runner = None

    @property
    def kv_bits(self):
        if self.kv_bits_raw in ("4", "8"):
            return int(self.kv_bits_raw)
        return None

    @property
    def mode(self):
        if self.text_model is None or self.spec_mode in ("plain", "off"):
            return "plain"
        has_draft = self.draft_model is not None and self.num_draft_tokens > 0
        has_ngram = self.ngram_draft_tokens > 0
        if self.spec_mode in ("auto", "hybrid"):
            if has_draft and has_ngram:
                return "hybrid"
            if has_draft:
                return "spec"
            if has_ngram:
                return "ngram"
            return "plain"
        if self.spec_mode in ("spec", "draft"):
            return "spec" if has_draft else "plain"
        if self.spec_mode == "ngram":
            return "ngram" if has_ngram else "plain"
        return "plain"

    @property
    def active_drafts(self):
        m = self.mode
        if m in ("hybrid", "spec"):
            return self.num_draft_tokens
        if m == "ngram":
            return self.ngram_draft_tokens
        return 0

    def set_live(self, patch):
        if not isinstance(patch, dict):
            raise ValueError("settings patch must be a JSON object")
        extra = [k for k in patch if k not in LIVE_KEYS]
        if extra:
            raise ValueError(f"not changeable while running: {', '.join(extra)}")
        vals, errs = cfg.validate(patch, partial=True)
        if errs:
            raise ValueError("; ".join(errs))
        with self.state_lock:
            if "mlx_spec_mode" in vals:
                self.spec_mode = str(vals["mlx_spec_mode"]).strip().lower()
                self.values["mlx_spec_mode"] = self.spec_mode
            if "mlx_num_draft_tokens" in vals:
                self.num_draft_tokens = vals["mlx_num_draft_tokens"]
                self.values["mlx_num_draft_tokens"] = self.num_draft_tokens
            if "mlx_ngram_draft_tokens" in vals:
                self.ngram_draft_tokens = vals["mlx_ngram_draft_tokens"]
                self.values["mlx_ngram_draft_tokens"] = self.ngram_draft_tokens
            if "mlx_continuous_batching" in vals:
                self.continuous_batching = bool(vals["mlx_continuous_batching"])
                self.values["mlx_continuous_batching"] = self.continuous_batching
            if "mlx_kv_bits" in vals:
                self.kv_bits_raw = str(vals["mlx_kv_bits"]).lower()
                self.values["mlx_kv_bits"] = self.kv_bits_raw
            if "mlx_kv_group_size" in vals:
                self.kv_group_size = vals["mlx_kv_group_size"]
                self.values["mlx_kv_group_size"] = self.kv_group_size
            if "mlx_max_kv_size" in vals:
                self.max_kv_size = vals["mlx_max_kv_size"]
                self.values["mlx_max_kv_size"] = self.max_kv_size
            if "mlx_temp" in vals:
                self.temp = vals["mlx_temp"]
                self.values["mlx_temp"] = self.temp
            if "mlx_top_p" in vals:
                self.top_p = vals["mlx_top_p"]
                self.values["mlx_top_p"] = self.top_p
            if "mlx_top_k" in vals:
                self.top_k = vals["mlx_top_k"]
                self.values["mlx_top_k"] = self.top_k
            if "mlx_min_p" in vals:
                self.min_p = vals["mlx_min_p"]
                self.values["mlx_min_p"] = self.min_p
            if "mlx_repeat_penalty" in vals:
                self.repeat_penalty = vals["mlx_repeat_penalty"]
                self.values["mlx_repeat_penalty"] = self.repeat_penalty

    @contextmanager
    def run_guard(self):
        try:
            yield
        finally:
            with self.state_lock:
                self.active = None

    def render_prompt_tokens(self, msgs, tools=None, chat_template_kwargs=None):
        """Render messages via tokenizer.apply_chat_template and return (prompt_str, token_ids)."""
        tok = self.tokenizer
        tpl_kw = dict(chat_template_kwargs or {})
        prompt_str = None
        if hasattr(tok, "apply_chat_template"):
            base_kw = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                base_kw["tools"] = tools
            for k, v in tpl_kw.items():
                if v is not None:
                    base_kw[k] = v
            try:
                prompt_str = tok.apply_chat_template(msgs, **base_kw)
            except TypeError:
                # Retry without optional chat_template_kwargs if tokenizer template rejects them
                base_kw = {"tokenize": False, "add_generation_prompt": True}
                if tools:
                    base_kw["tools"] = tools
                try:
                    prompt_str = tok.apply_chat_template(msgs, **base_kw)
                except Exception:
                    prompt_str = None
            except Exception:
                prompt_str = None
        if prompt_str is None:
            parts = []
            for m in msgs:
                role = m.get("role") or "user"
                parts.append(f"{role}: {m.get('content') or ''}")
            parts.append("assistant:")
            prompt_str = "\n".join(parts)
        if hasattr(tok, "encode"):
            ids = list(tok.encode(prompt_str))
        else:
            ids = list(tok(prompt_str)["input_ids"])
        return prompt_str, ids

    def _new_prompt_cache(self, target_model=None):
        if self._cache_mod is None or not hasattr(self._cache_mod, "make_prompt_cache"):
            return None
        mdl = target_model if target_model is not None else self.text_model
        if mdl is None:
            return None
        kw = {}
        if self.max_kv_size > 0:
            kw["max_kv_size"] = self.max_kv_size
        return self._cache_mod.make_prompt_cache(
            mdl, **_filter_kwargs(self._cache_mod.make_prompt_cache, kw)
        )

    def _reuse_or_reset_cache(self, cache, cached_toks, prompt_ids, target_model=None, checkpoint=None):
        """Reuse an exact prefix, trimming KV layers or restoring mixed recurrent state."""
        if cache is not None and cached_toks and self.text_model is not None:
            cur_len = _cache_len(cache)
            lcp = _lcp_len(cached_toks, prompt_ids)
            lcp = min(lcp, cur_len, max(0, len(prompt_ids) - 1))
            if lcp > 0 and cur_len >= lcp:
                drop = cur_len - lcp
                if drop == 0:
                    return cache, lcp
                if (
                    self._cache_mod is not None
                    and hasattr(self._cache_mod, "can_trim_prompt_cache")
                    and self._cache_mod.can_trim_prompt_cache(cache)
                ):
                    trimmed = self._cache_mod.trim_prompt_cache(cache, drop)
                    if trimmed == drop:
                        return cache, lcp
                elif checkpoint is not None:
                    # Recurrent state cannot be trimmed. Only rewind to the saved
                    # boundary if every token through that position still matches.
                    position, snapshot = checkpoint
                    if 0 < position <= lcp:
                        mlx_spec.restore_caches(cache, snapshot)
                        if _cache_len(cache) == position:
                            return cache, position
        if self.text_model is not None:
            return self._new_prompt_cache(target_model=target_model), 0
        return None, 0

    def prepare_session_cache(self, prompt_ids, req_sid=None, preview=""):
        """Find or create a session dual KV cache, trim to longest common prefix, and return (sid, sess, reused_n, tail_ids)."""
        with self.state_lock:
            sess = None
            reused = 0
            if req_sid and req_sid in self.sessions_map:
                sess = self.sessions_map[req_sid]
                self.sessions_map.move_to_end(req_sid)
            elif not req_sid:
                best_s, best_lcp = None, 0
                for s in self.sessions_map.values():
                    if s.get("tokens"):
                        lcp = _lcp_len(s["tokens"], prompt_ids)
                        if lcp > best_lcp and lcp >= 16:
                            best_s, best_lcp = s, lcp
                if best_s is not None:
                    sess = best_s
                    self.sessions_map.move_to_end(sess["id"])

            if sess is None:
                sid = req_sid or ("s_" + hashlib.sha1(repr(prompt_ids[:32]).encode()).hexdigest()[:10] + uuid.uuid4().hex[:2])
                sess = {
                    "id": sid,
                    "tokens": [],
                    "cache": self._new_prompt_cache(),
                    "draft_cache": self._new_prompt_cache(target_model=self.draft_model) if self.draft_model is not None else None,
                    "cache_cfg": (self.kv_bits_raw, self.kv_group_size, self.max_kv_size),
                    "n_tokens": 0,
                    "kv_bytes": 0,
                    "requests": 0,
                    "last_active": time.time(),
                    "decode_tps": None,
                    "prefill_tps": None,
                    "preview": preview,
                }
                self.sessions_map[sid] = sess
                while len(self.sessions_map) > self.max_sessions:
                    old_sid, old_s = self.sessions_map.popitem(last=False)
                    old_s["cache"] = None
                    old_s["draft_cache"] = None
                    if self.current_sid == old_sid:
                        self.current_sid = None
                _mx_clear_cache()

            self.current_sid = sess["id"]
            if preview and not sess.get("preview"):
                sess["preview"] = preview

            # Reset session caches if KV quantization / rotating size settings changed since creation
            cur_cache_cfg = (self.kv_bits_raw, self.kv_group_size, self.max_kv_size)
            if sess.get("cache_cfg") != cur_cache_cfg:
                sess["cache"] = self._new_prompt_cache() if self.text_model is not None else None
                sess["draft_cache"] = (
                    self._new_prompt_cache(target_model=self.draft_model)
                    if (self.text_model is not None and self.draft_model is not None)
                    else None
                )
                sess["cache_cfg"] = cur_cache_cfg
                sess["tokens"] = []

            cached_toks = sess.get("tokens") or []
            sess["cache"], reused = self._reuse_or_reset_cache(
                sess.get("cache"), cached_toks, prompt_ids, target_model=self.text_model,
                checkpoint=sess.pop("_target_checkpoint", None),
            )
            if reused == 0:
                sess["tokens"] = []

            tail_ids = prompt_ids[reused:] if reused > 0 else prompt_ids
            if self.draft_model is not None and self.text_model is not None:
                sess["draft_cache"], draft_reused = self._reuse_or_reset_cache(
                    sess.get("draft_cache"), cached_toks, prompt_ids, target_model=self.draft_model,
                    checkpoint=sess.pop("_draft_checkpoint", None),
                )
                draft_tail = prompt_ids[draft_reused:] if draft_reused > 0 else prompt_ids
                if DRAFT_PREFILL_MAX_TOKENS > 0 and (
                    len(tail_ids) > DRAFT_PREFILL_MAX_TOKENS or len(draft_tail) > DRAFT_PREFILL_MAX_TOKENS
                ):
                    if sess.get("draft_cache") is not None:
                        sess["draft_cache"] = None
                        _mx_clear_cache()
                    sess["_draft_tail_ids"] = None
                else:
                    sess["_draft_tail_ids"] = draft_tail
            else:
                sess["draft_cache"] = None
                sess["_draft_tail_ids"] = None

            sess["_full_prompt_ids"] = list(prompt_ids)
            return sess["id"], sess, reused, tail_ids

    def evict_sessions(self, sid=None, idle=False):
        with self.lock, self.state_lock:
            evicted = []
            freed = 0
            if idle:
                for k in list(self.sessions_map.keys()):
                    if k != self.current_sid:
                        s = self.sessions_map.pop(k)
                        freed += int(s.get("kv_bytes") or 0)
                        s["cache"] = None
                        s["draft_cache"] = None
                        evicted.append(k)
            elif sid:
                s = self.sessions_map.pop(sid, None)
                if s is not None:
                    freed += int(s.get("kv_bytes") or 0)
                    s["cache"] = None
                    s["draft_cache"] = None
                    evicted.append(sid)
                    if self.current_sid == sid:
                        self.current_sid = None
            if evicted:
                _mx_clear_cache()
            return {"evicted": evicted, "freed_bytes": freed}

    def begin_request(self, endpoint, n_prompt, reused=0, sid=None):
        with self.state_lock:
            self.active = {
                "endpoint": endpoint,
                "phase": "prefill",
                "started": time.time(),
                "prompt_tokens": n_prompt,
                "reused_tokens": reused,
                "matched_tokens": reused,
                "prev_seq_tokens": 0,
                "prefill_done": 0,
                "prefill_total": max(0, int(n_prompt) - int(reused)),
                "prefill_ms": None,
                "completion_tokens": 0,
                "predicted_per_second": None,
                "tok_s": None,
                "rates": [],
                "pass_hist": {},
                "drafting": None,
                "mode": self.mode,
                "spec": self.active_drafts,
                "session": sid,
            }

    def update_prefill_progress(self, done, total):
        with self.state_lock:
            if self.active and self.active.get("phase") == "prefill":
                self.active["prefill_done"] = int(done)
                self.active["prefill_total"] = int(total)

    def commit_session_cache(self, sess, tokens, n_tokens=None):
        if sess is None or sess.get("cache") is None:
            return
        with self.state_lock:
            tok_list = list(tokens)
            sess["tokens"] = tok_list
            sess["n_tokens"] = int(n_tokens) if n_tokens is not None else len(tok_list)
            sess["kv_bytes"] = _cache_bytes_estimate(sess.get("cache"), sess["n_tokens"])
            sess["last_active"] = time.time()

    def update_progress(self, n_tok, avg_tps, rates, prefill_ms=None, drafting=None):
        with self.state_lock:
            if self.active:
                self.active["phase"] = "generating"
                if prefill_ms is not None and self.active.get("prefill_ms") is None:
                    self.active["prefill_ms"] = round(prefill_ms, 1)
                self.active["completion_tokens"] = n_tok
                tps_val = round(avg_tps, 1) if avg_tps else None
                self.active["predicted_per_second"] = tps_val
                self.active["tok_s"] = tps_val
                self.active["rates"] = list(rates)
                if drafting is not None:
                    self.active["drafting"] = drafting

    def record(self, rec, sess=None, full_tokens=None):
        with self.state_lock:
            self.history.append(rec)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
            self.totals["reused_tokens"] += int(rec.get("reused_tokens") or 0)
            self.totals["completion_tokens"] += int(rec.get("completion_tokens") or 0)
            dr = rec.get("drafting") or {}
            self.totals["draft_proposed"] += int(dr.get("proposed") or 0)
            self.totals["draft_accepted"] += int(dr.get("accepted") or 0)
            self.totals["verify_passes"] += int(dr.get("passes") or 0)
            if sess is not None:
                if full_tokens is not None:
                    sess["tokens"] = list(full_tokens)
                sess["n_tokens"] = len(sess.get("tokens") or []) or int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                sess["kv_bytes"] = _cache_bytes_estimate(sess.get("cache"), sess["n_tokens"])
                sess["requests"] = int(sess.get("requests") or 0) + 1
                sess["last_active"] = rec["t"]
                if rec.get("completion_tokens", 0) > 0 and rec.get("predicted_per_second"):
                    sess["decode_tps"] = rec["predicted_per_second"]
                if rec.get("prompt_tokens", 0) > rec.get("reused_tokens", 0) and rec.get("prompt_per_second"):
                    sess["prefill_tps"] = rec["prompt_per_second"]

    def _session_rows(self):
        out = []
        for s in sorted(self.sessions_map.values(), key=lambda x: -(x.get("last_active") or 0)):
            gen = self.active is not None and self.active.get("session") == s["id"]
            out.append({
                "id": s["id"],
                "n_tokens": s["n_tokens"],
                "ctx": self.ctx,
                "kv_bytes": s["kv_bytes"],
                "where": "gpu",
                "state": "generating" if gen else "ready",
                "decode_tps": (self.active or {}).get("predicted_per_second") if gen else s["decode_tps"],
                "prefill_tps": s["prefill_tps"],
                "requests": s["requests"],
                "last_active": time.time() if gen else s["last_active"],
                "preview": s.get("preview") or "",
            })
        return out

    def status_dict(self):
        with self.state_lock:
            act = dict(self.active) if self.active else None
            last = dict(self.history[-1]) if self.history else None
            sessions = self._session_rows()
            totals = dict(self.totals)
            cur_s = self.sessions_map.get(self.current_sid) if self.current_sid else None
            pos = cur_s["n_tokens"] if cur_s else 0
        has_draft = self.draft_model is not None
        return {
            "engine": "ready",
            "model": MODEL_ID,
            "backend": "mlx",
            "mlx_model": self.model_ref,
            "mlx_draft_model": self.draft_ref,
            "ctx": self.ctx,
            "position": pos,
            "loaded_s": round(self.loaded_s, 2),
            "uptime_s": round(time.time() - self.started, 1),
            "mtp": has_draft or (self.text_model is not None and self.ngram_draft_tokens > 0),
            "can_switch": self.text_model is not None,
            "mode": self.mode,
            "modes": {k: m["label"] for k, m in MLX_MODES.items() if k != "off"},
            "spec": self.active_drafts,
            "drafts": self.active_drafts,
            "mlx_active_mb": round(_mx_active_bytes() / (1024 * 1024), 1),
            "active": act,
            "last": last,
            "sessions": sessions,
            "totals": totals,
            "engine_features": {
                "mlx": True,
                "vision": self.is_vlm,
                "draft_model": has_draft,
                "ngram_lookup": self.text_model is not None,
                "dual_cache_spec": self.text_model is not None,
                "continuous_batching": self.batch_runner is not None and self.continuous_batching,
                "responses_api": True,
                "kv_cache": True,
                "multi_session": True,
            },
            "batching": self.batch_runner.stats_dict() if self.batch_runner is not None else None,
        }

    def stats_dict(self):
        with self.state_lock:
            return {
                "model": MODEL_ID,
                "backend": "mlx",
                "mode": self.mode,
                "modes": {k: m["label"] for k, m in MLX_MODES.items() if k != "off"},
                "can_switch": self.text_model is not None,
                "mlx_model": self.model_ref,
                "mlx_draft_model": self.draft_ref,
                "mlx_active_mb": round(_mx_active_bytes() / (1024 * 1024), 1),
                "requests": list(self.history),
                "last": dict(self.history[-1]) if self.history else None,
                "totals": dict(self.totals),
                "active": dict(self.active) if self.active else None,
                "ctx": self.ctx,
                "uptime_s": round(time.time() - self.started, 1),
                "loaded_s": round(self.loaded_s, 2),
                "engine_features": {
                    "mlx": True,
                    "vision": self.is_vlm,
                    "draft_model": self.draft_model is not None,
                    "ngram_lookup": self.text_model is not None,
                    "dual_cache_spec": self.text_model is not None,
                    "continuous_batching": self.batch_runner is not None and self.continuous_batching,
                    "responses_api": True,
                    "kv_cache": True,
                    "multi_session": True,
                },
                "batching": self.batch_runner.stats_dict() if self.batch_runner is not None else None,
            }

    def generate_stream(
        self,
        msgs,
        prompt_str,
        tail_ids,
        images,
        sess,
        max_tokens,
        temp,
        top_p,
        top_k,
        min_p,
        repeat_penalty,
        *,
        on_prefill_progress=None,
        on_prefill_done=None,
        should_abort=None,
        spec_report=None,
    ):
        """Yield (piece_text, token_id, from_draft, resp_obj) tuples from mlx_lm, mlx_spec, or mlx_vlm."""
        # Use mlx_vlm when images are actually provided OR when no text_model sub-module exists
        if self.is_vlm and (images or self.text_model is None):
            mlx_vlm = self._mlx_vlm
            # Format VLM prompt using mlx_vlm.prompt_utils when images are present
            vlm_prompt = prompt_str
            if images:
                try:
                    from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply
                    vlm_prompt = vlm_apply(self.processor, self.config_obj, msgs, num_images=len(images))
                except Exception:
                    pass
            if hasattr(mlx_vlm, "stream_generate"):
                kw = _filter_kwargs(mlx_vlm.stream_generate, {
                    "max_tokens": max_tokens,
                    "temperature": temp,
                    "temp": temp,
                    "top_p": top_p,
                    "repetition_penalty": repeat_penalty if abs(repeat_penalty - 1.0) > 1e-6 else None,
                })
                kw = {k: v for k, v in kw.items() if v is not None}
                for resp in mlx_vlm.stream_generate(self.model, self.processor, vlm_prompt, image=images or None, **kw):
                    piece = getattr(resp, "text", str(resp))
                    tok_id = getattr(resp, "token", None)
                    yield piece, tok_id, False, resp
            else:
                kw = _filter_kwargs(mlx_vlm.generate, {
                    "max_tokens": max_tokens,
                    "temperature": temp,
                    "temp": temp,
                    "top_p": top_p,
                })
                res = mlx_vlm.generate(self.model, self.processor, vlm_prompt, image=images or None, **kw)
                text = getattr(res, "text", str(res))
                yield text, None, False, res
            return

        # Text LLM (or VLM text-only fast-path): dual-cache speculative &/or zero-RAM n-gram
        sampler = _make_sampler(temp, top_p, top_k, min_p)
        logits_procs = _make_logits_processors(repeat_penalty)
        active_mode = self.mode
        text_model = self.text_model or self.model
        text_tok = self.text_tokenizer or self.tokenizer

        if active_mode in ("hybrid", "spec", "ngram") or self.is_vlm:
            report = spec_report if spec_report is not None else mlx_spec.SpecDecodeReport()
            full_prompt_ids = (sess.get("_full_prompt_ids") if sess else None) or tail_ids
            detok = getattr(text_tok, "detokenizer", None)
            use_detok = detok is not None and hasattr(detok, "reset") and hasattr(detok, "add_token")
            if use_detok:
                detok.reset()

            use_draft_here = (
                active_mode in ("hybrid", "spec")
                and self.draft_model is not None
                and (sess is None or sess.get("draft_cache") is not None)
            )
            def save_checkpoint(cache):
                # KV layers keep their existing storage. Only the recurrent
                # states and the KV offsets need to survive the generated reply.
                position = _cache_len(cache)
                if not position:
                    return
                key = "_target_checkpoint" if cache is sess["cache"] else "_draft_checkpoint"
                sess[key] = (position, mlx_spec.snapshot_caches(cache))

            gen = mlx_spec.speculative_generate_tokens(
                text_model,
                text_tok,
                full_prompt_ids,
                tail_ids=tail_ids,
                prompt_cache=sess.get("cache") if sess else None,
                draft_model=self.draft_model if use_draft_here else None,
                draft_cache=sess.get("draft_cache") if (sess and use_draft_here) else None,
                draft_tail_ids=sess.get("_draft_tail_ids") if (sess and use_draft_here) else None,
                mode=active_mode,
                num_draft_tokens=self.num_draft_tokens,
                ngram_draft_tokens=self.ngram_draft_tokens,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_procs,
                temp=temp,
                kv_bits=self.kv_bits,
                kv_group_size=self.kv_group_size,
                prefill_step_size=mlx_spec.DEFAULT_PREFILL_STEP_SIZE,
                draft_prefill_max_tokens=DRAFT_PREFILL_MAX_TOKENS,
                on_prefill_progress=on_prefill_progress,
                on_prefill_done=on_prefill_done,
                on_checkpoint=save_checkpoint if sess and not self.max_kv_size else None,
                should_abort=should_abort,
                report=report,
            )
            eos_ids = mlx_spec._eos_id_set(text_tok)
            for tok_id, from_draft, _src in gen:
                # Keep EOS in token accounting and cache history, but never
                # feed it to the text decoder (including buffered decoders).
                if tok_id in eos_ids:
                    piece = ""
                elif use_detok:
                    detok.add_token(tok_id)
                    piece = detok.last_segment
                elif hasattr(text_tok, "decode"):
                    piece = text_tok.decode([tok_id])
                else:
                    piece = ""
                yield piece, tok_id, from_draft, report
            if use_detok and hasattr(detok, "finalize"):
                detok.finalize()
                if detok.last_segment:
                    yield detok.last_segment, None, False, report
            return

        # Plain text LLM via native mlx_lm.stream_generate
        mlx_lm = self._mlx_lm
        kw = {
            "max_tokens": max_tokens,
            "sampler": sampler,
            "logits_processors": logits_procs,
            "prompt_cache": sess.get("cache") if (sess and sess.get("cache") is not None) else None,
            "kv_bits": self.kv_bits,
            "kv_group_size": self.kv_group_size if self.kv_bits is not None else None,
            "max_kv_size": self.max_kv_size if self.max_kv_size > 0 else None,
            "prefill_step_size": mlx_spec.DEFAULT_PREFILL_STEP_SIZE,
            "prompt_progress_callback": on_prefill_progress,
        }
        kw = {k: v for k, v in kw.items() if v is not None}
        kw = _filter_kwargs(mlx_lm.stream_generate, kw)
        prompt_arg = tail_ids if (sess and sess.get("cache") is not None) else prompt_str
        for resp in mlx_lm.stream_generate(self.model, self.tokenizer, prompt=prompt_arg, **kw):
            piece = getattr(resp, "text", "")
            tok_id = getattr(resp, "token", None)
            from_draft = bool(getattr(resp, "from_draft", False))
            yield piece, tok_id, from_draft, resp


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(eng, port, defaults):
    hosts = cfg.allowed_hosts(defaults)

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
                return self._json(200, {"status": "ok", "model": MODEL_ID, "backend": "mlx"})
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model", "owned_by": "whizzfer",
                              "context_window": eng.ctx}],
                })
            if p == "/api/status":
                return self._json(200, eng.status_dict())
            if p == "/api/settings":
                return self._json(200, {"values": eng.values, "live": LIVE_KEYS, "mode": eng.mode})
            if p == "/api/stats":
                return self._json(200, eng.stats_dict())
            if p.startswith("/v1/responses/"):
                rid = p[len("/v1/responses/"):].strip("/")
                try:
                    resp_obj, _ = eng.resp_store.get(rid)
                    return self._json(200, resp_obj)
                except rapi.NotFound as e:
                    return self._err(404, str(e), "not_found_error")
            self._err(404, "not found", "not_found_error")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = json.loads(read_body(self) or b"{}")
            except ValueError:
                return self._err(400, "invalid JSON")
            p = urlparse(self.path).path
            if p == "/api/sessions/evict":
                return self._json(200, eng.evict_sessions(sid=body.get("id") or None, idle=bool(body.get("idle"))))
            if p in ("/api/settings", "/api/mode"):
                try:
                    if "mode" in body:
                        m = str(body["mode"]).strip().lower()
                        if m not in MLX_MODES:
                            return self._err(400, f"unknown mode {m!r}")
                        if m in ("plain", "off"):
                            eng.set_live({"mlx_spec_mode": "plain"})
                        elif m == "ngram":
                            eng.set_live({
                                "mlx_spec_mode": "ngram",
                                "mlx_ngram_draft_tokens": max(1, eng.ngram_draft_tokens or 6),
                            })
                        elif m == "auto":
                            eng.set_live({"mlx_spec_mode": "auto"})
                        else:
                            if eng.draft_model is None:
                                return self._err(400, "cannot enable draft speculative mode: no mlx_draft_model is loaded (use mode 'ngram' for zero-RAM prompt lookup)")
                            eng.set_live({
                                "mlx_spec_mode": "spec",
                                "mlx_num_draft_tokens": max(1, eng.num_draft_tokens or 4),
                            })
                    else:
                        eng.set_live(body)
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json(200, {"ok": True, "status": eng.status_dict(), "values": eng.values})
            if p == "/v1/chat/completions":
                return self._run_generation(body, resp_req=None)
            if p == "/v1/responses":
                try:
                    rreq = rapi.Request(body, eng.resp_store, int(defaults.get("max_tokens") or 32768))
                except rapi.NotFound as e:
                    return self._err(404, str(e), "not_found_error")
                except rapi.BadRequest as e:
                    return self._err(400, str(e))
                return self._run_generation(rreq.chat, resp_req=rreq)
            self._err(404, "not found", "not_found_error")

        def _run_generation(self, body, resp_req=None):
            raw_msgs = body.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                return self._err(400, "messages must be a non-empty list")
            temp_files = []
            try:
                msgs, images, temp_files = _extract_images_and_text(raw_msgs)
            except Exception as e:
                return self._err(400, f"invalid image input: {e}")
            if images and not eng.is_vlm:
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass
                return self._err(400, "images were sent, but this MLX model is text-only (load a VLM model for vision)")

            kw_tpl = dict(body.get("chat_template_kwargs") or {})
            if resp_req is not None and resp_req.effort == "none":
                # Qwen's template ignores reasoning_effort="off". The parser
                # format alone is insufficient because it defaults to qwen4.
                model_type = eng.config_obj.get("model_type") or eng.model_ref
                if "qwen" in str(model_type).lower():
                    kw_tpl["enable_thinking"] = False
            reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
            if body.get("reasoning_effort") or reasoning_obj.get("effort"):
                kw_tpl.setdefault("reasoning_effort", body.get("reasoning_effort") or reasoning_obj.get("effort"))
            tools = body.get("tools")
            try:
                prompt_str, prompt_ids = eng.render_prompt_tokens(msgs, tools=tools, chat_template_kwargs=kw_tpl)
            except Exception as e:
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass
                return self._err(400, f"prompt rendering failed: {e}")

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or defaults.get("max_tokens") or 4096)
            avail = eng.ctx - len(prompt_ids) - 1
            if avail <= 0:
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass
                return self._err(400, f"prompt ({len(prompt_ids)} tokens) exceeds context ({eng.ctx})")
            max_tokens = min(max_tokens, avail)

            temp = float(body["temperature"]) if body.get("temperature") is not None else eng.temp
            top_p = float(body["top_p"]) if body.get("top_p") is not None else eng.top_p
            top_k = int(body["top_k"]) if body.get("top_k") is not None else eng.top_k
            min_p = float(body["min_p"]) if body.get("min_p") is not None else eng.min_p
            repeat_penalty = float(body["repetition_penalty"]) if body.get("repetition_penalty") is not None else eng.repeat_penalty
            if body.get("seed") is not None:
                try:
                    import mlx.core as mx
                    mx.random.seed(int(body["seed"]) & 0xFFFFFFFF)
                except Exception:
                    pass

            stream = bool(body.get("stream"))
            want_spans = stream and (resp_req is None) and bool(body.get("x_spans"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            preview = _preview_of(msgs)
            endpoint = "/v1/responses" if resp_req is not None else "/v1/chat/completions"

            raw_sid = self.headers.get("X-Session-Id") or body.get("x_session") or body.get("session_id")
            if resp_req is not None and resp_req.prev and not raw_sid:
                raw_sid = eng.resp_sessions.get(resp_req.prev)
            req_sid = raw_sid.strip()[:64] if isinstance(raw_sid, str) and raw_sid.strip() else None

            parser = None if resp_req is not None else cparse.ChatStreamParser(
                eng.parse_fmt, in_think=False, tools=tools, stop=body.get("stop")
            )
            rstream = None

            use_batch = False
            with eng.state_lock:
                eng._inflight += 1
                inflight_now = eng._inflight
            if (
                eng.continuous_batching
                and eng.batch_runner is not None
                and not images
                and (inflight_now >= 2 or eng.batch_runner.is_busy or bool(body.get("x_batch")))
            ):
                use_batch = True

            try:
                if use_batch:
                    sampler = _make_sampler(temp, top_p, top_k, min_p)
                    logits_procs = _make_logits_processors(repeat_penalty)
                    sid = req_sid or ("b_" + uuid.uuid4().hex[:10])

                    keepalive_b = _PrefillKeepalive(self.wfile, enabled=stream, interval=PREFILL_KEEPALIVE_S)

                    def send_chunk_b(data_bytes):
                        keepalive_b.send_chunk(data_bytes)

                    def send_chat_sse_b(obj):
                        raw_b = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")) + b"\n\n"
                        send_chunk_b(raw_b)

                    def send_resp_sse_b(ev_type, payload):
                        if not stream:
                            return
                        send_chunk_b(f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("X-Session-Id", sid)
                        self.end_headers()

                    if resp_req is not None:
                        thinking_on = (eng.parse_fmt == "qwen4") and (
                            bool(kw_tpl.get("enable_thinking")) or (resp_req.effort not in (None, "none", "minimal"))
                        )
                        rstream = rapi.Stream(resp_req, send_resp_sse_b, thinking=thinking_on, model_id=MODEL_ID)
                        if stream:
                            rstream.begin()

                    t0 = time.perf_counter()
                    t_first = None
                    gen_ids = []
                    finish = "stop"
                    hit_stop = False
                    peak_b = 1
                    keepalive_b.start()
                    try:
                        for piece, tok_id, _fd, binfo in eng.batch_runner.stream_request(
                            prompt_ids,
                            max_tokens=max_tokens,
                            sampler=sampler,
                            logits_processors=logits_procs,
                        ):
                            now = time.perf_counter()
                            if t_first is None:
                                keepalive_b.stop()
                                t_first = now
                            if isinstance(binfo, dict) and binfo.get("batch_size"):
                                peak_b = max(peak_b, int(binfo["batch_size"]))
                            if tok_id is not None:
                                gen_ids.append(int(tok_id))
                            n_tok = len(gen_ids)
                            if piece:
                                if rstream is not None:
                                    rstream.piece(piece)
                                    if rstream.done:
                                        hit_stop = True
                                        finish = "stop"
                                        break
                                elif parser is not None:
                                    events = parser.feed(piece)
                                    if stream:
                                        for ev in events:
                                            if ev["kind"] == "reasoning":
                                                delta = {"reasoning_content": ev["text"]}
                                            elif ev["kind"] == "content":
                                                delta = {"content": ev["text"]}
                                            elif ev["kind"] == "tool_call":
                                                delta = {"tool_calls": [ev["tool_call"]]}
                                            else:
                                                continue
                                            send_chat_sse_b({
                                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                                "model": MODEL_ID,
                                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                                "n_tokens": n_tok,
                                            })
                                    if parser.stopped:
                                        hit_stop = True
                                        finish = "stop"
                                        break
                        if not hit_stop and len(gen_ids) >= max_tokens:
                            finish = "length"
                    except OSError:
                        keepalive_b.stop()
                        print(f"MLX batch client disconnected during {endpoint} (gen_tokens={len(gen_ids)})", file=sys.stderr, flush=True)
                        return
                    except Exception as e:
                        keepalive_b.stop()
                        print(f"MLX batch generation error ({endpoint}): {e}", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
                        sys.stderr.flush()
                        if not stream:
                            return self._err(500, f"MLX batch generation error: {e}", "server_error")
                        try:
                            msg = f"MLX batch generation error: {e}"
                            if resp_req is not None:
                                if rstream is not None:
                                    rstream.send("error", code="server_error", message=msg, param=None)
                                else:
                                    send_resp_sse_b("error", {"type": "error", "code": "server_error", "message": msg, "param": None})
                            else:
                                send_chat_sse_b({"error": {"message": msg, "type": "server_error"}})
                                send_chat_sse_b(b"[DONE]")
                            keepalive_b.finish_chunked()
                        except OSError:
                            pass
                        return
                    finally:
                        keepalive_b.stop()

                    t2 = time.perf_counter()
                    if t_first is None:
                        t_first = t2
                    n_out = len(gen_ids)
                    prompt_ms = max(0.0, (t_first - t0) * 1e3)
                    gen_ms = max(0.0, (t2 - t_first) * 1e3)
                    p_tps = max(1, len(prompt_ids)) / max(t_first - t0, 1e-9)
                    g_tps = n_out / max(t2 - t_first, 1e-9)
                    timings = {
                        "prompt_ms": prompt_ms,
                        "predicted_ms": gen_ms,
                        "prompt_per_second": p_tps,
                        "predicted_per_second": g_tps,
                        "mode": "batch",
                        "batch_size": peak_b,
                        "spec": 0,
                        "drafting": None,
                        "sampling": {"temperature": temp, "top_p": top_p, "top_k": top_k, "min_p": min_p},
                    }
                    usage = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": n_out,
                        "total_tokens": len(prompt_ids) + n_out,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                    if parser is not None:
                        tail_events = parser.finish()
                        if stream and tail_events:
                            for ev in tail_events:
                                delta = {"content": ev["text"]} if ev["kind"] == "content" else (
                                    {"reasoning_content": ev["text"]} if ev["kind"] == "reasoning" else None
                                )
                                if delta:
                                    send_chat_sse_b({
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": MODEL_ID,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                        "n_tokens": n_out,
                                    })
                        final_finish = parser.finish_reason(finish)
                    else:
                        final_finish = finish

                    eng.record(dict(
                        timings, t=time.time(), endpoint=endpoint,
                        prompt_tokens=len(prompt_ids), reused_tokens=0, matched_tokens=0,
                        prev_seq_tokens=0, completion_tokens=n_out, finish=final_finish,
                        stream=stream, position=len(prompt_ids) + n_out, pass_hist={}, rates=[],
                    ), sess=None, full_tokens=None)

                    if resp_req is not None:
                        u = rapi.usage(len(prompt_ids), 0, n_out, 0)
                        done = finish == "stop" or rstream.done
                        r_obj, reasoning, _ = rstream.finish("completed" if done else "incomplete", u, None if done else "max_output_tokens")
                        if stream:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        else:
                            self._json(200, dict(r_obj, timings=timings), extra_headers={"X-Session-Id": sid})
                    elif stream:
                        send_chat_sse_b({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                            "usage": usage, "timings": timings,
                        })
                        send_chat_sse_b(b"[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    else:
                        self._json(200, {
                            "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "message": parser.openai_message(), "finish_reason": final_finish}],
                            "usage": usage, "timings": timings,
                        }, extra_headers={"X-Session-Id": sid})
                    return

                with eng.lock, eng.run_guard():
                    sid, sess, reused, tail_ids = eng.prepare_session_cache(prompt_ids, req_sid=req_sid, preview=preview)
                    eng.begin_request(endpoint, len(prompt_ids), reused=reused, sid=sid)

                    keepalive = _PrefillKeepalive(self.wfile, enabled=stream, interval=PREFILL_KEEPALIVE_S)

                    def send_chunk(data_bytes):
                        keepalive.send_chunk(data_bytes)

                    def send_chat_sse(obj):
                        raw_b = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")) + b"\n\n"
                        send_chunk(raw_b)

                    def send_resp_sse(ev_type, payload):
                        if not stream:
                            return
                        raw_b = f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                        send_chunk(raw_b)

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        if sid:
                            self.send_header("X-Session-Id", sid)
                        self.end_headers()

                    if resp_req is not None:
                        thinking_on = (eng.parse_fmt == "qwen4") and (
                            bool(kw_tpl.get("enable_thinking")) or (resp_req.effort not in (None, "none", "minimal"))
                        )
                        rstream = rapi.Stream(resp_req, send_resp_sse, thinking=thinking_on, model_id=MODEL_ID)
                        if stream:
                            rstream.begin()

                    def send_parsed_events(events, sp=None, n_tok=0):
                        if not stream or resp_req is not None:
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
                                "n_tokens": n_tok,
                            }
                            if sp is not None and not used_sp and ev["kind"] in ("reasoning", "content"):
                                chunk["x_spans"] = sp
                                used_sp = True
                            send_chat_sse(chunk)

                    t0 = time.perf_counter()
                    t_first = None
                    gen_ids = []
                    real_gen_ids = []
                    origins = {"m": 0, "d": 0, "p": 0}
                    req_drafts = eng.active_drafts
                    draft_acc = 0
                    draft_steps = 0
                    rates = []
                    rate_pts = []
                    last_pub = 0.0
                    finish = "stop"
                    hit_stop = False
                    prompt_tps_report = None
                    gen_tps_report = None
                    last_resp_obj = None
                    spec_report = mlx_spec.SpecDecodeReport()
                    prefill_committed = False

                    def _on_prefill_progress(done, total):
                        eng.update_prefill_progress(done, total)
                        keepalive.maybe_send_keepalive()

                    def _on_prefill_done():
                        nonlocal prefill_committed
                        prefill_committed = True
                        eng.commit_session_cache(sess, prompt_ids, n_tokens=len(prompt_ids))

                    def _commit_partial_cache_on_disconnect():
                        if sess is None or sess.get("cache") is None:
                            return
                        cached_n = _cache_len(sess.get("cache"))
                        if cached_n <= 0:
                            return
                        if cached_n < len(prompt_ids) - 1:
                            # Disconnected mid-prefill: cache holds exact prefix prompt_ids[:cached_n]
                            eng.commit_session_cache(sess, prompt_ids[:cached_n], n_tokens=cached_n)
                            return
                        if spec_report.committed_gen_tokens:
                            committed_toks = list(prompt_ids) + list(spec_report.committed_gen_tokens)
                        else:
                            committed_toks = list(prompt_ids) + list(real_gen_ids)
                        if len(committed_toks) > cached_n + 1:
                            committed_toks = committed_toks[:cached_n + 1]
                        eng.commit_session_cache(sess, committed_toks, n_tokens=len(committed_toks))

                    keepalive.start()
                    try:
                        for piece, tok_id, from_draft, resp_obj in eng.generate_stream(
                            msgs,
                            prompt_str,
                            tail_ids,
                            images,
                            sess,
                            max_tokens,
                            temp,
                            top_p,
                            top_k,
                            min_p,
                            repeat_penalty,
                            on_prefill_progress=_on_prefill_progress,
                            on_prefill_done=_on_prefill_done,
                            should_abort=lambda: keepalive.client_closed,
                            spec_report=spec_report,
                        ):
                            now = time.perf_counter()
                            if t_first is None:
                                keepalive.stop()
                                t_first = now
                                if not prefill_committed:
                                    _on_prefill_done()
                            last_resp_obj = resp_obj
                            if tok_id is not None:
                                tok_int = int(tok_id)
                                gen_ids.append(tok_int)
                                real_gen_ids.append(tok_int)
                            else:
                                gen_ids.append(0)
                            if req_drafts > 0:
                                orig = "d" if from_draft else "m"
                                if from_draft:
                                    draft_acc += 1
                                else:
                                    draft_steps += 1
                            else:
                                orig = "p"
                            origins[orig] += 1
                            n_tok = len(gen_ids)

                            if piece:
                                if rstream is not None:
                                    rstream.piece(piece)
                                    if rstream.done:
                                        hit_stop = True
                                        finish = "stop"
                                        break
                                elif parser is not None:
                                    events = parser.feed(piece)
                                    sp = [[piece, orig, n_tok]] if want_spans else None
                                    send_parsed_events(events, sp=sp, n_tok=n_tok)
                                    if parser.stopped:
                                        hit_stop = True
                                        finish = "stop"
                                        break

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
                                avg = (n_tok - 1) / max(now - t_first, 1e-6) if n_tok > 1 else None
                                dr_live = None
                                if req_drafts > 0 and draft_steps > 0:
                                    prop = draft_steps * req_drafts
                                    dr_live = {
                                        "proposed": prop, "accepted": draft_acc, "passes": draft_steps,
                                        "accept_rate": draft_acc / max(prop, 1),
                                        "drafts_kept": draft_acc / max(prop, 1),
                                        "tokens_per_pass": n_tok / max(draft_steps, 1),
                                    }
                                eng.update_progress(n_tok, avg, rates, prefill_ms=(t_first - t0) * 1e3, drafting=dr_live)

                        if keepalive.client_closed:
                            keepalive.stop()
                            _commit_partial_cache_on_disconnect()
                            print(
                                f"MLX client disconnected during {endpoint} "
                                f"(prefill_committed={prefill_committed}, cached={_cache_len(sess.get('cache') if sess else None)}, gen_tokens={len(real_gen_ids)})",
                                file=sys.stderr,
                                flush=True,
                            )
                            return

                        if not hit_stop and len(gen_ids) >= max_tokens:
                            finish = "length"
                    except OSError:
                        keepalive.stop()
                        _commit_partial_cache_on_disconnect()
                        print(
                            f"MLX client disconnected during {endpoint} "
                            f"(prefill_committed={prefill_committed}, cached={_cache_len(sess.get('cache') if sess else None)}, gen_tokens={len(real_gen_ids)})",
                            file=sys.stderr,
                            flush=True,
                        )
                        return
                    except Exception as e:
                        keepalive.stop()
                        _commit_partial_cache_on_disconnect()
                        print(f"MLX generation error ({endpoint}): {e}", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
                        sys.stderr.flush()
                        if not stream:
                            return self._err(500, f"MLX generation error: {e}", "server_error")
                        try:
                            msg = f"MLX generation error: {e}"
                            if resp_req is not None:
                                if rstream is not None:
                                    rstream.send("error", code="server_error", message=msg, param=None)
                                else:
                                    send_resp_sse("error", {"type": "error", "code": "server_error", "message": msg, "param": None})
                            else:
                                send_chat_sse({"error": {"message": msg, "type": "server_error"}})
                                send_chat_sse(b"[DONE]")
                            keepalive.finish_chunked()
                        except OSError:
                            pass
                        return
                    finally:
                        keepalive.stop()

                    t2 = time.perf_counter()
                    if t_first is None:
                        t_first = t2
                    if last_resp_obj is not None:
                        prompt_tps_report = getattr(last_resp_obj, "prompt_tps", None)
                        gen_tps_report = getattr(last_resp_obj, "generation_tps", None)

                    n_out = len(gen_ids)
                    new_prompt = max(1, len(prompt_ids) - reused)
                    prompt_ms = max(0.0, (t_first - t0) * 1e3)
                    gen_ms = max(0.0, (t2 - t_first) * 1e3)
                    p_tps = float(prompt_tps_report) if prompt_tps_report else (new_prompt / max(t_first - t0, 1e-9))
                    g_tps = float(gen_tps_report) if gen_tps_report else (n_out / max(t2 - t_first, 1e-9))

                    drafting = None
                    if isinstance(last_resp_obj, mlx_spec.SpecDecodeReport):
                        drafting = last_resp_obj.to_drafting_dict(n_out)
                    elif req_drafts > 0 and draft_steps > 0:
                        prop = draft_steps * req_drafts
                        rate = draft_acc / max(prop, 1)
                        drafting = {
                            "proposed": prop, "accepted": draft_acc, "passes": draft_steps,
                            "accept_rate": rate, "drafts_kept": rate,
                            "tokens_per_pass": n_out / max(draft_steps, 1),
                        }

                    timings = {
                        "prompt_ms": prompt_ms,
                        "predicted_ms": gen_ms,
                        "prompt_per_second": p_tps,
                        "predicted_per_second": g_tps,
                        "mode": eng.mode,
                        "spec": req_drafts,
                        "drafting": drafting,
                        "sampling": {"temperature": temp, "top_p": top_p, "top_k": top_k, "min_p": min_p},
                    }
                    usage = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": n_out,
                        "total_tokens": len(prompt_ids) + n_out,
                        "prompt_tokens_details": {"cached_tokens": reused},
                    }

                    if parser is not None:
                        tail_events = parser.finish()
                        if stream and tail_events:
                            try:
                                send_parsed_events(tail_events, n_tok=n_out)
                            except OSError:
                                return
                        final_finish = parser.finish_reason(finish)
                    else:
                        final_finish = finish

                    full_tokens = (prompt_ids + real_gen_ids) if (sess and sess.get("cache") is not None) else None
                    eng.record(dict(
                        timings, t=time.time(), endpoint=endpoint,
                        prompt_tokens=len(prompt_ids), reused_tokens=reused, matched_tokens=reused,
                        prev_seq_tokens=reused, completion_tokens=n_out, finish=final_finish,
                        stream=stream, position=len(prompt_ids) + n_out, pass_hist={}, rates=rates,
                    ), sess=sess, full_tokens=full_tokens)

                    if resp_req is not None:
                        u = rapi.usage(len(prompt_ids), reused, n_out, 0)
                        done = finish == "stop" or rstream.done
                        status = "completed" if done else "incomplete"
                        incomplete = None if done else "max_output_tokens"
                        r_obj, reasoning, _ = rstream.finish(status, u, incomplete)
                        if stream:
                            try:
                                keepalive.finish_chunked()
                            except OSError:
                                return
                        else:
                            self._json(200, dict(r_obj, timings=timings),
                                       extra_headers={"X-Session-Id": sid} if sid else None)
                        if resp_req.store:
                            reply = {"role": "assistant", "content": rstream.raw_answer}
                            if reasoning:
                                reply["reasoning_content"] = reasoning
                            eng.resp_store.put(resp_req.id, r_obj, resp_req.messages + [reply])
                            if sid:
                                eng.resp_sessions[resp_req.id] = sid
                                if len(eng.resp_sessions) > 500:
                                    eng.resp_sessions.pop(next(iter(eng.resp_sessions)))
                    elif stream:
                        last_chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                            "usage": usage, "timings": timings,
                        }
                        if want_spans:
                            last_chunk["x_origins"] = origins
                        try:
                            send_chat_sse(last_chunk)
                            send_chat_sse(b"[DONE]")
                            keepalive.finish_chunked()
                        except OSError:
                            return
                    else:
                        self._json(200, {
                            "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "message": parser.openai_message(),
                                         "finish_reason": final_finish}],
                            "usage": usage, "timings": timings,
                        }, extra_headers={"X-Session-Id": sid} if sid else None)
            finally:
                with eng.state_lock:
                    eng._inflight = max(0, eng._inflight - 1)
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass

    return H


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="whizzfer Apple Silicon MLX server (OpenAI-compatible, local only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--model", default=None, help="Override mlx_model (HF repo ID or local path)")
    ap.add_argument("--draft-model", default=None, help="Override mlx_draft_model for speculative decoding")
    a = ap.parse_args()
    if a.model_id:
        MODEL_ID = a.model_id
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    if a.model:
        over["mlx_model"] = a.model
    if a.draft_model:
        over["mlx_draft_model"] = a.draft_model
    v = cfg.resolve(over, a.config)
    t0 = time.time()
    try:
        eng = MLXEngine(v, model_ref=a.model or v.get("mlx_model"), draft_ref=a.draft_model if a.draft_model is not None else v.get("mlx_draft_model"))
    except Exception as e:
        print("mlx error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    eng.loaded_s = time.time() - t0
    port = int(v["engine_port"])
    srv = Server((a.host, port), make_handler(eng, port, v))

    def _shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    kind = "mlx-vlm" if eng.is_vlm else "mlx-lm"
    print(f"whizzfer mlx ({kind}) serving on http://{a.host}:{port}/v1 (loaded in {eng.loaded_s:.1f} s; "
          f"model: {eng.model_ref}; draft: {eng.draft_ref or 'none'}; context {eng.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
