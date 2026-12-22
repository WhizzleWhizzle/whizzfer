"""Whizzfer Cluster native distributed MLX inference server (Rank 0 + Worker Ranks).

Unified entry point for:
  - Rank 0 (Primary): serves Whizzfer's full HTTP/SSE/telemetry contract (/health, /v1/models,
    /api/status, /api/settings, /api/stats, /api/mode, /api/sessions/evict,
    /v1/chat/completions, /v1/responses) and coordinates distributed collectives.
  - Rank k (--worker-rank k, k >= 1): headless worker process spawned by the Cluster
    worker daemon that participates in mlx.distributed collectives and per-rank KV parking.

Key guarantees:
  - Zero-SSH mlx.distributed init: ALWAYS passes explicit backend ("jaccl" or "ring") and
    strict=True (never backend="any", avoiding mlx#3442).
  - Bounded 10-second HTTP/mTLS RDMA exchange via WHIZZFER_RDMA_EXCHANGE_URL with clean
    fallback to ephemeral LAN MLX_JACCL_COORDINATOR.
  - Startup CPU sync barrier (stream=mx.cpu) to avoid Metal's 5 s GPU watchdog.
  - JSON-over-all_sum control & prompt broadcast on stream=mx.cpu (never pickle.loads).
  - Per-node wired/memory/cache limits applied BEFORE loading weights.
  - Per-rank DiskKVParker on every rank for SSD session KV parking & lockstep restore/evict.
  - Defensive integration with cluster.adapters & cluster.fastpaths (TP/PP sharding,
    distributed speculative decoding, DFlash-2, MTP, async chunked PP prefill, MoESlotPool).
  - Clean <3 s failover & SIGTERM teardown so zero RDMA Memory Regions leak.
"""
import argparse
import base64
import collections
import hashlib
import inspect
import json
import os
import signal
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import chat_parse as cparse  # noqa: E402
import responses_api as rapi  # noqa: E402
import settings as cfg  # noqa: E402
from cluster import memory as cl_mem  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

MODEL_ID = "mlx-cluster"
LIVE_KEYS = [
    "mlx_spec_mode",
    "mlx_num_draft_tokens",
    "mlx_ngram_draft_tokens",
    "mlx_kv_bits",
    "mlx_kv_group_size",
    "mlx_max_kv_size",
    "mlx_temp",
    "mlx_top_p",
    "mlx_top_k",
    "mlx_min_p",
    "mlx_repeat_penalty",
    "cluster_chunk_size",
    "cluster_spec_mode",
    "cluster_kv_park_ssd",
]
CLUSTER_MODES = {
    "auto": {"label": "Auto (best speculative)"},
    "draft": {"label": "Draft model (TP)"},
    "ngram": {"label": "Prompt lookup (n-gram)"},
    "dflash2": {"label": "DFlash-2"},
    "mtp": {"label": "MTP head"},
    "off": {"label": "Plain decoding"},
}


# ------------------------------------------------------------------ MLX & defensive sibling imports
def _import_adapters():
    try:
        from cluster import adapters
        return adapters
    except Exception:
        return None


def _import_fastpaths():
    try:
        from cluster import fastpaths
        return fastpaths
    except Exception:
        return None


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


def _filter_kwargs(fn, kwargs):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


# ------------------------------------------------------------------ Zero-SSH distributed init & JSON broadcast
def _build_ssl_context():
    ca = os.environ.get("WHIZZFER_TLS_CA") or os.environ.get("WHIZZFER_WORKER_CA_PATH") or ""
    cert = os.environ.get("WHIZZFER_TLS_CERT") or os.environ.get("WHIZZFER_WORKER_CERT_PATH") or ""
    key = os.environ.get("WHIZZFER_TLS_KEY") or os.environ.get("WHIZZFER_WORKER_KEY_PATH") or ""
    if ca and os.path.isfile(ca):
        ctx = ssl.create_default_context(cafile=ca)
        if cert and key and os.path.isfile(cert) and os.path.isfile(key):
            ctx.load_cert_chain(certfile=cert, keyfile=key)
        return ctx
    return None


def _make_rdma_all_gather_factory(exchange_url, job_id, timeout_s=10.0):
    """Build an all_gather_factory over HTTP/mTLS with a strict 10 s timeout."""
    ssl_ctx = _build_ssl_context()

    def _factory(rank, size):
        def _all_gather(payload_bytes):
            raw = bytes(payload_bytes)
            body = json.dumps({
                "job_id": str(job_id),
                "rank": int(rank),
                "size": int(size),
                "payload_b64": base64.b64encode(raw).decode("ascii"),
                "timeout_s": float(timeout_s),
            }).encode("utf-8")
            req = urllib.request.Request(
                exchange_url,
                data=body,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=float(timeout_s) + 1.0, context=ssl_ctx) as resp:
                resp_obj = json.loads(resp.read().decode("utf-8") or "{}")
            items = resp_obj.get("payloads_b64") or resp_obj.get("payloads") or []
            if len(items) != int(size):
                raise RuntimeError(f"RDMA exchange returned {len(items)} payloads, expected {size}")
            return [base64.b64decode(x) for x in items]

        return _all_gather

    return _factory


def _prepare_distributed_env(plan, rank, work_dir):
    """Populate MLX distributed env vars from the plan (ibv_devices / hostfile / coordinator)."""
    backend = str(plan.get("backend") or "solo").lower()
    world_size = int(plan.get("world_size") or 1)
    if backend == "solo" or world_size <= 1:
        return "solo"

    os.environ["MLX_RANK"] = str(int(rank))
    os.environ["MLX_WORLD_SIZE"] = str(world_size)
    os.makedirs(work_dir, exist_ok=True)

    if backend == "jaccl":
        if plan.get("ibv_devices") and not os.environ.get("MLX_IBV_DEVICES"):
            ibv_path = os.path.join(work_dir, f"ibv_devices_r{rank}.json")
            with open(ibv_path, "w", encoding="utf-8") as f:
                json.dump(plan["ibv_devices"], f)
            os.environ["MLX_IBV_DEVICES"] = ibv_path
        if plan.get("mlx_jaccl_ring"):
            os.environ["MLX_JACCL_RING"] = "1"
        else:
            os.environ.pop("MLX_JACCL_RING", None)
        if not os.environ.get("MLX_JACCL_COORDINATOR"):
            chost = plan.get("coordinator_host") or "127.0.0.1"
            cport = int(plan.get("coordinator_port") or 32320)
            os.environ["MLX_JACCL_COORDINATOR"] = f"{chost}:{cport}"
        return "jaccl"

    if backend == "ring":
        if plan.get("hostfile") and not os.environ.get("MLX_HOSTFILE"):
            hf_path = os.path.join(work_dir, f"hostfile_r{rank}.json")
            with open(hf_path, "w", encoding="utf-8") as f:
                json.dump(plan["hostfile"], f)
            os.environ["MLX_HOSTFILE"] = hf_path
        return "ring"

    raise ValueError(f"unsupported distributed backend {backend!r} (must be 'jaccl', 'ring', or 'solo')")


def init_distributed_group(plan, rank, deploy_id, work_dir):
    """Initialize mlx.distributed with explicit backend & strict=True, plus CPU sync barrier."""
    backend = _prepare_distributed_env(plan, rank, work_dir)
    world_size = int(plan.get("world_size") or 1)
    if backend == "solo" or world_size <= 1:
        return None, "solo"

    import mlx.core as mx

    # NEVER pass backend="any" (avoids mlx#3442 hang / wrong backend fallback)
    if backend not in ("jaccl", "ring"):
        raise ValueError(f"invalid explicit backend {backend!r}")

    init_kw = {"backend": backend, "strict": True}
    exchange_url = os.environ.get("WHIZZFER_RDMA_EXCHANGE_URL") or ""
    if backend == "jaccl" and exchange_url:
        factory = _make_rdma_all_gather_factory(exchange_url, job_id=deploy_id or "whizzfer", timeout_s=10.0)
        sig_kw = _filter_kwargs(mx.distributed.init, {"all_gather_factory": factory})
        if "all_gather_factory" in sig_kw:
            init_kw["all_gather_factory"] = factory

    group = mx.distributed.init(**init_kw)
    if group is None or group.size() != world_size:
        got = group.size() if group is not None else 0
        raise RuntimeError(f"mlx.distributed.init({backend}) returned world_size={got}, expected {world_size}")

    # Startup sync barrier strictly on mx.cpu to avoid Metal's 5-second GPU command buffer watchdog
    barrier = mx.distributed.all_sum(mx.array(1.0, dtype=mx.float32), group=group, stream=mx.cpu)
    mx.eval(barrier)
    return group, backend


def broadcast_json(group, payload_obj, rank):
    """Broadcast a JSON-serializable object from Rank 0 to all ranks via all_sum on mx.cpu.

    Strictly uses UTF-8 JSON (NEVER pickle.loads).
    """
    if group is None or group.size() <= 1:
        return payload_obj
    import mlx.core as mx

    if rank == 0:
        encoded = json.dumps(payload_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        len_arr = mx.array([len(encoded)], dtype=mx.int32)
    else:
        encoded = b""
        len_arr = mx.array([0], dtype=mx.int32)

    total_len = mx.distributed.all_sum(len_arr, group=group, stream=mx.cpu)
    mx.eval(total_len)
    n = int(total_len.item())
    if n <= 0:
        return None

    if rank == 0:
        buf = mx.array(list(encoded), dtype=mx.uint8)
    else:
        buf = mx.zeros((n,), dtype=mx.uint8)

    gathered = mx.distributed.all_sum(buf, group=group, stream=mx.cpu)
    mx.eval(gathered)
    raw = bytes(gathered.tolist())
    return json.loads(raw.decode("utf-8"))


def _notify_control_stop_ranks(control_url, deploy_id, timeout_s=1.5):
    """Best-effort fast notification to ClusterCoordinator to terminate remote worker ranks."""
    if not control_url or not deploy_id:
        return False
    url = control_url.rstrip("/") + "/api/cluster/internal/stop-ranks"
    try:
        data = json.dumps({"deploy_id": str(deploy_id)}).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=_build_ssl_context()) as resp:
            resp.read()
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ Model helpers (mirroring serve_mlx.py)
def _read_model_config(model_ref, hf_token=None):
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
    images, temp_files, out_msgs = [], [], []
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
                        ext = ".jpg" if ("jpeg" in hdr or "jpg" in hdr) else (".webp" if "webp" in hdr else ".png")
                        fd, tmp_p = tempfile.mkstemp(prefix="whizzfer_cl_", suffix=ext)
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


def _make_sampler(temp, top_p, top_k, min_p):
    try:
        from mlx_lm.sample_utils import make_sampler
        kw = _filter_kwargs(make_sampler, {
            "temp": float(temp), "top_p": float(top_p),
            "top_k": int(top_k), "min_p": float(min_p),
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
    return int(n_tokens) * 49152


def _lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _fallback_apply_sharding(model, group, mode, split=None):
    """Built-in TP/PP sharding fallback if cluster.adapters is unavailable."""
    inner = getattr(model, "model", model)
    if mode == "pp":
        if hasattr(inner, "pipeline"):
            sig = inspect.signature(inner.pipeline)
            if "split" in sig.parameters and split is not None:
                inner.pipeline(group, split=split)
            else:
                inner.pipeline(group)
            return {"mode": "pp", "split": split, "adapter": "native_fallback"}
        raise RuntimeError("model does not expose .pipeline() for PP sharding")
    if mode == "tp":
        if hasattr(inner, "shard"):
            inner.shard(group)
            return {"mode": "tp", "adapter": "native_fallback"}
        if hasattr(model, "shard"):
            model.shard(group)
            return {"mode": "tp", "adapter": "native_fallback"}
        raise RuntimeError("model does not expose .shard() for TP sharding")
    return {"mode": "solo", "adapter": "none"}


# ------------------------------------------------------------------ Distributed Cluster Engine
class ClusterMLXEngine:
    """Distributed MLX engine supporting Rank 0 HTTP serving and Worker Rank collective execution."""

    def __init__(self, values, plan, rank=0, deploy_id="mlx-cluster", control_url="",
                 model_ref=None, draft_ref=None, solo_fallback=False, work_dir=None):
        self.values = dict(values)
        self.plan = dict(plan or {})
        self.rank = int(rank)
        self.deploy_id = str(deploy_id or MODEL_ID)
        self.control_url = str(control_url or "").strip()
        self.solo_fallback = bool(solo_fallback)
        self.work_dir = work_dir or os.path.join(tempfile.gettempdir(), f"whizzfer_cluster_{self.deploy_id}")
        os.makedirs(self.work_dir, exist_ok=True)

        self.model_ref = (model_ref or values.get("mlx_model") or "").strip()
        if not self.model_ref:
            raise ValueError("mlx_model is required (set a Hugging Face repo ID or local MLX folder)")
        self.draft_ref = (
            draft_ref if draft_ref is not None
            else (values.get("cluster_draft_model") or values.get("mlx_draft_model") or "")
        ).strip()

        self.ctx = int(values.get("mlx_ctx") or 32768)
        self.num_draft_tokens = int(values.get("mlx_num_draft_tokens") or 3)
        self.kv_bits_raw = str(values.get("mlx_kv_bits") or "none").lower()
        self.kv_group_size = int(values.get("mlx_kv_group_size") or 64)
        self.max_kv_size = int(values.get("mlx_max_kv_size") or 0)
        self.temp = float(values.get("mlx_temp") if values.get("mlx_temp") is not None else 0.7)
        self.top_p = float(values.get("mlx_top_p") if values.get("mlx_top_p") is not None else 0.95)
        self.top_k = int(values.get("mlx_top_k") or 0)
        self.min_p = float(values.get("mlx_min_p") or 0.0)
        self.repeat_penalty = float(values.get("mlx_repeat_penalty") or 1.0)
        self.trust_remote_code = bool(values.get("mlx_trust_remote_code", False))

        self.memory_mode = str(self.plan.get("memory_mode") or values.get("cluster_memory_mode") or "peak_ram").lower()
        self.cluster_mode = str(self.plan.get("mode") or values.get("cluster_parallelism") or "solo").lower()
        self.chunk_size = int(values.get("cluster_chunk_size") or 512)
        self.spec_mode = str(values.get("cluster_spec_mode") or "auto").lower()
        self.kv_park_ssd = bool(values.get("cluster_kv_park_ssd", True))
        self.moe_spill_slots = int(values.get("cluster_moe_spill_slots") or 32)
        self.fast_synch = bool(self.plan.get("fast_synch", values.get("cluster_fast_synch", False)))

        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.started = time.time()
        self.loaded_s = 0.0
        self.active = None
        self.history = collections.deque(maxlen=200)
        self.totals = {
            "requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
            "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0,
        }
        self.sessions_map = collections.OrderedDict()
        self.max_sessions = 4
        self.current_sid = None
        self.resp_store = rapi.Store()
        self.resp_sessions = {}

        self.degraded = False
        self.degraded_reason = None
        self._shutdown_sent = False

        # 1. Apply per-node memory limits BEFORE loading model weights
        rank_info = self._rank_plan_info()
        ram_pct = float(rank_info.get("ram_pct") or 80.0)
        wired_override = None
        if rank_info.get("effective_ram_gb"):
            wired_override = int(float(rank_info["effective_ram_gb"]) * (1024 ** 3))
        self.memory_limits = cl_mem.apply_node_memory_limits(
            ram_pct=ram_pct,
            is_primary=(self.rank == 0),
            wired_override_bytes=wired_override,
        )

        # 2. Initialize per-rank DiskKVParker
        kv_dir = os.path.join(self.work_dir, "kv_cache")
        kv_max_bytes = int(rank_info.get("kv_park_bytes") or (4 * 1024 ** 3))
        if not self.kv_park_ssd:
            kv_max_bytes = 0
        self.kv_parker = cl_mem.DiskKVParker(kv_dir, max_bytes=kv_max_bytes, rank=self.rank)

        # 3. Initialize mlx.distributed group (explicit backend + strict=True + CPU sync barrier)
        self.group, self.dist_backend = init_distributed_group(
            self.plan, rank=self.rank, deploy_id=self.deploy_id, work_dir=self.work_dir
        )
        self.world_size = self.group.size() if self.group is not None else 1
        if self.world_size <= 1:
            self.cluster_mode = "solo"
            self.dist_backend = "solo"

        # 4. Load model & apply TP/PP sharding
        self.config_obj, has_pre, resolved_ref = _read_model_config(self.model_ref, hf_token=values.get("hf_token"))
        self.resolved_ref = resolved_ref
        self.parse_fmt = _detect_parse_fmt(self.config_obj, self.model_ref)
        wants_vlm = bool(
            (isinstance(self.config_obj.get("vision_config"), dict)
             or isinstance(self.config_obj.get("visual"), dict)
             or has_pre)
            and self.world_size == 1
        )
        self.is_vlm = False
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.draft_model = None
        self._mlx_lm = None
        self._mlx_vlm = None
        self.sharding_info = {"mode": "solo"}
        self.moe_pool = None
        self.dflash_runner = None
        self.mtp_runner = None

        tok_cfg = {"trust_remote_code": True} if self.trust_remote_code else {}
        if wants_vlm:
            try:
                import mlx_vlm
                self._mlx_vlm = mlx_vlm
                loaded = mlx_vlm.load(resolved_ref, **_filter_kwargs(mlx_vlm.load, {"trust_remote_code": self.trust_remote_code}))
                self.model, self.processor = loaded[0], loaded[1]
                self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
                self.is_vlm = True
            except Exception as e:
                print(f"mlx-vlm load skipped ({e}); falling back to mlx-lm text mode", flush=True)

        if not self.is_vlm:
            import mlx_lm
            import mlx.core as mx
            self._mlx_lm = mlx_lm
            load_kw = {}
            if tok_cfg:
                load_kw["tokenizer_config"] = tok_cfg
            # Use lazy=True when distributed sharding so we shard layers before evaluating weights
            if self.world_size > 1:
                load_kw["lazy"] = True
            load_kw = _filter_kwargs(mlx_lm.load, load_kw)
            loaded = mlx_lm.load(resolved_ref, **load_kw)
            self.model, self.tokenizer = loaded[0], loaded[1]

            if self.world_size > 1 and self.cluster_mode in ("tp", "pp"):
                adp = _import_adapters()
                split = self.plan.get("split") if self.cluster_mode == "pp" else None
                if adp is not None and hasattr(adp, "apply_cluster_sharding"):
                    self.sharding_info = adp.apply_cluster_sharding(
                        self.model, self.group, self.cluster_mode, split=split, config=self.config_obj
                    )
                else:
                    self.sharding_info = _fallback_apply_sharding(self.model, self.group, self.cluster_mode, split=split)
                # Materialize only this rank's sharded parameters
                mx.eval(self.model.parameters())
                # Post-load CPU barrier so all ranks finish weight loading cleanly before serving
                mx.eval(mx.distributed.all_sum(mx.array(1.0, dtype=mx.float32), group=self.group, stream=mx.cpu))

            # Optional draft model (loaded on Rank 0 for TP speculative decoding or solo)
            if self.draft_ref and (self.rank == 0 or self.world_size == 1):
                d_path = os.path.abspath(os.path.expanduser(self.draft_ref))
                d_ref = d_path if os.path.isdir(d_path) else self.draft_ref
                d_kw = _filter_kwargs(mlx_lm.load, {"tokenizer_config": tok_cfg} if tok_cfg else {})
                self.draft_model = mlx_lm.load(d_ref, **d_kw)[0]

            # Optional fastpaths (MoESlotPool, DFlash2Runner, MTPRunner)
            self._init_fastpaths()

        self._cache_mod = None
        if not self.is_vlm:
            try:
                from mlx_lm.models import cache as cache_mod
                self._cache_mod = cache_mod
            except Exception:
                self._cache_mod = None

    def _rank_plan_info(self):
        for r in (self.plan.get("ranks") or []):
            if int(r.get("rank", -1)) == self.rank:
                return r
        return {}

    def _init_fastpaths(self):
        fp = _import_fastpaths()
        if fp is None:
            return
        # MoE SSD cold-expert slot pool
        if self.memory_mode == "ssd_spill" and hasattr(fp, "MoESlotPool"):
            is_moe = bool((self.plan.get("model") or {}).get("is_moe"))
            if is_moe:
                try:
                    rank_info = self._rank_plan_info()
                    ssd_budget_gb = float(rank_info.get("ssd_budget_gb") or 0.0)
                    ram_pct_val = float(rank_info.get("ram_pct") or 70.0) / 100.0
                    cpu_threads = int(os.environ.get("WHIZZFER_CPU_THREADS") or 0) or 4
                    pool = fp.MoESlotPool(
                        max_slots=self.moe_spill_slots,
                        ssd_budget_bytes=int(ssd_budget_gb * (1024 ** 3)) if ssd_budget_gb > 0 else None,
                        ram_pct=ram_pct_val,
                        cpu_threads=cpu_threads,
                    )
                    pool.attach_to_switch_mlp(self.model, enable_lookahead=True)
                    self.moe_pool = pool
                except Exception as e:
                    print(f"[rank {self.rank}] MoESlotPool init skipped: {e}", flush=True)
        # DFlash-2 & MTP speculative runners (Rank 0 / TP)
        if self.rank == 0 and self.spec_mode != "off":
            mt = str((self.config_obj or {}).get("model_type") or "").lower()
            if self.spec_mode in ("auto", "dflash2") and "muse_glimmer" in mt and hasattr(fp, "DFlash2Runner"):
                try:
                    dflash_path = (self.values.get("cluster_dflash_draft_path") or self.draft_ref or "").strip()
                    if dflash_path:
                        expanded = os.path.abspath(os.path.expanduser(dflash_path))
                        if os.path.isdir(expanded):
                            runner = fp.DFlash2Runner(self.model, draft_path=expanded)
                            if runner.available:
                                self.dflash_runner = runner
                except Exception:
                    self.dflash_runner = None
            text_cfg = self.config_obj.get("text_config") if isinstance(self.config_obj.get("text_config"), dict) else self.config_obj
            has_mtp_cfg = bool(
                (self.config_obj or {}).get("num_nextn_predict_layers")
                or (text_cfg or {}).get("num_nextn_predict_layers")
                or (self.config_obj or {}).get("mtp_num_hidden_layers")
            )
            if self.spec_mode in ("auto", "mtp") and has_mtp_cfg and hasattr(fp, "MTPRunner"):
                try:
                    m_path = self.resolved_ref if os.path.isdir(str(self.resolved_ref)) else None
                    runner = fp.MTPRunner(self.model, config=self.config_obj, model_path=m_path)
                    if runner.available:
                        self.mtp_runner = runner
                except Exception:
                    self.mtp_runner = None

    @property
    def kv_bits(self):
        if self.kv_bits_raw in ("4", "8"):
            return int(self.kv_bits_raw)
        return None

    @property
    def active_drafts(self):
        if self.spec_mode == "off":
            return 0
        if self.dflash_runner is not None:
            return 15
        if self.mtp_runner is not None:
            return 3
        return self.num_draft_tokens if self.draft_model is not None else 0

    @property
    def mode(self):
        if self.degraded:
            return "degraded"
        return f"cluster-{self.cluster_mode}"

    def set_live(self, patch, broadcast=True):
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
                self.values["mlx_spec_mode"] = str(vals["mlx_spec_mode"]).lower()
                if "cluster_spec_mode" not in vals:
                    self.spec_mode = "off" if vals["mlx_spec_mode"] == "plain" else str(vals["mlx_spec_mode"]).lower()
            if "mlx_num_draft_tokens" in vals:
                self.num_draft_tokens = vals["mlx_num_draft_tokens"]
                self.values["mlx_num_draft_tokens"] = self.num_draft_tokens
            if "mlx_ngram_draft_tokens" in vals:
                self.values["mlx_ngram_draft_tokens"] = vals["mlx_ngram_draft_tokens"]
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
            if "cluster_chunk_size" in vals:
                self.chunk_size = vals["cluster_chunk_size"]
                self.values["cluster_chunk_size"] = self.chunk_size
            if "cluster_spec_mode" in vals:
                self.spec_mode = str(vals["cluster_spec_mode"]).lower()
                self.values["cluster_spec_mode"] = self.spec_mode
            if "cluster_kv_park_ssd" in vals:
                self.kv_park_ssd = bool(vals["cluster_kv_park_ssd"])
                self.values["cluster_kv_park_ssd"] = self.kv_park_ssd
                if not self.kv_park_ssd:
                    self.kv_parker.set_max_bytes(0)
                else:
                    kb = int(self._rank_plan_info().get("kv_park_bytes") or (4 * 1024 ** 3))
                    self.kv_parker.set_max_bytes(kb)
        if broadcast and self.rank == 0 and self.world_size > 1 and not self.degraded:
            with self.lock:
                self._safe_broadcast({"cmd": "live_settings", "patch": vals})

    def _handle_collective_failure(self, exc):
        """Clean <3 s failover: terminate dead remote ranks and mark cluster degraded."""
        msg = f"cluster collective failed: {exc}"
        print(f"[rank {self.rank}] {msg}", file=sys.stderr, flush=True)
        with self.state_lock:
            self.degraded = True
            self.degraded_reason = msg
        if self.rank == 0:
            _notify_control_stop_ranks(self.control_url, self.deploy_id, timeout_s=1.5)
            _mx_clear_cache()

    def _safe_broadcast(self, cmd_obj):
        if self.group is None or self.world_size <= 1 or self.degraded:
            return cmd_obj
        try:
            return broadcast_json(self.group, cmd_obj, self.rank)
        except Exception as e:
            self._handle_collective_failure(e)
            raise RuntimeError(f"cluster link lost during collective: {e}") from e

    def shutdown_cluster(self):
        """Graceful SIGTERM/SIGINT teardown: notify workers, stop remote ranks, free MLX caches."""
        if self._shutdown_sent:
            return
        self._shutdown_sent = True
        if self.rank == 0 and self.world_size > 1 and not self.degraded:
            # Try non-blocking lock acquire so shutdown finishes well under 3 s
            acquired = self.lock.acquire(timeout=1.0)
            try:
                if acquired:
                    try:
                        broadcast_json(self.group, {"cmd": "shutdown"}, 0)
                    except Exception:
                        pass
            finally:
                if acquired:
                    self.lock.release()
            _notify_control_stop_ranks(self.control_url, self.deploy_id, timeout_s=1.5)
        _mx_clear_cache()

    @contextmanager
    def run_guard(self):
        try:
            yield
        finally:
            with self.state_lock:
                self.active = None

    def render_prompt_tokens(self, msgs, tools=None, chat_template_kwargs=None):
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
            parts = [f"{m.get('role') or 'user'}: {m.get('content') or ''}" for m in msgs]
            parts.append("assistant:")
            prompt_str = "\n".join(parts)
        ids = list(tok.encode(prompt_str)) if hasattr(tok, "encode") else list(tok(prompt_str)["input_ids"])
        return prompt_str, ids

    def _new_prompt_cache(self):
        if self._cache_mod is None or not hasattr(self._cache_mod, "make_prompt_cache"):
            return None
        kw = {}
        if self.max_kv_size > 0:
            kw["max_kv_size"] = self.max_kv_size
        return self._cache_mod.make_prompt_cache(
            self.model, **_filter_kwargs(self._cache_mod.make_prompt_cache, kw)
        )

    def _park_evicted_session(self, old_sid, old_s):
        if not self.kv_park_ssd or old_s.get("cache") is None:
            return
        try:
            toks = list(old_s.get("tokens") or [])
            meta = {
                "tokens": len(toks),
                "token_ids": toks,
                "preview": old_s.get("preview") or "",
            }
            self.kv_parker.park(old_sid, old_s["cache"], metadata=meta, tokens=len(toks))
        except Exception:
            pass

    def prepare_session_cache(self, prompt_ids, req_sid=None, preview=""):
        """Prepare/trim session KV cache (restoring from DiskKVParker on SSD if parked)."""
        with self.state_lock:
            sess = None
            reused = 0
            restored_from_ssd = False

            if req_sid and req_sid in self.sessions_map:
                sess = self.sessions_map[req_sid]
                self.sessions_map.move_to_end(req_sid)
            elif req_sid and self.kv_park_ssd and self.kv_parker.has(req_sid):
                # Restore parked KV cache from SSD!
                loaded_cache, meta = self.kv_parker.load(req_sid)
                if loaded_cache is not None:
                    restored_from_ssd = True
                    sess = {
                        "id": req_sid,
                        "tokens": list(meta.get("token_ids") or []),
                        "cache": loaded_cache,
                        "cache_cfg": (self.kv_bits_raw, self.kv_group_size, self.max_kv_size),
                        "n_tokens": int(meta.get("tokens") or _cache_len(loaded_cache)),
                        "kv_bytes": _cache_bytes_estimate(loaded_cache, _cache_len(loaded_cache)),
                        "requests": 0,
                        "last_active": time.time(),
                        "decode_tps": None,
                        "prefill_tps": None,
                        "preview": preview or str(meta.get("preview") or ""),
                        "where": "gpu",
                    }
                    self.sessions_map[req_sid] = sess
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
                    "cache_cfg": (self.kv_bits_raw, self.kv_group_size, self.max_kv_size),
                    "n_tokens": 0,
                    "kv_bytes": 0,
                    "requests": 0,
                    "last_active": time.time(),
                    "decode_tps": None,
                    "prefill_tps": None,
                    "preview": preview,
                    "where": "gpu",
                }
                self.sessions_map[sid] = sess

            # Enforce RAM session cap — park evicted idle sessions to SSD on every rank!
            while len(self.sessions_map) > self.max_sessions:
                old_sid, old_s = self.sessions_map.popitem(last=False)
                self._park_evicted_session(old_sid, old_s)
                old_s["cache"] = None
                if self.current_sid == old_sid:
                    self.current_sid = None
                _mx_clear_cache()

            self.current_sid = sess["id"]
            if preview and not sess.get("preview"):
                sess["preview"] = preview

            cur_cache_cfg = (self.kv_bits_raw, self.kv_group_size, self.max_kv_size)
            if sess.get("cache_cfg") != cur_cache_cfg:
                sess["cache"] = self._new_prompt_cache() if not self.is_vlm else None
                sess["cache_cfg"] = cur_cache_cfg
                sess["tokens"] = []

            cached_toks = sess.get("tokens") or []
            cache = sess.get("cache")
            use_cache = (cache is not None and not self.is_vlm)
            if use_cache and cached_toks:
                cur_len = _cache_len(cache)
                lcp = min(_lcp_len(cached_toks, prompt_ids), cur_len, max(0, len(prompt_ids) - 1))
                if lcp > 0 and cur_len >= lcp:
                    drop = cur_len - lcp
                    if drop == 0:
                        reused = lcp
                    elif self._cache_mod is not None and hasattr(self._cache_mod, "can_trim_prompt_cache"):
                        if self._cache_mod.can_trim_prompt_cache(cache) and self._cache_mod.trim_prompt_cache(cache, drop) == drop:
                            reused = lcp
                        else:
                            sess["cache"] = self._new_prompt_cache()
                            sess["tokens"] = []
                    else:
                        sess["cache"] = self._new_prompt_cache()
                        sess["tokens"] = []
                elif cur_len > 0:
                    sess["cache"] = self._new_prompt_cache()
                    sess["tokens"] = []
            elif use_cache and not restored_from_ssd:
                if _cache_len(cache) > 0:
                    sess["cache"] = self._new_prompt_cache()
                sess["tokens"] = []

            tail_ids = prompt_ids[reused:] if reused > 0 else prompt_ids
            sess["_full_prompt_ids"] = list(prompt_ids)
            if self.draft_model is not None and not self.is_vlm and self._cache_mod is not None:
                d_cache = sess.get("draft_cache")
                d_reused = 0
                if d_cache is not None and cached_toks:
                    cur_dl = _cache_len(d_cache)
                    dlcp = min(_lcp_len(cached_toks, prompt_ids), cur_dl, max(0, len(prompt_ids) - 1))
                    if dlcp > 0 and cur_dl >= dlcp:
                        ddrop = cur_dl - dlcp
                        if ddrop == 0:
                            d_reused = dlcp
                        elif (
                            hasattr(self._cache_mod, "can_trim_prompt_cache")
                            and self._cache_mod.can_trim_prompt_cache(d_cache)
                            and self._cache_mod.trim_prompt_cache(d_cache, ddrop) == ddrop
                        ):
                            d_reused = dlcp
                        else:
                            d_cache = self._cache_mod.make_prompt_cache(self.draft_model)
                    elif cur_dl > 0:
                        d_cache = self._cache_mod.make_prompt_cache(self.draft_model)
                else:
                    d_cache = self._cache_mod.make_prompt_cache(self.draft_model)
                sess["draft_cache"] = d_cache
                sess["_draft_tail_ids"] = prompt_ids[d_reused:] if d_reused > 0 else prompt_ids
            else:
                sess["_draft_tail_ids"] = None
            return sess["id"], sess, reused, tail_ids

    def evict_sessions(self, sid=None, idle=False, broadcast=True):
        """Evict sessions from RAM + SSD across all ranks."""
        with self.lock:
            if broadcast and self.rank == 0 and self.world_size > 1 and not self.degraded:
                try:
                    self._safe_broadcast({"cmd": "evict", "session_id": sid, "idle": bool(idle)})
                except Exception:
                    pass
            with self.state_lock:
                evicted = []
                freed = 0
                if idle:
                    for k in list(self.sessions_map.keys()):
                        if k != self.current_sid:
                            s = self.sessions_map.pop(k)
                            freed += int(s.get("kv_bytes") or 0)
                            s["cache"] = None
                            evicted.append(k)
                    freed += self.kv_parker.evict_all()
                elif sid:
                    s = self.sessions_map.pop(sid, None)
                    if s is not None:
                        freed += int(s.get("kv_bytes") or 0)
                        s["cache"] = None
                        evicted.append(sid)
                        if self.current_sid == sid:
                            self.current_sid = None
                    ssd_freed = self.kv_parker.evict(sid)
                    if ssd_freed > 0:
                        freed += ssd_freed
                        if sid not in evicted:
                            evicted.append(sid)
                if evicted or freed:
                    _mx_clear_cache()
                return {"evicted": evicted, "freed_bytes": freed}

    def begin_request(self, endpoint, n_prompt, reused=0, sid=None):
        with self.state_lock:
            self.active = {
                "endpoint": endpoint, "phase": "prefill", "started": time.time(),
                "prompt_tokens": n_prompt, "reused_tokens": reused, "matched_tokens": reused,
                "prev_seq_tokens": 0, "prefill_ms": None, "completion_tokens": 0,
                "predicted_per_second": None, "tok_s": None, "rates": [],
                "pass_hist": {}, "drafting": None, "mode": self.mode, "spec": self.active_drafts,
                "session": sid,
            }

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
                sess["n_tokens"] = len(sess.get("tokens") or []) or (
                    int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                )
                sess["kv_bytes"] = _cache_bytes_estimate(sess.get("cache"), sess["n_tokens"])
                sess["requests"] = int(sess.get("requests") or 0) + 1
                sess["last_active"] = rec["t"]
                if rec.get("completion_tokens", 0) > 0 and rec.get("predicted_per_second"):
                    sess["decode_tps"] = rec["predicted_per_second"]
                if rec.get("prompt_tokens", 0) > rec.get("reused_tokens", 0) and rec.get("prompt_per_second"):
                    sess["prefill_tps"] = rec["prompt_per_second"]

    def _session_rows(self):
        out = []
        active_ids = set()
        for s in sorted(self.sessions_map.values(), key=lambda x: -(x.get("last_active") or 0)):
            active_ids.add(s["id"])
            gen = self.active is not None and self.active.get("session") == s["id"]
            out.append({
                "id": s["id"], "n_tokens": s["n_tokens"], "ctx": self.ctx,
                "kv_bytes": s["kv_bytes"], "where": "gpu",
                "state": "generating" if gen else "ready",
                "decode_tps": (self.active or {}).get("predicted_per_second") if gen else s["decode_tps"],
                "prefill_tps": s["prefill_tps"], "requests": s["requests"],
                "last_active": time.time() if gen else s["last_active"],
                "preview": s.get("preview") or "",
            })
        # Also include SSD-parked sessions from DiskKVParker
        for pe in self.kv_parker.stats().get("entries", []):
            if pe["session_id"] in active_ids:
                continue
            out.append({
                "id": pe["session_id"], "n_tokens": pe.get("tokens", 0), "ctx": self.ctx,
                "kv_bytes": pe.get("size_bytes", 0), "where": "ssd", "state": "parked",
                "decode_tps": None, "prefill_tps": None, "requests": 0,
                "last_active": pe.get("last_access"), "preview": "",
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
            degraded = self.degraded
            degraded_reason = self.degraded_reason
        has_draft = self.draft_model is not None or self.dflash_runner is not None or self.mtp_runner is not None
        kv_stats = self.kv_parker.stats()
        return {
            "engine": "degraded" if degraded else "ready",
            "model": MODEL_ID,
            "backend": "mlx-cluster",
            "mlx_model": self.model_ref,
            "mlx_draft_model": self.draft_ref,
            "ctx": self.ctx,
            "position": pos,
            "loaded_s": round(self.loaded_s, 2),
            "uptime_s": round(time.time() - self.started, 1),
            "mtp": has_draft,
            "can_switch": has_draft,
            "mode": self.mode,
            "modes": {k: m["label"] for k, m in CLUSTER_MODES.items()},
            "spec": self.active_drafts,
            "drafts": self.active_drafts,
            "mlx_active_mb": round(_mx_active_bytes() / (1024 * 1024), 1),
            "active": act,
            "last": last,
            "sessions": sessions,
            "totals": totals,
            "engine_features": {
                "mlx": True,
                "distributed": self.world_size > 1,
                "cluster": True,
                "vision": self.is_vlm,
                "draft_model": has_draft,
                "responses_api": True,
                "kv_cache": True,
                "ssd_kv_park": self.kv_park_ssd,
                "multi_session": True,
            },
            "cluster": {
                "deploy_id": self.deploy_id,
                "mode": self.cluster_mode,
                "backend": self.dist_backend,
                "transport": self.plan.get("transport") or ("local" if self.world_size == 1 else self.dist_backend),
                "world_size": self.world_size,
                "rank": self.rank,
                "split": self.plan.get("split"),
                "memory_mode": self.memory_mode,
                "fast_synch": self.fast_synch,
                "degraded": degraded,
                "degraded_reason": degraded_reason,
                "pooled_ram_gb": self.plan.get("pooled_ram_gb"),
                "pooled_ssd_gb": self.plan.get("pooled_ssd_gb"),
                "memory_limits": self.memory_limits,
                "sharding": self.sharding_info,
                "ranks": self.plan.get("ranks") or [],
                "kv_park": kv_stats,
                "moe_spill_active": self.moe_pool is not None,
            },
        }

    def stats_dict(self):
        with self.state_lock:
            has_draft = self.draft_model is not None or self.dflash_runner is not None or self.mtp_runner is not None
            return {
                "model": MODEL_ID,
                "backend": "mlx-cluster",
                "mode": self.mode,
                "modes": {k: m["label"] for k, m in CLUSTER_MODES.items()},
                "can_switch": True,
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
                    "distributed": self.world_size > 1,
                    "cluster": True,
                    "vision": self.is_vlm,
                    "draft_model": has_draft,
                    "ngram_lookup": True,
                    "responses_api": True,
                    "kv_cache": True,
                    "ssd_kv_park": self.kv_park_ssd,
                    "multi_session": True,
                },
                "cluster": {
                    "mode": self.cluster_mode,
                    "backend": self.dist_backend,
                    "transport": self.plan.get("transport") or ("local" if self.world_size == 1 else self.dist_backend),
                    "world_size": self.world_size,
                    "split": self.plan.get("split"),
                    "memory_mode": self.memory_mode,
                    "degraded": self.degraded,
                    "kv_park": self.kv_parker.stats(),
                },
            }

    def _decode_token_stream(self, token_iter, stop_on_eos=True):
        """Consume (tok_id, logprobs, from_draft) tuples and yield streaming text chunks."""
        tok = self.tokenizer
        eos_ids = set()
        if tok is not None:
            raw_eos = getattr(tok, "eos_token_ids", None)
            if raw_eos is not None:
                try:
                    eos_ids.update(int(x) for x in raw_eos)
                except TypeError:
                    eos_ids.add(int(raw_eos))
            single_eos = getattr(tok, "eos_token_id", None)
            if single_eos is not None:
                eos_ids.add(int(single_eos))

        detok = getattr(tok, "detokenizer", None) if tok is not None else None
        use_detok = detok is not None and hasattr(detok, "reset") and hasattr(detok, "add_token")
        if use_detok:
            detok.reset()

        seen_eos = False
        for item in token_iter:
            tok_id, _lp, from_draft = item
            tid = int(tok_id)
            if tid in eos_ids:
                if stop_on_eos:
                    break
                seen_eos = True
                continue
            if seen_eos:
                continue
            if use_detok:
                detok.add_token(tid)
                piece = detok.last_segment
            elif tok is not None and hasattr(tok, "decode"):
                piece = tok.decode([tid])
            else:
                piece = ""
            yield piece, tid, bool(from_draft), None

        if use_detok and hasattr(detok, "finalize"):
            detok.finalize()
            if detok.last_segment:
                yield detok.last_segment, None, False, None

    def _run_generation_core(self, prompt_str, tail_ids, sess, max_tokens, temp, top_p, top_k, min_p,
                             repeat_penalty, images=None, msgs=None, seed=None, use_spec=False):
        """Run distributed or local generation, yielding (piece, token_id, from_draft, resp_obj)."""
        if seed is not None:
            try:
                import mlx.core as mx
                mx.random.seed(int(seed) & 0xFFFFFFFF)
            except Exception:
                pass

        if self.is_vlm:
            mlx_vlm = self._mlx_vlm
            vlm_prompt = prompt_str
            if images:
                try:
                    from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply
                    vlm_prompt = vlm_apply(self.processor, self.config_obj, msgs, num_images=len(images))
                except Exception:
                    pass
            kw = _filter_kwargs(mlx_vlm.stream_generate, {
                "max_tokens": max_tokens, "temperature": temp, "temp": temp, "top_p": top_p,
                "repetition_penalty": repeat_penalty if abs(repeat_penalty - 1.0) > 1e-6 else None,
            })
            kw = {k: v for k, v in kw.items() if v is not None}
            for resp in mlx_vlm.stream_generate(self.model, self.processor, vlm_prompt, image=images or None, **kw):
                yield getattr(resp, "text", str(resp)), getattr(resp, "token", None), False, resp
            return

        fp = _import_fastpaths()
        cache = sess.get("cache") if sess else None
        sampler = _make_sampler(temp, top_p, top_k, min_p)
        logits_procs = _make_logits_processors(repeat_penalty)

        # Fastpath 1: Async chunked prefill for Pipeline Parallel on long prompts
        if (
            self.cluster_mode == "pp"
            and self.world_size > 1
            and fp is not None
            and hasattr(fp, "async_chunked_prefill_pp")
            and cache is not None
            and len(tail_ids) > max(64, self.chunk_size)
        ):
            try:
                import mlx.core as mx
                # Prefill all but the last token into cache in async pipeline chunks
                fp.async_chunked_prefill_pp(
                    self.model,
                    mx.array(tail_ids[:-1], dtype=mx.int32),
                    cache,
                    self.group,
                    chunk_size=self.chunk_size,
                )
                tail_ids = tail_ids[-1:]
            except Exception as e:
                print(f"[rank {self.rank}] async_chunked_prefill_pp fallback: {e}", flush=True)

        # Fastpath 2: Distributed speculative decoding in TP mode with draft model on Primary
        if (
            use_spec
            and self.cluster_mode == "tp"
            and self.world_size > 1
            and self.spec_mode in ("auto", "draft")
            and self.num_draft_tokens > 0
            and fp is not None
            and hasattr(fp, "distributed_speculative_generate")
        ):
            try:
                import mlx.core as mx
                spec_kw = _filter_kwargs(fp.distributed_speculative_generate, {
                    "prompt": mx.array(tail_ids, dtype=mx.int32),
                    "model": self.model,
                    "draft_model": self.draft_model,
                    "group": self.group,
                    "max_tokens": max_tokens,
                    "num_draft_tokens": self.num_draft_tokens,
                    "sampler": sampler,
                    "logits_processors": logits_procs,
                    "prompt_cache": cache,
                })
                yield from self._decode_token_stream(
                    fp.distributed_speculative_generate(**spec_kw),
                    stop_on_eos=(self.world_size == 1),
                )
                return
            except Exception as e:
                print(f"[rank {self.rank}] distributed_speculative_generate fallback: {e}", flush=True)

        # Fastpath 3: DFlash-2 or MTP native runners
        if self.dflash_runner is not None and self.spec_mode in ("auto", "dflash2") and hasattr(self.dflash_runner, "generate"):
            try:
                import mlx.core as mx
                yield from self._decode_token_stream(
                    self.dflash_runner.generate(
                        mx.array(tail_ids, dtype=mx.int32),
                        max_tokens=max_tokens,
                        sampler=sampler,
                        logits_processors=logits_procs,
                        prompt_cache=cache,
                    ),
                    stop_on_eos=True,
                )
                return
            except Exception as e:
                print(f"[rank {self.rank}] DFlash2Runner fallback: {e}", flush=True)
        if self.mtp_runner is not None and self.spec_mode in ("auto", "mtp") and hasattr(self.mtp_runner, "generate"):
            try:
                import mlx.core as mx
                yield from self._decode_token_stream(
                    self.mtp_runner.generate(
                        mx.array(tail_ids, dtype=mx.int32),
                        max_tokens=max_tokens,
                        sampler=sampler,
                        logits_processors=logits_procs,
                        prompt_cache=cache,
                    ),
                    stop_on_eos=True,
                )
                return
            except Exception as e:
                print(f"[rank {self.rank}] MTPRunner fallback: {e}", flush=True)

        # Standard mlx_lm.stream_generate or dual-cache spec / n-gram across solo/TP/PP
        mlx_lm = self._mlx_lm
        ngram_k = int(self.values.get("mlx_ngram_draft_tokens") if self.values.get("mlx_ngram_draft_tokens") is not None else 6)
        use_solo_spec = (
            self.world_size == 1
            and self.spec_mode not in ("off", "plain")
            and (
                (self.draft_model is not None and self.num_draft_tokens > 0 and self.spec_mode in ("auto", "draft", "spec", "hybrid"))
                or (ngram_k > 0 and self.spec_mode in ("auto", "ngram", "hybrid"))
            )
        )
        if use_solo_spec:
            try:
                import mlx_spec as _mlx_spec
                spec_mode = "ngram" if self.spec_mode == "ngram" else ("spec" if self.spec_mode == "draft" else "auto")
                full_ids = (sess.get("_full_prompt_ids") if sess else None) or tail_ids
                if self.draft_model is not None and sess is not None and sess.get("draft_cache") is None:
                    sess["draft_cache"] = self._cache_mod.make_prompt_cache(self.draft_model) if self._cache_mod else None
                rep = _mlx_spec.SpecDecodeReport()
                gen = _mlx_spec.speculative_generate_tokens(
                    self.model,
                    self.tokenizer,
                    full_ids,
                    tail_ids=tail_ids,
                    prompt_cache=cache,
                    draft_model=self.draft_model if spec_mode in ("auto", "spec") else None,
                    draft_cache=sess.get("draft_cache") if (sess and spec_mode in ("auto", "spec")) else None,
                    draft_tail_ids=sess.get("_draft_tail_ids") if (sess and spec_mode in ("auto", "spec")) else None,
                    mode=spec_mode,
                    num_draft_tokens=self.num_draft_tokens,
                    ngram_draft_tokens=ngram_k,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_procs,
                    temp=temp,
                    kv_bits=self.kv_bits,
                    kv_group_size=self.kv_group_size,
                    seed=seed,
                    report=rep,
                )
                detok = getattr(self.tokenizer, "detokenizer", None)
                use_detok = detok is not None and hasattr(detok, "reset") and hasattr(detok, "add_token")
                if use_detok:
                    detok.reset()
                for tid, from_draft, _src in gen:
                    if use_detok:
                        detok.add_token(tid)
                        piece = detok.last_segment
                    elif hasattr(self.tokenizer, "decode"):
                        piece = self.tokenizer.decode([tid])
                    else:
                        piece = ""
                    yield piece, tid, from_draft, rep
                if use_detok and hasattr(detok, "finalize"):
                    detok.finalize()
                    if detok.last_segment:
                        yield detok.last_segment, None, False, rep
                return
            except Exception as e:
                print(f"[rank {self.rank}] solo mlx_spec fallback: {e}", flush=True)

        kw = {
            "max_tokens": max_tokens,
            "sampler": sampler,
            "logits_processors": logits_procs,
            "prompt_cache": cache,
            "kv_bits": self.kv_bits,
            "kv_group_size": self.kv_group_size if self.kv_bits is not None else None,
            "max_kv_size": self.max_kv_size if self.max_kv_size > 0 else None,
        }
        kw = {k: v for k, v in kw.items() if v is not None}
        kw = _filter_kwargs(mlx_lm.stream_generate, kw)
        prompt_arg = tail_ids if (cache is not None) else prompt_str
        for resp in mlx_lm.stream_generate(self.model, self.tokenizer, prompt=prompt_arg, **kw):
            yield getattr(resp, "text", ""), getattr(resp, "token", None), bool(getattr(resp, "from_draft", False)), resp

    def generate_stream(self, msgs, prompt_str, prompt_ids, tail_ids, reused, sid, images, sess,
                        max_tokens, temp, top_p, top_k, min_p, repeat_penalty, seed=None):
        """Rank 0 entry point: broadcasts generate command to workers, then runs lockstep generation."""
        if self.degraded:
            raise RuntimeError(self.degraded_reason or "cluster is in degraded state")
        use_spec = bool(
            self.cluster_mode == "tp"
            and self.world_size > 1
            and self.draft_model is not None
            and self.spec_mode in ("auto", "draft")
            and self.num_draft_tokens > 0
        )
        if self.rank == 0 and self.world_size > 1:
            cmd = {
                "cmd": "generate",
                "session_id": sid,
                "prompt_ids": list(prompt_ids),
                "reused": int(reused),
                "max_tokens": int(max_tokens),
                "temp": float(temp),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "min_p": float(min_p),
                "repeat_penalty": float(repeat_penalty),
                "seed": seed,
                "use_spec": use_spec,
            }
            self._safe_broadcast(cmd)
        try:
            yield from self._run_generation_core(
                prompt_str, tail_ids, sess, max_tokens, temp, top_p, top_k, min_p,
                repeat_penalty, images=images, msgs=msgs, seed=seed, use_spec=use_spec,
            )
        except Exception as e:
            if self.world_size > 1:
                self._handle_collective_failure(e)
            raise

    def worker_loop(self):
        """Headless event loop for Worker Ranks (rank >= 1)."""
        print(f"[rank {self.rank}/{self.world_size}] worker ready ({self.cluster_mode} / {self.dist_backend})", flush=True)
        while True:
            try:
                cmd = broadcast_json(self.group, None, self.rank)
            except Exception as e:
                print(f"[rank {self.rank}] collective disconnected: {e}", file=sys.stderr, flush=True)
                break
            if not isinstance(cmd, dict):
                continue
            action = cmd.get("cmd")
            if action == "shutdown":
                print(f"[rank {self.rank}] received shutdown broadcast", flush=True)
                break
            if action == "heartbeat":
                continue
            if action == "live_settings":
                try:
                    self.set_live(cmd.get("patch") or {}, broadcast=False)
                except Exception:
                    pass
                continue
            if action == "evict":
                self.evict_sessions(sid=cmd.get("session_id"), idle=bool(cmd.get("idle")), broadcast=False)
                continue
            if action == "generate":
                prompt_ids = list(cmd.get("prompt_ids") or [])
                sid = cmd.get("session_id")
                _, sess, _, tail_ids = self.prepare_session_cache(prompt_ids, req_sid=sid)
                gen_ids = []
                try:
                    for _, tok_id, _, _ in self._run_generation_core(
                        prompt_str="",
                        tail_ids=tail_ids,
                        sess=sess,
                        max_tokens=int(cmd.get("max_tokens") or 1),
                        temp=float(cmd.get("temp") or 0.0),
                        top_p=float(cmd.get("top_p") or 1.0),
                        top_k=int(cmd.get("top_k") or 0),
                        min_p=float(cmd.get("min_p") or 0.0),
                        repeat_penalty=float(cmd.get("repeat_penalty") or 1.0),
                        seed=cmd.get("seed"),
                        use_spec=bool(cmd.get("use_spec", False)),
                    ):
                        if tok_id is not None:
                            gen_ids.append(int(tok_id))
                    if sess is not None and sess.get("cache") is not None:
                        sess["tokens"] = prompt_ids + gen_ids
                        sess["n_tokens"] = len(sess["tokens"])
                        sess["kv_bytes"] = _cache_bytes_estimate(sess["cache"], sess["n_tokens"])
                        sess["last_active"] = time.time()
                except Exception as e:
                    print(f"[rank {self.rank}] worker generate error: {e}", file=sys.stderr, flush=True)
                    break
        _mx_clear_cache()


# ------------------------------------------------------------------ HTTP Server on Rank 0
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

        def _err(self, code, msg, typ="invalid_request_error", **extra):
            payload = {"error": {"message": msg, "type": typ}}
            payload.update(extra)
            self._json(code, payload)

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
                if eng.degraded:
                    return self._json(503, {"status": "degraded", "model": MODEL_ID, "backend": "mlx-cluster",
                                            "reason": eng.degraded_reason})
                return self._json(200, {"status": "ok", "model": MODEL_ID, "backend": "mlx-cluster",
                                        "world_size": eng.world_size, "mode": eng.cluster_mode})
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
                        if m not in CLUSTER_MODES:
                            return self._err(400, f"unknown mode {m!r}")
                        eng.set_live({"cluster_spec_mode": m})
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
            if eng.degraded:
                return self._err(
                    503, eng.degraded_reason or "cluster degraded: a secondary node disconnected",
                    "service_unavailable", cluster_degraded=True,
                )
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
                return self._err(400, "images were sent, but this distributed MLX model is text-only")

            kw_tpl = dict(body.get("chat_template_kwargs") or {})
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
            seed = body.get("seed")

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

            try:
                with eng.lock, eng.run_guard():
                    sid, sess, reused, tail_ids = eng.prepare_session_cache(prompt_ids, req_sid=req_sid, preview=preview)
                    eng.begin_request(endpoint, len(prompt_ids), reused=reused, sid=sid)

                    def send_chunk(data_bytes):
                        self.wfile.write(f"{len(data_bytes):x}\r\n".encode() + data_bytes + b"\r\n")
                        self.wfile.flush()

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

                    try:
                        for piece, tok_id, from_draft, resp_obj in eng.generate_stream(
                            msgs, prompt_str, prompt_ids, tail_ids, reused, sid, images, sess,
                            max_tokens, temp, top_p, top_k, min_p, repeat_penalty, seed=seed,
                        ):
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            last_resp_obj = resp_obj
                            gen_ids.append(int(tok_id) if tok_id is not None else 0)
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

                        if not hit_stop and len(gen_ids) >= max_tokens:
                            finish = "length"
                    except OSError:
                        return
                    except Exception as e:
                        code = 503 if eng.degraded else 500
                        typ = "service_unavailable" if eng.degraded else "server_error"
                        if not stream:
                            return self._err(code, f"MLX cluster generation error: {e}", typ, cluster_degraded=eng.degraded)
                        try:
                            send_chat_sse({"error": {"message": f"MLX cluster generation error: {e}", "type": typ}})
                            send_chat_sse(b"[DONE]")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                        return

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
                    if req_drafts > 0 and draft_steps > 0:
                        prop = draft_steps * req_drafts
                        rate = draft_acc / max(prop, 1)
                        drafting = {
                            "proposed": prop, "accepted": draft_acc, "passes": draft_steps,
                            "accept_rate": rate, "drafts_kept": rate,
                            "tokens_per_pass": n_out / max(draft_steps, 1),
                        }

                    timings = {
                        "prompt_ms": prompt_ms, "predicted_ms": gen_ms,
                        "prompt_per_second": p_tps, "predicted_per_second": g_tps,
                        "mode": eng.mode, "spec": req_drafts, "drafting": drafting,
                        "sampling": {"temperature": temp, "top_p": top_p, "top_k": top_k, "min_p": min_p},
                    }
                    usage = {
                        "prompt_tokens": len(prompt_ids), "completion_tokens": n_out,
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

                    full_tokens = (prompt_ids + [t for t in gen_ids if t is not None]) if (sess and sess.get("cache") is not None) else None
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
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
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
                        }, extra_headers={"X-Session-Id": sid} if sid else None)
            finally:
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass

    return H


def _load_plan_arg(raw_plan, values, world_size_override=None, backend_override=None,
                   parallelism_override=None, memory_mode_override=None):
    plan = {}
    if raw_plan:
        if os.path.isfile(raw_plan):
            with open(raw_plan, "r", encoding="utf-8") as f:
                plan = json.load(f)
        else:
            plan = json.loads(raw_plan)
    if world_size_override is not None:
        plan["world_size"] = int(world_size_override)
    if backend_override:
        plan["backend"] = str(backend_override).lower()
    if parallelism_override:
        plan["mode"] = str(parallelism_override).lower()
    if memory_mode_override:
        plan["memory_mode"] = str(memory_mode_override).lower()
    plan.setdefault("world_size", 1)
    plan.setdefault("backend", "solo" if int(plan["world_size"]) <= 1 else "ring")
    plan.setdefault("mode", "solo" if int(plan["world_size"]) <= 1 else values.get("cluster_parallelism", "pp"))
    plan.setdefault("memory_mode", values.get("cluster_memory_mode", "peak_ram"))
    return plan


def main():
    global MODEL_ID
    ap = argparse.ArgumentParser(description="whizzfer native distributed MLX cluster server (Rank 0 + Workers)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings-file", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--model", default=None, help="Override mlx_model (HF repo ID or local path)")
    ap.add_argument("--draft-model", default=None, help="Override cluster_draft_model / mlx_draft_model")
    ap.add_argument("--cluster-plan", default=None, help="Path to plan JSON file or inline JSON")
    ap.add_argument("--control-url", default="", help="Control plane URL for rank lifecycle callbacks")
    ap.add_argument("--deploy-id", default=None, help="Deployment identifier")
    ap.add_argument("--worker-rank", type=int, default=0, help="0 = Primary HTTP server; >=1 = headless worker")
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--backend", default=None, choices=["solo", "jaccl", "ring"])
    ap.add_argument("--parallelism", default=None, choices=["auto", "tp", "pp", "solo"])
    ap.add_argument("--memory-mode", default=None, choices=["peak_ram", "ssd_spill"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--solo-fallback", action="store_true")
    a = ap.parse_args()

    if a.model_id:
        MODEL_ID = a.model_id
    deploy_id = a.deploy_id or MODEL_ID
    over = {}
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    if a.port:
        over["engine_port"] = a.port
    if a.model:
        over["mlx_model"] = a.model
    if a.draft_model:
        over["cluster_draft_model"] = a.draft_model
    if a.memory_mode:
        over["cluster_memory_mode"] = a.memory_mode
    if a.parallelism:
        over["cluster_parallelism"] = a.parallelism
    v = cfg.resolve(over, a.config)

    plan = _load_plan_arg(
        a.cluster_plan, v,
        world_size_override=a.world_size,
        backend_override=a.backend,
        parallelism_override=a.parallelism,
        memory_mode_override=a.memory_mode,
    )

    t0 = time.time()
    try:
        eng = ClusterMLXEngine(
            v, plan=plan, rank=a.worker_rank, deploy_id=deploy_id,
            control_url=a.control_url,
            model_ref=a.model or v.get("mlx_model"),
            draft_ref=a.draft_model if a.draft_model is not None else (v.get("cluster_draft_model") or v.get("mlx_draft_model")),
            solo_fallback=a.solo_fallback,
            work_dir=a.work_dir,
        )
    except Exception as e:
        print(f"mlx-cluster error (rank {a.worker_rank}): {e}", file=sys.stderr, flush=True)
        if a.worker_rank == 0:
            _notify_control_stop_ranks(a.control_url, deploy_id, timeout_s=1.5)
        sys.exit(3)

    eng.loaded_s = time.time() - t0
    if a.worker_rank > 0:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
        print(f"mlx-cluster worker rank {a.worker_rank} loaded in {eng.loaded_s:.2f} s", flush=True)
        eng.worker_loop()
        return

    port = int(v["engine_port"])
    srv = Server((a.host, port), make_handler(eng, port, v))

    def _shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"loaded in {eng.loaded_s:.2f} s", flush=True)
    print(
        f"whizzfer mlx-cluster serving on http://{a.host}:{port}/v1 "
        f"(mode={eng.cluster_mode}, backend={eng.dist_backend}, world_size={eng.world_size}, "
        f"memory_mode={eng.memory_mode}, model={eng.model_ref}, ctx={eng.ctx})",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        eng.shutdown_cluster()


if __name__ == "__main__":
    main()
