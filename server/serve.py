"""OpenAI-compatible server for the whizzfer engine (single stream; greedy, or exact sampling per request).

python serve.py [--config whizzfer.json] [--set key=value ...] [--port 8092] [--mode confidence|draft1|draft2|off]
Settings (paths, context, drafting, memory options, ...) come from server/settings.py: its defaults, then the config
file, then --set / the older flags below. `python server/settings.py --markdown` lists them all.

Endpoints (local only):
  GET  /health, GET /v1/models, POST /v1/chat/completions (stream or not; messages may hold images as OpenAI
       image_url parts with base64 data URLs when the vision encoder is loaded: setting mmproj)
  POST /v1/responses     the OpenAI Responses API on the same model (responses_api.py); GET /v1/responses/ID
  GET  /api/status      engine state, current drafting, last request
  GET  /api/settings    every setting's current value ({"values": ..., "live": [keys that change while running]})
  POST /api/settings    {"drafts": k, "p_draft": p, "p_verify": v} or {"mode": name}: change drafting while running
  POST /api/mode        the same (older name)
  GET  /api/stats       the last requests (speed, drafting, prompt reuse) and totals
Every drafting setting gives the same tokens (verified drafts); only the speed differs. Requests may set temperature,
top_p, top_k and seed (defaults: the settings of the same names; temperature 0 = greedy). Sampled tokens are exact
samples of the model's distribution, the same with and without drafting; the seed makes a reply repeatable.
The engine keeps the state of the previous request and reuses it when the new prompt extends the whole previous
sequence (the recurrent state cannot be rolled back yet).
"""
import argparse, collections, ctypes, hashlib, json, os, re, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_http  # noqa: E402
import batch_scheduler as bsched  # noqa: E402
import settings as cfg  # noqa: E402
import chat_parse as cparse  # noqa: E402
import vision_prep  # noqa: E402
import responses_api as rapi  # noqa: E402
from httpguard import local_request_ok, read_body  # noqa: E402

MODEL_ID = "qwen4-35b-a3b"
JSON_TAIL = 16  # JSON mode: tokens the model may still write after its object closes (see json_stop)
EOS = {248046, 248044}  # <|im_end|>, <|endoftext|>
IMAGE_PAD = 248056       # <|image_pad|>: the chat template writes one per image; each becomes rows * cols of them
IMAGE_MIN_TOKENS = 64    # transformers' Qwen3-VL processor: at least 65,536 pixels (256 x 256)


class Img:
    """an image of a prompt: its pixels (resized to whole 32-pixel cells) and, once known, its token run"""
    def __init__(self, rgb, rows, cols):
        self.rgb, self.rows, self.cols = rgb, rows, cols
        self.digest = vision_prep.digest(rgb, rows, cols)
        self.start = -1  # index of its first token in the prompt

    @property
    def n(self):
        return self.rows * self.cols

    def key(self):
        return (self.start, self.rows, self.cols, self.digest)
LIVE_KEYS = [s.key for s in cfg.SETTINGS if s.apply == cfg.LIVE]


class Model:
    def __init__(self, v):
        """v: resolved settings (server/settings.py)"""
        for k, val in cfg.engine_env(v).items():  # the engine reads these with getenv: set before it loads
            os.environ[k] = val
        dll = cfg.abspath(v["engine_dll"])
        if not os.path.exists(dll):
            raise RuntimeError(f"engine DLL not found: {dll} (build it with build.bat, or set engine_dll)")
        for k in ("model", "ngram"):
            p = cfg.abspath(v[k])
            if not p or not os.path.exists(p):
                raise RuntimeError(f"{cfg.BY_KEY[k].label} not found: {p or '(not set)'} (set '{k}' in whizzfer.json "
                                   f"or on the UI's Setup page)")
        self.lib = L = ctypes.CDLL(dll)
        L.mdl_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.mdl_reset.argtypes = [ctypes.c_void_p]
        L.mdl_launch.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.mdl_wait.argtypes = [ctypes.c_void_p]
        L.mdl_spec_begin.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.mdl_spec_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        L.mdl_spec_accept_rate.restype = ctypes.c_double
        L.mdl_spec_accept_rate.argtypes = [ctypes.c_void_p]
        self.has_samp = hasattr(L, "mdl_sample_set")  # sampling (API 6)
        if self.has_samp:
            L.mdl_sample_set.restype = ctypes.c_int
            L.mdl_sample_set.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64]
        self.sampling = (0.0, 1.0, 0, 0)  # temperature, top_p, top_k, seed now set in the engine
        self.has_v3 = hasattr(L, "mdl_spec_set")    # switch drafting while running
        self.has_v4 = hasattr(L, "mdl_create4")     # int8 cache, fp16 pooled keys, prefill chunk size
        self.has_ckpt = hasattr(L, "mdl_ckpt_save")  # prefix-cache rollback checkpoints (API 9)
        self.has_sess = hasattr(L, "mdl_sess_save")  # multi-session KV/state store (API 10)
        if self.has_v3:
            L.mdl_spec_set.restype = ctypes.c_int
            L.mdl_spec_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
            L.mdl_spec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        if self.has_ckpt:
            L.mdl_ckpt_save.restype = ctypes.c_int
            L.mdl_ckpt_save.argtypes = [ctypes.c_void_p]
            L.mdl_ckpt_restore.restype = ctypes.c_int
            L.mdl_ckpt_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.mdl_ckpt_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.mdl_ckpt_clear.argtypes = [ctypes.c_void_p]
        if self.has_sess:
            L.mdl_sess_save.restype = ctypes.c_int
            L.mdl_sess_save.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.mdl_sess_load.restype = ctypes.c_int
            L.mdl_sess_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.mdl_sess_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.mdl_sess_clear.argtypes = [ctypes.c_void_p]
            L.mdl_sess_bytes.restype = ctypes.c_longlong
            L.mdl_sess_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
        drafts = v["drafts"] if v["mtp"] else 0
        # with the MTP head loaded the engine always has drafting set up (at least 1 draft); "no drafting" is then
        # plain decoding in this server, switchable back on without a reload
        spec_k = max(drafts, 1) if v["mtp"] else 0
        pd, pv = (v["p_draft"], v["p_verify"]) if drafts else (0.0, 0.0)
        trunk, engram = cfg.abspath(v["model"]).encode(), cfg.abspath(v["ngram"]).encode()
        hot = cfg.abspath(v["hot_list"]).encode() if v["hot_list"] else b""
        common = [trunk, engram, v["ctx"], v["split"], 1 if v["graphs"] else 0, spec_k, v["draft_vocab"]]
        self.has_kv = hasattr(L, "mdl_create_kv")  # every setting by name (DLLs built after 2026-12-06)
        if self.has_kv:
            L.mdl_create_kv.restype = ctypes.c_void_p
            L.mdl_create_kv.argtypes = [ctypes.c_char_p]
            L.mdl_last_error.restype = ctypes.c_char_p
            kv = {"model": trunk.decode(), "ngram": engram.decode(), "ctx": v["ctx"], "split": v["split"],
                  "graphs": int(v["graphs"]), "gpu0": v["gpu0"], "gpu1": v["gpu1"], "prefill_chunk": v["prefill_chunk"],
                  "mtp": int(spec_k > 0), "draft_vocab": v["draft_vocab"], "p_draft": pd, "p_verify": pv,
                  "spec_cond": int(v["spec_cond"]), "dedup": int(v["dedup"]), "hot_list": hot.decode(),
                  "hot_mb": v["hot_mb"], "kv8": int(v["kv8"]), "pool16": int(v["pool16"])}
            if spec_k:
                kv["spec_k"] = spec_k
            if spec_k and v["draft_ids"] and hasattr(L, "mdl_version"):  # engines before API 7 lack the key
                L.mdl_version.restype = ctypes.c_int
                if L.mdl_version() >= 7:
                    kv["draft_ids"] = cfg.abspath(v["draft_ids"])
            if hasattr(L, "mdl_version"):
                L.mdl_version.restype = ctypes.c_int
                if L.mdl_version() >= 11:
                    kv["max_slots"] = max(1, min(64, int(v.get("max_slots", 1))))
            if v.get("mmproj"):
                mp = cfg.abspath(v["mmproj"])
                if not os.path.exists(mp):
                    raise RuntimeError(f"{cfg.BY_KEY['mmproj'].label} not found: {mp} (set 'mmproj' or leave it empty)")
                if not hasattr(L, "mdl_prefill_mm"):
                    raise RuntimeError("this engine DLL has no vision support (rebuild it with build.bat)")
                kv["mmproj"] = mp
            self.h = L.mdl_create_kv("".join(f"{k}={val}\n" for k, val in kv.items()).encode())
            if not self.h:
                err_msg = (L.mdl_last_error() or b"the engine failed to load").decode("utf-8", "replace")
                if "mmproj" in kv and "vision:" in err_msg and "GPU memory" in err_msg:
                    print(f"[vision] {err_msg} -- retrying text-only without vision encoder", file=sys.stderr, flush=True)
                    kv.pop("mmproj", None)
                    v = dict(v, mmproj="")
                    self.h = L.mdl_create_kv("".join(f"{k}={val}\n" for k, val in kv.items()).encode())
                    if not self.h:
                        raise RuntimeError((L.mdl_last_error() or b"the engine failed to load").decode("utf-8", "replace"))
                else:
                    raise RuntimeError(err_msg)
        elif v["gpu0"] != 0 or v["gpu1"] != 1 or not v["spec_cond"]:
            raise RuntimeError("choosing the GPUs or turning off conditional draft skipping needs a newer engine "
                               "build (rebuild with build.bat)")
        elif self.has_v4:
            L.mdl_create4.restype = ctypes.c_void_p
            L.mdl_create4.argtypes = [ctypes.c_char_p, ctypes.c_char_p] + [ctypes.c_int] * 5 + \
                [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            self.h = L.mdl_create4(*common, pd, pv, int(v["dedup"]), hot, v["hot_mb"],
                                   (1 if v["kv8"] else 0) | (2 if v["pool16"] else 0), v["prefill_chunk"])
        else:
            if v["kv8"] or v["pool16"] or v["prefill_chunk"] != 1024:
                raise RuntimeError("this engine DLL has no int8 cache / fp16 pooled keys / prefill chunk size "
                                   "(rebuild it with build.bat)")
            L.mdl_create3.restype = ctypes.c_void_p
            L.mdl_create3.argtypes = [ctypes.c_char_p, ctypes.c_char_p] + [ctypes.c_int] * 5 + \
                [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            self.h = L.mdl_create3(*common, pd, pv, int(v["dedup"]), hot, v["hot_mb"])
        if not self.h:
            raise RuntimeError("the engine failed to load (see the messages above)")
        self.vision = False  # images accepted (vision encoder loaded)
        if hasattr(L, "mdl_prefill_mm"):
            L.mdl_vision_cell.restype = ctypes.c_int
            L.mdl_vision_cell.argtypes = [ctypes.c_void_p]
            L.mdl_encode_image.restype = ctypes.c_int
            L.mdl_encode_image.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            L.mdl_prefill_mm.restype = ctypes.c_int
            L.mdl_prefill_mm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            self.vision = L.mdl_vision_cell(self.h) == vision_prep.CELL
        self.n_embd = 2048
        self.emb_cache = collections.OrderedDict()  # image digest -> embeddings (ctypes floats), most recent last
        self.emb_cache_bytes = 0
        self.v = dict(v)          # settings it was loaded with (drafting values updated when switched)
        self.v["drafts"] = drafts
        self.spec = drafts        # drafts a step now (0: plain decoding)
        self.mtp = spec_k > 0     # MTP head loaded: drafting can be switched on and off while running
        self.p_draft, self.p_verify = pd, pv
        self.mode = cfg.mode_of(self.v)
        self.last = None          # timings of the last request
        self.spec_buf = (ctypes.c_int * 8)()
        self.ctx = v["ctx"]
        self.seq = []             # tokens fed so far
        self.seq_images = []      # Img.key() of the images among them (their tokens are all IMAGE_PAD)
        self.ckpts = []           # [(ckpt_id, pos, pinned)] along self.seq, ascending by pos
        self.ckpt_pending = {}    # ckpt_id -> greedy next token at that prompt boundary (for instant exact retry)
        self.max_ckpts = 16       # ~1 GiB host RAM budget (16 x ~64 MiB recurrent-state checkpoints)
        self.ckpt_stride = 2048   # periodic checkpoint interval during long prefills
        self.inflight = False     # a launched step not yet waited for
        self.pending = None       # greedy prediction after self.seq
        self.lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.history = collections.deque(maxlen=500)
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
                       "prompt_s": 0.0, "gen_s": 0.0}
        self.session_pass_hist = {}  # tokens per verify pass (str "1".."8") -> count across the whole session
        self.session_draft = {"passes": 0, "verified": 0, "rows": 0, "accepted": 0}
        self.active = None           # live state of the currently running request (any endpoint), or None
        self.started = time.time()
        self.loaded_s = None
        try:
            _gb = float(os.environ.get("WHIZZFER_SESSION_CACHE_GB") or v.get("session_cache_gb") or 10)
        except (TypeError, ValueError):
            _gb = 10.0
        self.session_budget_bytes = max(0, int(_gb * (1024 ** 3)))
        self.prefix_budget_bytes = min(1 << 30, self.session_budget_bytes // 4)
        self.prefix_cache = {}       # sha1(prefix_ids) -> {"slot", "seq", "bytes", "last_used"}
        self.sess_table = {}         # session id -> dict (resident on GPU + parked in RAM)
        self.resident_id = None      # session id currently resident on GPU, or None
        self.resp_sessions = {}      # Responses API response_id -> session id
        self.max_slots = int(L.mdl_max_slots(self.h)) if hasattr(L, "mdl_max_slots") else 1
        self.adapter = None
        self.scheduler = None
        if self.max_slots > 1 and hasattr(L, "mdl_decode_batch"):
            self.adapter = bsched.Qwen4BatchAdapter(
                self.lib, self.h, max_ctx=self.ctx, eos_ids=EOS, lock=self.lock, spec_enabled=bool(self.spec)
            )
            self.scheduler = bsched.ContinuousBatchScheduler(
                self.adapter, pf_chunk=int(v.get("prefill_chunk", 512)), max_batch=self.max_slots
            )
            self.scheduler.start()

    def _live_kv_bytes(self):
        if not self.seq:
            return 0
        if self.has_sess:
            return int(self.lib.mdl_sess_bytes(self.h, 0))
        n = len(self.seq)
        per_tok = 24192 - (9626 if self.v.get("kv8") else 0) - (666 if self.v.get("pool16") else 0)
        return per_tok * n + (67403776 if self.mtp else 0)

    def _sync_resident_locked(self):
        """sync resident session's seq & live size into sess_table; call with self.lock held"""
        rid = self.resident_id
        if not rid:
            return
        with self.stats_lock:
            s = self.sess_table.get(rid)
            if not s:
                self.resident_id = None
                return
            if not self.seq:
                self.sess_table.pop(rid, None)
                self.resident_id = None
                return
            s["seq"] = list(self.seq)
            s["seq_images"] = list(self.seq_images)
            s["n_tokens"] = len(self.seq)
            s["kv_bytes"] = self._live_kv_bytes()
            s["where"] = "gpu"

    def _park_resident_locked(self, exclude_id=None):
        """save the current GPU session to host RAM and enforce LRU cache budget; call with self.lock held"""
        rid = self.resident_id
        if not rid or rid not in self.sess_table:
            self.resident_id = None
            return
        if not self.seq or not self.has_sess:
            with self.stats_lock:
                self.sess_table.pop(rid, None)
                self.resident_id = None
            return
        cur = self.sess_table[rid]
        t0 = time.perf_counter()
        slot = int(self.lib.mdl_sess_save(self.h, cur.get("slot") or 0))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if slot <= 0:
            print(f"[session] park failed for {rid}; dropping", file=sys.stderr, flush=True)
            with self.stats_lock:
                self.sess_table.pop(rid, None)
                self.resident_id = None
            return
        kv_b = int(self.lib.mdl_sess_bytes(self.h, slot))
        # Mirror C++ Engine::sess_save's 3-checkpoint preservation (earliest + 2 most recent <= pos)
        valid_ck = sorted((c for c in self.ckpts if c[1] <= len(self.seq)), key=lambda x: x[1])
        kept_ck = valid_ck if len(valid_ck) <= 3 else [valid_ck[0], valid_ck[-2], valid_ck[-1]]
        with self.stats_lock:
            cur["slot"] = slot
            cur["seq"] = list(self.seq)
            cur["seq_images"] = list(self.seq_images)
            cur["ckpts"] = list(kept_ck)
            cur["n_tokens"] = len(self.seq)
            cur["kv_bytes"] = kv_b
            cur["where"] = "ram"
            self.resident_id = None
        print(f"[session] parked {rid} ({len(self.seq)} tok, {kv_b / (1024 * 1024):.1f} MiB) in {dt_ms:.1f} ms",
              file=sys.stderr, flush=True)
        self._enforce_budget_locked(exclude_id=exclude_id)

    def _enforce_budget_locked(self, exclude_id=None):
        """evict LRU parked sessions until parked RAM fits within session_budget_bytes; call with self.lock held"""
        while True:
            with self.stats_lock:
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
                self.lib.mdl_sess_drop(self.h, vslot)
            print(f"[session] budget-evicted {vid} ({vbytes / (1024 * 1024):.1f} MiB)", file=sys.stderr, flush=True)

    def evict_sessions(self, sid=None, idle=False):
        """evict one session (by id) or all parked sessions (idle=True); waits for any active request"""
        with self.lock:
            if self.inflight:
                self.wait()
            evicted = []
            freed = 0
            if idle:
                with self.stats_lock:
                    targets = [s for s in self.sess_table.values() if s["where"] == "ram"]
                for s in targets:
                    if self.has_sess and s.get("slot"):
                        self.lib.mdl_sess_drop(self.h, s["slot"])
                    with self.stats_lock:
                        self.sess_table.pop(s["id"], None)
                    evicted.append(s["id"])
                    freed += int(s.get("kv_bytes") or 0)
                return {"evicted": evicted, "freed_bytes": freed}
            if sid:
                with self.stats_lock:
                    s = self.sess_table.get(sid)
                if not s:
                    return {"evicted": [], "freed_bytes": 0}
                freed = int(s.get("kv_bytes") or 0)
                if s["where"] == "ram":
                    if self.has_sess and s.get("slot"):
                        self.lib.mdl_sess_drop(self.h, s["slot"])
                    with self.stats_lock:
                        self.sess_table.pop(sid, None)
                    return {"evicted": [sid], "freed_bytes": freed}
                # resident on GPU and idle (we hold self.lock)
                if self.has_sess and s.get("slot"):
                    self.lib.mdl_sess_drop(self.h, s["slot"])
                self.lib.mdl_reset(self.h)
                if self.has_ckpt:
                    self.lib.mdl_ckpt_clear(self.h)
                self.seq = []
                self.seq_images = []
                self.ckpts = []
                with self.stats_lock:
                    self.sess_table.pop(sid, None)
                    if self.resident_id == sid:
                        self.resident_id = None
                return {"evicted": [sid], "freed_bytes": freed}
            return {"evicted": [], "freed_bytes": 0}

    def sessions(self):
        """all cached conversations (resident on GPU + parked in RAM); call with self.stats_lock held"""
        act = self.active
        out = []
        for s in self.sess_table.values():
            is_gpu = (s["id"] == self.resident_id and s["where"] == "gpu")
            n = len(self.seq) if is_gpu else int(s.get("n_tokens") or len(s.get("seq") or ()))
            if n <= 0 and not (is_gpu and act):
                continue
            kv_b = int(s.get("kv_bytes") or 0)
            if is_gpu and n > 0 and kv_b <= 0:
                per_tok = 26752 - (9626 if self.v.get("kv8") else 0) - (666 if self.v.get("pool16") else 0)
                kv_b = per_tok * n + (67403776 if self.mtp else 0)
            out.append({
                "id": s["id"],
                "n_tokens": n,
                "ctx": self.ctx,
                "kv_bytes": kv_b,
                "where": "gpu" if is_gpu else "ram",
                "state": ("generating" if act else "ready") if is_gpu else "parked",
                "decode_tps": ((act or {}).get("predicted_per_second") if is_gpu else None) or s.get("decode_tps"),
                "prefill_tps": s.get("prefill_tps"),
                "requests": int(s.get("requests") or 0),
                "last_active": time.time() if (is_gpu and act) else s.get("last_active"),
                "preview": s.get("preview") or "",
            })
        out.sort(key=lambda x: (0 if x["where"] == "gpu" else 1, -(x.get("last_active") or 0)))
        return out

    def _new_session_id(self, prompt):
        base = "s_" + hashlib.sha1(",".join(map(str, prompt[:256])).encode()).hexdigest()[:10]
        if base not in self.sess_table:
            return base
        return base[:9] + uuid.uuid4().hex[:3]

    def feed(self, toks):
        arr = (ctypes.c_int * len(toks))(*toks)
        r = self.lib.mdl_feed(self.h, arr, len(toks))
        if r < 0:
            raise RuntimeError("engine error")
        self.seq.extend(toks)
        self.pending = r
        return r

    def launch(self, tok):
        if self.lib.mdl_launch(self.h, tok) < 0:
            raise RuntimeError("engine error")
        self.seq.append(tok)
        self.inflight = True

    def wait(self):
        self.inflight = False
        r = self.lib.mdl_wait(self.h)
        if r < 0:
            raise RuntimeError("engine error")
        self.pending = r
        return r

    def set_sampling(self, temperature, top_p, top_k, seed):
        """for the next request (call with self.lock held); temperature 0 = greedy"""
        if self.inflight:
            self.wait()
        want = (temperature, top_p, top_k, seed) if temperature > 0 else (0.0, 1.0, 0, 0)
        if want == self.sampling:
            return
        if temperature > 0 and not self.has_samp:
            raise ValueError("this engine DLL decodes greedily only (rebuild it with build.bat to sample)")
        if self.has_samp and self.lib.mdl_sample_set(self.h, *want) != 0:
            err = self.lib.mdl_last_error() if self.has_kv else b""
            raise ValueError((err or b"the engine refused the sampling settings").decode("utf-8", "replace"))
        self.sampling = want

    def spec_begin(self, nxt):
        self.lib.mdl_spec_begin(self.h, nxt)

    def set_drafting(self, drafts, p_draft=0.0, p_verify=0.0):
        """switch drafting while running (call with self.lock held); drafts 0 = plain decoding"""
        if drafts and not self.mtp:
            raise ValueError("loaded without the MTP head: reload with 'Load the MTP draft head' on to draft")
        if drafts and not self.has_v3:
            raise ValueError("this engine DLL cannot switch drafting while running")
        if drafts and self.lib.mdl_spec_set(self.h, drafts, p_draft, p_verify) != 0:
            raise ValueError("the engine refused the drafting settings")
        self.spec, self.p_draft, self.p_verify = drafts, p_draft, p_verify
        if self.adapter is not None:
            self.adapter._spec_enabled = bool(drafts)
        self.v.update(drafts=drafts, p_draft=p_draft, p_verify=p_verify)
        self.mode = cfg.mode_of(self.v)

    def spec_stats_raw(self):
        """since the last spec_begin: (passes, verified, rows, accepted), or None"""
        if not self.has_v3:
            return None
        st = (ctypes.c_double * 4)()
        self.lib.mdl_spec_stats(self.h, st)
        passes, verified, rows, accepted = int(st[0]), int(st[1]), int(st[2]), int(st[3])
        return (passes, verified, rows, accepted) if passes > 0 else None

    @staticmethod
    def _drafting_summary(raw, pass_hist=None):
        """format drafting summary from (passes, verified, rows, accepted), falling back to pass_hist"""
        if raw and raw[0] > 0:
            passes, verified, rows, accepted = raw
            drafted = verified - passes
            return {"passes": passes, "tokens_per_pass": (accepted + passes) / passes,
                    "drafts_per_pass": drafted / passes, "draft_rows_per_pass": rows / passes,
                    "drafts_kept": accepted / drafted if drafted > 0 else None}
        if pass_hist:
            passes = sum(pass_hist.values())
            if passes > 0:
                toks = sum(int(k) * v for k, v in pass_hist.items())
                return {"passes": passes, "tokens_per_pass": toks / passes,
                        "drafts_per_pass": None, "draft_rows_per_pass": None, "drafts_kept": None}
        return None

    def spec_stats(self):
        """since the last spec_begin: passes, tokens per pass, drafts verified per pass, draft rows per pass, kept"""
        return self._drafting_summary(self.spec_stats_raw())

    def begin_request(self, endpoint, prompt_tokens):
        with self.stats_lock:
            self.active = {"endpoint": endpoint, "phase": "prefill", "started": time.time(),
                           "prompt_tokens": prompt_tokens, "reused_tokens": 0, "matched_tokens": 0,
                           "prev_seq_tokens": len(self.seq), "prompt_ms": None, "completion_tokens": 0,
                           "predicted_per_second": None, "rates": [], "pass_hist": {},
                           "drafting": None, "raw_spec": None, "mode": self.mode or "custom", "spec": self.spec}

    def update_prefill(self, reused, matched, prev_n, prompt_ms):
        with self.stats_lock:
            if self.active is not None:
                self.active.update(phase="generating", reused_tokens=reused, matched_tokens=matched,
                                   prev_seq_tokens=prev_n, prompt_ms=prompt_ms)

    def update_progress(self, completion_tokens, tps, rates, pass_hist, raw_spec=None):
        with self.stats_lock:
            if self.active is not None:
                self.active["completion_tokens"] = completion_tokens
                self.active["predicted_per_second"] = tps
                self.active["rates"] = list(rates)
                self.active["pass_hist"] = dict(pass_hist)
                self.active["drafting"] = self._drafting_summary(raw_spec, pass_hist)
                self.active["raw_spec"] = raw_spec

    def end_request(self):
        if self.resident_id and self.seq:
            self._sync_resident_locked()
        with self.stats_lock:
            self.active = None

    class _RunGuard:
        def __init__(self, m):
            self.m = m

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.m.end_request()

    def run_guard(self):
        return self._RunGuard(self)

    def _session_snapshot(self):
        """must be called with self.stats_lock held"""
        sd = self.session_draft
        raw = (sd["passes"], sd["verified"], sd["rows"], sd["accepted"]) if sd["passes"] > 0 else None
        drafting = self._drafting_summary(raw, self.session_pass_hist)
        recent_tps = [round(r["predicted_per_second"], 1) for r in list(self.history)[-80:]
                      if r.get("completion_tokens", 0) > 0 and r.get("predicted_per_second")]
        return {"totals": dict(self.totals), "pass_hist": dict(self.session_pass_hist),
                "drafting": drafting, "raw_spec": raw, "recent_tps": recent_tps}

    def status(self):
        with self.stats_lock:
            last = self.last
            active = (dict(self.active, rates=list(self.active["rates"]), pass_hist=dict(self.active["pass_hist"]))
                      if self.active is not None else None)
            session = self._session_snapshot()
            sessions = self.sessions()
        return {"loaded": True, "mode": self.mode, "spec": self.spec, "drafts": self.spec, "p_draft": self.p_draft,
                "p_verify": self.p_verify, "ctx": self.ctx, "max_slots": self.max_slots,
                "mtp": self.mtp, "can_switch": self.mtp and self.has_v3,
                "position": len(self.seq), "checkpoints": len(self.ckpts),
                "modes": {k: m["label"] for k, m in cfg.DRAFT_MODES.items()},
                "batch": self.scheduler.stats() if self.scheduler is not None else None,
                "last": last, "active": active, "session": session, "loaded_s": self.loaded_s,
                "uptime_s": time.time() - self.started, "sessions": sessions,
                "engine_features": {"switch_drafting": self.has_v3, "long_context_options": self.has_v4,
                                    "vision": self.vision, "prefix_rollback": self.has_ckpt,
                                    "multi_session": self.has_sess,
                                    "continuous_batching": self.scheduler is not None,
                                    "responses_api": True}}

    def record(self, rec, raw_spec=None):
        live_b = self._live_kv_bytes()
        with self.stats_lock:
            self.last = rec
            self.history.append(rec)
            s = self.sess_table.get(self.resident_id) if self.resident_id else None
            if s is not None:
                s["seq"] = list(self.seq)
                s["seq_images"] = list(self.seq_images)
                s["n_tokens"] = len(self.seq)
                s["kv_bytes"] = live_b
                s["where"] = "gpu"
                s["requests"] = int(s.get("requests") or 0) + 1
                s["last_active"] = rec["t"]
                if rec.get("completion_tokens", 0) > 0 and rec.get("predicted_per_second"):
                    s["decode_tps"] = rec["predicted_per_second"]
                if rec.get("prompt_tokens", 0) > rec.get("reused_tokens", 0) and rec.get("prompt_per_second"):
                    s["prefill_tps"] = rec["prompt_per_second"]
            t = self.totals
            t["requests"] += 1
            t["prompt_tokens"] += rec["prompt_tokens"]
            t["reused_tokens"] += rec["reused_tokens"]
            t["completion_tokens"] += rec["completion_tokens"]
            t["prompt_s"] += rec["prompt_ms"] / 1e3
            t["gen_s"] += rec["predicted_ms"] / 1e3
            for k, v in (rec.get("pass_hist") or {}).items():
                self.session_pass_hist[k] = self.session_pass_hist.get(k, 0) + v
            if raw_spec and raw_spec[0] > 0:
                sd = self.session_draft
                sd["passes"] += raw_spec[0]
                sd["verified"] += raw_spec[1]
                sd["rows"] += raw_spec[2]
                sd["accepted"] += raw_spec[3]

    def stats(self, n=200):
        with self.stats_lock:
            reqs = list(self.history)[-n:]
            session = self._session_snapshot()
            active = (dict(self.active, rates=list(self.active["rates"]), pass_hist=dict(self.active["pass_hist"]))
                      if self.active is not None else None)
        return {"requests": reqs, "totals": session["totals"], "pass_hist": session["pass_hist"],
                "drafting": session["drafting"], "active": active, "position": len(self.seq),
                "ctx": self.ctx, "max_slots": self.max_slots,
                "batch": self.scheduler.stats() if self.scheduler is not None else None,
                "uptime_s": time.time() - self.started, "loaded_s": self.loaded_s}

    def spec_step(self, nxt):
        """feeds nxt (+ the engine's drafts); returns the new tokens, the last of which is pending (not fed)"""
        n = self.lib.mdl_spec_step(self.h, self.spec_buf)
        if n < 1:
            raise RuntimeError("engine error")
        new = list(self.spec_buf[:n])
        self.seq.append(nxt)
        self.seq.extend(new[:-1])
        self.pending = new[-1]
        return new

    def prefill(self, toks):
        arr = (ctypes.c_int * len(toks))(*toks)
        r = self.lib.mdl_prefill(self.h, arr, len(toks))
        if r < 0:
            raise RuntimeError("engine error")
        self.seq.extend(toks)
        self.pending = r
        return r

    def encode(self, im):
        """the image's embeddings (ctypes floats, rows * cols x 2048), from the cache or the vision encoder"""
        e = self.emb_cache.get(im.digest)
        if e is not None:
            self.emb_cache.move_to_end(im.digest)
            return e
        e = (ctypes.c_float * (im.n * self.n_embd))()
        if self.lib.mdl_encode_image(self.h, im.rgb, im.rows * vision_prep.CELL, im.cols * vision_prep.CELL, e) != 0:
            raise RuntimeError("vision encoder: " + (self.lib.mdl_last_error() or b"failed").decode("utf-8", "replace"))
        self.emb_cache[im.digest] = e
        self.emb_cache_bytes += ctypes.sizeof(e)
        while self.emb_cache_bytes > (256 << 20) and len(self.emb_cache) > 1:
            _, old = self.emb_cache.popitem(last=False)
            self.emb_cache_bytes -= ctypes.sizeof(old)
        return e

    def prefill_mm(self, toks, images, base):
        """feeds toks (prompt[base:]) holding images (Img, start relative to the whole prompt)"""
        embs = [self.encode(im) for im in images]
        flat = (ctypes.c_float * (sum(im.n for im in images) * self.n_embd))()
        off = 0
        for im, e in zip(images, embs):
            ctypes.memmove(ctypes.addressof(flat) + off, e, ctypes.sizeof(e))
            off += ctypes.sizeof(e)
        trip = [x for im in images for x in (im.start - base, im.rows, im.cols)]
        arr = (ctypes.c_int * len(toks))(*toks)
        r = self.lib.mdl_prefill_mm(self.h, arr, len(toks), flat, (ctypes.c_int * max(1, len(trip)))(*trip), len(images))
        if r < 0:
            raise RuntimeError("engine error: " + (self.lib.mdl_last_error() or b"").decode("utf-8", "replace"))
        self.seq.extend(toks)
        self.seq_images.extend(im.key() for im in images)
        self.pending = r
        return r

    def save_ckpt(self, pinned=False, pending_tok=None):
        """snapshots the recurrent state at len(self.seq) for fast prefix rollback; evicts interior ones past max_ckpts"""
        if not self.has_ckpt or not self.seq:
            return None
        pos = len(self.seq)
        for i, (cid, p, pin) in enumerate(self.ckpts):
            if p == pos:
                if pinned and not pin:
                    self.ckpts[i] = (cid, p, True)
                if pending_tok is not None:
                    self.ckpt_pending[cid] = pending_tok
                return cid
        cid = self.lib.mdl_ckpt_save(self.h)
        if cid <= 0:
            return None
        self.ckpts.append((cid, pos, pinned))
        if pending_tok is not None:
            self.ckpt_pending[cid] = pending_tok
        self.ckpts.sort(key=lambda x: x[1])
        while len(self.ckpts) > self.max_ckpts:
            # keep pinned system-prefix checkpoints and the 2 most recent turn checkpoints; thin the tightest gap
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
            self.ckpt_pending.pop(drop_id, None)
            self.lib.mdl_ckpt_drop(self.h, drop_id)
        return cid

    def _save_prefix_snapshot_locked(self, seq_prefix):
        """Save a reusable system/tools prefix snapshot in RAM for cross-session warm starts."""
        if not self.has_sess or self.prefix_budget_bytes <= 0 or len(seq_prefix) < 64 or len(seq_prefix) > 16384:
            return
        key = hashlib.sha1(",".join(map(str, seq_prefix)).encode()).hexdigest()
        if key in self.prefix_cache:
            self.prefix_cache[key]["last_used"] = time.time()
            return
        slot = int(self.lib.mdl_sess_save(self.h, 0))
        if slot <= 0:
            return
        nb = int(self.lib.mdl_sess_bytes(self.h, slot))
        if nb <= 0 or nb > self.prefix_budget_bytes:
            self.lib.mdl_sess_drop(self.h, slot)
            return
        self.prefix_cache[key] = {"slot": slot, "seq": list(seq_prefix), "bytes": nb, "last_used": time.time()}
        while len(self.prefix_cache) > 4 or sum(e["bytes"] for e in self.prefix_cache.values()) > self.prefix_budget_bytes:
            vict_k = min((k for k in self.prefix_cache if k != key), key=lambda k: self.prefix_cache[k]["last_used"], default=None)
            if vict_k is None:
                break
            ve = self.prefix_cache.pop(vict_k)
            self.lib.mdl_sess_drop(self.h, ve["slot"])

    def _try_load_prefix_snapshot_locked(self, prompt, images):
        """For a brand-new session, load the longest matching cached system/tools prefix from RAM."""
        if not self.has_sess or images or not self.prefix_cache:
            return 0
        best = None
        for e in self.prefix_cache.values():
            pseq = e["seq"]
            pn = len(pseq)
            if pn < len(prompt) and prompt[:pn] == pseq:
                if best is None or pn > len(best["seq"]):
                    best = e
        if best is None:
            return 0
        rpos = int(self.lib.mdl_sess_load(self.h, best["slot"]))
        if rpos != len(best["seq"]):
            return 0
        best["last_used"] = time.time()
        self.seq = list(best["seq"])
        self.seq_images = []
        self.ckpts = []
        if self.has_ckpt:
            self.lib.mdl_ckpt_clear(self.h)
            self.save_ckpt(pinned=True)
        return rpos

    def _feed_with_ckpts(self, prompt, images, base, sys_end=0, stable_sys_end=0):
        """prefills prompt[base:] in segments, saving checkpoints at stable_sys_end/sys_end, periodic strides, and end of prompt"""
        total = len(prompt)
        if not self.has_ckpt:
            new = [im for im in images if im.start >= base]
            return self.prefill_mm(prompt[base:], new, base) if new else self.prefill(prompt[base:])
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
        safe_cuts = [c for c in sorted(cuts) if not any(im.start < c < im.start + im.n for im in images)]
        safe_cuts.append(total)
        cur, nxt = base, -1
        for end in safe_cuts:
            seg_imgs = [im for im in images if cur <= im.start < end]
            nxt = self.prefill_mm(prompt[cur:end], seg_imgs, cur) if seg_imgs else self.prefill(prompt[cur:end])
            cur = end
            if end < total:
                is_sys = (end == sys_end or end == stable_sys_end)
                self.save_ckpt(pinned=is_sys)
                if is_sys and base == 0 and not images:
                    self._save_prefix_snapshot_locked(prompt[:end])
            elif total >= 16:
                self.save_ckpt(pinned=False, pending_tok=(nxt if self.sampling[0] == 0.0 else None))
        return nxt

    @staticmethod
    def _match_seq(prompt, images, seq, seq_images):
        """length of the common prefix between (prompt, images) and (seq, seq_images), clamped before differing/straddling images"""
        m = min(len(prompt), len(seq))
        k = 0
        while k < m and prompt[k] == seq[k]:
            k += 1
        p_imgs = [im.key() for im in images if im.start < k]
        s_imgs = [im for im in seq_images if im[0] < k]
        for i in range(max(len(p_imgs), len(s_imgs))):
            a = p_imgs[i] if i < len(p_imgs) else None
            b = s_imgs[i] if i < len(s_imgs) else None
            if a != b:
                k = min(k, a[0] if a else k, b[0] if b else k)
                break
            if a[0] + a[1] * a[2] > k:
                k = a[0]
                break
        return k

    def _prefix_match(self, prompt, images):
        return self._match_seq(prompt, images, self.seq, self.seq_images)

    def _pick_session(self, prompt, images, sys_end=0, session_id=None):
        """choose existing session id to route to, or None for a brand-new conversation"""
        if session_id:
            return session_id
        best_ext = None   # (matched, is_gpu, last_active, id)
        best_cont = None  # (matched, is_gpu, last_active, id)
        for s in self.sess_table.values():
            seq = self.seq if s["id"] == self.resident_id else s["seq"]
            simgs = self.seq_images if s["id"] == self.resident_id else s["seq_images"]
            n = len(seq)
            if not n:
                continue
            m = self._match_seq(prompt, images, seq, simgs)
            if m <= 0:
                continue
            is_gpu = 1 if s["id"] == self.resident_id else 0
            la = s.get("last_active") or 0.0
            # Priority 1: exact extension of the entire cached sequence
            if m == n and len(prompt) > n:
                cand = (m, is_gpu, la, s["id"])
                if best_ext is None or cand > best_ext:
                    best_ext = cand
                continue
            # Priority 2: resident or parked session with a saved checkpoint past the system prompt
            ckpts = self.ckpts if is_gpu else (s.get("ckpts") or ())
            if self.has_ckpt and ckpts:
                if any(sys_end < cpos <= m and (cpos < len(prompt) or (cpos == len(prompt) and cid in self.ckpt_pending))
                       for cid, cpos, _ in ckpts):
                    cand = (m, is_gpu, la, s["id"])
                    if best_cont is None or cand > best_cont:
                        best_cont = cand
                    continue
            # Priority 3: follow-up/edit/exact-retry matching the full first user prompt (beyond shared system prompt)
            fp = int(s.get("first_prompt_len") or 0)
            floor = max(sys_end + 4, 8)
            if (fp > floor and m >= fp - 4) or (m == len(prompt) and m > floor):
                cand = (m, is_gpu, la, s["id"])
                if best_cont is None or cand > best_cont:
                    best_cont = cand
        if best_ext is not None:
            return best_ext[3]
        if best_cont is not None:
            return best_cont[3]
        return None

    def _activate_session_locked(self, target_id, prompt, session_id=None, preview=""):
        """ensure target_id (or a newly minted session if None) is resident on GPU; returns active session id"""
        if target_id is not None and target_id == self.resident_id and target_id in self.sess_table:
            s = self.sess_table[target_id]
            if preview and not s.get("preview"):
                with self.stats_lock:
                    s["preview"] = preview
            return target_id
        # Switch away from current GPU session: park it in host RAM
        if self.resident_id and len(self.seq) > 0:
            self._park_resident_locked(exclude_id=target_id)
        # Resident checkpoints belong to the old GPU sequence; clear before load or reset
        self.ckpts = []
        if self.has_ckpt:
            self.lib.mdl_ckpt_clear(self.h)
        if target_id is not None and target_id in self.sess_table:
            ts = self.sess_table[target_id]
            slot = ts.get("slot")
            loaded = False
            if self.has_sess and slot:
                t0 = time.perf_counter()
                rpos = int(self.lib.mdl_sess_load(self.h, slot))
                dt_ms = (time.perf_counter() - t0) * 1e3
                self.lib.mdl_sess_drop(self.h, slot)
                if rpos == len(ts["seq"]):
                    self.seq = list(ts["seq"])
                    self.seq_images = list(ts["seq_images"])
                    self.ckpts = list(ts.get("ckpts") or [])
                    with self.stats_lock:
                        ts["slot"] = None
                        ts["where"] = "gpu"
                        ts["last_active"] = time.time()
                        if preview and not ts.get("preview"):
                            ts["preview"] = preview
                        self.resident_id = target_id
                    print(f"[session] restored {target_id} ({rpos} tok, {len(self.ckpts)} ckpts) in {dt_ms:.1f} ms",
                          file=sys.stderr, flush=True)
                    loaded = True
            if not loaded:
                self.lib.mdl_reset(self.h)
                self.seq = []
                self.seq_images = []
                with self.stats_lock:
                    ts["slot"] = None
                    ts["seq"] = []
                    ts["seq_images"] = []
                    ts["n_tokens"] = 0
                    ts["kv_bytes"] = 0
                    ts["where"] = "gpu"
                    ts["first_prompt_len"] = len(prompt)
                    if preview and not ts.get("preview"):
                        ts["preview"] = preview
                    self.resident_id = target_id
            return target_id
        # Brand-new session
        self.lib.mdl_reset(self.h)
        self.seq = []
        self.seq_images = []
        sid = target_id or self._new_session_id(prompt)
        entry = {
            "id": sid, "pinned": bool(session_id), "slot": None,
            "seq": [], "seq_images": [], "first_prompt_len": len(prompt),
            "preview": preview or "", "requests": 0, "last_active": time.time(),
            "decode_tps": None, "prefill_tps": None, "kv_bytes": 0,
            "n_tokens": 0, "where": "gpu",
        }
        with self.stats_lock:
            self.sess_table[sid] = entry
            self.resident_id = sid
        return sid

    def align_prefix_tokens(self, raw_ids, msgs, tools, effort, end_tok_id, session_id=None):
        """Preserve exact prior token prefix across multi-turn continuations even when OpenAI clients
        strip reasoning_content or reformat tool-call JSON whitespace."""
        with self.stats_lock:
            turn_lists = []
            if session_id and session_id in self.sess_table:
                turn_lists.append(self.sess_table[session_id].get("turns"))
            if self.resident_id and self.resident_id in self.sess_table and self.resident_id != session_id:
                turn_lists.append(self.sess_table[self.resident_id].get("turns"))
            for sid, s in self.sess_table.items():
                if sid not in (session_id, self.resident_id):
                    turn_lists.append(s.get("turns"))
        return cparse.splice_turn_continuation(turn_lists, raw_ids, msgs, tools, effort, end_tok_id, self.ctx)

    def record_turn_continuation(self, sid, msgs, tools, effort, prompt_ids, out_ids, end_tok_id, content, tool_calls):
        if not sid:
            return
        lt = cparse.make_turn_record(msgs, tools, effort, prompt_ids, out_ids, end_tok_id, content, tool_calls)
        with self.stats_lock:
            s = self.sess_table.get(sid)
            if s is not None:
                turns = s.setdefault("turns", collections.deque(maxlen=8))
                turns.append(lt)

    def start(self, prompt, images=(), endpoint="", sys_end=0, stable_sys_end=0, session_id=None, preview=""):
        """routes to the matching session (swapping from RAM if parked), then feeds the prompt (with images);
        returns (next token, reused tokens, matched prefix tokens, previous cached length, session_id)."""
        if self.inflight:  # a previous request ended (client gone) between launch and wait
            self.wait()
        self._sync_resident_locked()
        target_id = self._pick_session(prompt, images, sys_end=sys_end, session_id=session_id)
        sid = self._activate_session_locked(target_id, prompt, session_id=session_id, preview=preview)
        with self.stats_lock:
            if self.active is not None:
                self.active["session_id"] = sid
        n = len(self.seq)
        # Brand-new session: check shared system/tools prefix cache before starting from token 0
        if n == 0 and not images:
            pre = self._try_load_prefix_snapshot_locked(prompt, images)
            if pre > 0:
                nxt = self._feed_with_ckpts(prompt, images, pre, sys_end, stable_sys_end)
                return nxt, pre, pre, 0, sid
        matched = self._prefix_match(prompt, images) if n else 0
        if n and len(prompt) > n and matched == n:
            return self._feed_with_ckpts(prompt, images, n, sys_end, stable_sys_end), n, n, n, sid
        if self.has_ckpt and matched > 0 and self.ckpts:
            # Exact-same-prompt greedy retry: restore prompt-end checkpoint directly in ~1 ms!
            if matched == len(prompt) and self.sampling[0] == 0.0:
                for cid, cpos, _ in reversed(self.ckpts):
                    if cpos == len(prompt) and cid in self.ckpt_pending:
                        rpos = self.lib.mdl_ckpt_restore(self.h, cid)
                        if rpos == cpos:
                            self.seq = self.seq[:cpos]
                            self.seq_images = [im for im in self.seq_images if im[0] < cpos]
                            self.ckpts = [(i, p, pin) for i, p, pin in self.ckpts if p <= cpos]
                            self.pending = self.ckpt_pending[cid]
                            return self.pending, cpos, matched, n, sid
            best = None
            for cid, cpos, _ in self.ckpts:
                if cpos <= matched and cpos < len(prompt):
                    best = (cid, cpos)
            if best is not None:
                cid, cpos = best
                rpos = self.lib.mdl_ckpt_restore(self.h, cid)
                if rpos == cpos:
                    self.seq = self.seq[:cpos]
                    self.seq_images = [im for im in self.seq_images if im[0] < cpos]
                    self.ckpts = [(i, p, pin) for i, p, pin in self.ckpts if p <= cpos]
                    tag = f" ({endpoint})" if endpoint else ""
                    print(f"[cache] rollback{tag}: reused {cpos}/{len(prompt)} tok "
                          f"(matched {matched}/{n} cached) -> prefill {len(prompt) - cpos}",
                          file=sys.stderr, flush=True)
                    return self._feed_with_ckpts(prompt, images, cpos, sys_end, stable_sys_end), cpos, matched, n, sid
        if n:
            tag = f" ({endpoint})" if endpoint else ""
            if matched == n and len(prompt) == n:
                print(f"[cache] miss{tag}: exact same prompt ({n} tok) -> reset", file=sys.stderr, flush=True)
            else:
                print(f"[cache] miss{tag}: matched {matched}/{n} cached tok (new prompt {len(prompt)}) -> reset",
                      file=sys.stderr, flush=True)
        self.lib.mdl_reset(self.h)
        self.seq = []
        self.seq_images = []
        self.ckpts = []
        if self.resident_id in self.sess_table:
            self.sess_table[self.resident_id]["first_prompt_len"] = len(prompt)
        pre = self._try_load_prefix_snapshot_locked(prompt, images) if not images else 0
        if pre > 0:
            return self._feed_with_ckpts(prompt, images, pre, sys_end, stable_sys_end), pre, max(matched, pre), n, sid
        return self._feed_with_ckpts(prompt, images, 0, sys_end, stable_sys_end), 0, matched, n, sid


class Chat:
    def __init__(self, tok_dir):
        tj, tpl = os.path.join(tok_dir, "tokenizer.json"), os.path.join(tok_dir, "chat_template.jinja")
        for p in (tj, tpl):
            if not os.path.exists(p):
                raise RuntimeError(f"tokenizer file not found: {p} (set 'tokenizer' to the folder holding "
                                   f"tokenizer.json and chat_template.jinja)")
        _tok = Tokenizer.from_file(tj)
        self.tok = _tok.compile() if hasattr(_tok, "compile") else _tok
        added = [v.content for v in self.tok.get_added_tokens_decoder().values() if getattr(v, "content", "")]
        if added:
            added.sort(key=len, reverse=True)
            self._spec_re = re.compile("|".join(re.escape(s) for s in added))
            self._lit_ids = {
                s: (self.tok.encode(s[:1], add_special_tokens=False).ids +
                    self.tok.encode(s[1:], add_special_tokens=False).ids)
                for s in added
            }
        else:
            self._spec_re = None
            self._lit_ids = {}
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(tok_dir), trim_blocks=False, lstrip_blocks=False,
                                 extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
        with open(tpl, encoding="utf-8") as f:
            src = f.read()
        # jinja2 has no {% generation %} block: strip the markers
        src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
        self.tpl = env.from_string(src)

    def prompt(self, body, max_image_tokens=1024):
        """(prompt token ids, [Img] in prompt order): the image parts of the messages decoded and resized, and the
        template's one <|image_pad|> per image widened to the image's rows * cols tokens"""
        images = []
        for m in body.get("messages") or []:
            c = m.get("content") if isinstance(m, dict) else None
            if not isinstance(c, list):
                continue
            for part in c:
                if not isinstance(part, dict):
                    continue
                t = part.get("type")
                if t in ("image_url", "image", "input_image"):
                    rgb, (rows, cols) = vision_prep.load_image(vision_prep.part_bytes(part), max_tokens=max_image_tokens,
                                                               min_tokens=min(IMAGE_MIN_TOKENS, max_image_tokens))
                    images.append(Img(rgb, rows, cols))
                    if t == "input_image":  # the Responses API spelling: the template knows "image"
                        part["type"] = "image"
                elif t in ("video", "video_url", "audio", "audio_url", "input_audio"):
                    raise vision_prep.ImageError(f"{t} parts are not supported (images only)")
        ids = self.prompt_ids(body)
        if not images:
            if IMAGE_PAD in ids:
                raise vision_prep.ImageError("the prompt holds an image token but no image")
            return ids, []
        out, k = [], 0
        for t in ids:
            if t != IMAGE_PAD:
                out.append(t)
                continue
            if k >= len(images):
                raise vision_prep.ImageError("the prompt holds more image tokens than images")
            images[k].start = len(out)
            out.extend([IMAGE_PAD] * images[k].n)
            k += 1
        if k != len(images):
            raise vision_prep.ImageError(f"{len(images)} images, but the chat template placed {k}")
        return out, images

    def _escape_msg_specials(self, msgs):
        """Replace literal special tokens (e.g. <|image_pad|>, <|im_end|>) inside message data with unique sentinels
        so chat_template.jinja emits real control tokens while user/tool code text is tokenized as literal text."""
        if self._spec_re is None:
            return msgs, None, None
        tag = "\ue000MDLSPEC"
        saved = []

        def esc_str(s):
            if not isinstance(s, str) or "<" not in s:
                return s
            return self._spec_re.sub(lambda m: (saved.append(m.group(0)) or f"{tag}{len(saved) - 1}\ue001"), s)

        def esc_val(v):
            if isinstance(v, str):
                return esc_str(v)
            if isinstance(v, list):
                return [esc_val(x) for x in v]
            if isinstance(v, dict):
                return {k: esc_val(val) for k, val in v.items()}
            return v

        out = []
        for m in msgs:
            if not isinstance(m, dict):
                out.append(m)
                continue
            nm = dict(m)
            c = nm.get("content")
            if isinstance(c, str):
                nm["content"] = esc_str(c)
            elif isinstance(c, list):
                nm["content"] = [
                    (dict(p, text=esc_str(p.get("text", ""))) if isinstance(p, dict) and p.get("type") == "text" else p)
                    for p in c
                ]
            if isinstance(nm.get("reasoning_content"), str):
                nm["reasoning_content"] = esc_str(nm["reasoning_content"])
            if isinstance(nm.get("reasoning"), str):
                nm["reasoning"] = esc_str(nm["reasoning"])
            if isinstance(nm.get("tool_calls"), list):
                ntcs = []
                for tc in nm["tool_calls"]:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        fn = dict(tc["function"])
                        fn["arguments"] = esc_val(fn.get("arguments"))
                        ntcs.append(dict(tc, function=fn))
                    else:
                        ntcs.append(tc)
                nm["tool_calls"] = ntcs
            out.append(nm)
        return out, (tag if saved else None), (saved if saved else None)

    def _render_and_encode(self, msgs, tools, add_generation_prompt, kw):
        esc_msgs, tag, saved = self._escape_msg_specials(msgs)
        text = self.tpl.render(messages=esc_msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw)
        if not saved:
            return self.tok.encode(text, add_special_tokens=False).ids
        ids = []
        parts = re.split(re.escape(tag) + r"(\d+)\ue001", text)
        for i, part in enumerate(parts):
            if not part:
                continue
            if i % 2 == 0:
                ids.extend(self.tok.encode(part, add_special_tokens=False).ids)
            else:
                orig = saved[int(part)]
                ids.extend(self._lit_ids[orig])
        return ids

    def prompt_ids(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body and "reasoning_effort" not in kw:
            kw["reasoning_effort"] = body["reasoning_effort"]
        if kw.get("reasoning_effort") is not None:
            kw["reasoning_effort"] = cparse.normalize_qwen4_effort(kw["reasoning_effort"])
        if kw.get("enable_thinking") is False and kw.get("reasoning_effort") not in (None, "off"):
            kw.pop("reasoning_effort")
        msgs = cparse.normalize_qwen4_messages(body["messages"])
        return self._render_and_encode(msgs, body.get("tools"), True, kw)

    def sys_prefix_len(self, body, full_ids):
        """token length of the leading system/developer/tools prefix for pinning a prefix-cache checkpoint (0 if none)"""
        msgs = cparse.normalize_qwen4_messages(body.get("messages") or [])
        k = 0
        while k < len(msgs) and isinstance(msgs[k], dict) and msgs[k].get("role") in ("system", "developer"):
            k += 1
        if (k == 0 and not body.get("tools")) or k >= len(msgs):
            return 0
        for m in msgs[:k]:
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image")
                                           for p in c):
                return 0
        kw = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body and "reasoning_effort" not in kw:
            kw["reasoning_effort"] = body["reasoning_effort"]
        if kw.get("reasoning_effort") is not None:
            kw["reasoning_effort"] = cparse.normalize_qwen4_effort(kw["reasoning_effort"])
        if kw.get("enable_thinking") is False and kw.get("reasoning_effort") not in (None, "off"):
            kw.pop("reasoning_effort")
        try:
            p_ids = self._render_and_encode(msgs[:k], body.get("tools"), False, kw)
        except Exception:
            return 0
        if 32 <= len(p_ids) < len(full_ids) and full_ids[:len(p_ids)] == p_ids:
            return len(p_ids)
        return 0

    def stable_sys_prefix_len(self, body, full_ids):
        """Token length of the leading system/tools prefix before any volatile timestamp line (0 if none)."""
        msgs = cparse.normalize_qwen4_messages(body.get("messages") or [])
        trimmed = cparse.stable_system_prefix_messages(msgs)
        if not trimmed:
            return 0
        kw = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body and "reasoning_effort" not in kw:
            kw["reasoning_effort"] = body["reasoning_effort"]
        if kw.get("reasoning_effort") is not None:
            kw["reasoning_effort"] = cparse.normalize_qwen4_effort(kw["reasoning_effort"])
        if kw.get("enable_thinking") is False and kw.get("reasoning_effort") not in (None, "off"):
            kw.pop("reasoning_effort")
        try:
            p_ids = self._render_and_encode(trimmed, body.get("tools"), False, kw)
        except Exception:
            return 0
        # Drop trailing <|im_end|>\n appended by template since the real system prompt continues after the timestamp
        m = 0
        lim = min(len(p_ids), len(full_ids) - 1)
        while m < lim and p_ids[m] == full_ids[m]:
            m += 1
        return m if m >= 64 else 0


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], ConnectionError):
            return  # the client went away mid-reply (e.g. Stop in the UI): the generation just ends
        super().handle_error(request, client_address)


def _preview_of(body):
    msgs = body.get("messages") or []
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


def _req_session_id(headers, body, resp=None, model=None):
    raw = headers.get("X-Session-Id") or body.get("x_session") or body.get("session_id")
    if isinstance(raw, str):
        raw = raw.strip()[:64]
        if raw:
            return raw
    if resp and getattr(resp, "prev", None) and model is not None:
        return model.resp_sessions.get(resp.prev)
    return None


def make_handler(model, chat, port, defaults):
    # the UI (another local port) calls this server through its own proxy, so no other origin needs to be allowed
    hosts = cfg.allowed_hosts(defaults)
    rstore = rapi.Store()  # stored Responses replies (previous_response_id, GET /v1/responses/ID)
    think_end = chat.tok.token_to_id("</think>")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj, extra_headers=None):
            b = json.dumps(obj).encode()
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def _err(self, code, msg, typ="invalid_request_error"):
            return self._json(code, {"error": {"message": msg, "type": typ}})

        def _guard(self):
            bad = local_request_ok(self, port, hosts)
            if bad:
                self._err(403, bad, "forbidden")
                return False
            return True

        def _body(self):
            raw = read_body(self)
            return json.loads(raw or b"{}") if raw else {}

        def do_GET(self):
            if not self._guard():
                return
            if self.path.startswith("/health"):
                return self._json(200, {"status": "ok"})
            if self.path.startswith("/v1/models"):
                return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
            if self.path.startswith("/api/status"):
                return self._json(200, model.status())
            if self.path.startswith("/api/settings"):
                return self._json(200, {"values": model.v, "live": LIVE_KEYS, "mode": model.mode})
            if self.path.startswith("/api/stats"):
                return self._json(200, model.stats())
            if self.path.startswith("/v1/responses/"):
                rid = self.path[len("/v1/responses/"):].split("?")[0].strip("/")
                try:
                    return self._json(200, rstore.get(rid)[0])
                except rapi.NotFound as e:
                    return self._err(404, str(e))
            self._err(404, "not found")

        def do_POST(self):
            if not self._guard():
                return
            try:
                body = self._body()
            except ValueError:
                return self._err(400, "the body is not valid JSON")
            if self.path.startswith("/api/sessions/evict"):
                res = model.evict_sessions(sid=body.get("id") or None, idle=bool(body.get("idle")))
                return self._json(200, res)
            if self.path.startswith("/api/mode") or self.path.startswith("/api/settings"):
                try:
                    if "mode" in body:
                        m = cfg.DRAFT_MODES.get(body["mode"])
                        if m is None:
                            raise ValueError(f"unknown mode {body['mode']!r} (modes: {', '.join(cfg.DRAFT_MODES)})")
                        args = (m["drafts"], m["p_draft"], m["p_verify"])
                    else:
                        if "spec" in body and "drafts" not in body:  # older name
                            body["drafts"] = body.pop("spec")
                        extra = [k for k in body if k not in LIVE_KEYS]
                        if extra:
                            raise ValueError(f"not changeable while running: {', '.join(extra)} (reload the engine)")
                        vals, errs = cfg.validate(body, partial=True)
                        if errs:
                            raise ValueError("; ".join(errs))
                        args = (vals.get("drafts", model.spec), vals.get("p_draft", model.p_draft),
                                vals.get("p_verify", model.p_verify))
                    with model.lock:  # waits for a running request
                        model.set_drafting(*args)
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json(200, model.status())
            resp = None  # a Responses API request (POST /v1/responses), run as the chat request resp.chat
            if self.path.split("?")[0].rstrip("/") == "/v1/responses":
                try:
                    resp = rapi.Request(body, rstore, defaults["max_tokens"])
                except rapi.BadRequest as e:
                    return self._err(400, str(e))
                except rapi.NotFound as e:
                    return self._err(404, str(e))
                body = resp.chat
            elif not self.path.startswith("/v1/chat/completions"):
                return self._err(404, "not found")
            try:
                ids, images = chat.prompt(body, defaults.get("image_max_tokens", 1024))
            except vision_prep.ImageError as e:
                return self._err(400, str(e))
            except (KeyError, TypeError, ValueError, jinja2.TemplateError) as e:
                return self._err(400, f"bad request: {e}")
            if images and not model.vision:
                return self._err(400, "this server was loaded without the vision encoder: images need the setting "
                                      "mmproj (the model's mmproj GGUF)")
            req_sid = _req_session_id(self.headers, body, resp=resp, model=model)
            im_end_id = chat.tok.token_to_id("<|im_end|>")
            effort_key = cparse.normalize_qwen4_effort(
                body.get("reasoning_effort") or (body.get("chat_template_kwargs") or {}).get("reasoning_effort") or ""
            ) or ""
            if not images and not resp and im_end_id is not None:
                ids = model.align_prefix_tokens(ids, body.get("messages") or [], body.get("tools"), effort_key, im_end_id, session_id=req_sid)
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or defaults["max_tokens"])
            avail = model.ctx - len(ids) - 1
            if avail <= 0:
                return self._err(400, f"prompt ({len(ids)} tokens) exceeds the context ({model.ctx})")
            max_tokens = min(max_tokens, avail)
            try:
                def num(key, conv):
                    val = body.get(key)
                    return conv(defaults[key] if val is None else val)
                temperature, top_p, top_k = num("temperature", float), num("top_p", float), num("top_k", int)
                seed = body.get("seed")
                seed = int(seed) & (2 ** 64 - 1) if seed is not None else int.from_bytes(os.urandom(8), "little")
            except (TypeError, ValueError):
                return self._err(400, "temperature, top_p, top_k and seed must be numbers")
            if not 0.0 <= temperature <= 100.0:
                return self._err(400, "temperature must be between 0 and 100 (0 = greedy)")
            if not 0.0 < top_p <= 1.0:
                return self._err(400, "top_p must be in (0, 1]")
            top_k = max(top_k, 0)  # -1 (vLLM) = off
            sampling = {"temperature": 0.0}
            if temperature > 0:
                sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed}
            stream = bool(body.get("stream"))
            # x_spans (whizzfer extension, streaming only): each chunk also carries its text split per token, with
            # where each token came from: "m" = the model's own token of a pass, "d" = an MTP draft the verify pass
            # accepted, "p" = plain decoding; and the verify pass number. The web UI draws its drafting view from it.
            want_spans = stream and bool(body.get("x_spans"))
            cid = resp.id if resp else "chatcmpl-" + uuid.uuid4().hex[:12]
            # the prompt ends inside <think> when the model is to think first (the template closes it when off)
            thinking = chat.tok.decode(ids[-3:], skip_special_tokens=False).endswith("<think>")
            endpoint = "/v1/responses" if resp else "/v1/chat/completions"

            if getattr(model, "scheduler", None) is not None and not images:
                return batch_http.serve_batched_generation(
                    self,
                    model.scheduler,
                    lambda toks: chat.tok.decode(list(toks), skip_special_tokens=False),
                    ids,
                    max_tokens,
                    EOS,
                    fmt="qwen4",
                    model_id=MODEL_ID,
                    stream=stream,
                    body=body,
                    want_spans=want_spans,
                    resp=resp,
                    rstore=rstore,
                    thinking=thinking,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    record_fn=model.record,
                )

            sys_end = chat.sys_prefix_len(body, ids) if model.has_ckpt else 0
            stable_sys_end = chat.stable_sys_prefix_len(body, ids) if (model.has_ckpt and not images) else 0
            preview = _preview_of(body)
            with model.lock, model.run_guard():
                try:
                    model.set_sampling(temperature, top_p, top_k, seed)
                except ValueError as e:
                    return self._err(400, str(e))
                model.begin_request(endpoint, len(ids))
                t0 = time.perf_counter()
                try:
                    nxt, reused, matched, prev_n, active_sid = model.start(
                        ids, images, endpoint=endpoint, sys_end=sys_end, stable_sys_end=stable_sys_end,
                        session_id=req_sid, preview=preview
                    )
                except RuntimeError as e:
                    model.seq, model.seq_images, model.ckpts = [], [], []
                    if model.has_ckpt:
                        model.lib.mdl_ckpt_clear(model.h)
                    with model.stats_lock:
                        if model.resident_id:
                            model.sess_table.pop(model.resident_id, None)
                            model.resident_id = None
                    return self._err(500, str(e), "server_error")
                t1 = time.perf_counter()
                model.update_prefill(reused, matched, prev_n, (t1 - t0) * 1e3)
                out = []
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    if active_sid:
                        self.send_header("X-Session-Id", active_sid)
                    self.end_headers()

                def send(obj, event=None):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                    if event:
                        data = b"event: " + event.encode() + b"\n" + data
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                rstream = None  # Responses requests: their events (sent when streaming) and JSON mode
                parser = None   # Chat Completions parser: splits <think>, <tool_call>, and stop sequences
                created = int(time.time())
                if resp:
                    rstream = rapi.Stream(resp, (lambda typ, payload: send(payload, typ)) if stream else
                                          (lambda typ, payload: None), thinking, MODEL_ID)
                    rstream.begin()
                else:
                    parser = cparse.ChatStreamParser(
                        "qwen4", in_think=thinking, tools=body.get("tools"), stop=body.get("stop")
                    )

                closed_at = None  # JSON mode: len(out) when the object closed

                def json_stop():
                    """JSON mode, once the object has closed: let the model end its reply (a closing ``` fence, as a
                    rule) for up to JSON_TAIL tokens, so that the cached state is what a follow-up prompt repeats (the
                    engine cannot drop tokens it has fed); the answer is the object either way"""
                    nonlocal closed_at
                    if not (rstream and rstream.done):
                        return False
                    if closed_at is None:
                        closed_at = len(out)
                    return len(out) - closed_at >= JSON_TAIL

                prefix_off = read_off = 0
                finish = "length"
                origin, pass_of = [], []  # per token of out (see want_spans)
                pass_hist = {}            # tokens per verify pass (str "1".."8") -> count
                rate_pts = []             # recent (perf_counter, n_tokens) over a 0.5 s window
                rates = []                # windowed tok/s sparkline (up to 120 samples)
                last_pub = 0.0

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
                        raw_s = model.spec_stats_raw() if model.spec else None
                        model.update_progress(n_tok, avg, rates, pass_hist, raw_s)

                def spans_of(p_off, first, prefix_text, piece):
                    """piece split per token out[first:], as [text, origin, pass]; the texts concatenate to piece"""
                    spans, prev = [], prefix_text
                    for j in range(first, len(out)):
                        cur = chat.tok.decode(out[p_off:j + 1], skip_special_tokens=False)
                        if cur.endswith("\ufffd") and j < len(out) - 1:
                            spans.append(["", origin[j], pass_of[j]])  # part of a character: the next token completes it
                            continue
                        t = cur[len(prev):] if cur.startswith(prev) else ""
                        spans.append([t, origin[j], pass_of[j]])
                        prev = cur
                    if "".join(s[0] for s in spans) != piece:
                        spans = [[piece, origin[-1], pass_of[-1]]]
                    return spans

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
                        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                 "n_tokens": len(out)}
                        if sp is not None and not used_sp and ev["kind"] in ("reasoning", "content"):
                            chunk["x_spans"] = sp
                            used_sp = True
                        send(chunk)

                def emit(force=False):
                    nonlocal prefix_off, read_off
                    if not stream and not rstream and not (parser and parser.stops):
                        return
                    if len(out) <= read_off:
                        return
                    # incremental detokenization over a short window
                    prefix_text = chat.tok.decode(out[prefix_off:read_off], skip_special_tokens=False)
                    new_text = chat.tok.decode(out[prefix_off:], skip_special_tokens=False)
                    if len(new_text) > len(prefix_text) and (force or not new_text.endswith("\ufffd")):
                        piece = new_text[len(prefix_text):]
                        sp = spans_of(prefix_off, read_off, prefix_text, piece) if (want_spans and not rstream) else None
                        prefix_off, read_off = read_off, len(out)
                        if rstream:
                            rstream.piece(piece)
                            return
                        events = parser.feed(piece)
                        send_parsed_events(events, sp=sp)

                last_gen_ckpt = 0
                try:
                    if model.spec:
                        # speculative: each step feeds the pending token plus MTP drafts and returns 1..k+1 new tokens
                        model.spec_begin(nxt)
                        passno = nxt_pass = 0  # pass 0: the prompt's own next token
                        while len(out) < max_tokens:
                            if nxt in EOS:
                                finish = "stop"
                                break
                            out.append(nxt)
                            origin.append("m")
                            pass_of.append(nxt_pass)
                            if len(out) >= max_tokens or len(model.seq) >= model.ctx - 2:
                                break
                            if len(out) == 1:
                                emit()  # the first token goes out before the first verify pass
                                tick_live()
                                if parser and parser.stopped:
                                    finish = "stop"
                                    break
                            if max_tokens - len(out) <= model.spec:
                                # near max_tokens: plain 1-token steps avoid feeding unreturned drafts into self.seq
                                model.launch(nxt)
                                emit()
                                nxt = model.wait()
                                passno += 1
                                nxt_pass = passno
                                tick_live()
                                if json_stop() or (parser and parser.stopped):
                                    finish = "stop"
                                    break
                                continue
                            new = model.spec_step(nxt)
                            passno += 1
                            pk = str(len(new))
                            pass_hist[pk] = pass_hist.get(pk, 0) + 1
                            for tok in new[:-1]:  # accepted drafts (already fed)
                                if tok in EOS or len(out) >= max_tokens:
                                    break
                                out.append(tok)
                                origin.append("d")
                                pass_of.append(passno)
                            else:
                                nxt, nxt_pass = new[-1], passno
                                emit()
                                tick_live()
                                if model.has_ckpt and len(out) - last_gen_ckpt >= 1024:
                                    model.save_ckpt(pinned=False)
                                    last_gen_ckpt = len(out)
                                if json_stop() or (parser and parser.stopped):
                                    finish = "stop"
                                    break
                                continue
                            finish = "stop" if len(out) < max_tokens else "length"
                            break
                        emit(force=True)
                    while not model.spec and len(out) < max_tokens:
                        if nxt in EOS:
                            finish = "stop"
                            break
                        out.append(nxt)
                        origin.append("p")
                        pass_of.append(len(out))
                        more = len(out) < max_tokens and len(model.seq) < model.ctx - 1
                        if more:
                            model.launch(nxt)  # the GPU works on the next token while the text is sent
                        emit()
                        tick_live()
                        if json_stop() or (parser and parser.stopped):
                            if more:
                                model.wait()
                            finish = "stop"
                            break
                        if not more:
                            break
                        nxt = model.wait()
                        if model.has_ckpt and len(out) - last_gen_ckpt >= 1024:
                            model.save_ckpt(pinned=False)
                            last_gen_ckpt = len(out)
                    if not model.spec:
                        emit(force=True)
                except OSError:
                    if model.inflight:
                        try:
                            model.wait()
                        except RuntimeError:
                            pass
                    return
                t2 = time.perf_counter()
                raw_spec = model.spec_stats_raw() if model.spec else None
                drafting = model._drafting_summary(raw_spec, pass_hist) if model.spec else None
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                         "prompt_tokens_details": {"cached_tokens": reused}}
                new_prompt = len(ids) - reused
                timings = {"prompt_ms": (t1 - t0) * 1e3, "predicted_ms": (t2 - t1) * 1e3,
                           "prompt_per_second": new_prompt / max(t1 - t0, 1e-9),
                           "predicted_per_second": len(out) / max(t2 - t1, 1e-9),
                           "mode": model.mode or "custom", "spec": model.spec,
                           "drafting": drafting, "sampling": sampling}
                if images:
                    timings["images"] = len(images)
                    timings["image_tokens"] = sum(im.n for im in images)
                text = chat.tok.decode(out, skip_special_tokens=False)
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
                model.record(dict(timings, t=time.time(), endpoint=endpoint, prompt_tokens=len(ids),
                                  reused_tokens=reused, matched_tokens=matched, prev_seq_tokens=prev_n,
                                  completion_tokens=len(out), finish=final_finish, stream=stream,
                                  position=len(model.seq), p_draft=model.p_draft, p_verify=model.p_verify,
                                  pass_hist=pass_hist, rates=rates), raw_spec=raw_spec)
                if (parser is not None and not images and not resp and im_end_id is not None
                        and final_finish in ("stop", "tool_calls") and not parser.stopped and active_sid):
                    model.record_turn_continuation(
                        active_sid, body.get("messages") or [], body.get("tools"), effort_key,
                        ids, out, im_end_id, parser.content, parser.tool_calls,
                    )
                if resp:
                    if thinking:
                        n_reason = out.index(think_end) + 1 if think_end in out else len(out)
                    else:
                        n_reason = 0
                    u = rapi.usage(len(ids), reused, len(out), n_reason)
                    done = finish == "stop" or rstream.done  # JSON mode: complete once the object has closed
                    status = "completed" if done else "incomplete"
                    incomplete = None if done else "max_output_tokens"
                    r, reasoning, answer = rstream.finish(status, u, incomplete)
                    if stream:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    else:
                        self._json(200, dict(r, timings=timings),
                                   extra_headers={"X-Session-Id": active_sid} if active_sid else None)
                    if resp.store:
                        rstore.put(resp.id, r, resp.messages + [rstream.assistant_message()])
                        if active_sid:
                            model.resp_sessions[resp.id] = active_sid
                            if len(model.resp_sessions) > 500:
                                model.resp_sessions.pop(next(iter(model.resp_sessions)))
                elif stream:
                    last = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}], "usage": usage,
                            "timings": timings}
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
                    self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                                     "choices": [{"index": 0, "message": parser.openai_message(),
                                                  "finish_reason": final_finish}], "usage": usage, "timings": timings},
                               extra_headers={"X-Session-Id": active_sid} if active_sid else None)
    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="whizzfer engine server (OpenAI-compatible, local only)")
    ap.add_argument("--config", default=None, help="settings file (default: whizzfer.json in the repository root)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting (repeatable); see python server/settings.py --markdown")
    ap.add_argument("--settings-json", default=None, help="settings as one JSON object (used by the UI)")
    ap.add_argument("--settings-file", default=None, help="settings as a JSON file {key: value} (used by the UI)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None, help="API port (setting engine_port, default 8092)")
    ap.add_argument("--max-slots", type=int, default=None, help="Concurrent continuous-batching slots (1..64)")
    ap.add_argument("--allowed-hosts", default=None, help="Extra allowed Host headers (comma-separated, or '*')")
    ap.add_argument("--mode", default=None, choices=list(cfg.DRAFT_MODES),
                    help="drafting preset at start (switchable while running); default from the settings (confidence)")
    # older flags, kept for scripts: each is the same as --set
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--split", type=int)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--spec", type=int, help="most drafts a step (0 with --no-mtp: no MTP head)")
    ap.add_argument("--no-mtp", action="store_true", help="do not load the MTP head")
    ap.add_argument("--draft-vocab", type=int)
    ap.add_argument("--spec-p", type=float)
    ap.add_argument("--spec-pv", type=float)
    ap.add_argument("--dedup", type=int, nargs="?", const=1)
    ap.add_argument("--hot")
    ap.add_argument("--hot-mb", type=int)
    ap.add_argument("--dll")
    ap.add_argument("--kv8", action="store_true")
    ap.add_argument("--pool16", action="store_true")
    ap.add_argument("--prefill-chunk", type=int)
    ap.add_argument("--model-id", default=None,
                    help=f"model name in /v1/models and replies (default {MODEL_ID}; the UI passes the deployment name)")
    return ap.parse_args(argv)


def settings_from_args(a):
    over = {}
    if a.settings_json:
        over.update(json.loads(a.settings_json))
    if a.settings_file:
        with open(a.settings_file, encoding="utf-8") as f:
            over.update(json.load(f))
    for kv in a.set:
        if "=" not in kv:
            raise ValueError(f"--set needs KEY=VALUE, got {kv!r}")
        k, val = kv.split("=", 1)
        over[k.strip()] = val.strip()
    if a.mode:
        m = cfg.DRAFT_MODES[a.mode]
        over.update(drafts=m["drafts"], p_draft=m["p_draft"], p_verify=m["p_verify"])
    legacy = {"ctx": a.ctx, "split": a.split, "drafts": a.spec, "draft_vocab": a.draft_vocab, "p_draft": a.spec_p,
              "p_verify": a.spec_pv, "dedup": a.dedup, "hot_list": a.hot, "hot_mb": a.hot_mb, "engine_dll": a.dll,
              "prefill_chunk": a.prefill_chunk, "engine_port": a.port, "max_slots": a.max_slots,
              "allowed_hosts": a.allowed_hosts}
    over.update({k: val for k, val in legacy.items() if val is not None})
    if a.allowed_hosts is None and getattr(a, "host", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1"):
        over.setdefault("allowed_hosts", "*")
    if a.spec is not None and a.spec_p is None and a.spec_pv is None and not a.mode:
        over.setdefault("p_draft", 0.0)  # --spec K alone: K drafts every step (the older meaning)
        over.setdefault("p_verify", 0.0)
    if a.no_graphs:
        over["graphs"] = False
    if a.no_mtp:
        over.update(mtp=False, drafts=0)
    if a.kv8:
        over["kv8"] = True
    if a.pool16:
        over["pool16"] = True
    v = cfg.resolve(over, a.config)
    _, errs = cfg.validate(v)
    if errs:
        raise ValueError("; ".join(errs))
    return v


def main():
    global MODEL_ID
    a = parse_args()
    if a.model_id:
        MODEL_ID = a.model_id
    try:
        v = settings_from_args(a)
    except ValueError as e:
        print("settings error:", e, file=sys.stderr, flush=True)
        sys.exit(2)
    t0 = time.time()
    try:
        chat = Chat(cfg.abspath(v["tokenizer"]))
        m = Model(v)
    except RuntimeError as e:
        print("error:", e, file=sys.stderr, flush=True)
        sys.exit(3)
    m.loaded_s = time.time() - t0
    port = v["engine_port"]
    host = a.host
    srv = Server((host, port), make_handler(m, chat, port, v))
    print(f"whizzfer serving on http://{host}:{port}/v1 (slots: {m.max_slots}; drafting: "
          f"{m.mode or f'custom, up to {m.spec} drafts'}; context {m.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
