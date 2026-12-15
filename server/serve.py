"""OpenAI-compatible server for the modelator engine (single stream; greedy, or exact sampling per request).

python serve.py [--config modelator.json] [--set key=value ...] [--port 8092] [--mode confidence|draft1|draft2|off]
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
import argparse, collections, ctypes, json, os, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import settings as cfg  # noqa: E402
import vision_prep  # noqa: E402
import responses_api as rapi  # noqa: E402
from httpguard import local_request_ok  # noqa: E402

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
                raise RuntimeError(f"{cfg.BY_KEY[k].label} not found: {p or '(not set)'} (set '{k}' in modelator.json "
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
        if self.has_v3:
            L.mdl_spec_set.restype = ctypes.c_int
            L.mdl_spec_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
            L.mdl_spec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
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
            if v.get("mmproj"):
                mp = cfg.abspath(v["mmproj"])
                if not os.path.exists(mp):
                    raise RuntimeError(f"{cfg.BY_KEY['mmproj'].label} not found: {mp} (set 'mmproj' or leave it empty)")
                if not hasattr(L, "mdl_prefill_mm"):
                    raise RuntimeError("this engine DLL has no vision support (rebuild it with build.bat)")
                kv["mmproj"] = mp
            self.h = L.mdl_create_kv("".join(f"{k}={val}\n" for k, val in kv.items()).encode())
            if not self.h:
                raise RuntimeError((L.mdl_last_error() or b"the engine failed to load").decode("utf-8", "replace"))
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
        self.inflight = False     # a launched step not yet waited for
        self.pending = None       # greedy prediction after self.seq
        self.lock = threading.Lock()
        self.history = collections.deque(maxlen=500)
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
                       "prompt_s": 0.0, "gen_s": 0.0}
        self.started = time.time()
        self.loaded_s = None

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
        self.v.update(drafts=drafts, p_draft=p_draft, p_verify=p_verify)
        self.mode = cfg.mode_of(self.v)

    def spec_stats(self):
        """since the last spec_begin: passes, tokens per pass, drafts verified per pass, draft rows per pass, kept"""
        if not self.has_v3:
            return None
        st = (ctypes.c_double * 4)()
        self.lib.mdl_spec_stats(self.h, st)
        passes, verified, rows, accepted = st[0], st[1], st[2], st[3]
        if passes <= 0:
            return None
        drafted = verified - passes
        return {"passes": int(passes), "tokens_per_pass": (accepted + passes) / passes,
                "drafts_per_pass": drafted / passes, "draft_rows_per_pass": rows / passes,
                "drafts_kept": accepted / drafted if drafted > 0 else None}

    def status(self):
        return {"loaded": True, "mode": self.mode, "spec": self.spec, "drafts": self.spec, "p_draft": self.p_draft,
                "p_verify": self.p_verify, "ctx": self.ctx, "mtp": self.mtp, "can_switch": self.mtp and self.has_v3,
                "position": len(self.seq), "modes": {k: m["label"] for k, m in cfg.DRAFT_MODES.items()},
                "last": self.last, "loaded_s": self.loaded_s, "uptime_s": time.time() - self.started,
                "engine_features": {"switch_drafting": self.has_v3, "long_context_options": self.has_v4,
                                    "vision": self.vision}}

    def record(self, rec):
        self.last = rec
        self.history.append(rec)
        t = self.totals
        t["requests"] += 1
        t["prompt_tokens"] += rec["prompt_tokens"]
        t["reused_tokens"] += rec["reused_tokens"]
        t["completion_tokens"] += rec["completion_tokens"]
        t["prompt_s"] += rec["prompt_ms"] / 1e3
        t["gen_s"] += rec["predicted_ms"] / 1e3

    def stats(self, n=200):
        return {"requests": list(self.history)[-n:], "totals": dict(self.totals), "position": len(self.seq),
                "ctx": self.ctx, "uptime_s": time.time() - self.started, "loaded_s": self.loaded_s}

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

    def start(self, prompt, images=()):
        """feeds the prompt (with its images, if any); returns (greedy next token, prompt tokens reused from the
        previous request). The cached state is reused when the prompt extends the whole previous sequence, the images
        in that part included (same pixels at the same place)."""
        if self.inflight:  # a previous request ended (client gone) between launch and wait
            self.wait()
        n = len(self.seq)
        if (n and len(prompt) > n and prompt[:n] == self.seq and
                [im.key() for im in images if im.start < n] == self.seq_images and
                all(im.start >= n or im.start + im.n <= n for im in images)):
            new = [im for im in images if im.start >= n]
            return (self.prefill_mm(prompt[n:], new, n) if new else self.prefill(prompt[n:])), n
        self.lib.mdl_reset(self.h)
        self.seq = []
        self.seq_images = []
        return (self.prefill_mm(prompt, list(images), 0) if images else self.prefill(prompt)), 0


class Chat:
    def __init__(self, tok_dir):
        tj, tpl = os.path.join(tok_dir, "tokenizer.json"), os.path.join(tok_dir, "chat_template.jinja")
        for p in (tj, tpl):
            if not os.path.exists(p):
                raise RuntimeError(f"tokenizer file not found: {p} (set 'tokenizer' to the folder holding "
                                   f"tokenizer.json and chat_template.jinja)")
        self.tok = Tokenizer.from_file(tj)
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(tok_dir), trim_blocks=False, lstrip_blocks=False,
                                 extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
        src = open(tpl, encoding="utf-8").read()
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

    def prompt_ids(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body and "reasoning_effort" not in kw:
            kw["reasoning_effort"] = body["reasoning_effort"]
        if kw.get("enable_thinking") is False and kw.get("reasoning_effort") not in (None, "off"):
            kw.pop("reasoning_effort")
        text = self.tpl.render(messages=body["messages"], tools=body.get("tools"), add_generation_prompt=True, **kw)
        return self.tok.encode(text, add_special_tokens=False).ids


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], ConnectionError):
            return  # the client went away mid-reply (e.g. Stop in the UI): the generation just ends
        super().handle_error(request, client_address)


def make_handler(model, chat, port, defaults):
    # the UI (another local port) calls this server through its own proxy, so no other origin needs to be allowed
    hosts = cfg.allowed_hosts(defaults)
    rstore = rapi.Store()  # stored Responses replies (previous_response_id, GET /v1/responses/ID)
    think_end = chat.tok.token_to_id("</think>")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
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
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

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
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or defaults["max_tokens"])
            if len(ids) + max_tokens > model.ctx:
                return self._err(400, f"prompt ({len(ids)}) + max_tokens ({max_tokens}) exceeds the context "
                                      f"({model.ctx})")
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
            # x_spans (modelator extension, streaming only): each chunk also carries its text split per token, with
            # where each token came from: "m" = the model's own token of a pass, "d" = an MTP draft the verify pass
            # accepted, "p" = plain decoding; and the verify pass number. The web UI draws its drafting view from it.
            want_spans = stream and bool(body.get("x_spans"))
            cid = resp.id if resp else "chatcmpl-" + uuid.uuid4().hex[:12]
            # the prompt ends inside <think> when the model is to think first (the template closes it when off)
            thinking = chat.tok.decode(ids[-3:], skip_special_tokens=False).endswith("<think>")
            with model.lock:
                try:
                    model.set_sampling(temperature, top_p, top_k, seed)
                except ValueError as e:
                    return self._err(400, str(e))
                t0 = time.perf_counter()
                try:
                    nxt, reused = model.start(ids, images)
                except RuntimeError as e:
                    model.seq, model.seq_images = [], []  # the engine state is unknown: the next request starts over
                    return self._err(500, str(e), "server_error")
                t1 = time.perf_counter()
                out = []
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                def send(obj, event=None):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                    if event:
                        data = b"event: " + event.encode() + b"\n" + data
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                rstream = None  # Responses requests: their events (sent when streaming) and JSON mode
                if resp:
                    rstream = rapi.Stream(resp, (lambda typ, payload: send(payload, typ)) if stream else
                                          (lambda typ, payload: None), thinking, MODEL_ID)
                    rstream.begin()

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

                def spans_of(p_off, first, prefix_text, piece):
                    """piece split per token out[first:], as [text, origin, pass]; the texts concatenate to piece"""
                    spans, prev = [], prefix_text
                    for j in range(first, len(out)):
                        cur = chat.tok.decode(out[p_off:j + 1], skip_special_tokens=False)
                        if cur.endswith("�") and j < len(out) - 1:
                            spans.append(["", origin[j], pass_of[j]])  # part of a character: the next token completes it
                            continue
                        t = cur[len(prev):] if cur.startswith(prev) else ""
                        spans.append([t, origin[j], pass_of[j]])
                        prev = cur
                    if "".join(s[0] for s in spans) != piece:
                        spans = [[piece, origin[-1], pass_of[-1]]]
                    return spans

                def emit():
                    nonlocal prefix_off, read_off
                    if not stream and not rstream:
                        return
                    # incremental detokenization over a short window
                    prefix_text = chat.tok.decode(out[prefix_off:read_off], skip_special_tokens=False)
                    new_text = chat.tok.decode(out[prefix_off:], skip_special_tokens=False)
                    if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
                        piece = new_text[len(prefix_text):]
                        if rstream:
                            rstream.piece(piece)
                            prefix_off, read_off = read_off, len(out)
                            return
                        chunk = {"id": cid, "object": "chat.completion.chunk", "model": MODEL_ID,
                                 "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                 "n_tokens": len(out)}
                        if want_spans:
                            chunk["x_spans"] = spans_of(prefix_off, read_off, prefix_text, piece)
                        prefix_off, read_off = read_off, len(out)
                        send(chunk)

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
                        new = model.spec_step(nxt)
                        passno += 1
                        for tok in new[:-1]:  # accepted drafts (already fed)
                            if tok in EOS or len(out) >= max_tokens:
                                break
                            out.append(tok)
                            origin.append("d")
                            pass_of.append(passno)
                        else:
                            nxt, nxt_pass = new[-1], passno
                            emit()
                            if json_stop():
                                finish = "stop"
                                break
                            continue
                        finish = "stop" if len(out) < max_tokens else "length"
                        break
                    emit()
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
                    if json_stop():
                        if more:
                            model.wait()
                        finish = "stop"
                        break
                    if not more:
                        break
                    nxt = model.wait()
                t2 = time.perf_counter()
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                         "prompt_tokens_details": {"cached_tokens": reused}}
                new_prompt = len(ids) - reused
                timings = {"prompt_ms": (t1 - t0) * 1e3, "predicted_ms": (t2 - t1) * 1e3,
                           "prompt_per_second": new_prompt / max(t1 - t0, 1e-9),
                           "predicted_per_second": len(out) / max(t2 - t1, 1e-9),
                           "mode": model.mode or "custom", "spec": model.spec,
                           "drafting": model.spec_stats() if model.spec else None, "sampling": sampling}
                if images:
                    timings["images"] = len(images)
                    timings["image_tokens"] = sum(im.n for im in images)
                model.record(dict(timings, t=time.time(), prompt_tokens=len(ids), reused_tokens=reused,
                                  completion_tokens=len(out), finish=finish, stream=stream, position=len(model.seq),
                                  p_draft=model.p_draft, p_verify=model.p_verify))
                text = chat.tok.decode(out, skip_special_tokens=False)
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
                        self._json(200, dict(r, timings=timings))
                    if resp.store:
                        reply = {"role": "assistant", "content": rstream.raw_answer}
                        if reasoning:
                            reply["reasoning_content"] = reasoning
                        rstore.put(resp.id, r, resp.messages + [reply])
                elif stream:
                    last = {"id": cid, "object": "chat.completion.chunk", "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage,
                            "timings": timings}
                    if want_spans:
                        last["x_origins"] = {k: origin.count(k) for k in ("m", "d", "p")}
                    send(last)
                    send(b"[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    self._json(200, {"id": cid, "object": "chat.completion", "model": MODEL_ID,
                                     "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                  "finish_reason": finish}], "usage": usage, "timings": timings})
    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="modelator engine server (OpenAI-compatible, local only)")
    ap.add_argument("--config", default=None, help="settings file (default: modelator.json in the repository root)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting (repeatable); see python server/settings.py --markdown")
    ap.add_argument("--settings-json", default=None, help="settings as one JSON object (used by the UI)")
    ap.add_argument("--settings-file", default=None, help="settings as a JSON file {key: value} (used by the UI)")
    ap.add_argument("--port", type=int, default=None, help="API port (setting engine_port, default 8092)")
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
              "prefill_chunk": a.prefill_chunk, "engine_port": a.port}
    over.update({k: val for k, val in legacy.items() if val is not None})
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
    a = parse_args()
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
    srv = Server(("127.0.0.1", port), make_handler(m, chat, port, v))
    print(f"modelator serving on http://127.0.0.1:{port}/v1 (drafting: "
          f"{m.mode or f'custom, up to {m.spec} drafts'}; context {m.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
