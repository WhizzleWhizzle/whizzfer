"""Resumable Hugging Face model downloader and local model folder scanner for whizzfer.

Stdlib only (zero extra pip dependencies): handles HF redirects safely (strips Authorization on cross-origin
S3/CDN redirects), resumes partial downloads with HTTP Range headers via `.part` files, tracks live speed/ETA,
and auto-discovers existing local checkpoints for both Qwen4-35B-A3B and Mistral 5 Nano (95B-A7B).
"""
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HF_BASE = "https://huggingface.co"
UA = "whizzfer-desktop/1.0"

# Static file manifests for Qwen4-35B-A3B (Unsloth UD-IQ4_XS + engram + Qwen tokenizer + optional vision mmproj)
QWEN4_FILES = [
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "path": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "rel_dest": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "role": "model",
        "approx_bytes": 21_990_000_000,
    },
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "path": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "rel_dest": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "role": "ngram",
        "approx_bytes": 23_400_000_000,
    },
    {
        "repo": "Qwen/Qwen4-35B-A3B",
        "path": "tokenizer-compat/tokenizer.json",
        "rel_dest": "tokenizer/tokenizer.json",
        "role": "tokenizer",
        "approx_bytes": 13_000_000,
    },
    {
        "repo": "Qwen/Qwen4-35B-A3B",
        "path": "tokenizer-compat/chat_template.jinja",
        "rel_dest": "tokenizer/chat_template.jinja",
        "role": "tokenizer",
        "approx_bytes": 15_000,
    },
]

QWEN4_VISION_FILE = {
    "repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "path": "mmproj-BF16.gguf",
    "rel_dest": "vision/mmproj-BF16.gguf",
    "role": "mmproj",
    "approx_bytes": 950_000_000,
}

M5_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
MG_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MG_DRAFT_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"

CATALOG_META = {
    "qwen4": {
        "id": "qwen4",
        "name": "Qwen4-35B-A3B",
        "subtitle": "35B MoE (3B active) · Vision + 32K-100K ctx · ~209-254 tok/s",
        "source": "unsloth/Qwen4-35B-A3B-GGUF + Qwen/Qwen4-35B-A3B",
        "size_gb": 42.3,
        "vision_gb": 0.9,
        "format": "GGUF (UD-IQ4_XS + Q8_0 engram)",
        "gated": False,
    },
    "m5": {
        "id": "m5",
        "name": "Mistral 5 Nano (95B-A7B)",
        "subtitle": "95B MoE (7B active) · Original safetensors · 129 tok/s decode / 2,456 tok/s prefill",
        "source": M5_REPO,
        "size_gb": 63.0,
        "vision_gb": 0.0,
        "format": "Official Safetensors (MXFP4 experts · MXFP8 dense · 12.25-bit lossless BF16)",
        "gated": False,
    },
    "mg": {
        "id": "mg",
        "name": "Muse Glimmer 1.5 (30B NVFP4)",
        "subtitle": "30B Dense · Official NVFP4 + DFlash-2 16-tok drafter · 128K-256K ctx (3.7 KB/tok KV)",
        "source": f"{MG_REPO} + {MG_DRAFT_REPO}",
        "size_gb": 19.3,
        "vision_gb": 0.0,
        "format": "Official Safetensors (W4A16 NVFP4 + DFlash-2 NVFP4)",
        "gated": False,
    },
}


class _NoCrossOriginAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when Hugging Face redirects to signed CDN/Xet/S3 hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc.lower()
            new_host = urllib.parse.urlsplit(newurl).netloc.lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
        return new_req


def _build_https_handler():
    import ssl
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return urllib.request.HTTPSHandler(context=ctx)


_OPENER = urllib.request.build_opener(_NoCrossOriginAuthRedirect(), _build_https_handler())


def _hf_headers(token=None, extra=None):
    h = {"User-Agent": UA}
    tok = (token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    if extra:
        h.update(extra)
    return h


def _hf_resolve_url(repo, rel_path):
    q = urllib.parse.quote(rel_path, safe="/")
    return f"{HF_BASE}/{repo}/resolve/main/{q}"


def _hf_tree(repo, token=None, recursive=False):
    url = f"{HF_BASE}/api/models/{repo}/tree/main" + ("?recursive=true" if recursive else "")
    req = urllib.request.Request(url, headers=_hf_headers(token))
    with _OPENER.open(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


_MLX_KEEP_EXTS = (".safetensors", ".json", ".jinja", ".model", ".tiktoken", ".txt", ".py", ".npz")
_MLX_SKIP_NAMES = {".gitattributes", "readme.md", "license", "license.txt", "notice"}


def validate_hf_repo_id(repo_id):
    """Validate an 'owner/repo' Hugging Face repository ID."""
    r = str(repo_id or "").strip().strip("/")
    parts = r.split("/")
    if len(parts) != 2 or not all(parts) or any(p in (".", "..") or "\\" in p or " " in p for p in parts):
        raise ValueError(f"invalid Hugging Face repo ID {repo_id!r} (expected 'owner/repo')")
    return r


def resolve_generic_mlx_manifest(repo_id, token=None):
    """Build a resumable download manifest for any Hugging Face MLX model repository."""
    repo = validate_hf_repo_id(repo_id)
    tree = _hf_tree(repo, token=token, recursive=True)
    out = []
    for entry in tree:
        if entry.get("type") != "file":
            continue
        p = entry.get("path", "")
        if not p or p.startswith(".") or "/." in p or ".." in p.split("/"):
            continue
        base = os.path.basename(p).lower()
        if base in _MLX_SKIP_NAMES or base.endswith((".md", ".png", ".jpg", ".jpeg", ".webp", ".gif")):
            continue
        if not base.endswith(_MLX_KEEP_EXTS):
            continue
        sz = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
        out.append({"repo": repo, "path": p, "rel_dest": p, "role": "mlx", "size": sz})
    if not out or not any(x["path"].endswith(".safetensors") for x in out):
        raise RuntimeError(f"No safetensors model weights found in {repo}")
    out.sort(key=lambda x: (x["path"].endswith(".safetensors"), x["path"]))
    return out


def hf_cache_dir():
    """Return the Hugging Face Hub cache directory (~/.cache/huggingface/hub or HF_HUB_CACHE / HF_HOME/hub)."""
    hub = (os.environ.get("HF_HUB_CACHE") or "").strip()
    if hub:
        return os.path.abspath(os.path.expanduser(hub))
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        return os.path.abspath(os.path.join(os.path.expanduser(hf_home), "hub"))
    return os.path.abspath(os.path.expanduser("~/.cache/huggingface/hub"))


def inspect_mlx_dir(path, repo_id=None):
    """Inspect a local directory to extract MLX model metadata, or None if not a complete safetensors model dir."""
    d = os.path.abspath(os.path.expanduser(str(path or "")))
    if not os.path.isdir(d):
        return None
    try:
        files = os.listdir(d)
    except OSError:
        return None
    fs = set(files)
    if "config.json" not in fs:
        return None
    shards = [f for f in files if f.endswith(".safetensors")]
    if not shards:
        return None
    # If an index file exists, verify all referenced weight shards are present (including nested relative paths)
    extra_shards = []
    if "model.safetensors.index.json" in fs:
        try:
            with open(os.path.join(d, "model.safetensors.index.json"), "r", encoding="utf-8") as idxf:
                wm = (json.load(idxf) or {}).get("weight_map") or {}
            needed = {str(v) for v in wm.values() if isinstance(v, str) and v.endswith(".safetensors")}
            if needed:
                if not all(os.path.isfile(os.path.join(d, rel)) for rel in needed):
                    return None
                extra_shards = [rel for rel in needed if rel not in fs]
        except Exception:
            pass
    cobj = {}
    try:
        with open(os.path.join(d, "config.json"), "r", encoding="utf-8") as cf:
            cobj = json.load(cf)
    except Exception:
        pass
    quant = cobj.get("quantization") if isinstance(cobj.get("quantization"), dict) else {}
    bits = quant.get("bits")
    if bits is None and isinstance(cobj.get("quantization_config"), dict):
        bits = cobj["quantization_config"].get("bits")
    is_vlm = bool(
        isinstance(cobj.get("vision_config"), dict)
        or isinstance(cobj.get("visual"), dict)
        or "preprocessor_config.json" in fs
        or "video_preprocessor_config.json" in fs
    )
    has_tok = any(f in fs for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "tekken.json"))
    all_shards = list(shards) + extra_shards
    total_bytes = 0
    for f in all_shards:
        try:
            total_bytes += os.path.getsize(os.path.join(d, f))
        except OSError:
            pass
    if total_bytes <= 0:
        return None
    name = (repo_id.split("/")[-1] if repo_id and "/" in repo_id else os.path.basename(d.rstrip("\\/")))
    return {
        "id": repo_id or name,
        "repo_id": repo_id or "",
        "name": name,
        "path": d,
        "model_type": str(cobj.get("model_type") or ""),
        "bits": bits,
        "is_vlm": is_vlm,
        "has_tokenizer": has_tok,
        "shards": len(all_shards),
        "size_bytes": total_bytes,
        "size_mb": round(total_bytes / (1024 * 1024), 1),
        "engines": ["mlx", "mlx-cluster"],
    }


def resolve_hf_cache_path(repo_id):
    """Return the local HF hub snapshot directory for repo_id if completely cached with weights, else None."""
    r = str(repo_id or "").strip().strip("/")
    if "/" not in r or r.startswith("/"):
        return None
    hub = hf_cache_dir()
    repo_dir = os.path.join(hub, "models--" + r.replace("/", "--"))
    snaps_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps_dir):
        return None
    cands = []
    ref_main = os.path.join(repo_dir, "refs", "main")
    if os.path.isfile(ref_main):
        try:
            rev = open(ref_main, "r", encoding="utf-8").read().strip()
            if rev:
                cands.append(os.path.join(snaps_dir, rev))
        except OSError:
            pass
    try:
        entries = [os.path.join(snaps_dir, fn) for fn in os.listdir(snaps_dir)]
        entries = [p for p in entries if os.path.isdir(p)]
        entries.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        for p in entries:
            if p not in cands:
                cands.append(p)
    except OSError:
        pass
    for snap in cands:
        if inspect_mlx_dir(snap, repo_id=r) is not None:
            return snap
    return None


def scan_hf_cache():
    """Auto-discover complete MLX models cached in ~/.cache/huggingface/hub."""
    hub = hf_cache_dir()
    if not os.path.isdir(hub):
        return []
    out = []
    try:
        names = sorted(os.listdir(hub))
    except OSError:
        return []
    for entry in names:
        if not entry.startswith("models--"):
            continue
        parts = entry[len("models--"):].split("--", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            continue
        repo_id = f"{parts[0]}/{parts[1]}"
        snap = resolve_hf_cache_path(repo_id)
        if not snap:
            continue
        info = inspect_mlx_dir(snap, repo_id=repo_id)
        if not info:
            continue
        # Skip non-MLX CUDA-only repos (e.g. Mistral consolidated safetensors with no MLX quant)
        try:
            fs = set(os.listdir(snap))
        except OSError:
            fs = set()
        if "consolidated.safetensors.index.json" in fs and info.get("bits") is None and "mlx" not in repo_id.lower():
            continue
        info["source"] = "hf_cache"
        info["hf_cache_dir"] = hub
        out.append(info)
    return out


def _probe_size(repo, rel_path, token=None, fallback=0):
    url = _hf_resolve_url(repo, rel_path)
    req = urllib.request.Request(url, method="HEAD", headers=_hf_headers(token))
    try:
        with _OPENER.open(req, timeout=20) as resp:
            cl = resp.headers.get("Content-Length") or resp.headers.get("X-Linked-Size")
            if cl and cl.isdigit():
                return int(cl)
    except Exception:
        pass
    return fallback


def resolve_manifest(model_id, include_vision=True, token=None, tokenizer_only=False):
    """Returns list of {repo, path, rel_dest, size} dicts ready for download."""
    if model_id == "qwen4":
        items = [dict(x) for x in QWEN4_FILES]
        if include_vision and not tokenizer_only:
            items.append(dict(QWEN4_VISION_FILE))
        if tokenizer_only:
            items = [x for x in items if x["role"] == "tokenizer"]
        out = []
        for it in items:
            sz = _probe_size(it["repo"], it["path"], token=token, fallback=it["approx_bytes"])
            out.append({"repo": it["repo"], "path": it["path"], "rel_dest": it["rel_dest"],
                        "role": it["role"], "size": sz})
        return out
    if model_id == "m5":
        tree = _hf_tree(M5_REPO, token=token)
        out = []
        for entry in tree:
            if entry.get("type") != "file":
                continue
            p = entry.get("path", "")
            is_meta = p in ("params.json", "tekken.json", "consolidated.safetensors.index.json", "config.json")
            is_shard = p.startswith("consolidated") and p.endswith(".safetensors")
            if tokenizer_only:
                if p not in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                    continue
            elif not (is_meta or is_shard):
                continue
            sz = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
            out.append({"repo": M5_REPO, "path": p, "rel_dest": p, "role": "m5", "size": sz})
        if not out:
            raise RuntimeError(f"No model files found in {M5_REPO}")
        # Download metadata/tokenizer first, then shards in sorted order
        out.sort(key=lambda x: (x["path"].endswith(".safetensors"), x["path"]))
        return out
    if model_id == "mg":
        out = []
        tree = _hf_tree(MG_REPO, token=token)
        for entry in tree:
            if entry.get("type") != "file":
                continue
            p = entry.get("path", "")
            is_meta = p in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                            "model.safetensors.index.json", "generation_config.json")
            is_shard = p.startswith("model-") and p.endswith(".safetensors")
            if tokenizer_only:
                if p not in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                    continue
            elif not (is_meta or is_shard):
                continue
            sz = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
            out.append({"repo": MG_REPO, "path": p, "rel_dest": p, "role": "mg", "size": sz})
        if not tokenizer_only:
            try:
                dtree = _hf_tree(MG_DRAFT_REPO, token=token)
                for entry in dtree:
                    if entry.get("type") != "file":
                        continue
                    p = entry.get("path", "")
                    if p not in ("config.json", "model.safetensors"):
                        continue
                    sz = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
                    out.append({"repo": MG_DRAFT_REPO, "path": p,
                                "rel_dest": os.path.join("..", "muse-glimmer-1.5-nvfp4-assistant", p),
                                "role": "mg_draft", "size": sz})
            except Exception:
                pass
        if not out:
            raise RuntimeError(f"No model files found in {MG_REPO}")
        out.sort(key=lambda x: (x["path"].endswith(".safetensors"), x["path"]))
        return out
    raise ValueError(f"unknown model_id: {model_id!r}")


def scan_folder(root, max_depth=4):
    """Scans a directory for both Qwen4-35B-A3B files and Mistral 5 Nano safetensors folders."""
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise ValueError(f"not a folder: {root}")
    qwen = {"model": "", "ngram": "", "mmproj": "", "tokenizer": ""}
    m5_dirs = []
    mg_dirs = []
    mg_draft_dirs = []
    mlx_dirs = []
    ggufs = []
    tokenizers = []
    base_depth = root.rstrip("\\/").count(os.sep)

    for d, subdirs, files in os.walk(root):
        if d.count(os.sep) - base_depth >= max_depth:
            subdirs[:] = []
        subdirs[:] = [s for s in subdirs if not s.startswith(".") and s not in ("node_modules", "__pycache__", ".git")]
        fs = set(files)
        if "consolidated.safetensors.index.json" in fs:
            has_tekken = "tekken.json" in fs
            shards = [f for f in files if f.endswith(".safetensors")]
            total_mb = sum(os.path.getsize(os.path.join(d, f)) for f in shards) / (1024 * 1024)
            m5_dirs.append({"path": d, "tekken": has_tekken, "shards": len(shards), "size_mb": round(total_mb, 1)})
        if "model.safetensors.index.json" in fs and "config.json" in fs:
            try:
                with open(os.path.join(d, "config.json"), "r", encoding="utf-8") as cf:
                    mt = (json.load(cf).get("model_type") or "").lower()
            except Exception:
                mt = ""
            if "muse_glimmer" in mt:
                shards = [f for f in files if f.endswith(".safetensors")]
                total_mb = sum(os.path.getsize(os.path.join(d, f)) for f in shards) / (1024 * 1024)
                mg_dirs.append({"path": d, "tokenizer": "tokenizer.json" in fs, "shards": len(shards), "size_mb": round(total_mb, 1)})
        if "model.safetensors" in fs and "config.json" in fs:
            try:
                with open(os.path.join(d, "config.json"), "r", encoding="utf-8") as cf:
                    cobj = json.load(cf)
                archs = cobj.get("architectures") or []
            except Exception:
                archs = []
            if any("DFlash2" in str(a) for a in archs):
                mg_draft_dirs.append({"path": d, "size_mb": round(os.path.getsize(os.path.join(d, "model.safetensors")) / (1024 * 1024), 1)})
        if "config.json" in fs and any(f.endswith(".safetensors") for f in files):
            is_cuda_only = any(md["path"] == d for md in m5_dirs) or any(md["path"] == d for md in mg_draft_dirs)
            info = inspect_mlx_dir(d)
            if info and (not is_cuda_only or info.get("bits") is not None or "mlx" in os.path.basename(d).lower()):
                # Include MLX-quantized variants even if model_type is muse_glimmer; skip raw CUDA NVFP4 if no MLX bits
                is_mg_nvfp4 = any(md["path"] == d for md in mg_dirs) and info.get("bits") is None and "mlx" not in os.path.basename(d).lower()
                if not is_mg_nvfp4:
                    mlx_dirs.append(info)
        if "tokenizer.json" in fs:
            has_tpl = "chat_template.jinja" in fs
            tokenizers.append({"path": d, "template": has_tpl})
            if not any(md["path"] == d for md in mg_dirs) and (not qwen["tokenizer"] or has_tpl):
                qwen["tokenizer"] = d
        for f in files:
            fl = f.lower()
            if fl.endswith((".gguf", ".gguf_file")):
                p = os.path.join(d, f)
                try:
                    sz_mb = os.path.getsize(p) / (1024 * 1024)
                except OSError:
                    continue
                ggufs.append({"path": p, "size_mb": round(sz_mb, 1)})
                if "engram" in fl and not qwen["ngram"]:
                    qwen["ngram"] = p
                elif "mmproj" in fl and not qwen["mmproj"]:
                    qwen["mmproj"] = p
                elif ("00001-of-" in fl or ("qwen" in fl and "engram" not in fl and "mmproj" not in fl)) and not qwen["model"]:
                    qwen["model"] = p

    return {
        "root": root,
        "qwen4": qwen,
        "m5_dirs": m5_dirs,
        "m5_model": m5_dirs[0]["path"] if m5_dirs else "",
        "mg_dirs": mg_dirs,
        "mg_model": mg_dirs[0]["path"] if mg_dirs else "",
        "mg_draft": mg_draft_dirs[0]["path"] if mg_draft_dirs else "",
        "mlx_dirs": mlx_dirs[:100],
        "gguf": ggufs[:200],
        "tokenizers": tokenizers[:50],
    }


class DownloadManager:
    """Manages one active resumable Hugging Face download per model_id in a background thread."""

    def __init__(self, on_complete=None):
        self.lock = threading.Lock()
        self.jobs = {}  # model_id -> dict + _cancel Event
        self.on_complete = on_complete

    def snapshot(self):
        with self.lock:
            return {
                k: {kk: vv for kk, vv in j.items() if not kk.startswith("_")}
                for k, j in self.jobs.items()
            }

    def start(self, model_id, dest_dir, include_vision=True, hf_token="", tokenizer_only=False, manifest=None,
              meta=None):
        """model_id: 'qwen4' / 'm5', or any job id with manifest = a function returning the file list (catalog
        variants); meta: further fields shown in the job"""
        if manifest is None and model_id not in CATALOG_META:
            raise ValueError(f"unknown model_id: {model_id}")
        dest_dir = os.path.abspath(os.path.expanduser(dest_dir))
        if not dest_dir:
            raise ValueError("destination folder is required")
        os.makedirs(dest_dir, exist_ok=True)
        with self.lock:
            cur = self.jobs.get(model_id)
            if cur and cur["status"] in ("preparing", "downloading"):
                raise RuntimeError(f"download already in progress for {model_id}")
            cancel = threading.Event()
            job = {
                "model_id": model_id,
                "dest_dir": dest_dir,
                "include_vision": bool(include_vision),
                "tokenizer_only": bool(tokenizer_only),
                "status": "preparing",
                "started": time.time(),
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_bps": 0.0,
                "eta_s": None,
                "current_file": "Fetching file list from Hugging Face...",
                "files_done": 0,
                "files_total": 0,
                "error": None,
                "_cancel": cancel,
                "_manifest": manifest,
            }
            job.update(meta or {})
            self.jobs[model_id] = job
        t = threading.Thread(
            target=self._run,
            args=(model_id, dest_dir, include_vision, hf_token, tokenizer_only, cancel),
            daemon=True,
        )
        t.start()
        return self.snapshot()[model_id]

    def cancel(self, model_id):
        with self.lock:
            j = self.jobs.get(model_id)
            if not j:
                return False
            j["_cancel"].set()
            if j["status"] in ("preparing", "downloading"):
                j["status"] = "cancelled"
                j["speed_bps"] = 0.0
                j["eta_s"] = None
            return True

    def _run(self, model_id, dest_dir, include_vision, hf_token, tokenizer_only, cancel):
        try:
            with self.lock:
                mf = self.jobs[model_id].get("_manifest")
            manifest = mf() if mf else resolve_manifest(model_id, include_vision=include_vision, token=hf_token,
                                                        tokenizer_only=tokenizer_only)
            total = sum(f["size"] for f in manifest)
            already = 0
            for f in manifest:
                dst = os.path.join(dest_dir, f["rel_dest"])
                part = dst + ".part"
                if os.path.exists(dst) and (f["size"] == 0 or os.path.getsize(dst) >= f["size"]):
                    already += os.path.getsize(dst)
                elif os.path.exists(part):
                    already += os.path.getsize(part)
            with self.lock:
                j = self.jobs[model_id]
                j["status"] = "downloading"
                j["total_bytes"] = total
                j["downloaded_bytes"] = already
                j["files_total"] = len(manifest)

            win_pts = [(time.perf_counter(), already)]
            done_files = 0
            base_bytes = 0

            for f in manifest:
                if cancel.is_set():
                    return
                dst = os.path.join(dest_dir, f["rel_dest"])
                part = dst + ".part"
                os.makedirs(os.path.dirname(dst), exist_ok=True)

                if os.path.exists(dst) and (f["size"] == 0 or os.path.getsize(dst) >= f["size"]):
                    sz = os.path.getsize(dst)
                    base_bytes += sz
                    done_files += 1
                    with self.lock:
                        self.jobs[model_id]["files_done"] = done_files
                        self.jobs[model_id]["downloaded_bytes"] = max(self.jobs[model_id]["downloaded_bytes"], base_bytes)
                    continue

                resume_at = os.path.getsize(part) if os.path.exists(part) else 0
                if f["size"] > 0 and resume_at > f["size"]:
                    os.remove(part)
                    resume_at = 0

                with self.lock:
                    self.jobs[model_id]["current_file"] = os.path.basename(f["rel_dest"])

                url = _hf_resolve_url(f["repo"], f["path"])
                extra = {"Range": f"bytes={resume_at}-"} if resume_at > 0 else None
                req = urllib.request.Request(url, headers=_hf_headers(hf_token, extra))

                try:
                    resp = _OPENER.open(req, timeout=60)
                except urllib.error.HTTPError as e:
                    if e.code == 416 and resume_at > 0:
                        # Already fully downloaded in .part
                        os.replace(part, dst)
                        base_bytes += os.path.getsize(dst)
                        done_files += 1
                        with self.lock:
                            self.jobs[model_id]["files_done"] = done_files
                        continue
                    if e.code in (401, 403):
                        raise RuntimeError(f"Hugging Face returned HTTP {e.code} for {f['repo']} — add a valid HF token if gated.")
                    raise

                with resp:
                    status = getattr(resp, "status", 200)
                    if status == 200 and resume_at > 0:
                        # Server ignored Range; restart this file cleanly
                        resume_at = 0
                    mode = "ab" if (status == 206 and resume_at > 0) else "wb"
                    file_got = resume_at
                    last_upd = 0.0
                    with open(part, mode) as out_f:
                        while True:
                            if cancel.is_set():
                                return
                            chunk = resp.read(1024 * 1024)  # 1 MiB chunks
                            if not chunk:
                                break
                            out_f.write(chunk)
                            file_got += len(chunk)
                            cur_total = base_bytes + file_got
                            now = time.perf_counter()
                            if now - last_upd >= 0.2:
                                last_upd = now
                                win_pts.append((now, cur_total))
                                while len(win_pts) > 2 and now - win_pts[1][0] >= 3.0:
                                    win_pts.pop(0)
                                dt = max(now - win_pts[0][0], 1e-6)
                                spd = max(0.0, (cur_total - win_pts[0][1]) / dt)
                                rem_b = max(0, total - cur_total)
                                eta = (rem_b / spd) if spd > 1024 else None
                                with self.lock:
                                    j = self.jobs[model_id]
                                    j["downloaded_bytes"] = cur_total
                                    j["speed_bps"] = spd
                                    j["eta_s"] = eta

                if cancel.is_set():
                    return
                os.replace(part, dst)
                base_bytes += os.path.getsize(dst)
                done_files += 1
                with self.lock:
                    j = self.jobs[model_id]
                    j["files_done"] = done_files
                    j["downloaded_bytes"] = base_bytes

            with self.lock:
                j = self.jobs[model_id]
                j["status"] = "completed"
                j["current_file"] = "Done"
                j["speed_bps"] = 0.0
                j["eta_s"] = 0.0
                j["total_bytes"] = max(j["total_bytes"], base_bytes)
                j["downloaded_bytes"] = max(j["downloaded_bytes"], base_bytes)
            if self.on_complete and not tokenizer_only:
                self.on_complete(model_id, dest_dir, include_vision)
        except Exception as e:
            with self.lock:
                j = self.jobs.get(model_id)
                if j and j["status"] != "cancelled":
                    j["status"] = "error"
                    j["error"] = str(e)
                    j["speed_bps"] = 0.0
                    j["eta_s"] = None
