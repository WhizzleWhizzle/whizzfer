"""The model catalog (server/catalog.json): families -> models -> variants, the engines that run them, how an install
maps to engine settings, and the memory estimates the fit check uses."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "catalog.json")
SCRIPTS = {
    "qwen4": "serve.py",
    "m5": "serve_m5.py",
    "mg": "serve_mg.py",
    "q35": "serve_q35.py",
    "mlx": "serve_mlx.py",
    "mlx-cluster": "serve_mlx_cluster.py",
}  # engine registry (llamacpp: reserved, not implemented)

_cache = {"mtime": None, "data": None}


def data():
    """catalog.json, re-read when it changes"""
    m = os.path.getmtime(PATH)
    if _cache["mtime"] != m:
        with open(PATH, encoding="utf-8") as f:
            _cache["data"] = json.load(f)
        _cache["mtime"] = m
    return _cache["data"]


def engines():
    return data()["engines"]


def mlx_catalog():
    return list(data().get("mlx_catalog") or [])


def mlx_catalog_entry(repo_id):
    r = str(repo_id or "").strip()
    if not r:
        return None
    for entry in mlx_catalog():
        if entry.get("repo_id") == r:
            return entry
    return None


def engine(eid):
    return engines().get(eid)


def is_generic_engine(eid):
    e = engine(eid) or {}
    return bool(e.get("generic"))


def is_python_engine(eid):
    e = engine(eid) or {}
    return bool(e.get("python_native"))


def models():
    """[(family, model)]"""
    return [(fam, m) for fam in data()["families"] for m in fam["models"]]


def model(mid):
    for _, m in models():
        if m["id"] == mid:
            return m
    return None


def variants():
    """[(model, variant)] with variant key 'model/variant'"""
    return [(m, v) for _, m in models() for v in m["variants"]]


def key(mid, vid):
    return f"{mid}/{vid}"


def variant(mid, vid=None):
    """(model, variant) by model id + variant id or by 'model/variant' key; (None, None) if unknown"""
    if vid is None and mid and "/" in mid:
        mid, vid = mid.split("/", 1)
    m = model(mid)
    if not m:
        return None, None
    for v in m["variants"]:
        if v["id"] == vid or (vid is None and len(m["variants"]) == 1):
            return m, v
    return m, None


def by_legacy(legacy_id):
    """(model, variant) of the old model ids 'qwen4' / 'm5'"""
    for m, v in variants():
        if v.get("legacy_id") == legacy_id:
            return m, v
    return None, None


def addon(m, aid):
    for a in m.get("addons", []):
        if a["id"] == aid:
            return a
    return None


def ctx_key(eid):
    e = engine(eid) or {}
    return e.get("ctx_key", "ctx")


def install_paths(entry, dest_dir):
    """settings key -> path of a downloaded variant / add-on under dest_dir"""
    return {k: os.path.normpath(os.path.join(dest_dir, rel)) for k, rel in entry.get("install", {}).items()}


def check_install(entry, paths, abspath=lambda p: p):
    """problems with an install's files (empty list = complete)"""
    probs = []
    for k, rule in entry.get("check", {}).items():
        p = abspath(paths.get(k) or "")
        if not p:
            probs.append(f"{k}: not set")
        elif rule == "gguf":
            if not os.path.isfile(p):
                probs.append(f"{k}: not found ({p})")
        elif rule.startswith("dir:"):
            if not os.path.isdir(p):
                probs.append(f"{k}: folder not found ({p})")
            else:
                miss = [f for f in rule[4:].split(",") if not os.path.exists(os.path.join(p, f))]
                if miss:
                    probs.append(f"{k}: missing {', '.join(miss)} in {p}")
    return probs


def _hf_cache_snapshot_dir(repo_id):
    """If repo_id ('owner/repo') is cached locally in Hugging Face hub cache with weights, return snapshot path."""
    r = str(repo_id or "").strip().strip("/")
    if "/" not in r or r.startswith("/") or os.path.isdir(os.path.expanduser(r)):
        return None
    hub = os.environ.get("HF_HUB_CACHE")
    if not hub:
        hf_home = os.environ.get("HF_HOME")
        hub = os.path.join(os.path.expanduser(hf_home), "hub") if hf_home else os.path.expanduser("~/.cache/huggingface/hub")
    repo_dir = os.path.join(hub, "models--" + r.replace("/", "--"))
    snaps_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps_dir):
        return None
    cands = []
    ref_main = os.path.join(repo_dir, "refs", "main")
    if os.path.isfile(ref_main):
        try:
            rev = open(ref_main, encoding="utf-8").read().strip()
            if rev:
                cands.append(os.path.join(snaps_dir, rev))
        except OSError:
            pass
    try:
        for fn in sorted(os.listdir(snaps_dir), reverse=True):
            p = os.path.join(snaps_dir, fn)
            if p not in cands and os.path.isdir(p):
                cands.append(p)
    except OSError:
        pass
    for c in cands:
        if os.path.isdir(c) and any(fn.endswith(".safetensors") for fn in os.listdir(c)):
            return c
    return None


def _dir_weights_mb(path):
    """Total size (MiB) of .safetensors files in a local model folder or HF cache snapshot, or 0 if not local."""
    if not path:
        return 0.0
    raw = str(path).strip()
    p = os.path.abspath(os.path.expanduser(raw))
    if not os.path.isdir(p):
        snap = _hf_cache_snapshot_dir(raw)
        if snap:
            p = snap
        else:
            ent = mlx_catalog_entry(raw)
            if ent and ent.get("size_bytes"):
                return float(ent["size_bytes"]) / (1024 * 1024)
            return 0.0
    tot = 0
    try:
        for fn in os.listdir(p):
            if fn.endswith(".safetensors"):
                try:
                    tot += os.path.getsize(os.path.join(p, fn))
                except OSError:
                    pass
    except OSError:
        return 0.0
    return tot / (1024 * 1024)


def estimate(v, eid, values, with_addons=()):
    """memory need of a variant at the given resolved settings: {main_mb, second_mb, ram_mb, ctx, gpus}"""
    ctx = int(values.get(ctx_key(eid)) or 0)
    if eid == "mlx":
        w_mb = _dir_weights_mb(values.get("mlx_model"))
        draft_mb = _dir_weights_mb(values.get("mlx_draft_model"))
        # Estimate KV cache (~64 KB/tok fp16, scaled by kv_bits); cap with mlx_max_kv_size if set
        kv_bits = str(values.get("mlx_kv_bits") or "none").lower()
        per_tok = 16384 if kv_bits == "4" else (32768 if kv_bits == "8" else 65536)
        eff_ctx = int(values.get("mlx_max_kv_size") or 0) or ctx or 8192
        kv_mb = (per_tok * min(eff_ctx, ctx or eff_ctx)) / 2 ** 20
        # Add ~10% runtime overhead when local weights are known; else 0 (unknown remote HF repo size)
        main = (w_mb + draft_mb) * 1.1 + kv_mb + (512 if w_mb > 0 else 0)
        return {"main_mb": round(main), "second_mb": 0, "ram_mb": 0, "ctx": ctx or 32768,
                "gpus": 1, "kv_mb": round(kv_mb), "weights_mb": round(w_mb + draft_mb),
                "weights_known": w_mb > 0}
    if eid == "mlx-cluster":
        w_mb = _dir_weights_mb(values.get("mlx_model"))
        draft_mb = _dir_weights_mb(values.get("cluster_draft_model") or values.get("mlx_draft_model"))
        kv_bits = str(values.get("mlx_kv_bits") or "none").lower()
        per_tok = 16384 if kv_bits == "4" else (32768 if kv_bits == "8" else 65536)
        eff_ctx = int(values.get("mlx_max_kv_size") or 0) or ctx or 8192
        kv_mb = (per_tok * min(eff_ctx, ctx or eff_ctx)) / 2 ** 20
        main = (w_mb + draft_mb) * 1.1 + kv_mb + (512 if w_mb > 0 else 0)
        return {"main_mb": round(main), "second_mb": 0, "ram_mb": 0, "ctx": ctx or 32768,
                "gpus": 0, "kv_mb": round(kv_mb), "weights_mb": round(w_mb + draft_mb),
                "weights_known": w_mb > 0}
    mem = v["memory"]
    per_tok = mem.get("kv_bytes_per_token", 0)
    fixed = mem.get("kv_fixed_bytes", 0)
    if eid == "qwen4":  # int8 cache / fp16 pooled keys / no MTP head (settings.py help texts)
        if values.get("kv8"):
            per_tok -= 9626
        if values.get("pool16"):
            per_tok -= 666
        if not values.get("mtp", True):
            fixed = 0
    kv_mb = (per_tok * ctx + fixed) / 2 ** 20
    second_w = mem.get("second_gpu_weights_mb", 0)
    if eid == "m5":
        # m5 uses elastic hot experts on GPU 0 that automatically yield room to KV cache;
        # dense weights + MTP + scratch need ~8.5 GiB base on GPU 0 before hot experts fill the rest.
        main = max(8500 + kv_mb, mem["weights_mb"] - second_w + mem.get("main_fixed_mb", 0))
    elif eid == "mg":
        # mg dynamically splits 52 layers across GPU 0 and GPU 1 so total weights + KV fit across both GPUs.
        if not values.get("mg_kv_fp4", True):
            per_tok = 13312
            kv_mb = (per_tok * ctx + fixed) / 2 ** 20
        df_mb = 0 if values.get("mg_dflash", True) else 1700
        total_w = mem["weights_mb"] - df_mb + kv_mb + mem.get("main_fixed_mb", 0)
        main = min(total_w, 14600)
        second_w = max(0, total_w - main)
    else:
        main = mem["weights_mb"] - second_w + mem.get("main_fixed_mb", 0) + kv_mb
    if eid == "qwen4" and not values.get("mtp", True):
        main -= 800
    second = second_w + mem.get("second_fixed_mb", 0)
    for a in with_addons:
        main += a.get("memory", {}).get("main_fixed_mb", 0)
        second += a.get("memory", {}).get("second_fixed_mb", 0)
    return {"main_mb": round(main), "second_mb": round(second), "ram_mb": mem.get("ram_mb", 0), "ctx": ctx,
            "gpus": mem.get("gpus", 1), "kv_mb": round(kv_mb)}
