"""The model catalog (server/catalog.json): families -> models -> variants, the engines that run them, how an install
maps to engine settings, and the memory estimates the fit check uses."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "catalog.json")
SCRIPTS = {"qwen4": "serve.py", "m5": "serve_m5.py", "mg": "serve_mg.py"}  # engine registry (llamacpp: reserved, not implemented)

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


def engine(eid):
    return engines().get(eid)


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


def estimate(v, eid, values, with_addons=()):
    """memory need of a variant at the given resolved settings: {main_mb, second_mb, ram_mb, ctx, gpus}"""
    mem = v["memory"]
    ctx = int(values.get(ctx_key(eid)) or 0)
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
