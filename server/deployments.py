"""Deployments, installs, API keys and workspace options: the sections of whizzfer.json besides "settings".

A deployment is a name (what clients send as `model`) + a catalog variant + an engine + setting overrides + placement.
Its engine settings resolve as: settings.py defaults <- the file's "settings" <- the install's file paths <- the preset
<- the deployment's own settings.
"""
import hmac
import os
import re
import secrets
import shutil
import threading
import time

import catalog
import settings as cfg

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
WORKSPACE_DEFAULTS = {"require_api_key": False, "models_dir": "", "session_cache_gb": 10, "engine_base_port": 8101}
CLUSTER_DEFAULTS = {"enabled": True, "control_port": 8094, "nodes": {}}
# settings that belong to the whole workspace, not to a deployment
MANAGED = ("engine_port", "ui_port", "allowed_hosts", "active_model", "hf_token")
QWEN_FILES = ("model", "ngram", "tokenizer", "mmproj")
KEY_TOUCH_S = 60  # last_used of an API key is written at most this often


def work_dir(path=None):
    return os.path.join(os.path.dirname(os.path.abspath(path or cfg.CONFIG_PATH)), ".work")


def mask(s):
    """'whz_abcd...wxyz' -> 'whz_••••wxyz'-style: first 4 + •••• + last 4"""
    if not s:
        return ""
    if len(s) <= 8:
        return s[:2] + "••••"
    return s[:4] + "••••" + s[-4:]


def _guess_models_dir(s):
    cands = []
    if s.get("model"):  # <dir>/qwen4/UD-IQ4_XS/<file>.gguf
        cands.append(os.path.dirname(os.path.dirname(os.path.dirname(s["model"]))))
    if s.get("m5_model"):  # <dir>/mistral5-nano
        cands.append(os.path.dirname(s["m5_model"].rstrip("/\\")))
    if s.get("mg_model"):  # <dir>/muse-glimmer-1.5-nvfp4
        cands.append(os.path.dirname(s["mg_model"].rstrip("/\\")))
    return cands[0].replace("\\", "/") if cands else ""


def migrate(raw):
    """(config, changed): adds deployments / installs / api_keys / workspace to a config that has none. Idempotent:
    a config that has "deployments" is only completed with missing empty sections."""
    raw = dict(raw)
    changed = False
    if "deployments" not in raw:
        s = raw.get("settings") or {}
        installs = dict(raw.get("installs") or {})
        deps, now = [], int(time.time())
        active = s.get("active_model") or "qwen4"
        if s.get("model"):
            installs.setdefault("qwen4-35b-a3b/ud-iq4_xs", {k: s[k] for k in QWEN_FILES if s.get(k)})
            deps.append({"name": "qwen4-35b", "model": "qwen4-35b-a3b", "variant": "ud-iq4_xs", "engine": "qwen4",
                         "preset": None, "settings": {}, "gpus": "auto", "autostart": active == "qwen4",
                         "created": now})
        if s.get("m5_model"):
            installs.setdefault("mistral5-nano/mxfp4", {"m5_model": s["m5_model"]})
            deps.append({"name": "mistral5-nano", "model": "mistral5-nano", "variant": "mxfp4", "engine": "m5",
                         "preset": None, "settings": {}, "gpus": "auto", "autostart": active == "m5",
                         "created": now})
        if s.get("mg_model"):
            mg_inst = {"mg_model": s["mg_model"]}
            if s.get("mg_draft"):
                mg_inst["mg_draft"] = s["mg_draft"]
            installs.setdefault("muse-glimmer-1.5-30b/nvfp4", mg_inst)
            deps.append({"name": "muse-glimmer-1.5", "model": "muse-glimmer-1.5-30b", "variant": "nvfp4", "engine": "mg",
                         "preset": None, "settings": {}, "gpus": "auto", "autostart": active == "mg",
                         "created": now})
        raw["deployments"] = deps
        raw["installs"] = installs
        raw.setdefault("workspace", dict(WORKSPACE_DEFAULTS, models_dir=_guess_models_dir(s)))
        changed = True
    for k, d in (("installs", {}), ("mlx_installs", {}), ("api_keys", []), ("workspace", dict(WORKSPACE_DEFAULTS))):
        if k not in raw:
            raw[k] = d
            changed = True
    if "cluster" not in raw or not isinstance(raw.get("cluster"), dict):
        raw["cluster"] = {"enabled": True, "control_port": 8094, "nodes": {}}
        changed = True
    else:
        cl = dict(raw["cluster"])
        cl_changed = False
        if "enabled" not in cl:
            cl["enabled"] = True
            cl_changed = True
        if "control_port" not in cl:
            cl["control_port"] = 8094
            cl_changed = True
        if "nodes" not in cl or not isinstance(cl.get("nodes"), dict):
            if isinstance(cl.get("nodes"), list):
                cl["nodes"] = {
                    str(n.get("id") or n.get("node_id") or f"node_{i}"): n
                    for i, n in enumerate(cl["nodes"]) if isinstance(n, dict)
                }
            else:
                cl["nodes"] = {}
            cl_changed = True
        if cl_changed:
            raw["cluster"] = cl
            changed = True
    raw.setdefault("settings", {})
    return raw, changed


class Store:
    """whizzfer.json's deployments / installs / api_keys / workspace, read fresh for every change (the legacy
    /api/config routes write the same file)"""

    def __init__(self, path=None):
        self.path = path or cfg.CONFIG_PATH
        self.lock = threading.RLock()
        self._cache = (None, None)  # (mtime_ns, size) -> raw
        self._key_used = {}         # key id -> last use (written to the file at most every KEY_TOUCH_S)

    # ---- file
    def raw(self):
        """the parsed file (cached by modification time; do not modify the result)"""
        try:
            st = os.stat(self.path)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return migrate({})[0]
        with self.lock:
            if self._cache[0] != sig:
                self._cache = (sig, migrate(cfg.load_raw(self.path))[0])
            return self._cache[1]

    def _write(self, raw):
        cfg.save_raw(raw, self.path)
        self._cache = (None, None)

    def backup(self):
        """copy of the file in .work before the first migration write"""
        if not os.path.exists(self.path):
            return None
        wd = work_dir(self.path)
        os.makedirs(wd, exist_ok=True)
        dst = os.path.join(wd, "whizzfer.json.bak")
        if os.path.exists(dst):
            dst = os.path.join(wd, f"whizzfer.json.{int(time.time())}.bak")
        shutil.copy2(self.path, dst)
        return dst

    def ensure_migrated(self):
        """writes the migrated file if it changed (after a backup); returns the backup path or None"""
        with self.lock:
            try:
                raw = cfg.load_raw(self.path)
            except FileNotFoundError:
                raw = {}
            new, changed = migrate(raw)
            if not changed:
                return None
            bak = self.backup()
            self._write(new)
            return bak or ""

    def _edit(self, fn):
        with self.lock:
            raw = migrate(cfg.load_raw(self.path))[0]
            res = fn(raw)
            self._write(raw)
            return res

    # ---- deployments
    def deployments(self):
        return [dict(d) for d in self.raw()["deployments"]]

    def get(self, name):
        for d in self.raw()["deployments"]:
            if d["name"] == name:
                return dict(d)
        return None

    def _check(self, d, others):
        """validated copy of a deployment record (ValueError)"""
        name = d.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ValueError("name: use 1-48 lower-case letters, digits, '.', '_' or '-', starting with a letter "
                             "or digit")
        if any(o["name"] == name for o in others):
            raise ValueError(f"name: a deployment named {name!r} already exists")
        eng_req = (d.get("engine") or "").strip()
        is_generic = catalog.is_generic_engine(eng_req)
        if is_generic:
            e = catalog.engine(eng_req)
            if not e or not e.get("available"):
                raise ValueError(f"engine: {eng_req!r} is not available")
            sv = d.get("settings") or {}
            if not isinstance(sv, dict):
                raise ValueError("settings: must be an object")
            bad = [k for k in sv if k in MANAGED]
            if bad:
                raise ValueError(f"settings: {', '.join(bad)} apply to the whole workspace, not a deployment")
            vals, errs = cfg.validate(sv, partial=True)
            if errs:
                raise ValueError("settings: " + "; ".join(errs))
            target_key = "mlx_model"
            raw_model = str(d.get("model") or "").strip()
            target_val = str(vals.get(target_key) or "").strip()
            if not target_val and raw_model and raw_model not in ("mlx-custom", "mlx-cluster"):
                target_val = raw_model
            if not target_val:
                raise ValueError(f"{target_key}: specify a Hugging Face repo ID or local MLX folder")
            model_id = raw_model if (raw_model and raw_model not in ("mlx-custom", "mlx-cluster")) else target_val
            vals[target_key] = target_val
            variant_id = str(d.get("variant") or eng_req).strip() or eng_req
            preset = d.get("preset") or None
            if preset is not None and preset not in cfg.PRESETS:
                raise ValueError(f"preset: unknown preset {preset!r} (presets: {', '.join(cfg.PRESETS)})")
            gpus = d.get("gpus", "auto")
            if gpus != "auto":
                ok_gpus = (
                    isinstance(gpus, list)
                    and len(set(gpus)) == len(gpus)
                    and all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64 for g in gpus)
                    and len(gpus) <= 1
                )
                if not ok_gpus:
                    raise ValueError(f"gpus: 'auto' or []/[0] for {eng_req}")
            rec = {"name": name, "model": model_id, "variant": variant_id, "engine": eng_req, "preset": preset,
                   "settings": vals, "gpus": gpus, "autostart": bool(d.get("autostart", False)),
                   "created": int(d.get("created") or time.time())}
            if eng_req == "mlx-cluster":
                cnodes = d.get("cluster_nodes", "auto")
                if cnodes != "auto":
                    if not isinstance(cnodes, list) or not all(isinstance(x, str) and x.strip() for x in cnodes):
                        raise ValueError("cluster_nodes: 'auto' or a list of node ID strings")
                    cnodes = [x.strip() for x in cnodes]
                par = str(d.get("parallelism") or vals.get("cluster_parallelism") or "auto").strip().lower()
                if par not in ("auto", "tp", "pp", "solo"):
                    raise ValueError(f"parallelism: must be auto, tp, pp, or solo (got {par!r})")
                mm = str(d.get("memory_mode") or vals.get("cluster_memory_mode") or "peak_ram").strip().lower()
                if mm not in ("peak_ram", "ssd_spill"):
                    raise ValueError(f"memory_mode: must be peak_ram or ssd_spill (got {mm!r})")
                rec["cluster_nodes"] = cnodes
                rec["parallelism"] = par
                rec["memory_mode"] = mm
            return rec

        m, v = catalog.variant(d.get("model"), d.get("variant"))
        if not m:
            raise ValueError(f"model: unknown model {d.get('model')!r}")
        if not v:
            raise ValueError(f"variant: {m['id']} has no variant {d.get('variant')!r} "
                             f"(variants: {', '.join(x['id'] for x in m['variants'])})")
        eng = d.get("engine") or v["engines"][0]
        if eng not in v["engines"]:
            raise ValueError(f"engine: {v['label']} runs on {', '.join(v['engines'])}, not {eng!r}")
        e = catalog.engine(eng)
        if not e or not e.get("available"):
            raise ValueError(f"engine: {eng!r} is not available" + (f" ({e['reason']})" if e and e.get("reason")
                                                                     else ""))
        sv = d.get("settings") or {}
        if not isinstance(sv, dict):
            raise ValueError("settings: must be an object")
        bad = [k for k in sv if k in MANAGED]
        if bad:
            raise ValueError(f"settings: {', '.join(bad)} apply to the whole workspace, not a deployment")
        vals, errs = cfg.validate(sv, partial=True)
        if errs:
            raise ValueError("settings: " + "; ".join(errs))
        preset = d.get("preset") or None
        if preset is not None and preset not in cfg.PRESETS:
            raise ValueError(f"preset: unknown preset {preset!r} (presets: {', '.join(cfg.PRESETS)})")
        gpus = d.get("gpus", "auto")
        need = v["memory"].get("gpus", 1)
        if gpus != "auto":
            if (not isinstance(gpus, list) or len(gpus) != need or len(set(gpus)) != len(gpus) or
                    not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64 for g in gpus)):
                raise ValueError(f"gpus: 'auto' or a list of {need} different GPU indices (main GPU first)")
        return {"name": name, "model": m["id"], "variant": v["id"], "engine": eng, "preset": preset,
                "settings": vals, "gpus": gpus, "autostart": bool(d.get("autostart", False)),
                "created": int(d.get("created") or time.time())}

    def create(self, body):
        def fn(raw):
            d = self._check(dict(body, created=None), raw["deployments"])
            raw["deployments"].append(d)
            return d
        return self._edit(fn)

    def update(self, name, patch):
        """patch: any of name, model, variant, engine, preset, settings (replaces; None values drop a key), gpus,
        autostart"""
        def fn(raw):
            deps = raw["deployments"]
            i = next((i for i, d in enumerate(deps) if d["name"] == name), None)
            if i is None:
                raise KeyError(name)
            cur = dict(deps[i])
            for k in ("name", "model", "variant", "engine", "preset", "gpus", "autostart",
                      "cluster_nodes", "parallelism", "memory_mode"):
                if k in patch:
                    cur[k] = patch[k]
            if "model" in patch and "variant" not in patch and not catalog.is_generic_engine(cur.get("engine")):
                m, v = catalog.variant(patch["model"])
                cur["variant"] = v["id"] if v else None
            if ("model" in patch or "variant" in patch) and "engine" not in patch and not catalog.is_generic_engine(cur.get("engine")):
                cur["engine"] = None
            if "settings" in patch:
                cur["settings"] = {k: v for k, v in (patch["settings"] or {}).items() if v is not None}
            d = self._check(cur, deps[:i] + deps[i + 1:])
            d["created"] = deps[i].get("created") or d["created"]
            deps[i] = d
            return d
        return self._edit(fn)

    def delete(self, name):
        def fn(raw):
            n = len(raw["deployments"])
            raw["deployments"] = [d for d in raw["deployments"] if d["name"] != name]
            if len(raw["deployments"]) == n:
                raise KeyError(name)
        self._edit(fn)

    def set_autostart_only(self, name):
        """legacy Load: this deployment starts with the UI, the others do not"""
        def fn(raw):
            for d in raw["deployments"]:
                d["autostart"] = d["name"] == name
        self._edit(fn)

    def resolve(self, d, overrides=None):
        """the engine settings of a deployment"""
        v = cfg.resolve(None, self.path)
        inst = self.raw()["installs"].get(catalog.key(d["model"], d["variant"])) or {}
        v.update({k: val for k, val in inst.items() if k in cfg.BY_KEY})
        if d.get("preset") in cfg.PRESETS:
            v.update(cfg.PRESETS[d["preset"]]["values"])
        v.update(cfg.validate(d.get("settings") or {}, partial=True)[0])
        if overrides:
            o, errs = cfg.validate(overrides, partial=True)
            if errs:
                raise ValueError("; ".join(errs))
            v.update(o)
        if d["engine"] in ("qwen4", "m5", "mg", "mlx", "mlx-cluster"):
            v["active_model"] = d["engine"]
        if d["engine"] in ("mlx", "mlx-cluster"):
            if not v.get("mlx_model"):
                v["mlx_model"] = d["model"]
            # If mlx_model matches a locally installed MLX repo_id, resolve to its local path on disk
            mlx_inst = (self.raw().get("mlx_installs") or {}).get(v["mlx_model"])
            if isinstance(mlx_inst, dict) and mlx_inst.get("path") and os.path.isdir(mlx_inst["path"]):
                v["mlx_model"] = mlx_inst["path"]
        if d["engine"] == "mlx-cluster":
            if d.get("parallelism") and "cluster_parallelism" not in (d.get("settings") or {}):
                v["cluster_parallelism"] = d["parallelism"]
            if d.get("memory_mode") and "cluster_memory_mode" not in (d.get("settings") or {}):
                v["cluster_memory_mode"] = d["memory_mode"]
        return v

    # ---- generic MLX installs
    def mlx_installs(self):
        return {k: dict(v) for k, v in (self.raw().get("mlx_installs") or {}).items()}

    def set_mlx_install(self, key, info):
        key = str(key or "").strip()
        if not key:
            raise ValueError("mlx install key is required")
        def fn(raw):
            mi = dict(raw.get("mlx_installs") or {})
            cur = dict(mi.get(key) or {})
            cur.update(info or {})
            cur.setdefault("id", key)
            mi[key] = cur
            raw["mlx_installs"] = mi
            return cur
        return self._edit(fn)

    def remove_mlx_install(self, key):
        def fn(raw):
            mi = dict(raw.get("mlx_installs") or {})
            if key not in mi:
                raise KeyError(key)
            del mi[key]
            raw["mlx_installs"] = mi
        self._edit(fn)

    # ---- installs
    def installs(self):
        return {k: dict(v) for k, v in self.raw()["installs"].items()}

    def set_install(self, vkey, paths, merge=True):
        def fn(raw):
            cur = dict(raw["installs"].get(vkey) or {}) if merge else {}
            cur.update({k: v for k, v in paths.items() if v})
            raw["installs"][vkey] = cur
            return cur
        return self._edit(fn)

    def sync_installs(self, values):
        """the legacy Setup page / scan changed file paths in "settings": mirror them into the installs and create
        the default deployment of a model that has none"""
        def fn(raw):
            out = []
            for legacy, keys in (("qwen4", QWEN_FILES), ("m5", ("m5_model",)), ("mg", ("mg_model", "mg_draft"))):
                m, v = catalog.by_legacy(legacy)
                upd = {k: values[k] for k in keys if k in values}
                if not v or not upd:
                    continue
                vkey = catalog.key(m["id"], v["id"])
                cur = dict(raw["installs"].get(vkey) or {})
                cur.update(upd)
                cur = {k: p for k, p in cur.items() if p}
                if cur:
                    raw["installs"][vkey] = cur
                    out.append(vkey)
                    if not any(d["model"] == m["id"] for d in raw["deployments"]):
                        dd = v["default_deployment"]
                        name = dd["name"]
                        if any(d["name"] == name for d in raw["deployments"]):
                            continue
                        raw["deployments"].append(self._check(
                            {"name": name, "model": m["id"], "variant": v["id"], "engine": v["engines"][0],
                             "settings": dd.get("settings") or {}, "autostart": not raw["deployments"]},
                            raw["deployments"]))
            return out
        return self._edit(fn)

    # ---- API keys
    def keys_public(self):
        out = []
        for k in self.raw()["api_keys"]:
            out.append({"id": k["id"], "label": k.get("label", ""), "masked": mask(k["key"]),
                        "created": k.get("created"), "last_used": max(k.get("last_used") or 0,
                                                                      self._key_used.get(k["id"], 0)) or None})
        return out

    def create_key(self, label="", key=None):
        label = str(label or "").strip()[:80]
        if key is not None:
            key = str(key)
            if len(key) < 8 or len(key) > 200 or any(c.isspace() for c in key) or not key.isprintable():
                raise ValueError("key: at least 8 printable characters, no spaces")
        else:
            key = "whz_" + secrets.token_urlsafe(21)

        def fn(raw):
            if any(hmac.compare_digest(k["key"].encode(), key.encode()) for k in raw["api_keys"]):
                raise ValueError("key: this key already exists")
            ids = {k["id"] for k in raw["api_keys"]}
            kid = "k_" + secrets.token_hex(2)
            while kid in ids:
                kid = "k_" + secrets.token_hex(3)
            rec = {"id": kid, "label": label, "key": key, "created": int(time.time()), "last_used": None}
            raw["api_keys"].append(rec)
            return rec
        rec = self._edit(fn)
        return {"id": rec["id"], "label": rec["label"], "masked": mask(key), "created": rec["created"],
                "last_used": None, "secret": key}

    def delete_key(self, kid):
        def fn(raw):
            n = len(raw["api_keys"])
            raw["api_keys"] = [k for k in raw["api_keys"] if k["id"] != kid]
            if len(raw["api_keys"]) == n:
                raise KeyError(kid)
        self._edit(fn)

    def check_key(self, secret):
        """id of the API key, or None"""
        if not secret:
            return None
        found = None
        for k in self.raw()["api_keys"]:
            if hmac.compare_digest(k["key"].encode(), secret.encode()):
                found = k["id"]
        if found:
            self._touch(found)
        return found

    def _touch(self, kid):
        now = time.time()
        prev = self._key_used.get(kid, 0)
        self._key_used[kid] = now
        stored = next((k.get("last_used") or 0 for k in self.raw()["api_keys"] if k["id"] == kid), 0)
        if now - max(prev if prev > stored else 0, stored) < KEY_TOUCH_S and stored:
            return

        def fn(raw):
            for k in raw["api_keys"]:
                if k["id"] == kid:
                    k["last_used"] = int(now)
        try:
            self._edit(fn)
        except (OSError, ValueError):
            pass

    # ---- workspace
    def workspace(self):
        return dict(WORKSPACE_DEFAULTS, **self.raw()["workspace"])

    def update_workspace(self, patch):
        clean = {}
        for k, val in patch.items():
            if k == "require_api_key":
                clean[k] = bool(val)
            elif k == "models_dir":
                clean[k] = str(val or "").strip()
            elif k == "session_cache_gb":
                val = float(val)
                if not 0 <= val <= 4096:
                    raise ValueError("session_cache_gb: 0 to 4096")
                clean[k] = int(val) if val == int(val) else val
            elif k == "engine_base_port":
                val = int(val)
                if not 1024 <= val <= 65000:
                    raise ValueError("engine_base_port: 1024 to 65000")
                clean[k] = val
            else:
                raise ValueError(f"unknown workspace option {k!r}")

        def fn(raw):
            raw["workspace"] = {**WORKSPACE_DEFAULTS, **(raw.get("workspace") or {}), **clean}
            return raw["workspace"]
        return self._edit(fn)

    # ---- cluster
    def cluster_get(self):
        cl = self.raw().get("cluster")
        if not isinstance(cl, dict):
            return {"enabled": True, "control_port": 8094, "nodes": {}}
        raw_nodes = cl.get("nodes")
        if isinstance(raw_nodes, dict):
            nodes_copy = {k: dict(v) if isinstance(v, dict) else v for k, v in raw_nodes.items()}
        elif isinstance(raw_nodes, list):
            nodes_copy = {
                str(n.get("id") or n.get("node_id") or f"node_{i}"): dict(n)
                for i, n in enumerate(raw_nodes) if isinstance(n, dict)
            }
        else:
            nodes_copy = {}
        return {
            "enabled": bool(cl.get("enabled", True)),
            "control_port": int(cl.get("control_port") or 8094),
            "nodes": nodes_copy,
            **{k: v for k, v in cl.items() if k not in ("enabled", "control_port", "nodes")},
        }

    def cluster_save(self, obj):
        if not isinstance(obj, dict):
            raise ValueError("cluster config must be a JSON object")

        def fn(raw):
            cur = dict(raw.get("cluster") or {})
            cur.update(obj)
            cur.setdefault("enabled", True)
            cur["control_port"] = int(cur.get("control_port") or 8094)
            if isinstance(cur.get("nodes"), list):
                cur["nodes"] = {
                    str(n.get("id") or n.get("node_id") or f"node_{i}"): n
                    for i, n in enumerate(cur["nodes"]) if isinstance(n, dict)
                }
            elif not isinstance(cur.get("nodes"), dict):
                cur["nodes"] = {}
            raw["cluster"] = cur
            return dict(cur)
        return self._edit(fn)
