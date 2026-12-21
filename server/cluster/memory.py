"""Per-node Apple Silicon memory limits and per-rank SSD KV cache parking.

Provides:
  - apply_node_memory_limits(): clamps MLX wired limit, memory limit, and cache limit
    safely within macOS max_recommended_working_set_size minus OS headroom.
  - DiskKVParker: thread-safe per-rank SSD KV session parking with strict max_bytes
    quota enforcement, LRU eviction, atomic os.replace writes, and telemetry stats().
"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
_SAFE_SID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sys_total_ram_bytes():
    """Best-effort host RAM bytes fallback when MLX device_info is unavailable."""
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return int(r.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages) * int(psize)
    except (AttributeError, ValueError, OSError):
        pass
    return 16 * GIB


def apply_node_memory_limits(ram_pct, total_ram_bytes=None, is_primary=True, wired_override_bytes=None):
    """Apply safe per-node MLX wired, memory, and cache limits before loading weights.

    Queries mx.device_info() when Metal/MLX is present; gracefully no-ops in
    non-Metal or unit-test environments while returning the computed budget dict.
    """
    pct = max(10.0, min(98.0, float(ram_pct if ram_pct is not None else 80.0)))
    reserve_bytes = (512 * MIB) if is_primary else (256 * MIB)

    mx = None
    dev_info = {}
    try:
        import mlx.core as _mx
        mx = _mx
        if hasattr(mx, "device_info"):
            dev_info = dict(mx.device_info() or {})
        elif hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            dev_info = dict(mx.metal.device_info() or {})
    except Exception:
        mx = None
        dev_info = {}

    mem_size = int(dev_info.get("memory_size") or 0)
    if total_ram_bytes and int(total_ram_bytes) > 0:
        total_bytes = int(total_ram_bytes)
    elif mem_size > 0:
        total_bytes = mem_size
    else:
        total_bytes = _sys_total_ram_bytes()

    max_rec = int(dev_info.get("max_recommended_working_set_size") or 0)
    if max_rec <= 0:
        max_rec = int(total_bytes * 0.75)

    budget_bytes = int(total_bytes * (pct / 100.0))
    max_safe_wired = max(256 * MIB, max_rec - reserve_bytes)
    if wired_override_bytes is not None and int(wired_override_bytes) > 0:
        wired_bytes = min(int(wired_override_bytes), max_safe_wired)
    else:
        wired_bytes = min(budget_bytes, max_safe_wired)
    wired_bytes = max(256 * MIB, wired_bytes)
    cache_limit_bytes = min(max(64 * MIB, budget_bytes // 4), 2 * GIB)

    applied = False
    errors = []
    if mx is not None:
        def _call_mx(fn_name, val):
            fn = getattr(mx, fn_name, None)
            if fn is None and hasattr(mx, "metal"):
                fn = getattr(mx.metal, fn_name, None)
            if fn is None:
                return False
            try:
                fn(int(val))
                return True
            except Exception as exc:
                errors.append(f"{fn_name}: {exc}")
                return False

        ok_w = _call_mx("set_wired_limit", wired_bytes)
        ok_m = _call_mx("set_memory_limit", budget_bytes)
        ok_c = _call_mx("set_cache_limit", cache_limit_bytes)
        applied = bool(ok_w or ok_m or ok_c)

    return {
        "applied": applied,
        "is_primary": bool(is_primary),
        "ram_pct": round(pct, 1),
        "total_ram_bytes": total_bytes,
        "max_recommended_working_set_bytes": max_rec,
        "reserve_bytes": reserve_bytes,
        "budget_bytes": budget_bytes,
        "wired_limit_bytes": wired_bytes,
        "cache_limit_bytes": cache_limit_bytes,
        "errors": errors,
    }


def _safe_sid(session_id):
    raw = str(session_id or "default").strip()
    clean = _SAFE_SID_RE.sub("_", raw)[:48].strip("._") or "sess"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{clean}_{digest}"


class DiskKVParker:
    """Per-rank SSD KV cache parker with strict max_bytes LRU eviction and atomic writes."""

    def __init__(self, cache_dir, max_bytes, rank=0):
        self.cache_dir = os.path.abspath(os.path.expanduser(str(cache_dir)))
        self.max_bytes = max(0, int(max_bytes or 0))
        self.rank = int(rank)
        self.lock = threading.RLock()
        self._entries = collections.OrderedDict()  # session_id -> entry dict
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._index_path = os.path.join(self.cache_dir, f"index_rank{self.rank}.json")

        if self.max_bytes > 0:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._load_index()
            self._enforce_quota()

    def _entry_filename(self, session_id):
        return f"{_safe_sid(session_id)}_rank{self.rank}.safetensors"

    def _entry_path(self, session_id):
        return os.path.join(self.cache_dir, self._entry_filename(session_id))

    def _load_index(self):
        with self.lock:
            self._entries.clear()
            self._used_bytes = 0
            if not os.path.isfile(self._index_path):
                return
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except (OSError, ValueError):
                return
            items = raw.get("entries") if isinstance(raw, dict) else []
            if not isinstance(items, list):
                return
            items.sort(key=lambda e: float(e.get("last_access") or 0.0))
            for e in items:
                if not isinstance(e, dict):
                    continue
                sid = str(e.get("session_id") or "")
                fn = str(e.get("filename") or "")
                fp = os.path.join(self.cache_dir, fn) if fn else ""
                if not sid or not fp or not os.path.isfile(fp):
                    continue
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    continue
                rec = {
                    "session_id": sid,
                    "filename": fn,
                    "size_bytes": sz,
                    "created": float(e.get("created") or time.time()),
                    "last_access": float(e.get("last_access") or time.time()),
                    "tokens": int(e.get("tokens") or 0),
                    "format": str(e.get("format") or "mlx_prompt_cache"),
                    "metadata": dict(e.get("metadata") or {}),
                }
                self._entries[sid] = rec
                self._used_bytes += sz

    def _save_index(self):
        if self.max_bytes <= 0:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        payload = {
            "rank": self.rank,
            "max_bytes": self.max_bytes,
            "updated": time.time(),
            "entries": list(self._entries.values()),
        }
        fd, tmp = tempfile.mkstemp(prefix=f".idx_r{self.rank}_", suffix=".tmp", dir=self.cache_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=1)
            os.replace(tmp, self._index_path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def _remove_file_quiet(self, filename):
        if not filename:
            return
        fp = os.path.join(self.cache_dir, filename)
        try:
            if os.path.exists(fp):
                os.remove(fp)
        except OSError:
            pass

    def _enforce_quota(self, reserve_bytes=0):
        """Evict oldest LRU entries until used_bytes + reserve_bytes <= max_bytes."""
        target = max(0, self.max_bytes - int(reserve_bytes))
        evicted_any = False
        while self._entries and self._used_bytes > target:
            _, old = self._entries.popitem(last=False)
            self._used_bytes = max(0, self._used_bytes - int(old.get("size_bytes") or 0))
            self._remove_file_quiet(old.get("filename"))
            self._evictions += 1
            evicted_any = True
        if evicted_any:
            self._save_index()

    def _write_cache_file(self, tmp_path, prompt_cache, metadata):
        """Write prompt_cache to tmp_path; returns format tag used."""
        str_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        # Primary path: mlx_lm.models.cache.save_prompt_cache
        if not isinstance(prompt_cache, (bytes, bytearray)):
            try:
                from mlx_lm.models.cache import save_prompt_cache
                save_prompt_cache(tmp_path, prompt_cache, metadata=str_meta or None)
                return "mlx_prompt_cache"
            except Exception:
                # If prompt_cache is a dict of mx.array, try mx.save_safetensors
                if isinstance(prompt_cache, dict):
                    try:
                        import mlx.core as mx
                        mx.save_safetensors(tmp_path, prompt_cache, metadata=str_meta or None)
                        return "mlx_safetensors"
                    except Exception:
                        pass
        # Fallback for raw bytes or JSON-serializable test mocks
        if isinstance(prompt_cache, (bytes, bytearray)):
            with open(tmp_path, "wb") as f:
                f.write(prompt_cache)
            return "raw_bytes"
        with open(tmp_path, "wb") as f:
            f.write(json.dumps({"cache": prompt_cache, "metadata": metadata or {}}).encode("utf-8"))
        return "json_fallback"

    def _read_cache_file(self, path, fmt):
        if fmt == "mlx_prompt_cache":
            from mlx_lm.models.cache import load_prompt_cache
            loaded = load_prompt_cache(path, return_metadata=True)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                return loaded[0], loaded[1]
            return loaded, {}
        if fmt == "mlx_safetensors":
            import mlx.core as mx
            loaded = mx.load(path, return_metadata=True)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                return loaded[0], loaded[1]
            return loaded, {}
        if fmt == "raw_bytes":
            with open(path, "rb") as f:
                return f.read(), {}
        with open(path, "rb") as f:
            obj = json.loads(f.read().decode("utf-8"))
        return obj.get("cache"), obj.get("metadata") or {}

    def park(self, session_id, prompt_cache, metadata=None, tokens=0):
        """Atomically persist a session's KV cache to SSD, enforcing max_bytes via LRU eviction."""
        if self.max_bytes <= 0 or prompt_cache is None:
            return None
        sid = str(session_id or "").strip()
        if not sid:
            return None

        os.makedirs(self.cache_dir, exist_ok=True)
        final_fn = self._entry_filename(sid)
        final_path = os.path.join(self.cache_dir, final_fn)
        # Note: mlx save_prompt_cache requires .safetensors suffix!
        fd, tmp_path = tempfile.mkstemp(prefix=f".kv_r{self.rank}_", suffix=".safetensors", dir=self.cache_dir)
        os.close(fd)
        try:
            fmt = self._write_cache_file(tmp_path, prompt_cache, metadata)
            size_bytes = os.path.getsize(tmp_path)
            if size_bytes > self.max_bytes:
                # Single cache exceeds entire node SSD quota; refuse cleanly without thrashing
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                return None

            with self.lock:
                # If replacing existing entry for same session, subtract old size first
                prev = self._entries.pop(sid, None)
                if prev is not None:
                    self._used_bytes = max(0, self._used_bytes - int(prev.get("size_bytes") or 0))
                self._enforce_quota(reserve_bytes=size_bytes)
                os.replace(tmp_path, final_path)
                now = time.time()
                rec = {
                    "session_id": sid,
                    "filename": final_fn,
                    "size_bytes": size_bytes,
                    "created": prev["created"] if prev else now,
                    "last_access": now,
                    "tokens": int(tokens or (metadata or {}).get("tokens") or 0),
                    "format": fmt,
                    "metadata": dict(metadata or {}),
                }
                self._entries[sid] = rec
                self._used_bytes += size_bytes
                self._save_index()
                return dict(rec)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            return None

    def load(self, session_id):
        """Load a parked KV cache from SSD, updating LRU access order. Returns (cache, metadata) or (None, None)."""
        sid = str(session_id or "").strip()
        if not sid or self.max_bytes <= 0:
            return None, None
        with self.lock:
            rec = self._entries.get(sid)
            if rec is None:
                self._misses += 1
                return None, None
            fp = os.path.join(self.cache_dir, rec["filename"])
            if not os.path.isfile(fp):
                self._entries.pop(sid, None)
                self._used_bytes = max(0, self._used_bytes - int(rec.get("size_bytes") or 0))
                self._misses += 1
                self._save_index()
                return None, None
            fmt = rec.get("format", "mlx_prompt_cache")
            stored_meta = dict(rec.get("metadata") or {})

        try:
            cache, file_meta = self._read_cache_file(fp, fmt)
        except Exception:
            with self.lock:
                self._misses += 1
            return None, None

        with self.lock:
            if sid in self._entries:
                self._entries[sid]["last_access"] = time.time()
                self._entries.move_to_end(sid)
                self._save_index()
            self._hits += 1
        merged_meta = dict(file_meta) if isinstance(file_meta, dict) else {}
        merged_meta.update(stored_meta)
        return cache, merged_meta

    def has(self, session_id):
        with self.lock:
            return str(session_id or "").strip() in self._entries

    def evict(self, session_id):
        """Delete a parked session from SSD. Returns freed bytes."""
        sid = str(session_id or "").strip()
        with self.lock:
            rec = self._entries.pop(sid, None)
            if rec is None:
                return 0
            freed = int(rec.get("size_bytes") or 0)
            self._used_bytes = max(0, self._used_bytes - freed)
            self._remove_file_quiet(rec.get("filename"))
            self._evictions += 1
            self._save_index()
            return freed

    def evict_all(self):
        """Remove all parked sessions for this rank. Returns freed bytes."""
        with self.lock:
            freed = 0
            while self._entries:
                _, rec = self._entries.popitem(last=False)
                freed += int(rec.get("size_bytes") or 0)
                self._remove_file_quiet(rec.get("filename"))
                self._evictions += 1
            self._used_bytes = 0
            self._save_index()
            return freed

    def set_max_bytes(self, max_bytes):
        with self.lock:
            self.max_bytes = max(0, int(max_bytes or 0))
            self._enforce_quota()

    def stats(self):
        """Return telemetry dict for Cluster UI."""
        with self.lock:
            util = (self._used_bytes / self.max_bytes * 100.0) if self.max_bytes > 0 else 0.0
            return {
                "rank": self.rank,
                "cache_dir": self.cache_dir,
                "max_bytes": self.max_bytes,
                "used_bytes": self._used_bytes,
                "utilization_pct": round(util, 1),
                "sessions_parked": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "entries": [
                    {
                        "session_id": e["session_id"],
                        "size_bytes": e["size_bytes"],
                        "tokens": e.get("tokens", 0),
                        "created": e.get("created"),
                        "last_access": e.get("last_access"),
                    }
                    for e in self._entries.values()
                ],
            }
