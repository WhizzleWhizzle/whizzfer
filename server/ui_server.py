"""Whizzfer control plane, gateway and web UI server.

Serves two local listeners (127.0.0.1 only; reverse proxy via allowed_hosts):
  - UI & control API (default 127.0.0.1:8093): serves server/ui/ (legacy UI at /legacy/), /api/*, and /v1/*
  - OpenAI-compatible gateway (default 127.0.0.1:8092): routes /v1/* to running deployment processes by `model`,
    lists serving deployments on /v1/models, and enforces API keys when workspace.require_api_key is true.

Each running deployment is a child process (serve.py / serve_m5.py, or server/dev/fake_engine.py when
WHIZZFER_FAKE_ENGINES=1) listening on an internal port (workspace.engine_base_port, default 8101+).

Legacy endpoints (/api/state, /api/load, /api/unload, /api/live, /api/config, /api/models/catalog, /api/models/scan,
/api/find, /api/setup, /api/stats, /api/tests*) are kept so the existing desktop app continues to work.
"""
import argparse
import atexit
import collections
import ctypes
import http.client
import json
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

if os.name == "nt":
    from ctypes import wintypes
else:
    wintypes = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import catalog  # noqa: E402
import deployments as dep  # noqa: E402
import hf_download as hfdl  # noqa: E402
import settings as cfg  # noqa: E402
import test_runner as tests  # noqa: E402
from cluster import planner as cl_planner  # noqa: E402
from httpguard import LOOPBACK, extract_api_key, local_request_ok, read_body, split_host  # noqa: E402

ROOT = cfg.ROOT
UI_DIR = os.path.join(HERE, "ui")
LEGACY_UI = os.path.join(UI_DIR, "legacy", "index.html")
VERSION = "1.2"
# GPU processes that are always there and do not matter
QUIET = re.compile(r"steam\.exe|EpicGamesLauncher|EOSOverlayRenderer|dwm\.exe|explorer\.exe", re.I)
WIN = os.name == "nt"
MAC = sys.platform == "darwin"
NO_WIN = subprocess.CREATE_NO_WINDOW if WIN else 0
FAKE = os.environ.get("WHIZZFER_FAKE_ENGINES", "").strip().lower() in ("1", "true", "yes", "on")
FAKE_SCRIPT = os.path.join(HERE, "dev", "fake_engine.py")

MIME = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}


# ------------------------------------------------------------------ process & hardware helpers
def kill_tree(pid):
    if not pid:
        return
    if WIN:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=NO_WIN)
    else:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            return
        deadline = time.time() + 3.0
        while time.time() < deadline:
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
            time.sleep(0.1)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass


def port_pid(port):
    """pid of the process listening on 127.0.0.1:port (netstat), or None"""
    if not WIN:
        return None
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=5,
                             creationflags=NO_WIN).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for ln in out.splitlines():
        f = ln.split()
        if len(f) >= 5 and f[1].endswith(f":{port}") and f[3] == "LISTENING":
            return int(f[4])
    return None


def _port_open(port, timeout=0.25):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", "/health")
        c.getresponse().read()
        c.close()
        return True
    except OSError:
        return False


if WIN:
    class _PE32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
            [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

    class _MS(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + \
            [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                               "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def proc_tree(root):
    if not root:
        return set()
    if MAC:
        parent = {}
        try:
            out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=2).stdout
            for ln in out.splitlines():
                parts = ln.split()
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    parent[int(parts[0])] = int(parts[1])
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return {root}
        tree, grew = {root}, True
        while grew:
            add = {c for c, p in parent.items() if p in tree and c not in tree}
            tree |= add
            grew = bool(add)
        return tree
    if not WIN:
        parent = {}
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                try:
                    s = open(f"/proc/{name}/stat", encoding="utf-8").read()
                    rp = s.rfind(")")
                    if rp >= 0:
                        ppid = int(s[rp + 2:].split()[1])
                        parent[int(name)] = ppid
                except (OSError, ValueError, IndexError):
                    continue
        except OSError:
            return {root}
        tree, grew = {root}, True
        while grew:
            add = {c for c, p in parent.items() if p in tree and c not in tree}
            tree |= add
            grew = bool(add)
        return tree
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32)]
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    parent = {}
    e = _PE32()
    e.dwSize = ctypes.sizeof(e)
    ok = k32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        parent[e.th32ProcessID] = e.th32ParentProcessID
        ok = k32.Process32NextW(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    tree, grew = {root}, True
    while grew:
        add = {c for c, p in parent.items() if p in tree and c not in tree}
        tree |= add
        grew = bool(add)
    return tree


def procs_ram_mb(pids):
    if not pids:
        return None
    if MAC:
        try:
            pid_list = ",".join(str(int(p)) for p in pids)
            out = subprocess.run(["ps", "-o", "rss=", "-p", pid_list], capture_output=True, text=True, timeout=2).stdout
            vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
            return (sum(vals) / 1024.0) if vals else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
    if not WIN:
        total_kb = 0
        any_ok = False
        for pid in pids:
            try:
                with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                    for ln in f:
                        if ln.startswith("VmRSS:"):
                            total_kb += int(ln.split()[1])
                            any_ok = True
                            break
            except (OSError, ValueError, IndexError):
                continue
        return (total_kb / 1024.0) if any_ok else None
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    total = 0
    for pid in pids:
        h = k32.OpenProcess(0x1000 | 0x0010, False, pid)
        if not h:
            continue
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            total += pmc.WorkingSetSize
        k32.CloseHandle(h)
    return total / 2 ** 20


_mac_hw_cache = {}


def _mac_sysctl(key, default=""):
    try:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return default


def _mac_chip_name():
    if "chip" not in _mac_hw_cache:
        name = _mac_sysctl("machdep.cpu.brand_string", "") or platform.processor() or "Apple Silicon"
        _mac_hw_cache["chip"] = name
    return _mac_hw_cache["chip"]


def _mac_total_mem_mb():
    if "mem_mb" not in _mac_hw_cache:
        raw = _mac_sysctl("hw.memsize", "")
        _mac_hw_cache["mem_mb"] = (int(raw) / (1024.0 * 1024.0)) if raw.isdigit() else 0.0
    return _mac_hw_cache["mem_mb"]


def _mac_wired_limit_mb(total_mb=None):
    tot = total_mb if total_mb is not None else _mac_total_mem_mb()
    raw = _mac_sysctl("iogpu.wired_limit_mb", "0")
    lim = int(raw) if raw.isdigit() else 0
    if lim > 0:
        return float(lim), lim
    # macOS default GPU wired memory limit on Apple Silicon is ~75% of unified RAM
    return round(tot * 0.75, 1), 0


def _mac_vm_stat_mb():
    """Return (total_mb, free_mb, wired_mb, active_mb) on macOS via sysctl + vm_stat."""
    tot = _mac_total_mem_mb()
    if tot <= 0:
        return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
        m_ps = re.search(r"page size of (\d+) bytes", out)
        page_sz = int(m_ps.group(1)) if m_ps else 16384
        pages = {}
        for ln in out.splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            num = v.strip().rstrip(".")
            if num.isdigit():
                pages[k.strip().lower()] = int(num)
        free_pages = (
            pages.get("pages free", 0)
            + pages.get("pages inactive", 0)
            + pages.get("pages speculative", 0)
            + pages.get("pages purgeable", 0)
        )
        wired_pages = pages.get("pages wired down", 0)
        active_pages = pages.get("pages active", 0)
        free_mb = min(tot, (free_pages * page_sz) / (1024.0 * 1024.0))
        wired_mb = (wired_pages * page_sz) / (1024.0 * 1024.0)
        active_mb = (active_pages * page_sz) / (1024.0 * 1024.0)
        return tot, free_mb, wired_mb, active_mb
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return tot, tot * 0.5, tot * 0.15, tot * 0.25


def system_ram():
    fake_ram = os.environ.get("WHIZZFER_FAKE_RAM_MB", "").strip()
    if FAKE and fake_ram.isdigit():
        tot = float(fake_ram)
        return {"total_mb": tot, "free_mb": tot * 0.72}
    if MAC:
        st = _mac_vm_stat_mb()
        if st is None:
            return None
        tot, free, _, _ = st
        if FAKE and os.environ.get("WHIZZFER_FAKE_GPUS"):
            tot = max(tot, 131072.0)
            free = max(free, 110000.0)
        return {"total_mb": round(tot, 1), "free_mb": round(free, 1), "used_mb": round(max(0.0, tot - free), 1)}
    if not WIN:
        try:
            info = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for ln in f:
                    k, v = ln.split(":", 1)
                    info[k] = float(v.strip().split()[0]) / 1024
            tot = info["MemTotal"]
            free = info.get("MemAvailable", info.get("MemFree", 0))
            if FAKE and os.environ.get("WHIZZFER_FAKE_GPUS"):
                tot = max(tot, 131072.0)
                free = max(free, 110000.0)
            return {"total_mb": tot, "free_mb": free}
        except (OSError, KeyError, ValueError):
            return None
    ms = _MS()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    tot = ms.ullTotalPhys / 2 ** 20
    free = ms.ullAvailPhys / 2 ** 20
    if FAKE and os.environ.get("WHIZZFER_FAKE_GPUS"):
        tot = max(tot, 131072.0)
        free = max(free, 110000.0)
    return {"total_mb": tot, "free_mb": free}


def dir_free_mb(path):
    if not path:
        return None
    p = os.path.abspath(os.path.expanduser(path))
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent
    try:
        return shutil.disk_usage(p).free / 2 ** 20
    except OSError:
        return None


_gpu_cache = {"t": 0.0, "v": [], "pids": None}
_gpu_lock = threading.Lock()


def _fake_gpus_spec():
    spec = os.environ.get("WHIZZFER_FAKE_GPUS", "").strip()
    if spec:
        out = []
        for i, part in enumerate(spec.split(",")):
            part = part.strip()
            if not part:
                continue
            mb = float(part)
            out.append({"index": i, "name": f"Virtual GPU {i}", "mem_used_mb": 0.0, "mem_total_mb": mb,
                        "util": 0.0, "temp_c": 42.0, "others": []})
        if out:
            return out
    return None


def gpus(engine_pids=(), max_age=1.5):
    """per GPU: name, memory, load, and the other programs using it (also returns per-pid MB when available)"""
    spec = _fake_gpus_spec() if FAKE else None
    if spec is not None:
        return [dict(g, others=[]) for g in spec]
    pids_key = frozenset(engine_pids or ())
    now = time.time()
    if now - _gpu_cache["t"] < max_age and _gpu_cache["pids"] == pids_key:
        return _gpu_cache["v"]
    with _gpu_lock:
        now = time.time()
        if now - _gpu_cache["t"] < max_age and _gpu_cache["pids"] == pids_key:
            return _gpu_cache["v"]
        res = []
        if MAC:
            st = _mac_vm_stat_mb()
            if st is not None:
                tot_mb, free_mb, wired_mb, _ = st
                budget_mb, explicit_lim = _mac_wired_limit_mb(tot_mb)
                # Report actual wired GPU/system memory against the GPU wired budget (not total RAM pressure)
                used_mb = min(budget_mb, max(0.0, wired_mb))
                res = [{
                    "index": 0,
                    "uuid": "apple-silicon-unified-0",
                    "name": _mac_chip_name(),
                    "unified": True,
                    "mem_used_mb": round(used_mb, 1),
                    "mem_total_mb": round(budget_mb, 1),
                    "system_ram_mb": round(tot_mb, 1),
                    "wired_limit_mb": explicit_lim,
                    "util": 0.0,
                    "temp_c": None,
                    "others": [],
                }]
            _gpu_cache.update(t=time.time(), v=res, pids=pids_key)
            return res
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                               creationflags=NO_WIN).stdout
            a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                               creationflags=NO_WIN).stdout
            apps = [x.split(", ") for x in a.strip().splitlines() if x.strip()]
            pid_strs = {str(x) for x in pids_key}
            for ln in q.strip().splitlines():
                parts = [x.strip() for x in ln.split(",")]
                i, uuid, name, used, tot, util = parts[:6]
                temp = float(parts[6]) if len(parts) > 6 and parts[6].replace(".", "", 1).isdigit() else None
                others = []
                for ap in apps:
                    if len(ap) < 3 or ap[0].strip() != uuid:
                        continue
                    pname = os.path.basename(ap[2].strip())
                    if QUIET.search(pname) or ap[1].strip() in pid_strs:
                        continue
                    others.append(f"{pname} (pid {ap[1].strip()})")
                res.append({"index": int(i), "name": name.replace("NVIDIA GeForce ", ""), "mem_used_mb": float(used),
                            "mem_total_mb": float(tot), "util": float(util), "temp_c": temp, "others": sorted(set(others))})
        except (OSError, ValueError, subprocess.TimeoutExpired):
            if _gpu_cache["v"]:
                return _gpu_cache["v"]
            if FAKE:
                res = [
                    {"index": 0, "name": "RTX 5070 Ti", "mem_used_mb": 0.0, "mem_total_mb": 16303.0, "util": 0.0, "temp_c": 40.0, "others": []},
                    {"index": 1, "name": "RTX 3070", "mem_used_mb": 0.0, "mem_total_mb": 8192.0, "util": 0.0, "temp_c": 38.0, "others": []},
                ]
        _gpu_cache.update(t=time.time(), v=res, pids=pids_key)
        return res


def _log_level(msg):
    lo = msg.lower()
    if any(x in lo for x in ("traceback", "error:", "failed", "exception", "fatal")):
        return "error"
    if any(x in lo for x in ("loaded in", "ready", "started on")):
        return "ok"
    if any(x in lo for x in ("warn", "another program", "slow")):
        return "warn"
    return "info"


# ------------------------------------------------------------------ deployment processes
def _log_file_for(name, store_path):
    d = os.path.join(dep.work_dir(store_path), "deployments")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{name}.json")


def _normalize_memory_mode(val):
    if val is None:
        return None
    s = str(val).strip().lower()
    if s == "peak":
        return "peak_ram"
    if s == "spill":
        return "ssd_spill"
    return s


def _normalize_cluster_payload(body):
    """Defensively normalize cluster memory_mode aliases and lift settings.cluster_nodes."""
    if not isinstance(body, dict):
        return body
    out = dict(body)
    if "memory_mode" in out and out["memory_mode"] is not None:
        out["memory_mode"] = _normalize_memory_mode(out["memory_mode"])
    if isinstance(out.get("settings"), dict):
        st = dict(out["settings"])
        if "cluster_memory_mode" in st and st["cluster_memory_mode"] is not None:
            st["cluster_memory_mode"] = _normalize_memory_mode(st["cluster_memory_mode"])
        if "cluster_nodes" in st:
            cn = st.pop("cluster_nodes")
            if "cluster_nodes" not in out or out.get("cluster_nodes") in (None, "", "auto"):
                out["cluster_nodes"] = cn
        out["settings"] = st
    return out


class DeploymentProc:
    """One child engine process for a single deployment."""

    def __init__(self, name, port, engine, values, assigned_gpus, est, store_path, session_cache_gb=10,
                 cluster_plan=None, control_url="", coordinator=None):
        self.name = name
        self.port = port
        self.engine = engine
        self.values = dict(values)
        self.assigned_gpus = list(assigned_gpus)
        self.est = dict(est)  # {main_mb, second_mb, ram_mb, ctx, gpus, kv_mb}
        self.store_path = store_path
        self.session_cache_gb = session_cache_gb
        self.cluster_plan = dict(cluster_plan) if isinstance(cluster_plan, dict) else None
        self.control_url = str(control_url or "")
        self.coordinator = coordinator
        self.proc = None
        self.started = time.time()
        self.exit_code = None
        self.loaded_s = None
        self.ready_seen = False
        self.stopped_by_user = False
        self.stopping = False
        self.error = None
        self.log = collections.deque(maxlen=600)
        self.last_status = None
        self.last_status_t = 0.0
        self.last_settings = None
        self.lock = threading.Lock()
        self._start_proc()

    def _add_log(self, msg, level=None):
        self.log.append({"t": time.time(), "level": level or _log_level(msg), "msg": msg})

    def _start_proc(self):
        sf = _log_file_for(self.name, self.store_path)
        vals = dict(self.values, engine_port=self.port)
        if len(self.assigned_gpus) >= 1 and self.engine == "qwen4":
            vals["gpu0"] = self.assigned_gpus[0]
        if len(self.assigned_gpus) >= 2 and self.engine == "qwen4":
            vals["gpu1"] = self.assigned_gpus[1]
        with open(sf, "w", encoding="utf-8") as f:
            json.dump(vals, f, indent=1)

        extra_args = []
        if self.engine == "mlx-cluster":
            plan_path = sf[:-5] + ".plan.json" if sf.endswith(".json") else sf + ".plan.json"
            plan_obj = self.cluster_plan or {"world_size": 1, "backend": "solo", "mode": "solo",
                                             "memory_mode": vals.get("cluster_memory_mode", "peak_ram")}
            with open(plan_path, "w", encoding="utf-8") as pf:
                json.dump(plan_obj, pf, indent=1)
            mem_mode = _normalize_memory_mode(plan_obj.get("memory_mode") or vals.get("cluster_memory_mode") or "peak_ram")
            par_mode = str(plan_obj.get("mode") or vals.get("cluster_parallelism") or "auto")
            world_size = int(plan_obj.get("world_size") or 1)
            backend = str(plan_obj.get("backend") or ("solo" if world_size <= 1 else "ring")).lower()
            extra_args += [
                "--cluster-plan", plan_path,
                "--deploy-id", self.name,
                "--memory-mode", mem_mode,
                "--parallelism", par_mode,
            ]
            if not FAKE:
                extra_args += [
                    "--world-size", str(world_size),
                    "--backend", backend,
                ]
            if self.control_url:
                extra_args += ["--control-url", self.control_url]
            if not FAKE and self.coordinator is not None and world_size > 1:
                worker_args = [
                    "--deploy-id", self.name,
                    "--world-size", str(world_size),
                    "--backend", backend,
                    "--model", str(vals.get("mlx_model") or ""),
                    "--memory-mode", mem_mode,
                    "--parallelism", par_mode,
                ]
                if self.control_url:
                    worker_args += ["--control-url", self.control_url]
                self._add_log(f"spawning {world_size - 1} remote cluster worker rank(s)...", "info")
                self.coordinator.spawn_remote_ranks(self.name, plan_obj, worker_args)

        if FAKE:
            cmd = [sys.executable, "-I", FAKE_SCRIPT, "--port", str(self.port), "--settings-file", sf,
                   "--model-id", self.name, "--engine", self.engine] + extra_args
            self._add_log(f"starting fake {self.engine} engine for {self.name} on internal port {self.port}", "info")
        else:
            script = (catalog.engine(self.engine) or {}).get("script") or catalog.SCRIPTS.get(self.engine)
            py_flag = "-s" if catalog.is_python_engine(self.engine) else "-I"
            cmd = [sys.executable, py_flag, os.path.join(HERE, script), "--port", str(self.port),
                   "--settings-file", sf, "--model-id", self.name] + extra_args
            self._add_log(f"starting {self.engine} engine ({script}) for {self.name} on internal port {self.port}", "info")
        env = dict(os.environ, **cfg.engine_env(vals), PYTHONUNBUFFERED="1",
                   WHIZZFER_SESSION_CACHE_GB=str(self.session_cache_gb))
        if self.engine == "mlx-cluster" and self.control_url:
            env.setdefault("WHIZZFER_RDMA_EXCHANGE_URL", self.control_url.rstrip("/") + "/api/cluster/rdma-exchange")
        if FAKE:
            env["WHIZZFER_FAKE_ENGINES"] = "1"
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env=env, creationflags=NO_WIN,
                                     start_new_session=not WIN)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._add_log(line)
                m = re.search(r"loaded in ([\d.]+) s", line)
                if m:
                    self.loaded_s = float(m.group(1))
        proc.wait()
        self.exit_code = proc.returncode
        if not self.stopped_by_user and self.exit_code not in (None, 0):
            tail = [x["msg"] for x in list(self.log)[-5:]]
            self.error = self.error or (tail[-1] if tail else f"process exited with code {self.exit_code}")
            self._add_log(f"engine exited unexpectedly (code {self.exit_code})", "error")
        self.stopping = False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def health(self, timeout=0.6):
        if not self.alive():
            return False
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                self.ready_seen = True
                return True
            return False
        except OSError:
            return False

    def state(self):
        if self.stopping:
            return "stopping"
        if self.alive():
            if self.ready_seen:
                return "ready"
            return "ready" if self.health() else "starting"
        if self.exit_code not in (None, 0) and not self.stopped_by_user:
            return "error"
        return "stopped"

    def request(self, method, path, body=None, timeout=2.5):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            hdrs = {"Connection": "close", "Host": f"127.0.0.1:{self.port}"}
            if body is not None:
                hdrs["Content-Type"] = "application/json"
            c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=hdrs)
            r = c.getresponse()
            data = r.read()
            try:
                return r.status, json.loads(data)
            except ValueError:
                return r.status, None
        except OSError:
            return None, None
        finally:
            c.close()

    def stop(self):
        with self.lock:
            if self.engine == "mlx-cluster" and self.coordinator is not None:
                try:
                    self.coordinator.stop_remote_ranks(self.name)
                except Exception:
                    pass
            if not self.alive():
                self.stopping = False
                return False
            self.stopping = True
            self.stopped_by_user = True
            kill_tree(self.proc.pid)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self.stopping = False
            self._add_log("stopped (GPU memory and RAM released)", "info")
            return True

    def allocation(self):
        """estimated/assigned VRAM per GPU and RAM for this running process"""
        g = []
        if len(self.assigned_gpus) >= 1:
            g.append({"index": self.assigned_gpus[0], "mb": self.est.get("main_mb", 0)})
        if len(self.assigned_gpus) >= 2:
            g.append({"index": self.assigned_gpus[1], "mb": self.est.get("second_mb", 0)})
        return {"gpus": g, "ram_mb": self.est.get("ram_mb", 0), "estimate": True}

    def status_snapshot(self, refresh_engine=True):
        st = self.state()
        es = None
        if st == "ready" and refresh_engine:
            now = time.time()
            if now - self.last_status_t > 0.35 or self.last_status is None:
                code, j = self.request("GET", "/api/status", timeout=1.5)
                if code == 200 and isinstance(j, dict):
                    self.last_status = j
                    self.last_status_t = now
            es = self.last_status
        elif st == "ready":
            es = self.last_status
        act = (es or {}).get("active")
        last = (es or {}).get("last") or {}
        activity = None
        if st == "ready":
            if act:
                activity = "prefill" if act.get("phase") == "prefill" else "generating"
            else:
                activity = "idle"
        decode_tps = None
        if act and act.get("predicted_per_second"):
            decode_tps = float(act["predicted_per_second"])
        elif last.get("predicted_per_second"):
            decode_tps = float(last["predicted_per_second"])
        sessions_list = (es or {}).get("sessions") or []
        totals = ((es or {}).get("session") or {}).get("totals") or (es or {}).get("totals") or {}
        return {
            "state": st,
            "activity": activity,
            "uptime_s": (time.time() - self.started) if st in ("starting", "ready", "stopping") else None,
            "loaded_s": (es or {}).get("loaded_s") or self.loaded_s,
            "decode_tps": decode_tps,
            "prefill_tps": last.get("prompt_per_second"),
            "sessions": len(sessions_list),
            "requests": totals.get("requests", 0),
            "completion_tokens": totals.get("completion_tokens", 0),
            "prompt_tokens": totals.get("prompt_tokens", 0),
            "reused_tokens": totals.get("reused_tokens", 0),
            "position": (es or {}).get("position", 0),
            "ctx": (es or {}).get("ctx") or self.est.get("ctx"),
            "mode": (es or {}).get("mode"),
            "modes": (es or {}).get("modes"),
            "can_switch": (es or {}).get("can_switch"),
            "spec": (es or {}).get("spec"),
            "drafts": (es or {}).get("drafts"),
            "mtp": (es or {}).get("mtp"),
            "mlx_active_mb": (es or {}).get("mlx_active_mb"),
            "mlx_draft_model": (es or {}).get("mlx_draft_model"),
            "engine_features": (es or {}).get("engine_features"),
            "batching": (es or {}).get("batching"),
            "drafting": (act or {}).get("drafting") or last.get("drafting"),
            "last_mode": last.get("mode"),
            "last_batch_size": last.get("batch_size"),
            "cluster": (es or {}).get("cluster"),
            "exit_code": self.exit_code if st in ("stopped", "error") else None,
            "error": self.error if st == "error" else None,
            "port": self.port if st in ("starting", "ready", "stopping") else None,
            "placement": self.allocation() if st in ("starting", "ready", "stopping") else None,
            "_raw": es,
        }


class Manager:
    """Supervises one DeploymentProc per running deployment and runs fit checks."""

    def __init__(self, store, coordinator=None, control_url=""):
        self.store = store
        self.coordinator = coordinator
        self.control_url = str(control_url or "")
        self.lock = threading.RLock()
        self.procs = {}  # deployment name -> DeploymentProc
        self.gateway_error = None
        self._last_stop_t = 0.0

    def _local_primary_node(self):
        gl = gpus(self.all_pids())
        ram = system_ram() or {"total_mb": 16384.0, "free_mb": 8192.0}
        tot_gb = (ram.get("total_mb") or 16384.0) / 1024.0
        wired_gb = (gl[0]["mem_total_mb"] / 1024.0) if (gl and gl[0].get("mem_total_mb")) else (tot_gb * 0.75)
        ws_dir = self.store.workspace().get("models_dir") or ROOT
        ssd_free_mb = dir_free_mb(ws_dir)
        ssd_free_gb = (ssd_free_mb / 1024.0) if ssd_free_mb is not None else 100.0
        chip = (gl[0].get("name") if gl else "") or (_mac_chip_name() if MAC else platform.processor() or "Local")
        return {
            "id": "primary",
            "name": platform.node() or "Primary Mac",
            "role": "primary",
            "is_primary": True,
            "online": True,
            "status": "online",
            "chip": chip,
            "ram_gb": round(tot_gb, 2),
            "ram_pct": 80.0,
            "wired_limit_gb": round(wired_gb, 2),
            "ssd_free_gb": round(ssd_free_gb, 2),
            "ssd_pct": 50.0,
            "ip": "127.0.0.1",
            "rdma_ready": False,
            "rdma_devices": [],
            "tb_ports": [],
        }

    def cluster_nodes_for_plan(self, cluster_nodes="auto"):
        nodes = []
        if self.coordinator is not None:
            try:
                st = self.coordinator.status()
                if isinstance(st, dict) and isinstance(st.get("nodes"), list):
                    nodes = [dict(n) for n in st["nodes"] if isinstance(n, dict)]
            except Exception:
                nodes = []
        if not nodes:
            saved = self.store.cluster_get().get("nodes") or []
            raw_iter = saved.values() if isinstance(saved, dict) else saved
            nodes = [dict(n) for n in raw_iter if isinstance(n, dict)]
        if not any(n.get("role") == "primary" or n.get("is_primary") for n in nodes):
            nodes.insert(0, self._local_primary_node())
        if cluster_nodes and cluster_nodes != "auto" and isinstance(cluster_nodes, list):
            wanted = {str(x).strip() for x in cluster_nodes if str(x).strip()}
            filtered = [n for n in nodes if str(n.get("id") or n.get("node_id") or "") in wanted]
            if filtered:
                # Always keep primary first if present in cluster
                prim = next((n for n in nodes if n.get("role") == "primary" or n.get("is_primary")), None)
                if prim and all((n.get("id") or n.get("node_id")) != (prim.get("id") or prim.get("node_id")) for n in filtered):
                    filtered.insert(0, prim)
                nodes = filtered
        return nodes

    def build_cluster_model_info(self, model_id, values):
        target = (values.get("mlx_model") or model_id or "").strip()
        mi = (self.store.mlx_installs()).get(target)
        resolved_path = ""
        if isinstance(mi, dict) and mi.get("path") and os.path.isdir(mi["path"]):
            resolved_path = mi["path"]
        elif target and os.path.isdir(os.path.expanduser(target)):
            resolved_path = os.path.abspath(os.path.expanduser(target))
        else:
            hf_snap = hfdl.resolve_hf_cache_path(target)
            if hf_snap:
                resolved_path = hf_snap
        if resolved_path:
            inspected = hfdl.inspect_mlx_dir(resolved_path, repo_id=(mi.get("repo_id") if isinstance(mi, dict) else target))
            if isinstance(inspected, dict):
                return inspected
            return {"name": target or os.path.basename(resolved_path), "path": resolved_path}
        cat_ent = catalog.mlx_catalog_entry(target)
        if cat_ent:
            return {
                "name": cat_ent.get("label") or target,
                "path": target,
                "size_bytes": cat_ent.get("size_bytes", 0),
                "bits": cat_ent.get("bits"),
                "is_vlm": bool(cat_ent.get("is_vlm")),
            }
        return {"name": target or "mlx-cluster", "path": target}

    def _next_port(self):
        base = int(self.store.workspace().get("engine_base_port") or 8101)
        used = {p.port for p in self.procs.values() if p.alive()}
        for port in range(base, base + 200):
            if port not in used and not _port_open(port, timeout=0.15):
                return port
        raise RuntimeError("no free internal port for the engine")

    def running_names(self):
        with self.lock:
            return [n for n, p in self.procs.items() if p.state() in ("starting", "ready", "stopping")]

    def ready_names(self):
        with self.lock:
            return [n for n, p in self.procs.items() if p.state() == "ready"]

    def get_proc(self, name):
        with self.lock:
            return self.procs.get(name)

    def rename(self, old, new):
        with self.lock:
            if old in self.procs:
                p = self.procs.pop(old)
                p.name = new
                self.procs[new] = p
        REQ_STATS.rename(old, new)

    def all_pids(self):
        pids = set()
        with self.lock:
            for p in self.procs.values():
                if p.alive():
                    pids |= proc_tree(p.proc.pid)
        return pids

    def allocations(self, exclude=None):
        """({gpu_index: [{deployment, mb}]}, [{deployment, mb}] ram)"""
        by_gpu = {}
        ram_alloc = []
        with self.lock:
            for name, p in self.procs.items():
                if name == exclude or p.state() not in ("starting", "ready", "stopping"):
                    continue
                al = p.allocation()
                for g in al["gpus"]:
                    by_gpu.setdefault(g["index"], []).append({"deployment": name, "mb": g["mb"]})
                if al["ram_mb"]:
                    ram_alloc.append({"deployment": name, "mb": al["ram_mb"]})
        return by_gpu, ram_alloc

    def gpu_snapshot(self):
        gl = [dict(g) for g in gpus(self.all_pids())]
        by_gpu, ram_alloc = self.allocations()
        for g in gl:
            allocs = by_gpu.get(g["index"], [])
            g["allocations"] = allocs
            if FAKE:
                g["mem_used_mb"] = float(sum(a["mb"] for a in allocs))
        ram = system_ram()
        if ram:
            ram = dict(ram, allocations=ram_alloc)
            if FAKE:
                ram_used = sum(a["mb"] for a in ram_alloc)
                ram["free_mb"] = max(0.0, ram["total_mb"] - ram_used - 16000.0)
        return gl, ram

    def fit_check(self, model_id, variant_id=None, engine_id=None, settings_over=None, preset=None,
                  gpus_pref="auto", exclude=None, cluster_nodes="auto", parallelism=None, memory_mode=None):
        if engine_id and catalog.is_generic_engine(engine_id):
            return self._fit_check_generic(
                model_id, engine_id, settings_over=settings_over, exclude=exclude,
                cluster_nodes=cluster_nodes, parallelism=parallelism, memory_mode=memory_mode,
            )
        m, v = catalog.variant(model_id, variant_id)
        if not m or not v:
            raise ValueError(f"unknown model/variant: {model_id}/{variant_id}")
        eid = engine_id or v["engines"][0]
        values = cfg.resolve(None, self.store.path)
        if preset in cfg.PRESETS:
            values.update(cfg.PRESETS[preset]["values"])
        if settings_over:
            o, errs = cfg.validate(settings_over, partial=True)
            if errs:
                raise ValueError("; ".join(errs))
            values.update(o)
        addons = []
        if v.get("addons") and values.get("mmproj"):
            a = catalog.addon(m, "vision")
            if a:
                addons.append(a)
        est = catalog.estimate(v, eid, values, with_addons=addons)
        need_n = est["gpus"]
        need_mbs = [est["main_mb"]] + ([est["second_mb"]] if need_n >= 2 else [])
        gl = gpus(self.all_pids())
        by_gpu, ram_alloc = self.allocations(exclude=exclude)
        ram = system_ram() or {"total_mb": 0, "free_mb": 0}
        used_ram_by_deps = sum(a["mb"] for a in ram_alloc)
        if FAKE:
            free_ram = max(0.0, ram["total_mb"] - used_ram_by_deps - 16000.0)
        else:
            free_ram = ram["free_mb"]

        free_by_idx = {}
        for g in gl:
            alloc_used = sum(a["mb"] for a in by_gpu.get(g["index"], []))
            if FAKE:
                free_by_idx[g["index"]] = max(0.0, g["mem_total_mb"] - alloc_used)
            else:
                free_by_idx[g["index"]] = max(0.0, g["mem_total_mb"] - g["mem_used_mb"])

        eng_meta = catalog.engine(eid) or {}
        if MAC and not FAKE and eng_meta.get("platform") == "cuda":
            return {
                "fits": False, "estimate": True, "level": "bad", "platform_incompatible": True,
                "need": {"gpus": [{"index": i, "mb": need_mbs[i]} for i in range(min(need_n, len(need_mbs)))],
                         "vram_mb": sum(need_mbs), "ram_mb": est["ram_mb"]},
                "free": {"gpus": [{"index": g["index"], "mb": round(free_by_idx[g["index"]]), "total_mb": round(g["mem_total_mb"]), "name": g["name"]} for g in gl],
                         "ram_mb": round(free_ram), "ram_total_mb": round(ram["total_mb"])},
                "conflicts": [], "assigned_gpus": [],
                "reason": "Requires NVIDIA CUDA GPUs (Linux/Windows); use Apple Silicon MLX instead.",
            }

        if len(gl) < need_n:
            return {
                "fits": False, "estimate": True, "level": "bad",
                "need": {"gpus": [{"index": i, "mb": need_mbs[i]} for i in range(min(need_n, len(need_mbs)))],
                         "vram_mb": sum(need_mbs), "ram_mb": est["ram_mb"]},
                "free": {"gpus": [{"index": g["index"], "mb": round(free_by_idx[g["index"]]), "total_mb": round(g["mem_total_mb"]), "name": g["name"]} for g in gl],
                         "ram_mb": round(free_ram), "ram_total_mb": round(ram["total_mb"])},
                "conflicts": [], "assigned_gpus": [],
                "reason": f"Needs {need_n} NVIDIA GPUs; {len(gl)} found.",
            }

        # choose GPU indices
        if gpus_pref and gpus_pref != "auto":
            cand = list(gpus_pref)
            chosen = cand
        else:
            # auto: prefer a free pair/set (e.g. [2, 3] on a 4-GPU host) before overlapping with running deployments
            indices = [g["index"] for g in gl]
            g_map = {g["index"]: g for g in gl}
            chosen = indices[:need_n]
            if len(indices) > need_n:
                def _fits_pair(pair):
                    return all(free_by_idx.get(pair[k], 0) >= need_mbs[k] for k in range(need_n))
                if not _fits_pair(chosen):
                    for i in range(len(indices) - need_n + 1):
                        pair = indices[i:i + need_n]
                        if _fits_pair(pair):
                            chosen = pair
                            break
                    else:
                        # try sorted by total VRAM desc
                        srt = sorted(indices, key=lambda idx: -g_map[idx]["mem_total_mb"])
                        if _fits_pair(srt[:need_n]):
                            chosen = srt[:need_n]

        conflicts = []
        lack = []
        for k, idx in enumerate(chosen):
            need_mb = need_mbs[k]
            avail = free_by_idx.get(idx, 0.0)
            if avail < need_mb:
                lack.append((idx, need_mb, avail))
                for a in by_gpu.get(idx, []):
                    if a["deployment"] not in conflicts:
                        conflicts.append(a["deployment"])

        ram_short = free_ram < est["ram_mb"]
        if ram_short:
            # any running deployment holding RAM could free it
            for a in ram_alloc:
                if a["deployment"] not in conflicts:
                    conflicts.append(a["deployment"])

        fits = (not lack) and (not ram_short)
        total_fits_empty = all(
            next((g["mem_total_mb"] for g in gl if g["index"] == chosen[k]), 0) >= need_mbs[k]
            for k in range(need_n)
        ) and (ram["total_mb"] >= est["ram_mb"] or ram["total_mb"] == 0)

        if fits:
            headroom_min = min((free_by_idx.get(chosen[k], 0) - need_mbs[k]) for k in range(need_n))
            if headroom_min < 800:
                level = "tight"
                reason = f"Tight fit · about {headroom_min / 1024:.1f} GB GPU headroom left (estimate)."
            else:
                level = "ok"
                reason = ("Fits on both GPUs" if need_n >= 2 else "Fits on one GPU") + (
                    f" + {est['ram_mb'] / 1024:.0f} GB RAM" if est["ram_mb"] >= 4000 else ""
                )
        elif not total_fits_empty:
            level = "bad"
            if ram["total_mb"] and ram["total_mb"] < est["ram_mb"]:
                reason = f"Needs ~{est['ram_mb'] / 1024:.0f} GB RAM; {ram['total_mb'] / 1024:.0f} GB installed."
            else:
                reason = f"Too large for GPU memory (~{sum(need_mbs) / 1024:.1f} GB needed)."
        elif conflicts:
            level = "tight"
            reason = f"Won't fit next to {', '.join(conflicts)}. Stop {', '.join(conflicts)} to start it."
        else:
            level = "bad"
            parts = []
            for idx, need_mb, avail in lack:
                parts.append(f"GPU {idx} needs {need_mb / 1024:.1f} GB, {avail / 1024:.1f} GB free")
            if ram_short:
                parts.append(f"RAM needs {est['ram_mb'] / 1024:.1f} GB, {free_ram / 1024:.1f} GB free")
            reason = "; ".join(parts)

        return {
            "fits": fits,
            "estimate": True,
            "level": level,
            "need": {
                "gpus": [{"index": chosen[k], "mb": need_mbs[k]} for k in range(need_n)],
                "vram_mb": sum(need_mbs),
                "ram_mb": est["ram_mb"],
                "kv_mb": est.get("kv_mb", 0),
                "ctx": est.get("ctx", 0),
            },
            "free": {
                "gpus": [{"index": g["index"], "mb": round(free_by_idx[g["index"]]), "total_mb": round(g["mem_total_mb"]), "name": g["name"]} for g in gl],
                "ram_mb": round(free_ram),
                "ram_total_mb": round(ram["total_mb"]),
            },
            "conflicts": conflicts if not fits else [],
            "assigned_gpus": chosen,
            "reason": reason,
        }

    def _fit_check_generic(self, model_id, engine_id, settings_over=None, exclude=None,
                           cluster_nodes="auto", parallelism=None, memory_mode=None):
        """Fit check for generic Python engines (mlx, mlx-cluster)."""
        values = cfg.resolve(None, self.store.path)
        if settings_over:
            o, errs = cfg.validate(settings_over, partial=True)
            if errs:
                raise ValueError("; ".join(errs))
            values.update(o)
        target = (values.get("mlx_model") or model_id or "").strip()
        mi = (self.store.mlx_installs()).get(target)
        if isinstance(mi, dict) and mi.get("path") and os.path.isdir(mi["path"]):
            values["mlx_model"] = mi["path"]
        elif target:
            hf_snap = hfdl.resolve_hf_cache_path(target)
            values["mlx_model"] = hf_snap if hf_snap else target
        draft_target = (values.get("mlx_draft_model") or "").strip()
        if draft_target:
            dmi = (self.store.mlx_installs()).get(draft_target)
            if isinstance(dmi, dict) and dmi.get("path") and os.path.isdir(dmi["path"]):
                values["mlx_draft_model"] = dmi["path"]
            else:
                dhf = hfdl.resolve_hf_cache_path(draft_target)
                if dhf:
                    values["mlx_draft_model"] = dhf

        est = catalog.estimate(None, "mlx", values)
        gl = gpus(self.all_pids())
        ram = system_ram() or {"total_mb": 0, "free_mb": 0}
        by_gpu, _ = self.allocations(exclude=exclude)
        free_by_idx = {}
        for g in gl:
            alloc_used = sum(a["mb"] for a in by_gpu.get(g["index"], []))
            free_by_idx[g["index"]] = max(0.0, g["mem_total_mb"] - (alloc_used if FAKE else g["mem_used_mb"]))
        warnings = []

        if engine_id == "mlx-cluster":
            nodes = self.cluster_nodes_for_plan(cluster_nodes=cluster_nodes)
            m_info = self.build_cluster_model_info(model_id, values)
            par = str(parallelism or values.get("cluster_parallelism") or "auto").lower()
            mm = _normalize_memory_mode(memory_mode or values.get("cluster_memory_mode") or "peak_ram")
            kv_ctx = int(values.get("mlx_max_kv_size") or 0) or int(values.get("mlx_ctx") or 32768)
            kv_bits = values.get("mlx_kv_bits")
            plan = cl_planner.plan_cluster_deployment(
                m_info, nodes, memory_mode=mm, parallelism=par, kv_ctx=kv_ctx, kv_bits=kv_bits
            )
            need_mb = round(float(plan["model"].get("total_needed_ram_gb") or 0.0) * 1024.0)
            kv_mb = round(float(plan["model"].get("kv_gb") or 0.0) * 1024.0)
            pooled_mb = round(float(plan.get("pooled_ram_gb") or 0.0) * 1024.0)
            chosen = [gl[0]["index"]] if gl else []
            return {
                "fits": bool(plan["fits"]) if mm == "peak_ram" else True,
                "estimate": True,
                "level": plan["level"],
                "unified": True,
                "wired_budget_mb": pooled_mb,
                "warnings": list(plan.get("warnings") or []),
                "suggestions": list(plan.get("suggestions") or []),
                "cluster_plan": plan,
                "need": {
                    "gpus": ([{"index": chosen[0], "mb": round((plan["ranks"][0]["est_ram_gb"] if plan.get("ranks") else 0) * 1024)}] if chosen else []),
                    "vram_mb": need_mb,
                    "ram_mb": 0,
                    "kv_mb": kv_mb,
                    "ctx": int(values.get("mlx_ctx") or 32768),
                },
                "free": {
                    "gpus": [{"index": g["index"], "mb": round(free_by_idx[g["index"]]),
                              "total_mb": round(g["mem_total_mb"]), "name": g["name"],
                              "unified": bool(g.get("unified"))} for g in gl],
                    "ram_mb": round(ram["free_mb"]),
                    "ram_total_mb": round(ram["total_mb"]),
                    "cluster_wired_mb": pooled_mb,
                },
                "conflicts": [],
                "assigned_gpus": chosen,
                "reason": plan["reason"],
            }

        # MLX on Apple Silicon (unified memory, soft warnings only — never hard-blocks)
        unified = bool(gl and gl[0].get("unified")) or MAC
        wired_budget_mb = gl[0]["mem_total_mb"] if gl else (_mac_wired_limit_mb()[0] if MAC else 0.0)
        free_gpu_mb = free_by_idx.get(gl[0]["index"], ram["free_mb"]) if gl else ram["free_mb"]
        need_mb = est["main_mb"]
        if not MAC and not FAKE:
            warnings.append("Local MLX requires Apple Silicon macOS.")
        if est.get("weights_known"):
            cl_ov = self.coordinator.overview_summary() if self.coordinator is not None else None
            cl_online = int((cl_ov or {}).get("online_count") or (cl_ov or {}).get("online_nodes") or 0)
            cl_pooled_gb = float((cl_ov or {}).get("pooled_wired_gb") or 0.0)
            if wired_budget_mb > 0 and need_mb > wired_budget_mb:
                msg = (
                    f"Estimated {need_mb / 1024:.1f} GB exceeds Apple Silicon GPU wired budget (~{wired_budget_mb / 1024:.1f} GB). "
                )
                if cl_online >= 2 and cl_pooled_gb * 1024 > need_mb:
                    msg += f"Recommended: deploy on Whizzfer Cluster ({cl_online} Macs · {cl_pooled_gb:.1f} GB pooled wired RAM)."
                else:
                    msg += "Consider a smaller quant, quantized KV cache, or Whizzfer Cluster."
                warnings.append(msg)
            elif wired_budget_mb > 0 and need_mb > wired_budget_mb * 0.72 and cl_online >= 2 and cl_pooled_gb * 1024 > need_mb:
                warnings.append(
                    f"Estimated {need_mb / 1024:.1f} GB is tight on a single Mac ({wired_budget_mb / 1024:.1f} GB wired budget) and may page under desktop load. "
                    f"Recommended: deploy on Whizzfer Cluster ({cl_online} Macs · {cl_pooled_gb:.1f} GB pooled)."
                )
            elif free_gpu_mb > 0 and need_mb > free_gpu_mb:
                warnings.append(
                    f"Estimated {need_mb / 1024:.1f} GB is above currently free memory (~{free_gpu_mb / 1024:.1f} GB); "
                    "close heavy apps or stop other deployments if macOS swaps."
                )
            elif wired_budget_mb > 0 and (wired_budget_mb - need_mb) < 2048:
                warnings.append(f"Tight unified memory headroom (~{(wired_budget_mb - need_mb) / 1024:.1f} GB left in wired GPU budget).")
        else:
            warnings.append("Remote Hugging Face repo size not cached locally yet; memory usage will depend on model quantization.")
        level = "tight" if warnings else "ok"
        reason = (warnings[0] if warnings else
                  f"Fits in Apple Silicon unified memory (~{need_mb / 1024:.1f} GB of {wired_budget_mb / 1024:.1f} GB GPU budget).")
        chosen = [gl[0]["index"]] if gl else []
        return {
            "fits": True,
            "estimate": True,
            "level": level,
            "unified": unified,
            "wired_budget_mb": round(wired_budget_mb),
            "warnings": warnings,
            "need": {
                "gpus": ([{"index": chosen[0], "mb": need_mb}] if chosen else []),
                "vram_mb": need_mb,
                "ram_mb": 0,
                "kv_mb": est.get("kv_mb", 0),
                "ctx": est.get("ctx", 32768),
            },
            "free": {
                "gpus": [{"index": g["index"], "mb": round(free_by_idx[g["index"]]),
                          "total_mb": round(g["mem_total_mb"]), "name": g["name"],
                          "unified": bool(g.get("unified"))} for g in gl],
                "ram_mb": round(ram["free_mb"]),
                "ram_total_mb": round(ram["total_mb"]),
            },
            "conflicts": [],
            "assigned_gpus": chosen,
            "reason": reason,
        }

    def start(self, name, stop_conflicts=False, tests_running=False):
        if tests_running:
            raise RuntimeError("tests are running (they use the GPUs); stop them first")
        with self.lock:
            d = self.store.get(name)
            if not d:
                raise KeyError(name)
            existing = self.procs.get(name)
            if existing and existing.state() in ("starting", "ready", "stopping"):
                raise RuntimeError(f"{name} is already {existing.state()}")
            is_generic = catalog.is_generic_engine(d["engine"])
            m, v = (None, None) if is_generic else catalog.variant(d["model"], d["variant"])
            if not is_generic:
                inst = self.store.installs().get(catalog.key(d["model"], d["variant"])) or {}
                probs = catalog.check_install(v, inst, cfg.abspath)
                if probs:
                    raise ValueError("model files missing: " + "; ".join(probs))
            if not FAKE and not catalog.is_python_engine(d["engine"]):
                dll_key = {"m5": "m5_dll", "mg": "mg_dll"}.get(d["engine"], "engine_dll")
                dll_val = self.store.resolve(d).get(dll_key, "")
                if not os.path.exists(cfg.abspath(dll_val) or "?"):
                    raise ValueError(f"engine DLL not found: {dll_val}")

            fit = self.fit_check(
                d["model"], d["variant"], d["engine"], d.get("settings"), d.get("preset"),
                d.get("gpus", "auto"), exclude=name,
                cluster_nodes=d.get("cluster_nodes", "auto"),
                parallelism=d.get("parallelism"),
                memory_mode=d.get("memory_mode"),
            )
            if not fit["fits"] and not fit["conflicts"] and not FAKE and (time.time() - self._last_stop_t) < 10.0:
                # a deployment just stopped; give Windows/CUDA a few seconds to reclaim pinned RAM and VRAM
                for _ in range(12):
                    time.sleep(0.5)
                    fit = self.fit_check(d["model"], d["variant"], d["engine"], d.get("settings"), d.get("preset"),
                                         d.get("gpus", "auto"), exclude=name)
                    if fit["fits"]:
                        break
            if not fit["fits"]:
                if fit["conflicts"] and stop_conflicts:
                    for cname in list(fit["conflicts"]):
                        cp = self.procs.get(cname)
                        if cp:
                            cp.stop()
                    if not FAKE:
                        # wait briefly for driver to free VRAM
                        for _ in range(20):
                            time.sleep(0.5)
                            fit2 = self.fit_check(d["model"], d["variant"], d["engine"], d.get("settings"),
                                                  d.get("preset"), d.get("gpus", "auto"), exclude=name)
                            if fit2["fits"]:
                                fit = fit2
                                break
                        else:
                            fit = fit2
                    else:
                        fit = self.fit_check(d["model"], d["variant"], d["engine"], d.get("settings"),
                                             d.get("preset"), d.get("gpus", "auto"), exclude=name)
                if not fit["fits"]:
                    err = RuntimeError(fit["reason"])
                    err.conflicts = fit["conflicts"]
                    err.fit = fit
                    raise err

            values = self.store.resolve(d)
            if d["engine"] == "mlx-cluster":
                cplan = fit.get("cluster_plan") or {}
                est = {
                    "main_mb": round(float((cplan.get("ranks") or [{}])[0].get("est_ram_gb") or 0.0) * 1024.0),
                    "second_mb": 0,
                    "ram_mb": 0,
                    "ctx": int(values.get("mlx_ctx") or 32768),
                    "gpus": 1 if fit.get("assigned_gpus") else 0,
                    "kv_mb": round(float((cplan.get("model") or {}).get("kv_gb") or 0.0) * 1024.0),
                }
            else:
                est = catalog.estimate(v, d["engine"], values, with_addons=(
                    [catalog.addon(m, "vision")] if (v and v.get("addons") and values.get("mmproj")) else []
                ))
            port = self._next_port()
            sc_gb = self.store.workspace().get("session_cache_gb", 10)
            proc = DeploymentProc(
                name, port, d["engine"], values, fit["assigned_gpus"], est, self.store.path,
                session_cache_gb=sc_gb,
                cluster_plan=fit.get("cluster_plan") if d["engine"] == "mlx-cluster" else None,
                control_url=self.control_url,
                coordinator=self.coordinator,
            )
            self.procs[name] = proc
            return proc

    def stop(self, name):
        with self.lock:
            p = self.procs.get(name)
            if not p:
                return False
            ok = p.stop()
            if ok:
                self._last_stop_t = time.time()
            return ok

    def stop_all(self):
        with self.lock:
            any_stopped = False
            for p in list(self.procs.values()):
                if p.stop():
                    any_stopped = True
            if any_stopped:
                self._last_stop_t = time.time()
            return any_stopped

    def restart(self, name, tests_running=False):
        self.stop(name)
        if not FAKE:
            time.sleep(0.8)
        return self.start(name, stop_conflicts=False, tests_running=tests_running)

    def dep_summary(self, d, refresh_engine=True):
        is_generic = catalog.is_generic_engine(d["engine"])
        m, v = (None, None) if is_generic else catalog.variant(d["model"], d["variant"])
        e = catalog.engine(d["engine"]) or {}
        if is_generic:
            installed = True
        else:
            inst = self.store.installs().get(catalog.key(d["model"], d["variant"])) or {}
            installed = bool(v) and not catalog.check_install(v, inst, cfg.abspath)
        p = self.get_proc(d["name"])
        if p:
            st = p.status_snapshot(refresh_engine=refresh_engine)
            raw_es = st.pop("_raw", None)
        else:
            st = {"state": "stopped", "activity": None, "uptime_s": None, "loaded_s": None, "decode_tps": None,
                  "prefill_tps": None, "sessions": 0, "requests": 0, "completion_tokens": 0, "prompt_tokens": 0,
                  "reused_tokens": 0, "position": 0, "ctx": None, "exit_code": None, "error": None, "port": None,
                  "placement": None}
            raw_es = None
        blocked = None
        if st["state"] in ("stopped", "error") and installed and v:
            try:
                fit = self.fit_check(d["model"], d["variant"], d["engine"], d.get("settings"), d.get("preset"),
                                     d.get("gpus", "auto"), exclude=d["name"])
                if not fit["fits"]:
                    blocked = {"reason": fit["reason"], "conflicts": fit["conflicts"]}
            except ValueError:
                pass
        cat_mlx = catalog.mlx_catalog_entry(d["model"]) if is_generic else None
        out_dep = {
            "name": d["name"],
            "model": d["model"],
            "model_label": m["label"] if m else ((cat_mlx or {}).get("label") or d["model"]),
            "variant": d["variant"],
            "variant_label": v["label"] if v else d["variant"],
            "variant_key": catalog.key(d["model"], d["variant"]),
            "engine": d["engine"],
            "engine_label": e.get("label", d["engine"]),
            "preset": d.get("preset"),
            "settings": d.get("settings") or {},
            "gpus": d.get("gpus", "auto"),
            "autostart": bool(d.get("autostart", False)),
            "created": d.get("created"),
            "installed": installed,
            "blocked": blocked,
            "status": st,
        }
        if d["engine"] == "mlx-cluster":
            out_dep["cluster_nodes"] = d.get("cluster_nodes", "auto")
            out_dep["parallelism"] = d.get("parallelism", "auto")
            out_dep["memory_mode"] = d.get("memory_mode", "peak_ram")
        return out_dep, raw_es

    def dep_detail(self, name):
        d = self.store.get(name)
        if not d:
            return None
        summary, _ = self.dep_summary(d)
        glob = cfg.resolve(None, self.store.path)
        resolved = self.store.resolve(d)
        overrides = {}
        for k, val in (d.get("settings") or {}).items():
            overrides[k] = {"value": val, "global": glob.get(k)}
        p = self.get_proc(name)
        live = None
        log_tail = []
        if p:
            log_tail = list(p.log)[-60:]
            if p.state() == "ready":
                code, j = p.request("GET", "/api/settings", timeout=1.5)
                if code == 200 and isinstance(j, dict):
                    live = j.get("values")
        fit = None
        try:
            fit = self.fit_check(
                d["model"], d["variant"], d["engine"], d.get("settings"), d.get("preset"),
                d.get("gpus", "auto"), exclude=name,
                cluster_nodes=d.get("cluster_nodes", "auto"),
                parallelism=d.get("parallelism"),
                memory_mode=d.get("memory_mode"),
            )
        except ValueError:
            pass
        m, v = catalog.variant(d["model"], d["variant"])
        inst = self.store.installs().get(catalog.key(d["model"], d["variant"])) or {}
        addons = []
        for aid in (v or {}).get("addons", []):
            a = catalog.addon(m, aid) if m else None
            if a:
                addons.append({"id": a["id"], "label": a["label"], "installed": not catalog.check_install(a, inst, cfg.abspath)})
        summary.update({"resolved": resolved, "overrides": overrides, "live": live, "fit": fit,
                        "log_tail": log_tail, "addons": addons})
        return summary

    def sessions(self):
        out = []
        with self.lock:
            items = [(n, p) for n, p in self.procs.items() if p.state() == "ready"]
        for name, p in items:
            code, j = p.request("GET", "/api/status", timeout=1.5)
            if code == 200 and isinstance(j, dict):
                p.last_status = j
                p.last_status_t = time.time()
                for s in j.get("sessions") or []:
                    out.append(dict(s, deployment=name))
        out.sort(key=lambda s: -(s.get("last_active") or 0))
        used = sum(int(s.get("kv_bytes") or 0) for s in out)
        return {"sessions": out, "budget_gb": self.store.workspace().get("session_cache_gb", 10), "used_bytes": used}

    def evict_sessions(self, deployment=None, sid=None, idle=False):
        with self.lock:
            if deployment:
                p = self.procs.get(deployment)
                items = [(deployment, p)] if (p and p.state() == "ready") else []
            else:
                items = [(n, p) for n, p in self.procs.items() if p.state() == "ready"]
        evicted = []
        freed = 0
        payload = {"idle": True} if idle else {"id": sid}
        for name, p in items:
            code, j = p.request("POST", "/api/sessions/evict", payload, timeout=15.0)
            if code == 200 and isinstance(j, dict):
                for eid in j.get("evicted") or []:
                    evicted.append({"deployment": name, "id": eid})
                freed += int(j.get("freed_bytes") or 0)
        return {"evicted": evicted, "freed_bytes": freed}

    def overview(self, tests_running=False):
        deps_raw = self.store.deployments()
        deps = []
        totals = {"sessions": 0, "decode_tps": 0.0, "requests": 0, "completion_tokens": 0,
                  "prompt_tokens": 0, "reused_tokens": 0}
        serving = []
        for d in deps_raw:
            s, _ = self.dep_summary(d)
            deps.append(s)
            st = s["status"]
            if st["state"] in ("starting", "ready", "stopping"):
                serving.append(d["name"])
            totals["sessions"] += st["sessions"]
            if st["activity"] in ("generating", "prefill") and st["decode_tps"]:
                totals["decode_tps"] += st["decode_tps"]
            totals["requests"] += st["requests"]
            totals["completion_tokens"] += st["completion_tokens"]
            totals["prompt_tokens"] += st["prompt_tokens"]
            totals["reused_tokens"] += st["reused_tokens"]
        gl, ram = self.gpu_snapshot()
        glob = cfg.resolve(None, self.store.path)
        ws = self.store.workspace()
        ep_port = int(glob["engine_port"])
        hosts = cfg.allowed_hosts(glob)
        host_rows = [{"host": h, "label": "Tailscale" if ".ts.net" in h else "Network"} for h in hosts]
        ep = {
            "url": f"http://127.0.0.1:{ep_port}/v1",
            "urls": [{"url": f"http://127.0.0.1:{ep_port}/v1", "label": "Local"}],
            "port": ep_port,
            "hosts": host_rows,
            "require_api_key": bool(ws.get("require_api_key")),
            "keys": len(self.store.keys_public()),
        }
        if self.gateway_error:
            ep["error"] = self.gateway_error
        cluster_ov = None
        if self.coordinator is not None:
            try:
                cluster_ov = self.coordinator.overview_summary()
            except Exception as e:
                cluster_ov = {"enabled": False, "error": str(e), "nodes": [], "online_nodes": 0}
        return {
            "version": f"whizzfer {VERSION}",
            "fake": FAKE,
            "endpoint": ep,
            "serving": serving,
            "deployments": deps,
            "gpus": gl,
            "ram": ram,
            "cluster": cluster_ov,
            "totals": totals,
            "request_stats": REQ_STATS.summary(),
            "tests_running": tests_running,
        }


# ------------------------------------------------------------------ sampler
class Sampler:
    def __init__(self, mgr):
        self.mgr = mgr
        self.samples = collections.deque(maxlen=3600)
        self.last_client = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def touch(self):
        self.last_client = time.time()

    def _loop(self):
        while True:
            time.sleep(1.0)
            if time.time() - self.last_client > 60:
                continue
            gl, ram = self.mgr.gpu_snapshot()
            deps_snap = {}
            with self.mgr.lock:
                for n, p in self.mgr.procs.items():
                    if p.state() == "ready":
                        st = p.last_status or {}
                        act = st.get("active")
                        tps = float(act["predicted_per_second"]) if act and act.get("predicted_per_second") else 0.0
                        deps_snap[n] = {"decode_tps": tps, "mem_mb": sum(g["mb"] for g in p.allocation()["gpus"])}
            pids = self.mgr.all_pids()
            self.samples.append({
                "t": time.time(),
                "gpus": [{"util": x["util"], "mem_mb": x["mem_used_mb"]} for x in gl],
                "engine_ram_mb": procs_ram_mb(pids) if pids else None,
                "deployments": deps_snap,
            })


# ------------------------------------------------------------------ setup checks & library
def pe_exports(path):
    try:
        with open(path, "rb") as f:
            d = f.read()
        pe = struct.unpack_from("<I", d, 0x3C)[0]
        if d[pe:pe + 4] != b"PE\0\0":
            return []
        nsec, optsize = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<H", d, pe + 20)[0]
        opt = pe + 24
        ddir = opt + (112 if struct.unpack_from("<H", d, opt)[0] == 0x20B else 96)
        exp_rva = struct.unpack_from("<I", d, ddir)[0]
        secs = opt + optsize

        def off(rva):
            for i in range(nsec):
                vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", d, secs + 40 * i + 8)
                if va <= rva < va + max(vsize, rawsize):
                    return rva - va + rawptr
            raise ValueError("rva outside the sections")
        e = off(exp_rva)
        n, names = struct.unpack_from("<I", d, e + 24)[0], off(struct.unpack_from("<I", d, e + 32)[0])
        out = []
        for i in range(n):
            o = off(struct.unpack_from("<I", d, names + 4 * i)[0])
            out.append(d[o:d.index(b"\0", o)].decode("ascii", "replace"))
        return out
    except (OSError, ValueError, struct.error):
        return []


def elf_exports(path):
    try:
        r = subprocess.run(["nm", "-D", "--defined-only", path], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            out = []
            for ln in r.stdout.splitlines():
                parts = ln.split()
                if parts:
                    out.append(parts[-1])
            return out
    except (OSError, subprocess.TimeoutExpired):
        pass
    return []


def lib_exports(path):
    return pe_exports(path) if WIN else elf_exports(path)


def file_info(p, gguf=False):
    p = cfg.abspath(p)
    if not p:
        return {"path": "", "ok": False, "problem": "not set"}
    if not os.path.exists(p):
        return {"path": p, "ok": False, "problem": "not found"}
    st = os.stat(p)
    info = {"path": p, "ok": True, "size_mb": st.st_size / 2 ** 20, "modified": st.st_mtime}
    if gguf:
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                info.update(ok=False, problem="not a GGUF file")
    return info


class _FallbackCoordinator:
    """Safe coordinator fallback if cluster.coordinator is unavailable or control_port is busy."""

    def __init__(self, store, models_dir_fn=None, work_dir_fn=None, error=None):
        self.store = store
        self.models_dir_fn = models_dir_fn or (lambda: store.workspace().get("models_dir") or "")
        self.work_dir_fn = work_dir_fn or (lambda: dep.work_dir(store.path))
        self.error = error
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def status(self):
        cl = self.store.cluster_get()
        raw_nodes = cl.get("nodes") or {}
        nodes = list(raw_nodes.values()) if isinstance(raw_nodes, dict) else list(raw_nodes)
        return {
            "enabled": bool(cl.get("enabled", True)),
            "running": self.running,
            "control_port": int(cl.get("control_port") or 8094),
            "nodes": nodes,
            "online_nodes": sum(1 for n in nodes if isinstance(n, dict) and n.get("online", True)),
            "error": self.error,
        }

    def overview_summary(self):
        st = self.status()
        nodes = st["nodes"]
        pooled_gb = round(sum(float(n.get("wired_limit_gb") or n.get("ram_gb") or 0) for n in nodes), 1)
        return {
            "enabled": st["enabled"],
            "running": st["running"],
            "control_port": st["control_port"],
            "node_count": len(nodes),
            "online_count": st["online_nodes"],
            "online_nodes": st["online_nodes"],
            "pooled_wired_gb": pooled_gb,
            "error": self.error,
        }

    def _unavailable(self):
        raise RuntimeError(self.error or "ClusterCoordinator module is not available")

    def create_pairing_token(self, primary_url=None):
        self._unavailable()

    def accept_worker_join(self, payload):
        self._unavailable()

    def pair_manual(self, host, port, token):
        self._unavailable()

    def update_node(self, node_id, patch):
        cl = self.store.cluster_get()
        nodes = list(cl.get("nodes") or [])
        for i, nd in enumerate(nodes):
            if str(nd.get("id") or nd.get("node_id")) == str(node_id):
                updated = dict(nd, **(patch or {}))
                nodes[i] = updated
                self.store.cluster_save({"nodes": nodes})
                return updated
        raise KeyError(node_id)

    def remove_node(self, node_id):
        cl = self.store.cluster_get()
        nodes = [nd for nd in (cl.get("nodes") or []) if str(nd.get("id") or nd.get("node_id")) != str(node_id)]
        if len(nodes) == len(cl.get("nodes") or []):
            raise KeyError(node_id)
        self.store.cluster_save({"nodes": nodes})
        return {"ok": True, "removed": node_id}

    def probe_node(self, node_id):
        self._unavailable()

    def run_link_benchmark(self, node_ids=None):
        self._unavailable()

    def push_worker_update(self, node_id):
        self._unavailable()

    def installer_script(self, primary_url, token=""):
        self._unavailable()

    def tuning_plist(self, ram_mb=0, disable_bridge0=False):
        self._unavailable()

    def worker_bundle_bytes(self):
        self._unavailable()

    def spawn_remote_ranks(self, deploy_id, plan, worker_args):
        return {"ok": True, "spawned": 0}

    def stop_remote_ranks(self, deploy_id):
        return {"ok": True, "stopped": 0}

    def handle_rdma_exchange(self, job_id, rank, size, payload_b64, timeout_s=10.0):
        self._unavailable()

    def stream_shard_file(self, repo_or_path, filename, range_hdr=None):
        self._unavailable()


def _init_cluster_coordinator(store):
    models_dir_fn = lambda: store.workspace().get("models_dir") or ""
    work_dir_fn = lambda: dep.work_dir(store.path)
    try:
        from cluster.coordinator import ClusterCoordinator
    except Exception as e:
        return _FallbackCoordinator(store, models_dir_fn=models_dir_fn, work_dir_fn=work_dir_fn,
                                    error=f"cluster.coordinator unavailable: {e}")
    try:
        coord = ClusterCoordinator(store, models_dir_fn=models_dir_fn, work_dir_fn=work_dir_fn)
        coord.start()
        return coord
    except Exception as e:
        print(f"cluster coordinator start warning (continuing without listener): {e}", flush=True)
        return _FallbackCoordinator(store, models_dir_fn=models_dir_fn, work_dir_fn=work_dir_fn, error=str(e))


def setup_report(values, coordinator=None):
    r = {"files": {}, "platform": platform.platform(), "sys_platform": sys.platform, "python": sys.version.split()[0]}
    if MAC:
        gl = gpus(set(), max_age=0)
        ram = system_ram()
        r["gpus"] = gl
        r["ram"] = ram
        r["nvidia_smi"] = False
        pk = {}
        try:
            from importlib import metadata
            for name in ("tokenizers", "jinja2", "numpy", "mlx", "mlx-lm", "mlx-vlm", "huggingface-hub"):
                try:
                    pk[name] = metadata.version(name)
                except metadata.PackageNotFoundError:
                    pk[name] = None
        except ImportError:
            pass
        r["packages"] = pk
        r["build"] = {"apple_silicon": platform.machine().lower() in ("arm64", "aarch64"),
                      "uv": bool(shutil.which("uv")), "nsh": bool(shutil.which("nsh"))}
        cl_sum = coordinator.overview_summary() if coordinator is not None else {"enabled": False, "online_nodes": 0}
        r["cluster"] = cl_sum
        tot_gb = (ram["total_mb"] / 1024.0) if ram else 0.0
        wired_budget_mb, explicit_lim = _mac_wired_limit_mb(ram["total_mb"] if ram else 0.0)
        checks = [
            ("Apple Silicon Mac", platform.machine().lower() in ("arm64", "aarch64"),
             f"{_mac_chip_name()} ({platform.machine()})"),
            ("Unified memory & GPU wired budget", tot_gb >= 16,
             f"{tot_gb:.0f} GB RAM · ~{wired_budget_mb / 1024:.1f} GB GPU wired budget"
             + (f" (iogpu.wired_limit_mb={explicit_lim})" if explicit_lim else " (macOS default ~75%)")),
            ("Local MLX packages (mlx-lm)", bool(pk.get("mlx") and pk.get("mlx-lm")),
             ", ".join(f"{k} {pk.get(k) or 'MISSING'}" for k in ("mlx", "mlx-lm", "mlx-vlm"))),
            ("Core Python packages", all(pk.get(n) for n in ("tokenizers", "jinja2")),
             ", ".join(f"{k} {pk.get(k) or 'MISSING'}" for k in ("tokenizers", "jinja2", "numpy"))),
            ("Whizzfer Cluster (multi-Mac)", bool(cl_sum.get("enabled")),
             f"{cl_sum.get('online_nodes', 1)} online node(s)"
             + (f" · {cl_sum.get('pooled_wired_gb', 0):.1f} GB pooled wired RAM" if cl_sum.get("pooled_wired_gb") else "")),
        ]
        r["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
        return r
    r["files"]["model"] = file_info(values["model"], gguf=True)
    r["files"]["ngram"] = file_info(values["ngram"], gguf=True)
    if values.get("mmproj"):
        r["files"]["mmproj"] = file_info(values["mmproj"], gguf=True)
    td = cfg.abspath(values["tokenizer"])
    miss = [f for f in ("tokenizer.json", "chat_template.jinja") if not td or not os.path.exists(os.path.join(td, f))]
    r["files"]["tokenizer"] = {"path": td, "ok": bool(td) and not miss,
                               "problem": ("not set" if not td else "missing " + ", ".join(miss)) if miss else None}
    dll = file_info(values["engine_dll"])
    if dll["ok"]:
        ex = set(lib_exports(dll["path"]))
        dll["features"] = {"drafting_switch": "mdl_spec_set" in ex, "long_context_options": "mdl_create4" in ex,
                           "all_settings": "mdl_create_kv" in ex, "vision": "mdl_prefill_mm" in ex,
                           "multi_session": "mdl_sess_save" in ex}
    r["files"]["engine_dll"] = dll
    r["files"]["engine_exe"] = file_info(values["engine_exe"])
    m5_dir = cfg.abspath(values.get("m5_model", ""))
    m5_idx = os.path.join(m5_dir, "consolidated.safetensors.index.json") if m5_dir else ""
    m5_tok = os.path.join(m5_dir, "tekken.json") if m5_dir else ""
    r["files"]["m5_model"] = {
        "path": m5_dir,
        "ok": bool(m5_dir and os.path.exists(m5_idx) and os.path.exists(m5_tok)),
        "problem": None if (m5_dir and os.path.exists(m5_idx) and os.path.exists(m5_tok))
        else ("not set" if not m5_dir else "missing consolidated.safetensors.index.json or tekken.json"),
    }
    r["files"]["m5_dll"] = file_info(values.get("m5_dll", ""))
    mg_dir = cfg.abspath(values.get("mg_model", ""))
    mg_idx = os.path.join(mg_dir, "model.safetensors.index.json") if mg_dir else ""
    mg_tok = os.path.join(mg_dir, "tokenizer.json") if mg_dir else ""
    r["files"]["mg_model"] = {
        "path": mg_dir,
        "ok": bool(mg_dir and os.path.exists(mg_idx) and os.path.exists(mg_tok)),
        "problem": None if (mg_dir and os.path.exists(mg_idx) and os.path.exists(mg_tok))
        else ("not set" if not mg_dir else "missing model.safetensors.index.json or tokenizer.json"),
    }
    r["files"]["mg_dll"] = file_info(values.get("mg_dll", ""))
    gl = []
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                           creationflags=NO_WIN)
        for ln in q.stdout.strip().splitlines():
            f = [x.strip() for x in ln.split(",")]
            if len(f) >= 6:
                gl.append({"index": int(f[0]), "name": f[1], "mem_total_mb": float(f[2]), "mem_used_mb": float(f[3]),
                           "driver": f[4], "compute_cap": f[5]})
        r["nvidia_smi"] = q.returncode == 0
    except (OSError, subprocess.TimeoutExpired, ValueError):
        r["nvidia_smi"] = False
    r["gpus"] = gl
    r["ram"] = system_ram()
    pk = {}
    try:
        from importlib import metadata
        for name in ("tokenizers", "jinja2", "numpy"):
            try:
                pk[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pk[name] = None
    except ImportError:
        pass
    r["packages"] = pk
    cuda = os.environ.get("CUDA_PATH", "")
    if WIN:
        nvcc_ok = bool(cuda and os.path.exists(os.path.join(cuda, "bin", "nvcc.exe")))
        cc_ok = os.path.exists(os.path.expandvars(
            r"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"))
    else:
        nvcc_bin = (os.path.join(cuda, "bin", "nvcc") if cuda and os.path.exists(os.path.join(cuda, "bin", "nvcc"))
                    else shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc",
                                                                   os.path.expanduser("~/cuda/bin/nvcc"))
                                                       if os.path.exists(p)), None))
        nvcc_ok = bool(nvcc_bin)
        if nvcc_bin and not cuda:
            cuda = os.path.dirname(os.path.dirname(nvcc_bin))
        cc_ok = bool(shutil.which("g++") or shutil.which("clang++"))
    r["build"] = {"cuda_path": cuda, "nvcc": nvcc_ok, "vswhere": cc_ok}
    checks = []
    checks.append(("Two NVIDIA GPUs", len(gl) >= 2,
                   f"{len(gl)} found" + ("" if len(gl) >= 2 else ": both Whizzfer engines need two GPUs")))
    vram = sum(g["mem_total_mb"] for g in gl[:2]) / 1024 if gl else 0
    checks.append(("About 22 GB of VRAM on the two GPUs", vram >= 21.5,
                   f"{vram:.1f} GB on GPUs 0 and 1 (weights ~19-21 GB plus caches)"))
    caps = [g["compute_cap"] for g in gl[:2]]
    built = {"8.6", "12.0"}
    checks.append(("GPU architecture the engine is built for", all(c in built for c in caps) if caps else False,
                   f"compute capability {', '.join(caps) or '?'}; build targets 8.6 and 12.0"))
    ram_gb = r["ram"]["total_mb"] / 1024 if r["ram"] else 0
    checks.append(("About 32 GB of RAM or more", ram_gb >= 30, f"{ram_gb:.0f} GB"))
    checks.append(("Python packages", all(pk.get(n) for n in ("tokenizers", "jinja2")),
                   ", ".join(f"{k} {v or 'MISSING'}" for k, v in pk.items())))
    r["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
    return r


def repo_info():
    info = {"commit": None, "repo_url": None}
    g = os.path.join(ROOT, ".git")
    try:
        head = open(os.path.join(g, "HEAD"), encoding="utf-8").read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            p = os.path.join(g, *ref.split("/"))
            if os.path.exists(p):
                info["commit"] = open(p, encoding="utf-8").read().strip()
            elif os.path.exists(os.path.join(g, "packed-refs")):
                for ln in open(os.path.join(g, "packed-refs"), encoding="utf-8"):
                    if ln.strip().endswith(" " + ref):
                        info["commit"] = ln.split()[0]
        else:
            info["commit"] = head
        m = re.search(r'\[remote "origin"\][^\[]*?url\s*=\s*(\S+)', open(os.path.join(g, "config"), encoding="utf-8").read())
        if m:
            url = m.group(1)
            url = re.sub(r"^git@([^:]+):", r"https://\1/", url)
            url = re.sub(r"\.git$", "", re.sub(r"https://[^@/]+@", "https://", url))
            info["repo_url"] = url if url.startswith("https://") else None
    except OSError:
        pass
    return info


def models_library(store, mgr, dl_mgr):
    dls = dl_mgr.snapshot()
    installs = store.installs()
    deps = store.deployments()
    engs = catalog.engines()
    gl, ram = mgr.gpu_snapshot()
    ws = store.workspace()
    models_dir = ws.get("models_dir") or ""
    families_out = []
    for fam in catalog.data()["families"]:
        models_out = []
        for m in fam["models"]:
            variants_out = []
            for v in m["variants"]:
                vkey = catalog.key(m["id"], v["id"])
                inst = installs.get(vkey) or {}
                probs = catalog.check_install(v, inst, cfg.abspath)
                installed = not probs
                used_by = [d["name"] for d in deps if d["model"] == m["id"] and d["variant"] == v["id"]]
                fit = mgr.fit_check(m["id"], v["id"], v["engines"][0])
                dl = dls.get(vkey) or (dls.get(v["legacy_id"]) if v.get("legacy_id") else None)
                variants_out.append({
                    "id": v["id"],
                    "key": vkey,
                    "label": v["label"],
                    "format": v.get("format", ""),
                    "size_bytes": v.get("size_bytes", 0),
                    "dest_subdir": v.get("dest_subdir", v["id"]),
                    "engines": [dict(engs[eid], id=eid) for eid in v["engines"] if eid in engs],
                    "installed": installed,
                    "install_paths": inst,
                    "problems": probs if inst else [],
                    "used_by": used_by,
                    "fit": {
                        "fits": fit["fits"], "level": fit["level"], "reason": fit["reason"],
                        "need": fit["need"], "platform_incompatible": bool(fit.get("platform_incompatible")),
                    },
                    "download": dl,
                    "default_deployment": v.get("default_deployment"),
                })
            addons_out = []
            for a in m.get("addons", []):
                # check addon install inside any variant install of this model
                a_paths = {}
                a_ok = False
                for v in m["variants"]:
                    inst = installs.get(catalog.key(m["id"], v["id"])) or {}
                    if not catalog.check_install(a, inst, cfg.abspath):
                        a_paths = {k: inst[k] for k in a.get("check", {}) if k in inst}
                        a_ok = True
                        break
                akey = f"{m['id']}/addon:{a['id']}"
                addons_out.append({
                    "id": a["id"],
                    "key": akey,
                    "label": a["label"],
                    "size_bytes": a.get("size_bytes", 0),
                    "installed": a_ok,
                    "install_paths": a_paths,
                    "download": dls.get(akey),
                    "memory": a.get("memory"),
                })
            models_out.append({
                "id": m["id"],
                "label": m["label"],
                "publisher": m.get("publisher", fam.get("publisher", "")),
                "license": m.get("license", ""),
                "modalities": m.get("modalities", ["text"]),
                "params": m.get("params", ""),
                "context_max": m.get("context_max"),
                "description": m.get("description", ""),
                "platform": m.get("platform", fam.get("platform", "cuda")),
                "variants": variants_out,
                "addons": addons_out,
            })
        families_out.append({"id": fam["id"], "label": fam["label"], "publisher": fam.get("publisher", ""),
                             "platform": fam.get("platform", "cuda"), "models": models_out})
    # ---- Apple Silicon MLX models: merge store.mlx_installs + auto-discovered HF cache + curated mlx_catalog
    mlx_catalog_by_repo = {e["repo_id"]: e for e in catalog.mlx_catalog() if e.get("repo_id")}
    cl_ov = mgr.coordinator.overview_summary() if mgr.coordinator is not None else None
    cl_online = int((cl_ov or {}).get("online_count") or (cl_ov or {}).get("online_nodes") or 0)
    cl_pooled_gb = float((cl_ov or {}).get("pooled_wired_gb") or 0.0)
    local_wired_gb = (gl[0]["mem_total_mb"] / 1024.0) if (gl and gl[0].get("mem_total_mb")) else (
        (_mac_wired_limit_mb()[0] / 1024.0) if MAC else 0.0
    )

    def _mlx_fit_meta(size_bytes, cat_entry=None):
        w_gb = (float(size_bytes or 0) / (1024.0 ** 3))
        # ~10% runtime overhead + ~0.8 GB baseline KV
        est_gb = round(w_gb * 1.1 + (0.6 if w_gb > 0 else 0.0), 1)
        role = (cat_entry or {}).get("role") or ("draft" if 0 < w_gb <= 1.2 else "chat")
        rec_eng = (cat_entry or {}).get("recommended_engine") or (
            "mlx-cluster" if (local_wired_gb > 0 and est_gb > local_wired_gb * 0.72) else "mlx"
        )
        if not MAC and not FAKE:
            fit_local = {"fits": False, "level": "bad", "est_gb": est_gb,
                         "reason": "Requires Apple Silicon macOS (Metal / MLX)."}
        elif w_gb <= 0:
            fit_local = {"fits": True, "level": "ok", "est_gb": 0.0,
                         "reason": "Apple Silicon MLX (size determined on download)."}
        elif local_wired_gb > 0 and est_gb > local_wired_gb:
            if cl_online >= 2 and cl_pooled_gb >= est_gb:
                fit_local = {"fits": False, "level": "tight", "est_gb": est_gb,
                             "reason": f"~{est_gb:.1f} GB exceeds single-Mac {local_wired_gb:.1f} GB wired — fits on {cl_online}-Mac Cluster ({cl_pooled_gb:.1f} GB pooled)."}
            else:
                fit_local = {"fits": False, "level": "bad", "est_gb": est_gb,
                             "reason": f"Needs ~{est_gb:.1f} GB; single-Mac wired budget is {local_wired_gb:.1f} GB."}
        elif local_wired_gb > 0 and est_gb > local_wired_gb * 0.72:
            if cl_online >= 2 and cl_pooled_gb >= est_gb:
                fit_local = {"fits": True, "level": "tight", "est_gb": est_gb,
                             "reason": f"Tight solo (~{est_gb:.1f} / {local_wired_gb:.1f} GB wired) · fits cleanly on {cl_online}-Mac Cluster ({cl_pooled_gb:.1f} GB pooled)."}
            else:
                fit_local = {"fits": True, "level": "tight", "est_gb": est_gb,
                             "reason": f"Tight on single Mac (~{est_gb:.1f} / {local_wired_gb:.1f} GB wired); close heavy apps or use Cluster."}
        else:
            fit_local = {"fits": True, "level": "ok", "est_gb": est_gb,
                         "reason": f"Fits on this Mac (~{est_gb:.1f} / {local_wired_gb:.1f} GB wired)."}
        fit_cluster = None
        if cl_online >= 2 and cl_pooled_gb > 0:
            if w_gb <= 0 or est_gb <= cl_pooled_gb * 0.9:
                fit_cluster = {"fits": True, "level": "ok", "est_gb": est_gb,
                               "reason": f"Fits on {cl_online}-Mac Cluster (~{est_gb:.1f} / {cl_pooled_gb:.1f} GB pooled)."}
            elif est_gb <= cl_pooled_gb:
                fit_cluster = {"fits": True, "level": "tight", "est_gb": est_gb,
                               "reason": f"Tight on {cl_online}-Mac Cluster (~{est_gb:.1f} / {cl_pooled_gb:.1f} GB pooled)."}
            else:
                fit_cluster = {"fits": False, "level": "bad", "est_gb": est_gb,
                               "reason": f"Needs ~{est_gb:.1f} GB; Cluster pooled wired RAM is {cl_pooled_gb:.1f} GB (SSD Spill required)."}
        return role, rec_eng, fit_local, fit_cluster

    def _enrich_mlx_item(item, source, installed):
        rk = item.get("repo_id") or item.get("key") or item.get("id") or ""
        cat = mlx_catalog_by_repo.get(rk) or {}
        used_by = [d["name"] for d in deps if d["engine"] in ("mlx", "mlx-cluster") and (
            d["model"] == rk or d["model"] == item.get("key")
            or (d.get("settings") or {}).get("mlx_model") in (rk, item.get("key"), item.get("path"))
            or (d.get("settings") or {}).get("mlx_draft_model") in (rk, item.get("key"), item.get("path"))
        )]
        sz = item.get("size_bytes") or cat.get("size_bytes") or 0
        role, rec_eng, fit_local, fit_cluster = _mlx_fit_meta(sz, cat)
        item.update({
            "key": item.get("key") or rk,
            "id": item.get("id") or rk,
            "repo_id": rk,
            "label": cat.get("label") or item.get("name") or rk.split("/")[-1],
            "family": cat.get("family") or "",
            "publisher": cat.get("publisher") or (rk.split("/")[0] if "/" in rk else "Local folder"),
            "license": cat.get("license") or "",
            "params": cat.get("params") or "",
            "modalities": cat.get("modalities") or (["text", "vision"] if item.get("is_vlm") else ["text"]),
            "context_max": cat.get("context_max"),
            "description": cat.get("description") or "",
            "draft_model": cat.get("draft_model") or "",
            "draft_for": cat.get("draft_for") or [],
            "role": role,
            "recommended_engine": rec_eng,
            "curated": bool(cat),
            "source": source,
            "installed": installed,
            "size_bytes": sz,
            "size_mb": round(sz / (1024 * 1024), 1) if sz else 0.0,
            "used_by": sorted(set(used_by)),
            "fit": fit_local,
            "fit_cluster": fit_cluster,
            "download": dls.get(f"mlx:{rk}"),
            "engines": ["mlx", "mlx-cluster"],
        })
        return item

    mlx_by_key = {}
    mlx_insts = store.mlx_installs()
    for mid_key, rec in mlx_insts.items():
        p = rec.get("path") or ""
        rk = rec.get("repo_id") or (mid_key if "/" in mid_key else "")
        info = hfdl.inspect_mlx_dir(p, repo_id=rk) if p else None
        if info:
            info["key"] = mid_key
            mlx_by_key[rk or mid_key] = _enrich_mlx_item(info, "models_dir", True)

    # Auto-discover complete MLX models cached in ~/.cache/huggingface/hub
    for hf_info in hfdl.scan_hf_cache():
        rk = hf_info.get("repo_id") or hf_info.get("id")
        if not rk or rk in mlx_by_key:
            continue
        hf_info["key"] = rk
        mlx_by_key[rk] = _enrich_mlx_item(hf_info, "hf_cache", True)

    # Include in-progress or failed generic MLX downloads not yet installed (skip cancelled)
    for jid, dj in dls.items():
        if jid.startswith("mlx:") and dj.get("status") != "cancelled":
            rk = jid[4:]
            if rk not in mlx_by_key:
                cat = mlx_catalog_by_repo.get(rk) or {}
                mlx_by_key[rk] = _enrich_mlx_item({
                    "id": rk, "key": rk, "repo_id": rk, "name": rk.split("/")[-1],
                    "path": dj.get("dest_dir") or "", "model_type": "", "bits": cat.get("bits"),
                    "is_vlm": bool(cat.get("is_vlm")), "has_tokenizer": False, "shards": 0,
                    "size_bytes": dj.get("total_bytes") or cat.get("size_bytes") or 0,
                }, "download", False)

    # Append curated Apple Silicon MLX catalog entries not yet installed
    for cat in catalog.mlx_catalog():
        rk = cat.get("repo_id")
        if not rk or rk in mlx_by_key:
            continue
        mlx_by_key[rk] = _enrich_mlx_item({
            "id": rk, "key": rk, "repo_id": rk, "name": rk.split("/")[-1],
            "path": "", "model_type": "", "bits": cat.get("bits"),
            "is_vlm": bool(cat.get("is_vlm")), "has_tokenizer": True, "shards": 0,
            "size_bytes": cat.get("size_bytes") or 0,
        }, "catalog", False)

    # Order: installed first (non-draft before draft, largest first), then curated available in catalog order
    cat_order = {e["repo_id"]: idx for idx, e in enumerate(catalog.mlx_catalog())}
    mlx_models_out = sorted(
        mlx_by_key.values(),
        key=lambda x: (
            0 if x.get("installed") else 1,
            0 if x.get("role") != "draft" else 1,
            cat_order.get(x.get("repo_id"), 999),
            -(x.get("size_bytes") or 0),
        ),
    )
    hf_dir = hfdl.hf_cache_dir()
    return {
        "platform": sys.platform,
        "families": families_out,
        "mlx_models": mlx_models_out,
        "hardware": {
            "gpus": gl,
            "ram": ram,
            "models_dir": models_dir,
            "models_dir_free_mb": dir_free_mb(models_dir) if models_dir else None,
            "hf_cache_dir": hf_dir if os.path.isdir(hf_dir) else "",
            "hf_cache_free_mb": dir_free_mb(hf_dir) if os.path.isdir(hf_dir) else None,
            "cluster": cl_ov,
        },
        "engines": engs,
    }


def legacy_models_catalog(values, dl_mgr):
    dls = dl_mgr.snapshot()
    q_model = file_info(values.get("model", ""), gguf=True)
    q_ngram = file_info(values.get("ngram", ""), gguf=True)
    q_mmproj = file_info(values.get("mmproj", ""), gguf=True) if values.get("mmproj") else {"path": "", "ok": False}
    q_tok_dir = cfg.abspath(values.get("tokenizer", ""))
    q_tok_ok = bool(q_tok_dir and os.path.exists(os.path.join(q_tok_dir, "tokenizer.json")))
    q_dll = file_info(values.get("engine_dll", ""))
    q_ready = q_model["ok"] and q_ngram["ok"] and q_tok_ok and q_dll["ok"]
    m5_dir = cfg.abspath(values.get("m5_model", ""))
    m5_idx = bool(m5_dir and os.path.exists(os.path.join(m5_dir, "consolidated.safetensors.index.json")))
    m5_tok = bool(m5_dir and os.path.exists(os.path.join(m5_dir, "tekken.json")))
    m5_dll = file_info(values.get("m5_dll", ""))
    m5_ready = m5_idx and m5_tok and m5_dll["ok"]
    mg_dir = cfg.abspath(values.get("mg_model", ""))
    mg_idx = bool(mg_dir and os.path.exists(os.path.join(mg_dir, "model.safetensors.index.json")))
    mg_tok = bool(mg_dir and os.path.exists(os.path.join(mg_dir, "tokenizer.json")))
    mg_dll = file_info(values.get("mg_dll", ""))
    mg_ready = mg_idx and mg_tok and mg_dll["ok"]
    return {
        "active_model": values.get("active_model") or "qwen4",
        "models": [
            dict(hfdl.CATALOG_META["qwen4"], ready=q_ready, dll_ok=q_dll["ok"],
                 paths={"model": q_model["path"], "ngram": q_ngram["path"], "mmproj": q_mmproj["path"], "tokenizer": q_tok_dir},
                 checks={"model": q_model["ok"], "ngram": q_ngram["ok"], "tokenizer": q_tok_ok, "vision": q_mmproj["ok"], "dll": q_dll["ok"]},
                 download=dls.get("qwen4") or dls.get("qwen4-35b-a3b/ud-iq4_xs")),
            dict(hfdl.CATALOG_META["m5"], ready=m5_ready, dll_ok=m5_dll["ok"],
                 paths={"m5_model": m5_dir, "m5_dll": m5_dll["path"]},
                 checks={"safetensors": m5_idx, "tekken": m5_tok, "dll": m5_dll["ok"]},
                 download=dls.get("m5") or dls.get("mistral5-nano/mxfp4")),
            dict(hfdl.CATALOG_META["mg"], ready=mg_ready, dll_ok=mg_dll["ok"],
                 paths={"mg_model": mg_dir, "mg_draft": cfg.abspath(values.get("mg_draft", "")), "mg_dll": mg_dll["path"]},
                 checks={"safetensors": mg_idx, "tokenizer": mg_tok, "dll": mg_dll["ok"]},
                 download=dls.get("mg") or dls.get("muse-glimmer-1.5-30b/nvfp4")),
        ],
        "downloads": dls,
    }


def _workspace_json(store):
    ws = store.workspace()
    glob = cfg.resolve(None, store.path)
    tok = glob.get("hf_token") or ""
    return {
        "require_api_key": bool(ws.get("require_api_key")),
        "models_dir": ws.get("models_dir") or "",
        "models_dir_free_mb": dir_free_mb(ws.get("models_dir") or "") if ws.get("models_dir") else None,
        "session_cache_gb": ws.get("session_cache_gb", 10),
        "engine_base_port": ws.get("engine_base_port", 8101),
        "engine_port": glob["engine_port"],
        "ui_port": glob["ui_port"],
        "allowed_hosts": list(cfg.allowed_hosts(glob)),
        "hf_token_set": bool(tok),
        "hf_token_masked": dep.mask(tok),
        "config_path": store.path,
    }


def _register_scan(store, folder):
    res = hfdl.scan_folder(folder)
    found, registered = [], []
    q = res.get("qwen4") or {}
    q_paths = {k: q[k] for k in dep.QWEN_FILES if q.get(k)}
    if q_paths:
        m, v = catalog.by_legacy("qwen4")
        vkey = catalog.key(m["id"], v["id"])
        store.set_install(vkey, q_paths)
        probs = catalog.check_install(v, store.installs().get(vkey) or {}, cfg.abspath)
        found.append({"key": vkey, "label": f"{m['label']} · {v['label']}", "complete": not probs, "problems": probs, "paths": q_paths})
        if not probs:
            registered.append(vkey)
            _mirror_legacy_settings(store, q_paths)
    if res.get("m5_model"):
        m, v = catalog.by_legacy("m5")
        vkey = catalog.key(m["id"], v["id"])
        m5_paths = {"m5_model": res["m5_model"]}
        store.set_install(vkey, m5_paths)
        probs = catalog.check_install(v, store.installs().get(vkey) or {}, cfg.abspath)
        found.append({"key": vkey, "label": f"{m['label']} · {v['label']}", "complete": not probs, "problems": probs, "paths": m5_paths})
        if not probs:
            registered.append(vkey)
            _mirror_legacy_settings(store, m5_paths)
    if res.get("mg_model"):
        m, v = catalog.by_legacy("mg")
        vkey = catalog.key(m["id"], v["id"])
        mg_paths = {"mg_model": res["mg_model"]}
        if res.get("mg_draft"):
            mg_paths["mg_draft"] = res["mg_draft"]
        store.set_install(vkey, mg_paths)
        probs = catalog.check_install(v, store.installs().get(vkey) or {}, cfg.abspath)
        found.append({"key": vkey, "label": f"{m['label']} · {v['label']}", "complete": not probs, "problems": probs, "paths": mg_paths})
        if not probs:
            registered.append(vkey)
            _mirror_legacy_settings(store, mg_paths)
    existing_mlx_paths = {
        os.path.normpath(os.path.abspath(rec.get("path") or "")): k
        for k, rec in store.mlx_installs().items()
        if isinstance(rec, dict) and rec.get("path")
    }
    for mx in res.get("mlx_dirs") or []:
        norm_p = os.path.normpath(os.path.abspath(mx["path"]))
        mkey = existing_mlx_paths.get(norm_p) or mx.get("repo_id") or mx.get("name") or os.path.basename(mx["path"])
        if norm_p in existing_mlx_paths and not mx.get("repo_id") and "/" in mkey:
            mx = dict(mx, repo_id=mkey, id=mkey)
        store.set_mlx_install(mkey, mx)
        existing_mlx_paths[norm_p] = mkey
        found.append({"key": f"mlx:{mkey}", "label": f"MLX · {mkey}", "complete": True,
                      "problems": [], "paths": {"mlx_model": mx["path"]}, "mlx": mx})
        registered.append(f"mlx:{mkey}")
    return {"found": found, "registered": registered, "raw": res}


def _mirror_legacy_settings(store, paths):
    try:
        cur = cfg.load_config(store.path)
    except (ValueError, OSError):
        cur = {}
    upd = {k: val for k, val in paths.items() if k in cfg.BY_KEY and val}
    if upd:
        try:
            cfg.save_config(dict(cur, **upd), store.path)
        except (ValueError, OSError):
            pass


# ------------------------------------------------------------------ HTTP base & proxying
def _send_bytes(h, code, body, ctype, extra_headers=None):
    h.close_connection = True
    h.send_response(code)
    h.send_header("Content-Type", ctype)
    h.send_header("Content-Length", str(len(body)))
    h.send_header("Cache-Control", "no-store")
    h.send_header("Connection", "close")
    h.send_header("X-Content-Type-Options", "nosniff")
    for k, v in (extra_headers or {}).items():
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(body)


def _send_json(h, code, obj, extra_headers=None):
    body = json.dumps(obj).encode()
    h.close_connection = True
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.send_header("Cache-Control", "no-store")
    h.send_header("Connection", "close")
    h.send_header("X-Content-Type-Options", "nosniff")
    for k, v in (extra_headers or {}).items():
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(body)


def _send_err(h, code, msg, typ="invalid_request_error", extra_headers=None, **extra):
    _send_json(h, code, dict({"error": {"message": msg, "type": typ}}, **extra), extra_headers=extra_headers)


def _check_api_key(h, store):
    tok = extract_api_key(h)
    if store.check_key(tok):
        return True
    _send_err(h, 401, "missing or invalid API key (send Authorization: Bearer <key>)", typ="authentication_error",
              extra_headers={"WWW-Authenticate": "Bearer"})
    return False


# ------------------------------------------------------------------ request stats (gateway-measured)

class RequestStats:
    """Recent completed requests as the gateway saw them: time to first token (wall clock, queueing included) and
    the engine's active decode speed. A ring buffer; `summary` averages the last `window_s` overall and per
    deployment for the Overview."""

    def __init__(self, maxlen=2000):
        self.lock = threading.Lock()
        self.recs = collections.deque(maxlen=maxlen)

    def add(self, deployment, ttft_ms, decode_tps, tokens):
        if ttft_ms is None and not decode_tps:
            return
        with self.lock:
            self.recs.append({"t": time.time(), "deployment": deployment, "ttft_ms": ttft_ms,
                              "decode_tps": decode_tps, "tokens": int(tokens or 0)})

    @staticmethod
    def _agg(rs):
        ttfts = [r["ttft_ms"] for r in rs if r["ttft_ms"] is not None]
        # token-weighted active decode speed: total tokens over total time spent decoding them
        dec = [(r["tokens"], r["decode_tps"]) for r in rs if r["decode_tps"] and r["tokens"] > 0]
        tok = sum(n for n, _ in dec)
        secs = sum(n / tps for n, tps in dec)
        return {
            "requests": len(rs),
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
            "avg_decode_tps": round(tok / secs, 1) if secs > 0 else None,
        }

    def summary(self, window_s=900):
        now = time.time()
        with self.lock:
            recs = [r for r in self.recs if now - r["t"] <= window_s]
        by = {}
        for r in recs:
            by.setdefault(r["deployment"], []).append(r)
        return {"window_s": window_s, "all": self._agg(recs),
                "by_deployment": {k: self._agg(v) for k, v in by.items()}}

    def rename(self, old, new):
        with self.lock:
            for r in self.recs:
                if r["deployment"] == old:
                    r["deployment"] = new


REQ_STATS = RequestStats()


def _delta_text(ev):
    """the generated text an SSE event carries (chat, completions or responses API), '' when none"""
    if not isinstance(ev, dict):
        return ""
    t = ev.get("type")
    if isinstance(t, str):
        return ev.get("delta") or "" if t.endswith(".delta") and isinstance(ev.get("delta"), str) else ""
    ch = ev.get("choices") or []
    if ch and isinstance(ch[0], dict):
        d = ch[0].get("delta") or {}
        txt = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ch[0].get("text") or ""
        if txt:
            return txt
        if d.get("tool_calls"):
            return " "
    return ""


class _StreamMeter:
    """watches a proxied SSE stream: wall-clock time to the first generated text, and the final timings/usage"""

    def __init__(self, t0):
        self.t0 = t0
        self.ttft_ms = None
        self.buf = b""
        self.timings = None
        self.usage = None
        self.t_first = None
        self.t_end = None
        self.chunks = 0

    def feed(self, chunk):
        self.buf += chunk
        while b"\n\n" in self.buf:
            ev, self.buf = self.buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == b"[DONE]":
                    continue
                try:
                    j = json.loads(payload)
                except ValueError:
                    continue
                if _delta_text(j):
                    now = time.perf_counter()
                    if self.ttft_ms is None:
                        self.ttft_ms = (now - self.t0) * 1e3
                        self.t_first = now
                    self.t_end = now
                    self.chunks += 1
                src = j.get("response") if isinstance(j.get("response"), dict) else j
                if isinstance(src.get("timings"), dict):
                    self.timings = src["timings"]
                if isinstance(src.get("usage"), dict):
                    self.usage = src["usage"]

    def record(self, deployment):
        tokens = (self.usage or {}).get("completion_tokens") or (self.usage or {}).get("output_tokens") or self.chunks
        tps = (self.timings or {}).get("predicted_per_second")
        if not tps and self.t_first and self.t_end and self.t_end > self.t_first and tokens:
            tps = tokens / (self.t_end - self.t_first)
        REQ_STATS.add(deployment, self.ttft_ms, tps, tokens)


def _record_plain(deployment, data):
    """a non-streamed reply: the engine's own prompt time stands in for TTFT"""
    try:
        j = json.loads(data or b"{}")
    except ValueError:
        return
    if not isinstance(j, dict):
        return
    tm = j.get("timings") if isinstance(j.get("timings"), dict) else {}
    usage = j.get("usage") if isinstance(j.get("usage"), dict) else {}
    REQ_STATS.add(deployment, tm.get("prompt_ms"), tm.get("predicted_per_second"),
                  usage.get("completion_tokens") or usage.get("output_tokens"))


def _proxy_to_proc(h, proc, method, path, body):
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", proc.port, timeout=3600)
    try:
        hdrs = {"Host": f"127.0.0.1:{proc.port}", "Connection": "close"}
        if body is not None:
            hdrs["Content-Type"] = "application/json"
        for hk in ("X-Session-Id",):
            hv = h.headers.get(hk)
            if hv:
                hdrs[hk] = hv
        c.request(method, path, body=body, headers=hdrs)
        r = c.getresponse()
    except OSError:
        c.close()
        return _send_err(h, 503, f"deployment {proc.name!r} did not answer", typ="service_unavailable")
    try:
        ctype = r.getheader("Content-Type", "application/json")
        xsid = r.getheader("X-Session-Id")
        measure = method == "POST" and r.status == 200
        if ctype.startswith("text/event-stream"):
            h.send_response(r.status)
            h.send_header("Content-Type", ctype)
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Transfer-Encoding", "chunked")
            if xsid:
                h.send_header("X-Session-Id", xsid)
            h.end_headers()
            meter = _StreamMeter(t0) if measure else None
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                if meter:
                    meter.feed(chunk)
                h.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                h.wfile.flush()
            h.wfile.write(b"0\r\n\r\n")
            h.wfile.flush()
            if meter:
                meter.record(proc.name)
        else:
            data = r.read()
            _send_bytes(h, r.status, data, ctype, extra_headers={"X-Session-Id": xsid} if xsid else None)
            if measure:
                _record_plain(proc.name, data)
    except OSError:
        pass
    finally:
        c.close()


def _route_v1_models(h, store, mgr):
    data = []
    for d in store.deployments():
        p = mgr.get_proc(d["name"])
        if not p or p.state() != "ready":
            continue
        ctx = p.est.get("ctx") or (p.last_status or {}).get("ctx")
        data.append({"id": d["name"], "object": "model", "owned_by": "whizzfer",
                     "context_window": ctx, "model": d["model"], "variant": d["variant"], "engine": d["engine"]})
    _send_json(h, 200, {"object": "list", "data": data})


def _route_v1_get(h, store, mgr, path):
    p = urlparse(path).path
    if p == "/health":
        return _send_json(h, 200, {"status": "ok", "serving": mgr.ready_names(), "fake": FAKE})
    if p.rstrip("/") == "/v1/models":
        return _route_v1_models(h, store, mgr)
    if p.startswith("/v1/responses/"):
        ready = [mgr.get_proc(n) for n in mgr.ready_names()]
        for proc in ready:
            if not proc:
                continue
            code, j = proc.request("GET", path, timeout=5)
            if code is not None and code != 404:
                return _send_json(h, code, j if j is not None else {})
        return _send_err(h, 404, "response not found", typ="not_found_error")
    _send_err(h, 404, "not found", typ="not_found_error")


def _route_v1_post(h, store, mgr, path, raw):
    try:
        body = json.loads(raw or b"{}") if raw else {}
    except ValueError:
        return _send_err(h, 400, "the body is not valid JSON")
    model_name = body.get("model")
    ready = mgr.ready_names()
    if model_name:
        d = store.get(model_name)
        if not d:
            # Also match a unique running deployment by catalog model id (e.g. "qwen4-35b-a3b" -> "qwen4-35b")
            matches = [x for x in store.deployments() if x.get("model") == model_name and x["name"] in ready]
            if len(matches) == 1:
                d = matches[0]
                model_name = d["name"]
        if not d:
            return _send_err(h, 404, f"unknown model {model_name!r}" + (f" (serving: {', '.join(ready)})" if ready else " (nothing is serving)"),
                             typ="model_not_found", available=ready)
        proc = mgr.get_proc(model_name)
        st = proc.state() if proc else "stopped"
        if st == "ready":
            return _proxy_to_proc(h, proc, "POST", path, raw)
        if st in ("starting", "stopping"):
            return _send_err(h, 503, f"deployment {model_name!r} is {st}", typ="service_unavailable", state=st)
        return _send_err(h, 409, f"deployment {model_name!r} is {st}; start it first", typ="conflict", state=st)
    # no model specified
    if len(ready) == 1:
        return _proxy_to_proc(h, mgr.get_proc(ready[0]), "POST", path, raw)
    if not ready:
        return _send_err(h, 503, "no deployment is serving right now (start one first)", typ="service_unavailable")
    return _send_err(h, 400, f"specify 'model' (serving: {', '.join(ready)})", available=ready)


def _route_legacy_mode(h, mgr, raw):
    ready = mgr.ready_names()
    if not ready:
        return _send_err(h, 503, "no deployment is serving right now")
    return _proxy_to_proc(h, mgr.get_proc(ready[0]), "POST", "/api/mode", raw)


# ------------------------------------------------------------------ gateway handler (:8092)
def make_gateway_handler(store, mgr, ep_port, hosts_fn):
    class G(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _guard(self, check_auth=True):
            bad = local_request_ok(self, ep_port, hosts_fn())
            if bad:
                _send_err(self, 403, bad, typ="forbidden")
                return False
            if check_auth and store.workspace().get("require_api_key"):
                return _check_api_key(self, store)
            return True

        def do_GET(self):
            p = urlparse(self.path).path
            if not self._guard(check_auth=(p != "/health")):
                return
            _route_v1_get(self, store, mgr, self.path)

        def do_POST(self):
            if not self._guard(check_auth=True):
                return
            try:
                raw = read_body(self)
            except ValueError as e:
                return _send_err(self, 413, str(e))
            p = urlparse(self.path).path
            if p.startswith("/v1/"):
                return _route_v1_post(self, store, mgr, self.path, raw)
            _send_err(self, 404, "not found", typ="not_found_error")

    return G


# ------------------------------------------------------------------ static files
def _serve_static(h, req_path):
    p = unquote(req_path)
    if "\0" in p:
        return _send_err(h, 400, "bad path")
    if p in ("/legacy", "/legacy/"):
        if os.path.isfile(LEGACY_UI):
            with open(LEGACY_UI, "rb") as f:
                return _send_bytes(h, 200, f.read(), "text/html; charset=utf-8")
        return _send_err(h, 404, "legacy UI not found")
    rel = p.lstrip("/").replace("/", os.sep)
    if not rel:
        rel = "index.html"
    # block obvious traversal
    if ".." in rel.split(os.sep) or ":" in rel:
        return _send_err(h, 403, "forbidden")
    base = os.path.realpath(UI_DIR)
    full = os.path.realpath(os.path.join(base, rel))
    try:
        inside = os.path.commonpath([base, full]) == base
    except ValueError:
        inside = False
    if not inside:
        return _send_err(h, 403, "forbidden")
    if os.path.isfile(full):
        ext = os.path.splitext(full)[1].lower()
        with open(full, "rb") as f:
            return _send_bytes(h, 200, f.read(), MIME.get(ext, "application/octet-stream"))
    # extension-less client-side route -> index.html
    leaf = os.path.basename(rel)
    if "." not in leaf and os.path.isfile(os.path.join(base, "index.html")):
        with open(os.path.join(base, "index.html"), "rb") as f:
            return _send_bytes(h, 200, f.read(), "text/html; charset=utf-8")
    _send_err(h, 404, "not found")


# ------------------------------------------------------------------ UI & control plane handler (:8093)
def _serve_cluster_shard_response(h, res):
    """Stream or write a shard response returned by coordinator.stream_shard_file()."""
    if isinstance(res, dict):
        code = int(res.get("status") or 200)
        hdrs = dict(res.get("headers") or {})
        if res.get("error"):
            return _send_err(h, code, str(res["error"]), typ="not_found_error" if code == 404 else "invalid_request_error",
                             extra_headers={k: str(v) for k, v in hdrs.items() if k.lower() != "content-type"})
        ctype = hdrs.pop("Content-Type", "application/octet-stream")
        if res.get("data") is not None:
            return _send_bytes(h, code, res["data"], ctype, extra_headers=hdrs)
        fpath = res.get("path")
        start = int(res.get("offset") if res.get("offset") is not None else (res.get("start") or 0))
        length = int(res.get("length") if res.get("length") is not None else (os.path.getsize(fpath) - start if fpath else 0))
        if fpath and os.path.isfile(fpath):
            h.close_connection = True
            h.send_response(code)
            h.send_header("Content-Type", ctype)
            h.send_header("Content-Length", str(length))
            h.send_header("Accept-Ranges", "bytes")
            h.send_header("Connection", "close")
            for k, v in hdrs.items():
                if k.lower() not in ("content-length", "accept-ranges", "connection"):
                    h.send_header(k, str(v))
            h.end_headers()
            with open(fpath, "rb") as f:
                if start > 0:
                    f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(1024 * 1024, rem))
                    if not chunk:
                        break
                    h.wfile.write(chunk)
                    rem -= len(chunk)
            return
    if isinstance(res, tuple) and len(res) == 3:
        code, hdrs, body = res
        hdrs = dict(hdrs or {})
        ctype = hdrs.pop("Content-Type", "application/octet-stream")
        if isinstance(body, (bytes, bytearray)):
            return _send_bytes(h, int(code), bytes(body), ctype, extra_headers=hdrs)
        h.close_connection = True
        h.send_response(int(code))
        h.send_header("Content-Type", ctype)
        h.send_header("Connection", "close")
        for k, v in hdrs.items():
            h.send_header(k, str(v))
        h.end_headers()
        for chunk in body:
            if chunk:
                h.wfile.write(chunk)
        return
    if isinstance(res, (bytes, bytearray)):
        return _send_bytes(h, 200, bytes(res), "application/octet-stream")
    _send_err(h, 404, "shard not found", typ="not_found_error")


def make_ui_handler(store, mgr, sampler, runner, dl_mgr, ui_port, hosts_fn, coordinator=None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _body(self):
            return read_body(self)

        def _guard(self, is_api=False, path=""):
            bad = local_request_ok(self, ui_port, hosts_fn())
            if bad:
                _send_err(self, 403, bad, typ="forbidden")
                return False
            if is_api and path != "/health":
                host, _ = split_host(self.headers.get("Host"))
                if host not in LOOPBACK and store.workspace().get("require_api_key"):
                    return _check_api_key(self, store)
            return True

        def _json_body(self, raw):
            try:
                return json.loads(raw or b"{}") if raw else {}
            except ValueError:
                _send_err(self, 400, "the body is not valid JSON")
                return None

        def _run_download(self, body):
            try:
                glob = cfg.resolve(None, store.path)
            except ValueError:
                glob = cfg.defaults()
            ws = store.workspace()
            tok = (body.get("hf_token") if body.get("hf_token") is not None else glob.get("hf_token") or "").strip()
            if body.get("hf_token") and body.get("save_token"):
                try:
                    cur = cfg.load_config(store.path)
                    cfg.save_config(dict(cur, hf_token=tok), store.path)
                except (ValueError, OSError):
                    pass
            inc_vis = bool(body.get("include_vision", True))
            tok_only = bool(body.get("tokenizer_only", False))
            dest = (body.get("dest_dir") or "").strip()

            # generic Hugging Face MLX repo download
            repo_id = (body.get("repo_id") or "").strip()
            if repo_id:
                repo = hfdl.validate_hf_repo_id(repo_id)
                if not dest:
                    root_dir = ws.get("models_dir") or os.path.expanduser("~/Models")
                    dest = os.path.join(root_dir, "mlx", repo.replace("/", "--"))
                job_id = f"mlx:{repo}"
                mf_fn = lambda: hfdl.resolve_generic_mlx_manifest(repo, token=tok)
                return dl_mgr.start(job_id, dest, include_vision=True, hf_token=tok, tokenizer_only=False,
                                    manifest=mf_fn, meta={"repo_id": repo, "kind": "mlx", "dest_dir": dest})

            # catalog variant / addon or legacy model_id
            vkey = (body.get("variant") or "").strip()
            aid = (body.get("addon") or "").strip()
            mid_legacy = (body.get("model_id") or "").strip()
            if vkey or aid:
                m, v = catalog.variant(vkey) if vkey else (None, None)
                if aid and not m:
                    for _, mm in catalog.models():
                        if catalog.addon(mm, aid):
                            m, v = mm, mm["variants"][0]
                            break
                if not m or not v:
                    raise ValueError(f"unknown variant {vkey!r}")
                if not dest:
                    root_dir = ws.get("models_dir") or ""
                    if not root_dir:
                        raise ValueError("set a models folder first or pass dest_dir")
                    dest = os.path.join(root_dir, v.get("dest_subdir", v["id"]))
                if aid:
                    a = catalog.addon(m, aid)
                    if not a:
                        raise ValueError(f"unknown add-on {aid!r} for {m['id']}")
                    job_id = f"{m['id']}/addon:{aid}"
                    def _addon_mf():
                        out = []
                        for f in a["files"]:
                            rel = list(a["install"].values())[0] if len(a["files"]) == 1 else f["path"]
                            out.append({"repo": f["repo"], "path": f["path"], "rel_dest": rel, "size": f.get("size_bytes", 0)})
                        return out
                    job = dl_mgr.start(job_id, dest, hf_token=tok, manifest=_addon_mf,
                                       meta={"variant": catalog.key(m["id"], v["id"]), "addon": aid, "dest_dir": dest})
                    return job
                job_id = catalog.key(m["id"], v["id"])
                mf_fn = (lambda: hfdl.resolve_manifest(v["hf_manifest"], include_vision=inc_vis, token=tok, tokenizer_only=tok_only)) if v.get("hf_manifest") else None
                job = dl_mgr.start(job_id, dest, include_vision=inc_vis, hf_token=tok, tokenizer_only=tok_only,
                                   manifest=mf_fn, meta={"variant": job_id, "legacy_id": v.get("legacy_id"), "dest_dir": dest})
                return job

            if not mid_legacy:
                raise ValueError("specify 'variant' or 'model_id'")
            if not dest:
                raise ValueError("specify dest_dir")
            return dl_mgr.start(mid_legacy, dest, include_vision=inc_vis, hf_token=tok, tokenizer_only=tok_only)

        # ---- GET
        def do_GET(self):
            u = urlparse(self.path)
            p = u.path
            is_api = p.startswith("/api/") or p.startswith("/v1/") or p == "/health"
            if not self._guard(is_api=is_api, path=p):
                return
            if not is_api:
                return _serve_static(self, p)

            # ---- new control plane routes
            if p == "/api/overview":
                sampler.touch()
                return _send_json(self, 200, mgr.overview(tests_running=runner.snapshot()["running"]))
            if p == "/api/deployments":
                ov = mgr.overview(tests_running=runner.snapshot()["running"])
                return _send_json(self, 200, {"deployments": ov["deployments"], "serving": ov["serving"]})
            m = re.fullmatch(r"/api/deployments/([^/]+)(?:/(stats|log))?", p)
            if m:
                name, sub = unquote(m.group(1)), m.group(2)
                if not store.get(name):
                    return _send_err(self, 404, f"unknown deployment {name!r}", typ="not_found_error")
                if sub is None:
                    return _send_json(self, 200, mgr.dep_detail(name))
                if sub == "stats":
                    sampler.touch()
                    proc = mgr.get_proc(name)
                    es = proc.request("GET", "/api/stats", timeout=2.0)[1] if (proc and proc.state() == "ready") else None
                    return _send_json(self, 200, {"engine": es, "samples": list(sampler.samples)})
                if sub == "log":
                    n = int(parse_qs(u.query).get("n", ["500"])[0] or 500)
                    proc = mgr.get_proc(name)
                    lines = list(proc.log)[-max(1, min(n, 600)):] if proc else []
                    return _send_json(self, 200, {"lines": lines})
            if p == "/api/models":
                return _send_json(self, 200, models_library(store, mgr, dl_mgr))
            if p == "/api/sessions":
                return _send_json(self, 200, mgr.sessions())
            if p == "/api/keys":
                return _send_json(self, 200, {"keys": store.keys_public(),
                                              "require_api_key": bool(store.workspace().get("require_api_key"))})
            if p == "/api/workspace":
                return _send_json(self, 200, _workspace_json(store))

            # ---- Whizzfer Cluster routes (GET)
            if p == "/api/cluster":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                return _send_json(self, 200, coordinator.status())
            if p == "/api/cluster/installer.sh":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                qs = parse_qs(u.query)
                default_prim = (
                    coordinator._default_primary_url()
                    if hasattr(coordinator, "_default_primary_url")
                    else f"https://127.0.0.1:{getattr(coordinator, 'actual_port', 8094)}"
                )
                prim_url = (qs.get("primary_url", [""])[0] or "").strip() or default_prim
                tok = (qs.get("token", [""])[0] or "").strip()
                try:
                    script = coordinator.installer_script(prim_url, token=tok)
                    body_b = script.encode("utf-8") if isinstance(script, str) else bytes(script)
                    return _send_bytes(self, 200, body_b, "text/x-shellscript; charset=utf-8")
                except Exception as e:
                    return _send_err(self, 500, str(e), typ="server_error")
            if p == "/api/cluster/tuning.plist":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                qs = parse_qs(u.query)
                ram_mb = int(qs.get("ram_mb", ["0"])[0] or 0)
                dis_b0 = (qs.get("disable_bridge0", ["0"])[0] or "").lower() in ("1", "true", "yes")
                try:
                    plist = coordinator.tuning_plist(ram_mb=ram_mb, disable_bridge0=dis_b0)
                    body_b = plist.encode("utf-8") if isinstance(plist, str) else bytes(plist)
                    return _send_bytes(self, 200, body_b, "application/xml; charset=utf-8")
                except Exception as e:
                    return _send_err(self, 500, str(e), typ="server_error")
            if p == "/api/cluster/worker-bundle.tar.gz":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    bundle = coordinator.worker_bundle_bytes()
                    raw_b = bundle[0] if isinstance(bundle, tuple) else bytes(bundle)
                    extra_h = (
                        {
                            "X-Whizzfer-Bundle-SHA256": str(bundle[1]),
                            "X-Bundle-SHA256": str(bundle[1]),
                        }
                        if (isinstance(bundle, tuple) and len(bundle) > 1)
                        else None
                    )
                    return _send_bytes(self, 200, raw_b, "application/gzip", extra_headers=extra_h)
                except Exception as e:
                    return _send_err(self, 500, str(e), typ="server_error")
            if p.startswith("/api/cluster/shards/"):
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                rel_shard = unquote(p[len("/api/cluster/shards/"):]).lstrip("/")
                if "/" not in rel_shard:
                    return _send_err(self, 400, "expected /api/cluster/shards/<repo_or_path>/<filename>")
                repo_or_path, filename = rel_shard.rsplit("/", 1)
                try:
                    res = coordinator.stream_shard_file(repo_or_path, filename, range_hdr=self.headers.get("Range"))
                    return _serve_cluster_shard_response(self, res)
                except FileNotFoundError as e:
                    return _send_err(self, 404, str(e), typ="not_found_error")
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                except Exception as e:
                    return _send_err(self, 500, str(e), typ="server_error")

            # ---- shared / legacy routes
            if p == "/api/schema":
                return _send_json(self, 200, {"groups": cfg.GROUPS, "settings": [s.schema() for s in cfg.SETTINGS],
                                              "engine_groups": {
                                                  "qwen4": ["context", "drafting", "gpus", "moe", "kernels", "server"],
                                                  "m5": ["m5", "server"],
                                                  "mg": ["mg", "server"],
                                                  "mlx": ["mlx", "server"],
                                                  "mlx-cluster": ["mlx-cluster", "mlx", "server"],
                                              },
                                              "engine_modes": {
                                                  "qwen4": cfg.DRAFT_MODES,
                                                  "mlx": cfg.MLX_SPEC_MODES,
                                                  "mlx-cluster": cfg.CLUSTER_SPEC_MODES,
                                              },
                                              "platform": sys.platform,
                                              "modes": cfg.DRAFT_MODES, "presets": cfg.PRESETS,
                                              "config_path": store.path, "repo": repo_info(),
                                              "engines": catalog.engines()})
            if p == "/api/config":
                try:
                    saved, err = cfg.load_config(store.path), None
                except (ValueError, OSError) as e:
                    saved, err = {}, str(e)
                vals = dict(cfg.defaults(), **saved)
                tok = vals.get("hf_token") or ""
                if tok:
                    vals["hf_token"] = dep.mask(tok)
                saved_m = dict(saved)
                if saved_m.get("hf_token"):
                    saved_m["hf_token"] = dep.mask(saved_m["hf_token"])
                return _send_json(self, 200, {"saved": saved_m, "values": vals, "hf_token_set": bool(tok),
                                              "error": err, "path": store.path})
            if p == "/api/state":
                sampler.touch()
                names = mgr.running_names()
                proc = mgr.get_proc(names[0]) if names else None
                gl, ram = mgr.gpu_snapshot()
                st_name = proc.state() if proc else "stopped"
                legacy_state = {"starting": "loading", "stopping": "stopped"}.get(st_name, st_name)
                es = proc.request("GET", "/api/status", timeout=1.5)[1] if (proc and st_name == "ready") else None
                ev = (proc.request("GET", "/api/settings", timeout=1.5)[1] or {}).get("values") if (proc and st_name == "ready") else None
                pids = mgr.all_pids()
                return _send_json(self, 200, {
                    "engine": legacy_state,
                    "external": False,
                    "pid": proc.proc.pid if (proc and proc.alive()) else None,
                    "since_s": (time.time() - proc.started) if (proc and proc.alive()) else None,
                    "port": int(cfg.resolve(None, store.path)["engine_port"]),
                    "loaded_s": proc.loaded_s if proc else None,
                    "loaded_model": proc.engine if (proc and st_name in ("starting", "ready")) else None,
                    "exit_code": proc.exit_code if (proc and not proc.alive()) else None,
                    "log": [x["msg"] for x in list(proc.log)[-60:]] if proc else [],
                    "gpus": gl,
                    "engine_ram_mb": procs_ram_mb(pids) if pids else None,
                    "ram": ram,
                    "status": es,
                    "engine_values": ev,
                    "tests_running": runner.snapshot()["running"],
                })
            if p == "/api/stats":
                sampler.touch()
                ready = mgr.ready_names()
                es = mgr.get_proc(ready[0]).request("GET", "/api/stats", timeout=2.0)[1] if ready else None
                gl, _ = mgr.gpu_snapshot()
                return _send_json(self, 200, {"engine": es, "samples": list(sampler.samples),
                                              "gpu_names": [g["name"] for g in gl],
                                              "gpu_totals_mb": [g["mem_total_mb"] for g in gl]})
            if p == "/api/setup":
                try:
                    v = cfg.resolve(None, store.path)
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                return _send_json(self, 200, setup_report(v, coordinator=coordinator))
            if p == "/api/find":
                try:
                    d = parse_qs(u.query).get("dir", [""])[0]
                    return _send_json(self, 200, hfdl.scan_folder(d))
                except (ValueError, OSError) as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/models/catalog":
                try:
                    v = cfg.resolve(None, store.path)
                except ValueError:
                    v = cfg.defaults()
                return _send_json(self, 200, legacy_models_catalog(v, dl_mgr))
            if p == "/api/models/downloads":
                return _send_json(self, 200, {"downloads": dl_mgr.snapshot()})
            if p == "/api/tests":
                return _send_json(self, 200, {"tests": tests.public_list(), "state": runner.snapshot(),
                                              "history": runner.history(100)})
            if p.startswith("/v1/") or p == "/health":
                return _route_v1_get(self, store, mgr, self.path)
            _send_err(self, 404, "not found", typ="not_found_error")

        # ---- POST
        def do_POST(self):
            p = urlparse(self.path).path
            if not self._guard(is_api=True, path=p):
                return
            raw = self._body()
            if p.startswith("/v1/"):
                return _route_v1_post(self, store, mgr, self.path, raw)
            if p.startswith("/api/mode"):
                return _route_legacy_mode(self, mgr, raw)
            body = self._json_body(raw)
            if body is None:
                return

            # ---- new control plane
            if p == "/api/deployments":
                body = _normalize_cluster_payload(body)
                try:
                    rec = store.create(body)
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                out = {"deployment": mgr.dep_detail(rec["name"])}
                if body.get("start"):
                    try:
                        mgr.start(rec["name"], stop_conflicts=bool(body.get("stop_conflicts")),
                                  tests_running=runner.snapshot()["running"])
                        out["started"] = True
                        out["deployment"] = mgr.dep_detail(rec["name"])
                    except (RuntimeError, ValueError) as e:
                        out["started"] = False
                        out["start_error"] = str(e)
                        if hasattr(e, "conflicts"):
                            out["conflicts"] = e.conflicts
                            out["fit"] = e.fit
                        return _send_json(self, 409, out)
                return _send_json(self, 201, out)

            m = re.fullmatch(r"/api/deployments/([^/]+)/(start|stop|restart|live)", p)
            if m:
                name, act = unquote(m.group(1)), m.group(2)
                if not store.get(name):
                    return _send_err(self, 404, f"unknown deployment {name!r}", typ="not_found_error")
                if act == "start":
                    try:
                        mgr.start(name, stop_conflicts=bool(body.get("stop_conflicts")),
                                  tests_running=runner.snapshot()["running"])
                    except (RuntimeError, ValueError) as e:
                        extra = {}
                        if hasattr(e, "conflicts"):
                            extra["conflicts"] = e.conflicts
                            extra["fit"] = e.fit
                        return _send_err(self, 409, str(e), typ="conflict", **extra)
                    return _send_json(self, 200, {"ok": True, "deployment": mgr.dep_summary(store.get(name))[0]})
                if act == "stop":
                    return _send_json(self, 200, {"ok": mgr.stop(name)})
                if act == "restart":
                    try:
                        mgr.restart(name, tests_running=runner.snapshot()["running"])
                    except (RuntimeError, ValueError) as e:
                        extra = {}
                        if hasattr(e, "conflicts"):
                            extra["conflicts"] = e.conflicts
                            extra["fit"] = e.fit
                        return _send_err(self, 409, str(e), typ="conflict", **extra)
                    return _send_json(self, 200, {"ok": True, "deployment": mgr.dep_summary(store.get(name))[0]})
                if act == "live":
                    proc = mgr.get_proc(name)
                    if not proc or proc.state() != "ready":
                        return _send_err(self, 503, f"deployment {name!r} is not running")
                    code, j = proc.request("POST", "/api/settings", body, timeout=5)
                    if code is None:
                        return _send_err(self, 503, f"deployment {name!r} did not answer")
                    return _send_json(self, code, j if j is not None else {})

            # ---- Whizzfer Cluster routes (POST)
            if p == "/api/cluster/pair/token":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    return _send_json(self, 200, coordinator.create_pairing_token(primary_url=body.get("primary_url")))
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/pair/join":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    return _send_json(self, 200, coordinator.accept_worker_join(body))
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/pair/manual":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    res = coordinator.pair_manual(
                        str(body.get("host") or "").strip(),
                        int(body.get("port") or 8095),
                        str(body.get("token") or "").strip(),
                    )
                    return _send_json(self, 200, res)
                except Exception as e:
                    return _send_err(self, 400, str(e))
            m_cn = re.fullmatch(r"/api/cluster/nodes/([^/]+)(?:/(probe|update))?", p)
            if m_cn:
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                nid, sub = unquote(m_cn.group(1)), m_cn.group(2)
                try:
                    if sub is None:
                        return _send_json(self, 200, coordinator.update_node(nid, body))
                    if sub == "probe":
                        probe = coordinator.probe_node(nid)
                        st = coordinator.status()
                        matched = next((n for n in (st.get("nodes") or []) if n.get("id") == nid or n.get("node_id") == nid), None)
                        out = dict(probe) if isinstance(probe, dict) else {"probe": probe}
                        out["ok"] = True
                        if matched is not None:
                            out["node"] = matched
                        return _send_json(self, 200, out)
                    if sub == "update":
                        return _send_json(self, 200, coordinator.push_worker_update(nid))
                except KeyError:
                    return _send_err(self, 404, f"unknown cluster node {nid!r}", typ="not_found_error")
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/benchmark":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    return _send_json(self, 200, coordinator.run_link_benchmark(node_ids=body.get("node_ids")))
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/plan":
                try:
                    body = _normalize_cluster_payload(body)
                    vals = cfg.resolve(body.get("settings") or {}, store.path)
                    m_in = body.get("model_info")
                    if not isinstance(m_in, dict):
                        model_arg = body.get("model_ref") or body.get("model") or vals.get("mlx_model") or ""
                        m_in = mgr.build_cluster_model_info(model_arg, vals)
                    raw_cn = body.get("node_ids") if body.get("node_ids") is not None else body.get("cluster_nodes", "auto")
                    nodes = body.get("nodes") if isinstance(body.get("nodes"), list) else mgr.cluster_nodes_for_plan(
                        cluster_nodes=raw_cn
                    )
                    mem_mode = _normalize_memory_mode(body.get("memory_mode") or vals.get("cluster_memory_mode") or "peak_ram")
                    plan = cl_planner.plan_cluster_deployment(
                        m_in,
                        nodes,
                        memory_mode=mem_mode,
                        parallelism=str(body.get("parallelism") or vals.get("cluster_parallelism") or "auto"),
                        kv_ctx=int(body.get("kv_ctx") or vals.get("mlx_ctx") or 8192),
                        kv_bits=body.get("kv_bits") if "kv_bits" in body else vals.get("mlx_kv_bits"),
                    )
                    world_size = int(plan.get("world_size") or len(plan.get("ranks") or []))
                    p_mode = str(plan.get("mode") or "solo")
                    per_node = []
                    for rk in (plan.get("ranks") or []):
                        lr = rk.get("layer_range") or [0, 0]
                        l_start = int(lr[0]) if len(lr) >= 2 else 0
                        l_end = int(lr[1]) if len(lr) >= 2 else 0
                        if p_mode == "pp" and world_size > 1:
                            split_label = f"Layers {l_start}–{max(l_start, l_end - 1)} ({rk.get('num_layers', l_end - l_start)})"
                        elif p_mode == "tp" and world_size > 1:
                            split_label = f"TP {int(rk.get('rank', 0)) + 1}/{world_size}"
                        else:
                            split_label = "Solo (all layers)"
                        spill_gb = (
                            round(max(0.0, float(rk.get("shard_gb") or 0.0) - float(rk.get("est_ram_gb") or 0.0)), 3)
                            if plan.get("memory_mode") == "ssd_spill"
                            else 0.0
                        )
                        per_node.append({
                            "node_id": rk.get("node_id"),
                            "name": rk.get("name"),
                            "role": rk.get("role"),
                            "rank": rk.get("rank"),
                            "layers": [l_start, l_end],
                            "layer_start": l_start,
                            "layer_end": l_end,
                            "shard_gb": rk.get("shard_gb", 0.0),
                            "wired_budget_gb": rk.get("effective_ram_gb", 0.0),
                            "wired_gb": rk.get("est_ram_gb", 0.0),
                            "ssd_budget_gb": rk.get("ssd_budget_gb", 0.0),
                            "spill_gb": spill_gb,
                            "split_label": split_label,
                            "split": split_label,
                            "shard": split_label,
                        })
                    plan["per_node"] = per_node
                    plan["pooled_wired_gb"] = plan.get("pooled_ram_gb", 0.0)
                    plan["ok"] = True
                    return _send_json(self, 200, plan)
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/rdma-exchange":
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                try:
                    res = coordinator.handle_rdma_exchange(
                        job_id=str(body.get("job_id") or ""),
                        rank=int(body.get("rank")),
                        size=int(body.get("size")),
                        payload_b64=str(body.get("payload_b64") or ""),
                        timeout_s=float(body.get("timeout_s") or 10.0),
                    )
                    return _send_json(self, 200, res)
                except TimeoutError as e:
                    return _send_err(self, 504, str(e), typ="timeout")
                except Exception as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/cluster/internal/stop-ranks":
                did = str(body.get("deploy_id") or "").strip()
                if coordinator is not None and did:
                    try:
                        return _send_json(self, 200, coordinator.stop_remote_ranks(did))
                    except Exception as e:
                        return _send_err(self, 500, str(e), typ="server_error")
                return _send_json(self, 200, {"ok": True, "stopped": 0})

            if p == "/api/fit":
                body = _normalize_cluster_payload(body)
                try:
                    res = mgr.fit_check(
                        body.get("model"), body.get("variant"), body.get("engine"),
                        body.get("settings"), body.get("preset"),
                        body.get("gpus", "auto"), exclude=body.get("exclude"),
                        cluster_nodes=body.get("cluster_nodes", "auto"),
                        parallelism=body.get("parallelism"),
                        memory_mode=body.get("memory_mode"),
                    )
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                return _send_json(self, 200, res)

            if p == "/api/sessions/evict":
                dep_name = body.get("deployment") or None
                sid = body.get("id") or None
                idle = bool(body.get("idle"))
                if not idle and not sid:
                    return _send_err(self, 400, "specify 'id' or 'idle': true")
                return _send_json(self, 200, mgr.evict_sessions(deployment=dep_name, sid=sid, idle=idle))

            if p == "/api/models/download":
                try:
                    job = self._run_download(body)
                    return _send_json(self, 200, {"ok": True, "job": job})
                except (RuntimeError, ValueError, OSError) as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/models/download/cancel":
                jid = body.get("variant") or body.get("model_id") or ""
                if body.get("repo_id"):
                    jid = f"mlx:{str(body['repo_id']).strip().strip('/')}"
                if body.get("addon"):
                    m_a, _ = catalog.variant(jid)
                    if m_a:
                        jid = f"{m_a['id']}/addon:{body['addon']}"
                ok = dl_mgr.cancel(jid)
                if not ok and jid:
                    # try legacy alias
                    _, v = catalog.variant(jid)
                    if v and v.get("legacy_id"):
                        ok = dl_mgr.cancel(v["legacy_id"])
                return _send_json(self, 200, {"ok": ok})
            if p == "/api/models/add-folder":
                try:
                    return _send_json(self, 200, _register_scan(store, body.get("dir") or ""))
                except (ValueError, OSError) as e:
                    return _send_err(self, 400, str(e))

            if p == "/api/keys":
                try:
                    rec = store.create_key(body.get("label", ""), body.get("key") or None)
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                return _send_json(self, 201, rec)

            if p == "/api/workspace":
                ws_patch = {k: body[k] for k in ("require_api_key", "models_dir", "session_cache_gb", "engine_base_port")
                            if k in body}
                cfg_patch = {}
                for k in ("engine_port", "ui_port", "allowed_hosts", "hf_token"):
                    if k in body:
                        val = body[k]
                        if k == "allowed_hosts" and isinstance(val, list):
                            val = ", ".join(str(x).strip() for x in val if str(x).strip())
                        if k == "hf_token" and isinstance(val, str) and "••••" in val:
                            continue
                        cfg_patch[k] = val
                restart_needed = False
                try:
                    if ws_patch:
                        store.update_workspace(ws_patch)
                    if cfg_patch:
                        cur = cfg.load_config(store.path)
                        old_ep, old_up, old_h = cur.get("engine_port"), cur.get("ui_port"), cur.get("allowed_hosts")
                        saved = cfg.save_config(dict(cur, **cfg_patch), store.path)
                        if (saved.get("engine_port") != old_ep or saved.get("ui_port") != old_up or
                                saved.get("allowed_hosts") != old_h):
                            restart_needed = True
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                res = _workspace_json(store)
                res["restart_needed"] = restart_needed
                return _send_json(self, 200, res)

            # ---- legacy routes
            if p == "/api/config":
                try:
                    cur = cfg.load_config(store.path)
                except (ValueError, OSError):
                    cur = {}
                incoming = dict(body.get("values") or {})
                if "hf_token" in incoming and isinstance(incoming["hf_token"], str) and "••••" in incoming["hf_token"]:
                    incoming.pop("hf_token")
                try:
                    saved = cfg.save_config(dict(cur, **incoming), store.path)
                    store.sync_installs(incoming)
                except ValueError as e:
                    return _send_err(self, 400, str(e))
                vals = dict(cfg.defaults(), **saved)
                if vals.get("hf_token"):
                    vals["hf_token"] = dep.mask(vals["hf_token"])
                return _send_json(self, 200, {"saved": saved, "values": vals})
            if p == "/api/load":
                if runner.snapshot()["running"]:
                    return _send_err(self, 409, "tests are running (they use the GPUs); stop them first")
                try:
                    over = dict(body.get("settings") or {})
                    if over:
                        cur = cfg.load_config(store.path)
                        cfg.save_config(dict(cur, **over), store.path)
                        store.sync_installs(over)
                    target_eng = body.get("model") or cfg.resolve(None, store.path).get("active_model") or "qwen4"
                    cur = cfg.load_config(store.path)
                    cfg.save_config(dict(cur, active_model=target_eng), store.path)
                    d = next((x for x in store.deployments() if x["engine"] == target_eng), None)
                    if not d:
                        m_, v_ = catalog.by_legacy(target_eng)
                        if not v_:
                            raise ValueError(f"unknown model {target_eng!r}")
                        d = store.create({"name": v_["default_deployment"]["name"], "model": m_["id"],
                                          "variant": v_["id"], "engine": target_eng})
                    store.set_autostart_only(d["name"])
                    mgr.start(d["name"], stop_conflicts=True, tests_running=runner.snapshot()["running"])
                except (RuntimeError, ValueError) as e:
                    return _send_err(self, 409, str(e))
                return _send_json(self, 200, {"ok": True, "active_model": target_eng, "deployment": d["name"]})
            if p == "/api/unload":
                return _send_json(self, 200, {"ok": mgr.stop_all()})
            if p == "/api/live":
                ready = mgr.ready_names()
                if not ready:
                    return _send_err(self, 503, "no deployment is running (Load it first)")
                code, j = mgr.get_proc(ready[0]).request("POST", "/api/settings", body, timeout=5)
                if code is None:
                    return _send_err(self, 503, "the engine did not answer")
                return _send_json(self, code, j if j is not None else {})
            if p == "/api/models/scan":
                try:
                    res = hfdl.scan_folder(body.get("dir") or "")
                    if body.get("apply"):
                        reg = _register_scan(store, body.get("dir") or "")
                        res["applied"] = {k: v for item in reg["found"] for k, v in item["paths"].items()}
                    return _send_json(self, 200, res)
                except (ValueError, OSError) as e:
                    return _send_err(self, 400, str(e))
            if p == "/api/tests/run":
                ids = body.get("ids") or []
                if mgr.running_names():
                    if not body.get("unload"):
                        return _send_err(self, 409, "the tests load their own copy of the model: stop running deployments first",
                                         need_unload=True)
                    mgr.stop_all()
                    for _ in range(30):
                        time.sleep(1)
                        if not any(g["others"] for g in gpus(set(), max_age=0)):
                            break
                others = sorted({o for g in gpus(set(), max_age=0) for o in g["others"]})
                if others and not body.get("force"):
                    return _send_err(self, 409, "other programs are using the GPUs: " + ", ".join(others), gpu_busy=others)
                try:
                    v = cfg.resolve(body.get("settings") or {}, store.path)
                    runner.start(ids, v)
                except (RuntimeError, ValueError) as e:
                    return _send_err(self, 409, str(e))
                return _send_json(self, 200, runner.snapshot())
            if p == "/api/tests/stop":
                runner.stop()
                return _send_json(self, 200, runner.snapshot())
            _send_err(self, 404, "not found", typ="not_found_error")

        # ---- PATCH
        def do_PATCH(self):
            p = urlparse(self.path).path
            if not self._guard(is_api=True, path=p):
                return
            m_cn = re.fullmatch(r"/api/cluster/nodes/([^/]+)", p)
            if m_cn:
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                nid = unquote(m_cn.group(1))
                body = self._json_body(self._body())
                if body is None:
                    return
                try:
                    return _send_json(self, 200, coordinator.update_node(nid, body))
                except KeyError:
                    return _send_err(self, 404, f"unknown cluster node {nid!r}", typ="not_found_error")
                except Exception as e:
                    return _send_err(self, 400, str(e))
            m = re.fullmatch(r"/api/deployments/([^/]+)", p)
            if not m:
                return _send_err(self, 404, "not found", typ="not_found_error")
            name = unquote(m.group(1))
            body = self._json_body(self._body())
            if body is None:
                return
            old = store.get(name)
            if not old:
                return _send_err(self, 404, f"unknown deployment {name!r}", typ="not_found_error")
            body = _normalize_cluster_payload(body)
            try:
                updated = store.update(name, body)
            except ValueError as e:
                return _send_err(self, 400, str(e))
            if updated["name"] != name:
                mgr.rename(name, updated["name"])
            restart_needed = False
            proc = mgr.get_proc(updated["name"])
            if proc and proc.state() in ("starting", "ready"):
                if any(updated.get(k) != old.get(k) for k in ("model", "variant", "engine", "gpus", "name",
                                                              "cluster_nodes", "parallelism", "memory_mode")):
                    restart_needed = True
                else:
                    old_s, new_s = old.get("settings") or {}, updated.get("settings") or {}
                    changed_keys = {k for k in set(old_s) | set(new_s) if old_s.get(k) != new_s.get(k)}
                    if updated.get("preset") != old.get("preset"):
                        restart_needed = True
                    elif any(cfg.BY_KEY[k].apply == cfg.LOAD for k in changed_keys if k in cfg.BY_KEY):
                        restart_needed = True
            return _send_json(self, 200, {"deployment": mgr.dep_detail(updated["name"]), "restart_needed": restart_needed})

        # ---- DELETE
        def do_DELETE(self):
            p = urlparse(self.path).path
            if not self._guard(is_api=True, path=p):
                return
            m = re.fullmatch(r"/api/deployments/([^/]+)", p)
            if m:
                name = unquote(m.group(1))
                proc = mgr.get_proc(name)
                if proc and proc.state() in ("starting", "ready", "stopping"):
                    return _send_err(self, 409, f"stop {name!r} before deleting it")
                try:
                    store.delete(name)
                except KeyError:
                    return _send_err(self, 404, f"unknown deployment {name!r}", typ="not_found_error")
                return _send_json(self, 200, {"ok": True})
            m = re.fullmatch(r"/api/cluster/nodes/([^/]+)", p)
            if m:
                if coordinator is None:
                    return _send_err(self, 503, "cluster coordinator unavailable", typ="service_unavailable")
                nid = unquote(m.group(1))
                try:
                    res = coordinator.remove_node(nid)
                    if res is False:
                        return _send_err(self, 404, f"unknown cluster node {nid!r}", typ="not_found_error")
                    return _send_json(self, 200, res if isinstance(res, dict) else {"ok": True, "removed": nid})
                except KeyError:
                    return _send_err(self, 404, f"unknown cluster node {nid!r}", typ="not_found_error")
                except Exception as e:
                    return _send_err(self, 400, str(e))
            m = re.fullmatch(r"/api/keys/([^/]+)", p)
            if m:
                kid = unquote(m.group(1))
                try:
                    store.delete_key(kid)
                except KeyError:
                    return _send_err(self, 404, f"unknown key {kid!r}", typ="not_found_error")
                return _send_json(self, 200, {"ok": True})
            if p == "/api/models/mlx" or p.startswith("/api/models/mlx/"):
                qs = parse_qs(urlparse(self.path).query)
                mkey = unquote(p[len("/api/models/mlx/"):]) if p.startswith("/api/models/mlx/") else (qs.get("id", [""])[0] or qs.get("repo_id", [""])[0])
                if not mkey:
                    return _send_err(self, 400, "specify MLX model id")
                try:
                    store.remove_mlx_install(mkey)
                except KeyError:
                    return _send_err(self, 404, f"unknown MLX model {mkey!r}", typ="not_found_error")
                return _send_json(self, 200, {"ok": True})
            _send_err(self, 404, "not found", typ="not_found_error")

    return H


class QuietHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser(description="whizzfer control plane, gateway and web UI")
    ap.add_argument("--port", type=int, default=None, help="UI port (setting ui_port, default 8093)")
    ap.add_argument("--endpoint-port", type=int, default=None, help="Gateway port (setting engine_port, default 8092)")
    ap.add_argument("--no-load", action="store_true", help="do not auto-start deployments")
    ap.add_argument("--mode", default=None, choices=list(cfg.DRAFT_MODES), help="drafting preset override for autostart")
    ap.add_argument("--ctx", type=int, default=None, help="context override for autostart")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()

    store = dep.Store(cfg.CONFIG_PATH)
    try:
        bak = store.ensure_migrated()
        if bak:
            print(f"migrated config (backup at {bak})", flush=True)
        v = cfg.resolve(None, store.path)
        cfg_err = None
    except (ValueError, OSError) as e:
        v, cfg_err = cfg.defaults(), str(e)
        print("config error:", cfg_err, flush=True)

    ui_port = a.port or int(v["ui_port"])
    ep_port = a.endpoint_port or int(v["engine_port"])
    if a.endpoint_port:
        try:
            cur = cfg.load_config(store.path)
            if cur.get("engine_port") != ep_port:
                cfg.save_config(dict(cur, engine_port=ep_port), store.path)
        except (ValueError, OSError):
            pass

    coordinator = _init_cluster_coordinator(store)
    control_url = f"http://127.0.0.1:{ui_port}"
    mgr = Manager(store, coordinator=coordinator, control_url=control_url)
    runner = tests.Runner()
    sampler = Sampler(mgr)

    def _on_dl_complete(job_id, dest_dir, include_vision):
        if job_id.startswith("mlx:"):
            repo = job_id[4:]
            info = hfdl.inspect_mlx_dir(dest_dir, repo_id=repo) or {
                "id": repo, "repo_id": repo, "name": repo.split("/")[-1], "path": dest_dir,
                "model_type": "", "bits": None, "is_vlm": False, "has_tokenizer": True,
                "shards": 0, "size_bytes": 0, "size_mb": 0.0, "engines": ["mlx", "mlx-cluster"],
            }
            store.set_mlx_install(repo, info)
            return
        if "/addon:" in job_id:
            mid, aid = job_id.split("/addon:", 1)
            m_obj = catalog.model(mid)
            a_obj = catalog.addon(m_obj, aid) if m_obj else None
            if m_obj and a_obj:
                paths = catalog.install_paths(a_obj, dest_dir)
                for vv in m_obj["variants"]:
                    store.set_install(catalog.key(m_obj["id"], vv["id"]), paths)
                _mirror_legacy_settings(store, paths)
            return
        m_obj, v_obj = catalog.variant(job_id)
        if not v_obj:
            m_obj, v_obj = catalog.by_legacy(job_id)
        if v_obj:
            paths = catalog.install_paths(v_obj, dest_dir)
            if include_vision and v_obj.get("addons"):
                vis = catalog.addon(m_obj, "vision")
                if vis:
                    vis_paths = catalog.install_paths(vis, dest_dir)
                    if all(os.path.exists(p) for p in vis_paths.values()):
                        paths.update(vis_paths)
            store.set_install(catalog.key(m_obj["id"], v_obj["id"]), paths)
            _mirror_legacy_settings(store, paths)

    dl_mgr = hfdl.DownloadManager(on_complete=_on_dl_complete)

    def hosts_fn():
        try:
            return cfg.allowed_hosts(cfg.resolve(None, store.path))
        except ValueError:
            return ()

    gw_srv = None
    try:
        gw_srv = QuietHTTPServer(("127.0.0.1", ep_port), make_gateway_handler(store, mgr, ep_port, hosts_fn))
        threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    except OSError as e:
        mgr.gateway_error = f"Could not bind gateway on 127.0.0.1:{ep_port}: {e}"
        print(mgr.gateway_error, flush=True)

    @atexit.register
    def _stop():
        mgr.stop_all()
        runner.stop()
        if coordinator is not None:
            try:
                coordinator.stop()
            except Exception:
                pass
        if gw_srv:
            try:
                gw_srv.server_close()
            except OSError:
                pass

    if not WIN:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    # autostart deployments that fit
    if not a.no_load and not cfg_err:
        for d in store.deployments():
            if not d.get("autostart"):
                continue
            try:
                if a.mode or a.ctx:
                    over = {}
                    if a.mode:
                        dm = cfg.DRAFT_MODES[a.mode]
                        over.update(drafts=dm["drafts"], p_draft=dm["p_draft"], p_verify=dm["p_verify"])
                    if a.ctx:
                        over[catalog.ctx_key(d["engine"])] = a.ctx
                    store.update(d["name"], {"settings": dict(d.get("settings") or {}, **over)})
                mgr.start(d["name"], stop_conflicts=False)
                print(f"autostarted deployment {d['name']} ({d['engine']})", flush=True)
            except (RuntimeError, ValueError) as e:
                print(f"could not autostart {d['name']}: {e}", flush=True)

    ui_srv = QuietHTTPServer(("127.0.0.1", ui_port), make_ui_handler(
        store, mgr, sampler, runner, dl_mgr, ui_port, hosts_fn, coordinator=coordinator
    ))
    url = f"http://127.0.0.1:{ui_port}/"
    print(f"whizzfer UI on {url} (gateway on http://127.0.0.1:{ep_port}/v1"
          + (" · FAKE ENGINES" if FAKE else "") + "); Ctrl+C stops all", flush=True)
    hs = hosts_fn()
    if hs:
        print("also answering to " + ", ".join(hs) + " (allowed_hosts)", flush=True)
    if a.open:
        if WIN:
            os.startfile(url)
        else:
            import webbrowser
            webbrowser.open(url)
    try:
        ui_srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
