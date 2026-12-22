"""Fast, deterministic in-process macOS hardware, Thunderbolt, RDMA, and link probes.

No `macmon` subprocess pipes are used. All system queries have tight timeouts and degrade
gracefully in headless or non-macOS test environments.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import time

from .tls import discover_local_ips

CLUSTER_REV = "1.0.0"

# Unified memory bandwidth lookup (GB/s) for Apple Silicon chips.
_CHIP_BANDWIDTH_GBS: list[tuple[str, float]] = [
    ("m5 ultra", 1024.0),
    ("m5 max", 614.0),
    ("m5 pro", 300.0),
    ("m5", 153.0),
    ("m4 ultra", 819.0),
    ("m4 max", 546.0),
    ("m4 pro", 273.0),
    ("m4", 120.0),
    ("m3 ultra", 819.0),
    ("m3 max", 400.0),
    ("m3 pro", 150.0),
    ("m3", 100.0),
    ("m2 ultra", 800.0),
    ("m2 max", 400.0),
    ("m2 pro", 200.0),
    ("m2", 100.0),
    ("m1 ultra", 800.0),
    ("m1 max", 400.0),
    ("m1 pro", 200.0),
    ("m1", 68.25),
]

# Known Mac Studio model identifiers (useful for Ethernet-adjacent TB5 port guidance).
_MAC_STUDIO_MODELS = {"Mac13,1", "Mac13,2", "Mac14,13", "Mac14,14", "Mac15,14", "Mac16,9"}


_SYSTEM_PATH_ENTRIES = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")


def _probe_env() -> dict[str, str]:
    env = dict(os.environ)
    parts = [p for p in (env.get("PATH") or "").split(os.pathsep) if p]
    for d in _SYSTEM_PATH_ENTRIES:
        if d not in parts:
            parts.append(d)
    env["PATH"] = os.pathsep.join(parts)
    return env


def _which_sys(name: str) -> str | None:
    return shutil.which(name, path=_probe_env()["PATH"])


def _run_cmd(cmd: list[str], timeout: float = 2.5) -> tuple[int, str, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_probe_env())
        return r.returncode, r.stdout or "", r.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def extract_thunderbolt_ipv4(probe: dict | None) -> str | None:
    """Return the preferred IPv4 address of a connected/active Thunderbolt interface."""
    if not isinstance(probe, dict):
        return None
    ports = probe.get("thunderbolt") or probe.get("tb_ports") or []
    if isinstance(ports, dict):
        ports = ports.get("ports") or []
    fallback_ip: str | None = None
    for port in ports:
        if not isinstance(port, dict):
            continue
        ip = str(port.get("ipv4") or "").strip()
        if not ip:
            continue
        if port.get("connected") or port.get("connected_to"):
            return ip
        if port.get("interface_up") and fallback_ip is None:
            fallback_ip = ip
    return fallback_ip


def _sysctl(key: str, default: str = "") -> str:
    if platform.system() != "Darwin":
        return default
    rc, out, _ = _run_cmd(["sysctl", "-n", key], timeout=1.5)
    return out.strip() if rc == 0 else default


def estimate_bandwidth_gbs(chip_name: str) -> float:
    """Estimate unified memory bandwidth (GB/s) from an Apple Silicon brand string."""
    low = str(chip_name or "").lower()
    for needle, bw in _CHIP_BANDWIDTH_GBS:
        if needle in low:
            return bw
    return 150.0


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def probe_versions() -> dict:
    return {
        "mlx_version": _pkg_version("mlx"),
        "mlx_lm_version": _pkg_version("mlx-lm"),
        "mlx_vlm_version": _pkg_version("mlx-vlm"),
        "python_version": platform.python_version(),
        "macos_version": platform.mac_ver()[0] if platform.system() == "Darwin" else "",
        "cluster_rev": CLUSTER_REV,
    }


def _probe_mlx_device_info() -> dict:
    try:
        import mlx.core as mx  # type: ignore

        info = mx.device_info()
        if isinstance(info, dict):
            return dict(info)
    except Exception:
        pass
    return {}


def probe_memory() -> dict:
    """Probe total RAM, wired GPU limit, max_buffer_length, and current wired/free usage."""
    is_mac = platform.system() == "Darwin"
    total_bytes = 0
    wired_sysctl_mb = 0
    wired_used_gb = 0.0
    free_gb = 0.0
    active_gb = 0.0

    if is_mac:
        raw_mem = _sysctl("hw.memsize", "")
        if raw_mem.isdigit():
            total_bytes = int(raw_mem)
        raw_lim = _sysctl("iogpu.wired_limit_mb", "0")
        if raw_lim.isdigit():
            wired_sysctl_mb = int(raw_lim)

        rc, out, _ = _run_cmd(["vm_stat"], timeout=2.0)
        if rc == 0 and out:
            m_ps = re.search(r"page size of (\d+) bytes", out)
            page_sz = int(m_ps.group(1)) if m_ps else 16384
            pages: dict[str, int] = {}
            for ln in out.splitlines():
                if ":" not in ln:
                    continue
                k, v = ln.split(":", 1)
                num = v.strip().rstrip(".")
                if num.isdigit():
                    pages[k.strip().lower()] = int(num)
            wired_pages = pages.get("pages wired down", 0)
            active_pages = pages.get("pages active", 0)
            free_pages = (
                pages.get("pages free", 0)
                + pages.get("pages inactive", 0)
                + pages.get("pages speculative", 0)
                + pages.get("pages purgeable", 0)
            )
            gib = float(1024 ** 3)
            wired_used_gb = round((wired_pages * page_sz) / gib, 2)
            active_gb = round((active_pages * page_sz) / gib, 2)
            free_gb = round((free_pages * page_sz) / gib, 2)
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                info = {}
                for ln in f:
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
                total_bytes = info.get("MemTotal", 0)
                free_gb = round(info.get("MemAvailable", info.get("MemFree", 0)) / float(1024 ** 3), 2)
        except OSError:
            pass

    gib = float(1024 ** 3)
    total_gb = round(total_bytes / gib, 2) if total_bytes > 0 else 0.0
    if free_gb > total_gb > 0:
        free_gb = total_gb

    mlx_info = _probe_mlx_device_info()
    max_rec_bytes = int(mlx_info.get("max_recommended_working_set_size") or 0)
    max_buf_bytes = int(mlx_info.get("max_buffer_length") or 0)

    if wired_sysctl_mb > 0:
        wired_limit_gb = round(wired_sysctl_mb / 1024.0, 2)
    elif max_rec_bytes > 0:
        wired_limit_gb = round(max_rec_bytes / gib, 2)
    elif total_gb > 0:
        wired_limit_gb = round(total_gb * 0.74, 2)
    else:
        wired_limit_gb = 0.0

    max_buffer_gb = round(max_buf_bytes / gib, 2) if max_buf_bytes > 0 else round(wired_limit_gb * 0.75, 2)

    return {
        "total_gb": total_gb,
        "total_bytes": total_bytes,
        "wired_limit_gb": wired_limit_gb,
        "wired_limit_sysctl_mb": wired_sysctl_mb,
        "wired_used_gb": wired_used_gb,
        "active_gb": active_gb,
        "free_gb": free_gb,
        "max_buffer_gb": max_buffer_gb,
        "max_buffer_bytes": max_buf_bytes,
        "mlx_device_name": str(mlx_info.get("device_name") or ""),
        "mlx_architecture": str(mlx_info.get("architecture") or ""),
    }


def probe_disk(path: str | None = None) -> dict:
    target = path or os.path.expanduser("~")
    try:
        du = shutil.disk_usage(target)
        gib = float(1024 ** 3)
        return {
            "path": target,
            "total_gb": round(du.total / gib, 2),
            "used_gb": round(du.used / gib, 2),
            "free_gb": round(du.free / gib, 2),
        }
    except OSError:
        return {"path": target, "total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0}


def _hardware_port_map() -> dict[str, str]:
    """Map hardware port names (e.g. 'Thunderbolt 1') -> BSD device ('en1')."""
    if platform.system() != "Darwin":
        return {}
    rc, out, _ = _run_cmd(["networksetup", "-listallhardwareports"], timeout=2.0)
    if rc != 0:
        return {}
    mapping: dict[str, str] = {}
    cur_port = None
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("Hardware Port:"):
            cur_port = ln.split(":", 1)[1].strip()
        elif ln.startswith("Device:") and cur_port:
            dev = ln.split(":", 1)[1].strip()
            mapping[cur_port] = dev
            cur_port = None
    return mapping


def _iface_ips(iface: str) -> dict:
    if not iface or platform.system() != "Darwin":
        return {"ipv4": None, "ipv6": None, "up": False}
    rc, out, _ = _run_cmd(["ifconfig", iface], timeout=1.5)
    if rc != 0:
        return {"ipv4": None, "ipv6": None, "up": False}
    m4 = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", out)
    m6 = re.search(r"\binet6\s+([0-9a-fA-F:]+)", out)
    up = "status: active" in out.lower() or "<UP," in out
    return {
        "ipv4": m4.group(1) if m4 else None,
        "ipv6": m6.group(1) if m6 else None,
        "up": up,
    }


def _parse_tb_speed(speed_label: str) -> tuple[str, int]:
    s = str(speed_label or "")
    m = re.search(r"(\d+)\s*Gb/s", s, re.IGNORECASE)
    gbps = int(m.group(1)) if m else 40
    if gbps >= 80:
        gen = "TB5"
    elif gbps >= 40:
        gen = "TB4"
    else:
        gen = "TB3"
    return gen, gbps


def probe_thunderbolt() -> list[dict]:
    """Probe macOS Thunderbolt buses, mapped enX interfaces, speeds, and connected peer UUIDs."""
    if platform.system() != "Darwin":
        return []
    rc, out, _ = _run_cmd(["system_profiler", "SPThunderboltDataType", "-json"], timeout=4.0)
    if rc != 0 or not out.strip():
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []

    hw_ports = _hardware_port_map()
    buses = data.get("SPThunderboltDataType") or []
    ports: list[dict] = []

    for idx, bus in enumerate(buses):
        if not isinstance(bus, dict):
            continue
        domain_uuid = str(bus.get("domain_uuid_key") or "")
        # Collect receptacle tag dict (commonly receptacle_1_tag)
        rec = {}
        for k, v in bus.items():
            if k.startswith("receptacle_") and isinstance(v, dict):
                rec = v
                break
        rec_id = str(rec.get("receptacle_id_key") or (idx + 1))
        port_label = f"Thunderbolt {rec_id}"
        iface = hw_ports.get(port_label, "")
        iface_info = _iface_ips(iface) if iface else {"ipv4": None, "ipv6": None, "up": False}

        speed_label = str(rec.get("current_speed_key") or "")
        generation, speed_gbps = _parse_tb_speed(speed_label)
        status_key = str(rec.get("receptacle_status_key") or "")
        connected = status_key == "receptacle_connected"

        peer_uuid = None
        peer_name = None
        peer_model = None
        items = bus.get("_items") or []
        if isinstance(items, list) and items:
            first = items[0]
            if isinstance(first, dict):
                peer_uuid = first.get("domain_uuid_key") or None
                peer_name = first.get("_name") or first.get("device_name_key") or None
                peer_model = first.get("device_name_key") or None
                connected = True

        ports.append({
            "bus": str(bus.get("_name") or f"bus_{idx}"),
            "port": port_label,
            "receptacle_id": rec_id,
            "interface": iface,
            "ipv4": iface_info["ipv4"],
            "ipv6": iface_info["ipv6"],
            "interface_up": iface_info["up"],
            "generation": generation,
            "speed_label": speed_label or f"{speed_gbps} Gb/s",
            "speed_gbps": speed_gbps,
            "connected": connected,
            "domain_uuid": domain_uuid,
            "connected_to": peer_uuid,
            "peer_name": peer_name,
            "peer_model": peer_model,
        })

    ports.sort(key=lambda p: (int(p["receptacle_id"]) if p["receptacle_id"].isdigit() else 99, p["port"]))
    return ports


def probe_rdma() -> dict:
    """Probe macOS RDMA over Thunderbolt (`rdma_ctl`, `ibv_devices`, `ibv_devinfo -v`, `bridge0`)."""
    result = {
        "rdma_ctl_status": "unavailable",
        "devices": [],
        "active_devices": [],
        "gids": [],
        "gid_ipv4_ready": False,
        "gid_ipv6_link_local_only": False,
        "bridge0_exists": False,
        "bridge0_up": False,
        "bridge0_members": [],
        "rdma_ready": False,
    }
    if platform.system() != "Darwin":
        return result

    if _which_sys("rdma_ctl"):
        rc, out, err = _run_cmd(["rdma_ctl", "status"], timeout=2.0)
        txt = (out or err).strip().lower()
        if "enabled" in txt:
            result["rdma_ctl_status"] = "enabled"
        elif "disabled" in txt:
            result["rdma_ctl_status"] = "disabled"
        elif rc == 0 and txt:
            result["rdma_ctl_status"] = txt

    if _which_sys("ibv_devices"):
        rc, out, _ = _run_cmd(["ibv_devices"], timeout=2.0)
        if rc == 0:
            for ln in out.splitlines():
                s = ln.strip()
                if not s or s.startswith(("device", "------")):
                    continue
                parts = s.split()
                if parts:
                    result["devices"].append({
                        "name": parts[0],
                        "guid": parts[1] if len(parts) > 1 else "",
                    })

    if _which_sys("ibv_devinfo") and result["devices"]:
        rc, out, _ = _run_cmd(["ibv_devinfo", "-v"], timeout=2.5)
        if rc == 0 and out:
            cur_dev = None
            cur_state = None
            has_v4_gid = False
            has_v6_ll_gid = False
            for ln in out.splitlines():
                s = ln.strip()
                m_dev = re.match(r"hca_id:\s+(\S+)", s)
                if m_dev:
                    cur_dev = m_dev.group(1)
                    cur_state = None
                    continue
                m_st = re.match(r"state:\s+([A-Z0-9_]+)", s)
                if m_st and cur_dev:
                    cur_state = m_st.group(1)
                    if cur_state == "PORT_ACTIVE" and cur_dev not in result["active_devices"]:
                        result["active_devices"].append(cur_dev)
                    continue
                m_gid = re.match(r"GID\[(\d+)\]:\s*([0-9a-fA-F:.]+)", s)
                if m_gid and cur_dev:
                    gid_val = m_gid.group(2).lower()
                    if gid_val.replace("0", "").replace(":", "") == "":
                        continue
                    is_v4_mapped = "::ffff:" in gid_val or gid_val.startswith("0000:0000:0000:0000:0000:ffff:")
                    is_v6_ll = gid_val.startswith("fe80:")
                    if is_v4_mapped:
                        has_v4_gid = True
                    if is_v6_ll:
                        has_v6_ll_gid = True
                    result["gids"].append({
                        "device": cur_dev,
                        "index": int(m_gid.group(1)),
                        "gid": gid_val,
                        "ipv4_mapped": is_v4_mapped,
                        "ipv6_link_local": is_v6_ll,
                    })
            result["gid_ipv4_ready"] = has_v4_gid
            result["gid_ipv6_link_local_only"] = bool(has_v6_ll_gid and not has_v4_gid)

    # Check bridge0 status (Thunderbolt Bridge interferes with RDMA/JACCL)
    rc, out, _ = _run_cmd(["ifconfig", "bridge0"], timeout=1.5)
    if rc == 0 and out:
        result["bridge0_exists"] = True
        first_line = out.splitlines()[0] if out.splitlines() else ""
        flags_up = "<" in first_line and "UP" in first_line.split("<", 1)[1].split(">", 1)[0].split(",")
        status_active = "status: active" in out.lower()
        result["bridge0_up"] = bool(flags_up or status_active)
        result["bridge0_members"] = re.findall(r"\bmember:\s+(\S+)", out)

    result["rdma_ready"] = bool(
        result["devices"]
        and result["rdma_ctl_status"] != "disabled"
        and (bool(result["active_devices"]) or len(result["devices"]) > 0)
    )
    return result


def probe_local_node(disk_path: str | None = None) -> dict:
    """Run a fast, complete local hardware/TB/RDMA/version probe."""
    chip = _sysctl("machdep.cpu.brand_string", "") or platform.processor() or "Unknown CPU"
    model_id = _sysctl("hw.model", "") or platform.machine()
    cpu_cores = os.cpu_count() or 1
    mem = probe_memory()
    disk = probe_disk(disk_path)
    tb = probe_thunderbolt()
    rdma = probe_rdma()
    versions = probe_versions()
    bw_gbs = estimate_bandwidth_gbs(chip)
    ips = discover_local_ips()

    tb_connected = sum(1 for p in tb if p.get("connected"))
    tb_max_gbps = max((int(p.get("speed_gbps") or 0) for p in tb), default=0)

    return {
        "hostname": socket.gethostname(),
        "platform": platform.system(),
        "arch": platform.machine(),
        "model_identifier": model_id,
        "chip": chip,
        "cpu_cores": cpu_cores,
        "bandwidth_gbs": bw_gbs,
        "ips": ips,
        "memory": mem,
        "disk": disk,
        "thunderbolt": tb,
        "rdma": rdma,
        "versions": versions,
        # Flat convenience fields for planners & UI
        "ram_total_gb": mem["total_gb"],
        "wired_limit_gb": mem["wired_limit_gb"],
        "wired_used_gb": mem["wired_used_gb"],
        "max_buffer_gb": mem["max_buffer_gb"],
        "ssd_total_gb": disk["total_gb"],
        "ssd_free_gb": disk["free_gb"],
        "rdma_ready": rdma["rdma_ready"],
        "tb_connected_count": tb_connected,
        "tb_max_gbps": tb_max_gbps,
        "mlx_version": versions["mlx_version"],
        "mlx_lm_version": versions["mlx_lm_version"],
        "cluster_rev": versions["cluster_rev"],
        "probed_at": time.time(),
    }


def preflight_warnings(nodes: list[dict]) -> list[dict]:
    """Generate actionable preflight warnings across cluster nodes."""
    warnings: list[dict] = []
    if not nodes:
        return warnings

    multi_node = len(nodes) > 1
    mlx_versions: dict[str, set[str]] = {}
    mlx_lm_versions: dict[str, set[str]] = {}
    cluster_revs: dict[str, set[str]] = {}

    for node in nodes:
        nid = str(node.get("id") or node.get("name") or "node")
        nname = str(node.get("name") or nid)
        probe = node.get("probe") if isinstance(node.get("probe"), dict) else node
        if not isinstance(probe, dict):
            continue

        mem = probe.get("memory") or {}
        rdma = probe.get("rdma") or {}
        tb = probe.get("thunderbolt") or []
        vers = probe.get("versions") or {}
        model_id = str(probe.get("model_identifier") or "")

        mv = vers.get("mlx_version") or probe.get("mlx_version")
        lmv = vers.get("mlx_lm_version") or probe.get("mlx_lm_version")
        crev = vers.get("cluster_rev") or probe.get("cluster_rev")
        if mv:
            mlx_versions.setdefault(str(mv), set()).add(nname)
        if lmv:
            mlx_lm_versions.setdefault(str(lmv), set()).add(nname)
        if crev:
            cluster_revs.setdefault(str(crev), set()).add(nname)

        tb_connected = [p for p in tb if p.get("connected")]
        rdma_status = rdma.get("rdma_ctl_status", "unavailable")
        rdma_devices = rdma.get("devices") or []

        # 1. RDMA disabled while TB peers exist or multi-node cluster
        if (tb_connected or multi_node) and (rdma_status == "disabled" or not rdma_devices):
            warnings.append({
                "code": "rdma_disabled",
                "severity": "warning",
                "node_id": nid,
                "title": f"RDMA over Thunderbolt disabled on {nname}",
                "message": (
                    "Thunderbolt RDMA (JACCL) is not active; cluster inference will fall back to TCP ring "
                    "with higher latency."
                ),
                "fix": "Boot into macOS Recovery Terminal and run `rdma_ctl enable`, then reboot.",
            })

        # 2. bridge0 active while RDMA is enabled/present
        if rdma.get("bridge0_up") and (rdma_status == "enabled" or rdma_devices):
            warnings.append({
                "code": "bridge0_up",
                "severity": "error",
                "node_id": nid,
                "title": f"Thunderbolt Bridge (`bridge0`) is UP on {nname}",
                "message": (
                    "An active `bridge0` Thunderbolt Bridge interface conflicts with RoCEv2/JACCL RDMA "
                    "and causes dropped packets or stalls."
                ),
                "fix": "Run `sudo ifconfig bridge0 down` or install the Whizzfer tuning LaunchDaemon.",
            })

        # 3. mlx#3467 GID IPv6 link-local only warning
        if rdma.get("gid_ipv6_link_local_only"):
            warnings.append({
                "code": "mlx_3467_gid_ipv6_only",
                "severity": "warning",
                "node_id": nid,
                "title": f"RDMA GID has only IPv6 link-local (`fe80::`) on {nname}",
                "message": (
                    "Known MLX issue (mlx#3467): RoCEv2 RDMA pairs can fail to connect when no IPv4-mapped "
                    "`::ffff:` GID is present on the Thunderbolt interface."
                ),
                "fix": "Assign a static IPv4 address (e.g. 169.254.x.y/24) to the connected Thunderbolt `enX` port.",
            })

        # 4. mlx#3162 100-MR port sharing risk on RDMA with >2 nodes
        if len(nodes) > 2 and rdma.get("rdma_ready") and len(rdma_devices) < (len(nodes) - 1):
            warnings.append({
                "code": "mlx_3162_mr_port_sharing",
                "severity": "warning",
                "node_id": nid,
                "title": f"RDMA port sharing risk (mlx#3162) on {nname}",
                "message": (
                    f"{nname} exposes {len(rdma_devices)} RDMA port(s) across {len(nodes)} cluster nodes. "
                    "macOS RDMA caps memory registrations (~100 MRs per port), so sharing a port across peers "
                    "can exhaust MRs under tensor parallelism."
                ),
                "fix": "Connect dedicated point-to-point Thunderbolt cables per peer or prefer pipeline/ring topology.",
            })

        # 5. Default iogpu.wired_limit_mb (~74% cap)
        total_gb = float(mem.get("total_gb") or probe.get("ram_total_gb") or 0)
        wired_sysctl = int(mem.get("wired_limit_sysctl_mb") or 0)
        if total_gb >= 24.0 and wired_sysctl == 0:
            rec_mb = int(total_gb * 1024 * 0.85)
            warnings.append({
                "code": "wired_limit_default",
                "severity": "info",
                "node_id": nid,
                "title": f"Default macOS GPU wired memory cap (~74%) on {nname}",
                "message": (
                    f"`iogpu.wired_limit_mb` is unset (0) on {nname} ({total_gb:.0f} GB RAM), limiting Metal "
                    f"to ~{total_gb * 0.74:.1f} GB."
                ),
                "fix": f"Run `sudo sysctl iogpu.wired_limit_mb={rec_mb}` or install the optional tuning plist.",
            })

        # 6. Mac Studio Ethernet-adjacent TB5 port guidance
        has_tb5 = any(p.get("generation") == "TB5" for p in tb)
        if model_id in _MAC_STUDIO_MODELS and has_tb5 and (tb_connected or multi_node):
            warnings.append({
                "code": "mac_studio_tb5_port",
                "severity": "info",
                "node_id": nid,
                "title": f"Mac Studio TB5 port placement note ({nname})",
                "message": (
                    "On Mac Studio systems, avoid sharing the Thunderbolt 5 port adjacent to 10Gb Ethernet "
                    "with heavy RDMA traffic if dedicated rear TB5 controllers are free."
                ),
                "fix": "Plug point-to-point RDMA cables into the inner rear Thunderbolt 5 ports first.",
            })

    # 7. Cross-node version parity checks
    for label, buckets, code in (
        ("mlx", mlx_versions, "version_mismatch_mlx"),
        ("mlx-lm", mlx_lm_versions, "version_mismatch_mlx_lm"),
        ("cluster runtime", cluster_revs, "version_mismatch_rev"),
    ):
        if len(buckets) > 1:
            detail = ", ".join(f"{ver} ({'/'.join(sorted(names))})" for ver, names in sorted(buckets.items()))
            warnings.append({
                "code": code,
                "severity": "error",
                "node_id": None,
                "title": f"Version mismatch across cluster peers ({label})",
                "message": f"Peers are running different {label} versions: {detail}. Distributed collectives require exact parity.",
                "fix": "Use 'Push Update' from Primary or re-run the worker installer so all nodes match Primary.",
            })

    return warnings


def _infer_link_transport(node: dict, throughput_gbs: float, rtt_us: float) -> str:
    if node.get("role") == "primary":
        return "loopback"
    probe = node.get("probe") or {}
    rdma = probe.get("rdma") or {}
    if rdma.get("rdma_ready") and throughput_gbs >= 1.5:
        return "rdma"
    host = str(node.get("host") or "")
    if host.startswith("169.254.") or throughput_gbs >= 1.0:
        return "thunderbolt_ip"
    if host.startswith("100."):
        return "tailscale"
    if rtt_us < 1500.0:
        return "lan"
    return "wan_or_wifi"


def run_link_microbenchmark(coordinator, node_ids: list[str] | None = None, duration_s: float = 2.0) -> dict:
    """Measure RTT (µs) and sustained throughput (GB/s) across participating cluster nodes.

    Uses timed mTLS requests against `/worker/bench-echo` on Secondary nodes (and a fast
    in-process loopback probe for Primary-only clusters) bounded to `duration_s` per link.
    """
    duration_s = max(0.25, min(float(duration_s or 2.0), 10.0))
    status = coordinator.status()
    primary_id = status.get("primary_id") or "node_primary"
    all_nodes = {n["id"]: n for n in status.get("nodes") or []}

    if node_ids:
        target_ids = [nid for nid in node_ids if nid in all_nodes]
    else:
        target_ids = [nid for nid, n in all_nodes.items() if n.get("enabled", True)]

    remote_ids = [nid for nid in target_ids if nid != primary_id]
    links: list[dict] = []

    if not remote_ids:
        # Single-node loopback measurement (TCP loopback socket pair)
        t0 = time.perf_counter()
        rtts_us: list[float] = []
        total_bytes = 0
        chunk = b"W" * (256 * 1024)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]

            import threading

            def _echo_srv():
                conn, _ = srv.accept()
                with conn:
                    while True:
                        data = conn.recv(65536)
                        if not data:
                            break
                        if len(data) <= 256:
                            conn.sendall(data)

            th = threading.Thread(target=_echo_srv, daemon=True)
            th.start()
            cli = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            with cli:
                for _ in range(12):
                    ts = time.perf_counter()
                    cli.sendall(b"ping1234")
                    cli.recv(8)
                    rtts_us.append((time.perf_counter() - ts) * 1e6)
                t_bw = time.perf_counter()
                deadline = t_bw + min(0.35, duration_s)
                while time.perf_counter() < deadline:
                    cli.sendall(chunk)
                    total_bytes += len(chunk)
                elapsed = max(time.perf_counter() - t_bw, 1e-6)
            th.join(timeout=1.0)
            gbs = (total_bytes / float(1024 ** 3)) / elapsed
            med_us = statistics.median(rtts_us) if rtts_us else 50.0
            p95_us = sorted(rtts_us)[int(len(rtts_us) * 0.95)] if rtts_us else med_us
            links.append({
                "src": primary_id,
                "dst": primary_id,
                "transport": "loopback",
                "rtt_us": round(med_us, 1),
                "p95_rtt_us": round(p95_us, 1),
                "throughput_gbs": round(gbs, 3),
                "throughput_gbps": round(gbs * 8.0, 2),
                "ok": True,
                "error": None,
            })
        except OSError as exc:
            links.append({
                "src": primary_id,
                "dst": primary_id,
                "transport": "loopback",
                "rtt_us": 0.0,
                "p95_rtt_us": 0.0,
                "throughput_gbs": 0.0,
                "throughput_gbps": 0.0,
                "ok": False,
                "error": str(exc),
            })
        finally:
            try:
                srv.close()
            except OSError:
                pass

        return {
            "ran_at": time.time(),
            "duration_s": round(time.perf_counter() - t0, 3),
            "links": links,
            "min_throughput_gbs": links[0]["throughput_gbs"],
            "max_rtt_us": links[0]["rtt_us"],
        }

    # Multi-node mTLS microbenchmark against each Secondary's `/worker/bench-echo`
    per_node_budget = max(0.3, duration_s / max(1, len(remote_ids)))
    t_all = time.perf_counter()
    payload_chunk = os.urandom(512 * 1024)  # 512 KiB chunks

    for nid in remote_ids:
        node = all_nodes[nid]
        rtts_us = []
        ok = True
        err_msg = None
        total_bytes = 0

        # 1. Measure RTT with small echo probes
        try:
            for _ in range(8):
                ts = time.perf_counter()
                status_code, _ = coordinator.worker_request(
                    nid,
                    "POST",
                    "/worker/bench-echo",
                    body=b"whizzfer-rtt-probe",
                    headers={"Content-Type": "application/octet-stream", "X-Bench-Echo": "1"},
                    timeout=min(2.5, per_node_budget + 1.0),
                    raw_response=True,
                )
                if status_code != 200:
                    raise RuntimeError(f"HTTP {status_code}")
                rtts_us.append((time.perf_counter() - ts) * 1e6)
        except Exception as exc:
            ok = False
            err_msg = str(exc)

        # 2. Measure sustained throughput for remaining budget
        bw_gbs = 0.0
        if ok:
            t_bw = time.perf_counter()
            deadline = t_bw + max(0.25, per_node_budget * 0.75)
            try:
                while time.perf_counter() < deadline:
                    status_code, _ = coordinator.worker_request(
                        nid,
                        "POST",
                        "/worker/bench-echo",
                        body=payload_chunk,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=3.0,
                        raw_response=True,
                    )
                    if status_code != 200:
                        raise RuntimeError(f"HTTP {status_code}")
                    total_bytes += len(payload_chunk)
                elapsed = max(time.perf_counter() - t_bw, 1e-6)
                bw_gbs = (total_bytes / float(1024 ** 3)) / elapsed
            except Exception as exc:
                ok = False
                err_msg = str(exc)

        med_us = statistics.median(rtts_us) if rtts_us else 0.0
        p95_us = sorted(rtts_us)[min(len(rtts_us) - 1, int(len(rtts_us) * 0.95))] if rtts_us else 0.0
        links.append({
            "src": primary_id,
            "dst": nid,
            "transport": _infer_link_transport(node, bw_gbs, med_us),
            "rtt_us": round(med_us, 1),
            "p95_rtt_us": round(p95_us, 1),
            "throughput_gbs": round(bw_gbs, 3),
            "throughput_gbps": round(bw_gbs * 8.0, 2),
            "ok": ok,
            "error": err_msg,
        })

    ok_links = [lk for lk in links if lk["ok"]]
    return {
        "ran_at": time.time(),
        "duration_s": round(time.perf_counter() - t_all, 3),
        "links": links,
        "min_throughput_gbs": min((lk["throughput_gbs"] for lk in ok_links), default=0.0),
        "max_rtt_us": max((lk["rtt_us"] for lk in ok_links), default=0.0),
    }
