"""Whizzfer Cluster deployment planner.

Computes transport selection (TB5 RDMA JACCL mesh/ring vs TB4/LAN TCP Ring),
parallelism mode (solo, Tensor Parallel, or RAM+bandwidth-weighted asymmetric
Pipeline Parallel), per-rank wired RAM & SSD budgets, selective safetensors
shard file assignment for PP ranks, and memory-mode guardrails.
"""
import json
import math
import os
import re

LAYER_TENSOR_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
ALT_LAYER_RE = re.compile(r"(?:^|\.)(?:blocks|h|transformer\.h)\.(\d+)\.")

# Approximate unified memory bandwidth (GB/s) for Apple Silicon families.
# Longest prefixes are checked first so "M4 Max" matches before "M4".
CHIP_BANDWIDTH_GBPS = (
    ("m4 ultra", 800.0),
    ("m3 ultra", 800.0),
    ("m2 ultra", 800.0),
    ("m1 ultra", 800.0),
    ("m4 max", 546.0),
    ("m3 max", 400.0),
    ("m2 max", 400.0),
    ("m1 max", 400.0),
    ("m4 pro", 273.0),
    ("m3 pro", 150.0),
    ("m2 pro", 200.0),
    ("m1 pro", 200.0),
    ("m4", 120.0),
    ("m3", 100.0),
    ("m2", 100.0),
    ("m1", 68.0),
)

# Model architectures known to support TP/PP via mlx-lm or Whizzfer cluster adapters.
KNOWN_TP_TYPES = frozenset({
    "llama", "mistral", "mistral3", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
    "qwen3_next", "gemma", "gemma2", "gemma3", "gemma3_text", "deepseek_v2", "deepseek_v3",
    "phi3", "phi", "cohere", "cohere2", "starcoder2", "internlm2", "olmo2", "granite",
    "gpt_oss", "glm4", "glm4_moe", "kimi_k2", "minimax", "nemotron", "muse_glimmer",
})
KNOWN_PP_TYPES = KNOWN_TP_TYPES | frozenset({"mamba", "jamba", "nemotron_h", "bamba"})
KNOWN_MOE_TYPES = frozenset({
    "mixtral", "qwen2_moe", "qwen3_moe", "qwen3_next", "deepseek_v2", "deepseek_v3",
    "glm4_moe", "kimi_k2", "minimax", "gpt_oss", "dbrx", "arctic", "jamba", "phimoe",
})

GB = float(1024 ** 3)


def infer_bandwidth_gbps(chip_name):
    """Estimate Apple Silicon unified memory bandwidth (GB/s) from chip string."""
    s = str(chip_name or "").strip().lower()
    for pat, bw in CHIP_BANDWIDTH_GBPS:
        if pat in s:
            return bw
    return 150.0


def _read_json(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _dir_safetensors_bytes(model_dir):
    if not model_dir or not os.path.isdir(model_dir):
        return 0
    total = 0
    try:
        for fn in os.listdir(model_dir):
            if fn.endswith(".safetensors"):
                try:
                    total += os.path.getsize(os.path.join(model_dir, fn))
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def _load_weight_map(model_dir):
    """Return (weight_map_dict, shard_sizes_dict) from safetensors index if present."""
    if not model_dir or not os.path.isdir(model_dir):
        return None, {}
    idx_obj = None
    for name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_obj = _read_json(os.path.join(model_dir, name))
        if isinstance(idx_obj, dict) and isinstance(idx_obj.get("weight_map"), dict):
            break
        idx_obj = None
    shard_sizes = {}
    try:
        for fn in os.listdir(model_dir):
            if fn.endswith(".safetensors"):
                try:
                    shard_sizes[fn] = os.path.getsize(os.path.join(model_dir, fn))
                except OSError:
                    pass
    except OSError:
        pass
    if idx_obj:
        return idx_obj["weight_map"], shard_sizes
    if len(shard_sizes) == 1:
        single = next(iter(shard_sizes))
        return {"*": single}, shard_sizes
    return None, shard_sizes


def _detect_capabilities_via_adapters(model, config):
    if model is None:
        return None
    try:
        from cluster import adapters as _adp
        if hasattr(_adp, "detect_sharding_capabilities"):
            caps = _adp.detect_sharding_capabilities(model, config=config)
            if isinstance(caps, dict):
                return caps
    except Exception:
        pass
    return None


def _check_dense_spill_via_fastpaths(config, memory_mode, pooled_ram_bytes):
    try:
        from cluster import fastpaths as _fp
        if hasattr(_fp, "check_dense_spill_guardrail"):
            res = _fp.check_dense_spill_guardrail(config, memory_mode, pooled_ram_bytes)
            if isinstance(res, dict):
                return res
    except Exception:
        pass
    return None


def _normalize_model_info(model_info, kv_ctx=8192, kv_bits=None):
    """Extract normalized model metadata (layers, weights, KV, MoE, TP/PP support)."""
    if isinstance(model_info, str):
        model_info = {"path": model_info}
    info = dict(model_info or {})
    model_path = str(info.get("path") or info.get("model_path") or "").strip()
    if model_path:
        expanded = os.path.abspath(os.path.expanduser(model_path))
        if os.path.isdir(expanded):
            model_path = expanded

    config = dict(info.get("config") or {})
    if not config and model_path and os.path.isdir(model_path):
        disk_cfg = _read_json(os.path.join(model_path, "config.json"))
        if isinstance(disk_cfg, dict):
            config = disk_cfg

    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    model_type = str(info.get("model_type") or config.get("model_type") or text_cfg.get("model_type") or "").lower()

    num_layers = int(
        info.get("num_layers")
        or text_cfg.get("num_hidden_layers")
        or text_cfg.get("n_layer")
        or text_cfg.get("num_layers")
        or config.get("num_hidden_layers")
        or 32
    )
    num_layers = max(1, num_layers)

    # Weights size in bytes
    weights_bytes = int(info.get("weights_bytes") or info.get("size_bytes") or 0)
    if not weights_bytes and info.get("weights_gb"):
        weights_bytes = int(float(info["weights_gb"]) * GB)
    if not weights_bytes and info.get("size_mb"):
        weights_bytes = int(float(info["size_mb"]) * 1024 * 1024)
    if not weights_bytes and model_path and os.path.isdir(model_path):
        weights_bytes = _dir_safetensors_bytes(model_path)

    weights_known = weights_bytes > 0
    weights_gb = weights_bytes / GB

    # Detect MoE architecture
    if "is_moe" in info and info["is_moe"] is not None:
        is_moe = bool(info["is_moe"])
    else:
        n_exp = int(
            text_cfg.get("num_local_experts")
            or text_cfg.get("num_experts")
            or text_cfg.get("n_routed_experts")
            or config.get("num_local_experts")
            or config.get("num_experts")
            or 0
        )
        is_moe = (n_exp > 1) or (model_type in KNOWN_MOE_TYPES) or bool(text_cfg.get("moe_intermediate_size"))

    # Estimate KV cache bytes per token
    if kv_bits in ("none", "", None):
        eff_kv_bits = 16
    else:
        try:
            eff_kv_bits = int(kv_bits)
        except (TypeError, ValueError):
            eff_kv_bits = 16
    if info.get("kv_bytes_per_token"):
        kv_per_tok = float(info["kv_bytes_per_token"]) * (eff_kv_bits / 16.0)
    else:
        n_kv_heads = int(text_cfg.get("num_key_value_heads") or text_cfg.get("num_attention_heads") or 8)
        hidden = int(text_cfg.get("hidden_size") or 4096)
        n_heads = int(text_cfg.get("num_attention_heads") or max(n_kv_heads, 32))
        head_dim = int(text_cfg.get("head_dim") or (hidden // max(n_heads, 1)))
        # 2 (K & V) * num_layers * n_kv_heads * head_dim * (eff_kv_bits / 8)
        kv_per_tok = 2.0 * num_layers * n_kv_heads * head_dim * (eff_kv_bits / 8.0)

    kv_ctx = max(256, int(kv_ctx or 8192))
    kv_bytes = int(kv_per_tok * kv_ctx)
    kv_gb = kv_bytes / GB

    # Detect TP/PP support (only query runtime adapters when a live model instance is provided)
    caps = _detect_capabilities_via_adapters(info.get("_model"), config)
    if "supports_tp" in info and info["supports_tp"] is not None:
        supports_tp = bool(info["supports_tp"])
    elif caps and "supports_tp" in caps:
        supports_tp = bool(caps["supports_tp"])
    else:
        supports_tp = (not model_type) or (model_type in KNOWN_TP_TYPES)

    if "supports_pp" in info and info["supports_pp"] is not None:
        supports_pp = bool(info["supports_pp"])
    elif caps and "supports_pp" in caps:
        supports_pp = bool(caps["supports_pp"])
    else:
        supports_pp = (not model_type) or (model_type in KNOWN_PP_TYPES)

    # Active weights estimate for MoE spill mode (dense layers + ~20% hot experts)
    active_weights_gb = (weights_gb * 0.30) if is_moe else weights_gb
    # Runtime overhead: ~8% activations/scratch + fixed 0.5 GB runtime buffers
    overhead_gb = (weights_gb * 0.08 + 0.5) if weights_known else 0.5
    total_needed_ram_gb = weights_gb + kv_gb + overhead_gb

    weight_map, shard_sizes = _load_weight_map(model_path)

    return {
        "name": str(info.get("name") or info.get("id") or info.get("repo_id") or os.path.basename(model_path) or "model"),
        "path": model_path,
        "model_type": model_type,
        "num_layers": num_layers,
        "weights_bytes": weights_bytes,
        "weights_gb": round(weights_gb, 3),
        "weights_known": weights_known,
        "active_weights_gb": round(active_weights_gb, 3),
        "kv_ctx": kv_ctx,
        "kv_bits": eff_kv_bits,
        "kv_bytes": kv_bytes,
        "kv_gb": round(kv_gb, 3),
        "overhead_gb": round(overhead_gb, 3),
        "total_needed_ram_gb": round(total_needed_ram_gb, 3),
        "is_moe": is_moe,
        "supports_tp": supports_tp,
        "supports_pp": supports_pp,
        "config": config,
        "_weight_map": weight_map,
        "_shard_sizes": shard_sizes,
    }


def _extract_rdma_dev_name(dev):
    """Extract a clean RDMA device name string from a probe dict or string."""
    if isinstance(dev, dict):
        return str(dev.get("name") or dev.get("device") or "").strip()
    return str(dev).strip() if dev else ""


def _normalize_rdma_devices(raw_devs):
    """Normalize probe['rdma']['devices'] (list[dict], list[str], or peer->dev dict)."""
    if isinstance(raw_devs, dict):
        out = {}
        for k, v in raw_devs.items():
            name = _extract_rdma_dev_name(v)
            if name:
                out[str(k)] = name
        return out
    if isinstance(raw_devs, (list, tuple)):
        out_list = []
        for d in raw_devs:
            if not d:
                continue
            name = _extract_rdma_dev_name(d)
            if name:
                out_list.append(name)
        return out_list
    return []


def _normalize_nodes(nodes):
    """Filter online/enabled nodes, place Primary as Rank 0, compute wired RAM & SSD budgets."""
    raw_list = list(nodes or [])
    active = []
    for idx, n in enumerate(raw_list):
        if not isinstance(n, dict):
            continue
        status = str(n.get("status") or "online").lower()
        if n.get("online") is False or n.get("enabled") is False:
            continue
        if status in ("offline", "error", "disabled", "disconnected"):
            continue
        role = str(n.get("role") or ("primary" if n.get("is_primary") else "worker")).lower()
        is_primary = (role == "primary") or bool(n.get("is_primary"))

        probe = n.get("probe") if isinstance(n.get("probe"), dict) else {}
        limits = n.get("limits") if isinstance(n.get("limits"), dict) else {}
        pmem = probe.get("memory") if isinstance(probe.get("memory"), dict) else {}
        pdisk = probe.get("disk") if isinstance(probe.get("disk"), dict) else {}
        prdma = probe.get("rdma") if isinstance(probe.get("rdma"), dict) else {}
        raw_ptb = probe.get("thunderbolt")
        if isinstance(raw_ptb, dict):
            ptb = raw_ptb
            ptb_ports = raw_ptb.get("ports") or []
        elif isinstance(raw_ptb, list):
            ptb = {}
            ptb_ports = raw_ptb
        else:
            ptb = {}
            ptb_ports = []

        # RAM fields (supports both flat dicts and coordinator.status() nested probe/limits)
        ram_gb = n.get("ram_gb")
        if ram_gb is None:
            if n.get("ram_total_gb") is not None and float(n["ram_total_gb"]) > 0:
                ram_gb = float(n["ram_total_gb"])
            elif pmem.get("total_gb") is not None and float(pmem["total_gb"]) > 0:
                ram_gb = float(pmem["total_gb"])
            elif n.get("ram_mb") is not None:
                ram_gb = float(n["ram_mb"]) / 1024.0
            elif n.get("ram_bytes") is not None:
                ram_gb = float(n["ram_bytes"]) / GB
            elif n.get("memory_gb") is not None:
                ram_gb = float(n["memory_gb"])
            else:
                ram_gb = 16.0
        ram_gb = max(1.0, float(ram_gb))

        ram_pct_raw = n.get("ram_pct") if n.get("ram_pct") is not None else limits.get("ram_pct", 80.0)
        ram_pct = float(ram_pct_raw if ram_pct_raw is not None else 80.0)
        ram_pct = max(10.0, min(98.0, ram_pct))

        wired_limit_gb = n.get("wired_limit_gb")
        if wired_limit_gb is None or float(wired_limit_gb) <= 0:
            if pmem.get("wired_limit_gb") is not None and float(pmem["wired_limit_gb"]) > 0:
                wired_limit_gb = float(pmem["wired_limit_gb"])
            elif n.get("wired_limit_mb") is not None and float(n["wired_limit_mb"]) > 0:
                wired_limit_gb = float(n["wired_limit_mb"]) / 1024.0
            else:
                wired_limit_gb = ram_gb * 0.75
        wired_limit_gb = max(1.0, float(wired_limit_gb))

        reserve_gb = 0.5 if is_primary else 0.25
        effective_ram_gb = max(0.0, min(ram_gb * ram_pct / 100.0, wired_limit_gb - reserve_gb))

        # SSD fields
        ssd_free_gb = n.get("ssd_free_gb")
        if ssd_free_gb is None:
            if pdisk.get("free_gb") is not None:
                ssd_free_gb = float(pdisk["free_gb"])
            elif n.get("ssd_free_mb") is not None:
                ssd_free_gb = float(n["ssd_free_mb"]) / 1024.0
            elif n.get("disk_free_gb") is not None:
                ssd_free_gb = float(n["disk_free_gb"])
            else:
                ssd_free_gb = 100.0
        ssd_free_gb = max(0.0, float(ssd_free_gb))
        ssd_pct_raw = n.get("ssd_pct") if n.get("ssd_pct") is not None else limits.get("ssd_pct", 50.0)
        ssd_pct = float(ssd_pct_raw if ssd_pct_raw is not None else 50.0)
        ssd_pct = max(0.0, min(95.0, ssd_pct))
        ssd_budget_gb = max(0.0, ssd_free_gb * ssd_pct / 100.0)

        chip = str(n.get("chip") or n.get("chip_name") or probe.get("chip") or "")
        bw_val = n.get("bw_gbps") or n.get("bandwidth_gbs") or probe.get("bandwidth_gbs")
        bw_gbps = float(bw_val) if (bw_val and float(bw_val) > 0) else infer_bandwidth_gbps(chip)

        rdevs_raw = n.get("rdma_devices")
        if rdevs_raw is None:
            rdevs_raw = prdma.get("devices") if prdma.get("devices") is not None else []
        rdevs = _normalize_rdma_devices(rdevs_raw)
        tb_ports = n.get("tb_ports")
        if tb_ports is None:
            tb_ports = ptb_ports or probe.get("tb_ports") or []
        tb_ip = str(n.get("tb_ip") or "").strip()
        if not tb_ip:
            for tp in tb_ports:
                if isinstance(tp, dict) and tp.get("ipv4") and (tp.get("connected") or tp.get("connected_to")):
                    tb_ip = str(tp["ipv4"]).strip()
                    break
        lan_ip = str(n.get("lan_ip") or n.get("ip") or n.get("host") or "127.0.0.1").strip()
        ip = str(n.get("ip") or n.get("host") or lan_ip or "127.0.0.1").strip()
        rdma_ready = bool(n.get("rdma_ready") if "rdma_ready" in n else prdma.get("rdma_ready", False))
        tb_uuid = str(n.get("tb_uuid") or ptb.get("uuid") or ptb.get("domain_uuid") or "")
        if not tb_uuid:
            for tp in tb_ports:
                if isinstance(tp, dict) and (tp.get("domain_uuid") or tp.get("uuid")):
                    tb_uuid = str(tp.get("domain_uuid") or tp.get("uuid"))
                    break

        active.append({
            "node_id": str(n.get("id") or n.get("node_id") or f"node-{idx}"),
            "name": str(n.get("name") or n.get("hostname") or n.get("id") or f"Node {idx}"),
            "is_primary": is_primary,
            "role": "primary" if is_primary else "worker",
            "chip": chip,
            "bw_gbps": round(bw_gbps, 1),
            "ram_gb": round(ram_gb, 2),
            "ram_pct": round(ram_pct, 1),
            "wired_limit_gb": round(wired_limit_gb, 2),
            "effective_ram_gb": round(effective_ram_gb, 3),
            "ssd_free_gb": round(ssd_free_gb, 2),
            "ssd_pct": round(ssd_pct, 1),
            "ssd_budget_gb": round(ssd_budget_gb, 2),
            "ip": ip,
            "tb_ip": tb_ip,
            "lan_ip": lan_ip,
            "ring_port": int(n.get("ring_port") or 32323),
            "tb_uuid": tb_uuid,
            "tb_ports": list(tb_ports),
            "rdma_devices": rdevs,
            "rdma_ready": rdma_ready,
            "_orig_idx": idx,
        })

    if not active:
        return []

    # Ensure Primary is Rank 0 (if none explicitly marked, promote first node)
    primaries = [n for n in active if n["is_primary"]]
    if not primaries:
        active[0]["is_primary"] = True
        active[0]["role"] = "primary"
        active[0]["effective_ram_gb"] = round(
            max(0.0, min(active[0]["ram_gb"] * active[0]["ram_pct"] / 100.0, active[0]["wired_limit_gb"] - 0.5)), 3
        )
        ordered = active
    else:
        p0 = primaries[0]
        rest = [n for n in active if n is not p0]
        ordered = [p0] + rest
    # Prefer direct Thunderbolt link-local IPv4 across all ranks when every node has one;
    # otherwise fall back any link-local host to its LAN IP so mixed TB + Wi-Fi clusters stay reachable.
    if len(ordered) > 1 and all(n.get("tb_ip") for n in ordered):
        for n in ordered:
            n["ip"] = n["tb_ip"]
    elif len(ordered) > 1:
        for n in ordered:
            if str(n.get("ip") or "").startswith("169.254."):
                lan = str(n.get("lan_ip") or "").strip()
                if lan and not lan.startswith("169.254."):
                    n["ip"] = lan
    return ordered


def _select_transport(ordered_nodes):
    """Inspect TB ports & RDMA readiness to choose JACCL mesh/ring vs TCP Ring."""
    n = len(ordered_nodes)
    if n <= 1:
        return {
            "backend": "solo",
            "transport": "local",
            "mlx_jaccl_ring": False,
            "ibv_devices": None,
            "hostfile": None,
            "coordinator_host": ordered_nodes[0]["ip"] if ordered_nodes else "127.0.0.1",
            "coordinator_port": 32320,
        }

    # Build lookup maps from TB port UUIDs and node IDs to rank index
    uuid_to_rank = {}
    id_to_rank = {}
    for r, nd in enumerate(ordered_nodes):
        id_to_rank[nd["node_id"]] = r
        if nd["tb_uuid"]:
            uuid_to_rank[nd["tb_uuid"]] = r
            uuid_to_rank[nd["tb_uuid"].upper()] = r
        for tp in nd["tb_ports"]:
            if isinstance(tp, dict):
                du = tp.get("domain_uuid") or tp.get("uuid")
                if du:
                    uuid_to_rank[str(du)] = r
                    uuid_to_rank[str(du).upper()] = r

    # Inspect direct TB links and RDMA device matrix
    ibv = [[None for _ in range(n)] for _ in range(n)]
    tb_linked_pairs = set()

    for i, nd in enumerate(ordered_nodes):
        rdevs = _normalize_rdma_devices(nd["rdma_devices"])
        rdev_list = list(rdevs) if isinstance(rdevs, (list, tuple)) else []
        rdev_map = rdevs if isinstance(rdevs, dict) else {}

        # Explicit peer -> rdma_device map
        if nd["rdma_ready"] and rdev_map:
            for peer_key, dev in rdev_map.items():
                j = id_to_rank.get(str(peer_key))
                if j is None:
                    j = uuid_to_rank.get(str(peer_key))
                if j is None:
                    j = uuid_to_rank.get(str(peer_key).upper())
                dev_name = _extract_rdma_dev_name(dev)
                if j is not None and j != i and dev_name and ordered_nodes[j]["rdma_ready"]:
                    ibv[i][j] = dev_name
                    tb_linked_pairs.add((min(i, j), max(i, j)))

        # TB port descriptors
        dev_cursor = 0
        for tp in nd["tb_ports"]:
            if not isinstance(tp, dict):
                continue
            peer_rank = None
            peer_nid = tp.get("peer_node_id")
            peer_u = tp.get("peer_uuid") or tp.get("connected_to")
            if peer_nid and str(peer_nid) in id_to_rank:
                peer_rank = id_to_rank[str(peer_nid)]
            elif peer_u:
                peer_rank = uuid_to_rank.get(str(peer_u))
                if peer_rank is None:
                    peer_rank = uuid_to_rank.get(str(peer_u).upper())
            if peer_rank is None or peer_rank == i:
                continue
            tb_linked_pairs.add((min(i, peer_rank), max(i, peer_rank)))
            speed = float(tp.get("speed_gbps") or 0)
            is_tb5_rdma = nd["rdma_ready"] and ordered_nodes[peer_rank]["rdma_ready"] and (
                tp.get("rdma") is not False and (speed == 0 or speed >= 80.0 or bool(tp.get("rdma_device")))
            )
            if is_tb5_rdma and ibv[i][peer_rank] is None:
                dev = _extract_rdma_dev_name(tp.get("rdma_device"))
                raw_iface = tp.get("interface") or tp.get("iface")
                if not dev and raw_iface:
                    iface = str(raw_iface).strip()
                    dev = iface if iface.startswith("rdma_") else f"rdma_{iface}"
                if not dev and dev_cursor < len(rdev_list):
                    dev = _extract_rdma_dev_name(rdev_list[dev_cursor])
                    dev_cursor += 1
                if dev:
                    ibv[i][peer_rank] = dev

    # Common 2-node direct TB5 cable case when rdma_ready + rdma_devices list is populated without explicit peer UUIDs
    if n == 2 and ordered_nodes[0]["rdma_ready"] and ordered_nodes[1]["rdma_ready"]:
        if ibv[0][1] is None and ibv[1][0] is None:
            d0 = _normalize_rdma_devices(ordered_nodes[0]["rdma_devices"])
            d1 = _normalize_rdma_devices(ordered_nodes[1]["rdma_devices"])
            dev0 = _extract_rdma_dev_name(d0[0]) if isinstance(d0, list) and d0 else (_extract_rdma_dev_name(next(iter(d0.values()), None)) if isinstance(d0, dict) else "")
            dev1 = _extract_rdma_dev_name(d1[0]) if isinstance(d1, list) and d1 else (_extract_rdma_dev_name(next(iter(d1.values()), None)) if isinstance(d1, dict) else "")
            if dev0 and dev1:
                ibv[0][1] = dev0
                ibv[1][0] = dev1
                tb_linked_pairs.add((0, 1))

    # Build bidirectional RDMA adjacency graph
    rdma_adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(n):
            if i != j and ibv[i][j] and ibv[j][i]:
                rdma_adj[i].add(j)

    all_rdma_ready = all(nd["rdma_ready"] for nd in ordered_nodes)
    is_full_mesh = all_rdma_ready and all(len(rdma_adj[i]) == n - 1 for i in range(n))

    # Check if connected daisy-chain / ring over RDMA
    visited = set()
    if all_rdma_ready and rdma_adj[0]:
        stack = [0]
        while stack:
            u = stack.pop()
            if u not in visited:
                visited.add(u)
                stack.extend(rdma_adj[u] - visited)
    is_rdma_connected = all_rdma_ready and len(visited) == n

    if is_full_mesh:
        return {
            "backend": "jaccl",
            "transport": "tb5_rdma_mesh",
            "mlx_jaccl_ring": False,
            "ibv_devices": ibv,
            "hostfile": None,
            "coordinator_host": ordered_nodes[0]["lan_ip"] or ordered_nodes[0]["ip"],
            "coordinator_port": 32320,
        }
    if is_rdma_connected:
        return {
            "backend": "jaccl",
            "transport": "tb5_rdma_ring",
            "mlx_jaccl_ring": True,
            "ibv_devices": ibv,
            "hostfile": None,
            "coordinator_host": ordered_nodes[0]["lan_ip"] or ordered_nodes[0]["ip"],
            "coordinator_port": 32320,
        }

    # Fallback: TCP Ring over TB4 IP bridge, Ethernet, Wi-Fi, or Tailscale
    hostfile = [[f"{nd['ip']}:{nd['ring_port']}"] for nd in ordered_nodes]
    transport = "tb4_tcp" if len(tb_linked_pairs) >= n - 1 else "lan_tcp"
    return {
        "backend": "ring",
        "transport": transport,
        "mlx_jaccl_ring": False,
        "ibv_devices": None,
        "hostfile": hostfile,
        "coordinator_host": ordered_nodes[0]["ip"],
        "coordinator_port": ordered_nodes[0]["ring_port"],
    }


def _compute_pp_split(ordered_nodes, m_info, memory_mode="peak_ram"):
    """Compute RAM- and bandwidth-weighted asymmetric PP split = [L_0, L_1, ..., L_{N-1}].

    MLX PipelineMixin.pipeline(group, split) assigns layers in REVERSE rank order:
      - Rank 0 holds the LAST split[0] layers + lm_head + final norm
      - Rank N-1 holds the FIRST split[N-1] layers + embed_tokens
    """
    n = len(ordered_nodes)
    total_layers = m_info["num_layers"]
    if n <= 1:
        return [total_layers]

    weights_gb = m_info["weights_gb"]
    kv_gb = m_info["kv_gb"]
    overhead_gb = m_info["overhead_gb"]

    # Reserve non-layer fixed memory on first (Rank N-1) and last (Rank 0) pipeline stages
    embed_gb = min(1.5, weights_gb * 0.04) if m_info["weights_known"] else 0.25
    head_gb = min(1.5, weights_gb * 0.04) if m_info["weights_known"] else 0.25
    per_rank_overhead = max(0.25, overhead_gb / n)
    fixed_gb = [per_rank_overhead for _ in range(n)]
    fixed_gb[0] += head_gb
    fixed_gb[n - 1] += embed_gb

    layer_weights_gb = max(0.0, weights_gb - embed_gb - head_gb)
    if memory_mode == "ssd_spill" and m_info["is_moe"]:
        # Active dense + hot expert RAM footprint per layer
        eff_layer_total_gb = layer_weights_gb * 0.30 + kv_gb
    else:
        eff_layer_total_gb = layer_weights_gb + kv_gb
    per_layer_gb = eff_layer_total_gb / max(total_layers, 1)

    avail_ram = [max(0.25, nd["effective_ram_gb"] - fixed_gb[i]) for i, nd in enumerate(ordered_nodes)]
    total_avail = sum(avail_ram)
    total_bw = sum(nd["bw_gbps"] for nd in ordered_nodes)

    # Hard layer cap per node so no node overflows its wired RAM slider
    if per_layer_gb > 1e-6:
        max_layers = [max(1, int(math.floor(avail_ram[i] / per_layer_gb))) for i in range(n)]
    else:
        max_layers = [total_layers for _ in range(n)]

    # Combined capacity + bandwidth preference weights (RAM 65%, memory bandwidth 35%)
    scores = [
        0.65 * (avail_ram[i] / max(total_avail, 1e-6)) + 0.35 * (ordered_nodes[i]["bw_gbps"] / max(total_bw, 1e-6))
        for i in range(n)
    ]

    # If sum(max_layers) < total_layers, allocate purely proportional to avail_ram (overflow is flagged by caller)
    if sum(max_layers) < total_layers:
        raw_alloc = [max(1, int(round(total_layers * avail_ram[i] / max(total_avail, 1e-6)))) for i in range(n)]
        # Adjust rounding diff onto largest-RAM node
        diff = total_layers - sum(raw_alloc)
        if diff != 0:
            order = sorted(range(n), key=lambda i: -avail_ram[i])
            idx = 0
            while diff != 0:
                k = order[idx % n]
                if diff > 0:
                    raw_alloc[k] += 1
                    diff -= 1
                elif raw_alloc[k] > 1:
                    raw_alloc[k] -= 1
                    diff += 1
                idx += 1
        return raw_alloc

    # Water-filling allocation respecting hard max_layers[i] caps
    alloc = [1 for _ in range(n)]
    remaining = total_layers - n
    if remaining <= 0:
        return [1 if i < total_layers else 0 for i in range(n)]

    # Distribute remaining layers iteratively without violating max_layers
    for _ in range(16):
        if remaining <= 0:
            break
        elig = [i for i in range(n) if alloc[i] < max_layers[i]]
        if not elig:
            break
        elig_score = sum(scores[i] for i in elig)
        added = 0
        for i in elig:
            share = int(math.floor(remaining * scores[i] / max(elig_score, 1e-9)))
            room = max_layers[i] - alloc[i]
            take = min(share, room)
            alloc[i] += take
            added += take
        remaining -= added
        if added == 0:
            # Distribute leftover 1-by-1 to highest-score nodes with headroom
            elig.sort(key=lambda i: -(scores[i] * (max_layers[i] - alloc[i])))
            for i in elig:
                if remaining <= 0:
                    break
                if alloc[i] < max_layers[i]:
                    alloc[i] += 1
                    remaining -= 1
    return alloc


def _pp_layer_ranges(split, total_layers):
    """Return list of [start_idx, end_idx) layer ranges for ranks 0..N-1 in MLX reverse PP order."""
    ranges = []
    cursor_end = total_layers
    for count in split:
        start = max(0, cursor_end - int(count))
        ranges.append([start, cursor_end])
        cursor_end = start
    return ranges


def _assign_shards_for_rank(rank, world_size, mode, layer_range, m_info):
    """Assign exact safetensors shard filenames & byte totals for a rank."""
    wmap = m_info.get("_weight_map")
    shard_sizes = m_info.get("_shard_sizes") or {}
    if not wmap:
        # Unknown weight_map (remote HF repo or single unindexed file)
        if mode == "pp" and world_size > 1 and layer_range:
            frac = (layer_range[1] - layer_range[0]) / max(m_info["num_layers"], 1)
            est_bytes = int(m_info["weights_bytes"] * frac)
        elif mode == "tp" and world_size > 1:
            est_bytes = int(m_info["weights_bytes"])  # TP reads all shards then slices columns/rows
        else:
            est_bytes = int(m_info["weights_bytes"])
        return [], est_bytes

    if mode != "pp" or world_size <= 1 or not layer_range:
        all_files = sorted(set(wmap.values()))
        total_b = sum(shard_sizes.get(fn, 0) for fn in all_files) or m_info["weights_bytes"]
        return all_files, int(total_b)

    start_l, end_l = int(layer_range[0]), int(layer_range[1])
    needed = set()
    is_first_stage = (rank == world_size - 1)
    is_last_stage = (rank == 0)

    for tensor_name, shard_fn in wmap.items():
        if tensor_name == "*":
            needed.add(shard_fn)
            continue
        m = LAYER_TENSOR_RE.search(tensor_name) or ALT_LAYER_RE.search(tensor_name)
        if m:
            idx = int(m.group(1))
            if start_l <= idx < end_l:
                needed.add(shard_fn)
        else:
            tn_l = tensor_name.lower()
            is_embed = any(k in tn_l for k in ("embed_tokens", "tok_embeddings", "wte", "vision", "visual", "mm_projector", "multi_modal"))
            is_head = any(k in tn_l for k in ("lm_head", "output.weight", "final_layernorm", "model.norm", "norm.weight", "ln_f"))
            if is_embed and is_first_stage:
                needed.add(shard_fn)
            elif is_head and is_last_stage:
                needed.add(shard_fn)
            elif not is_embed and not is_head:
                # Conservative: shared aux weights on stage 0/last
                if is_first_stage or is_last_stage:
                    needed.add(shard_fn)

    files_sorted = sorted(needed)
    total_b = sum(shard_sizes.get(fn, 0) for fn in files_sorted)
    if total_b == 0 and m_info["weights_bytes"] > 0:
        frac = (end_l - start_l) / max(m_info["num_layers"], 1)
        total_b = int(m_info["weights_bytes"] * frac)
    return files_sorted, int(total_b)


def plan_cluster_deployment(model_info, nodes, memory_mode="peak_ram", parallelism="auto", kv_ctx=8192, kv_bits=None):
    """Build a complete Whizzfer Cluster deployment plan.

    Parameters
    ----------
    model_info : dict | str
        Model metadata dict (from inspect_mlx_dir or custom) or local folder path.
    nodes : list[dict]
        Cluster nodes (primary + workers) with RAM/SSD/chip/TB/RDMA telemetry.
    memory_mode : str
        "peak_ram" (no weight spill) or "ssd_spill" (MoE cold-expert streaming).
    parallelism : str
        "auto", "tp", "pp", or "solo".
    kv_ctx : int
        Target context window in tokens.
    kv_bits : int | str | None
        KV cache quantization bits (None/"none", 8, or 4).
    """
    memory_mode = str(memory_mode or "peak_ram").strip().lower()
    if memory_mode not in ("peak_ram", "ssd_spill"):
        memory_mode = "peak_ram"
    par_req = str(parallelism or "auto").strip().lower()
    if par_req not in ("auto", "tp", "pp", "solo"):
        par_req = "auto"

    m_info = _normalize_model_info(model_info, kv_ctx=kv_ctx, kv_bits=kv_bits)
    ordered = _normalize_nodes(nodes)
    if not ordered:
        return {
            "fits": False,
            "level": "bad",
            "reason": "No online cluster nodes available.",
            "warnings": ["No online nodes found. Ensure the primary Mac is online."],
            "suggestions": [],
            "mode": "solo",
            "backend": "solo",
            "transport": "none",
            "mlx_jaccl_ring": False,
            "memory_mode": memory_mode,
            "fast_synch": False,
            "world_size": 0,
            "split": None,
            "ibv_devices": None,
            "hostfile": None,
            "coordinator_host": "127.0.0.1",
            "coordinator_port": 32320,
            "model": {k: v for k, v in m_info.items() if not k.startswith("_") and k != "config"},
            "pooled_ram_gb": 0.0,
            "pooled_ssd_gb": 0.0,
            "min_node_ram_gb": 0.0,
            "ranks": [],
        }

    warnings = []
    suggestions = []
    n_all = len(ordered)
    trans_all = _select_transport(ordered)
    primary = ordered[0]
    primary_ram = primary["effective_ram_gb"]
    total_need = m_info["total_needed_ram_gb"]

    # Determine parallelism mode & active node set
    if n_all == 1 or par_req == "solo":
        mode = "solo"
        active_nodes = [primary]
    else:
        ram_budgets = [nd["effective_ram_gb"] for nd in ordered]
        min_ram = min(ram_budgets)
        max_ram = max(ram_budgets)
        matched_ram = (max_ram - min_ram) / max(max_ram, 1e-6) <= 0.15
        # TP shards weights ~evenly across N ranks (+ small replicated norms/embeddings/KV headroom)
        tp_per_rank_need = (m_info["weights_gb"] / n_all) * 1.12 + (m_info["kv_gb"] / n_all) + 0.5
        fits_equal_tp = (not m_info["weights_known"]) or (tp_per_rank_need <= min_ram * 0.94)
        fits_primary_comfortably = m_info["weights_known"] and (total_need <= primary_ram * 0.90)

        if par_req == "tp":
            mode = "tp"
            active_nodes = ordered
            if not m_info["supports_tp"]:
                warnings.append(f"Model architecture {m_info['model_type'] or 'unknown'} may not support Tensor Parallel; PP is safer.")
            if trans_all["backend"] != "jaccl":
                warnings.append("Tensor Parallel over TCP (non-RDMA) adds high all-reduce latency; Pipeline Parallel is recommended on TB4/LAN.")
        elif par_req == "pp":
            mode = "pp"
            active_nodes = ordered
            if not m_info["supports_pp"]:
                warnings.append(f"Model architecture {m_info['model_type'] or 'unknown'} may not support Pipeline Parallel.")
        else:
            # parallelism == "auto"
            if trans_all["backend"] == "jaccl" and m_info["supports_tp"] and (
                (matched_ram and fits_equal_tp)
                or (not matched_ram and fits_equal_tp and total_need <= n_all * min_ram * 0.92)
            ):
                # Equal-budget TB5 RDMA Tensor Parallel
                mode = "tp"
                active_nodes = ordered
                if not matched_ram:
                    suggestions.append(
                        f"Using equal-budget TB5 RDMA Tensor Parallel across {n_all} nodes (bounded by {min_ram:.1f} GB smallest node). "
                        "Switch to Pipeline Parallel to unlock full asymmetric RAM for longer contexts."
                    )
            elif fits_primary_comfortably and trans_all["backend"] == "ring":
                # Don't slow down by hopping over TB4/LAN TCP to a slower secondary when Primary fits cleanly
                mode = "solo"
                active_nodes = [primary]
                suggestions.append(
                    f"Model (~{total_need:.1f} GB) fits comfortably on {primary['name']} ({primary_ram:.1f} GB wired budget); "
                    "running solo avoids TB4/LAN TCP hop overhead."
                )
            elif trans_all["backend"] == "jaccl" and not matched_ram and not fits_equal_tp:
                mode = "pp"
                active_nodes = ordered
            else:
                mode = "pp"
                active_nodes = ordered

    # Recompute transport for final active_nodes (in case auto selected solo)
    trans = _select_transport(active_nodes)
    world_size = len(active_nodes)
    pooled_ram_gb = round(sum(nd["effective_ram_gb"] for nd in active_nodes), 3)
    pooled_ssd_gb = round(sum(nd["ssd_budget_gb"] for nd in active_nodes), 3)
    min_node_ram_gb = round(min(nd["effective_ram_gb"] for nd in active_nodes), 3)

    # Layer split & per-rank memory/shard assignments
    split = None
    layer_ranges = None
    if mode == "pp" and world_size > 1:
        split = _compute_pp_split(active_nodes, m_info, memory_mode=memory_mode)
        layer_ranges = _pp_layer_ranges(split, m_info["num_layers"])

    ranks_out = []
    any_rank_ram_overflow = False
    any_rank_ssd_overflow = False
    min_headroom_gb = float("inf")

    for r, nd in enumerate(active_nodes):
        lrange = layer_ranges[r] if layer_ranges else [0, m_info["num_layers"]]
        n_rank_layers = (lrange[1] - lrange[0]) if mode == "pp" else m_info["num_layers"]
        shard_files, shard_bytes = _assign_shards_for_rank(r, world_size, mode, lrange if mode == "pp" else None, m_info)

        # Estimate active RAM required on this rank
        if mode == "solo":
            rank_weights_gb = m_info["active_weights_gb"] if (memory_mode == "ssd_spill" and m_info["is_moe"]) else m_info["weights_gb"]
            rank_kv_gb = m_info["kv_gb"]
            rank_oh_gb = m_info["overhead_gb"]
        elif mode == "tp":
            base_w = m_info["active_weights_gb"] if (memory_mode == "ssd_spill" and m_info["is_moe"]) else m_info["weights_gb"]
            rank_weights_gb = (base_w / world_size) * 1.06
            rank_kv_gb = m_info["kv_gb"] / world_size
            rank_oh_gb = max(0.35, m_info["overhead_gb"] / world_size)
        else:
            # PP
            frac = n_rank_layers / max(m_info["num_layers"], 1)
            base_w = m_info["active_weights_gb"] if (memory_mode == "ssd_spill" and m_info["is_moe"]) else m_info["weights_gb"]
            embed_head = min(1.5, m_info["weights_gb"] * 0.04) if (r == 0 or r == world_size - 1) and m_info["weights_known"] else 0.0
            rank_weights_gb = max(0.0, base_w - 2 * min(1.5, m_info["weights_gb"] * 0.04)) * frac + embed_head
            rank_kv_gb = m_info["kv_gb"] * frac
            rank_oh_gb = max(0.25, m_info["overhead_gb"] / world_size)

        est_ram_gb = round(rank_weights_gb + rank_kv_gb + rank_oh_gb, 3)
        headroom_gb = round(nd["effective_ram_gb"] - est_ram_gb, 3)
        if m_info["weights_known"] and headroom_gb < 0:
            any_rank_ram_overflow = True
        min_headroom_gb = min(min_headroom_gb, headroom_gb)

        shard_gb = shard_bytes / GB
        ssd_fits = (shard_gb <= nd["ssd_budget_gb"]) if nd["ssd_budget_gb"] > 0 else (shard_gb == 0)
        if not ssd_fits and m_info["weights_known"]:
            any_rank_ssd_overflow = True

        # SSD budget remaining for per-rank KV parking (after shard storage)
        kv_park_gb = max(0.0, nd["ssd_budget_gb"] - shard_gb)
        ranks_out.append({
            "rank": r,
            "node_id": nd["node_id"],
            "name": nd["name"],
            "role": nd["role"],
            "ip": nd["ip"],
            "chip": nd["chip"],
            "bw_gbps": nd["bw_gbps"],
            "ram_gb": nd["ram_gb"],
            "ram_pct": nd["ram_pct"],
            "wired_limit_gb": nd["wired_limit_gb"],
            "effective_ram_gb": nd["effective_ram_gb"],
            "ssd_budget_gb": nd["ssd_budget_gb"],
            "kv_park_bytes": int(kv_park_gb * GB),
            "layer_range": lrange,
            "num_layers": n_rank_layers,
            "est_ram_gb": est_ram_gb,
            "headroom_gb": headroom_gb,
            "shard_files": shard_files,
            "shard_bytes": shard_bytes,
            "shard_gb": round(shard_gb, 3),
            "ssd_fits": ssd_fits,
        })

    if min_headroom_gb == float("inf"):
        min_headroom_gb = 0.0

    # Memory-mode checks & guardrails
    fits = True
    level = "ok"
    reason = ""
    dense_spill_warning = False

    if memory_mode == "peak_ram":
        if m_info["weights_known"] and (total_need > pooled_ram_gb or any_rank_ram_overflow):
            fits = False
            level = "bad"
            reason = (
                f"Peak RAM mode: active weights + KV (~{total_need:.1f} GB) exceed available cluster wired RAM "
                f"({pooled_ram_gb:.1f} GB across {world_size} node(s))."
            )
            warnings.append(reason)
            if m_info["is_moe"]:
                suggestions.append("Switch memory_mode to 'ssd_spill' to stream cold MoE experts from SSD.")
            else:
                suggestions.append("Use a smaller quantization, lower context length, quantize KV cache, or add another Mac.")
        elif any_rank_ssd_overflow:
            level = "tight"
            warnings.append("Assigned safetensors shards exceed at least one node's SSD quota slider.")
    else:
        # memory_mode == "ssd_spill"
        fp_guard = _check_dense_spill_via_fastpaths(m_info["config"], memory_mode, int(pooled_ram_gb * GB))
        exceeds_ram = m_info["weights_known"] and (total_need > pooled_ram_gb or any_rank_ram_overflow)
        if not m_info["is_moe"] and exceeds_ram:
            dense_spill_warning = True
            msg = (
                (fp_guard or {}).get("warning")
                or (fp_guard or {}).get("message")
                or f"Dense model (~{total_need:.1f} GB) exceeds pooled wired RAM ({pooled_ram_gb:.1f} GB): "
                   "SSD weight spilling on dense models drops decode speed to < 2 tok/s."
            )
            warnings.append(msg)
            level = "warn"
            if m_info["weights_gb"] > pooled_ram_gb + pooled_ssd_gb:
                fits = False
                level = "bad"
                reason = f"Model weights (~{m_info['weights_gb']:.1f} GB) exceed combined cluster RAM + SSD quota."
                warnings.append(reason)
            else:
                reason = msg
        elif m_info["is_moe"]:
            # MoE cold-expert streaming: active dense + hot experts + KV must fit in pooled RAM
            moe_active_need = m_info["active_weights_gb"] + m_info["kv_gb"] + m_info["overhead_gb"]
            if m_info["weights_known"] and moe_active_need > pooled_ram_gb:
                fits = False
                level = "bad"
                reason = (
                    f"MoE SSD spill: active dense weights + KV (~{moe_active_need:.1f} GB) still exceed pooled wired RAM "
                    f"({pooled_ram_gb:.1f} GB)."
                )
                warnings.append(reason)
            elif m_info["weights_known"] and m_info["weights_gb"] > pooled_ram_gb + pooled_ssd_gb:
                fits = False
                level = "bad"
                reason = f"MoE total weights (~{m_info['weights_gb']:.1f} GB) exceed pooled RAM + SSD quota."
                warnings.append(reason)
            else:
                reason = (
                    f"MoE SSD spill ready on {world_size} node(s) ({mode.upper()} via {trans['backend']}; "
                    f"{pooled_ram_gb:.1f} GB wired RAM + {pooled_ssd_gb:.1f} GB SSD quota)."
                )

    if fits and not reason:
        if not m_info["weights_known"]:
            level = "tight"
            reason = (
                f"{mode.upper()} via {trans['backend']} across {world_size} node(s) "
                f"({pooled_ram_gb:.1f} GB wired RAM pooled; remote model weight size not cached yet)."
            )
            warnings.append("Remote model size not cached locally yet; memory fit is estimated.")
        elif min_headroom_gb < 1.0:
            level = "tight"
            reason = (
                f"Tight fit ({mode.upper()} via {trans['backend']}): ~{min_headroom_gb:.1f} GB min per-node headroom "
                f"across {world_size} node(s) ({pooled_ram_gb:.1f} GB pooled wired RAM)."
            )
            warnings.append(f"Tight wired RAM headroom (~{min_headroom_gb:.1f} GB on tightest node).")
        else:
            reason = (
                f"Fits in {mode.upper()} via {trans['backend']} across {world_size} node(s) "
                f"(~{total_need:.1f} GB of {pooled_ram_gb:.1f} GB pooled wired RAM)."
            )

    # fast_synch recommendation: True ONLY for jaccl + peak_ram with >=1 GB headroom (avoid mlx#3142/#3830 deadlocks)
    fast_synch = bool(
        trans["backend"] == "jaccl"
        and memory_mode == "peak_ram"
        and fits
        and (not m_info["weights_known"] or min_headroom_gb >= 1.0)
    )

    return {
        "fits": fits,
        "level": level,
        "reason": reason,
        "warnings": warnings,
        "suggestions": suggestions,
        "dense_spill_warning": dense_spill_warning,
        "mode": mode,
        "backend": trans["backend"],
        "transport": trans["transport"],
        "mlx_jaccl_ring": trans["mlx_jaccl_ring"],
        "memory_mode": memory_mode,
        "fast_synch": fast_synch,
        "world_size": world_size,
        "split": split,
        "ibv_devices": trans["ibv_devices"],
        "hostfile": trans["hostfile"],
        "coordinator_host": trans["coordinator_host"],
        "coordinator_port": trans["coordinator_port"],
        "model": {k: v for k, v in m_info.items() if not k.startswith("_") and k != "config"},
        "pooled_ram_gb": pooled_ram_gb,
        "pooled_ssd_gb": pooled_ssd_gb,
        "min_node_ram_gb": min_node_ram_gb,
        "min_headroom_gb": round(min_headroom_gb, 3),
        "ranks": ranks_out,
    }
