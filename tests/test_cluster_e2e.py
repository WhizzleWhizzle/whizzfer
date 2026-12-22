"""End-to-end verification suite for Whizzfer Cluster.

Covers:
  A. mTLS PKI, single-use 6-digit pairing tokens, unauthenticated rejection,
     Coordinator <-> Worker mTLS lifecycle (probe, 2s link benchmark, push update,
     HTTP 206 Range shard sync, 2-rank RDMA barrier + timeout fast-fail,
     installer.sh bash -n, tuning.plist plutil -lint, offline failover callback).
  B. Real 2-process mlx.distributed (ring) loopback over 127.0.0.1 ephemeral ports:
     mx.distributed.init(backend="ring", strict=True), broadcast_json UTF-8 over
     all_sum(stream=mx.cpu), 2-rank Asymmetric PP (split=[3, 1]) and TP on real tiny
     muse_glimmer and qwen3 models (max_diff < 1e-3 vs single-process reference),
     plus real 2-rank async_chunked_prefill_pp and distributed_speculative_generate.
  C. Planner across 4 M4 Pro pairing scenarios, selective PP safetensors shard
     assignment, dense-spill < 2 tok/s warning, apply_node_memory_limits,
     DiskKVParker atomic write / LRU eviction / reload, ArraysCache snapshot/rollback
     on qwen3_5_moe, DFlash2Runner, MTPRunner stateless logits-processor guard
     (mlx-lm#1175), and MoESlotPool attached to qwen3_5_moe.
  D. Live ui_server.py + fake_engine.py (mlx-cluster) + bench_cluster.py end-to-end
     on strictly ephemeral ports with full process teardown.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

FORBIDDEN_PORTS = {5470, 8092, 8093, 8094, 8095}


def _free_port() -> int:
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in FORBIDDEN_PORTS:
            return port
    raise RuntimeError("could not allocate an ephemeral port outside reserved range")


def _http_json(
    method: str,
    url: str,
    body: dict | None = None,
    timeout: float = 10.0,
    headers: dict | None = None,
) -> tuple[int, dict | str]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


# ===========================================================================
# Part A: mTLS & Worker Lifecycle
# ===========================================================================


class TestMTLSAndWorkerLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_mtls_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_pki_and_single_use_pairing_tokens(self):
        from server.cluster.tls import ClusterPKI, PairingTokenStore

        pki_dir = os.path.join(self.tmp, "pki")
        pki = ClusterPKI(pki_dir)
        info = pki.ensure_initialized()
        self.assertTrue(os.path.isfile(info["ca_cert_path"]))
        self.assertTrue(os.path.isfile(info["primary_cert_path"]))
        self.assertEqual(len(info["ca_fingerprint"]), 64)
        self.assertEqual(len(info["primary_fingerprint"]), 64)
        self.assertNotEqual(info["ca_fingerprint"], info["primary_fingerprint"])

        issued = pki.issue_node_cert("node_test", common_name="worker-mac", ips=["127.0.0.1"])
        self.assertIn("BEGIN CERTIFICATE", issued["cert_pem"])
        self.assertIn("BEGIN EC PRIVATE KEY", issued["key_pem"])
        self.assertEqual(issued["ca_fingerprint"], info["ca_fingerprint"])
        self.assertEqual(len(issued["fingerprint"]), 64)

        tokens = PairingTokenStore(ttl_s=60.0, max_failures=3, rate_window_s=60.0)
        rec = tokens.create()
        tok = rec["token"]
        self.assertEqual(len(tok), 6)
        self.assertTrue(tok.isdigit())

        ok1, _ = tokens.consume(tok, client_ip="10.0.0.2")
        self.assertTrue(ok1)
        # Single-use: second consume must fail
        ok2, err2 = tokens.consume(tok, client_ip="10.0.0.2")
        self.assertFalse(ok2)
        self.assertEqual(err2, "invalid_or_expired")

        # Rate limiting on repeated invalid attempts
        for _ in range(2):
            ok_bad, _ = tokens.consume("000000", client_ip="10.0.0.2")
            self.assertFalse(ok_bad)
        ok_rl, err_rl = tokens.consume("000000", client_ip="10.0.0.2")
        self.assertFalse(ok_rl)
        self.assertEqual(err_rl, "rate_limited")

    def test_coordinator_worker_mtls_full_lifecycle(self):
        import deployments as dep
        from server.cluster.coordinator import ClusterCoordinator
        from server.cluster.tls import build_bootstrap_client_ssl_context, build_client_ssl_context
        from server.cluster.worker import WorkerDaemon, join_cluster

        cfg_path = os.path.join(self.tmp, "whizzfer.json")
        models_dir = os.path.join(self.tmp, "models")
        work_dir = os.path.join(self.tmp, "work")
        worker_home = os.path.join(self.tmp, "worker_home")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(work_dir, exist_ok=True)

        store = dep.Store(cfg_path)
        store.ensure_migrated()

        coord = ClusterCoordinator(
            store,
            models_dir_fn=lambda: models_dir,
            work_dir_fn=lambda: work_dir,
            control_port=0,
            bind_host="127.0.0.1",
            heartbeat_interval_s=0.3,
        )
        ctrl_port = coord.start()
        self.addCleanup(coord.stop)
        self.assertNotIn(ctrl_port, FORBIDDEN_PORTS)
        primary_url = f"https://127.0.0.1:{ctrl_port}"

        # 1. Unauthenticated client rejected on privileged Coordinator endpoints
        unauth_ctx = build_bootstrap_client_ssl_context()
        conn = http.client.HTTPSConnection("127.0.0.1", ctrl_port, timeout=3.0, context=unauth_ctx)
        conn.request("POST", "/cluster/rdma-exchange", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 403)

        conn = http.client.HTTPSConnection("127.0.0.1", ctrl_port, timeout=3.0, context=unauth_ctx)
        conn.request("GET", "/cluster/shards/test-model/shard.safetensors")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 403)

        # 2. Create 6-digit pairing token and join worker
        tok_info = coord.create_pairing_token(primary_url=primary_url)
        tok = tok_info["token"]
        self.assertEqual(len(tok), 6)
        self.assertTrue(tok.isdigit())

        worker_port = _free_port()
        joined = join_cluster(
            primary_url=primary_url,
            token=tok,
            name="secondary-test-mac",
            port=worker_port,
            home=worker_home,
            expected_ca_fingerprint=tok_info["ca_fingerprint"],
        )
        node_id = joined["node_id"]
        self.assertTrue(node_id.startswith("node_"))

        # Single-use token must reject second join attempt
        with self.assertRaises(RuntimeError):
            join_cluster(
                primary_url=primary_url,
                token=tok,
                name="replay-attacker",
                port=_free_port(),
                home=os.path.join(self.tmp, "worker_home_replay"),
            )

        # 3. Start WorkerDaemon over mTLS
        worker = WorkerDaemon(
            home=worker_home,
            host="127.0.0.1",
            port=worker_port,
            advertise_mdns=False,
            allow_self_restart=False,
        )
        actual_wport = worker.start(blocking=False)
        self.addCleanup(worker.stop)
        self.assertEqual(actual_wport, worker_port)

        # Unauthenticated client rejected by WorkerDaemon (CERT_REQUIRED TLS failure)
        with self.assertRaises((ssl.SSLError, OSError)):
            c_bad = http.client.HTTPSConnection("127.0.0.1", worker_port, timeout=3.0, context=unauth_ctx)
            try:
                c_bad.request("GET", "/worker/health")
                c_bad.getresponse().read()
            finally:
                c_bad.close()

        # 4. Coordinator <-> Worker mTLS probe_node
        probe = coord.probe_node(node_id)
        self.assertIn("chip", probe)
        self.assertIn("memory", probe)
        self.assertGreater(float(probe["memory"]["total_gb"]), 0.0)

        # 5. Coordinator <-> Worker mTLS 2s link benchmark (shortened to 0.5s for test speed)
        bench = coord.run_link_benchmark(node_ids=[node_id], duration_s=0.5)
        self.assertEqual(len(bench["links"]), 1)
        lk = bench["links"][0]
        self.assertTrue(lk["ok"], msg=f"link benchmark failed: {lk}")
        self.assertGreater(lk["rtt_us"], 0.0)
        self.assertGreater(lk["throughput_gbs"], 0.0)

        # 6. Coordinator -> Worker push_worker_update (tarball + SHA-256)
        upd = coord.push_worker_update(node_id, restart=False)
        self.assertTrue(upd["ok"])
        self.assertGreaterEqual(upd["files_count"], 5)
        self.assertTrue(os.path.isfile(os.path.join(worker_home, "runtime", "server", "serve_mlx_cluster.py")))

        # 7. HTTP 206 Range shard sync over mTLS (direct Range + WorkerDaemon resume)
        shard_dir = os.path.join(models_dir, "demo-model")
        os.makedirs(shard_dir, exist_ok=True)
        shard_name = "model-00001-of-00001.safetensors"
        shard_bytes = os.urandom(256 * 1024)
        shard_sha = hashlib.sha256(shard_bytes).hexdigest()
        with open(os.path.join(shard_dir, shard_name), "wb") as f:
            f.write(shard_bytes)

        worker_ssl = build_client_ssl_context(
            worker.paths.worker_cert, worker.paths.worker_key, worker.paths.ca_cert
        )
        c_rng = http.client.HTTPSConnection("127.0.0.1", ctrl_port, timeout=5.0, context=worker_ssl)
        c_rng.request(
            "GET",
            f"/cluster/shards/demo-model/{shard_name}",
            headers={"Range": "bytes=0-1023"},
        )
        r_rng = c_rng.getresponse()
        part0 = r_rng.read()
        c_rng.close()
        self.assertEqual(r_rng.status, 206)
        self.assertEqual(r_rng.getheader("Content-Range"), f"bytes 0-1023/{len(shard_bytes)}")
        self.assertEqual(part0, shard_bytes[:1024])

        # Seed partial .part file and resume via worker.sync_shards (uses HTTP 206 Range)
        dest_dir = os.path.join(worker.paths.cache_dir, "demo-model")
        os.makedirs(dest_dir, exist_ok=True)
        part_file = os.path.join(dest_dir, shard_name + ".part")
        with open(part_file, "wb") as pf:
            pf.write(shard_bytes[:4096])

        sync_res = worker.sync_shards(
            {
                "model_id": "demo-model",
                "files": [{"filename": shard_name, "size": len(shard_bytes), "sha256": shard_sha}],
                "source": "primary",
                "primary_url": primary_url,
            }
        )
        self.assertTrue(sync_res["ok"])
        self.assertEqual(sync_res["downloaded"], [shard_name])
        self.assertEqual(sync_res["bytes_written"], len(shard_bytes) - 4096)
        synced_path = os.path.join(dest_dir, shard_name)
        with open(synced_path, "rb") as sf:
            self.assertEqual(sf.read(), shard_bytes)

        # 8. handle_rdma_exchange: 2-rank barrier + timeout fast-fail
        p0 = base64.b64encode(b"rank0-ibv-qp-info").decode("ascii")
        p1 = base64.b64encode(b"rank1-ibv-qp-info").decode("ascii")
        results: dict[int, dict] = {}

        def _rdma_call(rk: int, pl: str):
            results[rk] = coord.handle_rdma_exchange("job-barrier-1", rk, 2, pl, timeout_s=3.0)

        t0 = threading.Thread(target=_rdma_call, args=(0, p0))
        t1 = threading.Thread(target=_rdma_call, args=(1, p1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        self.assertTrue(results[0]["ok"])
        self.assertTrue(results[1]["ok"])
        self.assertEqual(results[0]["payloads"], [p0, p1])
        self.assertEqual(results[1]["payloads"], [p0, p1])

        ts_to = time.monotonic()
        to_res = coord.handle_rdma_exchange("job-timeout-1", 0, 2, p0, timeout_s=0.35)
        elapsed_to = time.monotonic() - ts_to
        self.assertFalse(to_res["ok"])
        self.assertEqual(to_res["error"], "timeout")
        self.assertLess(elapsed_to, 1.5)

        # 9. installer.sh passes bash -n & tuning.plist passes plutil -lint
        installer_sh = coord.installer_script(primary_url, token="123456")
        inst_path = os.path.join(self.tmp, "installer.sh")
        with open(inst_path, "w", encoding="utf-8") as f:
            f.write(installer_sh)
        r_bash = subprocess.run(["bash", "-n", inst_path], capture_output=True, text=True)
        self.assertEqual(r_bash.returncode, 0, msg=f"installer.sh bash -n failed: {r_bash.stderr}")

        plist_xml = coord.tuning_plist(ram_mb=65536, disable_bridge0=True)
        plist_path = os.path.join(self.tmp, "com.whizzfer.tuning.plist")
        with open(plist_path, "w", encoding="utf-8") as f:
            f.write(plist_xml)
        self.assertIn("iogpu.wired_limit_mb=65536", plist_xml)
        self.assertIn("bridge0 down", plist_xml)
        if shutil.which("plutil"):
            r_pl = subprocess.run(["plutil", "-lint", plist_path], capture_output=True, text=True)
            self.assertEqual(r_pl.returncode, 0, msg=f"tuning.plist plutil -lint failed: {r_pl.stderr}")

        # 10. Offline failover callback fires when WorkerDaemon stops
        failover_evt = threading.Event()
        failed_ids: list[str] = []

        def _on_failover(nid: str, _node: dict):
            failed_ids.append(nid)
            failover_evt.set()

        # Wait for at least one successful heartbeat so node is marked online
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = coord.status()
            w_rec = next((n for n in st["nodes"] if n["id"] == node_id), None)
            if w_rec and w_rec["online"]:
                break
            time.sleep(0.1)

        coord.register_failover_callback(_on_failover)
        worker.stop()
        self.assertTrue(failover_evt.wait(timeout=4.0), msg="offline failover callback did not fire")
        self.assertIn(node_id, failed_ids)


# ===========================================================================
# Part B: Real 2-Process mlx.distributed (ring) Loopback Test
# ===========================================================================


_TWO_PROC_WORKER_SCRIPT = r"""
import json, os, sys
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

repo_root = os.environ["WHIZZFER_TEST_REPO"]
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "server"))

import serve_mlx_cluster as smc
from server.cluster.adapters import apply_cluster_sharding
from server.cluster.fastpaths import async_chunked_prefill_pp, distributed_speculative_generate
from mlx_lm.models import muse_glimmer, qwen3
from mlx_lm.models.cache import make_prompt_cache

group = mx.distributed.init(backend="ring", strict=True)
rank = group.rank()
size = group.size()
assert size == 2, f"expected world_size=2, got {size}"

work_dir = os.environ["WHIZZFER_TEST_WORKDIR"]
results = {"rank": rank, "size": size}

# 1. broadcast_json (UTF-8 JSON over all_sum on stream=mx.cpu, zero pickle)
payload = {
    "cmd": "generate",
    "session_id": "sess-αβγ-42",
    "prompt_ids": [1, 7, 13, 29, 55],
    "params": {"temp": 0.25, "top_p": 0.9, "nested": [True, False, None, {"k": "v"}]},
}
rx = smc.broadcast_json(group, payload if rank == 0 else None, rank)
assert rx == payload, f"broadcast_json mismatch on rank {rank}: {rx} != {payload}"
results["broadcast_ok"] = True


def _build_glimmer():
    args = muse_glimmer.ModelArgs(
        model_type="muse_glimmer",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        tie_word_embeddings=True,
        final_logit_softcapping=20.0,
        output_multiplier=0.5,
    )
    m = muse_glimmer.Model(args)
    m.load_weights(list(mx.load(os.path.join(work_dir, "glimmer.safetensors")).items()))
    mx.eval(m.parameters())
    return m


def _build_qwen3():
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=96,
        num_key_value_heads=2,
        max_position_embeddings=256,
        head_dim=16,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    m = qwen3.Model(args)
    m.load_weights(list(mx.load(os.path.join(work_dir, "qwen3.safetensors")).items()))
    mx.eval(m.parameters())
    return m


prompt_prefill = mx.array([[1, 5, 9, 13, 17]], dtype=mx.uint32)
prompt_dec1 = mx.array([[21]], dtype=mx.uint32)
prompt_dec2 = mx.array([[25]], dtype=mx.uint32)


def _run_prefill_and_decode(model):
    cache = make_prompt_cache(model)
    out0 = model(prompt_prefill, cache=cache)
    mx.eval(out0, [c.state for c in cache])
    out1 = model(prompt_dec1, cache=cache)
    mx.eval(out1, [c.state for c in cache])
    out2 = model(prompt_dec2, cache=cache)
    mx.eval(out2, [c.state for c in cache])
    return out0, out1, out2


def _max_diff_vs_ref(tag, out0, out1, out2):
    ref = mx.load(os.path.join(work_dir, f"ref_{tag}.safetensors"))
    d0 = float(mx.max(mx.abs(out0.astype(mx.float32) - ref["out0"].astype(mx.float32))).item())
    d1 = float(mx.max(mx.abs(out1.astype(mx.float32) - ref["out1"].astype(mx.float32))).item())
    d2 = float(mx.max(mx.abs(out2.astype(mx.float32) - ref["out2"].astype(mx.float32))).item())
    return max(d0, d1, d2)


# 2. muse_glimmer Asymmetric PP split=[3, 1]
mg_pp = _build_glimmer()
info_mg_pp = apply_cluster_sharding(mg_pp, group, "pp", split=[3, 1])
if rank == 0:
    assert len(mg_pp.layers) == 3, f"expected 3 layers on rank 0, got {len(mg_pp.layers)}"
else:
    assert len(mg_pp.layers) == 1, f"expected 1 layer on rank 1, got {len(mg_pp.layers)}"
o0, o1, o2 = _run_prefill_and_decode(mg_pp)
if rank == 0:
    results["glimmer_pp_max_diff"] = _max_diff_vs_ref("glimmer", o0, o1, o2)
    results["glimmer_pp_info"] = info_mg_pp

# 3. muse_glimmer TP
mg_tp = _build_glimmer()
info_mg_tp = apply_cluster_sharding(mg_tp, group, "tp")
o0, o1, o2 = _run_prefill_and_decode(mg_tp)
if rank == 0:
    results["glimmer_tp_max_diff"] = _max_diff_vs_ref("glimmer", o0, o1, o2)
    results["glimmer_tp_info"] = info_mg_tp

# 4. qwen3 Asymmetric PP split=[3, 1]
q3_pp = _build_qwen3()
info_q3_pp = apply_cluster_sharding(q3_pp, group, "pp", split=[3, 1])
if rank == 0:
    assert len(q3_pp.layers) == 3
else:
    assert len(q3_pp.layers) == 1
o0, o1, o2 = _run_prefill_and_decode(q3_pp)
if rank == 0:
    results["qwen3_pp_max_diff"] = _max_diff_vs_ref("qwen3", o0, o1, o2)
    results["qwen3_pp_info"] = info_q3_pp

# 5. qwen3 TP
q3_tp = _build_qwen3()
info_q3_tp = apply_cluster_sharding(q3_tp, group, "tp")
o0, o1, o2 = _run_prefill_and_decode(q3_tp)
if rank == 0:
    results["qwen3_tp_max_diff"] = _max_diff_vs_ref("qwen3", o0, o1, o2)
    results["qwen3_tp_info"] = info_q3_tp

# 6. Real 2-rank async_chunked_prefill_pp on qwen3 PP split=[3, 1]
q3_pp2 = _build_qwen3()
apply_cluster_sharding(q3_pp2, group, "pp", split=[3, 1])
long_prompt = mx.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=mx.uint32)
cache_async = make_prompt_cache(q3_pp2)
ap_res = async_chunked_prefill_pp(
    q3_pp2, long_prompt, cache_async, group, chunk_size=4, compute_last_logits=True
)
results["async_pp_mode"] = ap_res["mode"]
results["async_pp_chunks"] = ap_res["chunks"]
if rank == 0:
    ref_ap = mx.load(os.path.join(work_dir, "ref_qwen3_async.safetensors"))["last_logits"]
    got_ap = ap_res["logits"][:, -1:, :]
    results["async_pp_max_diff"] = float(
        mx.max(mx.abs(got_ap.astype(mx.float32) - ref_ap.astype(mx.float32))).item()
    )

# 7. Real 2-rank distributed_speculative_generate on qwen3 TP
q3_tp2 = _build_qwen3()
apply_cluster_sharding(q3_tp2, group, "tp")
draft_m = _build_qwen3() if rank == 0 else None
spec_toks = []
gen = distributed_speculative_generate(
    mx.array([1, 5, 9, 13], dtype=mx.uint32),
    q3_tp2,
    draft_m,
    group=group,
    num_draft_tokens=3,
    max_tokens=6,
    greedy=True,
)
try:
    while True:
        tok, _lp, _fd = next(gen)
        spec_toks.append(int(tok))
except StopIteration as stop:
    spec_stats = stop.value
if rank == 0:
    results["spec_tokens"] = spec_toks
    results["spec_stats"] = spec_stats.to_dict() if spec_stats else {}

# Final CPU barrier before clean exit
b = mx.distributed.all_sum(mx.array(1.0, dtype=mx.float32), group=group, stream=mx.cpu)
mx.eval(b)

with open(os.path.join(work_dir, f"result_rank{rank}.json"), "w", encoding="utf-8") as f:
    json.dump(results, f)
"""


class TestTwoProcessMLXDistributed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_2proc_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_two_process_ring_broadcast_pp_tp_and_fastpaths(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models import muse_glimmer, qwen3
        from mlx_lm.models.cache import make_prompt_cache

        mx.random.seed(1234)

        # Save shared deterministic weights + compute single-process reference logits
        glimmer_args = muse_glimmer.ModelArgs(
            model_type="muse_glimmer",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=96,
            sliding_window=8,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
            tie_word_embeddings=True,
            final_logit_softcapping=20.0,
            output_multiplier=0.5,
        )
        glimmer_ref = muse_glimmer.Model(glimmer_args)
        mx.eval(glimmer_ref.parameters())
        mx.save_safetensors(
            os.path.join(self.tmp, "glimmer.safetensors"),
            dict(tree_flatten(glimmer_ref.parameters())),
        )

        qwen3_args = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-6,
            vocab_size=96,
            num_key_value_heads=2,
            max_position_embeddings=256,
            head_dim=16,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
        )
        qwen3_ref = qwen3.Model(qwen3_args)
        mx.eval(qwen3_ref.parameters())
        mx.save_safetensors(
            os.path.join(self.tmp, "qwen3.safetensors"),
            dict(tree_flatten(qwen3_ref.parameters())),
        )

        prompt_prefill = mx.array([[1, 5, 9, 13, 17]], dtype=mx.uint32)
        prompt_dec1 = mx.array([[21]], dtype=mx.uint32)
        prompt_dec2 = mx.array([[25]], dtype=mx.uint32)

        for tag, model in (("glimmer", glimmer_ref), ("qwen3", qwen3_ref)):
            cache = make_prompt_cache(model)
            o0 = model(prompt_prefill, cache=cache)
            mx.eval(o0, [c.state for c in cache])
            o1 = model(prompt_dec1, cache=cache)
            mx.eval(o1, [c.state for c in cache])
            o2 = model(prompt_dec2, cache=cache)
            mx.eval(o2, [c.state for c in cache])
            mx.save_safetensors(
                os.path.join(self.tmp, f"ref_{tag}.safetensors"),
                {"out0": o0, "out1": o1, "out2": o2},
            )

        # Single-process reference for async_chunked_prefill_pp
        long_prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.uint32)
        cache_ap = make_prompt_cache(qwen3_ref)
        ref_ap_out = qwen3_ref(long_prompt, cache=cache_ap)
        mx.eval(ref_ap_out)
        mx.save_safetensors(
            os.path.join(self.tmp, "ref_qwen3_async.safetensors"),
            {"last_logits": ref_ap_out[:, -1:, :]},
        )

        # Single-process greedy reference for distributed_speculative_generate
        spec_prompt = mx.array([1, 5, 9, 13], dtype=mx.uint32)
        c_spec = make_prompt_cache(qwen3_ref)
        qwen3_ref(spec_prompt[:-1][None], cache=c_spec)
        mx.eval([c.state for c in c_spec])
        y = spec_prompt[-1:]
        ref_spec_toks = []
        for _ in range(6):
            lg = qwen3_ref(y[None], cache=c_spec)[:, -1, :]
            tok = int(mx.argmax(lg, axis=-1).item())
            ref_spec_toks.append(tok)
            y = mx.array([tok], dtype=mx.uint32)

        # Spawn 2 real OS subprocesses with ephemeral loopback ports
        p0, p1 = _free_port(), _free_port()
        while p1 == p0:
            p1 = _free_port()
        hostfile = os.path.join(self.tmp, "hostfile.json")
        with open(hostfile, "w", encoding="utf-8") as f:
            json.dump([[f"127.0.0.1:{p0}"], [f"127.0.0.1:{p1}"]], f)

        worker_script = os.path.join(self.tmp, "worker_2proc.py")
        with open(worker_script, "w", encoding="utf-8") as f:
            f.write(_TWO_PROC_WORKER_SCRIPT)

        procs: list[subprocess.Popen] = []
        try:
            for r in (0, 1):
                env = dict(
                    os.environ,
                    MLX_RANK=str(r),
                    MLX_HOSTFILE=hostfile,
                    WHIZZFER_TEST_REPO=str(REPO_ROOT),
                    WHIZZFER_TEST_WORKDIR=self.tmp,
                )
                procs.append(
                    subprocess.Popen(
                        [sys.executable, worker_script],
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )

            outputs = []
            for r, pr in enumerate(procs):
                out, err = pr.communicate(timeout=60)
                outputs.append((r, pr.returncode, out, err))
            for r, rc, out, err in outputs:
                self.assertEqual(rc, 0, msg=f"rank {r} failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.kill()
                    pr.wait(timeout=5)

        with open(os.path.join(self.tmp, "result_rank0.json"), encoding="utf-8") as f:
            r0 = json.load(f)
        with open(os.path.join(self.tmp, "result_rank1.json"), encoding="utf-8") as f:
            r1 = json.load(f)

        self.assertTrue(r0["broadcast_ok"])
        self.assertTrue(r1["broadcast_ok"])
        self.assertLess(r0["glimmer_pp_max_diff"], 1e-3, msg=f"muse_glimmer PP diff: {r0}")
        self.assertLess(r0["glimmer_tp_max_diff"], 1e-3, msg=f"muse_glimmer TP diff: {r0}")
        self.assertLess(r0["qwen3_pp_max_diff"], 1e-3, msg=f"qwen3 PP diff: {r0}")
        self.assertLess(r0["qwen3_tp_max_diff"], 1e-3, msg=f"qwen3 TP diff: {r0}")
        self.assertEqual(r0["async_pp_mode"], "async_overlap_pp")
        self.assertEqual(r0["async_pp_chunks"], 3)
        self.assertLess(r0["async_pp_max_diff"], 1e-3, msg=f"async PP diff: {r0}")
        self.assertEqual(r0["spec_tokens"], ref_spec_toks)
        self.assertGreater(r0["spec_stats"]["accepted_tokens"], 0)


# ===========================================================================
# Part C: Planner, Memory Budgets & Fast Paths
# ===========================================================================


class TestPlannerMemoryAndFastPaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_fastpaths_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_planner_four_m4_pro_scenarios(self):
        from server.cluster.planner import plan_cluster_deployment

        m4_pro_24 = {
            "id": "mac-primary",
            "name": "M4 Pro 24GB",
            "role": "primary",
            "chip": "Apple M4 Pro",
            "ram_gb": 24,
            "ram_pct": 85,
            "wired_limit_gb": 19.5,
            "ssd_free_gb": 300,
            "ssd_pct": 60,
            "ip": "169.254.1.1",
            "rdma_ready": False,
            "rdma_devices": [],
        }

        # Scenario 1: 24 + 16 GB over TB4 (non-RDMA) -> asymmetric PP over ring
        m4_16_tb4 = {
            "id": "mac-16",
            "name": "M4 16GB",
            "role": "secondary",
            "chip": "Apple M4",
            "ram_gb": 16,
            "ram_pct": 85,
            "wired_limit_gb": 12.0,
            "ssd_free_gb": 200,
            "ssd_pct": 60,
            "ip": "169.254.1.2",
            "rdma_ready": False,
            "rdma_devices": [],
        }
        plan1 = plan_cluster_deployment(
            {"name": "qwen3-32b-4bit", "model_type": "qwen3", "num_layers": 64, "weights_gb": 20.0},
            [m4_pro_24, m4_16_tb4],
            memory_mode="peak_ram",
            parallelism="auto",
            kv_ctx=4096,
        )
        self.assertTrue(plan1["fits"])
        self.assertEqual(plan1["backend"], "ring")
        self.assertEqual(plan1["mode"], "pp")
        self.assertEqual(sum(plan1["split"]), 64)
        self.assertGreater(plan1["split"][0], plan1["split"][1])  # 24GB > 16GB
        self.assertFalse(plan1["fast_synch"])

        # Scenario 2: 24 + 24 GB over TB5 RDMA -> TP over jaccl
        m4_pro_24_tb5_a = dict(m4_pro_24, rdma_ready=True, rdma_devices=["rdma_en2"])
        m4_pro_24_tb5_b = dict(
            m4_pro_24,
            id="mac-sec-24",
            name="M4 Pro 24GB #2",
            role="secondary",
            ip="169.254.1.2",
            rdma_ready=True,
            rdma_devices=["rdma_en2"],
        )
        plan2 = plan_cluster_deployment(
            {"name": "glimmer-30b-4bit", "model_type": "muse_glimmer", "num_layers": 52, "weights_gb": 22.0},
            [m4_pro_24_tb5_a, m4_pro_24_tb5_b],
            memory_mode="peak_ram",
            parallelism="auto",
            kv_ctx=4096,
        )
        self.assertTrue(plan2["fits"])
        self.assertEqual(plan2["backend"], "jaccl")
        self.assertEqual(plan2["mode"], "tp")
        self.assertTrue(plan2["fast_synch"])
        self.assertEqual(plan2["ibv_devices"], [[None, "rdma_en2"], ["rdma_en2", None]])

        # Scenario 3: 24 + 32 GB over TB4 -> asymmetric PP over ring (Rank 1 gets more layers)
        m4_pro_32_tb4 = dict(
            m4_16_tb4,
            id="mac-32",
            name="M4 Pro 32GB",
            chip="Apple M4 Pro",
            ram_gb=32,
            wired_limit_gb=25.0,
        )
        plan3 = plan_cluster_deployment(
            {"name": "llama-70b-4bit", "model_type": "llama", "num_layers": 80, "weights_gb": 32.0},
            [m4_pro_24, m4_pro_32_tb4],
            memory_mode="peak_ram",
            parallelism="auto",
            kv_ctx=4096,
        )
        self.assertTrue(plan3["fits"])
        self.assertEqual(plan3["backend"], "ring")
        self.assertEqual(plan3["mode"], "pp")
        self.assertEqual(sum(plan3["split"]), 80)
        self.assertGreater(plan3["split"][1], plan3["split"][0])  # 32GB > 24GB

        # Scenario 4: 24 + 64 GB over TB5 RDMA with 50 GB model -> asymmetric PP over jaccl
        m4_max_64_tb5 = dict(
            m4_pro_24_tb5_b,
            id="mac-64",
            name="M4 Max 64GB",
            chip="Apple M4 Max",
            ram_gb=64,
            wired_limit_gb=50.0,
        )
        plan4 = plan_cluster_deployment(
            {"name": "qwen3-72b-4bit", "model_type": "qwen3", "num_layers": 80, "weights_gb": 50.0},
            [m4_pro_24_tb5_a, m4_max_64_tb5],
            memory_mode="peak_ram",
            parallelism="auto",
            kv_ctx=4096,
        )
        self.assertTrue(plan4["fits"])
        self.assertEqual(plan4["backend"], "jaccl")
        self.assertEqual(plan4["mode"], "pp")
        self.assertEqual(sum(plan4["split"]), 80)
        self.assertGreater(plan4["split"][1], plan4["split"][0])  # 64GB M4 Max >> 24GB M4 Pro

    def test_planner_selective_pp_shards_and_dense_spill_warning(self):
        from server.cluster.planner import plan_cluster_deployment

        mdir = os.path.join(self.tmp, "sharded_model")
        os.makedirs(mdir, exist_ok=True)
        with open(os.path.join(mdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_type": "qwen3",
                    "num_hidden_layers": 8,
                    "hidden_size": 4096,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                },
                f,
            )
        weight_map = {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}
        for i in range(4):
            weight_map[f"model.layers.{i}.self_attn.q_proj.weight"] = "model-00001-of-00002.safetensors"
        for i in range(4, 8):
            weight_map[f"model.layers.{i}.self_attn.q_proj.weight"] = "model-00002-of-00002.safetensors"
        weight_map["model.norm.weight"] = "model-00002-of-00002.safetensors"
        weight_map["lm_head.weight"] = "model-00002-of-00002.safetensors"
        with open(os.path.join(mdir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"weight_map": weight_map}, f)
        for fn in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            with open(os.path.join(mdir, fn), "wb") as f:
                f.write(b"\x00" * 65536)

        n0 = {"id": "p", "name": "P", "role": "primary", "chip": "Apple M4 Pro", "ram_gb": 24, "wired_limit_gb": 18.0, "ssd_free_gb": 100, "ssd_pct": 50, "ip": "127.0.0.1"}
        n1 = {"id": "w", "name": "W", "role": "secondary", "chip": "Apple M4 Pro", "ram_gb": 24, "wired_limit_gb": 18.0, "ssd_free_gb": 100, "ssd_pct": 50, "ip": "127.0.0.1"}
        plan = plan_cluster_deployment({"path": mdir, "weights_gb": 22.0}, [n0, n1], parallelism="pp")
        self.assertEqual(plan["split"], [4, 4])
        # Reverse PP order: Rank 0 holds layers [4, 8) + lm_head -> shard 2 only!
        # Rank 1 holds layers [0, 4) + embed_tokens -> shard 1 only!
        self.assertEqual(plan["ranks"][0]["shard_files"], ["model-00002-of-00002.safetensors"])
        self.assertEqual(plan["ranks"][1]["shard_files"], ["model-00001-of-00002.safetensors"])

        # Dense-spill < 2 tok/s warning
        spill_plan = plan_cluster_deployment(
            {"name": "dense-70b", "model_type": "llama", "num_layers": 80, "weights_gb": 50.0, "is_moe": False},
            [n0, n1],
            memory_mode="ssd_spill",
            parallelism="pp",
        )
        self.assertTrue(spill_plan["dense_spill_warning"])
        self.assertEqual(spill_plan["level"], "warn")
        self.assertTrue(any("< 2 tok/s" in w for w in spill_plan["warnings"]), msg=spill_plan["warnings"])

    def test_memory_limits_and_disk_kv_parker(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache
        from server.cluster.memory import DiskKVParker, apply_node_memory_limits

        res = apply_node_memory_limits(ram_pct=75.0, is_primary=True)
        self.assertTrue(res["applied"])
        self.assertLessEqual(
            res["wired_limit_bytes"],
            res["max_recommended_working_set_bytes"] - res["reserve_bytes"],
        )

        # Build 3 real KVCache sessions (~40 KiB each)
        def _make_kv(seed_val: float):
            c = KVCache()
            k = mx.full((1, 2, 16, 32), seed_val, dtype=mx.float16)
            v = mx.full((1, 2, 16, 32), seed_val + 1.0, dtype=mx.float16)
            c.update_and_fetch(k, v)
            mx.eval(c.keys, c.values)
            return [c]

        kv_dir = os.path.join(self.tmp, "kv_park")
        # Measure size of one parked session first
        probe_parker = DiskKVParker(kv_dir, max_bytes=10 * 1024 * 1024, rank=0)
        rec0 = probe_parker.park("probe", _make_kv(1.0), metadata={"tag": "probe"}, tokens=16)
        self.assertIsNotNone(rec0)
        one_sz = rec0["size_bytes"]
        probe_parker.evict_all()

        # Set quota to fit exactly 2 sessions so 3rd triggers LRU eviction
        parker = DiskKVParker(kv_dir, max_bytes=int(one_sz * 2.4), rank=0)
        self.assertIsNotNone(parker.park("s1", _make_kv(1.0), metadata={"tag": "one"}, tokens=16))
        self.assertIsNotNone(parker.park("s2", _make_kv(2.0), metadata={"tag": "two"}, tokens=16))
        # Touch s1 so s2 becomes the LRU victim
        loaded_s1, meta_s1 = parker.load("s1")
        self.assertIsNotNone(loaded_s1)
        self.assertEqual(meta_s1.get("tag"), "one")
        self.assertAlmostEqual(float(loaded_s1[0].keys[0, 0, 0, 0].item()), 1.0, places=3)

        # Parking s3 must evict s2 (keeping s1 and s3)
        self.assertIsNotNone(parker.park("s3", _make_kv(3.0), metadata={"tag": "three"}, tokens=16))
        self.assertTrue(parker.has("s1"))
        self.assertFalse(parker.has("s2"))
        self.assertTrue(parker.has("s3"))
        st = parker.stats()
        self.assertEqual(st["sessions_parked"], 2)
        self.assertGreaterEqual(st["evictions"], 1)
        self.assertEqual(st["hits"], 1)
        self.assertLessEqual(st["used_bytes"], parker.max_bytes)

        # Reload from fresh DiskKVParker instance to verify atomic index persistence
        parker2 = DiskKVParker(kv_dir, max_bytes=int(one_sz * 2.4), rank=0)
        self.assertTrue(parker2.has("s1"))
        self.assertTrue(parker2.has("s3"))
        loaded_s3, _ = parker2.load("s3")
        self.assertIsNotNone(loaded_s3)
        self.assertAlmostEqual(float(loaded_s3[0].keys[0, 0, 0, 0].item()), 3.0, places=3)

    def test_arrays_cache_snapshot_rollback_qwen3_5_moe(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models import qwen3_5_moe
        from mlx_lm.models.cache import make_prompt_cache
        from server.cluster.fastpaths import can_rollback_caches, restore_caches, snapshot_caches

        mx.random.seed(77)
        tcfg = {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 64,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
        m_live = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=tcfg))
        mx.eval(m_live.parameters())
        m_ref = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=tcfg))
        m_ref.load_weights(list(tree_flatten(m_live.parameters())))
        mx.eval(m_ref.parameters())

        c_live = make_prompt_cache(m_live)
        c_ref = make_prompt_cache(m_ref)
        self.assertTrue(can_rollback_caches(c_live))

        prompt = mx.array([[1, 2, 3, 4]], dtype=mx.uint32)
        m_live(prompt, cache=c_live)
        m_ref(prompt, cache=c_ref)
        mx.eval([c.state for c in c_live], [c.state for c in c_ref])

        snap = snapshot_caches(c_live)
        self.assertTrue(snap.has_recurrent)

        # Mutate live cache with rejected speculative tokens
        m_live(mx.array([[9, 10, 11]], dtype=mx.uint32), cache=c_live)
        mx.eval([c.state for c in c_live])

        rb = restore_caches(c_live, snap, trim_tokens=3)
        self.assertEqual(rb["mode"], "snapshot_restore")
        self.assertTrue(rb["needs_replay"])

        # After rollback, next token logits must match untouched reference exactly!
        nxt = mx.array([[5]], dtype=mx.uint32)
        out_live = m_live(nxt, cache=c_live)
        out_ref = m_ref(nxt, cache=c_ref)
        mx.eval(out_live, out_ref)
        max_diff = float(mx.max(mx.abs(out_live.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 1e-4)

    def test_dflash2_runner_lossless_and_fallback(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models import muse_glimmer
        from mlx_lm.models.cache import make_prompt_cache
        from server.cluster.fastpaths import DFlash2Runner, _DFlash2DraftModule

        mx.random.seed(99)
        args = muse_glimmer.ModelArgs(
            model_type="muse_glimmer",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=64,
            sliding_window=8,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
            tie_word_embeddings=True,
        )
        model = muse_glimmer.Model(args)
        mx.eval(model.parameters())

        # Greedy reference
        prompt = mx.array([1, 4, 7, 10], dtype=mx.uint32)
        c_ref = make_prompt_cache(model)
        model(prompt[:-1][None], cache=c_ref)
        mx.eval([c.state for c in c_ref])
        y = prompt[-1:]
        ref_toks = []
        for _ in range(6):
            lg = model(y[None], cache=c_ref)[:, -1, :]
            tok = int(mx.argmax(lg, axis=-1).item())
            ref_toks.append(tok)
            y = mx.array([tok], dtype=mx.uint32)

        # Build a real DFlash-2 draft checkpoint on disk
        draft_dir = os.path.join(self.tmp, "dflash2_ckpt")
        os.makedirs(draft_dir, exist_ok=True)
        with open(os.path.join(draft_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "hidden_size": 32,
                    "vocab_size": 64,
                    "block_size": 4,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "target_layer_ids": [0, 2],
                },
                f,
            )
        draft_mod = _DFlash2DraftModule(hidden_size=32, vocab_size=64, num_taps=2, num_layers=1, num_heads=2)
        mx.eval(draft_mod.parameters())
        mx.save_safetensors(
            os.path.join(draft_dir, "model.safetensors"),
            dict(tree_flatten(draft_mod.parameters())),
        )

        runner = DFlash2Runner(model, draft_path=draft_dir, warmup_steps=10)
        self.assertTrue(runner.available)
        got_toks = [int(tok) for tok, _lp, _fd in runner.generate(prompt, max_tokens=6)]
        self.assertEqual(got_toks, ref_toks)
        self.assertGreater(runner.stats.verify_steps, 0)
        # Verify hooks were cleanly detached after exiting context
        self.assertEqual(len(runner._hook_originals), 0)

        # Fallback path when no draft checkpoint is given
        fb_runner = DFlash2Runner(model, draft_path=None)
        self.assertFalse(fb_runner.available)
        fb_toks = [int(tok) for tok, _lp, _fd in fb_runner.generate(prompt, max_tokens=6)]
        self.assertEqual(fb_toks, ref_toks)

    def test_mtp_runner_stateless_lp_guard(self):
        import mlx.core as mx
        from mlx_lm.models import qwen3
        from mlx_lm.models.cache import make_prompt_cache
        from server.cluster.fastpaths import MTPRunner

        mx.random.seed(101)
        args = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=48,
            num_key_value_heads=2,
            max_position_embeddings=128,
            head_dim=16,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
        )
        model = qwen3.Model(args)
        mx.eval(model.parameters())

        # Stateful logits processor (reproduces mlx-lm#1175 if draft mutations leak!)
        class StatefulStepPenalty:
            def __init__(self):
                self.calls = 0
                self.seen_lengths = []

            def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
                self.calls += 1
                self.seen_lengths.append(int(tokens.size))
                # Step-dependent bias so any leaked draft call changes downstream token choices!
                shift = float(self.calls % 5) * 0.35
                bias = mx.arange(logits.shape[-1], dtype=logits.dtype) * (0.01 * shift)
                return logits + bias

        prompt = mx.array([1, 3, 5, 7], dtype=mx.uint32)

        # Reference single-token decode with stateful LP
        lp_ref = StatefulStepPenalty()
        c_ref = make_prompt_cache(model)
        model(prompt[:-1][None], cache=c_ref)
        mx.eval([c.state for c in c_ref])
        hist = prompt[:-1]
        y = prompt[-1:]
        ref_toks = []
        for _ in range(6):
            lg = model(y[None], cache=c_ref)[:, -1, :]
            hist = mx.concatenate([hist, y])
            lg = lp_ref(hist, lg)
            tok = int(mx.argmax(lg, axis=-1).item())
            ref_toks.append(tok)
            y = mx.array([tok], dtype=mx.uint32)

        # MTP predictor that forces rejections so rollback & LP guard isolation are heavily exercised
        def _bad_mtp_head(_hidden: mx.array, _seed_tok: int) -> mx.array:
            logits = mx.full((1, 48), -10.0, dtype=mx.float32)
            logits[0, 0] = 10.0
            return logits

        lp_mtp = StatefulStepPenalty()
        mtp = MTPRunner(
            model,
            config={"num_nextn_predict_layers": 2},
            mtp_predictors=[_bad_mtp_head, _bad_mtp_head],
        )
        self.assertTrue(mtp.available)
        got_toks = [
            int(tok)
            for tok, _lp, _fd in mtp.generate(prompt, max_tokens=6, logits_processors=[lp_mtp])
        ]
        self.assertEqual(got_toks, ref_toks)
        self.assertGreater(mtp.stats.rollbacks, 0)

    def test_moe_slot_pool_attached_to_qwen3_5_moe(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models import qwen3_5_moe
        from server.cluster.fastpaths import MoESlotPool

        mx.random.seed(202)
        tcfg = {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 48,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
        m_ref = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=tcfg))
        mx.eval(m_ref.parameters())
        m_spill = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=tcfg))
        m_spill.load_weights(list(tree_flatten(m_ref.parameters())))
        mx.eval(m_spill.parameters())

        # Save switch_mlp weights into safetensors on SSD and index with MoESlotPool
        pool = MoESlotPool(max_slots=3, pin_fraction=0.34, pin_min_hits=2, cpu_threads=2)
        self.addCleanup(pool.close)

        for l_idx, layer in enumerate(m_spill.model.layers):
            sw = layer.mlp.switch_mlp
            st_path = os.path.join(self.tmp, f"layer_{l_idx}_experts.safetensors")
            mx.save_safetensors(
                st_path,
                {
                    "gate_proj": sw.gate_proj.weight.astype(mx.float32),
                    "up_proj": sw.up_proj.weight.astype(mx.float32),
                    "down_proj": sw.down_proj.weight.astype(mx.float32),
                },
            )
            n_idx = pool.register_safetensors_layer(
                st_path,
                l_idx,
                {"gate_proj": "gate_proj", "up_proj": "up_proj", "down_proj": "down_proj"},
            )
            self.assertEqual(n_idx, 4)

        attached = pool.attach_to_switch_mlp(m_spill, enable_lookahead=True)
        self.assertEqual(attached, 2)

        x_in = mx.array([[1, 2, 3, 4]], dtype=mx.uint32)
        out_ref = m_ref(x_in)
        out_spill = m_spill(x_in)
        mx.eval(out_ref, out_spill)
        pool.wait_prefetches()

        max_diff = float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_spill.astype(mx.float32))).item())
        self.assertLess(max_diff, 1e-4)

        st = pool.stats()
        self.assertLessEqual(st["resident_slots"], 3)
        self.assertGreater(st["ssd_bytes_read"], 0)
        self.assertGreater(st["prefetches"], 0)


# ===========================================================================
# Part D: Live ui_server.py + fake_engine.py (mlx-cluster) + bench_cluster.py
# ===========================================================================


class TestLiveUIServerFakeEngineAndBench(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_live_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_live_ui_server_cluster_api_deployment_and_benchmark(self):
        ui_port = _free_port()
        gw_port = _free_port()
        ctrl_port = _free_port()
        eng_base_port = _free_port()
        # Ensure all 4 ports are distinct and outside reserved ports
        while len({ui_port, gw_port, ctrl_port, eng_base_port}) < 4:
            eng_base_port = _free_port()

        cfg_path = os.path.join(self.tmp, "whizzfer.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "settings": {"ui_port": ui_port, "engine_port": gw_port},
                    "workspace": {
                        "require_api_key": False,
                        "models_dir": os.path.join(self.tmp, "models"),
                        "session_cache_gb": 4,
                        "engine_base_port": eng_base_port,
                    },
                    "cluster": {
                        "enabled": True,
                        "control_port": ctrl_port,
                        "nodes": {},
                    },
                    "deployments": [],
                    "installs": {},
                    "mlx_installs": {},
                    "api_keys": [],
                },
                f,
                indent=2,
            )

        env = dict(
            os.environ,
            WHIZZFER_CONFIG=cfg_path,
            WHIZZFER_FAKE_ENGINES="1",
            WHIZZFER_FAKE_LOAD_S="0.2",
            WHIZZFER_FAKE_TPS="250",
            PYTHONUNBUFFERED="1",
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                str(SERVER_DIR / "ui_server.py"),
                "--port",
                str(ui_port),
                "--endpoint-port",
                str(gw_port),
                "--no-load",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        def _cleanup_server():
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    proc.wait(timeout=3)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        self.addCleanup(_cleanup_server)

        ui_base = f"http://127.0.0.1:{ui_port}"
        gw_base = f"http://127.0.0.1:{gw_port}"

        # Wait for ui_server to become reachable
        ready = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                self.fail(f"ui_server.py exited prematurely (rc={proc.returncode}):\n{out}")
            try:
                code, ov = _http_json("GET", f"{ui_base}/api/overview", timeout=1.5)
                if code == 200 and isinstance(ov, dict):
                    ready = True
                    break
            except OSError:
                time.sleep(0.2)
        self.assertTrue(ready, msg="ui_server.py did not start within 15s")

        # 1. GET /api/overview -> verify "cluster" key
        code, ov = _http_json("GET", f"{ui_base}/api/overview")
        self.assertEqual(code, 200)
        self.assertIn("cluster", ov)
        self.assertIsInstance(ov["cluster"], dict)
        self.assertTrue(ov["fake"])

        # 2. GET /api/cluster
        code, cl = _http_json("GET", f"{ui_base}/api/cluster")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(cl.get("nodes") or []), 1)
        self.assertEqual(cl["control_port"], ctrl_port)

        # 3. POST /api/cluster/pair/token
        code, tok = _http_json("POST", f"{ui_base}/api/cluster/pair/token", {})
        self.assertEqual(code, 200)
        self.assertEqual(len(tok["token"]), 6)
        self.assertTrue(tok["token"].isdigit())

        # 4. POST /api/cluster/plan
        code, plan = _http_json(
            "POST",
            f"{ui_base}/api/cluster/plan",
            {
                "model": "mlx-community/Qwen3-8B-4bit",
                "memory_mode": "peak_ram",
                "parallelism": "auto",
            },
        )
        self.assertEqual(code, 200)
        self.assertIn("backend", plan)
        self.assertIn("mode", plan)
        self.assertIn("ranks", plan)

        # 5. GET /api/cluster/installer.sh -> bash -n
        code, inst_sh = _http_json("GET", f"{ui_base}/api/cluster/installer.sh?token=123456")
        self.assertEqual(code, 200)
        self.assertIsInstance(inst_sh, str)
        self.assertIn("#!/usr/bin/env bash", inst_sh)
        inst_file = os.path.join(self.tmp, "api_installer.sh")
        with open(inst_file, "w", encoding="utf-8") as f:
            f.write(inst_sh)
        r_bash = subprocess.run(["bash", "-n", inst_file], capture_output=True, text=True)
        self.assertEqual(r_bash.returncode, 0, msg=r_bash.stderr)

        # 6. GET /api/cluster/tuning.plist -> plutil -lint
        code, plist_xml = _http_json("GET", f"{ui_base}/api/cluster/tuning.plist?ram_mb=32768&disable_bridge0=1")
        self.assertEqual(code, 200)
        self.assertIsInstance(plist_xml, str)
        self.assertIn("iogpu.wired_limit_mb=32768", plist_xml)
        plist_file = os.path.join(self.tmp, "api_tuning.plist")
        with open(plist_file, "w", encoding="utf-8") as f:
            f.write(plist_xml)
        if shutil.which("plutil"):
            r_pl = subprocess.run(["plutil", "-lint", plist_file], capture_output=True, text=True)
            self.assertEqual(r_pl.returncode, 0, msg=r_pl.stderr)

        # 7. POST /api/cluster/benchmark
        code, bres = _http_json("POST", f"{ui_base}/api/cluster/benchmark", {})
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(bres.get("links") or []), 1)
        self.assertTrue(bres["links"][0]["ok"])

        # 8. Create & start simulated mlx-cluster deployment
        dep_name = "test-mlx-cluster"
        code, created = _http_json(
            "POST",
            f"{ui_base}/api/deployments",
            {
                "name": dep_name,
                "model": "mlx-community/fake-cluster-model",
                "variant": "mlx-cluster",
                "engine": "mlx-cluster",
                "settings": {
                    "mlx_model": "mlx-community/fake-cluster-model",
                    "cluster_memory_mode": "peak_ram",
                    "cluster_parallelism": "auto",
                },
                "start": True,
            },
        )
        self.assertIn(code, (200, 201), msg=f"deployment create failed ({code}): {created}")
        self.assertTrue(created.get("started"))

        # Wait until deployment reaches ready state & verify /api/status
        dep_ready = False
        dep_detail = {}
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            code, dep_detail = _http_json("GET", f"{ui_base}/api/deployments/{dep_name}")
            if code == 200 and dep_detail.get("status", {}).get("state") == "ready":
                dep_ready = True
                break
            time.sleep(0.2)
        self.assertTrue(dep_ready, msg=f"deployment did not reach ready: {dep_detail}")
        self.assertEqual(dep_detail.get("engine"), "mlx-cluster")
        self.assertEqual((dep_detail.get("live") or {}).get("mlx_model"), "mlx-community/fake-cluster-model")

        # Verify /api/state exposes fake mlx-cluster engine status
        code, st_state = _http_json("GET", f"{ui_base}/api/state")
        self.assertEqual(code, 200)
        self.assertEqual((st_state.get("status") or {}).get("backend"), "mlx-cluster")
        self.assertIn("cluster", st_state.get("status") or {})

        # Also query internal engine /api/status directly
        eng_port = dep_detail["status"]["port"]
        code, eng_st = _http_json("GET", f"http://127.0.0.1:{eng_port}/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(eng_st["backend"], "mlx-cluster")
        self.assertIn("cluster", eng_st)

        # 9. Run server/bench_cluster.py against gateway /v1
        json_out = os.path.join(self.tmp, "bench_report.json")
        r_bench = subprocess.run(
            [
                sys.executable,
                str(SERVER_DIR / "bench_cluster.py"),
                "--target",
                f"whizzfer={gw_base}/v1",
                "--model",
                dep_name,
                "--prompt-tokens",
                "64",
                "--max-tokens",
                "16",
                "--runs",
                "2",
                "--warmup",
                "1",
                "--json-out",
                json_out,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            r_bench.returncode,
            0,
            msg=f"bench_cluster.py failed:\nSTDOUT:\n{r_bench.stdout}\nSTDERR:\n{r_bench.stderr}",
        )
        self.assertIn("| Target | Median TTFT (ms) |", r_bench.stdout)
        self.assertIn("| whizzfer |", r_bench.stdout)

        with open(json_out, encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(len(report["results"]), 1)
        self.assertEqual(len(report["results"][0]["runs"]), 2)
        self.assertGreater(report["results"][0]["median_decode_tps"], 0.0)

        # 10. Cleanly stop deployment
        code, stop_res = _http_json("POST", f"{ui_base}/api/deployments/{dep_name}/stop", {})
        self.assertEqual(code, 200)
        self.assertTrue(stop_res["ok"])

        # 11. Regression assertions for BUG-06 through BUG-12 on live ui_server.py
        # BUG-06: installer.sh default primary_url uses control port (https://...:<ctrl_port>),
        # and worker-bundle.tar.gz emits X-Whizzfer-Bundle-SHA256 matching actual payload digest.
        self.assertIn(f":{ctrl_port}", inst_sh)
        self.assertNotIn(f"127.0.0.1:{ui_port}", inst_sh)
        with urllib.request.urlopen(f"{ui_base}/api/cluster/worker-bundle.tar.gz", timeout=10.0) as bresp:
            b_bytes = bresp.read()
            b_sha = bresp.headers.get("X-Whizzfer-Bundle-SHA256")
        self.assertIsNotNone(b_sha)
        self.assertEqual(b_sha.lower(), hashlib.sha256(b_bytes).hexdigest().lower())

        # BUG-08: Harmonized GET /api/cluster schema (including measured_link after benchmark)
        code, cl_after = _http_json("GET", f"{ui_base}/api/cluster")
        self.assertEqual(code, 200)
        self.assertTrue(cl_after.get("enabled"))
        self.assertIn("version", cl_after)
        self.assertIn("cluster_rev", cl_after["version"])
        self.assertIn("preflight", cl_after)
        self.assertIn("active_shards", cl_after)
        self.assertIn("kv_parking", cl_after)
        p_node = cl_after["nodes"][0]
        pid = p_node["node_id"]
        self.assertEqual(p_node["id"], pid)
        self.assertIn("cert_fp", p_node)
        self.assertIn("ram_pct", p_node)
        self.assertIn("ssd_pct", p_node)
        self.assertIn("cpu_threads", p_node)
        self.assertIn("hardware", p_node)
        for hw_k in ("chip", "ram_gb", "wired_limit_gb", "ssd_total_gb", "ssd_free_gb", "cpu_cores", "bw_gbps", "rdma_ready"):
            self.assertIn(hw_k, p_node["hardware"])
        self.assertIsNotNone(p_node.get("measured_link"))
        self.assertIn("latency_us", p_node["measured_link"])
        self.assertIn("bw_gbps", p_node["measured_link"])

        # BUG-09: POST /api/cluster/pair/token exposes install_cmd, install_command, join_cmd, ok
        self.assertTrue(tok.get("ok"))
        self.assertIn("install_cmd", tok)
        self.assertIn("install_command", tok)
        self.assertIn("join_cmd", tok)
        self.assertEqual(tok["install_cmd"], tok["install_command"])

        # BUG-10: POST /api/cluster/plan accepts model_ref + node_ids + "spill" alias & returns per_node/pooled_wired_gb
        code, plan_ui = _http_json(
            "POST",
            f"{ui_base}/api/cluster/plan",
            {
                "model_ref": "mlx-community/Qwen3-8B-4bit",
                "memory_mode": "spill",
                "parallelism": "auto",
                "node_ids": [pid],
            },
        )
        self.assertEqual(code, 200, msg=f"cluster/plan failed: {plan_ui}")
        self.assertTrue(plan_ui.get("ok"))
        self.assertEqual(plan_ui.get("memory_mode"), "ssd_spill")
        self.assertIn("per_node", plan_ui)
        self.assertGreaterEqual(len(plan_ui["per_node"]), 1)
        self.assertIn("pooled_wired_gb", plan_ui)
        self.assertEqual(plan_ui["per_node"][0]["node_id"], pid)

        # BUG-11: GET /api/overview cluster summary & GET /api/setup Whizzfer Cluster check
        self.assertTrue(ov["cluster"].get("enabled"))
        self.assertGreaterEqual(ov["cluster"].get("node_count", 0), 1)
        self.assertGreaterEqual(ov["cluster"].get("online_count", 0), 1)
        self.assertIn("pooled_wired_gb", ov["cluster"])
        code, setup_res = _http_json("GET", f"{ui_base}/api/setup")
        self.assertEqual(code, 200)
        cl_chk = next((c for c in (setup_res.get("checks") or []) if "Whizzfer Cluster" in c.get("name", "")), None)
        if cl_chk is not None:
            self.assertTrue(cl_chk["ok"], msg=f"Whizzfer Cluster setup check failed: {cl_chk}")

        # BUG-07: Web/Desktop payloads (both canonical top-level cluster_nodes + peak_ram/ssd_spill
        # AND legacy alias peak + settings.cluster_nodes) pass /api/fit and /api/deployments
        for suffix, fit_body in (
            (
                "canon",
                {
                    "name": "cl-canon",
                    "model": "mlx-community/Qwen3-8B-4bit",
                    "variant": "mlx-cluster",
                    "engine": "mlx-cluster",
                    "cluster_nodes": [pid],
                    "parallelism": "auto",
                    "memory_mode": "ssd_spill",
                    "settings": {
                        "mlx_model": "mlx-community/Qwen3-8B-4bit",
                        "cluster_memory_mode": "ssd_spill",
                        "cluster_parallelism": "auto",
                    },
                    "start": False,
                },
            ),
            (
                "alias",
                {
                    "name": "cl-alias",
                    "model": "mlx-community/Qwen3-8B-4bit",
                    "variant": "mlx-cluster",
                    "engine": "mlx-cluster",
                    "settings": {
                        "mlx_model": "mlx-community/Qwen3-8B-4bit",
                        "cluster_memory_mode": "peak",
                        "cluster_parallelism": "auto",
                        "cluster_nodes": [pid],
                    },
                    "start": False,
                },
            ),
        ):
            code_f, fit_r = _http_json("POST", f"{ui_base}/api/fit", fit_body)
            self.assertEqual(code_f, 200, msg=f"/api/fit ({suffix}) failed: {fit_r}")
            code_c, cr_r = _http_json("POST", f"{ui_base}/api/deployments", fit_body)
            self.assertEqual(code_c, 201, msg=f"/api/deployments ({suffix}) failed: {cr_r}")

        # BUG-12: ssd_pct=0 and ssd_pct=5 accepted; role update accepted; manual pair defaults to worker port 8095
        code, upd0 = _http_json("POST", f"{ui_base}/api/cluster/nodes/{pid}", {"ssd_pct": 0})
        self.assertEqual(code, 200, msg=f"ssd_pct=0 rejected: {upd0}")
        self.assertEqual(upd0.get("ssd_pct"), 0)
        code, upd5 = _http_json("POST", f"{ui_base}/api/cluster/nodes/{pid}", {"ssd_pct": 5, "role": "primary"})
        self.assertEqual(code, 200, msg=f"ssd_pct=5/role rejected: {upd5}")
        self.assertEqual(upd5.get("ssd_pct"), 5)
        self.assertEqual(upd5.get("role"), "primary")

        # Verify default manual pair port is 8095 (not 8094) when port omitted against an unreachable loopback host
        code_m, err_m = _http_json("POST", f"{ui_base}/api/cluster/pair/manual", {"host": "127.0.0.1", "token": "123456"})
        self.assertEqual(code_m, 400)
        # Note: if nothing listens on 8095 it errors connecting to 8095; also verify coordinator default param is 8095
        from server.cluster.coordinator import ClusterCoordinator, DEFAULT_WORKER_PORT
        import inspect as _inspect
        self.assertEqual(DEFAULT_WORKER_PORT, 8095)
        self.assertEqual(_inspect.signature(ClusterCoordinator.pair_manual).parameters["port"].default, 8095)


# ===========================================================================
# Part E: Regression Tests for BUG-01 through BUG-05 & Cross-Step Parity
# ===========================================================================


class TestRegressionBugFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_reg_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_bug01_rotating_kv_cache_wrap_sets_needs_replay_true(self):
        import mlx.core as mx
        from mlx_lm.models.cache import RotatingKVCache
        from server.cluster.fastpaths import restore_caches, snapshot_caches

        c = RotatingKVCache(max_size=8, keep=0)
        c.update_and_fetch(mx.zeros((1, 2, 5, 4)), mx.zeros((1, 2, 5, 4)))
        snap = snapshot_caches([c])
        self.assertFalse(snap.has_recurrent)
        self.assertFalse(snap.has_non_trimmable)

        # Advance across sliding_window boundary so RotatingKVCache wraps
        c.update_and_fetch(mx.ones((1, 2, 4, 4)), mx.ones((1, 2, 4, 4)))
        self.assertFalse(c.is_trimmable())

        rb = restore_caches([c], snap, trim_tokens=3)
        self.assertEqual(rb["mode"], "snapshot_restore")
        self.assertTrue(rb["needs_replay"])
        self.assertEqual(c.offset, 5)

    def test_bug02_probes_shape_to_planner_rdma_and_thunderbolt(self):
        from server.cluster.planner import plan_cluster_deployment

        # Exact probes.probe_local_node() shape: thunderbolt=list[dict] (domain_uuid/connected_to)
        # and rdma.devices=list[dict] ({"name": "rdma_en2", "guid": "..."})
        n0 = {
            "id": "node_a",
            "name": "MacA",
            "role": "primary",
            "online": True,
            "enabled": True,
            "host": "169.254.1.1",
            "limits": {"ram_pct": 85, "wired_pct": 80, "ssd_pct": 80, "cpu_threads": 0},
            "probe": {
                "chip": "Apple M4 Pro",
                "bandwidth_gbs": 273.0,
                "memory": {"total_gb": 24.0, "wired_limit_gb": 19.5},
                "disk": {"free_gb": 300.0},
                "thunderbolt": [
                    {
                        "interface": "en2",
                        "generation": "TB5",
                        "speed_gbps": 80,
                        "connected": True,
                        "domain_uuid": "UUID-A",
                        "connected_to": "UUID-B",
                    }
                ],
                "rdma": {"rdma_ready": True, "devices": [{"name": "rdma_en2", "guid": "0x1"}]},
            },
        }
        n1 = {
            "id": "node_b",
            "name": "MacB",
            "role": "secondary",
            "online": True,
            "enabled": True,
            "host": "169.254.1.2",
            "limits": {"ram_pct": 85, "wired_pct": 80, "ssd_pct": 80, "cpu_threads": 0},
            "probe": {
                "chip": "Apple M4 Pro",
                "bandwidth_gbs": 273.0,
                "memory": {"total_gb": 24.0, "wired_limit_gb": 19.5},
                "disk": {"free_gb": 300.0},
                "thunderbolt": [
                    {
                        "interface": "en3",
                        "generation": "TB5",
                        "speed_gbps": 80,
                        "connected": True,
                        "domain_uuid": "UUID-B",
                        "connected_to": "UUID-A",
                    }
                ],
                "rdma": {"rdma_ready": True, "devices": [{"name": "rdma_en3", "guid": "0x2"}]},
            },
        }
        plan_rdma = plan_cluster_deployment(
            {"name": "qwen3-30b", "model_type": "qwen3", "num_layers": 32, "weights_gb": 20.0},
            [n0, n1],
        )
        self.assertEqual(plan_rdma["backend"], "jaccl")
        self.assertEqual(plan_rdma["transport"], "tb5_rdma_mesh")
        self.assertEqual(plan_rdma["ibv_devices"], [[None, "rdma_en2"], ["rdma_en3", None]])

        # TB4 non-RDMA probe list[dict] should still detect tb4_tcp transport
        n0_tb4 = json.loads(json.dumps(n0))
        n1_tb4 = json.loads(json.dumps(n1))
        n0_tb4["probe"]["rdma"] = {"rdma_ready": False, "devices": []}
        n1_tb4["probe"]["rdma"] = {"rdma_ready": False, "devices": []}
        n0_tb4["probe"]["thunderbolt"][0]["speed_gbps"] = 40
        n1_tb4["probe"]["thunderbolt"][0]["speed_gbps"] = 40
        plan_tb4 = plan_cluster_deployment(
            {"name": "qwen3-30b", "model_type": "qwen3", "num_layers": 32, "weights_gb": 24.0},
            [n0_tb4, n1_tb4],
        )
        self.assertEqual(plan_tb4["backend"], "ring")
        self.assertEqual(plan_tb4["transport"], "tb4_tcp")

    def test_bug03_serve_mlx_cluster_fastpath_callsites(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models import muse_glimmer, qwen3, qwen3_5_moe
        import serve_mlx_cluster as smc
        from cluster.fastpaths import DFlash2Runner, MTPRunner, MoESlotPool, _DFlash2DraftModule

        mx.random.seed(303)

        class _DummyTok:
            eos_token_ids = {999}
            eos_token_id = 999

            def decode(self, ids):
                return f"<{ids[0]}>"

        def _make_stub_engine(model, config_obj, memory_mode="peak_ram", is_moe=False, draft_ref=""):
            eng = smc.ClusterMLXEngine.__new__(smc.ClusterMLXEngine)
            eng.values = {}
            eng.plan = {"model": {"is_moe": is_moe}, "ranks": [{"rank": 0, "ram_pct": 75, "ssd_budget_gb": 10}]}
            eng.rank = 0
            eng.world_size = 1
            eng.group = None
            eng.cluster_mode = "solo"
            eng.memory_mode = memory_mode
            eng.spec_mode = "auto"
            eng.moe_spill_slots = 8
            eng.num_draft_tokens = 3
            eng.chunk_size = 512
            eng.draft_ref = draft_ref
            eng.resolved_ref = self.tmp
            eng.config_obj = config_obj
            eng.model = model
            eng.draft_model = None
            eng.tokenizer = _DummyTok()
            eng.is_vlm = False
            eng.moe_pool = None
            eng.dflash_runner = None
            eng.mtp_runner = None
            eng._mlx_lm = None
            return eng

        # 1. MoESlotPool wiring via _init_fastpaths()
        tcfg = {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 48,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
        m_moe = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=tcfg))
        eng_moe = _make_stub_engine(m_moe, {"model_type": "qwen3_5_moe"}, memory_mode="ssd_spill", is_moe=True)
        eng_moe._init_fastpaths()
        self.assertIsInstance(eng_moe.moe_pool, MoESlotPool)
        self.addCleanup(eng_moe.moe_pool.close)

        # 2. DFlash2Runner wiring via _init_fastpaths() + _run_generation_core() with list[int]
        mg = muse_glimmer.Model(
            muse_glimmer.ModelArgs(
                model_type="muse_glimmer",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=48,
                sliding_window=8,
                layer_types=["sliding_attention", "full_attention"],
                tie_word_embeddings=True,
            )
        )
        mx.eval(mg.parameters())
        df_dir = os.path.join(self.tmp, "df_ckpt")
        os.makedirs(df_dir, exist_ok=True)
        with open(os.path.join(df_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"hidden_size": 32, "vocab_size": 48, "block_size": 4, "num_hidden_layers": 1, "target_layer_ids": [0, 1]}, f)
        dm = _DFlash2DraftModule(hidden_size=32, vocab_size=48, num_taps=2, num_layers=1, num_heads=2)
        mx.eval(dm.parameters())
        mx.save_safetensors(os.path.join(df_dir, "model.safetensors"), dict(tree_flatten(dm.parameters())))

        eng_df = _make_stub_engine(mg, {"model_type": "muse_glimmer"}, draft_ref=df_dir)
        eng_df._init_fastpaths()
        self.assertIsInstance(eng_df.dflash_runner, DFlash2Runner)
        self.assertTrue(eng_df.dflash_runner.available)
        out_df = list(
            eng_df._run_generation_core(
                prompt_str="",
                tail_ids=[1, 2, 3, 4],
                sess={"cache": mg.make_cache()},
                max_tokens=4,
                temp=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repeat_penalty=1.0,
            )
        )
        self.assertEqual(len(out_df), 4)
        self.assertTrue(all(isinstance(p, str) and p.startswith("<") and isinstance(tid, int) for p, tid, _, _ in out_df))

        # 3. MTPRunner wiring via _init_fastpaths() + _run_generation_core() with list[int]
        q3 = qwen3.Model(
            qwen3.ModelArgs(
                model_type="qwen3",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                rms_norm_eps=1e-6,
                vocab_size=48,
                num_key_value_heads=2,
                max_position_embeddings=128,
                head_dim=16,
                tie_word_embeddings=True,
                rope_theta=1000000.0,
            )
        )
        mx.eval(q3.parameters())
        q3.mtp_heads = [lambda _h, _t: mx.zeros((1, 48), dtype=mx.float32)]
        eng_mtp = _make_stub_engine(q3, {"model_type": "qwen3", "num_nextn_predict_layers": 1})
        eng_mtp._init_fastpaths()
        self.assertIsInstance(eng_mtp.mtp_runner, MTPRunner)
        self.assertTrue(eng_mtp.mtp_runner.available)
        out_mtp = list(
            eng_mtp._run_generation_core(
                prompt_str="",
                tail_ids=[1, 2, 3, 4],
                sess={"cache": None},
                max_tokens=4,
                temp=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repeat_penalty=1.0,
            )
        )
        self.assertEqual(len(out_mtp), 4)

    def test_bug04_worker_spawn_plan_topology_and_tls_env_parity(self):
        import deployments as dep
        import serve_mlx_cluster as smc
        from server.cluster.coordinator import ClusterCoordinator
        from server.cluster.worker import WorkerDaemon, join_cluster

        cfg_path = os.path.join(self.tmp, "whizzfer.json")
        worker_home = os.path.join(self.tmp, "worker_home")
        store = dep.Store(cfg_path)
        store.ensure_migrated()

        coord = ClusterCoordinator(
            store,
            models_dir_fn=lambda: self.tmp,
            work_dir_fn=lambda: os.path.join(self.tmp, "work"),
            control_port=0,
            bind_host="127.0.0.1",
            heartbeat_interval_s=0.5,
        )
        ctrl_port = coord.start()
        self.addCleanup(coord.stop)
        primary_url = f"https://127.0.0.1:{ctrl_port}"

        tok = coord.create_pairing_token(primary_url=primary_url)["token"]
        wport = _free_port()
        joined = join_cluster(primary_url=primary_url, token=tok, name="spawn-worker", port=wport, home=worker_home)
        nid = joined["node_id"]

        worker = WorkerDaemon(home=worker_home, host="127.0.0.1", port=wport, advertise_mdns=False, allow_self_restart=False)
        worker.start(blocking=False)
        self.addCleanup(worker.stop)

        # Install a tiny stub serve_mlx_cluster.py inside worker_home/runtime/server/
        # that records exact argv & env vars received when spawned by coordinator.spawn_remote_ranks()
        stub_dir = os.path.join(worker_home, "runtime", "server")
        os.makedirs(stub_dir, exist_ok=True)
        dump_file = os.path.join(self.tmp, "spawn_dump.json")
        with open(os.path.join(stub_dir, "serve_mlx_cluster.py"), "w", encoding="utf-8") as sf:
            sf.write(
                "import json, os, sys\n"
                f"with open({dump_file!r}, 'w') as f:\n"
                "    json.dump({'argv': sys.argv[1:], 'env': dict(os.environ)}, f)\n"
            )

        plan = {
            "world_size": 2,
            "backend": "ring",
            "mode": "pp",
            "split": [3, 1],
            "memory_mode": "peak_ram",
            "hostfile": [["127.0.0.1:41101"], ["127.0.0.1:41102"]],
            "model": {"name": "mlx-community/test-model", "path": ""},
            "ranks": [
                {"rank": 0, "node_id": "node_primary"},
                {"rank": 1, "node_id": nid},
            ],
        }
        res = coord.spawn_remote_ranks(
            "dep-spawn-check",
            plan,
            worker_args=["--deploy-id", "dep-spawn-check", "--memory-mode", "peak_ram", "--parallelism", "pp"],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["spawned"]), 1)

        deadline = time.monotonic() + 5.0
        while not os.path.isfile(dump_file) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(os.path.isfile(dump_file), msg="spawned worker stub did not write dump file")

        with open(dump_file, encoding="utf-8") as f:
            dumped = json.load(f)
        argv = dumped["argv"]
        wenv = dumped["env"]
        self.assertIn("--worker-rank", argv)
        self.assertIn("--cluster-plan", argv)
        self.assertIn("--world-size", argv)
        self.assertIn("--backend", argv)
        self.assertIn("--model", argv)
        plan_idx = argv.index("--cluster-plan") + 1
        self.assertTrue(os.path.isfile(argv[plan_idx]))
        with open(argv[plan_idx], encoding="utf-8") as pf:
            saved_plan = json.load(pf)
        self.assertEqual(saved_plan["split"], [3, 1])
        self.assertEqual(saved_plan["world_size"], 2)
        self.assertTrue(os.path.isfile(wenv["MLX_HOSTFILE"]))

        # Verify BOTH WHIZZFER_TLS_* and WHIZZFER_WORKER_*_PATH are populated and accepted by _build_ssl_context
        for k in ("WHIZZFER_TLS_CA", "WHIZZFER_TLS_CERT", "WHIZZFER_TLS_KEY",
                  "WHIZZFER_WORKER_CA_PATH", "WHIZZFER_WORKER_CERT_PATH", "WHIZZFER_WORKER_KEY_PATH"):
            self.assertTrue(os.path.isfile(wenv.get(k, "")), msg=f"missing TLS env {k}")

        old_env = dict(os.environ)
        try:
            for k in ("WHIZZFER_TLS_CA", "WHIZZFER_TLS_CERT", "WHIZZFER_TLS_KEY"):
                os.environ.pop(k, None)
            os.environ["WHIZZFER_WORKER_CA_PATH"] = wenv["WHIZZFER_WORKER_CA_PATH"]
            os.environ["WHIZZFER_WORKER_CERT_PATH"] = wenv["WHIZZFER_WORKER_CERT_PATH"]
            os.environ["WHIZZFER_WORKER_KEY_PATH"] = wenv["WHIZZFER_WORKER_KEY_PATH"]
            ctx = smc._build_ssl_context()
            self.assertIsInstance(ctx, ssl.SSLContext)
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_bug05_disk_kv_parker_preserves_typed_token_ids(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache
        from server.cluster.memory import DiskKVParker

        c = KVCache()
        c.update_and_fetch(mx.ones((1, 2, 5, 16), dtype=mx.float16), mx.ones((1, 2, 5, 16), dtype=mx.float16))
        mx.eval(c.keys, c.values)

        kv_dir = os.path.join(self.tmp, "kv_typed")
        parker = DiskKVParker(kv_dir, max_bytes=16 * 1024 * 1024, rank=0)
        token_ids = [11, 22, 33, 44, 55]
        rec = parker.park(
            "sess-typed",
            [c],
            metadata={"tokens": 5, "token_ids": token_ids, "preview": "hello"},
            tokens=5,
        )
        self.assertIsNotNone(rec)

        # Reload from BOTH live instance and fresh instance: token_ids must remain typed list[int]!
        for inst in (parker, DiskKVParker(kv_dir, max_bytes=16 * 1024 * 1024, rank=0)):
            loaded, meta = inst.load("sess-typed")
            self.assertIsNotNone(loaded)
            self.assertIsInstance(meta["token_ids"], list)
            self.assertEqual(meta["token_ids"], token_ids)
            self.assertEqual(meta["tokens"], 5)

    def test_bug12_router_explicit_cluster_route(self):
        router_txt = (REPO_ROOT / "server" / "ui" / "js" / "router.js").read_text(encoding="utf-8")
        self.assertIn('case "cluster":', router_txt)
        self.assertIn('cluster: "cluster"', router_txt)


class TestLaunchAgentPathAndThunderboltPreference(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="whz_test_tb_path_")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_installer_and_launch_agent_include_usr_sbin_and_lint(self):
        from server.cluster.installer import (
            render_installer_script,
            render_worker_launch_agent_plist,
        )
        from server.cluster.probes import _probe_env, extract_thunderbolt_ipv4

        script = render_installer_script("https://192.168.1.236:8094", token="123456")
        self.assertGreaterEqual(script.count("/usr/sbin:/sbin"), 3)
        script_path = os.path.join(self.tmp, "install.sh")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        chk = subprocess.run(["bash", "-n", script_path], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        plist = render_worker_launch_agent_plist("/Users/testuser")
        self.assertIn("<key>EnvironmentVariables</key>", plist)
        self.assertIn("/usr/sbin:/sbin", plist)
        self.assertIn("/Users/testuser/Applications/WhizzferWorker.app/Contents/MacOS/WhizzferWorker", plist)
        plist_path = os.path.join(self.tmp, "com.whizzfer.worker.plist")
        with open(plist_path, "w", encoding="utf-8") as f:
            f.write(plist)
        if shutil.which("plutil"):
            pl = subprocess.run(["plutil", "-lint", plist_path], capture_output=True, text=True)
            self.assertEqual(pl.returncode, 0, msg=pl.stdout + pl.stderr)

        # Stripped LaunchAgent PATH must still get /usr/sbin and /sbin in _probe_env()
        old_path = os.environ.get("PATH")
        try:
            os.environ["PATH"] = "/usr/bin:/bin"
            env_path = _probe_env()["PATH"].split(os.pathsep)
            self.assertIn("/usr/sbin", env_path)
            self.assertIn("/sbin", env_path)
        finally:
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path

        # extract_thunderbolt_ipv4 prefers connected TB ports over merely interface_up ports
        tb_probe = {
            "thunderbolt": [
                {"port": "Thunderbolt 1", "ipv4": "169.254.1.10", "connected": False, "interface_up": True},
                {"port": "Thunderbolt 2", "ipv4": "169.254.208.28", "connected": True, "interface_up": True},
            ]
        }
        self.assertEqual(extract_thunderbolt_ipv4(tb_probe), "169.254.208.28")
        self.assertEqual(
            extract_thunderbolt_ipv4({"thunderbolt": [tb_probe["thunderbolt"][0]]}),
            "169.254.1.10",
        )
        self.assertIsNone(extract_thunderbolt_ipv4({"thunderbolt": []}))

    def test_planner_prefers_thunderbolt_ips_and_falls_back_in_mixed_cluster(self):
        from server.cluster.planner import plan_cluster_deployment

        primary = {
            "id": "node_primary",
            "name": "Primary Mac",
            "role": "primary",
            "host": "192.168.1.236",
            "lan_ip": "192.168.1.236",
            "tb_ip": "169.254.217.199",
            "ram_total_gb": 24.0,
            "wired_limit_gb": 17.7,
            "bandwidth_gbs": 273.0,
            "online": True,
            "enabled": True,
        }
        tb_worker = {
            "id": "node_mini",
            "name": "Mac mini",
            "role": "secondary",
            "host": "169.254.208.28",
            "lan_ip": "192.168.1.242",
            "tb_ip": "169.254.208.28",
            "ram_total_gb": 16.0,
            "wired_limit_gb": 11.8,
            "bandwidth_gbs": 120.0,
            "online": True,
            "enabled": True,
        }
        wifi_worker = {
            "id": "node_wifi",
            "name": "MacBook Air",
            "role": "secondary",
            "host": "192.168.1.245",
            "lan_ip": "192.168.1.245",
            "tb_ip": "",
            "ram_total_gb": 16.0,
            "wired_limit_gb": 11.8,
            "bandwidth_gbs": 100.0,
            "online": True,
            "enabled": True,
        }
        model_info = {"name": "test-32l", "num_layers": 32, "weights_gb": 20.0, "model_type": "qwen3"}

        # All-TB cluster -> hostfile uses direct 169.254.x.x Thunderbolt IPs
        plan_tb = plan_cluster_deployment(model_info, [primary, tb_worker], parallelism="pp")
        self.assertEqual(plan_tb["backend"], "ring")
        hosts_tb = [entry[0].split(":")[0] for entry in plan_tb["hostfile"]]
        self.assertEqual(hosts_tb, ["169.254.217.199", "169.254.208.28"])

        # Mixed TB + Wi-Fi cluster -> all ranks cleanly fall back to routable LAN IPs
        plan_mixed = plan_cluster_deployment(model_info, [primary, tb_worker, wifi_worker], parallelism="pp")
        hosts_mixed = [entry[0].split(":")[0] for entry in plan_mixed["hostfile"]]
        self.assertEqual(hosts_mixed, ["192.168.1.236", "192.168.1.242", "192.168.1.245"])

    def test_coordinator_auto_upgrades_to_thunderbolt_and_falls_back_to_lan(self):
        import deployments as dep
        from server.cluster.coordinator import ClusterCoordinator

        cfg_path = os.path.join(self.tmp, "whizzfer.json")
        store = dep.Store(cfg_path)
        store.ensure_migrated()

        coord = ClusterCoordinator(
            store,
            models_dir_fn=lambda: self.tmp,
            work_dir_fn=lambda: os.path.join(self.tmp, "work"),
            control_port=0,
            bind_host="127.0.0.1",
            heartbeat_interval_s=10.0,
        )
        # Simulate Primary having an active Thunderbolt IPv4
        with coord._lock:
            coord._live["node_primary"]["probe"] = {
                "hostname": "primary",
                "ips": ["192.168.1.236", "169.254.217.199"],
                "thunderbolt": [
                    {"port": "Thunderbolt 1", "ipv4": "169.254.217.199", "connected": True, "interface_up": True}
                ],
                "memory": {"total_gb": 24.0, "wired_limit_gb": 17.7, "wired_used_gb": 2.0},
                "disk": {"total_gb": 500.0, "free_gb": 200.0},
                "rdma": {"rdma_ready": False},
            }

        # Register a Secondary initially on LAN IP
        def _seed(cl):
            cl["nodes"]["node_sec"] = {
                "id": "node_sec",
                "name": "Mac mini",
                "role": "secondary",
                "host": "192.168.1.242",
                "port": 8095,
                "enabled": True,
                "limits": {"ram_pct": 85, "wired_pct": 80, "ssd_pct": 80, "cpu_threads": 0},
                "cert_fingerprint": "",
                "added_at": time.time(),
            }

        coord._edit_cluster_state(_seed)

        tb_worker_probe = {
            "hostname": "mini",
            "ips": ["192.168.1.242", "169.254.208.28"],
            "thunderbolt": [
                {"port": "Thunderbolt 2", "ipv4": "169.254.208.28", "connected": True, "interface_up": True}
            ],
            "memory": {"total_gb": 16.0, "wired_limit_gb": 11.8, "wired_used_gb": 1.0},
            "disk": {"total_gb": 250.0, "free_gb": 100.0},
            "rdma": {"rdma_ready": False},
        }
        tb_up = {"reachable": True}
        called_hosts = []

        def fake_tcp(host, port, timeout=0.5):
            return host == "169.254.208.28" and tb_up["reachable"]

        def fake_mtls(host, port, method, path, body=None, headers=None, timeout=5.0, raw_response=False):
            called_hosts.append(host)
            if host == "169.254.208.28" and not tb_up["reachable"]:
                raise OSError("thunderbolt cable unplugged")
            return 200, {"ok": True, "probe": tb_worker_probe, "jobs": {}}

        coord._probe_tcp_reachable = fake_tcp
        coord._raw_mtls_request = fake_mtls

        # 1. Poll over LAN -> auto-upgrades stored host to direct TB IP & preserves fallback_host
        node_before = coord._read_cluster_state()["nodes"]["node_sec"]
        coord._poll_secondary("node_sec", node_before)
        node_after = coord._read_cluster_state()["nodes"]["node_sec"]
        self.assertEqual(node_after["host"], "169.254.208.28")
        self.assertEqual(node_after["fallback_host"], "192.168.1.242")

        # status() exposes tb_ip and lan_ip on both Primary and Secondary
        st = coord.status()
        by_id = {n["id"]: n for n in st["nodes"]}
        self.assertEqual(by_id["node_primary"]["tb_ip"], "169.254.217.199")
        self.assertEqual(by_id["node_sec"]["tb_ip"], "169.254.208.28")
        self.assertEqual(by_id["node_sec"]["lan_ip"], "192.168.1.242")
        self.assertEqual(by_id["node_sec"]["host"], "169.254.208.28")

        # 2. Simulate TB disconnect -> _poll_secondary fails back seamlessly to LAN without going offline
        tb_up["reachable"] = False
        failover_events = []
        coord.register_failover_callback(lambda nid, nd: failover_events.append(nid))
        coord._poll_secondary("node_sec", node_after)
        node_fb = coord._read_cluster_state()["nodes"]["node_sec"]
        self.assertEqual(node_fb["host"], "192.168.1.242")
        self.assertTrue(coord._live["node_sec"]["online"])
        self.assertEqual(failover_events, [])
        self.assertEqual(called_hosts[-2:], ["169.254.208.28", "192.168.1.242"])

    def test_worker_self_restart_execv_runs_on_main_thread(self):
        from server.cluster.tls import ClusterPKI
        from server.cluster.worker import WorkerDaemon

        home = os.path.join(self.tmp, "restart_worker")
        pki = ClusterPKI(os.path.join(self.tmp, "pki"))
        pki.ensure_initialized()
        issued = pki.issue_node_cert("node_r", "restart-worker", ips=["127.0.0.1"])
        os.makedirs(os.path.join(home, "pki"), exist_ok=True)
        for fname, key in (("ca.crt", "ca_pem"), ("worker.crt", "cert_pem"), ("worker.key", "key_pem")):
            with open(os.path.join(home, "pki", fname), "w", encoding="utf-8") as f:
                f.write(issued[key])

        port = _free_port()
        worker = WorkerDaemon(home=home, host="127.0.0.1", port=port, advertise_mdns=False, allow_self_restart=True)
        exec_calls = []
        orig_execv = os.execv

        def fake_execv(exe, argv):
            exec_calls.append((exe, list(argv), threading.current_thread() is threading.main_thread()))

        def trigger_restart():
            time.sleep(0.15)
            worker._restart_requested = True
            worker.stop()

        os.execv = fake_execv
        try:
            t = threading.Thread(target=trigger_restart, daemon=True)
            t.start()
            worker.start(blocking=True)
            t.join(timeout=2.0)
        finally:
            os.execv = orig_execv

        self.assertEqual(len(exec_calls), 1)
        exe, argv, is_main = exec_calls[0]
        self.assertEqual(exe, sys.executable)
        self.assertTrue(is_main)
        self.assertIn("--home", argv)
        self.assertLess(argv.index("--home"), argv.index("serve"))
        self.assertIn(str(port), argv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
