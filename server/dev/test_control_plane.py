"""End-to-end tests for the control plane, gateway, migration, API keys and static serving using fake engines.

Runs without GPUs (WHIZZFER_FAKE_ENGINES=1) on high ports with a temp copy of config.
Usage: .venv\\Scripts\\python.exe server/dev/test_control_plane.py
"""
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "server"))
import settings as cfg  # noqa: E402
import deployments as dep  # noqa: E402


def _http(port, method, path, body=None, headers=None, timeout=15):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Host": f"127.0.0.1:{port}", "Connection": "close"}
    if body is not None:
        raw = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    else:
        raw = None
    if headers:
        hdrs.update(headers)
    c.request(method, path, body=raw, headers=hdrs)
    r = c.getresponse()
    data = r.read()
    ct = r.getheader("Content-Type", "")
    c.close()
    try:
        parsed = json.loads(data) if data else {}
    except ValueError:
        parsed = data.decode("utf-8", "replace")
    return r.status, parsed, ct


def _wait_ready(ui_port, name, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        code, j, _ = _http(ui_port, "GET", f"/api/deployments/{name}")
        if code == 200 and j["status"]["state"] == "ready":
            return j
        time.sleep(0.25)
    raise AssertionError(f"deployment {name} did not become ready within {timeout}s")


def _make_fake_files(base):
    """Create tiny dummy files that satisfy catalog.check_install."""
    q_dir = os.path.join(base, "qwen4")
    os.makedirs(os.path.join(q_dir, "UD-IQ4_XS"), exist_ok=True)
    os.makedirs(os.path.join(q_dir, "engram"), exist_ok=True)
    os.makedirs(os.path.join(q_dir, "tokenizer"), exist_ok=True)
    model_f = os.path.join(q_dir, "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    ngram_f = os.path.join(q_dir, "engram", "Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    for p in (model_f, ngram_f):
        with open(p, "wb") as f:
            f.write(b"GGUF\x03\x00\x00\x00")
    for fn in ("tokenizer.json", "chat_template.jinja"):
        with open(os.path.join(q_dir, "tokenizer", fn), "w", encoding="utf-8") as f:
            f.write("{}")
    m5_dir = os.path.join(base, "mistral5-nano")
    os.makedirs(m5_dir, exist_ok=True)
    for fn in ("consolidated.safetensors.index.json", "tekken.json"):
        with open(os.path.join(m5_dir, fn), "w", encoding="utf-8") as f:
            f.write("{}")
    return {"model": model_f.replace("\\", "/"), "ngram": ngram_f.replace("\\", "/"),
            "tokenizer": os.path.join(q_dir, "tokenizer").replace("\\", "/"),
            "m5_model": m5_dir.replace("\\", "/")}


class MigrationTest(unittest.TestCase):
    def test_migration_and_save_config_preserve_sections(self):
        td = tempfile.mkdtemp(prefix="mdl_mig_")
        try:
            paths = _make_fake_files(td)
            cp = os.path.join(td, "whizzfer.json")
            orig = {"settings": dict(paths, allowed_hosts="mypc.tail1234.ts.net", active_model="m5", drafts=4)}
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(orig, f)
            store = dep.Store(cp)
            bak = store.ensure_migrated()
            self.assertTrue(bak and os.path.isfile(bak))
            # idempotent
            self.assertIsNone(store.ensure_migrated())
            raw = cfg.load_raw(cp)
            self.assertIn("qwen4-35b-a3b/ud-iq4_xs", raw["installs"])
            self.assertIn("mistral5-nano/mxfp4", raw["installs"])
            by_name = {d["name"]: d for d in raw["deployments"]}
            self.assertEqual(set(by_name), {"qwen4-35b", "mistral5-nano"})
            self.assertFalse(by_name["qwen4-35b"]["autostart"])
            self.assertTrue(by_name["mistral5-nano"]["autostart"])
            self.assertEqual(raw["settings"]["drafts"], 4)
            # save_config preserves other sections
            cfg.save_config(dict(cfg.load_config(cp), ctx=65536), cp)
            raw2 = cfg.load_raw(cp)
            self.assertEqual(raw2["settings"]["ctx"], 65536)
            self.assertEqual(len(raw2["deployments"]), 2)
            self.assertIn("installs", raw2)
            self.assertIn("workspace", raw2)
            self.assertIn("api_keys", raw2)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class ControlPlaneBase(unittest.TestCase):
    FAKE_GPUS = "16303,8192"
    UI_PORT = 18093
    EP_PORT = 18092
    BASE_PORT = 18101

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp(prefix="mdl_cp_")
        cls.paths = _make_fake_files(cls.td)
        cls.cp = os.path.join(cls.td, "whizzfer.json")
        with open(cls.cp, "w", encoding="utf-8") as f:
            json.dump({
                "settings": dict(cls.paths, engine_port=cls.EP_PORT, ui_port=cls.UI_PORT,
                                 allowed_hosts="testbox.tail0000.ts.net", active_model="qwen4"),
                "workspace": {"require_api_key": False, "models_dir": cls.td.replace("\\", "/"),
                              "session_cache_gb": 8, "engine_base_port": cls.BASE_PORT},
            }, f)
        env = dict(os.environ, WHIZZFER_CONFIG=cls.cp, WHIZZFER_FAKE_ENGINES="1",
                   WHIZZFER_FAKE_LOAD_S="0.4", WHIZZFER_FAKE_GPUS=cls.FAKE_GPUS,
                   WHIZZFER_FAKE_TPS="200", PYTHONUNBUFFERED="1")
        cls.proc = subprocess.Popen(
            [sys.executable, "-I", os.path.join(ROOT, "server", "ui_server.py"),
             "--port", str(cls.UI_PORT), "--endpoint-port", str(cls.EP_PORT), "--no-load"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        end = time.time() + 10
        while time.time() < end:
            try:
                c, _, _ = _http(cls.UI_PORT, "GET", "/api/overview", timeout=1)
                if c == 200:
                    return
            except OSError:
                time.sleep(0.15)
        cls.tearDownClass()
        raise AssertionError("ui_server did not start")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "proc", None) and cls.proc.poll() is None:
            _http_safe(cls.UI_PORT, "POST", "/api/unload", {})
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        shutil.rmtree(cls.td, ignore_errors=True)


def _http_safe(port, method, path, body=None):
    try:
        return _http(port, method, path, body, timeout=5)
    except OSError:
        return None, None, ""


class FitConflictAndLifecycleTest(ControlPlaneBase):
    FAKE_GPUS = "16303,8192"
    UI_PORT = 18093
    EP_PORT = 18092
    BASE_PORT = 18101

    def test_01_static_and_overview(self):
        c, html, ct = _http(self.UI_PORT, "GET", "/")
        self.assertEqual(c, 200)
        self.assertIn("text/html", ct)
        c, _, ct = _http(self.UI_PORT, "GET", "/app.css")
        self.assertEqual(c, 200)
        self.assertIn("text/css", ct)
        c, _, ct = _http(self.UI_PORT, "GET", "/js/app.js")
        self.assertEqual(c, 200)
        self.assertIn("javascript", ct)
        c, _, ct = _http(self.UI_PORT, "GET", "/legacy/")
        self.assertEqual(c, 200)
        self.assertIn("text/html", ct)
        c, _, _ = _http(self.UI_PORT, "GET", "/deployments/anything")
        self.assertEqual(c, 200)
        c, _, _ = _http(self.UI_PORT, "GET", "/../settings.py")
        self.assertIn(c, (403, 404))
        c, ov, _ = _http(self.UI_PORT, "GET", "/api/overview")
        self.assertEqual(c, 200)
        self.assertTrue(ov["fake"])
        self.assertEqual(ov["endpoint"]["port"], self.EP_PORT)
        self.assertEqual({d["name"] for d in ov["deployments"]}, {"qwen4-35b", "mistral5-nano"})

    def test_02_fit_conflict_and_stop_conflicts(self):
        c, _, _ = _http(self.UI_PORT, "POST", "/api/deployments/qwen4-35b/start", {})
        self.assertEqual(c, 200)
        _wait_ready(self.UI_PORT, "qwen4-35b")
        # stopped deployment returns 409 on gateway
        c, j, _ = _http(self.EP_PORT, "POST", "/v1/chat/completions",
                        {"model": "mistral5-nano", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(c, 409)
        # mistral5-nano should conflict with qwen4-35b on 2-GPU host
        c, fit, _ = _http(self.UI_PORT, "POST", "/api/fit",
                          {"model": "mistral5-nano", "variant": "mxfp4", "engine": "m5"})
        self.assertEqual(c, 200)
        self.assertFalse(fit["fits"])
        self.assertIn("qwen4-35b", fit["conflicts"])
        # start without stop_conflicts -> 409 with conflicts
        c, err, _ = _http(self.UI_PORT, "POST", "/api/deployments/mistral5-nano/start", {})
        self.assertEqual(c, 409)
        self.assertIn("qwen4-35b", err["conflicts"])
        # start with stop_conflicts -> stops qwen4-35b and starts mistral5-nano
        c, _, _ = _http(self.UI_PORT, "POST", "/api/deployments/mistral5-nano/start", {"stop_conflicts": True})
        self.assertEqual(c, 200)
        _wait_ready(self.UI_PORT, "mistral5-nano")
        c, q, _ = _http(self.UI_PORT, "GET", "/api/deployments/qwen4-35b")
        self.assertEqual(q["status"]["state"], "stopped")
        # deleting running deployment -> 409
        c, _, _ = _http(self.UI_PORT, "DELETE", "/api/deployments/mistral5-nano")
        self.assertEqual(c, 409)
        # create + patch + delete custom deployment
        c, cr, _ = _http(self.UI_PORT, "POST", "/api/deployments",
                         {"name": "qwen4-test", "model": "qwen4-35b-a3b", "variant": "ud-iq4_xs", "engine": "qwen4",
                          "settings": {"drafts": 2}})
        self.assertEqual(c, 201)
        c, pt, _ = _http(self.UI_PORT, "PATCH", "/api/deployments/qwen4-test", {"name": "qwen4-renamed", "autostart": True})
        self.assertEqual(c, 200)
        self.assertEqual(pt["deployment"]["name"], "qwen4-renamed")
        self.assertTrue(pt["deployment"]["autostart"])
        c, _, _ = _http(self.UI_PORT, "DELETE", "/api/deployments/qwen4-renamed")
        self.assertEqual(c, 200)
        _http(self.UI_PORT, "POST", "/api/deployments/mistral5-nano/stop", {})


class ConcurrentGatewayAndAuthTest(ControlPlaneBase):
    FAKE_GPUS = "24576,24576,24576,24576"
    UI_PORT = 18193
    EP_PORT = 18192
    BASE_PORT = 18201

    def test_01_concurrent_routing_streaming_sessions_keys(self):
        c, _, _ = _http(self.UI_PORT, "POST", "/api/deployments/qwen4-35b/start", {})
        self.assertEqual(c, 200)
        c, _, _ = _http(self.UI_PORT, "POST", "/api/deployments/mistral5-nano/start", {})
        self.assertEqual(c, 200)
        _wait_ready(self.UI_PORT, "qwen4-35b")
        _wait_ready(self.UI_PORT, "mistral5-nano")

        # /v1/models lists both
        c, mods, _ = _http(self.EP_PORT, "GET", "/v1/models")
        self.assertEqual(c, 200)
        self.assertEqual({m["id"] for m in mods["data"]}, {"qwen4-35b", "mistral5-nano"})

        # non-stream routed by model
        c, r1, _ = _http(self.EP_PORT, "POST", "/v1/chat/completions",
                         {"model": "qwen4-35b", "messages": [{"role": "user", "content": "alpha"}], "max_tokens": 24})
        self.assertEqual(c, 200)
        self.assertEqual(r1["model"], "qwen4-35b")
        c, r2, _ = _http(self.EP_PORT, "POST", "/v1/chat/completions",
                         {"model": "mistral5-nano", "messages": [{"role": "user", "content": "beta"}], "max_tokens": 24})
        self.assertEqual(c, 200)
        self.assertEqual(r2["model"], "mistral5-nano")

        # SSE stream routed by model
        conn = http.client.HTTPConnection("127.0.0.1", self.EP_PORT, timeout=15)
        body = json.dumps({"model": "qwen4-35b", "stream": True, "x_spans": True, "max_tokens": 16,
                           "messages": [{"role": "user", "content": "gamma"}]}).encode()
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Host": f"127.0.0.1:{self.EP_PORT}", "Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
        raw_sse = resp.read().decode("utf-8", "replace")
        conn.close()
        self.assertIn('"qwen4-35b"', raw_sse)
        self.assertIn("x_spans", raw_sse)
        self.assertIn("[DONE]", raw_sse)

        # missing model with 2 serving -> 400
        c, j, _ = _http(self.EP_PORT, "POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(c, 400)
        # unknown model -> 404 with available names
        c, j, _ = _http(self.EP_PORT, "POST", "/v1/chat/completions",
                        {"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(c, 404)
        self.assertIn("qwen4-35b", j.get("available", []))

        # /api/sessions aggregates both deployments (qwen4-35b now has 2 sessions: alpha parked + gamma on GPU)
        c, sess, _ = _http(self.UI_PORT, "GET", "/api/sessions")
        self.assertEqual(c, 200)
        self.assertEqual({s["deployment"] for s in sess["sessions"]}, {"qwen4-35b", "mistral5-nano"})
        self.assertGreater(sess["used_bytes"], 0)
        parked_before = [s for s in sess["sessions"] if s["where"] == "ram"]
        self.assertGreaterEqual(len(parked_before), 1)
        # /api/sessions/evict idle clears parked sessions and keeps GPU-resident sessions
        c, ev, _ = _http(self.UI_PORT, "POST", "/api/sessions/evict", {"idle": True})
        self.assertEqual(c, 200)
        self.assertEqual(len(ev["evicted"]), len(parked_before))
        self.assertGreater(ev["freed_bytes"], 0)
        c, sess2, _ = _http(self.UI_PORT, "GET", "/api/sessions")
        self.assertEqual([s for s in sess2["sessions"] if s["where"] == "ram"], [])
        self.assertEqual(len(sess2["sessions"]), 2)
        # /api/models returns catalog + installs + fit
        c, lib, _ = _http(self.UI_PORT, "GET", "/api/models")
        self.assertEqual(c, 200)
        self.assertEqual(len(lib["families"]), 4)
        self.assertIn("muse-glimmer", {f["id"] for f in lib["families"]})
        self.assertIn("qwen35", {f["id"] for f in lib["families"]})

        # API key enforcement
        c, krec, _ = _http(self.UI_PORT, "POST", "/api/keys", {"label": "CI test"})
        self.assertEqual(c, 201)
        secret = krec["secret"]
        self.assertTrue(secret.startswith("whz_"))
        c, klist, _ = _http(self.UI_PORT, "GET", "/api/keys")
        self.assertEqual(c, 200)
        self.assertNotIn(secret, json.dumps(klist))
        self.assertIn("••••", klist["keys"][0]["masked"])

        c, ws, _ = _http(self.UI_PORT, "POST", "/api/workspace", {"require_api_key": True})
        self.assertEqual(c, 200)
        self.assertTrue(ws["require_api_key"])

        # gateway: 401 without key, 401 wrong key, 200 Bearer, 200 x-api-key, /health exempt
        self.assertEqual(_http(self.EP_PORT, "GET", "/health")[0], 200)
        self.assertEqual(_http(self.EP_PORT, "GET", "/v1/models")[0], 401)
        self.assertEqual(_http(self.EP_PORT, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(_http(self.EP_PORT, "GET", "/v1/models", headers={"Authorization": f"Bearer {secret}"})[0], 200)
        self.assertEqual(_http(self.EP_PORT, "GET", "/v1/models", headers={"x-api-key": secret})[0], 200)

        # UI port: loopback needs no key; allowed_hosts remote Host requires key on /api/*, not static /
        self.assertEqual(_http(self.UI_PORT, "GET", "/api/overview")[0], 200)
        self.assertEqual(_http(self.UI_PORT, "GET", "/", headers={"Host": "testbox.tail0000.ts.net"})[0], 200)
        self.assertEqual(_http(self.UI_PORT, "GET", "/api/overview", headers={"Host": "testbox.tail0000.ts.net"})[0], 401)
        self.assertEqual(_http(self.UI_PORT, "GET", "/api/overview",
                               headers={"Host": "testbox.tail0000.ts.net", "Authorization": f"Bearer {secret}"})[0], 200)

        # revoke -> 401 again
        self.assertEqual(_http(self.UI_PORT, "DELETE", f"/api/keys/{krec['id']}")[0], 200)
        self.assertEqual(_http(self.EP_PORT, "GET", "/v1/models", headers={"Authorization": f"Bearer {secret}"})[0], 401)

        # snapshot sample shapes if requested
        if os.environ.get("MDL_DUMP_SHAPES"):
            for path in ("/api/overview", "/api/deployments/qwen4-35b", "/api/models", "/api/sessions"):
                _, j, _ = _http(self.UI_PORT, "GET", path)
                print(f"\n=== {path} ===\n" + json.dumps(j, indent=2)[:1800])

        _http(self.UI_PORT, "POST", "/api/unload", {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
