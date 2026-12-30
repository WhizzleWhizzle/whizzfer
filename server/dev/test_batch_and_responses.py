"""CPU-only unit and integration tests for Whizzfer continuous batching, shared-prefix fork,
/v1/responses (across qwen4, m5, mg/mg2), concurrent HTTP servers, and the Python Batch API.

Strictly CPU-only: never loads CUDA libraries or touches any GPU.
Usage: python server/dev/test_batch_and_responses.py
"""
import http.client
import json
import os
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "server"))

import batch_scheduler as bsched  # noqa: E402
import responses_api as rapi  # noqa: E402
try:
    import serve as serve_q4  # noqa: E402
except ImportError:
    serve_q4 = None
import serve_m5  # noqa: E402
import serve_mg  # noqa: E402
import serve_mg2  # noqa: E402
import whizzfer_batch as wbatch  # noqa: E402


# ------------------------------------------------------------------ deterministic byte-level mock codec
EOS_ID = 256
# Reserve ids 257..263 for special multi-char markers used in tests
SPECIAL_TOKS = {
    257: "<|eom|>",
    258: "<|eot|>",
    259: "<|start|>",
    260: "<|message|>",
    261: "</think>",
    262: "[THINK]",
    263: "[/THINK]",
    264: "<think>",
}
REV_SPECIAL = {v: k for k, v in SPECIAL_TOKS.items()}


def mock_encode(text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for tok_s, tid in REV_SPECIAL.items():
            if text.startswith(tok_s, i):
                out.append(tid)
                i += len(tok_s)
                matched = True
                break
        if not matched:
            for b in text[i].encode("utf-8"):
                out.append(b)
            i += 1
    return out


def mock_decode(ids):
    chunks = []
    buf = bytearray()

    def flush():
        if buf:
            chunks.append(buf.decode("utf-8", "replace"))
            buf.clear()

    for tid in ids:
        if tid == EOS_ID:
            continue
        if tid in SPECIAL_TOKS:
            flush()
            chunks.append(SPECIAL_TOKS[tid])
        elif 0 <= tid <= 255:
            buf.append(tid)
    flush()
    return "".join(chunks)


# ------------------------------------------------------------------ realistic multi-slot mock engine
class MockMultiSlotAdapter(bsched.EngineAdapter):
    """Deterministic multi-slot engine simulator supporting both SWA-style rollback fork (mg/mg2)
    and exact-only recurrent fork (qwen4/m5), plus B==1 speculative decoding and telemetry."""

    def __init__(self, max_slots=8, max_ctx=4096, recurrent_fork=False, spec_enabled=True,
                 decode_delay_s=0.002, prefill_delay_s=0.001, reply_fn=None):
        self._max_slots = max_slots
        self._max_ctx = max_ctx
        self.recurrent_fork = recurrent_fork
        self._spec_enabled = spec_enabled
        self.decode_delay_s = decode_delay_s
        self.prefill_delay_s = prefill_delay_s
        self.reply_fn = reply_fn or self._default_reply
        self.eos_ids = frozenset([EOS_ID])
        self.backend = "mock_recurrent" if recurrent_fork else "mock_swa"

        self.slots = [
            {
                "hist": [],
                "plan": [],
                "plan_idx": 0,
                "cur_tok": -1,
                "spec_synced": False,
                "sampling": (0.0, 1.0, 0, 42),
            }
            for _ in range(max_slots)
        ]
        # Telemetry counters
        self.prefill_tokens_computed = 0
        self.prefill_calls = 0
        self.fork_calls = 0
        self.fork_successes = 0
        self.decode_batch_calls = 0
        self.max_batch_seen = 0
        self.spec_calls = 0
        self.timeline = []  # ("prefill", slot, n) | ("decode", B) | ("spec", slot)

    @staticmethod
    def _default_reply(prompt_toks):
        txt = mock_decode(prompt_toks)
        tag = "DEFAULT"
        for marker in ("TAG=", "ID="):
            idx = txt.rfind(marker)
            if idx >= 0:
                tag = txt[idx + len(marker):].split()[0].strip(".,;:\n")
                break
        return mock_encode(f" to=self<|message|>plan {tag}<|eom|><|start|>assistant to=user<|message|>REPLY:{tag}<|eot|>") + [EOS_ID]

    def max_slots(self):
        return self._max_slots

    def max_ctx(self):
        return self._max_ctx

    def supports_sampling(self):
        return True

    def supports_spec(self):
        return self._spec_enabled

    def slot_reset(self, slot):
        st = self.slots[slot]
        st["hist"] = []
        st["plan"] = []
        st["plan_idx"] = 0
        st["cur_tok"] = -1
        st["spec_synced"] = False

    def slot_pos(self, slot):
        return len(self.slots[slot]["hist"])

    def slot_history(self, slot):
        return list(self.slots[slot]["hist"])

    def slot_has_spec(self, slot):
        return self._spec_enabled and self.slots[slot]["spec_synced"]

    def slot_set_sampling(self, slot, temperature, top_p, top_k, seed):
        self.slots[slot]["sampling"] = (temperature, top_p, top_k, seed)

    def slot_fork(self, src_slot, dst_slot, n_prefix):
        self.fork_calls += 1
        src = self.slots[src_slot]
        dst = self.slots[dst_slot]
        if n_prefix < 0 or n_prefix > len(src["hist"]):
            return -1
        if n_prefix == 0:
            self.slot_reset(dst_slot)
            self.fork_successes += 1
            return 0
        if self.recurrent_fork and n_prefix != len(src["hist"]):
            return -1
        dst["hist"] = list(src["hist"][:n_prefix])
        dst["plan"] = []
        dst["plan_idx"] = 0
        dst["cur_tok"] = src["cur_tok"] if n_prefix == len(src["hist"]) else -1
        dst["spec_synced"] = False
        self.fork_successes += 1
        return n_prefix

    def slot_prefill_chunk(self, slot, toks, pos0, compute_logits, claim_spec):
        if self.prefill_delay_s > 0:
            time.sleep(self.prefill_delay_s)
        st = self.slots[slot]
        if pos0 == 0:
            st["hist"] = []
        elif pos0 < len(st["hist"]):
            st["hist"] = st["hist"][:pos0]
        st["hist"].extend(toks)
        self.prefill_calls += 1
        self.prefill_tokens_computed += len(toks)
        self.timeline.append(("prefill", slot, len(toks)))
        st["spec_synced"] = bool(claim_spec and self._spec_enabled)
        if not compute_logits:
            return 0
        plan = list(self.reply_fn(st["hist"]))
        st["plan"] = plan
        st["plan_idx"] = 1
        first = plan[0] if plan else EOS_ID
        st["cur_tok"] = first
        return first

    def slot_decode_spec(self, slot, max_emit, eos_ids):
        if self.decode_delay_s > 0:
            time.sleep(self.decode_delay_s)
        self.spec_calls += 1
        self.timeline.append(("spec", slot))
        st = self.slots[slot]
        if st["cur_tok"] < 0 or st["cur_tok"] in eos_ids:
            return [], [], 0, 0, True
        st["hist"].append(st["cur_tok"])
        emit = []
        dr = []
        hit_eos = False
        # Emit up to 3 tokens per speculative step (2 drafted + 1 model token)
        step_n = min(3, max_emit)
        for k in range(step_n):
            if st["plan_idx"] >= len(st["plan"]):
                hit_eos = True
                st["cur_tok"] = EOS_ID
                break
            nxt = st["plan"][st["plan_idx"]]
            st["plan_idx"] += 1
            if nxt in eos_ids:
                hit_eos = True
                st["cur_tok"] = nxt
                break
            emit.append(nxt)
            dr.append(1 if k < step_n - 1 else 0)
            st["cur_tok"] = nxt
            if k < step_n - 1:
                st["hist"].append(nxt)
        acc = sum(dr)
        return emit, dr, 2, acc, hit_eos

    def decode_batch(self, slots, eos_ids):
        if self.decode_delay_s > 0:
            time.sleep(self.decode_delay_s)
        self.decode_batch_calls += 1
        if len(slots) > self.max_batch_seen:
            self.max_batch_seen = len(slots)
        self.timeline.append(("decode", len(slots)))
        out_toks = []
        out_eos = []
        for s in slots:
            st = self.slots[s]
            st["spec_synced"] = False
            if st["cur_tok"] < 0 or st["cur_tok"] in eos_ids:
                out_toks.append(-1)
                out_eos.append(True)
                continue
            st["hist"].append(st["cur_tok"])
            if st["plan_idx"] >= len(st["plan"]):
                st["cur_tok"] = EOS_ID
                out_toks.append(EOS_ID)
                out_eos.append(True)
                continue
            nxt = st["plan"][st["plan_idx"]]
            st["plan_idx"] += 1
            st["cur_tok"] = nxt
            is_e = nxt in eos_ids
            out_toks.append(nxt)
            out_eos.append(is_e)
        return out_toks, out_eos


# ------------------------------------------------------------------ Part A: ContinuousBatchScheduler tests
class SchedulerTests(unittest.TestCase):
    def test_01_solo_auto_speculation(self):
        ad = MockMultiSlotAdapter(max_slots=4, spec_enabled=True, decode_delay_s=0.001, prefill_delay_s=0.0)
        sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=128)
        try:
            h = sched.submit(mock_encode("Hello TAG=SOLO"), max_tokens=128, eos_ids=[EOS_ID])
            toks, st = h.collect()
            self.assertIn("REPLY:SOLO", mock_decode(toks))
            self.assertEqual(st["finish_reason"], "stop")
            self.assertGreater(ad.spec_calls, 0)
            self.assertEqual(ad.decode_batch_calls, 0)
            self.assertGreater(sched.stats()["spec_steps"], 0)
        finally:
            sched.stop()

    def test_02_concurrent_batching_and_isolation(self):
        ad = MockMultiSlotAdapter(max_slots=4, spec_enabled=True, decode_delay_s=0.004, prefill_delay_s=0.001)
        sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=256)
        try:
            handles = [
                sched.submit(mock_encode(f"Prompt number {i} TAG=REQ{i}"), max_tokens=128, eos_ids=[EOS_ID])
                for i in range(8)
            ]
            outputs = [None] * 8

            def worker(i):
                toks, st = handles[i].collect()
                outputs[i] = (mock_decode(toks), st)

            ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()

            for i in range(8):
                txt, st = outputs[i]
                self.assertIn(f"REPLY:REQ{i}", txt)
                self.assertIn(f"plan REQ{i}", txt)
                self.assertEqual(st["finish_reason"], "stop")
            self.assertEqual(ad.max_batch_seen, 4)
            self.assertEqual(sched.stats()["peak_batch_size"], 4)
            self.assertGreater(ad.decode_batch_calls, 0)
        finally:
            sched.stop()

    def test_03_shared_prefix_fork_both_swa_and_recurrent(self):
        shared_sys = "SYSTEM_INSTRUCTIONS: " + ("You are a helpful coding assistant. " * 6)
        self.assertGreater(len(mock_encode(shared_sys)), 100)

        for recurrent in (False, True):
            with self.subTest(recurrent=recurrent):
                ad = MockMultiSlotAdapter(
                    max_slots=6, recurrent_fork=recurrent, decode_delay_s=0.002, prefill_delay_s=0.001
                )
                sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=128, min_prefix_fork=32)
                try:
                    # Submit 6 prompts sharing `shared_sys` rapidly before worker drains them
                    prompts = [mock_encode(shared_sys + f"Question {i} TAG=PFX{i}") for i in range(6)]
                    raw_total = sum(len(p) for p in prompts)
                    # Start scheduler only after enqueuing the initial co-arriving batch so all 6 arrive together
                    with sched._cv:
                        handles = []
                        for p in prompts:
                            h = bsched.BatchRequestHandle(
                                "r", p, 128, [EOS_ID], 0.0, 0.95, 64, 42, None, sched._wake
                            )
                            sched._waiting.append(h)
                            handles.append(h)
                    sched.start()

                    for i, h in enumerate(handles):
                        toks, st = h.collect()
                        self.assertIn(f"REPLY:PFX{i}", mock_decode(toks))

                    ss = sched.stats()
                    self.assertGreaterEqual(ss["fork_hits"], 5, f"expected >=5 forks (recurrent={recurrent})")
                    self.assertGreater(ss["cached_tokens_total"], 500)
                    # Total computed prefill tokens must be dramatically less than raw_total!
                    self.assertLess(ad.prefill_tokens_computed, raw_total // 2)
                finally:
                    sched.stop()

    def test_04_chunked_prefill_interleaving(self):
        # Active stream generating 20 tokens while a 640-token prompt prefills in 128-token chunks
        def long_reply(pt):
            t = mock_decode(pt)
            if "LONG" in t:
                return mock_encode("OK_LONG") + [EOS_ID]
            return mock_encode("ABCDEFGHIJKLMNOPQRSTUVWX") + [EOS_ID]

        ad = MockMultiSlotAdapter(
            max_slots=4, spec_enabled=False, decode_delay_s=0.002, prefill_delay_s=0.002, reply_fn=long_reply
        )
        sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=128)
        try:
            h1 = sched.submit(mock_encode("short prompt"), max_tokens=64, eos_ids=[EOS_ID])
            # Wait until h1 has produced at least 1 token so it is in _decoding
            it1 = h1.iter_tokens()
            first_tok = next(it1)
            self.assertIsNotNone(first_tok)
            h2 = sched.submit(mock_encode("LONG " + ("word " * 150)), max_tokens=64, eos_ids=[EOS_ID])
            t1_rest = [first_tok[0]] + [t for t, _, _ in it1]
            t2, _ = h2.collect()
            self.assertEqual(mock_decode(t1_rest), "ABCDEFGHIJKLMNOPQRSTUVWX")
            self.assertEqual(mock_decode(t2), "OK_LONG")
            # Confirm decode steps occurred BETWEEN h2's prefill chunks (interleaved!)
            pf_indices = [idx for idx, ev in enumerate(ad.timeline) if ev[0] == "prefill" and ev[2] == 128]
            self.assertGreaterEqual(len(pf_indices), 4)
            dec_between = [
                ev for ev in ad.timeline[pf_indices[0]:pf_indices[-1]] if ev[0] == "decode"
            ]
            self.assertGreater(len(dec_between), 0, "decode should interleave between prefill chunks")
        finally:
            sched.stop()

    def test_05_cancellation_frees_slot(self):
        def huge_reply(_):
            return mock_encode("x" * 200) + [EOS_ID]

        ad = MockMultiSlotAdapter(
            max_slots=1, spec_enabled=False, decode_delay_s=0.003, prefill_delay_s=0.0, reply_fn=huge_reply
        )
        sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=128)
        try:
            h1 = sched.submit(mock_encode("first"), max_tokens=200, eos_ids=[EOS_ID])
            h2 = sched.submit(mock_encode("second"), max_tokens=5, eos_ids=[EOS_ID])
            got1 = []
            for tid, _, _ in h1.iter_tokens():
                got1.append(tid)
                if len(got1) >= 3:
                    h1.cancel()
                    break
            t2, st2 = h2.collect()
            self.assertEqual(len(t2), 5)
            self.assertEqual(st2["finish_reason"], "length")
        finally:
            sched.stop()

    def test_06_dynamic_b1_to_b4_transition_and_sampling(self):
        def med_reply(pt):
            t = mock_decode(pt)
            tag = t.split("TAG=")[-1].split()[0] if "TAG=" in t else "X"
            return mock_encode(f"REPLY:{tag}:" + ("abcdefghij" * 3)) + [EOS_ID]

        ad = MockMultiSlotAdapter(
            max_slots=4, spec_enabled=True, decode_delay_s=0.004, prefill_delay_s=0.0, reply_fn=med_reply
        )
        sched = bsched.ContinuousBatchScheduler(ad, pf_chunk=128)
        try:
            h0 = sched.submit(
                mock_encode("Solo first TAG=S0"), max_tokens=64, eos_ids=[EOS_ID],
                temperature=0.7, top_p=0.9, top_k=40, seed=111,
            )
            it0 = h0.iter_tokens()
            got0 = [next(it0)[0], next(it0)[0]]
            # Now submit 3 concurrent requests mid-generation so scheduler switches from B==1 spec -> B==4 batch!
            others = [
                sched.submit(
                    mock_encode(f"Burst {k} TAG=B{k}"), max_tokens=64, eos_ids=[EOS_ID],
                    temperature=0.2 * k, top_p=0.95, top_k=32, seed=200 + k,
                )
                for k in range(1, 4)
            ]
            got0.extend(t for t, _, _ in it0)
            self.assertTrue(mock_decode(got0).startswith("REPLY:S0:"))
            for k, hk in enumerate(others, start=1):
                tk, _ = hk.collect()
                self.assertTrue(mock_decode(tk).startswith(f"REPLY:B{k}:"))
            st = sched.stats()
            self.assertGreater(st["spec_steps"], 0)
            self.assertGreater(st["batch_steps"], 0)
            self.assertGreaterEqual(st["peak_batch_size"], 3)
        finally:
            sched.stop()


# ------------------------------------------------------------------ Part B: /v1/responses multi-backend tests
class ResponsesApiTests(unittest.TestCase):
    def _run_stream(self, body, raw_model_output, backend, thinking=False):
        store = rapi.Store()
        req = rapi.Request(body, store, 512, backend=backend)
        events = []
        rstream = rapi.Stream(
            req,
            lambda typ, payload: events.append((typ, payload)),
            thinking=thinking,
            model_id=f"test-{backend}",
            fmt=backend,
            tools=req.chat.get("tools"),
        )
        rstream.begin()
        # Feed 5 chars at a time to exercise incremental boundary splitting!
        for i in range(0, len(raw_model_output), 5):
            rstream.piece(raw_model_output[i:i + 5], n_tokens=1)
        u = rapi.usage(20, 0, 15, rstream.reasoning_tokens)
        resp, reasoning, answer = rstream.finish("completed", u, None)
        return resp, reasoning, answer, events, rstream

    def test_qwen4_reasoning_tool_call_and_json_mode(self):
        # 1. Reasoning + function_call
        body = {
            "input": "Weather in Paris?",
            "reasoning": {"effort": "high"},
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        }
        raw = 'Check weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>'
        resp, reasoning, answer, events, rs = self._run_stream(body, raw, backend="qwen4", thinking=True)
        self.assertEqual(resp["status"], "completed")
        self.assertEqual(reasoning, "Check weather")
        types = [it["type"] for it in resp["output"]]
        self.assertEqual(types, ["reasoning", "function_call"])
        fc = resp["output"][1]
        self.assertEqual(fc["name"], "get_weather")
        self.assertEqual(json.loads(fc["arguments"]), {"city": "Paris"})
        ev_names = [e[0] for e in events]
        self.assertIn("response.reasoning_text.delta", ev_names)
        self.assertIn("response.function_call_arguments.delta", ev_names)
        self.assertIn("response.function_call_arguments.done", ev_names)
        self.assertEqual(ev_names[-1], "response.completed")

        # 2. JSON object mode (valid vs invalid)
        jbody = {"input": "Return JSON with ok=true", "text": {"format": {"type": "json_object"}}}
        resp_ok, _, ans_ok, _, _ = self._run_stream(jbody, 'Sure:\n```json\n{"ok": true}\n```', backend="qwen4")
        self.assertEqual(resp_ok["status"], "completed")
        self.assertEqual(json.loads(ans_ok), {"ok": True})

        resp_bad, _, _, _, _ = self._run_stream(jbody, "Sorry, no object here", backend="qwen4")
        self.assertEqual(resp_bad["status"], "failed")
        self.assertEqual(resp_bad["error"]["code"], "invalid_json")

        # 3. json_schema mode (does NOT require literal word 'json')
        sbody = {
            "input": "Give me a greeting",
            "text": {"format": {"type": "json_schema", "name": "greet", "schema": {"type": "object"}}},
        }
        resp_sc, _, ans_sc, _, _ = self._run_stream(sbody, '{"msg": "hi"}', backend="qwen4")
        self.assertEqual(resp_sc["status"], "completed")
        self.assertEqual(json.loads(ans_sc), {"msg": "hi"})

    def test_m5_reasoning_and_tool_call(self):
        body = {
            "input": "Compute 6*7",
            "reasoning": {"effort": "xhigh"},
            "tools": [{"type": "function", "name": "calc", "parameters": {"type": "object"}}],
        }
        raw = '[THINK]6 times 7 is 42[/THINK][TOOL_CALLS]calc[ARGS]{"expr": "6*7"}'
        resp, reasoning, _, events, _ = self._run_stream(body, raw, backend="m5", thinking=False)
        self.assertEqual(resp["status"], "completed")
        self.assertEqual(reasoning, "6 times 7 is 42")
        self.assertEqual([it["type"] for it in resp["output"]], ["reasoning", "function_call"])
        self.assertEqual(resp["output"][1]["name"], "calc")
        self.assertEqual(json.loads(resp["output"][1]["arguments"]), {"expr": "6*7"})

    def test_mg_recipient_channels_and_atem_tool_calls(self):
        body = {
            "input": "Search A100",
            "reasoning": {"effort": "medium"},
            "tools": [{"type": "function", "name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}],
        }
        raw = (
            " to=self<|message|>Need to search A100<|eom|>"
            '<|start|>assistant to=search<|message|><atem:function_calls>'
            '<atem:invoke name="search"><atem:parameter name="q">A100 batching</atem:parameter></atem:invoke>'
            '</atem:function_calls><|eom|>'
            "<|start|>assistant to=user<|message|>Running search now.<|eot|>"
        )
        resp, reasoning, answer, events, rs = self._run_stream(body, raw, backend="mg2", thinking=False)
        self.assertEqual(resp["status"], "completed")
        self.assertEqual(reasoning, "Need to search A100")
        self.assertEqual(answer, "Running search now.")
        self.assertEqual([it["type"] for it in resp["output"]], ["reasoning", "function_call", "message"])
        self.assertEqual(resp["output"][1]["name"], "search")
        self.assertEqual(json.loads(resp["output"][1]["arguments"]), {"q": "A100 batching"})
        asst = rs.assistant_message()
        self.assertEqual(asst["role"], "assistant")
        self.assertEqual(len(asst["tool_calls"]), 1)
        self.assertEqual(asst["reasoning_content"], "Need to search A100")


# ------------------------------------------------------------------ Part C: Live Concurrent HTTP Server Tests
class _MockMGChat:
    eos_ids = (EOS_ID,)
    eot_id = 258

    def encode_messages(self, messages, effort="medium", tools=None, response_format=None, current_date=None):
        parts = [f"EFF={effort}"]
        if tools:
            parts.append("TOOLS=" + ",".join((t.get("function") or t).get("name", "") for t in tools))
        for m in messages:
            parts.append(f"{m.get('role')}:{m.get('content')}")
        return mock_encode(" | ".join(parts))

    def decode(self, ids):
        return mock_decode(ids)


class _MockMG2Model:
    def __init__(self, adapter):
        self.ctx = adapter.max_ctx()
        self.max_slots = adapter.max_slots()
        self.has_dflash = True
        self.max_drafts = 15
        self.effort = "medium"
        self.temperature = 0.0
        self.top_p = 0.95
        self.top_k = 64
        self.kv_mode = "tq3"
        self.swa_q8 = 1
        self.mode = "dflash15"
        self.values = {"mg_effort": "medium"}
        self.loaded_s = 0.1
        self.scheduler = bsched.ContinuousBatchScheduler(adapter, pf_chunk=128, max_batch=adapter.max_slots())
        self.scheduler.start()
        self.lock = threading.Lock()
        self.records = []

    def record(self, rec):
        with self.lock:
            self.records.append(rec)

    def status_dict(self):
        return {
            "engine": "ready",
            "backend": "mg2",
            "max_slots": self.max_slots,
            "batch": self.scheduler.stats(),
        }

    def stats_dict(self):
        with self.lock:
            return {"requests": list(self.records), "batch": self.scheduler.stats()}

    def set_live(self, **kw):
        if kw.get("effort"):
            self.effort = kw["effort"]

    def close(self):
        self.scheduler.stop()


def _http_req(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    hdrs = {"Host": host or f"127.0.0.1:{port}", "Connection": "close"}
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    c.request(method, path, body=raw, headers=hdrs)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data, r.getheader("Content-Type", "")


def _parse_sse(raw_bytes):
    events = []
    cur_ev = None
    for line in raw_bytes.decode("utf-8", "replace").splitlines():
        if line.startswith("event: "):
            cur_ev = line[7:].strip()
        elif line.startswith("data: "):
            payload = line[6:].strip()
            if payload == "[DONE]":
                events.append((cur_ev or "done", "[DONE]"))
            else:
                events.append((cur_ev or "message", json.loads(payload)))
            cur_ev = None
    return events


class ConcurrentHttpServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = MockMultiSlotAdapter(max_slots=8, decode_delay_s=0.005, prefill_delay_s=0.001)
        cls.model = _MockMG2Model(cls.adapter)
        cls.chat = _MockMGChat()
        cls.opts = {"max_tokens": 256, "allowed_hosts": "*"}
        cls.srv = serve_mg2.Server(("127.0.0.1", 0), serve_mg2.make_handler(
            cls.model, cls.chat, 0, cls.opts, model_id="mg2-test", api_key="secret-test-key"
        ))
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.model.close()

    def test_01_auth_and_wildcard_host(self):
        # /health does not require auth
        code, raw, _ = _http_req(self.port, "GET", "/health", host="a100-node.cloud.example:8094")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["max_slots"], 8)

        # Missing key -> 401
        code, _, _ = _http_req(self.port, "GET", "/v1/models", host="a100-node.cloud.example:8094")
        self.assertEqual(code, 401)

        # Valid Bearer key -> 200
        code, raw, _ = _http_req(
            self.port, "GET", "/v1/models",
            headers={"Authorization": "Bearer secret-test-key"},
            host="a100-node.cloud.example:8094",
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["data"][0]["id"], "mg2-test")

    def test_02_parallel_chat_and_responses_streaming_and_nonstreaming(self):
        auth = {"Authorization": "Bearer secret-test-key"}
        results = [None] * 8
        errors = []

        def run_client(i):
            try:
                if i % 4 == 0:
                    # Non-streaming /v1/chat/completions
                    code, raw, _ = _http_req(
                        self.port, "POST", "/v1/chat/completions",
                        body={"messages": [{"role": "user", "content": f"Hello TAG=C{i}"}], "stream": False},
                        headers=auth,
                    )
                    self.assertEqual(code, 200)
                    j = json.loads(raw)
                    results[i] = j["choices"][0]["message"]["content"]
                elif i % 4 == 1:
                    # Streaming /v1/chat/completions
                    code, raw, ct = _http_req(
                        self.port, "POST", "/v1/chat/completions",
                        body={"messages": [{"role": "user", "content": f"Hello TAG=C{i}"}], "stream": True},
                        headers=auth,
                    )
                    self.assertEqual(code, 200)
                    self.assertIn("text/event-stream", ct)
                    evs = _parse_sse(raw)
                    txt = "".join(
                        e[1]["choices"][0]["delta"].get("content", "")
                        for e in evs if isinstance(e[1], dict) and e[1].get("choices")
                    )
                    results[i] = txt
                elif i % 4 == 2:
                    # Non-streaming /v1/responses
                    code, raw, _ = _http_req(
                        self.port, "POST", "/v1/responses",
                        body={"instructions": "Be brief.", "input": f"Hello TAG=C{i}", "stream": False},
                        headers=auth,
                    )
                    self.assertEqual(code, 200)
                    j = json.loads(raw)
                    self.assertEqual(j["object"], "response")
                    self.assertEqual(j["status"], "completed")
                    msg_it = [it for it in j["output"] if it["type"] == "message"][0]
                    results[i] = msg_it["content"][0]["text"]
                    # Verify GET /v1/responses/<id>
                    g_code, g_raw, _ = _http_req(self.port, "GET", f"/v1/responses/{j['id']}", headers=auth)
                    self.assertEqual(g_code, 200)
                    self.assertEqual(json.loads(g_raw)["id"], j["id"])
                else:
                    # Streaming /v1/responses
                    code, raw, ct = _http_req(
                        self.port, "POST", "/v1/responses",
                        body={"input": f"Hello TAG=C{i}", "stream": True},
                        headers=auth,
                    )
                    self.assertEqual(code, 200)
                    self.assertIn("text/event-stream", ct)
                    evs = _parse_sse(raw)
                    names = [e[0] for e in evs]
                    self.assertEqual(names[0], "response.created")
                    self.assertEqual(names[-1], "response.completed")
                    txt = "".join(e[1]["delta"] for e in evs if e[0] == "response.output_text.delta")
                    results[i] = txt
            except Exception as exc:
                errors.append((i, exc))

        threads = [threading.Thread(target=run_client, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        for i in range(8):
            self.assertEqual(results[i], f"REPLY:C{i}")

        # Verify true parallel GPU batching occurred across the concurrent HTTP requests!
        code, raw, _ = _http_req(self.port, "GET", "/api/status", headers=auth)
        self.assertEqual(code, 200)
        st = json.loads(raw)
        self.assertGreaterEqual(st["batch"]["peak_batch_size"], 2)
        self.assertGreater(st["batch"]["batch_steps"], 0)

    def test_03_responses_previous_response_id_multiturn(self):
        auth = {"Authorization": "Bearer secret-test-key"}
        code, raw, _ = _http_req(
            self.port, "POST", "/v1/responses",
            body={"input": "Turn 1 TAG=T1"},
            headers=auth,
        )
        self.assertEqual(code, 200)
        r1 = json.loads(raw)
        rid1 = r1["id"]

        code2, raw2, _ = _http_req(
            self.port, "POST", "/v1/responses",
            body={"previous_response_id": rid1, "input": "Turn 2 TAG=T2"},
            headers=auth,
        )
        self.assertEqual(code2, 200)
        r2 = json.loads(raw2)
        self.assertEqual(r2["previous_response_id"], rid1)
        msg2 = [it for it in r2["output"] if it["type"] == "message"][0]
        self.assertEqual(msg2["content"][0]["text"], "REPLY:T2")

        # Unknown response id -> 404
        code404, _, _ = _http_req(self.port, "GET", "/v1/responses/resp_does_not_exist", headers=auth)
        self.assertEqual(code404, 404)


class AllServerHandlersResponsesTests(unittest.TestCase):
    """Verify serve_mg, serve_m5, and serve (qwen4) handlers serve /v1/responses + /v1/chat/completions in batched mode."""

    def test_serve_mg_serve_m5_and_serve_qwen4_handlers(self):
        # 1. serve_mg handler
        ad_mg = MockMultiSlotAdapter(max_slots=4, decode_delay_s=0.001, prefill_delay_s=0.0)
        m_mg = _MockMG2Model(ad_mg)
        m_mg.align_prefix_tokens = lambda ids, *a, **kw: ids
        c_mg = _MockMGChat()
        srv_mg = serve_mg.Server(("127.0.0.1", 0), serve_mg.make_handler(m_mg, c_mg, 0, {"max_tokens": 128, "allowed_hosts": "*"}))
        p_mg = srv_mg.server_address[1]
        th_mg = threading.Thread(target=srv_mg.serve_forever, daemon=True)
        th_mg.start()
        try:
            code, raw, _ = _http_req(p_mg, "POST", "/v1/responses", body={"input": "Hi TAG=MG1"})
            self.assertEqual(code, 200)
            j = json.loads(raw)
            self.assertEqual(j["status"], "completed")
            self.assertEqual([it for it in j["output"] if it["type"] == "message"][0]["content"][0]["text"], "REPLY:MG1")
            g_code, _, _ = _http_req(p_mg, "GET", f"/v1/responses/{j['id']}")
            self.assertEqual(g_code, 200)
        finally:
            srv_mg.shutdown()
            srv_mg.server_close()
            m_mg.close()

        # 2. serve_m5 handler
        def m5_reply(pt):
            t = mock_decode(pt)
            tag = t.split("TAG=")[-1].split()[0] if "TAG=" in t else "M5"
            return mock_encode(f"[THINK]m5 plan {tag}[/THINK]M5_OK:{tag}") + [EOS_ID]

        ad_m5 = MockMultiSlotAdapter(max_slots=4, recurrent_fork=True, decode_delay_s=0.001, prefill_delay_s=0.0, reply_fn=m5_reply)
        m_m5 = _MockMG2Model(ad_m5)
        m_m5.effort = "low"
        m_m5.align_prefix_tokens = lambda ids, *a, **kw: ids

        class _MockM5Chat:
            eos_id = EOS_ID

            def encode_messages(self, messages, effort="low", tools=None):
                return mock_encode(" | ".join(f"{m.get('role')}:{m.get('content')}" for m in messages))

            def decode(self, ids):
                return mock_decode(ids)

        srv_m5 = serve_m5.Server(("127.0.0.1", 0), serve_m5.make_handler(m_m5, _MockM5Chat(), 0, {"max_tokens": 128, "allowed_hosts": "*"}))
        p_m5 = srv_m5.server_address[1]
        th_m5 = threading.Thread(target=srv_m5.serve_forever, daemon=True)
        th_m5.start()
        try:
            code, raw, _ = _http_req(p_m5, "POST", "/v1/responses", body={"input": "Hi TAG=M5A", "reasoning": {"effort": "high"}})
            self.assertEqual(code, 200)
            j = json.loads(raw)
            self.assertEqual(j["status"], "completed")
            self.assertEqual([it["type"] for it in j["output"]], ["reasoning", "message"])
            self.assertEqual(j["output"][0]["content"][0]["text"], "m5 plan M5A")
            self.assertEqual(j["output"][1]["content"][0]["text"], "M5_OK:M5A")
        finally:
            srv_m5.shutdown()
            srv_m5.server_close()
            m_m5.close()

        # 3. serve.py (qwen4) handler (skip if optional jinja2/tokenizers deps absent in minimal env)
        if serve_q4 is None:
            return

        def q4_reply(pt):
            t = mock_decode(pt)
            tag = t.split("TAG=")[-1].split()[0] if "TAG=" in t else "Q4"
            return mock_encode(f"q4 thought {tag}</think>Q4_OK:{tag}") + [EOS_ID]

        ad_q4 = MockMultiSlotAdapter(max_slots=4, recurrent_fork=True, decode_delay_s=0.001, prefill_delay_s=0.0, reply_fn=q4_reply)
        m_q4 = _MockMG2Model(ad_q4)
        m_q4.vision = False
        m_q4.has_ckpt = False
        m_q4.align_prefix_tokens = lambda ids, *a, **kw: ids

        class _MockQ4Tok:
            def token_to_id(self, s):
                return 261 if s == "</think>" else None

            def decode(self, ids, skip_special_tokens=False):
                return mock_decode(ids)

        class _MockQ4Chat:
            tok = _MockQ4Tok()

            def prompt(self, body, max_image_tokens=1024):
                txt = " | ".join(f"{m.get('role')}:{m.get('content')}" for m in body["messages"]) + " <think>"
                return mock_encode(txt), []

        orig_eos = serve_q4.EOS
        serve_q4.EOS = {EOS_ID}
        srv_q4 = serve_q4.Server(
            ("127.0.0.1", 0),
            serve_q4.make_handler(
                m_q4, _MockQ4Chat(), 0,
                {"max_tokens": 128, "allowed_hosts": "*", "temperature": 0.0, "top_p": 1.0, "top_k": 0},
            ),
        )
        p_q4 = srv_q4.server_address[1]
        th_q4 = threading.Thread(target=srv_q4.serve_forever, daemon=True)
        th_q4.start()
        try:
            code, raw, _ = _http_req(p_q4, "POST", "/v1/responses", body={"input": "Hi TAG=Q4A"})
            self.assertEqual(code, 200)
            j = json.loads(raw)
            self.assertEqual(j["status"], "completed")
            self.assertEqual([it["type"] for it in j["output"]], ["reasoning", "message"])
            self.assertEqual(j["output"][0]["content"][0]["text"], "q4 thought Q4A")
            self.assertEqual(j["output"][1]["content"][0]["text"], "Q4_OK:Q4A")
        finally:
            serve_q4.EOS = orig_eos
            srv_q4.shutdown()
            srv_q4.server_close()
            m_q4.close()


# ------------------------------------------------------------------ Part D: Python BatchEngine API tests
class PythonBatchApiTests(unittest.TestCase):
    def test_generate_chat_batch_with_shared_prefix(self):
        ad = MockMultiSlotAdapter(max_slots=6, recurrent_fork=True, decode_delay_s=0.002, prefill_delay_s=0.0)
        chat = _MockMGChat()
        sys_msg = {"role": "system", "content": "Shared system prompt " * 12}
        convs = [[sys_msg, {"role": "user", "content": f"Item {i} TAG=B{i}"}] for i in range(6)]
        with wbatch.BatchEngine.from_adapter(
            ad,
            encode_text=mock_encode,
            decode_tokens=mock_decode,
            eos_ids=[EOS_ID],
            encode_chat=chat.encode_messages,
            fmt="mg",
            pf_chunk=128,
        ) as eng:
            res = eng.generate_chat_batch(convs, max_tokens=128)
            st = eng.stats()
        self.assertEqual(len(res), 6)
        for i, r in enumerate(res):
            self.assertEqual(r["index"], i)
            self.assertEqual(r["text"], f"REPLY:B{i}")
            self.assertEqual(r["reasoning"], f"plan B{i}")
            self.assertEqual(r["finish_reason"], "stop")
        self.assertGreaterEqual(st["peak_batch_size"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
