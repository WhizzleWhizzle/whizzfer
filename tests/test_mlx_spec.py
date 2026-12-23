"""Unit tests for Whizzfer MLX dual-cache speculative decoding & zero-RAM n-gram lookup."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import mlx.core as mx
from mlx_lm.models import qwen3, qwen3_5
from mlx_lm.models.cache import ArraysCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import mlx_batch  # noqa: E402
import mlx_gdn_checkpoint  # noqa: E402
import mlx_spec  # noqa: E402
import serve_mlx  # noqa: E402
import settings as cfg  # noqa: E402


class _DummyTokenizer:
    def __init__(self, eos_ids=(0,)):
        self.eos_token_ids = set(eos_ids)
        self.eos_token_id = next(iter(eos_ids)) if eos_ids else None

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def _plain_greedy(model, prompt_ids, max_tokens, eos_ids=(0,)):
    cache = make_prompt_cache(model)
    p = mx.array(prompt_ids, dtype=mx.uint32)
    if p.size > 1:
        model(p[:-1][None], cache=cache)
        mx.eval([c.state for c in cache])
    y = p[-1:]
    out = []
    for _ in range(max_tokens):
        logits = model(y[None], cache=cache)[:, -1, :]
        tok = int(mx.argmax(logits, axis=-1).item())
        out.append(tok)
        if tok in eos_ids:
            break
        y = mx.array([tok], dtype=mx.uint32)
    return out, cache


def _build_tiny_qwen3(seed=101):
    mx.random.seed(seed)
    m = qwen3.Model(
        qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=64,
            num_hidden_layers=2,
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
    )
    mx.eval(m.parameters())
    return m


def _build_tiny_qwen3_5(seed=202):
    mx.random.seed(seed)
    m = qwen3_5.TextModel(
        qwen3_5.TextModelArgs(
            model_type="qwen3_5_text",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=96,
            rms_norm_eps=1e-6,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            full_attention_interval=4,
            tie_word_embeddings=True,
        )
    )
    mx.eval(m.parameters())
    return m


class TestPromptLookupNgram(unittest.TestCase):
    def test_most_recent_match_and_exclude_eos(self):
        idx = mlx_spec.PromptLookupNgram([1, 2, 3, 10, 11, 12, 99, 1, 2, 3, 20, 21, 0, 22], min_n=2, max_n=4)
        idx.extend([1, 2, 3])
        cands, matched_n = idx.propose(5, exclude_tokens={0})
        self.assertEqual(matched_n, 3)
        # Most recent earlier span after [1,2,3] is [20, 21, 0, 22], truncated before EOS 0
        self.assertEqual(cands, [20, 21])

    def test_no_self_match_on_unique_tail(self):
        idx = mlx_spec.PromptLookupNgram([5, 6, 7, 8, 9], min_n=2, max_n=4)
        cands, matched_n = idx.propose(4)
        self.assertEqual(cands, [])
        self.assertEqual(matched_n, 0)


class TestDualCacheSpeculativeAndNgram(unittest.TestCase):
    def test_lossless_greedy_parity_kvcache_all_modes_and_multiturn(self):
        target = _build_tiny_qwen3(seed=11)
        draft = _build_tiny_qwen3(seed=22)  # Different weights -> forces partial accepts & rollbacks
        tok = _DummyTokenizer(eos_ids=(0,))

        # Turn 1 prompt includes repeating tokens so n-gram lookup triggers
        turn1_prompt = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]
        ref_t1, _ = _plain_greedy(target, turn1_prompt, max_tokens=16, eos_ids=(0,))

        for mode in ("ngram", "spec", "hybrid"):
            rep = mlx_spec.SpecDecodeReport()
            t_cache = make_prompt_cache(target)
            d_cache = make_prompt_cache(draft) if mode in ("spec", "hybrid") else None
            got_t1 = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    turn1_prompt,
                    prompt_cache=t_cache,
                    draft_model=draft if mode in ("spec", "hybrid") else None,
                    draft_cache=d_cache,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=6,
                    max_tokens=16,
                    temp=0.0,
                    report=rep,
                )
            ]
            self.assertEqual(got_t1, ref_t1, msg=f"Turn 1 greedy mismatch in mode={mode}")

            # Turn 2 strictly continues Turn 1 using the SAME live target + draft caches!
            turn2_extra = [9, 10, 11]
            turn2_prompt = turn1_prompt + got_t1 + turn2_extra
            ref_t2, _ = _plain_greedy(target, turn2_prompt, max_tokens=12, eos_ids=(0,))

            # Cache currently holds turn1_prompt + got_t1[:-1], so tail is [got_t1[-1]] + turn2_extra
            cached_len = t_cache[0].offset
            self.assertEqual(cached_len, len(turn1_prompt) + len(got_t1) - 1)
            if d_cache is not None:
                self.assertEqual(d_cache[0].offset, cached_len)

            tail_t2 = turn2_prompt[cached_len:]
            got_t2 = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    turn2_prompt,
                    tail_ids=tail_t2,
                    prompt_cache=t_cache,
                    draft_model=draft if mode in ("spec", "hybrid") else None,
                    draft_cache=d_cache,
                    draft_tail_ids=tail_t2 if d_cache is not None else None,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=6,
                    max_tokens=12,
                    temp=0.0,
                )
            ]
            self.assertEqual(got_t2, ref_t2, msg=f"Turn 2 dual-cache continuation mismatch in mode={mode}")

    def test_lossless_greedy_parity_hybrid_arrays_cache_qwen3_5(self):
        target = _build_tiny_qwen3_5(seed=33)
        draft = _build_tiny_qwen3_5(seed=44)
        tok = _DummyTokenizer(eos_ids=(0,))

        # Verify target actually uses ArraysCache (recurrent GatedDeltaNet layers)
        probe_cache = make_prompt_cache(target)
        self.assertTrue(any(isinstance(c, ArraysCache) for c in probe_cache))

        prompt = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
        ref_t1, _ = _plain_greedy(target, prompt, max_tokens=14, eos_ids=(0,))

        for mode in ("ngram", "spec", "hybrid"):
            rep = mlx_spec.SpecDecodeReport()
            t_cache = make_prompt_cache(target)
            d_cache = make_prompt_cache(draft) if mode in ("spec", "hybrid") else None
            got_t1 = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    prompt,
                    prompt_cache=t_cache,
                    draft_model=draft if mode in ("spec", "hybrid") else None,
                    draft_cache=d_cache,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=5,
                    draft_confidence_threshold=0.0,  # force drafting + rollbacks/replays!
                    max_tokens=14,
                    temp=0.0,
                    report=rep,
                )
            ]
            self.assertEqual(got_t1, ref_t1, msg=f"Qwen3.5 ArraysCache Turn 1 mismatch in mode={mode}")
            # Zero-replay GatedDeltaNet trajectory checkpointing must eliminate ALL replay passes!
            self.assertEqual(rep.replays, 0, msg=f"expected 0 replays in mode={mode}, got {rep.replays}")
            if mode in ("spec", "hybrid"):
                self.assertGreater(rep.zero_replay_commits, 0, msg=f"expected zero-replay commits in mode={mode}")

            # Multi-turn zero-drop continuation on ArraysCache (drop == 0!)
            t2_prompt = prompt + got_t1 + [12, 13]
            ref_t2, _ = _plain_greedy(target, t2_prompt, max_tokens=10, eos_ids=(0,))
            # Full attention layer (layer 3) holds exact offset
            cached_len = next(c.offset for c in t_cache if hasattr(c, "offset"))
            self.assertEqual(cached_len, len(prompt) + len(got_t1) - 1)
            tail_t2 = t2_prompt[cached_len:]
            got_t2 = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    t2_prompt,
                    tail_ids=tail_t2,
                    prompt_cache=t_cache,
                    draft_model=draft if mode in ("spec", "hybrid") else None,
                    draft_cache=d_cache,
                    draft_tail_ids=tail_t2 if d_cache is not None else None,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=5,
                    draft_confidence_threshold=0.0,
                    max_tokens=10,
                    temp=0.0,
                )
            ]
            self.assertEqual(got_t2, ref_t2, msg=f"Qwen3.5 ArraysCache Turn 2 mismatch in mode={mode}")

    def test_stochastic_sampling_and_settings_validation(self):
        target = _build_tiny_qwen3(seed=55)
        draft = _build_tiny_qwen3(seed=55)  # identical draft -> high acceptance under rejection sampling
        tok = _DummyTokenizer(eos_ids=(0,))
        sampler = make_sampler(temp=0.8, top_p=0.95)

        for mode in ("ngram", "spec", "hybrid"):
            rep = mlx_spec.SpecDecodeReport()
            out = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    [1, 2, 3, 4, 5, 1, 2, 3],
                    draft_model=draft if mode in ("spec", "hybrid") else None,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=4,
                    max_tokens=12,
                    sampler=sampler,
                    temp=0.8,
                    seed=123,
                    report=rep,
                )
            ]
            self.assertGreater(len(out), 0)
            self.assertLessEqual(len(out), 12)
            if mode == "spec":
                self.assertGreater(rep.draft_accepted, 0)

        # Verify new settings validate cleanly
        vals, errs = cfg.validate(
            {
                "mlx_spec_mode": "ngram",
                "mlx_num_draft_tokens": 5,
                "mlx_ngram_draft_tokens": 8,
                "mlx_continuous_batching": True,
            },
            partial=True,
        )
        self.assertEqual(errs, [])
        self.assertEqual(vals["mlx_spec_mode"], "ngram")
        self.assertEqual(vals["mlx_ngram_draft_tokens"], 8)
        self.assertTrue(vals["mlx_continuous_batching"])

    def test_zero_replay_metal_kernel_dk32_parity(self):
        # Verify the custom Metal kernel (Dk=32, Dv=32) matches plain Qwen3.5 decode with 0 replays
        mx.random.seed(77)
        target = qwen3_5.TextModel(
            qwen3_5.TextModelArgs(
                model_type="qwen3_5_text",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=96,
                rms_norm_eps=1e-6,
                linear_num_value_heads=4,
                linear_num_key_heads=2,
                linear_key_head_dim=32,
                linear_value_head_dim=32,
                linear_conv_kernel_dim=4,
                full_attention_interval=4,
                tie_word_embeddings=True,
            )
        )
        mx.eval(target.parameters())
        draft = _build_tiny_qwen3_5(seed=88)
        tok = _DummyTokenizer(eos_ids=(0,))
        prompt = [3, 4, 5, 6, 7, 8, 9, 10]
        ref, _ = _plain_greedy(target, prompt, max_tokens=16, eos_ids=(0,))

        rep = mlx_spec.SpecDecodeReport()
        got = [
            tid
            for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                target,
                tok,
                prompt,
                draft_model=draft,
                mode="spec",
                num_draft_tokens=4,
                max_tokens=16,
                temp=0.0,
                report=rep,
            )
        ]
        self.assertEqual(got, ref)
        self.assertEqual(rep.replays, 0)
        self.assertGreater(rep.zero_replay_commits, 0)

    def test_continuous_batch_runner_concurrent_parity(self):
        import concurrent.futures
        import threading

        for name, mdl in (("qwen3", _build_tiny_qwen3(seed=91)), ("qwen3_5", _build_tiny_qwen3_5(seed=92))):
            tok = _DummyTokenizer(eos_ids=(0,))
            eng_lock = threading.Lock()
            runner = mlx_batch.ContinuousBatchRunner(mdl, tok, eng_lock, completion_batch_size=8)
            self.addCleanup(runner.shutdown)

            prompts = [
                [1, 2, 3, 4, 5],
                [6, 7, 8, 9, 10, 11],
                [12, 13, 14, 15],
                [16, 17, 18, 19, 20, 21, 22],
            ]
            refs = [_plain_greedy(mdl, p, max_tokens=10, eos_ids=(0,))[0] for p in prompts]

            def _run_one(p):
                return [
                    tid
                    for _pc, tid, _fd, _info in runner.stream_request(p, max_tokens=10)
                    if tid is not None
                ]

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                gots = list(ex.map(_run_one, prompts))

            for idx, (got, ref) in enumerate(zip(gots, refs)):
                # Note: BatchGenerator stops before emitting EOS (0), whereas _plain_greedy appends EOS
                ref_no_eos = [t for t in ref if t != 0]
                self.assertEqual(got, ref_no_eos, msg=f"{name} batch req {idx} mismatch")
            self.assertGreaterEqual(runner.stats_dict()["peak_batch_size"], 2)


class _ForbiddenDraftModel:
    """Draft model stub that fails the test if ever invoked."""

    def __call__(self, *args, **kwargs):
        raise AssertionError("draft_model should have been skipped for large cold prefill")


class TestPrefillKeepaliveAndPersistence(unittest.TestCase):
    def test_recurrent_followup_rewinds_target_and_draft_only_for_matching_prefix(self):
        import collections
        import threading
        from mlx_lm.models import cache as cache_mod

        eng = serve_mlx.MLXEngine.__new__(serve_mlx.MLXEngine)
        eng.state_lock = threading.Lock()
        eng.sessions_map = collections.OrderedDict()
        eng.max_sessions = 2
        eng.max_kv_size = 0
        eng.kv_bits_raw = "none"
        eng.kv_group_size = 64
        eng._cache_mod = cache_mod
        eng.text_model = _build_tiny_qwen3_5(seed=160)
        eng.draft_model = _build_tiny_qwen3_5(seed=161)
        eng.text_tokenizer = _DummyTokenizer(eos_ids=())
        eng.is_vlm = False
        eng.spec_mode = "auto"
        eng.num_draft_tokens = 2
        eng.ngram_draft_tokens = 4

        def run_turn(prompt):
            _, sess, reused, tail = eng.prepare_session_cache(prompt, req_sid="followup")
            generated = [tok for _, tok, _, _ in eng.generate_stream(
                [], "", tail, [], sess, 6, 0.0, 1.0, 0, 0.0, 1.0
            )]
            eng.commit_session_cache(sess, prompt + generated)
            return reused, generated

        # The template drops the two final thinking tokens on the next turn.
        prefix = list(range(1, 33))
        self.assertEqual(run_turn(prefix + [71, 72])[0], 0)
        followup = prefix + [51, 52, 53, 54, 55, 56, 71, 72]
        reused, generated = run_turn(followup)
        self.assertGreater(reused, 0)
        self.assertLessEqual(reused, len(prefix))
        sess = eng.sessions_map["followup"]
        self.assertEqual(sess["_draft_tail_ids"], followup[reused:])
        reference, _ = _plain_greedy(eng.text_model, followup, 6, eos_ids=())
        self.assertEqual(generated, reference)
        # A four-token tail starts at the checkpoint. Every repeat must
        # preserve it for the next one, on both models.
        for _ in range(3):
            reused, generated = run_turn(followup)
            self.assertEqual(reused, len(followup) - 4)
            self.assertEqual(sess["_draft_tail_ids"], followup[-4:])
            self.assertEqual(generated, reference)
        edited = followup.copy()
        edited[5] = 83
        self.assertEqual(run_turn(edited)[0], 0)
        self.assertEqual(sess["_draft_tail_ids"], edited)

    def test_prefill_default_chunk_size_and_progress_callbacks(self):
        import inspect

        self.assertEqual(mlx_spec.DEFAULT_PREFILL_STEP_SIZE, 2048)
        self.assertEqual(
            inspect.signature(mlx_spec._prefill_chunks).parameters["step_size"].default,
            2048,
        )
        self.assertEqual(
            inspect.signature(mlx_spec.speculative_generate_tokens).parameters["prefill_step_size"].default,
            2048,
        )

        target = _build_tiny_qwen3_5(seed=131)
        tok = _DummyTokenizer(eos_ids=(0,))
        prompt = [((i % 20) + 1) for i in range(25)]
        ref, _ = _plain_greedy(target, prompt, max_tokens=8, eos_ids=(0,))

        events = []
        progress = []

        def on_prog(done, total):
            progress.append((done, total))

        def on_done():
            events.append("prefill_done")

        t_cache = make_prompt_cache(target)
        rep = mlx_spec.SpecDecodeReport()
        got = []
        for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
            target,
            tok,
            prompt,
            prompt_cache=t_cache,
            mode="ngram",
            prefill_step_size=8,
            on_prefill_progress=on_prog,
            on_prefill_done=on_done,
            max_tokens=8,
            temp=0.0,
            report=rep,
        ):
            if not got:
                events.append("first_token")
            got.append(tid)

        self.assertEqual(got, ref)
        self.assertEqual(progress, [(8, 24), (16, 24), (24, 24)])
        self.assertEqual(events, ["prefill_done", "first_token"])
        # Verify committed_gen_tokens matches actual cache offset
        cached_len = next(c.offset for c in t_cache if hasattr(c, "offset"))
        self.assertEqual(len(prompt) + len(rep.committed_gen_tokens), cached_len)

    def test_large_cold_prompt_skips_draft_and_falls_back_to_ngram(self):
        target = _build_tiny_qwen3_5(seed=141)
        tok = _DummyTokenizer(eos_ids=(0,))
        # Prompt of 24 tokens (> threshold 16) with repeating pattern so n-gram lookup triggers
        prompt = [2, 3, 4, 5, 6, 7, 8, 9] * 3
        ref, _ = _plain_greedy(target, prompt, max_tokens=10, eos_ids=(0,))

        for mode in ("auto", "spec"):
            rep = mlx_spec.SpecDecodeReport()
            t_cache = make_prompt_cache(target)
            d_cache = make_prompt_cache(_build_tiny_qwen3_5(seed=142))
            got = [
                tid
                for tid, _fd, _src in mlx_spec.speculative_generate_tokens(
                    target,
                    tok,
                    prompt,
                    prompt_cache=t_cache,
                    draft_model=_ForbiddenDraftModel(),
                    draft_cache=d_cache,
                    mode=mode,
                    num_draft_tokens=4,
                    ngram_draft_tokens=6,
                    draft_prefill_max_tokens=16,
                    prefill_step_size=8,
                    max_tokens=10,
                    temp=0.0,
                    report=rep,
                )
            ]
            self.assertEqual(got, ref, msg=f"mismatch in mode={mode}")
            self.assertTrue(rep.draft_skipped_large_prefill)
            self.assertEqual(rep.mode, "ngram")
            self.assertEqual(rep.draft_steps, 0)
            self.assertGreater(rep.ngram_hits, 0)
            # Draft cache was never prefilled
            d_offset = next(c.offset for c in d_cache if hasattr(c, "offset"))
            self.assertEqual(d_offset, 0)

    def _start_tiny_server(self):
        import collections
        import threading
        import time
        from mlx_lm.models import cache as cache_mod

        import responses_api as rapi

        target = _build_tiny_qwen3_5(seed=151)

        class _SimpleTok:
            # Random tiny models can emit token zero. Force a predictable
            # length stop so the disconnect and retry cases exercise all steps.
            eos_token_ids = set()
            eos_token_id = None

            def encode(self, s):
                return [((ord(ch) % 40) + 1) for ch in s] or [1, 2, 3]

            def decode(self, ids):
                return "".join(chr(65 + (int(i) % 26)) for i in ids)

        # Build a lightweight MLXEngine instance without downloading HF models
        eng = serve_mlx.MLXEngine.__new__(serve_mlx.MLXEngine)
        eng.values = {}
        eng.model_ref = "tiny-qwen35"
        eng.draft_ref = ""
        eng.ctx = 2048
        eng.spec_mode = "auto"
        eng.num_draft_tokens = 0
        eng.ngram_draft_tokens = 4
        eng.continuous_batching = False
        eng.kv_bits_raw = "none"
        eng.kv_group_size = 64
        eng.max_kv_size = 0
        eng.temp = 0.0
        eng.top_p = 1.0
        eng.top_k = 0
        eng.min_p = 0.0
        eng.repeat_penalty = 1.0
        eng.trust_remote_code = False
        eng.lock = threading.Lock()
        eng.state_lock = threading.Lock()
        eng._inflight = 0
        eng.started = time.time()
        eng.loaded_s = 0.01
        eng.active = None
        eng.history = collections.deque(maxlen=32)
        eng.totals = {
            "requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "completion_tokens": 0,
            "draft_proposed": 0, "draft_accepted": 0, "verify_passes": 0,
        }
        eng.sessions_map = collections.OrderedDict()
        eng.max_sessions = 4
        eng.current_sid = None
        eng.resp_store = rapi.Store()
        eng.resp_sessions = {}
        eng.config_obj = {}
        eng.resolved_ref = "tiny-qwen35"
        eng.parse_fmt = "qwen4"
        eng.is_vlm = False
        eng.model = target
        eng.text_model = target
        eng.tokenizer = _SimpleTok()
        eng.text_tokenizer = eng.tokenizer
        eng.processor = None
        eng.draft_model = None
        eng._mlx_lm = None
        eng._mlx_vlm = None
        eng._cache_mod = cache_mod
        eng.batch_runner = None

        defaults = {"max_tokens": 32, "allowed_hosts": "127.0.0.1,localhost"}
        srv = serve_mlx.Server(("127.0.0.1", 0), serve_mlx.make_handler(eng, 0, defaults))
        port = srv.server_address[1]
        # Re-bind handler with actual assigned port for Host guard
        srv.RequestHandlerClass = serve_mlx.make_handler(eng, port, defaults)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return eng, port

    def test_responses_reasoning_off_is_explicit_and_qwen_only(self):
        import json
        from urllib.request import Request, urlopen
        from unittest.mock import Mock

        eng, port = self._start_tiny_server()
        template = Mock(return_value="test prompt")
        eng.tokenizer.apply_chat_template = template
        for model_type, effort, expected in [
            ("qwen3_5", "none", False),
            ("qwen3_5", "low", None),
            ("qwen3_5", None, None),
            ("llama", "none", None),
        ]:
            with self.subTest(model=model_type, effort=effort):
                eng.config_obj = {"model_type": model_type}
                body = {"input": "Say OK", "max_output_tokens": 2, "store": False}
                if effort:
                    body["reasoning"] = {"effort": effort}
                req = Request(f"http://127.0.0.1:{port}/v1/responses",
                              data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=10) as response:
                    self.assertIn(json.load(response)["status"], ("completed", "incomplete"))
                self.assertIs(template.call_args.kwargs.get("enable_thinking"), expected)
                if effort == "low":
                    self.assertEqual(template.call_args.kwargs["reasoning_effort"], "low")

    def test_speculative_eos_is_counted_but_never_decoded(self):
        from unittest.mock import Mock, patch

        eng, _ = self._start_tiny_server()
        tok = eng.text_tokenizer
        tok.eos_token_ids = {90, 91}
        tok.decode = Mock(side_effect=lambda ids: "OK" if ids == [1] else "<|im_end|>")
        for buffered in (False, True):
            tok.detokenizer = Mock(last_segment="OK") if buffered else None
            if buffered:
                tok.detokenizer.finalize.side_effect = lambda: setattr(tok.detokenizer, "last_segment", "")
            with patch.object(mlx_spec, "speculative_generate_tokens",
                              return_value=[(1, False, "target"), (91, True, "draft")]):
                rows = list(eng.generate_stream([], "", [1, 2], [], None, 6, 0.0, 1.0, 0, 0.0, 1.0))
            self.assertEqual([(piece, token) for piece, token, *_ in rows], [("OK", 1), ("", 91)])
            if buffered:
                tok.detokenizer.add_token.assert_called_once_with(1)
        tok.decode.assert_called_once_with([1])

    def test_serve_mlx_keepalive_responses_error_and_early_kv_commit(self):
        import http.client
        import io
        import json
        import time
        from contextlib import redirect_stderr

        eng, port = self._start_tiny_server()
        target = eng.model

        orig_keepalive = serve_mlx.PREFILL_KEEPALIVE_S
        orig_gen = eng.generate_stream
        self.addCleanup(lambda: setattr(serve_mlx, "PREFILL_KEEPALIVE_S", orig_keepalive))

        # 1) SSE keepalive emitted during slow prefill on /v1/responses + early KV commit on disconnect
        serve_mlx.PREFILL_KEEPALIVE_S = 0.03
        prefill_seen = []

        def slow_gen_stream(*args, **kwargs):
            orig_cb = kwargs.get("on_prefill_progress")
            orig_done = kwargs.get("on_prefill_done")

            def slow_cb(done, total):
                time.sleep(0.05)
                if orig_cb:
                    orig_cb(done, total)

            def slow_done():
                time.sleep(0.05)
                if orig_done:
                    orig_done()
                prefill_seen.append(dict(eng.sessions_map[eng.current_sid]))

            kwargs["on_prefill_progress"] = slow_cb
            kwargs["on_prefill_done"] = slow_done
            yield from orig_gen(*args, **kwargs)

        eng.generate_stream = slow_gen_stream

        def assert_token_limit(raw_stream, limit):
            events = [json.loads(line[6:]) for line in raw_stream.splitlines() if line.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "response.incomplete")
            response = events[-1]["response"]
            self.assertEqual(response["incomplete_details"], {"reason": "max_output_tokens"})
            self.assertEqual(response["usage"]["output_tokens"], limit)

        prompt_text = "hello world repeated context " * 3
        req_body = json.dumps({
            "model": "mlx-local",
            "input": prompt_text,
            "stream": True,
            "max_output_tokens": 6,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        }).encode("utf-8")

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/responses", body=req_body, headers={"Content-Type": "application/json", "X-Session-Id": "sess-ka"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()

        self.assertEqual(resp.status, 200)
        self.assertIn(": keepalive\n\n", raw)
        self.assertIn("event: response.created", raw)
        assert_token_limit(raw, 6)
        # Early commit already saved prompt tokens into session before generation finished
        self.assertTrue(prefill_seen)
        self.assertGreater(prefill_seen[0]["n_tokens"], 20)

        # 2) Client disconnects right after prefill (before generation finishes):
        #    KV cache MUST remain persisted and reused on retry!
        eng.evict_sessions(sid="sess-ka")
        # Use KVCache model here so mid-generation disconnect after Token 1 can also trim back to prompt_ids[:-1]
        kv_target = _build_tiny_qwen3(seed=152)
        eng.model = kv_target
        eng.text_model = kv_target
        eng.generate_stream = orig_gen

        def disconnect_after_prefill(*args, **kwargs):
            # Let prefill run normally, then pause after first token so client can close socket
            first = True
            for item in orig_gen(*args, **kwargs):
                yield item
                if first:
                    first = False
                    time.sleep(0.15)

        eng.generate_stream = disconnect_after_prefill
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn2.request("POST", "/v1/responses", body=req_body, headers={"Content-Type": "application/json", "X-Session-Id": "sess-disc"})
        resp2 = conn2.getresponse()
        # Read first chunk (response.created/in_progress + first delta) then drop socket
        while line := resp2.readline():
            if line.startswith(b"event: response.output_text.delta"):
                break
        self.assertTrue(line)
        resp2.close()
        conn2.close()
        # Give server thread a brief moment to hit OSError and persist session
        deadline = time.time() + 3.0
        while time.time() < deadline:
            with eng.state_lock:
                s = eng.sessions_map.get("sess-disc")
                if eng.active is None and s and s.get("n_tokens", 0) > 0:
                    break
            time.sleep(0.02)

        s_disc = eng.sessions_map.get("sess-disc")
        self.assertIsNotNone(s_disc)
        self.assertGreater(s_disc["n_tokens"], 20)

        # Now retry the exact same prompt on sess-disc -> must reuse the prefilled KV cache!
        eng.generate_stream = orig_gen
        conn3 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn3.request("POST", "/v1/responses", body=req_body, headers={"Content-Type": "application/json", "X-Session-Id": "sess-disc"})
        resp3 = conn3.getresponse()
        raw3 = resp3.read().decode("utf-8")
        conn3.close()
        self.assertEqual(resp3.status, 200)
        assert_token_limit(raw3, 6)
        self.assertGreater(eng.history[-1]["reused_tokens"], 20)

        # 2b) Qwen3.5 ArraysCache: client disconnects mid-prefill via keepalive -> partial cache reused with 0 drop!
        eng.model = target
        eng.text_model = target
        eng.evict_sessions(sid="sess-disc")
        serve_mlx.PREFILL_KEEPALIVE_S = 0.02

        def abort_mid_prefill(*args, **kwargs):
            # Slow down prefill chunks so client closes socket after response.created and keepalive detects it
            orig_cb = kwargs.get("on_prefill_progress")
            def slow_cb(done, total):
                time.sleep(0.06)
                if orig_cb:
                    orig_cb(done, total)
            kwargs["on_prefill_progress"] = slow_cb
            # Force tiny chunks on a longer prompt so multiple chunks run
            orig_spec = mlx_spec.speculative_generate_tokens
            def small_step_spec(*s_args, **s_kwargs):
                s_kwargs["prefill_step_size"] = 8
                return orig_spec(*s_args, **s_kwargs)
            mlx_spec.speculative_generate_tokens = small_step_spec
            try:
                yield from orig_gen(*args, **kwargs)
            finally:
                mlx_spec.speculative_generate_tokens = orig_spec

        eng.generate_stream = abort_mid_prefill
        long_req_body = json.dumps({
            "model": "mlx-local",
            "input": "hello world repeated context " * 8,
            "stream": True,
            "max_output_tokens": 4,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        }).encode("utf-8")
        conn2b = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn2b.request("POST", "/v1/responses", body=long_req_body, headers={"Content-Type": "application/json", "X-Session-Id": "sess-gdn"})
        resp2b = conn2b.getresponse()
        _ = resp2b.read1(512)
        resp2b.close()
        conn2b.close()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            with eng.state_lock:
                s = eng.sessions_map.get("sess-gdn")
                if eng.active is None and s and s.get("n_tokens", 0) > 0:
                    break
            time.sleep(0.02)

        s_gdn = eng.sessions_map.get("sess-gdn")
        self.assertIsNotNone(s_gdn)
        self.assertGreater(s_gdn["n_tokens"], 0)
        saved_gdn_n = s_gdn["n_tokens"]

        # Retry exact same prompt on Qwen3.5 ArraysCache -> zero-drop reuse of saved prefill!
        eng.generate_stream = orig_gen
        conn3b = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn3b.request("POST", "/v1/responses", body=long_req_body, headers={"Content-Type": "application/json", "X-Session-Id": "sess-gdn"})
        resp3b = conn3b.getresponse()
        raw3b = resp3b.read().decode("utf-8")
        conn3b.close()
        self.assertEqual(resp3b.status, 200)
        assert_token_limit(raw3b, 4)
        self.assertGreaterEqual(eng.history[-1]["reused_tokens"], min(saved_gdn_n, len(eng.tokenizer.encode("user: " + "hello world repeated context " * 8 + "\nassistant:")) - 1))

        # 3) Stream exception on /v1/responses logs traceback to stderr & emits Responses `event: error`
        def boom_stream(*args, **kwargs):
            raise RuntimeError("simulated metal oom")
            yield  # pragma: no cover

        eng.generate_stream = boom_stream
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            conn4 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn4.request("POST", "/v1/responses", body=req_body, headers={"Content-Type": "application/json"})
            resp4 = conn4.getresponse()
            raw4 = resp4.read().decode("utf-8")
            conn4.close()

        self.assertEqual(resp4.status, 200)
        self.assertIn("event: error\n", raw4)
        self.assertIn("simulated metal oom", raw4)
        self.assertNotIn("[DONE]", raw4)
        self.assertIn("RuntimeError: simulated metal oom", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
