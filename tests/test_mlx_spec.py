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


if __name__ == "__main__":
    unittest.main(verbosity=2)
