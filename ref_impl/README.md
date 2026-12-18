# ref_impl: reference implementation and comparison scripts

These scripts check modelator against an independent implementation. None of them are needed to run the engine.
They read the model files named in `modelator.json` (or `MODELATOR_MODEL` / `MODELATOR_NGRAM`), run on the CPU,
and need `pip install -r requirements-dev.txt` (numpy, gguf, requests; the Mistral 5 reference also uses
mistral_common, ml_dtypes, numba and threadpoolctl).

## The references

| Script | What it is |
|---|---|
| `qwen4_ref.py` | NumPy fp32 forward pass of the whole model (llama.cpp's `qwen4exp` graph), dense attention. The correctness oracle: logits for every position, plus intermediate tensors for layer-by-layer comparison. Slow (minutes for a few hundred tokens). |
| `mtp_ref.py` | NumPy reference of the MTP draft head (`blk.40`) on a fixed conversation; saves its results with `--out mtp_ref.npz`. |
| `mistral5_ref.py` | Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, text only), written from Mistral's vLLM code. Reads the consolidated safetensors from `--model-dir` or `MODELATOR_M5_DIR`; tokenizes and builds chat prompts with `mistral_common` (`--chat`, `--effort low/high/max`). Prompt perplexity (`--ppl`), greedy generation (`--gen`), teacher-forced MTP drafts (`--mtp`), split-prefill check, `--dump`. Applies the model's MXFP8 / MXFP4 / fp8-cache rounding by default (`--no-quant` turns it off). |
| `mistral5_fast.py` | numba kernels for `mistral5_ref.py` (weights decoded on the fly; the NumPy path stays as the oracle behind `--no-fast`). `python mistral5_fast.py MODEL_DIR` tests them against NumPy. |

### Mistral 5 reference: speed and how far to trust it

On the i5-13500 with 64 GB (no GPU), with the weights in the OS file cache from earlier runs: prefill 3 s for a
22-token chat prompt, 12 s for 128 tokens, 23 s for 256; decode 0.40-0.45 s/token, of which about half is routed
experts. Reads from a cold cache come on top (not measured).
The plain NumPy path takes about 2 s/token. The 48 GB of experts do not all fit in RAM beside everything else; they
are read with parallel file reads, a 3.3 MB block per expert, and the OS file cache keeps what fits. About 6 GB of
dense weights are read into RAM at start. The first run writes the fp8 codes of the MXFP8 weights to
`MODEL_DIR/ref_cache` (1.3 GB) or `MODELATOR_M5_CACHE`.

With quantization off, the fast path matches the NumPy path to 1e-6 to 1e-5 (relative; checked at 22 and 200
tokens, both kernel paths, every argmax equal), and prefilling in two parts
matches one part to the same level. With quantization on (the default), results depend on float32 summation
order: MXFP8 rounding turns a 1e-6 difference into a whole fp8 step, and router near-ties then pick different
experts (1-10 of 220 choices per layer). Hidden states can differ by a few percent and perplexity by about 0.5%
between equivalent runs, such as a different prefill split. So compare an engine against `--no-quant` for exact
checks, and against the quantized default only statistically (perplexity, top-1 agreement).

Checked on the real weights: perplexity 1.20 on the MIT license text (top-1 97%) and 10.4 on the first 256 tokens of
the repository README (top-1 54%; 10.5 with `--no-quant`, 10.4 with `--bf16`); greedy chat replies end in
`[/THINK]answer</s>` (at `--effort low` the thinking is telegraphic, "I need respond to user simple question", which
is the model's style there: the answer itself and plain-text continuations are fluent); the MTP head's first draft
agrees with the model's own next token 61% of the time.

A separate line-by-line review against Mistral's source found no semantic differences. It could not check what
happens inside kernels the repository only calls: the input quantizer of vLLM's generic MXFP8 linears (assumed to use
the same E8M0 rule as the fused norm), whether the expert kernel re-quantizes the intermediate to MXFP8 before `w2`
(assumed, as the method's name says), and kernel-internal rounding in attention, the indexer and GDP.

Never executed yet: the indexer (sparse attention only starts past 2048 tokens), MTP drafts 2 and 3 (`--mtp` scores
draft 1), and the vision encoder (not implemented). `--dump` saves tokens, final hidden states and logits only.

## Comparing modelator with them

| Script | Input from modelator | Compares |
|---|---|---|
| `compare.py ref.npz logits.bin [layers.bin POS]` | `modelator.exe --logits-out logits.bin` (and `--dump-layers POS layers.bin`) | logits per position (KL, top-1) and the residual after every layer |
| `debug_layer.py LAYER POS taps.bin TOKENS` | `--dump-layers POS ... --debug-layer LAYER taps.bin` | one layer's intermediate values |
| `check_moe.py LAYER taps.bin` | `--debug-layer LAYER taps.bin` | the MoE block recomputed in NumPy from the engine's own inputs |
| `mtp_export.py mtp_ref.npz OUT.txt` | — | writes `mtp_ref.py`'s results as the token file for `modelator.exe --mtp-check` (shipped as `server/test_data/mtp_ref_ids.txt`) |
| `mtp_conf.py mtp_ref.npz` | — | how well the draft head's confidence predicts a correct draft (chose the confidence thresholds) |
| `mtp_vocab.py mtp_ref.npz` | — | draft agreement when drafts score only the first N token ids (chose `draft_vocab`) |

## Comparing with llama.cpp (needs a running `llama-server` with the same GGUF)

| Script | Compares |
|---|---|
| `llama_oracle.py URL out.json` | collects llama.cpp's rendered chat prompts, token ids and a long greedy continuation (checks tokenization and the chat template) |
| `vs_llama.py ref.npz logits.bin URL` | next-token distributions of the NumPy reference, modelator and llama.cpp |
| `cmp_forced.py llama_forced.json logits.bin LABEL` | top-20 KL and top-1 agreement on teacher-forced positions after a long prompt (`modelator.exe --chunk-upto N --logits-out`) |
| `cmp_long.py N final.bin gen.txt` | a long-prompt run (`--dump-final`, `--gen`) against `llama_long.json` |

Results of these comparisons are in [../docs/RESULTS.md](../docs/RESULTS.md#correctness).
