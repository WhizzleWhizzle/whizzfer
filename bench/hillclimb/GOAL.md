# Goal: make modelator the fastest Qwen4-35B-A3B engine for this PC, by far

Hill-climb modelator's decode speed until it is in a different league from Basalt and everything else on this exact
hardware: RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM, Core i5-13500, Windows 11. You have full freedom to research
the latest work (papers, repos, vendor docs), try lateral and unconventional ideas, and rebuild any part of the engine.
Measure everything; keep only what wins.

**The second GPU is the edge.** Basalt is a single-GPU engine; its own two-GPU runs are slower than its single-card
ones. We have a 5070 Ti (896 GB/s) plus a 3070 (448 GB/s): 1.34 TB/s of memory bandwidth and two sets of SMs, against
0.9 TB/s for a lone 5070 Ti. Today the 3070 is mostly extra memory that the 5070 Ti waits on (about 1 ms per token for
its 15 layers of experts). Turn it into speed: both cards working at the same time, every token.

## Where we start (2026-12-08, greedy, every result token-identical to plain decoding)

| | plain | prose | conv | code |
|---|---:|---:|---:|---:|
| modelator now (build_hc, new MTP head, up to 3 drafts) | 170 | 222 | ~257 | 308 |
| Basalt, best single RTX 5070 Ti community run | ? | 275 | 373 | - |
| Basalt, single RTX 5060 Ti 16 GB | ? | 169 | 197 | - |

All figures are tok/s. Basalt's prose and conv are sampled at temperature 0.6. Its struct fixture (repetitive JSON) is
reported but is not a target.

## Targets

Each tier is measured greedy and sampled at temperature 0.6.

| Tier | prose | conv | code | plain |
|---|---:|---:|---:|---:|
| 1. Beat: above Basalt's best single 5070 Ti | > 275 | > 373 | - | - |
| 2. Clear lead: about 1.5x Basalt | >= 410 | >= 560 | >= 600 | >= 250 |
| 3. Different league: about 2x Basalt, what a second GPU should buy | >= 550 | >= 750 | >= 800 | >= 300 |

All figures are tok/s. Plain >= 300 tok/s (3.3 ms/token) is out of reach of a lone 5070 Ti's bandwidth for this model;
it needs both cards reading weights at once. Tier 3 is the real goal; tiers 1 and 2 are checkpoints.

**No regressions:** prompt reading (prefill) speed, long-context decode (8K and 32K prompts), memory fit, the server
(OpenAI API, streaming, multi-turn prefix reuse, UI) and output quality.

The primary metric is the geometric mean of prose, conv and code tok/s at the server's default settings. Track two
more numbers on every run: the time per token the 5070 Ti spends waiting on the 3070, and the share of each card's
bandwidth in use.

## Rules that do not bend

- **Exactness.** Greedy output must stay token-identical to the current engine at the same GPU split. Drafting must
  stay lossless (greedy: same tokens; sampling: exactly the model's distribution). Run `--spec-test`, `--moe-test` and
  `--selftest` after every kernel change. An idea that changes the numbers (new quantization, approximations) is
  allowed only with a quality gate: top-1 agreement and KL against the NumPy reference (`ref_impl/qwen4_ref.py`) no
  worse than today's UD-IQ4_XS engine. Record that baseline first.
- **Sampling is part of the goal.** Implement temperature / top_p / top_k / seed in the engine and the server, with
  exact speculative sampling, and report sampled (T=0.6) numbers next to greedy ones.
- **GPU etiquette.** Other GPU jobs on the machine have priority. Run every benchmark through a queue that waits for
  idle GPUs and stops a run when another GPU job appears; never use a GPU another job is on.
- **Git.** Work on a branch named `hillclimb`. Commit every kept improvement locally with its numbers in the message.
  Never push, publish or open a PR without asking.
- **Ask first** before downloading anything (models, drafters, datasets), installing tools, deleting data, or using
  more than 100 GB of disk. Pre-approved: the DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0, 790 MB).
- **Licenses.** Third-party code only under compatible licenses, recorded in THIRD_PARTY_NOTICES.md.

## How to climb

1. Profile before optimizing: graph-mode micro-benchmarks (`--bench-kernels`, cold variants), the per-kernel profile,
   and a bandwidth floor for every part. Know the ceiling before investing in an idea.
2. One change at a time, A/B against the current best in the same session (env switches where possible, like
   `MODELATOR_PDL` / `MODELATOR_HCPF`). Keep a change only if it beats noise (about 0.5%) and passes every check.
3. Log every experiment in `bench/hillclimb/LOG.md`: idea, source, change, numbers, kept or reverted, and why. Failed
   ideas are results too.
4. After every few kept changes, run the full regression: all fixtures, long context, prefill, the server end to end.
5. Report briefly at each milestone, when an idea changes the plan, or when blocked. Otherwise keep going.

## Ideas to start from (not a limit)

- **Two cards at once.** Measure the real PCIe links first (the 3070 may sit on a chipset x4 slot) and the cross-card
  latency. Then make both GPUs read weights in parallel for every token: split each layer's experts (and dense
  weights) across both cards instead of whole layers, overlap the 3070's share with the 5070 Ti's, cut the 15 serial
  round trips per token. Run the drafter on the 3070 while the 5070 Ti verifies, and pipeline the next draft during
  the current check. Place hot experts by measured routing statistics.
- **Kill per-kernel overhead.** About 800 kernel launches per token, mostly latency-bound. Extend programmatic
  dependent launch + weight prefetch to every per-layer kernel; fuse small ops; try a persistent megakernel for the
  whole step.
- **Cheaper multi-token checking passes.** Each extra verified token costs about 1.4 ms. Load weight tiles once per pass
  for all tokens (mixing, projections, experts), use tensor cores for 4+ tokens, try FP4 tensor cores on Blackwell.
- **Better drafting.** DFlash2 block drafter (7 proposals per pass), tree drafting/verification, n-gram and suffix
  drafting for code edits, hybrid drafters chosen per position.
- **The CPU too.** 20 threads and 64 GB of RAM: n-gram drafting, routing statistics, preparing inputs ahead.
- **Fewer bytes per token.** The LM head alone is 417 MB (0.52 ms/token). Try exact two-stage argmax (cheap pass plus an
  exact recheck with error bounds), and smaller dense weights behind the quality gate.
- **Fewer host round trips.** Several draft/verify passes per graph launch with device-side loops (conditional or while
  nodes).

## Pointers

Fixtures and reports: `bench/basalt/` (`make_fixtures.py`, `report.py`, `*.queue`). Build: `build.bat` with `OUTDIR`,
`VCVARS`, `CUDA_PATH`. Model files: `MODELATOR_MODEL` (new MTP head: a copy of shard 1 patched with Unsloth's `MTP/graft_mtp.py`) and
`MODELATOR_NGRAM`. History and earlier results: `docs/RESULTS.md`.
