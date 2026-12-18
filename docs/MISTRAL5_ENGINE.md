# Mistral 5 Nano engine: design (phase 2)

Target: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on the same PC as the Qwen engine, one model loaded at a time.
Bar to beat, llama.cpp (PR 35025 branch, this PC, 2026-12-18): **27 tok/s** prose decode (23-27 across settings),
**~890 tok/s** prompt at 4K tokens with `-ub 2048` (375 with defaults). Its GPUs sit at ~10% load: ~36 GB of experts stay
in RAM and its CPU computes them. Filling the VRAM (`-fitt 256`, 14.5 + 6.9 GB) did not decode faster (24-25 tok/s).

No engine can avoid the RAM part: 46 GB of experts do not fit in 24 GB of VRAM, so about two thirds stay in RAM and
either the CPU computes them or PCIe carries them to a GPU. That CPU/PCIe expert path is the critical path of the
design below, so it is benchmarked on its own first (gate, below) before any engine code.

## Measured limits that shape the design

| | |
|---|---|
| Dense weights read per token (BF16 as in the GGUF) | 6.5 GB + 1.5 GB LM head |
| ...after repacking the fp8-exact tensors to fp8 + e8m0 scales | ~5.3 GB + 1.5 GB |
| Routed experts | 28 layers x 512 x 3.34 MB = 45.7 GB; 10 per token per layer = 33 MB |
| RAM read (CPU, numba kernel) | ~86 GB/s |
| 5070 Ti from pinned RAM: copy / zero-copy | 47 / 13 GB/s |
| 3070 from pinned RAM: copy / zero-copy | 6.4 / 6.3 GB/s (PCIe x4) |
| Pinned + mapped host memory Windows allows | at least 34 GB |

## Weights

Read from the original consolidated safetensors (the reference's source and names; the GGUF reorders the GDP
tensors). On load:
- tensors whose source had `qscale_weight` (MQA wq/wk/wv/wo, indexer wq_b, shared experts, dense FFNs, MTP linear)
  are stored in the GGUF as BF16 already rounded to the fp8 grid: repack to e4m3 codes + one E8M0 scale per 32, and
  fail the load if dequantizing does not give the BF16 back bit for bit;
- GDP projections, MoE latent up/down, LM head stay BF16 (they are BF16 in the checkpoint); router F32;
- experts: GGML MXFP4 blocks (17 B per 32) -> one contiguous block per expert in the kernels' layout.

## Placement (dev0 = 5070 Ti 16 GB, dev1 = 3070 8 GB)

- dev0: all dense weights + LM head (~6.8 GB), state, KV, buffers (~0.5 GB), routed experts of ~5 layers (~8 GB).
- dev1: routed experts of ~4 layers (~6.4 GB); activations in/out through mapped host slots (Qwen engine's
  XchSlot pattern: sequence numbers in mapped memory, spinning kernels, no host round trip).
- RAM (pinned, mapped): the other ~19 expert layers (~30 GB) and the embedding table (one row per token).

## Decode step

Per block the shortcut MoE reads the streams *before* the mixer, so its routed experts can run while dev0 runs the
mixer and the shared expert:
1. dev0: stream read + norm -> mixer input; shortcut read + norm -> latent down 3072->768 -> MXFP8, router top-10.
2. post (latent, route) to the experts' owner: dev0 kernel, dev1 slot, or the CPU workers' slot.
3. dev0: mixer (GDP or MQA), write; ffn read + norm; shared expert.
4. wait for the routed sum (768) -> routed norm -> up 768->3072, + shared, write.

RAM experts: a pool of CPU worker threads (AVX2, P+E cores) spinning on the slot, MXFP4 x MXFP8 dot products via
nibble shuffles, clamped relu2, requantize, second matmul, weighted sum. 33 MB per layer at 60-80 GB/s = 0.4-0.55 ms,
the critical path (the overlap window per block is the mixer + shared expert, ~0.2-0.3 ms).
Later: split each RAM layer between the CPU and the 5070 Ti streaming some of the 10 experts over PCIe (both read RAM,
~86 GB/s shared), cutting it to ~0.3 ms; cross-layer expert prediction for prefetch.

Estimate: dev0 reads ~6.8 GB of dense weights per token, ~8.5 ms at ~800 GB/s (to be re-measured warm; the quick
hostbw run showed an implausible 76 GB/s), i.e. ~0.2 ms of GPU work per block. Per token ~= 19 x t + 5 ms, t = time per
RAM-expert block = max(GPU block work, expert hand-off + expert compute). t = 0.5 ms -> 14.5 ms (69 tok/s);
t = 0.7 ms -> ~55 tok/s (2x the bar); t = 1.7 ms -> 27 tok/s (a tie: stop). CUDA graph for the whole step as in the
Qwen engine.

## Gate benchmark (before any engine code)

Standalone, real expert blocks pinned in RAM, 10 random experts of one layer per iteration:
- CPU: threaded AVX2 MXFP4 x MXFP8 kernel (up, clamped relu2, requantize, down, weighted sum) including the spin-wait
  hand-off from a GPU kernel and back; report ms per layer end to end.
- GPU: copy 10 scattered 3.34 MB blocks to the 5070 Ti and run the expert matvecs, including the route round trip.
- CPU and GPU together (split of the 10 experts), since both read the same RAM.
Go if the best t <= 0.7 ms.

## Measured 2026-12-18 (gate and probes, before engine code)

**Gate (scratchpad gate.cu / gate2.cu, 8.6 GB pool of real-size MXFP4 experts in pinned RAM, AVX2 kernel):** 10 experts
of one layer (up, clamped relu2, MXFP8 requantize, down, weighted sum) take 0.61 ms on 14 threads (6 P-cores without
their hyperthreads + 8 E-cores; 55 GB/s); 20 threads 0.77-1.49 ms, 8 threads 0.86 ms. GPU -> CPU -> GPU hand-off through
mapped memory adds ~3 us when the GPU side is a CUDA graph (1.8 ms per hand-off without a graph; host-issued copies
next to spinning kernels hung under WDDM). Gate passed (<= 0.7 ms).

**Zero-copy (zc.cu):** a kernel reading pinned RAM directly reaches ~30 GB/s on the 5070 Ti (grid 2-4 blocks x 10
experts, 128-256 threads, 2-16 coalesced 16-byte loads in flight per thread); more blocks are *slower* (13-14 GB/s
at 16-64 blocks per expert, the figure measured first). The 3070 stays at 6.3 GB/s (PCIe x4). Write-combined host
memory: no difference.

**Activation sparsity (reference, 96 README tokens):** the routed experts' intermediate (input of w2, after clamped
relu2 + MXFP8) is **89.6% exact zeros** (per-row 5th/50th/95th percentile 79/91/97%); shared experts 52%, dense FFNs
71%. Stored column-major (per input column the 768 outputs' nibbles, scales per 32-column block), w2 then needs only
the nonzero columns: an expert costs w1 1.67 MB + ~0.26 MB of w2 instead of 3.34 MB. Exact (the skipped terms are
zero products); only the fp32 summation order changes.

**Routing locality (same run, 28 layers x 96 tokens):** 223 distinct experts per layer on average (134-367).
Consecutive tokens share 34% of their experts. LRU per layer, install every miss: 48 slots 63% hit, 64 68%, 84 72%,
128 77% (65-104 installs per token). Admit on the second miss: 59-66% hit, half the installs. Top-k frequency set from
the first 48 tokens: 42% (64), 55% (128) on the next 48. One short homogeneous text: to be re-measured on a long mixed
trace before choosing a cache.

**Dense floor:** bytes read per token on dev0 after repacking: GDP projections 3.95 GB (BF16), LM head 1.61 GB, shared
experts 0.73 GB (fp8), router + latent 0.35 GB, dense FFNs 0.31 GB, MQA 0.22 GB, rest 0.03 GB = **7.19 GB = 8.5 ms at
845 GB/s**, i.e. <= 117 tok/s with no expert cost at all. Levers: sparse w2 of the shared experts / dense FFNs (~0.3 GB),
a third of the LM head on dev1 (-0.64 ms), and MTP drafts verified two at a time (dense weights read once per step).

**Exactness protocol:** (a) engine switch with activation quantization off vs the reference with fp8-rounded weights
and unquantized activations, per block, tight; (b) quantizer kernels bit-exact on dumped inputs; (c) quantization on,
teacher-forced with the reference's routes injected; (d) end to end: divergence no larger than between the reference's
own two code paths. Experts are summed in a fixed id order wherever they run.

## Engine status (src/m5, build_m5.bat, 2026-12-18)

First full decode (one token per step, CUDA graph, experts: 4 MoE layers on the 5070 Ti, 4 on the 3070, 20 on 14 CPU
threads with the sparse-w2 kernel): **41 tok/s** (llama.cpp 27). Dense floor (routed experts skipped): 101 tok/s.

Exactness (202 README tokens, teacher-forced logits):
- activation quantization off (engine `--no-quant` vs reference `--weights-only-quant`): top-1 202/202, KL < 1e-5;
- per block, quantization on, the reference run on the engine's block inputs (24 positions x 40 blocks): median relative
  error 6e-8, max 1.1e-3 (single fp8 rounding steps), routes identical in 672/672 MoE layers;
- end to end, quantization on: engine vs reference KL 0.0096 (median 0.0058), top-1 192/202. The reference against
  itself (numba vs NumPy path, both quantized): KL 0.0087 (median 0.0061), top-1 191/202. Same level: MXFP8 rounding
  turns float32 summation-order noise into fp8 steps, in any implementation. For scale: quantized vs unquantized
  reference KL 0.0087; llama.cpp (no activation quantization) vs the unquantized reference KL 0.0148.

## Current architecture & final measurements (2026-12-18)

The phase 2/3 engine (`src/m5/`, built via `build_m5.bat` into `build_m5\m5.exe`) supersedes the initial whole-layer
placement above with a hot-expert split, lossless 12.25-bit BF16 weights, confidence-gated multi-draft MTP decode, and a
3-way hybrid GPU 0 + GPU 1 + CPU batched prompt processor.

### Weight layout & placement
- **Lossless 12.25-bit BF16 (`k_c12_encode` / `k_gemv_c12`):** all 133 BF16 GEMV matrices (GDP projections, router+latent,
  latent up, indexer `wk`, LM head, MTP draft head) are compressed on load into 8-bit sign+mantissa, 4-bit exponent
  offsets per 32-element group, 1-byte base exponent, and an escape table for wide-range groups (`6.13 -> 4.72 GB`),
  verified bit-for-bit against BF16 GEMVs at startup.
- **Hot-expert up-part split (`data/m5_hot_counts.bin`):** instead of placing whole MoE layers on GPUs, only the `up`
  part (`w1 + s1`, 1.67 MB) of the hottest 8,306 experts is kept in VRAM — **4,031 on the 5070 Ti** (6.7 GB, 43.7% of
  picks) and **4,275 on the 3070** (7.1 GB, 46.3% of picks), covering **90.0%** of calibration picks. Every expert's
  transposed `down` part (`w2t + s2t`, ~13-17% nonzero columns read per token) and the 6,030 cold `up` parts reside in
  pinned RAM.
- **MTP draft layer:** loaded with its 512 experts on the 5070 Ti plus a 32,768-token draft head
  (`data/m5_draft_vocab.bin`).

### Decode path (`NT = 1..4` CUDA graphs + 14-thread AVX-VNNI CPU)
- **Dual-GPU step graphs (`g0n[1..4]`, `g1n[1..4]` + `g_mtp_chain`):** both GPUs launch exact `NT`-sized graphs per step
  with no host round trips between layers. `k_gemv_fp8<NT>` chunks `K` in blocks of `<= 4096` (keeping shared memory
  `<= 64 KB` for `NT = 1..4`), and `k_gemv_c12<NT>` retains 4x unrolling for `NT < 4`.
- **Lean `k_hot_up` + warp-level zero-block skip:** computes GPU-resident up projections + clamped squared ReLU + MXFP8
  and skips all-zero 32-row blocks at warp granularity (`__ballot_sync`) while preserving 128B PCIe write-combining.
- **CPU sparse expert engine (`m5_cpu.cpp`):** 14 pinned threads (6 P-cores + 8 E-cores) execute cold experts first
  (exact integer AVX-VNNI `up4_vnni` / `up4_vnni_batch`), then GPU-0 hot experts, then GPU-1 hot experts, sorted by
  descending token reuse (LPT). Shared experts across `NT = 2..4` tokens run `down_block_multi` to read each nonzero
  `w2t` column and `s2t` scale once from DDR5 with 2-block pipelined prefetching. In `EX_HOT` mode, `phase_b_fused`
  accumulates the weighted sum in ascending expert order directly into `slot->out[t]` (10x less phase-B and PCIe read
  traffic, consumed by `k_slot_wait` on GPU 0).
- **Confidence-gated multi-draft MTP (`--max-drafts 3 --draft-thresh 0.88 --draft-joint 0.76 --draft1-thresh 0.30`):**
  the main pass yields draft 1 and its softmax probability (`k_argmax`); low-confidence drafts (`p1 < 0.30`) are
  skipped to avoid paying `NT = 2` DDR5 bandwidth when unlikely to accept, while high-confidence states chain 1-2 extra
  drafts via `g_mtp_chain` (~0.4 ms) gated on joint probability `p_joint >= 0.76`. A 3-slot GDP rollback shadow buffer
  (`Ssh`, `convsh`) guarantees bit-identical state restoration on any rejection.

### Batched prompt path (3-way hybrid GPU 0 + GPU 1 + CPU, `m5_prefill.cuh`)
- **Coalesced BF16 Tensor Core dense GEMMs (`k_gemm_tc<WT>`):** `128x128x32` WMMA tile (512 threads, `__launch_bounds__(512, 1)`,
  0 bytes stack spill) decoding 12.25-bit BF16 and MXFP8 weights on the fly with coalesced warp loads.
- **Flash-MQA & parallel GDP:** BF16 Tensor Core `k_pf_mqa_attn` (2 tokens/block, fused MXFP8 output) and a bit-identical
  3-stage parallel GDP (`k_pf_gdp_prep`, `k_pf_gdp_conv_upd`, 4-way `k_pf_gdp_scan`, `k_pf_gdp_norm`).
- **32- and 64-pick BF16 Tensor Core MXFP4 expert GEMMs (`k_pf_up_tc`/`tc64`, `k_pf_down_tc`/`tc64`):** active-only
  expert streaming through a packed `RC = 6` VRAM ring (`6 x 26.7 MB = 160 MB`) with balanced Hot0/Cold chunks and Hot1
  scheduled last.
- **Lossless 4.8x GPU-1 sparse activation staging:** GPU 1 packs only nonzero BF16 MXFP8 activations into GPU-1 VRAM
  (`k_pf_pack_sparse`), bursts them over PCIe x4 via 4-block `uint4` `k_pf_push_sparse`, signals GPU 0 via cross-device
  `cudaStreamWaitEvent` (zero host sync), and GPU 0 stages & unpacks in VRAM (`k_pf_stage_sparse` + `k_pf_unpack_sparse`).
- **3-way hybrid CPU prefill offload (`--pf-cpu-mb 360`):** concurrently with GPU 0 (`sD + sE + sC`) and GPU 1 (`s1`),
  the 14 AVX-VNNI CPU threads compute the lowest-pick cold experts (`cnt <= 32`, up to 360 MB/layer RAM-read budget)
  using `up4_vnni_batch` + sparse `w2t`, eliminating their 3.34 MB/expert H2D copies and scattering outputs back via
  `k_pf_scatter_z`.

### Measured performance & precision (2026-12-18, final binary, unprofiled)

| Workload | `m5` (3-draft MTP) | `m5` (`--no-draft`) | `llama.cpp` (PR 35025, `-ub 2048`) | Speedup vs `llama.cpp` |
|---|---:|---:|---:|---:|
| Decode: `chat_explain` (256 tok) | **131.7-134.4 tok/s** | 96.0 tok/s | 25.4-27.6 tok/s | ~4.9x |
| Decode: `chat_code` (256 tok) | **130.3-131.3 tok/s** | 90.5 tok/s | 25.4-27.6 tok/s | ~4.9x |
| Decode: `chat_story` (256 tok) | **110.4-116.0 tok/s** | 92.6 tok/s | 25.4-27.6 tok/s | ~4.3x |
| Decode: `chat_math` (173 tok) | **136.5-137.0 tok/s** | 91.2 tok/s | 25.4-27.6 tok/s | ~5.1x |
| **Decode: 4-chat warm average** | **128.6 tok/s** | **92.6 tok/s** | **~27 tok/s** | **4.8x** |
| Prompt: `long600` (559 tok, warm) | **1,101 tok/s** (0.51 s) | 1,101 tok/s | 426-458 tok/s | **2.4-2.6x** |
| Prompt: `long2000` (2,000 tok, warm) | **2,456 tok/s** (0.81 s) | 2,456 tok/s | 946 tok/s | **2.60x** |

**Verification (final binary):**
- **MTP bit-identity:** FNV-1a checksums over all 262,144 float32 logits match **100% bit-for-bit across all 1,010
  generated positions** of the four chat prompts (3-draft MTP vs `--no-draft`).
- **Reference exactness (`tok200.txt`, `--batch-first 100`, positions 100..201 vs `ref_impl/mistral5_ref.py`):**
  - Recipe quantization on: KL mean **0.00830** (median 0.00612, top-1 94/102) — matching reference-vs-reference
    (0.0087) and tighter than `llama.cpp` (0.015).
  - Recipe quantization off (`--no-quant`): **102/102 top-1 agreement**, KL mean/median/max **0.00000**, median
    `max|dlogit| = 0.000`.
- **2,000-token hybrid CPU offload (`--pf-cpu-mb 360` vs `0`):** identical greedy continuation (`4830 16527 1732 2250`).

## Code

`src/m5/` (`m5_engine.cu`, `m5_kernels.cuh`, `m5_prefill.cuh`, `m5_cpu.cpp`, `m5_cpu.h`, `m5_load.cpp`, `m5_load.h`,
`m5_main.cpp`), built by `build_m5.bat` into `build_m5\m5.exe`. Integration with `server/serve.py` and the web UI (plus
the sparse DSA indexer for contexts > 2,048 tokens) remains future work.
