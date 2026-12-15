# Hill-climb log

Goal and rules: [GOAL.md](GOAL.md). Target: tier 3 (prose >= 550, conv >= 750, code >= 800, plain >= 300 tok/s).
Every experiment gets an entry: idea, source, change, numbers, kept or reverted, and why.

## Hardware facts (measured)

- RTX 5070 Ti: PCIe 5.0 x16 (gen drops to 1 at idle). RTX 3070: PCIe 4.0 **x4** (card supports x16), so about
  7 GB/s each way to the host and to the 5070 Ti (no peer-to-peer on Windows WDDM; host-staged).

## Experiments

### 0. Starting point (2026-12-08)

- Stream mixing with prefetched weight tiles + programmatic dependent launch (build_hc): plain 6.15 -> 5.87 ms/token
  (162.6 -> 170.3 tok/s), conf up to 3: prose 218.2 -> 222.0, code 304.0 -> 308.0. Bit-identical. Kept.
- Dec 7 MTP head (Unsloth graft of Qwen's "1207" update): code 257 -> 309, conv 235 -> 257, prose 214 -> 218 (best
  settings, old build). Kept (model file: shard 1 patched with the new head).

### 1. Measurements before choosing a lever (2026-12-08)

**Cross-card round trip** (`xbench.cu`: one kernel on each card ping-ponging through mapped pinned host memory with
acquire/release flags, as the engine's exchange does; 20000 round trips, median of 2 runs):

| payload (to 3070 / back) | round trip |
|---|---:|
| 0 B / 0 B | 6.6 us |
| 2.5 KB / 8 KB (one token's MoE input / output) | 10.3 us (10.6 with 64 ns spin sleep) |
| 10 KB / 32 KB (4 tokens) | 20.9 us |

The link itself costs about 15 x 10 us = 0.15 ms per token for the 15 offloaded layers; the 5070 Ti's ~1 ms wait is
the 3070's expert reading, not the link. The 3070 cannot hold more experts (6.09 of 6.95 GiB used at split 25).

**Byte floors** (`floors.py`, Dec 7 head file, split 25; 800 GB/s achievable on the 5070 Ti, 400 on the 3070):

| part | MB per token |
|---|---:|
| attention / GDN projections | 1110 |
| LM head (Q6_K) | 417 |
| stream mixing (hc) | 321 |
| shared experts | 134 |
| router (F32) | 84 |
| PLE | 42 |
| routed experts, 5070 Ti (layers 0-24) | 341 |
| routed experts, 3070 (layers 25-39) | 204 |

- One token: 5070 Ti 2454 MB = 3.07 ms, 3070 204 MB = 0.51 ms. Cards one after the other (today's dependency chain):
  3.58 ms = **279 tok/s floor** at full achievable bandwidth. Plain >= 300 (3.33 ms) needs the cards to read at the
  same time or fewer bytes. Today: 5.87 ms (61% of the floor rate).
- MTP draft row: ~58 MB of the head + the LM head over the draft vocab (151643 rows: 255 MB). The LM head is ~80% of a
  draft row; a draft needs no exactness, so a small compressed draft-only head is free accuracy-wise.
- Multi-token passes, unique routed experts per layer (route dumps) and the serial floor:

| w tokens | prose experts/layer | prose floor | conv floor | struct floor |
|---:|---:|---:|---:|---:|
| 1 | 8.0 | 3.58 ms | 3.58 ms | 3.58 ms |
| 2 | 12.0 | 4.05 ms | 4.15 ms | 4.23 ms |
| 4 | 18.4 | 4.79 ms | 5.07 ms | 5.24 ms |
| 8 | 27.9 | 5.89 ms | 6.50 ms | 6.71 ms |

  An extra verified token costs **0.3-0.4 ms of bytes**; today it costs **1.43 ms**. A 4-token pass could cost 4.8 ms
  (836 tok/s at full acceptance) against ~12 ms today. The verify slope is overhead and compute, not memory: the
  biggest lever for prose/conv/code.
- Ceiling arithmetic for tier 3 at today's acceptance (prose 2.24 tokens/pass, code 3.6-4.9): prose 550 needs
  ~4.1 ms passes, under the 3-4 token floor (4.4-4.8 ms). So prose 550 also needs more tokens per pass (a better
  drafter) and/or both cards reading at once. Code 800 at 4.95 tokens/pass needs 6.2 ms passes (w=8 floor ~6 ms).

### 2. Verify-pass profile (2026-12-08)

Graph event nodes between the verify pass's parts (`--profile`, build_prof; absolute times are inflated by the event
nodes, the differences between token counts are what counts). Going from 2 to 8 tokens a pass adds ~1.38 ms per token:
3070 experts (moe_remote, per-token kernels re-reading repeated experts) 0.48, 5070 Ti experts (moe_local) 0.26, stream
mixing (hc_mix) 0.24, gated DeltaNet ~0.17, MTP cache rows ~0.05, LM head ~0.035. Draft rows cost a fixed ~0.5 ms each
(the LM head over the draft vocabulary ~80% of it).

### 3. Four changes, A/B in one session (build_x2, env switches, 2026-12-08)

Same build, each change switched on in turn (A all off = build_hc arithmetic); second of two repeats (the first one of
each run is 1-3% slower: graph capture and warm-up). Every run gave the same tokens as its plain reference.

| config | plain | prose (conf, up to 3) | code | conv | prose, 7 drafts fixed |
|---|---:|---:|---:|---:|---:|
| A all off | 170.3 | 224.9 | 308.4 | 260.5 | 129.9 |
| B + router weights in BF16 | 171.0 | 222.6 | 308.9 | 261.3 | 131.0 |
| C + one weight read per pass in verify mixing (hcpfv) | | 224.9 | 309.2 | 262.2 | 130.0 |
| D + 3070-only expert dedup (`--dedup3`) | | **228.5** | **314.0** | **265.7** | **136.1** |
| E + Q4_0 draft head | | 228.4 | 314.5 | | |

- **Router in BF16** (`MODELATOR_ROUTER16`): the router's F32 weights (`ffn_gate_inp`, `ffn_gate_inp_shexp`) are exactly
  BF16 values (every low 16 bits zero, checked at load), so storing them as BF16 is lossless: 84 -> 42 MB a token.
  +0.4% plain, within noise on the drafting runs. Gate passed (build_r16: same hashes, same selftest errors). Kept
  (it can only help: fewer bytes, same numbers).
- **hcpfv** (k_hc_down_pfv / k_hc_up2_pfv: the verify pass's stream mixing reads each weight tile once for all its
  tokens): no measurable gain (+0.1-1%, -0.7% at 8 tokens). The profile's 0.24 ms/token for mixing was mostly the event
  nodes' own cost. Kept on (bit-identical, not slower), but it is not a lever.
- **Dedup on the 3070 only** (`--dedup3`, new): the 3070's verify passes read each expert's gate/up once for all tokens
  routed to it (`gu_d`), then the per-token down kernel; the 5070 Ti keeps its per-token kernels (its 48 MB L2 serves
  the repeats; dedup there was slower). Same arithmetic as the per-token kernels (gate/up output is byte-identical,
  down unchanged): same tokens. +1.3-1.6% with up to 3 drafts, +4.7% at 8 tokens a pass. Kept.
- **Q4_0 draft head**: no change because it never ran: the copy was made in load_mtp, before the LM head was uploaded
  (`output.type` still 0). Fixed (made once every buffer exists, if 640 MiB stay free); measured again below.

### 4. Sampling (2026-12-08)

Temperature / top_p / top_k / seed in the engine (`set_sampling`, CLI `--temp --top-p --top-k --seed`), the C API
(`mdl_sample_set`, API 6) and the server (request fields; defaults from settings `temperature` 0 = greedy, `top_p`,
`top_k`). Design (src/kernels_sample.cuh):

- **Gumbel-max with counter-based noise.** The token at absolute position p is the argmax over the kept set S of
  (l_v - max)/T + G(seed, p, v), G = -log(-log u), u from splitmix64(seed, p, v). Given the prefix, G(seed, p, .) is
  fresh noise, so each token is an exact sample of softmax(l/T) over S; because the noise depends only on (seed,
  position, token), a verify row samples exactly the token a plain step would. Drafting is therefore lossless in the
  strongest sense: the same seed gives the same text with and without drafts (checked: `--spec-test` with sampling,
  and every sampled drafting run against the sampled plain run of the same seed).
- **Coupled drafting.** The MTP draft rows sample with the same noise, so a draft head close to the model drafts the
  token the model will sample (standard speculative sampling accepts with probability min(1, p/q); the shared noise
  does at least as well and needs no residual distribution).
- **S** (HF / vLLM order): temperature, top_k, then top_p (smallest top set with mass >= top_p). Two kernels per batch
  of rows: one pass over the vocabulary (fixed-point tempered masses summed with integer atomics, deterministic;
  compaction of the tokens within 24 of the max in l/T, the only ones the noise's range lets win), then one block per
  row: radix selection (8 rounds of 8 bits over unique 64-bit keys) of the top_k and top_p cuts and the Gumbel argmax.
  The draft rows' confidence becomes the sampled draft's probability in its kept set.
- Check `--samp-test N`: N samples per setting of a real position's distribution (6 settings, by seed and by position)
  against the exact distribution computed on the host in double (chi-square z, tokens outside S).

Results (build_s1 = build_x2 + sampling, queue `runs/samp1.queue`):

- `--samp-test 20000` at a prose and a code position: all 12 settings pass on both (|z| <= 1.26, no token outside S;
  kept sets from 2 tokens at T 0.6 to 220102 at T 2 / top_p 0.99).
- `--spec-test 200` with sampling: prose (3 drafts, T 0.6 / top_p 0.95 / top_k 20, seed 7), code (confidence, T 1,
  seed 11), conv (confidence, T 0.6 / top_p 0.9, seed 3): every verify row's logits equal the plain steps' (max |diff|
  0) and all 200 tokens equal the plain sampled run.
- Sampled drafting run (prose, seed 1) gives the same ids as the sampled plain run of seed 1 (and not the greedy ids).
- Speeds, T 0.6 / top_p 0.95 / top_k 20 (greedy in brackets, same build, second of 2 repeats where repeated): plain
  prose 170.1 (169.3), prose up to 3 drafts 213.0 (223.1), code 302.5 (~309), conv 251.0 (~261). Sampling costs
  nothing on plain steps; with drafts it costs 3-5%: same tokens a pass on prose (2.24) but more draft rows (2.53 vs
  2.27), because a sampled draft's confidence is its probability in the small kept set (the thresholds were tuned
  for greedy).

### 5. DFlash2 drafter: what it needs (2026-12-08, not started)

From the model card / config and z-lab's reference code (MIT): 5 layers (2048 wide, 16 q / 2 kv heads), context = the
target's hidden states at layers 19, 23, 27, 31, 35 for every committed token (concat, fc 10240 -> 2048, RMSNorm),
injected as extra K/V in every layer; a block of 8 (anchor + 7 masks) attends bidirectionally; token-dependent causal
convs around attention and MLP (DFlash2); the target's LM head over the 7 positions, top-16 candidates each, then a
sequential selector with two 248320 x 256 codebooks (254 MB). Reported acceptance length (block 8, greedy): HumanEval
4.93, MBPP 4.82, GSM8K 5.80, MT-Bench 3.01 (T=1: 4.52, 4.52, 5.54, 2.79).
Today an 8-token verify pass costs ~15.5 ms, so 4.9 tokens a pass would give ~290 tok/s on code, below today's 314:
DFlash2 pays only after the verify slope comes down (at 0.6 ms per extra token: ~10 ms passes, ~440 tok/s on code).

### 6. Where the time goes after dedup3 (2026-12-08, build_x2, queue `runs/prof2.queue`)

**Kernel micro-benchmarks** (`--bench-kernels`, layer 0; COLD = cycling through every layer's weights, so DRAM-bound;
each time includes the gap to the next launch in the graph):

| kernel | MB | cold us | GB/s |
|---|---:|---:|---:|
| gdn_in (Q5_K, 12352 rows) | 17.4 | 29.1 | 598 |
| ssm_out (Q8R) | 8.9 | 15.0 | 595 |
| moe gate/up (8+1 experts) | 11.1 | 16.0 | 697 |
| moe down (8+1) | 5.8 | 9.6 | 606 |
| hc_down (unprefetched kernel) | 2.3 | 7.1 | 320 |
| hc_up2 (unprefetched kernel) | 1.7 | 6.3 | 273 |
| router | 2.1 | 4.9 | 430 |
| LM head (Q6_K, 417 MB) | 417 | 515 | 810 |

Only the 417 MB LM head reaches the card's ~810 GB/s; every other kernel loses ~4-8 us to the DRAM ramp-up and tail
(gdn_in from the L2 still takes 20 us: it is also near its compute limit). Summing the layers' kernels gives ~5.0 ms,
plus ~0.6 ms of waiting for the 3070 on its 15 layers: the plain step's 5.84 ms. So the plain-step levers are the
kernel boundaries (overlap the next kernel's weight reads with the current one's tail) and the 3070 wait (read the
next layer's weights into the L2 meanwhile).

**Verify passes**, 4 vs 8 tokens (fixed 3 / 7 drafts, `--dedup3 --profile`; event nodes inflate the parts, the
differences are what counts): 12.74 vs 19.12 ms a pass, of which drafts 1.46 vs 3.41 (0.49 ms a draft row). Per extra
verified token: stream mixing **0.245 ms** (81 mixes: ~3 us per mix per token, although the mixing math is tiny: the
verify kernels walk the tokens one at a time with a block sync each), 3070 experts **0.26** (near its byte floor with
dedup3), 5070 Ti experts **0.24** (about twice the unique-expert bytes: at 8 tokens a layer's per-token gate/up reads
are 81 MB, more than the 48 MB L2, so repeats miss), gdn_in + gdn_out 0.12 (the int8 math per token), gdn_core 0.06,
MTP cache rows 0.05, PLE 0.03, LM head 0.04. Total ~1.1 ms a token excluding drafts, against ~0.3-0.47 of bytes.

### 7. Can tier 3 be reached? Byte floors with both cards reading at once (2026-12-08)

`floors.py` (split 25, 800 GB/s on the 5070 Ti, 400 on the 3070) also gives the floor when the two cards read at the
same time (the main card fetching the next layer's weights while the 3070 works: what the L2 prefetch of section 8
starts to do), and route dumps give the unique experts of w-token passes:

| w tokens a pass | prose serial / overlapped | conv serial / overlapped | struct (code-like) overlapped |
|---:|---:|---:|---:|
| 1 | 3.58 / 3.07 ms | 3.58 / 3.07 ms | 3.07 ms |
| 2 | 4.05 / 3.29 | 4.15 / 3.32 | 3.37 |
| 3 | 4.44 / 3.46 | 4.63 / 3.54 | 3.62 |
| 4 | 4.79 / 3.63 | 5.07 / 3.73 | 3.84 |
| 8 | 5.89 / 4.15 | 6.51 / 4.37 | 4.51 |

A pass also computes its drafts: an MTP draft row reads 58 MB of the head + 175 MB of the Q4_0 draft head = 0.29 ms
at the floor; a DFlash2 pass (5 layers + the LM head over 7 positions) at least ~0.4 ms. So r tok/s at w tokens a pass
needs tau >= r * (F(w) + D) accepted tokens a pass, F the overlapped floor:

- **conv >= 750**: w=2 needs tau 2.71 (> 2, impossible), w=3 3.09 (> 3, impossible), w=4 3.45, w=5 3.80, w=8 4.80
  (MTP rows) or 3.58 (one DFlash2 pass). Measured MTP acceptance on conv is 0.756 a draft (tau 2.65 at 3.18 tokens a
  pass; ~2.76 expected at w=4); DFlash2's model card reports tau 3.01 at 8 (MT-Bench, greedy; 2.79 at T=1). **No
  available drafter reaches conv 750 even at the byte floor with both cards fully overlapped**: it needs ~0.9 accepted
  per draft (MTP) or ~20% more than DFlash2's reported acceptance. Larger trees do not help an MoE: unique experts
  (bytes) grow with every verified token (27.9 experts a layer at w=8 vs 8 at w=1).
- prose >= 550: MTP (0.596 a draft, tau 2.24) needs ~2.2 at w=3 = the floor itself; DFlash2 (~2.9 sampled) needs 2.5 at
  w=8: reachable only at >= ~90% of the overlapped floor. code >= 800: MTP 3.45 at ~3.7 tokens a pass needs ~4.0 ms
  passes; DFlash2 (4.9) ~5.6 ms. plain >= 300: 3.33 ms vs the 3.07 ms overlapped floor (92%).
- Today (x5): plain 5.62 ms (55% of the overlapped floor rate), prose passes ~9.4 ms.

So tier 3 as written is out of reach under the current rules (same quantization, available drafters), because of conv;
its other targets need ~90% of a floor that assumes both cards always busy and every kernel at full bandwidth.

**Revised in section 15:** the acceptance used here is the confidence gate's average; with a perfect draft-length rule,
conv at the floor is 826 tok/s, so conv 750 is not ruled out, only very hard.

### 8. Prefetch, token order, GDN v2, draft head, draft vocabulary (build_x5, env switches, queue `runs/ab_x5.queue`)

All runs `--dedup3`, second of two repeats, cumulative switches; every run gave the same tokens as its plain
reference (greedy and sampled).

| config | plain | prose (conf, up to 3) | code | conv | prose, 7 drafts fixed |
|---|---:|---:|---:|---:|---:|
| A all off (= build_x2 + dedup3) | 170.3 | 227.6 | 314.1 | 265.8 | 136.4 |
| B + GDN v2 (verify) | | 232.2 | 315.3 | 266.7 | 137.2 |
| C + Q4_0 draft head (never made: see below) | | 229.0 | 315.3 | 266.2 | 137.2 |
| D + token-fastest expert blocks | | 230.7 | 318.2 | 268.2 | 141.5 |
| E + L2 prefetch 24 MB during the 3070 wait | **178.0** | **239.1** | **324.4** | **274.0** | 141.8 |
| F prefetch 32 MB | 181.0 | 237.6 | | | 142.4 |
| G prefetch 16 MB | 175.3 | 234.2 | | | 141.9 |
| H = E, draft vocabulary 65536 | | **242.2** | **336.1** | **281.6** | |
| S = E sampled (T 0.6 / top_p 0.95 / top_k 20, seed 1) | 177.4 | 221.9 | 317.4 | 261.9 | |

- **L2 prefetch** (`MODELATOR_PF_MB`, k_l2_touch): while the 5070 Ti waits for the 3070's experts of a layer, it reads
  the next layer's weights (hc, attention / GDN projections, router, shared expert, in kernel order; the output head
  after the last layer) up to 24 MB into its 48 MB L2. Loads only, the values are discarded: same arithmetic. Plain
  +4.5%, prose +3.6%, code / conv +2%. 16 MB is less, 32 MB the same within noise: 24 kept. This is the first piece
  of "both cards reading at once".
- **Token-fastest block order** (`MODELATOR_TOKFAST`): in multi-token expert kernels the blocks of one weight tile
  for all tokens run next to each other, so a tile is read from DRAM once and its repeats hit the L2. +0.9% code,
  +3.1% at 8 tokens a pass. Kept.
- **GDN v2**: +2.0% prose, +0.4% code (noise). Kept (bit-identical).
- **Q4_0 draft head**: never made at the automatic split (175 MiB free on the 5070 Ti, it needs its size + 640 MiB), so
  C is a repeat of B: the run-to-run noise is ~1.4% on prose, < 0.3% elsewhere. With the draft vocabulary cut (below)
  it would save only ~0.04 ms a row; left as is (it switches on when memory allows).
- **Draft vocabulary 65536** (drafts only score the first 65536 ids): a draft row reads 110 MB of the head instead of
  255 MB; slightly fewer accepted tokens (2.21 vs 2.24 prose, 3.40 vs 3.45 code) but +1.3% prose, +3.6% code, +2.8%
  conv. Swept further in section 11.
- Sampled drafting is 7% slower than greedy on prose (221.9 vs 239.1) at the same tokens a pass: more draft rows
  (section 4). Section 11 changes the sampled draft-length rule.

### 9. Verify mixing loads, GEMV programmatic launch + row prefetch, draft count (build_x6, queue `runs/ab_x6.queue`)

Checks first: `--spec-test 200` (prose 7 fixed drafts, code by confidence, conv sampled) all max |diff| 0. Same
session, `--dedup3`, second of two repeats; same tokens everywhere.

| config | plain | prose (conf, up to 3) | code | conv | prose, 7 drafts fixed |
|---|---:|---:|---:|---:|---:|
| X build_x5, all on (reference) | 178.4 | 235.3 | 324.5 | 274.0 | 142.5 |
| Y build_x6, GPDL off (= verify mixing change only) | 177.2 | 236.4 | 324.8 | 274.4 | 144.2 |
| Z build_x6, all on | 168.2 | 229.5 | 311.6 | 263.9 | 135.4 |
| Z, up to 2 drafts (the server's default preset) | | 227.3 | 287.2 | 250.9 | |
| Z, up to 4 drafts | | 224.4 | 317.3 | 263.0 | |

- **Verify mixing** (k_hc_down_pfv / k_hc_up2_pfv: every token's reduction first, one block sync, then every token's
  quantization; unrolled token loops): +1.2% at 8 tokens a pass, noise elsewhere. Kept (bit-identical).
- **GPDL** (k_gemvq / k_gemvq_v / router launched programmatically, each block prefetching its weight rows into the L2
  before waiting for the previous kernel): **-3 to -6% everywhere.** The early-launched blocks hold SM slots and their
  prefetches compete with the running kernel's reads. Reverted.
- **Draft count** at the server's settings (geometric mean of prose, code, conv, run Z): up to 2 drafts 253.9, up to 3
  266.2, up to 4 265.6. The server default moves from 2 to 3 drafts (+4.8% on the primary metric).

### 10. Tracking the two cards; the second card's layer as one kernel (build_x7, queue `runs/ab_x7.queue`)

**Tracking** (GOAL: on every run). The CLI now prints after each generation, e.g. plain prose:

    two GPUs: main waits 0.199 ms/token on the second (3.5% of the time), second busy 0.748 ms/token;
    experts/layer/pass 8.00; weight reads main 435 GB/s (48% of 896), second 36 GB/s (8% of 448)

The wait is the time the 5070 Ti's exchange kernels spin on the 3070's reply (`%globaltimer` around the spin, summed
on the device); "second busy" is the 3070's time from receiving a layer's input to raising its reply flag; the
3070's routed experts are counted (distinct per layer and pass) after each reply; the weight-read rates divide the
bytes each card's passes read (dense + routed experts + draft rows; the 5070 Ti's experts per layer assumed equal
to the 3070's mean) by the wall time. Counters are fire-and-forget atomics after the reply flag: same speed, same
tokens. At x7 (GPDL off, 24 MB prefetch), second of two repeats:

| run | 5070 Ti waits | share of time | 3070 busy | experts / layer / pass | 5070 Ti reads | 3070 reads |
|---|---:|---:|---:|---:|---:|---:|
| plain prose / code | 0.20 ms/token | 3.5% | 0.75 ms | 8.0 | 435 GB/s (48%) | 36 GB/s (8%) |
| prose, up to 3 drafts | 0.36 | 8.5% | 0.61 | 15.2 | 366 (41%) | 41 (9%) |
| code, up to 3 drafts | 0.34 | 11.0% | 0.50 | 20.6 | 364 (41%) | 50 (11%) |
| conv, up to 3 drafts | 0.36 | 10.0% | 0.57 | 17.7 | 370 (41%) | 47 (10%) |
| prose sampled, up to 3 drafts | 0.39 | 8.7% | 0.64 | 16.1 | 357 (40%) | 41 (9%) |
| plain, 8K prompt | 0.27 | 4.4% | 0.82 | 7.9 | 393 (44%) | 33 (7%) |

The L2 prefetch hides most of the 3070's 0.75 ms a token in plain decoding (the 5070 Ti spins 0.2 ms of it); in
verify passes the 3070 needs ~90 us a layer and the 5070 Ti spins 9-11% of the time (section 12 tries a larger
prefetch there). While busy the 3070 reads ~270 GB/s (60% of 448).

**k_remote1** (`MODELATOR_FUSE1`): the 3070's whole decode layer (receive, gate/up, grid barrier, down, reply) as one
kernel instead of four. Exact (`--spec-test`: plain steps through k_remote1 vs verify rows through the old kernels,
max |diff| 0), but slower: plain prose 175.3 vs 177.1, code 175.3 vs 176.5; the 3070's busy time rises from 0.75 to
0.80-0.84 ms a token (128 resident blocks read less in parallel than the separate kernels' 256 down blocks).
Removed.

Long context (HEAD's build_hc vs x7, same ids): 8K prompt, prefill 2206 vs 2320 tok/s (the first with a build running
on the CPU), decode 156.5 vs 160.2 tok/s; 31K prompt, prefill 2175 vs 2176 tok/s (its decode is re-measured in section
12: the prompt ends where the model stops, so `--stop-eos` ended it at once).

### 11. Sampled draft length; draft vocabulary sweep (build_x8, queue `runs/ab_x8.queue`)

Checks: sampled `--spec-test 200` on conv (3 drafts by confidence, seed 5) and code (2 drafts, seed 9): max |diff| 0.
Every sampled drafting run gave the sampled plain run's ids (seed 1: prose 5ab3b74e, code bdf26a11, conv bc56b967).

**Sampled draft length** (T 0.6 / top_p 0.95 / top_k 20, up to 3 drafts, draft vocabulary 151643):

| draft confidence | prose | code | conv |
|---|---:|---:|---:|
| sampled token's probability in its kept set (first rule) | 223.0 (2.24 a pass, 2.53 rows) | 318.6 (3.42) | 263.0 (2.62) |
| draft head's top probability at T 1 (as greedy) | 228.2 (2.20, 2.27 rows) | 318.6 (3.38) | 260.4 (2.51) |

+2.3% prose, -1.0% conv: +0.4% on the geometric mean, inside the noise. The kept set's probabilities overstate how
often a draft survives (more rows), T 1 understates it at T 0.6 (conv stops too early). Section 13 tries the top
probability at the sampling temperature.

**Draft vocabulary** (greedy, up to 3 drafts by confidence):

| first ids drafted | prose | code | conv | tokens a pass (prose / code / conv) |
|---:|---:|---:|---:|---|
| 32768 | 232.7 | 335.8 | 276.7 | 2.08 / 3.31 / 2.51 |
| 49152 | 236.3 | 336.7 | 276.3 | 2.13 / 3.38 / 2.54 |
| 65536 | **243.0** | **337.4** | 281.8 | 2.21 / 3.40 / 2.61 |
| 98304 | 242.7 | 334.5 | **282.0** | 2.24 / 3.45 / 2.65 |
| 151643 (server default; section 8 run E) | 239.1 | 324.4 | 274.0 | 2.24 / 3.45 / 2.65 |

98304 loses no accepted tokens on these fixtures and is +2.5% on their geometric mean. **The server default stays
151643**: the ids are in BPE merge order and other scripts sit high (a Chinese chat prompt: 45% of its tokens below
65536, 64% below 98304, 85% below 151643), so a smaller cut would make drafting much worse there. For English-only
use, `draft_vocab` 98304 is the faster setting (documented in the setting's help).

### 12. Prefetch size in verify passes; long context (build_x10, queue `runs/ab_x10.queue`)

Verify passes keep the 5070 Ti waiting ~9-11% of the time (section 10): the 3070 needs ~90 us a layer for 3 tokens,
the 24 MB prefetch covers ~30 us. `MODELATOR_PF_MB_V` sets the verify-pass prefetch separately (draft vocabulary
65536 here, up to 3 drafts by confidence, `--dedup3`; same tokens everywhere):

| verify prefetch | prose | code | conv | 5070 Ti waits (prose / code / conv) |
|---:|---:|---:|---:|---|
| 24 MB | 246.6 | 336.9 | 282.1 | 9.1% / 11.4% / 10.4% |
| 32 MB | 245.9 | 339.9 | 285.4 | 7.2% / 9.9% / 8.8% |
| 40 MB | 245.6 | 339.5 | 285.2 | 6.0% / 8.8% / 7.5% |
| 48 MB (the whole next layer) | **248.5** | **340.2** | 284.7 | 6.0% / 8.6% / 7.3% |

+0.9% on the geometric mean at 48 MB: default 48 for verify passes (decode steps keep 24: section 8).

**Long context** (HEAD's build_hc vs x10, no `--stop-eos`, same ids): 8K prompt decode 156.7 vs 162.2 tok/s (+3.5%),
prefill 2341 tok/s; 31K prompt decode 153.9 vs 159.8 (+3.9%), with up to 3 drafts 241.2 vs 264.5 (+9.7%; x10 with
`--dedup3` and draft vocabulary 65536), prefill 2171-2183 vs 2197-2211 tok/s. No regression.

### 13. Sampled draft confidence, three rules (build_x12, queue `runs/ab_x12.queue`)

T 0.6 / top_p 0.95 / top_k 20, seed 1, up to 3 drafts by confidence, draft vocabulary 65536, `--dedup3`; checks
(`--moe-test`, greedy and sampled `--spec-test`) passed, every run gave the sampled plain ids.

| draft confidence (MODELATOR_SAMP_CONF) | prose | code | conv | geometric mean |
|---|---:|---:|---:|---:|
| 0 sampled token's probability in its kept set (first rule) | 229.2 (2.19 a pass) | 330.9 (3.39) | 272.6 (2.59) | 1.000 |
| 1 draft head's top probability at T 1 | 234.4 (2.16) | 329.4 (3.33) | 270.9 (2.50) | 1.004 |
| 2 top probability at the sampling temperature | 225.5 (2.19) | 329.0 (3.40) | 271.0 (2.63) | 0.991 |

Rule 1 is +0.4% again (as in section 11): prose up, conv down, inside the noise; rule 2 drafts more rows and is
slower. Kept the first rule; the switch is removed.

### 14. Gate of the kept set (build_x13, 2026-12-08)

build_x13 = HEAD + router weights in BF16, Q4_0 draft-head kernel (used when memory allows), dedup3, GDN v2, verify
mixing loads, token-fastest expert blocks, L2 prefetch while waiting for the 3070 (24 MB in decode steps, 48 MB in
verify passes), sampling (section 4), the two-card tracking (section 10). `gate.ps1 -Build build_x13 -Extra --dedup3`:
**PASS** (moe-test, three spec-tests max |diff| 0, samp-test, selftest errors as the reference, plain hashes as the
reference, every drafting run = its plain run greedy and sampled, server end to end).

| fixture | plain | up to 3 drafts | plain T 0.6 | up to 3 drafts T 0.6 | start (GOAL, build_hc) |
|---|---:|---:|---:|---:|---:|
| prose | 177.7 | **238.4** (9.39 ms a pass) | 177.2 | **228.3** | 222 |
| code | 178.0 | **327.3** (10.53 ms) | 177.6 | **321.4** | 308 |
| conv | 177.6 | **277.5** (9.55 ms) | 176.7 | **265.1** | ~257 |

Plain 170 -> 177.7 (+4.5%); geometric mean of prose / code / conv 259.9 -> 278.6 (+7.2%). Server at its defaults
(now dedup3 and up to 3 drafts; bench.py medians, gate vs build_hc's gate): prose 212.0 -> 230.3 (+8.6%), code 272.8
-> 304.3 (+11.6%), decode test 295.1 -> 357.6 (+21%), 16K-prompt prefill 2338 -> 2309 tok/s (prompt length differs
between runs; the 31K CLI prefill is unchanged, section 12). Tier 1 (prose > 275, conv > 373) is not met yet:
prose 238 greedy / 228 sampled, conv 278 / 265.

### 15. How far could a perfect draft-length rule go? (build_x14, queue `runs/hist_x14.queue`, 2026-12-08)

Section 7 used the measured acceptance per draft, which is an average under today's confidence gate, not a ceiling.
build_x14 adds a host-only count of each pass's accepted run (`MODELATOR_SPEC_HIST=1` prints `spec_hist NT a0..a7`;
same tokens, `--spec-test` max |diff| 0). With a fixed 7 drafts every pass verifies 8 tokens, so the run a (0..7) the
MTP chain gets right is known for every pass. A rule that drafts exactly a tokens commits the same a + 1 tokens (the
drafts are a chain: their acceptance does not depend on how many follow) at the floor cost F(a + 1) + a * 0.29 ms
(`gate_bound.py`; F = the overlapped floor of `floors.py` at split 25, now for every w from 1 to 8 in
`runs/floors_split25.txt`; the engine's auto split is 27, so these floors are slightly optimistic):

| fixture | accepted run 0 / 1 / 2 / 3 / 4 / 5 / 6 / 7 (share of passes) | tokens a pass at 7 drafts | perfect rule at the floor | free drafts |
|---|---|---:|---:|---:|
| prose greedy | .29 .32 .19 .11 .05 .01 .02 .01 | 2.47 | **654** | 736 |
| code greedy | .06 .09 .12 .11 .10 .09 .08 .35 | 5.44 | **1019** | 1342 |
| conv greedy | .22 .21 .16 .09 .08 .08 .04 .12 | 3.60 | **826** | 998 |
| prose T 0.6 | .30 .31 .18 .10 .05 .04 .02 .00 | 2.47 | 654 | 738 |
| code T 0.6 | .07 .11 .11 .11 .12 .08 .08 .33 | 5.28 | 1004 | 1313 |
| conv T 0.6 | .23 .20 .19 .12 .08 .05 .05 .08 | 3.35 | **789** | 940 |

So with a perfect rule the tier-3 targets need 84% (prose 550), 78% (code 800) and 91-95% (conv 750, greedy /
sampled) of the overlapped byte floor: not ruled out, but conv needs near-floor passes and a near-oracle draft length.
Today's rule (up to 3 drafts by confidence) on conv: 1200 tokens in 453 passes (by tokens verified: 1 x 1, 143 x 2,
82 x 3, 227 x 4; 2.25 draft rows a pass) would take 1.91 s at the floor = **628 tok/s**; measured 272.6, i.e. **43% of
the floor**. The gap is the passes' own efficiency (kernel boundaries, the 3070 wait, per-token verify work), not the
drafter: that is where the next work goes.

### 16. Look-ahead L2 prefetch by the copy engine (builds x15-x18, queues `runs/ab_x15` .. `ab_x17b`)

Section 15 says the passes, not the drafter, are the gap: in plain decoding the 5070 Ti reads 437 GB/s (49% of 896)
while waiting on the 3070 only 3.5% of the time, so most of the loss is inside its own chain of ~11 dependent
kernels a layer, each of which starts with an empty memory pipe (section 6: 4-8 us of ramp-up and tail per kernel).
`k_l2_bulk`: one warp queues `cp.async.bulk.prefetch.L2` (the copy engine, sm_90+) for a list of byte ranges; it is
forked onto a side stream inside the step graph (event record / wait, joined before the argmax), so the weights of
the next heavy kernel stream into the L2 while the kernels before it run. Fork points per layer: A at the layer's
start (GDN / attention input projection), B after the input projection (output projection, MoE-side hc, router,
shared expert), C at the MoE (the next layer's hc mixing). Loads only: `--spec-test` (prefetch on in the plain steps
and the verify passes, greedy and sampled) max |diff| 0 throughout.

Plain prose (`--mtp --dedup3`), second of two repeats, same session per table:

| variant | tok/s | note |
|---|---:|---|
| off (x16) | 178.4 | |
| fork + empty kernel (fork cost only) | 175.9 | -1.4% |
| fork + prefetch of whole kernels (32 MB a list) | 151.5 | -15%: the 5070 Ti's own kernels slow by 1 ms a step |
| prefetch kernel inline on the main stream | 106.5 | each prefetch kernel waits ~24 us for its transfers |
| off (x17) | 178.0 / 178.2 | start / end of the sweep |
| 2 MB a list, A + B + C | 180.6 | |
| **4 MB a list, A + B + C** | **182.4 / 182.6** | **+2.5%** (two sessions) |
| 8 MB, A + B + C | 182.2 | |
| 4 MB, A + B | 181.8 | |
| 6 MB, A + B | 181.8 | |
| 4 MB, A only | 179.1 | |
| 32 MB, B only / 8 MB, B only | 179.4 / 177.3 | |
| 32 MB, C only | 174.3 | the last layer's C list is 32 MB of the LM head |

Whole-kernel prefetches flood the memory pipe and delay the running kernel's demand loads; a few MB at the head of
the next kernel fill its ramp-up and pay. Verify passes (4 MB, A + B), up to 3 drafts: prose 238.6 -> 244.0 (+2.3%),
conv 277.0 -> 280.7 (+1.4%). Kept on by default in both (4 MB, A + B + C; `MODELATOR_BPF=0` / `MODELATOR_BPF_V=0` turn
it off, `MODELATOR_BPF_MB` / `MODELATOR_BPF_SEL` set the size and the fork points). Gate: section 17.

### 17. Gate of x18 (look-ahead prefetch on by default); split and draft head (2026-12-08)

`gate.ps1 -Build build_x18 -Extra --dedup3`: **PASS** (moe-test, three spec-tests max |diff| 0, samp-test, selftest
errors as the reference, plain hashes = the reference, every drafting run = its plain run greedy and sampled, server end
to end). x13 (section 14) -> x18, CLI tok/s:

| fixture | plain | up to 3 drafts | up to 3 drafts T 0.6 |
|---|---:|---:|---:|
| prose | 177.7 -> **181.8** | 238.4 -> **242.4** (9.24 ms a pass) | 228.3 -> 227.8 |
| code | 178.0 -> **182.2** | 327.3 -> **331.0** (10.42 ms) | 321.4 -> **322.9** |
| conv | 177.6 -> **181.9** | 277.5 -> **280.5** (9.44 ms) | 265.1 -> **268.1** |

Geometric mean of prose / code / conv 278.6 -> 282.3 (+1.3%; 259.9 at the start). Server at its defaults: prose 230.3
-> 226.9, code 304.3 -> 319.3, decode test 357.6 -> 359.0, 16K prefill 2309 -> 2315 (server medians; prose and code
together +1.6%). Long context (`runs/long_x18.queue`, x13 then x18): 8K decode 162.8 -> 166.4, 31K decode 161.3 ->
164.0, 31K with drafting 253.6 -> 255.8. Prefill does not use the change; a reverse-order check (`runs/ab_split.queue`:
x18, x13, x18 on the 31K prompt) gave 2155 (first run of the session), 2212, 2209 tok/s: unchanged.

**Split and the Q4_0 draft head** (same queue): the automatic split at these settings is 25 (layers 25-39 on the 3070),
leaving 175 MiB free on the 5070 Ti, so the Q4_0 draft head (175 MB + 640 MiB margin) is never made. `--split 26` (one
layer more on the 5070 Ti, 0 MiB free): plain 182.6 -> 183.9, prose 242.1 -> 243.6, but another split is another
output (conv ends after 1003 tokens instead of 1200), and the margin for long contexts would be gone: not taken. The
Q4_0 head needs split 24 (one layer fewer on the 5070 Ti, ~-0.7%) for ~0.1 ms less per draft row (~+2% on drafting
passes) and again a different output: not taken either.

### 18. Draft-length rule from per-pass dumps (build_x19, queues `runs/dump_x19.queue`, `runs/ab_rule19.queue`)

build_x19 adds `MODELATOR_SPEC_DUMP=<file>` (host only, same tokens): each pass appends `NT a c0..c6`, the accepted
run and the drafts' chain confidences. With 7 drafts computed and verified every pass (thresholds 1e-30, so the
confidence kernels run and nothing is skipped) the dumps give, for every pass, the run any shorter rule would have
accepted and the confidences it would have seen. `rule_sim.py` replays the engine's rule (row j >= 1 while
c[j-1] >= p_draft, j < K; draft n >= 1 verified while c[n] >= p_verify) on the dumps with a pass-cost model timed on
prose (second of two repeats, ms a pass):

| pass | ms |
|---|---:|
| k drafts computed and verified, k = 1 / 2 / 3 / 5 / 7 (thresholds 0) | 7.244 / 8.915 / 10.44 / 13.84 / 17.23 |
| 3 rows computed, 1 verified (p_draft 1e-30, p_verify 1.5) | 8.292 |
| 7 rows computed, 1 verified | 10.327 |
| 7 / 7 with the confidence kernels on (1e-30 / 1e-30) | 17.35 |

So one more draft row costs b = 0.509 ms, the confidence kernels of a row g = 0.017 ms, and one more verified token
~1.15 ms (the verify pass's own marginal cost; section 6 splits it). C(NT, r) = Tfix[NT-1] + (r - (NT-1)) b + (NT-1) g.
Check: today's rule (3, 0.7, 0.4) predicts prose 244.0 / code 339.4 / conv 280.4 tok/s, measured 242.5 / 331.0 /
280.5.

Simulated (one rule for greedy and sampled, geometric mean of the six runs; finer grid for p_draft 0.5-0.98 and
p_verify 0-0.85):

| rule (K, p_draft, p_verify) | greedy prose / code / conv | sampled prose / code / conv | both |
|---|---|---|---:|
| (3, 0.7, 0.4) today | 244 / 339 / 280 | 234 / 334 / 271 | 281.0 |
| (6, 0.95, 0.6) | 249 / 359 / 286 | 231 / 352 / 278 | 288.7 (+2.8%) |
| (7, 0.95, 0.6) | 249 / 361 / 288 | 229 / 352 / 277 | 288.6 (+2.7%) |

The rule draws fewer rows (a row only while the chain is >= 0.95 sure) but lets long runs go on: code gains most.

**Measured** (`runs/ab_rule19.queue`, build_x19, `--dedup3`, draft vocabulary 151643, second of two repeats; every rule
gave its fixture's ids, greedy and sampled):

| rule | prose | code | conv | geomean | prose T 0.6 | code T 0.6 | conv T 0.6 | geomean T 0.6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (3, 0.7, 0.4) | 244.3 (2.24 a pass, 2.27 rows) | 330.8 (3.45) | 279.8 (2.65) | 1.000 | 228.0 (2.24, 2.53 rows) | 323.8 (3.42) | 267.7 (2.62) | 1.000 |
| **(6, 0.95, 0.6)** | 245.4 (2.13, 1.93) | **339.0** (3.91) | 279.5 (2.55) | **+0.9%** | 226.8 (2.27, 2.70) | **333.6** (4.41) | 267.4 (2.67) | **+0.8%** |
| (7, 0.95, 0.6) | 244.8 (2.13, 1.94) | 343.3 (4.11) | 277.2 (2.58) | +1.0% | 225.4 (2.27, 2.76) | 333.3 (4.60) | 268.6 (2.70) | +0.7% |
| (4, 0.95, 0.6) | 246.1 (2.11, 1.89) | 336.4 (3.57) | 274.8 (2.43) | +0.2% | 233.6 (2.22, 2.43) | 332.2 (3.83) | 267.1 (2.54) | +1.6% |

The simulator over-predicts by ~3x (+3.4% predicted, +0.9% measured for (6, 0.95, 0.6) greedy). Two biases: every
dumped pass starts right after a rejection (all 7 drafts verified), so positions that follow an accepted run (easier
for the draft head) are missing (its conv baseline is 2.57 tokens a pass, measured 2.65); and the pass costs were
timed on prose only (its code baseline is 2.6% fast). Prose and conv stay within noise; code gains 2.5-3%: long
correct runs go on to 6 drafts. Sampled drafting counts the sampled token's probability in its kept set, which is
often ~1, so p_draft 0.95 still computes more rows there (2.70 vs 2.53 on prose).

**Kept: the server default becomes up to 6 drafts, p_draft 0.95, p_verify 0.6** (+0.9% greedy, +0.8% sampled on the
geometric mean; conv -0.1%). The gate now also runs `--spec-test` at the new rule, greedy (code) and sampled (prose,
seed 3), since the conditional chain is 5 nodes deep instead of 2.

### 19. Kernel times hot and cold; more look-ahead prefetch; GEMV row prefetch (build_x20, queue `runs/ab_x20.queue`)

Checks with the GEMV row prefetch on (below): `--moe-test`, two `--spec-test` max |diff| 0, selftest errors as the
reference.

**Micro-benchmarks** (`--bench-kernels`, layer 0; hot = the same weights every launch, so L2-resident; cold = cycling
through every layer's weights; each time includes the gap to the next launch in the graph):

| kernel | MB | hot us | cold us |
|---|---:|---:|---:|
| gdn_in (Q5_K, 12352 rows) | 17.4 | 19.6 | 29.4 |
| k_gdn / k_gdn_post | | 3.9 / 1.4 | |
| ssm_out (Q8R) | 8.9 | 7.4 | 15.4 |
| router | 2.1 | 4.9 | 4.9 |
| moe gate/up (8+1) | 11.1 | 8.3 | 16.4 |
| moe down (8+1) | 5.8 | 5.5 | 10.0 |
| attn_in / attn_out (Q8R) | 20.1 / 8.9 | 15.7 / 7.5 | |
| hc mixing pair, 1 token (k_hc_down_pf + k_hc_up2_pf) | 4.0 | 7.7 | 9.4 |
| hc mixing pair, 2 / 3 / 4 / 6 / 8 tokens (_pfv) | 4.0 | 10.6 / 13.5 / 16.9 / 24.3 / 31.3 | 12.1 / 14.3 / 17.4 / 24.4 / 30.9 |
| empty kernel | | 1.0 | |

- Summing the hot times over a plain step's kernels gives ~3.4 ms (5.50 measured, 3.07 the overlapped byte floor):
  the ceiling for anything that only hides memory latency. gdn_in is near its compute limit even from the L2.
- **The verify passes' hc mixing costs 3.4 us a token a mix, hot or cold**: compute, not memory. 81 mixes a pass make
  it ~0.27 ms of the ~1.15 ms each extra verified token costs. The cause: the _pfv kernels call `dot_item` once per
  token, so every token re-reads and re-unpacks the weight tile (for the Q6_K up projection ~32 shared-memory loads and
  the bit unpacking per item). Section 20 unpacks once.

**Look-ahead lists** (`MODELATOR_BPF_SEL`): list B (forked after the input projection) stopped inside the output
projection at 4 MB, so the FFN-side mixing weights, the router and the shared expert were never prefetched. New bits
append them after that 4 MB head: 8 the FFN-side mixing (4 MB), 16 the router, 32 the shared expert. Up to 6 drafts
(0.95 / 0.6), second of two repeats; 7 was run at the start and the end of the queue:

| lists | plain prose | prose | conv |
|---|---:|---:|---:|
| 7 (x18 default), start / end | 181.0 / 181.0 | 244.9 / 245.4 | 278.4 / 278.8 |
| 15 (+ FFN-side mixing) | 182.4 | 245.4 | 279.0 |
| 31 (+ router) | 183.1 | 246.1 | 278.9 |
| **63 (+ shared expert)** | **183.0 (+1.1%)** | **249.1 (+1.6%)** | **282.5 (+1.4%)** |

Kept: 63 is the new default (list B ~12.5 MB).

**GEMV row prefetch** (`MODELATOR_GPF=1`: each k_gemvq / k_gemvq_v block issues `prefetch.global.L2` for its weight
rows before loading the input vector, so the weight reads do not wait behind the input's round trip): plain 175.7
(-2.9%), prose 236.6 (-3.5%), conv 269.5 (-3.3%). Like GPDL (section 9), the early requests cost more than the latency
they hide. Removed.

### 20. Verify mixing with each weight item unpacked once (build_x21, queue `runs/ab_x21.queue`)

`k_hc_down_pfw` / `k_hc_up2_pfw` (`MODELATOR_HCPFW`): the same tiles and the same per-token operations in the same
order as the _pfv kernels, but each thread unpacks its weight items once (`WI<T>`, whose `dot` equals `dot_item` bit for
bit) and dots them with every token; the residual values and the final mix's inputs are read before the tile wait.
Checks with it on: `--moe-test`, three `--spec-test` (prose 7 drafts at thresholds 0, code at the new rule, conv sampled)
max |diff| 0.

Micro-benchmark, hc mixing pair (us, hot / cold):

| tokens | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _pfv (section 19) | 7.7 | 10.6 | 13.5 | 16.9 | | 24.3 | | 31.3 |
| **_pfw** hot | 7.8 | 9.6 | 11.6 | 14.3 | 16.9 | 19.7 | 23.1 | 26.6 |
| **_pfw** cold | 9.5 | 11.0 | 12.7 | 14.8 | 17.3 | 19.6 | 22.5 | 25.7 |

3.4 -> ~2.7 us a token a pair: unpacking was a fifth of it, the rest is per-token latency (reductions and loads).

A/B, up to 6 drafts (0.95 / 0.6), look-ahead lists 63, second of two repeats (greedy: off first; sampled T 0.6: on
first):

| | prose | code | conv | prose, 7 drafts fixed | prose T 0.6 | code T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 249.99 | 342.13 | 281.17 | 142.79 | 231.44 | 334.01 | 269.91 |
| **on** | **254.57** | **347.40** | **286.69** | **144.97** | **232.56** | **343.69** | **273.89** |
| | +1.8% | +1.5% | +2.0% | +1.5% | +0.5% | +2.9% | +1.5% |

Kept: on by default (`MODELATOR_HCPFW=0` turns it off).

### 21. Exact block max by redux.sync, mixing preload, MoE items unpacked once (build_x22, queue `runs/ab_x22.queue`)

Three changes on top of x21 (whose defaults become: HCPFW on, look-ahead lists 63):
- `quant_block_warp` takes the block's absolute maximum with one `redux.sync.max.u32` on the float bits (|x| >= 0
  orders like its bits) instead of five shuffle steps: exact for finite values, and every quantization of an
  activation block uses it (decode, verify, MoE).
- `k_hc_up2_pfw` loads every token's 8 partial sums before any store (the compiler could not move the next token's
  loads above the store to `lo_final`, which it must assume may alias `part`).
- `MODELATOR_MOEWI=1`: the multi-token dedup expert kernels (`k_moe_gu_dw` / `k_moe_dn_dw`) unpack each weight item
  once per expert and dot it with every token that uses the expert (bit-identical to `k_moe_gu_d` / `k_moe_dn_d`).

Checks with everything on: `--moe-test` (0 of 16384 values differ), three `--spec-test` max |diff| 0, selftest errors
equal to the reference. The generated ids of x21 and x22 are the same for every fixture, plain and drafting, greedy
and sampled (seed 1): the redux maximum changes no number.

hc mixing pair (us, hot): x21 7.82 / 9.56 / 11.64 / 14.26 / 16.90 / 19.74 / 23.11 / 26.55 at 1..8 tokens; x22 7.41 /
8.66 / 10.57 / 12.88 / 15.70 / 18.11 / 21.79 / 23.48 (~2.3 us a token).

A/B, second of two repeats; x21 at the x22 defaults at the start and the end of the queue:

| | plain prose | prose | code | conv |
|---|---:|---:|---:|---:|
| x21, start / end | 183.03 / 183.10 | 252.57 / 255.71 | 346.67 / 346.92 | 286.95 / 286.91 |
| **x22** | **184.67** (+0.9%) | **255.84** (+0.7%) | **350.94 / 353.19** (+1.5%) | **289.57** (+0.9%) |
| x22 MOEWI=1 | | 256.18 | 350.67 | 289.98 |

MOEWI at the server's rule is within noise (prose +0.1%, code -0.1%, conv +0.1%; sampled prose 235.27 -> 236.14);
with 7 drafts at thresholds 0 (8-token passes, more tokens per expert) 147.98 -> 150.01 (+1.4%). Kept off by default
(the passes the rule makes have 2.7-4.2 tokens). The redux maximum and the preload are kept.

### 22. Gate of x22 (rule 6 / 0.95 / 0.6, lists 63, verify mixing unpacked once, redux max; 2026-12-08)

`gate.ps1 -Build build_x22 -Extra --dedup3` (now with spec-tests at the new rule, greedy and sampled): **PASS**
(moe-test, five spec-tests max |diff| 0, samp-test, selftest errors as the reference, plain hashes = the reference,
every drafting run = its plain run greedy and sampled, server end to end). x18 (section 17, up to 3 drafts) -> x22
(up to 6), CLI tok/s:

| fixture | plain | drafting | drafting T 0.6 |
|---|---:|---:|---:|
| prose | 181.8 -> **184.7** | 242.4 -> **254.7** (8.35 ms a pass) | 227.8 -> **234.9** |
| code | 182.2 -> **184.5** | 331.0 -> **350.5** (11.15 ms) | 322.9 -> **344.0** |
| conv | 181.9 -> **185.0** | 280.5 -> **289.2** (8.81 ms) | 268.1 -> **277.4** |

Geometric mean of prose / code / conv 282.3 -> **295.7** (+4.7%). Server at its defaults: prose 226.9 -> 252.4, code
319.3 -> 322.0, decode test 359.0 -> 439.5, 16K prefill 2315 -> 2327 (medians).

Long context (`runs/long_x22.queue`, x18 then x22, same ids throughout): 8K decode 166.0 -> 168.3, 31K decode 164.1
-> 165.9, 31K with drafting at the new rule 243.4 -> 251.4; prefill 8K 2374 -> 2377, 31K order check x22 / x18 / x22
2216 / 2178 / 2199 tok/s: unchanged.

### 23. Where the plain step's time goes; rows a warp; paced and whole-kernel prefetch (build_x23 / build_x24, 2026-12-08)

Measurements (`--bench-kernels`, `runs/ab_x23.queue`, `runs/ab_x24.queue`):
- Graph census (verbose): the plain step is 682 kernels on the 5070 Ti (120 of them look-ahead prefetch launches) and 60
  on the 3070; verify passes 720 (1 token) to 771 (7 tokens). An empty kernel costs 1.0 us in the graph.
- A plain streaming read of 17.3 MB (`k_l2_touch`): L2-resident 6.1-6.5 us (~2.8 TB/s), from DRAM 22.0 us (786 GB/s,
  98% of the card) at grids of 2x, 4x and 8x the SMs alike.
- gdn_in hot 20.0 us / cold 29.4 us; ssm_out hot 7.3 / cold 15.2 us. With its weights fully prefetched 40 us ahead
  (copy engine), gdn_in takes 20.1 us and ssm_out 7.4 us: exactly the hot times. So a prefetch that is complete
  turns a cold GEMV into a hot one; the step's ~2 ms above its byte floor is cold weights plus launch gaps.
- The look-ahead prefetch (`k_l2_bulk`, one warp issuing TMA bulk prefetches) moves only ~355 GB/s: 17.4 MB takes
  ~50 us (spin 40 us + bulk = 90 us). It is one SM's TMA unit, not the copy engine.

Rows a warp of the decode GEMVs (K >= 1024; `k_gemvq_rw`, each row's work and warp sum unchanged, bit-identical),
us, x24:

| RW | gdn_in hot / cold | ssm_out hot / cold | attn_in hot | lm_head |
|---|---:|---:|---:|---:|
| 1 | 24.9 / 29.5 | 7.7 / 15.4 | 19.5 | 532 |
| 2 (k_gemvq) | 20.0 / 29.4 | 7.3 / 15.2 | 15.3 | 517 |
| 4 | 17.3 / 30.4 | 9.5 / 17.3 | 13.5 | 520 |
| 8 | **12.3** / **26.4** | 16.0 / 24.3 | **12.2** | 528 |
| 16 | 17.4 / 27.8 | 28.9 / 42.7 | 13.7 | 566 |

RW8 helps the mid-size GEMVs (9216-12352 rows: fewer blocks re-load the input, more loads in flight a warp) and hurts
the 2048-row ones (32 blocks for 70 SMs) and the LM head. One RW for all (x23): plain prose 185.19 (RW2) -> 182.71
(RW4) -> 174.51 (RW8). By the row count (x24, the most rows a warp leaving >= 140 blocks): plain prose 184.48 ->
**188.52** (+2.2%; >= 70 blocks: 188.91), but drafting prose 255.59 -> 254.08 and conv 289.42 -> 288.56: that rule gives
the MTP output projection RW1 and the 151643-row draft head RW8, both slower, and verify passes (k_gemvq_v) have no
RW option yet. Next: RW8 for 4096-16384 rows only, RW2 elsewhere, and the same option for the verify GEMVs.

Prefetch pacing and size (x24, plain prose, same queue: default 184.48):
- `MODELATOR_BPF_RATE=600` (each list paced to 600 GB/s in 1 MB bursts): 182.46 (-1.1%).
- Whole-kernel lists (`BPF_MB=32`, `BPF_SEL=7`): 150.31; paced at 300 GB/s: 126.09. Prefetching more than the next
  kernel's first megabytes steals DRAM time from the kernels that run meanwhile.

The queue stopped after the pacing runs: three loads failed with CUDA out of memory at 10:13-10:14 while another
job briefly used the GPU; not an engine fault (the same build loaded and ran
twelve times before). Nothing kept from this section yet.

### 24. Rows a warp by the row count, decode and verify (build_x25 / build_x26, 2026-12-08)

x25: RW8 for 4096-16384 rows, RW2 elsewhere, in decode (`k_gemvq_rw`) and verify passes (`k_gemvq_v` gained the RW
template); verify: Q8R weights (attn_in) at >= 4 tokens take RW2, the LM head RW4 at >= 2 tokens. Bit-identical
(each row's lane -> item order and warp sum unchanged): spec-tests max |diff| 0, plain hashes = reference.

CLI A/B (`runs/ab_x25.queue`, second of two repeats; x22 kernels = `MODELATOR_GEMV_RW=2 MODELATOR_GEMV_RWV=2`, at the
start and the end):

| | plain | prose | code | conv |
|---|---:|---:|---:|---:|
| x22 kernels, start / end | 184.99 / 184.43 | 254.92 / 255.94 | 349.96 / 351.11 | 289.80 / 289.74 |
| x25 auto | 188.84 / 189.81 | 262.35 / 262.77 | 349.77 / 351.57 | 292.98 / 293.09 |

Plain +2.5% and prose +2.8% (the prose gain is all from the verify side: auto decode with RWV 2 gives 254.30), conv
+1.1%, code flat.

Long context and the server (`runs/long_x25.queue`, CPU loaded by other jobs; prefill moved +-3% run to run):
- 8K plain decode 168.31 (x22) vs 172.07 (x25); 31K plain 155.59 vs 169.86; 31K drafting 252.43 vs 247.71 (one run
  each: not conclusive). 31K prefill order check: 2163 (x25), 2194 (x22), 2070 (x25) tok/s: noise.
- Server, 3 runs each (prose / code / decode medians): x22 232.6 / 320.84 / 440.98 and 231.96 / 320.08 / 441.58; x25
  237.64 / 314.51 / 433.43 (x25's gate: 233.08 / 320.24 / 429.57). The x25a run did not run (below). That looked
  like a decode loss of 1.8-2.6%, but it did not repeat: with the same kernels (x27, x29) and x22 bracketed in both
  test orders (section 25), decode is x22 441.3 / 442.2 / 444.2 / 442.4 against x27 442.9 / 439.7 and x29 450.6 /
  454.7. The x25 runs fell in a session with heavier CPU load from other jobs.

x26 (`runs/ab_x26.queue`): `k_l2_bulk` over several blocks (`MODELATOR_BPF_BLOCKS`), and verify sweeps. x26 = x25 in
the bracketed pairs (plain 189.38 / 189.97 vs x25 189.46 / 189.96; prose 259.24 / 259.52 vs 258.86 / 259.48; code
351.79 / 352.69 vs 350.63 / 351.24; conv 293.04 / 292.55 vs 293.48 / 292.87). BPF_BLOCKS 4: plain 193.09 (one run),
prose 258.94; 8: plain 190.89, prose 256.46, code 348.84, conv 289.78; 16: 189.39 / 257.11; 8 with BPF_MB 8: 189.27 /
259.77; BPF_MB 16: plain 180.67. Only BPF_BLOCKS 4 on plain steps needs a repeat.

Verify GEMV sweep (`--bench-kernels`, us, hot; auto = x26's pick):

| NT | gdn_in RW2 / 4 / 8 / auto | attn_in (Q8R) RW2 / 4 / 8 / auto | LM head RW2 / 4 / auto |
|---:|---|---|---|
| 2 | 22.9 / 18.4 / 15.4 / 15.3 | 16.8 / 17.8 / 14.2 / 14.0 | |
| 3 | 26.0 / 23.0 / 18.9 / 18.8 | 18.0 / 18.7 / 17.0 / 16.8 | 566 / 542 / 540 |
| 4 | 28.5 / **25.3** / 29.5 / 29.5 | **19.6** / 20.8 / 21.1 / 19.6 | |
| 5 | 32.3 / 29.2 / 29.4 / 29.4 | 24.3 / **22.7** / 25.2 / 24.4 | |
| 7 | 40.6 / 38.3 / 37.7 / 37.6 | **28.6** / 29.3 / 35.5 / 28.7 | 694 / 671 / 670 |

In the drafting profile gdn_in jumps from 0.94 to 1.27 ms a pass between 3- and 4-token passes, where auto (RW8) is the
worst choice. x28 gives non-Q8R weights RW4 from 4 tokens and adds `MODELATOR_GEMV_RWV_MAX` (RW2 above N tokens) for
an end-to-end sweep, since the micro-benchmarks did not predict the server's decode loss.

Tooling fixes in this round:
- `gate_check.py` requires all four runs (plain / drafting x greedy / sampled) of every fixture: x25's gate had passed
  with a sampled prose drafting run that failed to load (CUDA out of memory while another job briefly held the GPU).
- `queue.ps1` retries a run (twice, 30 s apart) that exits with an out-of-memory load failure.
- `server_e2e.ps1` waits until the port is free and accepts the health check only from its own server: srv_x25a's
  health check had reached the previous (x22) server while it shut down, so x25a never ran.

### 25. Drafts over a token list; gdn_in RW4 from 4 tokens (build_x27 .. build_x29, 2026-12-08)

**Draft token list** (x27): `--draft-ids FILE` / server setting `draft_ids`: the MTP drafts score only the listed
token ids (`k_gemvq_map` gathers those LM-head rows: each logit bit-identical to the full head's; `k_draft_store` maps
the winning row back to its token; sampled drafts key the Gumbel noise by token id, so they keep the model's
coupling). Lists come from `bench/hillclimb/draft_ids.py` (the vocabulary is in BPE merge order, roughly by frequency:
ASCII up to ~96K, Han mostly 96K-151K, most Cyrillic / Arabic / Hangul / Thai / kana and ~35K more ASCII above 151643;
the merge ranks are the ids, so they say nothing more).

Controls (`runs/ab_x27.queue`): ids 0..98303 in order and reversed give the same passes, tokens a pass, draft rows
and output ids as `--draft-vocab 98304` (prose and code greedy, conv sampled); spec-tests with the reversed list max
|diff| 0; samp-test and selftest unchanged.

Fixtures (second of two repeats; tokens a pass unchanged in every list):

| draft list (rows) | prose | code | conv |
|---|---:|---:|---:|
| first 151643 ids (old default), start / end | 259.1 / 262.8 | 352.0 / 352.0 | 292.9 / 292.9 |
| first 98304 | 265.4 | 364.1 | 301.4 |
| 98304 + 16K Han (114721) | 264.5 | 360.6 | 298.9 |
| 98304 + 16K Han + 2K a script (129440) | 262.7 | 358.3 | 297.4 |

Non-English generation (600 tokens greedy, one run each; prompts `runs/chat_zh.txt`, `runs/chat_{ru,ja,ko}.ids`):

| draft list | zh | ru | ja | ko |
|---|---:|---:|---:|---:|
| first 151643 | 209.3 | 218.1 | 209.2 | 211.7 |
| first 98304 | 204.5 | 208.2 | 206.5 | 211.7 |
| + 16K Han | 212.8 | | | |
| + 16K Han + 2K a script | 211.4 | 225.7 | 224.9 | 226.6 |
| + 16K Han + 4K a script | 209.8 | 222.2 | 217.9 | 230.3 |

**Kept: 98304 + 16K Han + 2K a script** (`server/draft_ids.txt`, 129440 ids as ranges; 129,438 after section 26): faster than the old default
in every language measured; the first 98304 alone is ~1.3 points better on the English fixtures but slower for
Chinese and Russian. The engine reads ids or `a-b` ranges and `#` comment lines; C API version 7 (the server passes
`draft_ids` only to engines that report it; the Tests page only to CLIs whose `--help` lists `--draft-ids`).

**gdn_in RW4 from 4 tokens** (x28/x29; `MODELATOR_GEMV_RWV_NT=4,99` restores the x27 picks), with the list, second of
two repeats, two rounds:

| | prose | code | conv |
|---|---:|---:|---:|
| x29 | 266.74 / 264.35 | 365.42 / 362.28 | 298.15 / 299.13 |
| x27 verify picks | 262.69 / 263.03 | 359.09 / 358.63 | 297.05 / 296.75 |

Kept (+0.9% geomean). x29 against x22 (section 24's A/B): prose ~+4.0%, code ~+3.8%, conv ~+3.0%.

Server (`runs/ab_x29.queue`, tests in the gate's order prose, code, decode; 3 runs each; x29 with the list):

| | prose | code | decode |
|---|---:|---:|---:|
| x22, a / b | 231.52 / 241.24 | 326.14 / 323.01 | 444.18 / 442.44 |
| x29, a / b | 245.49 / 242.88 | 333.00 / 327.44 | 450.61 / 454.71 |

Also measured (`runs/ab_x27.queue`, decode and code first): x22 441.25 / 442.21 decode, x27 442.85 / 439.70, x27 with
verify RW2 442.71 / 443.26; code 319-331 in every configuration (the server's code test moves +-2% run to run).

**Kernel boundaries** (`bench/hillclimb/pdlbench.cu`, a graph of 400 streaming-read kernels sized like a step's
GEMVs, cold, 2490 MB a step; every kernel adds 1 to its predecessor's value and the chain's end value is checked):

| launch | resident (140-280 blocks) | low occupancy (3 waves) | every 3rd kernel without early loads |
|---|---:|---:|---:|
| plain | 3435 us (725 GB/s) | 3603 | 3452 |
| PDL, trigger at exit | 3393 | 3543 | 3393 |
| PDL, trigger after loads | 3357 | 3469 | 3354 |
| PDL, trigger at start | 3339 | 3484 | 3336 |
| PDL, trigger after loads + early first batch | 3203 | 3409 | 3246 |
| **PDL, trigger at start + early first batch** | **2967 (839 GB/s)** | **3243** | **3058** |
| PDL, trigger after the wait + early first batch | 3147 | 3372 | 3207 |

Order correct in every mode. A boundary costs ~1 us of a 8.6 us kernel; programmatic launch alone recovers ~0.2 us,
but a first batch of weight loads issued before `griddepcontrol.wait` hides the boundary (839 GB/s over the chain,
above one kernel's 834). Section 9's GPDL (start trigger, whole-row L2 prefetch) lost 3-6%; the difference to test is
the early fetch's size. Next: the decode GEMVs with a bounded early fetch (`build_p1`).

### 26. The draft list and multi-turn prefix reuse; gate check for the server's multi-turn path (2026-12-08)

The x29 gate (`runs/gate_build_x29.log`) passed every engine check (fixture hashes plain = drafting = reference,
greedy and sampled; spec-tests; selftest) but failed one: the server's multi-turn replies (`multiturn.py`) differed
from the reference in turn 2 ("...violet wavelengths are progressively scattered" became "...are scattered out of the
beam almost completely": a near-tie flip). Diagnosis (`runs/diag_srv*.queue`, `runs/diag_mt*.queue`):

| server run (x29 unless noted) | turn 2 |
|---|---|
| draft list, twice | differs (same text both times) |
| no list; drafting off; drafts 1 / 2; 0.8 / 0.5; x22 drafts 2 / 0.8 / 0.5; x25 | reference |
| CLI, turn-2 prompt read whole: plain / drafting / drafting with the list; spec-tests 6 and 7 drafts with the list | all equal, 0 logit vectors differ |

`bench/hillclimb/mt_harness.py` (the server's own Model / Chat classes; turn 1 and turn 2 with drafting on or off per
turn, in one load) reproduced it with the Dec 7 head: after a drafted turn 1 with the list, turn 2 reused **0** prompt
tokens. Cause: the list held every special token, so `<|im_end|>` could be drafted and accepted; the engine then feeds
it and any accepted drafts after it, the server's fed tokens run past the reply, the next prompt no longer extends
them, and the server re-reads the whole conversation with the prompt kernels (slower; numbers differ from the decode
path's in the last bits, hence the flip). Drafting itself stayed exact. With the first 151,643 ids the end tokens
(248044, 248046) were never draftable.

Fix: `draft_ids.py` leaves out `<|im_end|>` and `<|endoftext|>` (an end then always comes as the verify pass's own
token, never fed); `server/draft_ids.txt` regenerated (129,438 ids); the setting's help says a list must leave them out.
The gate now also runs `mt_harness.py` (drafting first, a thread per turn as the server's requests, the Dec 7 head):
every combination of plain / drafting turns must give the plain replies and turn 2 must reuse turn 1's prefix.

Re-gate (`runs/gate_build_x29b.log`, the regenerated list): **PASS**, server replies = reference, MT HARNESS OK (turn 2
reused 312 tokens in all five scenarios). Drafting greedy / T 0.6: prose 263.8 / 246.0, code 362.4 / 355.1, conv
298.9 / 285.7 tok/s; plain 188.6-189.9; server prose 260.1, code 344.9, decode 455.4, 16K prefill 2294 tok/s. Main
card waits 0.22-0.31 ms a token on the 3070 (5-7%) and reads at 42-52% of its bandwidth: the waste is in the passes'
own kernels. x29 committed. Still to do in the engine: drop the end ids from any list it reads and from
`--draft-vocab 0` (all ids), so no list can bring the problem back.

### 27. Frequency-ranked draft lists: bounded first, not run (2026-12-08)

Idea: fewer draft rows (~0.27 ms of LM head per row with 129K ids) from a list ranked by how often the model emits
each token. Corpus: `bench/hillclimb/freq_corpus.py` (64 prompts in 20 languages and code / structured / math, none on
the fixtures' or test chats' topics; server defaults, `runs/freq_replies.jsonl`, 47K tokens); `draft_ids.py --freq`
builds lists from it. Bound before any GPU A/B: lists built from half the replies (even prompts), share of tokens
inside each list on unseen text (odd prompts; the fixtures' plain outputs; the x27 non-English chats' outputs):

| list | ids | other half | prose | code | conv | zh | ru | ja | ko |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped (section 26) | 129438 | 93.6% | 99.5% | 100.0% | 99.6% | 85.3% | 71.2% | 82.8% | 83.2% |
| first 98304 | 98304 | 87.5% | 99.5% | 100.0% | 99.6% | 55.0% | 54.2% | 60.0% | 57.0% |
| first 32768 | 32768 | 77.3% | 86.0% | 96.3% | 91.9% | 16.8% | 41.2% | 34.2% | 28.0% |
| first 32768 + seen ids | 36328 | 79.6% | 86.4% | 96.5% | 93.8% | 35.4% | 47.3% | 39.7% | 40.0% |
| first 49152 + seen ids | 52267 | 83.0% | 90.5% | 98.2% | 95.5% | 35.4% | 51.2% | 43.8% | 46.8% |
| seen ids, then by id, 32768 | 32768 | 78.7% | 84.6% | 96.0% | 93.6% | 35.4% | 46.5% | 39.5% | 39.2% |

A 24K-token half sees 7.4K distinct ids: the tail that unseen text needs is not there, and the seen ids add almost
nothing to an id prefix on English (prose 86.0 -> 86.4%). Every token outside the list is a draft that cannot be
right, so a ~5% ceiling (fewer rows) is outweighed by a 4-14% coverage loss on the fixtures. Not run; the corpus tools
stay for later use.

### 28. Decode GEMVs launched programmatically with early loads (build_p2, queue `runs/ab_p2.queue`, 2026-12-08)

Idea (section 25's pdlbench: trigger at start + a first batch of weight loads before `griddepcontrol.wait` hid the
boundary in a synthetic chain): `k_gemvq` / `k_gemvq_rw` launched with programmatic dependent launch
(`MODELATOR_PDLG=1`), each warp fetching `MODELATOR_PRE_B` bytes of its rows into the L2 before the wait (p1) and/or
loading its first weight items into registers (`MODELATOR_PRE_R=1`, p2: `WI<T>` items, dotted after the wait in
`seg_dot`'s order, bit-identical). Tree: a separate checkout.

Checks with PDLG + PRE_R: moe-test 0 values differ, three spec-tests max |diff| 0, selftest = reference, and the output
ids of every end-to-end run identical across all six configurations (`ids_cmp.py`).

Kernel bench (hc mixing pair + gdn_in, cold, us): plain launch 36.2; PDLG with 0 / 512 / 1024 / 2048 / 4096 / 8192 B a
warp early 37.2 / 36.4 / 35.5 / 34.9 / 34.1 / **32.7**; with register preload 37.8 (0 B) / 37.0 (2048 B).

End to end (second of two repeats; plain = `--mtp` prose, drafting = server rule with the list):

| config | plain | prose | code | conv |
|---|---:|---:|---:|---:|
| off, start / end | 189.97 / 189.92 | 263.92 / 265.10 | 361.67 / 362.53 | 299.15 / 298.33 |
| PDLG, 0 B | 177.87 | 264.50 | 362.00 | 298.91 |
| PDLG, 1024 B | 178.96 | 264.67 | 361.04 | 299.77 |
| PDLG, registers | 186.16 | 264.28 | 361.56 | 299.05 |
| PDLG, registers + 1024 B | 186.07 | 264.47 | 361.53 | 298.73 |

Larger early fetches (`runs/ab_p2b.queue`, PDLG without register preload): off 189.75 / 190.00 at start / end,
2048 B 179.18, 4096 B 178.28, 8192 B 177.08 plain; drafting 263.9-264.9 / 362.1-362.6 / 299.0-299.9 everywhere.

Programmatic launch of the decode GEMVs costs the plain step 2-6% whatever is fetched early, and drafting is flat
(verify passes use `k_gemvq_v`, which is not launched this way). Same loss as section 9's GPDL. Untested hypothesis
for the cause: every GEMV triggers at its start, so programmatic launches cascade and blocks of later kernels sit on
SM slots the running kernel needs. **Reverted.** The micro-benchmark's gain did not carry over.

**Two more boundary schemes in the synthetic chain** (`pdlbench.cu`, `runs/pdl5.log`, `runs/pdl6.log`; 400 kernels,
2490 MB, us a step, resident / low occupancy / every third without early loads):

| scheme | resident | low occupancy | 1/3 no early |
|---|---:|---:|---:|
| plain launches | 3439-3452 | 3557-3560 | 3440-3450 |
| PDL, start trigger + early loads (mode 5) | 2967-2970 | 3247 | 3070 |
| plain, each block prefetches 8 KB of the next kernel's block heads at its end | 3256-3268 | 3315-3318 | 3245-3252 |
| same, 16 / 32 KB | 3291 / 3284-3293 | 3329-3335 / 3376-3381 | 3278-3288 / 3266-3276 |
| persistent cooperative kernel, grid barrier between phases, 1 / 2 / 4 blocks an SM | 3788 / 3669 / 3694 | 4163 / 3757 | 3793 / 3684 / 3695 |
| same, next phase's first batch loaded before the barrier | 3709 / 3668 / 3585 | 4161 / 3820 | 3758 / 3686 / 3639 |

A graph kernel boundary costs ~1.1 us here (8.6 us a kernel against 7.5 at the card's 836 GB/s); a grid barrier costs
more than that, so a persistent megakernel with barriers loses even with early loads. The tail prefetch gains ~5%
here, but the synthetic chain has now mispredicted the engine twice (mode 5: +14% here, -6% end to end), and the
engine's look-ahead lists (section 16) already fetch the dense kernels' heads. Not ported. With ~560 kernels a step,
boundaries explain ~0.6 ms of the plain step's ~2.2 ms above its byte floor; the rest is inside the kernels.

### 29. Quality baseline for ideas that change the numbers (x29, 2026-12-08)

GOAL requires it before any numbers-changing idea (other quantization, other summation grouping such as experts split
across the cards). Reference: `runs/ref_long_small.npz` (ref_impl/qwen4_ref.py, 249 positions, full-vocabulary logits).
Engine: build_x29 with the Dec 7 MTP head loaded (split 25, the server's configuration), queue
`runs/quality_x29.queue`; metric script `bench/hillclimb/quality.py` (KL(ref || engine) over the full vocabulary per
position, top-1 agreement):

| path | mean KL | median KL | top-1 agree |
|---|---:|---:|---:|
| decode (`eng.step` per token: plain decoding and verify passes, which are bit-identical to it) | **0.1287** | 0.0354 | **205 / 249** |
| prompt (`--chunked`: prefill kernels) | 0.1565 | 0.0380 | 213 / 249 |

(`ref_impl/compare.py` agrees: 205/249 on the decode path.) A numbers-changing idea must match or beat the decode row
on both metrics; since a reordering of float sums moves these by noise, such an idea is also checked on a second
reference sequence before it is kept.

### 30. Where an x29 pass goes; expert-parallel bounded; the next levers (2026-12-08)

**Pass cost fit** (the x29 gate's six drafting runs, greedy and T 0.6): pass = B + s (verified - 1) + d rows with
d = 0.35 ms a draft row gives B = 4.90 ms, s = 1.48 ms an extra verified token; it reproduces every run within 0.15 ms
(prose / conv / code greedy 8.07 / 8.52 / 10.79 ms, sampled 9.24 / 9.35 / 12.42). Sampling adds no cost of its own:
sampled passes are longer because the rule verifies more drafts (3.3-5.1 against 2.7-4.2). The slope is 30% of a prose
pass and 41% of a code pass; B is the rest.

**Verify-pass profile** (`runs/prof29.queue`, fixed 1 / 3 / 7 drafts with the list, `--profile`; event nodes inflate the
parts, differences between widths count). Per extra token from 4 to 8 tokens: 3070 experts 0.278 ms, 5070 Ti experts
0.207, hc mixing 0.21, gdn_in 0.096, gdn_out 0.053, gdn_core 0.046, MTP cache rows 0.047, attention 0.047, LM head
0.039, PLE 0.029 (~1.05 in all). Byte floors: 5070 Ti experts ~0.12 (2.4 new experts a layer a token over 25 layers),
3070 ~0.15. The 5070 Ti's per-token kernels re-read each token's 8 experts (from the L2 when repeated): 0.21 matches
L2 re-reads + new experts from DRAM. The 3070's per-token down kernel re-reads each token's down rows from DRAM (4 MB
L2). hc mixing is ~2.3 us a token a mix (section 21's hot pair times) with its weights read once: latency of the
per-token chain in 64-72 blocks (one an SM).

**The profile's router row** (0.76 ms a plain step, ~19 us a layer against a 4.8 us kernel): with the look-ahead
prefetch off (`runs/prof29b.queue`) it is 0.58; the fork of list C sits in that segment. The remaining ~14 us a layer
is not explained by the router kernel; the next build adds a timing ablation (`MODELATOR_SKIP`) to measure each
part's real cost in the step instead of trusting event-node segments.

**Expert-parallel bound** (every layer's experts split over both cards; per layer the slower of the 5070 Ti's share
and link + the 3070's share; 3070 fixed cost ~20 us a layer: the ~10 us round trip of section 1 + receive / launch /
reply, its expert rate ~400 GB/s, the 5070 Ti's ~640 GB/s in situ): with the memory-forced split (the 3070 holds
37.5% of every layer's experts) a plain step gets ~0.3 ms **slower** (that fixed cost is paid in 40 layers instead of
15) and a 4-token pass ~0.6 ms faster. A balanced split (the 3070 doing ~1 of 8 experts in plain steps, ~19% in
4-token passes) does not fit the 5070 Ti's memory. Today's wait on the 3070 is 0.22-0.31 ms a token (5-7%): that is
the ceiling of any 3070 rearrangement for plain steps. Not built.

**Next build (x30, env switches):** verify mixing in token groups (`MODELATOR_HCG`), dedup down on the 3070
(`MODELATOR_DN1`), dedup experts on the 5070 Ti (`MODELATOR_DD0`), the ablation switch, and the end-token guard.

### 31. Lossless LM-head pruning: ruled out offline (2026-12-08)

Idea: bound every logit with a cheap head (logit_i <= approx_i + slack_i), compute the exact Q6_K logits only for rows
whose bound reaches the best exact logit among the approximate leaders, and take the argmax (or top-k) there: exact by
construction, and the 417 MB head (~0.5 ms, ~10% of a plain step) would shrink to the cheap head plus a few rows.
`lmprune.py` on `runs/ref_long.npz` (249 positions: `final_norm` @ the dequantized head reproduces the reference
logits to 1e-5), rigorous Cauchy-Schwarz slack (`runs/lmprune.txt`):

| cheap head | bytes | candidate rows (greedy): median / p90 / max of 248320 |
|---|---:|---|
| rank-128 / 256 projection (+ residual norm x the input's out-of-subspace norm) | 32 / 64 MB | 248027 / 248141 / 248182; 247912 / 248126 / 248154 |
| per-32 symmetric 4-bit rows (+ error norm x input norm) | 286 MB | 165 / 2975 / 40974 |
| 3-bit | 222 MB | 161981 / 244030 / 248295 |
| 2-bit | 159 MB | all |

The head's spectrum is flat (the top 256 of 2048 directions hold 35% of its energy, 16% of a hidden state's), and a
worst-case bound on a 2048-term error is ~45x its typical size. Only the 4-bit head prunes, and it would read 69% of
the Q6_K head's bytes plus a heavy tail, and need 286 MB more memory on the 5070 Ti. Not built.

### 32. Verify mixing in token groups, dedup down / experts in verify passes (build_x30, queue `runs/x30a.queue`)

Switches (all verify passes only): `MODELATOR_HCG=2|4` runs the hc mixing over groups of 2 or 4 tokens (each weight item
unpacked once a group, every token's sum in the old order); `MODELATOR_DN1=1` dedups the 3070's down projection (one
weight load an expert, the token's sum through `dn_d` / `dn_dw`); `MODELATOR_DD0=1` (+ `MOEWI`) does the same for the
5070 Ti's experts.

Checks: HCG 2 and 4 pass every spec-test (fixed 2 / 3 / 4 / 6 / 7 drafts, the code rule, conv at T 0.6) with max |diff|
0. DN1 and DD0 are **not** bit-identical: every verify logit vector differs from the steps (max |diff| 3.16 / 3.73);
the expert sum in another order moves a q8 rounding, which cascades. Kept only as timing probes.

A/B (second of two repeats; pass time against the section-30 model B + s (v - 1) + d rows):

| config | prose | code | conv | residual (ms a pass) prose / code / conv |
|---|---:|---:|---:|---|
| off, start / end | 264.52 / 266.63 | 362.40 / 362.86 | 299.67 / 298.92 | -0.02 / -0.01 / -0.01; -0.08 / -0.02 / +0.01 |
| HCG 2 | 264.62 | 362.99 | 299.46 | -0.02 / -0.02 / -0.01 |
| HCG 4 | 264.72 | 364.47 | 299.80 | -0.03 / -0.07 / -0.02 |
| DN1 (other tokens) | 267.11 | 362.77 | 295.30 | -0.03 / +0.08 / +0.05 |
| DN1 + MOEWI | 267.41 | 361.89 | 294.15 | -0.04 / +0.11 / +0.08 |
| DD0 + MOEWI | 265.88 | 354.07 | 300.03 | +0.02 / +0.12 / +0.16 |

Nothing beats noise. Grouping the mixing tokens does not shorten the per-token chain (section 30's 2.3 us a token a
mix is not the weight unpacking any more); the dedup kernels are, if anything, slower than per-token kernels even
with the cheaper (non-exact) sums, so the exact dedup down kernel prepared for x32 (`k_moe_dn_x`) is not built.
Plain steps unchanged (189.6-190.2). Nothing kept.

### 33. Timing ablation: what each part of a step / verify pass really costs (build_x30, queue `runs/x30b.queue`)

`MODELATOR_SKIP` leaves parts out of every step and verify pass (output wrong on purpose; no `--stop-eos`, 1200
tokens a run; second of two repeats). Drafting runs use fixed 3 / 7 drafts (4 / 8 tokens a pass, 3 / 7 draft rows);
acceptance is garbage there, so compare ms a pass. `moe` skips the 5070 Ti layers' experts only (the 3070 layers'
experts and shared expert stay). `router` alone runs the experts on a zeroed route (expert 0 eight times), which
makes the dedup kernels pathological: not meaningful on its own. Saved time against the baseline:

| part skipped | plain step (5.25 ms) | 4-token pass (9.71 ms) | 8-token pass (16.22 ms) |
|---|---:|---:|---:|
| hc mixing (80 of 81 mixes) | 0.42 | 0.38 | **1.44** |
| gdn_in | 0.55 | 0.42 | 0.75 |
| gdn_core | 0.20 | 0.06 | 0.30 |
| gdn_out | 0.32 | 0.08 | 0.39 |
| attn_in | 0.19 | 0.28 | 0.35 |
| attn_core | 0.18 | 0.26 | 0.31 |
| attn_out | 0.10 | 0.09 | 0.08 |
| moe (5070 Ti layers' experts) | 0.56 | 1.50 | 2.51 |
| router + moe | 0.84 | (-0.28, zero route) | (-1.45) |
| lm_head (verify head; drafts keep theirs) | 0.49 | 0.85 | 1.17 |
| ple | 0.07 | 0.16 | **0.53** |
| all of the above | 2.22 (3.03 left) | 4.04 (5.68 left) | 4.85 (11.37 left) |

Readings:
- hc mixing costs the same at 1 and 4 tokens and jumps at 8 (+0.27 ms a token from 4 to 8): section 30's 0.21 ms a
  token from event nodes was an artefact for 2-4 tokens, real above 4. Explains why HCG (section 32) found nothing
  at the rule's 2.7-4.6 tokens a pass.
- PLE grows 0.066 ms a token, the plain step's whole PLE cost again for every token: `k_gemv_bf16_v<NT>` reads each
  token's input with scalar loads per weight (64 loads per 8 weights at 8 tokens). Fixable.
- The 5070 Ti's experts grow ~0.31 ms a token (4 tokens) / 0.25 (8): close to the bytes of the ~3 new experts a
  token brings at ~75% of the card's bandwidth; the per-token kernels already hit the L2 for repeats (why DD0 did
  not help).
- The LM head grows 0.12 ms a token (4) / 0.08 (8): per-token int8 work on 417 MB (MMAV, x31, targets it).
- What is left with every part skipped grows 0.53 ms a token from 1 to 4 tokens (draft rows taken out at 0.35 ms
  each) and 1.07 from 4 to 8: the 3070's experts (~0.14-0.28 a token by bytes), the per-token MTP cache rows after
  the pass, the head mixing and the look-ahead prefetch (still running, and joined before the argmax). x31 repeats
  "all" with the prefetches off to split this.

**Caveat (read before using these numbers).** Two artefacts contaminate most of this table: (1) "all" includes
`router`, so the 3070's layers run the zeroed route (expert 0 eight times a token), which the dedup kernels handle
badly: (router,moe) - moe = +1.78 ms at 4 tokens and +3.96 at 8. The "left" column and its per-token growth are
mostly that. (2) Any part skipped upstream changes the routes (SKIP=hc never rewrites the mixed vector, so every
token routes alike: tokens a pass 1.00), so multi-token rows read other expert sets; hence the non-monotonic rows
(gdn_out 0.32 / 0.08 / 0.39, gdn_core 0.20 / 0.06 / 0.30, hc 0.42 / 0.38 / 1.44). Only the plain column's non-router
rows are clean. "hc jumps at 8", "experts 0.31 ms a token" and the PLE estimate are not established by this table.
build_x32 replays routes recorded from a real run (`MODELATOR_ROUTE_REC` / `MODELATOR_ROUTE_PLAY`) so no skip can
change which experts a pass reads, and adds classes for the 3070 path, the MTP cache / draft rows and the head mix.

### 34. Verify GEMVs on int8 tensor cores (build_x31, `MODELATOR_MMAV`, queue `runs/x31.queue`): bit-identical, slower

`k_gemvq_vm` reproduces `k_gemvq_v` bit for bit with `mma.m16n8k32` int8: each lane's in-order item sums become the
leaves of the same binary tree the warp sum builds (lane = bitrev5 of its position), each leaf an exact integer MMA
product scaled by the same float expression as `WI<T>::dot`. Checks with MMAV=1 (every verify GEMV with K >= 1024 on
it): moe-test, spec-tests at fixed 1-7 drafts, the rule on prose / code and conv at T 0.6 all max |diff| 0;
selftest as before.

Kernel bench (`--bench-kernels`, us; hot = L2-resident, cold = cycling the GDN layers):

| tokens | gdn_in hot / cold auto | MMAV | ssm_out hot / cold auto | MMAV | attn_in hot auto / MMAV | lm_head auto / MMAV |
|---:|---|---|---|---|---|---|
| 1 | 12.3 / 26.4 | 50.0 / 65.4 | 7.2 / 14.9 | 13.9 / 21.7 | 12.0 / 37.1 | 514 / 1014 |
| 4 | 25.1 / 31.1 | 50.5 / 66.2 | 13.5 / 19.5 | 16.6 / 24.3 | 19.7 / 37.5 | 553 / 1026 |
| 8 | 40.8 / 43.2 | 57.6 / 68.4 | 24.1 / 26.1 | 17.8 / 25.6 | 30.5 / 39.0 | 719 / 1044 |

The prefill tensor-core GEMM (`k_mmq`, other summation order) is no better at these sizes: gdn_in 56.5 / 56.7 us and
attn_in 54.0 / 54.1 us at 4 / 8 tokens. At 1-8 tokens the int8 MMA path is bound by the per-item unpacking and the
fragment shuffles, not by the math; only ssm_out (K 4096, Q8R) at 6+ tokens comes out ahead (hot), and not cold.
Dropped (the end-to-end A/B was not run). hc mixing pair, same bench: 7.2 / 9.1 / 11.2 / 13.5 / 16.4 / 19.6 / 22.7 /
24.5 us hot at 1-8 tokens, ~2.5 us a token.

### 35. The ablation's leftover and the 3070 layers, measured without artefacts (build_x31, `runs/x31b.queue`, `runs/x31c.queue`)

Prefetches off (`MODELATOR_BPF=0`, `PF_MB=0`, `PF_MB_V=0`), second of two repeats, ms a step / pass:

| config | plain (`--mtp`) | 4-token pass | 8-token pass |
|---|---:|---:|---:|
| prefetches on (default) | 5.262 | 9.694 | 16.224 |
| prefetches off | 5.663 | 9.770 | 16.206 |
| off, every section-33 part skipped | **0.788** (0.641 without `--mtp`, split 27) | 5.570 | 11.207 |
| on, every part skipped | 2.915 | | 11.231 |

- The look-ahead / wait prefetches are worth 0.40 ms (7.6%) of a plain step and nothing measurable in verify passes.
- Section 33's 3.03 ms "left" of a plain step was 2.1 ms of prefetching (joined before the argmax, with nothing left to
  overlap) plus 0.8 ms of real leftover (embedding, head mixing, argmax, MTP cache row, the 3070's zero-route layers,
  host turnaround). The parts of section 33 are 4.47 ms of the 5.26 ms step together.
- The passes' leftover (5.57 / 11.21 ms) still contains the zero-route pathology on the 3070 (see the caveat in
  section 33) and the draft rows (3 / 7); build_x32 separates them on recorded routes.

The real cost of a 3070 layer (plain decoding without MTP, `--split` moves whole layers' experts; ms a step):

| split | 27 | 25 | 23 | 27 again |
|---|---:|---:|---:|---:|
| prose | 5.180 | 5.222 | 5.258 | 5.176 |
| code | 5.193 | | 5.274 | |

Each layer moved to the 3070 costs ~20 us a step against keeping it on the 5070 Ti: the 15 remote layers add ~0.3 ms
(the measured 0.22-0.31 ms wait). No 3070 rearrangement can buy more than that in plain steps. MTP's cache row costs
~0.04-0.05 ms a plain step (5.222 split 25 without MTP against 5.26 with).

### 36. Two ceilings checked offline: suffix drafting and the plain step's floor

Suffix (prompt-lookup) drafting, simulated on the greedy 1200-token outputs of the three benchmark prompts: at each
position take the longest earlier match (up to 16 tokens) of the context's suffix and draft up to 7 tokens after it.

| prompt | min match 1: tokens / pass | min match 2 | min match 3 | min match 4 |
|---|---:|---:|---:|---:|
| prose | 1.10 | | 1.03 | |
| conv | 1.30 | 1.22 | 1.13 | 1.08 |
| code | 1.63 | 1.44 | 1.30 | 1.23 |

The prompts are short (19-52 tokens), so the only source is the output itself; matches mostly predict 0 tokens (prose
451 of 501 matched passes). MTP drafting makes 2.13 / 2.55 / 3.91 tokens a pass (prose / conv / code) on the same outputs at the defaults. Not worth a draft slot
here; it would matter for long-context edits (code rewrites), which the benchmark does not measure.

The plain step's floor (5070 Ti only, ~2.37 GB of weights a step at ~836 GB/s): ~2.9 ms. The kernels of a plain step
sum to ~4.6 ms run cold one after another and ~2.9 ms hot (from `--bench-kernels`); the step runs as a chain of cold
kernels with the look-ahead prefetch hiding part of it. A measured lower bound for the plain step with everything
overlapped is ~3.2 ms against the 3.33 ms plain 300 tok/s needs, so tier 3's plain target is not provably out of reach,
but it needs nearly perfect compute / DRAM overlap. Conv with an oracle draft-length rule at today's pass costs comes to
~373 tok/s: the draft length is not where the missing factor is; the per-pass cost is.

### 37. Timing ablation on recorded routes; PLE projections; look-ahead prefetch blocks (build_x32, `runs/x32.queue`)

Checks (build_x32): moe-test 0 values differ, spec-tests at fixed 1-7 drafts, the code rule and conv at T 0.6 all max
|diff| 0, selftest as the reference. `MODELATOR_ROUTE_REC` recorded the routes of a plain greedy prose run (1200 tokens);
`MODELATOR_ROUTE_PLAY` replays them by position, so no skipped part changes which experts a pass reads (the replayed
baseline is 5.200 ms a plain step, the recorded one 5.200: replay costs nothing). Saved time against the baseline
(plain 5.200 ms, 4-token pass 9.609, 8-token pass 16.006; fixed 3 / 7 drafts; second of two repeats), and the cost per
extra verified token from 4 to 8 tokens:

| part skipped | plain | 4 tokens | 8 tokens | ms a token (4 -> 8) |
|---|---:|---:|---:|---:|
| hc mixing (80 of 81) | 0.46 | 0.99 | 1.81 | **0.206** |
| gdn_in | 0.56 | 0.87 | 1.22 | 0.089 |
| gdn_core | 0.22 | 0.50 | 0.80 | 0.075 |
| gdn_out | 0.31 | 0.55 | 0.90 | 0.089 |
| attn_in | 0.20 | 0.31 | 0.40 | 0.021 |
| attn_core | 0.19 | 0.35 | 0.56 | 0.052 |
| attn_out | 0.11 | 0.22 | 0.36 | 0.036 |
| router | 0.20 | 0.23 | 0.29 | 0.017 |
| moe (5070 Ti experts) | 0.59 | 1.43 | 2.46 | **0.257** |
| remote (3070 experts; the shared expert stays) | 0.57 | 1.63 | 2.74 | **0.278** |
| lm_head | 0.52 | 0.57 | 0.71 | 0.036 |
| ple | 0.07 | 0.10 | 0.10 | 0.002 |
| mtp_kv (cache rows) | 0.04 | 0.23 | 0.38 | 0.035 |
| head (final hc mix) | 0.03 | 0.04 | 0.01 | ~0 |
| drafts (3 / 7 rows) | | 1.43 | 3.13 | **0.45 a row** |

The parts add up: 1.18 ms a verified token + 0.43 ms for the draft row each token brings = 1.60, the measured slope
of the pass ((16.006 - 9.609) / 4). Of the 1.18: experts 0.535 (45%; ~1.9x their bytes on both cards), hc mixing
0.21, GDN 0.25, attention 0.11, the rest 0.09. A draft row costs 0.45-0.48 ms (the 0.35 of section 30's fit was
confounded with the verified count): ~280 MB, of which the LM head's draft rows are 217 MB.

**Correction to section 35.** `MODELATOR_BPF=0` turns off the look-ahead prefetch of plain steps only;
`MODELATOR_BPF_V=0` is the verify passes' switch. Section 35's "prefetches off" verify rows still had it on, so its
"nothing measurable in verify passes" and its 5.6 / 11.2 ms "leftover" do not stand: with every part and the drafts
skipped a pass still runs the verify prefetch chain alone (2.80 / 2.93 ms at 4 / 8 tokens, against 0.27 ms for a plain
step with every prefetch off). Section 16's A/B (+2.3% prose) is the measured value of the verify prefetch.
build_x33's queue measures it again and the true leftover.

**PLE projections of verify passes** (`k_gemv_bf16_v<NT, 2>`: float4 input loads, two rows a warp; bit-identical),
build_x31 against build_x32, server rule, second of two repeats, x31 / x32 / x31 / x32:

| | x31 | x32 | x31 | x32 |
|---|---:|---:|---:|---:|
| prose | 267.43 | 268.46 | 267.64 | 268.53 |
| code | 365.22 | 368.05 | 365.98 | 368.31 |
| conv | 303.53 | 304.00 | 302.35 | 304.60 |

Six of six pairs for x32; geometric mean +0.51% (prose +0.36%, code +0.71%, conv +0.45%). **Kept.**

**Look-ahead prefetch issued by several one-warp blocks** (`MODELATOR_BPF_BLOCKS`, plain `--mtp` prose, ms a step):
1 block 5.154 / 5.171 (start / end), 2 blocks 5.140, **4 blocks 5.060 / 5.053**, 8 blocks 5.119. Four blocks: plain
+1.9% (two runs). Prose drafting with 4 blocks (prefetch lists of verify passes too): 268.19 against 268.46 / 268.53,
inside the noise. Next build: 4 blocks for plain steps, verify passes unchanged.

### 38. Verify GEMVs through k_gemvq_vx; verify-pass prefetch and the true leftover (build_x33, `runs/x33.queue`)

`MODELATOR_GEMVX=1` runs the verify GEMVs with K >= 1024 through `k_gemvq_vx`: each token's input read from shared
memory once per weight item and dotted with all rows of the warp, input stored lane-major. Bit-identical: spec-tests at
fixed 1-7 drafts, the code rule and conv at T 0.6 all max |diff| 0 with it on. A/B, bracketed 0 / 1 / 0 / 1 (second of
two repeats):

| | GEMVX 0 | 1 | 0 | 1 |
|---|---:|---:|---:|---:|
| prose, 3 drafts (ms a pass) | 9.558 | 9.692 | 9.552 | 9.708 |
| prose, 7 drafts (ms a pass) | 15.938 | 16.307 | 15.955 | 16.273 |
| prose (rule) | 268.83 | 262.36 | 268.56 | 262.31 |
| code (rule) | 368.49 | 359.94 | 368.20 | 360.02 |
| conv (rule) | 304.07 | 297.67 | 304.31 | 298.22 |

**Rejected** (-2.3%): faster for gdn_in (Q5_K) and the LM head at 4 tokens in `--bench-kernels`, slower everywhere
else; the gathered input load (32-byte stride) and the per-item weight loads are the suspects. kbench's `--gemv`
section (x34) times a v2 with coalesced input loads and every weight item loaded up front, shape by shape.

**Verify-pass look-ahead prefetch** (`MODELATOR_BPF_V=0`, bracketed off / on / off): prose 260.74 / 268.56 / 260.53,
code 362.58 / 368.20 / 362.47, conv 297.36 / 304.31 / 297.73: worth **+2.3%** (section 16's value stands). At a fixed
7 drafts it is slightly negative (15.890 / 15.940 / 15.914 ms a pass).

**The true leftover** (recorded routes, every part and every prefetch off): 0.532 ms a 4-token pass, 0.691 an 8-token
pass: launch, bookkeeping and accept kernels are small. With the draft rows kept: 1.823 / 3.716 ms, so a draft row
costs **0.43 ms** even with nothing else running (section 37 measured 0.45-0.48 inside full passes). Section 35's
5.6 / 11.2 ms leftover was the verify prefetch chain.

### 39. Look-ahead prefetch blocks confirmed; GEMV, sketch and hc mixing benches (build_x34, `runs/x34.queue`)

Checks (build_x34): moe-test 0 values differ, spec-tests at fixed 1-7 drafts, the code rule and conv at T 0.6 all max
|diff| 0, selftest as the reference.

**Look-ahead prefetch by 4 one-warp blocks in plain steps, 1 in verify passes** (`MODELATOR_BPF_BLOCKS=plain,verify`,
default 4,1), plain `--mtp` prose, bracketed 1,1 / default, three pairs: 194.20 / 197.96, 193.93 / 197.47, 193.83 /
197.60 tok/s: **+1.9% plain** (5.155 -> 5.059 ms a step), three of three. The server rule is unchanged by design
(prose 268.79, code 368.00, conv 304.39; x33 268.8 / 368.5 / 304.1). **Kept.**

**Verify GEMVs shape by shape** (`kbench --gemv`, us cold, v0 `k_gemvq_v` / v1 `k_gemvq_vx` / v2 `k_gemvq_vx2` with
coalesced input loads and every weight item loaded up front; all three exact). At the row counts the engine picks
(`gemv_rwv_pick`):

| shape | NT | v0 | v1 | v2 |
|---|---:|---:|---:|---:|
| gdn_in Q5_K (12352 rows, RW4 from 4 tokens) | 4 / 8 | 31.0 / 43.3 | 26.8 / 36.0 | 26.5 / 35.7 |
| attn_in Q8R (9216 rows, RW2 from 4 tokens) | 4 / 8 | 31.3 / 35.1 | 28.3 / 28.7 | 28.1 / 28.9 |
| ssm_out Q8R (2048 rows, RW4) | 4 / 8 | 15.2 / 17.2 | 14.2 / 15.2 | 13.9 / 15.3 |
| LM head Q6_K (248320 rows, RW4) | 3 / 4 / 5 / 8 | 545 / 566 / 597 / 723 | 533 / 545 / 557 / 812 | 534 / 547 / 555 / 822 |

v2 is no better than v1. In the engine `MODELATOR_GEMVX=1` (all shapes) lost 2.3% (section 38) where these times
predict ~0.2 ms saved a 4-token pass, so the bench does not carry over as a whole; build_x36 switches it by shape
(`MODELATOR_GEMVX=mask,nt0,nt1`: 1 the LM head, 2 gdn_in / attn_in, 4 the small ones) to find the shapes that do.

**Sketched draft head, isolated** (`skbench`, 129438 draft rows): `k_gemvq_map` today 265 us; the sign sketch's coarse
pass 29 us hot / 52 cold (grid 4 x SMs); the exact fix 3.4 us for 16 candidates, 6.5 for 256, 7.9 for 1024, 16 for 4096
(grid 2 x SMs). With every row a candidate the fix reproduces `k_gemvq_map` exactly (0 of 129438 rows differ).

**hc mixing of verify passes, per stage** (`hcbench`: instrumented copies of `k_hc_down_pfw` / `k_hc_up2_pfw` with
clock64 stamps in the first and last block; hot). Per extra token the down kernel spends ~1050 cycles quantizing, ~770
in the dot stage and ~510 in the sums of squares; the up kernel ~1830 in its dot stage (group sums, sigmoid, warp sum).
Those are chains of warp shuffles and IEEE divisions run one token at a time: latency, not bandwidth. Loading block 0's
tail sums before the token loop (HO) is exact and saves up to 1.1 us at 8 tokens (13.05 -> 11.91 us).

**The same kernels with the reductions batched over the tokens** (`hc_kernels_b.inc`: each value through the same
operations in the same order, the 4 rows / blocks of a warp and all tokens interleaved; plus HO). 0 words differ from
the engine's kernels over part, rstd, mixed, lo_final and mixed_q at 1-8 tokens. Hot us (down / up):

| NT | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| down, engine | 3.08 | 4.03 | 5.06 | 6.14 | 7.19 | 8.22 | 9.43 | 10.54 |
| down, batched | 3.10 | 4.00 | 4.97 | 5.90 | 6.96 | 7.98 | 9.08 | 10.21 |
| up, engine | 4.01 | 5.29 | 6.40 | 7.95 | 9.34 | 10.94 | 11.60 | 13.05 |
| up, batched | 3.83 | 4.91 | 5.76 | 6.68 | 7.60 | 8.47 | 9.57 | 10.26 |

~1.5 us a mix at 4 tokens and ~3.1 at 8, 81 mixes a pass: ~0.12 / 0.25 ms a pass if it carries over. In build_x36 as
`k_hc_down_pfb` / `k_hc_up2_pfb` (`MODELATOR_HCPFB`, bit 1 verify passes, bit 2 single-token mixes in place of the
`_pf` kernels: the same operations per value).

### 40. Sketched draft head (build_x35, `runs/x35.queue`): kept

Idea: a draft row scores the 129438 rows of the draft vocabulary with the LM head (`k_gemvq_map`, 217 MB of Q6_K, ~265
us) only to pick its argmax / sample and its confidence. A 1-bit sign sketch of those rows (256 B of signs + a 4 B mean
|w| a row, 34 MB, made at load from the Q6_K rows) gives a coarse logit for every row (`k_sketch_coarse`, one dp4a pass);
rows within delta of the coarse maximum get their exact Q6_K logit (`k_sketch_fix`, `k_gemvq_map`'s arithmetic, bit
for bit), the rest keep the coarse value. Only drafts change, never the output: greedy verification keeps every token,
and sampled drafting couples the draft and the target on the same noise, so any draft distribution stays lossless.
Offline on the MTP inputs (`mtp_ref.npz`): at delta 6, 1 of 378 first drafts changes and 6 / 11 of the confidences
cross 0.6 / 0.95. `MODELATOR_DSKETCH=0` turns it off, `MODELATOR_DSKETCH_DELTA` sets delta (default 6).

Checks (build_x35, sketch on): moe-test 0 values differ, spec-tests at fixed 1-7 drafts, the code rule, conv and prose
at T 0.6 all max |diff| 0, selftest as the reference. Greedy and sampled (same seed) outputs identical with the sketch
on and off (`ids:` lines, every prompt). Kernel bench (full vocabulary, no list): draft row cold 491 us against 664.

A/B, bracketed 0 / 1 / 0 / 1 (second of two repeats; tok/s, tokens a pass):

| | off | on | off | on |
|---|---:|---:|---:|---:|
| prose | 268.76 (2.13) | 281.65 (2.13) | 268.67 | 281.14 |
| code | 368.01 (3.91) | 395.37 (3.97) | 368.19 | 396.38 |
| conv | 304.13 (2.55) | 322.98 (2.59) | 304.29 | 322.09 |
| prose T 0.6 | 261.39 (2.44) | 274.95 (2.42) | 261.61 | 274.80 |
| conv T 0.6 | 288.47 (2.76) | 307.70 (2.79) | 288.37 | 307.46 |

**+4.7% prose, +7.6% code, +6.0% conv, +5.1% / +6.6% sampled** (geometric mean of the greedy three +6.1%). Passes
shorten by 0.35 ms (prose) to 0.6 ms (code: 3.3 draft rows a pass); code and conv also make slightly more tokens a pass
(the coarse tail lifts the confidence a little, so the rule drafts a bit more). Delta (greedy rule): 4 gives 278.6 /
389.0 / 321.9 (more confidence flips, longer passes), 5 281.4 / 394.0 / 323.0, 8 282.6 / 394.1 / 320.6: 6 stays.

Long context (sketch on / off): 8K prompt 281.9 / 269.4 tok/s, 31K 287.6 / 268.4; plain 31K 176.0 (sketch of the full
vocabulary without a list, 66 MB, still fits). Prefill 8K 2517 / 2611 tok/s and 31K 2277 / 2258 (one run each, order
effects; the sketch does not touch prompt reading; the gate checks it). **Kept** (default on).

### 41. Batched hc reductions and verify GEMV shapes (build_x36, `runs/x36.queue`): HCPFB kept, GEMVX 2,4,8 kept

`MODELATOR_HCPFB` (§39's batched hc mixes: bit 1 verify passes, bit 2 single-token mixes) and `MODELATOR_GEMVX`
(verify GEMVs with K >= 1024 through `k_gemvq_vx`, as `class bits, first NT, last NT`). Checks (build_x36, HCPFB 3):
moe-test 0 values differ, spec-tests at 1-7 drafts, the code rule and conv / prose at T 0.6 all max |diff| 0, selftest
as the reference; `--bench-kernels` gemvx check 0 of 6923776 values differ.

HCPFB, bracketed 0 / 3 / 0 / 3 (tok/s):

| | 0 | 3 | 0 | 3 |
|---|---:|---:|---:|---:|
| plain | 197.83 | 200.20 | 197.64 | 200.00 |
| prose | 281.85 | 282.13 | 280.73 | 281.64 |
| code | 395.29 | 397.81 | 395.12 | 397.67 |
| conv | 322.29 | 324.05 | 322.44 | 323.98 |

Plain +1.2% (bit 1 alone: 197.95 / 197.37, so it is the single-token mixes), code +0.6%, conv +0.5%, prose +0.2%.
**Kept** (default 3).

GEMVX (HCPFB 3), in run order:

| GEMVX | prose | code | conv |
|---|---:|---:|---:|
| 0 | 281.78 | 397.33 | 323.92 |
| 2,4,8 | 282.28 | 399.77 | 325.00 |
| 0 | 282.03 | 397.87 | 323.83 |
| 1,3,5 | 282.45 | 398.74 | 323.01 |
| 4,4,8 | 283.00 | 389.68 | 319.47 |
| 0 | 282.11 | 397.98 | 324.27 |
| 2,4,8 | 282.96 | 400.00 | 324.78 |

2,4,8 against the three 0 runs: prose +0.3%, code +0.55%, conv +0.3% (geometric mean +0.4%; the 0 runs spread 0.1%).
4,4,8 loses 2% on code. **Kept** at 2,4,8 (default flipped in the next build).

### 42. LM head on both cards (build_x38, `MODELATOR_LMS`, `runs/x38.queue`): bit-identical, not kept yet

`MODELATOR_LMS=r0`: the 5070 Ti scores LM-head rows 0 .. r0-1 while the 3070 (its own copy of rows r0 .. 248319, 115-150
MB) scores the rest at the same time and returns each token's top 64 keys; the main card sets its logits beyond r0 to
-inf except those keys (the argmax, and sampling with top_k <= 64, see exactly what the full row gives). Checks with
LMS 171000: moe-test, spec-tests at 1-7 drafts, the code rule, conv / prose at T 0.6 all max |diff| 0, selftest as the
reference. A/B (second of two repeats; tok/s):

| LMS | plain | prose | code | conv | prose T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 199.83 | 281.80 | 397.86 | 323.68 | 275.97 | 309.53 |
| 171000 | 193.59 | 280.12 | 397.70 | 322.42 | 275.61 | 308.69 |
| 0 | 200.53 | 282.07 | 397.62 | 323.84 | 276.63 | 309.76 |
| 171000 | 193.47 | 280.68 | 398.37 | 322.65 | 275.39 | 308.55 |
| 160000 | 190.37 | 277.46 | 394.57 | 319.11 | 273.21 | 305.97 |
| 180000 | 196.50 | 282.42 | 400.79 | 324.86 | 277.09 | 310.88 |

Plain steps lose at every split (-1.8% at 180000: the exchange and the 3070's slower Q6_K rows cost more than the 0.1-0.15
ms they save). Drafting improves as fewer rows go to the 3070: -0.5% at 171000, +0.2 / +0.75 / +0.3% (prose / code /
conv, one run) at 180000. Long context with 171000: 8K 281.6, 31K 285.3 tok/s drafting, 173.2 plain; prefill 2593 /
2264 tok/s (memory fits). Default stays 0; next: LMS for verify passes only, at 180000-210000.

### 43. MTP cache rows in one batch (build_x40, `MODELATOR_MTPKVB`, `runs/x40.queue`); expert-parallel closed; a sketched greedy LM head bounded offline

`MODELATOR_MTPKVB`: 0 one `mtp_kv_row` call a row (as before); 1 a verify pass's rows in one batch after the acceptance;
2 that batch on a side stream beside the head mix and the LM head, and the plain step's row beside the whole step.
Checks (build_x40): moe-test 0 values differ; with 2: spec-tests at 1 / 2 / 3 / 5 / 7 drafts, the code rule, conv and
prose at T 0.6 all max |diff| 0, MTP draft acceptance as with 0 (0.707 / 0.600 / 0.486 / 0.328 / 0.247), selftest as the
reference; with 1 and with 0: spec-tests at 3 / 7 drafts and the code rule max |diff| 0. A/B in run order (second of two
repeats; tok/s):

| MTPKVB | plain | prose | code | conv | prose T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 200.16 | 282.05 | 397.44 | 323.57 | 276.44 | 309.67 |
| 2 | 200.45 | 281.00 | 396.01 | 322.69 | 275.12 | 308.05 |
| 1 | 199.91 | 284.54 | 402.04 | 326.87 | 279.01 | 312.00 |
| 2 | 201.50 | 281.78 | 395.65 | 322.71 | 275.03 | 308.08 |
| 0 | 200.14 | 282.13 | 397.67 | 323.57 | 276.12 | 309.18 |
| 2 | 200.99 | 280.87 | 395.70 | 322.21 | 275.12 | 307.73 |

Mode 1: prose +0.9%, code +1.1%, conv +1.0%, sampled +1.0% / +0.8%, plain unchanged; one run, so build_x43 brackets it
0 / 1 / 2 / 1 / 0 / 1. Mode 2: drafting -0.3% (its side stream competes with the head), plain +0.4% (the row hides
behind the step); build_x44 adds mode 3 (verify passes as 1, plain steps as 2). Long context with 2: 8K prompt 275.8
tok/s drafting (0: 283.2), 31K 286.0, plain 31K 178.6; prefill 2541 / 2273 tok/s.

**Expert-parallel closed.** The 3070's busy time per layer and pass against the distinct routed experts it reads (x38's
`two GPUs:` lines, LMS 0; busy a token x tokens a pass / 15 layers):

| run | us a layer and pass | experts a layer and pass |
|---|---:|---:|
| plain | 49.7 | 8.00 |
| prose | 85.3 | 14.08 |
| conv | 96.2 | 16.72 |
| prose T 0.6 | 98.9 | 16.35 |
| conv T 0.6 | 108.3 | 18.83 |
| code | 123.3 | 22.25 |

Least squares: ~5.2 us an expert (~1.67 MB at ~320 GB/s, the per-token down re-reads included) + ~10.5 us fixed; with the ~10 us round trip that is section 30's ~20 us a layer, so its bound stands (a plain step ~0.3 ms slower, a
4-token pass ~0.6 ms faster: at best ~+6% on code, nothing on prose / conv / plain) and prefill and memory layout would
have to change too. Not built. Verify-only LMS (section 42's next step) is dropped as well: a verify pass must reproduce
the plain steps' logits (the spec-test), which a split of the verify head alone cannot.

**A sketched greedy LM head, bounded offline.** The exact Q6_K head is the largest read left (417 MB: 0.52 ms a plain
step, 0.57-0.71 ms a pass). Section 31 ruled out provable bounds; this is the empirical version: a cheap coarse head
over every row, exact logits only near its top. `lmsk_bound.py` / `lmsk_bound2.py` (`runs/ref_long.npz` +
`runs/ref_capital.npz`, 269 positions, full vocabulary): the coarse rank of the exact top-1, of the sampling nucleus
(T 0.6, top_k 20, top_p 0.95; 2 tokens median, 14 max) and of the whole exact top-20:

| coarse head | MB | top-1 rank p99 / max | nucleus max | top-20 max |
|---|---:|---:|---:|---:|
| 1-bit signs, mean abs w a row | 65 | 76 / 507 | | 64524 |
| 1-bit signs, 32-block scales | 95 | 68 / 349 | | 33911 |
| 2-bit, row scale | 128 | 17 / 279 | | 4163 |
| 2-bit, 32-block scales (f 0.7) | 159 | 4 / 15 | 707 | 968 |
| 2-bit, 64-block scales (f 0.7) | 143 | 5 / 8 | 146 | 1201 |
| 2-bit, 128-block scales (f 0.6) | 135 | 7 / 26 | 293 | 1388 |

Greedy needs only the exact top-1 among the rows scored exactly; sampling (top_k 20) needs every exact top-20 token. The
5070 Ti has ~175 MiB free before the draft sketch, so only the 1-bit head fits (65 MB, of which the draft sketch's 34 MB
are a subset: the drafts then read it through the draft map): greedy only, sampling keeps the exact head. Here a delta of
4.85 covers every top-1 (coarse error sd 0.79), with a median of 159 rows within it and 31094 at the flattest position.
Not exact: where the exact argmax falls outside the exactly scored rows the output changes, so the GOAL's quality gate
applies. Expected: ~0.1 ms coarse pass + the exact rows, ~0.35-0.4 ms saved a step and a pass (plain ~+8%, greedy
drafting ~+4-5%; the server's default is greedy). build_x44 (`MODELATOR_LMSK`): `probe` keeps the exact head and counts,
over every benchmark prompt, the argmax's coarse gap and rank and the rows within 2-16 of the coarse maximum; a number
runs the sketched head at that delta.

### 44. GDN v3 + deferred commit, XWF / GDNPF, host gap, MTPKVB bracket, the sketched greedy LM head, rule sweep (builds x41-x44, x36)

All four builds' checks pass: moe-test 0 values differ; spec-tests at fixed 1-7 drafts, the code rule, conv and prose
at T 0.6 all max |diff| 0 with each new switch on; selftest as the reference (x41: worst rel err lo 5.14e-05, MoE
update 5.34e-03). `--mtp-check` (new in these queues) reports 0 of 335 / 335 / 319 logit vectors differing from plain
steps and target argmax == NumPy 0.958 / 0.952 / 0.959 (as in bench/mtp phase G), but "MTP CHECK FAILED (2)": draft 1
agrees with the NumPy reference 196 / 235 (0.834) against phase G's 227 / 235. The reference was made with the Dec 5 MTP
head and these runs load the Dec 7 head; x45b runs the check on build_x29 (the last commit) with the same files to
confirm. build_x43's spec-test also runs verify passes and plain steps mixed in one sequence (passes with all drafts
right, the first right and the rest random, plain steps in between): 0 of 194-200 logit vectors differ at every draft
count, so the deferred GDN commit's flush before a plain step is exact.

**x41: GDN v3 (one thread a state column) and the deferred commit** (`MODELATOR_GDNV3`, `MODELATOR_GDNCD`), bracketed
v2 / v3 / v3+cd twice, second of two repeats (tok/s):

| | prose | code | conv | prose T 0.6 | conv T 0.6 | prose 3 drafts | prose 7 drafts |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 | 281.71 / 281.95 | 397.88 / 397.82 | 323.56 / 323.66 | 276.34 / 276.11 | 309.38 / 308.70 | 262.27 / 262.20 | 174.04 / 174.00 |
| v3 | 280.57 / 280.48 | 395.65 / 396.98 | 321.34 / 322.10 | 274.30 / 274.72 | 307.69 / 307.47 | 260.17 / 259.75 | 173.44 / 173.39 |
| v3 + cd | 282.51 / 283.26 | 398.60 / 398.55 | 325.56 / 324.76 | 277.36 / 276.79 | 310.02 / 309.58 | 262.23 / 262.54 | 174.35 / 174.24 |

v3 alone is 0.6% slower; with the deferred commit +0.3% (prose +0.4, code +0.2, conv +0.4, sampled +0.3). Consistent but
under the 0.5% bar: **not kept** (default off from x45; the code stays behind the switches).

**x42: the shared expert's down projection before the wait (XWF) and k_gdn_post fused (GDNPF)**, 2x2, twice:

| XWF / GDNPF | plain | prose | code | conv | prose T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 0 | 201.15 / 200.65 | 282.63 / 282.63 | 398.04 / 399.63 | 324.41 / 324.82 | 276.40 / 276.48 | 309.72 / 310.26 |
| 1 / 0 | 197.07 / 197.26 | 285.95 / 286.63 | 404.26 / 404.31 | 328.85 / 328.40 | 280.60 / 280.26 | 313.37 / 313.47 |
| 0 / 3 | 200.95 / 200.94 | 283.26 / 283.26 | 398.28 / 398.09 | 324.85 / 324.83 | 277.17 / 277.33 | 309.43 / 309.93 |
| 1 / 3 | 196.69 / 197.55 | 287.22 / 287.42 | 403.96 / 404.05 | 329.19 / 328.74 | 280.64 / 279.72 | 313.95 / 313.71 |

XWF: drafting +1.2-1.4% everywhere, plain steps -2.0% (the plain step's 3070 wait is shorter than the shared down
kernel it now waits behind). From x45 `MODELATOR_XWF` is a bit mask (1 verify passes, 2 plain steps; x42's "1" is 3
now) and the default is 1: **kept for verify passes**. GDNPF: +0.2% prose, the rest within +-0.1%: **not kept**
(default 0 from x45).

**x43: host time between passes** (`MODELATOR_HOSTGAP=1`: events around each graph launch; main-GPU graph time against
the wall time a pass, second repeat): plain 0.040 ms a step (0.8%), prose 0.058 (0.8%), code 0.071 (0.7%), conv 0.059
(0.8%), prose / conv T 0.6 0.058 / 0.065 (0.7%). The host is not where time goes; device-side loops over passes
(GOAL's "fewer host round trips") are worth at most ~0.8%. Closed.

**x43: MTPKVB bracket** (0 / 1 / 2 / 1 / 0 / 1, second of two repeats; mode 1 averaged over three):

| MTPKVB | plain | prose | code | conv | prose T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 196.52 | 287.75 | 406.02 | 329.63 | 281.28 | 315.06 |
| 1 | 196.22 | 290.57 | 410.65 | 332.82 | 284.67 | 318.50 |
| 2 | 197.34 | 287.41 | 404.56 | 329.00 | 280.40 | 313.53 |

Mode 1: drafting +1.0% (prose), +1.1% (code), +1.0% (conv), +1.2 / +1.1% sampled; plain flat. x44's mode 3 (verify as
1, plain as 2) against 1, bracketed 1 / 3 / 1 / 3: plain 197.43 / 197.17 against 196.35 / 196.10 (+0.6%), drafting
equal (prose 290.93 / 290.13 against 290.86 / 290.19, code 411.10 / 410.75 against 409.96 / 410.41, conv 332.84 /
333.25 against 332.86 / 332.99). **Mode 3 kept** (default from x45).

**x44: the sketched greedy LM head** (`MODELATOR_LMSK`, section 43). Probe (the exact head decides, every check passes
as before with the drafts reading the full sketch through the draft map), greedy drafting on eight prompts (prose, code,
conv, struct, chat_code, chat_edit, chat_en, chat_zh), plain prose and chat_en, 8K and 31K prompts: 13,738 argmax
decisions. The exact argmax's coarse value lies below the coarse maximum by at most 8.00 (p99 0.25-4.75, p99.9
5.50-7.75 a prompt); its coarse rank is 0 for 71-99% of a prompt's tokens and always below 512. Rows within the delta of the coarse maximum
(mean / max over a prompt's tokens): delta 6: 2-105 / 97-8535, delta 8: 7-869 / 840-78876, delta 12: 1059-23844 /
85783-248032. With delta 8 no decision of the probe would have changed (0 keys differ).

Greedy A/B against the exact head (MTPKVB 1, second of two repeats; LMSK 0 runs bracket the others):

| LMSK | plain | prose | code | conv |
|---|---:|---:|---:|---:|
| 0 | 196.10 / 196.38 / 196.35 | 290.59 / 290.91 / 290.86 | 410.16 / 410.82 / 409.96 | 332.35 / 332.97 / 332.86 |
| 8 | 213.30 / 213.39 | 306.64 / 305.94 | 427.44 / 427.01 | 349.79 / 350.20 |
| 6 | 213.67 | 305.07 | 427.41 | 343.59 |
| 12 | 212.33 | 304.11 | 426.04 | 348.23 |

Delta 8: plain +8.7%, prose +5.3%, code +4.0%, conv +5.2%; long context (gen 300) 8K 303.55 against 290.64 (+4.4%),
31K 307.94 against 293.07 (+5.1%), plain 31K 188.43 against 175.06 (+7.6%); prefill unchanged (2556 / 2258 tok/s).
Sampled prose (exact head; the drafts read the full sketch): 283.32 against 284.22 (-0.3%). Token ids against LMSK 0
over 1200 tokens: delta 8 and 12 identical on all 12 compared runs (plain prose, prose, code, conv, twice); delta 6
differs at token 727 (prose), 540 (code) and 196 (conv): too narrow.

Quality gate (`quality.py`, `runs/ref_long_small.npz`, 249 positions; the dumped logits are the head's: exact within the
delta, coarse elsewhere):

| | mean KL | median KL | top-1 agree |
|---|---:|---:|---:|
| exact head (LMSK 0, = x29) | 0.1287 | 0.0354 | 205 / 249 |
| delta 6 | 0.2321 | 0.1158 | 205 / 249 |
| delta 8 | 0.1606 | 0.0653 | 205 / 249 |
| delta 12 | 0.1295 | 0.0355 | 205 / 249 |

Top-1 agreement is unchanged at every delta; the KL rises because the rows outside the band carry coarse logits, which
greedy decoding never reads but the gate's metric does. Delta 12 is within 0.6% of the reference KL, not at or below
it. The gate as written is not met, so **LMSK stays opt-in (default 0)**; making it the greedy default is the user's
call.

**x37: draft rule sweep** (build_x36 defaults, one run each against four of the server rule; tok/s):

| rule (drafts / p_draft / p_verify) | geomean | prose | code | conv | prose T 0.6 | conv T 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| 6 / 0.95 / 0.6 (server) | 329.7 | 281.0 | 395.7 | 322.4 | 276.2 | 309.4 |
| 6 / 0.9 / 0.6 | 333.3 | 280.4 | 404.9 | 326.2 | 271.3 | 306.9 |
| 6 / 0.85 / 0.6 | 332.7 | 278.8 | 407.9 | 323.9 | 265.6 | 301.4 |
| 6 / 0.8 / 0.6 | 332.4 | 275.4 | 406.8 | 327.7 | 261.7 | 298.4 |
| 6 / 0.9 / 0.5 | 332.8 | 277.9 | 405.7 | 326.8 | 268.9 | 307.4 |
| 6 / 0.9 / 0.7 | 333.1 | 281.1 | 404.3 | 325.1 | | |
| 7 / 0.85 / 0.6 | 333.8 | 277.8 | 407.5 | 328.6 | | |
| 6 / 0.7 / 0.6 | 329.0 | 274.0 | 402.8 | 322.8 | | |
| 6 / 0.6 / 0.4 | 320.0 | 260.5 | 394.1 | 319.1 | | |

Greedy: 0.9 / 0.6 and 7 / 0.85 / 0.6 +1.1-1.2% (code +2.3-3.0%, prose -0.2-1.1%); sampled: every looser rule is slower
(-1.8% prose at 0.9). x45b confirms the greedy pair on the x45 defaults with repeats before the server's greedy rule
changes (sampled would keep 0.95).

**x45 defaults** (from the above): MTPKVB 3, XWF 1 (verify passes), GDNPF 0, GDNV3 / GDNCD off, LMSK 0. Gate:
`runs/gate_build_x45.log`.
