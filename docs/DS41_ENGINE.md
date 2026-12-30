# DeepSeek-V4.1-Flash (`ds41`) engine: design & benchmarks

Target: **DeepSeek-V4.1-Flash-1214** (`peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF`, **`Maya-S` IQ2_XXS**, 5 shards = **310.6 GB**) + **`dspark-xs2.bin`** (**4.25 GB** parallel block-5 speculative drafter) on this PC (`Intel i5-13500` 6P+8E = 20 threads, `64 GB DDR5-6400`, `RTX 5070 Ti 16 GB` GPU 0 at PCIe Gen 5 x16, `RTX 3070 8 GB` GPU 1 at PCIe Gen 4 x4, `Samsung 990 PRO` on `D:`, `Samsung 970 EVO Plus` on `F:`).

Bar to beat, official `tandem.cpp` baseline (2026-12-21, RTX 5070 Ti + RTX 3070 + 64 GB RAM + full 161.28 GB `F:` Engram, `-fit on -c 4096 -t 16`):
- **Prompt prefill (`pp511`):** `5.24 tok/s` (`97.5 s`, `190.7 ms/tok`; `33-tok` chat prompt: `1.04 tok/s`).
- **Decode (`tg64`, C++20 prompt):** `2.44 tok/s` (`410.3 ms/tok`; `Paris` 5 toks: `1.57 tok/s`).

**Whizzfer `ds41` final results on PCIe Gen 5 (`47–52.3 GB/s` H2D, full 161.28 GB Engram ON, zero-warning build `build_ds41\ds41_run.exe`):**
- **Prompt prefill (`100% exact top-6`):** **`788.6–828.2 tok/s`** at 16,384 tokens (`19.78–20.78 s`, **`150–158x`** vs `tandem.cpp`!) and **`293.3 tok/s`** at 4,096 tokens (`13.96 s`, **`56.0x`**). Dense Tensor Core ceiling (`--no-experts`): **`2,441.3 tok/s`**.
- **Decode (`100% exact top-6`, default `--host-skip 0.0`, `KL = 0.000014` vs CPU-only):**
  - **Code (`p_code_nb`):** **`25.68 tok/s`** accepted / **`37.26 tok/s`** verified (`26.84 ms/tok`, **`10.5x`** accepted / **`15.3x`** verified vs `tandem.cpp`).
  - **Math (`p_math_nb`):** **`18.92 tok/s`** steady / **`36.89 tok/s`** verified (`27.11 ms/tok`).
- **Decode (opt-in `--host-skip 0.18` sweet spot, OFF by default, `KL = 0.00039`, fluent C++20 + fluent Math):**
  - **Code (`p_code_nb`):** **`46.0–53.40 tok/s`** steady accepted (**`72.28–74.59 tok/s`** verified, **`21.9x`** vs `tandem.cpp`!).
  - **Math (`p_math_nb`):** **`42.25 tok/s`** steady accepted (**`69.93 tok/s`** verified!).

---

## Measured hardware limits & 64 GB RAM physics

| Resource / Parameter | Measured / Exact Value |
|---|---|
| Model architecture | DeepSeek-V4.1-Flash-1214: 40 MoE layers, 384 routed experts/layer (`15,360` total), top-6 (`sigmoid` + bias, norm), 1 shared expert, MLA/MQA (`n_kv_heads=1`, `64` Q heads), ratio-2 KV compressor, Lightning Indexer (`candidate_source_layer=20`), Engram (`256` dims x `768,022,850` Q6_K rows) |
| Expert footprint (`IQ2_XXS`) | `9.12 MB` aligned (`EXP_ALIGNED`) per expert -> `140.1 GB` across all 15,360 routed experts |
| Dense weights + LM head | `~9.2 GB` resident on RTX 5070 Ti (`dev0`) |
| `dspark-xs2.bin` drafter | `4.25 GB` (3 layers, parallel block-5 drafting), 100% resident on RTX 3070 (`dev1`) |
| GPU 0 (`RTX 5070 Ti`) pinned H2D | **`46.6–52.3 GB/s`** (PCIe Gen 5 x16; `0.174 ms/expert`) |
| GPU 1 (`RTX 3070`) pinned H2D | **`6.4 GB/s`** (PCIe Gen 4 x4) |
| DDR5-6400 CPU roof (`PLANAR3` / `parallel_memcpy`) | **`78.3 GB/s`** (`PLANAR3`, `0.191 ms/exp`) / **`~65 GB/s`** (`parallel_memcpy`, `0.14 ms/exp`) |
| Windows WDDM DMA-pinning ceiling (64 GB RAM) | **`~22.4 GB`** safe pinned host RAM alongside `22.4 GB` dual-GPU VRAM (`~48 GB` shared WDDM commit roof) |
| Dual-NVMe IOCP (`D:` 990 PRO + `F:` 970 EVO Plus) | **`9.1 GB/s`** aggregate unbuffered `OVERLAPPED` streaming (`D:` ~6.5 GB/s + `F:` ~2.6 GB/s) |

### Why 100% exact decode caps at ~37 tok/s verified (~26 tok/s accepted) on 64 GB RAM
With `64 GB` host RAM + `24 GB` VRAM, up to **`6,008` of `15,360` experts (`39.1%`)** stay resident, yielding a clean 3-part per-step floor at `NT = 6` (`6` verified tokens per step):
1. **Dense + DSpark:** `~32 ms` (40 CUDA-graphed dense layers) + `~11–12 ms` (1-graph DSpark) = **`~44 ms/step`** (`135 tok/s` ceiling).
2. **Unpinned RAM tail (`22..46 GB`):** WDDM caps `cudaHostRegister` at `~22.4 GB` once both GPUs hold `22.4 GB` VRAM, so the top `2,456` RAM experts fly over `52 GB/s` PCIe Gen 5 while the colder `2,585` RAM experts run on 18-thread CPU AVX2 (**`~37–48 ms/step`**).
3. **Dual-NVMe SSD misses (`6.6–6.9%`):** `~60` unique cold experts/step = `550 MB / 9.1 GB/s` = **`~50 ms/step`** hard NVMe physics floor.

Sum = **`~140–160 ms/step` -> `37 tok/s` verified (`~25–26 tok/s` accepted at 75–81% DSpark)**. Stepping up to `128 GB` RAM removes the `50 ms/step` SSD floor and doubles WDDM commit headroom (pinning all RAM experts at 52 GB/s Gen 5 -> `~55–60 tok/s` accepted 100% exact). On 64 GB RAM today, opt-in `--host-skip 0.18` (`KL = 0.00039`) cuts SSD misses to `1.8–3.3%` and hits **`46–53.4 tok/s` steady (`72–75 tok/s` verified)** immediately.

### Disk & asset layout

- **`D:\LLM\ds41-maya-s\` (Samsung 990 PRO):**
  - `DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-0000[1..4]-of-00005.gguf` (`149.3 GB` — all dense tensors + 15,360 routed experts)
  - `dspark-xs2.bin` (`4.25 GB`), `dspark-xs2.json`, `tokenizer.json`, `config.json`
- **`F:\LLM\ds41-maya-s\` (Samsung 970 EVO Plus):**
  - `DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00005.gguf` (`161.28 GB` — joined `per_layer_token_embd.weight` Q6_K Engram table)
  - `cold_stripe_f.bin` (`27.38 GB` — 3,000 cold routed experts mirrored across all 40 layers via `--build-stripe-f` for `9.1 GB/s` concurrent `D:` + `F:` streaming)

---

## Architecture (`src/ds41/`)

### 1. Three-tier expert hierarchy & Gen-5 auto-dispatch
1. **Tier 1 — Dual-GPU VRAM (`dev0` RTX 5070 Ti + `dev1` RTX 3070):**
   - Dense weights + KV/compressor buffers + `--reserve0` headroom sit on GPU 0 (`618–689` VRAM experts with DSpark; `704` without).
   - GPU 1 holds `dspark-xs2.bin` (`4.25 GB`) + `dev1_reserve_mb = 600` (prevents WDDM GDDR6 paging) + `289` hot experts (`744` without DSpark -> `1,448` total VRAM experts).
   - **Online RAM<->VRAM LFU swap (`--no-vram-swap` to disable):** automatically promotes live topic-hot experts between steps; optional warm-start via `--hot-file <int32[40][384]>`.
2. **Tier 2 — DDR5-6400 RAM (`--ram-gb 44..46`, auto-selected by startup H2D probe):**
   - **PCIe Gen 5 (`h2d_bw >= 20 GB/s`, default):** compact `IQ2_XXS` (`ram_mode = 0`, `4,822–5,041` slots in 44–46 GB, `22.4 GB` DMA-pinned for `52 GB/s` GPU 0 + remaining pageable for 18-thread CPU AVX2).
   - **Low PCIe BW (`h2d_bw < 20 GB/s`, fallback):** **100.000% bit-exact `PLANAR3`** (`102 B / 256` weights, SWAR 65x `uint64_t` LUT packer, saturating DDR5-6400 at **`78.3 GB/s`** / `0.191 ms/exp`).
3. **Tier 3 — Dual-NVMe IOCP (`ds41_io.cpp`) + Streaming IOCP->GPU 0:**
   - Unbuffered (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) async I/O completion ports reading `D:` shards 1-4 and `F:` `cold_stripe_f.bin` concurrently (`9.1 GB/s`) into DMA-pinned `stage_mem`.
   - **One-by-one IOCP streaming (`wait_next_staged`):** on PCIe Gen 5, each completed SSD expert is immediately fired from pinned `stage_mem` onto GPU 0's `s0_cpy` stream at `52 GB/s` while the remaining NVMe reads stay in flight — eliminating CPU SSD compute completely.
   - **Engram async IOCP (`F:` shard 5):** overlapped with Layer 0 (`0.3 ms/step` decode; `0.27 s` deduplicated for 16K prefill).

### 2. Decode path: Full CUDA Graphs + 6-Slot 2-Stream Gen-5 Ring + 1-Graph DSpark
- **40-layer main CUDA Graphs (`NT = 1..6`):** Every dense layer is captured into CUDA Graphs with device-side `d_step_pos` and split `ev_routes` so `shexp_g` overlaps 100% with GPU 0 `s0_cpy`, GPU 1 `s1`, CPU AVX2, and Dual-NVMe IOCP. Dense floor (`--no-experts`, `NT=1`): **`55.13 tok/s`** (`18.14 ms/tok`).
- **6-slot 2-stream GPU 0 H2D ring (`DEC_RING = 6`, `54.7 MB`):** Dedicated `s0_cpy` stream blasts up to 6 experts continuously at `52 GB/s` overlapped with `shexp_g`, `n_g0` VRAM experts, and `k_iq2_experts_gu/dn` compute on `s0`, while 18 OS-scheduled AVX2 threads (`CONDITION_VARIABLE` + `seq_cst` Dekker spin wakeup) compute the remaining ~25% RAM experts in parallel. GPU 1 stays strictly VRAM-only on Gen 5 (avoiding 1.42 ms PCIe x4 stalls).
- **Single-graph DSpark (`ds_all_g` on RTX 3070):** All 3 DSpark layers + GPU-side routing (`k_dspark_build_jobs`) execute in **one CUDA Graph** (`8.0–12.0 ms/step`), drafting 5 tokens in parallel and verifying 6 at once with exact ratio-2 compressor rollback (`dspark_sync_main`).
- **Opt-in tail pruning (`--host-skip`, default `0.0` = OFF):** Never skips VRAM experts or the top-1 expert; only skips host (RAM/SSD) tail experts with weight `< thresh` and renormalizes retained weights to the exact original top-6 sum.

### 3. Batched layer-major prefill (`prefill` in `ds41_engine.cu`)
- **Full-rate Tensor Core prefill (`2,441 tok/s` dense ceiling):** `CUBLAS_COMPUTE_16F` (176 TFLOPS on RTX 5070 Ti) for `nc > 64` and exact `CUBLAS_COMPUTE_32F` accumulation for `nc <= 64`, plus `CUBLAS_COMPUTE_32F_PEDANTIC` router GEMM, batched FP16 MQA Attention (`batch=64`, `AMICRO=512`), and Tensor Core Lightning Indexer (`3,263 ms -> 512 ms`).
- **Gen-5 GPU-1 bypass + 4-slot H2D ring + 18-thread `parallel_memcpy`:** At `CHUNK >= 2048` on Gen 5, skipping RTX 3070 saves `~2.1 s` of `6.4 GB/s` PCIe x4 activation copies (`167 MB` H2D + D2H/layer) and `~150 ms` of GPU 0 D2H; unpinned RAM experts bounce through a 4-slot pinned ring via `cpu_pool.parallel_memcpy` (~65 GB/s).

---

## Verified benchmarks (2026-12-21, full 161.28 GB Engram ON)

### 1. Official `tandem.cpp` baseline (`-fit on -c 4096 -t 16`)

| Workload | Time | Speed |
|---|---:|---:|
| Prompt prefill (`pp511`) | `97,469.7 ms` | **`5.24 tok/s`** |
| Prompt prefill (`33 tok` C++20) | `31,664.2 ms` | **`1.04 tok/s`** |
| Decode (`tg64`, C++20) | `25,845.9 ms` (`63` toks) | **`2.44 tok/s`** |
| Decode (`Paris`, 5 toks) | — | **`1.57 tok/s`** |

### 2. Whizzfer `ds41` Prompt Prefill Scaling (`100.0%` Exact Top-6 + Full `F:` Engram + `cold_stripe_f.bin`)

| Prompt Length | Mode / Flags | Chunk | Breakdown (`eng / dense / ram / ssd / warm`) | Total Time | Speed | vs `tandem.cpp` |
|---|---|---:|---|---:|---:|---:|
| `512` (`p_pp512`) | Gen 1.1 (`40 GB PLANAR3`) | 512 | `0.10s / 0.63s / 2.20s / 7.86s / 0.18s` | `11.48 s` | `44.6 tok/s` | `8.5x` |
| `2,048` (`p_pp2048`) | Gen 1.1 (`15 GB IQ2`) | 2048 | `0.12s / 1.33s / 1.40s / 11.73s / 0.09s` | `15.30 s` | `133.9 tok/s` | `25.6x` |
| **`4,096` (`p_pp4096`)** | **Gen 5 (`40 GB IQ2`, default `reserve0=960`)** | **4096** | **`0.15s / 1.73s / 1.84s / 9.65s / 0.02s`** | **`13.96 s`** | **`293.3 tok/s`** | **`56.0x`** |
| `8,192` (`p_pp8192`) | Gen 1.1 (`15 GB IQ2 --reserve0 1850`) | 8192 | `0.19s / 4.60s / 1.95s / 13.58s / 0.09s` | `21.68 s` | `377.8 tok/s` | `72.1x` |
| `16,384` (`p_pp16384`) | Gen 1.1 (`15 GB IQ2 --reserve0 3250 --reserve1 700`) | 16384 | `0.26s / 9.29s / 2.42s / 14.67s / 0.09s` | `28.76 s` | `569.6 tok/s` | `108.7x` |
| **`16,384` (`p_pp16384`)** | **Gen 5 (`40 GB IQ2 --reserve0 3250 --reserve1 700`)** | **16384** | **`0.27s / 6.41s / 2.36s / 10.77s / 0.02s`** | **`19.78–20.78 s`** | **`788.6–828.2 tok/s`** | **`150.5–158.1x`** |
| `16,384` (dense floor) | `--no-experts --no-engram --no-dspark` | 16384 | `proj=1.47s idx=0.51s attn=2.26s o=1.28s ffn=0.86s` | `6.71 s` | **`2,441.3 tok/s`** | — |

### 3. Whizzfer `ds41` Decode Performance on PCIe Gen 5 (`47–52.3 GB/s`)

#### 100.0% Exact Top-6 Decode (Default `--host-skip 0.0`)

| Workload | Config | Accepted Speed | Verified Speed | Notes | vs `tandem.cpp` |
|---|---|---:|---:|---|---:|
| Dense floor (`NT=1`) | `--no-experts --no-dspark` | **`55.13 tok/s`** | — | `18.14 ms/tok`, 40 CUDA graphs | — |
| `p_code_nb` (C++20) | Gen 5 (`44 GB IQ2`, DSpark ON, `hot_code.bin`) | **`25.68 tok/s`** (`25.42` steady) | **`37.26 tok/s`** | `26.84 ms/tok`, `67–81%` DSpark, `6.6%` SSD | **`10.5x`** (`15.3x` ver) |
| `p_code_nb` (C++20) | Gen 1.1 (`44 GB IQ2`, `--no-dspark`) | `21.31 tok/s` (`22.20` steady) | — | `1,455` VRAM (80.6% VRAM hit, `0.4%` SSD) | `9.1x` |
| `p_math_nb` (Math) | Gen 5 (`46 GB IQ2`, DSpark ON, `hot_multi.bin`) | **`18.92 tok/s`** steady | **`36.89 tok/s`** | `27.11 ms/tok`, `6.9%` SSD, exact LaTeX | **`7.8x`** (`15.1x` ver) |

#### Opt-In `--host-skip` Quality & Speed Audit (`46 GB IQ2`, DSpark ON)

`--host-skip` is **OFF by default (`0.0`)**. It never skips VRAM experts or the top-1 expert, and renormalizes retained weights to the exact original top-6 sum.

| `--host-skip` | Code Steady Accepted (Gen 5) | Code Verified (Gen 5) | Code KL (`P_ex \|\| P`) | Math Steady Accepted (Gen 5) | Math Verified (Gen 5) | Measured Output Quality |
|---|---:|---:|---:|---:|---:|---|
| `0.0` (Default Exact) | `25.42 tok/s` | `37.26 tok/s` | `0.00001` | `18.92 tok/s` | `36.89 tok/s` | 100% exact (`KL=1.4e-5` vs CPU-only) |
| `0.14` (Gen 1.1 ref) | `25.40+ tok/s` | `36.75+ tok/s` | `0.00093` | `21.34+ tok/s` | `44.78+ tok/s` | Exact C++20 + clean LaTeX math |
| **`0.18` (Sweet spot)** | **`46.0–53.40 tok/s`** | **`72.28–74.59 tok/s`** | **`0.00039`** | **`42.25 tok/s`** | **`69.93 tok/s`** | Clean C++20 + fluent step-by-step math |
| `0.25` (Gen 1.1 ref) | `45.17+ tok/s` | `61.74+ tok/s` | `0.00287` | `25.31+ tok/s` | `62.36+ tok/s` | Clean C++20; Math terse (`730/140->5.25`) |
| `1.0` (VRAM + Top-1) | `52.85 tok/s` (Gen 1.1) | `77.82 tok/s` (Gen 1.1) | `0.00111` | `28.02 tok/s` (Gen 1.1) | `67.41 tok/s` (Gen 1.1) | Clean C++20 (`requires`); Math terse |

---

## Exactness verification (full 161.28 GB Engram ON)

- **Gen-5 GPU 0 decode vs CPU-only reference (`p_code_nb` step 0):** **`KL = 0.000014`** (`1.4e-5`), identical top-5 logits and greedy token stream (`9854 85525 201 6201 818`).
- **`Paris` (`"The capital of France is"`, 5 tokens):** exact continuation `' Paris.<|endoftext|>'` matching `tandem.cpp`.
- **`C++20 SPSC ring buffer` (33-token chat prompt):** 64/64 generated tokens character-for-character identical to `tandem.cpp`, and DSpark ON vs `--no-dspark` verified bit-identical.
- **`Math` (Chicago/NY train word problem, 45 tokens):** exact step-by-step LaTeX derivation (`60t + 80(t-1) = 790`).
- **Long-context prefill (`pp2048` / `pp4096` / `pp8192` / `pp16384`):** identical greedy `next_tok = 11` and continuation `11 16354 260 223 7833 2364 6618 ...` with up to `93.3–100.0%` DSpark draft acceptance.

---

## Build & usage

### Build (`build_ds41.bat`)
```bat
D:\Repos\modelator\build_ds41.bat
```
Compiles `src\ds41\*.cpp` (`/O2 /arch:AVX2 /std:c++17`) and `src\ds41\ds41_engine.cu` (`sm_86` + `sm_120`, CUDA 13.4) cleanly with zero warnings into `D:\Repos\modelator\build_ds41\ds41_run.exe`.

> **PATH note:** Ensure `D:\Tools\cuda-13.4-win\bin` is in `PATH` before launching `ds41_run.exe`.

### Build Dual-NVMe `F:` cold stripe (one-time, already generated at `F:\LLM\ds41-maya-s\cold_stripe_f.bin`)
```bat
build_ds41\ds41_run.exe --build-stripe-f F:\LLM\ds41-maya-s\cold_stripe_f.bin --stripe-count 3000
```

### Recommended runs (PCIe Gen 5)
```bat
:: 1. 100% exact decode (compact 44-46 GB IQ2 RAM + DSpark + Dual-NVMe -> 25.7 tok/s acc / 37.3 tok/s verified)
build_ds41\ds41_run.exe --stripe-f F:\LLM\ds41-maya-s\cold_stripe_f.bin --reserve0 400 --ram-gb 46 --prompt-file prompt.ids --gen 128

:: 2. Opt-in high-speed sweet spot (--host-skip 0.18, KL 0.00039 -> 46-53.4 tok/s steady / 72-75 tok/s verified!)
build_ds41\ds41_run.exe --stripe-f F:\LLM\ds41-maya-s\cold_stripe_f.bin --reserve0 400 --ram-gb 46 --host-skip 0.18 --prompt-file prompt.ids --gen 128

:: 3. 4K exact prefill (293.3 tok/s, default reserve0=960)
build_ds41\ds41_run.exe --stripe-f F:\LLM\ds41-maya-s\cold_stripe_f.bin --ram-gb 40 --prompt-file pp4096.ids --gen 16

:: 4. 16K exact prefill (788.6-828.2 tok/s!)
build_ds41\ds41_run.exe --stripe-f F:\LLM\ds41-maya-s\cold_stripe_f.bin --ram-gb 40 --reserve0 3250 --reserve1 700 --prompt-file pp16384.ids --gen 16
```

## Code

`src/ds41/` (`ds41_load.h`, `ds41_load.cpp`, `ds41_io.h`, `ds41_io.cpp`, `ds41_iq2.h`, `ds41_cpu.h`, `ds41_cpu.cpp`, `ds41_kernels.cuh`, `ds41_engine.h`, `ds41_engine.cu`, `ds41_main.cpp`), built by `build_ds41.bat` into `build_ds41\ds41_run.exe`.
