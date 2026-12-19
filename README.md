# whizzfer

Bespoke, single-user CUDA inference engines, OpenAI-compatible multi-deployment gateway, and native desktop app for
running frontier local models on one desktop PC (reference rig: **RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB DDR5,
Windows & Linux x64**) — reading official weights directly, pushing **128K–256K contexts**, **multi-token speculative
decoding**, **asymmetric dual-GPU + RAM offloading**, and **5-way agentic KV caching**:

- **[Muse Glimmer 1.5 (30B NVFP4)](#muse-glimmer-15-30b-nvfp4)** — custom `mg` engine reading Meta's official QAT NVFP4
  safetensors directly with **5-layer DFlash-2 16-token block speculative decoding** (up to **183 tok/s** on parallel
  tool calls, **1.90× `llama.cpp`**; **105–128 tok/s** on code, math & 123K context), **3.7 KB/tok** unit-scale NVFP4
  global KV (**256K fits in 17.1 GB VRAM**), and streaming `<atem:function_calls>` tool parsing.
- **[Mistral 5 Nano (95B-A7B)](#mistral-5-nano-95b-a7b)** — custom `m5` engine fitting a **63 GB MoE** into **24 GB
  VRAM + 64 GB RAM** with zero re-quantization (**129 tok/s** decode = **4.8× `llama.cpp`**, **2,456 tok/s** prefill =
  **2.6× `llama.cpp`**, **78–88 tok/s at 123K context** via packed FP8 KV + native DSA top-2048 sparse attention, and
  **99.97%** warm KV+SSM cache reuse).
- **[Qwen4-35B-A3B](#qwen4-35b-a3b)** — custom MoE + MTP + Vision engine (**209–254 tok/s** decode, **234–237 tok/s**
  at 122K context, **99.96%** warm cache hit in `114 ms`).
- **[Native Desktop App & Multi-Deployment Control Plane](#desktop-app)** — self-contained portable **Windows** &
  **Linux x64** builds (Direct3D11/GPUI on Windows, GTK 4 on Linux, plus headless `./whizzfer-server`) bundling all
  three CUDA engines, an isolated Python 3.12 runtime, OpenAI `/v1` API with API-key auth, live KV session inspector,
  deep per-deployment tuning, and resumable Hugging Face downloads.

## Desktop App

![Whizzfer control plane running Muse Glimmer 1.5 with live dual-GPU allocation, OpenAI /v1 endpoint snippets, and multi-deployment management](docs/desktop-app.png)

Built with [Native Shell (`nsh`)](https://nsh.dev) (native Direct3D11/GPUI rendering on Windows, GTK 4 on Linux, and a
Rust host supervisor), the desktop app bundles the OpenAI-compatible gateway and manages **Muse Glimmer 1.5**,
**Mistral 5 Nano**, and **Qwen4-35B-A3B** from a single self-contained portable folder:

- **Zero-console bundled server & multi-deployment gateway:** spawns an isolated portable Python 3.12 runtime
  (`runtime/python/`) tied to the host lifecycle (Win32 Job Object / Linux process group), routing requests by
  deployment name over `http://127.0.0.1:8092/v1` with optional API keys and live per-session KV cache telemetry.
- **Model Hub & Resumable Downloads:** download official Meta NVFP4 safetensors, Mistral 5 Nano safetensors, or
  Qwen4-35B-A3B GGUFs straight from Hugging Face with live throughput/ETA, pause/resume (`.part` HTTP Range), and drive
  space checks, or scan existing local model folders.
- **Deep Live Customizability & Playground:** live-tunable speculative drafting lengths & confidence gates, reasoning
  effort, exact sampling parameters, context size, GPU splits, and CPU offload budgets — alongside streaming chat with
  collapsible reasoning, inline blue draft-token highlighting, and live GPU utilization/VRAM charts.

![Whizzfer Models hub showing Qwen4-35B-A3B, Mistral 5 Nano, and Muse Glimmer 1.5 with live dual-GPU fit checks](docs/desktop-models.png)

### Download & Install

Grab the latest prebuilt Windows or Linux x64 release from **[GitHub Releases](https://github.com/WhizzleWhizzle/whizzfer/releases)** — no Python, Rust, or CUDA Toolkit installation required (only an up-to-date NVIDIA GPU driver):

- **Windows x64:**
  - **`Whizzfer-vX.Y.Z-Windows-x64-Setup.exe`** — Recommended per-user installer (Start Menu & Desktop shortcuts, clean uninstaller).
  - **`Whizzfer-vX.Y.Z-Windows-x64-Portable.zip`** — Extract anywhere and run `WhizzferDesktop\Whizzfer.exe`.
- **Linux x64:**
  - **`Whizzfer-vX.Y.Z-Linux-x64-Portable.tar.gz`** — Portable archive with both the native GTK 4 desktop app (`./Whizzfer`), headless server (`./whizzfer-server --host 0.0.0.0 --port 8093`), and one-command launcher installer (`./install.sh`).

Releases are built automatically by [`.github/workflows/release.yml`](.github/workflows/release.yml) on any `v*` tag push (e.g. `git tag v1.0.0 && git push origin v1.0.0`) or manually via **Actions -> Release Whizzfer Desktop -> Run workflow**.

### Build from source

**Windows** (requires CUDA 12.8+, VS 2022 C++ Build Tools, and `nsh` from `https://nsh.dev` for the desktop package):

```powershell
.\build.bat            # Qwen4 engine (build\whizzfer.dll + whizzfer.exe)
.\build_m5.bat         # Mistral 5 Nano engine (build_m5\m5.dll + m5.exe)
.\build_mg.bat         # Muse Glimmer 1.5 engine (build_mg\mg.dll + mg.exe)
.\build_desktop.bat    # package dist\WhizzferDesktop\Whizzfer.exe
```

**Linux x64** (Ubuntu 24.04+ / Fedora 40+ / Arch / WSL2, CUDA 12.8+):

```bash
./build.sh && ./build_m5.sh && ./build_mg.sh
./build_desktop.sh     # or --server-only for headless GPU servers (no GTK 4 required)
```

---

## Muse Glimmer 1.5 (30B NVFP4)

![Muse Glimmer 1.5 (30B NVFP4) on one desktop PC: up to 183 tok/s parallel tools (1.90x llama.cpp), 128 tok/s at 123K context (1.58x llama.cpp), 3.7 KB/tok NVFP4 KV](docs/mg-hero-bench.png)

`mg` reads Meta's official quantization-aware-trained NVFP4 checkpoints directly — **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (16.6 GB) and its companion 5-layer DFlash-2 speculative drafter **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** (1.78 GB) — with **zero GGUF conversion** and native **QAT unit-scale NVFP4 global KV** (`3,744 B/tok`).

### Same-PC Benchmark vs `llama.cpp` (`b13002`, `--spec-type draft-dflash2`)

Measured on the exact same PC (**RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB DDR5, Windows**) and identical prompts (2026-12-19), comparing `whizzfer mg` on Meta's official NVFP4 safetensors against `llama.cpp` `b13002` on Meta's official GGUF (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `-ngl 99 -ngld 99 -fa on -ub 512 --spec-draft-n-ubatch 64`):

| Workload (same PC, same prompts) | `whizzfer mg` (Official NVFP4 + DFlash-2) | `llama.cpp` `b13002` (`INT4-Q4_K` + `draft-dflash2`) | Speedup |
|---|---:|---:|---:|
| **Parallel Tool Calls** (`get_weather` + `add_numbers`) | **183.1 tok/s** (10.46 tok/step) | 96.3 tok/s | **1.90×** |
| **123K Context · Warm Follow-up** (`122,907` tok, 99.98% hit) | **127.6 tok/s** (10.25 tok/step) | 80.7 tok/s | **1.58×** |
| **123K Context · Cold Decode** (`122,739` tok, 3/3 needles) | **116.6 tok/s** (8.22 tok/step) | 80.1 tok/s | **1.46×** |
| **Math Reasoning** (256 greedy tok) | **110.2 tok/s** (6.38 tok/step) | 81.3 tok/s | **1.36×** |
| **Code Generation** (greedy / Meta `T=1.0, p=0.95, k=64`) | **105.3 / 105.2 tok/s** (5.9–6.2 tok/step) | 84.6 / 84.2 tok/s | **1.25×** |
| **4-Chat Average** (Code · Math · Explain · Story) | **75.9 tok/s** (`70.4` sampled) | 69.2 tok/s (`67.7` sampled) | **1.10×** |
| **Plain 1-tok Decode** (`--no-dflash` / `--spec-type none`) | 27.1 tok/s | **36.5 tok/s** | `llama.cpp` faster |
| **Prompt Prefill** (4K / 123K tokens) | 1,034 / 749 tok/s | **2,044 / 1,756 tok/s** | `llama.cpp` faster |
| **Total VRAM @ 128K** (with DFlash-2 loaded) | **16.5 GB** (`14.3 + 2.2 GB`; **256K fits in 17.1 GB**) | 19.0 GB (`12.4 + 6.6 GB`, `q4_0` KV) | **-2.5 GB VRAM** |

*Honest trade-off:* `llama.cpp` still leads on prompt prefill (`2,044` vs `1,034 tok/s` at 4K) and non-speculative 1-token decode (`36.5` vs `27.1 tok/s`) because `mg` currently unpacks NVFP4 into BF16 Tensor Cores (`W4A16`) rather than Blackwell native FP4 Tensor Cores. With DFlash-2 enabled, `mg` jumps up to **6.8×** over its plain floor and pulls **1.25×–1.90× ahead of `llama.cpp`** on code, math, 123K long-context follow-ups, and parallel tool calling while reading official NVFP4 weights directly.

In a live end-to-end **real `pi` coding agent** benchmark at 128K context (routed through Whizzfer's gateway with API-key auth and zero `compat` overrides), Muse Glimmer 1.5 solved 3 multi-file bugs and implemented a follow-up feature + unit tests in **56.3 s total** (**73.4 → 102.6 tok/s**, **85.2–86.6% KV reuse**, 0 API or tool errors).

### How `mg` works

![Fitting 30B NVFP4 + DFlash-2 + 256K Context across RTX 5070 Ti, RTX 3070, and zero-copy Host RAM](docs/mg-architecture.png)

- **Elastic asymmetric multi-GPU split + 963 MiB zero-copy RAM offload:** `embed_tokens` (202K vocab NVFP4) lives in mapped pinned host RAM (GPU reads only ~50 KB per 16-token block) and DFlash-2's `CandidateSelector` codebooks stay in host RAM — freeing **963 MiB** on GPU 0 so the engine automatically packs **45/7 layers** at 32K, **44/8 layers** at 128K, and **43/9 layers** at 256K onto the fast 845 GB/s GDDR7 RTX 5070 Ti with only a single hidden-state PCIe hop per pass. Loads directly from safetensors in **8.7–12.1 s**.
- **Coalesced `BK=128` NVFP4 Tensor Core GEMM & CUDA Graphs:** decodes FP4 E2M1 + block-16 FP8 scales via a 1 KB shared-memory lookup table with deferred FP32 block scaling into BF16 `mma.sync.m16n8k16` (a **3×** kernel speedup from `32 → 105+ tok/s`), running full CUDA graphs for `n=1` decode, `n=2..16` target verify, and `n=16` DFlash-2 drafting.
- **Exact DFlash-2 16-token block speculative decoding:** captures the 5 target hidden taps (`L1, 13, 25, 37, 49`), runs DFlash-2's dynamic causal conv + 5-layer attention + top-16 selector to propose 15 tokens in parallel, and verifies all 16 tokens in one target pass — **100% bit-identical** at `temperature=0` and mathematically exact **Leviathan speculative rejection sampling** at Meta's recommended `temperature=1.0, top_p=0.95, top_k=64` (seed-deterministic across cold/cached splits).
- **256K-ready hybrid KV & rollback-safe SWA:** 39 sliding-window layers use double-sized `SWA_RING=4096` (`2× SWA_WIN=2048`) so rejected 16-token verify blocks never overwrite live history; 13 global NoPE layers quantize directly into QAT unit-scale NVFP4 (**3,744 B/tok** → 673 MiB KV at 128K, 1.14 GB at 256K).

![Inside mg: custom NVFP4 kernels, 5-way agentic KV caching, and live engine customizability](docs/mg-deepdive.png)

- **All 5 agentic KV cache upgrades + streaming ATEM tool parser:** live measured cache hit rates of **100.0%** on exact retries (`14.5 ms`), **99.98%** at 123K with stripped reasoning (`375 ms`), **98.6%** across `A → B → A` RAM session swaps (`316 ms`), **94.7%** on short stripped-reasoning turns (`184 ms`), and **85–87%** in real `pi` sessions — paired with a char-by-char recipient-routed parser (`to=self` → `reasoning_content`, `to=commentary` → `content`, `to=<tool>` → `<atem:function_calls>` with verbatim whitespace & schema coercion).
- **Deep customizability (UI, JSON, CLI):** hot-swap `mg_max_drafts` (`0..15`), `mg_effort` (`low`/`medium`/`high`/`xhigh`), and `mg_temperature`/`mg_top_p`/`mg_top_k` **live without reloading**; tune `mg_ctx` (`2K..512K`), `mg_kv_fp4`, `mg_dflash`, `mg_gpu0_layers` (`-1` auto or manual pin), and `mg_pf_chunk` (`64..512`) per deployment.

---

## Mistral 5 Nano (95B-A7B)

![Mistral 5 Nano (95B-A7B) on one desktop PC: 129 tok/s decode (4.8x llama.cpp), 2,456 tok/s prompt (2.6x llama.cpp), zero precision loss](docs/m5-hero-bench.png)

The official checkpoint (**[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**) is 63 GB (48 GB of it routed experts: 512 MXFP4 experts per layer), so it cannot fit in 24 GB of VRAM. `m5` reads Mistral's original safetensors directly with zero lossy re-quantization, runs the model's exact quantization recipe (MXFP8 activations, FP8 KV cache, native DSA top-2048 sparse attention), and drives all three processors together:

| Same PC, same prompts | decode (tok/s) | prompt 559 / 2,000 tok (tok/s) | 123K ctx decode (tok/s) | precision: KL to reference |
|---|---:|---:|---:|---:|
| **whizzfer `m5`** (gated 3-draft MTP) | **129** (116–137) | **1,101 / 2,456** | **78–88** (`1,276` pf, 3/3 needles) | **0.0083** (quant on), **0.00000** (off) |
| **whizzfer `m5`** (`--no-draft`, 1 tok/step) | **93** (91–96) | **1,101 / 2,456** | — | **0.0083** (quant on), **0.00000** (off) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (Mistral 5 PR 35025, GGUF, `-ub 2048`) | 27 (25–28) | 426–458 / 946 (`375` default) | — | 0.015 |

Decode: four chat prompts (explanation 131.7–134.4, code 130.3–131.3, story 110.4–116.0, arithmetic 136.5–137.0 tok/s;
128.6 tok/s warm avg), 256 greedy tokens each (**4.8× `llama.cpp`**). Prompt: 559-token and 2,000-token prompts warm
(**2.4–2.6× `llama.cpp` `-ub 2048`**, **6.5×** vs default batch). Precision: next-token distributions over teacher-forced
tokens (`--batch-first 100`, positions 100–201) against the NumPy reference written from Mistral's model code
([ref_impl/mistral5_ref.py](ref_impl/mistral5_ref.py)). With the recipe's quantization on, `m5` matches the reference as
closely as the reference's own two paths match each other (KL 0.0083 vs 0.0087); with `--no-quant`, all 102/102 top-1
tokens agree with KL 0.00000 and median `max|dlogit| = 0.000`. Multi-draft MTP matches `--no-draft` bit-for-bit across
all 1,010 generated logit vectors of the four chat prompts.

### How `m5` works

![Fitting a 63 GB MoE into 24 GB VRAM across RTX 5070 Ti, RTX 3070, and 14-thread AVX-VNNI CPU](docs/m5-architecture.png)

- **Decode (`NT = 1..4` CUDA graphs on both GPUs + 14-thread AVX-VNNI CPU):** dense weights (with 133 BF16 matrices
  compressed **losslessly** into 12.25 bits, `6.13 -> 4.72 GB`, bit-exact verified on load), FP8 KV/GDP state, and the
  MTP layer live on the 5070 Ti. The `up` projections of the hottest 8,306 experts (~90% of picks at 32K; 7,735 = 87.7%
  at 128K) are split across the 5070 Ti and 3070; every expert's column-major `down` projection (~83–87% exact zeros
  after clamped squared ReLU!) and the remaining cold `up` parts stay in pinned RAM, where 14 CPU threads run exact
  integer AVX-VNNI `up`, multi-token column-shared sparse `down`, and fused weighted reduction directly into `slot->out`
  while the 5070 Ti runs the layer's mixer and shared expert. Confidence-gated multi-draft MTP verifies 1–3 drafts per
  step with 3-slot GDP rollback, **bit-identical** to plain greedy decoding.
- **Prompt processing (3-way hybrid GPU 0 + GPU 1 + CPU):** coalesced BF16 Tensor Core dense GEMMs, Flash-MQA
  attention, 3-stage parallel GDP scan, 32- and 64-pick BF16 Tensor Core MXFP4 expert GEMMs over an active-only `RC=6`
  VRAM ring, lossless 4.8× sparse activation staging from the 3070 over PCIe x4, and concurrent CPU AVX-VNNI offload of
  low-pick cold experts (-54% PCIe traffic).

![Optimization progression: 41 to 129 tok/s decode and 739 to 2,456 tok/s prompt processing](docs/m5-journey.png)

![Deep dive: 3-way hybrid prefill and confidence-gated 3-draft MTP](docs/m5-deepdive.png)

### 128K Context, 5-Way KV Caching & Live Customizability

![Mistral 5 Nano at 128K Context: 78-88 tok/s decode, 99.97% warm Turn 2 cache hit, 87.7% hot experts in VRAM](docs/m5-128k-cache.png)

- **True 128K (`131,072`) context without cratering speed:** packed FP8 KV cache compresses the 8 MQA layers to **6.2 KB/tok** (`790 MiB` at 128K, freeing ~1.7 GB on GPU 0 for +939 hot experts vs BF16 KV), while native **DSA top-2048 sparse attention** eliminates quadratic decode slowdown — hitting **78–88 tok/s at 123K** (**2.2–2.4× faster** than naive dense 100K's `35.9 tok/s`), **1,276 tok/s** cold prefill, and **3/3 exact needles + 3/3 hex checksums**.
- **5-way KV + SSM cache hits (live measured at 128K):** **100.0%** on exact retries (`4.5 ms`), **99.97%** on 123K multi-turn follow-ups even when clients strip `reasoning_content` (`602 ms`), **93.5%** on brand-new sessions with rotating agent timestamps (`pi`, `opencode`), **90.8%** on short stripped-reasoning turns (`148 ms`), **84–89%** across real `pi` multi-file coding sessions (0 errors), and **77.8–77.9%** across 4K-stride GDP recurrent checkpoints & `A → B → A` RAM session swaps (`48.9 ms` restore).
- **Deep customizability (UI, JSON, CLI):** tune `m5_max_drafts` (`0..3`), `m5_draft_thresh`, `m5_draft_joint`, `m5_draft1_thresh`, and `m5_effort` (`low`/`high`/`max`) **live without reload**; configure `m5_ctx` (up to `131,072`), `m5_threads` (AVX-VNNI core count), and `m5_pf_cpu_mb` (prefill RAM offload budget) per deployment.

**Status:** production-ready across CLI (`build_m5/m5`), shared library (`m5.dll` / `libm5.so`), OpenAI-compatible server (`server/serve_m5.py`), and Windows/Linux Desktop App. Full design notes: [docs/MISTRAL5_ENGINE.md](docs/MISTRAL5_ENGINE.md).

## Qwen4-35B-A3B

![The web UI: a reply in the Tokens view (blue = drafted by the MTP head, kept by the verify pass) beside live measurements](docs/ui-chat.png)

It was written for one PC (RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM, Windows) and generates faster there than the
general-purpose engines, on the same model file:

| Engine | prose (tok/s) | counting (tok/s) | reading a 4K-token prompt (tok/s) |
|---|---:|---:|---:|
| **whizzfer** (MTP drafting) | **209** | **248** | 2,661 |
| [Strata](https://github.com/Niko1221/Strata) (its best setting) | 159 | 205 | 2,719 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13002 | 108 | 111 | **4,400** |

With its default drafting mode it also does about 244 tok/s on code and 254 on edits. llama.cpp still reads long
prompts faster. Full measurements and method: [docs/RESULTS.md](docs/RESULTS.md).

**Status:** production-ready across Windows & Linux x64 (`build.bat`/`build.sh`), greedy or sampled decoding, vision
via `mmproj-BF16.gguf`, 128K context (`233.8–237.4 tok/s` decode at 122K, **99.96%** warm cache hit in `114 ms`), and
all 5 agentic KV cache upgrades (**80.4%** reuse in real `pi` multi-file coding sessions). Tested on RTX 5070 Ti +
RTX 3070 with Unsloth's UD-IQ4_XS GGUF.

## Features

- **Both GPUs at once:** the main GPU holds the dense weights, the caches and the first layers' experts; the second
  GPU holds the last layers' experts. CUDA graphs, int8 dot products, int8 tensor cores for reading prompts.
- **Speculative decoding with the model's own MTP head:** the head drafts up to 6 tokens and one pass checks them. The
  output is exactly that of plain decoding (greedy: bit for bit; sampling: the same tokens for the same seed, tested).
- **Long contexts:** 64K tokens with the defaults; about 100K with the experimental int8 attention cache.
- **OpenAI-compatible server:** `/v1/chat/completions` and `/v1/responses`, streaming or not, reusing the cached
  conversation across turns.
- **Images:** with the model's vision encoder file, chat messages may hold images (`image_url` parts with a `data:`
  URL); the Chat page takes them from its attach button, the clipboard or drag and drop.
- **Web UI** (dark and light themes) with five pages:
  - **Chat:** beside the conversation, a panel of live measurements: speed and its trace, tokens per verify pass,
    which GPU holds each of the 40 layers, context use, and the exactness measured by the tests. The *Tokens* view
    colours each token that the MTP head drafted and the verify pass kept; hovering a token lights up the rest of its
    pass. Any reply exports as a **run card** (PNG or Markdown). The drafting mode switches from the composer, and
    *Compare modes* runs one prompt in every mode;
  - **Settings:** every engine option with presets, showing which values differ from the running engine;
  - **Tests:** correctness checks and benchmarks with their measured results (e.g. *0 / 378 logit vectors differ*), and
    their history;
  - **Stats:** speed per request, prompt reading, GPU load and memory over time;
  - **Setup:** finds the model files, links the downloads and checks the hardware.

  The top bar shows each GPU's load and memory live; the engine panel has the API URL, the loaded settings and the log.
  `?ask=TEXT` in the UI's URL sends that prompt once the model is loaded.

![A run card exported from the Chat page](docs/ui-card.png)

![The Stats page](docs/ui-stats.png)

## Requirements

- Two NVIDIA GPUs with about 22 GB together (more for long contexts). The build targets compute capability 8.6 and
  12.0 (RTX 30xx and 50xx); add others with `CUDA_ARCH` (see `build.bat`).
- 32 GB of RAM or more (the n-gram embedding table alone takes 22 GB).
- Windows 10/11, a recent NVIDIA driver, the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 12.8 or newer
  (13.4 tested), [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) with the C++ build tools, and
  [Python](https://www.python.org/downloads/) 3.10 or newer.
- The model files, about 42 GB:

  | File | Where | Size |
  |---|---|---:|
  | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the weights) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS), folder `UD-IQ4_XS` | 20.5 GB |
  | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (the n-gram embedding table) | [the same repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram), folder `engram` | 21.8 GB |
  | `tokenizer.json` and `chat_template.jinja` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat), folder `tokenizer-compat` | 13 MB |

  For images, also `mmproj-BF16.gguf` (the vision encoder, 0.9 GB) from [the same
  repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main), set as *Vision encoder GGUF* on the Setup
  page (setting `mmproj`). Without it the engine reads text only.

  Only the first of the two `UD-IQ4_XS` files is needed: the second holds a smaller copy of the n-gram table, which
  whizzfer does not use. The `.gguf_file` ending is Unsloth's (it keeps model-scanning tools from listing the table as
  a model); keep it as it is. Put the two tokenizer files together in one folder.

## Quick start

In PowerShell, from the repository folder:

```powershell
.\build.bat            # builds build\whizzfer.dll (the server's engine) and build\whizzfer.exe (for the tests)
.\setup.bat            # creates .venv and installs the Python packages (tokenizers, jinja2)
.\whizzfer-ui.bat     # opens the web UI at http://127.0.0.1:8093/
```

1. On the **Setup** page, type the folder that holds the model files and press *Find files* (or paste the paths), then
   *Save paths*.
2. Press **Load** in the sidebar. Loading takes 20-30 seconds.
3. Chat on the **Chat** page, or call the API at `http://127.0.0.1:8092/v1` from any OpenAI client:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello" }); max_tokens = 200
           chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 4
(Invoke-RestMethod http://127.0.0.1:8092/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

`start-whizzfer.bat [mode]` starts only the API, without the UI. Closing the console window that `whizzfer-ui.bat`
opened stops the engine and frees the GPUs and the RAM.

## Terms used here

- **GGUF:** llama.cpp's model file format. `qwen4exp` is llama.cpp's name for this model's architecture.
- **MoE, routed experts:** each of the model's 40 layers has 256 small "expert" networks, of which 8 are used per token
  (plus one shared expert). The experts are most of the model's size.
- **Split:** which layers' routed experts live on the second GPU (layers 25-39 by default on the reference PC).
- **n-gram embedding table:** the model adds per-layer embeddings looked up from the last few tokens (tensor
  `per_layer_token_embd`; Unsloth calls the file "engram", llama.cpp's option is `--ple`). It is 22 GB and stays in RAM.
- **DeltaNet:** 30 of the 40 layers use linear attention with a fixed-size recurrent state instead of a growing cache.
- **QSA:** the model's sparse attention in the other 10 layers: a small indexer scores 4-token blocks and each token
  attends to the 512 best blocks. Below 2,051 tokens it is the same as full attention.
- **Hyper-connections:** the model keeps 4 parallel copies of its hidden state, mixed by learned weights.
- **MTP head and drafting:** an extra layer trained with the model to predict the next token (multi-token prediction).
  whizzfer uses it to draft tokens; a **verify pass** runs the drafts through the model at once and keeps those the
  model would have picked itself (speculative decoding).
- **Prompt reading (prefill):** processing the prompt before the first reply token.

## Settings

Every setting is listed in [docs/SETTINGS.md](docs/SETTINGS.md), which is generated from `server/settings.py`. Set
them in any of these ways:
- on the UI's **Settings** page (*live* settings apply at once, the others at the next load);
- in `whizzfer.json` (see [config.example.json](config.example.json));
- with `server\serve.py --set key=value`.

The main ones:

| Setting | Default | What it does |
|---|---|---|
| `ctx` | 32768 | context length; the engine refuses sizes that do not fit and names the options that would help |
| `drafts`, `p_draft`, `p_verify` | 6, 0.95, 0.6 | drafting: the most drafts a step, and the confidence needed to draft and to verify another one |
| `mtp` | on | load the MTP head (off frees ~0.8 GB on the main GPU, but drafting cannot be switched on without a reload) |
| `split` | auto | the first layer whose experts live on the second GPU |
| `kv8`, `pool16`, `prefill_chunk` | off, off, 1024 | memory savers for long contexts (experimental) |

Drafting presets: `confidence` (the default), `draft1`, `draft2`, `off`. Every preset gives the same text word for
word; only the speed differs.

## API

Local only (127.0.0.1; see below for other computers); requests from other web pages are refused.
- `POST /v1/chat/completions`, `GET /v1/models`: OpenAI-compatible. `chat_template_kwargs: {"enable_thinking":
  false}` or `reasoning_effort: "off"` turns the model's thinking off. `temperature`, `top_p`, `top_k` and `seed` sample
  exactly from the model's distribution (temperature 0 = greedy, the default). With `mmproj` set, a message's
  `content` may be a list of parts: `{"type": "text", ...}` and `{"type": "image_url", "image_url": {"url":
  "data:image/png;base64,..."}}` (PNG, JPEG, WebP, GIF, BMP; up to 32 MB; web URLs are not fetched). Each image is
  scaled to whole 32-pixel cells, one token per cell, at most `image_max_tokens` (1,024) tokens; `timings.images` and
  `timings.image_tokens` report them.
- `POST /v1/responses`, `GET /v1/responses/ID`: the OpenAI Responses API. `input` as a string or a list of items
  (messages with `input_text` and `input_image` parts, earlier `reasoning`, `function_call` and `function_call_output`
  items), `instructions`, `previous_response_id` (the last 64 stored responses are kept in memory),
  `max_output_tokens`, `reasoning.effort` (`none`/`minimal` = no thinking, `low`, `medium`/`high`, `xhigh`; default:
  the model thinks), `stream` with the Responses event sequence. The model's thinking comes back as a `reasoning` item
  before the `message`. JSON mode, `text: {"format": {"type": "json_object"}}`: as on OpenAI, the instructions or the
  input must mention JSON; the answer is the first JSON object the model writes, without a ```` ```json ```` fence or
  text around it. It is not grammar-constrained: a reply that holds no valid object, or is an array, ends with status
  `failed` (error code `invalid_json`). Tool calls are returned as the model's text (not parsed), as on `/v1/chat/completions`;
  `json_schema` formats and file inputs are not supported.
- `GET /api/status`, `GET /api/settings`, `GET /api/stats`: engine state, its settings, and per-request stats.
- `POST /api/settings` with `{"mode": "draft1"}` or `{"drafts": 2, "p_draft": 0.7, "p_verify": 0.4}`: changes drafting
  while running.

### From other computers (Tailscale)

The servers listen on 127.0.0.1 only. To use the UI and the API from your other devices, put a reverse proxy in front
that only your devices can reach, such as [`tailscale serve`](https://tailscale.com/kb/1312/serve) on this PC, and list
the names it is reached by in `allowed_hosts`:

```
tailscale serve --bg --http=8093 http://127.0.0.1:8093
```

Then set `allowed_hosts` to the PC's short and full tailnet names, as `tailscale serve status` prints them (for
example `mypc, mypc.tail1234.ts.net`), and restart the UI. Open `http://mypc:8093/` on the other device (`tailscale
serve` answers by name, not by IP address); the API is the same address with `/v1` (the UI passes it to the engine).
`tailscale serve --http=8093 off` stops it. Anyone who can reach the proxy can use and reconfigure whizzfer, so do
not expose it beyond your own devices (no Tailscale Funnel).

## Tests

The **Tests** page runs these through `build\whizzfer.exe` and keeps the results:
- drafting equals plain decoding, bit for bit (short prompt, and a 3,000-token prompt where sparse attention is on);
- a verify pass equals a single step, layer by layer;
- the MoE kernels on the real weights;
- the MTP drafts against the NumPy reference;
- the batched (prompt-reading) kernels against the single-token kernels;
- generation and prompt-reading speed;
- filling the configured context.

Each test loads its own copy of the model with the Settings page's values, so the page unloads the engine first. The
command-line engine runs the same checks: `build\whizzfer.exe --help` lists its options. For deeper checks,
[ref_impl/](ref_impl/README.md) has a NumPy reference of the whole model and comparison scripts.

## Troubleshooting

- **`build.bat`: CUDA_PATH is not set / Visual Studio C++ build tools not found.** Install the CUDA toolkit (its
  installer sets `CUDA_PATH`) and Visual Studio 2022 (or its Build Tools) with the "Desktop development with C++"
  workload. Or set `CUDA_PATH`, or `VCVARS` to the full path of `vcvars64.bat`.
- **Load fails with "model does not fit on the two GPUs".** Lower `ctx`, or turn on `kv8` and `pool16` and set
  `prefill_chunk` to 512 (the "Long context" preset). Close other programs that use the GPUs.
- **Only one NVIDIA GPU.** Not supported: the engine needs two.
- **Slow replies.** The sidebar's GPU list warns when another program uses a GPU; the engine slows down while it runs.
- **Port already in use.** Change `engine_port` (8092) or `ui_port` (8093) on the Settings page or in `whizzfer.json`.
- **Anything else at load.** Open *Engine log* in the sidebar: the engine says what failed.

## How it works

- **Placement:** every dense weight (DeltaNet, sparse attention, hyper-connections, shared experts, the LM head, the
  MTP head) and the routed experts of the first layers live on the main GPU; the routed experts of the last layers on
  the second GPU. The split is computed from free memory.
- **Generating:** CUDA graphs on both GPUs. Each kernel quantizes its output once (int8 per 32 values), and the
  matrix-vector products use dp4a. For a second-GPU layer, the main GPU writes the activation and routing to pinned host
  memory and raises a flag; the second GPU, already waiting in its own graph, computes the 8 experts and flags the
  result back, with no round trip through the CPU.
- **Prompt reading:** 1,024-token chunks, with projections and experts on int8 tensor cores (`mma.sync`) and the MoE
  grouped per expert.
- **Sparse attention:** the indexer keys are cached per position and pooled per 4-token block; each query takes the top
  512 blocks plus the most recent tokens.
- **Drafting:** one verify pass runs the pending token and the drafts through the model (weights read once) and accepts
  the matching prefix. It commits the DeltaNet state for the accepted tokens only, updates the MTP head's cache and
  drafts again, all in one CUDA graph per pass length. Verify passes are bit-identical to single steps.

## Layout

- `src/`: the Qwen4-35B-A3B engine (CUDA/C++) — `engine.h`, `engine.cu`, `kernels_decode.cuh`, `kernels_prefill.cuh`,
  `kernels_verify.cuh`, `kernels_moe.cuh`, `quant.cuh`, `gguf.cpp`, `capi.cu`, `main.cu`.
- `src/m5/`: the Mistral 5 Nano 95B-A7B engine (CUDA + AVX-VNNI C++) — `m5_engine.cu`, `m5_kernels.cuh`,
  `m5_prefill.cuh`, `m5_cpu.cpp`, `m5_load.cpp`, `m5_capi.cpp`, `m5_main.cpp`.
- `src/mg/`: the Muse Glimmer 1.5 30B NVFP4 + DFlash-2 engine (CUDA/C++) — `mg_engine.cu`, `mg_kernels.cuh`,
  `mg_load.cpp`, `mg_capi.cpp`, `mg_main.cpp`.
- `server/`:
  - `serve.py` (Qwen4), `serve_m5.py` (Mistral 5 Nano), `serve_mg.py` (Muse Glimmer 1.5), `chat_parse.py` (streaming
    reasoning & tool parsers across all 3 models);
  - `ui_server.py`, `deployments.py`, `catalog.json`, `catalog.py`, `hf_download.py`, `settings.py`, `httpguard.py`,
    and `ui/` (multi-deployment control plane web UI).
- `desktop/`: Native Shell (`nsh`) desktop app (Windows Direct3D11/GPUI & Linux GTK 4) + Inno Setup Windows installer.
- `ref_impl/`: the NumPy reference and comparison scripts ([index](ref_impl/README.md)).
- `bench/bench.py`: the benchmark used for every engine in RESULTS.md (`bench/fixtures/`: its input for the edit test;
  `bench/hot/make_hot.py`: builds a hot-expert list).
- `tools/`: `gguf_info.py` prints a GGUF's metadata and tensors; `mma_test.cu` checks the tensor-core layout on each
  GPU; `nvcc_env.bat` runs a command with the compiler set up; `wait_gpu_idle.py` waits until both GPUs are idle.

## License

whizzfer is released under the [MIT License](LICENSE). A few parts follow ggml / llama.cpp (also MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and have their
own license (Qwen4-35B-A3B: Apache 2.0).
