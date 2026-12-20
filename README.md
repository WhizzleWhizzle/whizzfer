# Whizzfer

Bespoke CUDA inference engines + native desktop app for running frontier open-weight models fast on **multi-GPU, 32 GB+ RAM setups** (Windows & Linux x64).

Reads official weights directly, balances across mismatched NVIDIA GPUs + host RAM, supports **128K–256K contexts**, and hits **up to 99.98% KV cache reuse** across coding agents. *(Benchmarks below measured on RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM.)*

| Model | Engine | Peak Decode | vs `llama.cpp` | Context | Weights |
|---|---|---:|---:|---:|---|
| **[Muse Glimmer 1.5 (30B)](#muse-glimmer-15-30b-nvfp4)** | `mg` | **183 tok/s** (105–128 code/123K) | **1.25–1.90×** | **256K** (`3.7 KB/t`) | Official Meta NVFP4 + DFlash-2 |
| **[Mistral 5 Nano (95B-A7B)](#mistral-5-nano-95b-a7b)** | `m5` | **129 tok/s** (`2,456` prefill) | **4.8×** decode / **2.6×** pf | **128K** (`78–88 t/s`) | Official Mistral safetensors (63 GB) |
| **[Qwen4-35B-A3B](#qwen4-35b-a3b)** | `whizzfer` | **209–254 tok/s** | **1.9–2.2×** | **128K** (`234 t/s`) | Unsloth UD-IQ4_XS + Vision |

![Whizzfer Desktop & OpenAI Gateway](docs/desktop-app.png)

## Quick Start

Grab a prebuilt portable release from **[GitHub Releases](https://github.com/WhizzleWhizzle/whizzfer/releases)** — bundles all 3 CUDA engines and an isolated Python 3.12 runtime (**no Python or CUDA Toolkit needed**, just an NVIDIA driver):

- **Windows x64:** `Whizzfer-vX.Y.Z-Windows-x64-Setup.exe` or `Whizzfer-vX.Y.Z-Windows-x64-Portable.zip`
- **Linux x64:** `Whizzfer-vX.Y.Z-Linux-x64-Portable.tar.gz` (`./Whizzfer` native GTK 4 app, `./whizzfer-server` headless, or `./install.sh`)

Open **Models** to download weights directly from Hugging Face (resumable) or scan a local folder, then point any OpenAI client or coding agent (`pi`, `opencode`, Cursor, etc.) at **`http://127.0.0.1:8092/v1`**.

![Whizzfer Models Hub](docs/desktop-models.png)

---

## Muse Glimmer 1.5 (30B NVFP4)

![Muse Glimmer 1.5 Benchmark vs llama.cpp](docs/mg-hero-bench.png)

Same PC (**RTX 5070 Ti + RTX 3070**), same prompts vs `llama.cpp` `b13002` (`--spec-type draft-dflash2`, official Meta `INT4-Q4_K` GGUF):

| Workload | Whizzfer `mg` (Official NVFP4) | `llama.cpp` `b13002` (`Q4_K`) | Speedup |
|---|---:|---:|---:|
| **Parallel Tool Calls** | **183.1 tok/s** (10.5 tok/step) | 96.3 tok/s | **1.90×** |
| **123K Warm Follow-up** (99.98% hit) | **127.6 tok/s** (375 ms TTFT) | 80.7 tok/s | **1.58×** |
| **123K Cold Decode** (3/3 needles) | **116.6 tok/s** | 80.1 tok/s | **1.46×** |
| **Math / Code** (`T=0` & `T=1.0`) | **110.2 / 105.3 tok/s** | 81.3 / 84.6 tok/s | **1.36× / 1.25×** |
| **VRAM @ 128K** (with DFlash-2) | **16.5 GB** (**256K in 17.1 GB**) | 19.0 GB (`q4_0` KV) | **-2.5 GB** |

*Trade-off:* `llama.cpp` still leads prompt prefill (`2,044` vs `1,034 tok/s` at 4K) and non-speculative 1-tok decode (`36.5` vs `27.1 tok/s`) while `mg` uses W4A16 BF16 Tensor Cores.

![Muse Glimmer 1.5 Architecture](docs/mg-architecture.png)

- **Official NVFP4 direct:** reads `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-assistant` straight off disk in **8.7 s** — zero GGUF conversion.
- **Exact 16-tok DFlash-2:** up to **6.8×** over plain decode; bit-identical at `T=0` and exact Leviathan sampling at Meta's official `T=1.0, p=0.95, k=64`.
- **Elastic multi-GPU + RAM:** automatically maximizes fast primary-GPU placement (`44/8` layers at 128K, `43/9` at 256K on 16 + 8 GB) and offloads `embed_tokens` + codebooks to pinned RAM (**-963 MiB VRAM**).
- **Agent-ready caching:** **99.98%** hit at 123K (`375 ms`), **100%** retry (`14.5 ms`), **98.6%** RAM session swap (`316 ms`), streaming `<atem:function_calls>` parser, verified on real `pi` multi-file coding (**56.3 s**, `73–103 tok/s`, 0 errors).

---

## Mistral 5 Nano (95B-A7B)

![Mistral 5 Nano Benchmark vs llama.cpp](docs/m5-hero-bench.png)

A **63 GB MoE** running at **129 tok/s** in **24 GB VRAM + 64 GB RAM** with zero lossy re-quantization — same PC, same prompts vs `llama.cpp` (`PR 35025`, GGUF `-ub 2048`):

| Workload | Whizzfer `m5` (Official Safetensors) | `llama.cpp` (GGUF) | Speedup |
|---|---:|---:|---:|
| **Decode (4-chat warm avg)** | **129 tok/s** (116–137; 93 plain) | 27 tok/s | **4.8×** |
| **Prompt Prefill (2K / 559 tok)** | **2,456 / 1,101 tok/s** | 946 / 442 tok/s (`375` def) | **2.6×** (6.5× def) |
| **123K Context Decode** (3/3 needles) | **78–88 tok/s** (`1,276` pf) | — | **2.4× vs dense** |
| **Precision (KL vs NumPy ref)** | **0.0083** (`0.00000` `--no-quant`) | 0.015 | Tighter |

![Mistral 5 Nano 3-Processor Split](docs/m5-architecture.png)

- **Split by up/down + heat:** hottest **8,306 experts' `up`** weights split across both GPUs (**90%** VRAM hit); all 14,336 column-major `down` matrices stay in RAM where **~85% exact zeros** are skipped on AVX-VNNI CPU threads.
- **Lossless 12.25-bit BF16:** compresses 133 dense matrices `6.13 → 4.72 GB` with **0 bits lost** (verified on load).
- **Confidence-gated 3-draft MTP + 3-way prefill:** dual zero-host-sync CUDA graphs (`NT=1..4`) bit-identical across **1,010 / 1,010** logit vectors; CPU steals low-pick cold experts during prefill (**-54% PCIe traffic**).

![Mistral 5 Nano 128K Context and KV Caching](docs/m5-128k-cache.png)

- **128K without cratering speed:** **6.2 KB/tok** FP8 KV keeps **87.7%** hot experts in VRAM while native **DSA top-2048** sparse attention holds **78–88 tok/s** at 123K and **99.97%** warm Turn 2 cache hits (`602 ms`). Full design notes: [docs/MISTRAL5_ENGINE.md](docs/MISTRAL5_ENGINE.md).

---

## Qwen4-35B-A3B

| Engine (same PC, UD-IQ4_XS) | Prose | Counting / Code | 4K Prefill | 122K Decode |
|---|---:|---:|---:|---:|
| **Whizzfer** (MTP + Vision) | **209 tok/s** | **244–254 tok/s** | 2,661 tok/s | **234–237 tok/s** |
| `llama.cpp` b13002 | 108 tok/s | 111 tok/s | **4,400 tok/s** | — |

- Dual-GPU CUDA graphs (`24L / 16L` split at full 128K), bit-identical MTP up to 6 drafts, optional vision (`mmproj-BF16.gguf`), and **99.96%** warm cache hit (`114 ms`). Full benchmarks: [docs/RESULTS.md](docs/RESULTS.md).

---

## Customizability, API & Build

- **Live hot-swap tuning (UI, `whizzfer.json`, CLI):** change draft lengths (`mg_max_drafts`, `m5_max_drafts`, `drafts`), MTP confidence gates, reasoning effort, and exact sampling (`T`, `top_p`, `top_k`) **without reloading**; tune context (up to 128K–512K), KV precision, GPU splits, and CPU offload per deployment. All options: [docs/SETTINGS.md](docs/SETTINGS.md).
- **OpenAI Gateway & Multi-Session Cache:** `/v1/chat/completions`, `/v1/responses`, optional API keys (`whz_...`), Tailscale remote access (`allowed_hosts`), and 5-way KV caching (volatile agent timestamps, stripped reasoning, exact retries, checkpoints, RAM session park/restore).
- **Build from source** (CUDA 12.8+, `nsh` from `https://nsh.dev` for desktop):
  - Windows: `.\build.bat`, `.\build_m5.bat`, `.\build_mg.bat`, `.\build_desktop.bat`
  - Linux: `./build.sh && ./build_m5.sh && ./build_mg.sh && ./build_desktop.sh` (`--server-only` for headless)

## License

MIT License ([LICENSE](LICENSE)) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights follow their respective licenses.
