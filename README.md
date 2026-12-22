# <img src="desktop/assets/icon.svg" alt="Whizzfer" width="32" height="32" align="absmiddle" /> Whizzfer

High-throughput local LLM inference engines, native multi-Mac clustering, and a cross-platform desktop app for **Apple Silicon (macOS)** and **multi-GPU NVIDIA CUDA (Windows & Linux x64)**.

Whizzfer pairs **zero-replay speculative decoding**, **zero-RAM prompt-lookup n-gram acceleration**, **continuous batching**, and **Thunderbolt multi-Mac sharding** on Apple Silicon with three bespoke **official-weight CUDA engines** that balance across mismatched GPUs + host RAM, sustain **128K–256K contexts**, and achieve **up to 99.98% KV cache reuse** across coding agents.

![Whizzfer Desktop & OpenAI Gateway](docs/desktop-app.png)

---

## Quick Start

### macOS (Apple Silicon)

```bash
git clone https://github.com/WhizzleWhizzle/whizzfer.git && cd whizzfer
./start-whizzfer.sh                 # starts UI on :8093 + OpenAI gateway on :8092/v1
./build_desktop_macos.sh            # optional: packages native Whizzfer.app (nsh)
```

Whizzfer automatically discovers MLX models already cached in `~/.cache/huggingface/hub`, surfaces curated Apple Silicon MLX models + companion draft pairs (`Qwen3.5-0.8B-4bit`), and checks both single-Mac wired GPU memory and pooled multi-Mac Cluster headroom.

### Windows & Linux x64 (NVIDIA CUDA)

Grab a prebuilt portable release from **[GitHub Releases](https://github.com/WhizzleWhizzle/whizzfer/releases)** — bundles all 3 CUDA engines and an isolated Python runtime (**no Python or CUDA Toolkit needed**, just an NVIDIA driver):

- **Windows x64:** `Whizzfer-vX.Y.Z-Windows-x64-Setup.exe` or `Whizzfer-vX.Y.Z-Windows-x64-Portable.zip`
- **Linux x64:** `Whizzfer-vX.Y.Z-Linux-x64-Portable.tar.gz` (`./Whizzfer` native GTK 4 app, `./whizzfer-server` headless, or `./install.sh`)

Point any OpenAI-compatible client or coding agent (`pi`, `opencode`, Cursor, etc.) at **`http://127.0.0.1:8092/v1`**.

---

## Apple Silicon MLX (`serve_mlx.py`)

![Apple Silicon MLX throughput](docs/bench-apple-mlx.png)

Measured on **Apple M4 Pro (24 GB)** running `mlx-community/Qwen3.5-9B-MLX-4bit` paired with `mlx-community/Qwen3.5-0.8B-4bit` (`0.6 GB` draft):

| Workload | Plain `mlx-lm` | Whizzfer MLX (`auto` / `batch`) | Speedup | Highlights |
|---|---:|---:|---:|---|
| **Follow-up Code Edit (Turn 2)** | `43.6 tok/s` | **`166.8 tok/s`** | **3.83×** | `8.18 tok/pass` · `93%` accept · `0` replays |
| **Code Edit (Turn 1)** | `43.6 tok/s` | **`124.1 tok/s`** | **2.85×** | Bit-identical (`exact=True`) · `0` replays |
| **4 Concurrent Requests** | `42.6 tok/s` | **`98.0 agg tok/s`** | **2.30×** | Continuous batching (`peak_batch_size=4`) |
| **Open Technical Prose** | `42.6 tok/s` | **`48.2 tok/s`** | **1.13×** | Zero-replay `GatedDeltaNet` (`72` rollbacks, `0` replays) |

- **Zero-replay `GatedDeltaNet` verification (`server/mlx_gdn_checkpoint.py`):** O(1) speculative state rollback on recurrent/hybrid architectures (native `mlx_vlm` transactions + custom `mx.fast.metal_kernel` trajectory checkpointing for `mlx_lm`) — eliminates the costly second replay pass.
- **Dual-cache speculative decoding + zero-RAM n-gram lookup (`server/mlx_spec.py`):** Single-`mx.eval` GPU-pipelined draft bursts with `@mx.compile` reductions, cascaded with an O(1) CPU prompt-lookup n-gram index (`0` extra GPU memory) that accelerates code edits, refactoring, RAG, and JSON even without a draft model.
- **Continuous batching (`server/mlx_batch.py`):** Automatically batches 2+ concurrent text requests via `BatchGenerator` to share a single weight read per decode step while solo requests stay on the zero-replay speculative fast path.
- **Live mode switching:** Hot-swap between `auto` (draft + n-gram), `spec`, `ngram` (0 RAM), and `plain` without reloading the model.

---

## Whizzfer Cluster (Multi-Mac Thunderbolt MLX)

![Whizzfer Cluster over Thunderbolt](docs/bench-cluster-tb.png)

Native distributed MLX engine (`server/serve_mlx_cluster.py`, `server/cluster/`) that pools Apple Silicon Macs over **Thunderbolt 5 RDMA (`jaccl`)**, **direct Thunderbolt IP (`169.254.x.x`)**, LAN, or Tailscale with automatic mTLS pairing and macOS Bonjour (`NWBrowser`) discovery.

Measured across **Apple M4 Pro (24 GB) + Mac mini M4 (16 GB)** on `Qwen3.5-9B-MLX-4bit` (`256`-tok prompt, `96`-tok decode, median of 3 runs; raw Thunderbolt link `29.8 µs` 16 KB hop, `3.08 GB/s` sustained `all_sum`):

| Topology | Load | Median TTFT | Prefill | Decode | Wired Pool |
|---|---:|---:|---:|---:|---:|
| **Solo M4 Pro (1 Mac)** | `4.91 s` | `515.9 ms` | `387.7 tok/s` | `47.8 tok/s` | `18.0 GB` |
| **2-Mac Asymmetric PP (`21/11`, TB `ring`)** | `3.80 s` | **`697.4 ms`** | **`286.8 tok/s`** | **`28.9 tok/s`** | **`28.8 GB`** |
| **2-Mac Naive 50/50 TP (TB `ring`)** | `4.77 s` | `1,054.5 ms` | `189.7 tok/s` | `14.6 tok/s` | `28.8 GB` |

- **Bandwidth-weighted Asymmetric Pipeline Parallel:** Automatically weights layer splits by each Mac's wired RAM and memory bandwidth (`273 GB/s` M4 Pro vs `120 GB/s` M4), beating naive 50/50 TP by **2.0×** over TB4 (`1` hop/token vs `64` `all_sum` syncs/token) while auto-selecting **TB5 RDMA Tensor Parallel (`jaccl`)** on matched TB5 Macs.
- **Zero-swap headroom + SSD KV parking:** Pools `28.8 GB` wired GPU memory across a 24 GB + 16 GB pair to run `13–20 GB` models (`Qwen3.5-35B-A3B-OptiQ-4bit-REAP-19B`, `Muse-Glimmer-1.5-30B-MLX-4bit`) without macOS memory paging, with per-rank SSD KV cache parking for idle sessions.
- **Zero-SSH mTLS management:** One-command worker pairing, automatic Thunderbolt link-local IP preference with LAN fallback, live link micro-benchmarks, and in-place worker updates directly from the **Cluster** tab.

---

## Multi-GPU NVIDIA CUDA Engines

![Multi-GPU CUDA throughput vs. llama.cpp](docs/bench-cuda-throughput.png)

Three bespoke CUDA engines engineered for mismatched consumer multi-GPU + host RAM machines (**RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM**), reading official weights directly without lossy conversion:

### Muse Glimmer 1.5 (30B NVFP4 + DFlash-2)
| Workload | Whizzfer `mg` (Official NVFP4) | `llama.cpp` `b13002` (`Q4_K`) | Speedup |
|---|---:|---:|---:|
| **Parallel Tool Calls** | **183.1 tok/s** (`10.5` tok/step) | `96.3 tok/s` | **1.90×** |
| **123K Warm Follow-up** (`99.98%` KV hit) | **127.6 tok/s** (`375 ms` TTFT) | `80.7 tok/s` | **1.58×** |
| **123K Cold Decode** (`3/3` needles) | **116.6 tok/s** | `80.1 tok/s` | **1.46×** |
| **Math / Code** (`T=0` & `T=1.0`) | **110.2 / 105.3 tok/s** | `81.3 / 84.6 tok/s` | **1.36× / 1.25×** |
| **VRAM @ 128K** (with DFlash-2) | **16.5 GB** (**256K in 17.1 GB**) | `19.0 GB` (`q4_0` KV) | **-2.5 GB** |

Reads `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-assistant` straight off disk in **8.7 s**, runs exact 16-token DFlash-2 block speculative decoding (bit-identical at `T=0`, exact Leviathan sampling at `T=1.0, p=0.95, k=64`), and packs 13 global NoPE layers into QAT unit-scale NVFP4 KV (`3.7 KB/tok`).

### Mistral 5 Nano (95B-A7B Official Safetensors)
| Workload | Whizzfer `m5` (Official Safetensors) | `llama.cpp` (`PR 35025` GGUF) | Speedup |
|---|---:|---:|---:|
| **Decode (4-chat warm avg)** | **129 tok/s** (`116–137`; `93` plain) | `27 tok/s` | **4.8×** |
| **Prompt Prefill (2K / 559 tok)** | **2,456 / 1,101 tok/s** | `946 / 442 tok/s` | **2.6×** |
| **123K Context Decode** (`3/3` needles) | **78–88 tok/s** (`1,276` pf) | — | **2.4× vs dense** |
| **Precision (KL vs NumPy ref)** | **0.0083** (`0.00000` `--no-quant`) | `0.015` | Tighter |

Splits hottest **8,306 experts' `up`** weights across both GPUs (**90%** VRAM hit), runs column-major `down` projections in pinned RAM with ~85% exact-zero skipping on AVX-VNNI CPU threads, compresses 133 dense matrices to lossless 12.25-bit BF16, and holds **78–88 tok/s** at 123K via `6.2 KB/tok` FP8 KV + native DSA top-2048 sparse attention. Full notes: [docs/MISTRAL5_ENGINE.md](docs/MISTRAL5_ENGINE.md).

### Qwen4-35B-A3B (UD-IQ4_XS + MTP + Vision)
| Engine (same PC, UD-IQ4_XS) | Prose | Counting / Code | 4K Prefill | 122K Decode |
|---|---:|---:|---:|---:|
| **Whizzfer** (MTP + Vision) | **209 tok/s** | **244–254 tok/s** | `2,661 tok/s` | **234–237 tok/s** |
| `llama.cpp` `b13002` | `108 tok/s` | `111 tok/s` | **4,400 tok/s** | — |

Dual-GPU CUDA graphs (`24L / 16L` split at 128K), bit-identical confidence-gated MTP up to 6 drafts, optional vision (`mmproj-BF16.gguf`), and **99.96%** warm cache hit (`114 ms`). Full benchmarks: [docs/RESULTS.md](docs/RESULTS.md).

---

## Long-Context Scaling & KV Caching

![Decode speed across context length](docs/bench-context-scaling.png)

- **5-way agent KV caching:** Volatile agent timestamp handling, stripped reasoning reuse, exact retries (`4.5–14.5 ms`), checkpoints, and multi-session RAM/SSD parking.
- **Unified OpenAI Gateway:** `/v1/chat/completions`, `/v1/responses`, streaming tool-call parsers, optional API keys (`whz_...`), and Tailscale remote access (`allowed_hosts`).
- **Live hot-swap tuning:** Change speculative modes (`mlx_spec_mode`, `mg_max_drafts`, `m5_max_drafts`, `drafts`), draft lengths, continuous batching, reasoning effort, and sampling (`T`, `top_p`, `top_k`, `min_p`) **without reloading**. Full reference: [docs/SETTINGS.md](docs/SETTINGS.md).

---

## Build from Source

Requires `nsh` (`https://nsh.dev`) for the native desktop shell; CUDA 12.8+ for NVIDIA engines; Python 3.11+ & `requirements-mlx.txt` for Apple Silicon MLX.

- **macOS (Apple Silicon):** `./build_desktop_macos.sh` → `dist/Whizzfer-macOS/Whizzfer.app`
- **Windows x64 (CUDA):** `.\build.bat && .\build_m5.bat && .\build_mg.bat && .\build_desktop.bat`
- **Linux x64 (CUDA):** `./build.sh && ./build_m5.sh && ./build_mg.sh && ./build_desktop.sh` (`--server-only` for headless)

## License

MIT License ([LICENSE](LICENSE)) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights follow their respective licenses.
