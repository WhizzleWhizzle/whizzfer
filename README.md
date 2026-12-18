# modelator

Fast single-user inference engines for large mixture-of-experts models on one PC (RTX 5070 Ti 16 GB + RTX 3070 8 GB,
64 GB RAM, Windows):

- **[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (95B parameters, 7B active per
  token): a new engine, `m5`, integrated into the OpenAI-compatible server and desktop app, [below](#mistral-5-nano).
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**, with an OpenAI-compatible API, native Windows desktop
  app, and web UI to set it up, tune it, test it and watch its speed: [from here on](#qwen4-35b-a3b).
- **[Native Desktop App](#desktop-app)** (built with [Native Shell (`nsh`)](https://nsh.dev)): self-contained portable
  Windows app that bundles the server, both engine DLLs (`m5.dll` and `modelator.dll`), and an isolated Python runtime
  with direct resumable Hugging Face model downloads and local folder selection.

## Desktop App

![Modelator Desktop running Mistral 5 Nano live at 131 tok/s with collapsible reasoning, live sparkline telemetry, and dual-GPU VRAM monitoring](docs/desktop-app.png)

Built with [Native Shell (`nsh`)](https://nsh.dev) (native Direct3D11/GPUI rendering + Rust host supervisor), the
desktop app bundles the local OpenAI-compatible inference server and manages both **Mistral 5 Nano (95B-A7B)** and
**Qwen4-35B-A3B** from one self-contained portable Windows folder (`dist\ModelatorDesktop\`):

- **Zero-console bundled server:** spawns an isolated portable Python runtime (`runtime\python\`) attached to a Win32
  Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), so closing the window cleanly terminates the server and frees all
  GPU VRAM and host RAM immediately.
- **Model Hub & Resumable Downloads:** download official Mistral 5 Nano safetensors or Qwen4-35B-A3B GGUF weights
  straight from Hugging Face with live throughput/ETA, pause/resume (`.part` HTTP Range), and target-drive space checks,
  or point to existing local model folders via native Windows Explorer dialogs.
- **Live Chat, Drafting & Telemetry:** streaming chat with collapsible reasoning (`[THINK]` / `<think>`), inline blue
  MTP speculative-draft token highlighting, live drafting preset switching, native Direct2D GPU utilization & VRAM
  charts, engine settings, and diagnostics console.

![Modelator Desktop Model Manager with local folder detection and direct resumable Hugging Face downloads](docs/desktop-models.png)

### Download & Install

Grab the latest prebuilt Windows x64 release from **[GitHub Releases](https://github.com/miyurusagarage/modelator/releases)** — no Python, Rust, or CUDA Toolkit installation required (only an up-to-date NVIDIA GPU driver):

- **`Modelator-vX.Y.Z-Windows-x64-Setup.exe`** — Windows installer (per-user by default, Start Menu & Desktop shortcuts, clean uninstaller).
- **`Modelator-vX.Y.Z-Windows-x64-Portable.zip`** — Extract anywhere and run `ModelatorDesktop\Modelator.exe`.

Releases are built automatically by [`.github/workflows/release.yml`](.github/workflows/release.yml) on any `v*` tag push (e.g. `git tag v1.0.0 && git push origin v1.0.0`) or manually via **Actions -> Release Modelator Desktop -> Run workflow**.

### Build from source

To build the self-contained portable folder locally (requires `nsh` from `https://nsh.dev`, plus built `build\modelator.dll` and `build_m5\m5.dll`):

```powershell
.\build.bat            # build Qwen4 engine (build\modelator.dll + modelator.exe)
.\build_m5.bat         # build Mistral 5 Nano engine (build_m5\m5.dll + m5.exe)
.\build_desktop.bat    # package dist\ModelatorDesktop\Modelator.exe with bundled server + runtime
.\dist\ModelatorDesktop\Modelator.exe
```

## Mistral 5 Nano

![Mistral 5 Nano (95B-A7B) on one desktop PC: 129 tok/s decode (4.8x llama.cpp), 2,456 tok/s prompt (2.6x llama.cpp), zero precision loss](docs/m5-hero-bench.png)

The official checkpoint is 63 GB (48 GB of it routed experts: 512 MXFP4 experts per layer), so it cannot fit in 24 GB
of VRAM. `m5` reads Mistral's original safetensors directly with zero lossy re-quantization, runs the model's exact
quantization recipe (MXFP8 activations, fp8 attention cache), and drives all three processors together:

| Same PC, same prompts | decode (tok/s) | prompt 559 / 2,000 tok (tok/s) | precision: KL to the reference |
|---|---:|---:|---:|
| **modelator `m5`** (gated 3-draft MTP) | **129** (116-137) | **1,101 / 2,456** | **0.0083** (quant on), **0.00000** (off) |
| **modelator `m5`** (`--no-draft`, 1 tok/step) | **93** (91-96) | **1,101 / 2,456** | **0.0083** (quant on), **0.00000** (off) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (Mistral 5 PR, GGUF, `-ub 2048`) | 27 (25-28) | 426-458 / 946 | 0.015 |

Decode: four chat prompts (explanation 131.7-134.4, code 130.3-131.3, story 110.4-116.0, arithmetic 136.5-137.0 tok/s;
128.6 tok/s warm avg), 256 greedy tokens each, measured 2026-12-18 (4.8x llama.cpp). Prompt: 559-token and 2,000-token
prompts warm (2.4-2.6x llama.cpp). Precision: next-token distributions over teacher-forced tokens (`--batch-first 100`,
positions 100-201) against the NumPy reference written from Mistral's model code
([ref_impl/mistral5_ref.py](ref_impl/mistral5_ref.py)). With the recipe's quantization on, `m5` matches the reference as
closely as the reference's own two paths match each other (KL 0.0083 vs 0.0087); with `--no-quant`, all 102/102 top-1
tokens agree with KL 0.00000 and median `max|dlogit| = 0.000`. Multi-draft MTP matches `--no-draft` bit-for-bit across
all 1,010 generated logit vectors of the four chat prompts.

### How `m5` works

![Fitting a 63 GB MoE into 24 GB VRAM across RTX 5070 Ti, RTX 3070, and 14-thread AVX-VNNI CPU](docs/m5-architecture.png)

- **Decode (`NT = 1..4` CUDA graphs on both GPUs + 14-thread AVX-VNNI CPU):** dense weights (with 133 BF16 matrices
  stored losslessly in 12.25 bits, `6.13 -> 4.72 GB`), KV/GDP state, and the MTP layer live on the 5070 Ti. The `up`
  projections of the hottest 8,306 experts (~90% of picks) are split across the 5070 Ti (4,031) and 3070 (4,275); every
  expert's column-major `down` projection (~13-17% nonzero after clamped squared ReLU) and the remaining cold `up` parts
  stay in pinned RAM, where 14 CPU threads run AVX-VNNI up, multi-token column-shared sparse down, and fused weighted
  reduction directly into `slot->out` while the 5070 Ti runs the layer's mixer and shared expert. Confidence-gated
  multi-draft MTP verifies 1-3 drafts per step with 3-slot GDP rollback, bit-identical to plain greedy decoding.
- **Prompt processing (3-way hybrid GPU 0 + GPU 1 + CPU):** coalesced BF16 Tensor Core dense GEMMs, Flash-MQA
  attention, 3-stage parallel GDP scan, 32- and 64-pick BF16 Tensor Core MXFP4 expert GEMMs over an active-only `RC=6`
  VRAM ring, lossless 4.8x sparse activation staging from the 3070 over PCIe x4, and concurrent CPU AVX-VNNI offload of
  low-pick cold experts.

![Optimization progression: 41 to 129 tok/s decode and 739 to 2,456 tok/s prompt processing](docs/m5-journey.png)

![Deep dive: 3-way hybrid prefill and confidence-gated 3-draft MTP](docs/m5-deepdive.png)

**Status:** available as both a CLI (`build_m5.bat`, `build_m5\m5.exe --model DIR --tokens-file FILE --gen N`) and a
C DLL (`build_m5\m5.dll`) integrated into `server/serve_m5.py`, the OpenAI-compatible API, and the native Desktop App.
Supports batched prompts and decode up to 2,048 tokens (the model's sparse indexer beyond 2,048 is not written yet),
greedy decoding, text only. Design and measurements:
[docs/MISTRAL5_ENGINE.md](docs/MISTRAL5_ENGINE.md).

## Qwen4-35B-A3B

![The web UI: a reply in the Tokens view (blue = drafted by the MTP head, kept by the verify pass) beside live measurements](docs/ui-chat.png)

It was written for one PC (RTX 5070 Ti 16 GB + RTX 3070 8 GB, 64 GB RAM, Windows) and generates faster there than the
general-purpose engines, on the same model file:

| Engine | prose (tok/s) | counting (tok/s) | reading a 4K-token prompt (tok/s) |
|---|---:|---:|---:|
| **modelator** (MTP drafting) | **209** | **248** | 2,661 |
| [Strata](https://github.com/Niko1221/Strata) (its best setting) | 159 | 205 | 2,719 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13002 | 108 | 111 | **4,400** |

With its default drafting mode it also does about 244 tok/s on code and 254 on edits. llama.cpp still reads long
prompts faster. Full measurements and method: [docs/RESULTS.md](docs/RESULTS.md).

**Status:** a research engine for one model. Greedy or sampled decoding, one request at a time, text only, Windows only,
two NVIDIA GPUs required. Tested only on the PC above with Unsloth's UD-IQ4_XS GGUF.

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
  modelator does not use. The `.gguf_file` ending is Unsloth's (it keeps model-scanning tools from listing the table as
  a model); keep it as it is. Put the two tokenizer files together in one folder.

## Quick start

In PowerShell, from the repository folder:

```powershell
.\build.bat            # builds build\modelator.dll (the server's engine) and build\modelator.exe (for the tests)
.\setup.bat            # creates .venv and installs the Python packages (tokenizers, jinja2)
.\modelator-ui.bat     # opens the web UI at http://127.0.0.1:8093/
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

`start-modelator.bat [mode]` starts only the API, without the UI. Closing the console window that `modelator-ui.bat`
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
  modelator uses it to draft tokens; a **verify pass** runs the drafts through the model at once and keeps those the
  model would have picked itself (speculative decoding).
- **Prompt reading (prefill):** processing the prompt before the first reply token.

## Settings

Every setting is listed in [docs/SETTINGS.md](docs/SETTINGS.md), which is generated from `server/settings.py`. Set
them in any of these ways:
- on the UI's **Settings** page (*live* settings apply at once, the others at the next load);
- in `modelator.json` (see [config.example.json](config.example.json));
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
`tailscale serve --http=8093 off` stops it. Anyone who can reach the proxy can use and reconfigure modelator, so do
not expose it beyond your own devices (no Tailscale Funnel).

## Tests

The **Tests** page runs these through `build\modelator.exe` and keeps the results:
- drafting equals plain decoding, bit for bit (short prompt, and a 3,000-token prompt where sparse attention is on);
- a verify pass equals a single step, layer by layer;
- the MoE kernels on the real weights;
- the MTP drafts against the NumPy reference;
- the batched (prompt-reading) kernels against the single-token kernels;
- generation and prompt-reading speed;
- filling the configured context.

Each test loads its own copy of the model with the Settings page's values, so the page unloads the engine first. The
command-line engine runs the same checks: `build\modelator.exe --help` lists its options. For deeper checks,
[ref_impl/](ref_impl/README.md) has a NumPy reference of the whole model and comparison scripts.

## Troubleshooting

- **`build.bat`: CUDA_PATH is not set / Visual Studio C++ build tools not found.** Install the CUDA toolkit (its
  installer sets `CUDA_PATH`) and Visual Studio 2022 (or its Build Tools) with the "Desktop development with C++"
  workload. Or set `CUDA_PATH`, or `VCVARS` to the full path of `vcvars64.bat`.
- **Load fails with "model does not fit on the two GPUs".** Lower `ctx`, or turn on `kv8` and `pool16` and set
  `prefill_chunk` to 512 (the "Long context" preset). Close other programs that use the GPUs.
- **Only one NVIDIA GPU.** Not supported: the engine needs two.
- **Slow replies.** The sidebar's GPU list warns when another program uses a GPU; the engine slows down while it runs.
- **Port already in use.** Change `engine_port` (8092) or `ui_port` (8093) on the Settings page or in `modelator.json`.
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

- `src/`: the engine (CUDA/C++).
  - `engine.h`: the public API; `engine.cu`: loading, GPU placement, CUDA graphs and every pass (a map at its top);
  - `kernels_decode.cuh` (one token), `kernels_prefill.cuh` (prompt reading), `kernels_verify.cuh` (verify passes and
    the MTP head), `kernels_moe.cuh` (MoE kernels that read each expert once per pass);
  - `quant.cuh`: the GGUF weight formats; `gguf.cpp`: the file reader; `sysutil.cpp`: Windows process tuning;
  - `capi.cu`: the DLL interface the server uses; `main.cu`: the command-line engine.
- `server/`:
  - `serve.py`: the API server; `ui_server.py` and `ui/index.html`: the web UI;
  - `settings.py`: every setting (the source of docs/SETTINGS.md); `test_runner.py`: the Tests page;
  - `httpguard.py`: the local-only request checks; `test_prompts/`, `test_data/`: test inputs.
- `ref_impl/`: the NumPy reference and comparison scripts ([index](ref_impl/README.md)).
- `bench/bench.py`: the benchmark used for every engine in RESULTS.md (`bench/fixtures/`: its input for the edit test;
  `bench/hot/make_hot.py`: builds a hot-expert list).
- `tools/`: `gguf_info.py` prints a GGUF's metadata and tensors; `mma_test.cu` checks the tensor-core layout on each
  GPU; `nvcc_env.bat` runs a command with the compiler set up; `wait_gpu_idle.py` waits until both GPUs are idle.

## License

modelator is released under the [MIT License](LICENSE). A few parts follow ggml / llama.cpp (also MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and have their
own license (Qwen4-35B-A3B: Apache 2.0).
