# modelator settings

Generated from `server/settings.py` (`python server/settings.py --markdown`). Set them on the UI's Settings page, in `modelator.json` (`{"settings": {"ctx": 65536, ...}}`), or as `serve.py` options (`--set ctx=65536`). The flag column gives the matching option of the command-line engine (`modelator.exe`) or the environment variable the engine reads.

**Applies:** *live* = changes while the engine runs; *load* = at the next model load; *server* = UI and server settings.

## Model files and engine build

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `model` | Model GGUF (weights) |  | load | `--trunk` | The first shard of the qwen4exp GGUF with the transformer weights (tested: Unsloth UD-IQ4_XS, Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf). Other quantizations of the same model may load if they use formats the engine reads (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, F16/F32 for the small tensors). |
| `ngram` | N-gram embedding table (GGUF) |  | load | `--engram` | The per-layer token embeddings (tensor per_layer_token_embd; Unsloth's "engram" file, tested: Qwen4-35B-A3B-engram-Q8_0.gguf_file, ~22 GB). It is read into RAM; the CPU gathers its rows for every token. |
| `mmproj` | Vision encoder GGUF (mmproj) |  | load |  | The model's vision encoder, for images in chat messages (llama.cpp mmproj file; tested: Unsloth mmproj-BF16.gguf, 0.9 GB). It loads after the language model, onto the second GPU if it has room, else the first; when neither has 1.3 GB free, its large matrices stay in RAM and are copied in for each image (about 0.5 GB of GPU memory instead, and ~0.1 s more per image). Empty = text only. |
| `tokenizer` | Tokenizer folder |  | server |  | Folder with tokenizer.json and chat_template.jinja from the model's original repository. Used by the server (chat template, detokenizing) and the tests (tokenizing test prompts). |
| `engine_dll` | Engine DLL | "build/modelator.dll" | server |  | The engine library the server loads (relative paths are from the repository root). build.bat builds it. |
| `engine_exe` | Engine CLI | "build/modelator.exe" | server |  | The command-line engine used by the Tests page (same code as the DLL). |

## Context and prompt reading

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `ctx` | Context length (tokens) | 32768 | load | `--ctx` | Most tokens a conversation may hold (prompt + reply). Memory grows with it: about 27 KB per token on the main GPU with the defaults, 16 KB with the int8 cache, fp16 pooled keys and 512-token prompt chunks. The model supports 1M; what fits depends on your GPUs (the engine refuses settings that do not fit and says which options to try). |
| `prefill_chunk` | Prompt-reading chunk (tokens) | 1024 | load | `--prefill-chunk` | Tokens per prompt-reading pass; also sizes those passes' buffers. 512 saves about 0.3 GB on the first GPU (needed for ~100K tokens with drafting) and costs some prompt speed. |
| `image_max_tokens` | Most tokens an image may use (tokens) | 1024 | server |  | Images are resized so that each 32 x 32 pixel cell is one token, at most this many (1,024 tokens = about one megapixel; small images are enlarged to at least 64 tokens). More tokens show finer detail, such as small text, but take longer to read and use more context. |
| `kv8` | Int8 attention cache | false | load | `--kv8` | Stores the attention cache (10 attention layers + the MTP head) as int8 with an fp16 scale per 32 values, like llama.cpp's q8_0 cache: 10.6 instead of 20 KB per token. For long contexts. *Experimental.* |
| `pool16` | FP16 pooled index keys | false | load | `--pool16` | Stores the sparse-attention index's pooled keys in fp16 instead of fp32 (0.6 instead of 1.25 KB per token). *Experimental.* |

## Drafting (MTP speculative decoding)

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `mtp` | Load the MTP draft head | true | load | `--mtp` | The model's multi-token-prediction head drafts tokens that one verify pass checks. With it loaded, drafting can be switched on and off while running. Off frees ~0.8 GB on the first GPU (one or two more expert layers fit there) but drafting cannot be switched on without a reload. |
| `drafts` | Most drafts a step | 6 | live | `--spec` | How many tokens the MTP head may draft for one verify pass (0 = plain decoding). Every value gives the same text; only the speed differs. |
| `p_draft` | Draft again while confidence is at least | 0.95 | live | `--spec-p` | Confidence-based draft length: draft j+1 is computed only while the drafts' chain confidence (the product of their probabilities) is at least this. 0 = always draft the maximum. |
| `p_verify` | Check drafts while confidence is at least | 0.6 | live | `--spec-pv` | A computed draft is sent to the verify pass only while the chain confidence is at least this (the first draft always is). 0 = check every computed draft. |
| `draft_vocab` | Draft vocabulary (ids) | 151643 | load | `--draft-vocab` | The MTP head scores at most N token ids: the first N of the draft token list, or without a list the first N ids (151,643 covers the common vocabulary; drafting outside it rarely pays off). 0 = all of them. Without a list, 98,304 is ~2.5% faster for English (cheaper draft rows, same accepted drafts) but slower for other languages, whose tokens sit higher (Chinese text: 64% of its tokens below 98,304, 85% below 151,643). |
| `draft_ids` | Draft token list | "server/draft_ids.txt" | load | `--draft-ids` | File of the token ids the MTP drafts score (ids or a-b ranges). The default (129,438 ids, made by bench/hillclimb/draft_ids.py) is every id below 98,304, the special tokens, the 16K most common Han tokens and 2K tokens each of Cyrillic, Arabic, Hangul, kana, Thai, accented Latin, Greek and Devanagari: faster than the first 151,643 ids for English (+1-2%), Chinese (+1%), Russian (+3%), Japanese and Korean (+7%). A list must leave out the end tokens <|im_end|> and <|endoftext|>: a drafted end would be fed, and the next turn could not reuse the cached conversation. Empty = the first ids. |
| `spec_cond` | Skip unused drafts inside the CUDA graph | true | load | `--no-cond` | Conditional graph nodes skip drafts the confidence rule does not need. Off computes them anyway (same output; for checking). |

## GPUs and memory

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `split` | First layer on the second GPU | auto | load | `--split` | The routed experts of this layer and every later one live on the second GPU (40 layers). -1 = automatic from free memory; 40 = all on the first GPU. |
| `gpu0` | Main GPU | 0 | load | `--gpu0` | CUDA device for the dense weights, caches and the first layers' experts (the larger card). *Experimental.* |
| `gpu1` | Second GPU | 1 | load | `--gpu1` | CUDA device for the last layers' routed experts. *Experimental.* |
| `graphs` | CUDA graphs | true | load | `--no-graphs` | Decode and verify passes run as captured CUDA graphs. Off is much slower; for debugging. |
| `hot_margin_mb` | Memory kept free on the main GPU for hot experts (MiB) | 640 | load | `MODELATOR_HOT_MARGIN_MB` | With hot experts on, their copies use what the main GPU has free after all buffers minus this margin. |
| `cpu_mask` | CPU affinity mask |  | load | `MODELATOR_CPU_MASK` | Hex mask of the CPU cores the host threads run on (empty = automatic: the performance cores). |

## MoE kernels and hot experts

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `dedup` | Expert de-duplication | 3 | load | `--dedup` | MoE kernels that read each expert once per verify pass for all tokens routed to it. On the second GPU only (3) is the fastest on the reference PC (+1.5% with up to 3 drafts, +5% at 8 tokens a pass): the main GPU's large L2 already serves its repeated expert reads. Values: `0` Off (per-token kernels); `1` Gate/up and down, decode and verify (other rounding); `2` Verify gate/up only (same output); `3` Verify gate/up on the second GPU only (same output). |
| `hot_list` | Hot expert list |  | load | `--hot` | File of 'layer expert count' lines (most used first; make one with modelator.exe --route-stats and bench/hot/make_hot.py). Copies of those experts of the second GPU's layers go to the main GPU. Needs a budget. Turns de-duplication 1 on. |
| `hot_mb` | Hot expert budget (MiB) | 0 | load | `--hot-mb` | Main-GPU memory for hot expert copies (0 = none). |

## Kernel switches (diagnostics)

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `dense_attention` | Dense attention (no sparse selection) | false | load | `MODELATOR_DENSE` | Attends to every position instead of the top 512 index blocks. Slower past 2K tokens; for checking. |
| `dp4a_prefill` | Prompt reading without tensor cores | false | load | `MODELATOR_DP4A` | Uses the dp4a kernels instead of int8 mma for the prompt-reading projections. Slower; for checking. |
| `attn2_prefill` | Alternative prompt-reading attention kernel | false | load | `MODELATOR_ATTN2` | The second prefill attention kernel (one block per query row group). |

## Servers and chat defaults

| Key | Setting | Default | Applies | modelator.exe flag / env var | Description |
|---|---|---|---|---|---|
| `engine_port` | Engine API port | 8092 | server |  | OpenAI-compatible API: http://127.0.0.1:PORT/v1 (local only). Applies at the next load. |
| `ui_port` | UI port | 8093 | server |  | The web UI. Applies when the UI restarts. |
| `allowed_hosts` | Names for access from other computers |  | server |  | Further host names or addresses the UI and the API answer to (comma-separated, e.g. mypc, mypc.tail1234.ts.net), for a reverse proxy that keeps the Host header, such as tailscale serve. The servers still listen on 127.0.0.1 only; anyone who can reach the proxy can use and reconfigure modelator. Empty = this computer only. Applies when the UI restarts (the API: at the next load). |
| `max_tokens` | Default reply length (tokens) | 1024 | server |  | max_tokens when a request gives none (and the chat page's default). |
| `thinking` | Thinking on by default | false | server |  | Whether the chat page starts with the model's thinking turned on. |
| `temperature` | Default temperature | 0.0 | server |  | Sampling temperature when a request gives none (0 = greedy). Sampling is exact (the model's distribution over the top_k / top_p set) and drafting keeps the same tokens; a request's seed makes the output repeatable. |
| `top_p` | Default top_p | 1.0 | server |  | Nucleus sampling when a request gives none: the smallest set of likeliest tokens holding this much probability (1 = off). |
| `top_k` | Default top_k | 0 | server |  | Sample only among the k likeliest tokens when a request gives none (0 = off). |

## Drafting presets

| Preset | Drafts | p_draft | p_verify | |
|---|---|---|---|---|
| `confidence` | 6 | 0.95 | 0.6 | Up to 6 drafts; each further one only while the draft head is very confident. Fastest overall. |
| `draft1` | 1 | 0.0 | 0.0 | Slightly faster on plain prose. |
| `draft2` | 2 | 0.0 | 0.0 | Good on predictable output, slower on prose. |
| `off` | 0 | 0.0 | 0.0 | Plain decoding. |
