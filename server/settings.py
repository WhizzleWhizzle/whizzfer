"""Every whizzfer setting in one place: the engine server (serve.py), the web UI (ui_server.py and its Settings page),
the test runner (whizzfer.exe flags) and docs/SETTINGS.md are all generated from SETTINGS below.

Values come from, in order: the defaults here, the config file (whizzfer.json next to the repository root, written
by the UI's Setup and Settings pages; see config.example.json), then whatever the caller overrides.

python server/settings.py --markdown   prints the settings table (docs/SETTINGS.md)
python server/settings.py --check      validates whizzfer.json and prints the resolved values
"""
import json
import os
import re
import sys
from urllib.parse import urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.environ.get("WHIZZFER_CONFIG") or os.path.join(ROOT, "whizzfer.json")
_WIN = os.name == "nt"

# how a setting takes effect
LIVE = "live"        # changes while the engine runs (between requests)
LOAD = "load"        # read when the engine loads: change it, then reload
SERVER = "server"    # the servers / files / defaults of the UI; no reload of the model needed unless noted

GROUPS = [
    ("files", "Model files and engine build"),
    ("m5", "Mistral 5 Nano (m5 engine)"),
    ("mg", "Muse Glimmer 1.5 (mg engine)"),
    ("mlx", "MLX (Apple Silicon)"),
    ("mlx-cluster", "Whizzfer Cluster (Distributed MLX)"),
    ("context", "Context and prompt reading"),
    ("drafting", "Drafting (MTP speculative decoding)"),
    ("gpus", "GPUs and memory"),
    ("moe", "MoE kernels and hot experts"),
    ("kernels", "Kernel switches (diagnostics)"),
    ("server", "Servers and chat defaults"),
]


class Setting:
    def __init__(self, key, label, group, kind, default, help, apply=LOAD, cli=None, env=None, choices=None,
                 lo=None, hi=None, step=None, unit=None, experimental=False, available=True, note=None, advanced=False):
        self.key, self.label, self.group, self.kind, self.default, self.help = key, label, group, kind, default, help
        self.apply, self.cli, self.env, self.choices = apply, cli, env, choices
        self.lo, self.hi, self.step, self.unit = lo, hi, step, unit
        self.experimental, self.available, self.note, self.advanced = experimental, available, note, advanced

    def schema(self):
        d = {k: v for k, v in vars(self).items() if v is not None}
        if self.choices:
            d["choices"] = [{"value": v, "label": l} for v, l in self.choices]
        return d

    def coerce(self, v):
        """value of the right type, or ValueError"""
        if self.kind == "bool":
            if isinstance(v, str):
                if v.lower() in ("1", "true", "yes", "on"):
                    return True
                if v.lower() in ("0", "false", "no", "off", ""):
                    return False
                raise ValueError(f"{self.key}: not a yes/no value: {v!r}")
            return bool(v)
        if self.kind == "int":
            v = int(v)
        elif self.kind == "float":
            v = float(v)
        elif self.kind in ("path", "text"):
            v = "" if v is None else str(v).strip()
        elif self.kind == "choice":
            vals = [c[0] for c in self.choices]
            if v not in vals:
                # numbers sent as strings by forms
                for c in vals:
                    if str(c) == str(v):
                        return c
                raise ValueError(f"{self.key}: {v!r} is not one of {', '.join(map(str, vals))}")
            return v
        if self.kind in ("int", "float"):
            if self.lo is not None and v < self.lo:
                raise ValueError(f"{self.key}: {v} is below {self.lo}")
            if self.hi is not None and v > self.hi:
                raise ValueError(f"{self.key}: {v} is above {self.hi}")
        return v


S = Setting
SETTINGS = [
    # ---- files
    S("model", "Model GGUF (weights)", "files", "path", "",
      "The first shard of the qwen4exp GGUF with the transformer weights (tested: Unsloth UD-IQ4_XS, "
      "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf). Other quantizations of the same model may load if they use "
      "formats the engine reads (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, F16/F32 for the small tensors).", cli="--trunk"),
    S("ngram", "N-gram embedding table (GGUF)", "files", "path", "",
      "The per-layer token embeddings (tensor per_layer_token_embd; Unsloth's \"engram\" file, tested: "
      "Qwen4-35B-A3B-engram-Q8_0.gguf_file, ~22 GB). It is read "
      "into RAM; the CPU gathers its rows for every token.", cli="--engram"),
    S("mmproj", "Vision encoder GGUF (mmproj)", "files", "path", "",
      "The model's vision encoder, for images in chat messages (llama.cpp mmproj file; tested: Unsloth "
      "mmproj-BF16.gguf, 0.9 GB). It loads after the language model, onto the second GPU if it has room, else the "
      "first; when neither has 1.3 GB free, its large matrices stay in RAM and are copied in for each image (about "
      "0.5 GB of GPU memory instead, and ~0.1 s more per image). Empty = text only.", note="Needs an engine built after 2026-12-15 (API 8)."),
    S("tokenizer", "Tokenizer folder", "files", "path", "",
      "Folder with tokenizer.json and chat_template.jinja from the model's original repository. Used by the server "
      "(chat template, detokenizing) and the tests (tokenizing test prompts).", apply=SERVER),
    S("engine_dll", "Engine library", "files", "path",
      "build/whizzfer.dll" if _WIN else "build/libwhizzfer.so",
      "The engine shared library the server loads (relative paths are from the repository root). build.bat / build.sh builds it.",
      apply=SERVER),
    S("engine_exe", "Engine CLI", "files", "path",
      "build/whizzfer.exe" if _WIN else "build/whizzfer",
      "The command-line engine used by the Tests page (same code as the shared library).", apply=SERVER),
    S("active_model", "Active model engine", "files", "choice", "qwen4",
      "Which model engine Load starts (one model fits in 24 GB VRAM at a time).",
      apply=SERVER, choices=[("qwen4", "Qwen4-35B-A3B"), ("m5", "Mistral 5 Nano (95B-A7B)"),
                             ("mg", "Muse Glimmer 1.5 (30B NVFP4)"),
                             ("mlx", "Local MLX (Apple Silicon)"),
                             ("mlx-cluster", "Whizzfer Cluster (Distributed MLX)")]),
    S("m5_model", "Mistral 5 Nano safetensors folder", "files", "path", "",
      "Folder containing consolidated.safetensors.index.json, params.json, tekken.json and the shards from "
      "mistralai/NemoChonk-Nano-95B-A7B-Preview.", apply=SERVER),
    S("m5_dll", "Mistral 5 Nano library", "files", "path",
      "build_m5/m5.dll" if _WIN else "build_m5/libm5.so",
      "The Mistral 5 Nano engine library (built by build_m5.bat / build_m5.sh).", apply=SERVER),
    S("mg_model", "Muse Glimmer 1.5 safetensors folder", "files", "path", "",
      "Folder containing model.safetensors.index.json, tokenizer.json, chat_template.jinja, and NVFP4 shards from "
      "meta-models/Muse-Glimmer-1.5-30B-NVFP4.", apply=SERVER),
    S("mg_draft", "Muse Glimmer 1.5 DFlash-2 assistant folder", "files", "path", "",
      "Optional folder containing model.safetensors from meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant "
      "(auto-detected from sibling <mg_model>-assistant if left empty).", apply=SERVER),
    S("mg_dll", "Muse Glimmer 1.5 library", "files", "path",
      "build_mg/mg.dll" if _WIN else "build_mg/libmg.so",
      "The Muse Glimmer 1.5 + DFlash-2 engine library (built by build_mg.bat / build_mg.sh).", apply=SERVER),
    S("mg2_dll", "Muse Glimmer 1.5 EXL3 library", "files", "path",
      "build_mg2/mg2.dll" if _WIN else "build_mg2/libmg2.so",
      "The Muse Glimmer 1.5 EXL3 + DFlash-2 engine library (built by build_mg2.bat / build_mg2.sh).", apply=SERVER),
    S("mg2_model", "Muse Glimmer 1.5 EXL3 folder", "files", "path", "",
      "Folder containing EXL3 shards, tokenizer.json, and chat_template.jinja for the mg2 engine.", apply=SERVER),
    S("mg2_draft", "Muse Glimmer 1.5 EXL3 DFlash-2 draft folder", "files", "path", "",
      "Optional EXL3 DFlash-2 assistant folder for the mg2 engine.", apply=SERVER),
    S("m5_hot_file", "Mistral 5 hot-expert counts", "files", "path", "data/m5_hot_counts.bin",
      "Calibrated expert frequency table for 90% GPU hot-up coverage.", apply=SERVER, advanced=True),
    S("m5_draft_file", "Mistral 5 draft vocabulary", "files", "path", "data/m5_draft_vocab.bin",
      "Frequent-token draft vocabulary list (32,768 ids) for the MTP head.", apply=SERVER, advanced=True),
    S("hf_token", "Hugging Face token (optional)", "files", "text", "",
      "Optional Hugging Face access token for gated model repositories (or set HF_TOKEN env var).", apply=SERVER),

    # ---- m5 (Mistral 5 Nano)
    S("m5_ctx", "Mistral 5 context length", "m5", "int", 32768,
      "Context window for Mistral 5 Nano (up to 131,072 tokens; FP8 KV cache + native DSA top-2048 sparse attention "
      "across 8 attention layers, ~6.2 KB/token; GPU 0 hot experts automatically resize to make room).", lo=256, hi=131072, step=1024, unit="tokens"),
    S("m5_threads", "Mistral 5 CPU threads", "m5", "int", 14,
      "AVX-VNNI CPU worker threads for cold experts and sparse down projections (14 = 6 P-cores + 8 E-cores).", lo=1, hi=64, step=1),
    S("m5_pf_cpu_mb", "Prefill CPU offload budget", "m5", "int", 360,
      "Per-layer RAM-read budget (MB) for offloading low-pick cold experts to CPU during batched prompt prefill (0 = off).",
      lo=0, hi=1024, step=40, unit="MB"),
    S("m5_max_drafts", "Mistral 5 max MTP drafts", "m5", "int", 3,
      "Confidence-gated multi-draft MTP per decode step (0 = plain 1-tok decode, 1..3 drafts = NT=2..4; bit-identical).",
      apply=LIVE, lo=0, hi=3, step=1),
    S("m5_draft_thresh", "Chain threshold (p1)", "m5", "float", 0.88,
      "Minimum confidence to chain a 2nd or 3rd MTP draft.", apply=LIVE, lo=0.0, hi=1.0, step=0.02),
    S("m5_draft_joint", "Joint confidence threshold", "m5", "float", 0.76,
      "Minimum joint probability p1 * p2 (* p3) to include a chained draft.", apply=LIVE, lo=0.0, hi=1.0, step=0.02),
    S("m5_draft1_thresh", "First-draft threshold", "m5", "float", 0.30,
      "Skip the 1st draft when p1 is below this (saves DDR5 bandwidth on uncertain tokens).", apply=LIVE, lo=0.0, hi=1.0, step=0.05),
    S("m5_effort", "Mistral 5 reasoning effort", "m5", "choice", "low",
      "Reasoning effort sent to Mistral's tekken chat template.", apply=LIVE,
      choices=[("low", "Low"), ("high", "High"), ("max", "Max")]),
    S("m5_max_slots", "Mistral 5 concurrent batch slots", "m5", "int", 1,
      "Maximum concurrent continuous-batching request slots (1 = single-stream; 2..64 enables parallel batching).",
      lo=1, hi=64, step=1),

    # ---- mg (Muse Glimmer 1.5)
    S("mg_ctx", "Muse Glimmer context length", "mg", "int", 131072,
      "Context window for Muse Glimmer 1.5 (39 SWA-2048 layers + 13 global NoPE QAT NVFP4 KV layers = only 3.7 KB/token; "
      "128K-256K fits comfortably in 16+8 GB VRAM with DFlash-2 enabled).", lo=2048, hi=524288, step=4096, unit="tokens"),
    S("mg_kv_fp4", "NVFP4 global KV cache", "mg", "bool", True,
      "Store the 13 global NoPE layers' KV cache in QAT unit-scale NVFP4 (3.7 KB/token vs 13.3 KB/token BF16)."),
    S("mg_dflash", "Load DFlash-2 drafter", "mg", "bool", True,
      "Load the 5-layer NVFP4 DFlash-2 block-diffusion drafter (~1.7 GB on GPU 0) for 16-token parallel speculative decoding."),
    S("mg_max_drafts", "DFlash-2 draft tokens", "mg", "int", 15,
      "Number of tokens DFlash-2 drafts per block (0 = plain 1-tok decode, 15 = full 16-token block).",
      apply=LIVE, lo=0, hi=15, step=1),
    S("mg_effort", "Muse Glimmer reasoning effort", "mg", "choice", "medium",
      "Default reasoning effort sent to Muse Glimmer's chat_template.jinja when not specified per request.",
      apply=LIVE, choices=[("low", "Low (8)"), ("medium", "Medium (32)"), ("high", "High (256)"), ("xhigh", "XHigh (512)")]),
    S("mg_temperature", "Default sampling temperature", "mg", "float", 1.0,
      "Default temperature when a request omits it (Meta recommends 1.0; set 0 for greedy argmax).",
      apply=LIVE, lo=0.0, hi=2.0, step=0.05),
    S("mg_top_p", "Default top-p (nucleus)", "mg", "float", 0.95,
      "Default top-p nucleus cutoff (Meta recommends 0.95).", apply=LIVE, lo=0.05, hi=1.0, step=0.05),
    S("mg_top_k", "Default top-k", "mg", "int", 64,
      "Default top-k cutoff (Meta recommends 64; 0 = disabled).", apply=LIVE, lo=0, hi=1000, step=1),
    S("mg_gpu0_layers", "GPU 0 layer count (-1 = auto)", "mg", "int", -1,
      "Manual layer split override for GPU 0 (-1 automatically maximizes GPU 0 layers based on free VRAM).",
      lo=-1, hi=52, step=1, advanced=True),
    S("mg_pf_chunk", "Prefill chunk size", "mg", "int", 256,
      "Tokens per batched prefill pass (256 balances scratch VRAM and Tensor Core utilization).",
      lo=64, hi=512, step=64, unit="tokens", advanced=True),
    S("mg_max_slots", "Muse Glimmer concurrent batch slots", "mg", "int", 1,
      "Maximum concurrent continuous-batching request slots (1 = single-stream; 2..64 enables parallel batching).",
      lo=1, hi=64, step=1),
    S("mg2_ctx", "Muse Glimmer EXL3 context length", "mg", "int", 98304,
      "Context window for the mg2 EXL3 engine.", lo=2048, hi=524288, step=4096, unit="tokens"),
    S("mg2_max_slots", "Muse Glimmer EXL3 concurrent batch slots", "mg", "int", 1,
      "Maximum concurrent continuous-batching request slots for mg2 (1 = single-stream; 2..64 enables parallel batching).",
      lo=1, hi=64, step=1),

    # ---- mlx (Apple Silicon local MLX via mlx-lm / mlx-vlm)
    S("mlx_model", "MLX model (HF repo ID or local folder)", "mlx", "text", "",
      "Hugging Face MLX repo ID (e.g. mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit) or local MLX model directory."),
    S("mlx_draft_model", "Speculative draft model (optional)", "mlx", "text", "",
      "Optional smaller MLX draft model repo ID or local directory for speculative decoding (text LLMs)."),
    S("mlx_spec_mode", "MLX speculative mode", "mlx", "choice", "auto",
      "Speculative acceleration mode: auto combines zero-RAM prompt-lookup n-gram matching with the draft model "
      "(if loaded); ngram runs zero-RAM prompt lookup only; spec runs draft model only; plain disables speculation.",
      apply=LIVE, choices=[("auto", "Auto (draft + n-gram)"), ("spec", "Draft model only"),
                           ("ngram", "Prompt lookup (n-gram, 0 RAM)"), ("plain", "Plain decoding")]),
    S("mlx_num_draft_tokens", "Speculative draft tokens", "mlx", "int", 5,
      "Maximum tokens proposed per step when a draft model is loaded (0 = disabled).",
      apply=LIVE, lo=0, hi=16, step=1),
    S("mlx_ngram_draft_tokens", "Prompt-lookup n-gram draft tokens", "mlx", "int", 8,
      "Maximum tokens proposed per zero-RAM prompt-lookup n-gram match (0 = disabled).",
      apply=LIVE, lo=0, hi=16, step=1),
    S("mlx_continuous_batching", "Continuous batching (concurrent requests)", "mlx", "bool", True,
      "Automatically batch 2+ concurrent text requests via BatchGenerator to share a single weight read per step "
      "(solo requests still use speculative + n-gram decoding).", apply=LIVE),
    S("mlx_ctx", "MLX context length", "mlx", "int", 32768,
      "Maximum context window advertised and enforced by serve_mlx.py.", lo=1024, hi=262144, step=1024, unit="tokens"),
    S("mlx_kv_bits", "KV cache quantization", "mlx", "choice", "none",
      "Quantize the MLX prompt/KV cache to save unified memory on long contexts.",
      apply=LIVE, choices=[("none", "FP16 / BF16 (default)"), ("8", "8-bit KV cache"), ("4", "4-bit KV cache")]),
    S("mlx_kv_group_size", "KV cache group size", "mlx", "int", 64,
      "Quantization group size when MLX KV cache quantization is enabled.",
      apply=LIVE, lo=32, hi=128, step=32, advanced=True),
    S("mlx_max_kv_size", "Rotating KV cache limit (0 = off)", "mlx", "int", 0,
      "Optional rotating KV cache window cap in tokens to bound memory usage (0 = unlimited up to context).",
      apply=LIVE, lo=0, hi=262144, step=1024, unit="tokens", advanced=True),
    S("mlx_temp", "Default temperature", "mlx", "float", 0.7,
      "Default sampling temperature when a request omits it (0 = greedy).", apply=LIVE, lo=0.0, hi=2.0, step=0.05),
    S("mlx_top_p", "Default top-p (nucleus)", "mlx", "float", 0.95,
      "Default top-p cutoff when a request omits it.", apply=LIVE, lo=0.0, hi=1.0, step=0.05),
    S("mlx_top_k", "Default top-k (0 = off)", "mlx", "int", 0,
      "Default top-k cutoff when a request omits it (0 = disabled).", apply=LIVE, lo=0, hi=500, step=1),
    S("mlx_min_p", "Default min-p (0 = off)", "mlx", "float", 0.0,
      "Default min-p cutoff relative to the top token probability (0 = disabled).", apply=LIVE, lo=0.0, hi=1.0, step=0.02),
    S("mlx_repeat_penalty", "Repetition penalty", "mlx", "float", 1.0,
      "Repetition penalty applied to recent tokens (1.0 = disabled).", apply=LIVE, lo=1.0, hi=2.0, step=0.05, advanced=True),
    S("mlx_trust_remote_code", "Trust remote tokenizer code", "mlx", "bool", False,
      "Pass trust_remote_code=True when loading tokenizers for custom architectures.", advanced=True),

    # ---- mlx-cluster (Whizzfer Cluster native distributed MLX)
    S("cluster_parallelism", "Cluster parallelism", "mlx-cluster", "choice", "auto",
      "Distributed sharding strategy across Macs: auto picks TB5 RDMA Tensor Parallel on matched budgets or "
      "RAM+bandwidth-weighted asymmetric Pipeline Parallel.",
      choices=[("auto", "Auto (TB5 TP / Asymmetric PP)"), ("tp", "Tensor Parallel (TP)"),
               ("pp", "Pipeline Parallel (PP)"), ("solo", "Primary Only (Solo)")]),
    S("cluster_memory_mode", "Cluster memory mode", "mlx-cluster", "choice", "peak_ram",
      "Peak RAM keeps all active weights in pooled wired RAM (SSD for shards + KV parking only); "
      "SSD Spill streams cold MoE experts from SSD.",
      choices=[("peak_ram", "Peak RAM (zero weight spill)"), ("ssd_spill", "SSD Spill (MoE cold experts)")]),
    S("cluster_fast_synch", "JACCL fast_synch", "mlx-cluster", "bool", True,
      "Enable MLX fast_synch on TB5 RDMA JACCL when running in Peak RAM mode with headroom "
      "(automatically disabled on TCP Ring or SSD Spill to prevent collective deadlocks).", advanced=True),
    S("cluster_chunk_size", "Pipeline prefill chunk size", "mlx-cluster", "int", 512,
      "Prompt tokens per async pipelined prefill micro-chunk when running Pipeline Parallel.",
      apply=LIVE, lo=128, hi=4096, step=128, unit="tokens"),
    S("cluster_spec_mode", "Cluster speculative decoding", "mlx-cluster", "choice", "auto",
      "Speculative decoding mode for distributed MLX (auto picks DFlash-2, MTP head, TP/solo draft model, or zero-RAM n-gram).",
      apply=LIVE, choices=[("auto", "Auto"), ("draft", "Draft model"), ("ngram", "Prompt lookup (n-gram)"),
                           ("dflash2", "DFlash-2"), ("mtp", "MTP head"), ("off", "Off")]),
    S("cluster_kv_park_ssd", "Park idle KV caches to SSD", "mlx-cluster", "bool", True,
      "Park evicted per-rank session KV caches to each node's SSD quota for fast multi-turn resume.", apply=LIVE),
    S("cluster_moe_spill_slots", "MoE SSD spill expert slots", "mlx-cluster", "int", 32,
      "Hot expert slot pool size per layer when cluster_memory_mode is ssd_spill on MoE models.",
      lo=4, hi=256, step=4, advanced=True),
    S("cluster_draft_model", "Cluster draft model (optional)", "mlx-cluster", "text", "",
      "Optional small MLX draft model repo ID or local folder run on Rank 0 for TP speculative decoding."),

    # ---- context
    S("ctx", "Context length", "context", "int", 32768,
      "Most tokens a conversation may hold (prompt + reply). Memory grows with it: about 24 KB per token on the "
      "main GPU with the defaults, 14 KB with the int8 cache, fp16 pooled keys and 512-token prompt chunks. The "
      "model supports 1M; what fits "
      "depends on your GPUs (the engine refuses settings that do not fit and says which options to try).",
      cli="--ctx", lo=2048, hi=1048576, step=1024, unit="tokens"),
    S("prefill_chunk", "Prompt-reading chunk", "context", "int", 1024,
      "Tokens per prompt-reading pass; also sizes those passes' buffers. 512 saves about 0.3 GB on the first GPU "
      "(needed for ~100K tokens with drafting) and costs some prompt speed.",
      cli="--prefill-chunk", lo=128, hi=1024, step=128, unit="tokens"),
    S("image_max_tokens", "Most tokens an image may use", "context", "int", 1024,
      "Images are resized so that each 32 x 32 pixel cell is one token, at most this many (1,024 tokens = about one "
      "megapixel; small images are enlarged to at least 64 tokens). More tokens show finer detail, such as small "
      "text, but take longer to read and use more context.", apply=SERVER, lo=64, hi=16384, step=64, unit="tokens"),
    S("kv8", "Int8 attention cache", "context", "bool", False,
      "Stores the attention cache (10 attention layers + the MTP head) as int8 with an fp16 scale per 32 values, "
      "like llama.cpp's q8_0 cache: 10.6 instead of 20 KB per token. For long contexts.", cli="--kv8", experimental=True),
    S("pool16", "FP16 pooled index keys", "context", "bool", False,
      "Stores the sparse-attention index's pooled keys in fp16 instead of fp32 (0.6 instead of 1.25 KB per token).",
      cli="--pool16", experimental=True),
    S("max_slots", "Concurrent batch slots", "context", "int", 1,
      "Maximum concurrent continuous-batching request slots (1 = single-stream; 2..64 enables parallel batching).",
      lo=1, hi=64, step=1),

    # ---- drafting
    S("mtp", "Load the MTP draft head", "drafting", "bool", True,
      "The model's multi-token-prediction head drafts tokens that one verify pass checks. With it loaded, drafting "
      "can be switched on and off while running. Off frees ~0.8 GB on the first GPU (one or two more expert layers "
      "fit there) but drafting cannot be switched on without a reload.", cli="--mtp"),
    S("drafts", "Most drafts a step", "drafting", "int", 6,
      "How many tokens the MTP head may draft for one verify pass (0 = plain decoding). Every value gives the same "
      "text; only the speed differs.", apply=LIVE, cli="--spec", lo=0, hi=7, step=1),
    S("p_draft", "Draft again while confidence is at least", "drafting", "float", 0.95,
      "Confidence-based draft length: draft j+1 is computed only while the drafts' chain confidence (the product of "
      "their probabilities) is at least this. 0 = always draft the maximum.", apply=LIVE, cli="--spec-p",
      lo=0.0, hi=0.99, step=0.05),
    S("p_verify", "Check drafts while confidence is at least", "drafting", "float", 0.6,
      "A computed draft is sent to the verify pass only while the chain confidence is at least this (the first draft "
      "always is). 0 = check every computed draft.", apply=LIVE, cli="--spec-pv", lo=0.0, hi=0.99, step=0.05),
    S("draft_vocab", "Draft vocabulary", "drafting", "int", 151643,
      "The MTP head scores at most N token ids: the first N of the draft token list, or without a list the first N "
      "ids (151,643 covers the common vocabulary; drafting outside it rarely pays off). 0 = all of them. Without a "
      "list, 98,304 is ~2.5% faster for English (cheaper draft rows, same accepted drafts) but slower for other "
      "languages, whose tokens sit higher (Chinese text: 64% of its tokens below 98,304, 85% below 151,643).",
      cli="--draft-vocab", lo=0, hi=248320, step=1, unit="ids"),
    S("draft_ids", "Draft token list", "drafting", "path", "server/draft_ids.txt",
      "File of the token ids the MTP drafts score (ids or a-b ranges). The default (129,438 ids, made by "
      "bench/hillclimb/draft_ids.py) is every id below 98,304, the special tokens, the 16K most common Han tokens and "
      "2K tokens each of Cyrillic, Arabic, Hangul, kana, Thai, accented Latin, Greek and Devanagari: faster than the "
      "first 151,643 ids for English (+1-2%), Chinese (+1%), Russian (+3%), Japanese and Korean (+7%). A list must "
      "leave out the end tokens <|im_end|> and <|endoftext|>: a drafted end would be fed, and the next turn could not "
      "reuse the cached conversation. Empty = the first ids.",
      cli="--draft-ids", advanced=True, note="Needs an engine built after 2026-12-08 (API 7); older ones ignore it."),
    S("spec_cond", "Skip unused drafts inside the CUDA graph", "drafting", "bool", True,
      "Conditional graph nodes skip drafts the confidence rule does not need. Off computes them anyway (same output; "
      "for checking).", cli="--no-cond", advanced=True, note="Needs an engine built after 2026-12-06."),

    # ---- gpus
    S("split", "First layer on the second GPU", "gpus", "int", -1,
      "The routed experts of this layer and every later one live on the second GPU (40 layers). -1 = automatic "
      "from free memory; 40 = all on the first GPU.", cli="--split", lo=-1, hi=40, step=1),
    S("gpu0", "Main GPU", "gpus", "int", 0,
      "CUDA device for the dense weights, caches and the first layers' experts (the larger card).", cli="--gpu0",
      lo=0, hi=15, experimental=True,
      note="Needs an engine built after 2026-12-06; only the default order (0 main, 1 second) has been tested."),
    S("gpu1", "Second GPU", "gpus", "int", 1, "CUDA device for the last layers' routed experts (-1 = single-GPU mode).", cli="--gpu1",
      lo=-1, hi=15, experimental=True, note="Needs an engine built after 2026-12-06."),
    S("graphs", "CUDA graphs", "gpus", "bool", True,
      "Decode and verify passes run as captured CUDA graphs. Off is much slower; for debugging.", cli="--no-graphs",
      advanced=True),
    S("hot_margin_mb", "Memory kept free on the main GPU for hot experts", "gpus", "int", 640,
      "With hot experts on, their copies use what the main GPU has free after all buffers minus this margin.",
      env="WHIZZFER_HOT_MARGIN_MB", lo=0, hi=8192, step=64, unit="MiB", advanced=True),
    S("cpu_mask", "CPU affinity mask", "gpus", "text", "",
      "Hex mask of the CPU cores the host threads run on (empty = automatic: the performance cores).",
      env="WHIZZFER_CPU_MASK", advanced=True),

    # ---- moe
    S("dedup", "Expert de-duplication", "moe", "choice", 3,
      "MoE kernels that read each expert once per verify pass for all tokens routed to it. On the second GPU only "
      "(3) is the fastest on the reference PC (+1.5% with up to 3 drafts, +5% at 8 tokens a pass): the main GPU's "
      "large L2 already serves its repeated expert reads.", cli="--dedup", choices=[(0, "Off (per-token kernels)"),
                                                     (1, "Gate/up and down, decode and verify (other rounding)"),
                                                     (2, "Verify gate/up only (same output)"),
                                                     (3, "Verify gate/up on the second GPU only (same output)")],
      advanced=True),
    S("hot_list", "Hot expert list", "moe", "path", "",
      "File of 'layer expert count' lines (most used first; make one with whizzfer.exe --route-stats and "
      "bench/hot/make_hot.py). Copies of those experts of the second GPU's layers go to the main GPU. Needs a budget. "
      "Turns de-duplication 1 on.", cli="--hot", advanced=True),
    S("hot_mb", "Hot expert budget", "moe", "int", 0, "Main-GPU memory for hot expert copies (0 = none).",
      cli="--hot-mb", lo=0, hi=8192, step=64, unit="MiB", advanced=True),

    # ---- kernels
    S("dense_attention", "Dense attention (no sparse selection)", "kernels", "bool", False,
      "Attends to every position instead of the top 512 index blocks. Slower past 2K tokens; for checking.",
      env="WHIZZFER_DENSE", advanced=True),
    S("dp4a_prefill", "Prompt reading without tensor cores", "kernels", "bool", False,
      "Uses the dp4a kernels instead of int8 mma for the prompt-reading projections. Slower; for checking.",
      env="WHIZZFER_DP4A", advanced=True),
    S("attn2_prefill", "Alternative prompt-reading attention kernel", "kernels", "bool", False,
      "The second prefill attention kernel (one block per query row group).", env="WHIZZFER_ATTN2", advanced=True),

    # ---- server
    S("engine_port", "Engine API port", "server", "int", 8092,
      "OpenAI-compatible API: http://127.0.0.1:PORT/v1 (local only). Applies at the next load.", apply=SERVER,
      lo=1024, hi=65535, step=1),
    S("ui_port", "UI port", "server", "int", 8093, "The web UI. Applies when the UI restarts.", apply=SERVER,
      lo=1024, hi=65535, step=1),
    S("allowed_hosts", "Names for access from other computers", "server", "text", "",
      "Further host names or addresses the UI and the API answer to (comma-separated, e.g. mypc, mypc.tail1234.ts.net"
      "), for a reverse proxy that keeps the Host header, such as tailscale serve. The servers "
      "still listen on 127.0.0.1 only; anyone who can reach the proxy can use and reconfigure whizzfer. Empty = "
      "this computer only. Applies when the UI restarts (the API: at the next load).", apply=SERVER),
    S("max_tokens", "Default reply length", "server", "int", 32768,
      "max_tokens when a request gives none (clamped to remaining context window automatically).", apply=SERVER, lo=1, hi=1048576,
      step=64, unit="tokens"),
    S("thinking", "Thinking on by default", "server", "bool", False,
      "Whether the chat page starts with the model's thinking turned on.", apply=SERVER),
    S("temperature", "Default temperature", "server", "float", 0.0,
      "Sampling temperature when a request gives none (0 = greedy). Sampling is exact (the model's distribution over "
      "the top_k / top_p set) and drafting keeps the same tokens; a request's seed makes the output repeatable.",
      apply=SERVER, lo=0.0, hi=2.0, step=0.05),
    S("top_p", "Default top_p", "server", "float", 1.0,
      "Nucleus sampling when a request gives none: the smallest set of likeliest tokens holding this much "
      "probability (1 = off).", apply=SERVER, lo=0.01, hi=1.0, step=0.01),
    S("top_k", "Default top_k", "server", "int", 0,
      "Sample only among the k likeliest tokens when a request gives none (0 = off).", apply=SERVER, lo=0,
      hi=100000, step=1),
]
BY_KEY = {s.key: s for s in SETTINGS}
SCHEMA = [s.schema() for s in SETTINGS]
DEFAULTS = {s.key: s.default for s in SETTINGS}

# drafting presets (every preset gives the same text; only the speed differs)
DRAFT_MODES = {
    "confidence": {"drafts": 6, "p_draft": 0.95, "p_verify": 0.6, "label": "Confidence",
                   "help": "Up to 6 drafts; each further one only while the draft head is very confident. Fastest overall."},
    "draft1": {"drafts": 1, "p_draft": 0.0, "p_verify": 0.0, "label": "1 draft a step",
               "help": "Slightly faster on plain prose."},
    "draft2": {"drafts": 2, "p_draft": 0.0, "p_verify": 0.0, "label": "2 drafts a step",
               "help": "Good on predictable output, slower on prose."},
    "off": {"drafts": 0, "p_draft": 0.0, "p_verify": 0.0, "label": "No drafting", "help": "Plain decoding."},
}

# per-engine live drafting/speculation modes
MLX_SPEC_MODES = {
    "auto": {"label": "Auto (draft + n-gram)", "help": "Combines zero-RAM prompt-lookup n-gram matching with the loaded draft model (hybrid cascade)."},
    "spec": {"label": "Draft model", "help": "Dual-cache speculative decoding using the loaded draft model only."},
    "ngram": {"label": "Prompt lookup (n-gram)", "help": "Zero-RAM prompt-lookup n-gram matching over prompt + output tokens."},
    "plain": {"label": "Plain", "help": "Standard single-token decoding without speculation."},
}

CLUSTER_SPEC_MODES = {
    "auto": {"label": "Auto", "help": "Automatically picks DFlash-2, MTP head, draft model, or zero-RAM n-gram."},
    "draft": {"label": "Draft model", "help": "Speculative decoding with a smaller Rank-0 MLX draft model."},
    "ngram": {"label": "Prompt lookup (n-gram)", "help": "Zero-RAM prompt-lookup n-gram matching."},
    "dflash2": {"label": "DFlash-2", "help": "Block-diffusion speculative decoding (when supported)."},
    "mtp": {"label": "MTP head", "help": "Multi-token prediction head (when supported)."},
    "off": {"label": "Plain", "help": "Standard single-token decoding without speculation."},
}

# whole-setup presets for the Settings page (applied over the current values)
PRESETS = {
    "default": {"label": "Default", "desc": "32K context, fp16 caches, up to 6 drafts by confidence. The tested setup.",
                "engines": ["qwen4"],
                "values": {"ctx": 32768, "prefill_chunk": 1024, "kv8": False, "pool16": False,
                           "mtp": True, "drafts": 6, "p_draft": 0.95, "p_verify": 0.6}},
    "long100k": {"label": "Long context (~100K)",
                 "desc": "102,400 tokens: int8 attention cache, fp16 index keys, 512-token prompt chunks, text-only (leaves out vision mmproj so 100K fits in 16+8 GB VRAM). Drafting stays on.",
                 "engines": ["qwen4"],
                 "values": {"ctx": 102400, "prefill_chunk": 512, "kv8": True, "pool16": True, "mtp": True, "mmproj": ""}},
    "long128k": {"label": "Long context (128K)",
                 "desc": "131,072 tokens: int8 attention cache, fp16 index keys, 512-token prompt chunks, text-only (fits 24L/16L split in 16+8 GB VRAM with full MTP drafting).",
                 "engines": ["qwen4"],
                 "values": {"ctx": 131072, "prefill_chunk": 512, "kv8": True, "pool16": True, "mtp": True, "mmproj": ""}},
    "no_drafting": {"label": "No MTP head (most layers on the main GPU)",
                    "desc": "Leaves the draft head out: ~0.8 GB more room on the main GPU, plain decoding only.",
                    "engines": ["qwen4"],
                    "values": {"mtp": False, "drafts": 0}},
    "mlx_turbo": {"label": "Apple Silicon Turbo (Auto + Batching)",
                  "desc": "Auto hybrid speculation (draft + zero-RAM n-gram), continuous batching enabled, 32K context.",
                  "engines": ["mlx"],
                  "values": {"mlx_spec_mode": "auto", "mlx_num_draft_tokens": 5, "mlx_ngram_draft_tokens": 8,
                             "mlx_continuous_batching": True, "mlx_ctx": 32768, "mlx_kv_bits": "none"}},
    "mlx_ngram_0ram": {"label": "Zero-RAM Prompt Lookup (N-gram)",
                       "desc": "Prompt-lookup n-gram acceleration with 0 extra GPU memory + 8-bit KV cache for long contexts.",
                       "engines": ["mlx"],
                       "values": {"mlx_spec_mode": "ngram", "mlx_ngram_draft_tokens": 8,
                                  "mlx_continuous_batching": True, "mlx_ctx": 65536, "mlx_kv_bits": "8"}},
    "mlx_cluster_peak": {"label": "Cluster Peak RAM (Auto TP/PP)",
                         "desc": "Keep all active weights in pooled wired RAM across Macs with SSD KV parking.",
                         "engines": ["mlx-cluster"],
                         "values": {"cluster_parallelism": "auto", "cluster_memory_mode": "peak_ram",
                                    "cluster_kv_park_ssd": True, "cluster_spec_mode": "auto", "mlx_ctx": 32768}},
}


def mode_of(values):
    """the DRAFT_MODES name matching the drafting values, or None (custom)"""
    for name, m in DRAFT_MODES.items():
        if values.get("drafts") == m["drafts"] and (
                m["drafts"] == 0 or (abs(values.get("p_draft", 0) - m["p_draft"]) < 1e-6 and
                                     abs(values.get("p_verify", 0) - m["p_verify"]) < 1e-6)):
            return name
    return None


def defaults():
    return {s.key: s.default for s in SETTINGS}


def validate(values, partial=False):
    """(coerced values, errors) for a dict of settings; unknown keys are errors"""
    out, errs = {}, []
    for k, v in (values or {}).items():
        s = BY_KEY.get(k)
        if s is None:
            errs.append(f"unknown setting {k!r}")
            continue
        try:
            out[k] = s.coerce(v)
        except (TypeError, ValueError) as e:
            errs.append(str(e) if str(e).startswith(k) else f"{k}: {e}")
    if not partial:
        full = dict(defaults(), **out)
        if full["drafts"] and not full["mtp"]:
            errs.append("drafts: drafting needs the MTP head (turn 'Load the MTP draft head' on, or set drafts to 0)")
        if full["gpu0"] == full["gpu1"] and full["split"] != 40:
            errs.append("gpu1: the two GPUs must be different devices (or set split=40 / gpu1=-1 for single-GPU mode)")
        if full["hot_list"] and not full["hot_mb"]:
            errs.append("hot_mb: a hot expert list needs a budget")
    if "allowed_hosts" in out:
        try:
            allowed_hosts(out)
        except ValueError as e:
            errs.append(str(e))
    return out, errs


_HOST_RE = re.compile(r"\[[0-9a-f:.]+\]|[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*")


def allowed_hosts(values):
    """the allowed_hosts setting as a tuple of lower-case names / addresses without ports (ValueError if malformed).
    Accepts commas or spaces between entries, a port or a pasted URL (both dropped) and bare IPv6 addresses."""
    out = []
    for h in (values.get("allowed_hosts") or "").replace(",", " ").split():
        raw, h = h, h.lower()
        if raw == "*":
            if "*" not in out:
                out.append("*")
            continue
        if "://" in h:
            h = urlsplit(h).netloc
        if h.count(":") >= 2 and not h.startswith("["):
            h = f"[{h}]"  # a bare IPv6 address
        elif h.startswith("["):
            h = h[:h.find("]") + 1] if "]" in h else h
        else:
            h = h.partition(":")[0]
        h = h.rstrip(".")
        if not _HOST_RE.fullmatch(h):
            raise ValueError(f"allowed_hosts: {raw!r} is not a host name or address (list each name; no wildcards)")
        if h not in out:
            out.append(h)
    return tuple(out)


def load_config(path=None):
    """saved values from whizzfer.json (missing file: {}); raises ValueError on a broken file"""
    path = path or CONFIG_PATH
    if not os.path.exists(path):
        return {}
    raw = load_raw(path)
    vals, errs = validate(raw.get("settings") or {}, partial=True)
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    return vals


# top-level sections of whizzfer.json besides "settings" (server/deployments.py owns them; kept by save_config)
SECTIONS = ("deployments", "installs", "mlx_installs", "api_keys", "workspace", "cluster")


def load_raw(path=None):
    """the whole whizzfer.json as a dict (missing file: {}); a file of bare settings comes back as {"settings": ...}"""
    path = path or CONFIG_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: not a JSON object")
    if "settings" not in raw and not any(k in raw for k in SECTIONS):
        raw = {"settings": raw}
    return raw


def save_raw(raw, path=None):
    """writes the whole file (atomically)"""
    path = path or CONFIG_PATH
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def save_config(values, path=None):
    """writes the values that differ from the defaults (plus the file paths) to whizzfer.json's "settings"; the
    file's other top-level keys (deployments, installs, api_keys, workspace) are kept"""
    path = path or CONFIG_PATH
    vals, errs = validate(values, partial=True)
    if errs:
        raise ValueError("; ".join(errs))
    d = defaults()
    keep = {k: v for k, v in vals.items() if v != d[k] or BY_KEY[k].group == "files"}
    try:
        raw = load_raw(path)
    except (ValueError, OSError):
        raw = {}
    save_raw({"settings": keep, **{k: v for k, v in raw.items() if k != "settings"}}, path)
    return keep


def resolve(overrides=None, path=None):
    """defaults <- config file <- overrides"""
    v = defaults()
    v.update(load_config(path))
    if overrides:
        o, errs = validate(overrides, partial=True)
        if errs:
            raise ValueError("; ".join(errs))
        v.update(o)
    return v


def abspath(p):
    """a configured path, relative ones taken from the repository root"""
    if not p:
        return ""
    p = os.path.expandvars(os.path.expanduser(p))
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def engine_env(values):
    """environment variables the engine reads (set before it loads)"""
    env = {}
    for s in SETTINGS:
        if not s.env:
            continue
        v = values.get(s.key, s.default)
        if s.kind == "bool":
            if v:
                env[s.env] = "1"
        elif v not in ("", None) and v != s.default:
            env[s.env] = str(v)
    return env


_exe_help = {}


def exe_knows(exe, flag):
    """whether the engine CLI's --help lists a flag (cached by path and modification time)"""
    import subprocess
    p = abspath(exe)
    try:
        key = (p, os.path.getmtime(p))
    except OSError:
        return False
    if key not in _exe_help:
        try:
            r = subprocess.run([p, "--help"], capture_output=True, text=True, timeout=30)
            _exe_help[key] = (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError):
            _exe_help[key] = ""
    return flag in _exe_help[key]


def cli_args(values, drafting=True):
    """whizzfer.exe flags for the load-time settings (the Tests page). drafting=False: no MTP flags (the test adds
    its own)."""
    v = dict(defaults(), **values)
    a = ["--trunk", abspath(v["model"]), "--engram", abspath(v["ngram"]), "--ctx", str(v["ctx"]),
         "--split", str(v["split"])]
    if v["prefill_chunk"] != 1024:
        a += ["--prefill-chunk", str(v["prefill_chunk"])]
    if not v["graphs"]:
        a.append("--no-graphs")
    if v["gpu0"] != 0 or v["gpu1"] != 1:
        a += ["--gpu0", str(v["gpu0"]), "--gpu1", str(v["gpu1"])]
    if not v["spec_cond"]:
        a.append("--no-cond")
    if v["kv8"]:
        a.append("--kv8")
    if v["pool16"]:
        a.append("--pool16")
    if v["hot_list"] and v["hot_mb"]:
        a += ["--hot", abspath(v["hot_list"]), "--hot-mb", str(v["hot_mb"])]
    elif v["dedup"] == 1:
        a.append("--dedup")
    elif v["dedup"] == 2:
        a.append("--dedup2")
    elif v["dedup"] == 3:
        a.append("--dedup3")
    if drafting and v["mtp"]:
        a += ["--draft-vocab", str(v["draft_vocab"])]
        if v["draft_ids"] and exe_knows(v["engine_exe"], "--draft-ids"):  # older CLIs reject the flag
            a += ["--draft-ids", abspath(v["draft_ids"])]
        if v["drafts"]:
            a += ["--spec", str(v["drafts"]), "--spec-p", str(v["p_draft"]), "--spec-pv", str(v["p_verify"])]
        else:
            a.append("--mtp")
    return a


def markdown():
    rows = ["# whizzfer settings", "",
            "Generated from `server/settings.py` (`python server/settings.py --markdown`). Set them on the UI's "
            "Settings page, in `whizzfer.json` (`{\"settings\": {\"ctx\": 65536, ...}}`), or as `serve.py` "
            "options (`--set ctx=65536`). The flag column gives the matching option of the command-line engine "
            "(`whizzfer.exe`) or the environment variable the engine reads.", "",
            "**Applies:** *live* = changes while the engine runs; *load* = at the next model load; *server* = UI and "
            "server settings.", ""]
    for g, title in GROUPS:
        rows += [f"## {title}", "", "| Key | Setting | Default | Applies | whizzfer.exe flag / env var | Description |",
                 "|---|---|---|---|---|---|"]
        for s in SETTINGS:
            if s.group != g:
                continue
            d = s.default
            d = "auto" if (s.key == "split" and d == -1) else ("" if d == "" else json.dumps(d))
            extra = s.help
            if s.choices:
                extra += " Values: " + "; ".join(f"`{v}` {l}" for v, l in s.choices) + "."
            if s.experimental:
                extra += " *Experimental.*"
            if not s.available and s.note:
                extra += " *" + s.note + "*"
            how = " ".join(f"`{x}`" for x in (s.cli, s.env) if x)
            rows.append(f"| `{s.key}` | {s.label}{' (' + s.unit + ')' if s.unit else ''} | {d} | {s.apply} | {how} | "
                        f"{extra} |")
        rows.append("")
    rows += ["## Drafting presets", "", "| Preset | Drafts | p_draft | p_verify | |", "|---|---|---|---|---|"]
    for k, m in DRAFT_MODES.items():
        rows.append(f"| `{k}` | {m['drafts']} | {m['p_draft']} | {m['p_verify']} | {m['help']} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    if "--markdown" in sys.argv:
        sys.stdout.write(markdown())
    elif "--check" in sys.argv:
        try:
            v = resolve()
        except ValueError as e:
            print("config error:", e)
            sys.exit(1)
        _, errs = validate(v)
        for k in ("model", "ngram", "tokenizer", "engine_dll", "engine_exe"):
            p = abspath(v[k])
            print(f"{k:12s} {'ok     ' if p and os.path.exists(p) else 'MISSING'} {p}")
        for e in errs:
            print("error:", e)
        print(json.dumps({k: v[k] for k in v if BY_KEY[k].group != "files"}, indent=1))
        sys.exit(1 if errs else 0)
    else:
        print(__doc__)
