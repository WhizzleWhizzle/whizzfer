#pragma once
// Whizzfer q35: Unified Qwen3.5-9B / pewdsiepie/Ajax-9B CUDA Engine
// Supports BOTH Option A (GGUF: Q4_K / Q6_K / Q5_K / Q8_0 / IQ4_XS / F16 / BF16)
//           AND Option B (EXL3: ExLlamaV3 2..8 bpw trellis reusing mg2_exl3.cuh)
// with up to 2 simultaneous hot-swappable LoRAs (e.g., ajax-adapter + S2S-OPSD),
// continuous multi-slot batching (B=1..64), and CUDA Graphs.

#include <cstdint>
#include <string>

namespace q35 {

// Qwen3.5-9B / Ajax-9B canonical dimensions (overridable from GGUF/config metadata if needed)
constexpr int Q35_LAYERS      = 32;
constexpr int Q35_FULL_INT    = 4;       // layers 3, 7, 11, 15, 19, 23, 27, 31 are full_attention (8 total; 24 GDN)
constexpr int Q35_N_GDN       = 24;
constexpr int Q35_N_ATTN      = 8;
constexpr int Q35_DIM         = 4096;
constexpr int Q35_FF          = 12288;
constexpr int Q35_VOCAB       = 248320;
constexpr int Q35_NQH         = 16;
constexpr int Q35_NKVH        = 4;
constexpr int Q35_HD          = 256;
constexpr int Q35_QDIM        = Q35_NQH * Q35_HD;   // 4096
constexpr int Q35_QGDIM       = Q35_NQH * Q35_HD * 2; // 8192 (interleaved Q|gate per head)
constexpr int Q35_KVDIM       = Q35_NKVH * Q35_HD;  // 1024
constexpr int Q35_NROT        = 64;                 // partial_rotary_factor = 0.25 * 256
constexpr int Q35_GDN_NK      = 16;
constexpr int Q35_GDN_NV      = 32;
constexpr int Q35_GDN_DK      = 128;
constexpr int Q35_GDN_DV      = 128;
constexpr int Q35_GDN_QDIM    = Q35_GDN_NK * Q35_GDN_DK; // 2048
constexpr int Q35_GDN_KDIM    = Q35_GDN_NK * Q35_GDN_DK; // 2048
constexpr int Q35_GDN_VDIM    = Q35_GDN_NV * Q35_GDN_DV; // 4096
constexpr int Q35_GDN_QKVDIM  = Q35_GDN_QDIM + Q35_GDN_KDIM + Q35_GDN_VDIM; // 8192
constexpr int Q35_GDN_CONV    = 4;
constexpr int Q35_MAX_BATCH   = 64;
constexpr int Q35_MAX_PF      = 256;
constexpr int Q35_MAX_LORAS   = 2;
constexpr int Q35_MAX_RANK    = 64;

constexpr uint32_t Q35L_MAGIC   = 0x4C353351u; // "Q35L"
constexpr uint32_t Q35L_VERSION = 1u;

enum Q35Backend : int {
    BACKEND_GGUF = 0,
    BACKEND_EXL3 = 1,
};

enum Q35LoraMod : int {
    LORA_GDN_QKV  = 0,  // 4096 -> 8192  (in_proj_qkv / attn_qkv)
    LORA_GDN_Z    = 1,  // 4096 -> 4096  (in_proj_z   / attn_gate)
    LORA_GDN_A    = 2,  // 4096 -> 32    (in_proj_a   / ssm_alpha)
    LORA_GDN_B    = 3,  // 4096 -> 32    (in_proj_b   / ssm_beta)
    LORA_GDN_OUT  = 4,  // 4096 -> 4096  (out_proj    / ssm_out)
    LORA_ATTN_Q   = 5,  // 4096 -> 8192  (q_proj      / attn_q)
    LORA_ATTN_K   = 6,  // 4096 -> 1024  (k_proj      / attn_k)
    LORA_ATTN_V   = 7,  // 4096 -> 1024  (v_proj      / attn_v)
    LORA_ATTN_O   = 8,  // 4096 -> 4096  (o_proj      / attn_output)
    LORA_MLP_GATE = 9,  // 4096 -> 12288 (gate_proj   / ffn_gate)
    LORA_MLP_UP   = 10, // 4096 -> 12288 (up_proj     / ffn_up)
    LORA_MLP_DOWN = 11, // 12288 -> 4096 (down_proj   / ffn_down)
    LORA_NUM_MODS = 12,
};

struct Q35LoraFileHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  num_entries;
    int32_t  default_rank;
    float    alpha;
    int32_t  n_layers;
    int32_t  reserved[2];
};

struct Q35LoraEntryHeader {
    int32_t layer;
    int32_t mod_id;
    int32_t rank;
    int32_t in_f;
    int32_t out_f;
    float   alpha;
};

struct Options {
    std::string model_path;                       // .gguf file (Option A) OR EXL3 safetensors dir (Option B)
    std::string lora_paths[Q35_MAX_LORAS];        // up to 2 composable LoRA adapters (.bin or .gguf)
    float       lora_scales[Q35_MAX_LORAS] = {1.0f, 1.0f};
    int         max_ctx     = 8192;
    int         max_slots   = 1;                  // 1..64 concurrent continuous-batching slots
    int         gpu         = 0;                  // CUDA device ordinal (respects CUDA_VISIBLE_DEVICES)
    int         kv_q8       = 1;                  // 1 = Q8_0 KV cache (17 KB/tok), 0 = FP16 KV cache (32 KB/tok)
    int         use_graphs  = 1;                  // CUDA Graphs for B=1..32 decode
    int         pf_chunk    = 256;                // prefill chunk size (up to 256)
    int         verbose     = 1;
    int         gdn_interleaved = -1;             // -1 = auto (GGUF=1 if needed, else 0), 0=h&15, 1=h>>1
};

struct SamplingParams {
    float    temperature = 0.0f;
    float    top_p       = 0.95f;
    int      top_k       = 20;
    uint32_t seed        = 42;
};

struct ModelInfo {
    Q35Backend backend     = BACKEND_GGUF;
    int        n_layers    = Q35_LAYERS;
    int        hidden_size = Q35_DIM;
    int        ff_size     = Q35_FF;
    int        vocab_size  = Q35_VOCAB;
    int        max_ctx     = 0;
    int        max_slots   = 1;
    int        n_loras     = 0;
    double     vram_gb     = 0.0;
};

} // namespace q35
