// Whizzfer mg2: High-Speed EXL3 + M=32 Speculative Tree + Suffix Grafting + TQ3 262K KV + Fused r=16 LoRA Engine
// Target: Meta Muse-Glimmer-1.5-30B (EXL3-KFC / Ember-Glimmer-1.5-30B) + Honkware 2.8bpw EXL3 DFlash-2
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mg2 {

struct Options {
    std::string model_dir;              // EXL3 target dir (e.g. F:\LLM\ember-glimmer-1.5-30b)
    std::string draft_dir;              // optional EXL3 DFlash-2 dir (e.g. F:\LLM\mg-assistant-exl3-2.8bpw)
    std::string lora_path;              // optional converted FP16 r=16 LoRA binary (mg2_lora.bin)
    int   max_ctx         = 262144;     // max context (262K fits in 650 MiB pure VRAM with KV_TQ3!)
    int   max_slots       = 1;          // concurrent KV cache slots (1..64) for continuous batching
    int   gpu             = 0;          // CUDA device index (0-based within CUDA_VISIBLE_DEVICES)
    int   alias_layers    = 0;          // 0 = full 52 layers; >0 = load first N layers and alias weights modulo N (for 8GB GPU testing)
    int   kv_mode         = 0;          // 0 = TQ3 (3-bit Hadamard Lloyd-Max, 2,600 B/tok), 1 = Q4_0 (3,744 B/tok), 2 = FP16
    int   swa_q8          = 0;          // 1 = store 39 SWA layers in Q8_0 (47 MiB vs 89 MiB FP16; saves 42 MiB VRAM!)
    int   use_dflash      = 1;          // 1 = load & use DFlash-2 drafter if draft_dir given
    int   use_1b_head     = 1;          // 1 = build 1-bit Lloyd-Max block-screen draft lm_head (160 MiB)
    int   screen_blocks   = 16;         // R blocks per draft slot in 1-bit block-screen (U=70 union = 1 exact 70-SM wave!)
    int   tree_width      = 16;         // speculative verify tree width: 16, 24, or 32
    int   use_suffix      = 1;          // 1 = O(1) 4-gram suffix-match grafting (extends depths 16..31 when W > 16!)
    int   tap_shift       = 1;          // DFlash-2 tap shift: 1 = output of layers {1,13,25,37,49} (verified vs ExLlamaV3!)
    int   u_scale_mode    = 0;          // DFlash-2 unary logit scale: 0 = raw lm_head logits (official DFlash-2 default!)
    int   fast_norm       = 1;          // 1 = 64..128-CTA split-DIM post/pre-norm for M<=32 verify (4x SM occupancy!)
    int   dump_draft      = 0;          // 1 = print step-0 DFlash-2 top-5 vs target diagnostic
    int   use_graphs      = 1;          // 1 = CUDA graph capture for decode/verify/draft
    int   pf_chunk        = 256;        // wide prefill chunk size (default 256; capped to 128 when LoRA loaded)
    float lora_scale      = 1.0f;       // initial LoRA multiplier (hot-toggleable via set_lora_scale)
    float greedy_beta     = 0.80f;      // tree-builder inverse temperature for greedy mode (on raw logits)
    float stoch_q_beta    = 0.196116f;  // tree-builder base scale for stochastic mode (divided by temp -> matches OUT_MULT/T!)
    int   verbose         = 1;
};

struct SamplingParams {
    float    temperature = 0.0f;        // <= 0 = greedy argmax
    float    top_p       = 0.95f;
    int      top_k       = 64;
    uint32_t seed        = 42;
};

struct VerifyOut {
    int n_emit    = 0;                  // total new non-EOS tokens produced
    int n_acc     = 0;                  // accepted drafts before stop/reject
    int n_commit  = 0;                  // committed nodes (1..32)
    int next_tok  = -1;                 // next anchor token (or EOS)
    int hit_eos   = 0;
    int toks[32]      = {};
    int drafted[32]   = {};
    int committed[32] = {};
};

struct StepProfile {
    double draft_ms  = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double inject_ms = 0.0;
    int    steps     = 0;
};

struct EngineInfo {
    int    kv_mode        = 0;
    int    max_ctx        = 0;
    int    max_slots      = 1;
    int    has_dflash     = 0;
    int    has_lora       = 0;
    int    has_vision     = 0;
    int    tree_width     = 16;
    size_t weight_vram_mb = 0;
    size_t kv_vram_mb     = 0;
    size_t draft_vram_mb  = 0;
    size_t lora_vram_mb   = 0;
    size_t scratch_vram_mb = 0;
    size_t total_vram_mb  = 0;
    size_t host_pinned_mb = 0;
};

class Engine {
public:
    Engine();
    ~Engine();

    bool load(const Options& opt, std::string* err);
    void unload();
    void reset();
    void reset_slot(int slot);

    bool is_loaded()  const;
    bool has_dflash() const;
    bool has_lora()   const;
    int  max_ctx()    const;
    int  max_slots()  const;
    bool slot_has_dflash(int slot, int pos) const;

    void set_seed(uint32_t seed);
    void set_slot_seed(int slot, uint32_t seed);
    void set_lora_scale(float mult);    // Hot-toggle LoRA (0.0 = Base, 1.0 = S2S-OPSD) with ZERO reload!
    void set_tree_width(int width);     // Live-switch verify tree width (16, 24, or 32)

    // Fast GPU-to-GPU shared-prefix KV clone: copies [0..n_prefix) Global KV + active SWA window from src_slot -> dst_slot!
    bool fork_slot(int src_slot, int dst_slot, int n_prefix);

    // Prefill toks[0..n-1] starting at pos0 (uses Wide W=256 INT8 prefill + chunked DFlash-2 tail inject).
    // Returns greedy/sampled next token at pos0 + n - 1 (or -1 if compute_logits==false).
    int prefill(const int* toks, int n, int pos0, const SamplingParams& sp);
    int prefill_slot(int slot, const int* toks, int n, int pos0, const SamplingParams& sp,
                     bool claim_dflash = true, bool compute_logits = true);

    // Plain single-token decode (M=1).
    int decode_one(int tok, int pos, const SamplingParams& sp);
    int decode_one_slot(int slot, int tok, int pos, const SamplingParams& sp);

    // Continuous-batching lockstep decode for B concurrent slots (B in 1..64)!
    // Each item i feeds toks[i] into slot slots[i] at position positions[i], sampling with sps[i] -> out_toks[i].
    bool decode_batch(const int* slots, const int* toks, const int* positions, int B,
                      const SamplingParams* sps, int* out_toks);

    // Linear multi-token verify test helper (verifies toks[0..n-1] at pos0, writes argmax[0..n-1]).
    // Used to assert 100% bit-identical parity between M=1, M=16, M=24, and M=32!
    bool verify_linear_test(const int* toks, int n, int pos0, int* out_argmax);

    // Full DFlash-2 + M=16/24/32 Tree + Suffix Grafting speculative decode step!
    void decode_spec(int anchor_tok, int pos, int max_emit,
                     const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out);
    void decode_spec_slot(int slot, int anchor_tok, int pos, int max_emit,
                          const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out);

    // Prefix-cache checkpoints (39 target SWA + 5 DFlash-2 SWA active windows; global KV stays on GPU!)
    size_t ckpt_bytes(int pos) const;
    void   ckpt_save(void* dst, int pos) const;
    void   ckpt_load(const void* src, int pos);
    void   ckpt_save_slot(int slot, void* dst, int pos) const;
    void   ckpt_load_slot(int slot, const void* src, int pos);

    // Full multi-session RAM snapshot (39 SWA + 13 Global [0..pos) + 5 DFlash-2 SWA)
    size_t state_bytes(int pos) const;
    void   state_save(void* dst, int pos) const;
    void   state_load(const void* src, int pos);
    void   state_save_slot(int slot, void* dst, int pos) const;
    void   state_load_slot(int slot, const void* src, int pos);

    // Zero-VRAM 6-bpw EXL3 Vision encoder (streams 50 layers through existing scratch arena, 0 persistent VRAM!)
    // Input: RGB bytes [H, W, 3] (H, W multiples of 28 = patch 14 * merge 2).
    // Writes (H/28)*(W/28) projected BF16 vision token embeddings [n_vis_toks, 6656] into out_bf16.
    bool encode_image_rgb(const uint8_t* rgb, int height, int width,
                          std::vector<uint16_t>* out_bf16, int* out_tokens, std::string* err);

    // Prefill mixed text + vision embeddings (where tok == -1 consumes next BF16 vector from vis_embeds!)
    int prefill_multimodal(const int* toks, int n, const uint16_t* vis_embeds_bf16, int n_vis,
                           int pos0, const SamplingParams& sp);
    int prefill_multimodal_slot(int slot, const int* toks, int n, const uint16_t* vis_embeds_bf16, int n_vis,
                                int pos0, const SamplingParams& sp, bool claim_dflash = true, bool compute_logits = true);

    // Profiling & info
    EngineInfo  info() const;
    StepProfile profile() const;
    void        reset_profile();
    void        run_cuda_profile();  // Prints exact per-kernel CUDA-event breakdown of Verify, Draft, Inject, Prefill

private:
    struct Impl;
    Impl* p;
};

}  // namespace mg2
