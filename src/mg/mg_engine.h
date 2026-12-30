// Muse Glimmer 1.5 (30B dense NVFP4) + DFlash-2 (5-layer NVFP4) Dual-GPU CUDA Engine.
#pragma once
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace mg {

struct Options {
    std::string model_dir;        // path to Muse-Glimmer-1.5-30B-NVFP4 directory
    std::string draft_dir;        // optional path to DFlash-2 assistant dir (auto-detects <model_dir>-assistant if empty)
    int max_ctx = 131072;         // max sequence context length (up to 1048576; 3,744 B/tok global KV!)
    int max_slots = 1;            // concurrent KV slots for continuous batching (1..64; 1 = legacy single-stream)
    int kv_fp4 = 1;               // 1 = QAT unit-scale NVFP4 on 13 global NoPE layers, 0 = BF16 diagnostic
    int use_dflash = 1;           // 1 = load & enable DFlash-2 drafter if available
    int gpu0_layers = -1;         // -1 = auto-maximize GPU 0 layers based on free VRAM
    int pf_chunk = 256;           // prefill chunk size (default 256)
    int use_graphs = 1;           // 1 = CUDA graph capture for n=1, verify (2..16), and DFlash-2 draft (16)
    int df_embd_norm = 0;         // 0 = raw embed_tokens in DFlash-2 (upstream default); 1 = diagnostic RMSNorm
    int df_softcap_mode = 0;      // 0 = raw lm_head logits (official assistant config.json default); 1/2 = diagnostic
    int verbose = 1;
};

struct SamplingParams {
    float temperature = 0.0f;     // <= 0 = greedy argmax
    float top_p = 0.95f;
    int top_k = 64;
    uint32_t seed = 42;
};

struct DraftResult {
    int n_draft = 0;              // 0..15 proposed tokens
    int toks[15] = {};
    // For probabilistic exact speculative rejection sampling (temperature > 0):
    int cand_ids[15][16] = {};
    float cand_q[15][16] = {};
    float chosen_q[15] = {};
};

struct VerifyOut {
    int n_emit = 0;               // total new non-EOS tokens produced (<= max_emit)
    int n_acc = 0;                // accepted drafts before stop/reject
    int n_commit = 0;             // number of input tokens committed into KV + DFlash-2 ring (1..n_draft+1)
    int next_tok = -1;            // next anchor token (or EOS token if hit_eos == 1)
    int hit_eos = 0;              // 1 if an EOS token was produced/accepted
    int toks[16] = {};            // emitted non-EOS tokens
    int drafted[16] = {};         // 1 for accepted drafts, 0 for bonus token
    int committed[16] = {};       // input tokens committed at [pos .. pos + n_commit - 1]
};

class Engine {
public:
    Engine();
    ~Engine();

    bool load(const Options& opt, std::string* err);
    void unload();
    void reset();

    bool is_loaded() const;
    bool has_dflash() const;
    bool slot_has_dflash(int slot, int pos) const;
    int max_ctx() const;
    int max_slots() const;
    int split_layer() const;      // number of layers on GPU 0 (0..52)
    int num_gpus() const;

    // Seed / re-seed RNGs for exact stochastic sampling + DFlash-2 probabilistic drafting.
    void set_seed(uint32_t seed);
    void set_slot_seed(int slot, uint32_t seed);

    // Reset a specific slot's SWA ring & DFlash-2 ownership (default slot 0 via reset()).
    void reset_slot(int slot);

    // Fast GPU-to-GPU shared-prefix fork: copies committed KV [0..n_prefix) from src_slot to dst_slot.
    void fork_slot(int src_slot, int dst_slot, int n_prefix);

    // Prefill toks[0..n-1] starting at position `pos0`, returning the sampled/greedy next token
    // from position `pos0 + n - 1` (and injecting the tail <= 2048 tokens into DFlash-2 KV ring!).
    int prefill(const int* toks, int n, int pos0, const SamplingParams& sp);
    int prefill_slot(int slot, const int* toks, int n, int pos0, const SamplingParams& sp,
                     bool compute_logits = true, bool claim_dflash = true);

    // Single-token decode step (no DFlash-2 draft): feeds `tok` at `pos`, injects its tap into DFlash-2 (if enabled),
    // and returns the next sampled/greedy token.
    int decode_one(int tok, int pos, const SamplingParams& sp);
    int decode_one_slot(int slot, int tok, int pos, const SamplingParams& sp);

    // Lockstep continuous-batching decode for B = 1..64 heterogeneous slots & positions!
    // Feeds toks[b] at positions[b] into slots[b] in ONE batched pass across all 52 layers, writing next tokens to out_toks[b].
    void decode_batch(const int* slots, const int* toks, const int* positions, int B,
                      const SamplingParams* sps, int* out_toks);

    // DFlash-2 speculative draft + target verify step:
    // Anchor token `anchor_tok` at position `pos` (the last emitted token, not yet fed to target).
    // 1. Drafts `n_draft` tokens (1..15) using DFlash-2 starting from `anchor_tok` at `pos` (ctx_len = pos).
    // 2. Verifies `[anchor_tok, draft_0, ..., draft_{n_draft-1}]` in ONE parallel target forward pass.
    // 3. Injects ONLY the `acc + 1` accepted positions (`pos .. pos + acc`) into DFlash-2 KV ring.
    // 4. Fills `out` with accepted drafts + bonus token.
    void decode_dflash(int anchor_tok, int pos, int n_draft, int max_emit,
                       const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out);
    void decode_dflash_slot(int slot, int anchor_tok, int pos, int n_draft, int max_emit,
                            const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out);

    // ---- Prefix-cache checkpoints (saves 39 SWA active windows + 5 DFlash-2 SWA active windows; global KV stays on GPU!)
    size_t ckpt_bytes(int pos) const;
    void ckpt_save(void* dst, int pos, int slot = 0) const;
    void ckpt_load(const void* src, int pos, int slot = 0);

    // ---- Full multi-session RAM snapshot (39 SWA + 13 Global NoPE [0..pos) + 5 DFlash-2 SWA)
    size_t state_bytes(int pos) const;
    void state_save(void* dst, int pos, int slot = 0) const;
    void state_load(const void* src, int pos, int slot = 0);

    // Diagnostics / stats
    struct Info {
        int num_gpus = 0;
        int gpu0_layers = 0;
        int gpu1_layers = 0;
        int kv_fp4 = 1;
        int has_dflash = 0;
        int max_ctx = 0;
        int max_slots = 1;
        size_t gpu0_vram_mb = 0;
        size_t gpu1_vram_mb = 0;
        size_t host_pinned_mb = 0;
    };
    Info info() const;

private:
    struct Impl;
    Impl* p;
};

}  // namespace mg
