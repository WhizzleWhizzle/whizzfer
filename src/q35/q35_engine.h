#pragma once
// Public C++ interface for Whizzfer q35 (Qwen3.5-9B / pewdsiepie/Ajax-9B)
// Supports BOTH Option A (GGUF) and Option B (EXL3) + 2 Composable Live LoRAs + Continuous Batching.

#include "q35_common.h"
#include <cstdint>
#include <string>
#include <vector>

namespace q35 {

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool load(const Options& opt, std::string* err = nullptr);
    void unload();

    // Hot-load or hot-scale LoRA slot idx in {0, 1}
    bool load_lora(int idx, const std::string& path, float scale, std::string* err = nullptr);
    void set_lora_scale(int idx, float scale);
    float get_lora_scale(int idx) const;
    int  num_loras() const;

    const ModelInfo& info() const;
    int max_ctx() const;
    int max_slots() const;

    // Single-slot & multi-slot operations
    void reset();
    void reset_slot(int slot);
    int  slot_pos(int slot) const;
    int  slot_cur_tok(int slot) const;
    int  slot_history(int slot, int* out, int cap) const;
    void set_slot_sampling(int slot, const SamplingParams& sp);

    // Exact GPU-to-GPU prefix fork (copies KV[0..n_prefix) + GDN state if n_prefix == slot_pos(src))
    int  fork_slot(int src_slot, int dst_slot, int n_prefix);

    // Prefill a chunk of tokens into `slot` starting at `pos0` (resets slot if pos0 == 0).
    // Returns next token if compute_logits==true, else 0; < 0 on error.
    int  prefill_slot_chunk(int slot, const int* toks, int n, int pos0, bool compute_logits = true);

    // Lockstep batched decode across B = 1..max_slots heterogeneous slots!
    // Advances each slot by 1 token (feeding its cur_tok at its current pos) and writes next tokens to out_toks.
    bool decode_batch(const int* slots, int B, int* out_toks);

    // Synthetic/real EXL3 self-test (tests all 12 Qwen3.5 projection shapes + GDN + FullAttn on GPU!)
    bool run_exl3_selftest(std::string* report = nullptr);

private:
    struct Impl;
    Impl* p = nullptr;
};

} // namespace q35
