// Mistral 5 Nano engine (NemoChonk-Nano-95B-A7B-Preview): load + decode step.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

struct Options {
    std::string model_dir;
    int quant = 1;            // the model's activation quantization recipe (MXFP8 / fp8 KV); 0 for exactness checks
    int max_ctx = 2048;       // positions (native DSA top-2048 indexer kicks in automatically above 2048)
    int max_slots = 1;        // concurrent KV/GDP slots for continuous batching (1..64; 1 = legacy single-stream)
    int dense_attn = 0;       // 1 = disable DSA top-2048 selection and attend densely (diagnostics / A-B checks)
    int dev0_layers = -1;     // MoE layers with experts in the 5070 Ti's VRAM (-1: as many as fit)
    int dev1_layers = -1;     // ... in the 3070's VRAM (-1: as many as fit; 0: no second GPU)
    int cpu_threads = 14;
    int zc_experts = 3;       // of each RAM layer's 10 experts, how many GPU 0 reads from pinned RAM (zero-copy)
    int zc_blocks = 8;        // row-block groups per zero-copy expert (fewer blocks, more loads each)
    int stamps = 0;           // per-layer GPU timestamps (diagnostics)
    int routes = 0;           // keep each step's routes for dump_routes (without the stream dumps)
    int prof = 0;             // GPU time per kernel kind (a timestamp after every launch; slows the step a little)
    int c12 = 1;              // BF16 GEMV weights stored losslessly in 12.25 bits (exact; less VRAM and traffic)
    int mtp = 1;              // load the MTP layer: steps of two tokens draft one more (exact: the model verifies it)
    int draft_vocab = 32768;  // rows of the draft head (the most frequent tokens, by draft_file, then the lowest ids)
    std::string draft_file;
    // hot experts: each GPU keeps the up part of the most used (layer, expert) pairs (by hot_file, counts [28][512] int32
    // from calibration routes); the CPU runs the rest and every down projection. 0 = whole layers per device (old).
    int hot = 1;
    int hot_split = 0;          // 0: alternating proportional GPU0/GPU1 split (faster decode); 1: hottest cap0 on GPU 0 first
    std::string hot_file;
    int dev0_reserve_mb = 850;  // VRAM left free on GPU 0 after the hot experts (graphs, prefill scratch, WDDM margin)
    // batched prompt processing (hot mode): all tokens of a prompt per block, each MoE layer's experts streamed once
    int prefill = 1;
    int pf_max = 2048;        // tokens per pass (longer prompts: several passes)
    int pf_sb = 512;          // tokens per GEMM sub-chunk (GDP projection, attention, FFN scratch)
    int pf_sa = 32;           // tokens per attention launch
    int pf_ce = 16;           // experts per streamed chunk (Cold uses pf_ce/2 so every chunk is ~26.7 MB)
    int pf_rc = 6;            // chunks in the VRAM ring (6 x 26.7 MB = 160 MB)
    int pf_cap = 2048;        // expert activation rows per pass
    int pf_cpu_mb = 360;      // per-layer CPU RAM read budget (MB) for offloading low-pick cold experts during prefill (0 = off)
    int no_experts = 0;       // skip the routed experts (dense-floor measurement; wrong outputs)
    int dump = 0;             // record block inputs and routes per step (validation)
    int verbose = 1;
};

constexpr int STEP_SHADOW = 1, STEP_ROLLBACK = 2;  // Engine::step flags (F_SHADOW; rollback slot k in 1..3 = k << 1)
constexpr int STEP_RB(int k) { return k << 1; }    // k=1: after t=0, k=2: after t=1, k=3: after t=2

struct StepOut {
    int argmax[4];
    int draft[4];        // MTP: the draft for the token after argmax[t] (-1 without MTP)
    float draft_prob[4]; // MTP: softmax probability of draft[t] over draft_vocab
};

class Engine {
public:
    bool load(const Options& o, std::string* err);
    // runs tokens [n] (n <= 4) at positions pos.. ; returns greedy next tokens; logits() valid after
    // nxt[t]: the token after toks[t] when known (prompt) or -1 (the MTP then reads argmax[t]); flags: F_SHADOW / F_ROLLBACK
    void step(const int* toks, int n, int pos, StepOut* out, const int* nxt = nullptr, int flags = 0);
    // Chained MTP draft: given previous draft token `tok` and hidden state slot `src_slot` (from M.h[src_slot]),
    // runs one MTP pass at KV position `pos`, updates M.h[0], and outputs the next draft token and its softmax probability.
    void mtp_next(int tok, int pos, int src_slot, int* draft_out, float* prob_out);
    bool has_mtp() const;
    // batched prompt: runs toks[0, n) at positions pos.. (states and caches as n steps would leave them; no logits).
    // toks[n] must exist: the token after the last (the MTP layer reads it). prefill_max() == 0: not available.
    int prefill_max() const;
    void prefill(const int* toks, int n, int pos);
    double prefill_seconds() const;  // wall time of the last prefill
    void prefill_bench();            // kernel throughput of the batched path (synthetic; leaves states dirty)
    const float* logits_host(int t);  // copies logits of token t of the last step to host (slow; validation)
    // dump (if Options::dump): streams before each of the 40 blocks + after the last [41][3][3072] for token t
    void dump_streams(int t, float* out);
    void dump_routes(int t, int* out);   // [28][10] ascending ids per MoE layer
    void print_stats(int nsteps);  // and resets them
    void set_zc(int zc_experts, int zc_blocks);  // re-captures the step graph
    void reset();                                 // start a new sequence at position 0 (clears all slots)
    void reset_slot(int slot);                    // clear a single slot's GDP state
    int max_slots() const;
    // Exact GPU-to-GPU shared-prefix fork (copies all 32 GDP S/conv + 8 MQA KV/IK [0..n_prefix) from src_slot to dst_slot).
    void fork_slot(int src_slot, int dst_slot, int n_prefix);
    // Prefill toks[0..n-1] into `slot` starting at `pos0`. If `compute_logits` is true, returns greedy next token (else 0).
    // `next_tok_hint` (optional): token after toks[n-1] for MTP KV cache when slot == 0 && claim_mtp.
    int prefill_slot(int slot, const int* toks, int n, int pos0, bool compute_logits = true,
                     bool claim_mtp = true, int next_tok_hint = -1);
    // Lockstep continuous-batching decode for B = 1..64 heterogeneous slots & positions!
    void decode_batch(const int* slots, const int* toks, const int* positions, int B, int* out_toks);
    void materialize_rb(int rb_slot);             // apply deferred GDP shadow rollback (1..3) into S and conv
    size_t state_bytes(int pos) const;            // byte size of resident KV + recurrent state for [0, pos)
    void state_save(uint8_t* dst, int pos) const; // snapshot GPU state for [0, pos) into host buffer dst
    void state_load(const uint8_t* src, int pos); // restore GPU state for [0, pos) from host buffer src
    size_t gdp_state_bytes() const;               // byte size of recurrent GDP + MTP-h state only (~31.7 MB, for fast rollback ckpts)
    void gdp_state_save(uint8_t* dst) const;      // snapshot recurrent state into host buffer dst
    void gdp_state_load(const uint8_t* src);      // restore recurrent state from host buffer src
    void unload();
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace m5
