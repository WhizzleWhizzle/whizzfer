// whizzfer: a single-stream Qwen4-35B-A3B (qwen4exp GGUF) inference engine for two NVIDIA GPUs.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct EngineConfig {
    std::string trunk_path;      // GGUF shard with the transformer weights
    std::string engram_path;     // GGUF with per_layer_token_embd (Q8_0 or IQ4_NL)
    int max_ctx = 32768;
    int max_slots = 1;           // concurrent KV/recurrent slots for continuous batching (1..64; 1 = legacy single-stream)
    int dev0 = 0, dev1 = 1;      // dev0: dense weights + state; dev1: routed experts of the last layers (-1 or single-GPU: all on dev0)
    int split_layer = -1;        // first layer whose routed experts live on dev1 (-1: auto, 40: none)
    bool use_graphs = true;
    int prefill_chunk = 1024;    // tokens per prefill chunk (max TMAX)
    bool verbose = true;
    bool mtp = false;            // load the MTP head (blk.40) for speculative decoding
    int spec_k = 2;              // drafts per speculative step (1..7, NTV - 1): the most drafts a step may use
    int draft_vocab = 0;         // MTP logits over the first N token ids only (0: all)
    std::string draft_ids;       // file of token ids (text): the drafts score these, in this order (the first
                                 // draft_vocab of them if draft_vocab > 0) instead of the first ids
    // confidence-based draft length (chain confidence after draft j = product of the drafts' softmax probabilities):
    float spec_p_draft = 0.f;    // compute draft j+1 only while the chain after draft j >= this (0: always spec_k drafts)
    float spec_p_verify = 0.f;   // verify draft j only while the chain after draft j >= this (0: every computed draft)
    bool spec_cond = true;       // skip the drafts not computed inside the CUDA graph (conditional nodes); false: compute
                                 // all spec_k and drop them afterwards (same tokens and pass lengths, for checking)
    // MoE kernels: 0 = per-token kernels (the verified ones); 1 = one read of each expert for all tokens of a pass that
    // route to it, gate/up and down, in decode and verify (needed for hot experts; other summation grouping than 0);
    // 2 = only the verify passes' gate/up deduplicated (same arithmetic as 0, so decode output is unchanged);
    // 3 = as 2 on the second GPU only (its small L2 cannot serve a pass's repeated experts; the main GPU's can)
    int moe_dedup = 0;
    // hot experts: copies of the most used routed experts of the 3070's layers on the 5070 Ti (that card computes
    // them, the 3070 the rest). hot_path: list "layer expert count" (most used first, from --route-stats); hot_mb: budget
    std::string hot_path;
    int hot_mb = 0;
    // long contexts: the attention cache (10 layers + the MTP head) in int8 with an fp16 scale per 32 values (as
    // llama.cpp's q8_0 cache; 10.6 instead of 20 KB per token), and the pooled indexer keys in fp16 instead of fp32.
    // Both off = the verified path. Either on also sizes the GPU split with every per-token buffer counted.
    bool kv8 = false;
    bool pool16 = false;
    // images: the vision encoder (llama.cpp mmproj GGUF of this model); empty: text only
    std::string mmproj;
};

struct StepTimings {
    double ms = 0;
};

class Engine {
public:
    explicit Engine(const EngineConfig& cfg);
    ~Engine();

    // Reset the sequence state (KV cache, recurrent state, histories, saved checkpoints).
    void reset();
    // ---- prefix-cache checkpoints: snapshot/restore the fixed-size recurrent/conv states in host RAM (~64 MiB);
    // KV cache slots 0..pos-1 remain untouched in VRAM so rolling back reuses the cached prefix bit-identically.
    int ckpt_save();               // snapshot at position() (> 0); returns checkpoint id (> 0)
    int ckpt_restore(int id);      // roll back to a saved checkpoint (invalidates deeper ones); returns restored pos
    void ckpt_drop(int id);        // free one saved checkpoint (no-op if unknown)
    void ckpt_clear();             // free all saved checkpoints
    // ---- multi-session KV/state store: snapshot/restore full sequence state (recurrent rings + KV + indexer + MTP
    // rows [0, pos)) to/from host RAM so multiple conversations keep their cache and swap in without re-prefilling.
    int sess_save(int id = 0);     // snapshot at position() (> 0) into slot id (or new slot if id <= 0); returns id
    int sess_load(int id);         // restore slot id into the engine (clears resident ckpts); returns restored pos
    void sess_drop(int id);        // free one parked session (no-op if unknown)
    void sess_clear();             // free all parked sessions
    int64_t sess_bytes(int id = 0) const;  // id > 0: slot bytes; id == 0: current resident state bytes; id < 0: total parked bytes
    // Feed one token at position pos (must be the next position). Returns the next token (greedy, or sampled: set_sampling).
    // If logits != nullptr, copies the 248320 logits there.
    int step(int token, float* logits = nullptr);
    // asynchronous form: launch one step, do host work, then wait for the next token
    void step_launch(int token);
    int step_wait(float* logits = nullptr);
    // Feed a prompt token by token; returns the next token after the last one.
    int prefill(const std::vector<int>& tokens);
    int position() const;

    // ---- multi-slot continuous batching (version 11, max_slots 1..64)
    int max_slots() const;
    void slot_reset(int slot);
    int slot_pos(int slot) const;
    int slot_cur_tok(int slot) const;
    int slot_history(int slot, int* out, int cap) const;
    bool slot_has_spec(int slot) const;
    void slot_set_sampling(int slot, float temperature, float top_p, int top_k, unsigned long long seed);
    // Exact GPU-to-GPU shared-prefix fork (requires n_prefix == 0, n_prefix == slot_pos(src_slot), or a saved ckpt at n_prefix on slot 0).
    int slot_fork(int src_slot, int dst_slot, int n_prefix);
    // Prefill a chunk into `slot` at its current position (if pos0 == 0, resets slot first).
    // Returns next token when compute_logits == true, else 0.
    int slot_prefill_chunk(int slot, const int* toks, int n, int pos0, bool compute_logits = true, bool claim_spec = true);
    // Auto B=1 speculative decode step on `slot` (uses MTP graph when slot == 0 && slot_has_spec(0), else 1-token batch step).
    int slot_decode_spec(int slot, int* out_toks, int max_emit);
    // Lockstep batched decode across B = 1..64 heterogeneous slots! Advances each slot by 1 token, writes next tokens to out_toks.
    int decode_batch(const int* slot_ids, int B, int* out_toks);

    // ---- images (needs cfg.mmproj)
    bool has_vision() const;
    int vision_cell() const;  // pixels per side of one image token (32)
    // rgb: H x W x 3 bytes, sides multiples of vision_cell(). out: (H / 32) * (W / 32) rows of 2048 floats, row-major.
    void encode_image(const uint8_t* rgb, int H, int W, float* out);
    // Feeds a prompt holding images: image i is the run of rows * cols tokens starting at tokens[img[3i]] (rows img[3i+1],
    // cols img[3i+2]; runs in prompt order, each token the image token id), whose embeddings are the next rows * cols
    // rows of emb (2048 floats each). The rope positions follow M-RoPE: an image's tokens share the time position and
    // spread over rows and columns; the text after it continues max(rows, cols) positions later. Returns the next token.
    int prefill_mm(const int* tokens, int n, const float* emb, const int* img, int n_img);

    // ---- speculative decoding with the MTP head (needs cfg.mtp), greedy or sampled (set_sampling).
    // After prefill()/step() returned `next` (the token to feed next): spec_begin(next), then spec_step() repeatedly.
    // Each spec_step feeds the pending token and its drafts in one verify pass and writes the new tokens to out
    // (1..spec_k+1 of them; the last one is the next pending token). Returns the count.
    void spec_begin(int next);
    int spec_step(int* out);
    // debug: one verify pass over toks[0..NT-1] (toks[0] = the pending token, the rest drafts). Returns the number of
    // drafts accepted; logits (if non-null) receives NT x 248320 floats; drafts_out (if non-null) the new MTP drafts.
    int verify(const int* toks, int NT, float* logits, int* drafts_out = nullptr);
    // debug: the next verify's toks[0] is not the bonus token of the last verify (teacher forcing): rewrite its MTP entry
    void spec_resync();
    void set_spec_random_drafts(bool on);  // test: replace MTP drafts with random tokens
    int spec_k() const;
    double spec_accept_rate() const;       // accepted drafts / drafted, since the last spec_begin
    // thresholds of the confidence-based draft length (see EngineConfig); takes effect from the next pass
    void set_spec_thresholds(float p_draft, float p_verify);
    // drafting settings while running (between requests): k = most drafts a step (1..7), thresholds as above.
    // Any setting gives the same tokens; only the speed changes.
    void set_spec(int k, float p_draft, float p_verify);
    // since the last spec_begin: out[0] passes, out[1] tokens verified, out[2] draft rows computed, out[3] drafts accepted
    void spec_stats(double* out) const;
    // since the last spec_begin: out[nt * 8 + a] = passes that verified nt tokens (1..8) and accepted a drafts (9 x 8)
    void spec_hist(long long* out) const;
    // run tracking since the last xstat_reset (two GPUs): out[0] s the main GPU spent waiting on the second one's
    // replies, out[1] s the second GPU spent on its layers (input received to reply sent), out[2] routed experts it read
    // (distinct per layer and pass), out[3] bytes of one routed expert, out[4] main-GPU bytes of one pass besides routed
    // experts and drafts (attention / GDN / hc / shared experts / router / LM head), out[5] bytes of one draft row (the
    // MTP layer with 8 routed experts, the draft head), out[6] / out[7] layers whose experts are on the main / second GPU,
    // out[8] s of main-GPU graph time (WHIZZFER_HOSTGAP; else 0)
    void xstat_reset();
    // WHIZZFER_LMSK=probe: prints what the sketched greedy LM head would have done since the last xstat_reset
    void lsk_report();
    void xstat_read(double* out);
    // routing statistics: count the routed experts of every decode/verify token per layer (write: 40 lines x 256 counts)
    void set_route_stats(bool on);
    void write_route_stats(const char* path);
    // routing dump: every prefill token's 8 routed experts per layer (chunked prefill only; slow, for analysis)
    void set_route_dump(bool on);
    void write_route_dump(const char* path);
    // checks of the dedup MoE kernels (and the hot split, if hot experts are loaded) on real weights; 0: passed
    int moe_test();
    // ---- sampling. temperature > 0 turns it on (0: greedy); top_p in (0, 1] (1: off); top_k >= 0 (0: off); seed picks
    // the noise (same seed, prompt and settings: same output). Exact (softmax(l/T) over the top_k / top_p set), and the
    // same tokens with or without drafting: plain steps, verify rows and drafts share one noise per position
    // (kernels_sample.cuh). Applies from the next prefill / step / verify pass.
    void set_sampling(float temperature, float top_p, int top_k, unsigned long long seed);
    // check of the sampling kernels: after prefill(), N samples per setting of the last position's distribution against
    // the exact one (chi-square); 0: passed
    int samp_test(int N);

    // debugging: copy the hc residual (4*2048 floats) after the last step
    void read_residual(float* out);
    void read_logits(float* out);
    void set_all_logits(bool on);  // chunked prefill: keep logits of every position (debug)
    const std::vector<float>& all_logits() const;
    void set_dump_layers(bool on);  // record res after every layer during the next step
    const std::vector<float>& layer_dump() const;
    void set_profile(bool on);
    void set_debug_layer(int il);  // with set_dump_layers: tap this layer's intermediates (1000: every layer)
    void write_taps(const char* path);
    std::vector<std::pair<std::string, std::vector<float>>> get_taps() const;
    void print_profile();
    void bench_kernels();
    void selftest(int T);
    void bench_moe(int T);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};
