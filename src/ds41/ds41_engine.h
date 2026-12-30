// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) + DSpark Dual-GPU + Tier-2 DDR5 RAM + Dual-NVMe Engine.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ds41 {

struct EngineOptions {
    std::string main_dir;          // D:\LLM\ds41-maya-s
    std::string engram_path;       // F:\LLM\ds41-maya-s\...-00005-of-00005.gguf (empty = skip Engram)
    std::string stripe_f_path;     // F:\LLM\ds41-maya-s\cold_stripe_f.bin (optional dual-NVMe mirror)
    std::string hot_file;          // optional binary int32[40][384] route counts for hot VRAM/RAM preloading

    int max_ctx = 16384;           // KV cache max context length
    int cpu_threads = 18;          // 18 OS-scheduled threads (leaves 2 CPUs uncontended for GPU 1 DSpark + NVMe IOCP!)
    double ram_gb = 44.0;          // Tier-2 DDR5 RAM expert cache target (GB)
    int dev0_reserve_mb = 680;     // VRAM headroom on RTX 5070 Ti (16 GB) -> fits CHUNK=1024 AMICRO=128 at 128K ctx!
    int dev1_reserve_mb = 280;     // VRAM headroom on RTX 3070 (8 GB) -> keeps DSpark 100% resident + +35 more experts!
    int dense_q4 = 1;              // 0=all Q8R, 1=Q4R(5.0bpw) large dense+DSpark (output.weight Q8R), 2=+output.weight Q4R
    int use_gpu1 = 1;              // 1 = use RTX 3070 for DSpark + hot experts
    int use_dspark = 1;            // 1 = load dspark-xs2.bin on GPU 1 for block-5 parallel drafting
    float dspark_conf_thresh = 0.0f; // cumulative survival gate prod_{j<=i} conf_j >= thresh (0.0 = always draft 5)
    int use_h2d_ram = -1;          // -1 = auto (>20 GB/s PCIe H2D), 0 = CPU only, 1 = force H2D+CPU hybrid
    int use_p3_ram = -1;           // -1 = auto (PLANAR3 on low PCIe BW for 78 GB/s decode), 0 = compact IQ2 RAM (4822 slots)
    int use_vram_swap = 1;         // 1 = online dynamic RAM <-> VRAM LFU promotion (adapts VRAM to live topic!)
    int use_shadow = 0;            // 1 = opt-in cross-layer top-2 shadow SSD prefetching
    float tail_skip_thresh = 0.0f; // OPT-IN ONLY (0.0 = 100% exact top-6 default!): skip SSD-miss expert if weight < thresh
    float host_skip_thresh = 0.0f; // OPT-IN ONLY (0.0 = 100% exact top-6 default!): skip RAM/SSD tail expert if weight < thresh
    int no_experts = 0;            // diagnostic dense-floor mode
    int dump_routes = 0;           // record per-step routes for locality analysis
    int verbose = 1;
};

struct StepResult {
    int argmax[6] = {};
    int n_draft = 0;
    int draft_toks[5] = {};
    float draft_conf[5] = {};
};

struct DistEntry {
    int32_t id;
    float p;
};

// Build exact normalized (temperature, top_p, top_k) sparse probability distribution from raw logits[V]
void build_dist_from_logits(const float* logits, int V, float temperature, float top_p, int top_k,
                            std::vector<DistEntry>& out);

// Fast high-quality xorshift64* uniform [0, 1) RNG helper
inline double rng_u01(uint64_t& state) {
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

// Sample a token ID from a normalized DistEntry vector (returns fallback_id if empty)
inline int32_t sample_dist_entries(const std::vector<DistEntry>& dist, uint64_t& rng_state, int32_t fallback_id = 0) {
    if (dist.empty()) return fallback_id;
    double total = 0.0;
    for (const auto& e : dist) total += (double)e.p;
    if (total <= 1e-12) return dist[0].id;
    const double r = rng_u01(rng_state) * total;
    double acc = 0.0;
    int32_t last_id = dist[0].id;
    for (const auto& e : dist) {
        last_id = e.id;
        acc += (double)e.p;
        if (r <= acc) return e.id;
    }
    return last_id;
}

struct EngineStats {
    uint64_t steps = 0;
    uint64_t tokens = 0;
    uint64_t expert_lookups = 0;
    uint64_t hits_gpu0 = 0;
    uint64_t hits_gpu1 = 0;
    uint64_t hits_ram = 0;
    uint64_t misses_ssd = 0;
    uint64_t ssd_skipped = 0;
    uint64_t shadow_hits = 0;
    uint64_t shadow_total = 0;
    uint64_t ram_unpinned_hits = 0;
    double dense_ms = 0.0;
    double engram_ms = 0.0;
    double shadow_ms = 0.0;
    double g0_ram_ms = 0.0;
    double gpu_exp_ms = 0.0;
    double cpu_exp_ms = 0.0;
    double ssd_wait_ms = 0.0;
    double release_ms = 0.0;
    double swap_ms = 0.0;
    double dspark_ms = 0.0;
    double dspark_g1_ms = 0.0;
    double dspark_hd_ms = 0.0;
    double total_ms = 0.0;
    double prefill_ms = 0.0;
    int prefill_tokens = 0;
    double h2d_bw_gbs = 0.0;
};

class Engine {
public:
    Engine();
    ~Engine();

    bool load(const EngineOptions& opt, std::string* err);
    void unload();
    void reset();

    // Decode step for nt in [1..6] tokens at positions [pos, pos+nt).
    // Returns greedy argmax[0..nt-1] and updates KV/Compressor/Engram history.
    void step(const int32_t* toks, int nt, int pos, StepResult* out);

    // Run DSpark parallel 5-token draft using the last accepted token & target features from step().
    // `accept_idx` is the token index in [0..last_nt-1] that was accepted, `accepted_tok` is the next token to draft from,
    // and `start_pos` is the position of `accepted_tok` (or last verified pos).
    void dspark_draft(int32_t accepted_tok, int accept_idx, int start_pos, StepResult* out);

    // Stochastic DSpark 5-token draft for exact lossless Leviathan speculative sampling at temp > 0:
    // samples each Markov step from DSpark's own q_T(x) and returns sparse draft_dists[0..out->n_draft-1].
    void dspark_draft_stochastic(int32_t accepted_tok, int start_pos,
                                 float temperature, float top_p, int top_k, uint64_t* rng_state,
                                 StepResult* out, std::vector<DistEntry> draft_dists[5]);

    // Sync DSpark KV window cache after prefill or multi-token acceptance (positions [pos0..pos0+nt-1]).
    void dspark_sync_main(int accept_idx_start, int n_accept, int pos0);

    // Layer-major batched prefill for n prompt tokens at [pos0, pos0+n).
    // Leaves all KV/Compressor/Engram/DSpark caches identical to step-by-step and returns argmax of last token.
    int32_t prefill(const int32_t* toks, int n, int pos0);

    // Copy logits of token `t` from last step to host vector (size 129280) for exactness verification.
    void get_logits(int t, std::vector<float>& out) const;
    // Fast pinned-DMA copy of logits of token `t` into internal pinned buffer; returns host pointer (valid until next call).
    const float* fetch_logits_pinned(int t, int* out_vocab = nullptr) const;
    // Single-DMA batched copy of logits [0..nt) into pinned buffer (eliminates per-token WDDM syncs during stochastic verify!).
    const float* fetch_logits_pinned_batch(int nt, int* out_vocab = nullptr) const;
    int vocab_size() const;

    // Access recorded routes [step][40][6] when opt.dump_routes=1
    const std::vector<int32_t>& route_log() const;
    void clear_route_log();

    EngineStats stats() const;
    void reset_stats();
    void print_stats() const;
    bool has_dspark() const;
    int max_ctx() const;
    void set_host_skip(float thresh);
    void set_tail_skip(float thresh);
    void set_use_dspark(bool on);
    void set_dspark_conf_thresh(float thresh);
    void set_use_shadow(bool on);
    bool use_shadow() const;

private:
    void run_dspark_gpu1_body(int32_t accepted_tok, int start_pos);
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace ds41
