// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) persistent 14-thread AVX2 expert worker pool.
#pragma once
#include <cstdint>
#include "ds41_iq2.h"

namespace ds41 {

static constexpr int DS_HID   = 5120;
static constexpr int DS_INTER = 2304;
static constexpr int DS_MAX_NT = 6; // up to 1 + 5 DSpark tokens!
static constexpr int DS_MAX_JOBS = 64; // max unique CPU/SSD experts per layer step

struct CpuExpJob {
    int exp_id;
    const void* gate;             // block_iq2_p3* if is_p3 else block_iq2_xxs*
    const void* up;
    const void* down;
    int n_toks;                   // 1..DS_MAX_NT tokens routed to this expert
    int tok_idx[DS_MAX_NT];       // token indices (0..NT-1)
    float tok_w[DS_MAX_NT];       // routing weight for each routed token
    bool is_p3 = false;           // true = 100% bit-exact PLANAR3 (78 GB/s DDR5!)
};

class CpuExpertPool {
public:
    CpuExpertPool();
    ~CpuExpertPool();

    void start(int n_threads = 20);
    void stop();
    void pause(bool on);

    // Run `n_jobs` unique IQ2_XXS / PLANAR3 experts for `nt` tokens (`x_f32[nt * DS_HID]`).
    // Accumulates weighted expert outputs into `out_f32[nt * DS_HID]` (adds to existing values if add=true, else overwrites).
    void run_experts(const float* x_f32, int nt, const CpuExpJob* jobs, int n_jobs, float* out_f32, bool add = false);

    // Prefill high-throughput multi-token path across all 20 threads (zero activation copy!):
    void prep_prefill_x(const float* x_all, int nc);
    void run_prefill_expert(const void* gate, const void* up, const void* down,
                            const int32_t* tok_ids, const float* tok_ws, int M, float* out_all, bool is_p3 = false);

    // Parallel DDR5 memcpy across all hot-spinning worker threads (~65 GB/s, 0.14 ms per 9.12 MB expert!)
    void parallel_memcpy(void* dst, const void* src, size_t nbytes);

private:
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace ds41
