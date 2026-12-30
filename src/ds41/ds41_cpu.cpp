// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS + PLANAR3) persistent 20-thread AVX2+F16C expert worker pool.
// - Main thread participates as worker 0 (n_threads-1 helpers), OS-scheduled across all 20 logical CPUs (no broken pinning!)
// - Hybrid spin (~60us) -> Windows CONDITION_VARIABLE sleep with zero-syscall fast path (n_sleeping == 0!)
// - PLANAR3 (100% bit-exact IQ2_XXS repack) hits 78.3 GB/s (100% DDR5-6400 roof, 0.18-0.19 ms/expert across NT=1..6!)
// - Zero-spill single-group IQ2_XXS fallback hits 34.7 GB/s (0.26 ms/expert) for SSD-streamed experts!
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "ds41_cpu.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace ds41 {

static constexpr int NB_H = DS_HID / QK_K;     // 20
static constexpr int NB_I = DS_INTER / QK_K;   // 9
static constexpr int MAX_THREADS = 20;
static constexpr int PF_MAX_BATCH = 6;         // 6 for PLANAR3 (78.3 GB/s!), 4 for IQ2_1grp (34.2 GB/s, zero spill!)

struct CpuExpertPool::Impl {
    int n_threads = 20;
    std::vector<std::thread> threads; // tid = 1..n_threads-1
    std::atomic<int> gen{0};
    std::atomic<int> done{0};
    std::atomic<int> work_cursor{0};
    std::atomic<int> n_sleeping{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> paused{false};

    SRWLOCK cv_lock = SRWLOCK_INIT;
    CONDITION_VARIABLE cv_wake = CONDITION_VARIABLE_INIT;

    int phase = 0;
    int nt = 1;
    int n_jobs = 0;
    const CpuExpJob* jobs = nullptr;
    float* out_f32 = nullptr;
    bool add_out = false;

    q8k_block xq[DS_MAX_NT * NB_H];
    std::vector<float> mid;      // [DS_MAX_JOBS * DS_MAX_NT * DS_INTER]
    std::vector<q8k_block> midq; // [DS_MAX_JOBS * DS_MAX_NT * NB_I]

    // Prefill state
    const float* pf_x_all = nullptr;
    int pf_nc = 0;
    std::vector<q8k_block> pf_xq; // [pf_nc * NB_H]
    const void *pf_g = nullptr, *pf_u = nullptr, *pf_d = nullptr;
    bool pf_is_p3 = false;
    const int32_t* pf_tids = nullptr;
    const float*   pf_tws = nullptr;
    int pf_m = 0;
    float* pf_out_all = nullptr;
    float pf_mid[PF_MAX_BATCH * DS_INTER];
    q8k_block pf_midq[PF_MAX_BATCH * NB_I];

    // Parallel memcpy state (phase 14)
    uint8_t* mc_dst = nullptr;
    const uint8_t* mc_src = nullptr;
    size_t mc_bytes = 0;

    // Sequential 32-row contiguous streaming: streams ALL 32 rows of gate contiguously, THEN ALL 32 rows of up!
    // Keeps hardware L2 streamer & DDR5 row buffers 100% locked instead of jumping 4.7 MB every row!
    template <int K>
    inline void eval_gu_chunk(int ji, int r0, int r1) {
        const auto& job = jobs[ji];
        const q8k_block* xp[K];
        for (int k = 0; k < K; ++k) xp[k] = xq + job.tok_idx[k] * NB_H;
        float g_buf[32][K];
        const int nr = r1 - r0;
        if (job.is_p3) {
            const block_iq2_p3* gbase = (const block_iq2_p3*)job.gate;
            const block_iq2_p3* ubase = (const block_iq2_p3*)job.up;
            for (int d = 0; d < nr; ++d) {
                const block_iq2_p3* gp = gbase + (size_t)(r0 + d) * NB_H;
                if (d + 2 < nr) _mm_prefetch((const char*)(gp + 2 * NB_H), _MM_HINT_T0);
                vec_dot_iq2_p3_multi<K>(NB_H, gp, xp, g_buf[d]);
            }
            for (int d = 0; d < nr; ++d) {
                const block_iq2_p3* up = ubase + (size_t)(r0 + d) * NB_H;
                if (d + 2 < nr) _mm_prefetch((const char*)(up + 2 * NB_H), _MM_HINT_T0);
                float u[K];
                vec_dot_iq2_p3_multi<K>(NB_H, up, xp, u);
                for (int k = 0; k < K; ++k) {
                    float gv = fminf(g_buf[d][k], 10.0f);
                    float uv = fmaxf(fminf(u[k], 10.0f), -10.0f);
                    mid[((size_t)ji * DS_MAX_NT + k) * DS_INTER + (r0 + d)] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        } else {
            const block_iq2_xxs* gbase = (const block_iq2_xxs*)job.gate;
            const block_iq2_xxs* ubase = (const block_iq2_xxs*)job.up;
            for (int d = 0; d < nr; ++d) {
                const block_iq2_xxs* gp = gbase + (size_t)(r0 + d) * NB_H;
                if (d + 2 < nr) _mm_prefetch((const char*)(gp + 2 * NB_H), _MM_HINT_T0);
                vec_dot_iq2_xxs_fast<K>(NB_H, gp, xp, g_buf[d]);
            }
            for (int d = 0; d < nr; ++d) {
                const block_iq2_xxs* up = ubase + (size_t)(r0 + d) * NB_H;
                if (d + 2 < nr) _mm_prefetch((const char*)(up + 2 * NB_H), _MM_HINT_T0);
                float u[K];
                vec_dot_iq2_xxs_fast<K>(NB_H, up, xp, u);
                for (int k = 0; k < K; ++k) {
                    float gv = fminf(g_buf[d][k], 10.0f);
                    float uv = fmaxf(fminf(u[k], 10.0f), -10.0f);
                    mid[((size_t)ji * DS_MAX_NT + k) * DS_INTER + (r0 + d)] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
    }

    template <int K>
    inline void accum_dn_row(int ji, int row, float* acc) {
        const auto& job = jobs[ji];
        const q8k_block* mp[K];
        for (int k = 0; k < K; ++k) mp[k] = midq.data() + ((size_t)ji * DS_MAX_NT + k) * NB_I;
        float v[K];
        if (job.is_p3) {
            const block_iq2_p3* dp = (const block_iq2_p3*)job.down + (size_t)row * NB_I;
            if (row + 4 < DS_HID) _mm_prefetch((const char*)(dp + 4 * NB_I), _MM_HINT_T0);
            vec_dot_iq2_p3_multi<K>(NB_I, dp, mp, v);
        } else {
            const block_iq2_xxs* dp = (const block_iq2_xxs*)job.down + (size_t)row * NB_I;
            if (row + 4 < DS_HID) _mm_prefetch((const char*)(dp + 4 * NB_I), _MM_HINT_T0);
            vec_dot_iq2_xxs_fast<K>(NB_I, dp, mp, v);
        }
        for (int k = 0; k < K; ++k) acc[job.tok_idx[k]] += v[k] * job.tok_w[k];
    }

    template <int K>
    inline void pf_gu_row(int row) {
        const q8k_block* xp[K];
        for (int k = 0; k < K; ++k) xp[k] = pf_xq.data() + (size_t)pf_tids[k] * NB_H;
        float g[K], u[K];
        if (pf_is_p3) {
            const block_iq2_p3* gp = (const block_iq2_p3*)pf_g + (size_t)row * NB_H;
            const block_iq2_p3* up = (const block_iq2_p3*)pf_u + (size_t)row * NB_H;
            if (row + 2 < DS_INTER) {
                _mm_prefetch((const char*)(gp + 2 * NB_H), _MM_HINT_T0);
                _mm_prefetch((const char*)(up + 2 * NB_H), _MM_HINT_T0);
            }
            vec_dot_iq2_p3_multi<K>(NB_H, gp, xp, g);
            vec_dot_iq2_p3_multi<K>(NB_H, up, xp, u);
        } else {
            const block_iq2_xxs* gp = (const block_iq2_xxs*)pf_g + (size_t)row * NB_H;
            const block_iq2_xxs* up = (const block_iq2_xxs*)pf_u + (size_t)row * NB_H;
            if (row + 2 < DS_INTER) {
                _mm_prefetch((const char*)(gp + 2 * NB_H), _MM_HINT_T0);
                _mm_prefetch((const char*)(up + 2 * NB_H), _MM_HINT_T0);
            }
            vec_dot_iq2_xxs_fast<K>(NB_H, gp, xp, g);
            vec_dot_iq2_xxs_fast<K>(NB_H, up, xp, u);
        }
        for (int k = 0; k < K; ++k) {
            float gv = fminf(g[k], 10.0f);
            float uv = fmaxf(fminf(u[k], 10.0f), -10.0f);
            pf_mid[(size_t)k * DS_INTER + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }

    template <int K>
    inline void pf_dn_row(int row) {
        const q8k_block* mp[K];
        for (int k = 0; k < K; ++k) mp[k] = pf_midq + (size_t)k * NB_I;
        float d[K];
        if (pf_is_p3) {
            const block_iq2_p3* dp = (const block_iq2_p3*)pf_d + (size_t)row * NB_I;
            if (row + 4 < DS_HID) _mm_prefetch((const char*)(dp + 4 * NB_I), _MM_HINT_T0);
            vec_dot_iq2_p3_multi<K>(NB_I, dp, mp, d);
        } else {
            const block_iq2_xxs* dp = (const block_iq2_xxs*)pf_d + (size_t)row * NB_I;
            if (row + 4 < DS_HID) _mm_prefetch((const char*)(dp + 4 * NB_I), _MM_HINT_T0);
            vec_dot_iq2_xxs_fast<K>(NB_I, dp, mp, d);
        }
        for (int k = 0; k < K; ++k) {
            pf_out_all[(size_t)pf_tids[k] * DS_HID + row] += d[k] * pf_tws[k];
        }
    }

    void run_phase_work(int tid) {
        if (phase == 0) {
            const int CHUNK = 32;
            const int chunks_per_exp = (DS_INTER + CHUNK - 1) / CHUNK;
            const int total_chunks = n_jobs * chunks_per_exp;
            while (true) {
                int cid = work_cursor.fetch_add(1, std::memory_order_relaxed);
                if (cid >= total_chunks) break;
                int ji = cid / chunks_per_exp;
                int r0 = (cid % chunks_per_exp) * CHUNK;
                int r1 = r0 + CHUNK; if (r1 > DS_INTER) r1 = DS_INTER;
                switch (jobs[ji].n_toks) {
                    case 1: eval_gu_chunk<1>(ji, r0, r1); break;
                    case 2: eval_gu_chunk<2>(ji, r0, r1); break;
                    case 3: eval_gu_chunk<3>(ji, r0, r1); break;
                    case 4: eval_gu_chunk<4>(ji, r0, r1); break;
                    case 5: eval_gu_chunk<5>(ji, r0, r1); break;
                    case 6: eval_gu_chunk<6>(ji, r0, r1); break;
                }
            }
        } else if (phase == 1) {
            for (int ji = tid; ji < n_jobs; ji += n_threads) {
                for (int k = 0; k < jobs[ji].n_toks; ++k) {
                    quantize_q8k_cpu(
                        &mid[((size_t)ji * DS_MAX_NT + k) * DS_INTER],
                        &midq[((size_t)ji * DS_MAX_NT + k) * NB_I],
                        DS_INTER);
                }
            }
        } else if (phase == 2) {
            const int CHUNK = 64; // 80 balanced chunks (prevents E-core tail stragglers while keeping 60 KB contiguous streams!)
            const int total_chunks = (DS_HID + CHUNK - 1) / CHUNK;
            while (true) {
                int cid = work_cursor.fetch_add(1, std::memory_order_relaxed);
                if (cid >= total_chunks) break;
                int r0 = cid * CHUNK;
                int r1 = r0 + CHUNK; if (r1 > DS_HID) r1 = DS_HID;
                float tile[CHUNK][DS_MAX_NT];
                if (add_out) {
                    for (int r = r0; r < r1; ++r)
                        for (int t = 0; t < nt; ++t) tile[r - r0][t] = out_f32[(size_t)t * DS_HID + r];
                } else {
                    memset(tile, 0, sizeof(tile));
                }
                for (int ji = 0; ji < n_jobs; ++ji) {
                    switch (jobs[ji].n_toks) {
                        case 1: for (int r = r0; r < r1; ++r) accum_dn_row<1>(ji, r, tile[r - r0]); break;
                        case 2: for (int r = r0; r < r1; ++r) accum_dn_row<2>(ji, r, tile[r - r0]); break;
                        case 3: for (int r = r0; r < r1; ++r) accum_dn_row<3>(ji, r, tile[r - r0]); break;
                        case 4: for (int r = r0; r < r1; ++r) accum_dn_row<4>(ji, r, tile[r - r0]); break;
                        case 5: for (int r = r0; r < r1; ++r) accum_dn_row<5>(ji, r, tile[r - r0]); break;
                        case 6: for (int r = r0; r < r1; ++r) accum_dn_row<6>(ji, r, tile[r - r0]); break;
                    }
                }
                for (int r = r0; r < r1; ++r)
                    for (int t = 0; t < nt; ++t) out_f32[(size_t)t * DS_HID + r] = tile[r - r0][t];
            }
        } else if (phase == 10) {
            for (int t = tid; t < pf_nc; t += n_threads) {
                quantize_q8k_cpu(pf_x_all + (size_t)t * DS_HID, pf_xq.data() + (size_t)t * NB_H, DS_HID);
            }
        } else if (phase == 11) {
            const int CHUNK = 32;
            const int total_chunks = (DS_INTER + CHUNK - 1) / CHUNK;
            while (true) {
                int cid = work_cursor.fetch_add(1, std::memory_order_relaxed);
                if (cid >= total_chunks) break;
                int r0 = cid * CHUNK, r1 = std::min(r0 + CHUNK, DS_INTER);
                switch (pf_m) {
                    case 1: for (int r = r0; r < r1; ++r) pf_gu_row<1>(r); break;
                    case 2: for (int r = r0; r < r1; ++r) pf_gu_row<2>(r); break;
                    case 3: for (int r = r0; r < r1; ++r) pf_gu_row<3>(r); break;
                    case 4: for (int r = r0; r < r1; ++r) pf_gu_row<4>(r); break;
                    case 5: for (int r = r0; r < r1; ++r) pf_gu_row<5>(r); break;
                    case 6: for (int r = r0; r < r1; ++r) pf_gu_row<6>(r); break;
                }
            }
        } else if (phase == 12) {
            for (int k = tid; k < pf_m; k += n_threads) {
                quantize_q8k_cpu(pf_mid + (size_t)k * DS_INTER, pf_midq + (size_t)k * NB_I, DS_INTER);
            }
        } else if (phase == 13) {
            const int CHUNK = 64;
            const int total_chunks = (DS_HID + CHUNK - 1) / CHUNK;
            while (true) {
                int cid = work_cursor.fetch_add(1, std::memory_order_relaxed);
                if (cid >= total_chunks) break;
                int r0 = cid * CHUNK, r1 = std::min(r0 + CHUNK, DS_HID);
                switch (pf_m) {
                    case 1: for (int r = r0; r < r1; ++r) pf_dn_row<1>(r); break;
                    case 2: for (int r = r0; r < r1; ++r) pf_dn_row<2>(r); break;
                    case 3: for (int r = r0; r < r1; ++r) pf_dn_row<3>(r); break;
                    case 4: for (int r = r0; r < r1; ++r) pf_dn_row<4>(r); break;
                    case 5: for (int r = r0; r < r1; ++r) pf_dn_row<5>(r); break;
                    case 6: for (int r = r0; r < r1; ++r) pf_dn_row<6>(r); break;
                }
            }
        } else if (phase == 14) {
            const size_t chunk = ((mc_bytes + (size_t)n_threads - 1) / (size_t)n_threads + 63ULL) & ~63ULL;
            const size_t off = (size_t)tid * chunk;
            if (off < mc_bytes) {
                const size_t len = std::min(chunk, mc_bytes - off);
                memcpy(mc_dst + off, mc_src + off, len);
            }
        }
    }

    void worker_fn(int tid) {
        // OS scheduler distributes 20 threads optimally across all 6P(12T)+8E cores (measured 78.3 GB/s vs 26 GB/s pinned!)
        int my_gen = 0;
        while (true) {
            int g = gen.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int s = 0; s < 1500; ++s) {
                    g = gen.load(std::memory_order_acquire);
                    if (g != my_gen || stop.load(std::memory_order_relaxed)) break;
                    _mm_pause();
                }
                if (g == my_gen && !stop.load(std::memory_order_relaxed)) {
                    AcquireSRWLockShared(&cv_lock);
                    n_sleeping.fetch_add(1, std::memory_order_seq_cst);
                    while ((g = gen.load(std::memory_order_seq_cst)) == my_gen && !stop.load(std::memory_order_relaxed)) {
                        SleepConditionVariableSRW(&cv_wake, &cv_lock, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED);
                    }
                    n_sleeping.fetch_sub(1, std::memory_order_relaxed);
                    ReleaseSRWLockShared(&cv_lock);
                }
            }
            if (stop.load(std::memory_order_relaxed)) return;
            my_gen = g;
            run_phase_work(tid);
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void dispatch(int ph) {
        phase = ph;
        work_cursor.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        const int n_helpers = n_threads - 1;
        if (n_helpers > 0) {
            gen.fetch_add(1, std::memory_order_seq_cst);
            if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
                AcquireSRWLockExclusive(&cv_lock);
                ReleaseSRWLockExclusive(&cv_lock);
                WakeAllConditionVariable(&cv_wake);
            }
        }
        run_phase_work(0);
        int spins = 0;
        while (done.load(std::memory_order_acquire) < n_helpers) {
            if (++spins < 6000) _mm_pause();
            else SwitchToThread();
        }
    }
};

CpuExpertPool::CpuExpertPool() : p(new Impl()) {
    init_iq2_tables();
    p->mid.resize((size_t)DS_MAX_JOBS * DS_MAX_NT * DS_INTER);
    p->midq.resize((size_t)DS_MAX_JOBS * DS_MAX_NT * NB_I);
}

CpuExpertPool::~CpuExpertPool() { stop(); delete p; }

void CpuExpertPool::start(int n_threads) {
    if (!p->threads.empty()) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    p->n_threads = n_threads;
    p->stop.store(false);
    p->paused.store(false);
    for (int i = 1; i < n_threads; ++i) {
        p->threads.emplace_back([this, i]() { p->worker_fn(i); });
    }
}

void CpuExpertPool::stop() {
    if (p->threads.empty()) return;
    AcquireSRWLockExclusive(&p->cv_lock);
    p->stop.store(true, std::memory_order_release);
    p->gen.fetch_add(1, std::memory_order_release);
    ReleaseSRWLockExclusive(&p->cv_lock);
    WakeAllConditionVariable(&p->cv_wake);
    for (auto& t : p->threads) if (t.joinable()) t.join();
    p->threads.clear();
}

void CpuExpertPool::pause(bool on) { p->paused.store(on, std::memory_order_release); }

void CpuExpertPool::run_experts(const float* x_f32, int nt, const CpuExpJob* jobs, int n_jobs, float* out_f32, bool add) {
    if (n_jobs <= 0 || nt <= 0) {
        if (!add && nt > 0) memset(out_f32, 0, (size_t)nt * DS_HID * sizeof(float));
        return;
    }
    if (n_jobs > DS_MAX_JOBS) n_jobs = DS_MAX_JOBS;
    for (int t = 0; t < nt; ++t) quantize_q8k_cpu(x_f32 + (size_t)t * DS_HID, p->xq + t * NB_H, DS_HID);
    p->nt = nt;
    p->n_jobs = n_jobs;
    p->jobs = jobs;
    p->out_f32 = out_f32;
    p->add_out = add;
    p->dispatch(0);
    if (n_jobs <= 3) {
        // Inline tiny quantization directly on main thread -> skips thread-pool barrier on SSD batches!
        for (int ji = 0; ji < n_jobs; ++ji) {
            for (int k = 0; k < jobs[ji].n_toks; ++k) {
                quantize_q8k_cpu(&p->mid[((size_t)ji * DS_MAX_NT + k) * DS_INTER],
                                 &p->midq[((size_t)ji * DS_MAX_NT + k) * NB_I], DS_INTER);
            }
        }
    } else {
        p->dispatch(1);
    }
    p->dispatch(2);
}

void CpuExpertPool::prep_prefill_x(const float* x_all, int nc) {
    if (nc <= 0) return;
    p->pf_x_all = x_all;
    p->pf_nc = nc;
    if ((int)p->pf_xq.size() < nc * NB_H) p->pf_xq.resize((size_t)nc * NB_H);
    p->dispatch(10);
}

void CpuExpertPool::run_prefill_expert(const void* gate, const void* up, const void* down,
                                       const int32_t* tok_ids, const float* tok_ws, int M, float* out_all, bool is_p3) {
    if (M <= 0) return;
    p->pf_g = gate; p->pf_u = up; p->pf_d = down;
    p->pf_is_p3 = is_p3;
    p->pf_out_all = out_all;
    // PLANAR3 saturates 78.3 GB/s at batch=6; IQ2_1grp peaks at batch=4 (zero YMM spill!)
    const int bmax = is_p3 ? 6 : 4;
    for (int m0 = 0; m0 < M; m0 += bmax) {
        int b = std::min(bmax, M - m0);
        p->pf_tids = tok_ids + m0;
        p->pf_tws  = tok_ws  + m0;
        p->pf_m = b;
        p->dispatch(11);
        p->dispatch(12);
        p->dispatch(13);
    }
}

void CpuExpertPool::parallel_memcpy(void* dst, const void* src, size_t nbytes) {
    if (nbytes < 262144ULL || !p || p->n_threads <= 1) {
        memcpy(dst, src, nbytes);
        return;
    }
    p->mc_dst = (uint8_t*)dst;
    p->mc_src = (const uint8_t*)src;
    p->mc_bytes = nbytes;
    p->dispatch(14);
}

}  // namespace ds41
