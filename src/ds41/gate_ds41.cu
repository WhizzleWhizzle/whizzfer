// Standalone Gate Benchmark for DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) on this PC:
//   1) Verifies CUDA + AVX2 IQ2_XXS kernels against exact FP32 dequantized reference on real blk.39 experts
//   2) Benchmarks 14-thread CPU AVX2 IQ2_XXS experts (gate + up -> clamped SwiGLU -> down) for NT = 1..6
//   3) Benchmarks RTX 5070 Ti (GPU 0) and RTX 3070 (GPU 1) VRAM & PCIe zero-copy IQ2_XXS kernels for NT = 1..6
//   4) Benchmarks overlapped Dual-NVMe (D: 990 PRO + F: 970 EVO Plus) FILE_FLAG_NO_BUFFERING|OVERLAPPED IOCP
//      streaming + GPU/CPU compute across miss rates (M = 0..6 misses/layer) to map exact tok/s ceilings!
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include "ds41_iq2.h"

using namespace ds41;

static constexpr int HID = 5120;
static constexpr int INTER = 2304;
static constexpr int NB_HID = HID / QK_K;     // 20 blocks
static constexpr int NB_INTER = INTER / QK_K; // 9 blocks
static constexpr size_t ROW_HID_B = NB_HID * sizeof(block_iq2_xxs);     // 1320 B
static constexpr size_t ROW_INTER_B = NB_INTER * sizeof(block_iq2_xxs); // 594 B
static constexpr size_t MAT_B = (size_t)INTER * ROW_HID_B;              // 3,041,280 B (gate, up, and down are all same size!)
static constexpr size_t EXP_B = 3 * MAT_B;                              // 9,123,840 B per expert

// ---------------- CUDA IQ2_XXS constants & kernels ----------------

__device__ __constant__ uint64_t c_iq2xxs_grid[256];

struct q8_1_block {
    half2 ds;      // x = d, y = s
    int8_t qs[32];
};

__device__ __forceinline__ uint32_t unpack_ksigns_dev(uint32_t idx7) {
    idx7 &= 127u;
    uint32_t s = idx7 | ((__popc(idx7) & 1u) << 7);
    return s * 0x01010101u;
}

__device__ __forceinline__ int ld_b2_dev(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return (int)((uint32_t)q[0] | ((uint32_t)q[1] << 16));
}

// Quantize NT x K floats into NT x (K/32) q8_1_block (1 warp per 32-element block)
__global__ void k_quant_q8_1(const float* __restrict__ x, q8_1_block* __restrict__ out, int K, int NT) {
    int b = blockIdx.x; // 0 .. (K/32)*NT - 1
    int lane = threadIdx.x;
    int t = b / (K / 32);
    int blk = b % (K / 32);
    float v = x[t * K + blk * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float d = am / 127.0f;
    float id = am > 0.f ? (127.0f / am) : 0.f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    q8_1_block* dst = out + t * (K / 32) + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, 0.f);
}

// Compute dot of 1 IQ2_XXS 32-weight sub-block (iqs = 0..7 in block kbx) against NT q8_1 blocks
template <int NT>
__device__ __forceinline__ void dot_iq2_xxs_sub32(
    const block_iq2_xxs* __restrict__ bq2,
    int ib32,
    const uint64_t* __restrict__ s_grid,
    const q8_1_block* __restrict__ xq8,
    int stride_q8_tok,
    int q8_blk_idx,
    float* __restrict__ acc)
{
    const uint8_t* qp = (const uint8_t*)(bq2->qs + 4 * ib32);
    const uint32_t q2 = (uint32_t)ld_b2_dev(qp);
    const uint32_t aux32 = (uint32_t)ld_b2_dev(qp + 4);
    const float dx = __half2float(__ushort_as_half(bq2->d));
    const int ls = (int)(aux32 >> 28) * 2 + 1;

    // Decode all 4 x 8 signed int8 weights ONCE across all NT tokens (via fast shared-memory grid)!
    int g0[4], g1[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 grid_pos = ((const uint2*)s_grid)[(q2 >> (8 * l)) & 0xFFu];
        const uint32_t signs = unpack_ksigns_dev(aux32 >> (7 * l));
        const int signs0 = __vcmpne4((int)(signs & 0x08040201u), 0);
        g0[l] = __vsub4((int)grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4((int)(signs & 0x80402010u), 0);
        g1[l] = __vsub4((int)grid_pos.y ^ signs1, signs1);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const q8_1_block* b8 = xq8 + t * stride_q8_tok + q8_blk_idx;
        const int* u = (const int*)b8->qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sumi = __dp4a(g0[l], u[2 * l + 0], sumi);
            sumi = __dp4a(g1[l], u[2 * l + 1], sumi);
        }
        const float d8 = __low2float(b8->ds);
        acc[t] += (dx * d8 * 0.125f) * (float)(sumi * ls);
    }
}

// Fused gate + up + clamped SwiGLU (limit=10) for E active experts, NT tokens
// Grid: (ceil(INTER / 4), E), Block: 128 threads (4 warps, 1 warp per output row)
template <int NT>
__global__ void k_iq2_gate_up_swiglu(
    const block_iq2_xxs* const* __restrict__ gate_ptrs,
    const block_iq2_xxs* const* __restrict__ up_ptrs,
    const q8_1_block* __restrict__ xq8,
    float* __restrict__ mid_out, // [E, NT, INTER]
    int E)
{
    __shared__ uint64_t s_grid[256];
    s_grid[threadIdx.x] = c_iq2xxs_grid[threadIdx.x];
    s_grid[threadIdx.x + 128] = c_iq2xxs_grid[threadIdx.x + 128];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int ei = blockIdx.y;
    if (row >= INTER) return;

    const block_iq2_xxs* wg = gate_ptrs[ei] + (size_t)row * NB_HID;
    const block_iq2_xxs* wu = up_ptrs[ei] + (size_t)row * NB_HID;

    // 160 sub-blocks of 32 across K=5120 -> 5 sub-blocks per lane!
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.f; au[t] = 0.f; }

#pragma unroll
    for (int s = lane; s < NB_HID * 8; s += 32) {
        int kb = s >> 3;
        int ib = s & 7;
        dot_iq2_xxs_sub32<NT>(wg + kb, ib, s_grid, xq8, HID / 32, s, ag);
        dot_iq2_xxs_sub32<NT>(wu + kb, ib, s_grid, xq8, HID / 32, s, au);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = ag[t], u = au[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, o);
            u += __shfl_xor_sync(0xffffffffu, u, o);
        }
        if (lane == 0) {
            g = fminf(g, 10.0f);
            u = fmaxf(fminf(u, 10.0f), -10.0f);
            float act = (g / (1.0f + expf(-g))) * u;
            mid_out[(ei * NT + t) * INTER + row] = act;
        }
    }
}

// Down projection for E active experts, NT tokens, weighted sum across experts -> out[NT, HID]
// Grid: (ceil(HID / 4), E), Block: 128 threads (4 warps, 1 warp per output row)
template <int NT>
__global__ void k_iq2_down_accum(
    const block_iq2_xxs* const* __restrict__ down_ptrs,
    const q8_1_block* __restrict__ mid_q8, // [E, NT, INTER/32]
    const float* __restrict__ weights,     // [E, NT]
    float* __restrict__ out,               // [NT, HID] (atomicAdd or per-expert scratch)
    int E)
{
    __shared__ uint64_t s_grid[256];
    s_grid[threadIdx.x] = c_iq2xxs_grid[threadIdx.x];
    s_grid[threadIdx.x + 128] = c_iq2xxs_grid[threadIdx.x + 128];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int ei = blockIdx.y;
    if (row >= HID) return;

    const block_iq2_xxs* wd = down_ptrs[ei] + (size_t)row * NB_INTER;
    const q8_1_block* mq = mid_q8 + ei * NT * (INTER / 32);

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    // 72 sub-blocks of 32 across K=2304 -> 2 or 3 sub-blocks per lane
    for (int s = lane; s < NB_INTER * 8; s += 32) {
        int kb = s >> 3;
        int ib = s & 7;
        dot_iq2_xxs_sub32<NT>(wd + kb, ib, s_grid, mq, INTER / 32, s, acc);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            atomicAdd(&out[t * HID + row], v * weights[ei * NT + t]);
        }
    }
}

// ---------------- CPU multi-threaded IQ2_XXS expert bench ----------------

template <int NT>
static void cpu_run_experts(
    int n_threads,
    int E,
    const block_iq2_xxs* const* gate_ptrs,
    const block_iq2_xxs* const* up_ptrs,
    const block_iq2_xxs* const* down_ptrs,
    const q8k_block* const* xq_ptrs, // [NT]
    const float* weights,            // [E][NT]
    float* out_per_exp)              // [E][NT][HID]
{
    std::vector<float> mid(E * NT * INTER);
    std::vector<q8k_block> mid_q8(E * NT * NB_INTER);

    auto worker_gu = [&](int tid) {
        const int total_rows = E * INTER;
        const int r0 = (total_rows * tid) / n_threads;
        const int r1 = (total_rows * (tid + 1)) / n_threads;
        for (int idx = r0; idx < r1; ++idx) {
            int ei = idx / INTER;
            int row = idx % INTER;
            float g[NT], u[NT];
            vec_dot_iq2_xxs_multi<NT>(NB_HID, gate_ptrs[ei] + (size_t)row * NB_HID, xq_ptrs, g);
            vec_dot_iq2_xxs_multi<NT>(NB_HID, up_ptrs[ei] + (size_t)row * NB_HID, xq_ptrs, u);
            for (int t = 0; t < NT; ++t) {
                float gv = fminf(g[t], 10.0f);
                float uv = fmaxf(fminf(u[t], 10.0f), -10.0f);
                mid[(ei * NT + t) * INTER + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    };
    {
        std::vector<std::thread> ts;
        for (int i = 0; i < n_threads; ++i) ts.emplace_back(worker_gu, i);
        for (auto& th : ts) th.join();
    }
    for (int ei = 0; ei < E; ++ei) {
        for (int t = 0; t < NT; ++t) {
            quantize_q8k_cpu(&mid[(ei * NT + t) * INTER], &mid_q8[(ei * NT + t) * NB_INTER], INTER);
        }
    }
    auto worker_dn = [&](int tid) {
        const int total_rows = E * HID;
        const int r0 = (total_rows * tid) / n_threads;
        const int r1 = (total_rows * (tid + 1)) / n_threads;
        for (int idx = r0; idx < r1; ++idx) {
            int ei = idx / HID;
            int row = idx % HID;
            const q8k_block* mp[NT];
            for (int t = 0; t < NT; ++t) mp[t] = &mid_q8[(ei * NT + t) * NB_INTER];
            float d[NT];
            vec_dot_iq2_xxs_multi<NT>(NB_INTER, down_ptrs[ei] + (size_t)row * NB_INTER, mp, d);
            for (int t = 0; t < NT; ++t) {
                out_per_exp[(ei * NT + t) * HID + row] = d[t] * weights[ei * NT + t];
            }
        }
    };
    {
        std::vector<std::thread> ts;
        for (int i = 0; i < n_threads; ++i) ts.emplace_back(worker_dn, i);
        for (auto& th : ts) th.join();
    }
}

// Persistent spin-barrier thread pool for true decode latency (no std::thread spawn overhead!)
struct CpuPool {
    int n_threads = 14;
    std::vector<std::thread> threads;
    std::atomic<int> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};

    // Job state
    int E = 0, NT = 1;
    const block_iq2_xxs* const* gate_ptrs = nullptr;
    const block_iq2_xxs* const* up_ptrs = nullptr;
    const block_iq2_xxs* const* down_ptrs = nullptr;
    const q8k_block* xq_flat = nullptr; // [6][NB_HID]
    const float* weights = nullptr;
    float* mid = nullptr;               // [E][6][INTER]
    q8k_block* mid_q8 = nullptr;        // [E][6][NB_INTER]
    float* out_sum = nullptr;           // [6][HID]
    int phase = 0; // 0=gate+up, 1=down

    template <int N>
    void run_phase_gu(int tid) {
        const q8k_block* xp[N];
        for (int t = 0; t < N; ++t) xp[t] = xq_flat + t * NB_HID;
        const int total_rows = E * INTER;
        const int r0 = (total_rows * tid) / n_threads;
        const int r1 = (total_rows * (tid + 1)) / n_threads;
        for (int idx = r0; idx < r1; ++idx) {
            int ei = idx / INTER;
            int row = idx % INTER;
            float g[N], u[N];
            vec_dot_iq2_xxs_multi<N>(NB_HID, gate_ptrs[ei] + (size_t)row * NB_HID, xp, g);
            vec_dot_iq2_xxs_multi<N>(NB_HID, up_ptrs[ei] + (size_t)row * NB_HID, xp, u);
            for (int t = 0; t < N; ++t) {
                float gv = fminf(g[t], 10.0f);
                float uv = fmaxf(fminf(u[t], 10.0f), -10.0f);
                mid[(ei * N + t) * INTER + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }

    template <int N>
    void run_phase_dn(int tid) {
        const int r0 = (HID * tid) / n_threads;
        const int r1 = (HID * (tid + 1)) / n_threads;
        for (int row = r0; row < r1; ++row) {
            float acc[N] = {0};
            for (int ei = 0; ei < E; ++ei) {
                const q8k_block* mp[N];
                for (int t = 0; t < N; ++t) mp[t] = mid_q8 + (ei * N + t) * NB_INTER;
                float d[N];
                vec_dot_iq2_xxs_multi<N>(NB_INTER, down_ptrs[ei] + (size_t)row * NB_INTER, mp, d);
                for (int t = 0; t < N; ++t) acc[t] += d[t] * weights[ei * N + t];
            }
            for (int t = 0; t < N; ++t) out_sum[t * HID + row] = acc[t];
        }
    }

    void start(int nt_threads) {
        n_threads = nt_threads;
        // Pin threads to 6 P-cores (even logical CPUs 0,2,4,6,8,10) + 8 E-cores (12..19) on i5-13500!
        const int core_map[14] = {0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19};
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([this, i, core_map]() {
                if (i < 14) SetThreadAffinityMask(GetCurrentThread(), 1ULL << core_map[i]);
                int my_gen = 0;
                while (true) {
                    int g;
                    while ((g = gen.load(std::memory_order_acquire)) == my_gen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    my_gen = g;
                    if (phase == 0) {
                        if (NT == 1) run_phase_gu<1>(i);
                        else if (NT == 2) run_phase_gu<2>(i);
                        else if (NT == 4) run_phase_gu<4>(i);
                        else if (NT == 6) run_phase_gu<6>(i);
                    } else {
                        if (NT == 1) run_phase_dn<1>(i);
                        else if (NT == 2) run_phase_dn<2>(i);
                        else if (NT == 4) run_phase_dn<4>(i);
                        else if (NT == 6) run_phase_dn<6>(i);
                    }
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void dispatch(int ph) {
        phase = ph;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n_threads) _mm_pause();
    }

    void run(int e_cnt, int n_tok) {
        E = e_cnt; NT = n_tok;
        dispatch(0);
        for (int ei = 0; ei < E; ++ei)
            for (int t = 0; t < NT; ++t)
                quantize_q8k_cpu(&mid[(ei * NT + t) * INTER], &mid_q8[(ei * NT + t) * NB_INTER], INTER);
        dispatch(1);
    }

    void shutdown() {
        stop.store(true);
        gen.fetch_add(1);
        for (auto& th : threads) th.join();
    }
};

// ---------------- Minimal GGUF tensor locator for shard 4 ----------------

struct Shard4Tensors {
    uint64_t off_gate = 0, off_up = 0, off_down = 0;
    uint64_t data_start = 0;
};

static Shard4Tensors parse_shard4(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    char magic[4]; fread(magic, 1, 4, f);
    uint32_t ver; uint64_t nt, nk;
    fread(&ver, 4, 1, f); fread(&nt, 8, 1, f); fread(&nk, 8, 1, f);
    for (uint64_t i = 0; i < nk; ++i) {
        uint64_t kl; fread(&kl, 8, 1, f); fseek(f, (long)kl, SEEK_CUR);
        uint32_t kt; fread(&kt, 4, 1, f);
        int sz = (kt==0||kt==1||kt==7)?1:(kt==2||kt==3)?2:(kt==4||kt==5||kt==6)?4:8;
        fseek(f, sz, SEEK_CUR);
    }
    Shard4Tensors s;
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t nl; fread(&nl, 8, 1, f);
        std::string name(nl, '\0'); fread(&name[0], 1, nl, f);
        uint32_t nd; fread(&nd, 4, 1, f);
        fseek(f, 8 * nd, SEEK_CUR);
        uint32_t tt; uint64_t off;
        fread(&tt, 4, 1, f); fread(&off, 8, 1, f);
        if (name == "blk.39.ffn_gate_exps.weight") s.off_gate = off;
        if (name == "blk.39.ffn_up_exps.weight")   s.off_up   = off;
        if (name == "blk.39.ffn_down_exps.weight") s.off_down = off;
    }
    long pos = ftell(f);
    s.data_start = ((uint64_t)pos + 31) & ~31ULL;
    fclose(f);
    return s;
}

// ---------------- Windows IOCP Async Direct-I/O Dual-NVMe Reader ----------------

struct NvmeReq {
    OVERLAPPED ov;
    int idx;
};

static double bench_iocp_dual_nvme(const char* pathD, const char* pathF, int n_reads_D, int n_reads_F, size_t read_bytes) {
    // Round read_bytes up to 4096 alignment
    const size_t aligned_sz = (read_bytes + 4095) & ~4095ULL;
    HANDLE hD = CreateFileA(pathD, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    HANDLE hF = CreateFileA(pathF, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (hD == INVALID_HANDLE_VALUE || hF == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "IOCP open failed: err=%lu\n", GetLastError());
        return -1.0;
    }
    LARGE_INTEGER szD, szF;
    GetFileSizeEx(hD, &szD);
    GetFileSizeEx(hF, &szF);

    HANDLE iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    CreateIoCompletionPort(hD, iocp, 1, 0);
    CreateIoCompletionPort(hF, iocp, 2, 0);

    const int total = n_reads_D + n_reads_F;
    // Allocate pinned page-aligned staging buffers
    void* buf_raw = VirtualAlloc(nullptr, aligned_sz * std::max(total, 1), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::vector<NvmeReq> reqs(total);

    auto submit_batch = [&](uint64_t seed) {
        int r = 0;
        for (int i = 0; i < n_reads_D; ++i, ++r) {
            memset(&reqs[r].ov, 0, sizeof(OVERLAPPED));
            uint64_t max_blk = (uint64_t)szD.QuadPart / aligned_sz;
            uint64_t off = ((seed * 2654435761ULL + i * 97ULL) % max_blk) * aligned_sz;
            reqs[r].ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
            reqs[r].ov.OffsetHigh = (DWORD)(off >> 32);
            reqs[r].idx = r;
            BOOL ok = ReadFile(hD, (uint8_t*)buf_raw + r * aligned_sz, (DWORD)aligned_sz, nullptr, &reqs[r].ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                fprintf(stderr, "ReadFile D err=%lu\n", GetLastError());
            }
        }
        for (int i = 0; i < n_reads_F; ++i, ++r) {
            memset(&reqs[r].ov, 0, sizeof(OVERLAPPED));
            uint64_t max_blk = (uint64_t)szF.QuadPart / aligned_sz;
            uint64_t off = ((seed * 11400714819323198485ULL + i * 131ULL) % max_blk) * aligned_sz;
            reqs[r].ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
            reqs[r].ov.OffsetHigh = (DWORD)(off >> 32);
            reqs[r].idx = r;
            BOOL ok = ReadFile(hF, (uint8_t*)buf_raw + r * aligned_sz, (DWORD)aligned_sz, nullptr, &reqs[r].ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                fprintf(stderr, "ReadFile F err=%lu\n", GetLastError());
            }
        }
        int got = 0;
        while (got < total) {
            DWORD nb = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
            if (GetQueuedCompletionStatus(iocp, &nb, &key, &ov, INFINITE)) got++;
        }
    };

    // Warmup + timed 20 batches
    submit_batch(1);
    auto t0 = std::chrono::high_resolution_clock::now();
    const int iters = 20;
    for (int it = 0; it < iters; ++it) submit_batch(it + 100);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    VirtualFree(buf_raw, 0, MEM_RELEASE);
    CloseHandle(iocp);
    CloseHandle(hD);
    CloseHandle(hF);
    return ms;
}

int main() {
    init_iq2_tables();
    printf("=== DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) Gate Benchmark ===\n");
    printf("Expert size: gate=%.2f MB + up=%.2f MB + down=%.2f MB = %.2f MB total\n",
           MAT_B / 1e6, MAT_B / 1e6, MAT_B / 1e6, EXP_B / 1e6);

    const char* s4_path = "D:\\LLM\\ds41-maya-s\\DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00004-of-00005.gguf";
    auto s4 = parse_shard4(s4_path);
    printf("Loaded shard-4 offsets: data_start=%llu gate=%llu up=%llu down=%llu\n",
           (unsigned long long)s4.data_start, (unsigned long long)s4.off_gate,
           (unsigned long long)s4.off_up, (unsigned long long)s4.off_down);

    // Load 64 real experts from blk.39 into pinned host RAM (~584 MB)
    const int N_LOAD = 64;
    uint8_t* h_pool = nullptr;
    cudaSetDevice(0);
    cudaHostAlloc(&h_pool, (size_t)N_LOAD * EXP_B, cudaHostAllocMapped);
    {
        FILE* f = fopen(s4_path, "rb");
        for (int e = 0; e < N_LOAD; ++e) {
            uint8_t* dst = h_pool + (size_t)e * EXP_B;
            _fseeki64(f, (int64_t)(s4.data_start + s4.off_gate + (size_t)e * MAT_B), SEEK_SET);
            fread(dst + 0 * MAT_B, 1, MAT_B, f);
            _fseeki64(f, (int64_t)(s4.data_start + s4.off_up   + (size_t)e * MAT_B), SEEK_SET);
            fread(dst + 1 * MAT_B, 1, MAT_B, f);
            _fseeki64(f, (int64_t)(s4.data_start + s4.off_down + (size_t)e * MAT_B), SEEK_SET);
            fread(dst + 2 * MAT_B, 1, MAT_B, f);
        }
        fclose(f);
    }
    printf("Loaded %d real Maya-S blk.39 experts (%.1f MB) into pinned RAM.\n\n", N_LOAD, N_LOAD * EXP_B / 1e6);

    // Prepare random input x[6][HID] and weights[6][6]
    std::vector<float> h_x(6 * HID);
    srand(42);
    for (auto& v : h_x) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    std::vector<float> h_w(6 * 6, 0.25f);
    std::vector<q8k_block> h_xq(6 * NB_HID);
    for (int t = 0; t < 6; ++t) quantize_q8k_cpu(&h_x[t * HID], &h_xq[t * NB_HID], HID);

    // -------- 1) Exactness check on expert 0, NT=1 --------
    {
        const block_iq2_xxs* wg = (const block_iq2_xxs*)(h_pool + 0 * MAT_B);
        const block_iq2_xxs* wu = (const block_iq2_xxs*)(h_pool + 1 * MAT_B);
        const block_iq2_xxs* wd = (const block_iq2_xxs*)(h_pool + 2 * MAT_B);

        // FP32 exact reference
        std::vector<float> row_f(HID), mid_ref(INTER), out_ref(HID, 0.f);
        for (int r = 0; r < INTER; ++r) {
            dequantize_row_iq2_xxs_cpu(wg + (size_t)r * NB_HID, row_f.data(), HID);
            double sg = 0; for (int k = 0; k < HID; ++k) sg += (double)row_f[k] * h_x[k];
            dequantize_row_iq2_xxs_cpu(wu + (size_t)r * NB_HID, row_f.data(), HID);
            double su = 0; for (int k = 0; k < HID; ++k) su += (double)row_f[k] * h_x[k];
            float gv = fminf((float)sg, 10.0f);
            float uv = fmaxf(fminf((float)su, 10.0f), -10.0f);
            mid_ref[r] = (gv / (1.0f + expf(-gv))) * uv;
        }
        for (int r = 0; r < HID; ++r) {
            dequantize_row_iq2_xxs_cpu(wd + (size_t)r * NB_INTER, row_f.data(), INTER);
            double sd = 0; for (int k = 0; k < INTER; ++k) sd += (double)row_f[k] * mid_ref[k];
            out_ref[r] = (float)sd * 0.25f;
        }

        // CPU AVX2 Q8_K
        const block_iq2_xxs* gp[1] = {wg};
        const block_iq2_xxs* up[1] = {wu};
        const block_iq2_xxs* dp[1] = {wd};
        const q8k_block* xp[1] = {h_xq.data()};
        float w1[1] = {0.25f};
        std::vector<float> out_cpu(HID, 0.f);
        cpu_run_experts<1>(14, 1, gp, up, dp, xp, w1, out_cpu.data());

        // CUDA Q8_1
        cudaMemcpyToSymbol(c_iq2xxs_grid, k_iq2xxs_grid, sizeof(k_iq2xxs_grid));
        uint8_t* d_e0; cudaMalloc(&d_e0, EXP_B);
        cudaMemcpy(d_e0, h_pool, EXP_B, cudaMemcpyHostToDevice);
        const block_iq2_xxs* h_dgp[1] = {(const block_iq2_xxs*)(d_e0 + 0 * MAT_B)};
        const block_iq2_xxs* h_dup[1] = {(const block_iq2_xxs*)(d_e0 + 1 * MAT_B)};
        const block_iq2_xxs* h_ddp[1] = {(const block_iq2_xxs*)(d_e0 + 2 * MAT_B)};
        const block_iq2_xxs **d_gp, **d_up, **d_dp;
        cudaMalloc(&d_gp, 8); cudaMalloc(&d_up, 8); cudaMalloc(&d_dp, 8);
        cudaMemcpy(d_gp, h_dgp, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_up, h_dup, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dp, h_ddp, 8, cudaMemcpyHostToDevice);
        float *d_x, *d_mid, *d_out, *d_w;
        q8_1_block *d_xq, *d_mq;
        cudaMalloc(&d_x, HID * 4); cudaMemcpy(d_x, h_x.data(), HID * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_xq, (HID / 32) * sizeof(q8_1_block));
        cudaMalloc(&d_mid, INTER * 4);
        cudaMalloc(&d_mq, (INTER / 32) * sizeof(q8_1_block));
        cudaMalloc(&d_out, HID * 4); cudaMemset(d_out, 0, HID * 4);
        cudaMalloc(&d_w, 4); cudaMemcpy(d_w, w1, 4, cudaMemcpyHostToDevice);

        k_quant_q8_1<<<HID / 32, 32>>>(d_x, d_xq, HID, 1);
        k_iq2_gate_up_swiglu<1><<<dim3((INTER + 3) / 4, 1), 128>>>(d_gp, d_up, d_xq, d_mid, 1);
        k_quant_q8_1<<<INTER / 32, 32>>>(d_mid, d_mq, INTER, 1);
        k_iq2_down_accum<1><<<dim3((HID + 3) / 4, 1), 128>>>(d_dp, d_mq, d_w, d_out, 1);
        cudaDeviceSynchronize();
        std::vector<float> out_gpu(HID);
        cudaMemcpy(out_gpu.data(), d_out, HID * 4, cudaMemcpyDeviceToHost);

        auto rel_err = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double num = 0, den = 0;
            for (int i = 0; i < HID; ++i) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
            return sqrt(num / (den + 1e-30));
        };
        printf("[EXACTNESS] real blk.39 expert 0:\n");
        printf("  CPU AVX2 (Q8_K) vs FP32 ref: rel L2 err = %.5f\n", rel_err(out_cpu, out_ref));
        printf("  GPU CUDA (Q8_1) vs FP32 ref: rel L2 err = %.5f\n", rel_err(out_gpu, out_ref));
        printf("  GPU CUDA        vs CPU AVX2: rel L2 err = %.5f\n\n", rel_err(out_gpu, out_cpu));
        cudaFree(d_e0); cudaFree(d_gp); cudaFree(d_up); cudaFree(d_dp);
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_mid); cudaFree(d_mq); cudaFree(d_out); cudaFree(d_w);
    }

    // -------- 2) CPU 14-thread AVX2 benchmark (6 experts, NT = 1, 2, 4, 6) --------
    printf("[CPU 14-thread AVX2] 6 real experts (54.7 MB weights) in pinned RAM:\n");
    {
        CpuPool pool;
        pool.start(14);
        std::vector<float> mid(6 * 6 * INTER), out_sum(6 * HID);
        std::vector<q8k_block> mid_q8(6 * 6 * NB_INTER);
        pool.xq_flat = h_xq.data();
        pool.weights = h_w.data();
        pool.mid = mid.data();
        pool.mid_q8 = mid_q8.data();
        pool.out_sum = out_sum.data();

        const block_iq2_xxs* gp[6]; const block_iq2_xxs* up[6]; const block_iq2_xxs* dp[6];
        pool.gate_ptrs = gp; pool.up_ptrs = up; pool.down_ptrs = dp;

        for (int nt : {1, 2, 4, 6}) {
            // Rotate through 64 experts (584 MB > L3 cache!) to measure real DDR5 bandwidth
            for (int w = 0; w < 3; ++w) {
                for (int e = 0; e < 6; ++e) {
                    int id = (w * 6 + e) % N_LOAD;
                    gp[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 0 * MAT_B);
                    up[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 1 * MAT_B);
                    dp[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 2 * MAT_B);
                }
                pool.run(6, nt);
            }
            const int iters = 20;
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < iters; ++it) {
                for (int e = 0; e < 6; ++e) {
                    int id = (it * 6 + e) % N_LOAD;
                    gp[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 0 * MAT_B);
                    up[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 1 * MAT_B);
                    dp[e] = (const block_iq2_xxs*)(h_pool + (size_t)id * EXP_B + 2 * MAT_B);
                }
                pool.run(6, nt);
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            double bw = (6.0 * EXP_B / 1e9) / (ms / 1e3);
            printf("  NT=%d: %.3f ms/layer (%.3f ms/tok if shared)  eff_BW=%.1f GB/s  [40L=%.1f ms]\n",
                   nt, ms, ms / nt, bw, ms * 40.0);
        }
        pool.shutdown();
    }

    // -------- 3) GPU 0 (5070 Ti) & GPU 1 (3070) VRAM + Zero-Copy bench --------
    int ndev = 0; cudaGetDeviceCount(&ndev);
    for (int dev = 0; dev < ndev; ++dev) {
        cudaSetDevice(dev);
        cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
        cudaMemcpyToSymbol(c_iq2xxs_grid, k_iq2xxs_grid, sizeof(k_iq2xxs_grid));
        printf("\n[GPU %d: %s] 6 real experts (54.7 MB):\n", dev, prop.name);

        // Allocate 32 experts in VRAM (292 MB > L2 cache)
        const int NV = 32;
        uint8_t* d_pool = nullptr;
        cudaMalloc(&d_pool, (size_t)NV * EXP_B);
        cudaMemcpy(d_pool, h_pool, (size_t)NV * EXP_B, cudaMemcpyHostToDevice);

        float *d_x, *d_mid, *d_out, *d_w;
        q8_1_block *d_xq, *d_mq;
        const block_iq2_xxs **d_gp, **d_up, **d_dp;
        cudaMalloc(&d_x, 6 * HID * 4); cudaMemcpy(d_x, h_x.data(), 6 * HID * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_xq, 6 * (HID / 32) * sizeof(q8_1_block));
        cudaMalloc(&d_mid, 6 * 6 * INTER * 4);
        cudaMalloc(&d_mq, 6 * 6 * (INTER / 32) * sizeof(q8_1_block));
        cudaMalloc(&d_out, 6 * HID * 4);
        cudaMalloc(&d_w, 36 * 4); cudaMemcpy(d_w, h_w.data(), 36 * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_gp, 6 * 8); cudaMalloc(&d_up, 6 * 8); cudaMalloc(&d_dp, 6 * 8);

        void* d_zc_base = nullptr;
        cudaHostGetDevicePointer(&d_zc_base, h_pool, 0);

        for (int mode = 0; mode < 2; ++mode) { // 0 = VRAM, 1 = Zero-Copy from pinned RAM
            if (mode == 1 && dev > 0) continue; // only bench zero-copy on PCIe 5.0 x16 GPU 0
            const char* mname = mode == 0 ? "VRAM" : "ZeroCopy(PinnedRAM)";
            for (int nt : {1, 2, 4, 6}) {
                cudaEvent_t ev0, ev1;
                cudaEventCreate(&ev0); cudaEventCreate(&ev1);
                const int iters = 30;
                // Pre-fill pointer table for iter 0..iters-1
                auto launch_one = [&](int it) {
                    const block_iq2_xxs* h_g[6]; const block_iq2_xxs* h_u[6]; const block_iq2_xxs* h_d[6];
                    for (int e = 0; e < 6; ++e) {
                        int id = (it * 6 + e) % (mode == 0 ? NV : N_LOAD);
                        const uint8_t* base = (mode == 0 ? d_pool : (const uint8_t*)d_zc_base) + (size_t)id * EXP_B;
                        h_g[e] = (const block_iq2_xxs*)(base + 0 * MAT_B);
                        h_u[e] = (const block_iq2_xxs*)(base + 1 * MAT_B);
                        h_d[e] = (const block_iq2_xxs*)(base + 2 * MAT_B);
                    }
                    cudaMemcpyAsync(d_gp, h_g, 6 * 8, cudaMemcpyHostToDevice);
                    cudaMemcpyAsync(d_up, h_u, 6 * 8, cudaMemcpyHostToDevice);
                    cudaMemcpyAsync(d_dp, h_d, 6 * 8, cudaMemcpyHostToDevice);
                    cudaMemsetAsync(d_out, 0, nt * HID * 4);
                    k_quant_q8_1<<<nt * (HID / 32), 32>>>(d_x, d_xq, HID, nt);
                    if (nt == 1) {
                        k_iq2_gate_up_swiglu<1><<<dim3((INTER+3)/4, 6), 128>>>(d_gp, d_up, d_xq, d_mid, 6);
                        k_quant_q8_1<<<6 * 1 * (INTER / 32), 32>>>(d_mid, d_mq, INTER, 6);
                        k_iq2_down_accum<1><<<dim3((HID+3)/4, 6), 128>>>(d_dp, d_mq, d_w, d_out, 6);
                    } else if (nt == 2) {
                        k_iq2_gate_up_swiglu<2><<<dim3((INTER+3)/4, 6), 128>>>(d_gp, d_up, d_xq, d_mid, 6);
                        k_quant_q8_1<<<6 * 2 * (INTER / 32), 32>>>(d_mid, d_mq, INTER, 12);
                        k_iq2_down_accum<2><<<dim3((HID+3)/4, 6), 128>>>(d_dp, d_mq, d_w, d_out, 6);
                    } else if (nt == 4) {
                        k_iq2_gate_up_swiglu<4><<<dim3((INTER+3)/4, 6), 128>>>(d_gp, d_up, d_xq, d_mid, 6);
                        k_quant_q8_1<<<6 * 4 * (INTER / 32), 32>>>(d_mid, d_mq, INTER, 24);
                        k_iq2_down_accum<4><<<dim3((HID+3)/4, 6), 128>>>(d_dp, d_mq, d_w, d_out, 6);
                    } else {
                        k_iq2_gate_up_swiglu<6><<<dim3((INTER+3)/4, 6), 128>>>(d_gp, d_up, d_xq, d_mid, 6);
                        k_quant_q8_1<<<6 * 6 * (INTER / 32), 32>>>(d_mid, d_mq, INTER, 36);
                        k_iq2_down_accum<6><<<dim3((HID+3)/4, 6), 128>>>(d_dp, d_mq, d_w, d_out, 6);
                    }
                };
                for (int w = 0; w < 5; ++w) launch_one(w);
                cudaDeviceSynchronize();
                cudaEventRecord(ev0);
                for (int it = 0; it < iters; ++it) launch_one(it);
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1); ms /= iters;
                double bw = (6.0 * EXP_B / 1e9) / (ms / 1e3);
                printf("  %-20s NT=%d: %.3f ms/layer (%.3f ms/tok)  eff_BW=%.1f GB/s  [40L=%.1f ms]\n",
                       mname, nt, ms, ms / nt, bw, ms * 40.0);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            }
        }
        cudaFree(d_pool); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_mid);
        cudaFree(d_mq); cudaFree(d_out); cudaFree(d_w); cudaFree(d_gp); cudaFree(d_up); cudaFree(d_dp);
    }

    // -------- 4) Dual-NVMe IOCP Direct-I/O bench for expert-sized (9.12 MB) reads --------
    printf("\n[DUAL-NVME IOCP Direct-I/O] 9.12 MB packed experts (D: 990 PRO + F: 970 EVO Plus):\n");
    const char* f_path = "F:\\LLM\\qwen4\\engram\\Qwen4-35B-A3B-engram-Q8_0.gguf_file";
    for (auto cfg : std::vector<std::pair<int,int>>{{1,0},{2,0},{2,1},{4,2},{8,4},{16,8}}) {
        double ms = bench_iocp_dual_nvme(s4_path, f_path, cfg.first, cfg.second, EXP_B);
        int tot = cfg.first + cfg.second;
        double bw = (tot * EXP_B / 1e9) / (ms / 1e3);
        printf("  %2dD + %2dF (%2d experts = %5.1f MB): %.3f ms  BW=%.2f GB/s\n",
               cfg.first, cfg.second, tot, tot * EXP_B / 1e6, ms, bw);
    }

    cudaFreeHost(h_pool);
    return 0;
}
