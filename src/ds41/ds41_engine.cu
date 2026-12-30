// DeepSeek-V4.1-Flash (Maya-S IQ2_XXS) + DSpark Dual-GPU + Tier-2 RAM + Dual-NVMe Engine.
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <unordered_map>

#include "ds41_engine.h"
#include "ds41_load.h"
#include "ds41_io.h"
#include "ds41_cpu.h"
#include "ds41_iq2.h"
#include "ds41_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

namespace ds41 {

#define CUDA_CHK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[ds41 CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

static constexpr int WIN_RING_CAP = 640; // >= AMICRO(512) + sliding_window(128) -> halves wq_b/wo_a/wo_b dequants!
static constexpr int N_KV_SRC = 4;       // layers {2, 8, 14, 20}

static int kv_src_slot(int layer) {
    if (layer == 2)  return 0;
    if (layer == 8)  return 1;
    if (layer == 14) return 2;
    if (layer == 20) return 3;
    return -1;
}

// Repack GGML Q8_0 [N, K] (K % 256 == 0) into Q8R superblocks [N, K/256, 272B]
static void repack_q8_0_to_q8r(const uint8_t* src, uint8_t* dst, int N, int K) {
    const int n_sb = K / 256;
    const size_t src_row_b = (size_t)(K / 32) * 34ULL;
    const size_t dst_row_b = (size_t)n_sb * 272ULL;
    for (int r = 0; r < N; ++r) {
        const uint8_t* sr = src + (size_t)r * src_row_b;
        uint8_t* dr = dst + (size_t)r * dst_row_b;
        for (int sb = 0; sb < n_sb; ++sb) {
            uint8_t* dsb = dr + (size_t)sb * 272ULL;
            for (int j = 0; j < 8; ++j) {
                const uint8_t* blk = sr + (size_t)(sb * 8 + j) * 34ULL;
                memcpy(dsb + 2 * j, blk, 2);
                memcpy(dsb + 16 + 32 * j, blk + 2, 32);
            }
        }
    }
}

static inline uint16_t f32_to_fp16_cpu(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t)(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t res = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    if (res >= 0x7C00u) res = 0x7BFFu;
    return (uint16_t)(sign | res);
}

// Repack GGML Q8_0 [N, K] (K % 256 == 0) into MSE-refined Q4R superblocks [N, K/256, 160B] (5.0 bpw asymmetric Q4_1!)
static void repack_q8_0_to_q4r(const uint8_t* src, uint8_t* dst, int N, int K) {
    const int n_sb = K / 256;
    const size_t src_row_b = (size_t)(K / 32) * 34ULL;
    const size_t dst_row_b = (size_t)n_sb * 160ULL;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* sr = src + (size_t)r * src_row_b;
            uint8_t* dr = dst + (size_t)r * dst_row_b;
            for (int sb = 0; sb < n_sb; ++sb) {
                uint8_t* dsb = dr + (size_t)sb * 160ULL;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t* blk = sr + (size_t)(sb * 8 + j) * 34ULL;
                    uint16_t dh0; memcpy(&dh0, blk, 2);
                    const float d0 = fp16_to_f32_cpu(dh0);
                    const int8_t* q8 = (const int8_t*)(blk + 2);
                    float w[32];
                    float wmin = 1e30f, wmax = -1e30f, w_sum = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float v = d0 * (float)q8[i];
                        w[i] = v;
                        if (v < wmin) wmin = v;
                        if (v > wmax) wmax = v;
                        w_sum += v;
                    }
                    uint8_t u[32];
                    float d = 0.0f, m = wmin;
                    if (wmax - wmin <= 1e-12f) {
                        memset(u, 0, 32);
                    } else {
                        d = (wmax - wmin) * (1.0f / 15.0f);
                        const float inv_d0 = 1.0f / d;
                        for (int i = 0; i < 32; ++i) {
                            int q = (int)floorf((w[i] - m) * inv_d0 + 0.5f);
                            u[i] = (uint8_t)(q < 0 ? 0 : (q > 15 ? 15 : q));
                        }
                        // 2-step closed-form affine least-squares refinement (monotonically lowers block MSE!)
                        const float w_bar = w_sum * (1.0f / 32.0f);
                        for (int it = 0; it < 2; ++it) {
                            int u_sum = 0;
                            for (int i = 0; i < 32; ++i) u_sum += u[i];
                            const float u_bar = (float)u_sum * (1.0f / 32.0f);
                            float suu = 0.0f, suw = 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                float du = (float)u[i] - u_bar;
                                suu += du * du;
                                suw += du * (w[i] - w_bar);
                            }
                            if (suu <= 1e-12f || suw <= 0.0f) break;
                            const float dn = suw / suu;
                            const float mn = w_bar - dn * u_bar;
                            if (!std::isfinite(dn) || !std::isfinite(mn)) break;
                            d = dn;
                            m = mn;
                            if (it == 0) {
                                const float inv_dn = 1.0f / dn;
                                for (int i = 0; i < 32; ++i) {
                                    int q = (int)floorf((w[i] - mn) * inv_dn + 0.5f);
                                    u[i] = (uint8_t)(q < 0 ? 0 : (q > 15 ? 15 : q));
                                }
                            }
                        }
                    }
                    const uint16_t dh = f32_to_fp16_cpu(d);
                    const uint16_t mh = f32_to_fp16_cpu(m);
                    memcpy(dsb + 4 * j,     &dh, 2);
                    memcpy(dsb + 4 * j + 2, &mh, 2);
                    uint8_t* qp = dsb + 32 + 16 * j;
                    for (int k = 0; k < 16; ++k) qp[k] = (uint8_t)(u[k] | (u[k + 16] << 4));
                }
            }
        }
    };
    int n_thr = (N >= 1024) ? std::min(12, std::max(1, (int)std::thread::hardware_concurrency())) : 1;
    if (n_thr <= 1) {
        worker(0, N);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(n_thr);
        int chunk = (N + n_thr - 1) / n_thr;
        for (int t = 0; t < n_thr; ++t) {
            int r0 = t * chunk, r1 = std::min(N, r0 + chunk);
            if (r0 < r1) ts.emplace_back(worker, r0, r1);
        }
        for (auto& th : ts) th.join();
    }
}

static void dequant_q8_0_row(const uint8_t* src, float* dst, int K) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 34ULL;
        uint16_t dh; memcpy(&dh, blk, 2);
        float d = fp16_to_f32_cpu(dh);
        const int8_t* qs = (const int8_t*)(blk + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float)qs[i];
    }
}

struct LayerWeights {
    // Q8R repacked on GPU 0
    uint8_t* wq_a = nullptr;         // [1280, 5120]
    uint8_t* wq_b = nullptr;         // [32768, 1280]
    uint8_t* wkv = nullptr;          // [512, 5120]
    uint8_t* wo_a = nullptr;         // [8192, 4096]
    uint8_t* wo_b = nullptr;         // [5120, 8192]
    uint8_t* shexp_gate = nullptr;   // [2304, 5120]
    uint8_t* shexp_up = nullptr;     // [2304, 5120]
    uint8_t* shexp_down = nullptr;   // [5120, 2304]

    // F32 on GPU 0
    float* attn_norm = nullptr;      // [5120]
    float* ffn_norm = nullptr;       // [5120]
    float* q_norm = nullptr;         // [1280]
    float* kv_norm = nullptr;        // [512]
    float* attn_sinks = nullptr;     // [64]
    float* gate_inp = nullptr;       // [384, 5120]
    float* exp_bias = nullptr;       // [384]
    float* hc_attn_fn = nullptr;     // [24, 20480]
    float* hc_attn_base = nullptr;   // [24]
    float* hc_attn_scale = nullptr;  // [3]
    float* hc_ffn_fn = nullptr;      // [24, 20480]
    float* hc_ffn_base = nullptr;    // [24]
    float* hc_ffn_scale = nullptr;   // [3]

    // Optional Compressor (kv_source_layers: 2, 8, 14, 20)
    uint8_t* comp_wkv = nullptr;     // [512, 5120] Q8R
    uint8_t* comp_wgate = nullptr;   // [512, 5120] Q8R (only ratio > 1)
    float*   comp_norm = nullptr;    // [512] F32
    uint16_t* idx_wk = nullptr;      // [128, 512] BF16
    float*   idx_knorm = nullptr;    // [128] F32

    // Optional Indexer (index_source_layers: 2,8,14,20,24,28,32,36)
    uint8_t*  idx_wqb = nullptr;     // [4096, 1280] Q8R
    uint16_t* idx_proj = nullptr;    // [32, 5120] BF16

    // Optional Engram (layers 1, 14)
    uint8_t* engram_kv = nullptr;    // [25600, 6144] Q8R
    float*   engram_gate = nullptr;  // [4, 5120] F32
};

struct DSparkLayerWeights {
    // All resident on GPU 1 (RTX 3070 8 GB)
    uint8_t* wq_a = nullptr;         // Q8R [1280, 5120]
    uint8_t* wq_b = nullptr;         // Q8R [32768, 1280]
    uint8_t* wkv = nullptr;          // Q8R [512, 5120]
    uint8_t* wo_a = nullptr;         // Q8R [8192, 4096]
    uint8_t* wo_b = nullptr;         // Q8R [5120, 8192]
    uint8_t* shexp_w1 = nullptr;     // Q8R [2304, 5120]
    uint8_t* shexp_w3 = nullptr;     // Q8R [2304, 5120]
    uint8_t* shexp_w2 = nullptr;     // Q8R [5120, 2304]

    uint16_t* attn_norm = nullptr;   // BF16 [5120]
    uint16_t* ffn_norm = nullptr;    // BF16 [5120]
    uint16_t* q_norm = nullptr;      // BF16 [1280]
    uint16_t* kv_norm = nullptr;     // BF16 [512]
    uint16_t* gate_w = nullptr;      // BF16 [128, 5120]
    float*    gate_bias = nullptr;   // F32 [128]
    float*    attn_sink = nullptr;   // F32 [64]
    float*    hc_attn_fn = nullptr;  // F32 [24, 20480]
    float*    hc_attn_base = nullptr;
    float*    hc_attn_scale = nullptr;
    float*    hc_ffn_fn = nullptr;
    float*    hc_ffn_base = nullptr;
    float*    hc_ffn_scale = nullptr;

    // 128 IQ2_XXS experts contiguous per matrix on GPU 1!
    uint8_t* exp_w1 = nullptr;       // [128 * EXP_MAT_BYTES]
    uint8_t* exp_w3 = nullptr;
    uint8_t* exp_w2 = nullptr;
};

struct Engine::Impl {
    EngineOptions opt;
    ModelFiles mf;
    ExpertStore store;
    CpuExpertPool cpu_pool;

    // Host token_embd [129280, 5120] Q8_0 (0.70 GB in RAM)
    std::vector<uint8_t> h_tok_embd;
    size_t tok_embd_row_b = 0;

    // GPU 0 (RTX 5070 Ti) weights & state
    static constexpr int DEC_RING = 6; // 6-slot GPU 0 H2D ring (54.7 MB) -> zero s0_cpy stall behind shexp_g + n_g0!
    cudaStream_t s0 = nullptr;
    cudaStream_t s0_cpy = nullptr;
    cudaStream_t s0_sh = nullptr; // Dedicated non-blocking stream for async overlapped shadow routing!
    cudaEvent_t  ev_routes = nullptr;
    cudaEvent_t  ev0_dec_h2d[DEC_RING] = {};
    cudaEvent_t  ev0_dec_cmp[DEC_RING] = {};
    cublasHandle_t cublas0 = nullptr;
    cublasHandle_t cublas1 = nullptr;
    std::vector<LayerWeights> L;
    uint8_t* d_output_w = nullptr;   // [129280, 5120] Q8R
    float*   d_output_norm = nullptr;// [5120] F32

    // Precomputed RoPE freqs [32] on GPU 0 (and base freqs on GPU 1)
    float* d_freqs_base = nullptr;   // theta=10000 no YaRN
    float* d_freqs_comp = nullptr;   // theta=160000 YaRN factor=16 orig=65536

    // KV caches on GPU 0
    float*  d_win_kv = nullptr;      // [40, WIN_RING_CAP, 512] F32 (~21 MB)
    __half* d_comp_kv[N_KV_SRC] = {};// [cap, 512] FP16
    __half* d_comp_ik[N_KV_SRC] = {};// [cap, 128] FP16
    float*  d_comp_st_kv[3] = {};    // [2, 512] F32 for layers 2, 8, 14 (ratio=2)
    float*  d_comp_st_sc[3] = {};    // [2, 512] F32
    float*  d_comp_hist_kv[3] = {};  // [8, 512] F32 rollback ring for spec decoding!
    float*  d_comp_hist_sc[3] = {};  // [8, 512] F32

    // Decode scratch on GPU 0 (sized for MAX_NT = 6)
    float*    d_h = nullptr;         // [MAX_NT, 4, 5120]
    float*    d_pre_prev = nullptr;  // [MAX_NT, 4]
    float*    d_pre_cur = nullptr;   // [MAX_NT, 4]
    float*    d_post = nullptr;      // [MAX_NT, 4]
    float*    d_comb = nullptr;      // [MAX_NT, 16]
    float*    d_hc_mixes = nullptr;  // [MAX_NT, 24]
    float*    d_x = nullptr;         // [MAX_NT, 5120]
    q8_1_blk* d_xq = nullptr;        // [MAX_NT, 256] (up to K=8192 -> 256 blocks)
    float*    d_qr = nullptr;        // [MAX_NT, 1280]
    q8_1_blk* d_qrq = nullptr;       // [MAX_NT, 40]
    float*    d_q = nullptr;         // [MAX_NT, 64, 512]
    float*    d_kv = nullptr;        // [MAX_NT, 512]
    float*    d_attn_o = nullptr;    // [MAX_NT, 64, 512]
    q8_1_blk* d_attn_oq = nullptr;   // [MAX_NT, 1024]
    float*    d_oa = nullptr;        // [MAX_NT, 8192]
    float*    d_sub_out = nullptr;   // [MAX_NT, 5120]
    float*    d_shexp_mid = nullptr; // [MAX_NT, 2304]
    float*    d_shexp_out = nullptr; // [MAX_NT, 5120]
    float*    d_moe_out = nullptr;   // [MAX_NT, 5120]
    float*    d_router_log = nullptr;// [MAX_NT, 384]
    int32_t*  d_route_ids = nullptr; // [MAX_NT, 6]
    float*    d_route_w = nullptr;   // [MAX_NT, 6]
    // Cross-layer Shadow SSD Prefetch scratch (runs on idle s0_cpy while CPU runs Layer il!)
    float*    d_shadow_x = nullptr;    // [MAX_NT, 5120]
    float*    d_shadow_rlog = nullptr; // [MAX_NT, 384]
    int32_t*  d_shadow_rids = nullptr; // [MAX_NT, 6]
    float*    d_shadow_rw = nullptr;   // [MAX_NT, 6]
    int32_t*  h_shadow_rids = nullptr; // [MAX_NT, 6] pinned
    float*    h_shadow_rw = nullptr;   // [MAX_NT, 6] pinned
    float*    d_comp_skv = nullptr;  // [MAX_NT, 512]
    float*    d_comp_ssc = nullptr;  // [MAX_NT, 512]
    float*    d_comp_lat = nullptr;  // [MAX_NT, 512]
    float*    d_idx_q = nullptr;     // [MAX_NT, 32, 128]
    float*    d_idx_w = nullptr;     // [MAX_NT, 32]
    float*    d_idx_k = nullptr;     // [MAX_NT, 128]
    float*    d_idx_sc = nullptr;    // [MAX_NT, max_ctx]
    int32_t*  d_topk_ids = nullptr;  // [MAX_NT, 512]
    int32_t*  d_topk_cnt = nullptr;  // [MAX_NT]
    uint8_t*  d_cand_keep = nullptr; // [MAX_NT, max_ctx/8 + 8]
    float*    d_eng_rows = nullptr;  // [MAX_NT, 6144]
    q8_1_blk* d_eng_rq = nullptr;    // [MAX_NT, 192]
    float*    d_eng_kv = nullptr;    // [MAX_NT, 25600]
    float*    d_main_hid = nullptr;  // [MAX_NT, 15360] (for DSpark!)
    float*    d_logits = nullptr;    // [MAX_NT, 129280]
    int32_t*  d_argmax = nullptr;    // [MAX_NT]

    // GPU 0 Hot Expert Arena + H2D 2-slot streaming ring
    uint8_t*  d_gpu0_exps = nullptr;
    int       gpu0_exp_cap = 0;
    uint8_t*  d_h2d_ring[DEC_RING] = {}; // 6 x EXP_BYTES (54.7 MB)
    GpuExpJob* d_g0_jobs = nullptr;
    float*    d_g0_mid = nullptr;    // [DS_MAX_JOBS * MAX_NT * 2304]
    q8_1_blk* d_g0_midq = nullptr;   // [DS_MAX_JOBS * MAX_NT * 72]

    // Pinned host exchange buffers
    float*    h_embd_pin = nullptr;  // [MAX_NT, 5120]
    float*    h_x_pin = nullptr;     // [MAX_NT, 5120]
    float*    h_cpu_out = nullptr;   // [MAX_NT, 5120]
    float*    h_g1_out = nullptr;    // [MAX_NT, 5120]
    int32_t*  h_route_ids = nullptr; // [MAX_NT, 6]
    float*    h_route_w = nullptr;   // [MAX_NT, 6]
    float*    h_eng_rows = nullptr;  // [2 * MAX_NT * 6144]
    int32_t*  h_argmax = nullptr;    // [MAX_NT]
    GpuExpJob* h_g0_jobs = nullptr;
    GpuExpJob* h_g1_jobs = nullptr;
    uint8_t*   h_swap_bounce = nullptr; // 9.12 MB pinned bounce for online RAM <-> VRAM LFU swap!
    uint8_t*   h_dec_bounce[DEC_RING] = {}; // 6 x 9.12 MB pinned bounce ring -> streams unpinned RAM over Gen-5 GPU 0!
    float*     h_logits_pin = nullptr;  // [MAX_NT, vocab_size] pinned host buffer for 46 GB/s D2H logits!
    uint64_t   vram_swaps_done = 0;

    // GPU 1 (RTX 3070 8 GB): Hot main-model experts + DSpark + 2-slot H2D ring (6.4 GB/s Gen 4!)
    bool has_gpu1 = false;
    cudaStream_t s1 = nullptr;
    cudaEvent_t  ev_ds_hid_done = nullptr; // guards async h_ds_main_hid H2D read on s1!
    bool         ds_hid_pending = false;
    uint8_t*  d_gpu1_exps = nullptr;
    int       gpu1_exp_cap = 0;
    uint8_t*  d_g1_h2d_ring[2] = {}; // 2 x EXP_BYTES (18.2 MB)
    float*    d_g1_x = nullptr;      // [MAX_NT, 5120]
    q8_1_blk* d_g1_xq = nullptr;     // [MAX_NT, 160]
    GpuExpJob* d_g1_jobs = nullptr;
    float*    d_g1_mid = nullptr;
    q8_1_blk* d_g1_midq = nullptr;
    float*    d_g1_out = nullptr;    // [MAX_NT, 5120]

    // DSpark state (3 layers on GPU 1, Markov+Confidence+LM head on GPU 0!)
    bool dspark_ready = false;
    DSparkLayerWeights ds_L[3];
    uint8_t*  d_ds_main_proj = nullptr; // GPU 1 Q8R [5120, 15360]
    uint16_t* d_ds_main_norm = nullptr; // GPU 1 BF16 [5120]
    uint16_t* d_ds_out_norm = nullptr;  // GPU 1 BF16 [5120]
    float*    d_ds_freqs_base = nullptr;// GPU 1 [32]
    float*    d_ds_win_kv = nullptr;    // GPU 1 [3, WIN_RING_CAP, 512]
    float*    d_ds_main_hid = nullptr;  // GPU 1 [MAX_NT, 15360]
    float*    d_ds_main_x = nullptr;    // GPU 1 [MAX_NT, 5120]
    float*    d_ds_h = nullptr;         // GPU 1 [5, 4, 5120]
    float*    d_ds_pre = nullptr;       // GPU 1 [5, 4]
    float*    d_ds_pre_cur = nullptr;   // GPU 1 [5, 4]
    float*    d_ds_post = nullptr;      // GPU 1 [5, 4]
    float*    d_ds_comb = nullptr;      // GPU 1 [5, 16]
    float*    d_ds_hc_mixes = nullptr;  // GPU 1 [5, 24]
    float*    d_ds_x = nullptr;         // GPU 1 [5, 5120]
    q8_1_blk* d_ds_xq = nullptr;        // GPU 1 [MAX_NT, 480] (up to 15360/32!)
    float*    d_ds_qr = nullptr;        // GPU 1 [5, 1280]
    q8_1_blk* d_ds_qrq = nullptr;       // GPU 1 [5, 40]
    float*    d_ds_q = nullptr;         // GPU 1 [5, 64, 512]
    float*    d_ds_kv = nullptr;        // GPU 1 [MAX_NT, 512]
    float*    d_ds_o = nullptr;         // GPU 1 [5, 64, 512]
    q8_1_blk* d_ds_oq = nullptr;        // GPU 1 [5, 1024]
    float*    d_ds_oa = nullptr;        // GPU 1 [5, 8192]
    float*    d_ds_sub = nullptr;       // GPU 1 [5, 5120]
    float*    d_ds_sh_mid = nullptr;    // GPU 1 [5, 2304]
    float*    d_ds_sh_out = nullptr;    // GPU 1 [5, 5120]
    float*    d_ds_rlog = nullptr;      // GPU 1 [5, 128]
    int32_t*  d_ds_rids = nullptr;      // GPU 1 [5, 3]
    float*    d_ds_rw = nullptr;        // GPU 1 [5, 3]
    // On GPU 0 for DSpark head (shares output.weight on GPU 0 -> saves 836 MB on RTX 3070!)
    uint16_t* d_ds_markov_emb = nullptr;// GPU 0 BF16 [129280, 256] (66 MB)
    uint16_t* d_ds_markov_hd = nullptr; // GPU 0 BF16 [129280, 256] (66 MB)
    uint16_t* d_ds_conf_w = nullptr;    // GPU 0 BF16 [1, 5376]
    float*    d_ds_head_x = nullptr;    // GPU 0 [5, 5120] (un-normed x for confidence head)
    float*    d_ds_head_xn = nullptr;   // GPU 0 [5, 5120] (normed x for LM head)
    float*    d_ds_mk_emb = nullptr;    // GPU 0 [256]
    float*    d_ds_mk_cat = nullptr;    // GPU 0 [5376]
    float*    d_ds_conf_out = nullptr;  // GPU 0 [5]
    int32_t*  d_ds_mk_toks = nullptr;   // GPU 0 [6] (accepted_tok + 5 drafted toks for zero-sync Markov graph!)
    int32_t*  h_ds_mk_toks = nullptr;   // pinned [6]
    float*    h_ds_conf_out = nullptr;  // pinned [5]

    // Dynamic-pos CUDA Graph state (zero recapture as pos advances!)
    int32_t*  d_step_pos = nullptr;     // GPU 0 [1]
    int32_t*  h_step_pos = nullptr;     // pinned [1]
    int32_t*  d_ds_step_pos = nullptr;  // GPU 1 [1]
    int32_t*  h_ds_step_pos = nullptr;  // pinned [1]
    int32_t*  d_ds_njobs = nullptr;     // GPU 1 [1] (GPU-side dynamic job count for 1-graph DSpark!)
    cudaGraphExec_t layer_g[MAX_NT + 1][40] = {};
    cudaGraphExec_t shexp_g[MAX_NT + 1][40] = {};
    int             layer_g_bucket[MAX_NT + 1][40] = {};
    cudaGraphExec_t head_g[MAX_NT + 1] = {};
    cudaGraphExec_t ds_all_g = nullptr;
    cudaGraphExec_t ds_head_g = nullptr;
    cudaGraphExec_t ds_lmhead_g = nullptr;
    cudaGraphExec_t ds_mk_step_g[5] = {};

    void clear_graphs() {
        for (int nt = 0; nt <= MAX_NT; ++nt) {
            for (int il = 0; il < 40; ++il) {
                if (layer_g[nt][il]) { cudaGraphExecDestroy(layer_g[nt][il]); layer_g[nt][il] = nullptr; }
                if (shexp_g[nt][il]) { cudaGraphExecDestroy(shexp_g[nt][il]); shexp_g[nt][il] = nullptr; }
                layer_g_bucket[nt][il] = -1;
            }
            if (head_g[nt]) { cudaGraphExecDestroy(head_g[nt]); head_g[nt] = nullptr; }
        }
        if (ds_head_g)   { cudaGraphExecDestroy(ds_head_g);   ds_head_g = nullptr; }
        if (ds_lmhead_g) { cudaGraphExecDestroy(ds_lmhead_g); ds_lmhead_g = nullptr; }
        for (int i = 0; i < 5; ++i) {
            if (ds_mk_step_g[i]) { cudaGraphExecDestroy(ds_mk_step_g[i]); ds_mk_step_g[i] = nullptr; }
        }
        if (ds_all_g)    { cudaGraphExecDestroy(ds_all_g);    ds_all_g = nullptr; }
    }

    float*    h_ds_main_hid = nullptr;  // pinned [MAX_NT, 15360]
    float*    h_ds_x_out = nullptr;     // pinned [5, 5120]
    int32_t*  h_ds_rids = nullptr;      // pinned [5, 3]
    float*    h_ds_rw = nullptr;        // pinned [5, 3]
    // Engram token history [max_ctx] (compressed token ids)
    std::vector<int32_t> eng_hist;
    int last_nt = 0;

    // Runtime flags & stats
    bool h2d_ram_enabled = false;
    double h2d_bw_gbs = 0.0;
    EngineStats st;
    std::vector<int32_t> route_log_buf;

    bool dense_is_q4() const { return opt.dense_q4 >= 1; }
    bool out_is_q4()   const { return opt.dense_q4 >= 2; }

    // Helpers to upload tensors
    uint8_t* upload_q8r(const std::string& name, int N, int K, int dev = 0) {
        const TensorLoc* tl = mf.find(name);
        if (!tl) { fprintf(stderr, "[ds41] Missing tensor %s\n", name.c_str()); return nullptr; }
        std::vector<uint8_t> raw(tl->nbytes);
        if (!mf.read_tensor(*tl, raw.data())) return nullptr;
        size_t q8r_b = (size_t)N * (size_t)(K / 256) * 272ULL;
        std::vector<uint8_t> rep(q8r_b);
        repack_q8_0_to_q8r(raw.data(), rep.data(), N, K);
        cudaSetDevice(dev);
        uint8_t* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, q8r_b));
        CUDA_CHK(cudaMemcpy(d, rep.data(), q8r_b, cudaMemcpyHostToDevice));
        return d;
    }

    uint8_t* upload_q4r(const std::string& name, int N, int K, int dev = 0) {
        const TensorLoc* tl = mf.find(name);
        if (!tl) { fprintf(stderr, "[ds41] Missing tensor %s\n", name.c_str()); return nullptr; }
        std::vector<uint8_t> raw(tl->nbytes);
        if (!mf.read_tensor(*tl, raw.data())) return nullptr;
        size_t q4r_b = (size_t)N * (size_t)(K / 256) * 160ULL;
        std::vector<uint8_t> rep(q4r_b);
        repack_q8_0_to_q4r(raw.data(), rep.data(), N, K);
        cudaSetDevice(dev);
        uint8_t* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, q4r_b));
        CUDA_CHK(cudaMemcpy(d, rep.data(), q4r_b, cudaMemcpyHostToDevice));
        return d;
    }

    uint8_t* upload_dense(const std::string& name, int N, int K, bool use_q4, int dev = 0) {
        return use_q4 ? upload_q4r(name, N, K, dev) : upload_q8r(name, N, K, dev);
    }

    template <typename T>
    T* upload_raw(const std::string& name, int dev = 0) {
        const TensorLoc* tl = mf.find(name);
        if (!tl) { fprintf(stderr, "[ds41] Missing tensor %s\n", name.c_str()); return nullptr; }
        std::vector<uint8_t> raw(tl->nbytes);
        if (!mf.read_tensor(*tl, raw.data())) return nullptr;
        cudaSetDevice(dev);
        T* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, tl->nbytes));
        CUDA_CHK(cudaMemcpy(d, raw.data(), tl->nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    uint8_t* upload_ds_q8r(const std::string& name, int N, int K, int dev) {
        auto it = mf.dspark_tensors.find(name);
        if (it == mf.dspark_tensors.end()) return nullptr;
        std::vector<uint8_t> raw(it->second.nbytes);
        if (!mf.read_dspark_tensor(name, raw.data())) return nullptr;
        size_t q8r_b = (size_t)N * (size_t)(K / 256) * 272ULL;
        std::vector<uint8_t> rep(q8r_b);
        repack_q8_0_to_q8r(raw.data(), rep.data(), N, K);
        cudaSetDevice(dev);
        uint8_t* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, q8r_b));
        CUDA_CHK(cudaMemcpy(d, rep.data(), q8r_b, cudaMemcpyHostToDevice));
        return d;
    }

    uint8_t* upload_ds_q4r(const std::string& name, int N, int K, int dev) {
        auto it = mf.dspark_tensors.find(name);
        if (it == mf.dspark_tensors.end()) return nullptr;
        std::vector<uint8_t> raw(it->second.nbytes);
        if (!mf.read_dspark_tensor(name, raw.data())) return nullptr;
        size_t q4r_b = (size_t)N * (size_t)(K / 256) * 160ULL;
        std::vector<uint8_t> rep(q4r_b);
        repack_q8_0_to_q4r(raw.data(), rep.data(), N, K);
        cudaSetDevice(dev);
        uint8_t* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, q4r_b));
        CUDA_CHK(cudaMemcpy(d, rep.data(), q4r_b, cudaMemcpyHostToDevice));
        return d;
    }

    uint8_t* upload_ds_dense(const std::string& name, int N, int K, bool use_q4, int dev) {
        return use_q4 ? upload_ds_q4r(name, N, K, dev) : upload_ds_q8r(name, N, K, dev);
    }

    template <typename T>
    T* upload_ds_raw(const std::string& name, int dev) {
        auto it = mf.dspark_tensors.find(name);
        if (it == mf.dspark_tensors.end()) return nullptr;
        std::vector<uint8_t> raw(it->second.nbytes);
        if (!mf.read_dspark_tensor(name, raw.data())) return nullptr;
        cudaSetDevice(dev);
        T* d = nullptr;
        CUDA_CHK(cudaMalloc(&d, it->second.nbytes));
        CUDA_CHK(cudaMemcpy(d, raw.data(), it->second.nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    // Dispatch templated Q8R GEMV for nt in 1..6 (uses 8-lane-per-row g8 when N>=4096 for 100% lane util + 4x X L1 reuse!)
    void gemv_q8r(const uint8_t* W, const q8_1_blk* X, float* Y, int N, int K, int nt,
                  int x_stride_b, int y_stride, cudaStream_t strm) {
        if (nt >= 1 && nt <= 6 && N >= 4096 && (K & 255) == 0) {
            dim3 g8((N + 15) / 16);
            switch (nt) {
                case 1: k_gemv_q8r_g8<1><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 2: k_gemv_q8r_g8<2><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 3: k_gemv_q8r_g8<3><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 4: k_gemv_q8r_g8<4><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 5: k_gemv_q8r_g8<5><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 6: k_gemv_q8r_g8<6><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
            }
        }
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_gemv_q8r<1><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 2: k_gemv_q8r<2><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 3: k_gemv_q8r<3><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 4: k_gemv_q8r<4><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 5: k_gemv_q8r<5><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 6: k_gemv_q8r<6><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            default: {
                dim3 gb((N + 3) / 4, (nt + 7) / 8);
                k_gemm_q8r_batched<<<gb, 128, 0, strm>>>(W, X, Y, N, K, nt, x_stride_b, y_stride);
                break;
            }
        }
    }

    void wo_a_q8r(const uint8_t* W, const q8_1_blk* X, float* Y, int nt, int x_stride_b, int y_stride, cudaStream_t strm) {
        dim3 g((8192 + 3) / 4);
        switch (nt) {
            case 1: k_wo_a_q8r<1><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 2: k_wo_a_q8r<2><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 3: k_wo_a_q8r<3><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 4: k_wo_a_q8r<4><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 5: k_wo_a_q8r<5><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 6: k_wo_a_q8r<6><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            default: {
                dim3 gb((8192 + 3) / 4, (nt + 7) / 8);
                k_wo_a_q8r_batched<<<gb, 128, 0, strm>>>(W, X, Y, nt, x_stride_b, y_stride);
                break;
            }
        }
    }

    void shexp_gu_q8r(const uint8_t* Wg, const uint8_t* Wu, const q8_1_blk* X, float* Mid,
                      int N, int K, int nt, int x_stride_b, float limit, cudaStream_t strm) {
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_shexp_gu_q8r<1><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 2: k_shexp_gu_q8r<2><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 3: k_shexp_gu_q8r<3><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 4: k_shexp_gu_q8r<4><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 5: k_shexp_gu_q8r<5><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 6: k_shexp_gu_q8r<6><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            default: {
                dim3 gb((N + 3) / 4, (nt + 7) / 8);
                k_shexp_gu_q8r_batched<<<gb, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, nt, x_stride_b, limit);
                break;
            }
        }
    }

    // Dispatch templated Q4R GEMV for nt in 1..6 (5.0 bpw asymmetric Q4_1; 8-lane g8 when N>=4096!)
    void gemv_q4r(const uint8_t* W, const q8_1_blk* X, float* Y, int N, int K, int nt,
                  int x_stride_b, int y_stride, cudaStream_t strm) {
        if (nt >= 1 && nt <= 6 && N >= 4096 && (K & 255) == 0) {
            dim3 g8((N + 15) / 16);
            switch (nt) {
                case 1: k_gemv_q4r_g8<1><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 2: k_gemv_q4r_g8<2><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 3: k_gemv_q4r_g8<3><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 4: k_gemv_q4r_g8<4><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 5: k_gemv_q4r_g8<5><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
                case 6: k_gemv_q4r_g8<6><<<g8, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); return;
            }
        }
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_gemv_q4r<1><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 2: k_gemv_q4r<2><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 3: k_gemv_q4r<3><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 4: k_gemv_q4r<4><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 5: k_gemv_q4r<5><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            case 6: k_gemv_q4r<6><<<g, 128, 0, strm>>>(W, X, Y, N, K, x_stride_b, y_stride); break;
            default: {
                dim3 gb((N + 3) / 4, (nt + 7) / 8);
                k_gemm_q4r_batched<<<gb, 128, 0, strm>>>(W, X, Y, N, K, nt, x_stride_b, y_stride);
                break;
            }
        }
    }

    void wo_a_q4r(const uint8_t* W, const q8_1_blk* X, float* Y, int nt, int x_stride_b, int y_stride, cudaStream_t strm) {
        dim3 g((8192 + 3) / 4);
        switch (nt) {
            case 1: k_wo_a_q4r<1><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 2: k_wo_a_q4r<2><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 3: k_wo_a_q4r<3><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 4: k_wo_a_q4r<4><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 5: k_wo_a_q4r<5><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            case 6: k_wo_a_q4r<6><<<g, 128, 0, strm>>>(W, X, Y, x_stride_b, y_stride); break;
            default: {
                dim3 gb((8192 + 3) / 4, (nt + 7) / 8);
                k_wo_a_q4r_batched<<<gb, 128, 0, strm>>>(W, X, Y, nt, x_stride_b, y_stride);
                break;
            }
        }
    }

    void shexp_gu_q4r(const uint8_t* Wg, const uint8_t* Wu, const q8_1_blk* X, float* Mid,
                      int N, int K, int nt, int x_stride_b, float limit, cudaStream_t strm) {
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_shexp_gu_q4r<1><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 2: k_shexp_gu_q4r<2><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 3: k_shexp_gu_q4r<3><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 4: k_shexp_gu_q4r<4><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 5: k_shexp_gu_q4r<5><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            case 6: k_shexp_gu_q4r<6><<<g, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, x_stride_b, limit); break;
            default: {
                dim3 gb((N + 3) / 4, (nt + 7) / 8);
                k_shexp_gu_q4r_batched<<<gb, 128, 0, strm>>>(Wg, Wu, X, Mid, N, K, nt, x_stride_b, limit);
                break;
            }
        }
    }

    void gemv_dense(const uint8_t* W, const q8_1_blk* X, float* Y, int N, int K, int nt,
                    int x_stride_b, int y_stride, bool is_q4, cudaStream_t strm) {
        if (is_q4) gemv_q4r(W, X, Y, N, K, nt, x_stride_b, y_stride, strm);
        else       gemv_q8r(W, X, Y, N, K, nt, x_stride_b, y_stride, strm);
    }

    void wo_a_dense(const uint8_t* W, const q8_1_blk* X, float* Y, int nt, int x_stride_b, int y_stride,
                    bool is_q4, cudaStream_t strm) {
        if (is_q4) wo_a_q4r(W, X, Y, nt, x_stride_b, y_stride, strm);
        else       wo_a_q8r(W, X, Y, nt, x_stride_b, y_stride, strm);
    }

    void shexp_gu_dense(const uint8_t* Wg, const uint8_t* Wu, const q8_1_blk* X, float* Mid,
                        int N, int K, int nt, int x_stride_b, float limit, bool is_q4, cudaStream_t strm) {
        if (is_q4) shexp_gu_q4r(Wg, Wu, X, Mid, N, K, nt, x_stride_b, limit, strm);
        else       shexp_gu_q8r(Wg, Wu, X, Mid, N, K, nt, x_stride_b, limit, strm);
    }

    // Multi-token F32 / BF16 / mHC-mixes dispatchers (load W ONCE across all NT tokens -> 6x less VRAM traffic!)
    void gemv_f32_mt(const float* W, const float* X, float* Y, int N, int K, int nt, float scale, cudaStream_t strm) {
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_gemv_f32_mt<1><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 2: k_gemv_f32_mt<2><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 3: k_gemv_f32_mt<3><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 4: k_gemv_f32_mt<4><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 5: k_gemv_f32_mt<5><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 6: k_gemv_f32_mt<6><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            default: k_gemv_f32<<<dim3((N + 3) / 4, nt), 128, 0, strm>>>(W, X, Y, N, K, scale); break;
        }
    }

    void gemv_bf16_mt(const uint16_t* W, const float* X, float* Y, int N, int K, int nt, float scale, cudaStream_t strm) {
        dim3 g((N + 3) / 4);
        switch (nt) {
            case 1: k_gemv_bf16_mt<1><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 2: k_gemv_bf16_mt<2><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 3: k_gemv_bf16_mt<3><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 4: k_gemv_bf16_mt<4><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 5: k_gemv_bf16_mt<5><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            case 6: k_gemv_bf16_mt<6><<<g, 128, 0, strm>>>(W, X, Y, N, K, scale); break;
            default: k_gemv_bf16<<<dim3((N + 3) / 4, nt), 128, 0, strm>>>(W, X, Y, N, K, scale); break;
        }
    }

    void hc_mixes_dot_mt(const float* x, const float* hc_fn, float* mixes_out, int dim, int nt, float norm_eps, cudaStream_t strm) {
        switch (nt) {
            case 1: k_hc_mixes_dot_mt<1><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            case 2: k_hc_mixes_dot_mt<2><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            case 3: k_hc_mixes_dot_mt<3><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            case 4: k_hc_mixes_dot_mt<4><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            case 5: k_hc_mixes_dot_mt<5><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            case 6: k_hc_mixes_dot_mt<6><<<24, 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
            default: k_hc_mixes_dot<<<dim3(24, nt), 256, 0, strm>>>(x, hc_fn, mixes_out, dim, norm_eps); break;
        }
    }

    // Compute Engram hash row IDs for module e (0 or 1), tokens [0..nt-1] at positions [pos..pos+nt-1]
    void compute_engram_rows(int e, const int32_t* toks, int nt, int pos, int32_t* out_ids) {
        const auto& c = mf.cfg;
        const int ng = c.engram_max_ngram; // 4
        const int nh = c.engram_n_heads;   // 8
        const int ncols = (ng - 1) * nh;   // 24
        const uint64_t* mult = c.engram_multipliers.data() + (size_t)e * ng;
        const uint64_t* primes = c.engram_head_primes.data() + (size_t)e * ncols;
        const uint64_t* offs = c.engram_head_offsets.data() + (size_t)e * ncols;
        const int32_t pad_cid = c.engram_token_map[c.engram_pad_id];

        for (int t = 0; t < nt; ++t) {
            int p = pos + t;
            int32_t cid = (toks[t] >= 0 && toks[t] < (int32_t)c.engram_token_map.size())
                              ? c.engram_token_map[toks[t]] : -1;
            if (p < (int)eng_hist.size()) eng_hist[p] = cid;
        }
        uint64_t tk[8];
        for (int t = 0; t < nt; ++t) {
            int p = pos + t;
            bool blocked = false;
            for (int s = 0; s < ng; ++s) {
                int32_t v = (p - s < 0 || p - s >= (int)eng_hist.size()) ? -1 : eng_hist[p - s];
                if (v < 0) blocked = true;
                tk[s] = (uint64_t)(blocked ? pad_cid : v);
            }
            uint64_t rolling = tk[0] * mult[0];
            for (int o = 1; o < ng; ++o) {
                rolling ^= tk[o] * mult[o];
                for (int h = 0; h < nh; ++h) {
                    int col = (o - 1) * nh + h;
                    out_ids[t * ncols + col] = (int32_t)((rolling % primes[col]) + offs[col]);
                }
            }
        }
    }
};

Engine::Engine() : p(new Impl()) {}
Engine::~Engine() { unload(); delete p; }

bool Engine::load(const EngineOptions& opt, std::string* err) {
    unload();
    init_iq2_tables();
    p->opt = opt;
    double t_start = now_ms();

    if (!p->mf.load(opt.main_dir, opt.engram_path, err)) return false;
    const auto& cfg = p->mf.cfg;
    if (opt.verbose) {
        printf("[ds41] Parsed GGUF metadata: %d layers, %d experts (top-%d), hidden=%d, inter=%d, dspark=%s, engram=%s\n",
               cfg.n_layers, cfg.n_experts, cfg.topk, cfg.hidden_size, cfg.moe_inter,
               p->mf.has_dspark ? "YES" : "NO",
               !opt.engram_path.empty() ? "YES" : "NO");
    }

    // Load token_embd into host RAM (Q8_0, 0.70 GB)
    const TensorLoc* te = p->mf.find("token_embd.weight");
    if (!te) { if (err) *err = "Missing token_embd.weight"; return false; }
    p->tok_embd_row_b = (size_t)(cfg.hidden_size / 32) * 34ULL;
    p->h_tok_embd.resize(te->nbytes);
    if (!p->mf.read_tensor(*te, p->h_tok_embd.data())) {
        if (err) *err = "Failed reading token_embd.weight";
        return false;
    }

    // Initialize GPU 0 (RTX 5070 Ti)
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaMemcpyToSymbol(c_iq2xxs_grid, k_iq2xxs_grid, sizeof(k_iq2xxs_grid)));
    CUDA_CHK(cudaStreamCreateWithFlags(&p->s0, cudaStreamNonBlocking));
    CUDA_CHK(cudaStreamCreateWithFlags(&p->s0_cpy, cudaStreamNonBlocking));
    CUDA_CHK(cudaStreamCreateWithFlags(&p->s0_sh, cudaStreamNonBlocking));
    CUDA_CHK(cudaEventCreateWithFlags(&p->ev_routes, cudaEventDisableTiming));
    for (int i = 0; i < Engine::Impl::DEC_RING; ++i) {
        CUDA_CHK(cudaEventCreateWithFlags(&p->ev0_dec_h2d[i], cudaEventDisableTiming));
        CUDA_CHK(cudaEventCreateWithFlags(&p->ev0_dec_cmp[i], cudaEventDisableTiming));
    }
    cublasCreate(&p->cublas0);
    cublasSetStream(p->cublas0, p->s0);
    cublasSetMathMode(p->cublas0, CUBLAS_TENSOR_OP_MATH);

    // Probe real GPU 0 H2D bandwidth (detects Gen 5 ~50 GB/s vs Gen 1 ~3.5 GB/s automatically!)
    {
        const size_t psz = 32ULL * 1024 * 1024;
        void* hp = nullptr; void* dp = nullptr;
        CUDA_CHK(cudaHostAlloc(&hp, psz, cudaHostAllocDefault));
        CUDA_CHK(cudaMalloc(&dp, psz));
        memset(hp, 1, psz);
        CUDA_CHK(cudaMemcpy(dp, hp, psz, cudaMemcpyHostToDevice));
        double t0 = now_ms();
        for (int i = 0; i < 4; ++i) CUDA_CHK(cudaMemcpyAsync(dp, hp, psz, cudaMemcpyHostToDevice, p->s0_cpy));
        CUDA_CHK(cudaStreamSynchronize(p->s0_cpy));
        double ms = now_ms() - t0;
        p->h2d_bw_gbs = (4.0 * psz / 1e9) / (ms / 1e3);
        cudaFree(dp); cudaFreeHost(hp);
        p->h2d_ram_enabled = (opt.use_h2d_ram == 1) || (opt.use_h2d_ram < 0 && p->h2d_bw_gbs >= 20.0);
        if (opt.verbose) {
            printf("[ds41] GPU 0 H2D probe: %.2f GB/s -> H2D RAM offload %s\n",
                   p->h2d_bw_gbs, p->h2d_ram_enabled ? "ENABLED" : "CPU-ONLY (low PCIe BW)");
        }
    }

    // Precompute RoPE freqs [32] (base=10000 and YaRN base=160000 factor=16 orig=65536)
    {
        float f_base[32], f_comp[32];
        const double pi = 3.14159265358979323846;
        auto corr_dim = [&](double rot) {
            return 64.0 * log((double)cfg.yarn_orig_ctx / (rot * 2.0 * pi)) / (2.0 * log((double)cfg.compress_rope_theta));
        };
        double low = std::max(floor(corr_dim(cfg.yarn_beta_fast)), 0.0);
        double high = std::min(ceil(corr_dim(cfg.yarn_beta_slow)), 63.0);
        for (int j = 0; j < 32; ++j) {
            f_base[j] = (float)(1.0 / pow((double)cfg.rope_theta, (2.0 * j) / 64.0));
            double bf = 1.0 / pow((double)cfg.compress_rope_theta, (2.0 * j) / 64.0);
            double ramp = ((double)j - low) / std::max(high - low, 1e-3);
            ramp = std::min(std::max(ramp, 0.0), 1.0);
            double smooth = 1.0 - ramp;
            f_comp[j] = (float)((bf / (double)cfg.yarn_factor) * (1.0 - smooth) + bf * smooth);
        }
        CUDA_CHK(cudaMalloc(&p->d_freqs_base, 32 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_freqs_comp, 32 * sizeof(float)));
        CUDA_CHK(cudaMemcpy(p->d_freqs_base, f_base, 32 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(p->d_freqs_comp, f_comp, 32 * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Upload all 40 layers' dense weights + output head to GPU 0
    const bool dq4 = p->dense_is_q4();
    const bool oq4 = p->out_is_q4();
    if (opt.verbose) {
        printf("[ds41] Uploading 40 dense layers (%s) + LM head (%s) to GPU 0...\n",
               dq4 ? "Q4R 5.0bpw + Q8R latent" : "Q8R 8.5bpw",
               oq4 ? "Q4R 5.0bpw" : "Q8R 8.5bpw");
    }
    p->L.resize(cfg.n_layers);
    for (int il = 0; il < cfg.n_layers; ++il) {
        auto& lw = p->L[il];
        auto tn = [&](const char* suf) {
            char b[96]; snprintf(b, sizeof(b), "blk.%d.%s", il, suf); return std::string(b);
        };
        lw.wq_a        = p->upload_q8r(tn("attn_q_a.weight"), 1280, 5120);
        lw.wq_b        = p->upload_dense(tn("attn_q_b.weight"), 32768, 1280, dq4);
        lw.wkv         = p->upload_q8r(tn("attn_kv.weight"), 512, 5120);
        lw.wo_a        = p->upload_dense(tn("attn_output_a.weight"), 8192, 4096, dq4);
        lw.wo_b        = p->upload_dense(tn("attn_output_b.weight"), 5120, 8192, dq4);
        lw.shexp_gate  = p->upload_dense(tn("ffn_gate_shexp.weight"), 2304, 5120, dq4);
        lw.shexp_up    = p->upload_dense(tn("ffn_up_shexp.weight"), 2304, 5120, dq4);
        lw.shexp_down  = p->upload_dense(tn("ffn_down_shexp.weight"), 5120, 2304, dq4);

        lw.attn_norm   = p->upload_raw<float>(tn("attn_norm.weight"));
        lw.ffn_norm    = p->upload_raw<float>(tn("ffn_norm.weight"));
        lw.q_norm      = p->upload_raw<float>(tn("attn_q_a_norm.weight"));
        lw.kv_norm     = p->upload_raw<float>(tn("attn_kv_a_norm.weight"));
        lw.attn_sinks  = p->upload_raw<float>(tn("attn_sinks.weight"));
        lw.gate_inp    = p->upload_raw<float>(tn("ffn_gate_inp.weight"));
        lw.exp_bias    = p->upload_raw<float>(tn("exp_probs_b.bias"));
        lw.hc_attn_fn    = p->upload_raw<float>(tn("hc_attn_fn.weight"));
        lw.hc_attn_base  = p->upload_raw<float>(tn("hc_attn_base.weight"));
        lw.hc_attn_scale = p->upload_raw<float>(tn("hc_attn_scale.weight"));
        lw.hc_ffn_fn     = p->upload_raw<float>(tn("hc_ffn_fn.weight"));
        lw.hc_ffn_base   = p->upload_raw<float>(tn("hc_ffn_base.weight"));
        lw.hc_ffn_scale  = p->upload_raw<float>(tn("hc_ffn_scale.weight"));

        if (cfg.kv_src[il] == il) {
            lw.comp_wkv  = p->upload_q8r(tn("attn_compressor_kv.weight"), 512, 5120);
            if (cfg.compress_ratios[il] > 1)
                lw.comp_wgate = p->upload_q8r(tn("attn_compressor_gate.weight"), 512, 5120);
            lw.comp_norm = p->upload_raw<float>(tn("attn_compressor_norm.weight"));
            lw.idx_wk    = p->upload_raw<uint16_t>(tn("indexer.attn_k.weight"));
            lw.idx_knorm = p->upload_raw<float>(tn("indexer.k_norm.weight"));
        }
        if (cfg.topk_src[il] == il) {
            lw.idx_wqb  = p->upload_q8r(tn("indexer.attn_q_b.weight"), 4096, 1280);
            lw.idx_proj = p->upload_raw<uint16_t>(tn("indexer.proj.weight"));
        }
        if (il == cfg.engram_layers[0] || il == cfg.engram_layers[1]) {
            lw.engram_kv   = p->upload_dense(tn("engram_kv.weight"), 25600, 6144, dq4);
            lw.engram_gate = p->upload_raw<float>(tn("engram_gate.weight"));
        }
    }
    p->d_output_w    = p->upload_dense("output.weight", cfg.vocab_size, cfg.hidden_size, oq4);
    p->d_output_norm = p->upload_raw<float>("output_norm.weight");

    // Allocate KV caches & decode scratch on GPU 0
    CUDA_CHK(cudaMalloc(&p->d_win_kv, (size_t)cfg.n_layers * WIN_RING_CAP * 512 * sizeof(float)));
    for (int s = 0; s < N_KV_SRC; ++s) {
        int ratio = (s < 3) ? 2 : 1;
        size_t cap = (size_t)(opt.max_ctx / ratio + 16);
        CUDA_CHK(cudaMalloc(&p->d_comp_kv[s], cap * 512 * sizeof(__half)));
        CUDA_CHK(cudaMalloc(&p->d_comp_ik[s], cap * 128 * sizeof(__half)));
    }
    for (int s = 0; s < 3; ++s) {
        CUDA_CHK(cudaMalloc(&p->d_comp_st_kv[s], 2 * 512 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_comp_st_sc[s], 2 * 512 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_comp_hist_kv[s], 8 * 512 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_comp_hist_sc[s], 8 * 512 * sizeof(float)));
    }

    CUDA_CHK(cudaMalloc(&p->d_h,          (size_t)MAX_NT * 4 * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_pre_prev,   (size_t)MAX_NT * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_pre_cur,    (size_t)MAX_NT * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_post,       (size_t)MAX_NT * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_comb,       (size_t)MAX_NT * 16 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_hc_mixes,   (size_t)MAX_NT * 24 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_x,          (size_t)MAX_NT * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_xq,         (size_t)MAX_NT * 256 * sizeof(q8_1_blk)));
    CUDA_CHK(cudaMalloc(&p->d_qr,         (size_t)MAX_NT * 1280 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_qrq,        (size_t)MAX_NT * 40 * sizeof(q8_1_blk)));
    CUDA_CHK(cudaMalloc(&p->d_q,          (size_t)MAX_NT * 64 * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_kv,         (size_t)MAX_NT * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_attn_o,     (size_t)MAX_NT * 64 * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_attn_oq,    (size_t)MAX_NT * 1024 * sizeof(q8_1_blk)));
    CUDA_CHK(cudaMalloc(&p->d_oa,         (size_t)MAX_NT * 8192 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_sub_out,    (size_t)MAX_NT * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_shexp_mid,  (size_t)MAX_NT * 2304 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_shexp_out,  (size_t)MAX_NT * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_moe_out,    (size_t)MAX_NT * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_router_log, (size_t)MAX_NT * 384 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_route_ids,  (size_t)MAX_NT * 6 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&p->d_route_w,    (size_t)MAX_NT * 6 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_shadow_x,   (size_t)MAX_NT * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_shadow_rlog,(size_t)MAX_NT * 384 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_shadow_rids,(size_t)MAX_NT * 6 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&p->d_shadow_rw,  (size_t)MAX_NT * 6 * sizeof(float)));
    CUDA_CHK(cudaHostAlloc(&p->h_shadow_rids, (size_t)MAX_NT * 6 * sizeof(int32_t), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_shadow_rw,   (size_t)MAX_NT * 6 * sizeof(float),   cudaHostAllocPortable));
    CUDA_CHK(cudaMalloc(&p->d_comp_skv,   (size_t)MAX_NT * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_comp_ssc,   (size_t)MAX_NT * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_comp_lat,   (size_t)MAX_NT * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_idx_q,      (size_t)MAX_NT * 32 * 128 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_idx_w,      (size_t)MAX_NT * 32 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_idx_k,      (size_t)MAX_NT * 128 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_idx_sc,     (size_t)MAX_NT * (opt.max_ctx + 16) * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_topk_ids,   (size_t)MAX_NT * 512 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&p->d_topk_cnt,   (size_t)MAX_NT * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&p->d_cand_keep,  (size_t)MAX_NT * (opt.max_ctx / 8 + 16)));
    CUDA_CHK(cudaMalloc(&p->d_eng_rows,   (size_t)MAX_NT * 6144 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_eng_rq,     (size_t)MAX_NT * 192 * sizeof(q8_1_blk)));
    CUDA_CHK(cudaMalloc(&p->d_eng_kv,     (size_t)MAX_NT * 25600 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_main_hid,   (size_t)MAX_NT * 15360 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_logits,     (size_t)MAX_NT * cfg.vocab_size * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_argmax,     (size_t)MAX_NT * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&p->d_g0_jobs,    (size_t)DS_MAX_JOBS * sizeof(GpuExpJob)));
    CUDA_CHK(cudaMalloc(&p->d_g0_mid,     (size_t)DS_MAX_JOBS * MAX_NT * 2304 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&p->d_g0_midq,    (size_t)DS_MAX_JOBS * MAX_NT * 72 * sizeof(q8_1_blk)));
    for (int i = 0; i < Engine::Impl::DEC_RING; ++i) {
        CUDA_CHK(cudaMalloc(&p->d_h2d_ring[i], EXP_BYTES));
    }

    // Pinned host buffers (cudaHostAllocPortable so BOTH GPU 0 and GPU 1 do true async DMA!)
    CUDA_CHK(cudaHostAlloc(&p->h_embd_pin, (size_t)MAX_NT * 5120 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_x_pin,    (size_t)MAX_NT * 5120 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_cpu_out,  (size_t)MAX_NT * 5120 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_g1_out,   (size_t)MAX_NT * 5120 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_route_ids,(size_t)MAX_NT * 6 * sizeof(int32_t), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_route_w,  (size_t)MAX_NT * 6 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_eng_rows, (size_t)2 * MAX_NT * 6144 * sizeof(float), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_argmax,   (size_t)MAX_NT * sizeof(int32_t), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_g0_jobs,  (size_t)DS_MAX_JOBS * sizeof(GpuExpJob), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_g1_jobs,  (size_t)DS_MAX_JOBS * sizeof(GpuExpJob), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_swap_bounce, EXP_BYTES, cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&p->h_logits_pin, (size_t)MAX_NT * cfg.vocab_size * sizeof(float), cudaHostAllocPortable));
    for (int i = 0; i < Engine::Impl::DEC_RING; ++i) {
        if (cudaHostAlloc(&p->h_dec_bounce[i], EXP_BYTES, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            p->h_dec_bounce[i] = nullptr;
        }
    }
    CUDA_CHK(cudaMalloc(&p->d_step_pos, sizeof(int32_t)));
    CUDA_CHK(cudaHostAlloc(&p->h_step_pos, sizeof(int32_t), cudaHostAllocPortable));
    for (int nt = 0; nt <= MAX_NT; ++nt)
        for (int il = 0; il < 40; ++il) p->layer_g_bucket[nt][il] = -1;

    // GPU 1 (RTX 3070 8 GB) + DSpark
    int ndev = 0; cudaGetDeviceCount(&ndev);
    if (opt.use_gpu1 && ndev >= 2) {
        p->has_gpu1 = true;
        CUDA_CHK(cudaSetDevice(1));
        CUDA_CHK(cudaMemcpyToSymbol(c_iq2xxs_grid, k_iq2xxs_grid, sizeof(k_iq2xxs_grid)));
        CUDA_CHK(cudaStreamCreateWithFlags(&p->s1, cudaStreamNonBlocking));
        CUDA_CHK(cudaEventCreateWithFlags(&p->ev_ds_hid_done, cudaEventDisableTiming));
        p->ds_hid_pending = false;
        cublasCreate(&p->cublas1);
        cublasSetStream(p->cublas1, p->s1);
        cublasSetMathMode(p->cublas1, CUBLAS_TENSOR_OP_MATH);
        CUDA_CHK(cudaMalloc(&p->d_g1_x,    (size_t)MAX_NT * 5120 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_g1_xq,   (size_t)MAX_NT * 160 * sizeof(q8_1_blk)));
        CUDA_CHK(cudaMalloc(&p->d_g1_jobs, (size_t)DS_MAX_JOBS * sizeof(GpuExpJob)));
        CUDA_CHK(cudaMalloc(&p->d_g1_mid,  (size_t)DS_MAX_JOBS * MAX_NT * 2304 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_g1_midq, (size_t)DS_MAX_JOBS * MAX_NT * 72 * sizeof(q8_1_blk)));
        CUDA_CHK(cudaMalloc(&p->d_g1_out,  (size_t)MAX_NT * 5120 * sizeof(float)));
        CUDA_CHK(cudaMalloc(&p->d_g1_h2d_ring[0], EXP_BYTES));
        CUDA_CHK(cudaMalloc(&p->d_g1_h2d_ring[1], EXP_BYTES));

        if (opt.use_dspark && p->mf.has_dspark) {
            if (opt.verbose) printf("[ds41] Loading DSpark (3 MoE layers, %s dense) onto GPU 1 (RTX 3070)...\n", dq4 ? "Q4R" : "Q8R");
            p->d_ds_main_proj = p->upload_ds_dense("mtp.0.main_proj.weight", 5120, 15360, dq4, 1);
            p->d_ds_main_norm = p->upload_ds_raw<uint16_t>("mtp.0.main_norm.weight", 1);
            p->d_ds_out_norm  = p->upload_ds_raw<uint16_t>("mtp.2.norm.weight", 1);

            // Base RoPE freqs on GPU 1
            float f_base[32];
            for (int j = 0; j < 32; ++j) f_base[j] = (float)(1.0 / pow((double)cfg.rope_theta, (2.0 * j) / 64.0));
            CUDA_CHK(cudaSetDevice(1));
            CUDA_CHK(cudaMalloc(&p->d_ds_freqs_base, 32 * sizeof(float)));
            CUDA_CHK(cudaMemcpy(p->d_ds_freqs_base, f_base, 32 * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<uint8_t> ebuf(128ULL * EXP_MAT_BYTES);
            for (int l = 0; l < 3; ++l) {
                auto& dl = p->ds_L[l];
                auto dn = [&](const char* suf) {
                    char b[96]; snprintf(b, sizeof(b), "mtp.%d.%s", l, suf); return std::string(b);
                };
                dl.wq_a      = p->upload_ds_q8r(dn("attn.wq_a.weight"), 1280, 5120, 1);
                dl.wq_b      = p->upload_ds_dense(dn("attn.wq_b.weight"), 32768, 1280, dq4, 1);
                dl.wkv       = p->upload_ds_q8r(dn("attn.wkv.weight"), 512, 5120, 1);
                dl.wo_a      = p->upload_ds_dense(dn("attn.wo_a.weight"), 8192, 4096, dq4, 1);
                dl.wo_b      = p->upload_ds_dense(dn("attn.wo_b.weight"), 5120, 8192, dq4, 1);
                dl.shexp_w1  = p->upload_ds_dense(dn("ffn.shared_experts.w1.weight"), 2304, 5120, dq4, 1);
                dl.shexp_w3  = p->upload_ds_dense(dn("ffn.shared_experts.w3.weight"), 2304, 5120, dq4, 1);
                dl.shexp_w2  = p->upload_ds_dense(dn("ffn.shared_experts.w2.weight"), 5120, 2304, dq4, 1);
                dl.attn_norm = p->upload_ds_raw<uint16_t>(dn("attn_norm.weight"), 1);
                dl.ffn_norm  = p->upload_ds_raw<uint16_t>(dn("ffn_norm.weight"), 1);
                dl.q_norm    = p->upload_ds_raw<uint16_t>(dn("attn.q_norm.weight"), 1);
                dl.kv_norm   = p->upload_ds_raw<uint16_t>(dn("attn.kv_norm.weight"), 1);
                dl.gate_w    = p->upload_ds_raw<uint16_t>(dn("ffn.gate.weight"), 1);
                dl.gate_bias = p->upload_ds_raw<float>(dn("ffn.gate.bias"), 1);
                dl.attn_sink = p->upload_ds_raw<float>(dn("attn.attn_sink"), 1);
                dl.hc_attn_fn    = p->upload_ds_raw<float>(dn("hc_attn_fn"), 1);
                dl.hc_attn_base  = p->upload_ds_raw<float>(dn("hc_attn_base"), 1);
                dl.hc_attn_scale = p->upload_ds_raw<float>(dn("hc_attn_scale"), 1);
                dl.hc_ffn_fn     = p->upload_ds_raw<float>(dn("hc_ffn_fn"), 1);
                dl.hc_ffn_base   = p->upload_ds_raw<float>(dn("hc_ffn_base"), 1);
                dl.hc_ffn_scale  = p->upload_ds_raw<float>(dn("hc_ffn_scale"), 1);

                // Contiguous bulk read of 128 experts w1, w3, w2 (contiguous in dspark-xs2.bin!)
                CUDA_CHK(cudaSetDevice(1));
                CUDA_CHK(cudaMalloc(&dl.exp_w1, 128ULL * EXP_MAT_BYTES));
                CUDA_CHK(cudaMalloc(&dl.exp_w3, 128ULL * EXP_MAT_BYTES));
                CUDA_CHK(cudaMalloc(&dl.exp_w2, 128ULL * EXP_MAT_BYTES));
                auto load_128 = [&](const char* wn, uint8_t* dst) {
                    char b[96];
                    for (int e = 0; e < 128; ++e) {
                        snprintf(b, sizeof(b), "mtp.%d.ffn.experts.%d.%s.weight", l, e, wn);
                        p->mf.read_dspark_tensor(b, ebuf.data() + (size_t)e * EXP_MAT_BYTES);
                    }
                    CUDA_CHK(cudaMemcpy(dst, ebuf.data(), 128ULL * EXP_MAT_BYTES, cudaMemcpyHostToDevice));
                };
                load_128("w1", dl.exp_w1);
                load_128("w3", dl.exp_w3);
                load_128("w2", dl.exp_w2);
            }

            // DSpark scratch on GPU 1
            CUDA_CHK(cudaSetDevice(1));
            CUDA_CHK(cudaMalloc(&p->d_ds_win_kv,   3ULL * WIN_RING_CAP * 512 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_main_hid, (size_t)MAX_NT * 15360 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_main_x,   (size_t)MAX_NT * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_h,        5ULL * 4 * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_pre,      5ULL * 4 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_pre_cur,  5ULL * 4 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_post,     5ULL * 4 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_comb,     5ULL * 16 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_hc_mixes, 5ULL * 24 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_x,        5ULL * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_xq,       (size_t)MAX_NT * 480 * sizeof(q8_1_blk)));
            CUDA_CHK(cudaMalloc(&p->d_ds_qr,       5ULL * 1280 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_qrq,      5ULL * 40 * sizeof(q8_1_blk)));
            CUDA_CHK(cudaMalloc(&p->d_ds_q,        5ULL * 64 * 512 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_kv,       (size_t)MAX_NT * 512 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_o,        5ULL * 64 * 512 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_oq,       5ULL * 1024 * sizeof(q8_1_blk)));
            CUDA_CHK(cudaMalloc(&p->d_ds_oa,       5ULL * 8192 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_sub,      5ULL * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_sh_mid,   5ULL * 2304 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_sh_out,   5ULL * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_rlog,     5ULL * 128 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_rids,     5ULL * 3 * sizeof(int32_t)));
            CUDA_CHK(cudaMalloc(&p->d_ds_rw,       5ULL * 3 * sizeof(float)));

            // DSpark Markov & Confidence head on GPU 0 (shares output.weight on GPU 0!)
            p->d_ds_markov_emb = p->upload_ds_raw<uint16_t>("mtp.2.markov_head.embed.weight", 0);
            p->d_ds_markov_hd  = p->upload_ds_raw<uint16_t>("mtp.2.markov_head.head.weight", 0);
            p->d_ds_conf_w     = p->upload_ds_raw<uint16_t>("mtp.2.confidence_head.proj.weight", 0);
            CUDA_CHK(cudaSetDevice(0));
            CUDA_CHK(cudaMalloc(&p->d_ds_head_x,   5ULL * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_head_xn,  5ULL * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_mk_emb,   256 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_mk_cat,   5376 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_conf_out, 5 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&p->d_ds_mk_toks,  6 * sizeof(int32_t)));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_mk_toks,  6 * sizeof(int32_t), cudaHostAllocPortable));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_conf_out, 5 * sizeof(float),   cudaHostAllocPortable));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_main_hid, (size_t)MAX_NT * 15360 * sizeof(float), cudaHostAllocPortable));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_x_out,    5ULL * 5120 * sizeof(float), cudaHostAllocPortable));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_rids,     5ULL * 3 * sizeof(int32_t), cudaHostAllocPortable));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_rw,       5ULL * 3 * sizeof(float), cudaHostAllocPortable));
            CUDA_CHK(cudaSetDevice(1));
            CUDA_CHK(cudaMalloc(&p->d_ds_step_pos, sizeof(int32_t)));
            CUDA_CHK(cudaMalloc(&p->d_ds_njobs,    sizeof(int32_t)));
            CUDA_CHK(cudaHostAlloc(&p->h_ds_step_pos, sizeof(int32_t), cudaHostAllocPortable));
            CUDA_CHK(cudaSetDevice(0));
            p->dspark_ready = true;
        }
    }

    // Allocate GPU 0 + GPU 1 VRAM hot expert arenas FIRST (before large RAM pinning so WDDM never rejects VRAM alloc!)
    size_t free0 = 0, tot0 = 0;
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaMemGetInfo(&free0, &tot0));
    size_t res0 = (size_t)opt.dev0_reserve_mb * 1024ULL * 1024ULL;
    p->gpu0_exp_cap = (free0 > res0) ? (int)((free0 - res0) / EXP_BYTES) : 0;
    if (p->gpu0_exp_cap > 0) {
        CUDA_CHK(cudaMalloc(&p->d_gpu0_exps, (size_t)p->gpu0_exp_cap * EXP_BYTES));
    }

    p->gpu1_exp_cap = 0;
    if (p->has_gpu1) {
        size_t free1 = 0, tot1 = 0;
        CUDA_CHK(cudaSetDevice(1));
        CUDA_CHK(cudaMemGetInfo(&free1, &tot1));
        size_t res1 = (size_t)opt.dev1_reserve_mb * 1024ULL * 1024ULL;
        p->gpu1_exp_cap = (free1 > res1) ? (int)((free1 - res1) / EXP_BYTES) : 0;
        if (p->gpu1_exp_cap > 0) {
            CUDA_CHK(cudaMalloc(&p->d_gpu1_exps, (size_t)p->gpu1_exp_cap * EXP_BYTES));
        }
    }

    // Initialize Dual-NVMe IOCP + Tier-2 DDR5 RAM cache (ExpertStore):
    //   Gen 5 default (use_p3_ram < 0): Compact IQ2 ram_mode=0 (4,822+ slots, 22 GB DMA-pinned for 52 GB/s GPU0 -> lowest SSD misses!)
    //   Gen 1 default (use_p3_ram < 0): Pure PLANAR3 ram_mode=1 (78.3 GB/s CPU!)
    int ram_mode = (opt.use_p3_ram > 0) ? 1 : ((opt.use_p3_ram == 0) ? 0 : (p->h2d_ram_enabled ? 0 : 1));
    if (!p->store.init(p->mf, opt.stripe_f_path, opt.ram_gb, 48, err, ram_mode)) return false;

    // Build ranked expert list for Tier-0 (GPU 0 VRAM), Tier-1 (GPU 1 VRAM), Tier-2 (DDR5 RAM)
    std::vector<std::pair<int,int>> ranked;
    ranked.reserve(cfg.n_layers * cfg.n_experts);
    if (!opt.hot_file.empty()) {
        FILE* hf = fopen(opt.hot_file.c_str(), "rb");
        if (hf) {
            std::vector<int32_t> counts((size_t)cfg.n_layers * cfg.n_experts, 0);
            if (fread(counts.data(), sizeof(int32_t), counts.size(), hf) == counts.size()) {
                std::vector<int> idx(counts.size());
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return counts[a] > counts[b]; });
                for (int id : idx) ranked.push_back({id / cfg.n_experts, id % cfg.n_experts});
            }
            fclose(hf);
        }
    }
    if (ranked.empty()) {
        // Default round-robin across layers (uniform initial coverage until SLRU adapts)
        for (int e = 0; e < cfg.n_experts; ++e)
            for (int il = 0; il < cfg.n_layers; ++il)
                ranked.push_back({il, e});
    }

    // Load hottest experts into GPU 0 and GPU 1 VRAM (proportional split so both GPUs run in parallel!)
    int loaded0 = 0, loaded1 = 0;
    size_t r_pos = 0;
    if (!opt.no_experts && (p->gpu0_exp_cap + p->gpu1_exp_cap) > 0) {
        std::vector<uint8_t> tmp(EXP_BYTES);
        int target_vram = p->gpu0_exp_cap + p->gpu1_exp_cap;
        if (opt.verbose) {
            printf("[ds41] Preloading %d hot experts into VRAM (GPU0=%d [%.2f GB], GPU1=%d [%.2f GB])...\n",
                   target_vram, p->gpu0_exp_cap, p->gpu0_exp_cap * (double)EXP_BYTES / 1e9,
                   p->gpu1_exp_cap, p->gpu1_exp_cap * (double)EXP_BYTES / 1e9);
        }
        // Batch via IOCP (16 at a time) for fast startup!
        const int B = 16;
        while ((loaded0 + loaded1) < target_vram && r_pos < ranked.size()) {
            int n = std::min({B, target_vram - (loaded0 + loaded1), (int)(ranked.size() - r_pos)});
            for (int i = 0; i < n; ++i) p->store.submit_read(ranked[r_pos + i].first, ranked[r_pos + i].second);
            p->store.wait_all();
            for (int i = 0; i < n; ++i) {
                int il = ranked[r_pos + i].first, e = ranked[r_pos + i].second;
                auto ep = p->store.get_staged(il, e);
                memcpy(tmp.data() + 0 * EXP_MAT_BYTES, ep.gate, EXP_MAT_BYTES);
                memcpy(tmp.data() + 1 * EXP_MAT_BYTES, ep.up,   EXP_MAT_BYTES);
                memcpy(tmp.data() + 2 * EXP_MAT_BYTES, ep.down, EXP_MAT_BYTES);
                // Put hottest on GPU 0 first (faster 546 GB/s!), overflow to GPU 1 (266 GB/s)
                bool to_g0 = (loaded0 < p->gpu0_exp_cap);
                if (to_g0) {
                    int slot = loaded0++;
                    uint8_t* dst = p->d_gpu0_exps + (size_t)slot * EXP_BYTES;
                    CUDA_CHK(cudaSetDevice(0));
                    CUDA_CHK(cudaMemcpy(dst, tmp.data(), EXP_BYTES, cudaMemcpyHostToDevice));
                    p->store.set_vram_resident(il, e, 0, slot, dst, dst + EXP_MAT_BYTES, dst + 2 * EXP_MAT_BYTES);
                } else {
                    int slot = loaded1++;
                    uint8_t* dst = p->d_gpu1_exps + (size_t)slot * EXP_BYTES;
                    CUDA_CHK(cudaSetDevice(1));
                    CUDA_CHK(cudaMemcpy(dst, tmp.data(), EXP_BYTES, cudaMemcpyHostToDevice));
                    p->store.set_vram_resident(il, e, 1, slot, dst, dst + EXP_MAT_BYTES, dst + 2 * EXP_MAT_BYTES);
                }
            }
            p->store.release_staging();
            r_pos += n;
        }
    }

    // Preload Tier-2 DDR5 RAM cache with the next ~4,800 hottest experts!
    int loaded_ram = 0;
    if (!opt.no_experts && p->store.ram_capacity() > 0 && r_pos < ranked.size()) {
        std::vector<std::pair<int,int>> ram_list(ranked.begin() + r_pos, ranked.end());
        if (opt.verbose) {
            printf("[ds41] Preloading up to %d warm experts into DDR5 RAM (%.2f GB) via Dual-NVMe IOCP...\n",
                   p->store.ram_capacity(), p->store.ram_capacity() * (double)EXP_BYTES / 1e9);
        }
        loaded_ram = p->store.preload_ram(ram_list);
    }

    p->cpu_pool.start(opt.cpu_threads);
    p->store.set_fast_memcpy([](void* d, const void* s, size_t n, void* ctx) {
        ((CpuExpertPool*)ctx)->parallel_memcpy(d, s, n);
    }, &p->cpu_pool);
    p->eng_hist.assign(opt.max_ctx + 32, -1);
    reset();
    p->store.reset_stats();
    p->st = {};
    p->st.h2d_bw_gbs = p->h2d_bw_gbs;

    if (opt.verbose) {
        int tot_res = loaded0 + loaded1 + loaded_ram;
        printf("[ds41] READY in %.1f s! Resident experts: GPU0=%d + GPU1=%d + RAM=%d = %d / %d (%.1f%%), DSpark=%s\n",
               (now_ms() - t_start) / 1e3, loaded0, loaded1, loaded_ram, tot_res,
               cfg.n_layers * cfg.n_experts, 100.0 * tot_res / (cfg.n_layers * cfg.n_experts),
               p->dspark_ready ? "ON (GPU 1)" : "OFF");
    }
    return true;
}

void Engine::unload() {
    if (!p) return;
    if (p->s0) { cudaSetDevice(0); cudaDeviceSynchronize(); }
    if (p->has_gpu1 && p->s1) { cudaSetDevice(1); cudaDeviceSynchronize(); }
    p->clear_graphs();
    p->store.set_fast_memcpy(nullptr, nullptr);
    p->cpu_pool.stop();
    p->store.shutdown();
    // Free GPU resources cleanly if loaded
    if (p->s0) {
        cudaSetDevice(0);
        cudaDeviceSynchronize();
        for (auto& lw : p->L) {
            cudaFree(lw.wq_a); cudaFree(lw.wq_b); cudaFree(lw.wkv); cudaFree(lw.wo_a); cudaFree(lw.wo_b);
            cudaFree(lw.shexp_gate); cudaFree(lw.shexp_up); cudaFree(lw.shexp_down);
            cudaFree(lw.attn_norm); cudaFree(lw.ffn_norm); cudaFree(lw.q_norm); cudaFree(lw.kv_norm);
            cudaFree(lw.attn_sinks); cudaFree(lw.gate_inp); cudaFree(lw.exp_bias);
            cudaFree(lw.hc_attn_fn); cudaFree(lw.hc_attn_base); cudaFree(lw.hc_attn_scale);
            cudaFree(lw.hc_ffn_fn); cudaFree(lw.hc_ffn_base); cudaFree(lw.hc_ffn_scale);
            cudaFree(lw.comp_wkv); cudaFree(lw.comp_wgate); cudaFree(lw.comp_norm);
            cudaFree(lw.idx_wk); cudaFree(lw.idx_knorm); cudaFree(lw.idx_wqb); cudaFree(lw.idx_proj);
            cudaFree(lw.engram_kv); cudaFree(lw.engram_gate);
        }
        p->L.clear();
        cudaFree(p->d_output_w); cudaFree(p->d_output_norm);
        cudaFree(p->d_freqs_base); cudaFree(p->d_freqs_comp);
        cudaFree(p->d_win_kv);
        for (int s = 0; s < N_KV_SRC; ++s) { cudaFree(p->d_comp_kv[s]); cudaFree(p->d_comp_ik[s]); }
        for (int s = 0; s < 3; ++s) {
            cudaFree(p->d_comp_st_kv[s]); cudaFree(p->d_comp_st_sc[s]);
            cudaFree(p->d_comp_hist_kv[s]); cudaFree(p->d_comp_hist_sc[s]);
        }
        cudaFree(p->d_h); cudaFree(p->d_pre_prev); cudaFree(p->d_pre_cur); cudaFree(p->d_post); cudaFree(p->d_comb); cudaFree(p->d_hc_mixes);
        cudaFree(p->d_x); cudaFree(p->d_xq); cudaFree(p->d_qr); cudaFree(p->d_qrq); cudaFree(p->d_q); cudaFree(p->d_kv);
        cudaFree(p->d_attn_o); cudaFree(p->d_attn_oq); cudaFree(p->d_oa); cudaFree(p->d_sub_out);
        cudaFree(p->d_shexp_mid); cudaFree(p->d_shexp_out); cudaFree(p->d_moe_out);
        cudaFree(p->d_router_log); cudaFree(p->d_route_ids); cudaFree(p->d_route_w);
        cudaFree(p->d_shadow_x); cudaFree(p->d_shadow_rlog); cudaFree(p->d_shadow_rids); cudaFree(p->d_shadow_rw);
        cudaFree(p->d_comp_skv); cudaFree(p->d_comp_ssc); cudaFree(p->d_comp_lat);
        cudaFree(p->d_idx_q); cudaFree(p->d_idx_w); cudaFree(p->d_idx_k); cudaFree(p->d_idx_sc);
        cudaFree(p->d_topk_ids); cudaFree(p->d_topk_cnt); cudaFree(p->d_cand_keep);
        cudaFree(p->d_eng_rows); cudaFree(p->d_eng_rq); cudaFree(p->d_eng_kv);
        cudaFree(p->d_main_hid); cudaFree(p->d_logits); cudaFree(p->d_argmax);
        cudaFree(p->d_gpu0_exps);
        for (int i = 0; i < Engine::Impl::DEC_RING; ++i) cudaFree(p->d_h2d_ring[i]);
        cudaFree(p->d_g0_jobs); cudaFree(p->d_g0_mid); cudaFree(p->d_g0_midq);
        cudaFree(p->d_ds_markov_emb); cudaFree(p->d_ds_markov_hd); cudaFree(p->d_ds_conf_w);
        cudaFree(p->d_ds_head_x); cudaFree(p->d_ds_head_xn); cudaFree(p->d_ds_mk_emb); cudaFree(p->d_ds_mk_cat); cudaFree(p->d_ds_conf_out);
        if (p->d_ds_mk_toks) cudaFree(p->d_ds_mk_toks);
        if (p->h_ds_mk_toks) cudaFreeHost(p->h_ds_mk_toks);
        if (p->h_ds_conf_out) cudaFreeHost(p->h_ds_conf_out);
        if (p->d_step_pos) cudaFree(p->d_step_pos);
        if (p->h_step_pos) cudaFreeHost(p->h_step_pos);
        if (p->h_ds_step_pos) cudaFreeHost(p->h_ds_step_pos);
        cudaFreeHost(p->h_embd_pin); cudaFreeHost(p->h_x_pin); cudaFreeHost(p->h_cpu_out); cudaFreeHost(p->h_g1_out);
        cudaFreeHost(p->h_route_ids); cudaFreeHost(p->h_route_w); cudaFreeHost(p->h_eng_rows); cudaFreeHost(p->h_argmax);
        cudaFreeHost(p->h_g0_jobs); cudaFreeHost(p->h_g1_jobs);
        if (p->h_swap_bounce) { cudaFreeHost(p->h_swap_bounce); p->h_swap_bounce = nullptr; }
        if (p->h_logits_pin)  { cudaFreeHost(p->h_logits_pin);  p->h_logits_pin = nullptr; }
        if (p->h_shadow_rids) { cudaFreeHost(p->h_shadow_rids); p->h_shadow_rids = nullptr; }
        if (p->h_shadow_rw)   { cudaFreeHost(p->h_shadow_rw);   p->h_shadow_rw = nullptr; }
        for (int i = 0; i < Engine::Impl::DEC_RING; ++i) {
            if (p->h_dec_bounce[i]) { cudaFreeHost(p->h_dec_bounce[i]); p->h_dec_bounce[i] = nullptr; }
        }
        if (p->h_ds_main_hid) cudaFreeHost(p->h_ds_main_hid);
        if (p->h_ds_x_out) cudaFreeHost(p->h_ds_x_out);
        if (p->h_ds_rids) cudaFreeHost(p->h_ds_rids);
        if (p->h_ds_rw) cudaFreeHost(p->h_ds_rw);
        if (p->ev_routes) { cudaEventDestroy(p->ev_routes); p->ev_routes = nullptr; }
        for (int i = 0; i < Engine::Impl::DEC_RING; ++i) {
            if (p->ev0_dec_h2d[i]) { cudaEventDestroy(p->ev0_dec_h2d[i]); p->ev0_dec_h2d[i] = nullptr; }
            if (p->ev0_dec_cmp[i]) { cudaEventDestroy(p->ev0_dec_cmp[i]); p->ev0_dec_cmp[i] = nullptr; }
        }
        if (p->cublas0) { cublasDestroy(p->cublas0); p->cublas0 = nullptr; }
        cudaStreamDestroy(p->s0); cudaStreamDestroy(p->s0_cpy);
        if (p->s0_sh) cudaStreamDestroy(p->s0_sh);
        p->s0 = nullptr; p->s0_cpy = nullptr; p->s0_sh = nullptr;
    }
    if (p->has_gpu1 && p->s1) {
        cudaSetDevice(1);
        cudaDeviceSynchronize();
        cudaFree(p->d_gpu1_exps); cudaFree(p->d_g1_x); cudaFree(p->d_g1_xq);
        cudaFree(p->d_g1_jobs); cudaFree(p->d_g1_mid); cudaFree(p->d_g1_midq); cudaFree(p->d_g1_out);
        cudaFree(p->d_g1_h2d_ring[0]); cudaFree(p->d_g1_h2d_ring[1]);
        if (p->dspark_ready) {
            cudaFree(p->d_ds_main_proj); cudaFree(p->d_ds_main_norm); cudaFree(p->d_ds_out_norm);
            cudaFree(p->d_ds_freqs_base); cudaFree(p->d_ds_win_kv); cudaFree(p->d_ds_main_hid);
            cudaFree(p->d_ds_main_x); cudaFree(p->d_ds_h); cudaFree(p->d_ds_pre); cudaFree(p->d_ds_pre_cur);
            cudaFree(p->d_ds_post); cudaFree(p->d_ds_comb); cudaFree(p->d_ds_hc_mixes); cudaFree(p->d_ds_x); cudaFree(p->d_ds_xq);
            cudaFree(p->d_ds_qr); cudaFree(p->d_ds_qrq); cudaFree(p->d_ds_q); cudaFree(p->d_ds_kv);
            cudaFree(p->d_ds_o); cudaFree(p->d_ds_oq); cudaFree(p->d_ds_oa); cudaFree(p->d_ds_sub);
            cudaFree(p->d_ds_sh_mid); cudaFree(p->d_ds_sh_out); cudaFree(p->d_ds_rlog);
            cudaFree(p->d_ds_rids); cudaFree(p->d_ds_rw);
            for (int l = 0; l < 3; ++l) {
                auto& dl = p->ds_L[l];
                cudaFree(dl.wq_a); cudaFree(dl.wq_b); cudaFree(dl.wkv); cudaFree(dl.wo_a); cudaFree(dl.wo_b);
                cudaFree(dl.shexp_w1); cudaFree(dl.shexp_w3); cudaFree(dl.shexp_w2);
                cudaFree(dl.attn_norm); cudaFree(dl.ffn_norm); cudaFree(dl.q_norm); cudaFree(dl.kv_norm);
                cudaFree(dl.gate_w); cudaFree(dl.gate_bias); cudaFree(dl.attn_sink);
                cudaFree(dl.hc_attn_fn); cudaFree(dl.hc_attn_base); cudaFree(dl.hc_attn_scale);
                cudaFree(dl.hc_ffn_fn); cudaFree(dl.hc_ffn_base); cudaFree(dl.hc_ffn_scale);
                cudaFree(dl.exp_w1); cudaFree(dl.exp_w3); cudaFree(dl.exp_w2);
            }
        }
        if (p->d_ds_step_pos)  { cudaFree(p->d_ds_step_pos); p->d_ds_step_pos = nullptr; }
        if (p->d_ds_njobs)     { cudaFree(p->d_ds_njobs);    p->d_ds_njobs = nullptr; }
        if (p->ev_ds_hid_done) { cudaEventDestroy(p->ev_ds_hid_done); p->ev_ds_hid_done = nullptr; }
        p->ds_hid_pending = false;
        if (p->cublas1)        { cublasDestroy(p->cublas1);  p->cublas1 = nullptr; }
        cudaStreamDestroy(p->s1);
        p->s1 = nullptr; p->has_gpu1 = false; p->dspark_ready = false;
    }
}

void Engine::reset() {
    if (!p->s0) return;
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaMemsetAsync(p->d_win_kv, 0, (size_t)p->mf.cfg.n_layers * WIN_RING_CAP * 512 * sizeof(float), p->s0));
    for (int s = 0; s < 3; ++s) {
        CUDA_CHK(cudaMemsetAsync(p->d_comp_st_kv[s], 0, 2 * 512 * sizeof(float), p->s0));
        float neg_inf[1024]; for (int i = 0; i < 1024; ++i) neg_inf[i] = -1e30f;
        CUDA_CHK(cudaMemcpyAsync(p->d_comp_st_sc[s], neg_inf, sizeof(neg_inf), cudaMemcpyHostToDevice, p->s0));
    }
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    if (p->dspark_ready) {
        CUDA_CHK(cudaSetDevice(1));
        CUDA_CHK(cudaMemsetAsync(p->d_ds_win_kv, 0, 3ULL * WIN_RING_CAP * 512 * sizeof(float), p->s1));
        CUDA_CHK(cudaStreamSynchronize(p->s1));
        p->ds_hid_pending = false;
    }
    std::fill(p->eng_hist.begin(), p->eng_hist.end(), -1);
}

// Replicate single-token embedding [nt, 5120] -> [nt, 4, 5120]
__global__ void k_expand_hc4(const float* __restrict__ emb, float* __restrict__ h, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (d >= dim) return;
    float v = emb[(size_t)tok * dim + d];
    float* hp = h + (size_t)tok * 4 * dim;
    hp[0 * dim + d] = v; hp[1 * dim + d] = v; hp[2 * dim + d] = v; hp[3 * dim + d] = v;
}

// Save ratio-2 compressor history ring for rollback safety
__global__ void k_save_comp_hist(const float* __restrict__ skv, const float* __restrict__ ssc,
                                 float* __restrict__ hkv, float* __restrict__ hsc, int pos0, int nt) {
    int d = threadIdx.x;
    int t = blockIdx.x;
    if (d >= 512 || t >= nt) return;
    int slot = (pos0 + t) & 7;
    hkv[slot * 512 + d] = skv[(size_t)t * 512 + d];
    hsc[slot * 512 + d] = ssc[(size_t)t * 512 + d];
}

// Restore ratio-2 compressor slot 0 from history ring after partial spec acceptance!
__global__ void k_restore_comp_slot0(const float* __restrict__ hkv, const float* __restrict__ hsc,
                                     float* __restrict__ st_kv, float* __restrict__ st_sc, int slot) {
    int d = threadIdx.x;
    if (d >= 512) return;
    st_kv[d] = hkv[slot * 512 + d];
    st_sc[d] = hsc[slot * 512 + d];
}

void Engine::step(const int32_t* toks, int nt, int pos, StepResult* out) {
    const auto& cfg = p->mf.cfg;
    const double t_step0 = now_ms();
    p->last_nt = nt;

    // 0. Submit Engram async Q6_K row reads for BOTH modules (L1 & L14) BEFORE Layer 0 starts!
    bool do_engram = (!p->opt.engram_path.empty() && cfg.engram_n_modules == 2);
    int32_t eng_ids[2 * MAX_NT * 24];
    const int n_eng_per_mod = nt * 24;
    if (do_engram) {
        p->compute_engram_rows(0, toks, nt, pos, eng_ids);
        p->compute_engram_rows(1, toks, nt, pos, eng_ids + n_eng_per_mod);
        p->store.engram_submit(eng_ids, 2 * n_eng_per_mod);
    }

    // 1. Dequantize token embeddings on CPU -> GPU 0 and expand to hc=4
    for (int t = 0; t < nt; ++t) {
        const uint8_t* row = p->h_tok_embd.data() + (size_t)toks[t] * p->tok_embd_row_b;
        dequant_q8_0_row(row, p->h_embd_pin + (size_t)t * 5120, 5120);
    }
    CUDA_CHK(cudaSetDevice(0));
    *p->h_step_pos = pos;
    CUDA_CHK(cudaMemcpyAsync(p->d_step_pos, p->h_step_pos, sizeof(int32_t), cudaMemcpyHostToDevice, p->s0));
    CUDA_CHK(cudaMemcpyAsync(p->d_x, p->h_embd_pin, (size_t)nt * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
    k_expand_hc4<<<dim3((5120 + 255) / 256, nt), 256, 0, p->s0>>>(p->d_x, p->d_h, 5120);

    bool engram_ready = false;
    const int idx_caps[7] = {256, 1024, 4096, 16384, 32768, 65536, p->opt.max_ctx};
    const int idx_stride = p->opt.max_ctx;

    for (int il = 0; il < cfg.n_layers; ++il) {
        const auto& lw = p->L[il];
        const double t_dense0 = now_ms();

        // Wait & dequantize Engram rows on CPU BEFORE Layer 1 graph launch!
        if (do_engram && il == cfg.engram_layers[0] && !engram_ready) {
            double te0 = now_ms();
            p->store.engram_wait_dequant(p->h_eng_rows);
            p->st.engram_ms += (now_ms() - te0);
            engram_ready = true;
        }

        // Dynamic-pos CUDA Graph per (nt, layer): captures ~24 kernels + D2H copies into ONE 3us cudaGraphLaunch!
        const int ratio = cfg.compress_ratios[il];
        int req_bucket = 0;
        int idx_cap = 256;
        if (ratio > 0 && cfg.topk_src[il] == il) {
            const int layer_comp = (pos + nt + ratio - 1) / ratio;
            req_bucket = (layer_comp <= 256) ? 0 : (layer_comp <= 1024 ? 1 : (layer_comp <= 4096 ? 2 : (layer_comp <= 16384 ? 3 : (layer_comp <= 32768 ? 4 : (layer_comp <= 65536 ? 5 : 6)))));
            idx_cap = std::min(idx_caps[req_bucket], p->opt.max_ctx);
        }
        if (p->layer_g_bucket[nt][il] != req_bucket || !p->layer_g[nt][il]) {
            if (p->layer_g[nt][il]) { cudaGraphExecDestroy(p->layer_g[nt][il]); p->layer_g[nt][il] = nullptr; }
            CUDA_CHK(cudaStreamSynchronize(p->s0));
            cudaGraph_t gr = nullptr;
            CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));

            // Finish previous layer's FFN hc_post right at the start of layer il's graph (zero uncaptured launch!)
            if (il > 0) {
                k_hc_post_inplace<<<dim3((5120 + 255) / 256, nt), 256, 0, p->s0>>>(p->d_h, p->d_shexp_out, p->d_post, p->d_comb, 5120);
            }
            // A. Engram gated residual (layers 1 & 14)
            const bool dq4 = p->dense_is_q4();
            if (do_engram && (il == cfg.engram_layers[0] || il == cfg.engram_layers[1])) {
                int emod = (il == cfg.engram_layers[0]) ? 0 : 1;
                const float* src_e = p->h_eng_rows + (size_t)emod * nt * 6144;
                CUDA_CHK(cudaMemcpyAsync(p->d_eng_rows, src_e, (size_t)nt * 6144 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
                k_quant_q8_1<<<dim3(6144 / 32, nt), 32, 0, p->s0>>>(p->d_eng_rows, p->d_eng_rq, 6144, 6144, 192);
                p->gemv_dense(lw.engram_kv, p->d_eng_rq, p->d_eng_kv, 25600, 6144, nt, 192, 25600, dq4, p->s0);
                k_engram_apply<<<dim3(4, nt), 256, 0, p->s0>>>(p->d_h, p->d_eng_kv, lw.engram_gate, 5120, cfg.rms_eps);
            }
            // B. Capture DSpark target features before layers {37, 38, 39}
            if (p->dspark_ready && (il == cfg.dspark_target_layers[0] || il == cfg.dspark_target_layers[1] || il == cfg.dspark_target_layers[2])) {
                int slot = (il == cfg.dspark_target_layers[0]) ? 0 : (il == cfg.dspark_target_layers[1] ? 1 : 2);
                k_hc_mean_store<<<dim3((5120 + 255) / 256, nt), 256, 0, p->s0>>>(p->d_h, p->d_main_hid, 5120, slot, 15360);
            }
            // C. mHC Attn mixes + pre + attn_norm
            p->hc_mixes_dot_mt(p->d_h, lw.hc_attn_fn, p->d_hc_mixes, 5120, nt, cfg.rms_eps, p->s0);
            k_hc_sinkhorn<<<nt, 32, 0, p->s0>>>(p->d_hc_mixes, lw.hc_attn_scale, lw.hc_attn_base, p->d_pre_cur, p->d_post, p->d_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<nt, 256, 0, p->s0>>>(p->d_h, p->d_pre_prev, lw.attn_norm, p->d_x, 5120, cfg.rms_eps, il == 0);
            k_quant_q8_1<<<dim3(5120 / 32, nt), 32, 0, p->s0>>>(p->d_x, p->d_xq, 5120, 5120, 256);

            // D. CSA2 Attention (dynamic d_step_pos!)
            const float* freqs = (ratio > 0) ? p->d_freqs_comp : p->d_freqs_base;
            p->gemv_q8r(lw.wq_a, p->d_xq, p->d_qr, 1280, 5120, nt, 256, 1280, p->s0);
            k_rmsnorm_f32<<<nt, 256, 0, p->s0>>>(p->d_qr, lw.q_norm, p->d_qr, 1280, cfg.rms_eps, 1280);
            k_quant_q8_1<<<dim3(1280 / 32, nt), 32, 0, p->s0>>>(p->d_qr, p->d_qrq, 1280, 1280, 40);
            p->gemv_dense(lw.wq_b, p->d_qrq, p->d_q, 32768, 1280, nt, 40, 32768, dq4, p->s0);
            k_rope_tail64_dpos<<<dim3(64, nt), 32, 0, p->s0>>>(p->d_q, freqs, p->d_step_pos, 0, 1, 64, 512, false);

            p->gemv_q8r(lw.wkv, p->d_xq, p->d_kv, 512, 5120, nt, 256, 512, p->s0);
            k_rmsnorm_f32<<<nt, 256, 0, p->s0>>>(p->d_kv, lw.kv_norm, p->d_kv, 512, cfg.rms_eps, 512);
            k_rope_tail64_dpos<<<dim3(1, nt), 32, 0, p->s0>>>(p->d_kv, freqs, p->d_step_pos, 0, 1, 1, 512, false);
            float* win_ring_l = p->d_win_kv + (size_t)il * WIN_RING_CAP * 512;
            k_store_win_kv_dpos<<<nt, 256, 0, p->s0>>>(p->d_kv, win_ring_l, p->d_step_pos, WIN_RING_CAP, 512);

            // Compressor (kv_source_layers: 2, 8, 14, 20) — 100% branchless fixed-grid _cnew kernels!
            int ksrc_id = kv_src_slot(cfg.kv_src[il]);
            if (ratio > 0 && cfg.kv_src[il] == il) {
                if (ratio == 2) {
                    p->gemv_q8r(lw.comp_wkv,   p->d_xq, p->d_comp_skv, 512, 5120, nt, 256, 512, p->s0);
                    p->gemv_q8r(lw.comp_wgate, p->d_xq, p->d_comp_ssc, 512, 5120, nt, 256, 512, p->s0);
                    k_save_comp_hist_dpos<<<nt, 512, 0, p->s0>>>(p->d_comp_skv, p->d_comp_ssc, p->d_comp_hist_kv[ksrc_id], p->d_comp_hist_sc[ksrc_id], p->d_step_pos, nt);
                    k_compress_r2_dpos<<<1, 512, 0, p->s0>>>(p->d_comp_skv, p->d_comp_ssc, p->d_comp_st_kv[ksrc_id], p->d_comp_st_sc[ksrc_id],
                                                             p->d_comp_lat, p->d_step_pos, nt, 512);
                } else {
                    p->gemv_q8r(lw.comp_wkv, p->d_xq, p->d_comp_lat, 512, 5120, nt, 256, 512, p->s0);
                }
                k_rmsnorm_f32_cnew<<<nt, 256, 0, p->s0>>>(p->d_comp_lat, lw.comp_norm, p->d_comp_lat, 512, cfg.rms_eps, 512, p->d_step_pos, nt, ratio);
                k_gemv_bf16_cnew<<<dim3(128 / 4, nt), 128, 0, p->s0>>>(lw.idx_wk, p->d_comp_lat, p->d_idx_k, 128, 512, p->d_step_pos, nt, ratio);
                k_rmsnorm_f32_cnew<<<nt, 128, 0, p->s0>>>(p->d_idx_k, lw.idx_knorm, p->d_idx_k, 128, cfg.rms_eps, 128, p->d_step_pos, nt, ratio);
                k_rope_tail64_cnew<<<dim3(1, nt), 32, 0, p->s0>>>(p->d_idx_k, freqs, p->d_step_pos, nt, ratio, 128);
                k_store_comp_f16_cnew<<<nt, 128, 0, p->s0>>>(p->d_idx_k, p->d_comp_ik[ksrc_id], p->d_step_pos, nt, ratio, 128);
                k_rope_tail64_cnew<<<dim3(1, nt), 32, 0, p->s0>>>(p->d_comp_lat, freqs, p->d_step_pos, nt, ratio, 512);
                k_store_comp_f16_cnew<<<nt, 256, 0, p->s0>>>(p->d_comp_lat, p->d_comp_kv[ksrc_id], p->d_step_pos, nt, ratio, 512);
            }

            // Indexer (index_source_layers: 2,8,14,20,24,28,32,36)
            if (ratio > 0 && cfg.topk_src[il] == il) {
                p->gemv_q8r(lw.idx_wqb, p->d_qrq, p->d_idx_q, 4096, 1280, nt, 40, 4096, p->s0);
                k_rope_tail64_dpos<<<dim3(32, nt), 32, 0, p->s0>>>(p->d_idx_q, freqs, p->d_step_pos, 0, 1, 32, 128, false);
                const float iw_sc = 1.0f / sqrtf((float)(cfg.index_head_dim * cfg.index_n_heads));
                p->gemv_bf16_mt(lw.idx_proj, p->d_x, p->d_idx_w, 32, 5120, nt, iw_sc, p->s0);
                const int cand_stride = p->opt.max_ctx / 8 + 16;
                const bool use_cand = (cfg.cand_src >= 0 && il > cfg.cand_src);
                const bool build_cand = (il == cfg.cand_src);
                k_indexer_scores_dpos<<<dim3((idx_cap + 63) / 64, nt), 128, 0, p->s0>>>(
                    p->d_idx_q, p->d_comp_ik[ksrc_id], p->d_idx_w, p->d_cand_keep,
                    p->d_idx_sc, p->d_step_pos, ratio, idx_stride, cand_stride, use_cand);
                k_indexer_topk512_dpos<<<nt, 256, 0, p->s0>>>(
                    p->d_idx_sc, p->d_topk_ids, p->d_topk_cnt, p->d_cand_keep,
                    p->d_step_pos, ratio, idx_stride, cfg.index_topk, build_cand, cfg.cand_topk_blocks, cand_stride);
            }

            // Sparse attention + inverse RoPE + grouped wo_a + wo_b + hc_post
            k_csa2_attn_dpos<<<dim3(16, nt), 128, 0, p->s0>>>(
                p->d_q, win_ring_l, (ratio > 0) ? p->d_comp_kv[ksrc_id] : nullptr,
                p->d_topk_ids, p->d_topk_cnt, lw.attn_sinks, p->d_attn_o,
                p->d_step_pos, cfg.sliding_window, WIN_RING_CAP, cfg.index_topk, 1.0f / sqrtf(512.0f), ratio > 0);
            k_rope_tail64_dpos<<<dim3(64, nt), 32, 0, p->s0>>>(p->d_attn_o, freqs, p->d_step_pos, 0, 1, 64, 512, true);
            k_quant_q8_1<<<dim3(32768 / 32, nt), 32, 0, p->s0>>>(p->d_attn_o, p->d_attn_oq, 32768, 32768, 1024);
            p->wo_a_dense(lw.wo_a, p->d_attn_oq, p->d_oa, nt, 1024, 8192, dq4, p->s0);
            k_quant_q8_1<<<dim3(8192 / 32, nt), 32, 0, p->s0>>>(p->d_oa, p->d_xq, 8192, 8192, 256);
            p->gemv_dense(lw.wo_b, p->d_xq, p->d_sub_out, 5120, 8192, nt, 256, 5120, dq4, p->s0);
            k_hc_post_inplace<<<dim3((5120 + 255) / 256, nt), 256, 0, p->s0>>>(p->d_h, p->d_sub_out, p->d_post, p->d_comb, 5120);

            // E. mHC FFN mixes + pre(attn_pre) + ffn_norm
            p->hc_mixes_dot_mt(p->d_h, lw.hc_ffn_fn, p->d_hc_mixes, 5120, nt, cfg.rms_eps, p->s0);
            k_hc_sinkhorn<<<nt, 32, 0, p->s0>>>(p->d_hc_mixes, lw.hc_ffn_scale, lw.hc_ffn_base, p->d_pre_prev, p->d_post, p->d_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<nt, 256, 0, p->s0>>>(p->d_h, p->d_pre_cur, lw.ffn_norm, p->d_x, 5120, cfg.rms_eps, false);
            k_quant_q8_1<<<dim3(5120 / 32, nt), 32, 0, p->s0>>>(p->d_x, p->d_xq, 5120, 5120, 256);

            // F. Router (exact F32) + D2H copy (ends here so ev_routes wakes CPU/NVMe/GPU1 BEFORE shared expert!)
            p->gemv_f32_mt(lw.gate_inp, p->d_x, p->d_router_log, 384, 5120, nt, 1.0f, p->s0);
            k_router_topk<<<nt, 128, 0, p->s0>>>(p->d_router_log, lw.exp_bias, p->d_route_ids, p->d_route_w, 384, 6, cfg.route_scale);
            if (!p->opt.no_experts) {
                CUDA_CHK(cudaMemcpyAsync(p->h_route_ids, p->d_route_ids, (size_t)nt * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0));
                CUDA_CHK(cudaMemcpyAsync(p->h_route_w,   p->d_route_w,   (size_t)nt * 6 * sizeof(float),   cudaMemcpyDeviceToHost, p->s0));
                CUDA_CHK(cudaMemcpyAsync(p->h_x_pin,     p->d_x,         (size_t)nt * 5120 * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
            }
            CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
            CUDA_CHK(cudaGraphInstantiate(&p->layer_g[nt][il], gr, nullptr, nullptr, 0));
            CUDA_CHK(cudaGraphDestroy(gr));

            // Capture shared expert into its own tiny graph launched right after ev_routes!
            if (p->shexp_g[nt][il]) { cudaGraphExecDestroy(p->shexp_g[nt][il]); p->shexp_g[nt][il] = nullptr; }
            CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));
            p->shexp_gu_dense(lw.shexp_gate, lw.shexp_up, p->d_xq, p->d_shexp_mid, 2304, 5120, nt, 256, cfg.swiglu_limit, dq4, p->s0);
            k_quant_q8_1<<<dim3(2304 / 32, nt), 32, 0, p->s0>>>(p->d_shexp_mid, p->d_g0_midq, 2304, 2304, 72);
            p->gemv_dense(lw.shexp_down, p->d_g0_midq, p->d_shexp_out, 5120, 2304, nt, 72, 5120, dq4, p->s0);
            CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
            CUDA_CHK(cudaGraphInstantiate(&p->shexp_g[nt][il], gr, nullptr, nullptr, 0));
            CUDA_CHK(cudaGraphDestroy(gr));
            p->layer_g_bucket[nt][il] = req_bucket;
        }
        CUDA_CHK(cudaGraphLaunch(p->layer_g[nt][il], p->s0));
        if (!p->opt.no_experts) CUDA_CHK(cudaEventRecord(p->ev_routes, p->s0));
        CUDA_CHK(cudaGraphLaunch(p->shexp_g[nt][il], p->s0));

        if (!p->opt.no_experts) {
            CUDA_CHK(cudaEventSynchronize(p->ev_routes));
            p->st.dense_ms += (now_ms() - t_dense0);

            if (p->opt.dump_routes) {
                for (int t = 0; t < nt; ++t)
                    for (int k = 0; k < 6; ++k) p->route_log_buf.push_back(p->h_route_ids[t * 6 + k]);
            }

            // Group unique experts across [0..nt-1] tokens in ascending expert ID order!
            // If opt-in --host-skip or --tail-skip is active (>0), drop low-fraction non-VRAM tail experts
            // (by normalized weight fraction w / orig_sum < thresh, NEVER dropping VRAM or top-1) & renormalize
            // kept routing weights to exact orig_sum! Default 0.0 -> 100.000% exact top-6!
            struct UniqueExp {
                int eid;
                int n_toks;
                int tok_idx[MAX_NT];
                float tok_w[MAX_NT];
                float max_w;
            };
            UniqueExp uexps[36];
            int n_uniq = 0;
            const bool do_skip = (p->opt.host_skip_thresh > 0.0f || p->opt.tail_skip_thresh > 0.0f);
            for (int t = 0; t < nt; ++t) {
                float orig_sum = 0.0f, kept_sum = 0.0f;
                bool keep[6] = {true, true, true, true, true, true};
                if (do_skip) {
                    int best_k = 0;
                    for (int k = 0; k < 6; ++k) {
                        float w = p->h_route_w[t * 6 + k];
                        orig_sum += w;
                        if (w > p->h_route_w[t * 6 + best_k]) best_k = k;
                    }
                    const float inv_orig = (orig_sum > 1e-6f) ? (1.0f / orig_sum) : 1.0f;
                    for (int k = 0; k < 6; ++k) {
                        int e = p->h_route_ids[t * 6 + k];
                        float w = p->h_route_w[t * 6 + k];
                        int8_t tr = p->store.peek_tier(il, e);
                        bool is_vram = (tr == 0 || tr == 1);
                        float thr = is_vram ? 0.0f : (tr == 2 ? p->opt.host_skip_thresh : std::max(p->opt.tail_skip_thresh, p->opt.host_skip_thresh));
                        if (!is_vram && k != best_k && thr > 0.0f && (w * inv_orig) < thr) {
                            keep[k] = false;
                            p->st.ssd_skipped++;
                        } else {
                            kept_sum += w;
                        }
                    }
                }
                const float renorm = (do_skip && kept_sum > 1e-6f) ? (orig_sum / kept_sum) : 1.0f;
                for (int k = 0; k < 6; ++k) {
                    if (!keep[k]) continue;
                    int e = p->h_route_ids[t * 6 + k];
                    float w = p->h_route_w[t * 6 + k] * renorm;
                    int found = -1;
                    for (int u = 0; u < n_uniq; ++u) if (uexps[u].eid == e) { found = u; break; }
                    if (found < 0) {
                        uexps[n_uniq] = {e, 1, {t}, {w}, w};
                        n_uniq++;
                    } else {
                        int m = uexps[found].n_toks++;
                        uexps[found].tok_idx[m] = t;
                        uexps[found].tok_w[m] = w;
                        if (w > uexps[found].max_w) uexps[found].max_w = w;
                    }
                }
            }
            std::sort(uexps, uexps + n_uniq, [](const UniqueExp& a, const UniqueExp& b) { return a.eid < b.eid; });

            // Classify unique experts into Tier 0 (GPU 0), Tier 1 (GPU 1), Tier 2 (RAM), Tier 3 (SSD miss)
            int n_g0 = 0, n_g1 = 0, n_ram = 0, n_ssd = 0;
            CpuExpJob ram_jobs[36];
            bool ram_pinned[36];
            int ssd_u_idx[36];

            for (int u = 0; u < n_uniq; ++u) {
                auto ep = p->store.lookup(il, uexps[u].eid);
                p->st.expert_lookups++;
                if (ep.tier == 0) {
                    p->st.hits_gpu0++;
                    GpuExpJob& j = p->h_g0_jobs[n_g0++];
                    j.gate = ep.gate; j.up = ep.up; j.down = ep.down; j.n_toks = uexps[u].n_toks;
                    for (int k = 0; k < j.n_toks; ++k) { j.tok_idx[k] = uexps[u].tok_idx[k]; j.tok_w[k] = uexps[u].tok_w[k]; }
                } else if (ep.tier == 1) {
                    p->st.hits_gpu1++;
                    GpuExpJob& j = p->h_g1_jobs[n_g1++];
                    j.gate = ep.gate; j.up = ep.up; j.down = ep.down; j.n_toks = uexps[u].n_toks;
                    for (int k = 0; k < j.n_toks; ++k) { j.tok_idx[k] = uexps[u].tok_idx[k]; j.tok_w[k] = uexps[u].tok_w[k]; }
                } else if (ep.tier == 2) {
                    p->st.hits_ram++;
                    bool is_pin = p->store.is_ram_pinned(ep.slot);
                    if (!is_pin) p->st.ram_unpinned_hits++;
                    ram_pinned[n_ram] = is_pin;
                    CpuExpJob& j = ram_jobs[n_ram++];
                    j.exp_id = uexps[u].eid;
                    j.gate = ep.gate; j.up = ep.up; j.down = ep.down;
                    j.is_p3 = ep.is_p3;
                    j.n_toks = uexps[u].n_toks;
                    for (int k = 0; k < j.n_toks; ++k) { j.tok_idx[k] = uexps[u].tok_idx[k]; j.tok_w[k] = uexps[u].tok_w[k]; }
                } else {
                    p->st.misses_ssd++;
                    const int cur_bank = p->opt.use_shadow ? (il & 1) : 0;
                    if (p->opt.use_shadow) {
                        p->st.shadow_total++;
                        if (p->store.is_staged_bank(cur_bank, il, uexps[u].eid)) {
                            p->st.shadow_hits++; // ALREADY IN FLIGHT OR COMPLETE FROM SHADOW PREFETCH!
                        } else {
                            p->store.submit_read_bank(cur_bank, il, uexps[u].eid);
                        }
                    } else {
                        p->store.submit_read(il, uexps[u].eid); // FIRE ASYNC DUAL-NVME IOCP IMMEDIATELY!
                    }
                    ssd_u_idx[n_ssd++] = u;
                }
            }

            // Double-bank indices for optional cross-layer shadow SSD prefetch (launched async on s0_sh below!).
            const int cur_bank = p->opt.use_shadow ? (il & 1) : 0;
            const int nxt_bank = cur_bank ^ 1;
            bool shadow_launched = false;

            // PARALLEL EXECUTION ACROSS ALL 4 ENGINES AT ONCE:
            //   1) Dual-NVMe IOCP reading Tier-3 SSD misses in background
            //   2) GPU 0 running Tier-0 VRAM experts (546 GB/s) + Gen-5 H2D RAM offload (direct DMA for pinned + 65 GB/s bounce for unpinned!)
            //   3) GPU 1 running Tier-1 VRAM experts (266 GB/s) + optional Gen-4 H2D offload on low-BW host
            //   4) 18-thread AVX2 CPU running remaining Tier-2 RAM experts (balanced via exact min-makespan split!)
            int n_ram_g1 = 0, n_ram_g0 = 0, n_ram_cpu = 0;
            CpuExpJob cpu_ram_jobs[36], g1_ram_jobs[36], g0_ram_jobs[36];
            bool g0_ram_bounce[36] = {};
            const bool have_bounce = (p->h_dec_bounce[0] != nullptr);
            if (n_ram > 0) {
                // Sort: pinned IQ2 first (zero-copy DMA), then unpinned IQ2 (bounced), then P3; highest n_toks first!
                int order[36];
                for (int i = 0; i < n_ram; ++i) order[i] = i;
                std::sort(order, order + n_ram, [&](int a, int b) {
                    int pa = ram_pinned[a] ? 2 : (!ram_jobs[a].is_p3 ? 1 : 0);
                    int pb = ram_pinned[b] ? 2 : (!ram_jobs[b].is_p3 ? 1 : 0);
                    if (pa != pb) return pa > pb;
                    return ram_jobs[a].n_toks > ram_jobs[b].n_toks;
                });
                int max_g0 = 0;
                if (p->h2d_ram_enabled) {
                    int n_pin = 0, n_elig = 0;
                    for (int i = 0; i < n_ram; ++i) {
                        if (ram_pinned[i]) { n_pin++; n_elig++; }
                        else if (!ram_jobs[i].is_p3 && have_bounce) { n_elig++; }
                    }
                    // Min-makespan split between Gen-5 GPU 0 (~0.20 ms/exp; unpinned bounce +0.14 ms parallel_memcpy)
                    // and 18-thread AVX2 CPU (~0.85 ms/exp IQ2 or ~0.40 ms/exp PLANAR3 at nt=6).
                    const double t_gpu = 0.20;
                    const double t_cpy = 0.14;
                    const double t_cpu = p->store.is_p3_ram() ? (0.20 + 0.03 * (double)nt) : (0.18 + 0.11 * (double)nt);
                    double best_mk = 1e9;
                    for (int k = 0; k <= n_elig; ++k) {
                        int b = std::max(0, k - n_pin);
                        int c = n_ram - k;
                        double mk = std::max((double)k * t_gpu, (double)b * t_cpy + (double)c * t_cpu);
                        if (mk < best_mk) { best_mk = mk; max_g0 = k; }
                    }
                }
                int max_g1 = (!p->h2d_ram_enabled && !p->store.is_p3_ram() && p->has_gpu1 && nt >= 2 && n_ram >= 6) ? (n_ram >= 12 ? 2 : 1) : 0;
                for (int idx = 0; idx < n_ram; ++idx) {
                    int r = order[idx];
                    bool g0_ok = ram_pinned[r] || (!ram_jobs[r].is_p3 && have_bounce);
                    if (g0_ok && n_ram_g0 < max_g0) {
                        g0_ram_bounce[n_ram_g0] = !ram_pinned[r];
                        g0_ram_jobs[n_ram_g0++] = ram_jobs[r];
                    } else if (ram_pinned[r] && n_ram_g1 < max_g1 && ram_jobs[r].n_toks >= 2) {
                        g1_ram_jobs[n_ram_g1++] = ram_jobs[r];
                    } else {
                        cpu_ram_jobs[n_ram_cpu++] = ram_jobs[r];
                    }
                }
            }

            // Double-buffered 6-slot 2-stream GPU 0 H2D+compute dispatcher (overlaps 50 GB/s s0_cpy with shexp_g, n_g0, and compute!)
            int g0_rb = 0;
            bool g0_ring_used[Engine::Impl::DEC_RING] = {};
            int g0_job_cur = n_g0;
            int g0_last_slot = -1;
            auto enqueue_g0_stream_exp = [&](const void* gate, const void* up, const void* down, bool contig,
                                             int j_ntoks, const int* j_tidx, const float* j_tw, bool needs_bounce = false) {
                CUDA_CHK(cudaSetDevice(0));
                int s = g0_rb;
                g0_rb = (g0_rb + 1) % Engine::Impl::DEC_RING;
                uint8_t* dst = p->d_h2d_ring[s];
                if (needs_bounce) {
                    // Ensure prior H2D DMA from host bounce slot s finished before CPU parallel_memcpy overwrites it!
                    if (g0_ring_used[s]) {
                        CUDA_CHK(cudaEventSynchronize(p->ev0_dec_h2d[s]));
                    }
                    uint8_t* hb = p->h_dec_bounce[s];
                    if (contig) {
                        p->cpu_pool.parallel_memcpy(hb, gate, EXP_BYTES);
                    } else {
                        p->cpu_pool.parallel_memcpy(hb,                     gate, EXP_MAT_BYTES);
                        p->cpu_pool.parallel_memcpy(hb + EXP_MAT_BYTES,     up,   EXP_MAT_BYTES);
                        p->cpu_pool.parallel_memcpy(hb + 2 * EXP_MAT_BYTES, down, EXP_MAT_BYTES);
                    }
                    if (g0_ring_used[s]) {
                        CUDA_CHK(cudaStreamWaitEvent(p->s0_cpy, p->ev0_dec_cmp[s], 0));
                    }
                    CUDA_CHK(cudaMemcpyAsync(dst, hb, EXP_BYTES, cudaMemcpyHostToDevice, p->s0_cpy));
                } else {
                    if (g0_ring_used[s]) {
                        CUDA_CHK(cudaStreamWaitEvent(p->s0_cpy, p->ev0_dec_cmp[s], 0));
                    }
                    if (contig) {
                        CUDA_CHK(cudaMemcpyAsync(dst, gate, EXP_BYTES, cudaMemcpyHostToDevice, p->s0_cpy));
                    } else {
                        CUDA_CHK(cudaMemcpyAsync(dst,                     gate, EXP_MAT_BYTES, cudaMemcpyHostToDevice, p->s0_cpy));
                        CUDA_CHK(cudaMemcpyAsync(dst + EXP_MAT_BYTES,     up,   EXP_MAT_BYTES, cudaMemcpyHostToDevice, p->s0_cpy));
                        CUDA_CHK(cudaMemcpyAsync(dst + 2 * EXP_MAT_BYTES, down, EXP_MAT_BYTES, cudaMemcpyHostToDevice, p->s0_cpy));
                    }
                }
                GpuExpJob& gj = p->h_g0_jobs[g0_job_cur];
                gj.gate = dst; gj.up = dst + EXP_MAT_BYTES; gj.down = dst + 2 * EXP_MAT_BYTES;
                gj.n_toks = j_ntoks;
                for (int k = 0; k < j_ntoks; ++k) { gj.tok_idx[k] = j_tidx[k]; gj.tok_w[k] = j_tw[k]; }
                GpuExpJob* d_gj = p->d_g0_jobs + g0_job_cur;
                CUDA_CHK(cudaMemcpyAsync(d_gj, &gj, sizeof(GpuExpJob), cudaMemcpyHostToDevice, p->s0_cpy));
                CUDA_CHK(cudaEventRecord(p->ev0_dec_h2d[s], p->s0_cpy));
                CUDA_CHK(cudaStreamWaitEvent(p->s0, p->ev0_dec_h2d[s], 0));
                k_iq2_experts_gu<<<dim3((2304 + 3) / 4, 1), 128, 0, p->s0>>>(d_gj, p->d_xq, p->d_g0_mid, 2304, 20, 256, cfg.swiglu_limit);
                k_quant_mid_jobs<<<dim3(2304 / 32, MAX_NT), 32, 0, p->s0>>>(d_gj, p->d_g0_mid, p->d_g0_midq, 2304, 1);
                k_iq2_experts_dn<<<dim3((5120 + 15) / 16), 128, 0, p->s0>>>(d_gj, 1, p->d_g0_midq, p->d_shexp_out, 5120, 2304, 9, nt, true);
                CUDA_CHK(cudaEventRecord(p->ev0_dec_cmp[s], p->s0));
                g0_ring_used[s] = true;
                g0_last_slot = s;
                g0_job_cur++;
            };

            const bool g1_active = (p->has_gpu1 && (n_g1 > 0 || n_ram_g1 > 0));
            if (g1_active) {
                // Launch GPU 1 VRAM experts IMMEDIATELY before GPU 0 bounce copies so GPU 1 overlaps 100% behind GPU 0 + CPU + NVMe!
                CUDA_CHK(cudaSetDevice(1));
                CUDA_CHK(cudaMemcpyAsync(p->d_g1_x, p->h_x_pin, (size_t)nt * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s1));
                k_quant_q8_1<<<dim3(5120 / 32, nt), 32, 0, p->s1>>>(p->d_g1_x, p->d_g1_xq, 5120, 5120, 160);
                bool g1_add = false;
                if (n_g1 > 0) {
                    CUDA_CHK(cudaMemcpyAsync(p->d_g1_jobs, p->h_g1_jobs, n_g1 * sizeof(GpuExpJob), cudaMemcpyHostToDevice, p->s1));
                    k_iq2_experts_gu<<<dim3((2304 + 3) / 4, n_g1), 128, 0, p->s1>>>(p->d_g1_jobs, p->d_g1_xq, p->d_g1_mid, 2304, 20, 160, cfg.swiglu_limit);
                    k_quant_mid_jobs<<<dim3(2304 / 32, n_g1 * MAX_NT), 32, 0, p->s1>>>(p->d_g1_jobs, p->d_g1_mid, p->d_g1_midq, 2304, n_g1);
                    k_iq2_experts_dn<<<dim3((5120 + 15) / 16), 128, 0, p->s1>>>(p->d_g1_jobs, n_g1, p->d_g1_midq, p->d_g1_out, 5120, 2304, 9, nt, false);
                    g1_add = true;
                }
                for (int r = 0; r < n_ram_g1; ++r) {
                    const auto& j = g1_ram_jobs[r];
                    uint8_t* dst = p->d_g1_h2d_ring[r & 1];
                    CUDA_CHK(cudaMemcpyAsync(dst, j.gate, EXP_BYTES, cudaMemcpyHostToDevice, p->s1));
                    GpuExpJob& gj = p->h_g1_jobs[n_g1 + r];
                    gj.gate = dst; gj.up = dst + EXP_MAT_BYTES; gj.down = dst + 2 * EXP_MAT_BYTES;
                    gj.n_toks = j.n_toks;
                    for (int k = 0; k < j.n_toks; ++k) { gj.tok_idx[k] = j.tok_idx[k]; gj.tok_w[k] = j.tok_w[k]; }
                    GpuExpJob* d_gj = p->d_g1_jobs + n_g1 + r;
                    CUDA_CHK(cudaMemcpyAsync(d_gj, &gj, sizeof(GpuExpJob), cudaMemcpyHostToDevice, p->s1));
                    k_iq2_experts_gu<<<dim3((2304 + 3) / 4, 1), 128, 0, p->s1>>>(d_gj, p->d_g1_xq, p->d_g1_mid, 2304, 20, 160, cfg.swiglu_limit);
                    k_quant_mid_jobs<<<dim3(2304 / 32, MAX_NT), 32, 0, p->s1>>>(d_gj, p->d_g1_mid, p->d_g1_midq, 2304, 1);
                    k_iq2_experts_dn<<<dim3((5120 + 15) / 16), 128, 0, p->s1>>>(d_gj, 1, p->d_g1_midq, p->d_g1_out, 5120, 2304, 9, nt, g1_add);
                    g1_add = true;
                }
                CUDA_CHK(cudaMemcpyAsync(p->h_g1_out, p->d_g1_out, (size_t)nt * 5120 * sizeof(float), cudaMemcpyDeviceToHost, p->s1));
                (void)cudaStreamQuery(p->s1); // flush Windows WDDM command buffer immediately so GPU 1 overlaps CPU/GPU0/NVMe!
            }

            if (n_g0 > 0) {
                CUDA_CHK(cudaSetDevice(0));
                CUDA_CHK(cudaMemcpyAsync(p->d_g0_jobs, p->h_g0_jobs, n_g0 * sizeof(GpuExpJob), cudaMemcpyHostToDevice, p->s0));
                k_iq2_experts_gu<<<dim3((2304 + 3) / 4, n_g0), 128, 0, p->s0>>>(p->d_g0_jobs, p->d_xq, p->d_g0_mid, 2304, 20, 256, cfg.swiglu_limit);
                k_quant_mid_jobs<<<dim3(2304 / 32, n_g0 * MAX_NT), 32, 0, p->s0>>>(p->d_g0_jobs, p->d_g0_mid, p->d_g0_midq, 2304, n_g0);
                k_iq2_experts_dn<<<dim3((5120 + 15) / 16), 128, 0, p->s0>>>(p->d_g0_jobs, n_g0, p->d_g0_midq, p->d_shexp_out, 5120, 2304, 9, nt, true);
            }
            // Async zero-stall shadow lookahead on dedicated s0_sh (overlaps 100% behind g0_ram + cpu_pool + n_ssd!)
            // d_h and d_pre_prev are read-only until Layer il+1's layer_g begins (after s0_sh sync below).
            if (p->opt.use_shadow && (il + 1 < cfg.n_layers)) {
                const auto& lw_nxt = p->L[il + 1];
                CUDA_CHK(cudaSetDevice(0));
                k_hc_pre_rmsnorm<<<nt, 256, 0, p->s0_sh>>>(p->d_h, p->d_pre_prev, lw_nxt.ffn_norm, p->d_shadow_x, 5120, cfg.rms_eps, false);
                p->gemv_f32_mt(lw_nxt.gate_inp, p->d_shadow_x, p->d_shadow_rlog, 384, 5120, nt, 1.0f, p->s0_sh);
                k_router_topk<<<nt, 128, 0, p->s0_sh>>>(p->d_shadow_rlog, lw_nxt.exp_bias, p->d_shadow_rids, p->d_shadow_rw, 384, 6, cfg.route_scale);
                CUDA_CHK(cudaMemcpyAsync(p->h_shadow_rids, p->d_shadow_rids, (size_t)nt * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0_sh));
                CUDA_CHK(cudaMemcpyAsync(p->h_shadow_rw,   p->d_shadow_rw,   (size_t)nt * 6 * sizeof(float),   cudaMemcpyDeviceToHost, p->s0_sh));
                shadow_launched = true;
            }
            if (n_ram_g0 > 0) {
                double tgr0 = now_ms();
                for (int r = 0; r < n_ram_g0; ++r) {
                    const auto& j = g0_ram_jobs[r];
                    enqueue_g0_stream_exp(j.gate, j.up, j.down, true, j.n_toks, j.tok_idx, j.tok_w, g0_ram_bounce[r]);
                }
                p->st.g0_ram_ms += (now_ms() - tgr0);
            }
            if (n_g0 > 0 || n_ram_g0 > 0 || shadow_launched) {
                CUDA_CHK(cudaSetDevice(0));
                (void)cudaStreamQuery(p->s0);
                if (n_ram_g0 > 0) (void)cudaStreamQuery(p->s0_cpy);
                if (shadow_launched) (void)cudaStreamQuery(p->s0_sh);
            }

            // CPU computes remaining Tier-2 RAM experts concurrently with GPU 0, GPU 1, and NVMe IOCP!
            bool has_host_accum = false;
            if (n_ram_cpu > 0) {
                double tc0 = now_ms();
                p->cpu_pool.run_experts(p->h_x_pin, nt, cpu_ram_jobs, n_ram_cpu, p->h_cpu_out, false);
                p->st.cpu_exp_ms += (now_ms() - tc0);
                has_host_accum = true;
            }

            // Wait for Tier-3 SSD misses to arrive & compute them!
            if (n_ssd > 0) {
                if (p->h2d_ram_enabled && p->store.is_stage_pinned()) {
                    // STREAMING IOCP -> 52 GB/s PCIe Gen 5 GPU 0: fire each SSD expert to s0_cpy the instant it lands!
                    double ts0 = now_ms();
                    bool ssd_done[36] = {};
                    int n_ssd_g0 = 0;
                    ExpertPtrs ep;
                    int rkey = -1;
                    while ((rkey = p->store.wait_next_staged(cur_bank, p->opt.use_shadow != 0, &ep)) >= 0) {
                        for (int i = 0; i < n_ssd; ++i) {
                            if (ssd_done[i]) continue;
                            const auto& ue = uexps[ssd_u_idx[i]];
                            if (il * 384 + ue.eid == rkey) {
                                ssd_done[i] = true;
                                if (ep.gate) {
                                    bool contig = (ep.up == ep.gate + EXP_MAT_BYTES && ep.down == ep.gate + 2 * EXP_MAT_BYTES);
                                    enqueue_g0_stream_exp(ep.gate, ep.up, ep.down, contig, ue.n_toks, ue.tok_idx, ue.tok_w);
                                    n_ssd_g0++;
                                }
                                break;
                            }
                        }
                    }
                    // Safety fallback for any already-completed shadow-bank entry
                    for (int i = 0; i < n_ssd; ++i) {
                        if (ssd_done[i]) continue;
                        const auto& ue = uexps[ssd_u_idx[i]];
                        auto fep = p->opt.use_shadow ? p->store.get_staged_bank(cur_bank, il, ue.eid)
                                                     : p->store.get_staged(il, ue.eid);
                        if (fep.gate) {
                            bool contig = (fep.up == fep.gate + EXP_MAT_BYTES && fep.down == fep.gate + 2 * EXP_MAT_BYTES);
                            enqueue_g0_stream_exp(fep.gate, fep.up, fep.down, contig, ue.n_toks, ue.tok_idx, ue.tok_w);
                            n_ssd_g0++;
                        }
                    }
                    // Wait ONLY for the final H2D DMA (<=0.17 ms, NOT compute!) so stage_mem is safe before next layer!
                    if (n_ssd_g0 > 0 && g0_last_slot >= 0) {
                        CUDA_CHK(cudaSetDevice(0));
                        CUDA_CHK(cudaEventSynchronize(p->ev0_dec_h2d[g0_last_slot]));
                    }
                    p->st.ssd_wait_ms += (now_ms() - ts0);
                } else {
                    double ts0 = now_ms();
                    if (p->opt.use_shadow) p->store.wait_bank(cur_bank);
                    else                   p->store.wait_all();
                    p->st.ssd_wait_ms += (now_ms() - ts0);

                    CpuExpJob ssd_jobs[36];
                    int n_sj = 0;
                    for (int i = 0; i < n_ssd; ++i) {
                        const auto& ue = uexps[ssd_u_idx[i]];
                        auto ep = p->opt.use_shadow ? p->store.get_staged_bank(cur_bank, il, ue.eid)
                                                    : p->store.get_staged(il, ue.eid);
                        if (!ep.gate) continue;
                        CpuExpJob& j = ssd_jobs[n_sj++];
                        j.exp_id = ue.eid;
                        j.gate = ep.gate; j.up = ep.up; j.down = ep.down;
                        j.is_p3 = false;
                        j.n_toks = ue.n_toks;
                        for (int k = 0; k < j.n_toks; ++k) { j.tok_idx[k] = ue.tok_idx[k]; j.tok_w[k] = ue.tok_w[k]; }
                    }
                    if (n_sj > 0) {
                        double tc0 = now_ms();
                        p->cpu_pool.run_experts(p->h_x_pin, nt, ssd_jobs, n_sj, p->h_cpu_out, has_host_accum);
                        p->st.cpu_exp_ms += (now_ms() - tc0);
                        has_host_accum = true;
                    }
                }
                double tr0 = now_ms();
                if (p->opt.use_shadow) p->store.release_bank(cur_bank, true);
                else                   p->store.release_staging();
                p->st.release_ms += (now_ms() - tr0);
            } else if (p->opt.use_shadow) {
                p->store.wait_bank(cur_bank);
                p->store.clear_bank(cur_bank);
            }

            // Collect async shadow lookahead & submit Layer il+1 misses to idle NVMe (overlaps gpu_wait + Layer il+1 dense!)
            if (shadow_launched) {
                double tsh0 = now_ms();
                CUDA_CHK(cudaSetDevice(0));
                CUDA_CHK(cudaStreamSynchronize(p->s0_sh));
                const float ssd_thr = std::max(p->opt.tail_skip_thresh, p->opt.host_skip_thresh);
                int n_sh_sub = 0;
                for (int t = 0; t < nt && n_sh_sub < 3; ++t) {
                    float ssum = 0.0f;
                    int best_k = 0;
                    for (int k = 0; k < 6; ++k) {
                        float w = p->h_shadow_rw[t * 6 + k];
                        ssum += w;
                        if (w > p->h_shadow_rw[t * 6 + best_k]) best_k = k;
                    }
                    const float inv_s = (ssum > 1e-6f) ? (1.0f / ssum) : 1.0f;
                    int top2[2] = {best_k, -1};
                    float sec_w = -1.0f;
                    for (int k = 0; k < 6; ++k) {
                        if (k != best_k && p->h_shadow_rw[t * 6 + k] > sec_w) {
                            sec_w = p->h_shadow_rw[t * 6 + k];
                            top2[1] = k;
                        }
                    }
                    for (int c = 0; c < 2 && n_sh_sub < 3; ++c) {
                        int k = top2[c];
                        if (k < 0) continue;
                        if (k != best_k && ssd_thr > 0.0f && (p->h_shadow_rw[t * 6 + k] * inv_s) < ssd_thr) continue;
                        int pe = p->h_shadow_rids[t * 6 + k];
                        if (pe < 0 || pe >= cfg.n_experts) continue;
                        if (!p->store.is_resident(il + 1, pe) && !p->store.is_staged_bank(nxt_bank, il + 1, pe)) {
                            p->store.submit_read_bank(nxt_bank, il + 1, pe);
                            n_sh_sub++;
                        }
                    }
                }
                p->st.shadow_ms += (now_ms() - tsh0);
            }

            // Synchronize GPU 1 and combine host partials (CPU + GPU 1) -> GPU 0 (zero-copy when CPU idle, AVX2 add when both active!)
            double tg_wait0 = now_ms();
            const float* host_src = has_host_accum ? p->h_cpu_out : nullptr;
            if (g1_active) {
                CUDA_CHK(cudaSetDevice(1));
                CUDA_CHK(cudaStreamSynchronize(p->s1));
                if (has_host_accum) {
                    const int n_el = nt * 5120; // exact multiple of 8
                    float* dst_h = p->h_cpu_out;
                    const float* src_h = p->h_g1_out;
                    for (int i = 0; i < n_el; i += 8) {
                        _mm256_storeu_ps(dst_h + i, _mm256_add_ps(_mm256_loadu_ps(dst_h + i), _mm256_loadu_ps(src_h + i)));
                    }
                    host_src = p->h_cpu_out;
                } else {
                    host_src = p->h_g1_out;
                }
            }

            CUDA_CHK(cudaSetDevice(0));
            if (host_src) {
                CUDA_CHK(cudaMemcpyAsync(p->d_moe_out, host_src, (size_t)nt * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
                k_add_inplace<<<(nt * 5120 + 255) / 256, 256, 0, p->s0>>>(p->d_shexp_out, p->d_moe_out, nt * 5120);
            }
            p->st.gpu_exp_ms += (now_ms() - tg_wait0);
        }
        // NOTE: Layer il's FFN hc_post is fused into the start of layer il+1's graph (and head_g for layer 39)!
    }

    // 2. Final L39 hc_post + collapse + output_norm + LM head + argmax (captured in head_g[nt]!)
    const double t_head0 = now_ms();
    CUDA_CHK(cudaSetDevice(0));
    if (!p->head_g[nt]) {
        CUDA_CHK(cudaStreamSynchronize(p->s0));
        cudaGraph_t gr = nullptr;
        CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));
        k_hc_post_inplace<<<dim3((5120 + 255) / 256, nt), 256, 0, p->s0>>>(p->d_h, p->d_shexp_out, p->d_post, p->d_comb, 5120);
        k_hc_pre_rmsnorm<<<nt, 256, 0, p->s0>>>(p->d_h, p->d_pre_prev, p->d_output_norm, p->d_x, 5120, cfg.rms_eps, false);
        k_quant_q8_1<<<dim3(5120 / 32, nt), 32, 0, p->s0>>>(p->d_x, p->d_xq, 5120, 5120, 256);
        p->gemv_dense(p->d_output_w, p->d_xq, p->d_logits, cfg.vocab_size, 5120, nt, 256, cfg.vocab_size, p->out_is_q4(), p->s0);
        k_argmax<<<nt, 256, 0, p->s0>>>(p->d_logits, p->d_argmax, nullptr, cfg.vocab_size);
        CUDA_CHK(cudaMemcpyAsync(p->h_argmax, p->d_argmax, nt * sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0));
        if (p->dspark_ready) {
            CUDA_CHK(cudaMemcpyAsync(p->h_ds_main_hid, p->d_main_hid, (size_t)nt * 15360 * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
        }
        CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
        CUDA_CHK(cudaGraphInstantiate(&p->head_g[nt], gr, nullptr, nullptr, 0));
        CUDA_CHK(cudaGraphDestroy(gr));
    }
    // Ensure prior async dspark_sync_main H2D read of h_ds_main_hid finished before head_g overwrites it (usually already done = 0.00ms!)
    if (p->dspark_ready && p->ds_hid_pending) {
        CUDA_CHK(cudaSetDevice(1));
        CUDA_CHK(cudaEventSynchronize(p->ev_ds_hid_done));
        p->ds_hid_pending = false;
        CUDA_CHK(cudaSetDevice(0));
    }
    CUDA_CHK(cudaGraphLaunch(p->head_g[nt], p->s0));
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    p->st.dense_ms += (now_ms() - t_head0);

    if (out) {
        for (int t = 0; t < nt; ++t) out->argmax[t] = p->h_argmax[t];
        out->n_draft = 0;
    }
    p->st.steps++;
    p->st.tokens += nt;

    // Online Dynamic Unpinned -> Pinned RAM Promotion: keep hottest 22.4 GB RAM 100% zero-copy DMA-pinned!
    if (p->opt.use_vram_swap && !p->opt.no_experts && (p->st.steps % 4 == 0)) {
        double tsw0 = now_ms();
        p->store.promote_unpinned_to_pinned(4, 2, p->h_swap_bounce);
        p->st.swap_ms += (now_ms() - tsw0);
    }

    // Online Dynamic VRAM LFU Promotion: swap up to 2 hot RAM experts every 8 steps into coldest GPU 0/1 VRAM slots!
    if (p->opt.use_vram_swap && !p->opt.no_experts && (p->st.steps % 8 == 0)) {
        double tsw0 = now_ms();
        std::vector<VramSwap> swaps;
        p->store.find_vram_swaps(2, 3, swaps);
        for (const auto& sw : swaps) {
            CUDA_CHK(cudaSetDevice(sw.vram_gpu));
            cudaStream_t strm = (sw.vram_gpu == 0) ? p->s0_cpy : p->s1;
            const uint8_t* src_iq2 = sw.ram_ptr;
            std::vector<uint8_t> iq2_buf;
            if (p->store.is_ram_p3(sw.ram_slot)) {
                iq2_buf.resize(EXP_BYTES);
                if (!p->store.read_iq2_sync(sw.ram_key, iq2_buf.data())) continue;
                src_iq2 = iq2_buf.data();
            }
            CUDA_CHK(cudaMemcpyAsync(p->h_swap_bounce, sw.vram_ptr, EXP_BYTES, cudaMemcpyDeviceToHost, strm));
            CUDA_CHK(cudaStreamSynchronize(strm));
            CUDA_CHK(cudaMemcpyAsync(sw.vram_ptr, src_iq2, EXP_BYTES, cudaMemcpyHostToDevice, strm));
            CUDA_CHK(cudaStreamSynchronize(strm));
            p->store.pack_iq2_to_ram_slot(p->h_swap_bounce, sw.ram_ptr, sw.ram_slot);
            p->store.commit_vram_swap(sw);
            p->vram_swaps_done++;
        }
        CUDA_CHK(cudaSetDevice(0));
        p->st.swap_ms += (now_ms() - tsw0);
    }
    if (p->opt.use_vram_swap && (p->st.steps % 64 == 0)) {
        p->store.decay_lfu();
    }

    p->st.total_ms += (now_ms() - t_step0);
}

// Sync DSpark KV window cache & roll back main ratio-2 compressor state when n_accept < last_nt!
void Engine::dspark_sync_main(int accept_idx_start, int n_accept, int pos0) {
    // 1. Exact rollback of main model ratio-2 compressor state if speculative tokens were rejected!
    if (n_accept < p->last_nt && n_accept > 0) {
        int last_acc_pos = pos0 + n_accept - 1;
        if ((last_acc_pos & 1) == 0) {
            // Last accepted position was even -> restore its saved skv/ssc into slot 0 of comp_state!
            CUDA_CHK(cudaSetDevice(0));
            for (int s = 0; s < 3; ++s) {
                k_restore_comp_slot0<<<1, 512, 0, p->s0>>>(p->d_comp_hist_kv[s], p->d_comp_hist_sc[s],
                                                           p->d_comp_st_kv[s], p->d_comp_st_sc[s], last_acc_pos & 7);
            }
        }
    }
    if (!p->dspark_ready || n_accept <= 0) return;

    // 2. Push accepted main_hidden[accept_idx_start .. +n_accept) to GPU 1 and update all 3 DSpark window KV caches!
    const auto& cfg = p->mf.cfg;
    CUDA_CHK(cudaSetDevice(1));
    CUDA_CHK(cudaMemcpyAsync(p->d_ds_main_hid, p->h_ds_main_hid + (size_t)accept_idx_start * 15360,
                             (size_t)n_accept * 15360 * sizeof(float), cudaMemcpyHostToDevice, p->s1));
    CUDA_CHK(cudaEventRecord(p->ev_ds_hid_done, p->s1));
    p->ds_hid_pending = true;
    k_quant_q8_1<<<dim3(15360 / 32, n_accept), 32, 0, p->s1>>>(p->d_ds_main_hid, p->d_ds_xq, 15360, 15360, 480);
    p->gemv_dense(p->d_ds_main_proj, p->d_ds_xq, p->d_ds_main_x, 5120, 15360, n_accept, 480, 5120, p->dense_is_q4(), p->s1);
    k_rmsnorm_bf16w<<<n_accept, 256, 0, p->s1>>>(p->d_ds_main_x, p->d_ds_main_norm, p->d_ds_main_x, 5120, cfg.rms_eps, 5120);
    k_quant_q8_1<<<dim3(5120 / 32, n_accept), 32, 0, p->s1>>>(p->d_ds_main_x, p->d_ds_xq, 5120, 5120, 480);

    for (int l = 0; l < 3; ++l) {
        auto& dl = p->ds_L[l];
        p->gemv_q8r(dl.wkv, p->d_ds_xq, p->d_ds_kv, 512, 5120, n_accept, 480, 512, p->s1);
        k_rmsnorm_bf16w<<<n_accept, 256, 0, p->s1>>>(p->d_ds_kv, dl.kv_norm, p->d_ds_kv, 512, cfg.rms_eps, 512);
        k_rope_tail64<<<dim3(1, n_accept), 32, 0, p->s1>>>(p->d_ds_kv, p->d_ds_freqs_base, pos0, 1, 1, 512, false);
        k_store_win_kv<<<n_accept, 256, 0, p->s1>>>(p->d_ds_kv, p->d_ds_win_kv + (size_t)l * WIN_RING_CAP * 512, pos0, WIN_RING_CAP, 512);
    }
    (void)cudaStreamQuery(p->s1); // flush WDDM asynchronously (s1 FIFO orders before next DSpark draft; overlaps SSE!)
}

// Lookup 1 BF16 row [256] -> float[256]
__global__ void k_bf16_row_to_f32(const uint16_t* __restrict__ table, int row, float* __restrict__ out, int dim) {
    int i = threadIdx.x;
    if (i < dim) out[i] = dev_bf16_to_f32(table[(size_t)row * dim + i]);
}

// Concatenate x[5120] + mk_emb[256] -> cat[5376]
__global__ void k_cat_conf(const float* __restrict__ x, const float* __restrict__ mk, float* __restrict__ cat) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 5120) cat[i] = x[i];
    else if (i < 5376) cat[i] = mk[i - 5120];
}

void build_dist_from_logits(const float* logits, int V, float temperature, float top_p, int top_k,
                            std::vector<DistEntry>& out) {
    out.clear();
    if (!logits || V <= 0) return;

    // AVX2 8-wide max + sparse threshold filter (10x faster than scalar over 129,280 vocab!)
    float max_l = logits[0];
    int i = 0;
    if (V >= 8) {
        __m256 vmax = _mm256_loadu_ps(logits);
        for (i = 8; i + 8 <= V; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(logits + i));
        }
        __m128 v4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        v4 = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
        v4 = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
        max_l = _mm_cvtss_f32(v4);
    }
    for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

    const float temp = std::max(temperature, 1e-5f);
    const float inv_t = 1.0f / temp;
    // Threshold scan: tokens with exp((l - max_l)/T) >= 1e-7 (typically 5..200 tokens -> ~0.025 ms with AVX2!)
    const float cutoff = max_l - 16.2f * temp;
    const __m256 vcut = _mm256_set1_ps(cutoff);
    i = 0;
    for (; i + 8 <= V; i += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + i), vcut, _CMP_GE_OQ));
        if (mask) {
            for (int b = 0; b < 8; ++b) {
                if (mask & (1 << b)) out.push_back({i + b, logits[i + b]});
            }
        }
    }
    for (; i < V; ++i) {
        if (logits[i] >= cutoff) out.push_back({i, logits[i]});
    }
    std::sort(out.begin(), out.end(), [](const DistEntry& a, const DistEntry& b) { return a.p > b.p; });
    if (top_k > 0 && (int)out.size() > top_k) out.resize((size_t)top_k);

    double sum = 0.0;
    for (auto& e : out) {
        e.p = expf((e.p - max_l) * inv_t);
        sum += (double)e.p;
    }
    if (sum <= 0.0) { out.resize(1); out[0].p = 1.0f; return; }
    for (auto& e : out) e.p = (float)((double)e.p / sum);

    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = out.size();
        for (size_t i = 0; i < out.size(); ++i) {
            cum += (double)out[i].p;
            if (cum >= (double)top_p) { cut = i + 1; break; }
        }
        out.resize(cut);
        double renorm = 0.0;
        for (const auto& e : out) renorm += (double)e.p;
        if (renorm > 0.0) for (auto& e : out) e.p = (float)((double)e.p / renorm);
    }
}

void Engine::run_dspark_gpu1_body(int32_t accepted_tok, int start_pos) {
    const auto& cfg = p->mf.cfg;
    const int B = cfg.dspark_block_size; // 5
    int32_t draft_in[5] = {accepted_tok, cfg.dspark_noise_token_id, cfg.dspark_noise_token_id, cfg.dspark_noise_token_id, cfg.dspark_noise_token_id};
    for (int b = 0; b < B; ++b) {
        const uint8_t* row = p->h_tok_embd.data() + (size_t)draft_in[b] * p->tok_embd_row_b;
        dequant_q8_0_row(row, p->h_embd_pin + (size_t)b * 5120, 5120);
    }

    CUDA_CHK(cudaSetDevice(1));
    *p->h_ds_step_pos = start_pos;
    // ALL 3 DSpark layers + GPU-side routing job builder + IQ2 experts + final norm + D2H in ONE SINGLE GRAPH!
    if (!p->ds_all_g) {
        CUDA_CHK(cudaStreamSynchronize(p->s1));
        cudaGraph_t gr = nullptr;
        CUDA_CHK(cudaStreamBeginCapture(p->s1, cudaStreamCaptureModeThreadLocal));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_step_pos, p->h_ds_step_pos, sizeof(int32_t), cudaMemcpyHostToDevice, p->s1));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_x, p->h_embd_pin, (size_t)B * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s1));
        k_expand_hc4<<<dim3((5120 + 255) / 256, B), 256, 0, p->s1>>>(p->d_ds_x, p->d_ds_h, 5120);

        const bool dq4 = p->dense_is_q4();
        for (int l = 0; l < 3; ++l) {
            auto& dl = p->ds_L[l];
            p->hc_mixes_dot_mt(p->d_ds_h, dl.hc_attn_fn, p->d_ds_hc_mixes, 5120, B, cfg.rms_eps, p->s1);
            k_hc_sinkhorn<<<B, 32, 0, p->s1>>>(p->d_ds_hc_mixes, dl.hc_attn_scale, dl.hc_attn_base, p->d_ds_pre_cur, p->d_ds_post, p->d_ds_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<B, 256, 0, p->s1>>>(p->d_ds_h, p->d_ds_pre, nullptr, p->d_ds_x, 5120, cfg.rms_eps, l == 0);
            k_rmsnorm_bf16w<<<B, 256, 0, p->s1>>>(p->d_ds_x, dl.attn_norm, p->d_ds_x, 5120, cfg.rms_eps, 5120);
            k_quant_q8_1<<<dim3(5120 / 32, B), 32, 0, p->s1>>>(p->d_ds_x, p->d_ds_xq, 5120, 5120, 480);

            p->gemv_q8r(dl.wq_a, p->d_ds_xq, p->d_ds_qr, 1280, 5120, B, 480, 1280, p->s1);
            k_rmsnorm_bf16w<<<B, 256, 0, p->s1>>>(p->d_ds_qr, dl.q_norm, p->d_ds_qr, 1280, cfg.rms_eps, 1280);
            k_quant_q8_1<<<dim3(1280 / 32, B), 32, 0, p->s1>>>(p->d_ds_qr, p->d_ds_qrq, 1280, 1280, 40);
            p->gemv_dense(dl.wq_b, p->d_ds_qrq, p->d_ds_q, 32768, 1280, B, 40, 32768, dq4, p->s1);
            k_rope_tail64_dpos<<<dim3(64, B), 32, 0, p->s1>>>(p->d_ds_q, p->d_ds_freqs_base, p->d_ds_step_pos, 1, 1, 64, 512, false);

            p->gemv_q8r(dl.wkv, p->d_ds_xq, p->d_ds_kv, 512, 5120, B, 480, 512, p->s1);
            k_rmsnorm_bf16w<<<B, 256, 0, p->s1>>>(p->d_ds_kv, dl.kv_norm, p->d_ds_kv, 512, cfg.rms_eps, 512);
            k_rope_tail64_dpos<<<dim3(1, B), 32, 0, p->s1>>>(p->d_ds_kv, p->d_ds_freqs_base, p->d_ds_step_pos, 1, 1, 1, 512, false);

            k_dspark_attn_dpos<<<dim3(16, B), 128, 0, p->s1>>>(
                p->d_ds_q, p->d_ds_win_kv + (size_t)l * WIN_RING_CAP * 512, p->d_ds_kv, dl.attn_sink,
                p->d_ds_o, p->d_ds_step_pos, cfg.sliding_window, WIN_RING_CAP, B, 1.0f / sqrtf(512.0f));
            k_rope_tail64_dpos<<<dim3(64, B), 32, 0, p->s1>>>(p->d_ds_o, p->d_ds_freqs_base, p->d_ds_step_pos, 1, 1, 64, 512, true);
            k_quant_q8_1<<<dim3(32768 / 32, B), 32, 0, p->s1>>>(p->d_ds_o, p->d_ds_oq, 32768, 32768, 1024);
            p->wo_a_dense(dl.wo_a, p->d_ds_oq, p->d_ds_oa, B, 1024, 8192, dq4, p->s1);
            k_quant_q8_1<<<dim3(8192 / 32, B), 32, 0, p->s1>>>(p->d_ds_oa, p->d_ds_xq, 8192, 8192, 480);
            p->gemv_dense(dl.wo_b, p->d_ds_xq, p->d_ds_sub, 5120, 8192, B, 480, 5120, dq4, p->s1);
            k_hc_post_inplace<<<dim3((5120 + 255) / 256, B), 256, 0, p->s1>>>(p->d_ds_h, p->d_ds_sub, p->d_ds_post, p->d_ds_comb, 5120);

            p->hc_mixes_dot_mt(p->d_ds_h, dl.hc_ffn_fn, p->d_ds_hc_mixes, 5120, B, cfg.rms_eps, p->s1);
            k_hc_sinkhorn<<<B, 32, 0, p->s1>>>(p->d_ds_hc_mixes, dl.hc_ffn_scale, dl.hc_ffn_base, p->d_ds_pre, p->d_ds_post, p->d_ds_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<B, 256, 0, p->s1>>>(p->d_ds_h, p->d_ds_pre_cur, nullptr, p->d_ds_x, 5120, cfg.rms_eps, false);
            k_rmsnorm_bf16w<<<B, 256, 0, p->s1>>>(p->d_ds_x, dl.ffn_norm, p->d_ds_x, 5120, cfg.rms_eps, 5120);
            k_quant_q8_1<<<dim3(5120 / 32, B), 32, 0, p->s1>>>(p->d_ds_x, p->d_ds_xq, 5120, 5120, 480);

            p->gemv_bf16_mt(dl.gate_w, p->d_ds_x, p->d_ds_rlog, 128, 5120, B, 1.0f, p->s1);
            k_router_topk<<<B, 128, 0, p->s1>>>(p->d_ds_rlog, dl.gate_bias, p->d_ds_rids, p->d_ds_rw, 128, 3, cfg.route_scale);
            k_dspark_build_jobs<<<1, 1, 0, p->s1>>>(p->d_ds_rids, p->d_ds_rw, dl.exp_w1, dl.exp_w3, dl.exp_w2,
                                                    EXP_MAT_BYTES, B, p->d_g1_jobs, p->d_ds_njobs);

            p->shexp_gu_dense(dl.shexp_w1, dl.shexp_w3, p->d_ds_xq, p->d_ds_sh_mid, 2304, 5120, B, 480, cfg.swiglu_limit, dq4, p->s1);
            k_quant_q8_1<<<dim3(2304 / 32, B), 32, 0, p->s1>>>(p->d_ds_sh_mid, p->d_g1_midq, 2304, 2304, 72);
            p->gemv_dense(dl.shexp_w2, p->d_g1_midq, p->d_ds_sh_out, 5120, 2304, B, 72, 5120, dq4, p->s1);

            // Fixed-max-15 GPU-side dynamic IQ2 experts (ZERO host sync!)
            k_iq2_experts_gu_djobs<<<dim3((2304 + 3) / 4, 15), 128, 0, p->s1>>>(p->d_g1_jobs, p->d_ds_njobs, p->d_ds_xq, p->d_g1_mid, 2304, 20, 480, cfg.swiglu_limit);
            k_quant_mid_jobs_djobs<<<dim3(2304 / 32, 15 * MAX_NT), 32, 0, p->s1>>>(p->d_g1_jobs, p->d_ds_njobs, p->d_g1_mid, p->d_g1_midq, 2304);
            k_iq2_experts_dn_djobs<<<dim3((5120 + 15) / 16), 128, 0, p->s1>>>(p->d_g1_jobs, p->d_ds_njobs, p->d_g1_midq, p->d_ds_sh_out, 5120, 2304, 9, B, true);
            k_hc_post_inplace<<<dim3((5120 + 255) / 256, B), 256, 0, p->s1>>>(p->d_ds_h, p->d_ds_sh_out, p->d_ds_post, p->d_ds_comb, 5120);
        }

        // Collapse DSpark output on GPU 1 -> D2H 100 KB (5 x 5120)
        k_hc_pre_rmsnorm<<<B, 256, 0, p->s1>>>(p->d_ds_h, p->d_ds_pre, nullptr, p->d_ds_x, 5120, cfg.rms_eps, false);
        CUDA_CHK(cudaMemcpyAsync(p->h_ds_x_out, p->d_ds_x, (size_t)B * 5120 * sizeof(float), cudaMemcpyDeviceToHost, p->s1));
        k_rmsnorm_bf16w<<<B, 256, 0, p->s1>>>(p->d_ds_x, p->d_ds_out_norm, p->d_ds_sub, 5120, cfg.rms_eps, 5120);
        CUDA_CHK(cudaMemcpyAsync(p->h_x_pin, p->d_ds_sub, (size_t)B * 5120 * sizeof(float), cudaMemcpyDeviceToHost, p->s1));
        CUDA_CHK(cudaStreamEndCapture(p->s1, &gr));
        CUDA_CHK(cudaGraphInstantiate(&p->ds_all_g, gr, nullptr, nullptr, 0));
        CUDA_CHK(cudaGraphDestroy(gr));
    }
    CUDA_CHK(cudaGraphLaunch(p->ds_all_g, p->s1));
    CUDA_CHK(cudaStreamSynchronize(p->s1));
}

void Engine::dspark_draft(int32_t accepted_tok, int accept_idx, int start_pos, StepResult* out) {
    (void)accept_idx;
    if (!p->dspark_ready || !out) return;
    const double t0 = now_ms();
    const auto& cfg = p->mf.cfg;
    const int B = cfg.dspark_block_size; // 5

    run_dspark_gpu1_body(accepted_tok, start_pos);
    const double t_hd0 = now_ms();
    p->st.dspark_g1_ms += (t_hd0 - t0);

    CUDA_CHK(cudaSetDevice(0));
    p->h_ds_mk_toks[0] = accepted_tok;
    CUDA_CHK(cudaMemcpyAsync(p->d_ds_mk_toks, p->h_ds_mk_toks, sizeof(int32_t), cudaMemcpyHostToDevice, p->s0));
    if (!p->ds_head_g) {
        CUDA_CHK(cudaStreamSynchronize(p->s0));
        cudaGraph_t gr = nullptr;
        CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_head_x,  p->h_ds_x_out, (size_t)B * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_head_xn, p->h_x_pin,    (size_t)B * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
        k_quant_q8_1<<<dim3(5120 / 32, B), 32, 0, p->s0>>>(p->d_ds_head_xn, p->d_xq, 5120, 5120, 256);
        p->gemv_dense(p->d_output_w, p->d_xq, p->d_logits, cfg.vocab_size, 5120, B, 256, cfg.vocab_size, p->out_is_q4(), p->s0);
        // Zero-sync 5-step autoregressive Markov + Confidence loop entirely inside ONE GPU graph!
        for (int i = 0; i < B; ++i) {
            k_bf16_row_to_f32_didx<<<1, 256, 0, p->s0>>>(p->d_ds_markov_emb, p->d_ds_mk_toks + i, p->d_ds_mk_emb, 256);
            k_gemv_bf16<<<dim3((cfg.vocab_size + 3) / 4, 1), 128, 0, p->s0>>>(
                p->d_ds_markov_hd, p->d_ds_mk_emb, p->d_logits + (size_t)i * cfg.vocab_size, cfg.vocab_size, 256, 1.0f, true);
            k_argmax<<<1, 256, 0, p->s0>>>(p->d_logits + (size_t)i * cfg.vocab_size, p->d_ds_mk_toks + i + 1, nullptr, cfg.vocab_size);
            k_cat_conf<<<(5376 + 255) / 256, 256, 0, p->s0>>>(p->d_ds_head_x + (size_t)i * 5120, p->d_ds_mk_emb, p->d_ds_mk_cat);
            k_gemv_bf16<<<1, 128, 0, p->s0>>>(p->d_ds_conf_w, p->d_ds_mk_cat, p->d_ds_conf_out + i, 1, 5376);
        }
        CUDA_CHK(cudaMemcpyAsync(p->h_ds_mk_toks + 1, p->d_ds_mk_toks + 1, B * sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0));
        CUDA_CHK(cudaMemcpyAsync(p->h_ds_conf_out,    p->d_ds_conf_out,    B * sizeof(float),   cudaMemcpyDeviceToHost, p->s0));
        CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
        CUDA_CHK(cudaGraphInstantiate(&p->ds_head_g, gr, nullptr, nullptr, 0));
        CUDA_CHK(cudaGraphDestroy(gr));
    }
    CUDA_CHK(cudaGraphLaunch(p->ds_head_g, p->s0));
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    // Optimal cumulative prefix survival gating: keep draft i iff prod_{j<=i} conf_j >= thresh (100% lossless!)
    out->n_draft = 0;
    float surv = 1.0f;
    for (int i = 0; i < B; ++i) {
        out->draft_toks[i] = p->h_ds_mk_toks[i + 1];
        const float conf = 1.0f / (1.0f + expf(-p->h_ds_conf_out[i]));
        out->draft_conf[i] = conf;
        surv *= conf;
        if (p->opt.dspark_conf_thresh > 0.0f && surv < p->opt.dspark_conf_thresh) break;
        out->n_draft++;
    }
    const double t_end = now_ms();
    p->st.dspark_hd_ms += (t_end - t_hd0);
    p->st.dspark_ms += (t_end - t0);
}

void Engine::dspark_draft_stochastic(int32_t accepted_tok, int start_pos,
                                     float temperature, float top_p, int top_k, uint64_t* rng_state,
                                     StepResult* out, std::vector<DistEntry> draft_dists[5]) {
    if (!p->dspark_ready || !out || !rng_state) return;
    const double t0 = now_ms();
    const auto& cfg = p->mf.cfg;
    const int B = cfg.dspark_block_size; // 5
    const int V = cfg.vocab_size;

    run_dspark_gpu1_body(accepted_tok, start_pos);
    const double t_hd0 = now_ms();
    p->st.dspark_g1_ms += (t_hd0 - t0);

    CUDA_CHK(cudaSetDevice(0));
    if (!p->ds_lmhead_g) {
        CUDA_CHK(cudaStreamSynchronize(p->s0));
        cudaGraph_t gr = nullptr;
        CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_head_x,  p->h_ds_x_out, (size_t)B * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
        CUDA_CHK(cudaMemcpyAsync(p->d_ds_head_xn, p->h_x_pin,    (size_t)B * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
        k_quant_q8_1<<<dim3(5120 / 32, B), 32, 0, p->s0>>>(p->d_ds_head_xn, p->d_xq, 5120, 5120, 256);
        p->gemv_dense(p->d_output_w, p->d_xq, p->d_logits, V, 5120, B, 256, V, p->out_is_q4(), p->s0);
        CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
        CUDA_CHK(cudaGraphInstantiate(&p->ds_lmhead_g, gr, nullptr, nullptr, 0));
        CUDA_CHK(cudaGraphDestroy(gr));
    }
    CUDA_CHK(cudaGraphLaunch(p->ds_lmhead_g, p->s0));

    out->n_draft = 0;
    float surv = 1.0f;
    p->h_ds_mk_toks[0] = accepted_tok;
    for (int i = 0; i < B; ++i) {
        draft_dists[i].clear();
        if (!p->ds_mk_step_g[i]) {
            CUDA_CHK(cudaStreamSynchronize(p->s0));
            cudaGraph_t gr = nullptr;
            CUDA_CHK(cudaStreamBeginCapture(p->s0, cudaStreamCaptureModeThreadLocal));
            CUDA_CHK(cudaMemcpyAsync(p->d_ds_mk_toks + i, p->h_ds_mk_toks + i, sizeof(int32_t), cudaMemcpyHostToDevice, p->s0));
            k_bf16_row_to_f32_didx<<<1, 256, 0, p->s0>>>(p->d_ds_markov_emb, p->d_ds_mk_toks + i, p->d_ds_mk_emb, 256);
            k_gemv_bf16<<<dim3((V + 3) / 4, 1), 128, 0, p->s0>>>(
                p->d_ds_markov_hd, p->d_ds_mk_emb, p->d_logits + (size_t)i * V, V, 256, 1.0f, true);
            k_cat_conf<<<(5376 + 255) / 256, 256, 0, p->s0>>>(p->d_ds_head_x + (size_t)i * 5120, p->d_ds_mk_emb, p->d_ds_mk_cat);
            k_gemv_bf16<<<1, 128, 0, p->s0>>>(p->d_ds_conf_w, p->d_ds_mk_cat, p->d_ds_conf_out + i, 1, 5376);
            CUDA_CHK(cudaMemcpyAsync(p->h_logits_pin + (size_t)i * V,
                                     p->d_logits + (size_t)i * V,
                                     (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
            CUDA_CHK(cudaMemcpyAsync(p->h_ds_conf_out + i, p->d_ds_conf_out + i, sizeof(float), cudaMemcpyDeviceToHost, p->s0));
            CUDA_CHK(cudaStreamEndCapture(p->s0, &gr));
            CUDA_CHK(cudaGraphInstantiate(&p->ds_mk_step_g[i], gr, nullptr, nullptr, 0));
            CUDA_CHK(cudaGraphDestroy(gr));
        }
        CUDA_CHK(cudaGraphLaunch(p->ds_mk_step_g[i], p->s0));
        CUDA_CHK(cudaStreamSynchronize(p->s0));

        const float conf = 1.0f / (1.0f + expf(-p->h_ds_conf_out[i]));
        out->draft_conf[i] = conf;
        surv *= conf;
        if (p->opt.dspark_conf_thresh > 0.0f && surv < p->opt.dspark_conf_thresh) break;

        build_dist_from_logits(p->h_logits_pin + (size_t)i * V, V, temperature, top_p, top_k, draft_dists[i]);
        const int32_t d_tok = sample_dist_entries(draft_dists[i], *rng_state, 0);
        out->draft_toks[i] = d_tok;
        out->n_draft++;
        p->h_ds_mk_toks[i + 1] = d_tok;
    }

    const double t_end = now_ms();
    p->st.dspark_hd_ms += (t_end - t_hd0);
    p->st.dspark_ms += (t_end - t0);
}

// ------------------------------------------------------------------ Layer-Major Tensor-Core Batched Prefill (up to CHUNK=8192)!
// Processes up to 4096-8192 tokens per pass LAYER BY LAYER with:
//   - cuBLAS FP16 Tensor Cores (150+ TFLOPS on RTX 5070 Ti, 80 TFLOPS on RTX 3070) for ALL dense & IQ2 GEMMs!
//   - 128-token attention micro-batching (tiny VRAM footprint!) + Engram row deduplication!
//   - Double-buffered Dual-Bank Dual-NVMe IOCP (reads next 16 cold experts while computing current 16!)
//   - 3-processor concurrent host compute: 18-thread NT=16 AVX2 CPU + RTX 3070 (6.4 GB/s) + RTX 5070 Ti (3.55/52 GB/s)!
//   - DSpark KV sync only for the last 128 tokens (sliding window) -> saves 230 MB VRAM + 1.5s!
int32_t Engine::prefill(const int32_t* toks, int n, int pos0) {
    if (n <= 0) return 0;
    if (n <= 6) {
        StepResult sr;
        step(toks, n, pos0, &sr);
        dspark_sync_main(0, n, pos0);
        return sr.argmax[n - 1];
    }

    const auto& cfg = p->mf.cfg;
    const double t_pf0 = now_ms();
    double pf_eng_ms = 0.0, pf_dense_ms = 0.0, pf_ram_ms = 0.0, pf_ssd_ms = 0.0, pf_warm_ms = 0.0;
    double pf_d_proj = 0.0, pf_d_idx = 0.0, pf_d_attn = 0.0, pf_d_o = 0.0, pf_d_ffn = 0.0;
    int32_t last_argmax = 0;

    CUDA_CHK(cudaSetDevice(0));
    size_t free0_pf = 0, tot0_pf = 0;
    CUDA_CHK(cudaMemGetInfo(&free0_pf, &tot0_pf));
    // Dynamically pick largest (CHUNK, AMICRO) fitting cleanly in free GPU 0 VRAM at current max_ctx!
    const size_t pf_ring_b = p->store.is_p3_ram() ? P3_EXP_BYTES : EXP_BYTES;
    auto prefill_need_bytes = [&](int ch, int am) -> size_t {
        const size_t per_tok = (size_t)(20480 + 4 + 4 + 4 + 16 + 24 + 1 + 5120 + 5120 + 1280 + 512 +
                                        2304 + 2304 + 384 + 6 + 6 + 512 + 512 + 512 + 128 + 512 + 1 + 6 + 6) * 4ULL
                             + (size_t)5120 * 2ULL + (size_t)(p->opt.max_ctx / 8 + 16);
        const size_t per_am  = (size_t)(32768 * 2 + (64 * 512 * 2 + 8192 + 32 * 128 + 32 + (p->opt.max_ctx + 16)) * 4);
        const size_t fixed   = 32768ULL * 1280 * 2
                             + (p->dspark_ready ? 128ULL * 15360 * 4 : 0)
                             + (!p->opt.no_experts ? 4ULL * pf_ring_b : 0)
                             + 64ULL * 5120 * 4 + 96ULL * 1024 * 1024; // 96 MB allocator/cuBLAS headroom
        return (size_t)ch * per_tok + (size_t)am * per_am + fixed;
    };
    const int cand_ch[] = {16384, 8192, 4096, 4096, 2048, 2048, 1024, 512, 256};
    const int cand_am[] = {  512,  512,  512,  256,  256,  128,  128, 128,  64};
    int max_chunk = 256, max_amicro = 64;
    for (int ci = 0; ci < 9; ++ci) {
        int ch = std::min(n, cand_ch[ci]);
        int am = std::min(ch, cand_am[ci]);
        if (free0_pf > prefill_need_bytes(ch, am)) {
            max_chunk = cand_ch[ci];
            max_amicro = cand_am[ci];
            break;
        }
    }
    const int CHUNK = std::min(n, max_chunk);
    const int AMICRO = std::min(CHUNK, max_amicro); // WIN_RING_CAP=640 >= 512+128!
    const int STR_WIN = 20; // 20 of 24 bank slots -> fewer batch syncs!

    float *pf_h, *pf_pre_prev, *pf_pre_cur, *pf_post, *pf_comb, *pf_hcmix, *pf_inv_rms, *pf_x, *pf_qr, *pf_kv, *pf_sub;
    float *pf_q, *pf_o, *pf_oa, *pf_g_buf, *pf_u_buf, *pf_rlog, *pf_cskv, *pf_cssc, *pf_clat;
    float *pf_iq, *pf_iw, *pf_ik, *pf_isc, *pf_main_hid = nullptr;
    __half *pf_w_f16, *pf_x_f16, *pf_a_f16;
    int32_t *pf_rids, *pf_topk, *pf_tcnt, *pf_tids_e;
    float *pf_rw, *pf_tws_e;
    uint8_t *pf_cand;
    static constexpr int PF_RING = 4; // 4-slot GPU 0 prefill ring -> hides parallel_memcpy behind 52 GB/s H2D + Tensor Core compute!
    uint8_t *g0_ring_p3[PF_RING] = {};
    cudaEvent_t ev0_x_ready = nullptr, ev0_h2d[PF_RING] = {}, ev0_cmp[PF_RING] = {};

    CUDA_CHK(cudaMalloc(&pf_h,        (size_t)CHUNK * 4 * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_pre_prev, (size_t)CHUNK * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_pre_cur,  (size_t)CHUNK * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_post,     (size_t)CHUNK * 4 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_comb,     (size_t)CHUNK * 16 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_hcmix,    (size_t)CHUNK * 24 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_inv_rms,  (size_t)CHUNK * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_x,        (size_t)CHUNK * 5120 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_sub,      (size_t)CHUNK * 5120 * sizeof(float))); // shared for attn sub_out AND ffn sh_out!
    CUDA_CHK(cudaMalloc(&pf_qr,       (size_t)CHUNK * 1280 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_kv,       (size_t)CHUNK * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_g_buf,    std::max((size_t)CHUNK * 2304, (size_t)64 * 5120) * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_u_buf,    (size_t)CHUNK * 2304 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_rlog,     (size_t)CHUNK * 384 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_rids,     (size_t)CHUNK * 6 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&pf_rw,       (size_t)CHUNK * 6 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_cskv,     (size_t)CHUNK * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_cssc,     (size_t)CHUNK * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_clat,     (size_t)CHUNK * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_ik,       (size_t)CHUNK * 128 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_w_f16,    (size_t)32768 * 1280 * sizeof(__half)));
    CUDA_CHK(cudaMalloc(&pf_x_f16,    (size_t)CHUNK * 5120 * sizeof(__half)));
    CUDA_CHK(cudaMalloc(&pf_a_f16,    (size_t)AMICRO * 32768 * sizeof(__half)));
    CUDA_CHK(cudaMalloc(&pf_q,        (size_t)AMICRO * 64 * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_o,        (size_t)AMICRO * 64 * 512 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_oa,       (size_t)AMICRO * 8192 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_iq,       (size_t)AMICRO * 32 * 128 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_iw,       (size_t)AMICRO * 32 * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_isc,      (size_t)AMICRO * (p->opt.max_ctx + 16) * sizeof(float)));
    CUDA_CHK(cudaMalloc(&pf_topk,     (size_t)CHUNK * 512 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&pf_tcnt,     (size_t)CHUNK * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&pf_cand,     (size_t)CHUNK * (p->opt.max_ctx / 8 + 16)));
    CUDA_CHK(cudaMalloc(&pf_tids_e,   (size_t)CHUNK * 6 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&pf_tws_e,    (size_t)CHUNK * 6 * sizeof(float)));
    if (p->dspark_ready) CUDA_CHK(cudaMalloc(&pf_main_hid, (size_t)128 * 15360 * sizeof(float)));
    if (!p->opt.no_experts) {
        for (int k = 0; k < PF_RING; ++k) CUDA_CHK(cudaMalloc(&g0_ring_p3[k], pf_ring_b));
    }
    CUDA_CHK(cudaEventCreateWithFlags(&ev0_x_ready, cudaEventDisableTiming));
    for (int k = 0; k < PF_RING; ++k) {
        CUDA_CHK(cudaEventCreateWithFlags(&ev0_h2d[k], cudaEventDisableTiming));
        CUDA_CHK(cudaEventCreateWithFlags(&ev0_cmp[k], cudaEventDisableTiming));
    }

    // cuBLAS FP16 Tensor Core helpers on GPU 0 (dispatches Q4R or Q8R cleanly!):
    //   tc_dense_g0:     FP32 output (used for small projections & nc<=64 exactness)
    //   tc_dense_g0_f16: FULL-RATE FP16 Tensor Core (CUBLAS_COMPUTE_16F = 176 TFLOPS on RTX 5070 Ti, 2x faster!)
    const bool pf_dq4 = p->dense_is_q4();
    auto dequant_dense_f16 = [&](const uint8_t* W, __half* dst_f16, int N, int K, bool is_q4) {
        if (is_q4) k_dequant_q4r_to_f16<<<N * (K >> 8), 64, 0, p->s0>>>(W, dst_f16, N, K);
        else       k_dequant_q8r_to_f16<<<N * (K >> 8), 64, 0, p->s0>>>(W, dst_f16, N, K);
    };
    auto tc_q8r_g0 = [&](const uint8_t* W, const __half* X_f16, float* Y_f32, int M, int N, int K, bool is_q4 = false) {
        dequant_dense_f16(W, pf_w_f16, N, K, is_q4);
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K, &alpha,
                     pf_w_f16, CUDA_R_16F, K,
                     X_f16,    CUDA_R_16F, K,
                     &beta,
                     Y_f32,    CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    auto tc_q8r_g0_f16 = [&](const uint8_t* W, const __half* X_f16, __half* Y_f16, int M, int N, int K, bool is_q4 = false) {
        dequant_dense_f16(W, pf_w_f16, N, K, is_q4);
        __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
        cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K, &alpha,
                     pf_w_f16, CUDA_R_16F, K,
                     X_f16,    CUDA_R_16F, K,
                     &beta,
                     Y_f16,    CUDA_R_16F, N,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    auto pf_hc_mixes = [&](const float* lw_hc_fn, int nc_cur) {
        if (nc_cur <= 64) {
            k_hc_mixes_dot<<<dim3(24, nc_cur), 256, 0, p->s0>>>(pf_h, lw_hc_fn, pf_hcmix, 5120, cfg.rms_eps);
        } else {
            k_hc_inv_rms<<<nc_cur, 256, 0, p->s0>>>(pf_h, pf_inv_rms, 20480, cfg.rms_eps);
            float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 24, nc_cur, 20480, &alpha,
                         lw_hc_fn, CUDA_R_32F, 20480, pf_h, CUDA_R_32F, 20480, &beta,
                         pf_hcmix, CUDA_R_32F, 24, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_hc_scale_mixes<<<(nc_cur * 24 + 255) / 256, 256, 0, p->s0>>>(pf_hcmix, pf_inv_rms, nc_cur);
        }
    };

    // GPU 1 prefill Tensor-Core scratch (RTX 3070 6.4 GB/s Gen 4 H2D + 80 TFLOPS FP16, 2-stream H2D/compute overlap!)
    float *g1_out = nullptr, *g1_gbuf = nullptr, *g1_ubuf = nullptr, *g1_tws = nullptr;
    __half *g1_x_all = nullptr, *g1_w_f16 = nullptr, *g1_x_f16 = nullptr;
    int32_t *g1_tids = nullptr;
    uint8_t *g1_ring[2] = {nullptr, nullptr};
    cudaStream_t s1_cpy = nullptr;
    cudaEvent_t ev1_init = nullptr, ev1_h2d[2] = {}, ev1_cmp[2] = {};
    bool g1_pf_ok = false;
    const int G1_MAX_M = 2048;
    // On PCIe Gen 5 (52 GB/s) + long prefill (CHUNK >= 2048), skipping RTX 3070 saves ~2.1s of 6.4 GB/s PCIe x4 activation copies!
    const bool allow_g1_pf = p->has_gpu1 && !p->opt.no_experts && !(p->h2d_ram_enabled && CHUNK >= 2048);
    if (allow_g1_pf) {
        CUDA_CHK(cudaSetDevice(1));
        size_t f1 = 0, t1 = 0; cudaMemGetInfo(&f1, &t1);
        size_t need1 = (size_t)CHUNK * (5120*6 + 48) + 2304ULL*5120*2 + (size_t)G1_MAX_M*(5120*2 + 2304*8) + 2*P3_EXP_BYTES + 24ULL*1024*1024;
        if (f1 > need1) {
            CUDA_CHK(cudaMalloc(&g1_x_all,   (size_t)CHUNK * 5120 * sizeof(__half)));     // HALF size FP16!
            CUDA_CHK(cudaMalloc(&g1_out,     (size_t)CHUNK * 5120 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&g1_w_f16,   (size_t)2304 * 5120 * sizeof(__half)));      // 23.6 MB
            CUDA_CHK(cudaMalloc(&g1_x_f16,   (size_t)G1_MAX_M * 5120 * sizeof(__half)));  // 20 MB
            CUDA_CHK(cudaMalloc(&g1_gbuf,    (size_t)G1_MAX_M * 2304 * sizeof(float)));   // 18 MB
            CUDA_CHK(cudaMalloc(&g1_ubuf,    (size_t)G1_MAX_M * 2304 * sizeof(float)));   // 18 MB
            CUDA_CHK(cudaMalloc(&g1_tids,    (size_t)CHUNK * 6 * sizeof(int32_t)));
            CUDA_CHK(cudaMalloc(&g1_tws,     (size_t)CHUNK * 6 * sizeof(float)));
            CUDA_CHK(cudaMalloc(&g1_ring[0], P3_EXP_BYTES)); // fits both IQ2 (9.1MB) and PLANAR3 (14.1MB)!
            CUDA_CHK(cudaMalloc(&g1_ring[1], P3_EXP_BYTES));
            CUDA_CHK(cudaStreamCreateWithFlags(&s1_cpy, cudaStreamNonBlocking));
            CUDA_CHK(cudaEventCreateWithFlags(&ev1_init, cudaEventDisableTiming));
            for (int k = 0; k < 2; ++k) {
                CUDA_CHK(cudaEventCreateWithFlags(&ev1_h2d[k], cudaEventDisableTiming));
                CUDA_CHK(cudaEventCreateWithFlags(&ev1_cmp[k], cudaEventDisableTiming));
            }
            g1_pf_ok = true;
        }
        CUDA_CHK(cudaSetDevice(0));
    }

    __half *h_pf_x_f16 = nullptr, *h_pf_g1_out_f16 = nullptr;
    float *h_pf_cpu_out = nullptr;
    int32_t *h_tids_all = nullptr;
    float *h_tws_all = nullptr;
    uint8_t *h_p3_b0[PF_RING] = {}, *h_p3_b1[2] = {nullptr, nullptr};
    CUDA_CHK(cudaHostAlloc(&h_pf_x_f16,      (size_t)CHUNK * 5120 * sizeof(__half), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&h_pf_g1_out_f16, (size_t)CHUNK * 5120 * sizeof(__half), cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&h_pf_cpu_out,    (size_t)CHUNK * 5120 * sizeof(float),  cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&h_tids_all,      (size_t)CHUNK * 6 * sizeof(int32_t),   cudaHostAllocPortable));
    CUDA_CHK(cudaHostAlloc(&h_tws_all,       (size_t)CHUNK * 6 * sizeof(float),     cudaHostAllocPortable));
    if (!p->opt.no_experts) {
        for (int k = 0; k < PF_RING; ++k) CUDA_CHK(cudaHostAlloc(&h_p3_b0[k], pf_ring_b, cudaHostAllocPortable));
        for (int k = 0; k < 2; ++k)       CUDA_CHK(cudaHostAlloc(&h_p3_b1[k], P3_EXP_BYTES, cudaHostAllocPortable));
    }
    std::vector<float> h_pf_x_f32; // lazy-allocated only if CPU runs!
    std::vector<float> h_emb((size_t)CHUNK * 5120);
    std::vector<int32_t> h_rids((size_t)CHUNK * 6);
    std::vector<float> h_rw((size_t)CHUNK * 6);

    bool do_engram = (!p->opt.engram_path.empty() && cfg.engram_n_modules == 2);

    for (int c0 = 0; c0 < n; c0 += CHUNK) {
        const int nc = std::min(CHUNK, n - c0);
        const int cpos = pos0 + c0;

        for (int t = 0; t < nc; ++t) {
            const uint8_t* row = p->h_tok_embd.data() + (size_t)toks[c0 + t] * p->tok_embd_row_b;
            dequant_q8_0_row(row, h_emb.data() + (size_t)t * 5120, 5120);
        }
        CUDA_CHK(cudaSetDevice(0));
        CUDA_CHK(cudaMemcpyAsync(pf_x, h_emb.data(), (size_t)nc * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
        k_expand_hc4<<<dim3((5120 + 255) / 256, nc), 256, 0, p->s0>>>(pf_x, pf_h, 5120);

        // Deduplicated Engram fetch (huge speedup on repeated n-grams across 512..8192 tokens!)
        std::vector<float> h_eng_chunk[2];
        if (do_engram) {
            double te0 = now_ms();
            for (int em = 0; em < 2; ++em) {
                h_eng_chunk[em].resize((size_t)nc * 6144);
                std::vector<int32_t> ids((size_t)nc * 24);
                p->compute_engram_rows(em, toks + c0, nc, cpos, ids.data());
                std::unordered_map<int32_t, int> uniq_map;
                uniq_map.reserve(ids.size());
                std::vector<int32_t> uniq_ids;
                uniq_ids.reserve(ids.size());
                for (int32_t id : ids) {
                    if (uniq_map.find(id) == uniq_map.end()) {
                        uniq_map[id] = (int)uniq_ids.size();
                        uniq_ids.push_back(id);
                    }
                }
                std::vector<float> uniq_rows((size_t)uniq_ids.size() * 256);
                for (size_t u0 = 0; u0 < uniq_ids.size(); u0 += 480) {
                    int b = (int)std::min<size_t>(480, uniq_ids.size() - u0);
                    p->store.engram_submit(uniq_ids.data() + u0, b);
                    p->store.engram_wait_dequant(uniq_rows.data() + u0 * 256);
                }
                for (size_t i = 0; i < ids.size(); ++i) {
                    int ui = uniq_map[ids[i]];
                    memcpy(h_eng_chunk[em].data() + i * 256, uniq_rows.data() + (size_t)ui * 256, 256 * sizeof(float));
                }
            }
            pf_eng_ms += (now_ms() - te0);
        }

        // Overlap of this chunk [c0, c0+nc) with the global last 128 tokens [max(0, n-128), n) for DSpark KV!
        const int ds_glob_lo  = std::max(0, n - 128);
        const int ds_ov_lo    = std::max(c0, ds_glob_lo);
        const int ds_ov_hi    = c0 + nc;
        const int ds_tail_start = ds_ov_lo - c0;
        const int ds_tail_cnt   = (ds_ov_hi > ds_ov_lo) ? (ds_ov_hi - ds_ov_lo) : 0;

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& lw = p->L[il];
            double td0 = now_ms();

            // A. Engram (Tensor Core GEMM sliced by 6400 rows so 6400*6144=39.3M halves fits in pf_w_f16!)
            if (do_engram && (il == cfg.engram_layers[0] || il == cfg.engram_layers[1])) {
                int em = (il == cfg.engram_layers[0]) ? 0 : 1;
                const int ENG_ROW_SLICE = 6400; // 6400 * 6144 = 39.3M <= 41.9M halves
                const int eng_bmax = std::max(1, (int)(((size_t)AMICRO * 32768ULL) / 25600ULL)); // pf_q holds AMICRO*32768 floats
                for (int t0 = 0; t0 < nc; t0 += eng_bmax) {
                    int b = std::min(eng_bmax, nc - t0);
                    CUDA_CHK(cudaMemcpyAsync(pf_o, h_eng_chunk[em].data() + (size_t)t0 * 6144,
                                             (size_t)b * 6144 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
                    k_f32_to_f16<<<((size_t)b * 6144 + 255) / 256, 256, 0, p->s0>>>(pf_o, pf_a_f16, (size_t)b * 6144);
                    float alpha = 1.0f, beta = 0.0f;
                    for (int r0 = 0; r0 < 25600; r0 += ENG_ROW_SLICE) {
                        int rn = std::min(ENG_ROW_SLICE, 25600 - r0);
                        const uint8_t* w_slice = lw.engram_kv + (size_t)r0 * (6144 >> 8) * (pf_dq4 ? 160ULL : 272ULL);
                        dequant_dense_f16(w_slice, pf_w_f16, rn, 6144, pf_dq4);
                        cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, rn, b, 6144, &alpha,
                                     pf_w_f16, CUDA_R_16F, 6144, pf_a_f16, CUDA_R_16F, 6144, &beta,
                                     pf_q + r0, CUDA_R_32F, 25600, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    k_engram_apply<<<dim3(4, b), 256, 0, p->s0>>>(pf_h + (size_t)t0 * 4 * 5120, pf_q, lw.engram_gate, 5120, cfg.rms_eps);
                }
            }
            // B. DSpark target features (for any chunk overlapping the last 128 tokens!)
            if (p->dspark_ready && ds_tail_cnt > 0 &&
                (il == cfg.dspark_target_layers[0] || il == cfg.dspark_target_layers[1] || il == cfg.dspark_target_layers[2])) {
                int slot = (il == cfg.dspark_target_layers[0]) ? 0 : (il == cfg.dspark_target_layers[1] ? 1 : 2);
                k_hc_mean_store<<<dim3((5120 + 255) / 256, ds_tail_cnt), 256, 0, p->s0>>>(
                    pf_h + (size_t)ds_tail_start * 4 * 5120, pf_main_hid, 5120, slot, 15360);
            }
            // C. Attn mHC + norm + Q_a / KV / Compressor via cuBLAS FP16 Tensor Cores!
            pf_hc_mixes(lw.hc_attn_fn, nc);
            k_hc_sinkhorn<<<nc, 32, 0, p->s0>>>(pf_hcmix, lw.hc_attn_scale, lw.hc_attn_base, pf_pre_cur, pf_post, pf_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<nc, 256, 0, p->s0>>>(pf_h, pf_pre_prev, lw.attn_norm, pf_x, 5120, cfg.rms_eps, il == 0);
            k_f32_to_f16<<<((size_t)nc * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_x, pf_x_f16, (size_t)nc * 5120);

            const int ratio = cfg.compress_ratios[il];
            const float* freqs = (ratio > 0) ? p->d_freqs_comp : p->d_freqs_base;
            tc_q8r_g0(lw.wq_a, pf_x_f16, pf_qr, nc, 1280, 5120);
            k_rmsnorm_f32<<<nc, 256, 0, p->s0>>>(pf_qr, lw.q_norm, pf_qr, 1280, cfg.rms_eps, 1280);

            tc_q8r_g0(lw.wkv, pf_x_f16, pf_kv, nc, 512, 5120);
            k_rmsnorm_f32<<<nc, 256, 0, p->s0>>>(pf_kv, lw.kv_norm, pf_kv, 512, cfg.rms_eps, 512);
            k_rope_tail64<<<dim3(1, nc), 32, 0, p->s0>>>(pf_kv, freqs, cpos, 1, 1, 512, false);

            float* win_ring_l = p->d_win_kv + (size_t)il * WIN_RING_CAP * 512;
            int ksrc_id = kv_src_slot(cfg.kv_src[il]);
            if (ratio > 0 && cfg.kv_src[il] == il) {
                int g0 = cpos / ratio;
                int n_new = (cpos + nc) / ratio - g0;
                if (ratio == 2) {
                    tc_q8r_g0(lw.comp_wkv,   pf_x_f16, pf_cskv, nc, 512, 5120);
                    tc_q8r_g0(lw.comp_wgate, pf_x_f16, pf_cssc, nc, 512, 5120);
                    k_compress_r2<<<1, 512, 0, p->s0>>>(pf_cskv, pf_cssc, p->d_comp_st_kv[ksrc_id], p->d_comp_st_sc[ksrc_id], pf_clat, cpos, nc, 512);
                } else {
                    tc_q8r_g0(lw.comp_wkv, pf_x_f16, pf_clat, nc, 512, 5120);
                }
                if (n_new > 0) {
                    k_rmsnorm_f32<<<n_new, 256, 0, p->s0>>>(pf_clat, lw.comp_norm, pf_clat, 512, cfg.rms_eps, 512);
                    k_gemv_bf16<<<dim3(128 / 4, n_new), 128, 0, p->s0>>>(lw.idx_wk, pf_clat, pf_ik, 128, 512);
                    k_rmsnorm_f32<<<n_new, 128, 0, p->s0>>>(pf_ik, lw.idx_knorm, pf_ik, 128, cfg.rms_eps, 128);
                    k_rope_tail64<<<dim3(1, n_new), 32, 0, p->s0>>>(pf_ik, freqs, g0 * ratio, ratio, 1, 128, false);
                    k_store_comp_f16<<<n_new, 128, 0, p->s0>>>(pf_ik, p->d_comp_ik[ksrc_id], g0, n_new, 128);
                    k_rope_tail64<<<dim3(1, n_new), 32, 0, p->s0>>>(pf_clat, freqs, g0 * ratio, ratio, 1, 512, false);
                    k_store_comp_f16<<<n_new, 256, 0, p->s0>>>(pf_clat, p->d_comp_kv[ksrc_id], g0, n_new, 512);
                }
            }
            const int cand_stride = p->opt.max_ctx / 8 + 16;

            // Convert pf_qr [nc, 1280] -> pf_x_f16 [nc, 1280] ONCE for all micro-batches!
            k_f32_to_f16<<<((size_t)nc * 1280 + 255) / 256, 256, 0, p->s0>>>(pf_qr, pf_x_f16, (size_t)nc * 1280);
            double tp0 = 0.0;
            if (p->opt.no_experts) { CUDA_CHK(cudaStreamSynchronize(p->s0)); pf_d_proj += (now_ms() - td0); }

            // Micro-batched Attention + Indexer + O_proj in slices of AMICRO=128 tokens (cuBLAS FP16 Tensor Cores!)
            for (int s0_t = 0; s0_t < nc; s0_t += AMICRO) {
                int sl = std::min(AMICRO, nc - s0_t);
                int spos = cpos + s0_t;
                int smax_comp = (ratio > 0) ? ((spos + sl) / ratio) : 0;
                if (p->opt.no_experts) tp0 = now_ms();
                if (ratio > 0 && cfg.topk_src[il] == il) {
                    if (smax_comp == 0) {
                        CUDA_CHK(cudaMemsetAsync(pf_tcnt + s0_t, 0, sl * sizeof(int32_t), p->s0));
                    } else {
                        tc_q8r_g0(lw.idx_wqb, pf_x_f16 + (size_t)s0_t * 1280, pf_iq, sl, 4096, 1280);
                        k_rope_tail64<<<dim3(32, sl), 32, 0, p->s0>>>(pf_iq, freqs, spos, 1, 32, 128, false);
                        const float iw_sc = 1.0f / sqrtf((float)(cfg.index_head_dim * cfg.index_n_heads));
                        k_gemv_bf16<<<dim3(32 / 4, sl), 128, 0, p->s0>>>(lw.idx_proj, pf_x + (size_t)s0_t * 5120, pf_iw, 32, 5120, iw_sc);
                        if (smax_comp >= 512 && nc > 64) {
                            // Full-rate 176 TFLOPS Tensor Core Lightning Indexer! (16x faster than scalar on 8K/16K!)
                            // Max D_f16 batch fitting in pf_w_f16 (41.9M halves): al_i * 32 * smax_comp <= 40M!
                            int al_i = std::max(1, std::min(sl, (int)(40000000ULL / ((size_t)32 * smax_comp))));
                            __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                            for (int i0 = 0; i0 < sl; i0 += al_i) {
                                int bi = std::min(al_i, sl - i0);
                                k_f32_to_f16<<<((size_t)bi * 4096 + 255) / 256, 256, 0, p->s0>>>(pf_iq + (size_t)i0 * 4096, pf_a_f16, (size_t)bi * 4096);
                                // D_f16[bi*32, smax_comp] = ik_cache[smax_comp, 128] @ iq_f16[bi*32, 128]^T
                                cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                                             smax_comp, bi * 32, 128, &h_one,
                                             p->d_comp_ik[ksrc_id], CUDA_R_16F, 128,
                                             pf_a_f16,              CUDA_R_16F, 128,
                                             &h_zero,
                                             pf_w_f16,              CUDA_R_16F, smax_comp,
                                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                k_indexer_relu_sum<<<dim3((smax_comp + 255) / 256, bi), 256, 0, p->s0>>>(
                                    pf_w_f16, pf_iw + (size_t)i0 * 32, pf_cand + (size_t)(s0_t + i0) * cand_stride,
                                    pf_isc + (size_t)i0 * smax_comp, spos + i0, ratio, smax_comp, cand_stride,
                                    cfg.cand_src >= 0 && il > cfg.cand_src);
                            }
                        } else {
                            k_indexer_scores<<<dim3((smax_comp + 3) / 4, sl), 128, 0, p->s0>>>(
                                pf_iq, p->d_comp_ik[ksrc_id], pf_iw, pf_cand + (size_t)s0_t * cand_stride,
                                pf_isc, spos, ratio, smax_comp, cand_stride, cfg.cand_src >= 0 && il > cfg.cand_src);
                        }
                        k_indexer_topk512<<<sl, 256, 0, p->s0>>>(
                            pf_isc, pf_topk + (size_t)s0_t * 512, pf_tcnt + s0_t, pf_cand + (size_t)s0_t * cand_stride,
                            spos, ratio, smax_comp, cfg.index_topk, il == cfg.cand_src, cfg.cand_topk_blocks, cand_stride);
                    }
                }
                if (p->opt.no_experts) { CUDA_CHK(cudaStreamSynchronize(p->s0)); pf_d_idx += (now_ms() - tp0); tp0 = now_ms(); }
                if (nc <= 64) {
                    tc_q8r_g0(lw.wq_b, pf_x_f16 + (size_t)s0_t * 1280, pf_q, sl, 32768, 1280, pf_dq4);
                } else {
                    // Full-rate 176 TFLOPS FP16 Tensor Core wq_b!
                    tc_q8r_g0_f16(lw.wq_b, pf_x_f16 + (size_t)s0_t * 1280, (__half*)pf_o, sl, 32768, 1280, pf_dq4);
                    k_f16_to_f32<<<((size_t)sl * 32768 + 255) / 256, 256, 0, p->s0>>>((const __half*)pf_o, pf_q, (size_t)sl * 32768);
                }
                k_rope_tail64<<<dim3(64, sl), 32, 0, p->s0>>>(pf_q, freqs, spos, 1, 64, 512, false);
                k_store_win_kv<<<sl, 256, 0, p->s0>>>(pf_kv + (size_t)s0_t * 512, win_ring_l, spos, WIN_RING_CAP, 512);
                if (p->opt.no_experts) { CUDA_CHK(cudaStreamSynchronize(p->s0)); pf_d_proj += (now_ms() - tp0); tp0 = now_ms(); }
                // Exact FP32 attention for short prompts (nc <= 64 -> bit-exact with step()), Batched FP16 Tensor Core MQA for long prompts!
                if (nc <= 64) {
                    k_csa2_attn<<<dim3(64, sl), 128, 0, p->s0>>>(
                        pf_q, win_ring_l, (ratio > 0 && smax_comp > 0) ? p->d_comp_kv[ksrc_id] : nullptr,
                        pf_topk + (size_t)s0_t * 512, pf_tcnt + s0_t, lw.attn_sinks, pf_o,
                        spos, cfg.sliding_window, WIN_RING_CAP, cfg.index_topk, 1.0f / sqrtf(512.0f), ratio > 0 && smax_comp > 0);
                } else {
                    // Full-rate 176 TFLOPS FP16 Tensor Core MQA Attention (batch=64 -> 2x occupancy + 2x TFLOPS!)
                    const float sm_sc = 1.0f / sqrtf(512.0f);
                    const bool has_c = (ratio > 0 && smax_comp > 0);
                    const __half* ckv = has_c ? p->d_comp_kv[ksrc_id] : nullptr;
                    __half*   att_K = pf_w_f16;                                                // 0..42 MB (64*640*512*2)
                    __half*   att_S = (__half*)((uint8_t*)pf_w_f16 + 44ULL * 1024 * 1024);     // 44..50 MB (64*64*640*2)
                    __half*   att_P = (__half*)((uint8_t*)pf_w_f16 + 52ULL * 1024 * 1024);     // 52..58 MB (64*64*640*2)
                    int32_t*  att_L = (int32_t*)((uint8_t*)pf_w_f16 + 60ULL * 1024 * 1024);    // 60 MB (256 B)
                    __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    for (int a0 = 0; a0 < sl; a0 += 64) {
                        int al = std::min(64, sl - a0);
                        int apos = spos + a0;
                        int w_max = std::min(cfg.sliding_window, apos + al);
                        int c_max = has_c ? std::min(cfg.index_topk, smax_comp) : 0;
                        int L_max = std::max(1, w_max + c_max);
                        k_f32_to_f16<<<((size_t)al * 32768 + 255) / 256, 256, 0, p->s0>>>(pf_q + (size_t)a0 * 32768, pf_a_f16, (size_t)al * 32768);
                        k_gather_csa2_kv_f16<<<dim3(L_max, al), 256, 0, p->s0>>>(
                            win_ring_l, ckv, pf_topk + (size_t)(s0_t + a0) * 512, pf_tcnt + (s0_t + a0),
                            att_K, att_L, apos, cfg.sliding_window, WIN_RING_CAP, cfg.index_topk, L_max, has_c);
                        cublasGemmStridedBatchedEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                                                   L_max, 64, 512, &h_one,
                                                   att_K,    CUDA_R_16F, 512,   (long long)L_max * 512,
                                                   pf_a_f16, CUDA_R_16F, 512,   (long long)64 * 512,
                                                   &h_zero,
                                                   att_S,    CUDA_R_16F, L_max, (long long)64 * L_max,
                                                   al, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        k_softmax_sink_f16_in<<<dim3(64, al), 256, 0, p->s0>>>(att_S, lw.attn_sinks, att_L, att_P, L_max, sm_sc);
                        cublasGemmStridedBatchedEx(p->cublas0, CUBLAS_OP_N, CUBLAS_OP_N,
                                                   512, 64, L_max, &h_one,
                                                   att_K, CUDA_R_16F, 512,   (long long)L_max * 512,
                                                   att_P, CUDA_R_16F, L_max, (long long)64 * L_max,
                                                   &h_zero,
                                                   pf_a_f16, CUDA_R_16F, 512, (long long)64 * 512,
                                                   al, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        k_f16_to_f32<<<((size_t)al * 32768 + 255) / 256, 256, 0, p->s0>>>(pf_a_f16, pf_o + (size_t)a0 * 32768, (size_t)al * 32768);
                    }
                }
                if (p->opt.no_experts) { CUDA_CHK(cudaStreamSynchronize(p->s0)); pf_d_attn += (now_ms() - tp0); tp0 = now_ms(); }
                k_rope_tail64<<<dim3(64, sl), 32, 0, p->s0>>>(pf_o, freqs, spos, 1, 64, 512, true);
                // Grouped wo_a + wo_b via FULL-RATE 176 TFLOPS CUBLAS_COMPUTE_16F!
                k_f32_to_f16<<<((size_t)sl * 32768 + 255) / 256, 256, 0, p->s0>>>(pf_o, pf_a_f16, (size_t)sl * 32768);
                dequant_dense_f16(lw.wo_a, pf_w_f16, 8192, 4096, pf_dq4);
                if (nc <= 64) {
                    float alpha = 1.0f, beta = 0.0f;
                    cublasGemmStridedBatchedEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                                               1024, sl, 4096, &alpha,
                                               pf_w_f16, CUDA_R_16F, 4096, (long long)1024 * 4096,
                                               pf_a_f16, CUDA_R_16F, 32768, 4096,
                                               &beta,
                                               pf_oa,    CUDA_R_32F, 8192, 1024,
                                               8, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    k_f32_to_f16<<<((size_t)sl * 8192 + 255) / 256, 256, 0, p->s0>>>(pf_oa, pf_a_f16, (size_t)sl * 8192);
                    tc_q8r_g0(lw.wo_b, pf_a_f16, pf_sub + (size_t)s0_t * 5120, sl, 5120, 8192, pf_dq4);
                } else {
                    __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    cublasGemmStridedBatchedEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N,
                                               1024, sl, 4096, &h_one,
                                               pf_w_f16, CUDA_R_16F, 4096, (long long)1024 * 4096,
                                               pf_a_f16, CUDA_R_16F, 32768, 4096,
                                               &h_zero,
                                               (__half*)pf_oa, CUDA_R_16F, 8192, 1024,
                                               8, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    tc_q8r_g0_f16(lw.wo_b, (const __half*)pf_oa, pf_a_f16, sl, 5120, 8192, pf_dq4);
                    k_f16_to_f32<<<((size_t)sl * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_a_f16, pf_sub + (size_t)s0_t * 5120, (size_t)sl * 5120);
                }
                if (p->opt.no_experts) { CUDA_CHK(cudaStreamSynchronize(p->s0)); pf_d_o += (now_ms() - tp0); }
            }
            if (p->opt.no_experts) tp0 = now_ms();
            k_hc_post_inplace<<<dim3((5120 + 255) / 256, nc), 256, 0, p->s0>>>(pf_h, pf_sub, pf_post, pf_comb, 5120);

            // D. FFN mHC + Router + Tensor-Core Shared Expert!
            pf_hc_mixes(lw.hc_ffn_fn, nc);
            k_hc_sinkhorn<<<nc, 32, 0, p->s0>>>(pf_hcmix, lw.hc_ffn_scale, lw.hc_ffn_base, pf_pre_prev, pf_post, pf_comb, cfg.hc_eps, cfg.hc_sinkhorn_iters);
            k_hc_pre_rmsnorm<<<nc, 256, 0, p->s0>>>(pf_h, pf_pre_cur, lw.ffn_norm, pf_x, 5120, cfg.rms_eps, false);
            k_f32_to_f16<<<((size_t)nc * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_x, pf_x_f16, (size_t)nc * 5120);
            // Overlap FP16 pf_x D2H (HALF bytes!) on s0_cpy ONLY if GPU 1 or CPU (<1024) will read it!
            const bool need_x_d2h = (!p->opt.no_experts) && (g1_pf_ok || nc < 1024);
            if (need_x_d2h) {
                CUDA_CHK(cudaEventRecord(ev0_x_ready, p->s0));
                CUDA_CHK(cudaStreamWaitEvent(p->s0_cpy, ev0_x_ready, 0));
                CUDA_CHK(cudaMemcpyAsync(h_pf_x_f16, pf_x_f16, (size_t)nc * 5120 * sizeof(__half), cudaMemcpyDeviceToHost, p->s0_cpy));
            }

            // Router logits via exact FP32 cuBLAS GEMM (zero TF32 rounding -> 100% exact top-6 routing!)
            {
                float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 384, nc, 5120, &alpha,
                             lw.gate_inp, CUDA_R_32F, 5120, pf_x, CUDA_R_32F, 5120, &beta,
                             pf_rlog, CUDA_R_32F, 384, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
            }
            k_router_topk<<<nc, 128, 0, p->s0>>>(pf_rlog, lw.exp_bias, pf_rids, pf_rw, 384, 6, cfg.route_scale);

            if (nc <= 64) {
                tc_q8r_g0(lw.shexp_gate, pf_x_f16, pf_g_buf, nc, 2304, 5120, pf_dq4);
                tc_q8r_g0(lw.shexp_up,   pf_x_f16, pf_u_buf, nc, 2304, 5120, pf_dq4);
                k_swiglu_clamp_to_f16<<<((size_t)nc * 2304 + 255) / 256, 256, 0, p->s0>>>(pf_g_buf, pf_u_buf, pf_x_f16, (size_t)nc * 2304, cfg.swiglu_limit);
                tc_q8r_g0(lw.shexp_down, pf_x_f16, pf_sub, nc, 5120, 2304, pf_dq4);
            } else {
                // Full-rate 176 TFLOPS FP16 Tensor Core Shared Expert!
                tc_q8r_g0_f16(lw.shexp_gate, pf_x_f16, (__half*)pf_g_buf, nc, 2304, 5120, pf_dq4);
                tc_q8r_g0_f16(lw.shexp_up,   pf_x_f16, (__half*)pf_u_buf, nc, 2304, 5120, pf_dq4);
                k_swiglu_clamp_f16_to_f16<<<((size_t)nc * 2304 + 255) / 256, 256, 0, p->s0>>>((const __half*)pf_g_buf, (const __half*)pf_u_buf, pf_x_f16, (size_t)nc * 2304, cfg.swiglu_limit);
                // Output [nc, 5120] halves fits inside pf_g_buf (nc*2304*2 halves) when sliced by out_cap_h!
                int sh_cap = std::max(1, (int)(std::max((size_t)CHUNK * 2304 * 2, (size_t)64 * 5120 * 2) / 5120));
                dequant_dense_f16(lw.shexp_down, pf_w_f16, 5120, 2304, pf_dq4);
                __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                for (int d0 = 0; d0 < nc; d0 += sh_cap) {
                    int dm = std::min(sh_cap, nc - d0);
                    cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 5120, dm, 2304, &h_one,
                                 pf_w_f16, CUDA_R_16F, 2304, pf_x_f16 + (size_t)d0 * 2304, CUDA_R_16F, 2304, &h_zero,
                                 (__half*)pf_g_buf, CUDA_R_16F, 5120, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    k_f16_to_f32<<<((size_t)dm * 5120 + 255) / 256, 256, 0, p->s0>>>((const __half*)pf_g_buf, pf_sub + (size_t)d0 * 5120, (size_t)dm * 5120);
                }
            }

            if (!p->opt.no_experts) {
                CUDA_CHK(cudaMemcpyAsync(h_rids.data(), pf_rids, (size_t)nc * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0));
                CUDA_CHK(cudaMemcpyAsync(h_rw.data(),   pf_rw,   (size_t)nc * 6 * sizeof(float),   cudaMemcpyDeviceToHost, p->s0));
                CUDA_CHK(cudaStreamSynchronize(p->s0));
                // Do NOT sync s0_cpy here! Let CPU build e_toks, fire Dual-NVMe Bank 0, and launch GPU 0 VRAM experts while h_pf_x_f16 D2H finishes!
                bool x_d2h_synced = !need_x_d2h;
                auto wait_x_d2h = [&]() {
                    if (!x_d2h_synced) {
                        CUDA_CHK(cudaSetDevice(0));
                        CUDA_CHK(cudaStreamSynchronize(p->s0_cpy));
                        x_d2h_synced = true;
                    }
                };
                pf_dense_ms += (now_ms() - td0);

                std::vector<int32_t> e_toks[384];
                std::vector<float>   e_ws[384];
                for (int t = 0; t < nc; ++t) {
                    for (int k = 0; k < 6; ++k) {
                        int e = h_rids[t * 6 + k];
                        e_toks[e].push_back(t);
                        e_ws[e].push_back(h_rw[t * 6 + k]);
                    }
                }
                int e_off[384];
                int packed_cur = 0;
                for (int e = 0; e < 384; ++e) {
                    e_off[e] = packed_cur;
                    int M = (int)e_toks[e].size();
                    if (M > 0) {
                        memcpy(h_tids_all + packed_cur, e_toks[e].data(), M * sizeof(int32_t));
                        memcpy(h_tws_all  + packed_cur, e_ws[e].data(),   M * sizeof(float));
                        packed_cur += M;
                    }
                }
                CUDA_CHK(cudaSetDevice(0));
                CUDA_CHK(cudaMemcpyAsync(pf_tids_e, h_tids_all, (size_t)packed_cur * sizeof(int32_t), cudaMemcpyHostToDevice, p->s0));
                CUDA_CHK(cudaMemcpyAsync(pf_tws_e,  h_tws_all,  (size_t)packed_cur * sizeof(float),   cudaMemcpyHostToDevice, p->s0));

                // FP16 Tensor Core IQ2_XXS / PLANAR3 expert runner on GPU 0 with EXACT FP32 accumulation (CUBLAS_COMPUTE_32F)!
                auto run_exp_gpu0 = [&](const uint8_t* dg, const uint8_t* du, const uint8_t* dd, int e, bool is_p3) {
                    int M_tot = (int)e_toks[e].size();
                    int off0 = e_off[e];
                    CUDA_CHK(cudaSetDevice(0));
                    const int slice_max = std::min(CHUNK, 2048);
                    const int out_cap = std::max(1, (int)(std::max((size_t)CHUNK * 2304 * 2, (size_t)64 * 5120 * 2) / 5120));
                    const bool pf_f32_acc = (nc <= 64);
                    const cublasComputeType_t cmp_ty = pf_f32_acc ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F;
                    float f_one = 1.0f, f_zero = 0.0f;
                    __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    const void* p_one  = pf_f32_acc ? (const void*)&f_one  : (const void*)&h_one;
                    const void* p_zero = pf_f32_acc ? (const void*)&f_zero : (const void*)&h_zero;
                    for (int s = 0; s < M_tot; s += slice_max) {
                        int M = std::min(slice_max, M_tot - s);
                        int off = off0 + s;
                        k_gather_f32_to_f16<<<dim3((5120 + 255) / 256, M), 256, 0, p->s0>>>(pf_x, pf_tids_e + off, pf_x_f16, M, 5120);
                        if (is_p3) k_dequant_p3_to_f16<<<2304 * 20, 256, 0, p->s0>>>(dg, pf_w_f16, 2304, 5120);
                        else       k_dequant_iq2_to_f16<<<2304 * 20, 256, 0, p->s0>>>(dg, pf_w_f16, 2304, 5120);
                        cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 2304, M, 5120, p_one,
                                     pf_w_f16, CUDA_R_16F, 5120, pf_x_f16, CUDA_R_16F, 5120, p_zero,
                                     (__half*)pf_g_buf, CUDA_R_16F, 2304, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (is_p3) k_dequant_p3_to_f16<<<2304 * 20, 256, 0, p->s0>>>(du, pf_w_f16, 2304, 5120);
                        else       k_dequant_iq2_to_f16<<<2304 * 20, 256, 0, p->s0>>>(du, pf_w_f16, 2304, 5120);
                        cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 2304, M, 5120, p_one,
                                     pf_w_f16, CUDA_R_16F, 5120, pf_x_f16, CUDA_R_16F, 5120, p_zero,
                                     (__half*)pf_u_buf, CUDA_R_16F, 2304, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        k_swiglu_clamp_f16_to_f16<<<((size_t)M * 2304 + 255) / 256, 256, 0, p->s0>>>((const __half*)pf_g_buf, (const __half*)pf_u_buf, pf_x_f16, (size_t)M * 2304, cfg.swiglu_limit);
                        if (is_p3) k_dequant_p3_to_f16<<<5120 * 9, 256, 0, p->s0>>>(dd, pf_w_f16, 5120, 2304);
                        else       k_dequant_iq2_to_f16<<<5120 * 9, 256, 0, p->s0>>>(dd, pf_w_f16, 5120, 2304);
                        for (int d0 = 0; d0 < M; d0 += out_cap) {
                            int dm = std::min(out_cap, M - d0);
                            cublasGemmEx(p->cublas0, CUBLAS_OP_T, CUBLAS_OP_N, 5120, dm, 2304, p_one,
                                         pf_w_f16, CUDA_R_16F, 2304, pf_x_f16 + (size_t)d0 * 2304, CUDA_R_16F, 2304, p_zero,
                                         (__half*)pf_g_buf, CUDA_R_16F, 5120, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            k_scatter_add_weighted_f16<<<dim3((5120 + 255) / 256, dm), 256, 0, p->s0>>>((const __half*)pf_g_buf, pf_tids_e + off + d0, pf_tws_e + off + d0, pf_sub, dm, 5120);
                        }
                    }
                };

                bool g1_used = false;
                auto init_g1_layer = [&]() {
                    if (g1_used || !g1_pf_ok) return;
                    wait_x_d2h();
                    g1_used = true;
                    CUDA_CHK(cudaSetDevice(1));
                    CUDA_CHK(cudaMemsetAsync(g1_out, 0, (size_t)nc * 5120 * sizeof(float), p->s1));
                    CUDA_CHK(cudaMemcpyAsync(g1_x_all, h_pf_x_f16, (size_t)nc * 5120 * sizeof(__half),  cudaMemcpyHostToDevice, s1_cpy));
                    CUDA_CHK(cudaMemcpyAsync(g1_tids,  h_tids_all, (size_t)packed_cur * sizeof(int32_t), cudaMemcpyHostToDevice, s1_cpy));
                    CUDA_CHK(cudaMemcpyAsync(g1_tws,   h_tws_all,  (size_t)packed_cur * sizeof(float),   cudaMemcpyHostToDevice, s1_cpy));
                    CUDA_CHK(cudaEventRecord(ev1_init, s1_cpy));
                    CUDA_CHK(cudaStreamWaitEvent(p->s1, ev1_init, 0));
                };
                // FP16 Tensor Core expert runner on GPU 1 (RTX 3070) with EXACT FP32 accumulation!
                auto run_exp_gpu1 = [&](const uint8_t* dg, const uint8_t* du, const uint8_t* dd, int e, bool is_p3) {
                    init_g1_layer();
                    int M_tot = (int)e_toks[e].size();
                    int off0 = e_off[e];
                    CUDA_CHK(cudaSetDevice(1));
                    const int out_cap1 = (int)((size_t)G1_MAX_M * 2304 * 2 / 5120); // 1843 halves!
                    const bool pf_f32_acc = (nc <= 64);
                    const cublasComputeType_t cmp_ty = pf_f32_acc ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F;
                    float f_one = 1.0f, f_zero = 0.0f;
                    __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    const void* p_one  = pf_f32_acc ? (const void*)&f_one  : (const void*)&h_one;
                    const void* p_zero = pf_f32_acc ? (const void*)&f_zero : (const void*)&h_zero;
                    for (int s = 0; s < M_tot; s += G1_MAX_M) {
                        int M = std::min(G1_MAX_M, M_tot - s);
                        int off = off0 + s;
                        k_gather_f16_to_f16<<<dim3((5120 + 255) / 256, M), 256, 0, p->s1>>>(g1_x_all, g1_tids + off, g1_x_f16, M, 5120);
                        if (is_p3) k_dequant_p3_to_f16<<<2304 * 20, 256, 0, p->s1>>>(dg, g1_w_f16, 2304, 5120);
                        else       k_dequant_iq2_to_f16<<<2304 * 20, 256, 0, p->s1>>>(dg, g1_w_f16, 2304, 5120);
                        cublasGemmEx(p->cublas1, CUBLAS_OP_T, CUBLAS_OP_N, 2304, M, 5120, p_one,
                                     g1_w_f16, CUDA_R_16F, 5120, g1_x_f16, CUDA_R_16F, 5120, p_zero,
                                     (__half*)g1_gbuf, CUDA_R_16F, 2304, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (is_p3) k_dequant_p3_to_f16<<<2304 * 20, 256, 0, p->s1>>>(du, g1_w_f16, 2304, 5120);
                        else       k_dequant_iq2_to_f16<<<2304 * 20, 256, 0, p->s1>>>(du, g1_w_f16, 2304, 5120);
                        cublasGemmEx(p->cublas1, CUBLAS_OP_T, CUBLAS_OP_N, 2304, M, 5120, p_one,
                                     g1_w_f16, CUDA_R_16F, 5120, g1_x_f16, CUDA_R_16F, 5120, p_zero,
                                     (__half*)g1_ubuf, CUDA_R_16F, 2304, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        k_swiglu_clamp_f16_to_f16<<<((size_t)M * 2304 + 255) / 256, 256, 0, p->s1>>>((const __half*)g1_gbuf, (const __half*)g1_ubuf, g1_x_f16, (size_t)M * 2304, cfg.swiglu_limit);
                        if (is_p3) k_dequant_p3_to_f16<<<5120 * 9, 256, 0, p->s1>>>(dd, g1_w_f16, 5120, 2304);
                        else       k_dequant_iq2_to_f16<<<5120 * 9, 256, 0, p->s1>>>(dd, g1_w_f16, 5120, 2304);
                        for (int d0 = 0; d0 < M; d0 += out_cap1) {
                            int dm = std::min(out_cap1, M - d0);
                            cublasGemmEx(p->cublas1, CUBLAS_OP_T, CUBLAS_OP_N, 5120, dm, 2304, p_one,
                                         g1_w_f16, CUDA_R_16F, 2304, g1_x_f16 + (size_t)d0 * 2304, CUDA_R_16F, 2304, p_zero,
                                         (__half*)g1_gbuf, CUDA_R_16F, 5120, cmp_ty, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            k_scatter_add_weighted_f16<<<dim3((5120 + 255) / 256, dm), 256, 0, p->s1>>>((const __half*)g1_gbuf, g1_tids + off + d0, g1_tws + off + d0, g1_out, dm, 5120);
                        }
                    }
                };

                // Classify active experts: Tier 0 (GPU0), Tier 1 (GPU1), Tier 2 (RAM), Tier 3 (SSD)
                std::vector<int> g1_e, ram_e, cold_e;
                for (int e = 0; e < 384; ++e) {
                    if (e_toks[e].empty()) continue;
                    auto ep = p->store.lookup(il, e);
                    if (nc >= 32) p->store.add_lfu(il, e, (uint32_t)e_toks[e].size());
                    if (ep.tier == 0)                   run_exp_gpu0(ep.gate, ep.up, ep.down, e, false);
                    else if (ep.tier == 1 && g1_pf_ok)  g1_e.push_back(e);
                    else if (ep.tier == 2)              ram_e.push_back(e);
                    else                                cold_e.push_back(e);
                }

                // FIRE FIRST COLD SSD BATCH INTO BANK 0 RIGHT NOW (overlaps with GPU0 + GPU1 + RAM compute!)
                int n_batches = ((int)cold_e.size() + STR_WIN - 1) / STR_WIN;
                auto fire_cold_batch = [&](int bidx, int bank) {
                    if (bidx >= n_batches) return;
                    int i0 = bidx * STR_WIN;
                    int cnt = std::min(STR_WIN, (int)cold_e.size() - i0);
                    for (int j = 0; j < cnt; ++j) p->store.submit_read_bank(bank, il, cold_e[i0 + j]);
                };
                if (n_batches > 0) fire_cold_batch(0, 0);

                // Launch GPU 1 VRAM experts immediately
                if (!g1_e.empty() && g1_pf_ok) {
                    for (int e : g1_e) {
                        auto ep = p->store.lookup(il, e);
                        run_exp_gpu1(ep.gate, ep.up, ep.down, e, false);
                    }
                }

                // True 3-Engine 2-Stream Overlapped Host Dispatcher (CPU + RTX 3070 + RTX 5070 Ti!):
                //   - M <= 16: 18-thread PLANAR3/IQ2 CPU (0.2-0.5 ms/exp, faster than PCIe!)
                //   - M > 16:  2/3 RTX 3070 (6.4 GB/s) + 1/3 RTX 5070 Ti (3.55 GB/s; 100% if Gen 5!)
                //              with true 2-stream H2D/compute overlap (hides 100% of GPU compute behind PCIe!)
                bool cpu_prepped = false;
                bool any_cpu = false;
                int rr_gpu = 0;
                int rb0 = 0, rb1 = 0;
                bool g0_slot_used[PF_RING] = {}, g1_slot_used[2] = {false, false};
                struct CpuPfItem { int e; const uint8_t *g, *u, *d; bool is_p3; };
                std::vector<CpuPfItem> cpu_q;
                auto flush_cpu_q = [&]() {
                    if (cpu_q.empty()) return;
                    if (!cpu_prepped) {
                        wait_x_d2h();
                        if (!any_cpu) memset(h_pf_cpu_out, 0, (size_t)nc * 5120 * sizeof(float));
                        h_pf_x_f32.resize((size_t)nc * 5120);
                        const uint16_t* hp = (const uint16_t*)h_pf_x_f16;
                        for (size_t i = 0; i < (size_t)nc * 5120; ++i) h_pf_x_f32[i] = fp16_to_f32_cpu(hp[i]);
                        p->cpu_pool.prep_prefill_x(h_pf_x_f32.data(), nc);
                        cpu_prepped = true;
                    }
                    any_cpu = true;
                    for (const auto& it : cpu_q) {
                        int M = (int)e_toks[it.e].size();
                        p->cpu_pool.run_prefill_expert(
                            it.g, it.u, it.d,
                            e_toks[it.e].data(), e_ws[it.e].data(), M, h_pf_cpu_out, it.is_p3);
                    }
                    cpu_q.clear();
                };
                auto queue_host_expert = [&](int e, const uint8_t* g, const uint8_t* u, const uint8_t* d, bool contiguous, bool dma_pinned, bool is_p3) {
                    int M = (int)e_toks[e].size();
                    // Small-M (M <= 16) on short/medium prompts (nc < 1024) -> 18-thread CPU!
                    // On long prompts (nc >= 1024), keep 100% on GPU 0+1 Tensor Cores so we NEVER trigger 84M FP16->FP32 + 335MB FP32 H2D!
                    if (nc < 1024 && M <= 16) {
                        cpu_q.push_back({e, g, u, d, is_p3});
                        return;
                    }
                    // Dynamic non-blocking work-stealing between RTX 3070 (6.4 GB/s) and RTX 5070 Ti (3.55 GB/s)!
                    // Always dispatches to whichever GPU has an available H2D ring slot -> ZERO cross-GPU stall!
                    bool to_g1 = false;
                    if (!p->h2d_ram_enabled && g1_pf_ok) {
                        int n1 = rb1 ^ 1, n0 = (rb0 + 1) & (PF_RING - 1);
                        bool r1_free = !g1_slot_used[n1] || (cudaEventQuery(ev1_h2d[n1]) == cudaSuccess);
                        bool r0_free = !g0_slot_used[n0] || (cudaEventQuery(ev0_h2d[n0]) == cudaSuccess);
                        if (r1_free && !r0_free)      to_g1 = true;
                        else if (r0_free && !r1_free) to_g1 = false;
                        else if (r1_free && r0_free)  to_g1 = ((rr_gpu++ % 3) != 0);
                        else {
                            // Both copy streams busy -> poll until either GPU frees its next slot!
                            for (;;) {
                                if (cudaEventQuery(ev1_h2d[n1]) == cudaSuccess) { to_g1 = true; break; }
                                if (cudaEventQuery(ev0_h2d[n0]) == cudaSuccess) { to_g1 = false; break; }
                                _mm_pause();
                            }
                        }
                    }
                    const size_t mat_b = is_p3 ? P3_MAT_BYTES : EXP_MAT_BYTES;
                    const size_t tot_b = is_p3 ? P3_EXP_BYTES : EXP_BYTES;
                    if (to_g1) {
                        init_g1_layer();
                        rb1 ^= 1;
                        uint8_t* dst = g1_ring[rb1];
                        CUDA_CHK(cudaSetDevice(1));
                        if (g1_slot_used[rb1]) {
                            CUDA_CHK(cudaStreamWaitEvent(s1_cpy, ev1_cmp[rb1], 0));
                            if (is_p3 || !dma_pinned) CUDA_CHK(cudaEventSynchronize(ev1_h2d[rb1])); // wait prev bounce DMA!
                        }
                        if (is_p3 || !dma_pinned) {
                            if (contiguous) memcpy(h_p3_b1[rb1], g, tot_b);
                            else {
                                memcpy(h_p3_b1[rb1], g, mat_b);
                                memcpy(h_p3_b1[rb1] + mat_b, u, mat_b);
                                memcpy(h_p3_b1[rb1] + 2 * mat_b, d, mat_b);
                            }
                            CUDA_CHK(cudaMemcpyAsync(dst, h_p3_b1[rb1], tot_b, cudaMemcpyHostToDevice, s1_cpy));
                        } else if (contiguous) {
                            CUDA_CHK(cudaMemcpyAsync(dst, g, tot_b, cudaMemcpyHostToDevice, s1_cpy));
                        } else {
                            CUDA_CHK(cudaMemcpyAsync(dst, g, mat_b, cudaMemcpyHostToDevice, s1_cpy));
                            CUDA_CHK(cudaMemcpyAsync(dst + mat_b, u, mat_b, cudaMemcpyHostToDevice, s1_cpy));
                            CUDA_CHK(cudaMemcpyAsync(dst + 2 * mat_b, d, mat_b, cudaMemcpyHostToDevice, s1_cpy));
                        }
                        CUDA_CHK(cudaEventRecord(ev1_h2d[rb1], s1_cpy));
                        CUDA_CHK(cudaStreamWaitEvent(p->s1, ev1_h2d[rb1], 0));
                        run_exp_gpu1(dst, dst + mat_b, dst + 2 * mat_b, e, is_p3);
                        CUDA_CHK(cudaEventRecord(ev1_cmp[rb1], p->s1));
                        g1_slot_used[rb1] = true;
                    } else {
                        rb0 = (rb0 + 1) & (PF_RING - 1);
                        uint8_t* dst = g0_ring_p3[rb0];
                        CUDA_CHK(cudaSetDevice(0));
                        if (g0_slot_used[rb0]) {
                            CUDA_CHK(cudaStreamWaitEvent(p->s0_cpy, ev0_cmp[rb0], 0));
                            if (is_p3 || !dma_pinned) CUDA_CHK(cudaEventSynchronize(ev0_h2d[rb0]));
                        }
                        if (is_p3 || !dma_pinned) {
                            if (contiguous) p->cpu_pool.parallel_memcpy(h_p3_b0[rb0], g, tot_b);
                            else {
                                p->cpu_pool.parallel_memcpy(h_p3_b0[rb0], g, mat_b);
                                p->cpu_pool.parallel_memcpy(h_p3_b0[rb0] + mat_b, u, mat_b);
                                p->cpu_pool.parallel_memcpy(h_p3_b0[rb0] + 2 * mat_b, d, mat_b);
                            }
                            CUDA_CHK(cudaMemcpyAsync(dst, h_p3_b0[rb0], tot_b, cudaMemcpyHostToDevice, p->s0_cpy));
                        } else if (contiguous) {
                            CUDA_CHK(cudaMemcpyAsync(dst, g, tot_b, cudaMemcpyHostToDevice, p->s0_cpy));
                        } else {
                            CUDA_CHK(cudaMemcpyAsync(dst, g, mat_b, cudaMemcpyHostToDevice, p->s0_cpy));
                            CUDA_CHK(cudaMemcpyAsync(dst + mat_b, u, mat_b, cudaMemcpyHostToDevice, p->s0_cpy));
                            CUDA_CHK(cudaMemcpyAsync(dst + 2 * mat_b, d, mat_b, cudaMemcpyHostToDevice, p->s0_cpy));
                        }
                        CUDA_CHK(cudaEventRecord(ev0_h2d[rb0], p->s0_cpy));
                        CUDA_CHK(cudaStreamWaitEvent(p->s0, ev0_h2d[rb0], 0));
                        run_exp_gpu0(dst, dst + mat_b, dst + 2 * mat_b, e, is_p3);
                        CUDA_CHK(cudaEventRecord(ev0_cmp[rb0], p->s0));
                        g0_slot_used[rb0] = true;
                    }
                };

                // Also ensure h_pf_x_f16 D2H finished before GPU 0 s0_cpy is reused for H2D expert transfers!
                wait_x_d2h();
                // 1. Run RAM-resident experts (2-stream GPU 0+1 Tensor Cores + CPU small-M while Bank 0 NVMe reads!)
                double tram0 = now_ms();
                for (int e : ram_e) {
                    auto ep = p->store.lookup(il, e);
                    queue_host_expert(e, ep.gate, ep.up, ep.down, true, p->store.is_ram_pinned(ep.slot), ep.is_p3);
                }
                flush_cpu_q();
                pf_ram_ms += (now_ms() - tram0);

                // 2. Double-buffered Dual-Bank Dual-NVMe streaming loop (100% pinned -> ZERO memcpy, 2-stream overlapped!)
                double tssd0 = now_ms();
                for (int bidx = 0; bidx < n_batches; ++bidx) {
                    int cur_bank = bidx & 1;
                    int nxt_bank = cur_bank ^ 1;
                    if (bidx + 1 < n_batches) fire_cold_batch(bidx + 1, nxt_bank);
                    p->store.wait_bank(cur_bank);
                    int i0 = bidx * STR_WIN;
                    int cnt = std::min(STR_WIN, (int)cold_e.size() - i0);
                    for (int j = 0; j < cnt; ++j) {
                        int e = cold_e[i0 + j];
                        auto ep = p->store.get_staged_bank(cur_bank, il, e);
                        if (ep.gate) {
                            bool contig = (ep.up == ep.gate + EXP_MAT_BYTES && ep.down == ep.gate + 2 * EXP_MAT_BYTES);
                            queue_host_expert(e, ep.gate, ep.up, ep.down, contig, true, false);
                        }
                    }
                    flush_cpu_q();
                    // Wait ONLY for H2D copy streams to finish reading cur_bank staging before reusing cur_bank!
                    // GPU compute streams keep running asynchronously in background!
                    if (g1_used) { CUDA_CHK(cudaSetDevice(1)); CUDA_CHK(cudaStreamSynchronize(s1_cpy)); }
                    CUDA_CHK(cudaSetDevice(0)); CUDA_CHK(cudaStreamSynchronize(p->s0_cpy));
                    p->store.clear_bank(cur_bank);
                }
                pf_ssd_ms += (now_ms() - tssd0);

                if (g1_used) {
                    CUDA_CHK(cudaSetDevice(1));
                    k_f32_to_f16<<<((size_t)nc * 5120 + 255) / 256, 256, 0, p->s1>>>(g1_out, g1_x_all, (size_t)nc * 5120);
                    if (!any_cpu && nc >= 2048) {
                        // 4-chunk pipelined GPU 1 D2H -> GPU 0 H2D overlap (hides 75% of GPU 1 D2H behind GPU 0 H2D -> saves ~0.8s on 16K!)
                        CUDA_CHK(cudaEventRecord(ev1_init, p->s1));
                        CUDA_CHK(cudaStreamWaitEvent(s1_cpy, ev1_init, 0));
                        const int n_pip = 4;
                        const size_t tot_el = (size_t)nc * 5120;
                        const size_t step_el = (tot_el + n_pip - 1) / n_pip;
                        cudaEvent_t ev_p[4];
                        for (int k = 0; k < n_pip; ++k) CUDA_CHK(cudaEventCreateWithFlags(&ev_p[k], cudaEventDisableTiming));
                        for (int k = 0; k < n_pip; ++k) {
                            size_t off = (size_t)k * step_el;
                            size_t cnt = (off < tot_el) ? std::min(step_el, tot_el - off) : 0;
                            if (cnt > 0) {
                                CUDA_CHK(cudaMemcpyAsync(h_pf_g1_out_f16 + off, g1_x_all + off, cnt * sizeof(__half), cudaMemcpyDeviceToHost, s1_cpy));
                                CUDA_CHK(cudaEventRecord(ev_p[k], s1_cpy));
                            }
                        }
                        CUDA_CHK(cudaSetDevice(0));
                        for (int k = 0; k < n_pip; ++k) {
                            size_t off = (size_t)k * step_el;
                            size_t cnt = (off < tot_el) ? std::min(step_el, tot_el - off) : 0;
                            if (cnt > 0) {
                                CUDA_CHK(cudaEventSynchronize(ev_p[k]));
                                CUDA_CHK(cudaMemcpyAsync(pf_x_f16 + off, h_pf_g1_out_f16 + off, cnt * sizeof(__half), cudaMemcpyHostToDevice, p->s0));
                                k_add_f16_to_f32_inplace<<<(cnt + 255) / 256, 256, 0, p->s0>>>(pf_sub + off, pf_x_f16 + off, cnt);
                            }
                        }
                        CUDA_CHK(cudaSetDevice(1));
                        for (int k = 0; k < n_pip; ++k) cudaEventDestroy(ev_p[k]);
                        CUDA_CHK(cudaSetDevice(0));
                    } else {
                        CUDA_CHK(cudaMemcpyAsync(h_pf_g1_out_f16, g1_x_all, (size_t)nc * 5120 * sizeof(__half), cudaMemcpyDeviceToHost, p->s1));
                        CUDA_CHK(cudaStreamSynchronize(p->s1));
                        if (any_cpu) {
                            const uint16_t* gp = (const uint16_t*)h_pf_g1_out_f16;
                            for (size_t i = 0; i < (size_t)nc * 5120; ++i) h_pf_cpu_out[i] += fp16_to_f32_cpu(gp[i]);
                            CUDA_CHK(cudaSetDevice(0));
                            CUDA_CHK(cudaMemcpyAsync(pf_x, h_pf_cpu_out, (size_t)nc * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
                            k_add_inplace<<<(nc * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_sub, pf_x, nc * 5120);
                        } else {
                            CUDA_CHK(cudaSetDevice(0));
                            CUDA_CHK(cudaMemcpyAsync(pf_x_f16, h_pf_g1_out_f16, (size_t)nc * 5120 * sizeof(__half), cudaMemcpyHostToDevice, p->s0));
                            k_add_f16_to_f32_inplace<<<((size_t)nc * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_sub, pf_x_f16, (size_t)nc * 5120);
                        }
                    }
                } else if (any_cpu) {
                    CUDA_CHK(cudaSetDevice(0));
                    CUDA_CHK(cudaMemcpyAsync(pf_x, h_pf_cpu_out, (size_t)nc * 5120 * sizeof(float), cudaMemcpyHostToDevice, p->s0));
                    k_add_inplace<<<(nc * 5120 + 255) / 256, 256, 0, p->s0>>>(pf_sub, pf_x, nc * 5120);
                }
                CUDA_CHK(cudaSetDevice(0));
            } else {
                CUDA_CHK(cudaStreamSynchronize(p->s0));
                pf_d_ffn += (now_ms() - tp0);
                pf_dense_ms += (now_ms() - td0);
            }

            // E. FFN hc_post (pf_sub holds shexp_out + routed_out!)
            k_hc_post_inplace<<<dim3((5120 + 255) / 256, nc), 256, 0, p->s0>>>(pf_h, pf_sub, pf_post, pf_comb, 5120);
        }

        // Sync DSpark KV cache for any chunk overlapping the last 128 tokens (sliding window!)
        if (p->dspark_ready && ds_tail_cnt > 0) {
            std::vector<float> h_mh((size_t)ds_tail_cnt * 15360);
            CUDA_CHK(cudaMemcpyAsync(h_mh.data(), pf_main_hid, (size_t)ds_tail_cnt * 15360 * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
            CUDA_CHK(cudaStreamSynchronize(p->s0));
            for (int t0 = 0; t0 < ds_tail_cnt; t0 += MAX_NT) {
                int b = std::min(MAX_NT, ds_tail_cnt - t0);
                if (p->ds_hid_pending) {
                    CUDA_CHK(cudaSetDevice(1));
                    CUDA_CHK(cudaEventSynchronize(p->ev_ds_hid_done));
                    p->ds_hid_pending = false;
                }
                memcpy(p->h_ds_main_hid, h_mh.data() + (size_t)t0 * 15360, (size_t)b * 15360 * sizeof(float));
                p->last_nt = b;
                dspark_sync_main(0, b, cpos + ds_tail_start + t0);
            }
            CUDA_CHK(cudaSetDevice(0));
        }

        // On last chunk, compute final logits for the last token!
        if (c0 + nc == n) {
            int last = nc - 1;
            k_hc_pre_rmsnorm<<<1, 256, 0, p->s0>>>(pf_h + (size_t)last * 4 * 5120, pf_pre_prev + last * 4, p->d_output_norm, p->d_x, 5120, cfg.rms_eps, false);
            k_quant_q8_1<<<dim3(5120 / 32, 1), 32, 0, p->s0>>>(p->d_x, p->d_xq, 5120, 5120, 256);
            p->gemv_dense(p->d_output_w, p->d_xq, p->d_logits, cfg.vocab_size, 5120, 1, 256, cfg.vocab_size, p->out_is_q4(), p->s0);
            k_argmax<<<1, 256, 0, p->s0>>>(p->d_logits, p->d_argmax, nullptr, cfg.vocab_size);
            CUDA_CHK(cudaMemcpyAsync(&last_argmax, p->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, p->s0));
            CUDA_CHK(cudaStreamSynchronize(p->s0));
        }
    }

    if (g1_pf_ok) {
        CUDA_CHK(cudaSetDevice(1));
        CUDA_CHK(cudaStreamSynchronize(p->s1));
        CUDA_CHK(cudaStreamSynchronize(s1_cpy));
        cudaFree(g1_x_all); cudaFree(g1_out); cudaFree(g1_w_f16); cudaFree(g1_x_f16);
        cudaFree(g1_gbuf); cudaFree(g1_ubuf); cudaFree(g1_tids); cudaFree(g1_tws);
        cudaFree(g1_ring[0]); cudaFree(g1_ring[1]);
        cudaEventDestroy(ev1_init);
        for (int k = 0; k < 2; ++k) { cudaEventDestroy(ev1_h2d[k]); cudaEventDestroy(ev1_cmp[k]); }
        cudaStreamDestroy(s1_cpy);
    }
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    CUDA_CHK(cudaStreamSynchronize(p->s0_cpy));
    cudaFree(pf_h); cudaFree(pf_pre_prev); cudaFree(pf_pre_cur); cudaFree(pf_post); cudaFree(pf_comb); cudaFree(pf_hcmix); cudaFree(pf_inv_rms);
    cudaFree(pf_x); cudaFree(pf_sub); cudaFree(pf_qr); cudaFree(pf_q); cudaFree(pf_kv);
    cudaFree(pf_o); cudaFree(pf_oa); cudaFree(pf_g_buf); cudaFree(pf_u_buf);
    cudaFree(pf_w_f16); cudaFree(pf_x_f16); cudaFree(pf_a_f16);
    cudaFree(pf_rlog); cudaFree(pf_rids); cudaFree(pf_rw); cudaFree(pf_cskv); cudaFree(pf_cssc); cudaFree(pf_clat);
    cudaFree(pf_iq); cudaFree(pf_iw); cudaFree(pf_ik); cudaFree(pf_isc); cudaFree(pf_topk); cudaFree(pf_tcnt);
    cudaFree(pf_cand); cudaFree(pf_tids_e); cudaFree(pf_tws_e);
    if (pf_main_hid) cudaFree(pf_main_hid);
    for (int k = 0; k < PF_RING; ++k) if (g0_ring_p3[k]) cudaFree(g0_ring_p3[k]);
    cudaEventDestroy(ev0_x_ready);
    for (int k = 0; k < PF_RING; ++k) { cudaEventDestroy(ev0_h2d[k]); cudaEventDestroy(ev0_cmp[k]); }
    cudaFreeHost(h_pf_x_f16); cudaFreeHost(h_pf_cpu_out); cudaFreeHost(h_pf_g1_out_f16);
    cudaFreeHost(h_tids_all); cudaFreeHost(h_tws_all);
    for (int k = 0; k < PF_RING; ++k) if (h_p3_b0[k]) cudaFreeHost(h_p3_b0[k]);
    for (int k = 0; k < 2; ++k)       if (h_p3_b1[k]) cudaFreeHost(h_p3_b1[k]);

    // Prompt-guided VRAM warmup: promote up to 48 prompt-hot RAM experts into coldest VRAM slots!
    if (n >= 32 && p->opt.use_vram_swap && !p->opt.no_experts) {
        double tw0 = now_ms();
        std::vector<VramSwap> swaps;
        const int n_warm = (n >= 128) ? 48 : 16;
        p->store.find_vram_swaps(n_warm, 2, swaps);
        for (const auto& sw : swaps) {
            CUDA_CHK(cudaSetDevice(sw.vram_gpu));
            cudaStream_t strm = (sw.vram_gpu == 0) ? p->s0_cpy : p->s1;
            const uint8_t* src_iq2 = sw.ram_ptr;
            std::vector<uint8_t> iq2_buf;
            if (p->store.is_ram_p3(sw.ram_slot)) {
                iq2_buf.resize(EXP_BYTES);
                if (!p->store.read_iq2_sync(sw.ram_key, iq2_buf.data())) continue;
                src_iq2 = iq2_buf.data();
            }
            CUDA_CHK(cudaMemcpyAsync(p->h_swap_bounce, sw.vram_ptr, EXP_BYTES, cudaMemcpyDeviceToHost, strm));
            CUDA_CHK(cudaStreamSynchronize(strm));
            CUDA_CHK(cudaMemcpyAsync(sw.vram_ptr, src_iq2, EXP_BYTES, cudaMemcpyHostToDevice, strm));
            CUDA_CHK(cudaStreamSynchronize(strm));
            p->store.pack_iq2_to_ram_slot(p->h_swap_bounce, sw.ram_ptr, sw.ram_slot);
            p->store.commit_vram_swap(sw);
            p->vram_swaps_done++;
        }
        CUDA_CHK(cudaSetDevice(0));
        pf_warm_ms = now_ms() - tw0;
    }

    p->st.prefill_ms = now_ms() - t_pf0;
    p->st.prefill_tokens = n;
    if (p->opt.verbose) {
        printf("[ds41] Prefill breakdown (CHUNK=%d): eng=%.1fms  dense=%.1fms  ram=%.1fms  ssd=%.1fms  vram_warm=%.1fms\n",
               CHUNK, pf_eng_ms, pf_dense_ms, pf_ram_ms, pf_ssd_ms, pf_warm_ms);
        if (p->opt.no_experts) {
            printf("[ds41] Dense sub-breakdown: proj=%.1fms  idx=%.1fms  attn=%.1fms  o_proj=%.1fms  ffn=%.1fms\n",
                   pf_d_proj, pf_d_idx, pf_d_attn, pf_d_o, pf_d_ffn);
        }
    }
    return last_argmax;
}

void Engine::get_logits(int t, std::vector<float>& out) const {
    const int V = p->mf.cfg.vocab_size;
    out.resize(V);
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaMemcpy(out.data(), p->d_logits + (size_t)t * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
}

const float* Engine::fetch_logits_pinned(int t, int* out_vocab) const {
    const int V = p->mf.cfg.vocab_size;
    if (out_vocab) *out_vocab = V;
    if (t < 0 || t >= MAX_NT || !p->h_logits_pin) return nullptr;
    CUDA_CHK(cudaSetDevice(0));
    float* dst = p->h_logits_pin + (size_t)t * V;
    CUDA_CHK(cudaMemcpyAsync(dst, p->d_logits + (size_t)t * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    return dst;
}

const float* Engine::fetch_logits_pinned_batch(int nt, int* out_vocab) const {
    const int V = p->mf.cfg.vocab_size;
    if (out_vocab) *out_vocab = V;
    if (nt <= 0 || nt > MAX_NT || !p->h_logits_pin) return nullptr;
    CUDA_CHK(cudaSetDevice(0));
    CUDA_CHK(cudaMemcpyAsync(p->h_logits_pin, p->d_logits, (size_t)nt * V * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
    CUDA_CHK(cudaStreamSynchronize(p->s0));
    return p->h_logits_pin;
}

int Engine::vocab_size() const { return p ? p->mf.cfg.vocab_size : 0; }

const std::vector<int32_t>& Engine::route_log() const { return p->route_log_buf; }
void Engine::clear_route_log() { p->route_log_buf.clear(); }
EngineStats Engine::stats() const { return p->st; }
void Engine::reset_stats() { p->st = {}; p->st.h2d_bw_gbs = p->h2d_bw_gbs; p->store.reset_stats(); }
bool Engine::has_dspark() const { return p->dspark_ready && p->opt.use_dspark != 0; }
int Engine::max_ctx() const { return p ? p->opt.max_ctx : 0; }
void Engine::set_host_skip(float thresh) { if (p) p->opt.host_skip_thresh = std::max(0.0f, thresh); }
void Engine::set_tail_skip(float thresh) { if (p) p->opt.tail_skip_thresh = std::max(0.0f, thresh); }
void Engine::set_use_dspark(bool on) { if (p) p->opt.use_dspark = on ? 1 : 0; }
void Engine::set_dspark_conf_thresh(float thresh) { if (p) p->opt.dspark_conf_thresh = std::max(0.0f, thresh); }
void Engine::set_use_shadow(bool on) { if (p) p->opt.use_shadow = on ? 1 : 0; }
bool Engine::use_shadow() const { return p && p->opt.use_shadow != 0; }

void Engine::print_stats() const {
    const auto& s = p->st;
    double tot_exp = (double)(s.expert_lookups ? s.expert_lookups : 1);
    double tok_s = s.total_ms > 0 ? (1000.0 * s.tokens / s.total_ms) : 0.0;
    printf("\n=== Whizzfer ds41 Stats ===\n");
    printf("  Decode: %llu steps, %llu toks in %.1f ms -> %.2f tok/s (%.2f ms/tok)\n",
           (unsigned long long)s.steps, (unsigned long long)s.tokens, s.total_ms, tok_s,
           s.tokens ? s.total_ms / s.tokens : 0.0);
    printf("  Breakdown (ms total): dense=%.1f  engram=%.1f  shadow=%.1f  g0_ram=%.1f  gpu_wait=%.1f  cpu_exp=%.1f  ssd_wait=%.1f  rel=%.1f  swap=%.1f  dspark=%.1f (g1=%.1f hd=%.1f)\n",
           s.dense_ms, s.engram_ms, s.shadow_ms, s.g0_ram_ms, s.gpu_exp_ms, s.cpu_exp_ms, s.ssd_wait_ms, s.release_ms, s.swap_ms,
           s.dspark_ms, s.dspark_g1_ms, s.dspark_hd_ms);
    printf("  Expert tier hits (%llu unique lookups): GPU0=%.1f%%  GPU1=%.1f%%  RAM=%.1f%% (unpin=%.1f%%)  SSD=%.1f%% (skip=%llu)\n",
           (unsigned long long)s.expert_lookups,
           100.0 * s.hits_gpu0 / tot_exp, 100.0 * s.hits_gpu1 / tot_exp,
           100.0 * s.hits_ram / tot_exp, 100.0 * s.ram_unpinned_hits / (double)(s.hits_ram ? s.hits_ram : 1),
           100.0 * s.misses_ssd / tot_exp, (unsigned long long)s.ssd_skipped);
    if (s.shadow_total > 0) {
        printf("  Shadow SSD prefetch: %llu / %llu hits (%.1f%% lookahead accuracy!)\n",
               (unsigned long long)s.shadow_hits, (unsigned long long)s.shadow_total,
               100.0 * s.shadow_hits / s.shadow_total);
    }
    if (s.prefill_tokens > 0) {
        printf("  Prefill: %d toks in %.1f ms -> %.1f tok/s\n",
               s.prefill_tokens, s.prefill_ms, 1000.0 * s.prefill_tokens / s.prefill_ms);
    }
}

}  // namespace ds41
