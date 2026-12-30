// DeepSeek-V4.1-Flash (Maya-S) + DSpark CUDA kernels (sm_86 + sm_120).
// Covers: Q8R dense GEMV/GEMM, F32/BF16 GEMV, single-pass mHC (20-iter Sinkhorn),
// Engram gated residual, YaRN/base RoPE (+ inverse RoPE), CSA2 sliding+compressed KV,
// Compressor (ratio=2 softmax pool & ratio=1), Lightning Indexer + hierarchical cand_src=20,
// Sparse Attention with learned attn_sinks, Router (sqrtsoftplus + noaux_tc),
// Shared-memory IQ2_XXS fused SwiGLU (clamped) + down-accum, and DSpark Markov+Confidence heads.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>
#include <cmath>
#include "../quant.cuh"

namespace ds41 {

static constexpr int MAX_NT = 6; // 1 base + up to 5 DSpark tokens

// 16-byte aligned Q8_1 activation block (48B: qs[32] at offset 0 -> int4* aligned!)
struct alignas(16) q8_1_blk {
    int8_t qs[32];
    half2  ds;     // .x = d (scale), .y = s (sum of original floats)
    uint32_t pad[3];
};
static_assert(sizeof(q8_1_blk) == 48, "q8_1_blk must be 48 bytes");

// Constant memory for IQ2_XXS magnitude grid (copied to __shared__ inside kernels for 3.2x speedup!)
__device__ __constant__ uint64_t c_iq2xxs_grid[256];

__device__ __forceinline__ uint32_t dev_unpack_ksigns(uint32_t idx7) {
    uint32_t p = __popc(idx7) & 1u;
    return (idx7 | (p << 7)) * 0x01010101u;
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

// ------------------------------------------------------------------ 1. Quantize F32 -> q8_1_blk
// Grid: (K/32, NT), Block: 32
__global__ void k_quant_q8_1(const float* __restrict__ x, q8_1_blk* __restrict__ out,
                             int K, int x_stride_f, int out_stride_b) {
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const float v = x[(size_t)tok * x_stride_f + blk * 32 + lane];
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    q8_1_blk* dst = out + (size_t)tok * out_stride_b + blk;
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, s);
}

// ------------------------------------------------------------------ 2. RMSNorm (FP32 weight or BF16 weight)
// Grid: NT, Block: 256 (uses double sum of squares for 1e-20 eps accuracy!)
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ y, int dim, float eps, int stride) {
    const int tok = blockIdx.x;
    const float* xp = x + (size_t)tok * stride;
    float* yp = y + (size_t)tok * stride;
    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        double v = (double)xp[i];
        ss += v * v;
    }
    __shared__ double sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[0] = rsqrt(v / (double)dim + (double)eps);
    }
    __syncthreads();
    const float sc = (float)sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yp[i] = xp[i] * sc * w[i];
    }
}

__global__ void k_rmsnorm_bf16w(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                float* __restrict__ y, int dim, float eps, int stride) {
    const int tok = blockIdx.x;
    const float* xp = x + (size_t)tok * stride;
    float* yp = y + (size_t)tok * stride;
    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        double v = (double)xp[i];
        ss += v * v;
    }
    __shared__ double sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[0] = rsqrt(v / (double)dim + (double)eps);
    }
    __syncthreads();
    const float sc = (float)sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yp[i] = xp[i] * sc * dev_bf16_to_f32(w[i]);
    }
}

// ------------------------------------------------------------------ 3. Q8R Dense GEMV (NT=1..6) & General Batched Q8R
// W is Q8R repacked: row stride = (K/256) * 272 bytes. K must be a multiple of 256.
// Grid: ((N + 3) / 4), Block: 128 (4 warps = 4 output rows per block)
template <int NT>
__global__ void k_gemv_q8r(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                           float* __restrict__ Y, int N, int K, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int K_items = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)(K >> 8) * 272ULL;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 272;
        const int sub = it & 7;
        const float dw = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 a = q4[0], c = q4[1];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(a.x, x0.x, s); s = __dp4a(a.y, x0.y, s); s = __dp4a(a.z, x0.z, s); s = __dp4a(a.w, x0.w, s);
            s = __dp4a(c.x, x1.x, s); s = __dp4a(c.y, x1.y, s); s = __dp4a(c.z, x1.z, s); s = __dp4a(c.w, x1.w, s);
            acc[t] += dw * __low2float(xb->ds) * (float)s;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * y_stride + row] = v;
    }
}

// 8-lane-per-row Q8R GEMV (16 rows/block, 100% lane utilization for K%256==0 & 4x higher X L1 reuse for N>=4096!)
// Grid: ((N + 15) / 16), Block: 128
template <int NT>
__global__ void k_gemv_q8r_g8(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                              float* __restrict__ Y, int N, int K, int x_stride_b, int y_stride) {
    const int grp = threadIdx.x >> 3; // 0..15 (4 groups/warp)
    const int sub = threadIdx.x & 7;  // 0..7  (exact sub-block inside 256-weight superblock!)
    const int warp_row0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;
    if (warp_row0 >= N) return;
    const int row = blockIdx.x * 16 + grp;
    const int safe_row = (row < N) ? row : (N - 1);
    const int n_sb = K >> 8;
    const uint8_t* rp = W + (size_t)safe_row * (size_t)n_sb * 272ULL;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* b = rp + (size_t)sb * 272ULL;
        const float dw = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 a = q4[0], c = q4[1];
        const int it = (sb << 3) + sub;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(a.x, x0.x, s); s = __dp4a(a.y, x0.y, s); s = __dp4a(a.z, x0.z, s); s = __dp4a(a.w, x0.w, s);
            s = __dp4a(c.x, x1.x, s); s = __dp4a(c.y, x1.y, s); s = __dp4a(c.z, x1.z, s); s = __dp4a(c.w, x1.w, s);
            acc[t] += dw * __low2float(xb->ds) * (float)s;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = group_sum<8>(acc[t]);
        if (sub == 0 && row < N) Y[(size_t)t * y_stride + row] = v;
    }
}

// Dynamic-NT Q8R batched GEMM for prefill (tiles 8 tokens per block -> 2x fewer VRAM weight reads!)
// Grid: ((N+3)/4, (NT+7)/8), Block: 128
__global__ void k_gemm_q8r_batched(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                                   float* __restrict__ Y, int N, int K, int NT, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= N || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int K_items = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)(K >> 8) * 272ULL;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 272;
        const int sub = it & 7;
        const float dw = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 a = q4[0], c = q4[1];
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(a.x, x0.x, s); s = __dp4a(a.y, x0.y, s); s = __dp4a(a.z, x0.z, s); s = __dp4a(a.w, x0.w, s);
            s = __dp4a(c.x, x1.x, s); s = __dp4a(c.y, x1.y, s); s = __dp4a(c.z, x1.z, s); s = __dp4a(c.w, x1.w, s);
            acc[dt] += dw * __low2float(xb->ds) * (float)s;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float v = warp_sum(acc[dt]);
        if (lane == 0) Y[(size_t)(t0 + dt) * y_stride + row] = v;
    }
}

// Grouped wo_a Q8R GEMV: 8 groups, each group g=0..7 maps [4096] -> [1024]
// W is [8 * 1024, 4096] Q8R; X is [NT, 8 * 4096] quantized as q8_1_blk[NT, 1024]
// Y is [NT, 8 * 1024]
template <int NT>
__global__ void k_wo_a_q8r(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                           float* __restrict__ Y, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp; // 0..8191
    if (row >= 8192) return;
    const int g = row >> 10; // group 0..7
    const uint8_t* rp = W + (size_t)row * 16ULL * 272ULL; // 4096/256 = 16 superblocks
    const int x_g_off = g * 128; // 4096/32 = 128 items per group

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int it = lane; it < 128; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 272;
        const int sub = it & 7;
        const float dw = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 a = q4[0], c = q4[1];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + x_g_off + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(a.x, x0.x, s); s = __dp4a(a.y, x0.y, s); s = __dp4a(a.z, x0.z, s); s = __dp4a(a.w, x0.w, s);
            s = __dp4a(c.x, x1.x, s); s = __dp4a(c.y, x1.y, s); s = __dp4a(c.z, x1.z, s); s = __dp4a(c.w, x1.w, s);
            acc[t] += dw * __low2float(xb->ds) * (float)s;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * y_stride + row] = v;
    }
}

__global__ void k_wo_a_q8r_batched(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                                   float* __restrict__ Y, int NT, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= 8192 || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int g = row >> 10;
    const uint8_t* rp = W + (size_t)row * 16ULL * 272ULL;
    const int x_g_off = g * 128;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = lane; it < 128; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 272;
        const int sub = it & 7;
        const float dw = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 a = q4[0], c = q4[1];
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + x_g_off + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(a.x, x0.x, s); s = __dp4a(a.y, x0.y, s); s = __dp4a(a.z, x0.z, s); s = __dp4a(a.w, x0.w, s);
            s = __dp4a(c.x, x1.x, s); s = __dp4a(c.y, x1.y, s); s = __dp4a(c.z, x1.z, s); s = __dp4a(c.w, x1.w, s);
            acc[dt] += dw * __low2float(xb->ds) * (float)s;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float v = warp_sum(acc[dt]);
        if (lane == 0) Y[(size_t)(t0 + dt) * y_stride + row] = v;
    }
}

// Fused Shared-Expert gate+up+SwiGLU(clamp 10) in Q8R!
// Grid: ((2304 + 3)/4), Block: 128
template <int NT>
__global__ void k_shexp_gu_q8r(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                               const q8_1_blk* __restrict__ X, float* __restrict__ Mid,
                               int N, int K, int x_stride_b, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int K_items = K >> 5;
    const size_t rbytes = (size_t)(K >> 8) * 272ULL;
    const uint8_t* rg = Wg + (size_t)row * rbytes;
    const uint8_t* ru = Wu + (size_t)row * rbytes;

    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* bg = rg + (it >> 3) * 272;
        const uint8_t* bu = ru + (it >> 3) * 272;
        const int sub = it & 7;
        const float dwg = __half2float(*(const __half*)(bg + 2 * sub));
        const float dwu = __half2float(*(const __half*)(bu + 2 * sub));
        const int4* qg4 = (const int4*)(bg + 16 + 32 * sub);
        const int4* qu4 = (const int4*)(bu + 16 + 32 * sub);
        const int4 g0 = qg4[0], g1 = qg4[1], u0 = qu4[0], u1 = qu4[1];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float dx = __low2float(xb->ds);
            int sg = 0, su = 0;
            sg = __dp4a(g0.x, x0.x, sg); sg = __dp4a(g0.y, x0.y, sg); sg = __dp4a(g0.z, x0.z, sg); sg = __dp4a(g0.w, x0.w, sg);
            sg = __dp4a(g1.x, x1.x, sg); sg = __dp4a(g1.y, x1.y, sg); sg = __dp4a(g1.z, x1.z, sg); sg = __dp4a(g1.w, x1.w, sg);
            su = __dp4a(u0.x, x0.x, su); su = __dp4a(u0.y, x0.y, su); su = __dp4a(u0.z, x0.z, su); su = __dp4a(u0.w, x0.w, su);
            su = __dp4a(u1.x, x1.x, su); su = __dp4a(u1.y, x1.y, su); su = __dp4a(u1.z, x1.z, su); su = __dp4a(u1.w, x1.w, su);
            ag[t] += dwg * dx * (float)sg;
            au[t] += dwu * dx * (float)su;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            Mid[(size_t)t * N + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Batched Shared-Expert gate+up+SwiGLU for prefill (8 tokens per block -> 1 launch/layer instead of 342!)
// Grid: ((N+3)/4, (NT+7)/8), Block: 128
__global__ void k_shexp_gu_q8r_batched(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                       const q8_1_blk* __restrict__ X, float* __restrict__ Mid,
                                       int N, int K, int NT, int x_stride_b, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= N || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int K_items = K >> 5;
    const size_t rbytes = (size_t)(K >> 8) * 272ULL;
    const uint8_t* rg = Wg + (size_t)row * rbytes;
    const uint8_t* ru = Wu + (size_t)row * rbytes;

    float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* bg = rg + (it >> 3) * 272;
        const uint8_t* bu = ru + (it >> 3) * 272;
        const int sub = it & 7;
        const float dwg = __half2float(*(const __half*)(bg + 2 * sub));
        const float dwu = __half2float(*(const __half*)(bu + 2 * sub));
        const int4* qg4 = (const int4*)(bg + 16 + 32 * sub);
        const int4* qu4 = (const int4*)(bu + 16 + 32 * sub);
        const int4 g0 = qg4[0], g1 = qg4[1], u0 = qu4[0], u1 = qu4[1];
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float dx = __low2float(xb->ds);
            int sg = 0, su = 0;
            sg = __dp4a(g0.x, x0.x, sg); sg = __dp4a(g0.y, x0.y, sg); sg = __dp4a(g0.z, x0.z, sg); sg = __dp4a(g0.w, x0.w, sg);
            sg = __dp4a(g1.x, x1.x, sg); sg = __dp4a(g1.y, x1.y, sg); sg = __dp4a(g1.z, x1.z, sg); sg = __dp4a(g1.w, x1.w, sg);
            su = __dp4a(u0.x, x0.x, su); su = __dp4a(u0.y, x0.y, su); su = __dp4a(u0.z, x0.z, su); su = __dp4a(u0.w, x0.w, su);
            su = __dp4a(u1.x, x1.x, su); su = __dp4a(u1.y, x1.y, su); su = __dp4a(u1.z, x1.z, su); su = __dp4a(u1.w, x1.w, su);
            ag[dt] += dwg * dx * (float)sg;
            au[dt] += dwu * dx * (float)su;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float g = warp_sum(ag[dt]);
        float u = warp_sum(au[dt]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            Mid[(size_t)(t0 + dt) * N + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// ------------------------------------------------------------------ 3b. Q4R Dense GEMV (5.0 bpw asymmetric Q4_1, 160B / 256 weights)
// Superblock (160B, 32-byte aligned): half2 dm[8] (32B: .x=d, .y=m) + uint8 qs[8][16] (128B: lo=u[0..15], hi=u[16..31]).
// Weight i = d * u_i + m (u_i in 0..15). Exact dot with q8_1_blk: d * dx * dp4a(u, xq) + m * xs!
template <int NT>
__global__ void k_gemv_q4r(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                           float* __restrict__ Y, int N, int K, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int K_items = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)(K >> 8) * 160ULL;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
        const int4 qv = *(const int4*)(b + 32 + 16 * sub);
        const int lo0 = qv.x & 0x0F0F0F0F;
        const int lo1 = qv.y & 0x0F0F0F0F;
        const int lo2 = qv.z & 0x0F0F0F0F;
        const int lo3 = qv.w & 0x0F0F0F0F;
        const int hi0 = (int)(((uint32_t)qv.x >> 4) & 0x0F0F0F0Fu);
        const int hi1 = (int)(((uint32_t)qv.y >> 4) & 0x0F0F0F0Fu);
        const int hi2 = (int)(((uint32_t)qv.z >> 4) & 0x0F0F0F0Fu);
        const int hi3 = (int)(((uint32_t)qv.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int s = 0;
            s = __dp4a(lo0, x0.x, s); s = __dp4a(lo1, x0.y, s); s = __dp4a(lo2, x0.z, s); s = __dp4a(lo3, x0.w, s);
            s = __dp4a(hi0, x1.x, s); s = __dp4a(hi1, x1.y, s); s = __dp4a(hi2, x1.z, s); s = __dp4a(hi3, x1.w, s);
            acc[t] += dm.x * xds.x * (float)s + dm.y * xds.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * y_stride + row] = v;
    }
}

// 8-lane-per-row Q4R GEMV (16 rows/block, exact 128B cache-line per 8-lane group, 100% lane utilization for wq_b/shexp_down/wo_b/output!)
// Grid: ((N + 15) / 16), Block: 128
template <int NT>
__global__ void k_gemv_q4r_g8(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                              float* __restrict__ Y, int N, int K, int x_stride_b, int y_stride) {
    const int grp = threadIdx.x >> 3; // 0..15
    const int sub = threadIdx.x & 7;  // 0..7
    const int warp_row0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;
    if (warp_row0 >= N) return;
    const int row = blockIdx.x * 16 + grp;
    const int safe_row = (row < N) ? row : (N - 1);
    const int n_sb = K >> 8;
    const uint8_t* rp = W + (size_t)safe_row * (size_t)n_sb * 160ULL;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* b = rp + (size_t)sb * 160ULL;
        const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
        const int4 qv = *(const int4*)(b + 32 + 16 * sub);
        const int lo0 = qv.x & 0x0F0F0F0F;
        const int lo1 = qv.y & 0x0F0F0F0F;
        const int lo2 = qv.z & 0x0F0F0F0F;
        const int lo3 = qv.w & 0x0F0F0F0F;
        const int hi0 = (int)(((uint32_t)qv.x >> 4) & 0x0F0F0F0Fu);
        const int hi1 = (int)(((uint32_t)qv.y >> 4) & 0x0F0F0F0Fu);
        const int hi2 = (int)(((uint32_t)qv.z >> 4) & 0x0F0F0F0Fu);
        const int hi3 = (int)(((uint32_t)qv.w >> 4) & 0x0F0F0F0Fu);
        const int it = (sb << 3) + sub;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int s = 0;
            s = __dp4a(lo0, x0.x, s); s = __dp4a(lo1, x0.y, s); s = __dp4a(lo2, x0.z, s); s = __dp4a(lo3, x0.w, s);
            s = __dp4a(hi0, x1.x, s); s = __dp4a(hi1, x1.y, s); s = __dp4a(hi2, x1.z, s); s = __dp4a(hi3, x1.w, s);
            acc[t] += dm.x * xds.x * (float)s + dm.y * xds.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = group_sum<8>(acc[t]);
        if (sub == 0 && row < N) Y[(size_t)t * y_stride + row] = v;
    }
}

__global__ void k_gemm_q4r_batched(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                                   float* __restrict__ Y, int N, int K, int NT, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= N || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int K_items = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)(K >> 8) * 160ULL;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
        const int4 qv = *(const int4*)(b + 32 + 16 * sub);
        const int lo0 = qv.x & 0x0F0F0F0F;
        const int lo1 = qv.y & 0x0F0F0F0F;
        const int lo2 = qv.z & 0x0F0F0F0F;
        const int lo3 = qv.w & 0x0F0F0F0F;
        const int hi0 = (int)(((uint32_t)qv.x >> 4) & 0x0F0F0F0Fu);
        const int hi1 = (int)(((uint32_t)qv.y >> 4) & 0x0F0F0F0Fu);
        const int hi2 = (int)(((uint32_t)qv.z >> 4) & 0x0F0F0F0Fu);
        const int hi3 = (int)(((uint32_t)qv.w >> 4) & 0x0F0F0F0Fu);
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int s = 0;
            s = __dp4a(lo0, x0.x, s); s = __dp4a(lo1, x0.y, s); s = __dp4a(lo2, x0.z, s); s = __dp4a(lo3, x0.w, s);
            s = __dp4a(hi0, x1.x, s); s = __dp4a(hi1, x1.y, s); s = __dp4a(hi2, x1.z, s); s = __dp4a(hi3, x1.w, s);
            acc[dt] += dm.x * xds.x * (float)s + dm.y * xds.y;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float v = warp_sum(acc[dt]);
        if (lane == 0) Y[(size_t)(t0 + dt) * y_stride + row] = v;
    }
}

template <int NT>
__global__ void k_wo_a_q4r(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                           float* __restrict__ Y, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= 8192) return;
    const int g = row >> 10;
    const uint8_t* rp = W + (size_t)row * 16ULL * 160ULL;
    const int x_g_off = g * 128;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int it = lane; it < 128; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
        const int4 qv = *(const int4*)(b + 32 + 16 * sub);
        const int lo0 = qv.x & 0x0F0F0F0F;
        const int lo1 = qv.y & 0x0F0F0F0F;
        const int lo2 = qv.z & 0x0F0F0F0F;
        const int lo3 = qv.w & 0x0F0F0F0F;
        const int hi0 = (int)(((uint32_t)qv.x >> 4) & 0x0F0F0F0Fu);
        const int hi1 = (int)(((uint32_t)qv.y >> 4) & 0x0F0F0F0Fu);
        const int hi2 = (int)(((uint32_t)qv.z >> 4) & 0x0F0F0F0Fu);
        const int hi3 = (int)(((uint32_t)qv.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + x_g_off + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int s = 0;
            s = __dp4a(lo0, x0.x, s); s = __dp4a(lo1, x0.y, s); s = __dp4a(lo2, x0.z, s); s = __dp4a(lo3, x0.w, s);
            s = __dp4a(hi0, x1.x, s); s = __dp4a(hi1, x1.y, s); s = __dp4a(hi2, x1.z, s); s = __dp4a(hi3, x1.w, s);
            acc[t] += dm.x * xds.x * (float)s + dm.y * xds.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * y_stride + row] = v;
    }
}

__global__ void k_wo_a_q4r_batched(const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ X,
                                   float* __restrict__ Y, int NT, int x_stride_b, int y_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= 8192 || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int g = row >> 10;
    const uint8_t* rp = W + (size_t)row * 16ULL * 160ULL;
    const int x_g_off = g * 128;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = lane; it < 128; it += 32) {
        const uint8_t* b = rp + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
        const int4 qv = *(const int4*)(b + 32 + 16 * sub);
        const int lo0 = qv.x & 0x0F0F0F0F;
        const int lo1 = qv.y & 0x0F0F0F0F;
        const int lo2 = qv.z & 0x0F0F0F0F;
        const int lo3 = qv.w & 0x0F0F0F0F;
        const int hi0 = (int)(((uint32_t)qv.x >> 4) & 0x0F0F0F0Fu);
        const int hi1 = (int)(((uint32_t)qv.y >> 4) & 0x0F0F0F0Fu);
        const int hi2 = (int)(((uint32_t)qv.z >> 4) & 0x0F0F0F0Fu);
        const int hi3 = (int)(((uint32_t)qv.w >> 4) & 0x0F0F0F0Fu);
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + x_g_off + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int s = 0;
            s = __dp4a(lo0, x0.x, s); s = __dp4a(lo1, x0.y, s); s = __dp4a(lo2, x0.z, s); s = __dp4a(lo3, x0.w, s);
            s = __dp4a(hi0, x1.x, s); s = __dp4a(hi1, x1.y, s); s = __dp4a(hi2, x1.z, s); s = __dp4a(hi3, x1.w, s);
            acc[dt] += dm.x * xds.x * (float)s + dm.y * xds.y;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float v = warp_sum(acc[dt]);
        if (lane == 0) Y[(size_t)(t0 + dt) * y_stride + row] = v;
    }
}

template <int NT>
__global__ void k_shexp_gu_q4r(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                               const q8_1_blk* __restrict__ X, float* __restrict__ Mid,
                               int N, int K, int x_stride_b, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int K_items = K >> 5;
    const size_t rbytes = (size_t)(K >> 8) * 160ULL;
    const uint8_t* rg = Wg + (size_t)row * rbytes;
    const uint8_t* ru = Wu + (size_t)row * rbytes;

    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* bg = rg + (it >> 3) * 160;
        const uint8_t* bu = ru + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dmg = __half22float2(*(const __half2*)(bg + 4 * sub));
        const float2 dmu = __half22float2(*(const __half2*)(bu + 4 * sub));
        const int4 qg = *(const int4*)(bg + 32 + 16 * sub);
        const int4 qu = *(const int4*)(bu + 32 + 16 * sub);
        const int gl0 = qg.x & 0x0F0F0F0F, gl1 = qg.y & 0x0F0F0F0F, gl2 = qg.z & 0x0F0F0F0F, gl3 = qg.w & 0x0F0F0F0F;
        const int gh0 = (int)(((uint32_t)qg.x >> 4) & 0x0F0F0F0Fu), gh1 = (int)(((uint32_t)qg.y >> 4) & 0x0F0F0F0Fu);
        const int gh2 = (int)(((uint32_t)qg.z >> 4) & 0x0F0F0F0Fu), gh3 = (int)(((uint32_t)qg.w >> 4) & 0x0F0F0F0Fu);
        const int ul0 = qu.x & 0x0F0F0F0F, ul1 = qu.y & 0x0F0F0F0F, ul2 = qu.z & 0x0F0F0F0F, ul3 = qu.w & 0x0F0F0F0F;
        const int uh0 = (int)(((uint32_t)qu.x >> 4) & 0x0F0F0F0Fu), uh1 = (int)(((uint32_t)qu.y >> 4) & 0x0F0F0F0Fu);
        const int uh2 = (int)(((uint32_t)qu.z >> 4) & 0x0F0F0F0Fu), uh3 = (int)(((uint32_t)qu.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const q8_1_blk* xb = X + (size_t)t * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int sg = 0, su = 0;
            sg = __dp4a(gl0, x0.x, sg); sg = __dp4a(gl1, x0.y, sg); sg = __dp4a(gl2, x0.z, sg); sg = __dp4a(gl3, x0.w, sg);
            sg = __dp4a(gh0, x1.x, sg); sg = __dp4a(gh1, x1.y, sg); sg = __dp4a(gh2, x1.z, sg); sg = __dp4a(gh3, x1.w, sg);
            su = __dp4a(ul0, x0.x, su); su = __dp4a(ul1, x0.y, su); su = __dp4a(ul2, x0.z, su); su = __dp4a(ul3, x0.w, su);
            su = __dp4a(uh0, x1.x, su); su = __dp4a(uh1, x1.y, su); su = __dp4a(uh2, x1.z, su); su = __dp4a(uh3, x1.w, su);
            ag[t] += dmg.x * xds.x * (float)sg + dmg.y * xds.y;
            au[t] += dmu.x * xds.x * (float)su + dmu.y * xds.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            Mid[(size_t)t * N + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

__global__ void k_shexp_gu_q4r_batched(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                       const q8_1_blk* __restrict__ X, float* __restrict__ Mid,
                                       int N, int K, int NT, int x_stride_b, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (row >= N || t0 >= NT) return;
    const int nt_loc = (NT - t0 < 8) ? (NT - t0) : 8;
    const int K_items = K >> 5;
    const size_t rbytes = (size_t)(K >> 8) * 160ULL;
    const uint8_t* rg = Wg + (size_t)row * rbytes;
    const uint8_t* ru = Wu + (size_t)row * rbytes;

    float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
    for (int it = lane; it < K_items; it += 32) {
        const uint8_t* bg = rg + (it >> 3) * 160;
        const uint8_t* bu = ru + (it >> 3) * 160;
        const int sub = it & 7;
        const float2 dmg = __half22float2(*(const __half2*)(bg + 4 * sub));
        const float2 dmu = __half22float2(*(const __half2*)(bu + 4 * sub));
        const int4 qg = *(const int4*)(bg + 32 + 16 * sub);
        const int4 qu = *(const int4*)(bu + 32 + 16 * sub);
        const int gl0 = qg.x & 0x0F0F0F0F, gl1 = qg.y & 0x0F0F0F0F, gl2 = qg.z & 0x0F0F0F0F, gl3 = qg.w & 0x0F0F0F0F;
        const int gh0 = (int)(((uint32_t)qg.x >> 4) & 0x0F0F0F0Fu), gh1 = (int)(((uint32_t)qg.y >> 4) & 0x0F0F0F0Fu);
        const int gh2 = (int)(((uint32_t)qg.z >> 4) & 0x0F0F0F0Fu), gh3 = (int)(((uint32_t)qg.w >> 4) & 0x0F0F0F0Fu);
        const int ul0 = qu.x & 0x0F0F0F0F, ul1 = qu.y & 0x0F0F0F0F, ul2 = qu.z & 0x0F0F0F0F, ul3 = qu.w & 0x0F0F0F0F;
        const int uh0 = (int)(((uint32_t)qu.x >> 4) & 0x0F0F0F0Fu), uh1 = (int)(((uint32_t)qu.y >> 4) & 0x0F0F0F0Fu);
        const int uh2 = (int)(((uint32_t)qu.z >> 4) & 0x0F0F0F0Fu), uh3 = (int)(((uint32_t)qu.w >> 4) & 0x0F0F0F0Fu);
        for (int dt = 0; dt < nt_loc; ++dt) {
            const q8_1_blk* xb = X + (size_t)(t0 + dt) * x_stride_b + it;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float2 xds = __half22float2(xb->ds);
            int sg = 0, su = 0;
            sg = __dp4a(gl0, x0.x, sg); sg = __dp4a(gl1, x0.y, sg); sg = __dp4a(gl2, x0.z, sg); sg = __dp4a(gl3, x0.w, sg);
            sg = __dp4a(gh0, x1.x, sg); sg = __dp4a(gh1, x1.y, sg); sg = __dp4a(gh2, x1.z, sg); sg = __dp4a(gh3, x1.w, sg);
            su = __dp4a(ul0, x0.x, su); su = __dp4a(ul1, x0.y, su); su = __dp4a(ul2, x0.z, su); su = __dp4a(ul3, x0.w, su);
            su = __dp4a(uh0, x1.x, su); su = __dp4a(uh1, x1.y, su); su = __dp4a(uh2, x1.z, su); su = __dp4a(uh3, x1.w, su);
            ag[dt] += dmg.x * xds.x * (float)sg + dmg.y * xds.y;
            au[dt] += dmu.x * xds.x * (float)su + dmu.y * xds.y;
        }
    }
    for (int dt = 0; dt < nt_loc; ++dt) {
        float g = warp_sum(ag[dt]);
        float u = warp_sum(au[dt]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            Mid[(size_t)(t0 + dt) * N + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// ------------------------------------------------------------------ 4. F32 & BF16 Linear (Router, Indexer proj/k, Markov/Conf)
// F32 weight [N, K] x F32 input [NT, K] -> F32 [NT, N]
// Grid: ((N+3)/4, NT), Block: 128
__global__ void k_gemv_f32(const float* __restrict__ W, const float* __restrict__ X,
                           float* __restrict__ Y, int N, int K, float scale = 1.0f) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (row >= N) return;
    const float4* wp = (const float4*)(W + (size_t)row * K);
    const float4* xp = (const float4*)(X + (size_t)tok * K);
    const int k4 = K >> 2;
    float s = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 w = wp[i], x = xp[i];
        s += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
    s = warp_sum(s);
    if (lane == 0) Y[(size_t)tok * N + row] = s * scale;
}

// Multi-token F32 GEMV (loads W ONCE across all NT tokens -> 6x less gate_inp VRAM traffic!)
// Grid: ((N+3)/4), Block: 128
template <int NT>
__global__ void k_gemv_f32_mt(const float* __restrict__ W, const float* __restrict__ X,
                              float* __restrict__ Y, int N, int K, float scale = 1.0f) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const float4* wp = (const float4*)(W + (size_t)row * K);
    const int k4 = K >> 2;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 w = wp[i];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 x = ((const float4*)(X + (size_t)t * K))[i];
            acc[t] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * N + row] = s * scale;
    }
}

// BF16 weight [N, K] x F32 input [NT, K] -> F32 [NT, N]
__global__ void k_gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, int N, int K, float scale = 1.0f, bool add = false) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (row >= N) return;
    const uint16_t* wp = W + (size_t)row * K;
    const float4* xp = (const float4*)(X + (size_t)tok * K);
    const int k4 = K >> 2;
    float s = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 w = ld_w4(wp + i * 4);
        float4 x = xp[i];
        s += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
    s = warp_sum(s);
    if (lane == 0) {
        if (add) Y[(size_t)tok * N + row] += s * scale;
        else     Y[(size_t)tok * N + row]  = s * scale;
    }
}

// Multi-token BF16 GEMV (loads W ONCE across all NT tokens -> 5x-6x less dl.gate_w & idx_proj VRAM traffic!)
// Grid: ((N+3)/4), Block: 128
template <int NT>
__global__ void k_gemv_bf16_mt(const uint16_t* __restrict__ W, const float* __restrict__ X,
                               float* __restrict__ Y, int N, int K, float scale = 1.0f) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const uint16_t* wp = W + (size_t)row * K;
    const int k4 = K >> 2;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 w = ld_w4(wp + i * 4);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 x = ((const float4*)(X + (size_t)t * K))[i];
            acc[t] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * N + row] = s * scale;
    }
}

// ------------------------------------------------------------------ 5. Single-pass mHC (hc_mult = 4, 20-iter Sinkhorn)
// Step A: parallel rsqrt + 24-row dot product across 24 blocks (uses 24 SMs instead of 1 SM -> 15x faster!)
// Grid: (24, NT), Block: 256 -> writes mixes[NT, 24]
__global__ void k_hc_mixes_dot(const float* __restrict__ x, const float* __restrict__ hc_fn,
                               float* __restrict__ mixes_out, int dim, float norm_eps) {
    const int m = blockIdx.x;   // 0..23
    const int tok = blockIdx.y;
    const int hc_dim = 4 * dim; // 20480
    const float4* x4 = (const float4*)(x + (size_t)tok * hc_dim);
    const float4* w4 = (const float4*)(hc_fn + (size_t)m * hc_dim);
    const int k4 = hc_dim >> 2; // 5120

    double ss = 0.0;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        float4 a = x4[i], b = w4[i];
        ss += (double)a.x * (double)a.x + (double)a.y * (double)a.y
            + (double)a.z * (double)a.z + (double)a.w * (double)a.w;
        dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    __shared__ double sm_ss[8];
    __shared__ float sm_dot[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
    }
    if (lane == 0) { sm_ss[warp] = ss; sm_dot[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        double vs = (lane < 8) ? sm_ss[lane] : 0.0;
        float  vd = (lane < 8) ? sm_dot[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            vs += __shfl_xor_sync(0xffffffffu, vs, o);
            vd += __shfl_xor_sync(0xffffffffu, vd, o);
        }
        if (lane == 0) {
            float inv_rms = (float)rsqrt(vs / (double)hc_dim + (double)norm_eps);
            mixes_out[(size_t)tok * 24 + m] = vd * inv_rms;
        }
    }
}

// Multi-token mHC mixes dot: loads hc_fn[24, 20480] ONCE across all NT tokens (6x less VRAM BW, 1 barrier!)
// Grid: 24, Block: 256 -> writes mixes_out[NT, 24]
template <int NT>
__global__ void k_hc_mixes_dot_mt(const float* __restrict__ x, const float* __restrict__ hc_fn,
                                  float* __restrict__ mixes_out, int dim, float norm_eps) {
    const int m = blockIdx.x;   // 0..23
    const int hc_dim = 4 * dim; // 20480
    const float4* w4 = (const float4*)(hc_fn + (size_t)m * hc_dim);
    const int k4 = hc_dim >> 2; // 5120

    double ss[NT];
    float dot[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ss[t] = 0.0; dot[t] = 0.0f; }

    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 b = w4[i];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 a = ((const float4*)(x + (size_t)t * hc_dim))[i];
            ss[t] += (double)a.x * (double)a.x + (double)a.y * (double)a.y
                   + (double)a.z * (double)a.z + (double)a.w * (double)a.w;
            dot[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    __shared__ double sm_ss[NT][8];
    __shared__ float sm_dot[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        double s = ss[t];
        float  d = dot[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, o);
            d += __shfl_xor_sync(0xffffffffu, d, o);
        }
        if (lane == 0) { sm_ss[t][warp] = s; sm_dot[t][warp] = d; }
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            double vs = (lane < 8) ? sm_ss[t][lane] : 0.0;
            float  vd = (lane < 8) ? sm_dot[t][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                vs += __shfl_xor_sync(0xffffffffu, vs, o);
                vd += __shfl_xor_sync(0xffffffffu, vd, o);
            }
            if (lane == 0) {
                float inv_rms = (float)rsqrt(vs / (double)hc_dim + (double)norm_eps);
                mixes_out[(size_t)t * 24 + m] = vd * inv_rms;
            }
        }
    }
}

// Step B: affine + sigmoid + 20-iter Sinkhorn on mixes[NT, 24] (16-lane warp-register parallel, 16x faster!)
// Grid: NT, Block: 32
__global__ void k_hc_sinkhorn(const float* __restrict__ mixes_in,
                              const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                              float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
                              float hc_eps, int sinkhorn_iters) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (lanes 0..15 own 4x4 matrix C[src=lane>>2][dst=lane&3]!)
    const float* mixes = mixes_in + (size_t)tok * 24;
    const float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];
    if (lane < 4) {
        float vp = mixes[lane] * s_pre + hc_base[lane];
        pre_out[tok * 4 + lane] = 1.0f / (1.0f + expf(-vp)) + hc_eps;
        float vo = mixes[4 + lane] * s_post + hc_base[4 + lane];
        post_out[tok * 4 + lane] = 2.0f / (1.0f + expf(-vo));
    }
    float c = (lane < 16) ? (mixes[8 + lane] * s_comb + hc_base[8 + lane]) : -1e30f;
    // Row softmax across dst = 0..3 (bits 0..1 of lane -> XOR 1, XOR 2)
    float mx = c;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    c = (lane < 16) ? expf(c - mx) : 0.0f;
    float rsum = c;
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    c = (lane < 16) ? (c / rsum + hc_eps) : 0.0f;

    auto norm_cols = [&]() {
        float s = c;
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        c = (lane < 16) ? (c / (s + hc_eps)) : 0.0f;
    };
    auto norm_rows = [&]() {
        float s = c;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        c = (lane < 16) ? (c / (s + hc_eps)) : 0.0f;
    };
    norm_cols();
    for (int it = 1; it < sinkhorn_iters; ++it) {
        norm_rows();
        norm_cols();
    }
    if (lane < 16) comb_out[tok * 16 + lane] = c;
}

// hc_pre: y[tok, d] = sum_{c=0..3} pre[tok, c] * x[tok, c, d]
// Also supports fused RMSNorm output if norm_w != nullptr! (Saves a whole pass!)
// Grid: NT, Block: 256
__global__ void k_hc_pre_rmsnorm(const float* __restrict__ x, const float* __restrict__ pre,
                                 const float* __restrict__ norm_w, float* __restrict__ y,
                                 int dim, float eps, bool identity_pre) {
    const int tok = blockIdx.x;
    const float* xp = x + (size_t)tok * 4 * dim;
    float* yp = y + (size_t)tok * dim;
    float p0 = identity_pre ? 1.0f : pre[tok * 4 + 0];
    float p1 = identity_pre ? 0.0f : pre[tok * 4 + 1];
    float p2 = identity_pre ? 0.0f : pre[tok * 4 + 2];
    float p3 = identity_pre ? 0.0f : pre[tok * 4 + 3];

    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = p0 * xp[i] + p1 * xp[dim + i] + p2 * xp[2 * dim + i] + p3 * xp[3 * dim + i];
        yp[i] = v;
        ss += (double)v * (double)v;
    }
    if (!norm_w) return;
    __shared__ double sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[0] = rsqrt(v / (double)dim + (double)eps);
    }
    __syncthreads();
    const float sc = (float)sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yp[i] = yp[i] * sc * norm_w[i];
    }
}

// hc_post (in-place update of residual stream h[NT, 4, dim]):
// out[dst, d] = post[dst] * sub_out[d] + sum_{src=0..3} comb[src*4 + dst] * h[src, d]
// Grid: ((dim+255)/256, NT), Block: 256
__global__ void k_hc_post_inplace(float* __restrict__ h, const float* __restrict__ sub_out,
                                  const float* __restrict__ post, const float* __restrict__ comb, int dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= dim) return;
    float* hp = h + (size_t)tok * 4 * dim;
    const float s = sub_out[(size_t)tok * dim + d];
    const float r0 = hp[0 * dim + d], r1 = hp[1 * dim + d], r2 = hp[2 * dim + d], r3 = hp[3 * dim + d];
    const float* po = post + tok * 4;
    const float* C  = comb + tok * 16;
    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        hp[dst * dim + d] = po[dst] * s
            + C[0 * 4 + dst] * r0 + C[1 * 4 + dst] * r1 + C[2 * 4 + dst] * r2 + C[3 * 4 + dst] * r3;
    }
}

// Store mean over hc=4 streams into main_hidden[tok, slot*dim + d] (for DSpark target layers 37,38,39)
__global__ void k_hc_mean_store(const float* __restrict__ h, float* __restrict__ main_hidden,
                                int dim, int slot, int total_dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= dim) return;
    const float* hp = h + (size_t)tok * 4 * dim;
    main_hidden[(size_t)tok * total_dim + slot * dim + d] =
        0.25f * (hp[d] + hp[dim + d] + hp[2 * dim + d] + hp[3 * dim + d]);
}

// ------------------------------------------------------------------ 6. Engram gated residual (layers 1 & 14)
// kv is [NT, 5 * 5120] (first 4*5120 = key[4,5120], last 5120 = val[5120])
// egate is [4, 5120] F32; h is [NT, 4, 5120] updated in-place.
// Grid: (4, NT), Block: 256 (one block per (hc_copy, token))
__global__ void k_engram_apply(float* __restrict__ h, const float* __restrict__ kv,
                               const float* __restrict__ egate, int dim, float eps) {
    const int c = blockIdx.x;   // 0..3
    const int tok = blockIdx.y;
    float* hp = h + ((size_t)tok * 4 + c) * dim;
    const float* kp = kv + (size_t)tok * 5 * dim + c * dim;
    const float* vp = kv + (size_t)tok * 5 * dim + 4 * dim;
    const float* gp = egate + c * dim;

    double sh = 0.0, sk = 0.0, dot = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        double hv = (double)hp[i], kvv = (double)kp[i], wv = (double)gp[i];
        sh += hv * hv;
        sk += kvv * kvv;
        dot += hv * kvv * wv;
    }
    __shared__ double sm_h[8], sm_k[8], sm_d[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sh  += __shfl_xor_sync(0xffffffffu, sh, o);
        sk  += __shfl_xor_sync(0xffffffffu, sk, o);
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
    }
    if (lane == 0) { sm_h[warp] = sh; sm_k[warp] = sk; sm_d[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        double vh = (lane < 8) ? sm_h[lane] : 0.0;
        double vk = (lane < 8) ? sm_k[lane] : 0.0;
        double vd = (lane < 8) ? sm_d[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            vh += __shfl_xor_sync(0xffffffffu, vh, o);
            vk += __shfl_xor_sync(0xffffffffu, vk, o);
            vd += __shfl_xor_sync(0xffffffffu, vd, o);
        }
        if (lane == 0) {
            double rstd = rsqrt(vh / (double)dim + (double)eps) * rsqrt(vk / (double)dim + (double)eps);
            float d_val = (float)(vd * rstd / sqrt((double)dim));
            float mag = sqrtf(fmaxf(fabsf(d_val), 1e-6f));
            float smag = (d_val < 0.0f) ? -mag : mag;
            sm_d[0] = (double)(1.0f / (1.0f + expf(-smag)));
        }
    }
    __syncthreads();
    const float gate = (float)sm_d[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        hp[i] += gate * vp[i];
    }
}

// ------------------------------------------------------------------ 7. RoPE (forward & inverse, trailing rope_dim=64 adjacent pairs)
// freqs: [32] precomputed inverse frequencies (either base=10000 or YaRN base=160000)
// x: [NT, n_heads, head_dim]; rotates last 64 dims [head_dim-64 .. head_dim-1]
// Grid: (n_heads, NT), Block: 32
__global__ void k_rope_tail64(float* __restrict__ x, const float* __restrict__ freqs32,
                              int pos0, int pos_step, int n_heads, int head_dim, bool inverse) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int j = threadIdx.x; // 0..31
    const float pos = (float)(pos0 + tok * pos_step);
    const float ang = pos * freqs32[j];
    float s, c;
    __sincosf(ang, &s, &c);
    if (inverse) s = -s;
    float* p = x + ((size_t)tok * n_heads + h) * head_dim + (head_dim - 64) + 2 * j;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
}

// Copy window KV into ring buffer (FP32)
// Grid: NT, Block: 256
__global__ void k_store_win_kv(const float* __restrict__ kv, float* __restrict__ ring,
                               int pos0, int win_size, int head_dim) {
    const int tok = blockIdx.x;
    const int slot = (pos0 + tok) % win_size;
    const float* src = kv + (size_t)tok * head_dim;
    float* dst = ring + (size_t)slot * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
}

// ------------------------------------------------------------------ 8. Compressor (ratio=2 softmax pool)
// Handles arbitrary NT tokens starting at pos0. Updates comp_kv_state[2,512], comp_sc_state[2,512].
// Writes completed un-RoPE'd latents into latent_out[n_comp_new, 512] (where n_comp_new = (pos0+NT)/2 - pos0/2).
// Grid: 1, Block: 512 (each thread handles 1 dim d=0..511 across all NT tokens!)
__global__ void k_compress_r2(const float* __restrict__ skv, const float* __restrict__ ssc,
                              float* __restrict__ st_kv, float* __restrict__ st_sc,
                              float* __restrict__ latent_out, int pos0, int NT, int head_dim) {
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    float k0 = st_kv[0 * head_dim + d], k1 = st_kv[1 * head_dim + d];
    float s0 = st_sc[0 * head_dim + d], s1 = st_sc[1 * head_dim + d];
    int out_idx = 0;
    for (int t = 0; t < NT; ++t) {
        int pos = pos0 + t;
        int slot = pos & 1;
        float kv = skv[(size_t)t * head_dim + d];
        float sc = ssc[(size_t)t * head_dim + d];
        if (slot == 0) { k0 = kv; s0 = sc; }
        else           { k1 = kv; s1 = sc; }
        if ((pos & 1) == 1) {
            float mx = fmaxf(s0, s1);
            float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
            float inv = 1.0f / (e0 + e1);
            latent_out[(size_t)out_idx * head_dim + d] = (k0 * e0 + k1 * e1) * inv;
            out_idx++;
        }
    }
    st_kv[0 * head_dim + d] = k0; st_kv[1 * head_dim + d] = k1;
    st_sc[0 * head_dim + d] = s0; st_sc[1 * head_dim + d] = s1;
}

// Store compressed KV [n_new, 512] and Indexer K [n_new, 128] into FP16 caches starting at group g0
__global__ void k_store_comp_f16(const float* __restrict__ src, __half* __restrict__ cache,
                                 int g0, int n_new, int dim) {
    const int g = blockIdx.x;
    if (g >= n_new) return;
    const float* sp = src + (size_t)g * dim;
    __half* dp = cache + (size_t)(g0 + g) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dp[i] = __float2half(sp[i]);
}

// ------------------------------------------------------------------ 9. Lightning Indexer + Candidate Blocks + Top-512
// Computes score[tok, j] = sum_{h=0..31} max(0, dot(iq[tok,h], ik[j])) * iw[tok,h]
// for j in [0, comp_len_tok), masked to -INF for j >= comp_len_tok or outside candidate blocks.
// Grid: ((max_comp + 3)/4, NT), Block: 128 (4 warps, 1 compressed pos j per warp!)
__global__ void k_indexer_scores(const float* __restrict__ iq, const __half* __restrict__ ik_cache,
                                 const float* __restrict__ iw, const uint8_t* __restrict__ cand_keep,
                                 float* __restrict__ scores, int pos0, int ratio, int max_comp,
                                 int cand_stride_b, bool use_cand) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (j >= max_comp) return;
    const int comp_len = (pos0 + tok + 1) / ratio;
    if (j >= comp_len || (use_cand && cand_keep[(size_t)tok * cand_stride_b + (j >> 3)] == 0)) {
        if (lane == 0) scores[(size_t)tok * max_comp + j] = -1e30f;
        return;
    }
    // Load ik[j] (128 halves -> 4 floats per lane!)
    const __half* ikp = ik_cache + (size_t)j * 128;
    float k0 = __half2float(ikp[lane +  0]);
    float k1 = __half2float(ikp[lane + 32]);
    float k2 = __half2float(ikp[lane + 64]);
    float k3 = __half2float(ikp[lane + 96]);

    const float* iqp = iq + (size_t)tok * 32 * 128;
    const float* iwp = iw + (size_t)tok * 32;
    float total = 0.0f;
    for (int h = 0; h < 32; ++h) {
        const float* qh = iqp + h * 128;
        float dot = qh[lane + 0] * k0 + qh[lane + 32] * k1 + qh[lane + 64] * k2 + qh[lane + 96] * k3;
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * iwp[h];
    }
    if (lane == 0) scores[(size_t)tok * max_comp + j] = total;
}

// Warp-reduced 256-thread block sum (zero atomic contention!)
__device__ __forceinline__ int block_sum_256(int val, int* sm_w) {
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if (l == 0) sm_w[w] = val;
    __syncthreads();
    if (w == 0) {
        int s = (l < 8) ? sm_w[l] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (l == 0) sm_w[0] = s;
    }
    __syncthreads();
    return sm_w[0];
}

// 256-thread exclusive prefix sum of boolean pred across block (sm_w needs 9 ints)
__device__ __forceinline__ int block_excl_scan_bool_256(bool pred, int* sm_w, int* out_total) {
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const unsigned mask = __ballot_sync(0xffffffffu, pred);
    const int w_cnt = __popc(mask);
    const int lane_pre = __popc(mask & ((1u << l) - 1u));
    if (l == 0) sm_w[w] = w_cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < 8; ++i) {
            int c = sm_w[i];
            sm_w[i] = acc;
            acc += c;
        }
        sm_w[8] = acc;
    }
    __syncthreads();
    *out_total = sm_w[8];
    return sm_w[w] + lane_pre;
}

// Select top-K (K <= 512) compressed indices per token from scores[NT, max_comp], sorted ascending!
// Also optionally builds cand_keep[NT, n_blocks] (block_size=8, topk_blocks=2048) at cand_src=20.
// Grid: NT, Block: 256 (100% coalesced parallel binary search + strictly-ascending parallel compaction!)
__global__ void k_indexer_topk512(const float* __restrict__ scores, int32_t* __restrict__ topk_out,
                                  int32_t* __restrict__ topk_cnt, uint8_t* __restrict__ cand_keep,
                                  int pos0, int ratio, int max_comp, int index_topk,
                                  bool build_cand, int cand_topk_blocks, int cand_stride_b) {
    const int tok = blockIdx.x;
    const int comp_len = (pos0 + tok + 1) / ratio;
    const int k_sel = (comp_len < index_topk) ? comp_len : index_topk;
    if (threadIdx.x == 0) topk_cnt[tok] = k_sel;
    int32_t* dst = topk_out + (size_t)tok * index_topk;
    __shared__ int sm_w[9];

    // Candidate blocks (cand_src = 20): if n_blk <= cand_topk_blocks (ctx <= 16384!), ALL blocks are kept!
    if (build_cand && comp_len > 0) {
        const int n_blk = (comp_len + 7) >> 3;
        uint8_t* ck = cand_keep + (size_t)tok * cand_stride_b;
        if (n_blk <= cand_topk_blocks) {
            for (int b = threadIdx.x; b < n_blk; b += blockDim.x) ck[b] = 1;
        } else {
            __shared__ float s_lo, s_hi;
            float lmin = 1e30f, lmax = -1e30f;
            const float* sp = scores + (size_t)tok * max_comp;
            for (int b = threadIdx.x; b < n_blk - 1; b += blockDim.x) {
                float bm = -1e30f;
                int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                lmin = fminf(lmin, bm); lmax = fmaxf(lmax, bm);
            }
            __shared__ float sm_min[8], sm_max[8];
            const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
            }
            if (l == 0) { sm_min[w] = lmin; sm_max[w] = lmax; }
            __syncthreads();
            if (threadIdx.x == 0) {
                float mn = 1e30f, mx = -1e30f;
                for (int i = 0; i < 8; ++i) { mn = fminf(mn, sm_min[i]); mx = fmaxf(mx, sm_max[i]); }
                s_lo = mn; s_hi = mx;
            }
            __syncthreads();
            for (int iter = 0; iter < 24; ++iter) {
                float mid = 0.5f * (s_lo + s_hi);
                int c = 0;
                for (int b = threadIdx.x; b < n_blk - 1; b += blockDim.x) {
                    float bm = -1e30f;
                    int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                    for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                    if (bm > mid) c++;
                }
                int tot = 1 + block_sum_256(c, sm_w); // newest block pinned
                if (threadIdx.x == 0) {
                    if (tot > cand_topk_blocks) s_lo = mid; else s_hi = mid;
                }
                __syncthreads();
                if ((s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
            }
            float thr = s_hi;
            for (int b = threadIdx.x; b < n_blk; b += blockDim.x) {
                if (b == n_blk - 1) { ck[b] = 1; continue; }
                float bm = -1e30f;
                int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                ck[b] = (bm >= thr) ? 1 : 0;
            }
        }
        __syncthreads();
    }

    if (k_sel == 0) return;
    if (comp_len <= index_topk) {
        for (int j = threadIdx.x; j < k_sel; j += blockDim.x) dst[j] = j;
        return;
    }

    // Exact top-512 via warp-reduced binary search + 256-thread strictly-ascending coalesced compaction!
    const float* sp = scores + (size_t)tok * max_comp;
    __shared__ float s_lo, s_hi;
    float lmin = 1e30f, lmax = -1e30f;
    for (int j = threadIdx.x; j < comp_len; j += blockDim.x) {
        float v = sp[j];
        if (v > -1e29f) { lmin = fminf(lmin, v); lmax = fmaxf(lmax, v); }
    }
    __shared__ float sm_min[8], sm_max[8];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (l == 0) { sm_min[w] = lmin; sm_max[w] = lmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int i = 0; i < 8; ++i) { mn = fminf(mn, sm_min[i]); mx = fmaxf(mx, sm_max[i]); }
        s_lo = mn; s_hi = mx;
    }
    __syncthreads();
    for (int iter = 0; iter < 28; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int j = threadIdx.x; j < comp_len; j += blockDim.x) if (sp[j] > mid) c++;
        int tot = block_sum_256(c, sm_w);
        if (tot == k_sel) {
            if (threadIdx.x == 0) { s_lo = mid; s_hi = mid; }
            __syncthreads();
            break;
        }
        if (threadIdx.x == 0) {
            if (tot > k_sel) s_lo = mid; else s_hi = mid;
        }
        __syncthreads();
        if ((s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
    }
    const float thr = s_hi;
    int lgt = 0;
    for (int j = threadIdx.x; j < comp_len; j += 256) if (sp[j] > thr) lgt++;
    const int gt_cnt = block_sum_256(lgt, sm_w);
    int rem_eq = (k_sel > gt_cnt) ? (k_sel - gt_cnt) : 0;
    int out_n = 0;
    for (int base = 0; base < comp_len && out_n < k_sel; base += 256) {
        const int j = base + threadIdx.x;
        const bool valid = (j < comp_len);
        const float v = valid ? sp[j] : -1e30f;
        const bool is_gt = valid && (v > thr);
        const bool is_eq = valid && !is_gt && (v >= s_lo) && (rem_eq > 0);
        int eq_tot = 0;
        int eq_pre = block_excl_scan_bool_256(is_eq, sm_w, &eq_tot);
        const bool take = is_gt || (is_eq && eq_pre < rem_eq);
        int tk_tot = 0;
        int tk_pre = block_excl_scan_bool_256(take, sm_w, &tk_tot);
        if (take) {
            int pos = out_n + tk_pre;
            if (pos < k_sel) dst[pos] = j;
        }
        out_n += tk_tot;
        rem_eq = (rem_eq > eq_tot) ? (rem_eq - eq_tot) : 0;
    }
    if (threadIdx.x == 0) topk_cnt[tok] = (out_n < k_sel) ? out_n : k_sel;
}

// ------------------------------------------------------------------ 10. CSA2 Sparse Attention (Window + Compressed + Learned Sinks)
// Q: [NT, 64, 512] F32; win_ring: [128, 512] F32; comp_kv: [max_comp, 512] FP16 (or nullptr if ratio==0)
// topk_idxs: [NT, 512] int32; topk_cnt: [NT] int32; attn_sinks: [64] F32; Out: [NT, 64, 512] F32.
// Grid: (64, NT), Block: 128 (4 warps; each thread owns 4 dims of head_dim=512 -> 128*4=512!)
// NOTE: Each block handles ONE (head, token) with online FlashAttention streaming over window + top-512!
__global__ void k_csa2_attn(const float* __restrict__ Q, const float* __restrict__ win_ring,
                            const __half* __restrict__ comp_kv, const int32_t* __restrict__ topk_idxs,
                            const int32_t* __restrict__ topk_cnt, const float* __restrict__ attn_sinks,
                            float* __restrict__ Out, int pos0, int win_size, int win_ring_cap, int index_topk,
                            float sm_scale, bool has_comp) {
    const int h = blockIdx.x;   // 0..63
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> dims [4*tid .. 4*tid+3]
    const int warp = tid >> 5, lane = tid & 31;

    const float4 qv = ((const float4*)(Q + ((size_t)tok * 64 + h) * 512))[tid];
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Initialize online softmax with the learned sink logit (value = 0!)
    float m = attn_sinks[h];
    float l = 1.0f; // exp(sink - sink) = 1.0

    __shared__ float sm_dot[4];
    auto attend_vec = [&](const float4& kv) {
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        dot = warp_sum(dot);
        if (lane == 0) sm_dot[warp] = dot;
        __syncthreads();
        float sc = (sm_dot[0] + sm_dot[1] + sm_dot[2] + sm_dot[3]) * sm_scale;
        __syncthreads();
        float m_new = fmaxf(m, sc);
        float alpha = expf(m - m_new);
        float w = expf(sc - m_new);
        l = l * alpha + w;
        ov.x = ov.x * alpha + w * kv.x;
        ov.y = ov.y * alpha + w * kv.y;
        ov.z = ov.z * alpha + w * kv.z;
        ov.w = ov.w * alpha + w * kv.w;
        m = m_new;
    };

    // 1. Sliding window keys: positions [max(0, pos - win_size + 1) .. pos]
    const int pos = pos0 + tok;
    const int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    for (int p = w_start; p <= pos; ++p) {
        int slot = p % win_ring_cap;
        float4 kv = ((const float4*)(win_ring + (size_t)slot * 512))[tid];
        attend_vec(kv);
    }

    // 2. Compressed top-k keys (when ratio > 0)
    if (has_comp && comp_kv) {
        const int n_sel = topk_cnt[tok];
        const int32_t* idxs = topk_idxs + (size_t)tok * index_topk;
        for (int i = 0; i < n_sel; ++i) {
            int g = idxs[i];
            const __half2* hp = (const __half2*)(comp_kv + (size_t)g * 512 + tid * 4);
            float2 a = __half22float2(hp[0]);
            float2 b = __half22float2(hp[1]);
            attend_vec(make_float4(a.x, a.y, b.x, b.y));
        }
    }

    float inv_l = 1.0f / l;
    ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
    ((float4*)(Out + ((size_t)tok * 64 + h) * 512))[tid] = ov;
}

// DSpark Attention: attends over main window ring [max(0,start_pos-win_size+1)..start_pos] PLUS draft block_size keys!
// Note: in DSpark, main_kv at start_pos was already written into win_ring[start_pos % win_ring_cap].
// Grid: (64, block_size), Block: 128
__global__ void k_dspark_attn(const float* __restrict__ Q, const float* __restrict__ win_ring,
                              const float* __restrict__ draft_kv, const float* __restrict__ attn_sinks,
                              float* __restrict__ Out, int start_pos, int win_size, int win_ring_cap,
                              int block_size, float sm_scale) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const float4 qv = ((const float4*)(Q + ((size_t)tok * 64 + h) * 512))[tid];
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = attn_sinks[h], l = 1.0f;
    __shared__ float sm_dot[4];

    auto attend_vec = [&](const float4& kv) {
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        dot = warp_sum(dot);
        if (lane == 0) sm_dot[warp] = dot;
        __syncthreads();
        float sc = (sm_dot[0] + sm_dot[1] + sm_dot[2] + sm_dot[3]) * sm_scale;
        __syncthreads();
        float m_new = fmaxf(m, sc);
        float alpha = expf(m - m_new);
        float w = expf(sc - m_new);
        l = l * alpha + w;
        ov.x = ov.x * alpha + w * kv.x; ov.y = ov.y * alpha + w * kv.y;
        ov.z = ov.z * alpha + w * kv.z; ov.w = ov.w * alpha + w * kv.w;
        m = m_new;
    };

    const int w_start = (start_pos - win_size + 1 > 0) ? (start_pos - win_size + 1) : 0;
    for (int p = w_start; p <= start_pos; ++p) {
        attend_vec(((const float4*)(win_ring + (size_t)(p % win_ring_cap) * 512))[tid]);
    }
    for (int b = 0; b < block_size; ++b) {
        attend_vec(((const float4*)(draft_kv + (size_t)b * 512))[tid]);
    }
    float inv_l = 1.0f / l;
    ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
    ((float4*)(Out + ((size_t)tok * 64 + h) * 512))[tid] = ov;
}

// ------------------------------------------------------------------ 11. Router Top-K (sqrtsoftplus + noaux_tc bias + norm * scale)
// logits: [NT, n_exp] F32, bias: [n_exp] F32. Outputs sorted ascending ids[NT, topk] and weights[NT, topk].
// Grid: NT, Block: 128 (4 warps: 128-way parallel sqrtsoftplus + 6-round warp-reduced exact top-K -> 25x faster!)
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                              int32_t* __restrict__ out_ids, float* __restrict__ out_w,
                              int n_exp, int topk, float route_scale) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* lp = logits + (size_t)tok * n_exp;
    __shared__ float sm_sc[384];
    __shared__ float sm_raw[384];
    for (int e = tid; e < n_exp; e += blockDim.x) {
        float x = lp[e];
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float raw = sqrtf(sp);
        sm_raw[e] = raw;
        sm_sc[e]  = raw + bias[e];
    }
    __syncthreads();

    __shared__ float sm_bv[4];
    __shared__ int   sm_bi[4];
    __shared__ int   best_id[8];
    __shared__ float best_raw[8];

    for (int k = 0; k < topk; ++k) {
        float lv = -3.4e38f;
        int   li = n_exp;
        for (int e = tid; e < n_exp; e += blockDim.x) {
            float v = sm_sc[e];
            if (v > lv || (v == lv && e < li)) { lv = v; li = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, lv, o);
            int   oi = __shfl_xor_sync(0xffffffffu, li, o);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0) { sm_bv[warp] = lv; sm_bi[warp] = li; }
        __syncthreads();
        if (tid == 0) {
            float bv = sm_bv[0]; int bi = sm_bi[0];
            for (int w = 1; w < 4; ++w) {
                if (sm_bv[w] > bv || (sm_bv[w] == bv && sm_bi[w] < bi)) { bv = sm_bv[w]; bi = sm_bi[w]; }
            }
            best_id[k] = bi;
            best_raw[k] = (bi < n_exp) ? sm_raw[bi] : 0.0f;
            if (bi < n_exp) sm_sc[bi] = -3.4e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 1e-20f;
        for (int k = 0; k < topk; ++k) sum += best_raw[k];
        float inv = route_scale / sum;
        for (int k = 0; k < topk; ++k) best_raw[k] *= inv;

        // Sort ascending by expert id for deterministic accumulation!
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (best_id[j] < best_id[i]) {
                    int ti = best_id[i]; best_id[i] = best_id[j]; best_id[j] = ti;
                    float tw = best_raw[i]; best_raw[i] = best_raw[j]; best_raw[j] = tw;
                }
            }
        }
        for (int k = 0; k < topk; ++k) {
            out_ids[tok * topk + k] = best_id[k];
            out_w[tok * topk + k]   = best_raw[k];
        }
    }
}

// ------------------------------------------------------------------ 12. Shared-Memory IQ2_XXS Expert Kernels (546 GB/s on 5070 Ti!)
// Multi-expert batched GPU dispatch descriptor (zero host sync per expert!)
struct GpuExpJob {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int n_toks;          // 1..6
    int tok_idx[MAX_NT];
    float tok_w[MAX_NT];
};

// Phase 1: Fused IQ2_XXS gate + up + SwiGLU(clamp 10) for a batch of GPU-resident experts!
// Grid: ((INTER + 3)/4, n_jobs), Block: 128
__global__ void k_iq2_experts_gu(const GpuExpJob* __restrict__ jobs, const q8_1_blk* __restrict__ X,
                                 float* __restrict__ mid_out, int INTER, int NB_H, int x_stride_b, float limit) {
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int ji = blockIdx.y;
    if (row >= INTER) return;

    const GpuExpJob job = jobs[ji];
    const int nt = job.n_toks;
    const uint8_t* rg = job.gate + (size_t)row * NB_H * 66ULL;
    const uint8_t* ru = job.up   + (size_t)row * NB_H * 66ULL;

    int tidx[MAX_NT];
    float ag[MAX_NT], au[MAX_NT];
    #pragma unroll
    for (int k = 0; k < MAX_NT; ++k) {
        tidx[k] = (k < nt) ? job.tok_idx[k] : 0;
        ag[k] = 0.0f;
        au[k] = 0.0f;
    }
    for (int ib = lane >> 3; ib < NB_H; ib += 4) {
        const int ib32 = lane & 7;
        const int xb_idx = ib * 8 + ib32;

        // Decode gate block (2-byte aligned ld_b2 -> 2x fewer global load instructions!)
        const uint8_t* bg = rg + ib * 66;
        float dg = __half2float(*(const __half*)bg);
        const uint8_t* gpg = bg + 2 + ib32 * 8;
        uint32_t g0 = (uint32_t)ld_b2(gpg);
        uint32_t g1 = (uint32_t)ld_b2(gpg + 4);
        float dbg = dg * (0.5f + (float)(g1 >> 28)) * 0.25f;
        int wqg[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(g0 >> (8 * l)) & 255];
            uint32_t signs = dev_unpack_ksigns((g1 >> (7 * l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0);
            uint32_t s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqg[2 * l + 0] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqg[2 * l + 1] = (int)((((uint32_t)(g64 >> 32)) ^ s_hi) - s_hi);
        }

        // Decode up block
        const uint8_t* bu = ru + ib * 66;
        float du = __half2float(*(const __half*)bu);
        const uint8_t* gpu = bu + 2 + ib32 * 8;
        uint32_t u0 = (uint32_t)ld_b2(gpu);
        uint32_t u1 = (uint32_t)ld_b2(gpu + 4);
        float dbu = du * (0.5f + (float)(u1 >> 28)) * 0.25f;
        int wqu[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(u0 >> (8 * l)) & 255];
            uint32_t signs = dev_unpack_ksigns((u1 >> (7 * l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0);
            uint32_t s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqu[2 * l + 0] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqu[2 * l + 1] = (int)((((uint32_t)(g64 >> 32)) ^ s_hi) - s_hi);
        }

        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) {
            if (k >= nt) break;
            const q8_1_blk* xb = X + (size_t)tidx[k] * x_stride_b + xb_idx;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float dx = __low2float(xb->ds);
            int sg_acc = 0, su_acc = 0;
            sg_acc = __dp4a(wqg[0], x0.x, sg_acc); sg_acc = __dp4a(wqg[1], x0.y, sg_acc);
            sg_acc = __dp4a(wqg[2], x0.z, sg_acc); sg_acc = __dp4a(wqg[3], x0.w, sg_acc);
            sg_acc = __dp4a(wqg[4], x1.x, sg_acc); sg_acc = __dp4a(wqg[5], x1.y, sg_acc);
            sg_acc = __dp4a(wqg[6], x1.z, sg_acc); sg_acc = __dp4a(wqg[7], x1.w, sg_acc);

            su_acc = __dp4a(wqu[0], x0.x, su_acc); su_acc = __dp4a(wqu[1], x0.y, su_acc);
            su_acc = __dp4a(wqu[2], x0.z, su_acc); su_acc = __dp4a(wqu[3], x0.w, su_acc);
            su_acc = __dp4a(wqu[4], x1.x, su_acc); su_acc = __dp4a(wqu[5], x1.y, su_acc);
            su_acc = __dp4a(wqu[6], x1.z, su_acc); su_acc = __dp4a(wqu[7], x1.w, su_acc);

            ag[k] += dbg * dx * (float)sg_acc;
            au[k] += dbu * dx * (float)su_acc;
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_NT; ++k) {
        if (k >= nt) break;
        float g = warp_sum(ag[k]);
        float u = warp_sum(au[k]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            mid_out[((size_t)ji * MAX_NT + k) * INTER + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Phase 2: Quantize mid_out[ji, k, INTER] -> mid_q8[ji, k, INTER/32]
// Grid: (INTER/32, n_jobs * MAX_NT), Block: 32
__global__ void k_quant_mid_jobs(const GpuExpJob* __restrict__ jobs, const float* __restrict__ mid,
                                 q8_1_blk* __restrict__ mid_q8, int INTER, int n_jobs) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int ji = slot / MAX_NT;
    const int k  = slot % MAX_NT;
    if (ji >= n_jobs || k >= jobs[ji].n_toks) return;
    const int lane = threadIdx.x;
    const float v = mid[(size_t)slot * INTER + blk * 32 + lane];
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    q8_1_blk* dst = mid_q8 + (size_t)slot * (INTER >> 5) + blk;
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, s);
}

// Phase 3: IQ2_XXS down_proj + weighted deterministic reduction across all GPU jobs into out[NT, HID]
// 8-lane-per-row (16 rows/block, 100% lane utilization on NB_I=9 + 4x L1 broadcast on mid_q8!)
// Grid: ((HID + 15)/16), Block: 128
__global__ void k_iq2_experts_dn(const GpuExpJob* __restrict__ jobs, int n_jobs,
                                 const q8_1_blk* __restrict__ mid_q8, float* __restrict__ out,
                                 int HID, int INTER, int NB_I, int NT, bool add_to_out) {
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();

    const int grp = threadIdx.x >> 3; // 0..15 (4 rows/warp)
    const int ib32 = threadIdx.x & 7; // 0..7
    const int warp_row0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;
    if (warp_row0 >= HID) return;
    const int row = blockIdx.x * 16 + grp;
    const int safe_row = (row < HID) ? row : (HID - 1);
    const int mid_stride = INTER >> 5; // 72

    float tot[MAX_NT];
    #pragma unroll
    for (int t = 0; t < MAX_NT; ++t) tot[t] = 0.0f;
    for (int ji = 0; ji < n_jobs; ++ji) {
        const GpuExpJob job = jobs[ji];
        const int nt = job.n_toks;
        const uint8_t* rd = job.down + (size_t)safe_row * NB_I * 66ULL;
        float acc[MAX_NT];
        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) acc[k] = 0.0f;
        for (int ib = 0; ib < NB_I; ++ib) {
            const int xb_idx = ib * 8 + ib32;
            const uint8_t* bd = rd + ib * 66;
            float dd = __half2float(*(const __half*)bd);
            const uint8_t* gpd = bd + 2 + ib32 * 8;
            uint32_t d0 = (uint32_t)ld_b2(gpd);
            uint32_t d1 = (uint32_t)ld_b2(gpd + 4);
            float dbd = dd * (0.5f + (float)(d1 >> 28)) * 0.25f;
            int wqd[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint64_t g64 = sg[(d0 >> (8 * l)) & 255];
                uint32_t signs = dev_unpack_ksigns((d1 >> (7 * l)) & 127);
                uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0);
                uint32_t s_hi = __vcmpne4(signs & 0x80402010u, 0);
                wqd[2 * l + 0] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
                wqd[2 * l + 1] = (int)((((uint32_t)(g64 >> 32)) ^ s_hi) - s_hi);
            }
            #pragma unroll
            for (int k = 0; k < MAX_NT; ++k) {
                if (k >= nt) break;
                const q8_1_blk* mb = mid_q8 + ((size_t)ji * MAX_NT + k) * mid_stride + xb_idx;
                const int4* x4 = (const int4*)mb->qs;
                const int4 x0 = x4[0], x1 = x4[1];
                int s = 0;
                s = __dp4a(wqd[0], x0.x, s); s = __dp4a(wqd[1], x0.y, s);
                s = __dp4a(wqd[2], x0.z, s); s = __dp4a(wqd[3], x0.w, s);
                s = __dp4a(wqd[4], x1.x, s); s = __dp4a(wqd[5], x1.y, s);
                s = __dp4a(wqd[6], x1.z, s); s = __dp4a(wqd[7], x1.w, s);
                acc[k] += dbd * __low2float(mb->ds) * (float)s;
            }
        }
        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) {
            if (k >= nt) break;
            const int ti = job.tok_idx[k];
            const float v = acc[k] * job.tok_w[k];
            #pragma unroll
            for (int t = 0; t < MAX_NT; ++t) {
                if (t == ti) tot[t] += v;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_NT; ++t) {
        if (t >= NT) break;
        float v = group_sum<8>(tot[t]);
        if (ib32 == 0 && row < HID) {
            if (add_to_out) out[(size_t)t * HID + row] += v;
            else            out[(size_t)t * HID + row]  = v;
        }
    }
}

// ------------------------------------------------------------------ 13. Batched Prefill Single-Expert IQ2_XXS GEMM
// For prefill, one expert receives M routed tokens (M can be 1..512!).
// Processes 8 tokens at a time (grid.y = (M+7)/8) sharing weight decode in __shared__ -> 2x faster!
// Phase 1: gate+up+swiglu -> mid[M, INTER]
__global__ void k_iq2_prefill_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                 const q8_1_blk* __restrict__ X, const int32_t* __restrict__ tok_ids,
                                 float* __restrict__ mid, int M, int INTER, int NB_H, int x_stride_b, float limit) {
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (row >= INTER || m0 >= M) return;
    const int ml = (M - m0 < 8) ? (M - m0) : 8;
    int tids[8];
    for (int k = 0; k < ml; ++k) tids[k] = tok_ids[m0 + k];

    const uint8_t* rg = Wg + (size_t)row * NB_H * 66ULL;
    const uint8_t* ru = Wu + (size_t)row * NB_H * 66ULL;
    float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
    for (int ib = lane >> 3; ib < NB_H; ib += 4) {
        const int ib32 = lane & 7;
        const int xb_idx = ib * 8 + ib32;
        const uint8_t* bg = rg + ib * 66;
        float dg = __half2float(__ushort_as_half((uint16_t)bg[0] | ((uint16_t)bg[1] << 8)));
        const uint8_t* gpg = bg + 2 + ib32 * 8;
        uint32_t g0 = (uint32_t)gpg[0]|((uint32_t)gpg[1]<<8)|((uint32_t)gpg[2]<<16)|((uint32_t)gpg[3]<<24);
        uint32_t g1 = (uint32_t)gpg[4]|((uint32_t)gpg[5]<<8)|((uint32_t)gpg[6]<<16)|((uint32_t)gpg[7]<<24);
        float dbg = dg * (0.5f + (float)(g1 >> 28)) * 0.25f;
        int wqg[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(g0 >> (8*l)) & 255];
            uint32_t signs = dev_unpack_ksigns((g1 >> (7*l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqg[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqg[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
        }
        const uint8_t* bu = ru + ib * 66;
        float du = __half2float(__ushort_as_half((uint16_t)bu[0] | ((uint16_t)bu[1] << 8)));
        const uint8_t* gpu = bu + 2 + ib32 * 8;
        uint32_t u0 = (uint32_t)gpu[0]|((uint32_t)gpu[1]<<8)|((uint32_t)gpu[2]<<16)|((uint32_t)gpu[3]<<24);
        uint32_t u1 = (uint32_t)gpu[4]|((uint32_t)gpu[5]<<8)|((uint32_t)gpu[6]<<16)|((uint32_t)gpu[7]<<24);
        float dbu = du * (0.5f + (float)(u1 >> 28)) * 0.25f;
        int wqu[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(u0 >> (8*l)) & 255];
            uint32_t signs = dev_unpack_ksigns((u1 >> (7*l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqu[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqu[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
        }
        for (int k = 0; k < ml; ++k) {
            const q8_1_blk* xb = X + (size_t)tids[k] * x_stride_b + xb_idx;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float dx = __low2float(xb->ds);
            int sg_a = 0, su_a = 0;
            sg_a = __dp4a(wqg[0],x0.x,sg_a); sg_a = __dp4a(wqg[1],x0.y,sg_a); sg_a = __dp4a(wqg[2],x0.z,sg_a); sg_a = __dp4a(wqg[3],x0.w,sg_a);
            sg_a = __dp4a(wqg[4],x1.x,sg_a); sg_a = __dp4a(wqg[5],x1.y,sg_a); sg_a = __dp4a(wqg[6],x1.z,sg_a); sg_a = __dp4a(wqg[7],x1.w,sg_a);
            su_a = __dp4a(wqu[0],x0.x,su_a); su_a = __dp4a(wqu[1],x0.y,su_a); su_a = __dp4a(wqu[2],x0.z,su_a); su_a = __dp4a(wqu[3],x0.w,su_a);
            su_a = __dp4a(wqu[4],x1.x,su_a); su_a = __dp4a(wqu[5],x1.y,su_a); su_a = __dp4a(wqu[6],x1.z,su_a); su_a = __dp4a(wqu[7],x1.w,su_a);
            ag[k] += dbg * dx * (float)sg_a;
            au[k] += dbu * dx * (float)su_a;
        }
    }
    for (int k = 0; k < ml; ++k) {
        float g = warp_sum(ag[k]), u = warp_sum(au[k]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            mid[(size_t)(m0 + k) * INTER + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Phase 2: down_proj + scatter-add weighted into out[NT, HID] (atomicAdd is safe across tokens/experts)
__global__ void k_iq2_prefill_dn(const uint8_t* __restrict__ Wd, const q8_1_blk* __restrict__ mid_q8,
                                 const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_ws,
                                 float* __restrict__ out, int M, int HID, int NB_I, int mid_stride) {
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (row >= HID || m0 >= M) return;
    const int ml = (M - m0 < 8) ? (M - m0) : 8;

    const uint8_t* rd = Wd + (size_t)row * NB_I * 66ULL;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int ib = lane >> 3; ib < NB_I; ib += 4) {
        const int ib32 = lane & 7;
        const int xb_idx = ib * 8 + ib32;
        const uint8_t* bd = rd + ib * 66;
        float dd = __half2float(__ushort_as_half((uint16_t)bd[0] | ((uint16_t)bd[1] << 8)));
        const uint8_t* gpd = bd + 2 + ib32 * 8;
        uint32_t d0 = (uint32_t)gpd[0]|((uint32_t)gpd[1]<<8)|((uint32_t)gpd[2]<<16)|((uint32_t)gpd[3]<<24);
        uint32_t d1 = (uint32_t)gpd[4]|((uint32_t)gpd[5]<<8)|((uint32_t)gpd[6]<<16)|((uint32_t)gpd[7]<<24);
        float dbd = dd * (0.5f + (float)(d1 >> 28)) * 0.25f;
        int wqd[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(d0 >> (8*l)) & 255];
            uint32_t signs = dev_unpack_ksigns((d1 >> (7*l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqd[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqd[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
        }
        for (int k = 0; k < ml; ++k) {
            const q8_1_blk* mb = mid_q8 + (size_t)(m0 + k) * mid_stride + xb_idx;
            const int4* x4 = (const int4*)mb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            int s = 0;
            s = __dp4a(wqd[0],x0.x,s); s = __dp4a(wqd[1],x0.y,s); s = __dp4a(wqd[2],x0.z,s); s = __dp4a(wqd[3],x0.w,s);
            s = __dp4a(wqd[4],x1.x,s); s = __dp4a(wqd[5],x1.y,s); s = __dp4a(wqd[6],x1.z,s); s = __dp4a(wqd[7],x1.w,s);
            acc[k] += dbd * __low2float(mb->ds) * (float)s;
        }
    }
    for (int k = 0; k < ml; ++k) {
        float v = warp_sum(acc[k]);
        if (lane == 0) atomicAdd(&out[(size_t)tok_ids[m0 + k] * HID + row], v * tok_ws[m0 + k]);
    }
}

// ------------------------------------------------------------------ 14. Utilities (add, argmax)
__global__ void k_add_inplace(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Argmax over vocab_size (129280) per token
// Grid: NT, Block: 256
__global__ void k_argmax(const float* __restrict__ logits, int32_t* __restrict__ out_id,
                         float* __restrict__ out_val, int vocab) {
    const int tok = blockIdx.x;
    const float* lp = logits + (size_t)tok * vocab;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = lp[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        int   oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (l == 0) { sm_v[w] = best_v; sm_i[w] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sm_v[0]; int bi = sm_i[0];
        for (int i = 1; i < 8; ++i) {
            if (sm_v[i] > bv || (sm_v[i] == bv && sm_i[i] < bi)) { bv = sm_v[i]; bi = sm_i[i]; }
        }
        out_id[tok] = bi;
        if (out_val) out_val[tok] = bv;
    }
}

// ------------------------------------------------------------------ 15. Dynamic-pos CUDA Graph Kernels!
// Read `pos0` from device memory `d_pos` so per-layer CUDA Graphs NEVER require recapture as pos advances!

__global__ void k_rope_tail64_dpos(float* __restrict__ x, const float* __restrict__ freqs32,
                                   const int32_t* __restrict__ d_pos, int pos_add, int pos_step,
                                   int n_heads, int head_dim, bool inverse) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int j = threadIdx.x;
    const float pos = (float)(*d_pos + pos_add + tok * pos_step);
    const float ang = pos * freqs32[j];
    float s, c;
    __sincosf(ang, &s, &c);
    if (inverse) s = -s;
    float* p = x + ((size_t)tok * n_heads + h) * head_dim + (head_dim - 64) + 2 * j;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
}

__global__ void k_store_win_kv_dpos(const float* __restrict__ kv, float* __restrict__ ring,
                                    const int32_t* __restrict__ d_pos, int win_size, int head_dim) {
    const int tok = blockIdx.x;
    const int slot = (*d_pos + tok) % win_size;
    const float* src = kv + (size_t)tok * head_dim;
    float* dst = ring + (size_t)slot * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_save_comp_hist_dpos(const float* __restrict__ skv, const float* __restrict__ ssc,
                                      float* __restrict__ hkv, float* __restrict__ hsc,
                                      const int32_t* __restrict__ d_pos, int nt) {
    const int d = threadIdx.x;
    const int t = blockIdx.x;
    if (d >= 512 || t >= nt) return;
    int slot = (*d_pos + t) & 7;
    hkv[slot * 512 + d] = skv[(size_t)t * 512 + d];
    hsc[slot * 512 + d] = ssc[(size_t)t * 512 + d];
}

__global__ void k_compress_r2_dpos(const float* __restrict__ skv, const float* __restrict__ ssc,
                                   float* __restrict__ st_kv, float* __restrict__ st_sc,
                                   float* __restrict__ latent_out, const int32_t* __restrict__ d_pos,
                                   int NT, int head_dim) {
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int pos0 = *d_pos;
    float k0 = st_kv[0 * head_dim + d], k1 = st_kv[1 * head_dim + d];
    float s0 = st_sc[0 * head_dim + d], s1 = st_sc[1 * head_dim + d];
    int out_idx = 0;
    for (int t = 0; t < NT; ++t) {
        int pos = pos0 + t;
        int slot = pos & 1;
        float kv = skv[(size_t)t * head_dim + d];
        float sc = ssc[(size_t)t * head_dim + d];
        if (slot == 0) { k0 = kv; s0 = sc; }
        else           { k1 = kv; s1 = sc; }
        if ((pos & 1) == 1) {
            float mx = fmaxf(s0, s1);
            float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
            float inv = 1.0f / (e0 + e1);
            latent_out[(size_t)out_idx * head_dim + d] = (k0 * e0 + k1 * e1) * inv;
            out_idx++;
        }
    }
    st_kv[0 * head_dim + d] = k0; st_kv[1 * head_dim + d] = k1;
    st_sc[0 * head_dim + d] = s0; st_sc[1 * head_dim + d] = s1;
}

// Guarded compressor-post kernels (fixed grid = NT; early-exit if blockIdx >= n_new!)
__global__ void k_rmsnorm_f32_cnew(const float* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ y, int dim, float eps, int stride,
                                   const int32_t* __restrict__ d_pos, int nt, int ratio) {
    const int pos0 = *d_pos;
    const int n_new = (pos0 + nt) / ratio - (pos0 / ratio);
    const int tok = blockIdx.x;
    if (tok >= n_new) return;
    const float* xp = x + (size_t)tok * stride;
    float* yp = y + (size_t)tok * stride;
    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { double v = (double)xp[i]; ss += v * v; }
    __shared__ double sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[0] = rsqrt(v / (double)dim + (double)eps);
    }
    __syncthreads();
    const float sc = (float)sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yp[i] = xp[i] * sc * w[i];
}

__global__ void k_gemv_bf16_cnew(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                 float* __restrict__ Y, int N, int K,
                                 const int32_t* __restrict__ d_pos, int nt, int ratio) {
    const int pos0 = *d_pos;
    const int n_new = (pos0 + nt) / ratio - (pos0 / ratio);
    const int tok = blockIdx.y;
    if (tok >= n_new) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const uint16_t* wp = W + (size_t)row * K;
    const float4* xp = (const float4*)(X + (size_t)tok * K);
    const int k4 = K >> 2;
    float s = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 w = ld_w4(wp + i * 4);
        float4 x = xp[i];
        s += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
    s = warp_sum(s);
    if (lane == 0) Y[(size_t)tok * N + row] = s;
}

__global__ void k_rope_tail64_cnew(float* __restrict__ x, const float* __restrict__ freqs32,
                                   const int32_t* __restrict__ d_pos, int nt, int ratio, int head_dim) {
    const int pos0 = *d_pos;
    const int g0 = pos0 / ratio;
    const int n_new = (pos0 + nt) / ratio - g0;
    const int tok = blockIdx.y;
    if (tok >= n_new) return;
    const int j = threadIdx.x;
    const float pos = (float)((g0 + tok) * ratio);
    const float ang = pos * freqs32[j];
    float s, c;
    __sincosf(ang, &s, &c);
    float* p = x + (size_t)tok * head_dim + (head_dim - 64) + 2 * j;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
}

__global__ void k_store_comp_f16_cnew(const float* __restrict__ src, __half* __restrict__ cache,
                                      const int32_t* __restrict__ d_pos, int nt, int ratio, int dim) {
    const int pos0 = *d_pos;
    const int g0 = pos0 / ratio;
    const int n_new = (pos0 + nt) / ratio - g0;
    const int g = blockIdx.x;
    if (g >= n_new) return;
    const float* sp = src + (size_t)g * dim;
    __half* dp = cache + (size_t)(g0 + g) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dp[i] = __float2half(sp[i]);
}

// Fused FP16->FP32 WMMA Tensor-Core Lightning Indexer (64 keys/block = 4 warps x 16 keys, zero extra VRAM!).
// Grid: ((idx_cap + 63) / 64, NT), Block: 128 (4 warps).
// Skips masked candidate blocks before touching ik_cache or sm_Q; exact scalar fallback for <16-key tail.
__global__ void k_indexer_scores_dpos(const float* __restrict__ iq, const __half* __restrict__ ik_cache,
                                      const float* __restrict__ iw, const uint8_t* __restrict__ cand_keep,
                                      float* __restrict__ scores, const int32_t* __restrict__ d_pos,
                                      int ratio, int sc_stride, int cand_stride_b, bool use_cand) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int comp_len = (*d_pos + tok + 1) / ratio;
    const int blk_j0 = blockIdx.x * 64;
    if (blk_j0 >= sc_stride) return;

    if (blk_j0 >= comp_len) {
        if (tid < 64) {
            int j = blk_j0 + tid;
            if (j < sc_stride) scores[(size_t)tok * sc_stride + j] = -1e30f;
        }
        return;
    }

    const uint8_t* ck = use_cand ? (cand_keep + (size_t)tok * cand_stride_b) : nullptr;
    if (use_cand) {
        int any_keep = 0;
        int b0 = blk_j0 >> 3;
        if (tid < 8) {
            int j_start = (b0 + tid) << 3;
            if (j_start < comp_len && ck[b0 + tid] != 0) any_keep = 1;
        }
        if (__syncthreads_or(any_keep) == 0) {
            if (tid < 64) {
                int j = blk_j0 + tid;
                if (j < sc_stride) scores[(size_t)tok * sc_stride + j] = -1e30f;
            }
            return;
        }
    }

    __shared__ alignas(16) __half sm_Q[32 * 128];   // 8 KB: Q_f16[tok, 32, 128]
    __shared__ float sm_iw[32];                     // 128 B
    __shared__ alignas(16) float sm_C[4][16 * 16];  // 4 KB: per-warp 16x16 FP32 accum

    const float* iqp = iq + (size_t)tok * 32 * 128;
    for (int i = tid; i < 32 * 128; i += 128) sm_Q[i] = __float2half(iqp[i]);
    if (tid < 32) sm_iw[tid] = iw[(size_t)tok * 32 + tid];
    __syncthreads();

    const int j0 = blk_j0 + warp * 16;
    if (j0 >= sc_stride) return;
    if (j0 >= comp_len) {
        if (lane < 16 && j0 + lane < sc_stride) scores[(size_t)tok * sc_stride + j0 + lane] = -1e30f;
        return;
    }
    if (use_cand) {
        const int b0 = j0 >> 3;
        const bool k0 = (ck[b0] != 0);
        const bool k1 = (j0 + 8 < comp_len) && (ck[b0 + 1] != 0);
        if (!k0 && !k1) {
            if (lane < 16 && j0 + lane < sc_stride) scores[(size_t)tok * sc_stride + j0 + lane] = -1e30f;
            return;
        }
    }

    if (j0 + 16 <= comp_len) {
        using namespace nvcuda::wmma;
        float tot_lane = 0.0f;
        const __half* ik_base = ik_cache + (size_t)j0 * 128;
        #pragma unroll
        for (int h_tile = 0; h_tile < 2; ++h_tile) {
            fragment<accumulator, 16, 16, 16, float> c_frag;
            fill_fragment(c_frag, 0.0f);
            const __half* q_tile = sm_Q + h_tile * 16 * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                fragment<matrix_a, 16, 16, 16, __half, row_major> a_frag;
                fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
                load_matrix_sync(a_frag, q_tile + k, 128);
                load_matrix_sync(b_frag, ik_base + k, 128);
                mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            store_matrix_sync(sm_C[warp], c_frag, 16, mem_row_major);
            __syncwarp();
            if (lane < 16) {
                const float* col = sm_C[warp] + lane;
                const int h0 = h_tile * 16;
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    float v = col[h * 16];
                    if (v > 0.0f) tot_lane += v * sm_iw[h0 + h];
                }
            }
            __syncwarp();
        }
        if (lane < 16) {
            const int j = j0 + lane;
            const bool masked = use_cand && (ck[j >> 3] == 0);
            scores[(size_t)tok * sc_stride + j] = masked ? -1e30f : tot_lane;
        }
    } else {
        // Exact scalar fallback for the <=15-key tail at the end of comp_len
        for (int jj = 0; jj < 16; ++jj) {
            const int j = j0 + jj;
            if (j >= sc_stride) break;
            if (j >= comp_len || (use_cand && ck[j >> 3] == 0)) {
                if (lane == 0) scores[(size_t)tok * sc_stride + j] = -1e30f;
                continue;
            }
            const __half* ikp = ik_cache + (size_t)j * 128;
            float k0 = __half2float(ikp[lane + 0]), k1 = __half2float(ikp[lane + 32]);
            float k2 = __half2float(ikp[lane + 64]), k3 = __half2float(ikp[lane + 96]);
            float total = 0.0f;
            for (int h = 0; h < 32; ++h) {
                const __half* qh = sm_Q + h * 128;
                float dot = __half2float(qh[lane + 0]) * k0 + __half2float(qh[lane + 32]) * k1
                          + __half2float(qh[lane + 64]) * k2 + __half2float(qh[lane + 96]) * k3;
                dot = warp_sum(dot);
                if (lane == 0 && dot > 0.0f) total += dot * sm_iw[h];
            }
            if (lane == 0) scores[(size_t)tok * sc_stride + j] = total;
        }
    }
}

__global__ void k_indexer_topk512_dpos(const float* __restrict__ scores, int32_t* __restrict__ topk_out,
                                       int32_t* __restrict__ topk_cnt, uint8_t* __restrict__ cand_keep,
                                       const int32_t* __restrict__ d_pos, int ratio, int sc_stride,
                                       int index_topk, bool build_cand, int cand_topk_blocks, int cand_stride_b) {
    const int tok = blockIdx.x;
    const int comp_len = (*d_pos + tok + 1) / ratio;
    const int k_sel = (comp_len < index_topk) ? comp_len : index_topk;
    if (threadIdx.x == 0) topk_cnt[tok] = k_sel;
    int32_t* dst = topk_out + (size_t)tok * index_topk;
    __shared__ int sm_w[9];

    if (build_cand && comp_len > 0) {
        const int n_blk = (comp_len + 7) >> 3;
        uint8_t* ck = cand_keep + (size_t)tok * cand_stride_b;
        if (n_blk <= cand_topk_blocks) {
            for (int b = threadIdx.x; b < n_blk; b += blockDim.x) ck[b] = 1;
        } else {
            __shared__ float s_lo, s_hi;
            float lmin = 1e30f, lmax = -1e30f;
            const float* sp = scores + (size_t)tok * sc_stride;
            for (int b = threadIdx.x; b < n_blk - 1; b += blockDim.x) {
                float bm = -1e30f;
                int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                lmin = fminf(lmin, bm); lmax = fmaxf(lmax, bm);
            }
            __shared__ float sm_min[8], sm_max[8];
            const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
            }
            if (l == 0) { sm_min[w] = lmin; sm_max[w] = lmax; }
            __syncthreads();
            if (threadIdx.x == 0) {
                float mn = 1e30f, mx = -1e30f;
                for (int i = 0; i < 8; ++i) { mn = fminf(mn, sm_min[i]); mx = fmaxf(mx, sm_max[i]); }
                s_lo = mn; s_hi = mx;
            }
            __syncthreads();
            for (int iter = 0; iter < 24; ++iter) {
                float mid = 0.5f * (s_lo + s_hi);
                int c = 0;
                for (int b = threadIdx.x; b < n_blk - 1; b += blockDim.x) {
                    float bm = -1e30f;
                    int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                    for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                    if (bm > mid) c++;
                }
                int tot = 1 + block_sum_256(c, sm_w);
                if (threadIdx.x == 0) { if (tot > cand_topk_blocks) s_lo = mid; else s_hi = mid; }
                __syncthreads();
                if ((s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
            }
            float thr = s_hi;
            for (int b = threadIdx.x; b < n_blk; b += blockDim.x) {
                if (b == n_blk - 1) { ck[b] = 1; continue; }
                float bm = -1e30f;
                int j0 = b * 8, j1 = (j0 + 8 < comp_len) ? (j0 + 8) : comp_len;
                for (int j = j0; j < j1; ++j) bm = fmaxf(bm, sp[j]);
                ck[b] = (bm >= thr) ? 1 : 0;
            }
        }
        __syncthreads();
    }
    if (k_sel == 0) return;
    if (comp_len <= index_topk) {
        for (int j = threadIdx.x; j < k_sel; j += blockDim.x) dst[j] = j;
        return;
    }
    const float* sp = scores + (size_t)tok * sc_stride;
    __shared__ float s_lo, s_hi;
    float lmin = 1e30f, lmax = -1e30f;
    for (int j = threadIdx.x; j < comp_len; j += blockDim.x) {
        float v = sp[j];
        if (v > -1e29f) { lmin = fminf(lmin, v); lmax = fmaxf(lmax, v); }
    }
    __shared__ float sm_min[8], sm_max[8];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (l == 0) { sm_min[w] = lmin; sm_max[w] = lmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int i = 0; i < 8; ++i) { mn = fminf(mn, sm_min[i]); mx = fmaxf(mx, sm_max[i]); }
        s_lo = mn; s_hi = mx;
    }
    __syncthreads();
    for (int iter = 0; iter < 28; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int j = threadIdx.x; j < comp_len; j += blockDim.x) if (sp[j] > mid) c++;
        int tot = block_sum_256(c, sm_w);
        if (tot == k_sel) {
            if (threadIdx.x == 0) { s_lo = mid; s_hi = mid; }
            __syncthreads();
            break;
        }
        if (threadIdx.x == 0) { if (tot > k_sel) s_lo = mid; else s_hi = mid; }
        __syncthreads();
        if ((s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
    }
    const float thr = s_hi;
    int lgt = 0;
    for (int j = threadIdx.x; j < comp_len; j += 256) if (sp[j] > thr) lgt++;
    const int gt_cnt = block_sum_256(lgt, sm_w);
    int rem_eq = (k_sel > gt_cnt) ? (k_sel - gt_cnt) : 0;
    int out_n = 0;
    for (int base = 0; base < comp_len && out_n < k_sel; base += 256) {
        const int j = base + threadIdx.x;
        const bool valid = (j < comp_len);
        const float v = valid ? sp[j] : -1e30f;
        const bool is_gt = valid && (v > thr);
        const bool is_eq = valid && !is_gt && (v >= s_lo) && (rem_eq > 0);
        int eq_tot = 0;
        int eq_pre = block_excl_scan_bool_256(is_eq, sm_w, &eq_tot);
        const bool take = is_gt || (is_eq && eq_pre < rem_eq);
        int tk_tot = 0;
        int tk_pre = block_excl_scan_bool_256(take, sm_w, &tk_tot);
        if (take) {
            int pos = out_n + tk_pre;
            if (pos < k_sel) dst[pos] = j;
        }
        out_n += tk_tot;
        rem_eq = (rem_eq > eq_tot) ? (rem_eq - eq_tot) : 0;
    }
    if (threadIdx.x == 0) topk_cnt[tok] = (out_n < k_sel) ? out_n : k_sel;
}

// Warp-per-head 8-KV-tiled Shared-Memory CSA2 Attention (Grid: (16, NT), Block: 128 = 4 Q-heads/block!)
// 4x less KV L2/VRAM traffic + 16x fewer __syncthreads() (zero sync per KV key!) + 100% exact FP32 math!
__global__ void k_csa2_attn_dpos(const float* __restrict__ Q, const float* __restrict__ win_ring,
                                 const __half* __restrict__ comp_kv, const int32_t* __restrict__ topk_idxs,
                                 const int32_t* __restrict__ topk_cnt, const float* __restrict__ attn_sinks,
                                 float* __restrict__ Out, const int32_t* __restrict__ d_pos,
                                 int win_size, int win_ring_cap, int index_topk, float sm_scale, bool has_comp) {
    const int tok = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 4 + warp; // 0..63 (4 Q-heads share 8 KV vectors in sm_kv!)
    const float4* qp = (const float4*)(Q + ((size_t)tok * 64 + h) * 512);
    const float4 q0 = qp[lane +  0], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = attn_sinks[h], l = 1.0f;
    __shared__ float4 sm_kv[8][128]; // 16 KB: 8 full 512-dim FP32 KV vectors shared across 4 warps!

    auto process_tile = [&](int n_tile) {
        for (int k = 0; k < n_tile; ++k) {
            const float4* kp = sm_kv[k];
            const float4 k0 = kp[lane +  0], k1 = kp[lane + 32], k2 = kp[lane + 64], k3 = kp[lane + 96];
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                      + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w
                      + q2.x * k2.x + q2.y * k2.y + q2.z * k2.z + q2.w * k2.w
                      + q3.x * k3.x + q3.y * k3.y + q3.z * k3.z + q3.w * k3.w;
            float sc = warp_sum(dot) * sm_scale;
            float m_new = fmaxf(m, sc);
            float alpha = expf(m - m_new);
            float w = expf(sc - m_new);
            l = l * alpha + w;
            o0.x = o0.x * alpha + w * k0.x; o0.y = o0.y * alpha + w * k0.y; o0.z = o0.z * alpha + w * k0.z; o0.w = o0.w * alpha + w * k0.w;
            o1.x = o1.x * alpha + w * k1.x; o1.y = o1.y * alpha + w * k1.y; o1.z = o1.z * alpha + w * k1.z; o1.w = o1.w * alpha + w * k1.w;
            o2.x = o2.x * alpha + w * k2.x; o2.y = o2.y * alpha + w * k2.y; o2.z = o2.z * alpha + w * k2.z; o2.w = o2.w * alpha + w * k2.w;
            o3.x = o3.x * alpha + w * k3.x; o3.y = o3.y * alpha + w * k3.y; o3.z = o3.z * alpha + w * k3.z; o3.w = o3.w * alpha + w * k3.w;
            m = m_new;
        }
    };

    const int pos = *d_pos + tok;
    const int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    for (int p0 = w_start; p0 <= pos; p0 += 8) {
        int n_tile = (pos - p0 + 1 < 8) ? (pos - p0 + 1) : 8;
        for (int k = 0; k < n_tile; ++k) {
            sm_kv[k][tid] = ((const float4*)(win_ring + (size_t)((p0 + k) % win_ring_cap) * 512))[tid];
        }
        __syncthreads();
        process_tile(n_tile);
        __syncthreads();
    }
    if (has_comp && comp_kv) {
        const int n_sel = topk_cnt[tok];
        const int32_t* idxs = topk_idxs + (size_t)tok * index_topk;
        for (int i0 = 0; i0 < n_sel; i0 += 8) {
            int n_tile = (n_sel - i0 < 8) ? (n_sel - i0) : 8;
            for (int k = 0; k < n_tile; ++k) {
                int g = idxs[i0 + k];
                const __half2* hp = (const __half2*)(comp_kv + (size_t)g * 512 + tid * 4);
                float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]);
                sm_kv[k][tid] = make_float4(a.x, a.y, b.x, b.y);
            }
            __syncthreads();
            process_tile(n_tile);
            __syncthreads();
        }
    }
    float inv_l = 1.0f / l;
    float4* op = (float4*)(Out + ((size_t)tok * 64 + h) * 512);
    op[lane +  0] = make_float4(o0.x * inv_l, o0.y * inv_l, o0.z * inv_l, o0.w * inv_l);
    op[lane + 32] = make_float4(o1.x * inv_l, o1.y * inv_l, o1.z * inv_l, o1.w * inv_l);
    op[lane + 64] = make_float4(o2.x * inv_l, o2.y * inv_l, o2.z * inv_l, o2.w * inv_l);
    op[lane + 96] = make_float4(o3.x * inv_l, o3.y * inv_l, o3.z * inv_l, o3.w * inv_l);
}

// Warp-per-head 8-KV-tiled Shared-Memory DSpark Attention (Grid: (16, B), Block: 128)
__global__ void k_dspark_attn_dpos(const float* __restrict__ Q, const float* __restrict__ win_ring,
                                   const float* __restrict__ draft_kv, const float* __restrict__ attn_sinks,
                                   float* __restrict__ Out, const int32_t* __restrict__ d_start_pos,
                                   int win_size, int win_ring_cap, int block_size, float sm_scale) {
    const int tok = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 4 + warp;
    const float4* qp = (const float4*)(Q + ((size_t)tok * 64 + h) * 512);
    const float4 q0 = qp[lane +  0], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = attn_sinks[h], l = 1.0f;
    __shared__ float4 sm_kv[8][128];

    auto process_tile = [&](int n_tile) {
        for (int k = 0; k < n_tile; ++k) {
            const float4* kp = sm_kv[k];
            const float4 k0 = kp[lane +  0], k1 = kp[lane + 32], k2 = kp[lane + 64], k3 = kp[lane + 96];
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                      + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w
                      + q2.x * k2.x + q2.y * k2.y + q2.z * k2.z + q2.w * k2.w
                      + q3.x * k3.x + q3.y * k3.y + q3.z * k3.z + q3.w * k3.w;
            float sc = warp_sum(dot) * sm_scale;
            float m_new = fmaxf(m, sc);
            float alpha = expf(m - m_new);
            float w = expf(sc - m_new);
            l = l * alpha + w;
            o0.x = o0.x * alpha + w * k0.x; o0.y = o0.y * alpha + w * k0.y; o0.z = o0.z * alpha + w * k0.z; o0.w = o0.w * alpha + w * k0.w;
            o1.x = o1.x * alpha + w * k1.x; o1.y = o1.y * alpha + w * k1.y; o1.z = o1.z * alpha + w * k1.z; o1.w = o1.w * alpha + w * k1.w;
            o2.x = o2.x * alpha + w * k2.x; o2.y = o2.y * alpha + w * k2.y; o2.z = o2.z * alpha + w * k2.z; o2.w = o2.w * alpha + w * k2.w;
            o3.x = o3.x * alpha + w * k3.x; o3.y = o3.y * alpha + w * k3.y; o3.z = o3.z * alpha + w * k3.z; o3.w = o3.w * alpha + w * k3.w;
            m = m_new;
        }
    };

    const int start_pos = *d_start_pos;
    const int w_start = (start_pos - win_size + 1 > 0) ? (start_pos - win_size + 1) : 0;
    for (int p0 = w_start; p0 <= start_pos; p0 += 8) {
        int n_tile = (start_pos - p0 + 1 < 8) ? (start_pos - p0 + 1) : 8;
        for (int k = 0; k < n_tile; ++k) {
            sm_kv[k][tid] = ((const float4*)(win_ring + (size_t)((p0 + k) % win_ring_cap) * 512))[tid];
        }
        __syncthreads();
        process_tile(n_tile);
        __syncthreads();
    }
    for (int b0 = 0; b0 < block_size; b0 += 8) {
        int n_tile = (block_size - b0 < 8) ? (block_size - b0) : 8;
        for (int k = 0; k < n_tile; ++k) {
            sm_kv[k][tid] = ((const float4*)(draft_kv + (size_t)(b0 + k) * 512))[tid];
        }
        __syncthreads();
        process_tile(n_tile);
        __syncthreads();
    }
    float inv_l = 1.0f / l;
    float4* op = (float4*)(Out + ((size_t)tok * 64 + h) * 512);
    op[lane +  0] = make_float4(o0.x * inv_l, o0.y * inv_l, o0.z * inv_l, o0.w * inv_l);
    op[lane + 32] = make_float4(o1.x * inv_l, o1.y * inv_l, o1.z * inv_l, o1.w * inv_l);
    op[lane + 64] = make_float4(o2.x * inv_l, o2.y * inv_l, o2.z * inv_l, o2.w * inv_l);
    op[lane + 96] = make_float4(o3.x * inv_l, o3.y * inv_l, o3.z * inv_l, o3.w * inv_l);
}

__global__ void k_bf16_row_to_f32_didx(const uint16_t* __restrict__ table, const int32_t* __restrict__ d_row,
                                       float* __restrict__ out, int dim) {
    int i = threadIdx.x;
    int row = *d_row;
    if (i < dim) out[i] = dev_bf16_to_f32(table[(size_t)row * dim + i]);
}

// ------------------------------------------------------------------ 16. Zero-Sync GPU-Side DSpark Job Builder & Dynamic-Count IQ2
// Builds unique expert job list [0..n_jobs-1] (max 15) on GPU 1 so ALL 3 DSpark layers capture into ONE graph!
__global__ void k_dspark_build_jobs(const int32_t* __restrict__ rids, const float* __restrict__ rw,
                                    const uint8_t* __restrict__ exp_w1, const uint8_t* __restrict__ exp_w3,
                                    const uint8_t* __restrict__ exp_w2, size_t mat_bytes, int B,
                                    GpuExpJob* __restrict__ jobs, int32_t* __restrict__ out_njobs) {
    int n_j = 0;
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 3; ++k) {
            int e = rids[b * 3 + k];
            float w = rw[b * 3 + k];
            const uint8_t* gptr = exp_w1 + (size_t)e * mat_bytes;
            int f = -1;
            for (int j = 0; j < n_j; ++j) if (jobs[j].gate == gptr) { f = j; break; }
            if (f < 0) {
                GpuExpJob& job = jobs[n_j++];
                job.gate = gptr;
                job.up   = exp_w3 + (size_t)e * mat_bytes;
                job.down = exp_w2 + (size_t)e * mat_bytes;
                job.n_toks = 1;
                job.tok_idx[0] = b;
                job.tok_w[0] = w;
            } else {
                GpuExpJob& job = jobs[f];
                int m = job.n_toks++;
                job.tok_idx[m] = b;
                job.tok_w[m] = w;
            }
        }
    }
    *out_njobs = n_j;
}

__global__ void k_iq2_experts_gu_djobs(const GpuExpJob* __restrict__ jobs, const int32_t* __restrict__ d_njobs,
                                       const q8_1_blk* __restrict__ X, float* __restrict__ mid_out,
                                       int INTER, int NB_H, int x_stride_b, float limit) {
    const int ji = blockIdx.y;
    if (ji >= *d_njobs) return;
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= INTER) return;
    const GpuExpJob job = jobs[ji];
    const int nt = job.n_toks;
    const uint8_t* rg = job.gate + (size_t)row * NB_H * 66ULL;
    const uint8_t* ru = job.up   + (size_t)row * NB_H * 66ULL;
    int tidx[MAX_NT];
    float ag[MAX_NT], au[MAX_NT];
    #pragma unroll
    for (int k = 0; k < MAX_NT; ++k) {
        tidx[k] = (k < nt) ? job.tok_idx[k] : 0;
        ag[k] = 0.0f;
        au[k] = 0.0f;
    }
    for (int ib = lane >> 3; ib < NB_H; ib += 4) {
        const int ib32 = lane & 7, xb_idx = ib * 8 + ib32;
        const uint8_t* bg = rg + ib * 66;
        float dg = __half2float(*(const __half*)bg);
        const uint8_t* gpg = bg + 2 + ib32 * 8;
        uint32_t g0 = (uint32_t)ld_b2(gpg);
        uint32_t g1 = (uint32_t)ld_b2(gpg + 4);
        float dbg = dg * (0.5f + (float)(g1 >> 28)) * 0.25f;
        int wqg[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(g0 >> (8*l)) & 255];
            uint32_t signs = dev_unpack_ksigns((g1 >> (7*l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqg[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqg[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
        }
        const uint8_t* bu = ru + ib * 66;
        float du = __half2float(*(const __half*)bu);
        const uint8_t* gpu = bu + 2 + ib32 * 8;
        uint32_t u0 = (uint32_t)ld_b2(gpu);
        uint32_t u1 = (uint32_t)ld_b2(gpu + 4);
        float dbu = du * (0.5f + (float)(u1 >> 28)) * 0.25f;
        int wqu[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = sg[(u0 >> (8*l)) & 255];
            uint32_t signs = dev_unpack_ksigns((u1 >> (7*l)) & 127);
            uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
            wqu[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
            wqu[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
        }
        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) {
            if (k >= nt) break;
            const q8_1_blk* xb = X + (size_t)tidx[k] * x_stride_b + xb_idx;
            const int4* x4 = (const int4*)xb->qs;
            const int4 x0 = x4[0], x1 = x4[1];
            const float dx = __low2float(xb->ds);
            int sga = 0, sua = 0;
            sga = __dp4a(wqg[0],x0.x,sga); sga = __dp4a(wqg[1],x0.y,sga); sga = __dp4a(wqg[2],x0.z,sga); sga = __dp4a(wqg[3],x0.w,sga);
            sga = __dp4a(wqg[4],x1.x,sga); sga = __dp4a(wqg[5],x1.y,sga); sga = __dp4a(wqg[6],x1.z,sga); sga = __dp4a(wqg[7],x1.w,sga);
            sua = __dp4a(wqu[0],x0.x,sua); sua = __dp4a(wqu[1],x0.y,sua); sua = __dp4a(wqu[2],x0.z,sua); sua = __dp4a(wqu[3],x0.w,sua);
            sua = __dp4a(wqu[4],x1.x,sua); sua = __dp4a(wqu[5],x1.y,sua); sua = __dp4a(wqu[6],x1.z,sua); sua = __dp4a(wqu[7],x1.w,sua);
            ag[k] += dbg * dx * (float)sga;
            au[k] += dbu * dx * (float)sua;
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_NT; ++k) {
        if (k >= nt) break;
        float g = warp_sum(ag[k]), u = warp_sum(au[k]);
        if (lane == 0) {
            if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
            mid_out[((size_t)ji * MAX_NT + k) * INTER + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

__global__ void k_quant_mid_jobs_djobs(const GpuExpJob* __restrict__ jobs, const int32_t* __restrict__ d_njobs,
                                       const float* __restrict__ mid, q8_1_blk* __restrict__ mid_q8, int INTER) {
    const int slot = blockIdx.y;
    const int ji = slot / MAX_NT, k = slot % MAX_NT;
    if (ji >= *d_njobs || k >= jobs[ji].n_toks) return;
    const int blk = blockIdx.x, lane = threadIdx.x;
    const float v = mid[(size_t)slot * INTER + blk * 32 + lane];
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    q8_1_blk* dst = mid_q8 + (size_t)slot * (INTER >> 5) + blk;
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, s);
}

// 8-lane-per-row dynamic-job IQ2_XXS down_proj (Grid: ((HID + 15)/16), Block: 128)
__global__ void k_iq2_experts_dn_djobs(const GpuExpJob* __restrict__ jobs, const int32_t* __restrict__ d_njobs,
                                       const q8_1_blk* __restrict__ mid_q8, float* __restrict__ out,
                                       int HID, int INTER, int NB_I, int NT, bool add_to_out) {
    __shared__ uint64_t sg[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sg[i] = c_iq2xxs_grid[i];
    __syncthreads();
    const int grp = threadIdx.x >> 3; // 0..15
    const int ib32 = threadIdx.x & 7; // 0..7
    const int warp_row0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;
    if (warp_row0 >= HID) return;
    const int row = blockIdx.x * 16 + grp;
    const int safe_row = (row < HID) ? row : (HID - 1);
    const int n_jobs = *d_njobs;
    const int mid_stride = INTER >> 5;
    float tot[MAX_NT];
    #pragma unroll
    for (int t = 0; t < MAX_NT; ++t) tot[t] = 0.0f;
    for (int ji = 0; ji < n_jobs; ++ji) {
        const GpuExpJob job = jobs[ji];
        const int nt = job.n_toks;
        const uint8_t* rd = job.down + (size_t)safe_row * NB_I * 66ULL;
        float acc[MAX_NT];
        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) acc[k] = 0.0f;
        for (int ib = 0; ib < NB_I; ++ib) {
            const int xb_idx = ib * 8 + ib32;
            const uint8_t* bd = rd + ib * 66;
            float dd = __half2float(*(const __half*)bd);
            const uint8_t* gpd = bd + 2 + ib32 * 8;
            uint32_t d0 = (uint32_t)ld_b2(gpd);
            uint32_t d1 = (uint32_t)ld_b2(gpd + 4);
            float dbd = dd * (0.5f + (float)(d1 >> 28)) * 0.25f;
            int wqd[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint64_t g64 = sg[(d0 >> (8*l)) & 255];
                uint32_t signs = dev_unpack_ksigns((d1 >> (7*l)) & 127);
                uint32_t s_lo = __vcmpne4(signs & 0x08040201u, 0), s_hi = __vcmpne4(signs & 0x80402010u, 0);
                wqd[2*l] = (int)((((uint32_t)g64) ^ s_lo) - s_lo);
                wqd[2*l+1] = (int)((((uint32_t)(g64>>32)) ^ s_hi) - s_hi);
            }
            #pragma unroll
            for (int k = 0; k < MAX_NT; ++k) {
                if (k >= nt) break;
                const q8_1_blk* mb = mid_q8 + ((size_t)ji * MAX_NT + k) * mid_stride + xb_idx;
                const int4* x4 = (const int4*)mb->qs;
                const int4 x0 = x4[0], x1 = x4[1];
                int s = 0;
                s = __dp4a(wqd[0],x0.x,s); s = __dp4a(wqd[1],x0.y,s); s = __dp4a(wqd[2],x0.z,s); s = __dp4a(wqd[3],x0.w,s);
                s = __dp4a(wqd[4],x1.x,s); s = __dp4a(wqd[5],x1.y,s); s = __dp4a(wqd[6],x1.z,s); s = __dp4a(wqd[7],x1.w,s);
                acc[k] += dbd * __low2float(mb->ds) * (float)s;
            }
        }
        #pragma unroll
        for (int k = 0; k < MAX_NT; ++k) {
            if (k >= nt) break;
            const int ti = job.tok_idx[k];
            const float v = acc[k] * job.tok_w[k];
            #pragma unroll
            for (int t = 0; t < MAX_NT; ++t) {
                if (t == ti) tot[t] += v;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_NT; ++t) {
        if (t >= NT) break;
        float v = group_sum<8>(tot[t]);
        if (ib32 == 0 && row < HID) {
            if (add_to_out) out[(size_t)t * HID + row] += v;
            else            out[(size_t)t * HID + row]  = v;
        }
    }
}

// ------------------------------------------------------------------ 17. Tensor-Core Prefill Helpers (Q8R/IQ2 -> FP16 + MQA Attention!)
// Vectorized Q8R [N, K] (K % 256 == 0) -> FP16 [N, K] (64 threads/block, 4 weights/thread -> 1x u32 load + 2x half2 store!)
// Grid: (N * (K / 256)), Block: 64
__global__ void k_dequant_q8r_to_f16(const uint8_t* __restrict__ W_q8r, __half* __restrict__ W_f16, int N, int K) {
    const int n_sb = K >> 8;
    const int sb_idx = blockIdx.x;
    const int row = sb_idx / n_sb;
    const int sb  = sb_idx % n_sb;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..63 (each handles 4 weights!)
    const int sub = tid >> 3;    // 0..7
    const uint8_t* b = W_q8r + ((size_t)row * n_sb + sb) * 272ULL;
    const float d = __half2float(*(const __half*)(b + 2 * sub));
    const uint32_t q4 = *(const uint32_t*)(b + 16 + tid * 4);
    const int8_t q0 = (int8_t)(q4 & 0xFFu);
    const int8_t q1 = (int8_t)((q4 >> 8) & 0xFFu);
    const int8_t q2 = (int8_t)((q4 >> 16) & 0xFFu);
    const int8_t q3 = (int8_t)((q4 >> 24) & 0xFFu);
    __half2* dst2 = (__half2*)(W_f16 + (size_t)row * K + sb * 256) + tid * 2;
    dst2[0] = __floats2half2_rn(d * (float)q0, d * (float)q1);
    dst2[1] = __floats2half2_rn(d * (float)q2, d * (float)q3);
}

// Vectorized Q4R [N, K] (K % 256 == 0, 160B/superblock) -> FP16 [N, K] (64 threads/block, 4 weights/thread)
// Grid: (N * (K / 256)), Block: 64
__global__ void k_dequant_q4r_to_f16(const uint8_t* __restrict__ W_q4r, __half* __restrict__ W_f16, int N, int K) {
    const int n_sb = K >> 8;
    const int sb_idx = blockIdx.x;
    const int row = sb_idx / n_sb;
    const int sb  = sb_idx % n_sb;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..63
    const int sub = tid >> 3;    // 0..7
    const int pair = tid & 7;    // 0..7 -> bytes 2*pair, 2*pair+1
    const uint8_t* b = W_q4r + ((size_t)row * n_sb + sb) * 160ULL;
    const float2 dm = __half22float2(*(const __half2*)(b + 4 * sub));
    const uint16_t q2 = *(const uint16_t*)(b + 32 + 16 * sub + 2 * pair);
    const uint32_t b0 = q2 & 0xFFu;
    const uint32_t b1 = (q2 >> 8) & 0xFFu;
    const float u0  = (float)(b0 & 0x0Fu);
    const float u1  = (float)(b1 & 0x0Fu);
    const float u16 = (float)((b0 >> 4) & 0x0Fu);
    const float u17 = (float)((b1 >> 4) & 0x0Fu);
    __half2* dst2 = (__half2*)(W_f16 + (size_t)row * K + sb * 256 + sub * 32);
    dst2[pair]     = __floats2half2_rn(dm.x * u0  + dm.y, dm.x * u1  + dm.y);
    dst2[pair + 8] = __floats2half2_rn(dm.x * u16 + dm.y, dm.x * u17 + dm.y);
}

// Gather window + compressed top-k KV into contiguous FP16 [sl, L_max, 512] for Batched MQA Tensor Core Attention!
// Grid: (L_max, sl), Block: 256 (each thread handles 2 dims of head_dim=512 -> 1x half2 store!)
__global__ void k_gather_csa2_kv_f16(const float* __restrict__ win_ring, const __half* __restrict__ comp_kv,
                                     const int32_t* __restrict__ topk_idxs, const int32_t* __restrict__ topk_cnt,
                                     __half* __restrict__ K_f16, int32_t* __restrict__ kv_lens,
                                     int pos0, int win_size, int win_ring_cap, int index_topk, int L_max, bool has_comp) {
    const int idx = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> dims 2*tid, 2*tid+1
    const int pos = pos0 + tok;
    const int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    const int w_len = pos - w_start + 1;
    const int c_len = (has_comp && comp_kv) ? topk_cnt[tok] : 0;
    const int tot = w_len + c_len;
    if (idx == 0 && tid == 0) kv_lens[tok] = tot;
    __half2* dst2 = (__half2*)(K_f16 + ((size_t)tok * L_max + idx) * 512);
    if (idx < w_len) {
        int slot = (w_start + idx) % win_ring_cap;
        const float2 fv = ((const float2*)(win_ring + (size_t)slot * 512))[tid];
        dst2[tid] = __float22half2_rn(fv);
    } else if (idx < tot) {
        int g = topk_idxs[(size_t)tok * index_topk + (idx - w_len)];
        dst2[tid] = ((const __half2*)(comp_kv + (size_t)g * 512))[tid];
    } else {
        dst2[tid] = __floats2half2_rn(0.0f, 0.0f);
    }
}

// Exact softmax with learned per-head sink over S_f32[sl, 64, L_max] -> P_f16[sl, 64, L_max]
// Grid: (64, sl), Block: 256
__global__ void k_softmax_sink_f16(const float* __restrict__ S_f32, const float* __restrict__ attn_sinks,
                                   const int32_t* __restrict__ kv_lens, __half* __restrict__ P_f16,
                                   int L_max, float sm_scale) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int L = kv_lens[tok];
    const float* sp = S_f32 + ((size_t)tok * 64 + h) * L_max;
    __half* pp      = P_f16 + ((size_t)tok * 64 + h) * L_max;
    const float sink = attn_sinks[h];

    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    // 1. Max over [0..L) and learned sink
    float lmax = sink;
    for (int i = tid; i < L; i += blockDim.x) lmax = fmaxf(lmax, sp[i] * sm_scale);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) sm_m[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = sm_m[0];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, sm_m[i]);
        sm_m[0] = m;
    }
    __syncthreads();
    const float m = sm_m[0];

    // 2. Sum exp(s - m) + exp(sink - m)
    float lsum = 0.0f;
    for (int i = tid; i < L; i += blockDim.x) lsum += expf(sp[i] * sm_scale - m);
    lsum = warp_sum(lsum);
    if (lane == 0) sm_s[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = expf(sink - m);
        for (int i = 0; i < 8; ++i) s += sm_s[i];
        sm_s[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv_l = sm_s[0];

    // 3. Emit normalized FP16 probabilities (zero-padded for [L..L_max))
    for (int i = tid; i < L_max; i += blockDim.x) {
        pp[i] = (i < L) ? __float2half(expf(sp[i] * sm_scale - m) * inv_l) : __float2half(0.0f);
    }
}

// Same exact softmax with learned sink taking FP16 logits S_f16 from full-rate 176 TFLOPS CUBLAS_COMPUTE_16F!
// Grid: (64, sl), Block: 256
__global__ void k_softmax_sink_f16_in(const __half* __restrict__ S_f16, const float* __restrict__ attn_sinks,
                                      const int32_t* __restrict__ kv_lens, __half* __restrict__ P_f16,
                                      int L_max, float sm_scale) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int L = kv_lens[tok];
    const __half* sp = S_f16 + ((size_t)tok * 64 + h) * L_max;
    __half* pp       = P_f16 + ((size_t)tok * 64 + h) * L_max;
    const float sink = attn_sinks[h];

    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    float lmax = sink;
    for (int i = tid; i < L; i += blockDim.x) lmax = fmaxf(lmax, __half2float(sp[i]) * sm_scale);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) sm_m[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = sm_m[0];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, sm_m[i]);
        sm_m[0] = m;
    }
    __syncthreads();
    const float m = sm_m[0];

    float lsum = 0.0f;
    for (int i = tid; i < L; i += blockDim.x) lsum += expf(__half2float(sp[i]) * sm_scale - m);
    lsum = warp_sum(lsum);
    if (lane == 0) sm_s[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = expf(sink - m);
        for (int i = 0; i < 8; ++i) s += sm_s[i];
        sm_s[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv_l = sm_s[0];

    for (int i = tid; i < L_max; i += blockDim.x) {
        pp[i] = (i < L) ? __float2half(expf(__half2float(sp[i]) * sm_scale - m) * inv_l) : __float2half(0.0f);
    }
}

// Tensor-Core Lightning Indexer reducer:
// D_f16[al, 32, smax_comp] (from cuBLAS ik_cache @ iq_f16^T) -> scores[al, smax_comp]
// Grid: ((smax_comp + 255) / 256, al), Block: 256
__global__ void k_indexer_relu_sum(const __half* __restrict__ D_f16, const float* __restrict__ iw,
                                   const uint8_t* __restrict__ cand_keep, float* __restrict__ scores,
                                   int pos0, int ratio, int smax_comp, int cand_stride_b, bool use_cand) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= smax_comp) return;
    const int comp_len = (pos0 + tok + 1) / ratio;
    if (j >= comp_len || (use_cand && cand_keep[(size_t)tok * cand_stride_b + (j >> 3)] == 0)) {
        scores[(size_t)tok * smax_comp + j] = -1e30f;
        return;
    }
    const __half* dp = D_f16 + (size_t)tok * 32 * smax_comp + j;
    const float* iwp = iw + (size_t)tok * 32;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 32; ++h) {
        float v = __half2float(dp[(size_t)h * smax_comp]);
        if (v > 0.0f) total += v * iwp[h];
    }
    scores[(size_t)tok * smax_comp + j] = total;
}

// Dequantize IQ2_XXS [N, K] (K % 256 == 0) -> FP16 [N, K] for Tensor-Core prefill GEMM!
// Grid: (N * (K / 256)), Block: 256 (each block decodes 1 66B superblock -> 256 FP16 weights!)
__global__ void k_dequant_iq2_to_f16(const uint8_t* __restrict__ W_iq2, __half* __restrict__ W_f16, int N, int K) {
    __shared__ uint64_t sg[256];
    sg[threadIdx.x] = c_iq2xxs_grid[threadIdx.x];
    __syncthreads();
    const int nb = K >> 8;
    const int blk_idx = blockIdx.x;
    const int row = blk_idx / nb;
    const int ib  = blk_idx % nb;
    if (row >= N) return;
    const int tid = threadIdx.x;  // 0..255
    const int ib32 = tid >> 5;    // 0..7
    const int l    = (tid >> 3) & 3; // 0..3
    const int j    = tid & 7;     // 0..7
    const uint8_t* b = W_iq2 + ((size_t)row * nb + ib) * 66ULL;
    const float d = __half2float(__ushort_as_half((uint16_t)b[0] | ((uint16_t)b[1] << 8)));
    const uint8_t* gp = b + 2 + ib32 * 8;
    uint32_t g0 = (uint32_t)gp[0]|((uint32_t)gp[1]<<8)|((uint32_t)gp[2]<<16)|((uint32_t)gp[3]<<24);
    uint32_t g1 = (uint32_t)gp[4]|((uint32_t)gp[5]<<8)|((uint32_t)gp[6]<<16)|((uint32_t)gp[7]<<24);
    const float db = d * (0.5f + (float)(g1 >> 28)) * 0.25f;
    const uint64_t g64 = sg[(g0 >> (8 * l)) & 255];
    const float mag = (float)((g64 >> (8 * j)) & 255);
    const uint32_t idx7 = (g1 >> (7 * l)) & 127;
    const uint32_t sign8 = idx7 | ((__popc(idx7) & 1u) << 7);
    const float sgn = (sign8 & (1u << j)) ? -1.0f : 1.0f;
    W_f16[(size_t)row * K + ib * 256 + tid] = __float2half(db * mag * sgn);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_add_f16_to_f32_inplace(float* __restrict__ dst, const __half* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __half2float(src[i]);
}

__global__ void k_swiglu_clamp_f16_to_f16(const __half* __restrict__ G, const __half* __restrict__ U,
                                          __half* __restrict__ Out, size_t n, float limit) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(G[i]), u = __half2float(U[i]);
    if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
    Out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_scatter_add_weighted_f16(const __half* __restrict__ src, const int32_t* __restrict__ tok_ids,
                                           const float* __restrict__ tok_ws, float* __restrict__ out, int M, int HID) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= HID || m >= M) return;
    atomicAdd(&out[(size_t)tok_ids[m] * HID + d], __half2float(src[(size_t)m * HID + d]) * tok_ws[m]);
}

__global__ void k_gather_f32_to_f16(const float* __restrict__ x_all, const int32_t* __restrict__ tok_ids,
                                    __half* __restrict__ dst, int M, int K) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= K || m >= M) return;
    dst[(size_t)m * K + d] = __float2half(x_all[(size_t)tok_ids[m] * K + d]);
}

__global__ void k_gather_f16_to_f16(const __half* __restrict__ x_all, const int32_t* __restrict__ tok_ids,
                                    __half* __restrict__ dst, int M, int K) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= K || m >= M) return;
    dst[(size_t)m * K + d] = x_all[(size_t)tok_ids[m] * K + d];
}

// Dequantize PLANAR3 [N, K] (102 B / 256 weights) -> FP16 [N, K] at 900+ GB/s on GPU 0/1!
// Grid: (N * (K / 256)), Block: 256 (1 thread per weight!)
__global__ void k_dequant_p3_to_f16(const uint8_t* __restrict__ W_p3, __half* __restrict__ W_f16, int N, int K) {
    const int nb = K >> 8;
    const int blk_idx = blockIdx.x;
    const int row = blk_idx / nb;
    const int ib  = blk_idx % nb;
    if (row >= N) return;
    const int tid = threadIdx.x;  // 0..255
    const int g   = tid >> 5;     // 0..7
    const int w   = tid & 31;     // 0..31
    const uint8_t* b = W_p3 + ((size_t)row * nb + ib) * 102ULL;
    const float d = __half2float(__ushort_as_half((uint16_t)b[0] | ((uint16_t)b[1] << 8)));
    const uint8_t ls_byte = b[2 + (g >> 1)];
    const int ls4 = (g & 1) ? (ls_byte >> 4) : (ls_byte & 0x0F);
    const float db = d * (float)(2 * ls4 + 1) * 0.125f;
    const uint8_t mbyte = b[6 + (g >> 2) * 32 + w];
    const int code = (mbyte >> (2 * (g & 3))) & 3;
    const float mag = (code == 0) ? 8.0f : ((code == 1) ? 25.0f : 43.0f);
    const float sgn = (b[70 + w] & (1u << g)) ? -1.0f : 1.0f;
    W_f16[(size_t)row * K + ib * 256 + tid] = __float2half(db * mag * sgn);
}

// Fast batched prefill mHC RMS inv_rms[nc] for cuBLAS hc_mixes GEMM (replaces 307 GB redundant reads!)
// Grid: nc, Block: 256
__global__ void k_hc_inv_rms(const float* __restrict__ h, float* __restrict__ inv_rms_out, int hc_dim, float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* hp = h + (size_t)tok * hc_dim;
    double ss = 0.0;
    for (int i = tid; i < hc_dim; i += blockDim.x) {
        double v = (double)hp[i];
        ss += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ double sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) inv_rms_out[tok] = (float)rsqrt(v / (double)hc_dim + (double)eps);
    }
}

__global__ void k_hc_scale_mixes(float* __restrict__ mixes, const float* __restrict__ inv_rms, int nc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc * 24) mixes[idx] *= inv_rms[idx / 24];
}

__global__ void k_swiglu_clamp_to_f16(const float* __restrict__ G, const float* __restrict__ U,
                                      __half* __restrict__ Out, size_t n, float limit) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = G[i], u = U[i];
    if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
    Out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_swiglu_clamp_f32(const float* __restrict__ G, const float* __restrict__ U,
                                   float* __restrict__ Out, size_t n, float limit) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = G[i], u = U[i];
    if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
    Out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_scatter_add_weighted(const float* __restrict__ src, const int32_t* __restrict__ tok_ids,
                                       const float* __restrict__ tok_ws, float* __restrict__ out, int M, int HID) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= HID || m >= M) return;
    atomicAdd(&out[(size_t)tok_ids[m] * HID + d], src[(size_t)m * HID + d] * tok_ws[m]);
}

}  // namespace ds41
