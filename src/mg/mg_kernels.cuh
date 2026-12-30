// Muse Glimmer 1.5 + DFlash-2 CUDA kernels (SM 86 + SM 120).
// Native NVFP4 (FP4 E2M1 + block-16 FP8 E4M3FN + F32 scale2) W4A16 BF16 Tensor Core GEMM & GEMV,
// 39x SWA-2048 BF16 ring attention, 13x Global NoPE QAT unit-scale NVFP4 KV attention,
// and DFlash-2 dynamic causal conv + CandidateSelector.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace mg {

// ---- Muse Glimmer 1.5 (30B dense) architectural constants
constexpr int NLAY        = 52;
constexpr int DIM         = 6656;
constexpr int FF          = 19968;
constexpr int VOCAB       = 202048;
constexpr int NQH         = 32;
constexpr int NKVH        = 2;
constexpr int HD          = 128;
constexpr int GQA         = NQH / NKVH;       // 16
constexpr int Q_DIM       = NQH * HD;         // 4096
constexpr int KV_DIM      = NKVH * HD;        // 256
constexpr int QKV_G_DIM   = Q_DIM + 2 * KV_DIM + Q_DIM;  // 8704 = [Q(4096), K(256), V(256), Gate(4096)]
constexpr int SWA_WIN     = 2048;
constexpr int SWA_RING    = 4096;               // > SWA_WIN + MAX_VER so rejected verify writes never clobber live SWA window!
constexpr int SWA_MASK    = SWA_RING - 1;
constexpr float ROPE_THETA   = 500000.0f;
constexpr float RMS_EPS      = 1e-5f;
constexpr float POST_EPS     = 1e-8f;
constexpr float QK_SCALE     = 3.87f;
constexpr float ATTN_SCALE   = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float OUT_MULT     = 0.19611613513818404f;  // 1 / sqrt(26)
constexpr float LOGIT_CAP    = 20.0f;
constexpr int MAX_VER     = 16;               // max tokens in one decode/verify pass (DFlash-2 block_size = 16)
constexpr int MAX_BATCH   = 64;               // max concurrent slots in continuous batching decode
constexpr int ATTN_CH     = 32;               // split-K chunks for global attention decode/verify
constexpr int SWA_CH      = 8;                // split-K chunks for SWA-2048 attention decode/verify

// ---- DFlash-2 (5-layer NVFP4 block-diffusion drafter) constants
constexpr int DF_NLAY      = 5;
constexpr int DF_NQH       = 32;
constexpr int DF_NKVH      = 8;
constexpr int DF_HD        = 128;
constexpr int DF_GQA       = DF_NQH / DF_NKVH;  // 4
constexpr int DF_KV_DIM    = DF_NKVH * DF_HD;   // 1024
constexpr int DF_SWA       = 2048;
constexpr int DF_SWA_MASK  = DF_SWA - 1;
constexpr int DF_BLOCK     = 16;
constexpr int DF_MASK_TOK  = 201818;
constexpr int DF_TAPS      = 5;
constexpr int DF_TAP_IDS[DF_TAPS] = {1, 13, 25, 37, 49};
constexpr int DF_CONV_K    = 2;
constexpr int DF_CONV_G    = 16;
constexpr int DF_CONV_NG   = DIM / DF_CONV_G;          // 416
constexpr int DF_CONV_PROJ = 2 * DF_CONV_K * DF_CONV_NG; // 1664
constexpr int DF_SEL_RANK  = 256;
constexpr int DF_SEL_TOPK  = 16;

// Runtime decode parameters (copied once per step/graph launch)
struct DParams {
    int pos;              // starting position of this batch
    int ntok;             // number of tokens in this batch (1..16)
    int df_ctx_len;       // DFlash-2 injected context length before current draft block
    int slot_id;          // KV slot index (0..max_slots-1)
    int toks[MAX_VER];    // input token IDs for this batch
};

// Runtime heterogeneous continuous-batching parameters (B = 1..64 independent slots & positions)
struct BParams {
    int B;
    int toks[MAX_BATCH];
    int slots[MAX_BATCH];
    int positions[MAX_BATCH];
};

// ---- Low-level math & quantization primitives

__device__ __forceinline__ float bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const uint32_t lo = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a));
    const uint32_t hi = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b));
    return lo | (hi << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float s = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) sh[0] = s;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// Exact FP8 E4M3FN byte -> float32 (no Inf; 0x7F/0xFF NaN treated as 0)
__device__ __forceinline__ float e4m3_to_f32(uint8_t by) {
    const uint32_t em = by & 0x7Fu;
    if (em == 0x7Fu) return 0.f;
    const float v = (em < 8u) ? (float)em * (1.f / 512.f) : __uint_as_float((em + (120u << 3)) << 20);
    return (by & 0x80u) ? -v : v;
}

// Exact float32 -> FP8 E4M3FN (round to nearest even, clamped to [-448, 448])
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    uint32_t sign = 0u;
    if (x < 0.f) { sign = 0x80u; x = -x; }
    if (!(x > 0.f)) return (uint8_t)sign;
    if (x >= 448.f) return (uint8_t)(sign | 0x7Eu);
    if (x < (1.f / 64.f)) {
        const float scaled = x * 512.f;
        int q = __float2int_rn(scaled);
        if (q > 7) return (uint8_t)(sign | 8u);
        return (uint8_t)(sign | (uint32_t)q);
    }
    const uint32_t u = __float_as_uint(x);
    int exp = (int)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    // Round mantissa from 23 bits to 3 bits (RTNE)
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3++;
        if (m3 == 8u) { m3 = 0u; exp++; }
    }
    int e4 = exp + 7;
    if (e4 > 15 || (e4 == 15 && m3 >= 7)) return (uint8_t)(sign | 0x7Eu);
    if (e4 <= 0) return (uint8_t)sign;
    return (uint8_t)(sign | ((uint32_t)e4 << 3) | m3);
}

// Branchless exact FP4 E2M1 nibble (0..15) -> float32
__device__ __forceinline__ float fp4_to_f32(uint32_t n) {
    const uint32_t mag = n & 7u;
    const uint32_t sign = (n & 8u) << 28;
    const uint32_t bits = (mag == 0u) ? 0u : ((mag == 1u ? 252u : (mag + 252u)) << 22);
    return __uint_as_float(sign | bits);
}

// Exact float32 -> FP4 E2M1 nibble (0..15, round to nearest even, clamped to [-6, 6])
__device__ __forceinline__ uint32_t f32_to_fp4(float x) {
    uint32_t sign = 0u;
    if (x < 0.f) { sign = 8u; x = -x; }
    uint32_t mag;
    if (x <= 0.25f)      mag = 0u;
    else if (x < 0.75f)  mag = 1u;
    else if (x <= 1.25f) mag = 2u;
    else if (x < 1.75f)  mag = 3u;
    else if (x <= 2.50f) mag = 4u;
    else if (x < 3.50f)  mag = 5u;
    else if (x <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

// Register-only branchless FP4 E2M1 nibble (0..15) -> exact BF16 bits (0..65535). Zero smem, zero bank conflicts!
__device__ __forceinline__ uint32_t fp4_to_bf16_bits(uint32_t n) {
    const uint32_t mag = n & 7u;
    const uint32_t sign = (n & 8u) << 12;
    const uint32_t body = (mag == 0u) ? 0u : ((mag == 1u ? 252u : (mag + 252u)) << 6);
    return sign | body;
}

// Convert 1 packed NVFP4 byte (lo=even, hi=odd) -> packed BF16x2 (exact, unit scale, register-only!).
__device__ __forceinline__ uint32_t fp4x2_to_bf16x2_raw(uint32_t byte) {
    return fp4_to_bf16_bits(byte & 0xFu) | (fp4_to_bf16_bits((byte >> 4) & 0xFu) << 16);
}

// Convert 1 packed NVFP4 byte (lo=even, hi=odd) * scale -> packed BF16x2 (lo=even, hi=odd)
__device__ __forceinline__ uint32_t fp4x2_to_bf16x2(uint32_t byte, float sc) {
    return pack_bf16x2(fp4_to_f32(byte & 0xFu) * sc, fp4_to_f32((byte >> 4) & 0xFu) * sc);
}

// MMA m16n8k16 BF16 x BF16 -> FP32 (works on both SM 86 Ampere and SM 120 Blackwell)
__device__ __forceinline__ void mma_bf16_16816(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- NVFP4 Embedding Lookup (+ optional weightless RMSNorm for target model)
// Grid: ntok, Block: 256. Output: out[t][DIM] in float32 (or BF16).
__global__ void __launch_bounds__(256) k_nvfp4_embed(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                     float scale2, const int* __restrict__ toks,
                                                     float* __restrict__ out, int do_norm, const DParams* dp) {
    const int t = blockIdx.x;
    if (dp && t >= dp->ntok) return;
    const int tok = dp ? dp->toks[t] : toks[t];
    const int tid = threadIdx.x;
    const uint8_t* wrow = W + (size_t)tok * (DIM / 2);
    const uint8_t* srow = S + (size_t)tok * (DIM / 16);
    __shared__ float sh[32];
    float ss = 0.f;
    // DIM = 6656 = 256 * 26 elements (13 bytes per thread)
    float* dst = out + (size_t)t * DIM;
    for (int d0 = tid * 16; d0 < DIM; d0 += 256 * 16) {
        const float sc = e4m3_to_f32(srow[d0 >> 4]) * scale2;
        const uint2 pk = *(const uint2*)(wrow + (d0 >> 1));
        const uint32_t ws[2] = {pk.x, pk.y};
#pragma unroll
        for (int w = 0; w < 2; w++) {
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const uint32_t by = (ws[w] >> (8 * b)) & 0xFFu;
                const float v0 = fp4_to_f32(by & 0xFu) * sc;
                const float v1 = fp4_to_f32(by >> 4) * sc;
                dst[d0 + w * 8 + b * 2 + 0] = v0;
                dst[d0 + w * 8 + b * 2 + 1] = v1;
                ss += v0 * v0 + v1 * v1;
            }
        }
    }
    if (do_norm) {
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)DIM + RMS_EPS);
        for (int d = tid; d < DIM; d += 256) dst[d] *= inv;
    }
}

// ---- RMSNorm (supports centered=1 -> (1+w), centered=0 -> w, w==nullptr -> weightless)
// Writes float32 out_f (optional) and/or BF16 out_bf (optional). Grid: ntok, Block: 256.
__global__ void __launch_bounds__(256) k_rmsnorm(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                 float* __restrict__ out_f, uint16_t* __restrict__ out_bf,
                                                 int N, float eps, int centered, const DParams* dp) {
    const int t = blockIdx.x;
    if (dp && t >= dp->ntok) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)t * N;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int d = tid; d < N; d += 256) { const float v = xr[d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)N + eps);
    float* df = out_f ? (out_f + (size_t)t * N) : nullptr;
    uint16_t* db = out_bf ? (out_bf + (size_t)t * N) : nullptr;
    for (int d = tid; d < N; d += 256) {
        float y = xr[d] * inv;
        if (w) {
            const float gw = bf2f(w[d]);
            y *= centered ? (1.0f + gw) : gw;
        }
        if (df) df[d] = y;
        if (db) db[d] = f2bf(y);
    }
}

// Fused post-norm + residual add + next pre-norm:
//   res[t] += post_norm(sub[t], post_w, post_eps, centered=1)
//   if (out_f || out_bf): out[t] = pre_norm(res[t], pre_w, pre_eps, centered=1)
// Grid: ntok, Block: 256.
__global__ void __launch_bounds__(256) k_postnorm_add_prenorm(
    float* __restrict__ res, const float* __restrict__ sub,
    const uint16_t* __restrict__ post_w, float post_eps,
    const uint16_t* __restrict__ pre_w, float pre_eps,
    float* __restrict__ out_f, uint16_t* __restrict__ out_bf,
    int N, int pre_centered, const DParams* dp) {
    const int t = blockIdx.x;
    if (dp && t >= dp->ntok) return;
    const int tid = threadIdx.x;
    float* rr = res + (size_t)t * N;
    const float* sr = sub + (size_t)t * N;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int d = tid; d < N; d += 256) { const float v = sr[d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float inv_post = rsqrtf(ss / (float)N + post_eps);
    float ss2 = 0.f;
    for (int d = tid; d < N; d += 256) {
        const float nv = rr[d] + sr[d] * inv_post * (1.0f + bf2f(post_w[d]));
        rr[d] = nv;
        ss2 += nv * nv;
    }
    if (!out_f && !out_bf) return;
    ss2 = block_sum(ss2, sh);
    const float inv_pre = rsqrtf(ss2 / (float)N + pre_eps);
    float* df = out_f ? (out_f + (size_t)t * N) : nullptr;
    uint16_t* db = out_bf ? (out_bf + (size_t)t * N) : nullptr;
    for (int d = tid; d < N; d += 256) {
        const float gw = pre_w ? bf2f(pre_w[d]) : 0.f;
        const float y = rr[d] * inv_pre * (pre_w ? (pre_centered ? (1.0f + gw) : gw) : 1.0f);
        if (df) df[d] = y;
        if (db) db[d] = f2bf(y);
    }
}

// Convert float32 [T, K] -> BF16 [T, K]. Grid: ceil(T*K / 512), Block: 256.
__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* __restrict__ in, uint16_t* __restrict__ out,
                                                     int K, int ntok_fixed, const DParams* dp) {
    const int ntok = dp ? dp->ntok : ntok_fixed;
    const size_t tot = (size_t)ntok * K;
    const size_t idx = ((size_t)blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx + 1 < tot) {
        const float2 v = *(const float2*)(in + idx);
        *(uint32_t*)(out + idx) = pack_bf16x2(v.x, v.y);
    } else if (idx < tot) {
        out[idx] = f2bf(in[idx]);
    }
}

// Fused SwiGLU from concatenated [gate(FF), up(FF)] output -> BF16 [T, FF] (and optional float32).
// Grid: (ceil(FF / 256), ntok), Block: 256.
__global__ void __launch_bounds__(256) k_swiglu_bf16(const float* __restrict__ gu, uint16_t* __restrict__ out_bf,
                                                     int ff, const DParams* dp) {
    const int t = blockIdx.y;
    if (dp && t >= dp->ntok) return;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= ff) return;
    const float* row = gu + (size_t)t * (2 * ff);
    const float g = row[d];
    const float u = row[ff + d];
    const float y = (g * sigmoidf_(g)) * u;
    out_bf[(size_t)t * ff + d] = f2bf(y);
}

// ---- NVFP4 GEMV for NT = 1 (single-token bandwidth-saturated decode)
// 8 warps x 2 rows = 16 rows/block (256 threads). Each lane processes 32 FP4 weights (16 bytes = uint4) + 2 FP8 scales!
// Input x is BF16[K] cached in BF16 shared memory (<= 40 KB for K=19968 -> zero dynamic smem opt-in, 2x SM occupancy!).
__global__ void __launch_bounds__(256) k_nvfp4_gemv1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                     float scale2, int rows, int K,
                                                     const uint16_t* __restrict__ x, float* __restrict__ y) {
    extern __shared__ uint16_t xs_bf[];  // K BF16s (13.3 KB for K=6656, 39.9 KB for K=19968)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Vectorized 16-byte (8 BF16) load of x into shared memory
    const int n8 = K >> 3;
    for (int i = tid; i < n8; i += 256) {
        ((uint4*)xs_bf)[i] = ((const uint4*)x)[i];
    }
    __syncthreads();

    const int r0 = (blockIdx.x * 8 + warp) * 2;
    if (r0 >= rows) return;
    const int r1 = min(r0 + 1, rows - 1);
    const size_t halfK = (size_t)K >> 1;
    const size_t nbK = (size_t)K >> 4;
    const uint8_t* w0 = W + (size_t)r0 * halfK;
    const uint8_t* w1 = W + (size_t)r1 * halfK;
    const uint8_t* s0 = S + (size_t)r0 * nbK;
    const uint8_t* s1 = S + (size_t)r1 * nbK;

    float acc0 = 0.f, acc1 = 0.f;
    const int nchunks = K >> 5;  // chunks of 32 weights (16 bytes)
    for (int c = lane; c < nchunks; c += 32) {
        const uint4 pk0 = *(const uint4*)(w0 + c * 16);
        const uint4 pk1 = *(const uint4*)(w1 + c * 16);
        const uint16_t sc0p = *(const uint16_t*)(s0 + c * 2);
        const uint16_t sc1p = *(const uint16_t*)(s1 + c * 2);
        const float sc0a = e4m3_to_f32(sc0p & 0xFFu), sc0b = e4m3_to_f32(sc0p >> 8);
        const float sc1a = e4m3_to_f32(sc1p & 0xFFu), sc1b = e4m3_to_f32(sc1p >> 8);
        const uint16_t* xp = xs_bf + c * 32;

        // First 16 weights (pk.x, pk.y)
        float d0a = 0.f, d1a = 0.f;
        const uint32_t u0a[2] = {pk0.x, pk0.y}, u1a[2] = {pk1.x, pk1.y};
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint4 xpk = *(const uint4*)(xp + j * 8);
            const float x0 = bf2f(xpk.x & 0xFFFFu), x1 = bf2f(xpk.x >> 16);
            const float x2 = bf2f(xpk.y & 0xFFFFu), x3 = bf2f(xpk.y >> 16);
            const float x4 = bf2f(xpk.z & 0xFFFFu), x5 = bf2f(xpk.z >> 16);
            const float x6 = bf2f(xpk.w & 0xFFFFu), x7 = bf2f(xpk.w >> 16);
            const uint32_t q0 = u0a[j], q1 = u1a[j];
            d0a = fmaf(fp4_to_f32((q0 >>  0) & 0xFu), x0, d0a);
            d0a = fmaf(fp4_to_f32((q0 >>  4) & 0xFu), x1, d0a);
            d0a = fmaf(fp4_to_f32((q0 >>  8) & 0xFu), x2, d0a);
            d0a = fmaf(fp4_to_f32((q0 >> 12) & 0xFu), x3, d0a);
            d0a = fmaf(fp4_to_f32((q0 >> 16) & 0xFu), x4, d0a);
            d0a = fmaf(fp4_to_f32((q0 >> 20) & 0xFu), x5, d0a);
            d0a = fmaf(fp4_to_f32((q0 >> 24) & 0xFu), x6, d0a);
            d0a = fmaf(fp4_to_f32((q0 >> 28) & 0xFu), x7, d0a);

            d1a = fmaf(fp4_to_f32((q1 >>  0) & 0xFu), x0, d1a);
            d1a = fmaf(fp4_to_f32((q1 >>  4) & 0xFu), x1, d1a);
            d1a = fmaf(fp4_to_f32((q1 >>  8) & 0xFu), x2, d1a);
            d1a = fmaf(fp4_to_f32((q1 >> 12) & 0xFu), x3, d1a);
            d1a = fmaf(fp4_to_f32((q1 >> 16) & 0xFu), x4, d1a);
            d1a = fmaf(fp4_to_f32((q1 >> 20) & 0xFu), x5, d1a);
            d1a = fmaf(fp4_to_f32((q1 >> 24) & 0xFu), x6, d1a);
            d1a = fmaf(fp4_to_f32((q1 >> 28) & 0xFu), x7, d1a);
        }
        acc0 = fmaf(d0a, sc0a, acc0);
        acc1 = fmaf(d1a, sc1a, acc1);

        // Second 16 weights (pk.z, pk.w)
        float d0b = 0.f, d1b = 0.f;
        const uint32_t u0b[2] = {pk0.z, pk0.w}, u1b[2] = {pk1.z, pk1.w};
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint4 xpk = *(const uint4*)(xp + 16 + j * 8);
            const float x0 = bf2f(xpk.x & 0xFFFFu), x1 = bf2f(xpk.x >> 16);
            const float x2 = bf2f(xpk.y & 0xFFFFu), x3 = bf2f(xpk.y >> 16);
            const float x4 = bf2f(xpk.z & 0xFFFFu), x5 = bf2f(xpk.z >> 16);
            const float x6 = bf2f(xpk.w & 0xFFFFu), x7 = bf2f(xpk.w >> 16);
            const uint32_t q0 = u0b[j], q1 = u1b[j];
            d0b = fmaf(fp4_to_f32((q0 >>  0) & 0xFu), x0, d0b);
            d0b = fmaf(fp4_to_f32((q0 >>  4) & 0xFu), x1, d0b);
            d0b = fmaf(fp4_to_f32((q0 >>  8) & 0xFu), x2, d0b);
            d0b = fmaf(fp4_to_f32((q0 >> 12) & 0xFu), x3, d0b);
            d0b = fmaf(fp4_to_f32((q0 >> 16) & 0xFu), x4, d0b);
            d0b = fmaf(fp4_to_f32((q0 >> 20) & 0xFu), x5, d0b);
            d0b = fmaf(fp4_to_f32((q0 >> 24) & 0xFu), x6, d0b);
            d0b = fmaf(fp4_to_f32((q0 >> 28) & 0xFu), x7, d0b);

            d1b = fmaf(fp4_to_f32((q1 >>  0) & 0xFu), x0, d1b);
            d1b = fmaf(fp4_to_f32((q1 >>  4) & 0xFu), x1, d1b);
            d1b = fmaf(fp4_to_f32((q1 >>  8) & 0xFu), x2, d1b);
            d1b = fmaf(fp4_to_f32((q1 >> 12) & 0xFu), x3, d1b);
            d1b = fmaf(fp4_to_f32((q1 >> 16) & 0xFu), x4, d1b);
            d1b = fmaf(fp4_to_f32((q1 >> 20) & 0xFu), x5, d1b);
            d1b = fmaf(fp4_to_f32((q1 >> 24) & 0xFu), x6, d1b);
            d1b = fmaf(fp4_to_f32((q1 >> 28) & 0xFu), x7, d1b);
        }
        acc0 = fmaf(d0b, sc0b, acc0);
        acc1 = fmaf(d1b, sc1b, acc1);
    }
    acc0 = warp_sum(acc0) * scale2;
    acc1 = warp_sum(acc1) * scale2;
    if (lane == 0) {
        y[r0] = acc0;
        if (r0 + 1 < rows) y[r0 + 1] = acc1;
    }
}

// ---- BF16 Tensor Core W4A16 Fused-Dequant NVFP4 GEMM (BM=32 or 64, BK=128, 100% coalesced uint4, 1 KB LUT, deferred FP32 scale)!
// BM=32 (2 warps=64 thr) eliminates wave tail effect on down_proj (6656->208 blks), o_proj (208 blks), qkvg (272 blks) with ZERO atomicAdd!
// BM=64 (4 warps=128 thr) maximizes Bs activation reuse on gu (39936->624 blks) and lm_head (202048->3157 blks)!
template <int BM, int BN>
__global__ void __launch_bounds__(BM * 2) k_nvfp4_mm_tc(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                        float scale2, int rows, int K,
                                                        const uint16_t* __restrict__ X, float* __restrict__ Y,
                                                        int ldy, int T_fixed, const DParams* dp) {
    constexpr int NTHR = BM * 2;  // 64 threads for BM=32 (2 warps), 128 threads for BM=64 (4 warps)
    const int T = dp ? dp->ntok : T_fixed;
    const int n0 = blockIdx.y * BN;
    if (n0 >= T) return;
    const int m0 = blockIdx.x * BM;
    if (m0 >= rows) return;

    __shared__ uint32_t lut[256];       // 1 KB: exact BF16x2 for all 256 packed FP4 pairs!
    __shared__ uint16_t Bs[BN][136];    // BN x 128 BF16 (+8 pad to avoid bank conflicts)

    const int tid = threadIdx.x;
    for (int b = tid; b < 256; b += NTHR) {
        lut[b] = fp4x2_to_bf16x2_raw(b);
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int base_lane = g << 2;
    const int sh8 = tig << 3;

    const int wm = m0 + warp * 16;
    const int r0 = min(wm + g, rows - 1);
    const int r1 = min(wm + g + 8, rows - 1);
    const size_t halfK = (size_t)K >> 1;
    const size_t nbK = (size_t)K >> 4;
    const uint8_t* wp0 = W + (size_t)r0 * halfK;
    const uint8_t* wp1 = W + (size_t)r1 * halfK;
    const uint8_t* sp0 = S + (size_t)r0 * nbK;
    const uint8_t* sp1 = S + (size_t)r1 * nbK;

    constexpr int NTILES = BN / 8;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[nt][q] = 0.f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < BN * 16; idx += NTHR) {
            const int n = idx >> 4;
            const int c8 = (idx & 15) * 8;
            if (n0 + n < T) {
                *(uint4*)&Bs[n][c8] = *(const uint4*)(X + (size_t)(n0 + n) * K + k0 + c8);
            } else {
                *(uint4*)&Bs[n][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint4 wr0 = *(const uint4*)(wp0 + (k0 >> 1) + tig * 16);
        const uint4 wr1 = *(const uint4*)(wp1 + (k0 >> 1) + tig * 16);
        const uint2 sr0 = *(const uint2*)(sp0 + (k0 >> 4));
        const uint2 sr1 = *(const uint2*)(sp1 + (k0 >> 4));

#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int slane = base_lane | sub;
            const uint32_t w0_0 = __shfl_sync(0xffffffffu, wr0.x, slane);
            const uint32_t w0_1 = __shfl_sync(0xffffffffu, wr0.y, slane);
            const uint32_t w0_2 = __shfl_sync(0xffffffffu, wr0.z, slane);
            const uint32_t w0_3 = __shfl_sync(0xffffffffu, wr0.w, slane);

            const uint32_t w1_0 = __shfl_sync(0xffffffffu, wr1.x, slane);
            const uint32_t w1_1 = __shfl_sync(0xffffffffu, wr1.y, slane);
            const uint32_t w1_2 = __shfl_sync(0xffffffffu, wr1.z, slane);
            const uint32_t w1_3 = __shfl_sync(0xffffffffu, wr1.w, slane);

            const uint32_t a0_lo = lut[(w0_0 >> sh8) & 0xFFu];
            const uint32_t a1_lo = lut[(w1_0 >> sh8) & 0xFFu];
            const uint32_t a2_lo = lut[(w0_1 >> sh8) & 0xFFu];
            const uint32_t a3_lo = lut[(w1_1 >> sh8) & 0xFFu];

            const uint32_t a0_hi = lut[(w0_2 >> sh8) & 0xFFu];
            const uint32_t a1_hi = lut[(w1_2 >> sh8) & 0xFFu];
            const uint32_t a2_hi = lut[(w0_3 >> sh8) & 0xFFu];
            const uint32_t a3_hi = lut[(w1_3 >> sh8) & 0xFFu];

            const uint32_t sb0 = (sub < 2) ? (sr0.x >> (sub * 16)) : (sr0.y >> ((sub - 2) * 16));
            const uint32_t sb1 = (sub < 2) ? (sr1.x >> (sub * 16)) : (sr1.y >> ((sub - 2) * 16));
            const float sc0_lo = e4m3_to_f32(sb0 & 0xFFu), sc0_hi = e4m3_to_f32((sb0 >> 8) & 0xFFu);
            const float sc1_lo = e4m3_to_f32(sb1 & 0xFFu), sc1_hi = e4m3_to_f32((sb1 >> 8) & 0xFFu);

#pragma unroll
            for (int nt = 0; nt < NTILES; nt++) {
                const uint16_t* bp = &Bs[nt * 8 + g][sub * 32];
                float tlo[4] = {0.f, 0.f, 0.f, 0.f};
                const uint32_t b0_lo = *(const uint32_t*)(bp + tig * 2);
                const uint32_t b1_lo = *(const uint32_t*)(bp + 8 + tig * 2);
                mma_bf16_16816(tlo, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);
                acc[nt][0] = fmaf(tlo[0], sc0_lo, acc[nt][0]);
                acc[nt][1] = fmaf(tlo[1], sc0_lo, acc[nt][1]);
                acc[nt][2] = fmaf(tlo[2], sc1_lo, acc[nt][2]);
                acc[nt][3] = fmaf(tlo[3], sc1_lo, acc[nt][3]);

                float thi[4] = {0.f, 0.f, 0.f, 0.f};
                const uint32_t b0_hi = *(const uint32_t*)(bp + 16 + tig * 2);
                const uint32_t b1_hi = *(const uint32_t*)(bp + 24 + tig * 2);
                mma_bf16_16816(thi, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
                acc[nt][0] = fmaf(thi[0], sc0_hi, acc[nt][0]);
                acc[nt][1] = fmaf(thi[1], sc0_hi, acc[nt][1]);
                acc[nt][2] = fmaf(thi[2], sc1_hi, acc[nt][2]);
                acc[nt][3] = fmaf(thi[3], sc1_hi, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int row0 = wm + g;
    const int row1 = wm + g + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; nt++) {
        const int t0 = n0 + nt * 8 + tig * 2;
        const int t1 = t0 + 1;
        if (row0 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row0] = acc[nt][0] * scale2;
            if (t1 < T) Y[(size_t)t1 * ldy + row0] = acc[nt][1] * scale2;
        }
        if (row1 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row1] = acc[nt][2] * scale2;
            if (t1 < T) Y[(size_t)t1 * ldy + row1] = acc[nt][3] * scale2;
        }
    }
}

// ---- High-Occupancy 8-Warp (4x2) Prefill NVFP4 GEMM (BM = 64, BN = 64, BK = 128, 1 KB LUT)!
__global__ void __launch_bounds__(256) k_nvfp4_mm_tc64_pf(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                          float scale2, int rows, int K,
                                                          const uint16_t* __restrict__ X, float* __restrict__ Y,
                                                          int ldy, int T) {
    const int n0 = blockIdx.y * 64;
    if (n0 >= T) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= rows) return;

    __shared__ uint32_t lut[256];     // 1 KB
    __shared__ uint16_t Bs[64][136];  // 17.4 KB

    const int tid = threadIdx.x;
    lut[tid] = fp4x2_to_bf16x2_raw(tid);

    const int warp = tid >> 5, lane = tid & 31;
    const int wm_id = warp & 3;
    const int wn_id = warp >> 2;
    const int g = lane >> 2, tig = lane & 3;
    const int base_lane = g << 2;
    const int sh8 = tig << 3;

    const int wm = m0 + wm_id * 16;
    const int r0 = min(wm + g, rows - 1);
    const int r1 = min(wm + g + 8, rows - 1);
    const size_t halfK = (size_t)K >> 1;
    const size_t nbK = (size_t)K >> 4;
    const uint8_t* wp0 = W + (size_t)r0 * halfK;
    const uint8_t* wp1 = W + (size_t)r1 * halfK;
    const uint8_t* sp0 = S + (size_t)r0 * nbK;
    const uint8_t* sp1 = S + (size_t)r1 * nbK;

    float acc[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < 1024; idx += 256) {
            const int n = idx >> 4;
            const int c8 = (idx & 15) * 8;
            if (n0 + n < T) *(uint4*)&Bs[n][c8] = *(const uint4*)(X + (size_t)(n0 + n) * K + k0 + c8);
            else            *(uint4*)&Bs[n][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint4 wr0 = *(const uint4*)(wp0 + (k0 >> 1) + tig * 16);
        const uint4 wr1 = *(const uint4*)(wp1 + (k0 >> 1) + tig * 16);
        const uint2 sr0 = *(const uint2*)(sp0 + (k0 >> 4));
        const uint2 sr1 = *(const uint2*)(sp1 + (k0 >> 4));

#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int slane = base_lane | sub;
            const uint32_t w0_0 = __shfl_sync(0xffffffffu, wr0.x, slane);
            const uint32_t w0_1 = __shfl_sync(0xffffffffu, wr0.y, slane);
            const uint32_t w0_2 = __shfl_sync(0xffffffffu, wr0.z, slane);
            const uint32_t w0_3 = __shfl_sync(0xffffffffu, wr0.w, slane);

            const uint32_t w1_0 = __shfl_sync(0xffffffffu, wr1.x, slane);
            const uint32_t w1_1 = __shfl_sync(0xffffffffu, wr1.y, slane);
            const uint32_t w1_2 = __shfl_sync(0xffffffffu, wr1.z, slane);
            const uint32_t w1_3 = __shfl_sync(0xffffffffu, wr1.w, slane);

            const uint32_t a0_lo = lut[(w0_0 >> sh8) & 0xFFu];
            const uint32_t a1_lo = lut[(w1_0 >> sh8) & 0xFFu];
            const uint32_t a2_lo = lut[(w0_1 >> sh8) & 0xFFu];
            const uint32_t a3_lo = lut[(w1_1 >> sh8) & 0xFFu];

            const uint32_t a0_hi = lut[(w0_2 >> sh8) & 0xFFu];
            const uint32_t a1_hi = lut[(w1_2 >> sh8) & 0xFFu];
            const uint32_t a2_hi = lut[(w0_3 >> sh8) & 0xFFu];
            const uint32_t a3_hi = lut[(w1_3 >> sh8) & 0xFFu];

            const uint32_t sb0 = (sub < 2) ? (sr0.x >> (sub * 16)) : (sr0.y >> ((sub - 2) * 16));
            const uint32_t sb1 = (sub < 2) ? (sr1.x >> (sub * 16)) : (sr1.y >> ((sub - 2) * 16));
            const float sc0_lo = e4m3_to_f32(sb0 & 0xFFu), sc0_hi = e4m3_to_f32((sb0 >> 8) & 0xFFu);
            const float sc1_lo = e4m3_to_f32(sb1 & 0xFFu), sc1_hi = e4m3_to_f32((sb1 >> 8) & 0xFFu);

#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const uint16_t* bp = &Bs[(wn_id * 4 + nt) * 8 + g][sub * 32];
                float tlo[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16_16816(tlo, a0_lo, a1_lo, a2_lo, a3_lo,
                               *(const uint32_t*)(bp + tig * 2), *(const uint32_t*)(bp + 8 + tig * 2));
                acc[nt][0] = fmaf(tlo[0], sc0_lo, acc[nt][0]);
                acc[nt][1] = fmaf(tlo[1], sc0_lo, acc[nt][1]);
                acc[nt][2] = fmaf(tlo[2], sc1_lo, acc[nt][2]);
                acc[nt][3] = fmaf(tlo[3], sc1_lo, acc[nt][3]);

                float thi[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16_16816(thi, a0_hi, a1_hi, a2_hi, a3_hi,
                               *(const uint32_t*)(bp + 16 + tig * 2), *(const uint32_t*)(bp + 24 + tig * 2));
                acc[nt][0] = fmaf(thi[0], sc0_hi, acc[nt][0]);
                acc[nt][1] = fmaf(thi[1], sc0_hi, acc[nt][1]);
                acc[nt][2] = fmaf(thi[2], sc1_hi, acc[nt][2]);
                acc[nt][3] = fmaf(thi[3], sc1_hi, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int row0 = wm + g;
    const int row1 = wm + g + 8;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        const int t0 = n0 + (wn_id * 4 + nt) * 8 + tig * 2;
        const int t1 = t0 + 1;
        if (row0 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row0] = acc[nt][0] * scale2;
            if (t1 < T) Y[(size_t)t1 * ldy + row0] = acc[nt][1] * scale2;
        }
        if (row1 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row1] = acc[nt][2] * scale2;
            if (t1 < T) Y[(size_t)t1 * ldy + row1] = acc[nt][3] * scale2;
        }
    }
}

// ---- BF16 Tensor Core GEMM for DFlash-2 BF16 conv kernel_projection [1664, 6656] & selector hidden_projection [256, 6656]!
// Reads W ONCE across all BN=16 block tokens (16x less VRAM traffic than per-token GEMV)!
// Input X is BF16[T, K], W is BF16[rows, K], Output Y is float32[T, ldy]. Grid: (ceil(rows/64), ceil(T/16)), Block: 128.
__global__ void __launch_bounds__(128) k_bf16_mm_tc16(const uint16_t* __restrict__ W, int rows, int K,
                                                      const uint16_t* __restrict__ X, float* __restrict__ Y,
                                                      int ldy, int T_fixed, const DParams* dp) {
    const int T = dp ? dp->ntok : T_fixed;
    const int n0 = blockIdx.y * 16;
    if (n0 >= T) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= rows) return;

    __shared__ uint16_t Bs[16][72];  // BK = 64 (+8 pad) -> 2.3 KB
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int wm = m0 + warp * 16;
    const int r0 = min(wm + g, rows - 1);
    const int r1 = min(wm + g + 8, rows - 1);
    const uint16_t* wp0 = W + (size_t)r0 * K;
    const uint16_t* wp1 = W + (size_t)r1 * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int k0 = 0; k0 < K; k0 += 64) {
        // 128 threads load 16 x 64 BF16 = 128 uint4 chunks (1 per thread!)
        const int n = tid >> 3;
        const int c8 = (tid & 7) * 8;
        if (n0 + n < T) {
            *(uint4*)&Bs[n][c8] = *(const uint4*)(X + (size_t)(n0 + n) * K + k0 + c8);
        } else {
            *(uint4*)&Bs[n][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Each lane reads 8 contiguous BF16 (16 bytes) for r0 and r1; 4 sub-tiles of 16
        // Wait: 4 lanes x 32 bytes = 128 bytes = 64 BF16! Use 2 uint4 loads per row per lane?
        // Simpler: loop sub = 0..3 (each 16 BF16 = 32 bytes = 8 bytes per tig -> 100% coalesced 32-byte sector per row!)
#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int ks = k0 + sub * 16;
            const uint32_t a0 = *(const uint32_t*)(wp0 + ks + tig * 2);
            const uint32_t a1 = *(const uint32_t*)(wp1 + ks + tig * 2);
            const uint32_t a2 = *(const uint32_t*)(wp0 + ks + 8 + tig * 2);
            const uint32_t a3 = *(const uint32_t*)(wp1 + ks + 8 + tig * 2);
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const uint16_t* bp = &Bs[nt * 8 + g][sub * 16];
                const uint32_t b0 = *(const uint32_t*)(bp + tig * 2);
                const uint32_t b1 = *(const uint32_t*)(bp + 8 + tig * 2);
                mma_bf16_16816(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int row0 = wm + g;
    const int row1 = wm + g + 8;
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        const int t0 = n0 + nt * 8 + tig * 2;
        const int t1 = t0 + 1;
        if (row0 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row0] = acc[nt][0];
            if (t1 < T) Y[(size_t)t1 * ldy + row0] = acc[nt][1];
        }
        if (row1 < rows) {
            if (t0 < T) Y[(size_t)t0 * ldy + row1] = acc[nt][2];
            if (t1 < T) Y[(size_t)t1 * ldy + row1] = acc[nt][3];
        }
    }
}

// ---- QK-Norm + RoPE + KV Cache Store (Muse Glimmer 1.5)
// Input qkvg[t][QKV_G_DIM]: [Q(32*128), K(2*128), V(2*128), Gate(32*128)].
// For SWA layers (is_swa=1): weightless QK-RMSNorm(1e-5), Q*=3.87, rotate_half RoPE(theta=500000), store BF16 into ring[2048].
// For Global NoPE layers (is_swa=0): weightless QK-RMSNorm(1e-5), Q*=3.87, NO RoPE, store unit-scale NVFP4 (or BF16 if kv_fp4=0).
// Grid: (NQH + NKVH, ntok) = (34, T), Block: 64 (each thread handles pair (d, d+64) for rotate_half RoPE!).
__global__ void __launch_bounds__(64) k_mg_qk_prep(
    float* __restrict__ qkvg,
    uint16_t* __restrict__ Kc_bf, uint16_t* __restrict__ Vc_bf,
    uint8_t* __restrict__ Kc_q, uint8_t* __restrict__ Kc_s,
    uint8_t* __restrict__ Vc_q, uint8_t* __restrict__ Vc_s,
    int is_swa, int kv_fp4, int pos0_fixed, const DParams* dp,
    int glb_cap = 0, int slot_fixed = 0) {
    const int t = blockIdx.y;
    if (dp && t >= dp->ntok) return;
    const int pos = (dp ? dp->pos : pos0_fixed) + t;
    const int kv_slot = dp ? dp->slot_id : slot_fixed;
    if (is_swa) {
        const size_t swa_off = (size_t)kv_slot * SWA_RING * KV_DIM;
        Kc_bf += swa_off;
        Vc_bf += swa_off;
    } else if (!kv_fp4) {
        const size_t glb_off = (size_t)kv_slot * glb_cap * KV_DIM;
        Kc_bf += glb_off;
        Vc_bf += glb_off;
    } else {
        const size_t q_off = (size_t)kv_slot * glb_cap * (KV_DIM / 2);
        const size_t s_off = (size_t)kv_slot * glb_cap * (KV_DIM / 16);
        Kc_q += q_off; Vc_q += q_off;
        Kc_s += s_off; Vc_s += s_off;
    }
    const int blk = blockIdx.x;  // 0..31 = Q heads, 32..33 = KV heads
    const int d = threadIdx.x;   // 0..63 (pair: d and d+64)
    const int lane = d & 31, warp = d >> 5;
    __shared__ float sm[2];

    float* row = qkvg + (size_t)t * QKV_G_DIM;

    if (blk < NQH) {
        float* q = row + blk * HD;
        const float x0 = q[d], x1 = q[d + 64];
        float ss = warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1]) / (float)HD + RMS_EPS) * QK_SCALE;
        float y0 = x0 * inv, y1 = x1 * inv;
        if (is_swa) {
            const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)HD);
            const float ang = (float)pos * inv_freq;
            float s, c;
            __sincosf(ang, &s, &c);
            const float r0 = y0 * c - y1 * s;
            const float r1 = y1 * c + y0 * s;
            y0 = r0; y1 = r1;
        }
        q[d] = y0;
        q[d + 64] = y1;
        return;
    }

    // KV head kh = 0 or 1
    const int kh = blk - NQH;
    const float* kp = row + Q_DIM + kh * HD;
    const float* vp = row + Q_DIM + KV_DIM + kh * HD;
    const float kx0 = kp[d], kx1 = kp[d + 64];
    float ss = warp_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1]) / (float)HD + RMS_EPS);
    float ky0 = kx0 * inv, ky1 = kx1 * inv;
    if (is_swa) {
        const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)HD);
        const float ang = (float)pos * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float r0 = ky0 * c - ky1 * s;
        const float r1 = ky1 * c + ky0 * s;
        ky0 = r0; ky1 = r1;
        const int slot = pos & SWA_MASK;
        uint16_t* kdst = Kc_bf + (size_t)slot * KV_DIM + kh * HD;
        uint16_t* vdst = Vc_bf + (size_t)slot * KV_DIM + kh * HD;
        kdst[d]      = f2bf(ky0);
        kdst[d + 64] = f2bf(ky1);
        vdst[d]      = f2bf(vp[d]);
        vdst[d + 64] = f2bf(vp[d + 64]);
        return;
    }

    // Global NoPE layer
    if (!kv_fp4) {
        uint16_t* kdst = Kc_bf + (size_t)pos * KV_DIM + kh * HD;
        uint16_t* vdst = Vc_bf + (size_t)pos * KV_DIM + kh * HD;
        kdst[d]      = f2bf(ky0);
        kdst[d + 64] = f2bf(ky1);
        vdst[d]      = f2bf(vp[d]);
        vdst[d + 64] = f2bf(vp[d + 64]);
        return;
    }

    // Unit-scale NVFP4 KV quantization (block_size = 16, FP8 E4M3FN scale, global scale = 1.0)
    __shared__ float kbuf[HD], vbuf[HD];
    kbuf[d] = ky0;      kbuf[d + 64] = ky1;
    vbuf[d] = vp[d];    vbuf[d + 64] = vp[d + 64];
    __syncthreads();

    // 64 threads = 8 groups of 8 threads (each group quantizes 16 elements -> 8 bytes + 1 scale byte, for K and V)
    const int grp = d >> 3;   // 0..7 (block of 16 dims)
    const int sub = d & 7;    // 0..7 (pair of elements 2*sub, 2*sub+1)
    auto quant16 = [&](const float* src, uint8_t* dst_q, uint8_t* dst_s) {
        const float a = src[grp * 16 + sub * 2];
        const float b = src[grp * 16 + sub * 2 + 1];
        float amax = fmaxf(fabsf(a), fabsf(b));
        // Reduce across 8 consecutive threads in same warp
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        uint8_t sb = 0u;
        float inv_s = 0.f;
        if (amax > 0.f) {
            const float sc_raw = fminf(fmaxf(amax * (1.f / 6.f), 1.f / 512.f), 448.f);
            sb = f32_to_e4m3(sc_raw);
            const float sc = e4m3_to_f32(sb);
            inv_s = sc > 0.f ? (1.f / sc) : 0.f;
        }
        if (sub == 0) dst_s[(size_t)pos * (KV_DIM / 16) + kh * 8 + grp] = sb;
        const uint32_t q0 = f32_to_fp4(a * inv_s);
        const uint32_t q1 = f32_to_fp4(b * inv_s);
        dst_q[(size_t)pos * (KV_DIM / 2) + kh * 64 + grp * 8 + sub] = (uint8_t)(q0 | (q1 << 4));
    };
    quant16(kbuf, Kc_q, Kc_s);
    quant16(vbuf, Vc_q, Vc_s);
}

// ---- Split-K Decode/Verify GQA-16 Attention (1 block handles 1 KV head = ALL 16 Q heads simultaneously!)
// Grid: (NCH, NKVH, ntok), Block: 128 (4 warps x 32 threads; 1 thread per head_dim for V, 4 warps stride across positions).
// Supports BOTH SWA-2048 BF16 ring (is_swa=1) AND Global NoPE NVFP4 or BF16 (is_swa=0)!
template <int IS_SWA, int KV_FP4>
__global__ void __launch_bounds__(128) k_mg_attn_split(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
    const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
    const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int nch, int pos0_fixed, const DParams* dp) {
    const int t = blockIdx.z;
    if (dp && t >= dp->ntok) return;
    const int pos = (dp ? dp->pos : pos0_fixed) + t;
    const int kh = blockIdx.y;   // 0 or 1
    const int ch = blockIdx.x;   // 0..nch-1

    const int p_start = IS_SWA ? max(0, pos - (SWA_WIN - 1)) : 0;
    const int p_len = pos - p_start + 1;
    const int chunk = (p_len + nch - 1) / nch;
    const int c0 = p_start + ch * chunk;
    const int c1 = min(pos + 1, c0 + chunk);

    const int tid = threadIdx.x;  // 0..127 (dim d = tid)
    const int warp = tid >> 5, lane = tid & 31;
    const size_t base_pi = (((size_t)t * NKVH + kh) * nch + ch) * GQA;

    if (c0 >= c1) {
        if (tid < GQA) { part_m[base_pi + tid] = -INFINITY; part_l[base_pi + tid] = 0.f; }
        return;
    }

    __shared__ float qs[GQA][HD];   // 16 * 128 * 4 = 8 KB
    __shared__ float sc[GQA][64];   // tile of 64 KV positions -> 4 KB
    __shared__ float ms[GQA], ls[GQA], cf[GQA];

    const float* qrow = qkvg + (size_t)t * QKV_G_DIM + kh * GQA * HD;
    for (int i = tid; i < GQA * HD; i += 128) qs[i / HD][i % HD] = qrow[i];
    if (tid < GQA) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[GQA];
#pragma unroll
    for (int h = 0; h < GQA; h++) o[h] = 0.f;

    // Process [c0, c1) in tiles of 64 positions
    for (int t0 = c0; t0 < c1; t0 += 64) {
        const int cnt = min(64, c1 - t0);
        // Warp w handles positions t0 + w + 4*i; lane handles 4 dims [4*lane .. 4*lane+3]
        for (int ii = warp; ii < cnt; ii += 4) {
            const int p = t0 + ii;
            float kf[4];
            if (IS_SWA || !KV_FP4) {
                const int slot = IS_SWA ? (p & SWA_MASK) : p;
                const uint2 pk = *(const uint2*)(Kc_bf + (size_t)slot * KV_DIM + kh * HD + lane * 4);
                kf[0] = bf2f(pk.x & 0xFFFFu); kf[1] = bf2f(pk.x >> 16);
                kf[2] = bf2f(pk.y & 0xFFFFu); kf[3] = bf2f(pk.y >> 16);
            } else {
                // NVFP4: 4 dims = 2 bytes at lane*2; block of 16 = lane >> 2
                const uint16_t pk = *(const uint16_t*)(Kc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + lane * 2);
                const float sk = e4m3_to_f32(Kc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (lane >> 2)]);
                kf[0] = fp4_to_f32((pk >>  0) & 0xFu) * sk;
                kf[1] = fp4_to_f32((pk >>  4) & 0xFu) * sk;
                kf[2] = fp4_to_f32((pk >>  8) & 0xFu) * sk;
                kf[3] = fp4_to_f32((pk >> 12) & 0xFu) * sk;
            }
#pragma unroll
            for (int h = 0; h < GQA; h++) {
                const float4 qv = *(const float4*)&qs[h][lane * 4];
                float s = kf[0]*qv.x + kf[1]*qv.y + kf[2]*qv.z + kf[3]*qv.w;
                s = warp_sum(s);
                if (lane == 0) sc[h][ii] = s * ATTN_SCALE;
            }
        }
        __syncthreads();

        // Online softmax across the 64-position tile (4 warps x 4 heads = 16 heads)
        for (int h = warp; h < GQA; h += 4) {
            float mb = -INFINITY;
            for (int ii = lane; ii < cnt; ii += 32) mb = fmaxf(mb, sc[h][ii]);
            mb = warp_max(mb);
            const float mo = ms[h];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int ii = lane; ii < cnt; ii += 32) {
                const float e = expf(sc[h][ii] - mn);
                sc[h][ii] = e;
                lb += e;
            }
            lb = warp_sum(lb);
            if (lane == 0) { ms[h] = mn; ls[h] = fmaf(ls[h], corr, lb); cf[h] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < GQA; h++) o[h] *= cf[h];
        // V accumulation: thread tid owns dim tid (0..127)
        for (int ii = 0; ii < cnt; ii++) {
            const int p = t0 + ii;
            float v;
            if (IS_SWA || !KV_FP4) {
                const int slot = IS_SWA ? (p & SWA_MASK) : p;
                v = bf2f(Vc_bf[(size_t)slot * KV_DIM + kh * HD + tid]);
            } else {
                const uint8_t by = Vc_q[(size_t)p * (KV_DIM / 2) + kh * 64 + (tid >> 1)];
                const float sv = e4m3_to_f32(Vc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (tid >> 4)]);
                v = fp4_to_f32((tid & 1) ? (by >> 4) : (by & 0xFu)) * sv;
            }
#pragma unroll
            for (int h = 0; h < GQA; h++) o[h] = fmaf(sc[h][ii], v, o[h]);
        }
        __syncthreads();
    }

    if (tid < GQA) { part_m[base_pi + tid] = ms[tid]; part_l[base_pi + tid] = ls[tid]; }
#pragma unroll
    for (int h = 0; h < GQA; h++) part_o[(base_pi + h) * HD + tid] = o[h];
}

// Combine split-K attention partials AND fuse `* sigmoid(gate)` -> BF16[ntok][Q_DIM] for o_proj!
// Grid: (NQH, ntok), Block: 128 (thread = dim 0..127).
__global__ void __launch_bounds__(128) k_mg_attn_combine_gate(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
    const float* __restrict__ qkvg, uint16_t* __restrict__ out_bf, int nch, const DParams* dp) {
    const int t = blockIdx.y;
    if (dp && t >= dp->ntok) return;
    const int hh = blockIdx.x;  // 0..31
    const int kh = hh / GQA;
    const int hloc = hh % GQA;
    const int d = threadIdx.x;

    float m = -INFINITY;
    for (int ch = 0; ch < nch; ch++) {
        const size_t pi = (((size_t)t * NKVH + kh) * nch + ch) * GQA + hloc;
        m = fmaxf(m, part_m[pi]);
    }
    float l = 0.f, o = 0.f;
    for (int ch = 0; ch < nch; ch++) {
        const size_t pi = (((size_t)t * NKVH + kh) * nch + ch) * GQA + hloc;
        const float pm = part_m[pi];
        if (pm == -INFINITY) continue;
        const float f = expf(pm - m);
        l = fmaf(part_l[pi], f, l);
        o = fmaf(part_o[pi * HD + d], f, o);
    }
    const float attn_val = (l > 0.f) ? (o / l) : 0.f;
    const float gate_val = qkvg[(size_t)t * QKV_G_DIM + Q_DIM + 2 * KV_DIM + hh * HD + d];
    out_bf[(size_t)t * Q_DIM + hh * HD + d] = f2bf(attn_val * sigmoidf_(gate_val));
}

// ---- Tensor Core Shared-KV FlashAttention (4 warps = 4 query tokens x 16 GQA heads = 64 Q-rows sharing 1 KV tile!)
// Used for BOTH:
//   - IS_SPLIT = 0 (Prefill): Grid (NKVH=2, ceil(T/4)), fuses * sigmoid(gate) -> out_bf[T, Q_DIM]
//   - IS_SPLIT = 1 (Verify n=2..16): Grid (NCH, NKVH=2, ceil(ntok/4)), writes part_m/l/o for k_mg_attn_combine_gate!
// Cuts 128K KV reads by 4x AND executes QK^T and P*V on BF16 Tensor Cores (mma_bf16_16816) with only 8.8 KB smem!
template <int IS_SWA, int KV_FP4, int IS_SPLIT>
__global__ void __launch_bounds__(128) k_mg_attn_tc(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
    const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
    const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    uint16_t* __restrict__ out_bf,
    int nch, int pos0_fixed, int T_fixed, const DParams* dp,
    int glb_cap = 0, int slot_fixed = 0) {

    const int T = dp ? dp->ntok : T_fixed;
    const int pos0 = dp ? dp->pos : pos0_fixed;
    const int kv_slot = dp ? dp->slot_id : slot_fixed;
    if (IS_SWA) {
        const size_t swa_off = (size_t)kv_slot * SWA_RING * KV_DIM;
        Kc_bf += swa_off;
        Vc_bf += swa_off;
    } else if (!KV_FP4) {
        const size_t glb_off = (size_t)kv_slot * glb_cap * KV_DIM;
        Kc_bf += glb_off;
        Vc_bf += glb_off;
    } else {
        const size_t q_off = (size_t)kv_slot * glb_cap * (KV_DIM / 2);
        const size_t s_off = (size_t)kv_slot * glb_cap * (KV_DIM / 16);
        Kc_q += q_off; Vc_q += q_off;
        Kc_s += s_off; Vc_s += s_off;
    }
    const int ch = IS_SPLIT ? blockIdx.x : 0;
    const int kh = IS_SPLIT ? blockIdx.y : blockIdx.x;
    const int t_base = (IS_SPLIT ? blockIdx.z : blockIdx.y) * 4;
    if (t_base >= T) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t = t_base + warp;
    const bool t_valid = (t < T);
    const int t_clamped = min(t, T - 1);
    const int pos = pos0 + t_clamped;

    // Shared KV range across the 4 query tokens in this block (t_base .. t_last)
    const int t_last = min(t_base + 3, T - 1);
    const int p_min = IS_SWA ? max(0, (pos0 + t_base) - (SWA_WIN - 1)) : 0;
    const int p_max = pos0 + t_last + 1;  // exclusive
    int c0 = p_min, c1 = p_max;
    if (IS_SPLIT) {
        const int plen = p_max - p_min;
        const int chunk = (plen + nch - 1) / nch;
        c0 = p_min + ch * chunk;
        c1 = min(p_max, c0 + chunk);
        if (c0 >= c1) {
            if (t_valid && lane < GQA) {
                const size_t pi = (((size_t)t * NKVH + kh) * nch + ch) * GQA + lane;
                part_m[pi] = -INFINITY;
                part_l[pi] = 0.f;
            }
            return;
        }
    }

    // Per-warp causal bounds for query token `t`
    const int my_p_start = IS_SWA ? max(0, pos - (SWA_WIN - 1)) : 0;
    const int my_p_end = pos + 1;

    // Load warp's Q[16, 128] * ATTN_SCALE directly into MMA A-matrix registers qr[8][4]!
    uint32_t qr[8][4];
    const float* qrow = qkvg + (size_t)t_clamped * QKV_G_DIM + kh * GQA * HD;
    const float* q0p = qrow + g * HD;
    const float* q1p = qrow + (g + 8) * HD;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        const int d0 = kt * 16 + tig * 2;
        qr[kt][0] = pack_bf16x2(q0p[d0] * ATTN_SCALE,     q0p[d0 + 1] * ATTN_SCALE);
        qr[kt][1] = pack_bf16x2(q1p[d0] * ATTN_SCALE,     q1p[d0 + 1] * ATTN_SCALE);
        qr[kt][2] = pack_bf16x2(q0p[d0 + 8] * ATTN_SCALE, q0p[d0 + 9] * ATTN_SCALE);
        qr[kt][3] = pack_bf16x2(q1p[d0 + 8] * ATTN_SCALE, q1p[d0 + 9] * ATTN_SCALE);
    }

    // Shared memory reused sequentially for Ks[32][136] (8704 B) then Vs_T[128][34] (8704 B)!
    __shared__ uint16_t smem[128 * 34];
    auto Ks = [&](int ii, int d) -> uint16_t& { return smem[ii * 136 + d]; };
    auto Vs = [&](int d, int ii) -> uint16_t& { return smem[d * 34 + ii]; };

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; dt++)
#pragma unroll
        for (int q = 0; q < 4; q++) o[dt][q] = 0.f;

    for (int k0 = c0; k0 < c1; k0 += 32) {
        const int cnt = min(32, c1 - k0);

        // 1. 1-SHOT PARALLEL VECTORIZED uint4 LOAD of K[k0..k0+cnt-1][128] -> Ks[32][136]!
        // 128 threads = 32 positions x 4 segments (each segment = 32 dims = 16 bytes NVFP4 or 64 bytes BF16!)
        {
            const int ii = tid >> 2;          // 0..31 (KV position within tile)
            const int seg = tid & 3;          // 0..3  (32 dims = [seg*32 .. seg*32+31])
            uint16_t* kdst = &Ks(ii, seg * 32);
            if (ii < cnt) {
                const int p = k0 + ii;
                if (IS_SWA || !KV_FP4) {
                    const int slot = IS_SWA ? (p & SWA_MASK) : p;
                    const uint16_t* ksrc = Kc_bf + (size_t)slot * KV_DIM + kh * HD + seg * 32;
                    ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0];
                    ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                    ((uint4*)kdst)[2] = ((const uint4*)ksrc)[2];
                    ((uint4*)kdst)[3] = ((const uint4*)ksrc)[3];
                } else {
                    // ONE 16-byte uint4 load = 32 FP4 weights + ONE 2-byte load = 2 FP8 scales!
                    const uint4 pk = *(const uint4*)(Kc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + seg * 16);
                    const uint16_t sp = *(const uint16_t*)(Kc_s + (size_t)p * (KV_DIM / 16) + kh * 8 + seg * 2);
                    const float s0 = e4m3_to_f32(sp & 0xFFu);
                    const float s1 = e4m3_to_f32(sp >> 8);
                    const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                    for (int w = 0; w < 4; w++) {
                        const float sc = (w < 2) ? s0 : s1;
                        const uint32_t v = ws[w];
                        *(uint32_t*)(kdst + w * 8 + 0) = fp4x2_to_bf16x2((v >>  0) & 0xFFu, sc);
                        *(uint32_t*)(kdst + w * 8 + 2) = fp4x2_to_bf16x2((v >>  8) & 0xFFu, sc);
                        *(uint32_t*)(kdst + w * 8 + 4) = fp4x2_to_bf16x2((v >> 16) & 0xFFu, sc);
                        *(uint32_t*)(kdst + w * 8 + 6) = fp4x2_to_bf16x2((v >> 24) & 0xFFu, sc);
                    }
                }
            } else {
                ((uint4*)kdst)[0] = make_uint4(0u, 0u, 0u, 0u);
                ((uint4*)kdst)[1] = make_uint4(0u, 0u, 0u, 0u);
                ((uint4*)kdst)[2] = make_uint4(0u, 0u, 0u, 0u);
                ((uint4*)kdst)[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. QK^T via BF16 Tensor Cores: S[16, 32] = Q[16, 128] @ Ks[32, 128]^T
        float s[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            const int d0 = kt * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const uint16_t* kp = &Ks(nt * 8 + g, d0);
                const uint32_t b0 = *(const uint32_t*)(kp);
                const uint32_t b1 = *(const uint32_t*)(kp + 8);
                mma_bf16_16816(s[nt], qr[kt][0], qr[kt][1], qr[kt][2], qr[kt][3], b0, b1);
            }
        }

        // Apply per-warp causal & SWA masks + 4-lane warp online softmax (ZERO __syncthreads!)
        float mb0 = -INFINITY, mb1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int p0 = k0 + nt * 8 + tig * 2;
            const int p1 = p0 + 1;
            const bool v0 = (p0 >= my_p_start && p0 < my_p_end && p0 < c1);
            const bool v1 = (p1 >= my_p_start && p1 < my_p_end && p1 < c1);
            if (!v0) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
            if (!v1) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0 = fmaxf(m0, mb0);
        const float mn1 = fmaxf(m1, mb1);
        const float corr0 = (m0 == -INFINITY) ? 0.f : expf(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.f : expf(m1 - mn1);
        if (corr0 != 1.f || corr1 != 1.f) {
#pragma unroll
            for (int dt = 0; dt < 16; dt++) {
                o[dt][0] *= corr0; o[dt][1] *= corr0;
                o[dt][2] *= corr1; o[dt][3] *= corr1;
            }
        }

        float lb0 = 0.f, lb1 = 0.f;
        uint32_t pa[2][4];  // P[16, 32] already in exact MMA Matrix-A layout!
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const float e0 = (s[nt][0] == -INFINITY) ? 0.f : expf(s[nt][0] - mn0);
            const float e1 = (s[nt][1] == -INFINITY) ? 0.f : expf(s[nt][1] - mn0);
            const float e2 = (s[nt][2] == -INFINITY) ? 0.f : expf(s[nt][2] - mn1);
            const float e3 = (s[nt][3] == -INFINITY) ? 0.f : expf(s[nt][3] - mn1);
            lb0 += e0 + e1;
            lb1 += e2 + e3;
            const int half = nt >> 1;
            const int odd  = nt & 1;
            pa[half][odd * 2 + 0] = pack_bf16x2(e0, e1);
            pa[half][odd * 2 + 1] = pack_bf16x2(e2, e3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        m0 = mn0; l0 = fmaf(l0, corr0, lb0);
        m1 = mn1; l1 = fmaf(l1, corr1, lb1);

        __syncthreads();  // done reading Ks before overwriting smem with Vs!

        // 3. 1-SHOT PARALLEL VECTORIZED uint4 LOAD of V[k0..k0+cnt-1][128] -> transposed Vs[128][34]!
        {
            const int ii = tid >> 2;
            const int seg = tid & 3;
            const int d0 = seg * 32;
            if (ii < cnt) {
                const int p = k0 + ii;
                if (IS_SWA || !KV_FP4) {
                    const int slot = IS_SWA ? (p & SWA_MASK) : p;
                    const uint16_t* vsrc = Vc_bf + (size_t)slot * KV_DIM + kh * HD + d0;
                    const uint4 a = ((const uint4*)vsrc)[0], b = ((const uint4*)vsrc)[1];
                    const uint4 c = ((const uint4*)vsrc)[2], d = ((const uint4*)vsrc)[3];
                    const uint32_t u[16] = {a.x,a.y,a.z,a.w, b.x,b.y,b.z,b.w, c.x,c.y,c.z,c.w, d.x,d.y,d.z,d.w};
#pragma unroll
                    for (int k = 0; k < 16; k++) {
                        Vs(d0 + k * 2 + 0, ii) = (uint16_t)(u[k] & 0xFFFFu);
                        Vs(d0 + k * 2 + 1, ii) = (uint16_t)(u[k] >> 16);
                    }
                } else {
                    const uint4 pk = *(const uint4*)(Vc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + seg * 16);
                    const uint16_t sp = *(const uint16_t*)(Vc_s + (size_t)p * (KV_DIM / 16) + kh * 8 + seg * 2);
                    const float s0 = e4m3_to_f32(sp & 0xFFu);
                    const float s1 = e4m3_to_f32(sp >> 8);
                    const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                    for (int w = 0; w < 4; w++) {
                        const float sc = (w < 2) ? s0 : s1;
                        const uint32_t v = ws[w];
#pragma unroll
                        for (int b = 0; b < 4; b++) {
                            const uint32_t by = (v >> (8 * b)) & 0xFFu;
                            Vs(d0 + w * 8 + b * 2 + 0, ii) = f2bf(fp4_to_f32(by & 0xFu) * sc);
                            Vs(d0 + w * 8 + b * 2 + 1, ii) = f2bf(fp4_to_f32(by >> 4) * sc);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < 32; k++) Vs(d0 + k, ii) = 0u;
            }
        }
        __syncthreads();

        // 4. P * V via BF16 Tensor Cores: O[16, 128] += P[16, 32] @ V[32, 128]
#pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            const uint16_t* vp = &Vs(dt * 8 + g, 0);
            mma_bf16_16816(o[dt], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                           *(const uint32_t*)(vp + tig * 2), *(const uint32_t*)(vp + 8 + tig * 2));
            mma_bf16_16816(o[dt], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                           *(const uint32_t*)(vp + 16 + tig * 2), *(const uint32_t*)(vp + 24 + tig * 2));
        }
        __syncthreads();  // done reading Vs before next Ks!
    }

    if (!t_valid) return;

    if (IS_SPLIT) {
        const size_t base_pi = (((size_t)t * NKVH + kh) * nch + ch) * GQA;
        if (tig == 0) {
            part_m[base_pi + g]     = m0; part_l[base_pi + g]     = l0;
            part_m[base_pi + g + 8] = m1; part_l[base_pi + g + 8] = l1;
        }
#pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            const int d0 = dt * 8 + tig * 2;
            part_o[(base_pi + g) * HD + d0]         = o[dt][0];
            part_o[(base_pi + g) * HD + d0 + 1]     = o[dt][1];
            part_o[(base_pi + g + 8) * HD + d0]     = o[dt][2];
            part_o[(base_pi + g + 8) * HD + d0 + 1] = o[dt][3];
        }
    } else {
        const float inv_l0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
        const float inv_l1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
        const float* grow = qkvg + (size_t)t * QKV_G_DIM + Q_DIM + 2 * KV_DIM + kh * GQA * HD;
        uint16_t* orow = out_bf + (size_t)t * Q_DIM + kh * GQA * HD;
#pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            const int d0 = dt * 8 + tig * 2;
            const int idx0 = g * HD + d0;
            const int idx1 = (g + 8) * HD + d0;
            orow[idx0]     = f2bf(o[dt][0] * inv_l0 * sigmoidf_(grow[idx0]));
            orow[idx0 + 1] = f2bf(o[dt][1] * inv_l0 * sigmoidf_(grow[idx0 + 1]));
            orow[idx1]     = f2bf(o[dt][2] * inv_l1 * sigmoidf_(grow[idx1]));
            orow[idx1 + 1] = f2bf(o[dt][3] * inv_l1 * sigmoidf_(grow[idx1 + 1]));
        }
    }
}

// ---- Batched Prefill Flash-Attention (fallback scalar reference)
// Fuses `* sigmoid(gate)` directly into BF16[T, Q_DIM] output!
// Grid: (NKVH, T), Block: 128. Fast tiled Flash-Attention with zero extra workspace VRAM!
template <int IS_SWA, int KV_FP4>
__global__ void __launch_bounds__(128) k_mg_pf_attn(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
    const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
    const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
    uint16_t* __restrict__ out_bf, int pos0, int T) {
    const int t = blockIdx.y;
    if (t >= T) return;
    const int kh = blockIdx.x;
    const int pos = pos0 + t;
    const int p_start = IS_SWA ? max(0, pos - (SWA_WIN - 1)) : 0;
    const int p_end = pos + 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[GQA][HD];
    __shared__ float sc[GQA][64];
    __shared__ float ms[GQA], ls[GQA], cf[GQA];

    const float* qrow = qkvg + (size_t)t * QKV_G_DIM + kh * GQA * HD;
    for (int i = tid; i < GQA * HD; i += 128) qs[i / HD][i % HD] = qrow[i];
    if (tid < GQA) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[GQA];
#pragma unroll
    for (int h = 0; h < GQA; h++) o[h] = 0.f;

    for (int t0 = p_start; t0 < p_end; t0 += 64) {
        const int cnt = min(64, p_end - t0);
        for (int ii = warp; ii < cnt; ii += 4) {
            const int p = t0 + ii;
            float kf[4];
            if (IS_SWA || !KV_FP4) {
                const int slot = IS_SWA ? (p & SWA_MASK) : p;
                const uint2 pk = *(const uint2*)(Kc_bf + (size_t)slot * KV_DIM + kh * HD + lane * 4);
                kf[0] = bf2f(pk.x & 0xFFFFu); kf[1] = bf2f(pk.x >> 16);
                kf[2] = bf2f(pk.y & 0xFFFFu); kf[3] = bf2f(pk.y >> 16);
            } else {
                const uint16_t pk = *(const uint16_t*)(Kc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + lane * 2);
                const float sk = e4m3_to_f32(Kc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (lane >> 2)]);
                kf[0] = fp4_to_f32((pk >>  0) & 0xFu) * sk;
                kf[1] = fp4_to_f32((pk >>  4) & 0xFu) * sk;
                kf[2] = fp4_to_f32((pk >>  8) & 0xFu) * sk;
                kf[3] = fp4_to_f32((pk >> 12) & 0xFu) * sk;
            }
#pragma unroll
            for (int h = 0; h < GQA; h++) {
                const float4 qv = *(const float4*)&qs[h][lane * 4];
                float s = kf[0]*qv.x + kf[1]*qv.y + kf[2]*qv.z + kf[3]*qv.w;
                s = warp_sum(s);
                if (lane == 0) sc[h][ii] = s * ATTN_SCALE;
            }
        }
        __syncthreads();

        for (int h = warp; h < GQA; h += 4) {
            float mb = -INFINITY;
            for (int ii = lane; ii < cnt; ii += 32) mb = fmaxf(mb, sc[h][ii]);
            mb = warp_max(mb);
            const float mo = ms[h];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int ii = lane; ii < cnt; ii += 32) { const float e = expf(sc[h][ii] - mn); sc[h][ii] = e; lb += e; }
            lb = warp_sum(lb);
            if (lane == 0) { ms[h] = mn; ls[h] = fmaf(ls[h], corr, lb); cf[h] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < GQA; h++) o[h] *= cf[h];
        for (int ii = 0; ii < cnt; ii++) {
            const int p = t0 + ii;
            float v;
            if (IS_SWA || !KV_FP4) {
                const int slot = IS_SWA ? (p & SWA_MASK) : p;
                v = bf2f(Vc_bf[(size_t)slot * KV_DIM + kh * HD + tid]);
            } else {
                const uint8_t by = Vc_q[(size_t)p * (KV_DIM / 2) + kh * 64 + (tid >> 1)];
                const float sv = e4m3_to_f32(Vc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (tid >> 4)]);
                v = fp4_to_f32((tid & 1) ? (by >> 4) : (by & 0xFu)) * sv;
            }
#pragma unroll
            for (int h = 0; h < GQA; h++) o[h] = fmaf(sc[h][ii], v, o[h]);
        }
        __syncthreads();
    }

    const float* grow = qkvg + (size_t)t * QKV_G_DIM + Q_DIM + 2 * KV_DIM + kh * GQA * HD;
    uint16_t* orow = out_bf + (size_t)t * Q_DIM + kh * GQA * HD;
#pragma unroll
    for (int h = 0; h < GQA; h++) {
        const float val = (ls[h] > 0.f) ? (o[h] / ls[h]) : 0.f;
        orow[h * HD + tid] = f2bf(val * sigmoidf_(grow[h * HD + tid]));
    }
}

// ---- Heterogeneous Continuous-Batching QK-Norm + RoPE + Per-Slot KV Store
// Grid: (NQH + NKVH, B), Block: 64. Each batch item `b` has independent slot_id = bp->slots[b] and pos = bp->positions[b].
__global__ void __launch_bounds__(64) k_mg_qk_prep_batch(
    float* __restrict__ qkvg,
    uint16_t* __restrict__ Kc_bf, uint16_t* __restrict__ Vc_bf,
    uint8_t* __restrict__ Kc_q, uint8_t* __restrict__ Kc_s,
    uint8_t* __restrict__ Vc_q, uint8_t* __restrict__ Vc_s,
    int is_swa, int kv_fp4, int glb_cap, const BParams* bp) {
    const int b = blockIdx.y;
    if (b >= bp->B) return;
    const int pos = bp->positions[b];
    const int kv_slot = bp->slots[b];
    const int blk = blockIdx.x;  // 0..31 = Q heads, 32..33 = KV heads
    const int d = threadIdx.x;   // 0..63 (pair: d and d+64)
    const int lane = d & 31, warp = d >> 5;
    __shared__ float sm[2];

    float* row = qkvg + (size_t)b * QKV_G_DIM;

    if (blk < NQH) {
        float* q = row + blk * HD;
        const float x0 = q[d], x1 = q[d + 64];
        float ss = warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1]) / (float)HD + RMS_EPS) * QK_SCALE;
        float y0 = x0 * inv, y1 = x1 * inv;
        if (is_swa) {
            const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)HD);
            const float ang = (float)pos * inv_freq;
            float s, c;
            __sincosf(ang, &s, &c);
            const float r0 = y0 * c - y1 * s;
            const float r1 = y1 * c + y0 * s;
            y0 = r0; y1 = r1;
        }
        q[d] = y0;
        q[d + 64] = y1;
        return;
    }

    const int kh = blk - NQH;
    const float* kp = row + Q_DIM + kh * HD;
    const float* vp = row + Q_DIM + KV_DIM + kh * HD;
    const float kx0 = kp[d], kx1 = kp[d + 64];
    float ss = warp_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1]) / (float)HD + RMS_EPS);
    float ky0 = kx0 * inv, ky1 = kx1 * inv;
    if (is_swa) {
        const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)HD);
        const float ang = (float)pos * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float r0 = ky0 * c - ky1 * s;
        const float r1 = ky1 * c + ky0 * s;
        ky0 = r0; ky1 = r1;
        const size_t swa_off = (size_t)kv_slot * SWA_RING * KV_DIM;
        const int rpos = pos & SWA_MASK;
        uint16_t* kdst = Kc_bf + swa_off + (size_t)rpos * KV_DIM + kh * HD;
        uint16_t* vdst = Vc_bf + swa_off + (size_t)rpos * KV_DIM + kh * HD;
        kdst[d]      = f2bf(ky0);
        kdst[d + 64] = f2bf(ky1);
        vdst[d]      = f2bf(vp[d]);
        vdst[d + 64] = f2bf(vp[d + 64]);
        return;
    }

    if (!kv_fp4) {
        const size_t glb_off = (size_t)kv_slot * glb_cap * KV_DIM;
        uint16_t* kdst = Kc_bf + glb_off + (size_t)pos * KV_DIM + kh * HD;
        uint16_t* vdst = Vc_bf + glb_off + (size_t)pos * KV_DIM + kh * HD;
        kdst[d]      = f2bf(ky0);
        kdst[d + 64] = f2bf(ky1);
        vdst[d]      = f2bf(vp[d]);
        vdst[d + 64] = f2bf(vp[d + 64]);
        return;
    }

    const size_t q_off = (size_t)kv_slot * glb_cap * (KV_DIM / 2);
    const size_t s_off = (size_t)kv_slot * glb_cap * (KV_DIM / 16);
    __shared__ float kbuf[HD], vbuf[HD];
    kbuf[d] = ky0;      kbuf[d + 64] = ky1;
    vbuf[d] = vp[d];    vbuf[d + 64] = vp[d + 64];
    __syncthreads();

    const int grp = d >> 3;
    const int sub = d & 7;
    auto quant16 = [&](const float* src, uint8_t* dst_q, uint8_t* dst_s) {
        const float a = src[grp * 16 + sub * 2];
        const float bval = src[grp * 16 + sub * 2 + 1];
        float amax = fmaxf(fabsf(a), fabsf(bval));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        uint8_t sb = 0u;
        float inv_s = 0.f;
        if (amax > 0.f) {
            const float sc_raw = fminf(fmaxf(amax * (1.f / 6.f), 1.f / 512.f), 448.f);
            sb = f32_to_e4m3(sc_raw);
            const float sc = e4m3_to_f32(sb);
            inv_s = sc > 0.f ? (1.f / sc) : 0.f;
        }
        if (sub == 0) dst_s[(size_t)pos * (KV_DIM / 16) + kh * 8 + grp] = sb;
        const uint32_t q0 = f32_to_fp4(a * inv_s);
        const uint32_t q1 = f32_to_fp4(bval * inv_s);
        dst_q[(size_t)pos * (KV_DIM / 2) + kh * 64 + grp * 8 + sub] = (uint8_t)(q0 | (q1 << 4));
    };
    quant16(kbuf, Kc_q + q_off, Kc_s + s_off);
    quant16(vbuf, Vc_q + q_off, Vc_s + s_off);
}

// ---- Heterogeneous Continuous-Batching Tensor Core Split-K FlashAttention
// Grid: (nch, NKVH=2, B), Block: 128 (4 warps cooperate over the KV range of batch item `b`'s slot!).
// Each warp processes independent 32-position KV tiles with BF16 Tensor Cores (mma_bf16_16816),
// then merges the 4 warp accumulators in a shared-memory union (34 KB total) into part_m/part_l/part_o.
template <int IS_SWA, int KV_FP4>
__global__ void __launch_bounds__(128) k_mg_attn_batch_tc(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
    const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
    const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int nch, int glb_cap, const BParams* bp) {

    const int ch = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    if (b >= bp->B) return;

    const int pos = bp->positions[b];
    const int kv_slot = bp->slots[b];
    const int p_min = IS_SWA ? max(0, pos - (SWA_WIN - 1)) : 0;
    const int p_max = pos + 1;
    const int plen  = p_max - p_min;
    const int chunk = (plen + nch - 1) / nch;
    const int c0 = p_min + ch * chunk;
    const int c1 = min(p_max, c0 + chunk);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const size_t base_pi = (((size_t)b * NKVH + kh) * nch + ch) * GQA;

    if (c0 >= c1) {
        if (tid < GQA) { part_m[base_pi + tid] = -INFINITY; part_l[base_pi + tid] = 0.f; }
        return;
    }

    if (IS_SWA) {
        const size_t swa_off = (size_t)kv_slot * SWA_RING * KV_DIM;
        Kc_bf += swa_off;
        Vc_bf += swa_off;
    } else if (!KV_FP4) {
        const size_t glb_off = (size_t)kv_slot * glb_cap * KV_DIM;
        Kc_bf += glb_off;
        Vc_bf += glb_off;
    } else {
        const size_t q_off = (size_t)kv_slot * glb_cap * (KV_DIM / 2);
        const size_t s_off = (size_t)kv_slot * glb_cap * (KV_DIM / 16);
        Kc_q += q_off; Vc_q += q_off;
        Kc_s += s_off; Vc_s += s_off;
    }

    // Load Q[16, 128] * ATTN_SCALE into warp MMA A-matrix registers
    uint32_t qr[8][4];
    const float* qrow = qkvg + (size_t)b * QKV_G_DIM + kh * GQA * HD;
    const float* q0p = qrow + g * HD;
    const float* q1p = qrow + (g + 8) * HD;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        const int d0 = kt * 16 + tig * 2;
        qr[kt][0] = pack_bf16x2(q0p[d0] * ATTN_SCALE,     q0p[d0 + 1] * ATTN_SCALE);
        qr[kt][1] = pack_bf16x2(q1p[d0] * ATTN_SCALE,     q1p[d0 + 1] * ATTN_SCALE);
        qr[kt][2] = pack_bf16x2(q0p[d0 + 8] * ATTN_SCALE, q0p[d0 + 9] * ATTN_SCALE);
        qr[kt][3] = pack_bf16x2(q1p[d0 + 8] * ATTN_SCALE, q1p[d0 + 9] * ATTN_SCALE);
    }

    union SmemUnion {
        uint16_t kv[4][128 * 34];  // 4 * 8704 = 34,816 B
        struct {
            float o[4][GQA][HD];   // 32,768 B
            float m[4][GQA];       // 256 B
            float l[4][GQA];       // 256 B
        } mrg;
    };
    __shared__ SmemUnion su;
    uint16_t* wsm = su.kv[warp];
    auto Ks = [&](int ii, int d) -> uint16_t& { return wsm[ii * 136 + d]; };
    auto Vs = [&](int d, int ii) -> uint16_t& { return wsm[d * 34 + ii]; };

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; dt++)
#pragma unroll
        for (int q = 0; q < 4; q++) o[dt][q] = 0.f;

    // Each warp strides by 128 KV positions in tiles of 32 (zero cross-warp sync inside loop!)
    for (int k0 = c0 + warp * 32; k0 < c1; k0 += 128) {
        const int cnt = min(32, c1 - k0);

        // 1. Coalesced warp load of K[k0..k0+cnt-1][128] -> Ks[32][136]
        for (int ii = 0; ii < cnt; ii++) {
            const int p = k0 + ii;
            uint16_t* kdst = &Ks(ii, lane * 4);
            if (IS_SWA || !KV_FP4) {
                const int rpos = IS_SWA ? (p & SWA_MASK) : p;
                *(uint2*)kdst = *(const uint2*)(Kc_bf + (size_t)rpos * KV_DIM + kh * HD + lane * 4);
            } else {
                const uint16_t pk = *(const uint16_t*)(Kc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + lane * 2);
                const float sc = e4m3_to_f32(Kc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (lane >> 2)]);
                *(uint32_t*)(kdst + 0) = fp4x2_to_bf16x2(pk & 0xFFu, sc);
                *(uint32_t*)(kdst + 2) = fp4x2_to_bf16x2(pk >> 8, sc);
            }
        }
        for (int ii = cnt; ii < 32; ii++) {
            *(uint2*)&Ks(ii, lane * 4) = make_uint2(0u, 0u);
        }
        __syncwarp();

        // 2. QK^T via BF16 Tensor Cores
        float s[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            const int d0 = kt * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const uint16_t* kp = &Ks(nt * 8 + g, d0);
                mma_bf16_16816(s[nt], qr[kt][0], qr[kt][1], qr[kt][2], qr[kt][3],
                               *(const uint32_t*)(kp), *(const uint32_t*)(kp + 8));
            }
        }

        // Warp online softmax
        float mb0 = -INFINITY, mb1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int p0 = k0 + nt * 8 + tig * 2;
            const int p1 = p0 + 1;
            if (p0 >= c1) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
            if (p1 >= c1) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0 = fmaxf(m0, mb0);
        const float mn1 = fmaxf(m1, mb1);
        const float corr0 = (m0 == -INFINITY) ? 0.f : expf(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.f : expf(m1 - mn1);
        if (corr0 != 1.f || corr1 != 1.f) {
#pragma unroll
            for (int dt = 0; dt < 16; dt++) {
                o[dt][0] *= corr0; o[dt][1] *= corr0;
                o[dt][2] *= corr1; o[dt][3] *= corr1;
            }
        }

        float lb0 = 0.f, lb1 = 0.f;
        uint32_t pa[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const float e0 = (s[nt][0] == -INFINITY) ? 0.f : expf(s[nt][0] - mn0);
            const float e1 = (s[nt][1] == -INFINITY) ? 0.f : expf(s[nt][1] - mn0);
            const float e2 = (s[nt][2] == -INFINITY) ? 0.f : expf(s[nt][2] - mn1);
            const float e3 = (s[nt][3] == -INFINITY) ? 0.f : expf(s[nt][3] - mn1);
            lb0 += e0 + e1;
            lb1 += e2 + e3;
            const int hf = nt >> 1;
            const int od = nt & 1;
            pa[hf][od * 2 + 0] = pack_bf16x2(e0, e1);
            pa[hf][od * 2 + 1] = pack_bf16x2(e2, e3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        m0 = mn0; l0 = fmaf(l0, corr0, lb0);
        m1 = mn1; l1 = fmaf(l1, corr1, lb1);

        __syncwarp();

        // 3. Coalesced warp load of V[k0..k0+cnt-1][128] -> transposed Vs[128][34]
        for (int ii = 0; ii < cnt; ii++) {
            const int p = k0 + ii;
            const int d0 = lane * 4;
            if (IS_SWA || !KV_FP4) {
                const int rpos = IS_SWA ? (p & SWA_MASK) : p;
                const uint2 pv = *(const uint2*)(Vc_bf + (size_t)rpos * KV_DIM + kh * HD + d0);
                Vs(d0 + 0, ii) = (uint16_t)(pv.x & 0xFFFFu);
                Vs(d0 + 1, ii) = (uint16_t)(pv.x >> 16);
                Vs(d0 + 2, ii) = (uint16_t)(pv.y & 0xFFFFu);
                Vs(d0 + 3, ii) = (uint16_t)(pv.y >> 16);
            } else {
                const uint16_t pv = *(const uint16_t*)(Vc_q + (size_t)p * (KV_DIM / 2) + kh * 64 + lane * 2);
                const float sc = e4m3_to_f32(Vc_s[(size_t)p * (KV_DIM / 16) + kh * 8 + (lane >> 2)]);
                Vs(d0 + 0, ii) = f2bf(fp4_to_f32((pv >>  0) & 0xFu) * sc);
                Vs(d0 + 1, ii) = f2bf(fp4_to_f32((pv >>  4) & 0xFu) * sc);
                Vs(d0 + 2, ii) = f2bf(fp4_to_f32((pv >>  8) & 0xFu) * sc);
                Vs(d0 + 3, ii) = f2bf(fp4_to_f32((pv >> 12) & 0xFu) * sc);
            }
        }
        for (int ii = cnt; ii < 32; ii++) {
            const int d0 = lane * 4;
            Vs(d0 + 0, ii) = 0u; Vs(d0 + 1, ii) = 0u;
            Vs(d0 + 2, ii) = 0u; Vs(d0 + 3, ii) = 0u;
        }
        __syncwarp();

        // 4. P * V via BF16 Tensor Cores
#pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            const uint16_t* vp = &Vs(dt * 8 + g, 0);
            mma_bf16_16816(o[dt], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                           *(const uint32_t*)(vp + tig * 2), *(const uint32_t*)(vp + 8 + tig * 2));
            mma_bf16_16816(o[dt], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                           *(const uint32_t*)(vp + 16 + tig * 2), *(const uint32_t*)(vp + 24 + tig * 2));
        }
        __syncwarp();
    }

    // Merge 4 warps' online-softmax accumulators in shared memory union
    __syncthreads();
    if (tig == 0) {
        su.mrg.m[warp][g]     = m0; su.mrg.l[warp][g]     = l0;
        su.mrg.m[warp][g + 8] = m1; su.mrg.l[warp][g + 8] = l1;
    }
#pragma unroll
    for (int dt = 0; dt < 16; dt++) {
        const int d0 = dt * 8 + tig * 2;
        su.mrg.o[warp][g][d0]         = o[dt][0];
        su.mrg.o[warp][g][d0 + 1]     = o[dt][1];
        su.mrg.o[warp][g + 8][d0]     = o[dt][2];
        su.mrg.o[warp][g + 8][d0 + 1] = o[dt][3];
    }
    __syncthreads();

    // Thread `tid` handles dim `tid` (0..127) across all 16 GQA heads
#pragma unroll
    for (int h = 0; h < GQA; h++) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; w++) mg = fmaxf(mg, su.mrg.m[w][h]);
        float lg = 0.f, og = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const float mw = su.mrg.m[w][h];
            if (mw == -INFINITY) continue;
            const float f = expf(mw - mg);
            lg = fmaf(su.mrg.l[w][h], f, lg);
            og = fmaf(su.mrg.o[w][h][tid], f, og);
        }
        if (tid == 0) {
            part_m[base_pi + h] = mg;
            part_l[base_pi + h] = lg;
        }
        part_o[(base_pi + h) * HD + tid] = og;
    }
}

// ---- Final Logit Transform (output_multiplier + tanh softcap 20.0) + Argmax
// Transforms logits[t][0..VOCAB-1] in-place AND writes greedy argmax[t]. Grid: ntok, Block: 1024.
__global__ void __launch_bounds__(1024) k_mg_logit_softcap_argmax(float* __restrict__ logits, int* __restrict__ amax,
                                                                  int apply_softcap, int T_fixed, const DParams* dp) {
    const int t = blockIdx.x;
    const int T = dp ? dp->ntok : T_fixed;
    if (t >= T) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* row = logits + (size_t)t * VOCAB;
    float bv = -INFINITY;
    int bi = 0;
    const float inv_cap = OUT_MULT / LOGIT_CAP;
    for (int i = tid; i < VOCAB; i += 1024) {
        float v = row[i];
        if (apply_softcap) {
            v = LOGIT_CAP * tanhf(v * inv_cap);
            row[i] = v;
        }
        if (v > bv) { bv = v; bi = i; }
    }
    // Warp reduce
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane]; bi = si[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0 && amax) amax[t] = bi;
    }
}

// ============================================================================
// DFlash-2 Speculative Drafter Kernels (5 layers, W4A16 NVFP4, SWA-2048)
// ============================================================================

// 1. DFlash-2 KV Injection Prep: reads fused [K(1024), V(1024)] (stride = 2*DF_KV_DIM) -> k_norm + RoPE -> 2048-slot BF16 ring
// Grid: (DF_NKVH, ntok), Block: 64.
__global__ void __launch_bounds__(64) k_df_inject_kv(
    const float* __restrict__ kv_in,
    const uint16_t* __restrict__ kn_w,
    uint16_t* __restrict__ Kc_bf, uint16_t* __restrict__ Vc_bf,
    int pos0, int ntok) {
    const int t = blockIdx.y;
    if (t >= ntok) return;
    const int pos = pos0 + t;
    const int kh = blockIdx.x;  // 0..7
    const int d = threadIdx.x;  // 0..63
    const int lane = d & 31, warp = d >> 5;
    __shared__ float sm[2];

    const float* row = kv_in + (size_t)t * (2 * DF_KV_DIM);
    const float* kp = row + kh * DF_HD;
    const float* vp = row + DF_KV_DIM + kh * DF_HD;
    const float kx0 = kp[d], kx1 = kp[d + 64];
    float ss = warp_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1]) / (float)DF_HD + RMS_EPS);
    const float y0 = kx0 * inv * bf2f(kn_w[d]);
    const float y1 = kx1 * inv * bf2f(kn_w[d + 64]);
    const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)DF_HD);
    const float ang = (float)pos * inv_freq;
    float s, c;
    __sincosf(ang, &s, &c);
    const int slot = pos & DF_SWA_MASK;
    uint16_t* kdst = Kc_bf + (size_t)slot * DF_KV_DIM + kh * DF_HD;
    uint16_t* vdst = Vc_bf + (size_t)slot * DF_KV_DIM + kh * DF_HD;
    kdst[d]      = f2bf(y0 * c - y1 * s);
    kdst[d + 64] = f2bf(y1 * c + y0 * s);
    vdst[d]      = f2bf(vp[d]);
    vdst[d + 64] = f2bf(vp[d + 64]);
}

// 2. DFlash-2 Grouped Dynamic Causal Conv (exact match to llama.cpp dflash2.cpp:build_dflash2_conv)
// x[blk_sz][DIM], dyn[blk_sz][2][2][416] (side, tap, grp), base[2][2][DIM] (BF16).
// side=0 (pre) or side=1 (post). Output: out_f[blk_sz][DIM] and optional out_bf[blk_sz][DIM].
// Grid: (ceil(DIM / 256), blk_sz), Block: 256.
__global__ void __launch_bounds__(256) k_df_conv(
    const float* __restrict__ x, const float* __restrict__ dyn,
    const uint16_t* __restrict__ base,
    float* __restrict__ out_f, uint16_t* __restrict__ out_bf,
    int side, int blk_sz) {
    const int t = blockIdx.y;
    if (t >= blk_sz) return;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= DIM) return;
    const int grp = d / DF_CONV_G;
    // dyn layout: [t][side][tap][grp] -> offset = ((t * 2 + side) * 2 + tap) * 416 + grp
    // base layout: [side][tap][d]     -> offset = (side * 2 + tap) * DIM + d
    const float w0 = dyn[((size_t)t * 2 + side) * 2 * DF_CONV_NG + grp] + bf2f(base[(size_t)(side * 2 + 0) * DIM + d]);
    float acc = w0 * x[(size_t)t * DIM + d];
    if (t > 0) {
        const float w1 = dyn[(((size_t)t * 2 + side) * 2 + 1) * DF_CONV_NG + grp] + bf2f(base[(size_t)(side * 2 + 1) * DIM + d]);
        acc = fmaf(w1, x[(size_t)(t - 1) * DIM + d], acc);
    }
    if (out_f) out_f[(size_t)t * DIM + d] = acc;
    if (out_bf) out_bf[(size_t)t * DIM + d] = f2bf(acc);
}

// 3. DFlash-2 Block Q/K/V Prep from fused kvq[t][K(1024), V(1024), Q(4096)] (stride = 6144):
// Writes Q in-place into kvq + 2*DF_KV_DIM, writes block K/V BF16 into bk_bf/bv_bf.
// Grid: (DF_NQH + DF_NKVH, blk_sz) = (40, 16), Block: 64.
constexpr int DF_KVQ_DIM = 2 * DF_KV_DIM + DF_NQH * DF_HD;  // 6144
__global__ void __launch_bounds__(64) k_df_qk_prep(
    float* __restrict__ kvq_buf,
    const uint16_t* __restrict__ qn_w, const uint16_t* __restrict__ kn_w,
    uint16_t* __restrict__ bk_bf, uint16_t* __restrict__ bv_bf,
    int pos0_fixed, int blk_sz_fixed, const DParams* dp) {
    const int blk_sz = dp ? dp->ntok : blk_sz_fixed;
    const int t = blockIdx.y;
    if (t >= blk_sz) return;
    const int pos = (dp ? dp->pos : pos0_fixed) + t;
    const int blk = blockIdx.x;
    const int d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    __shared__ float sm[2];

    const float inv_freq = powf(ROPE_THETA, -(float)(2 * d) / (float)DF_HD);
    const float ang = (float)pos * inv_freq;
    float s, c;
    __sincosf(ang, &s, &c);
    float* row = kvq_buf + (size_t)t * DF_KVQ_DIM;

    if (blk < DF_NQH) {
        float* q = row + 2 * DF_KV_DIM + blk * DF_HD;
        const float x0 = q[d], x1 = q[d + 64];
        float ss = warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1]) / (float)DF_HD + RMS_EPS);
        const float y0 = x0 * inv * bf2f(qn_w[d]);
        const float y1 = x1 * inv * bf2f(qn_w[d + 64]);
        q[d]      = y0 * c - y1 * s;
        q[d + 64] = y1 * c + y0 * s;
        return;
    }

    const int kh = blk - DF_NQH;
    const float* kp = row + kh * DF_HD;
    const float* vp = row + DF_KV_DIM + kh * DF_HD;
    const float kx0 = kp[d], kx1 = kp[d + 64];
    float ss = warp_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1]) / (float)DF_HD + RMS_EPS);
    const float y0 = kx0 * inv * bf2f(kn_w[d]);
    const float y1 = kx1 * inv * bf2f(kn_w[d + 64]);
    uint16_t* kdst = bk_bf + (size_t)t * DF_KV_DIM + kh * DF_HD;
    uint16_t* vdst = bv_bf + (size_t)t * DF_KV_DIM + kh * DF_HD;
    kdst[d]      = f2bf(y0 * c - y1 * s);
    kdst[d + 64] = f2bf(y1 * c + y0 * s);
    vdst[d]      = f2bf(vp[d]);
    vdst[d + 64] = f2bf(vp[d + 64]);
}

// 4. DFlash-2 Non-Causal Block Attention (attends over [max(0, ctx_len + t - (DF_SWA-1)) .. ctx_len-1] in ring + ALL [0..blk_sz-1] block KV!)
// Grid: (DF_NKVH, blk_sz) = (8, 16), Block: 128 (4 Q heads per KV head!). Output: out_bf[blk_sz][4096].
__global__ void __launch_bounds__(128) k_df_attn(
    const float* __restrict__ q_buf,
    const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
    const uint16_t* __restrict__ bk_bf, const uint16_t* __restrict__ bv_bf,
    uint16_t* __restrict__ out_bf, int ctx_len_fixed, int blk_sz_fixed, const DParams* dp) {
    const int blk_sz = dp ? dp->ntok : blk_sz_fixed;
    const int ctx_len = dp ? dp->df_ctx_len : ctx_len_fixed;
    const int t = blockIdx.y;
    if (t >= blk_sz) return;
    const int kh = blockIdx.x;  // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    // Context positions within SWA-2048 window of query position (ctx_len + t)
    const int q_pos = ctx_len + t;
    const int c_start = max(0, q_pos - (DF_SWA - 1));
    const int c_cnt = max(0, ctx_len - c_start);
    const int total_kv = c_cnt + blk_sz;

    __shared__ float qs[DF_GQA][DF_HD];
    __shared__ float sc[DF_GQA][64];
    __shared__ float ms[DF_GQA], ls[DF_GQA], cf[DF_GQA];

    const float* qrow = q_buf + (size_t)t * DF_KVQ_DIM + 2 * DF_KV_DIM + kh * DF_GQA * DF_HD;
    for (int i = tid; i < DF_GQA * DF_HD; i += 128) qs[i / DF_HD][i % DF_HD] = qrow[i];
    if (tid < DF_GQA) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[DF_GQA];
#pragma unroll
    for (int h = 0; h < DF_GQA; h++) o[h] = 0.f;

    for (int j0 = 0; j0 < total_kv; j0 += 64) {
        const int cnt = min(64, total_kv - j0);
        for (int ii = warp; ii < cnt; ii += 4) {
            const int j = j0 + ii;
            const uint16_t* kp = (j < c_cnt)
                ? (Kc_bf + (size_t)((c_start + j) & DF_SWA_MASK) * DF_KV_DIM + kh * DF_HD)
                : (bk_bf + (size_t)(j - c_cnt) * DF_KV_DIM + kh * DF_HD);
            const uint2 pk = *(const uint2*)(kp + lane * 4);
            const float k0 = bf2f(pk.x & 0xFFFFu), k1 = bf2f(pk.x >> 16);
            const float k2 = bf2f(pk.y & 0xFFFFu), k3 = bf2f(pk.y >> 16);
#pragma unroll
            for (int h = 0; h < DF_GQA; h++) {
                const float4 qv = *(const float4*)&qs[h][lane * 4];
                float s = warp_sum(k0*qv.x + k1*qv.y + k2*qv.z + k3*qv.w);
                if (lane == 0) sc[h][ii] = s * ATTN_SCALE;
            }
        }
        __syncthreads();

        // 4 warps = 4 heads (1 warp per head)
        {
            const int h = warp;
            float mb = -INFINITY;
            for (int ii = lane; ii < cnt; ii += 32) mb = fmaxf(mb, sc[h][ii]);
            mb = warp_max(mb);
            const float mo = ms[h];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int ii = lane; ii < cnt; ii += 32) { const float e = expf(sc[h][ii] - mn); sc[h][ii] = e; lb += e; }
            lb = warp_sum(lb);
            if (lane == 0) { ms[h] = mn; ls[h] = fmaf(ls[h], corr, lb); cf[h] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < DF_GQA; h++) o[h] *= cf[h];
        for (int ii = 0; ii < cnt; ii++) {
            const int j = j0 + ii;
            const uint16_t* vp = (j < c_cnt)
                ? (Vc_bf + (size_t)((c_start + j) & DF_SWA_MASK) * DF_KV_DIM + kh * DF_HD)
                : (bv_bf + (size_t)(j - c_cnt) * DF_KV_DIM + kh * DF_HD);
            const float v = bf2f(vp[tid]);
#pragma unroll
            for (int h = 0; h < DF_GQA; h++) o[h] = fmaf(sc[h][ii], v, o[h]);
        }
        __syncthreads();
    }

    uint16_t* orow = out_bf + (size_t)t * (DF_NQH * DF_HD) + kh * DF_GQA * DF_HD;
#pragma unroll
    for (int h = 0; h < DF_GQA; h++) orow[h * DF_HD + tid] = f2bf((ls[h] > 0.f) ? (o[h] / ls[h]) : 0.f);
}

// Residual add (float32): dst[i] += src[i]. Grid: ceil(T*DIM / 256), Block: 256.
__global__ void __launch_bounds__(256) k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 5. General Top-K Extraction (K <= 64).
// softcap_mode: 0 = raw (or already transformed), 1 = row[i] * OUT_MULT, 2 = LOGIT_CAP * tanhf(row[i] * OUT_MULT / LOGIT_CAP).
// Grid: ntok, Block: 1024.
__global__ void __launch_bounds__(1024) k_mg_topk(
    const float* __restrict__ logits,
    int* __restrict__ out_ids, float* __restrict__ out_vals,
    int K, int softcap_mode, int T_fixed, const DParams* dp) {
    const int t = blockIdx.x;
    const int T = dp ? dp->ntok : T_fixed;
    if (t >= T) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)t * VOCAB;
    const float inv_cap = OUT_MULT / LOGIT_CAP;

    float lv[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int   li[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < VOCAB; i += 1024) {
        float v = row[i];
        if (softcap_mode == 1) v = v * OUT_MULT;
        else if (softcap_mode == 2) v = LOGIT_CAP * tanhf(v * inv_cap);
        if (v > lv[7]) {
            int pos = 7;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                pos--;
            }
            lv[pos] = v;
            li[pos] = i;
        }
    }
    __shared__ float wv[32];
    __shared__ int   wi[32];
    __shared__ float best_v[64];
    __shared__ int   best_i[64];
    int used = 0;

    for (int k = 0; k < K; k++) {
        float bv = -INFINITY;
        int bi = 0, bslot = -1;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            if (!(used & (1 << s))) { bv = lv[s]; bi = li[s]; bslot = s; break; }
        }
        float rv = bv; int ri = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) { wv[warp] = rv; wi[warp] = ri; }
        __syncthreads();
        if (warp == 0) {
            float gv = wv[lane]; int gi = wi[lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) { best_v[k] = gv; best_i[k] = gi; }
        }
        __syncthreads();
        if (bslot >= 0 && bi == best_i[k]) used |= (1 << bslot);
    }
    if (tid < K) {
        out_ids[(size_t)t * K + tid] = best_i[tid];
        out_vals[(size_t)t * K + tid] = best_v[tid];
    }
}

// Copy tapped residual x[0..ntok-1][DIM] -> BF16 tap_buf[0..ntok-1][slot*DIM .. (slot+1)*DIM] (stride 5*DIM).
// Grid: (ceil(DIM / 512), ntok), Block: 256.
__global__ void __launch_bounds__(256) k_mg_save_tap(const float* __restrict__ x, uint16_t* __restrict__ tap_bf,
                                                     int slot, int stride_slots, int T_fixed, const DParams* dp) {
    const int t = blockIdx.y;
    const int T = dp ? dp->ntok : T_fixed;
    if (t >= T) return;
    const int d = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (d + 1 < DIM) {
        const float2 v = *(const float2*)(x + (size_t)t * DIM + d);
        *(uint32_t*)(tap_bf + ((size_t)t * stride_slots + slot) * DIM + d) = pack_bf16x2(v.x, v.y);
    }
}

// Scatter a contiguous BF16[ntok, DIM] tap received from GPU 1 into tap_bf0[ntok][slot*DIM] (stride 5*DIM).
// Grid: (ceil(DIM / 512), ntok), Block: 256.
__global__ void __launch_bounds__(256) k_mg_place_tap_bf(const uint16_t* __restrict__ src_bf, uint16_t* __restrict__ tap_bf,
                                                         int slot, int T_fixed, const DParams* dp) {
    const int t = blockIdx.y;
    const int T = dp ? dp->ntok : T_fixed;
    if (t >= T) return;
    const int d = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (d + 1 < DIM) {
        *(uint32_t*)(tap_bf + ((size_t)t * DF_TAPS + slot) * DIM + d) = *(const uint32_t*)(src_bf + (size_t)t * DIM + d);
    }
}

}  // namespace mg
