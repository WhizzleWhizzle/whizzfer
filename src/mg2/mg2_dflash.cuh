// Whizzfer mg2: EXL3 2.8-bpw DFlash-2 Drafter + 1-Bit Lloyd-Max Block-Screen Draft Head
// + Q8_0 SWA-2048 Tensor-Core Block Attention + M=16/24/32 Best-First Tree + O(1) 4-Gram Suffix Grafting!
#pragma once
#include "mg2_exl3.cuh"
#include "mg2_kv.cuh"
#include "mg2_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mg2 {

constexpr int DF_NLAY      = 5;
constexpr int DF_NQH       = 32;
constexpr int DF_NKVH      = 8;
constexpr int DF_HD        = 128;
constexpr int DF_GQA       = DF_NQH / DF_NKVH;                 // 4
constexpr int DF_KV_DIM    = DF_NKVH * DF_HD;                  // 1024
constexpr int DF_SWA       = 2048;
constexpr int DF_SWA_MASK  = DF_SWA - 1;
constexpr int DF_BLOCK     = 16;
constexpr int DF_SLOTS     = DF_BLOCK - 1;                     // 15 draft positions (1..15)
constexpr int DF_MASK_TOK  = 201818;
constexpr int DF_CONV_K    = 2;
constexpr int DF_CONV_G    = 16;
constexpr int DF_CONV_NG   = DIM / DF_CONV_G;                  // 416
constexpr int DF_CONV_PROJ = 2 * DF_CONV_K * DF_CONV_NG;       // 1664
constexpr int DF_SEL_RANK  = 256;
constexpr int DF_SEL_TOPK  = 16;
constexpr int DF_K_U32     = DIM / 32;                         // 208 uint32 words per 1-bit row
constexpr int DF_MAX_R     = 48;                               // max screened 128-vocab blocks per slot
constexpr int DF_ATTN_SPL  = 8;                                // split-K chunks for DFlash-2 SWA-2048 TC attention

struct DfStepParams {
    int32_t pos0;
    int32_t ctx_len;
    int32_t toks[DF_BLOCK];
};

struct DfInjParams {
    int32_t pos0;
    int32_t n_live;
};

// INT4 group-32 quantized weight matrix packed in exact mma_f16_16816 layout (62.3 MiB for 10x [1664, 6656]!)
struct Int4Mat {
    const uint8_t* q  = nullptr;  // [N/16, K/32, 32] uint2 packed nibbles in MMA A-fragment order!
    const half*    sc = nullptr;  // [N/16, K/32, 16] half scales
    int N = 0;
    int K = 0;
};

struct DfKvQ8 {
    int8_t* k_q8 = nullptr;  // [DF_SWA, DF_NKVH, DF_HD]
    half*   k_sc = nullptr;  // [DF_SWA, DF_NKVH, 4]
    int8_t* v_q8 = nullptr;  // [DF_SWA, DF_NKVH, DF_HD]
    half*   v_sc = nullptr;  // [DF_SWA, DF_NKVH, 4]
};

struct DfLayer {
    uint16_t* in_norm        = nullptr;  // BF16 [DIM] (uncentered)
    uint16_t* post_attn_norm = nullptr;  // BF16 [DIM] (uncentered)
    uint16_t* q_norm         = nullptr;  // BF16 [128] (uncentered)
    uint16_t* k_norm         = nullptr;  // BF16 [128] (uncentered)
    uint16_t* attn_conv_base = nullptr;  // BF16 [2, 2, DIM]
    uint16_t* mlp_conv_base  = nullptr;  // BF16 [2, 2, DIM]
    Int4Mat   attn_conv_proj{};          // [1664, 6656]
    Int4Mat   mlp_conv_proj{};           // [1664, 6656]
    Exl3Mat   q, k, v, o, gate, up, down;
    DfKvQ8    kv{};
};

// 1-bit Lloyd-Max block-screen copy of target lm_head (160.3 MiB VRAM, built in ~10 ms at startup!)
struct LmHead1b {
    uint32_t* w1b   = nullptr;  // [VOCAB_PAD, 208] sign bits in H_K * suh basis (bit=1 iff w >= 0)
    half*     sc1b  = nullptr;  // [VOCAB_PAD] mean(|w|)
    float*    wbias = nullptr;  // [VOCAB_PAD] 8 * (DIM - 2 * popc(w1b))
    bool      ready = false;
};

// ============================================================================
// 1. Load-time GPU builders: 1-bit lm_head + INT4 conv_proj quantizer
// ============================================================================

// Quantize F16 [N, K] -> INT4 group-32 in exact mma_f16_16816 tile layout ([N/16, K/32, 32] uint2 + [N/16, K/32, 16] half)!
// Grid: dim3(N / 16, K / 32), Block: 32 (1 warp per 16x32 block!).
__global__ void __launch_bounds__(32)
k_quant_f16_to_i4(const half* __restrict__ src, uint8_t* __restrict__ dst_q, half* __restrict__ dst_sc, int N, int K) {
    const int tn   = blockIdx.x;  // 0 .. N/16 - 1
    const int kp   = blockIdx.y;  // 0 .. K/32 - 1
    const int lane = threadIdx.x;
    const int ngrp = K >> 5;
    if (tn * 16 >= N || kp >= ngrp) return;

    __shared__ uint8_t sq[16][32];
    half* sc_out = dst_sc + ((size_t)tn * ngrp + kp) * 16;

    for (int r = 0; r < 16; ++r) {
        const float v = __half2float(src[(size_t)(tn * 16 + r) * K + kp * 32 + lane]);
        const float am = warp_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am / 7.0f) : 0.0f;
        const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
        if (lane == 0) sc_out[r] = __float2half_rn(sc);
        int q = __float2int_rn(v * inv);
        sq[r][lane] = (uint8_t)(max(-7, min(7, q)) + 8);
    }
    __syncwarp();

    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int k0 = tid4 * 2;
    // Marlin-interleaved nibble packing: bits [0..3,16..19]=a0, [4..7,20..23]=a1, [8..11,24..27]=a2, [12..15,28..31]=a3
    // -> 1-instruction LOP3 dequant `(u & 0x000F000Fu) | 0x64006400u` in k_df_conv_proj_i4!
    const uint32_t u0 = ((uint32_t)sq[group    ][k0 + 0] <<  0) | ((uint32_t)sq[group + 8][k0 + 0] <<  4)
                      | ((uint32_t)sq[group    ][k0 + 8] <<  8) | ((uint32_t)sq[group + 8][k0 + 8] << 12)
                      | ((uint32_t)sq[group    ][k0 + 1] << 16) | ((uint32_t)sq[group + 8][k0 + 1] << 20)
                      | ((uint32_t)sq[group    ][k0 + 9] << 24) | ((uint32_t)sq[group + 8][k0 + 9] << 28);
    const uint32_t u1 = ((uint32_t)sq[group    ][16 + k0 + 0] <<  0) | ((uint32_t)sq[group + 8][16 + k0 + 0] <<  4)
                      | ((uint32_t)sq[group    ][16 + k0 + 8] <<  8) | ((uint32_t)sq[group + 8][16 + k0 + 8] << 12)
                      | ((uint32_t)sq[group    ][16 + k0 + 1] << 16) | ((uint32_t)sq[group + 8][16 + k0 + 1] << 20)
                      | ((uint32_t)sq[group    ][16 + k0 + 9] << 24) | ((uint32_t)sq[group + 8][16 + k0 + 9] << 28);
    reinterpret_cast<uint2*>(dst_q)[((size_t)tn * ngrp + kp) * 32 + lane] = make_uint2(u0, u1);
}

// Note: k_build_1b_lm_head and k_df_rescore_exact live in mg2_gemm.cu (separately compiled for ~12s rebuilds!)

// ============================================================================
// 2. DFlash-2 Core Kernels (Embed, Norm, INT4 ConvProj, Dynamic Conv, Q8_0 KV, TC Block Attn)
// ============================================================================

// DFlash-2 raw BF16 embedding lookup from pinned host-mapped embed_tokens (un-normed!)
// Grid: DF_BLOCK (16), Block: 256.
__global__ void __launch_bounds__(256)
k_df_embed_raw(const uint16_t* __restrict__ emb_bf16, const DfStepParams* __restrict__ d_dp, float* __restrict__ out) {
    const int m = blockIdx.x;
    if (m >= DF_BLOCK) return;
    const int tok = d_dp->toks[m];
    const uint4* erow = reinterpret_cast<const uint4*>(emb_bf16 + (size_t)tok * DIM);
    float* dst = out + (size_t)m * DIM;
    for (int i = threadIdx.x; i < (DIM >> 3); i += 256) {
        const uint4 pk = erow[i];
        const uint32_t us[4] = {pk.x, pk.y, pk.z, pk.w};
        const int d0 = i * 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[d0 + k * 2 + 0] = bf2f(us[k] & 0xFFFFu);
            dst[d0 + k * 2 + 1] = bf2f(us[k] >> 16);
        }
    }
}

// Uncentered RMSNorm (w[d], eps=1e-5) -> f32 output + optional pre-permuted MMA FP16 x_mma (for TC conv_proj!)
// Grid: M, Block: 256.
__global__ void __launch_bounds__(256)
k_df_rmsnorm(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out,
             int M, half* __restrict__ x_mma_f16 = nullptr, const DfInjParams* __restrict__ d_ip = nullptr) {
    const int m = blockIdx.x;
    const int n_live = d_ip ? d_ip->n_live : M;
    if (m >= n_live) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)m * DIM;
    float*       yr = out + (size_t)m * DIM;
    __shared__ float sh[8];
    float ss = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / (float)DIM) + RMS_EPS);
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        const uint2  nw = reinterpret_cast<const uint2*>(w)[i];
        float o[4] = {
            v.x * inv * bf2f(nw.x & 0xFFFFu),
            v.y * inv * bf2f(nw.x >> 16),
            v.z * inv * bf2f(nw.y & 0xFFFFu),
            v.w * inv * bf2f(nw.y >> 16)
        };
        reinterpret_cast<float4*>(yr)[i] = make_float4(o[0], o[1], o[2], o[3]);
        if (x_mma_f16) store_xrot_f16(x_mma_f16 + (size_t)m * DIM, i * 4, o);
    }
}

// ULTRA-FAST FP16 Tensor Core INT4 Conv Projection: Y[16, 1664] = X_mma[16, 6656] @ W_i4[1664, 6656]^T!
// Marlin-interleaved 1-inst LOP3 dequant + ldg_ef_u2 streaming loads + 128t (4-warp, 4 KB SMEM -> 6 CTAs/SM!)
// Grid: N / 16 (104 CTAs), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 6)
k_df_conv_proj_i4(const half* __restrict__ x_mma, Int4Mat W, float* __restrict__ Y) {
    const int tn    = blockIdx.x;  // 0 .. 103 (16 output rows/CTA!)
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;    // 0 .. 3 (4-way K-split inside CTA -> 52 exact K-pairs/warp!)
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int ngrp  = W.K >> 5;    // 208 K-pairs = 52 exact per warp!

    const uint32_t* qp_base = reinterpret_cast<const uint32_t*>(W.q) + (size_t)tn * ngrp * 64;
    const half*     sp_base = W.sc + (size_t)tn * ngrp * 16;
    const uint4*    xp_base = reinterpret_cast<const uint4*>(x_mma + (size_t)group * W.K) + tid4;
    const size_t    x_q_str = (size_t)W.K;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    constexpr uint32_t H_NEG_BIAS_U = 0xE408E408u;  // half2(-1032.0, -1032.0) -> fma(0x6400|nib, sc, -1032*sc) = (nib-8)*sc!
    const half2 h_nbias = *reinterpret_cast<const half2*>(&H_NEG_BIAS_U);
    auto m4_h2 = [](uint32_t u_sh, half2 sc2, half2 bs2) -> uint32_t {
        const uint32_t pk = (u_sh & 0x000F000Fu) | 0x64006400u;
        const half2 h = __hfma2(*reinterpret_cast<const half2*>(&pk), sc2, bs2);
        return *reinterpret_cast<const uint32_t*>(&h);
    };

#pragma unroll 2
    for (int kp = warp; kp < ngrp; kp += 4) {
        const uint2 qv = ldg_ef_u2(qp_base + (size_t)kp * 64 + lane * 2);
        const half* sp = sp_base + (size_t)kp * 16;
        const half2 sc0 = __half2half2(__ldg(sp + group));
        const half2 sc1 = __half2half2(__ldg(sp + group + 8));
        const half2 bs0 = __hmul2(sc0, h_nbias);
        const half2 bs1 = __hmul2(sc1, h_nbias);

        const uint4 xv0 = __ldg(xp_base + (size_t)kp * 4);
        const uint4 xv1 = __ldg(xp_base + x_q_str + (size_t)kp * 4);

        {
            const uint32_t a0 = m4_h2(qv.x,       sc0, bs0);
            const uint32_t a1 = m4_h2(qv.x >> 4,  sc1, bs1);
            const uint32_t a2 = m4_h2(qv.x >> 8,  sc0, bs0);
            const uint32_t a3 = m4_h2(qv.x >> 12, sc1, bs1);
            mma_f16_16816(d00, d01, d02, d03, a0, a1, a2, a3, xv0.x, xv0.y);
            mma_f16_16816(d10, d11, d12, d13, a0, a1, a2, a3, xv1.x, xv1.y);
        }
        {
            const uint32_t a0 = m4_h2(qv.y,       sc0, bs0);
            const uint32_t a1 = m4_h2(qv.y >> 4,  sc1, bs1);
            const uint32_t a2 = m4_h2(qv.y >> 8,  sc0, bs0);
            const uint32_t a3 = m4_h2(qv.y >> 12, sc1, bs1);
            mma_f16_16816(d00, d01, d02, d03, a0, a1, a2, a3, xv0.z, xv0.w);
            mma_f16_16816(d10, d11, d12, d13, a0, a1, a2, a3, xv1.z, xv1.w);
        }
    }

    // Reduce 4 warps' partials in 4 KB SMEM and write Y[0..15, tn*16..tn*16+15] (2 elems/thread, coalesced!)
    __shared__ float sR[4][16][16];
    const int m0 = tid4 * 2;
    sR[warp][m0 + 0][group    ] = d00; sR[warp][m0 + 1][group    ] = d01;
    sR[warp][m0 + 0][group + 8] = d02; sR[warp][m0 + 1][group + 8] = d03;
    sR[warp][m0 + 8][group    ] = d10; sR[warp][m0 + 9][group    ] = d11;
    sR[warp][m0 + 8][group + 8] = d12; sR[warp][m0 + 9][group + 8] = d13;
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128;
        const int m = idx >> 4;
        const int c = idx & 15;
        const float sum = (sR[0][m][c] + sR[1][m][c]) + (sR[2][m][c] + sR[3][m][c]);
        Y[(size_t)m * W.N + tn * 16 + c] = sum;
    }
}

// Fast Tensor Core FP16 Selector Hidden Projection: gate[16, 256] = X_mma[16, 6656] @ W_f16[256, 6656]^T
// Reads pre-permuted FP16 x_mma from final k_df_rmsnorm (2x less X traffic + Tensor Cores + 100% coalesced 128B W loads!)
// Grid: dim3(DF_SEL_RANK / 16 = 16, 4) = 64 CTAs (4-way CTA K-split -> atomicAdd into zeroed gate!), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4)
k_df_sel_proj_tc(const half* __restrict__ x_mma, const half* __restrict__ W, float* __restrict__ gate) {
    const int tn    = blockIdx.x;  // 0 .. 15 (16 output cols/CTA)
    const int ksp   = blockIdx.y;  // 0 .. 3  (4-way CTA K-split)
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;    // 0 .. 3  (4-way in-CTA K-split -> 16 total warps over 208 K-pairs = 13/warp!)
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    constexpr int NGRP = DIM >> 5;  // 208

    const half*  w_base  = W + (size_t)(tn * 16) * DIM;
    const uint4* xp_base = reinterpret_cast<const uint4*>(x_mma + (size_t)group * DIM) + tid4;
    const size_t x_q_str = (size_t)DIM;

    __shared__ __align__(16) half sW[4][16][40];  // 5.1 KB SMEM (16B aligned rows & bank-conflict-free!)

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    const int w_glob = ksp * 4 + warp;
    const int r_ld0  = lane >> 2;         // 0..7
    const int u4_ld  = lane & 3;          // 0..3 (32 halfs = 4 uint4s!)

#pragma unroll 1
    for (int kp = w_glob; kp < NGRP; kp += 16) {
        const int k_off = kp * 32 + u4_ld * 8;
        // 32 lanes load 16 rows x 32 halfs (64 uint4s = 2 uint4/lane, 100% coalesced 128B!)
        *reinterpret_cast<uint4*>(&sW[warp][r_ld0    ][u4_ld * 8]) =
            ldg_ef_u4(reinterpret_cast<const uint32_t*>(w_base + (size_t)r_ld0 * DIM + k_off));
        *reinterpret_cast<uint4*>(&sW[warp][r_ld0 + 8][u4_ld * 8]) =
            ldg_ef_u4(reinterpret_cast<const uint32_t*>(w_base + (size_t)(r_ld0 + 8) * DIM + k_off));
        __syncwarp();

        const uint4 xv0 = __ldg(xp_base + (size_t)kp * 4);
        const uint4 xv1 = __ldg(xp_base + x_q_str + (size_t)kp * 4);
        const int kc = tid4 * 2;
        const half* wr0 = &sW[warp][group    ][0];
        const half* wr1 = &sW[warp][group + 8][0];
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + kc);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + kc);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + kc + 8);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + kc + 8);
            mma_f16_16816(d00, d01, d02, d03, a0, a1, a2, a3, xv0.x, xv0.y);
            mma_f16_16816(d10, d11, d12, d13, a0, a1, a2, a3, xv1.x, xv1.y);
        }
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + 16 + kc);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + 16 + kc);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + 24 + kc);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + 24 + kc);
            mma_f16_16816(d00, d01, d02, d03, a0, a1, a2, a3, xv0.z, xv0.w);
            mma_f16_16816(d10, d11, d12, d13, a0, a1, a2, a3, xv1.z, xv1.w);
        }
        __syncwarp();
    }

    __shared__ float sR[4][16][16];
    const int m0 = tid4 * 2;
    sR[warp][m0 + 0][group    ] = d00; sR[warp][m0 + 1][group    ] = d01;
    sR[warp][m0 + 0][group + 8] = d02; sR[warp][m0 + 1][group + 8] = d03;
    sR[warp][m0 + 8][group    ] = d10; sR[warp][m0 + 9][group    ] = d11;
    sR[warp][m0 + 8][group + 8] = d12; sR[warp][m0 + 9][group + 8] = d13;
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128;
        const int m = idx >> 4;
        const int c = idx & 15;
        const float sum = (sR[0][m][c] + sR[1][m][c]) + (sR[2][m][c] + sR[3][m][c]);
        atomicAdd(&gate[(size_t)m * DF_SEL_RANK + tn * 16 + c], sum);
    }
}

// Fast F16 Selector Hidden Projection (legacy scalar fallback)
__global__ void __launch_bounds__(128)
k_df_sel_proj_f16(const float* __restrict__ X, const half* __restrict__ W, float* __restrict__ gate) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= DF_SEL_RANK) return;

    const uint2* wr = reinterpret_cast<const uint2*>(W + (size_t)row * DIM);  // 4 halfs/u2
    float acc[DF_BLOCK];
#pragma unroll
    for (int m = 0; m < DF_BLOCK; ++m) acc[m] = 0.0f;

    for (int i = lane; i < (DIM >> 2); i += 32) {
        const uint2 wh = wr[i];
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wh.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wh.y));
#pragma unroll
        for (int m = 0; m < DF_BLOCK; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(X + (size_t)m * DIM)[i];
            acc[m] = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w1.x, fmaf(xv.w, w1.y, acc[m]))));
        }
    }
#pragma unroll
    for (int m = 0; m < DF_BLOCK; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0) gate[(size_t)m * DF_SEL_RANK + row] = s;
    }
}

// DFlash-2 Dynamic Causal Conv (side=0: pre-sublayer + fused 1..3 suh Hadamard-128 -> xrot_f16;
//                               side=1: post-sublayer + fused residual add into df_x!).
// Grid: dim3(DIM / 128, DF_BLOCK), Block: 32 (1 warp per 128-dim block!).
__global__ void __launch_bounds__(32)
k_df_conv_pre_rot(
    const float* __restrict__ x, const float* __restrict__ dyn, const uint16_t* __restrict__ base,
    const half* __restrict__ suh0, half* __restrict__ xr0,
    const half* __restrict__ suh1, half* __restrict__ xr1,
    const half* __restrict__ suh2, half* __restrict__ xr2,
    int n_rot) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int k0   = blk * 128 + lane * 4;

    float y[4];
    const float4 x0 = *reinterpret_cast<const float4*>(x + (size_t)m * DIM + k0);
    const uint2  b0 = *reinterpret_cast<const uint2*>(base + k0);
    const float  b0f[4] = {bf2f(b0.x & 0xFFFFu), bf2f(b0.x >> 16), bf2f(b0.y & 0xFFFFu), bf2f(b0.y >> 16)};
    const float  x0f[4] = {x0.x, x0.y, x0.z, x0.w};
    const int grp = k0 / DF_CONV_G;  // Note: lane*4 stays inside same 16-elem group!
    const float d0 = dyn[((size_t)m * 2 + 0) * 2 * DF_CONV_NG + grp];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (d0 + b0f[i]) * x0f[i];

    if (m > 0) {
        const float4 xm = *reinterpret_cast<const float4*>(x + (size_t)(m - 1) * DIM + k0);
        const uint2  b1 = *reinterpret_cast<const uint2*>(base + DIM + k0);
        const float  b1f[4] = {bf2f(b1.x & 0xFFFFu), bf2f(b1.x >> 16), bf2f(b1.y & 0xFFFFu), bf2f(b1.y >> 16)};
        const float  xmf[4] = {xm.x, xm.y, xm.z, xm.w};
        const float d1 = dyn[(((size_t)m * 2 + 0) * 2 + 1) * DF_CONV_NG + grp];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = fmaf(d1 + b1f[i], xmf[i], y[i]);
    }

    auto do_rot = [&](const half* suh, half* xr) {
        float v[4] = {y[0], y[1], y[2], y[3]};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    if (n_rot >= 1) do_rot(suh0, xr0);
    if (n_rot >= 2) do_rot(suh1, xr1);
    if (n_rot >= 3) do_rot(suh2, xr2);
}

// Fused EXL3 split-K output reduce + Hadamard-128 * svh + Post-sublayer dynamic conv (side=1) + residual add into df_x!
// Eliminates df_sub global roundtrip AND saves 10 kernel launches per DFlash-2 draft step!
// Grid: dim3(DIM / 128, 1), Block: 32 (1 warp handles ALL 16 rows sequentially in registers -> zero global df_sub!)
// Wait: 52 CTAs < 70 SMs! Better: Grid: dim3(DIM / 128, 4) (208 CTAs, 4 rows/CTA -> 1 prev row + 4 cur rows)!
__global__ void __launch_bounds__(32)
k_df_rot_out_conv_add(
    const float* __restrict__ part, const half* __restrict__ svh,
    const float* __restrict__ dyn, const uint16_t* __restrict__ base,
    float* __restrict__ df_x, int split) {
    const int blk  = blockIdx.x;  // 0 .. 51
    const int cg   = blockIdx.y;  // 0 .. 3 (handles m = cg*4 .. cg*4+3)
    const int lane = threadIdx.x;
    const int k0   = blk * 128 + lane * 4;
    const int grp  = k0 / DF_CONV_G;
    const size_t sp_stride = (size_t)DF_BLOCK * DIM;

    float sv[4] = {1.f, 1.f, 1.f, 1.f};
    if (svh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh + k0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        sv[0] = s0.x; sv[1] = s0.y; sv[2] = s1.x; sv[3] = s1.y;
    }
    const uint2 b0p = *reinterpret_cast<const uint2*>(base + (size_t)2 * DIM + k0);
    const uint2 b1p = *reinterpret_cast<const uint2*>(base + (size_t)3 * DIM + k0);
    const float b0[4] = {bf2f(b0p.x & 0xFFFFu), bf2f(b0p.x >> 16), bf2f(b0p.y & 0xFFFFu), bf2f(b0p.y >> 16)};
    const float b1[4] = {bf2f(b1p.x & 0xFFFFu), bf2f(b1p.x >> 16), bf2f(b1p.y & 0xFFFFu), bf2f(b1p.y >> 16)};

    auto load_row = [&](int m, float (&v)[4]) {
        v[0] = v[1] = v[2] = v[3] = 0.f;
        for (int s = 0; s < split; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(part + (size_t)s * sp_stride + (size_t)m * DIM + k0);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        hadamard128_warp(v);
        v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3];
    };

    const int m0 = cg * 4;
    float prev[4] = {0.f, 0.f, 0.f, 0.f};
    if (m0 > 0) load_row(m0 - 1, prev);

    for (int dm = 0; dm < 4; ++dm) {
        const int m = m0 + dm;
        float cur[4];
        load_row(m, cur);
        const float d0 = dyn[((size_t)m * 2 + 1) * 2 * DF_CONV_NG + grp];
        const float d1 = (m > 0) ? dyn[(((size_t)m * 2 + 1) * 2 + 1) * DF_CONV_NG + grp] : 0.0f;
        float4* xp = reinterpret_cast<float4*>(df_x + (size_t)m * DIM + k0);
        const float4 xv = *xp;
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = (d0 + b0[i]) * cur[i];
            if (m > 0) a = fmaf(d1 + b1[i], prev[i], a);
            o[i] = a;
            prev[i] = cur[i];
        }
        *xp = make_float4(xv.x + o[0], xv.y + o[1], xv.z + o[2], xv.w + o[3]);
    }
}

// Post-sublayer dynamic conv (side=1) + residual add into df_x[16, DIM]! (kept for profiler/fallback)
// Grid: dim3(DIM / 256, DF_BLOCK), Block: 256.
__global__ void __launch_bounds__(256)
k_df_conv_post_add(const float* __restrict__ sub, const float* __restrict__ dyn,
                   const uint16_t* __restrict__ base, float* __restrict__ df_x) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= DIM) return;
    const int grp = d / DF_CONV_G;
    const float w0 = dyn[((size_t)m * 2 + 1) * 2 * DF_CONV_NG + grp] + bf2f(base[(size_t)2 * DIM + d]);
    float acc = w0 * sub[(size_t)m * DIM + d];
    if (m > 0) {
        const float w1 = dyn[(((size_t)m * 2 + 1) * 2 + 1) * DF_CONV_NG + grp] + bf2f(base[(size_t)3 * DIM + d]);
        acc = fmaf(w1, sub[(size_t)(m - 1) * DIM + d], acc);
    }
    df_x[(size_t)m * DIM + d] += acc;
}

// Store 128-dim head (4 floats/lane) into Q8_0 (4 groups of 32 dims)!
__device__ __forceinline__ void store_q8_head_warp(
    const float (&v)[4], int8_t* q8_dst, half* sc_dst, int lane) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const float sc  = (am > 0.0f) ? (am / 127.0f) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if ((lane & 7) == 0) sc_dst[lane >> 3] = __float2half_rn(sc);
    auto q8 = [&](float x) -> uint8_t {
        int q = __float2int_rn(x * inv);
        return (uint8_t)(int8_t)max(-127, min(127, q));
    };
    uint32_t pk = (uint32_t)q8(v[0]) | ((uint32_t)q8(v[1]) << 8) | ((uint32_t)q8(v[2]) << 16) | ((uint32_t)q8(v[3]) << 24);
    reinterpret_cast<uint32_t*>(q8_dst)[lane] = pk;
}

// DFlash-2 Context Injection KV Prep: reduces [k, v] EXL3 partials -> Hadamard * svh -> k_norm + RoPE -> Q8_0 SWA ring!
// Supports distinct M_stride (GEMM batch padded stride, e.g. 16) vs n_live (runtime count via d_ip or arg) so split=4 ALWAYS runs!
// Grid: dim3(DF_NKVH=8, M_stride), Block: 32.
__global__ void __launch_bounds__(32)
k_df_inject_kv_q8(
    const float* __restrict__ part_k, const half* __restrict__ svh_k,
    const float* __restrict__ part_v, const half* __restrict__ svh_v,
    const uint16_t* __restrict__ kn_w, DfKvQ8 kv,
    int pos0_fixed, int n_fixed, int M_stride, int split,
    const DfInjParams* __restrict__ d_ip = nullptr) {
    const int kh   = blockIdx.x;
    const int m    = blockIdx.y;
    const int n_live = d_ip ? d_ip->n_live : n_fixed;
    if (m >= n_live) return;
    const int pos0 = d_ip ? d_ip->pos0 : pos0_fixed;
    const int lane = threadIdx.x;
    const int off  = kh * DF_HD + lane * 4;
    const size_t sp_stride = (size_t)M_stride * DF_KV_DIM;

    float k[4] = {0,0,0,0}, v[4] = {0,0,0,0};
    for (int s = 0; s < split; ++s) {
        const float4 pk = *reinterpret_cast<const float4*>(part_k + (size_t)s * sp_stride + (size_t)m * DF_KV_DIM + off);
        const float4 pv = *reinterpret_cast<const float4*>(part_v + (size_t)s * sp_stride + (size_t)m * DF_KV_DIM + off);
        k[0] += pk.x; k[1] += pk.y; k[2] += pk.z; k[3] += pk.w;
        v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
    }
    hadamard128_warp(k); hadamard128_warp(v);
    if (svh_k) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_k + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        k[0] *= s0.x; k[1] *= s0.y; k[2] *= s1.x; k[3] *= s1.y;
    }
    if (svh_v) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_v + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }

    float ss = warp_sum(k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
    const uint2 kw = *reinterpret_cast<const uint2*>(kn_w + lane * 4);
    k[0] *= inv * bf2f(kw.x & 0xFFFFu); k[1] *= inv * bf2f(kw.x >> 16);
    k[2] *= inv * bf2f(kw.y & 0xFFFFu); k[3] *= inv * bf2f(kw.y >> 16);

    const int pos = pos0 + m;
    const int d_base = (lane & 15) * 4;
    const bool hi = (lane >= 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, k[i], 16);
        const float inv_freq = c_rope_inv_freq[d_base + i];
        float s, c; __sincosf((float)pos * inv_freq, &s, &c);
        k[i] = hi ? (k[i] * c + partner * s) : (k[i] * c - partner * s);
    }

    const int slot = pos & DF_SWA_MASK;
    const size_t hidx = (size_t)slot * DF_NKVH + kh;
    store_q8_head_warp(k, kv.k_q8 + hidx * DF_HD, kv.k_sc + hidx * 4, lane);
    store_q8_head_warp(v, kv.v_q8 + hidx * DF_HD, kv.v_sc + hidx * 4, lane);
}

// Batched 10-way input rotate for ALL 5 DFlash-2 injection layers (reads s_xnorm ONCE instead of 5x!)
// Grid: dim3(DIM / 128, M_stride), Block: 32. Writes xrot_all[j * M_stride * DIM + m * DIM].
struct DfSu10 {
    const half* suh[10];
};

__global__ void __launch_bounds__(32)
k_df_rot_in_10_f16(const float* __restrict__ x, DfSu10 su, half* __restrict__ xrot_all,
                   int n_fixed, int M_stride, const DfInjParams* __restrict__ d_ip = nullptr) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int n_live = d_ip ? d_ip->n_live : n_fixed;
    if (m >= n_live) return;
    const int lane = threadIdx.x;
    const int k0   = blk * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * DIM + k0);
    const size_t slice_str = (size_t)M_stride * DIM;
#pragma unroll
    for (int j = 0; j < 10; ++j) {
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (su.suh[j]) {
            const uint2 sh = *reinterpret_cast<const uint2*>(su.suh[j] + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xrot_all + (size_t)j * slice_str + (size_t)m * DIM, k0, v);
    }
}

// Batched Q8_0 KV inject for ALL 5 DFlash-2 layers in ONE launch!
// Grid: dim3(DF_NLAY * DF_NKVH = 40, M_stride), Block: 32.
struct DfInj5 {
    const half*     svh_k[DF_NLAY];
    const half*     svh_v[DF_NLAY];
    const uint16_t* kn_w[DF_NLAY];
    DfKvQ8          kv[DF_NLAY];
};

__global__ void __launch_bounds__(32)
k_df_inject_kv_q8_all5(
    const float* __restrict__ part_all,   // [10, split, M_stride, DF_KV_DIM] (j = il*2 for k, il*2+1 for v)
    DfInj5 inj,
    int pos0_fixed, int n_fixed, int M_stride, int split,
    const DfInjParams* __restrict__ d_ip = nullptr) {
    const int il   = blockIdx.x / DF_NKVH;  // 0 .. 4
    const int kh   = blockIdx.x - il * DF_NKVH;
    const int m    = blockIdx.y;
    const int n_live = d_ip ? d_ip->n_live : n_fixed;
    if (m >= n_live) return;
    const int pos0 = d_ip ? d_ip->pos0 : pos0_fixed;
    const int lane = threadIdx.x;
    const int off  = kh * DF_HD + lane * 4;
    const size_t sp_stride  = (size_t)M_stride * DF_KV_DIM;
    const size_t job_stride = (size_t)split * sp_stride;
    const float* part_k = part_all + (size_t)(il * 2 + 0) * job_stride;
    const float* part_v = part_all + (size_t)(il * 2 + 1) * job_stride;

    float k[4] = {0,0,0,0}, v[4] = {0,0,0,0};
    for (int s = 0; s < split; ++s) {
        const float4 pk = *reinterpret_cast<const float4*>(part_k + (size_t)s * sp_stride + (size_t)m * DF_KV_DIM + off);
        const float4 pv = *reinterpret_cast<const float4*>(part_v + (size_t)s * sp_stride + (size_t)m * DF_KV_DIM + off);
        k[0] += pk.x; k[1] += pk.y; k[2] += pk.z; k[3] += pk.w;
        v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
    }
    hadamard128_warp(k); hadamard128_warp(v);
    if (inj.svh_k[il]) {
        const uint2 sh = *reinterpret_cast<const uint2*>(inj.svh_k[il] + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        k[0] *= s0.x; k[1] *= s0.y; k[2] *= s1.x; k[3] *= s1.y;
    }
    if (inj.svh_v[il]) {
        const uint2 sh = *reinterpret_cast<const uint2*>(inj.svh_v[il] + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }

    float ss = warp_sum(k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
    const uint2 kw = *reinterpret_cast<const uint2*>(inj.kn_w[il] + lane * 4);
    k[0] *= inv * bf2f(kw.x & 0xFFFFu); k[1] *= inv * bf2f(kw.x >> 16);
    k[2] *= inv * bf2f(kw.y & 0xFFFFu); k[3] *= inv * bf2f(kw.y >> 16);

    const int pos = pos0 + m;
    const int d_base = (lane & 15) * 4;
    const bool hi = (lane >= 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, k[i], 16);
        const float inv_freq = c_rope_inv_freq[d_base + i];
        float s, c; __sincosf((float)pos * inv_freq, &s, &c);
        k[i] = hi ? (k[i] * c + partner * s) : (k[i] * c - partner * s);
    }

    const int slot = pos & DF_SWA_MASK;
    const size_t hidx = (size_t)slot * DF_NKVH + kh;
    store_q8_head_warp(k, inj.kv[il].k_q8 + hidx * DF_HD, inj.kv[il].k_sc + hidx * 4, lane);
    store_q8_head_warp(v, inj.kv[il].v_q8 + hidx * DF_HD, inj.kv[il].v_sc + hidx * 4, lane);
}

// Fused 2-way input rotate for DFlash-2 inject (legacy helper)
__global__ void __launch_bounds__(32)
k_df_rot_in_pair_f16(const float* __restrict__ x, const half* __restrict__ suh0, half* __restrict__ xr0,
                     const half* __restrict__ suh1, half* __restrict__ xr1, int n_fixed,
                     const DfInjParams* __restrict__ d_ip = nullptr) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int n_live = d_ip ? d_ip->n_live : n_fixed;
    if (m >= n_live) return;
    const int lane = threadIdx.x;
    const int k0   = blk * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * DIM + k0);
    auto do_r = [&](const half* suh, half* xr) {
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    do_r(suh0, xr0);
    do_r(suh1, xr1);
}

// DFlash-2 Block Q/K/V Prep (M=16): reduces [q, k, v] EXL3 partials -> Hadamard * svh -> q_norm/k_norm + RoPE -> FP16!
// Grid: dim3(DF_NQH + DF_NKVH = 40, DF_BLOCK = 16), Block: 32.
__global__ void __launch_bounds__(32)
k_df_blk_qkv_prep(
    const float* __restrict__ part_q, const half* __restrict__ svh_q,
    const float* __restrict__ part_k, const half* __restrict__ svh_k,
    const float* __restrict__ part_v, const half* __restrict__ svh_v,
    const uint16_t* __restrict__ qn_w, const uint16_t* __restrict__ kn_w,
    half* __restrict__ q_f16, half* __restrict__ bk_f16, half* __restrict__ bv_f16,
    int sp_q, int sp_kv, const DfStepParams* __restrict__ d_dp) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos  = d_dp->pos0 + m;

    auto red = [&](const float* part, const half* svh, int N_dim, int head, int split, float (&out)[4]) {
        const int off = head * DF_HD + lane * 4;
        const size_t sp_stride = (size_t)DF_BLOCK * N_dim;
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        for (int s = 0; s < split; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(part + (size_t)s * sp_stride + (size_t)m * N_dim + off);
            out[0] += pv.x; out[1] += pv.y; out[2] += pv.z; out[3] += pv.w;
        }
        hadamard128_warp(out);
        if (svh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            out[0] *= s0.x; out[1] *= s0.y; out[2] *= s1.x; out[3] *= s1.y;
        }
    };
    auto rope = [&](float (&v)[4]) {
        const int d_base = (lane & 15) * 4;
        const bool hi = (lane >= 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[i], 16);
            const float inv_freq = c_rope_inv_freq[d_base + i];
            float s, c; __sincosf((float)pos * inv_freq, &s, &c);
            v[i] = hi ? (v[i] * c + partner * s) : (v[i] * c - partner * s);
        }
    };

    if (blk < DF_NQH) {
        float q[4];
        red(part_q, svh_q, DF_NQH * DF_HD, blk, sp_q, q);
        float ss = warp_sum(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
        const uint2 qw = *reinterpret_cast<const uint2*>(qn_w + lane * 4);
        q[0] *= inv * bf2f(qw.x & 0xFFFFu); q[1] *= inv * bf2f(qw.x >> 16);
        q[2] *= inv * bf2f(qw.y & 0xFFFFu); q[3] *= inv * bf2f(qw.y >> 16);
        rope(q);
        half2 h0 = __floats2half2_rn(q[0] * ATTN_SCALE, q[1] * ATTN_SCALE);
        half2 h1 = __floats2half2_rn(q[2] * ATTN_SCALE, q[3] * ATTN_SCALE);
        *reinterpret_cast<uint2*>(q_f16 + ((size_t)m * DF_NQH + blk) * DF_HD + lane * 4) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        return;
    }
    const int kh = blk - DF_NQH;
    float k[4], v[4];
    red(part_k, svh_k, DF_KV_DIM, kh, sp_kv, k);
    red(part_v, svh_v, DF_KV_DIM, kh, sp_kv, v);
    float ss = warp_sum(k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
    const uint2 kw = *reinterpret_cast<const uint2*>(kn_w + lane * 4);
    k[0] *= inv * bf2f(kw.x & 0xFFFFu); k[1] *= inv * bf2f(kw.x >> 16);
    k[2] *= inv * bf2f(kw.y & 0xFFFFu); k[3] *= inv * bf2f(kw.y >> 16);
    rope(k);
    half2 hk0 = __floats2half2_rn(k[0], k[1]), hk1 = __floats2half2_rn(k[2], k[3]);
    half2 hv0 = __floats2half2_rn(v[0], v[1]), hv1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(bk_f16 + ((size_t)m * DF_NKVH + kh) * DF_HD + lane * 4) =
        make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
    *reinterpret_cast<uint2*>(bv_f16 + ((size_t)m * DF_NKVH + kh) * DF_HD + lane * 4) =
        make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
}

// DFlash-2 Tensor-Core Split-K Non-Causal Block Attention (Q8_0 SWA-2048 ring + FP16 16-tok block!)
// Streams Q from L1 (__ldg -> ~112 regs vs 167!), separate sK/sV (2 syncs/tile vs 4!), vectorized uint4 Q8_0 loads, __expf -> 4 CTAs/SM!
// Grid: dim3(DF_ATTN_SPL=8, DF_NKVH=8) = 64 CTAs! Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4)
k_df_attn_tc_split(
    const half* __restrict__ q_f16,
    DfKvQ8 kv,
    const half* __restrict__ bk_f16, const half* __restrict__ bv_f16,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po,
    const DfStepParams* __restrict__ d_dp) {
    const int ch   = blockIdx.x;  // 0 .. DF_ATTN_SPL-1
    const int kh   = blockIdx.y;  // 0 .. 7
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;    // 0 .. 3 -> owns tokens [warp*4 .. warp*4+3] x 4 GQA heads = 16 Q-rows!
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3

    const int ctx_len = d_dp->ctx_len;
    const int c_min   = max(0, ctx_len - (DF_SWA - 1));
    const int c_cnt   = max(0, ctx_len - c_min);
    const int total   = c_cnt + DF_BLOCK;

    const int chunk = (total + DF_ATTN_SPL - 1) / DF_ATTN_SPL;
    const int j0_s  = ch * chunk;
    const int j1_s  = min(total, j0_s + chunk);

    // Row mapping within warp: r in 0..15 -> tok = warp*4 + (r >> 2), hloc = r & 3!
    const int tok0 = warp * 4 + (g >> 2);
    const int h0   = g & 3;
    const int tok1 = warp * 4 + ((g + 8) >> 2);
    const int h1   = (g + 8) & 3;

    if (j0_s >= j1_s) {
        if (tig == 0) {
            const size_t b0 = (((size_t)tok0 * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + h0;
            const size_t b1 = (((size_t)tok1 * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + h1;
            pm[b0] = -INFINITY; pl[b0] = 0.0f;
            pm[b1] = -INFINITY; pl[b1] = 0.0f;
        }
        return;
    }

    const int swa0 = max(0, (ctx_len + tok0) - (DF_SWA - 1));
    const int swa1 = max(0, (ctx_len + tok1) - (DF_SWA - 1));

    const half* q0p = q_f16 + ((size_t)tok0 * DF_NQH + kh * DF_GQA + h0) * DF_HD;
    const half* q1p = q_f16 + ((size_t)tok1 * DF_NQH + kh * DF_GQA + h1) * DF_HD;

    // Separate sK (8.7 KB) + sV (10.3 KB) = 19.0 KB -> ONLY 2 __syncthreads()/tile + bank-conflict-free!
    __shared__ half sK[32 * 136];
    __shared__ half sV[128 * 40 + 16];
    auto Ks = [&](int ii, int d) -> half& { return sK[ii * 136 + d]; };
    auto Vs = [&](int d, int ii) -> half& { return sV[d * 40 + ((d >> 4) << 1) + ii]; };

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    const int ii_ld  = tid >> 2;
    const int seg_ld = tid & 3;
    const int d0_ld  = seg_ld * 32;

    for (int k0 = j0_s; k0 < j1_s; k0 += 32) {
        const int cnt = min(32, j1_s - k0);
        // 1. Load BOTH K and V tiles before ONE __syncthreads() (vectorized uint4 Q8_0 loads!)
        {
            half* kdst = &Ks(ii_ld, d0_ld);
            if (ii_ld < cnt) {
                const int j = k0 + ii_ld;
                if (j < c_cnt) {
                    const int slot = (c_min + j) & DF_SWA_MASK;
                    const size_t hidx = (size_t)slot * DF_NKVH + kh;
                    const float ksc = __half2float(__ldg(kv.k_sc + hidx * 4 + seg_ld));
                    const float vsc = __half2float(__ldg(kv.v_sc + hidx * 4 + seg_ld));
                    const uint4* kqp = reinterpret_cast<const uint4*>(kv.k_q8 + hidx * DF_HD + d0_ld);
                    const uint4* vqp = reinterpret_cast<const uint4*>(kv.v_q8 + hidx * DF_HD + d0_ld);
                    half2* kd2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                    for (int g4 = 0; g4 < 2; ++g4) {
                        const uint4 k4 = __ldg(kqp + g4);
                        const uint32_t kws[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = kws[w];
                            kd2[g4 * 8 + w * 2 + 0] = __floats2half2_rn((float)(int8_t)(u & 0xFFu) * ksc, (float)(int8_t)((u >> 8) & 0xFFu) * ksc);
                            kd2[g4 * 8 + w * 2 + 1] = __floats2half2_rn((float)(int8_t)((u >> 16) & 0xFFu) * ksc, (float)(int8_t)(u >> 24) * ksc);
                        }
                        const uint4 v4 = __ldg(vqp + g4);
                        const uint32_t vws[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = vws[w];
                            Vs(d0_ld + g4 * 16 + w * 4 + 0, ii_ld) = __float2half_rn((float)(int8_t)(u & 0xFFu) * vsc);
                            Vs(d0_ld + g4 * 16 + w * 4 + 1, ii_ld) = __float2half_rn((float)(int8_t)((u >> 8) & 0xFFu) * vsc);
                            Vs(d0_ld + g4 * 16 + w * 4 + 2, ii_ld) = __float2half_rn((float)(int8_t)((u >> 16) & 0xFFu) * vsc);
                            Vs(d0_ld + g4 * 16 + w * 4 + 3, ii_ld) = __float2half_rn((float)(int8_t)(u >> 24) * vsc);
                        }
                    }
                } else {
                    const int bi = j - c_cnt;
                    const size_t boff = ((size_t)bi * DF_NKVH + kh) * DF_HD + d0_ld;
                    const uint4* ksrc = reinterpret_cast<const uint4*>(bk_f16 + boff);
                    const uint4* vsrc = reinterpret_cast<const uint4*>(bv_f16 + boff);
#pragma unroll
                    for (int g8 = 0; g8 < 4; ++g8) {
                        reinterpret_cast<uint4*>(kdst)[g8] = ksrc[g8];
                        const uint4 v4 = vsrc[g8];
                        const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const half2 h2 = *reinterpret_cast<const half2*>(&us[u]);
                            Vs(d0_ld + g8 * 8 + u * 2 + 0, ii_ld) = __low2half(h2);
                            Vs(d0_ld + g8 * 8 + u * 2 + 1, ii_ld) = __high2half(h2);
                        }
                    }
                }
            } else {
                ((uint4*)kdst)[0] = make_uint4(0,0,0,0); ((uint4*)kdst)[1] = make_uint4(0,0,0,0);
                ((uint4*)kdst)[2] = make_uint4(0,0,0,0); ((uint4*)kdst)[3] = make_uint4(0,0,0,0);
                const half hz = __float2half(0.0f);
#pragma unroll
                for (int i = 0; i < 32; ++i) Vs(d0_ld + i, ii_ld) = hz;
            }
        }
        __syncthreads();

        // 2. Q * K^T via FP16 TC (streaming Q from L1 __ldg!)
        float s[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d0 = kt * 16 + tig * 2;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0 + 8));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0 + 8));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const half* kp = &Ks(nt * 8 + g, d0);
                mma_f16_16816(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                              q0, q1, q2, q3,
                              *reinterpret_cast<const uint32_t*>(kp), *reinterpret_cast<const uint32_t*>(kp + 8));
            }
        }

        // Mask out-of-range and out-of-SWA positions
        float mb0 = -INFINITY, mb1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = k0 + nt * 8 + tig * 2;
            const int j1 = j0 + 1;
            const bool v0_a = (j0 < j1_s) && (j0 >= c_cnt || (c_min + j0) >= swa0);
            const bool v1_a = (j1 < j1_s) && (j1 >= c_cnt || (c_min + j1) >= swa0);
            const bool v0_b = (j0 < j1_s) && (j0 >= c_cnt || (c_min + j0) >= swa1);
            const bool v1_b = (j1 < j1_s) && (j1 >= c_cnt || (c_min + j1) >= swa1);
            if (!v0_a) s[nt][0] = -INFINITY;
            if (!v1_a) s[nt][1] = -INFINITY;
            if (!v0_b) s[nt][2] = -INFINITY;
            if (!v1_b) s[nt][3] = -INFINITY;
            mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
        const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
        const float corr0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - mn1);
        if (corr0 != 1.0f || corr1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= corr0; o[dt][1] *= corr0; o[dt][2] *= corr1; o[dt][3] *= corr1;
            }
        }
        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = (s[nt][0] == -INFINITY) ? 0.0f : __expf(s[nt][0] - mn0);
            const float e1 = (s[nt][1] == -INFINITY) ? 0.0f : __expf(s[nt][1] - mn0);
            const float e2 = (s[nt][2] == -INFINITY) ? 0.0f : __expf(s[nt][2] - mn1);
            const float e3 = (s[nt][3] == -INFINITY) ? 0.0f : __expf(s[nt][3] - mn1);
            lb0 += e0 + e1; lb1 += e2 + e3;
            const half2 p01 = __floats2half2_rn(e0, e1), p23 = __floats2half2_rn(e2, e3);
            pa[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const uint32_t*>(&p01);
            pa[nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&p23);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        m0 = mn0; l0 = fmaf(l0, corr0, lb0);
        m1 = mn1; l1 = fmaf(l1, corr1, lb1);

        // 3. P * V via FP16 TC (sV already loaded -> only 2 syncs/tile!)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const half* vp = &Vs(dt * 8 + g, 0);
            mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                          *reinterpret_cast<const uint32_t*>(vp + tig * 2), *reinterpret_cast<const uint32_t*>(vp + 8 + tig * 2));
            mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                          *reinterpret_cast<const uint32_t*>(vp + 16 + tig * 2), *reinterpret_cast<const uint32_t*>(vp + 24 + tig * 2));
        }
        __syncthreads();
    }

    const size_t b0 = (((size_t)tok0 * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + h0;
    const size_t b1 = (((size_t)tok1 * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + h1;
    if (tig == 0) {
        pm[b0] = m0; pl[b0] = l0;
        pm[b1] = m1; pl[b1] = l1;
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tig * 2;
        po[b0 * DF_HD + d0] = o[dt][0]; po[b0 * DF_HD + d0 + 1] = o[dt][1];
        po[b1 * DF_HD + d0] = o[dt][2]; po[b1 * DF_HD + d0 + 1] = o[dt][3];
    }
}

inline void launch_df_attn_tc_split(
    cudaStream_t st, const half* q_f16, DfKvQ8 kv, const half* bk_f16, const half* bv_f16,
    float* pm, float* pl, float* po, const DfStepParams* d_dp) {
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(k_df_attn_tc_split, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    k_df_attn_tc_split<<<dim3(DF_ATTN_SPL, DF_NKVH), 128, 0, st>>>(q_f16, kv, bk_f16, bv_f16, pm, pl, po, d_dp);
}

// Combine DFlash-2 split-K attention + rotate for o_proj -> o_xrot_f16[16, 4096]!
// Grid: dim3(DF_NQH=32, DF_BLOCK=16), Block: 32.
__global__ void __launch_bounds__(32)
k_df_attn_merge_rot(
    const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
    const half* __restrict__ o_suh, half* __restrict__ o_xrot_f16) {
    const int hh   = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int kh   = hh / DF_GQA;
    const int hloc = hh % DF_GQA;
    const int off  = hh * DF_HD + lane * 4;

    float mx = -INFINITY;
    for (int ch = 0; ch < DF_ATTN_SPL; ++ch) {
        const size_t pi = (((size_t)m * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + hloc;
        mx = fmaxf(mx, pm[pi]);
    }
    float ls = 0.0f;
    float o[4] = {0,0,0,0};
    for (int ch = 0; ch < DF_ATTN_SPL; ++ch) {
        const size_t pi = (((size_t)m * DF_NKVH + kh) * DF_ATTN_SPL + ch) * DF_GQA + hloc;
        const float mval = pm[pi];
        if (mval == -INFINITY) continue;
        const float f = expf(mval - mx);
        ls = fmaf(pl[pi], f, ls);
        const float4 pv = *reinterpret_cast<const float4*>(po + pi * DF_HD + lane * 4);
        o[0] = fmaf(pv.x, f, o[0]); o[1] = fmaf(pv.y, f, o[1]);
        o[2] = fmaf(pv.z, f, o[2]); o[3] = fmaf(pv.w, f, o[3]);
    }
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    o[0] *= inv; o[1] *= inv; o[2] *= inv; o[3] *= inv;
    if (o_suh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(o_suh + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        o[0] *= s0.x; o[1] *= s0.y; o[2] *= s1.x; o[3] *= s1.y;
    }
    hadamard128_warp(o);
    store_xrot_f16(o_xrot_f16 + (size_t)m * (DF_NQH * DF_HD), off, o);
}

// ============================================================================
// 3. 1-Bit Lloyd-Max Block-Screen Draft Head + Exact 6-bpw EXL3 Rescore (~0.40 ms!)
// ============================================================================

// Step 3a: Rotate df_h_f32[1..15, DIM] with lm_head.suh + H_128 -> writes BOTH:
//   (1) lm_xrot_f16[0..14, DIM] (pre-permuted MMA FP16 for exact 6-bpw rescore!)
//   (2) x_s8[0..15, DIM] (exact per-row INT8 [-127..127], row 15 zeroed) + x_sum_q[0..15] for INT8 TC 1-bit screen!
// Grid: 16 (slots 0..14 active, slot 15 zero-filled), Block: 256 (8 warps, 26.6 KB SMEM).
__global__ void __launch_bounds__(256)
k_df_prep_1b_and_f16(
    const float* __restrict__ df_h_f32,   // [DF_BLOCK, DIM] (we use rows 1..15!)
    const half*  __restrict__ lm_suh,     // [DIM]
    half*        __restrict__ lm_xrot,    // [DF_SLOTS, DIM]
    int8_t*      __restrict__ x_s8,       // [16, DIM]
    float*       __restrict__ x_sum_q) {  // [16]
    const int slot = blockIdx.x;  // 0 .. 15
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (slot >= DF_SLOTS) {
        uint4* dst = reinterpret_cast<uint4*>(x_s8 + (size_t)slot * DIM);
        for (int i = tid; i < (DIM >> 4); i += 256) dst[i] = make_uint4(0, 0, 0, 0);
        if (tid == 0) x_sum_q[slot] = 0.0f;
        return;
    }

    __shared__ float s_rot[DIM];
    __shared__ float sh[8];

    // 1. Multiply suh + H_128 -> store into lm_xrot AND s_rot + find row absmax
    float am = 0.0f;
    for (int blk = warp; blk < (DIM / 128); blk += 8) {
        const int k0 = blk * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(df_h_f32 + (size_t)(slot + 1) * DIM + k0);
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (lm_suh) {
            const uint2 shv = *reinterpret_cast<const uint2*>(lm_suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(lm_xrot + (size_t)slot * DIM, k0, v);
        s_rot[k0 + 0] = v[0]; s_rot[k0 + 1] = v[1]; s_rot[k0 + 2] = v[2]; s_rot[k0 + 3] = v[3];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    am = warp_max(am);
    if (lane == 0) sh[warp] = am;
    __syncthreads();
    float row_max = 0.0f;
    for (int i = 0; i < 8; ++i) row_max = fmaxf(row_max, sh[i]);
    __syncthreads();
    const float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;

    // 2. Quantize s_rot[0..DIM-1] -> exact INT8 [-127..127] + sum(q) for mma_s8_16832 1-bit block-screen!
    float my_qsum = 0.0f;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_s8 + (size_t)slot * DIM);
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const float4 rv = reinterpret_cast<const float4*>(s_rot)[i];
        int q0 = max(-127, min(127, __float2int_rn(rv.x * inv)));
        int q1 = max(-127, min(127, __float2int_rn(rv.y * inv)));
        int q2 = max(-127, min(127, __float2int_rn(rv.z * inv)));
        int q3 = max(-127, min(127, __float2int_rn(rv.w * inv)));
        my_qsum += (float)(q0 + q1 + q2 + q3);
        dst_u32[i] = ((uint32_t)(uint8_t)(int8_t)q0)
                   | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                   | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                   | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
    const float sum_q = block_sum_256(my_qsum, sh);
    if (tid == 0) x_sum_q[slot] = sum_q;
}

// Step 3b: INT8 Tensor Core 1-Bit Block-Screen across ALL 202,048 vocab x ALL 15 draft slots in ~0.22 ms!!
// Uses exact 2-instruction bit-expand `(nib * 0x00204081u) & 0x01010101u` -> mma_s8_16832 (350+ TOPS, 100% BW bound!)
// Grid: LM_NBLKS (1579), Block: 256 (8 warps = 128 vocab rows/CTA, 8.5 KB SMEM -> 6 CTAs/SM!).
__global__ void __launch_bounds__(256, 4)
k_df_1b_block_screen(
    const uint32_t* __restrict__ w1b,     // [LM_NBLKS, DF_K_U32/2, 256] (2 K-pairs packed per u32!)
    const half*     __restrict__ sc1b,    // [VOCAB_PAD]
    const int8_t*   __restrict__ x_s8,    // [16, DIM]
    const float*    __restrict__ x_sum_q, // [16]
    float*          __restrict__ blk_sc) {// [DF_SLOTS, LM_NBLKS]
    const int blk   = blockIdx.x;   // 0 .. 1578
    const int tid   = threadIdx.x;  // 0 .. 255
    const int warp  = tid >> 5;     // 0 .. 7 (16 vocab rows/warp)
    const int lane  = tid & 31;
    const int group = lane >> 2;    // 0 .. 7
    const int tid4  = lane & 3;     // 0 .. 3

    // 2-stage cp.async.ca double-buffered sX (16.9 KB SMEM -> 4+ CTAs/SM) + evict-first ldg_ef_u32 for 160 MB w1b!
    constexpr int KP_CH   = 16;
    constexpr int S_STR   = 132;
    constexpr int N_CH    = DF_K_U32 / KP_CH;  // 208 / 16 = 13 exact!
    __shared__ __align__(16) uint32_t sX[2][16][S_STR];
    __shared__ float    s_sumq[16];
    if (tid < 16) s_sumq[tid] = x_sum_q[tid];

    int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
    int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;

    auto unpack4 = [](uint32_t nib) -> uint32_t {
        return (nib * 0x00204081u) & 0x01010101u;
    };

    auto issue_x = [&](int buf, int ch) {
        if (ch < N_CH) {
            const int k_byte = ch * KP_CH * 32;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 256;   // 0 .. 511
                const int s   = idx >> 5;        // 0 .. 15
                const int u4  = idx & 31;        // 0 .. 31
                cpa16_ca(&sX[buf][s][u4 * 4], x_s8 + (size_t)s * DIM + k_byte + u4 * 16, true);
            }
        }
        cpa_commit();
    };

    issue_x(0, 0);
    const uint32_t* wblk = w1b + (size_t)blk * (DF_K_U32 >> 1) * 256;
    for (int ch = 0; ch < N_CH; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;
        cpa_wait<0>();
        __syncthreads();
        issue_x(nxt, ch + 1);

        const int sp0 = (ch * KP_CH) >> 1;
#pragma unroll
        for (int lsp = 0; lsp < (KP_CH >> 1); ++lsp) {
            const uint32_t w2 = ldg_ef_u32(wblk + (size_t)(sp0 + lsp) * 256 + tid);
            // Even K-pair (lp = lsp*2)
            {
                const uint32_t lp = lsp * 2;
                const uint32_t a0 = unpack4(w2 & 0xFu);
                const uint32_t a1 = unpack4((w2 >> 4) & 0xFu);
                const uint32_t a2 = unpack4((w2 >> 8) & 0xFu);
                const uint32_t a3 = unpack4((w2 >> 12) & 0xFu);
                const uint32_t b00 = sX[cur][group    ][lp * 8 + tid4];
                const uint32_t b01 = sX[cur][group    ][lp * 8 + tid4 + 4];
                const uint32_t b10 = sX[cur][group + 8][lp * 8 + tid4];
                const uint32_t b11 = sX[cur][group + 8][lp * 8 + tid4 + 4];
                mma_s8_16832(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                mma_s8_16832(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }
            // Odd K-pair (lp = lsp*2 + 1)
            {
                const uint32_t lp = lsp * 2 + 1;
                const uint32_t w1 = w2 >> 16;
                const uint32_t a0 = unpack4(w1 & 0xFu);
                const uint32_t a1 = unpack4((w1 >> 4) & 0xFu);
                const uint32_t a2 = unpack4((w1 >> 8) & 0xFu);
                const uint32_t a3 = unpack4((w1 >> 12) & 0xFu);
                const uint32_t b00 = sX[cur][group    ][lp * 8 + tid4];
                const uint32_t b01 = sX[cur][group    ][lp * 8 + tid4 + 4];
                const uint32_t b10 = sX[cur][group + 8][lp * 8 + tid4];
                const uint32_t b11 = sX[cur][group + 8][lp * 8 + tid4 + 4];
                mma_s8_16832(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                mma_s8_16832(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }
        }
    }
    cpa_wait<0>();

    // Compute per-row scores and reduce max across ALL 128 rows for ALL 15 slots in ONE __syncthreads()!
    const int n0 = blk * 128 + warp * 16 + group;
    const int n1 = n0 + 8;
    const float sc0 = (n0 < VOCAB) ? __half2float(sc1b[n0]) : 0.0f;
    const float sc1 = (n1 < VOCAB) ? __half2float(sc1b[n1]) : 0.0f;
    const bool v0 = (n0 < VOCAB), v1 = (n1 < VOCAB);

    const int s0 = tid4 * 2, s1 = s0 + 1, s2 = s0 + 8, s3 = s1 + 8;
    auto eval_max2 = [&](int32_t lo, int32_t hi, int s) -> float {
        const float sq = s_sumq[s];
        const float a = v0 ? (sc0 * (2.0f * (float)lo - sq)) : -INFINITY;
        const float b = v1 ? (sc1 * (2.0f * (float)hi - sq)) : -INFINITY;
        float m = fmaxf(a, b);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        return m;
    };
    const float m0 = eval_max2(d00, d02, s0);
    const float m1 = eval_max2(d01, d03, s1);
    const float m2 = eval_max2(d10, d12, s2);
    const float m3 = eval_max2(d11, d13, s3);

    __shared__ float sMax[8][16];
    if (group == 0) {
        sMax[warp][s0] = m0;
        sMax[warp][s1] = m1;
        sMax[warp][s2] = m2;
        sMax[warp][s3] = m3;
    }
    __syncthreads();
    if (tid < DF_SLOTS) {
        float bm = sMax[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, sMax[w][tid]);
        blk_sc[(size_t)tid * LM_NBLKS + blk] = bm;
    }
}

// Step 3c: Register-cached exact Top-R 128-vocab block picker! Grid: DF_SLOTS (15), Block: 256.
// Loads all 1579 scores ONCE into 7 regs/thread -> ZERO global reads & ZERO O(R^2) skip loop (~15 us)!
__global__ void __launch_bounds__(256)
k_df_pick_topR_blocks(const float* __restrict__ blk_sc, int32_t* __restrict__ top_blks, int R) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* row = blk_sc + (size_t)s * LM_NBLKS;

    float lv[7];
    int32_t li[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int idx = tid + j * 256;
        li[j] = idx;
        lv[j] = (idx < LM_NBLKS) ? row[idx] : -INFINITY;
    }

    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t s_win;

    for (int r = 0; r < R; ++r) {
        float bv = -INFINITY;
        int32_t bi = 0;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (lv[j] > bv) { bv = lv[j]; bi = li[j]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? sv[lane] : -INFINITY;
            bi = (lane < 8) ? si[lane] : 0;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win = bi;
                top_blks[(size_t)s * R + r] = bi;
            }
        }
        __syncthreads();
        const int32_t win = s_win;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (li[j] == win) lv[j] = -INFINITY;
        }
    }
}

// Step 3c2: Deduplicate top-R blocks across all 15 slots in round-robin priority order -> U unique blocks!
// Grid: 1, Block: 256 (< 5 us!).
__global__ void __launch_bounds__(256)
k_df_dedup_union_blocks(const int32_t* __restrict__ top_blks, int R, int32_t* __restrict__ union_blks, int U) {
    __shared__ uint8_t seen[LM_NBLKS];
    for (int i = threadIdx.x; i < LM_NBLKS; i += 256) seen[i] = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        int cnt = 0;
        for (int r = 0; r < R && cnt < U; ++r) {
            for (int s = 0; s < DF_SLOTS && cnt < U; ++s) {
                const int b = top_blks[(size_t)s * R + r];
                if (b >= 0 && b < LM_NBLKS && !seen[b]) {
                    seen[b] = 1;
                    union_blks[cnt++] = b;
                }
            }
        }
        for (int b = 0; cnt < U && b < LM_NBLKS; ++b) {
            if (!seen[b]) { seen[b] = 1; union_blks[cnt++] = b; }
        }
    }
}

// Step 3d: EXACT 6.0-bpw EXL3 Union Rescore lives in mg2_gemm.cu (called via run_df_rescore_union!)

// Step 3e: Register-cached exact Top-16 candidate picker from U*8 rescored logits (<= 1,280 candidates -> ~6 us!).
// Grid: DF_SLOTS (15), Block: 256 (6 regs/thread covers up to 1,536 candidates -> ZERO global re-reads!).
__global__ void __launch_bounds__(256)
k_df_top16_rescore(const float* __restrict__ cand_val, const int32_t* __restrict__ cand_id,
                   int32_t* __restrict__ out_cids, float* __restrict__ out_cvals, int n_cand) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float*   vr = cand_val + (size_t)s * n_cand;
    const int32_t* ir = cand_id  + (size_t)s * n_cand;

    float   lv[6];
    int32_t li[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int idx = tid + j * 256;
        if (idx < n_cand) { lv[j] = vr[idx]; li[j] = ir[idx]; }
        else              { lv[j] = -INFINITY; li[j] = 0; }
    }

    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t s_win;

    for (int k = 0; k < DF_SEL_TOPK; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? sv[lane] : -INFINITY;
            bi = (lane < 8) ? si[lane] : 0;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win = bi;
                out_cids[(size_t)s * DF_SEL_TOPK + k]  = bi;
                out_cvals[(size_t)s * DF_SEL_TOPK + k] = bv;
            }
        }
        __syncthreads();
        const int32_t win = s_win;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            if (li[j] == win) lv[j] = -INFINITY;
        }
    }
}

// Compact accepted DFlash-2 BF16 taps along CommitPath in-place! Grid: dim3(DF_TAPS * DIM / 256), Block: 256.
__global__ void __launch_bounds__(256)
k_mg2_compact_taps(uint16_t* __restrict__ taps_bf16, CommitPath path) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int total = DF_TAPS * DIM;
    if (d >= total) return;
    for (int k = 0; k < path.n; ++k) {
        const int src = path.node[k];
        if (src == k) continue;
        taps_bf16[(size_t)k * total + d] = taps_bf16[(size_t)src * total + d];
    }
}

// Convert BF16 taps [n, 5*DIM] -> rotated FP16 xrot for DFlash-2 `fc` ([n, 33280])!
// Grid: dim3((DF_TAPS * DIM) / 128, M_stride), Block: 32.
__global__ void __launch_bounds__(32)
k_df_taps_to_xrot_f16(const uint16_t* __restrict__ taps_bf16, const half* __restrict__ fc_suh,
                      half* __restrict__ xrot_f16, int n_fixed, const DfInjParams* __restrict__ d_ip = nullptr) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int n_live = d_ip ? d_ip->n_live : n_fixed;
    if (m >= n_live) return;
    const int lane = threadIdx.x;
    constexpr int K_FC = DF_TAPS * DIM;
    const int k0 = blk * 128 + lane * 4;
    const uint2 tb = *reinterpret_cast<const uint2*>(taps_bf16 + (size_t)m * K_FC + k0);
    float v[4] = {bf2f(tb.x & 0xFFFFu), bf2f(tb.x >> 16), bf2f(tb.y & 0xFFFFu), bf2f(tb.y >> 16)};
    if (fc_suh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(fc_suh + k0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }
    hadamard128_warp(v);
    store_xrot_f16(xrot_f16 + (size_t)m * K_FC, k0, v);
}

// ============================================================================
// 4. Host-Side O(1) 4-Gram Suffix Index + M=16/24/32 Speculative Tree Builder
//    Runs in < 0.05 ms on CPU with zero GPU VRAM!
// ============================================================================

struct SuffixIndex {
    static constexpr uint32_t HASH_SZ   = 1u << 17;  // 131,072 entries (512 KB, fits in L2!)
    static constexpr uint32_t HASH_MASK = HASH_SZ - 1;

    std::vector<int32_t> hist;
    std::vector<int32_t> table;

    SuffixIndex() : table(HASH_SZ, -1) { hist.reserve(32768); }

    void reset() {
        hist.clear();
        std::fill(table.begin(), table.end(), -1);
    }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B185EBCA87ull;
        h ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4Full;
        h = (h ^ (h >> 27)) * 0x165667B19E3779F9ull;
        h ^= (uint64_t)(uint32_t)c * 0x85EBCA77C2B2AE63ull;
        h = (h ^ (h >> 31)) * 0x9E3779B185EBCA87ull;
        h ^= (uint64_t)(uint32_t)d;
        return (uint32_t)((h ^ (h >> 32)) & HASH_MASK);
    }

    void push(int32_t tok) {
        const int idx = (int)hist.size();
        hist.push_back(tok);
        if (idx >= 3) {
            const uint32_t h = hash4(hist[idx - 3], hist[idx - 2], hist[idx - 1], hist[idx]);
            table[h] = idx;  // most recent occurrence wins!
        }
    }

    void push_many(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) push(toks[i]);
    }

    // Look up 4-gram (t0, t1, t2, t3) in history -> returns index p of t3 (match if p >= 3 && p+1 < hist.size()), else -1!
    int find_match(int32_t t0, int32_t t1, int32_t t2, int32_t t3) const {
        const int n = (int)hist.size();
        if (n < 5) return -1;
        const int p = table[hash4(t0, t1, t2, t3)];
        if (p >= 3 && p + 1 < n && hist[p] == t3 && hist[p - 1] == t2 && hist[p - 2] == t1 && hist[p - 3] == t0) {
            return p;
        }
        return -1;
    }
};

struct SpecTreePlan {
    Tree32  tree{};
    int32_t toks[MAX_VER]       = {};
    int32_t parent[MAX_VER]     = {};
    float   node_q[MAX_VER]     = {};  // conditional draft prob q(tok | parent) for exact stochastic verify!
    int32_t children[MAX_VER][DF_SEL_TOPK] = {};
    int32_t n_children[MAX_VER] = {};
    int32_t n_grafted           = 0;   // diagnostic: how many nodes were grafted by suffix match
};

static inline float h_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Build M=16/24/32 Best-First Speculative Tree + O(1) 4-Gram Suffix Grafting!
static inline void build_spec_tree(
    int anchor_tok, int tree_width, int max_depth_limit,
    const int32_t* cids, const float* cvals, const float* gates,  // [DF_SLOTS, ...] (slots 0..14 -> depths 1..15)
    const uint16_t* pred_cb, const uint16_t* succ_cb,
    const SuffixIndex* suffix_idx, bool enable_suffix,
    float beta, int u_scale_mode, SpecTreePlan* out) {
    *out = {};
    const int W = std::max(1, std::min(MAX_VER, tree_width));
    const int max_d = std::max(0, std::min(TREE_DEPTH - 1, max_depth_limit));

    // Node 0 = anchor token at depth 0
    out->toks[0]          = anchor_tok;
    out->parent[0]        = -1;
    out->node_q[0]        = 1.0f;
    out->tree.depth[0]    = 0;
    out->tree.anc_mask[0] = 1u;
    out->tree.anc[0][0]   = 0;
    int n_nodes = 1;

    if (W <= 1 || max_d <= 0) {
        out->tree.n_nodes = 1;
        return;
    }

    struct Cand {
        float   logp;
        float   cond_q;
        int32_t par;
        int32_t tok;
        bool operator<(const Cand& o) const { return logp < o.logp; }
    };
    std::priority_queue<Cand> pq;

    float node_logp[MAX_VER] = {};
    node_logp[0] = 0.0f;

    auto expand_node = [&](int u) {
        const int d = out->tree.depth[u];
        if (d >= DF_SLOTS || d >= max_d) return;
        const int prev_tok = out->toks[u];
        const int32_t* cid_row = cids  + (size_t)d * DF_SEL_TOPK;
        const float*   u_row   = cvals + (size_t)d * DF_SEL_TOPK;
        const float*   g_row   = gates + (size_t)(d + 1) * DF_SEL_RANK;
        const uint16_t* pred   = pred_cb + (size_t)prev_tok * DF_SEL_RANK;

        alignas(32) float cond[DF_SEL_RANK];
#if defined(__AVX2__)
        for (int r = 0; r < DF_SEL_RANK; r += 8) {
            __m128i p16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pred + r));
            __m256  pf  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(p16), 16));
            __m256  gf  = _mm256_loadu_ps(g_row + r);
            _mm256_store_ps(cond + r, _mm256_mul_ps(pf, gf));
        }
#else
        for (int r = 0; r < DF_SEL_RANK; ++r) cond[r] = h_bf2f(pred[r]) * g_row[r];
#endif

        float sc[DF_SEL_TOPK];
        float mx = -1e30f;
        for (int k = 0; k < DF_SEL_TOPK; ++k) {
            const uint16_t* succ = succ_cb + (size_t)cid_row[k] * DF_SEL_RANK;
            float dot = 0.0f;
#if defined(__AVX2__)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int r = 0; r < DF_SEL_RANK; r += 32) {
                __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(succ + r +  0))), 16));
                __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(succ + r +  8))), 16));
                __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(succ + r + 16))), 16));
                __m256 s3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(succ + r + 24))), 16));
                a0 = _mm256_fmadd_ps(_mm256_load_ps(cond + r +  0), s0, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(cond + r +  8), s1, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(cond + r + 16), s2, a2);
                a3 = _mm256_fmadd_ps(_mm256_load_ps(cond + r + 24), s3, a3);
            }
            __m256 sum8 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            __m128 lo4  = _mm256_castps256_ps128(sum8);
            __m128 hi4  = _mm256_extractf128_ps(sum8, 1);
            __m128 s4   = _mm_add_ps(lo4, hi4);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            dot = _mm_cvtss_f32(s4);
#else
            for (int r = 0; r < DF_SEL_RANK; ++r) dot += cond[r] * h_bf2f(succ[r]);
#endif
            float uv = u_row[k];
            if (u_scale_mode == 1)      uv = uv * OUT_MULT;
            else if (u_scale_mode == 2) uv = LOGIT_CAP * tanhf(uv * (OUT_MULT / LOGIT_CAP));
            sc[k] = uv + dot;
            if (sc[k] > mx) mx = sc[k];
        }
        float sum = 0.0f;
        float q[DF_SEL_TOPK];
        for (int k = 0; k < DF_SEL_TOPK; ++k) {
            q[k] = expf((sc[k] - mx) * beta);
            sum += q[k];
        }
        const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int k = 0; k < DF_SEL_TOPK; ++k) {
            q[k] *= inv_s;
            if (q[k] > 1e-4f) {
                pq.push(Cand{node_logp[u] + logf(q[k]), q[k], u, cid_row[k]});
            }
        }
    };

    // First, build the greedy 15-token spine (or reserve grafting room if W > 16 and suffix matches!)
    // Actually: let's expand best-first up to `df_budget` nodes, checking whether the top depth-15 leaf triggers a suffix graft!
    // Always guarantee the top depth-15 spine is explored if `W >= 16`:
    expand_node(0);

    // Single unified best-first loop up to W nodes; the first time ANY depth-15 leaf is reached while
    // n_nodes < W and suffix grafting is enabled, immediately check O(1) 4-gram suffix match and graft up to 12 tokens!
    // Guarantees W=24/32 is ALWAYS a strict superset of W=16 when no suffix match occurs!
    bool tried_graft = false;
    const bool can_graft = (enable_suffix && suffix_idx && W > 16 && max_d > 15);

    auto add_child = [&](int par, int tok, float logp, float cond_q) -> int {
        const int u = n_nodes++;
        const int d = out->tree.depth[par] + 1;
        out->toks[u]          = tok;
        out->parent[u]        = par;
        out->node_q[u]        = cond_q;
        node_logp[u]          = logp;
        out->tree.depth[u]    = d;
        out->tree.anc_mask[u] = out->tree.anc_mask[par] | (1u << u);
        for (int i = 0; i < d; ++i) out->tree.anc[u][i] = out->tree.anc[par][i];
        out->tree.anc[u][d]   = (uint8_t)u;
        const int nc = out->n_children[par];
        if (nc < DF_SEL_TOPK) out->children[par][nc] = u;
        out->n_children[par] = nc + 1;
        return u;
    };

    while (n_nodes < W && !pq.empty()) {
        Cand c = pq.top(); pq.pop();
        bool dup = false;
        for (int i = 0; i < out->n_children[c.par]; ++i) {
            if (out->toks[out->children[c.par][i]] == c.tok) { dup = true; break; }
        }
        if (dup) continue;
        const int u = add_child(c.par, c.tok, c.logp, c.cond_q);
        if (can_graft && !tried_graft && out->tree.depth[u] == DF_SLOTS && n_nodes < W) {
            tried_graft = true;
            const int t3 = out->toks[u];
            const int p2 = out->parent[u];
            const int p1 = (p2 >= 0) ? out->parent[p2] : -1;
            const int p0 = (p1 >= 0) ? out->parent[p1] : -1;
            if (p0 >= 0) {
                int match_pos = suffix_idx->find_match(out->toks[p0], out->toks[p1], out->toks[p2], t3);
                if (match_pos >= 0) {
                    int cur_par = u;
                    int cur_pos = match_pos + 1;
                    const int g_lim = std::min(W, n_nodes + 12);
                    while (n_nodes < g_lim && out->tree.depth[cur_par] < max_d && cur_pos < (int)suffix_idx->hist.size()) {
                        const int gtok = suffix_idx->hist[cur_pos++];
                        cur_par = add_child(cur_par, gtok, node_logp[cur_par] - 0.05f, 0.95f);
                        out->n_grafted++;
                    }
                }
            }
        }
        expand_node(u);
    }

    out->tree.n_nodes = n_nodes;
}

}  // namespace mg2
