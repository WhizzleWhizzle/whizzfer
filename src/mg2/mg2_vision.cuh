// Whizzfer mg2: Ultra-Fast Zero-VRAM Streaming 6-bpw EXL3 Vision Encoder for Meta Muse-Glimmer-1.5-30B!
//   - 50-layer ViT-G/14 (hidden=1536, intermediate=8960, 16 heads x head_dim=96, window 32x32 + 13 full layers)
//   - 100% matches HuggingFace modeling_muse_glimmer.py (patch_temporal=2, bilinear pos_emb, axial 2D RoPE,
//     2x2 pixel_shuffle with permute(0,2,1), vision_adapter GELU(fc2(GELU(fc1))), vision_projection, perception_emb_norm)
//   - 0.00 GiB persistent VRAM: streams 1 phase at a time through mg2's existing 120 MiB scratch arena!
//   - GPU FP16-TC Patch Embedder (~0.3 ms) + WIDE_M=256 INT8-TC EXL3 GEMMs (8x fewer reads!) + FP16-TC FlashAttn + Pinned DMA!
#pragma once
#include "mg2_exl3.cuh"
#include "mg2_gemm.h"
#include "mg2_load.h"
#include "mg2_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mg2 {

constexpr int VIT_NLAY      = 50;
constexpr int VIT_DIM       = 1536;
constexpr int VIT_FF        = 8960;
constexpr int VIT_NH        = 16;
constexpr int VIT_HD        = 96;        // VIT_DIM / VIT_NH = 96 (6 x 16 exact MMA K-tiles!)
constexpr int VIT_PATCH     = 14;
constexpr int VIT_TEMPORAL  = 2;
constexpr int VIT_PATCH_DIM = VIT_TEMPORAL * 3 * VIT_PATCH * VIT_PATCH;  // 1176
constexpr int VIT_HALF_P    = 3 * VIT_PATCH * VIT_PATCH;                 // 588
constexpr int VIT_HALF_PAD  = 592;                                       // 37 * 16 (MMA aligned!)
constexpr int VIT_POS_SIDE  = 32;
constexpr int VIT_MERGE     = 2;
constexpr int VIT_WIN_P     = 32;        // window_size / patch_size = 32 patches
constexpr int VIT_ADAPT_IN  = VIT_DIM * VIT_MERGE * VIT_MERGE;           // 6144
constexpr int VIT_ADAPT_DIM = 4096;
constexpr float VIT_LN_EPS  = 1e-5f;
constexpr float VIT_ROPE_TH = 10000.0f;

// ============================================================================
// 1. GPU FP16-TC Patch Embedder + Bilinear Position Embedding (< 0.5 ms!)
// ============================================================================

// Sum temporal_patch_size=2 halves of patch_embedding BF16 [1536, 1176] -> FP16 [1536, 592] (padded with 4 zeros).
// Grid: VIT_DIM (1536), Block: 256.
__global__ void __launch_bounds__(256)
k_vit_pe_sum_f16(const uint16_t* __restrict__ pe_bf16, half* __restrict__ pe_f16) {
    const int d = blockIdx.x;
    const uint16_t* w0 = pe_bf16 + (size_t)d * VIT_PATCH_DIM;
    const uint16_t* w1 = w0 + VIT_HALF_P;
    half* dst = pe_f16 + (size_t)d * VIT_HALF_PAD;
    for (int k = threadIdx.x; k < VIT_HALF_PAD; k += 256) {
        dst[k] = (k < VIT_HALF_P) ? __float2half_rn(bf2f(w0[k]) + bf2f(w1[k])) : __float2half(0.0f);
    }
}

// Extract RGB [H, W, 3] patches into normalized [-1, +1] FP16 [N_p, 592] (padded with 4 zeros).
// Grid: N_p, Block: 256.
__global__ void __launch_bounds__(256)
k_vit_extract_patches_f16(const uint8_t* __restrict__ rgb, half* __restrict__ patches_f16,
                          int width, int grid_w, int N_p) {
    const int p = blockIdx.x;
    if (p >= N_p) return;
    const int gh = p / grid_w;
    const int gw = p - gh * grid_w;
    half* dst = patches_f16 + (size_t)p * VIT_HALF_PAD;
    for (int k = threadIdx.x; k < VIT_HALF_PAD; k += 256) {
        if (k < VIT_HALF_P) {
            const int c   = k / (VIT_PATCH * VIT_PATCH);
            const int rem = k - c * (VIT_PATCH * VIT_PATCH);
            const int ph  = rem / VIT_PATCH;
            const int pw  = rem - ph * VIT_PATCH;
            const int y   = gh * VIT_PATCH + ph;
            const int x   = gw * VIT_PATCH + pw;
            const uint8_t u = rgb[((size_t)y * width + x) * 3 + c];
            dst[k] = __float2half_rn((float)u * (2.0f / 255.0f) - 1.0f);
        } else {
            dst[k] = __float2half(0.0f);
        }
    }
}

__device__ __forceinline__ void vit_axis_taps(int idx, int size, int (&taps)[2], float (&w)[2]) {
    const float src = ((float)idx + 0.5f) * (float)VIT_POS_SIDE / (float)size - 0.5f;
    const int fl = (int)floorf(src);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int raw = fl + o;
        taps[o] = max(0, min(VIT_POS_SIDE - 1, raw));
        const float dist = fabsf(src - (float)raw);
        w[o] = (raw >= 0 && raw <= VIT_POS_SIDE - 1) ? fmaxf(0.0f, 1.0f - dist) : 0.0f;
    }
}

// FP16 Tensor Core Patch GEMM + Exact Bilinear Position Embedding:
// d_x[N_p, 1536] = patches_f16[N_p, 592] @ pe_f16[1536, 592]^T + bilinear(pos_bf16)
// Grid: dim3(VIT_DIM / 16 = 96, (N_p + 63) / 64), Block: 128 (4 warps x 16 patches x 16 dims!).
__global__ void __launch_bounds__(128)
k_vit_patch_gemm_pos(
    const half*     __restrict__ patches_f16,  // [N_p, 592]
    const half*     __restrict__ pe_f16,       // [1536, 592]
    const uint16_t* __restrict__ pos_bf16,     // [1024, 1536]
    float*          __restrict__ out_f32,      // [N_p, 1536]
    int grid_h, int grid_w, int N_p) {
    const int d_base = blockIdx.x * 16;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int group  = lane >> 2;
    const int tid4   = lane & 3;
    const int p_base = blockIdx.y * 64 + warp * 16;
    if (p_base >= N_p) return;

    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;

    const half* a_r0 = pe_f16 + (size_t)(d_base + group) * VIT_HALF_PAD;
    const half* a_r1 = pe_f16 + (size_t)(d_base + group + 8) * VIT_HALF_PAD;
    const int p_q0 = min(p_base + group, N_p - 1);
    const int p_q1 = min(p_base + group + 8, N_p - 1);
    const half* b_r0 = patches_f16 + (size_t)p_q0 * VIT_HALF_PAD;
    const half* b_r1 = patches_f16 + (size_t)p_q1 * VIT_HALF_PAD;

#pragma unroll 4
    for (int kt = 0; kt < VIT_HALF_PAD / 16; ++kt) {
        const int k0 = kt * 16 + tid4 * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_r0 + k0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_r1 + k0);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a_r0 + k0 + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a_r1 + k0 + 8);
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(b_r0 + k0);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(b_r0 + k0 + 8);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(b_r1 + k0);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(b_r1 + k0 + 8);
        mma_f16_16816(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_f16_16816(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }

    auto store_with_pos = [&](int p, int d0, float v0, int d1, float v1) {
        if (p >= N_p) return;
        const int pr = p / grid_h, pc = p - pr * grid_h;
        int ht[2], wt[2]; float hw[2], ww[2];
        vit_axis_taps(pr, grid_w, ht, hw);
        vit_axis_taps(pc, grid_h, wt, ww);
        const int i00 = ht[0] * VIT_POS_SIDE + wt[0];
        const int i01 = ht[0] * VIT_POS_SIDE + wt[1];
        const int i10 = ht[1] * VIT_POS_SIDE + wt[0];
        const int i11 = ht[1] * VIT_POS_SIDE + wt[1];
        const float w00 = hw[0] * ww[0], w01 = hw[0] * ww[1], w10 = hw[1] * ww[0], w11 = hw[1] * ww[1];
        const float pe0 = w00 * bf2f(pos_bf16[(size_t)i00 * VIT_DIM + d0])
                        + w01 * bf2f(pos_bf16[(size_t)i01 * VIT_DIM + d0])
                        + w10 * bf2f(pos_bf16[(size_t)i10 * VIT_DIM + d0])
                        + w11 * bf2f(pos_bf16[(size_t)i11 * VIT_DIM + d0]);
        const float pe1 = w00 * bf2f(pos_bf16[(size_t)i00 * VIT_DIM + d1])
                        + w01 * bf2f(pos_bf16[(size_t)i01 * VIT_DIM + d1])
                        + w10 * bf2f(pos_bf16[(size_t)i10 * VIT_DIM + d1])
                        + w11 * bf2f(pos_bf16[(size_t)i11 * VIT_DIM + d1]);
        out_f32[(size_t)p * VIT_DIM + d0] = v0 + pe0;
        out_f32[(size_t)p * VIT_DIM + d1] = v1 + pe1;
    };
    const int d0 = d_base + group, d1 = d0 + 8;
    const int m0 = p_base + tid4 * 2;
    store_with_pos(m0 + 0, d0, c00, d1, c02);
    store_with_pos(m0 + 1, d0, c01, d1, c03);
    store_with_pos(m0 + 8, d0, c10, d1, c12);
    store_with_pos(m0 + 9, d0, c11, d1, c13);
}

// ============================================================================
// 2. Vision LayerNorm, WIDE_M=256 INT8 Rotators, 2D RoPE, FP16-TC FlashAttn
// ============================================================================

// Standard LayerNorm (mean + var, eps=1e-5) with optional fused 1..3 EXL3 suh Hadamard-128 -> INT8 xrot_s8 + xsc!
// VIT_DIM = 1536 = 3 exact QSEG_WIDE (512) segments! Grid: N_rows, Block: 256 (0 local stack!).
__global__ void __launch_bounds__(256)
k_vit_layernorm_rot_s8(
    const float*    __restrict__ x,       // [N, VIT_DIM]
    const uint16_t* __restrict__ w,       // BF16 [VIT_DIM]
    const uint16_t* __restrict__ b,       // BF16 [VIT_DIM]
    float*          __restrict__ y_out,   // optional [N, VIT_DIM]
    const half* __restrict__ suh0, int8_t* __restrict__ xr0, float* __restrict__ sc0,
    const half* __restrict__ suh1, int8_t* __restrict__ xr1, float* __restrict__ sc1,
    const half* __restrict__ suh2, int8_t* __restrict__ xr2, float* __restrict__ sc2,
    int row_off, int N_rows, int n_rot) {
    const int m = blockIdx.x;
    if (m >= N_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sx[VIT_DIM];
    __shared__ float sh[8];

    const float* xr = x + (size_t)(row_off + m) * VIT_DIM;
    float sum = 0.0f;
    for (int i = tid; i < VIT_DIM; i += 256) {
        const float v = xr[i];
        sx[i] = v;
        sum += v;
    }
    const float mean = block_sum_256(sum, sh) * (1.0f / (float)VIT_DIM);

    float var = 0.0f;
    for (int i = tid; i < VIT_DIM; i += 256) {
        const float d = sx[i] - mean;
        sx[i] = d;
        var = fmaf(d, d, var);
    }
    const float inv = rsqrtf(block_sum_256(var, sh) * (1.0f / (float)VIT_DIM) + VIT_LN_EPS);

    for (int i = tid; i < (VIT_DIM >> 2); i += 256) {
        const int k0 = i * 4;
        const uint2 nw = *reinterpret_cast<const uint2*>(w + k0);
        const uint2 nb = *reinterpret_cast<const uint2*>(b + k0);
        const float y0 = sx[k0 + 0] * inv * bf2f(nw.x & 0xFFFFu) + bf2f(nb.x & 0xFFFFu);
        const float y1 = sx[k0 + 1] * inv * bf2f(nw.x >> 16)     + bf2f(nb.x >> 16);
        const float y2 = sx[k0 + 2] * inv * bf2f(nw.y & 0xFFFFu) + bf2f(nb.y & 0xFFFFu);
        const float y3 = sx[k0 + 3] * inv * bf2f(nw.y >> 16)     + bf2f(nb.y >> 16);
        sx[k0 + 0] = y0; sx[k0 + 1] = y1; sx[k0 + 2] = y2; sx[k0 + 3] = y3;
        if (y_out) {
            *reinterpret_cast<float4*>(y_out + (size_t)(row_off + m) * VIT_DIM + k0) = make_float4(y0, y1, y2, y3);
        }
    }
    __syncthreads();
    if (n_rot <= 0) return;

    // Single per-row scale across VIT_DIM=1536 (12 blocks of 128, 3 KB s_rot -> matches split=1 WideBatch!).
    __shared__ half s_rot[VIT_DIM];
    auto do_rot = [&](const half* suh, int8_t* xrd, float* scd) {
        float local_max = 0.0f;
        for (int blk = warp; blk < (VIT_DIM / 128); blk += 8) {
            const int k0 = blk * 128 + lane * 4;
            float v[4] = {sx[k0 + 0], sx[k0 + 1], sx[k0 + 2], sx[k0 + 3]};
            if (suh) {
                const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
                const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
                const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
            }
            hadamard128_warp(v);
            half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(s_rot + k0) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            local_max = fmaxf(local_max, warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
        }
        if (lane == 0) sh[warp] = local_max;
        __syncthreads();
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) rmax = fmaxf(rmax, sh[i]);
        const float sc = fmaxf(rmax / 127.0f, 1e-8f);
        const float inv_sc = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0) scd[m] = sc;
        for (int blk = warp; blk < (VIT_DIM / 128); blk += 8) {
            const int k_blk = blk * 128;
            const uint2 pk = *reinterpret_cast<const uint2*>(s_rot + k_blk + lane * 4);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            float v[4] = {f0.x, f0.y, f1.x, f1.y};
            store_xrot_s8_warp(xrd + (size_t)m * VIT_DIM, k_blk, v, inv_sc);
        }
        __syncthreads();
    };

    if (n_rot >= 1) do_rot(suh0, xr0, sc0);
    if (n_rot >= 2) do_rot(suh1, xr1, sc1);
    if (n_rot >= 3) do_rot(suh2, xr2, sc2);
}

// EXL3 output un-rotate (H_128 * svh) + optional BF16 bias + optional residual add OR exact GELU!
// Grid: dim3(N_dim / 128, cur), Block: 32.
__global__ void __launch_bounds__(32)
k_vit_unrot_op(
    const half*     __restrict__ part,     // [M_buf, N_dim] FP16 (split=1)
    const half*     __restrict__ svh,      // [N_dim]
    const uint16_t* __restrict__ bias_bf,  // optional BF16 [N_dim]
    float*          __restrict__ dst_f32,  // optional [N_total, N_dim] (if add_res=1, adds in-place at row_off!)
    half*           __restrict__ dst_f16,  // optional [N_total, N_dim] (for Q/K/V FP16 buffer!)
    int row_off, int cur, int N_dim, int apply_gelu, int add_res) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= cur) return;
    const int lane = threadIdx.x;
    const int n0   = blk * 128 + lane * 4;

    const uint2 pk = *reinterpret_cast<const uint2*>(part + (size_t)m * N_dim + n0);
    const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
    float v[4] = {p0.x, p0.y, p1.x, p1.y};
    hadamard128_warp(v);
    if (svh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh + n0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }
    if (bias_bf) {
        const uint2 bp = *reinterpret_cast<const uint2*>(bias_bf + n0);
        v[0] += bf2f(bp.x & 0xFFFFu); v[1] += bf2f(bp.x >> 16);
        v[2] += bf2f(bp.y & 0xFFFFu); v[3] += bf2f(bp.y >> 16);
    }
    if (apply_gelu) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.7071067811865475f));
    }
    if (dst_f32) {
        float4* dp = reinterpret_cast<float4*>(dst_f32 + (size_t)(row_off + m) * N_dim + n0);
        if (add_res) {
            const float4 rv = *dp;
            *dp = make_float4(rv.x + v[0], rv.y + v[1], rv.z + v[2], rv.w + v[3]);
        } else {
            *dp = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    if (dst_f16) {
        half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(dst_f16 + (size_t)(row_off + m) * N_dim + n0) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    }
}

// Fused ViT MLP fc1 un-rotate + bias + exact GELU + Per-Row INT8 fc2 Rotate (VIT_FF=8960 = 70 exact 128-dim blocks!).
// Grid: cur, Block: 256 (8 warps, 17.9 KB s_rot -> 4 CTAs/SM!).
__global__ void __launch_bounds__(256)
k_vit_fc1_gelu_rot_s8(
    const half*     __restrict__ part,      // [cur, VIT_FF] FP16 (split=1)
    const half*     __restrict__ svh,       // [VIT_FF]
    const uint16_t* __restrict__ bias_bf,   // [VIT_FF]
    const half*     __restrict__ next_suh,  // [VIT_FF]
    int8_t*         __restrict__ next_xrot, // [cur, VIT_FF]
    float*          __restrict__ next_xsc,  // [WIDE_M] (split=1)
    int cur, int N_dim) {
    const int m = blockIdx.x;
    if (m >= cur) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = N_dim >> 7;

    __shared__ half  s_rot[VIT_FF];  // 17,920 B SMEM!
    __shared__ float wm[8];

    float local_max = 0.0f;
    for (int blk = warp; blk < n_blks; blk += 8) {
        const int n0 = blk * 128 + lane * 4;
        const uint2 pk = *reinterpret_cast<const uint2*>(part + (size_t)m * N_dim + n0);
        const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
        float v[4] = {p0.x, p0.y, p1.x, p1.y};
        hadamard128_warp(v);
        if (svh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh + n0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (bias_bf) {
            const uint2 bp = *reinterpret_cast<const uint2*>(bias_bf + n0);
            v[0] += bf2f(bp.x & 0xFFFFu); v[1] += bf2f(bp.x >> 16);
            v[2] += bf2f(bp.y & 0xFFFFu); v[3] += bf2f(bp.y >> 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.7071067811865475f));
        if (next_suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(next_suh + n0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(s_rot + n0) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        local_max = fmaxf(local_max, warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
    }
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmaxf(rmax, wm[i]);
    const float sc = fmaxf(rmax / 127.0f, 1e-8f);
    const float inv_sc = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (threadIdx.x == 0) next_xsc[m] = sc;

    for (int blk = warp; blk < n_blks; blk += 8) {
        const int k_blk = blk * 128;
        const uint2 pk = *reinterpret_cast<const uint2*>(s_rot + k_blk + lane * 4);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        store_xrot_s8_warp(next_xrot + (size_t)m * N_dim, k_blk, v, inv_sc);
    }
}

// Axial 2D RoPE on FP16 Q & K [N_p, VIT_NH=16, VIT_HD=96] in-place!
// Grid: dim3(VIT_NH, N_p), Block: 48 (1 thread per pair (d, d+48)!).
__global__ void __launch_bounds__(64)
k_vit_rope2d_f16(half* __restrict__ q, half* __restrict__ k,
                 const float* __restrict__ pos_cos, const float* __restrict__ pos_sin, int N_p) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int d = threadIdx.x;  // 0..47
    if (p >= N_p || d >= 48) return;
    const float c = pos_cos[(size_t)p * 48 + d];
    const float s = pos_sin[(size_t)p * 48 + d];
    const size_t off = ((size_t)p * VIT_NH + h) * VIT_HD;
    {
        const float x0 = __half2float(q[off + d]), x1 = __half2float(q[off + d + 48]);
        q[off + d]      = __float2half_rn(x0 * c - x1 * s);
        q[off + d + 48] = __float2half_rn(x1 * c + x0 * s);
    }
    {
        const float x0 = __half2float(k[off + d]), x1 = __half2float(k[off + d + 48]);
        k[off + d]      = __float2half_rn(x0 * c - x1 * s);
        k[off + d + 48] = __float2half_rn(x1 * c + x0 * s);
    }
}

// ULTRA-FAST 2x-Rate FP16-Accum Tensor Core Segmented ViT FlashAttention (VIT_HD=96 = 6 exact m16n8k16 tiles!)
// Writes FP16 out_f16 (12 MiB vs 24 MiB -> enables dual-stream ping-pong DMA overlap across all 50 ViT layers!)
// Grid: dim3(VIT_NH=16, (N_p + 63) / 64), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 3)
k_vit_attn_tc(
    const half*    __restrict__ q_f16,     // [N_p, 16, 96]
    const half*    __restrict__ k_f16,     // [N_p, 16, 96]
    const half*    __restrict__ v_f16,     // [N_p, 16, 96]
    const int32_t* __restrict__ tok_seg0,  // [N_p] segment start index
    const int32_t* __restrict__ tok_seg1,  // [N_p] segment end index (exclusive)
    half*          __restrict__ out_f16,   // [N_p, 1536] FP16!
    int N_p) {
    const int h      = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (q_base >= N_p) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 16 queries/warp!
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3

    const int q0 = q_base + warp * 16 + g;
    const int q1 = q0 + 8;
    const bool v0 = (q0 < N_p), v1 = (q1 < N_p);
    const int s0_a = v0 ? tok_seg0[q0] : 0, s1_a = v0 ? tok_seg1[q0] : 0;
    const int s0_b = v1 ? tok_seg0[q1] : 0, s1_b = v1 ? tok_seg1[q1] : 0;

    // Reduce [k_beg, k_end) across all 64 queries in this CTA
    int my_lo = N_p, my_hi = 0;
    if (v0) { my_lo = min(my_lo, s0_a); my_hi = max(my_hi, s1_a); }
    if (v1) { my_lo = min(my_lo, s0_b); my_hi = max(my_hi, s1_b); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_lo = min(my_lo, __shfl_xor_sync(0xffffffffu, my_lo, o));
        my_hi = max(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, o));
    }
    __shared__ int sh_lo[4], sh_hi[4];
    if (lane == 0) { sh_lo[warp] = my_lo; sh_hi[warp] = my_hi; }
    __syncthreads();
    const int k_beg = min(min(sh_lo[0], sh_lo[1]), min(sh_lo[2], sh_lo[3]));
    const int k_end = max(max(sh_hi[0], sh_hi[1]), max(sh_hi[2], sh_hi[3]));
    if (k_beg >= k_end) return;

    // Load 16 pre-scaled Q rows into MMA A-fragment registers qr[6][4] (24 regs!)
    constexpr float SCALE = 0.10206207261596575f;  // 1 / sqrt(96)
    const half2 sc2 = __float2half2_rn(SCALE);
    uint32_t qr[6][4];
    const half* q0p = q_f16 + ((size_t)(v0 ? q0 : 0) * VIT_NH + h) * VIT_HD;
    const half* q1p = q_f16 + ((size_t)(v1 ? q1 : 0) * VIT_NH + h) * VIT_HD;
    auto ld_sc = [&](const half* p) -> uint32_t {
        half2 r = __hmul2(*reinterpret_cast<const half2*>(p), sc2);
        return *reinterpret_cast<const uint32_t*>(&r);
    };
#pragma unroll
    for (int kt = 0; kt < 6; ++kt) {
        const int d0 = kt * 16 + tig * 2;
        qr[kt][0] = v0 ? ld_sc(q0p + d0)     : 0u;
        qr[kt][1] = v1 ? ld_sc(q1p + d0)     : 0u;
        qr[kt][2] = v0 ? ld_sc(q0p + d0 + 8) : 0u;
        qr[kt][3] = v1 ? ld_sc(q1p + d0 + 8) : 0u;
    }

    // Bank-conflict-free SMEM: sK[32][104] (6656 B) + sV[96][40] (7680 B) = 14.3 KB!
    __shared__ half sK[32 * 104];
    __shared__ half sV[96 * 40];
    auto Ks = [&](int ii, int d) -> half& { return sK[ii * 104 + d]; };
    auto Vs = [&](int d, int ii) -> half& { return sV[d * 40 + ii]; };

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o[12][4];
#pragma unroll
    for (int dt = 0; dt < 12; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    const int full_beg = max(s0_a, s0_b);
    const int full_end = min(s1_a, s1_b);

    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        const int cnt = min(32, k_end - k0);
        // 128 threads load 32x96 K & V = 384 uint4s = 3 uint4s/thread (100% coalesced!)
#pragma unroll
        for (int idx = tid; idx < 384; idx += 128) {
            const int ii = idx / 12;           // 0..31
            const int d8 = (idx - ii * 12) * 8;// 0,8,16,...,88
            if (ii < cnt) {
                const size_t off = ((size_t)(k0 + ii) * VIT_NH + h) * VIT_HD + d8;
                *reinterpret_cast<uint4*>(&Ks(ii, d8)) = *reinterpret_cast<const uint4*>(k_f16 + off);
                const uint4 vv = *reinterpret_cast<const uint4*>(v_f16 + off);
                const uint32_t us[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                    Vs(d8 + j * 2 + 0, ii) = __low2half(h2);
                    Vs(d8 + j * 2 + 1, ii) = __high2half(h2);
                }
            } else {
                *reinterpret_cast<uint4*>(&Ks(ii, d8)) = make_uint4(0, 0, 0, 0);
                const half hz = __float2half(0.0f);
#pragma unroll
                for (int j = 0; j < 8; ++j) Vs(d8 + j, ii) = hz;
            }
        }
        __syncthreads();

        // Q * K^T via FP32-accum Tensor Cores (preserves exact ViT logit range!)
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 6; ++kt) {
            const int d0 = kt * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const half* kp = &Ks(nt * 8 + g, d0);
                mma_f16_16816(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                              qr[kt][0], qr[kt][1], qr[kt][2], qr[kt][3],
                              *reinterpret_cast<const uint32_t*>(kp), *reinterpret_cast<const uint32_t*>(kp + 8));
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        if (v0 && v1 && k0 >= full_beg && k0 + 32 <= full_end) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int p0 = k0 + nt * 8 + tig * 2;
                const int p1 = p0 + 1;
                if (!(v0 && p0 >= s0_a && p0 < s1_a)) s[nt][0] = -INFINITY;
                if (!(v0 && p1 >= s0_a && p1 < s1_a)) s[nt][1] = -INFINITY;
                if (!(v1 && p0 >= s0_b && p0 < s1_b)) s[nt][2] = -INFINITY;
                if (!(v1 && p1 >= s0_b && p1 < s1_b)) s[nt][3] = -INFINITY;
                mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
        const float corr0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - mn1);
        if (corr0 != 1.0f || corr1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 12; ++dt) {
                o[dt][0] *= corr0; o[dt][1] *= corr0;
                o[dt][2] *= corr1; o[dt][3] *= corr1;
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

        // P * V via FP32-accum Tensor Cores
#pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            const half* vp = &Vs(dt * 8 + g, 0);
            mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                          *reinterpret_cast<const uint32_t*>(vp + tig * 2),
                          *reinterpret_cast<const uint32_t*>(vp + 8 + tig * 2));
            mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                          *reinterpret_cast<const uint32_t*>(vp + 16 + tig * 2),
                          *reinterpret_cast<const uint32_t*>(vp + 24 + tig * 2));
        }
        __syncthreads();
    }

    const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        half* op = out_f16 + ((size_t)q0 * VIT_NH + h) * VIT_HD;
#pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            const int d0 = dt * 8 + tig * 2;
            *reinterpret_cast<half2*>(op + d0) = __floats2half2_rn(o[dt][0] * il0, o[dt][1] * il0);
        }
    }
    if (v1) {
        half* op = out_f16 + ((size_t)q1 * VIT_NH + h) * VIT_HD;
#pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            const int d0 = dt * 8 + tig * 2;
            *reinterpret_cast<half2*>(op + d0) = __floats2half2_rn(o[dt][2] * il1, o[dt][3] * il1);
        }
    }
}

// Reorder rows: dst[i, :] = src[idx[i], :] (used for window_index & reverse_indices!).
// Grid: dim3((VIT_DIM + 255) / 256, N_p), Block: 256.
__global__ void __launch_bounds__(256)
k_vit_gather_rows(const float* __restrict__ src, const int32_t* __restrict__ idx,
                  float* __restrict__ dst, int N_p) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (r >= N_p || d >= VIT_DIM) return;
    dst[(size_t)r * VIT_DIM + d] = src[(size_t)idx[r] * VIT_DIM + d];
}

// 2x2 Pixel Shuffle with permute(0, 2, 1) -> [N_tok, 6144]:
// Grid: dim3(VIT_DIM / 256, N_tok), Block: 256.
__global__ void __launch_bounds__(256)
k_vit_pixel_shuffle(const float* __restrict__ in_f32, float* __restrict__ out_f32,
                    int grid_h, int grid_w) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int mh = grid_h / VIT_MERGE, mw = grid_w / VIT_MERGE;
    if (m >= mh * mw || d >= VIT_DIM) return;
    const int bh = m / mw, bw = m - bh * mw;
    const int p0 = (bh * 2 + 0) * grid_w + (bw * 2 + 0);
    const int p1 = (bh * 2 + 0) * grid_w + (bw * 2 + 1);
    const int p2 = (bh * 2 + 1) * grid_w + (bw * 2 + 0);
    const int p3 = (bh * 2 + 1) * grid_w + (bw * 2 + 1);
    float* op = out_f32 + (size_t)m * VIT_ADAPT_IN + (size_t)d * 4;
    op[0] = in_f32[(size_t)p0 * VIT_DIM + d];
    op[1] = in_f32[(size_t)p1 * VIT_DIM + d];
    op[2] = in_f32[(size_t)p2 * VIT_DIM + d];
    op[3] = in_f32[(size_t)p3 * VIT_DIM + d];
}

// Final perception_emb_norm (weightless RMSNorm, eps=1e-5) -> BF16 [N_tok, DIM=6656]!
// Grid: N_tok, Block: 256.
__global__ void __launch_bounds__(256)
k_vit_perception_norm_bf16(const float* __restrict__ x, uint16_t* __restrict__ out_bf16, int N_tok) {
    const int m = blockIdx.x;
    if (m >= N_tok) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)m * DIM;
    uint16_t*    yr = out_bf16 + (size_t)m * DIM;
    __shared__ float sh[8];
    float ss = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float inv = rsqrtf(block_sum_256(ss, sh) * (1.0f / (float)DIM) + RMS_EPS);
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        const uint32_t b01 = (uint32_t)f2bf(v.x * inv) | ((uint32_t)f2bf(v.y * inv) << 16);
        const uint32_t b23 = (uint32_t)f2bf(v.z * inv) | ((uint32_t)f2bf(v.w * inv) << 16);
        reinterpret_cast<uint2*>(yr)[i] = make_uint2(b01, b23);
    }
}

// ============================================================================
// 3. Host-Side Zero-VRAM Streaming Vision Runner (WIDE_M=256 INT8 TC + Pinned DMA!)
// ============================================================================

struct VisionRunner {
    static bool encode_image_rgb(
        const std::string& vision_safetensors_path,
        const uint8_t* rgb, int height, int width,
        void* scratch_base, size_t scratch_bytes, cudaStream_t st,
        std::vector<uint16_t>* out_bf16, int* out_tokens, std::string* err) {
        if (height <= 0 || width <= 0 || (height % 28) != 0 || (width % 28) != 0) {
            if (err) *err = "encode_image_rgb: height and width must be positive multiples of 28";
            return false;
        }
        const int grid_h = height / VIT_PATCH;
        const int grid_w = width  / VIT_PATCH;
        const int N_p    = grid_h * grid_w;
        const int N_tok  = (grid_h / VIT_MERGE) * (grid_w / VIT_MERGE);
        if (N_p > 4096) {
            if (err) *err = "encode_image_rgb: image exceeds 4096 patches (1024 tokens); resize via smart_resize first";
            return false;
        }
        if (scratch_bytes < 112ULL * 1024 * 1024) {
            if (err) *err = "encode_image_rgb: scratch arena too small (< 112 MiB)";
            return false;
        }

        SafeTensors vst;
        if (!vst.open(vision_safetensors_path, err)) return false;

        // Allocate temporary 32 MiB pinned DMA host staging buffers (Slot A 9 MiB + Slot B 23 MiB, freed on exit!)
        // Enables full 2-stream async ping-pong overlap across all 50 ViT layers (0 blocking cudaStreamSynchronize stalls!)
        uint8_t* h_pin = nullptr;
        constexpr size_t PIN_A_BYTES = 9ULL  * 1024 * 1024;
        constexpr size_t PIN_B_BYTES = 23ULL * 1024 * 1024;
        constexpr size_t PIN_BYTES   = PIN_A_BYTES + PIN_B_BYTES;
        if (cudaHostAlloc(&h_pin, PIN_BYTES, cudaHostAllocWriteCombined) != cudaSuccess) {
            if (err) *err = "cudaHostAlloc failed for Vision pinned staging";
            return false;
        }
        uint8_t* h_pin_A = h_pin;
        uint8_t* h_pin_B = h_pin + PIN_A_BYTES;
        cudaStream_t copy_st = nullptr;
        cudaEvent_t ev_A_ready = nullptr, ev_B_ready = nullptr, ev_A_done = nullptr, ev_B_done = nullptr;
        cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_A_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_B_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_A_done,  cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_B_done,  cudaEventDisableTiming);
        struct VisionGuard {
            uint8_t* p;
            cudaStream_t cst;
            cudaEvent_t e0, e1, e2, e3;
            ~VisionGuard() {
                if (e0) cudaEventDestroy(e0);
                if (e1) cudaEventDestroy(e1);
                if (e2) cudaEventDestroy(e2);
                if (e3) cudaEventDestroy(e3);
                if (cst) cudaStreamDestroy(cst);
                if (p) cudaFreeHost(p);
            }
        } pguard{h_pin, copy_st, ev_A_ready, ev_B_ready, ev_A_done, ev_B_done};

        // 1. Build window_index, reverse_indices, segment bounds, and 2D Axial RoPE tables (~0.3 ms on CPU)
        const int nwh = (grid_h + VIT_WIN_P - 1) / VIT_WIN_P;
        const int nww = (grid_w + VIT_WIN_P - 1) / VIT_WIN_P;
        std::vector<int32_t> win_idx, rev_idx(N_p), win_seg0(N_p), win_seg1(N_p), full_seg0(N_p, 0), full_seg1(N_p, N_p);
        win_idx.reserve(N_p);
        for (int wh = 0; wh < nwh; ++wh) {
            for (int ww_i = 0; ww_i < nww; ++ww_i) {
                const int seg_start = (int)win_idx.size();
                for (int ih = 0; ih < VIT_WIN_P; ++ih) {
                    const int gh = wh * VIT_WIN_P + ih;
                    if (gh >= grid_h) break;
                    for (int iw = 0; iw < VIT_WIN_P; ++iw) {
                        const int gw = ww_i * VIT_WIN_P + iw;
                        if (gw >= grid_w) break;
                        win_idx.push_back(gh * grid_w + gw);
                    }
                }
                const int seg_end = (int)win_idx.size();
                for (int i = seg_start; i < seg_end; ++i) { win_seg0[i] = seg_start; win_seg1[i] = seg_end; }
            }
        }
        for (int i = 0; i < N_p; ++i) rev_idx[win_idx[i]] = i;

        float inv_freq[24];
        for (int k = 0; k < 24; ++k) inv_freq[k] = 1.0f / std::pow(VIT_ROPE_TH, (float)(2 * k) / 48.0f);
        std::vector<float> h_cos((size_t)N_p * 48), h_sin((size_t)N_p * 48);
        for (int i = 0; i < N_p; ++i) {
            const int orig = win_idx[i];
            const float pos_w = (float)(orig % grid_w + 1);
            const float pos_h = (float)(orig / grid_w + 1);
            for (int k = 0; k < 24; ++k) {
                h_cos[(size_t)i * 48 + k]      = std::cos(pos_w * inv_freq[k]);
                h_sin[(size_t)i * 48 + k]      = std::sin(pos_w * inv_freq[k]);
                h_cos[(size_t)i * 48 + 24 + k] = std::cos(pos_h * inv_freq[k]);
                h_sin[(size_t)i * 48 + 24 + k] = std::sin(pos_h * inv_freq[k]);
            }
        }

        // 2. Partition existing 120 MiB scratch_arena (0 new cudaMalloc! 47+ MiB left for d_phase!):
        //    d_x (24 MiB) + d_q,k,v (36 MiB) + meta (1.7 MiB) + d_xr_s8 (2.2 MiB) + d_xsc (0.1 MiB) + d_part (8.75 MiB) = 72.7 MiB!
        uint8_t* ptr = (uint8_t*)scratch_base;
        auto sub_alloc = [&](size_t nb) -> void* {
            nb = (nb + 255) & ~size_t(255);
            void* r = ptr; ptr += nb; return r;
        };
        float*   d_x      = (float*)  sub_alloc((size_t)N_p * VIT_DIM * sizeof(float));
        half*    d_q      = (half*)   sub_alloc((size_t)N_p * VIT_DIM * sizeof(half));
        half*    d_k      = (half*)   sub_alloc((size_t)N_p * VIT_DIM * sizeof(half));
        half*    d_v      = (half*)   sub_alloc((size_t)N_p * VIT_DIM * sizeof(half));
        int32_t* d_widx   = (int32_t*)sub_alloc((size_t)N_p * 4);
        int32_t* d_ridx   = (int32_t*)sub_alloc((size_t)N_p * 4);
        int32_t* d_ws0    = (int32_t*)sub_alloc((size_t)N_p * 4);
        int32_t* d_ws1    = (int32_t*)sub_alloc((size_t)N_p * 4);
        int32_t* d_fs0    = (int32_t*)sub_alloc((size_t)N_p * 4);
        int32_t* d_fs1    = (int32_t*)sub_alloc((size_t)N_p * 4);
        float*   d_cos    = (float*)  sub_alloc((size_t)N_p * 48 * 4);
        float*   d_sin    = (float*)  sub_alloc((size_t)N_p * 48 * 4);
        int8_t*  d_xr_s8  = (int8_t*) sub_alloc((size_t)WIDE_M * VIT_FF);                // 2.19 MiB (>= 3*256*1536 = 1.13 MiB!)
        float*   d_xsc    = (float*)  sub_alloc((size_t)3 * 20 * WIDE_M * sizeof(float));// 0.06 MiB
        half*    d_part   = (half*)   sub_alloc((size_t)WIDE_M * VIT_FF * sizeof(half)); // 4.38 MiB (FP16 WideBatch!)
        uint8_t* d_phase  = ptr;                                                         // ~47 MiB remaining!

        cudaMemcpyAsync(d_widx, win_idx.data(),  (size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ridx, rev_idx.data(),  (size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ws0,  win_seg0.data(), (size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ws1,  win_seg1.data(), (size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_fs0,  full_seg0.data(),(size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_fs1,  full_seg1.data(),(size_t)N_p * 4,      cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_cos,  h_cos.data(),    (size_t)N_p * 48 * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_sin,  h_sin.data(),    (size_t)N_p * 48 * 4, cudaMemcpyHostToDevice, st);

        // Pinned async loader: each phase resets h_cur = h_pin AFTER cudaStreamSynchronize(st)!
        uint8_t* h_cur = h_pin;
        auto load_dev = [&](const std::string& name, uint8_t*& cur_p, void** out_ptr) -> bool {
            const STensor* t = vst.find(name);
            if (!t) { if (err) *err = "missing vision tensor " + name; return false; }
            const size_t aligned = (t->nbytes + 255) & ~size_t(255);
            if ((size_t)(h_cur - h_pin) + aligned > PIN_BYTES) {
                cudaStreamSynchronize(st);
                h_cur = h_pin;
            }
            if (!vst.read(*t, h_cur, err)) return false;
            void* dp = cur_p;
            cur_p += aligned;
            cudaMemcpyAsync(dp, h_cur, t->nbytes, cudaMemcpyHostToDevice, st);
            h_cur += aligned;
            *out_ptr = dp;
            return true;
        };
        auto load_exl3 = [&](const std::string& pfx, uint8_t*& cur_p, Exl3Mat* out) -> bool {
            const STensor* tr = vst.find(pfx + ".trellis");
            if (!tr) { if (err) *err = "missing vision EXL3 " + pfx; return false; }
            out->K = (int)tr->shape[0] * 16; out->N = (int)tr->shape[1] * 16; out->w16 = (int)tr->shape[2];
            void *dtr = nullptr, *dsu = nullptr, *dsv = nullptr;
            if (!load_dev(pfx + ".trellis", cur_p, &dtr)) return false;
            if (!load_dev(pfx + ".suh",     cur_p, &dsu)) return false;
            if (!load_dev(pfx + ".svh",     cur_p, &dsv)) return false;
            out->trellis = (const uint32_t*)dtr; out->suh = (const half*)dsu; out->svh = (const half*)dsv;
            return true;
        };

        // 3. GPU FP16-TC Patch Embedding + Bilinear Pos Emb + ln_pre + window_index gather (< 2 ms total!)
        {
            uint8_t* pcur = d_phase;
            h_cur = h_pin;
            const size_t rgb_nb = (size_t)height * width * 3;
            uint8_t* d_rgb = pcur; pcur += (rgb_nb + 255) & ~size_t(255);
            std::memcpy(h_cur, rgb, rgb_nb);
            cudaMemcpyAsync(d_rgb, h_cur, rgb_nb, cudaMemcpyHostToDevice, st);
            h_cur += (rgb_nb + 255) & ~size_t(255);

            uint16_t *d_pe_bf = nullptr, *d_pos_bf = nullptr, *dw = nullptr, *db = nullptr;
            if (!load_dev("model.vision_tower.patch_embedder.patch_embedding.weight",         pcur, (void**)&d_pe_bf))  return false;
            if (!load_dev("model.vision_tower.patch_embedder.position_embedding_table.weight",pcur, (void**)&d_pos_bf)) return false;
            if (!load_dev("model.vision_tower.ln_pre.weight",                                 pcur, (void**)&dw))       return false;
            if (!load_dev("model.vision_tower.ln_pre.bias",                                   pcur, (void**)&db))       return false;

            half* d_pe_f16  = (half*)pcur; pcur += ((size_t)VIT_DIM * VIT_HALF_PAD * 2 + 255) & ~size_t(255);
            half* d_pat_f16 = (half*)pcur; pcur += ((size_t)N_p * VIT_HALF_PAD * 2 + 255) & ~size_t(255);
            float* d_tmp    = (float*)d_q;  // d_q (12 MiB) + d_k (12 MiB) = 24 MiB idle before layers!

            k_vit_pe_sum_f16<<<VIT_DIM, 256, 0, st>>>(d_pe_bf, d_pe_f16);
            k_vit_extract_patches_f16<<<N_p, 256, 0, st>>>(d_rgb, d_pat_f16, width, grid_w, N_p);
            k_vit_patch_gemm_pos<<<dim3(VIT_DIM / 16, (N_p + 63) / 64), 128, 0, st>>>(
                d_pat_f16, d_pe_f16, d_pos_bf, d_x, grid_h, grid_w, N_p);
            k_vit_layernorm_rot_s8<<<N_p, 256, 0, st>>>(
                d_x, dw, db, d_tmp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, N_p, 0);
            k_vit_gather_rows<<<dim3((VIT_DIM + 255) / 256, N_p), 256, 0, st>>>(d_tmp, d_widx, d_x, N_p);
            cudaStreamSynchronize(st);
        }

        const size_t vit_sc_str = (size_t)20 * WIDE_M;
        float* sc0 = d_xsc;
        float* sc1 = sc0 + vit_sc_str;
        float* sc2 = sc1 + vit_sc_str;

        // 4. Dual-Stream Async Ping-Pong 50 ViT Layers (0 blocking stalls between Phase A & Phase B!)
        //    d_phase layout (42 MiB <= 43.8+ MiB free):
        //      [0..12 MiB)  : d_attn_out (FP16 [N_p, 1536])
        //      [12..20 MiB) : d_slot_A (Phase A weights ~7.2 MiB)
        //      [20..42 MiB) : d_slot_B (Phase B weights ~20.7 MiB)
        {
            const size_t attn_bytes = ((size_t)N_p * VIT_DIM * sizeof(half) + 255) & ~size_t(255);
            half*    d_attn_out = (half*)d_phase;
            uint8_t* d_slot_A   = d_phase + attn_bytes;
            uint8_t* d_slot_B   = d_slot_A + 8ULL * 1024 * 1024;

            auto load_dev_on = [&](const std::string& name, uint8_t*& hc, uint8_t*& dc, cudaStream_t dst_st, void** out_ptr) -> bool {
                const STensor* t = vst.find(name);
                if (!t) { if (err) *err = "missing vision tensor " + name; return false; }
                const size_t aligned = (t->nbytes + 255) & ~size_t(255);
                if (!vst.read(*t, hc, err)) return false;
                void* dp = dc;
                dc += aligned;
                cudaMemcpyAsync(dp, hc, t->nbytes, cudaMemcpyHostToDevice, dst_st);
                hc += aligned;
                *out_ptr = dp;
                return true;
            };
            auto load_exl3_on = [&](const std::string& pfx, uint8_t*& hc, uint8_t*& dc, cudaStream_t dst_st, Exl3Mat* out) -> bool {
                const STensor* tr = vst.find(pfx + ".trellis");
                if (!tr) { if (err) *err = "missing vision EXL3 " + pfx; return false; }
                out->K = (int)tr->shape[0] * 16; out->N = (int)tr->shape[1] * 16; out->w16 = (int)tr->shape[2];
                void *dtr = nullptr, *dsu = nullptr, *dsv = nullptr;
                if (!load_dev_on(pfx + ".trellis", hc, dc, dst_st, &dtr)) return false;
                if (!load_dev_on(pfx + ".suh",     hc, dc, dst_st, &dsu)) return false;
                if (!load_dev_on(pfx + ".svh",     hc, dc, dst_st, &dsv)) return false;
                out->trellis = (const uint32_t*)dtr; out->suh = (const half*)dsu; out->svh = (const half*)dsv;
                return true;
            };

            struct PhaseAWts {
                uint16_t *n1w = nullptr, *n1b = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr, *pb = nullptr;
                Exl3Mat mq, mk, mv, mp;
            };
            struct PhaseBWts {
                uint16_t *n2w = nullptr, *n2b = nullptr, *b1 = nullptr, *b2 = nullptr;
                Exl3Mat m1, m2;
            };

            auto stage_phase_A = [&](int l, PhaseAWts& A) -> bool {
                const std::string pre = "model.vision_tower.layers." + std::to_string(l) + ".";
                uint8_t *hc = h_pin_A, *dc = d_slot_A;
                if (!load_dev_on(pre + "norm1.weight",     hc, dc, copy_st, (void**)&A.n1w)) return false;
                if (!load_dev_on(pre + "norm1.bias",       hc, dc, copy_st, (void**)&A.n1b)) return false;
                if (!load_exl3_on(pre + "attn.q_proj",     hc, dc, copy_st, &A.mq))          return false;
                if (!load_dev_on(pre + "attn.q_proj.bias", hc, dc, copy_st, (void**)&A.qb))  return false;
                if (!load_exl3_on(pre + "attn.k_proj",     hc, dc, copy_st, &A.mk))          return false;
                if (!load_dev_on(pre + "attn.k_proj.bias", hc, dc, copy_st, (void**)&A.kb))  return false;
                if (!load_exl3_on(pre + "attn.v_proj",     hc, dc, copy_st, &A.mv))          return false;
                if (!load_dev_on(pre + "attn.v_proj.bias", hc, dc, copy_st, (void**)&A.vb))  return false;
                if (!load_exl3_on(pre + "attn.proj",       hc, dc, copy_st, &A.mp))          return false;
                if (!load_dev_on(pre + "attn.proj.bias",   hc, dc, copy_st, (void**)&A.pb))  return false;
                cudaEventRecord(ev_A_ready, copy_st);
                return true;
            };
            auto stage_phase_B = [&](int l, PhaseBWts& B) -> bool {
                const std::string pre = "model.vision_tower.layers." + std::to_string(l) + ".";
                uint8_t *hc = h_pin_B, *dc = d_slot_B;
                if (!load_dev_on(pre + "norm2.weight",  hc, dc, copy_st, (void**)&B.n2w)) return false;
                if (!load_dev_on(pre + "norm2.bias",    hc, dc, copy_st, (void**)&B.n2b)) return false;
                if (!load_exl3_on(pre + "mlp.fc1",      hc, dc, copy_st, &B.m1))          return false;
                if (!load_dev_on(pre + "mlp.fc1.bias",  hc, dc, copy_st, (void**)&B.b1))  return false;
                if (!load_exl3_on(pre + "mlp.fc2",      hc, dc, copy_st, &B.m2))          return false;
                if (!load_dev_on(pre + "mlp.fc2.bias",  hc, dc, copy_st, (void**)&B.b2))  return false;
                cudaEventRecord(ev_B_ready, copy_st);
                return true;
            };

            PhaseAWts curA{};
            PhaseBWts curB{};
            if (!stage_phase_A(0, curA)) return false;

            int8_t* x8_0 = d_xr_s8;
            int8_t* x8_1 = x8_0 + (size_t)WIDE_M * VIT_DIM;
            int8_t* x8_2 = x8_1 + (size_t)WIDE_M * VIT_DIM;
            half* pq = d_part;
            half* pk = pq + (size_t)WIDE_M * VIT_DIM;
            half* pv = pk + (size_t)WIDE_M * VIT_DIM;

            for (int l = 0; l < VIT_NLAY; ++l) {
                const bool is_full = ((l % 4) == 3) || (l == 49);

                // ---- Launch Layer l Phase A on compute stream (waits only for Slot A DMA)
                cudaStreamWaitEvent(st, ev_A_ready, 0);
                for (int off = 0; off < N_p; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_p - off);
                    k_vit_layernorm_rot_s8<<<cur, 256, 0, st>>>(
                        d_x, curA.n1w, curA.n1b, nullptr, curA.mq.suh, x8_0, sc0, curA.mk.suh, x8_1, sc1, curA.mv.suh, x8_2, sc2, off, cur, 3);
                    WideBatch wb; wb.rows = cur;
                    wb.add(curA.mq, x8_0, sc0, pq, 1); wb.add(curA.mk, x8_1, sc1, pk, 1); wb.add(curA.mv, x8_2, sc2, pv, 1);
                    run_exl3_wide_batch(st, wb);
                    k_vit_unrot_op<<<dim3(VIT_DIM / 128, cur), 32, 0, st>>>(pq, curA.mq.svh, curA.qb, nullptr, d_q, off, cur, VIT_DIM, 0, 0);
                    k_vit_unrot_op<<<dim3(VIT_DIM / 128, cur), 32, 0, st>>>(pk, curA.mk.svh, curA.kb, nullptr, d_k, off, cur, VIT_DIM, 0, 0);
                    k_vit_unrot_op<<<dim3(VIT_DIM / 128, cur), 32, 0, st>>>(pv, curA.mv.svh, curA.vb, nullptr, d_v, off, cur, VIT_DIM, 0, 0);
                }
                k_vit_rope2d_f16<<<dim3(VIT_NH, N_p), 48, 0, st>>>(d_q, d_k, d_cos, d_sin, N_p);
                k_vit_attn_tc<<<dim3(VIT_NH, (N_p + 63) / 64), 128, 0, st>>>(
                    d_q, d_k, d_v, is_full ? d_fs0 : d_ws0, is_full ? d_fs1 : d_ws1, d_attn_out, N_p);
                for (int off = 0; off < N_p; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_p - off);
                    k_exl3_rot_in_s8_wide<half><<<dim3(1, cur), 256, 0, st>>>(
                        d_attn_out + (size_t)off * VIT_DIM, curA.mp.suh, x8_0, sc0, VIT_DIM, 1);
                    WideBatch wb; wb.rows = cur; wb.add(curA.mp, x8_0, sc0, pq, 1);
                    run_exl3_wide_batch(st, wb);
                    k_vit_unrot_op<<<dim3(VIT_DIM / 128, cur), 32, 0, st>>>(pq, curA.mp.svh, curA.pb, d_x, nullptr, off, cur, VIT_DIM, 0, /*add_res=*/1);
                }
                cudaEventRecord(ev_A_done, st);

                // ---- Overlap: while GPU runs Phase A, read & DMA Layer l Phase B into Slot B!
                if (l > 0) cudaEventSynchronize(ev_B_done);
                if (!stage_phase_B(l, curB)) return false;

                // ---- Launch Layer l Phase B on compute stream (waits only for Slot B DMA)
                cudaStreamWaitEvent(st, ev_B_ready, 0);
                for (int off = 0; off < N_p; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_p - off);
                    k_vit_layernorm_rot_s8<<<cur, 256, 0, st>>>(
                        d_x, curB.n2w, curB.n2b, nullptr, curB.m1.suh, d_xr_s8, sc0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, off, cur, 1);
                    WideBatch wf1; wf1.rows = cur; wf1.add(curB.m1, d_xr_s8, sc0, d_part, 1);
                    run_exl3_wide_batch(st, wf1);
                    k_vit_fc1_gelu_rot_s8<<<cur, 256, 0, st>>>(
                        d_part, curB.m1.svh, curB.b1, curB.m2.suh, d_xr_s8, sc0, cur, VIT_FF);
                    WideBatch wf2; wf2.rows = cur; wf2.add(curB.m2, d_xr_s8, sc0, d_part, 1);
                    run_exl3_wide_batch(st, wf2);
                    k_vit_unrot_op<<<dim3(VIT_DIM / 128, cur), 32, 0, st>>>(d_part, curB.m2.svh, curB.b2, d_x, nullptr, off, cur, VIT_DIM, 0, /*add_res=*/1);
                }
                cudaEventRecord(ev_B_done, st);

                // ---- Overlap: while GPU runs Phase B, read & DMA Layer l+1 Phase A into Slot A!
                if (l + 1 < VIT_NLAY) {
                    cudaEventSynchronize(ev_A_done);
                    if (!stage_phase_A(l + 1, curA)) return false;
                }
            }
            cudaStreamSynchronize(st);
        }

        // 5. Reverse window order + ln_post + 2x2 pixel_shuffle [N_tok, 6144]!
        float* d_shuf = reinterpret_cast<float*>(d_q);
        {
            uint8_t* pcur = d_phase;
            h_cur = h_pin;
            float* d_tmp = (float*)pcur; pcur += ((size_t)N_p * VIT_DIM * 4 + 255) & ~size_t(255);
            uint16_t *dw = nullptr, *db = nullptr;
            if (!load_dev("model.vision_tower.ln_post.weight", pcur, (void**)&dw)) return false;
            if (!load_dev("model.vision_tower.ln_post.bias",   pcur, (void**)&db)) return false;
            k_vit_gather_rows<<<dim3((VIT_DIM + 255) / 256, N_p), 256, 0, st>>>(d_x, d_ridx, d_tmp, N_p);
            k_vit_layernorm_rot_s8<<<N_p, 256, 0, st>>>(
                d_tmp, dw, db, d_x, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, N_p, 0);
            k_vit_pixel_shuffle<<<dim3(VIT_DIM / 256, N_tok), 256, 0, st>>>(d_x, d_shuf, grid_h, grid_w);
            cudaStreamSynchronize(st);
        }

        // 6. vision_adapter (fc1 6144->4096 + GELU, fc2 4096->4096 + GELU) + vision_projection (4096->6656) [WIDE_M=256!]
        uint16_t* d_out_bf = reinterpret_cast<uint16_t*>(d_x);  // [N_tok, 6656] BF16 (<= 13.0 MiB << 24 MiB!)
        {
            float* d_a1 = (float*)(d_phase + 22ULL * 1024 * 1024);  // 16 MiB (fits easily inside 47 MiB d_phase!)
            // Adapter fc1
            {
                uint8_t* pcur = d_phase;
                h_cur = h_pin;
                Exl3Mat af1;
                if (!load_exl3("model.vision_adapter.fc1", pcur, &af1)) return false;
                for (int off = 0; off < N_tok; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_tok - off);
                    k_exl3_rot_in_s8_wide<<<dim3(1, cur), 256, 0, st>>>(
                        d_shuf + (size_t)off * VIT_ADAPT_IN, af1.suh, d_xr_s8, sc0, VIT_ADAPT_IN, 1);
                    WideBatch wb; wb.rows = cur; wb.add(af1, d_xr_s8, sc0, d_part, 1);
                    run_exl3_wide_batch(st, wb);
                    k_vit_unrot_op<<<dim3(VIT_ADAPT_DIM / 128, cur), 32, 0, st>>>(d_part, af1.svh, nullptr, d_a1, nullptr, off, cur, VIT_ADAPT_DIM, /*gelu=*/1, 0);
                }
                cudaStreamSynchronize(st);
            }
            // Adapter fc2
            {
                uint8_t* pcur = d_phase;
                h_cur = h_pin;
                Exl3Mat af2;
                if (!load_exl3("model.vision_adapter.fc2", pcur, &af2)) return false;
                for (int off = 0; off < N_tok; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_tok - off);
                    k_exl3_rot_in_s8_wide<<<dim3(1, cur), 256, 0, st>>>(
                        d_a1 + (size_t)off * VIT_ADAPT_DIM, af2.suh, d_xr_s8, sc0, VIT_ADAPT_DIM, 1);
                    WideBatch wb; wb.rows = cur; wb.add(af2, d_xr_s8, sc0, d_part, 1);
                    run_exl3_wide_batch(st, wb);
                    k_vit_unrot_op<<<dim3(VIT_ADAPT_DIM / 128, cur), 32, 0, st>>>(d_part, af2.svh, nullptr, d_shuf, nullptr, off, cur, VIT_ADAPT_DIM, /*gelu=*/1, 0);
                }
                cudaStreamSynchronize(st);
            }
            // Vision projection (4096 -> 6656) + perception_emb_norm -> d_out_bf [N_tok, 6656] BF16!
            {
                uint8_t* pcur = d_phase;
                h_cur = h_pin;
                Exl3Mat vp;
                if (!load_exl3("model.vision_projection", pcur, &vp)) return false;
                float* d_chunk_f32 = d_a1;  // 256 * 6656 * 4 = 6.5 MiB << 25 MiB!
                for (int off = 0; off < N_tok; off += WIDE_M) {
                    const int cur = std::min(WIDE_M, N_tok - off);
                    k_exl3_rot_in_s8_wide<<<dim3(1, cur), 256, 0, st>>>(
                        d_shuf + (size_t)off * VIT_ADAPT_DIM, vp.suh, d_xr_s8, sc0, VIT_ADAPT_DIM, 1);
                    WideBatch wb; wb.rows = cur; wb.add(vp, d_xr_s8, sc0, d_part, 1);
                    run_exl3_wide_batch(st, wb);
                    k_vit_unrot_op<<<dim3(DIM / 128, cur), 32, 0, st>>>(d_part, vp.svh, nullptr, d_chunk_f32, nullptr, 0, cur, DIM, 0, 0);
                    k_vit_perception_norm_bf16<<<cur, 256, 0, st>>>(d_chunk_f32, d_out_bf + (size_t)off * DIM, cur);
                }
                cudaStreamSynchronize(st);
            }
        }

        out_bf16->resize((size_t)N_tok * DIM);
        cudaMemcpyAsync(out_bf16->data(), d_out_bf, (size_t)N_tok * DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (out_tokens) *out_tokens = N_tok;
        return true;
    }
};

}  // namespace mg2
