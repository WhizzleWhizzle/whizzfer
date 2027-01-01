// Whizzfer mg2: Fused Muse-Glimmer-1.5 Layer & Logit Kernels (zero-copy BF16 embed,
// single-pass 26KB-SMEM post-norm + residual + tap + pre-norm + multi-suh Hadamard-128 rotate,
// fused SwiGLU + rotate, and fused lm_head Hadamard + softcap + block-argmax).
#pragma once
#include "mg2_exl3.cuh"
#include "mg2_kv.cuh"
#include "mg2_lora.cuh"

namespace mg2 {

constexpr int VOCAB_PAD  = 202112;   // 1579 * 128 (EXL3 lm_head padded columns; exclude >= VOCAB=202048!)
constexpr int LM_NBLKS   = VOCAB_PAD / 128;  // 1579
constexpr int DF_TAPS    = 5;
constexpr int DF_TAP_IDS[DF_TAPS] = {1, 13, 25, 37, 49};

// Runtime decode/verify parameter block (copied once per step into device memory; read inside CUDA Graphs!)
struct StepParams {
    int32_t pos0;
    int32_t n_nodes;
    int32_t slot_id;
    int32_t toks[MAX_VER];
};

__device__ __forceinline__ float block_sum_256(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const float s = (sh[0] + sh[1]) + (sh[2] + sh[3]) + (sh[4] + sh[5]) + (sh[6] + sh[7]);
    __syncthreads();
    return s;
}

// ---- 1. Zero-VRAM Pinned-Mapped BF16 Embedding + Weightless RMSNorm + L0 Input Norm + 4x Rot
// Grid: M, Block: 256 (8 warps, 26.6 KB SMEM).
// Reads mapped host BF16 embed_tokens -> res[m, DIM] -> optional L0 pre-norm + 4x xrot_f16 (or x_norm_f32 for prefill)!
__global__ void __launch_bounds__(256)
k_mg2_embed_norm_rot(
    const uint16_t* __restrict__ emb_bf16,   // pinned-mapped host BF16 [VOCAB, DIM]
    const int32_t*  __restrict__ toks_fixed,
    const StepParams* __restrict__ d_sp,
    float* __restrict__ res,                 // [M, DIM]
    const uint16_t* __restrict__ l0_in_norm, // [DIM] BF16 (centered: 1 + w)
    float* __restrict__ x_norm_out,          // optional [M, DIM] f32 (used by wide prefill or LoRA)
    const half* __restrict__ suh0, half* __restrict__ xr0,
    const half* __restrict__ suh1, half* __restrict__ xr1,
    const half* __restrict__ suh2, half* __restrict__ xr2,
    const half* __restrict__ suh3, half* __restrict__ xr3,
    int M_fixed, int n_rot,
    const uint16_t* __restrict__ vis_bf16 = nullptr) { // optional pre-normed BF16 vision embeds (used when tok < 0!)
    const int m = blockIdx.x;
    const int M = d_sp ? d_sp->n_nodes : M_fixed;
    if (m >= M) return;
    const int tok = d_sp ? d_sp->toks[m] : toks_fixed[m];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_x[DIM];
    __shared__ float sh[8];

    // 1. Vectorized load of BF16 embedding row (if tok < 0 & vis_bf16 != null -> pre-normed vision token at index -tok-1!)
    const bool is_vis = (tok < 0 && vis_bf16 != nullptr);
    const uint4* erow = is_vis
        ? reinterpret_cast<const uint4*>(vis_bf16 + (size_t)(-tok - 1) * DIM)
        : reinterpret_cast<const uint4*>(emb_bf16 + (size_t)max(0, tok) * DIM);
    float ss = 0.0f;
    for (int i = tid; i < (DIM >> 3); i += 256) {
        const uint4 pk = erow[i];
        const uint32_t us[4] = {pk.x, pk.y, pk.z, pk.w};
        const int d0 = i * 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = bf2f(us[k] & 0xFFFFu);
            const float b = bf2f(us[k] >> 16);
            s_x[d0 + k * 2 + 0] = a;
            s_x[d0 + k * 2 + 1] = b;
            ss = fmaf(a, a, fmaf(b, b, ss));
        }
    }
    ss = block_sum_256(ss, sh);
    // Vision embeddings already went through perception_emb_norm (weightless RMSNorm); text embeddings get weightless RMSNorm here!
    const float inv_emb = is_vis ? 1.0f : rsqrtf(ss * (1.0f / (float)DIM) + RMS_EPS);

    // 2. Write normalized embedding into res[m] and compute L0 pre-norm RMS
    float* rdst = res + (size_t)m * DIM;
    float ss2 = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const int d0 = i * 4;
        float v0 = s_x[d0 + 0] * inv_emb;
        float v1 = s_x[d0 + 1] * inv_emb;
        float v2 = s_x[d0 + 2] * inv_emb;
        float v3 = s_x[d0 + 3] * inv_emb;
        s_x[d0 + 0] = v0; s_x[d0 + 1] = v1; s_x[d0 + 2] = v2; s_x[d0 + 3] = v3;
        reinterpret_cast<float4*>(rdst)[i] = make_float4(v0, v1, v2, v3);
        ss2 = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, ss2))));
    }
    ss2 = block_sum_256(ss2, sh);
    const float inv_in = rsqrtf(ss2 * (1.0f / (float)DIM) + RMS_EPS);

    // 3. Apply L0 centered input_layernorm -> optional x_norm_out + up to 4 rotated FP16 inputs (ZERO local stack!)
    auto do_rot = [&](int k0, float y0, float y1, float y2, float y3, const half* suh, half* xr) {
        float v[4] = {y0, y1, y2, y3};
        if (suh) {
            const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    for (int blk = warp; blk < (DIM / 128); blk += 8) {
        const int k0 = blk * 128 + lane * 4;
        const uint2 nw = *reinterpret_cast<const uint2*>(l0_in_norm + k0);
        const float y0 = s_x[k0 + 0] * inv_in * (1.0f + bf2f(nw.x & 0xFFFFu));
        const float y1 = s_x[k0 + 1] * inv_in * (1.0f + bf2f(nw.x >> 16));
        const float y2 = s_x[k0 + 2] * inv_in * (1.0f + bf2f(nw.y & 0xFFFFu));
        const float y3 = s_x[k0 + 3] * inv_in * (1.0f + bf2f(nw.y >> 16));
        if (x_norm_out) {
            *reinterpret_cast<float4*>(x_norm_out + (size_t)m * DIM + k0) = make_float4(y0, y1, y2, y3);
        }
        if (n_rot >= 1) do_rot(k0, y0, y1, y2, y3, suh0, xr0);
        if (n_rot >= 2) do_rot(k0, y0, y1, y2, y3, suh1, xr1);
        if (n_rot >= 3) do_rot(k0, y0, y1, y2, y3, suh2, xr2);
        if (n_rot >= 4) do_rot(k0, y0, y1, y2, y3, suh3, xr3);
    }
}

// ---- 2. ULTRA-FUSED Post-Sublayer Kernel (1 CTA/token, 256 threads, 26.6 KB SMEM):
//   (a) Reduce EXL3 split-K partials `part_sub[split, M, DIM]` -> Hadamard-128 * svh_sub (+ optional lora_sub)
//   (b) Centered post-norm (`POST_EPS=1e-8`, `1 + post_w`) + residual add into `res[m, DIM]`
//   (c) Optional DFlash-2 tap save into `tap_bf16[m, DF_TAPS, DIM]` at `tap_slot`!
//   (d) Next pre-norm (`RMS_EPS=1e-5`, centered=1 for layers, centered=0 for final_norm)
//   (e) Write optional `x_norm_out` (for LoRA or wide prefill) + up to 4 pre-permuted FP16 `xrot` buffers!
__global__ void __launch_bounds__(256)
k_mg2_post_res_pre_rot(
    const float* __restrict__ part_sub,      // [split, M_buf, DIM]
    const half*  __restrict__ svh_sub,       // [DIM]
    const float* __restrict__ lora_sub,      // optional [M_buf, DIM]
    float*       __restrict__ res,           // [M_buf, DIM]
    const uint16_t* __restrict__ post_w,     // [DIM] BF16 (centered: 1 + w, POST_EPS)
    uint16_t*    __restrict__ tap_bf16,      // optional [M_buf, DF_TAPS, DIM] BF16
    int tap_slot,                            // -1 if no tap, else 0..4
    const uint16_t* __restrict__ pre_w,      // [DIM] BF16 (next norm; nullptr if none)
    int pre_centered,                        // 1 for layer norms, 0 for final norm
    float*       __restrict__ x_norm_out,    // optional [M_buf, DIM] f32 (for LoRA or wide prefill)
    const half* __restrict__ suh0, half* __restrict__ xr0,
    const half* __restrict__ suh1, half* __restrict__ xr1,
    const half* __restrict__ suh2, half* __restrict__ xr2,
    const half* __restrict__ suh3, half* __restrict__ xr3,
    int M_buf, int split, int n_rot, const StepParams* __restrict__ d_sp) {
    const int m = blockIdx.x;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_buf[DIM];
    __shared__ float sh[8];

    // (a) Reduce split-K partials -> Hadamard-128 * svh (+ optional LoRA) -> s_buf + ss_post
    const size_t sp_stride = (size_t)M_buf * DIM;
    float ss_post = 0.0f;
    for (int blk = warp; blk < (DIM / 128); blk += 8) {
        const int k0 = blk * 128 + lane * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(part_sub + (size_t)s * sp_stride + (size_t)m * DIM + k0);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        hadamard128_warp(v);
        if (svh_sub) {
            const uint2 shv = *reinterpret_cast<const uint2*>(svh_sub + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (lora_sub) {
            const float4 lv = *reinterpret_cast<const float4*>(lora_sub + (size_t)m * DIM + k0);
            v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
        }
        s_buf[k0 + 0] = v[0]; s_buf[k0 + 1] = v[1]; s_buf[k0 + 2] = v[2]; s_buf[k0 + 3] = v[3];
        ss_post = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], ss_post))));
    }
    ss_post = block_sum_256(ss_post, sh);
    const float inv_post = rsqrtf(ss_post * (1.0f / (float)DIM) + POST_EPS);

    // (b) Centered post-norm + residual add + optional DFlash-2 tap save + accumulate ss_pre
    float* rrow = res + (size_t)m * DIM;
    uint16_t* trow = (tap_bf16 && tap_slot >= 0) ? (tap_bf16 + ((size_t)m * DF_TAPS + tap_slot) * DIM) : nullptr;
    float ss_pre = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const int d0 = i * 4;
        const float4 rv = reinterpret_cast<const float4*>(rrow)[i];
        const uint2  pw = reinterpret_cast<const uint2*>(post_w)[i];
        const float n0 = rv.x + s_buf[d0 + 0] * inv_post * (1.0f + bf2f(pw.x & 0xFFFFu));
        const float n1 = rv.y + s_buf[d0 + 1] * inv_post * (1.0f + bf2f(pw.x >> 16));
        const float n2 = rv.z + s_buf[d0 + 2] * inv_post * (1.0f + bf2f(pw.y & 0xFFFFu));
        const float n3 = rv.w + s_buf[d0 + 3] * inv_post * (1.0f + bf2f(pw.y >> 16));
        reinterpret_cast<float4*>(rrow)[i] = make_float4(n0, n1, n2, n3);
        s_buf[d0 + 0] = n0; s_buf[d0 + 1] = n1; s_buf[d0 + 2] = n2; s_buf[d0 + 3] = n3;
        if (trow) {
            const uint32_t b01 = (uint32_t)f2bf(n0) | ((uint32_t)f2bf(n1) << 16);
            const uint32_t b23 = (uint32_t)f2bf(n2) | ((uint32_t)f2bf(n3) << 16);
            reinterpret_cast<uint2*>(trow)[i] = make_uint2(b01, b23);
        }
        ss_pre = fmaf(n0, n0, fmaf(n1, n1, fmaf(n2, n2, fmaf(n3, n3, ss_pre))));
    }
    if (!pre_w && !x_norm_out && n_rot == 0) return;

    ss_pre = block_sum_256(ss_pre, sh);
    const float inv_pre = rsqrtf(ss_pre * (1.0f / (float)DIM) + RMS_EPS);

    // (d) & (e) Pre-norm + optional x_norm_out + 1..4 suh * Hadamard-128 -> xrot_f16 (ZERO local stack!)
    auto do_rot = [&](int k0, float y0, float y1, float y2, float y3, const half* suh, half* xr) {
        float v[4] = {y0, y1, y2, y3};
        if (suh) {
            const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    for (int blk = warp; blk < (DIM / 128); blk += 8) {
        const int k0 = blk * 128 + lane * 4;
        float y0 = s_buf[k0 + 0] * inv_pre;
        float y1 = s_buf[k0 + 1] * inv_pre;
        float y2 = s_buf[k0 + 2] * inv_pre;
        float y3 = s_buf[k0 + 3] * inv_pre;
        if (pre_w) {
            const uint2 nw = *reinterpret_cast<const uint2*>(pre_w + k0);
            const float w0 = bf2f(nw.x & 0xFFFFu), w1 = bf2f(nw.x >> 16);
            const float w2 = bf2f(nw.y & 0xFFFFu), w3 = bf2f(nw.y >> 16);
            y0 *= pre_centered ? (1.0f + w0) : w0;
            y1 *= pre_centered ? (1.0f + w1) : w1;
            y2 *= pre_centered ? (1.0f + w2) : w2;
            y3 *= pre_centered ? (1.0f + w3) : w3;
        }
        if (x_norm_out) {
            *reinterpret_cast<float4*>(x_norm_out + (size_t)m * DIM + k0) = make_float4(y0, y1, y2, y3);
        }
        if (n_rot >= 1) do_rot(k0, y0, y1, y2, y3, suh0, xr0);
        if (n_rot >= 2) do_rot(k0, y0, y1, y2, y3, suh1, xr1);
        if (n_rot >= 3) do_rot(k0, y0, y1, y2, y3, suh2, xr2);
        if (n_rot >= 4) do_rot(k0, y0, y1, y2, y3, suh3, xr3);
    }
}

__device__ __forceinline__ float block_sum_1024(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = warp_sum(sh[lane]);
        if (lane == 0) sh[0] = s;
    }
    __syncthreads();
    const float out = sh[0];
    __syncthreads();
    return out;
}

// ---- 2A2. Single-Launch 1024-Thread (32-Warp) Ultra-Low-Latency Post/Pre-Norm + Multi-Rot (for M <= 4!)
// Replaces 3 split-DIM launches + s_unrot_tmp DRAM roundtrip with ONE 32-warp CTA per token (only 2 iters/52 blks)!
__global__ void __launch_bounds__(1024, 1)
k_mg2_post_res_pre_rot_1024(
    const float* __restrict__ part_sub,
    const half*  __restrict__ svh_sub,
    const float* __restrict__ lora_sub,
    float*       __restrict__ res,
    const uint16_t* __restrict__ post_w,
    uint16_t*    __restrict__ tap_bf16,
    int tap_slot,
    const uint16_t* __restrict__ pre_w,
    int pre_centered,
    float*       __restrict__ x_norm_out,
    const half* __restrict__ suh0, half* __restrict__ xr0,
    const half* __restrict__ suh1, half* __restrict__ xr1,
    const half* __restrict__ suh2, half* __restrict__ xr2,
    const half* __restrict__ suh3, half* __restrict__ xr3,
    int M_buf, int split, int n_rot, const StepParams* __restrict__ d_sp) {
    const int m = blockIdx.x;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..31
    const int lane = tid & 31;

    __shared__ float s_buf[DIM];
    __shared__ float sh[32];

    const size_t sp_stride = (size_t)M_buf * DIM;
    float ss_post = 0.0f;
    for (int blk = warp; blk < (DIM / 128); blk += 32) {
        const int k0 = blk * 128 + lane * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(part_sub + (size_t)s * sp_stride + (size_t)m * DIM + k0);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        hadamard128_warp(v);
        if (svh_sub) {
            const uint2 shv = *reinterpret_cast<const uint2*>(svh_sub + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (lora_sub) {
            const float4 lv = *reinterpret_cast<const float4*>(lora_sub + (size_t)m * DIM + k0);
            v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
        }
        s_buf[k0 + 0] = v[0]; s_buf[k0 + 1] = v[1]; s_buf[k0 + 2] = v[2]; s_buf[k0 + 3] = v[3];
        ss_post = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], ss_post))));
    }
    ss_post = block_sum_1024(ss_post, sh);
    const float inv_post = rsqrtf(ss_post * (1.0f / (float)DIM) + POST_EPS);

    float* rrow = res + (size_t)m * DIM;
    uint16_t* trow = (tap_bf16 && tap_slot >= 0) ? (tap_bf16 + ((size_t)m * DF_TAPS + tap_slot) * DIM) : nullptr;
    float ss_pre = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 1024) {
        const int d0 = i * 4;
        const float4 rv = reinterpret_cast<const float4*>(rrow)[i];
        const uint2  pw = reinterpret_cast<const uint2*>(post_w)[i];
        const float n0 = rv.x + s_buf[d0 + 0] * inv_post * (1.0f + bf2f(pw.x & 0xFFFFu));
        const float n1 = rv.y + s_buf[d0 + 1] * inv_post * (1.0f + bf2f(pw.x >> 16));
        const float n2 = rv.z + s_buf[d0 + 2] * inv_post * (1.0f + bf2f(pw.y & 0xFFFFu));
        const float n3 = rv.w + s_buf[d0 + 3] * inv_post * (1.0f + bf2f(pw.y >> 16));
        reinterpret_cast<float4*>(rrow)[i] = make_float4(n0, n1, n2, n3);
        s_buf[d0 + 0] = n0; s_buf[d0 + 1] = n1; s_buf[d0 + 2] = n2; s_buf[d0 + 3] = n3;
        if (trow) {
            const uint32_t b01 = (uint32_t)f2bf(n0) | ((uint32_t)f2bf(n1) << 16);
            const uint32_t b23 = (uint32_t)f2bf(n2) | ((uint32_t)f2bf(n3) << 16);
            reinterpret_cast<uint2*>(trow)[i] = make_uint2(b01, b23);
        }
        ss_pre = fmaf(n0, n0, fmaf(n1, n1, fmaf(n2, n2, fmaf(n3, n3, ss_pre))));
    }
    if (!pre_w && !x_norm_out && n_rot == 0) return;

    ss_pre = block_sum_1024(ss_pre, sh);
    const float inv_pre = rsqrtf(ss_pre * (1.0f / (float)DIM) + RMS_EPS);

    auto do_rot = [&](int k0, float y0, float y1, float y2, float y3, const half* suh, half* xr) {
        float v[4] = {y0, y1, y2, y3};
        if (suh) {
            const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    for (int blk = warp; blk < (DIM / 128); blk += 32) {
        const int k0 = blk * 128 + lane * 4;
        float y0 = s_buf[k0 + 0] * inv_pre;
        float y1 = s_buf[k0 + 1] * inv_pre;
        float y2 = s_buf[k0 + 2] * inv_pre;
        float y3 = s_buf[k0 + 3] * inv_pre;
        if (pre_w) {
            const uint2 nw = *reinterpret_cast<const uint2*>(pre_w + k0);
            const float w0 = bf2f(nw.x & 0xFFFFu), w1 = bf2f(nw.x >> 16);
            const float w2 = bf2f(nw.y & 0xFFFFu), w3 = bf2f(nw.y >> 16);
            y0 *= pre_centered ? (1.0f + w0) : w0;
            y1 *= pre_centered ? (1.0f + w1) : w1;
            y2 *= pre_centered ? (1.0f + w2) : w2;
            y3 *= pre_centered ? (1.0f + w3) : w3;
        }
        if (x_norm_out) {
            *reinterpret_cast<float4*>(x_norm_out + (size_t)m * DIM + k0) = make_float4(y0, y1, y2, y3);
        }
        if (n_rot >= 1) do_rot(k0, y0, y1, y2, y3, suh0, xr0);
        if (n_rot >= 2) do_rot(k0, y0, y1, y2, y3, suh1, xr1);
        if (n_rot >= 3) do_rot(k0, y0, y1, y2, y3, suh2, xr2);
        if (n_rot >= 4) do_rot(k0, y0, y1, y2, y3, suh3, xr3);
    }
}

// ---- 2B. High-Occupancy 208-CTA Split-DIM Post-Norm + Residual + Pre-Norm + Multi-Rot (for M <= 32 verify!)
// Splits DIM=6656 into 13 chunks x 4 Hadamard-128 blocks (= 512 dims/CTA -> 208 CTAs @ M=16, 128 threads = 1 exact block/warp, ZERO loops!)
constexpr int NORM_CHUNKS      = 13;
constexpr int NORM_BLKS_PER_CH = (DIM / 128) / NORM_CHUNKS;  // 52 / 13 = 4 EXACT!

__device__ __forceinline__ float block_sum_128(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// Pass 1: Reduce split-K partials -> Hadamard-128 * svh (+ optional LoRA) -> tmp_sub + partial_ss_post[M, 13]!
// Grid: dim3(13, M), Block: 128 (4 warps = 4 exact blocks -> ZERO loops, 3 CTAs/SM!).
__global__ void __launch_bounds__(128)
k_mg2_post_red_ss(
    const float* __restrict__ part_sub,
    const half*  __restrict__ svh_sub,
    const float* __restrict__ lora_sub,
    float*       __restrict__ tmp_sub,      // [M_buf, DIM] (stays in L2!)
    float*       __restrict__ ss_chunks,    // [M_buf, 13]
    int M_buf, int split, const StepParams* __restrict__ d_sp) {
    const int ch = blockIdx.x;  // 0..12
    const int m  = blockIdx.y;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int warp = threadIdx.x >> 5;  // 0..3 -> 1 exact 128-dim block!
    const int lane = threadIdx.x & 31;
    const int blk  = ch * NORM_BLKS_PER_CH + warp;
    const int k0   = blk * 128 + lane * 4;
    const size_t sp_stride = (size_t)M_buf * DIM;

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < split; ++s) {
        const float4 pv = *reinterpret_cast<const float4*>(part_sub + (size_t)s * sp_stride + (size_t)m * DIM + k0);
        v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
    }
    hadamard128_warp(v);
    if (svh_sub) {
        const uint2 shv = *reinterpret_cast<const uint2*>(svh_sub + k0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }
    if (lora_sub) {
        const float4 lv = *reinterpret_cast<const float4*>(lora_sub + (size_t)m * DIM + k0);
        v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
    }
    *reinterpret_cast<float4*>(tmp_sub + (size_t)m * DIM + k0) = make_float4(v[0], v[1], v[2], v[3]);
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    __shared__ float sh[4];
    ss = block_sum_128(ss, sh);
    if (threadIdx.x == 0) ss_chunks[(size_t)m * NORM_CHUNKS + ch] = ss;
}

// Pass 2: Centered post-norm + residual add into res + optional BF16 tap + partial_ss_pre[M, 13]!
// Grid: dim3(13, M), Block: 128 (each thread handles 1 exact float4 -> ZERO loop!).
__global__ void __launch_bounds__(128)
k_mg2_post_norm_res_ss(
    const float*    __restrict__ tmp_sub,
    const float*    __restrict__ ss_post_chunks,  // [M_buf, 13]
    float*          __restrict__ res,
    const uint16_t* __restrict__ post_w,
    uint16_t*       __restrict__ tap_bf16,
    int tap_slot,
    float*          __restrict__ ss_pre_chunks,   // [M_buf, 13]
    int M_buf, const StepParams* __restrict__ d_sp) {
    const int ch = blockIdx.x;
    const int m  = blockIdx.y;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int tid = threadIdx.x;

    const float* sp_row = ss_post_chunks + (size_t)m * NORM_CHUNKS;
    float ss_tot = 0.0f;
#pragma unroll
    for (int c = 0; c < NORM_CHUNKS; ++c) ss_tot += sp_row[c];
    const float inv_post = rsqrtf(ss_tot * (1.0f / (float)DIM) + POST_EPS);

    const int i = ((ch * NORM_BLKS_PER_CH * 128) >> 2) + tid;  // 1 exact float4/thread!
    const float4 sv = reinterpret_cast<const float4*>(tmp_sub + (size_t)m * DIM)[i];
    float4* rrow    = reinterpret_cast<float4*>(res + (size_t)m * DIM);
    const float4 rv = rrow[i];
    const uint2  pw = reinterpret_cast<const uint2*>(post_w)[i];
    const float n0 = rv.x + sv.x * inv_post * (1.0f + bf2f(pw.x & 0xFFFFu));
    const float n1 = rv.y + sv.y * inv_post * (1.0f + bf2f(pw.x >> 16));
    const float n2 = rv.z + sv.z * inv_post * (1.0f + bf2f(pw.y & 0xFFFFu));
    const float n3 = rv.w + sv.w * inv_post * (1.0f + bf2f(pw.y >> 16));
    rrow[i] = make_float4(n0, n1, n2, n3);
    if (tap_bf16 && tap_slot >= 0) {
        const uint32_t b01 = (uint32_t)f2bf(n0) | ((uint32_t)f2bf(n1) << 16);
        const uint32_t b23 = (uint32_t)f2bf(n2) | ((uint32_t)f2bf(n3) << 16);
        reinterpret_cast<uint2*>(tap_bf16 + ((size_t)m * DF_TAPS + tap_slot) * DIM)[i] = make_uint2(b01, b23);
    }
    float ss = fmaf(n0, n0, fmaf(n1, n1, fmaf(n2, n2, n3 * n3)));
    __shared__ float sh[4];
    ss = block_sum_128(ss, sh);
    if (tid == 0) ss_pre_chunks[(size_t)m * NORM_CHUNKS + ch] = ss;
}

// Pass 3: Next pre-norm + optional x_norm_out + 1..4 suh * Hadamard-128 -> xrot_f16!
// Grid: dim3(13, M), Block: 128 (4 warps = 4 exact blocks -> ZERO loops!).
__global__ void __launch_bounds__(128)
k_mg2_pre_norm_rot(
    const float*    __restrict__ res,
    const float*    __restrict__ ss_pre_chunks,
    const uint16_t* __restrict__ pre_w,
    int pre_centered,
    float*          __restrict__ x_norm_out,
    const half* __restrict__ suh0, half* __restrict__ xr0,
    const half* __restrict__ suh1, half* __restrict__ xr1,
    const half* __restrict__ suh2, half* __restrict__ xr2,
    const half* __restrict__ suh3, half* __restrict__ xr3,
    int M_buf, int n_rot, const StepParams* __restrict__ d_sp) {
    const int ch = blockIdx.x;
    const int m  = blockIdx.y;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* sp_row = ss_pre_chunks + (size_t)m * NORM_CHUNKS;
    float ss_tot = 0.0f;
#pragma unroll
    for (int c = 0; c < NORM_CHUNKS; ++c) ss_tot += sp_row[c];
    const float inv_pre = rsqrtf(ss_tot * (1.0f / (float)DIM) + RMS_EPS);

    const int blk = ch * NORM_BLKS_PER_CH + warp;
    const int k0  = blk * 128 + lane * 4;
    const float4 rv = *reinterpret_cast<const float4*>(res + (size_t)m * DIM + k0);
    float y0 = rv.x * inv_pre, y1 = rv.y * inv_pre, y2 = rv.z * inv_pre, y3 = rv.w * inv_pre;
    if (pre_w) {
        const uint2 nw = *reinterpret_cast<const uint2*>(pre_w + k0);
        const float w0 = bf2f(nw.x & 0xFFFFu), w1 = bf2f(nw.x >> 16);
        const float w2 = bf2f(nw.y & 0xFFFFu), w3 = bf2f(nw.y >> 16);
        y0 *= pre_centered ? (1.0f + w0) : w0;
        y1 *= pre_centered ? (1.0f + w1) : w1;
        y2 *= pre_centered ? (1.0f + w2) : w2;
        y3 *= pre_centered ? (1.0f + w3) : w3;
    }
    if (x_norm_out) {
        *reinterpret_cast<float4*>(x_norm_out + (size_t)m * DIM + k0) = make_float4(y0, y1, y2, y3);
    }
    auto do_rot = [&](const half* suh, half* xr) {
        float v[4] = {y0, y1, y2, y3};
        if (suh) {
            const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_f16(xr + (size_t)m * DIM, k0, v);
    };
    if (n_rot >= 1) do_rot(suh0, xr0);
    if (n_rot >= 2) do_rot(suh1, xr1);
    if (n_rot >= 3) do_rot(suh2, xr2);
    if (n_rot >= 4) do_rot(suh3, xr3);
}

// ---- 3. Fused MLP Gate/Up Reduce + Hadamard * svh (+ optional LoRA) + SwiGLU + Down Rotate -> xrot_f16!
// Supports asymmetric sp_gate vs sp_up (e.g., sp_gate=2 for 3.5bpw, sp_up=3 for 5.0bpw -> balanced CTA work!).
// Grid: dim3(FF / 128, M), Block: 32 (1 warp per 128-dim block -> ZERO shared memory!).
__global__ void __launch_bounds__(32)
k_mg2_swiglu_rot_f16(
    const float* __restrict__ part_gate, const half* __restrict__ svh_gate, const float* __restrict__ lora_gate,
    const float* __restrict__ part_up,   const half* __restrict__ svh_up,   const float* __restrict__ lora_up,
    const half*  __restrict__ down_suh,
    half*        __restrict__ down_xrot_f16,
    float*       __restrict__ mlp_unrot_f32, // optional (non-null for LoRA or wide prefill!)
    int M_buf, int sp_gate, int sp_up, const StepParams* __restrict__ d_sp) {
    const int blk = blockIdx.x;  // 0 .. 155 (FF / 128)
    const int m   = blockIdx.y;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int lane = threadIdx.x;
    const int off  = blk * 128 + lane * 4;
    const size_t sp_stride = (size_t)M_buf * FF;

    float g[4] = {0.f, 0.f, 0.f, 0.f};
    float u[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < sp_gate; ++s) {
        const float4 gv = *reinterpret_cast<const float4*>(part_gate + (size_t)s * sp_stride + (size_t)m * FF + off);
        g[0] += gv.x; g[1] += gv.y; g[2] += gv.z; g[3] += gv.w;
    }
    for (int s = 0; s < sp_up; ++s) {
        const float4 uv = *reinterpret_cast<const float4*>(part_up   + (size_t)s * sp_stride + (size_t)m * FF + off);
        u[0] += uv.x; u[1] += uv.y; u[2] += uv.z; u[3] += uv.w;
    }
    hadamard128_warp(g);
    hadamard128_warp(u);
    if (svh_gate) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_gate + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        g[0] *= s0.x; g[1] *= s0.y; g[2] *= s1.x; g[3] *= s1.y;
    }
    if (svh_up) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_up + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        u[0] *= s0.x; u[1] *= s0.y; u[2] *= s1.x; u[3] *= s1.y;
    }
    if (lora_gate) {
        const float4 lg = *reinterpret_cast<const float4*>(lora_gate + (size_t)m * FF + off);
        g[0] += lg.x; g[1] += lg.y; g[2] += lg.z; g[3] += lg.w;
    }
    if (lora_up) {
        const float4 lu = *reinterpret_cast<const float4*>(lora_up + (size_t)m * FF + off);
        u[0] += lu.x; u[1] += lu.y; u[2] += lu.z; u[3] += lu.w;
    }

    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];

    if (mlp_unrot_f32) {
        *reinterpret_cast<float4*>(mlp_unrot_f32 + (size_t)m * FF + off) = make_float4(y[0], y[1], y[2], y[3]);
    }
    if (down_xrot_f16) {
        if (down_suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(down_suh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            y[0] *= s0.x; y[1] *= s0.y; y[2] *= s1.x; y[3] *= s1.y;
        }
        hadamard128_warp(y);
        store_xrot_f16(down_xrot_f16 + (size_t)m * FF, off, y);
    }
}

// ---- 4A. SUPER-FUSED Wide Prefill Post-Sublayer + Residual + Tap + Pre-Norm + 1..4 Per-Split INT8 Rotators!
// Keeps s_buf[6656] (26.6 KB) + half s_rot[6656] (13.3 KB) = 39.9 KB SMEM (2 CTAs/SM!) -> ELIMINATES s_xnorm DRAM roundtrip & k_exl3_rot_in_s8_seg!
// Supports out_split = 1 (wb3: mlp_gate/mlp_up) or out_split = 2 (wb1: q/k/v/gate, splits at block 26 = 3328 dims!).
// Grid: n (256), Block: 256.
__global__ void __launch_bounds__(256, 2)
k_mg2_pf_post_res_pre_rot_s8(
    const half*     __restrict__ part_sub,      // [split, M, DIM] FP16 partials (2x less DRAM!)
    const half*     __restrict__ svh_sub,       // [DIM]
    const float*    __restrict__ lora_sub,      // optional [M, DIM]
    float*          __restrict__ res,           // [M, DIM]
    const uint16_t* __restrict__ post_w,        // [DIM] BF16 (centered: 1 + w, POST_EPS)
    uint16_t*       __restrict__ tap_bf16,      // optional [M, DF_TAPS, DIM] BF16
    int tap_slot,
    const uint16_t* __restrict__ pre_w,         // [DIM] BF16 (next norm; nullptr if none)
    int pre_centered,
    float*          __restrict__ x_norm_out,    // optional [M, DIM] (non-null ONLY when next layer has LoRA or final_norm!)
    const half* __restrict__ suh0, int8_t* __restrict__ xr0, float* __restrict__ sc0,
    const half* __restrict__ suh1, int8_t* __restrict__ xr1, float* __restrict__ sc1,
    const half* __restrict__ suh2, int8_t* __restrict__ xr2, float* __restrict__ sc2,
    const half* __restrict__ suh3, int8_t* __restrict__ xr3, float* __restrict__ sc3,
    int M, int split, int n_rot, int out_split) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_buf[DIM];
    __shared__ half  s_rot[DIM];
    __shared__ float sh0[8];
    __shared__ float sh1[8];

    // (a) Reduce FP16 split-K partials -> Hadamard-128 * svh (+ optional LoRA) -> s_buf + ss_post
    const size_t sp_stride = (size_t)M * DIM;
    float ss_post = 0.0f;
    for (int blk = warp; blk < (DIM / 128); blk += 8) {
        const int k0 = blk * 128 + lane * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split; ++s) {
            const uint2 pk = *reinterpret_cast<const uint2*>(part_sub + (size_t)s * sp_stride + (size_t)m * DIM + k0);
            const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            v[0] += p0.x; v[1] += p0.y; v[2] += p1.x; v[3] += p1.y;
        }
        hadamard128_warp(v);
        if (svh_sub) {
            const uint2 shv = *reinterpret_cast<const uint2*>(svh_sub + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (lora_sub) {
            const float4 lv = *reinterpret_cast<const float4*>(lora_sub + (size_t)m * DIM + k0);
            v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
        }
        s_buf[k0 + 0] = v[0]; s_buf[k0 + 1] = v[1]; s_buf[k0 + 2] = v[2]; s_buf[k0 + 3] = v[3];
        ss_post = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], ss_post))));
    }
    ss_post = block_sum_256(ss_post, sh0);
    const float inv_post = rsqrtf(ss_post * (1.0f / (float)DIM) + POST_EPS);

    // (b) Centered post-norm + residual add + optional BF16 tap + ss_pre
    float* rrow = res + (size_t)m * DIM;
    uint16_t* trow = (tap_bf16 && tap_slot >= 0) ? (tap_bf16 + ((size_t)m * DF_TAPS + tap_slot) * DIM) : nullptr;
    float ss_pre = 0.0f;
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const int d0 = i * 4;
        const float4 rv = reinterpret_cast<const float4*>(rrow)[i];
        const uint2  pw = reinterpret_cast<const uint2*>(post_w)[i];
        const float n0 = rv.x + s_buf[d0 + 0] * inv_post * (1.0f + bf2f(pw.x & 0xFFFFu));
        const float n1 = rv.y + s_buf[d0 + 1] * inv_post * (1.0f + bf2f(pw.x >> 16));
        const float n2 = rv.z + s_buf[d0 + 2] * inv_post * (1.0f + bf2f(pw.y & 0xFFFFu));
        const float n3 = rv.w + s_buf[d0 + 3] * inv_post * (1.0f + bf2f(pw.y >> 16));
        reinterpret_cast<float4*>(rrow)[i] = make_float4(n0, n1, n2, n3);
        s_buf[d0 + 0] = n0; s_buf[d0 + 1] = n1; s_buf[d0 + 2] = n2; s_buf[d0 + 3] = n3;
        if (trow) {
            const uint32_t b01 = (uint32_t)f2bf(n0) | ((uint32_t)f2bf(n1) << 16);
            const uint32_t b23 = (uint32_t)f2bf(n2) | ((uint32_t)f2bf(n3) << 16);
            reinterpret_cast<uint2*>(trow)[i] = make_uint2(b01, b23);
        }
        ss_pre = fmaf(n0, n0, fmaf(n1, n1, fmaf(n2, n2, fmaf(n3, n3, ss_pre))));
    }
    if (!pre_w && !x_norm_out && n_rot == 0) return;

    ss_pre = block_sum_256(ss_pre, sh0);
    const float inv_pre = rsqrtf(ss_pre * (1.0f / (float)DIM) + RMS_EPS);

    // (c) Pre-norm in-place into s_buf (+ optional x_norm_out ONLY when needed!)
    for (int i = tid; i < (DIM >> 2); i += 256) {
        const int d0 = i * 4;
        float y0 = s_buf[d0 + 0] * inv_pre;
        float y1 = s_buf[d0 + 1] * inv_pre;
        float y2 = s_buf[d0 + 2] * inv_pre;
        float y3 = s_buf[d0 + 3] * inv_pre;
        if (pre_w) {
            const uint2 nw = reinterpret_cast<const uint2*>(pre_w)[i];
            const float w0 = bf2f(nw.x & 0xFFFFu), w1 = bf2f(nw.x >> 16);
            const float w2 = bf2f(nw.y & 0xFFFFu), w3 = bf2f(nw.y >> 16);
            y0 *= pre_centered ? (1.0f + w0) : w0;
            y1 *= pre_centered ? (1.0f + w1) : w1;
            y2 *= pre_centered ? (1.0f + w2) : w2;
            y3 *= pre_centered ? (1.0f + w3) : w3;
        }
        s_buf[d0 + 0] = y0; s_buf[d0 + 1] = y1; s_buf[d0 + 2] = y2; s_buf[d0 + 3] = y3;
        if (x_norm_out) {
            reinterpret_cast<float4*>(x_norm_out + (size_t)m * DIM)[i] = make_float4(y0, y1, y2, y3);
        }
    }
    __syncthreads();
    if (n_rot <= 0) return;

    // (d) In-SMEM 1..4x suh * Hadamard-128 + exact per-split INT8 quantization (ZERO DRAM re-read of s_xnorm!)
    auto do_rot_s8 = [&](const half* suh, int8_t* xr, float* sc_out) {
        float am0 = 0.0f, am1 = 0.0f;
        for (int blk = warp; blk < (DIM / 128); blk += 8) {
            const int k0 = blk * 128 + lane * 4;
            float v[4] = {s_buf[k0 + 0], s_buf[k0 + 1], s_buf[k0 + 2], s_buf[k0 + 3]};
            if (suh) {
                const uint2 shv = *reinterpret_cast<const uint2*>(suh + k0);
                const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
                const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
            }
            hadamard128_warp(v);
            half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(s_rot + k0) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            float am = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            if (out_split == 2 && blk >= 26) am1 = fmaxf(am1, am);
            else                             am0 = fmaxf(am0, am);
        }
        if (lane == 0) { sh0[warp] = am0; sh1[warp] = am1; }
        __syncthreads();
        float max0 = 0.0f, max1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { max0 = fmaxf(max0, sh0[i]); max1 = fmaxf(max1, sh1[i]); }
        const float s0 = fmaxf(max0 / 127.0f, 1e-8f);
        const float s1 = fmaxf(max1 / 127.0f, 1e-8f);
        const float inv0 = (max0 > 0.0f) ? (1.0f / s0) : 0.0f;
        const float inv1 = (max1 > 0.0f) ? (1.0f / s1) : 0.0f;
        if (tid == 0) {
            sc_out[m] = s0;
            if (out_split == 2) sc_out[(size_t)WIDE_M + m] = s1;
        }
        for (int blk = warp; blk < (DIM / 128); blk += 8) {
            const int k_blk = blk * 128;
            const int k0 = k_blk + lane * 4;
            const uint2 pk = *reinterpret_cast<const uint2*>(s_rot + k0);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            float v[4] = {f0.x, f0.y, f1.x, f1.y};
            const float inv = (out_split == 2 && blk >= 26) ? inv1 : inv0;
            store_xrot_s8_warp(xr + (size_t)m * DIM, k_blk, v, inv);
        }
        __syncthreads();
    };
    if (n_rot >= 1) do_rot_s8(suh0, xr0, sc0);
    if (n_rot >= 2) do_rot_s8(suh1, xr1, sc1);
    if (n_rot >= 3) do_rot_s8(suh2, xr2, sc2);
    if (n_rot >= 4) do_rot_s8(suh3, xr3, sc3);
}

// ---- 4B. ULTRA-FUSED Prefill Attention Combine (1 or 4 splits!) + Inv-Hadamard (TQ3) + * sigmoid(gate) + Per-Split INT8 o_proj Rotate!
// Templated on SP_O in {2, 4} so o_reg stays 100% in registers (eliminates STACK:48 spill!).
// Grid: dim3(SP_O, M), Block: 256 (8 warps -> 16 or 8 heads/CTA!).
template <int SP_O>
__global__ void __launch_bounds__(256)
k_mg2_pf_attn_gate_rot_s8(
    const float* __restrict__ pf_attn_in,   // used when nch == 1
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,  // used when nch > 1
    const half*  __restrict__ part_gate, const half* __restrict__ svh_gate, const float* __restrict__ lora_gate,
    const half*  __restrict__ o_suh,
    int8_t*      __restrict__ o_xrot_s8, float* __restrict__ o_xsc,
    float*       __restrict__ attn_unrot_out,  // optional (non-null ONLY when LoRA active!)
    int M, int nch, int split_gate, int inv_had_v) {
    const int sp   = blockIdx.x;  // 0 .. SP_O - 1
    const int m    = blockIdx.y;
    if (m >= M) return;
    const int warp = threadIdx.x >> 5;  // 0 .. 7
    const int lane = threadIdx.x & 31;
    constexpr int H_PER_SP = NQH / SP_O;        // 8 (SP_O=4) or 16 (SP_O=2)
    constexpr int N_ITER   = (H_PER_SP + 7) >> 3;  // 1 or 2 compile-time -> 0 stack spill!
    const int h0 = sp * H_PER_SP;
    const size_t sp_stride = (size_t)M * Q_DIM;

    float o_reg[N_ITER][4];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < N_ITER; ++it) {
        const int hh  = h0 + it * 8 + warp;
        const int off = hh * HD + lane * 4;
        float o[4] = {0.f, 0.f, 0.f, 0.f};
        if (nch <= 1) {
            const float4 av = *reinterpret_cast<const float4*>(pf_attn_in + (size_t)m * Q_DIM + off);
            o[0] = av.x; o[1] = av.y; o[2] = av.z; o[3] = av.w;
        } else {
            const int kh   = hh / GQA;
            const int hloc = hh % GQA;
            float mx = -INFINITY;
            for (int ch = 0; ch < nch; ++ch) {
                const size_t pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA + hloc;
                mx = fmaxf(mx, part_m[pi]);
            }
            float ls = 0.0f;
            for (int ch = 0; ch < nch; ++ch) {
                const size_t pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA + hloc;
                const float pm = part_m[pi];
                if (pm == -INFINITY) continue;
                const float f = __expf(pm - mx);
                ls = fmaf(part_l[pi], f, ls);
                const float4 po = *reinterpret_cast<const float4*>(part_o + pi * HD + lane * 4);
                o[0] = fmaf(po.x, f, o[0]); o[1] = fmaf(po.y, f, o[1]);
                o[2] = fmaf(po.z, f, o[2]); o[3] = fmaf(po.w, f, o[3]);
            }
            const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
            o[0] *= inv_l; o[1] *= inv_l; o[2] *= inv_l; o[3] *= inv_l;
        }
        if (inv_had_v) hadamard128_warp(o);

        float g[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split_gate; ++s) {
            const uint2 pk = *reinterpret_cast<const uint2*>(part_gate + (size_t)s * sp_stride + (size_t)m * Q_DIM + off);
            const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            g[0] += g0.x; g[1] += g0.y; g[2] += g1.x; g[3] += g1.y;
        }
        hadamard128_warp(g);
        if (svh_gate) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh_gate + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            g[0] *= s0.x; g[1] *= s0.y; g[2] *= s1.x; g[3] *= s1.y;
        }
        if (lora_gate) {
            const float4 lg = *reinterpret_cast<const float4*>(lora_gate + (size_t)m * Q_DIM + off);
            g[0] += lg.x; g[1] += lg.y; g[2] += lg.z; g[3] += lg.w;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= 1.0f / (1.0f + __expf(-g[i]));

        if (attn_unrot_out) {
            *reinterpret_cast<float4*>(attn_unrot_out + (size_t)m * Q_DIM + off) = make_float4(o[0], o[1], o[2], o[3]);
        }
        if (o_suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(o_suh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            o[0] *= s0.x; o[1] *= s0.y; o[2] *= s1.x; o[3] *= s1.y;
        }
        hadamard128_warp(o);
        o_reg[it][0] = o[0]; o_reg[it][1] = o[1]; o_reg[it][2] = o[2]; o_reg[it][3] = o[3];
        local_max = fmaxf(local_max, warp_max(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])))));
    }
    __shared__ float wm[8];
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    float sp_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sp_max = fmaxf(sp_max, wm[i]);
    const float sc = fmaxf(sp_max / 127.0f, 1e-8f);
    const float inv_sc = (sp_max > 0.0f) ? (1.0f / sc) : 0.0f;
    if (threadIdx.x == 0) o_xsc[(size_t)sp * WIDE_M + m] = sc;
#pragma unroll
    for (int it = 0; it < N_ITER; ++it) {
        const int hh = h0 + it * 8 + warp;
        store_xrot_s8_warp(o_xrot_s8 + (size_t)m * Q_DIM, hh * HD, o_reg[it], inv_sc);
    }
}

// ---- 4C. ULTRA-FUSED Prefill MLP SwiGLU (FP16 partials!) + Per-Split INT8 mlp_down Rotate!
// 1 CTA per mlp_down split (sp_dn=4 -> 39 blks, 9.98 KB SMEM; sp_dn=2 -> 78 blks, 19.97 KB SMEM!).
// Supports both float and half LoRA delta buffers (half enables full WIDE_M=256 prefill with LoRA!).
// Grid: dim3(sp_dn, M), Block: 256 (8 warps).
template <int SP_DN, typename LoraT = float>
__global__ void __launch_bounds__(256)
k_mg2_pf_swiglu_rot_s8(
    const half*  __restrict__ part_gate, const half* __restrict__ svh_gate, const LoraT* __restrict__ lora_gate,
    const half*  __restrict__ part_up,   const half* __restrict__ svh_up,   const LoraT* __restrict__ lora_up,
    const half*  __restrict__ down_suh,
    int8_t*      __restrict__ down_xrot_s8, float* __restrict__ down_xsc,
    float*       __restrict__ mlp_unrot_f32,  // optional (non-null ONLY when LoRA active!)
    int M, int sp_gate, int sp_up) {
    const int sp   = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int BLKS_PER_SP = (FF / 128) / SP_DN;  // 39 (sp=4) or 78 (sp=2) EXACT!
    const int b0 = sp * BLKS_PER_SP;
    const size_t sp_stride = (size_t)M * FF;

    __shared__ half  s_rot[BLKS_PER_SP * 128];
    __shared__ float wm[8];

    float local_max = 0.0f;
    for (int lb = warp; lb < BLKS_PER_SP; lb += 8) {
        const int k_blk = (b0 + lb) * 128;
        const int off   = k_blk + lane * 4;
        float g[4] = {0.f, 0.f, 0.f, 0.f};
        float u[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < sp_gate; ++s) {
            const uint2 pk = *reinterpret_cast<const uint2*>(part_gate + (size_t)s * sp_stride + (size_t)m * FF + off);
            const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            g[0] += g0.x; g[1] += g0.y; g[2] += g1.x; g[3] += g1.y;
        }
        for (int s = 0; s < sp_up; ++s) {
            const uint2 pk = *reinterpret_cast<const uint2*>(part_up   + (size_t)s * sp_stride + (size_t)m * FF + off);
            const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
            const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
            u[0] += u0.x; u[1] += u0.y; u[2] += u1.x; u[3] += u1.y;
        }
        hadamard128_warp(g);
        hadamard128_warp(u);
        if (svh_gate) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh_gate + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            g[0] *= s0.x; g[1] *= s0.y; g[2] *= s1.x; g[3] *= s1.y;
        }
        if (svh_up) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh_up + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            u[0] *= s0.x; u[1] *= s0.y; u[2] *= s1.x; u[3] *= s1.y;
        }
        if (lora_gate) {
            if constexpr (sizeof(LoraT) == 2) {
                const uint2 pk = *reinterpret_cast<const uint2*>(lora_gate + (size_t)m * FF + off);
                const float2 l0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
                const float2 l1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
                g[0] += l0.x; g[1] += l0.y; g[2] += l1.x; g[3] += l1.y;
            } else {
                const float4 lg = *reinterpret_cast<const float4*>(lora_gate + (size_t)m * FF + off);
                g[0] += lg.x; g[1] += lg.y; g[2] += lg.z; g[3] += lg.w;
            }
        }
        if (lora_up) {
            if constexpr (sizeof(LoraT) == 2) {
                const uint2 pk = *reinterpret_cast<const uint2*>(lora_up + (size_t)m * FF + off);
                const float2 l0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
                const float2 l1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
                u[0] += l0.x; u[1] += l0.y; u[2] += l1.x; u[3] += l1.y;
            } else {
                const float4 lu = *reinterpret_cast<const float4*>(lora_up + (size_t)m * FF + off);
                u[0] += lu.x; u[1] += lu.y; u[2] += lu.z; u[3] += lu.w;
            }
        }
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = (g[i] / (1.0f + __expf(-g[i]))) * u[i];

        if (mlp_unrot_f32) {
            *reinterpret_cast<float4*>(mlp_unrot_f32 + (size_t)m * FF + off) = make_float4(y[0], y[1], y[2], y[3]);
        }
        if (down_suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(down_suh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            y[0] *= s0.x; y[1] *= s0.y; y[2] *= s1.x; y[3] *= s1.y;
        }
        hadamard128_warp(y);
        half2 h0 = __floats2half2_rn(y[0], y[1]), h1 = __floats2half2_rn(y[2], y[3]);
        *reinterpret_cast<uint2*>(s_rot + lb * 128 + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        local_max = fmaxf(local_max, warp_max(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])))));
    }
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    float sp_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sp_max = fmaxf(sp_max, wm[i]);
    const float sc = fmaxf(sp_max / 127.0f, 1e-8f);
    const float inv_sc = (sp_max > 0.0f) ? (1.0f / sc) : 0.0f;
    if (threadIdx.x == 0) down_xsc[(size_t)sp * WIDE_M + m] = sc;

    for (int lb = warp; lb < BLKS_PER_SP; lb += 8) {
        const int k_blk = (b0 + lb) * 128;
        const uint2 pk = *reinterpret_cast<const uint2*>(s_rot + lb * 128 + lane * 4);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
        float y[4] = {f0.x, f0.y, f1.x, f1.y};
        store_xrot_s8_warp(down_xrot_s8 + (size_t)m * FF, k_blk, y, inv_sc);
    }
}

// ---- 4. Prefill Fused Attention Output Inv-Hadamard (if TQ3) + * sigmoid(gate) -> attn_unrot_f32! (legacy fallback)
// Grid: dim3(NQH, M), Block: 32 (1 warp per 128-dim head).
__global__ void __launch_bounds__(32)
k_mg2_pf_attn_gate(
    const float* __restrict__ pf_attn_in,
    const float* __restrict__ part_gate, const half* __restrict__ svh_gate, const float* __restrict__ lora_gate,
    float* __restrict__ attn_unrot_out,
    int M, int split_gate, int inv_had_v) {
    const int hh   = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x;
    const int off  = hh * HD + lane * 4;

    const float4 av = *reinterpret_cast<const float4*>(pf_attn_in + (size_t)m * Q_DIM + off);
    float o[4] = {av.x, av.y, av.z, av.w};
    if (inv_had_v) hadamard128_warp(o);

    float g[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t sp_stride = (size_t)M * Q_DIM;
    for (int s = 0; s < split_gate; ++s) {
        const float4 gv = *reinterpret_cast<const float4*>(part_gate + (size_t)s * sp_stride + (size_t)m * Q_DIM + off);
        g[0] += gv.x; g[1] += gv.y; g[2] += gv.z; g[3] += gv.w;
    }
    hadamard128_warp(g);
    if (svh_gate) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_gate + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        g[0] *= s0.x; g[1] *= s0.y; g[2] *= s1.x; g[3] *= s1.y;
    }
    if (lora_gate) {
        const float4 lg = *reinterpret_cast<const float4*>(lora_gate + (size_t)m * Q_DIM + off);
        g[0] += lg.x; g[1] += lg.y; g[2] += lg.z; g[3] += lg.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= 1.0f / (1.0f + expf(-g[i]));
    *reinterpret_cast<float4*>(attn_unrot_out + (size_t)m * Q_DIM + off) = make_float4(o[0], o[1], o[2], o[3]);
}

// ---- 5. Fused LM-Head Output Hadamard-128 * svh + Softcap (20 * tanh(x * OUT_MULT / 20)) + Per-Block Argmax!
// Masks out EXL3 padding rows [VOCAB .. VOCAB_PAD-1] cleanly!
// Grid: dim3(LM_NBLKS=1579, M), Block: 32.
__global__ void __launch_bounds__(32)
k_mg2_lm_rot_softcap(
    const float* __restrict__ part_lm,    // [M_buf, VOCAB_PAD] (split=1!)
    const half*  __restrict__ svh_lm,     // [VOCAB_PAD]
    float*       __restrict__ logits_out, // optional [M_buf, VOCAB] (null when greedy-only!)
    float*       __restrict__ blk_max_v,  // [M_buf, LM_NBLKS]
    int32_t*     __restrict__ blk_max_i,  // [M_buf, LM_NBLKS]
    int M_buf, int apply_softcap, const StepParams* __restrict__ d_sp) {
    const int blk  = blockIdx.x;  // 0..1578
    const int m    = blockIdx.y;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int lane = threadIdx.x;
    const int n0   = blk * 128 + lane * 4;

    const float4 pv = *reinterpret_cast<const float4*>(part_lm + (size_t)m * VOCAB_PAD + n0);
    float v[4] = {pv.x, pv.y, pv.z, pv.w};
    hadamard128_warp(v);
    if (svh_lm) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_lm + n0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }

    const float inv_cap = OUT_MULT / LOGIT_CAP;
    float bv = -INFINITY;
    int32_t bi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = n0 + i;
        if (idx < VOCAB) {
            float x = apply_softcap ? (LOGIT_CAP * tanhf(v[i] * inv_cap)) : v[i];
            if (logits_out) logits_out[(size_t)m * VOCAB + idx] = x;
            if (x > bv) { bv = x; bi = idx; }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        blk_max_v[(size_t)m * LM_NBLKS + blk] = bv;
        blk_max_i[(size_t)m * LM_NBLKS + blk] = bi;
    }
}

// ---- 6. Reduce 1579 block-maxes -> d_amax[M]! Grid: M, Block: 256 (~2 us!).
__global__ void __launch_bounds__(256)
k_mg2_argmax_reduce(
    const float*   __restrict__ blk_max_v,
    const int32_t* __restrict__ blk_max_i,
    int32_t*       __restrict__ d_amax,
    int M_buf, const StepParams* __restrict__ d_sp) {
    const int m = blockIdx.x;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float bv = -INFINITY;
    int32_t bi = 0;
    const float*   vr = blk_max_v + (size_t)m * LM_NBLKS;
    const int32_t* ir = blk_max_i + (size_t)m * LM_NBLKS;
    for (int i = tid; i < LM_NBLKS; i += 256) {
        const float v = vr[i];
        const int32_t idx = ir[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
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
        if (lane == 0) d_amax[m] = bi;
    }
}

// ---- 7. Ultra-Fast Exact 2-Stage GPU Top-K (K <= 64) using precomputed per-block maxes `blk_max_v[M, 1579]`!
// Theorem: The global Top-K tokens MUST lie inside the Top-K 128-token blocks (100% mathematically exact!).
// Reads ONLY 38 KB/row instead of 64 * 808 KB = 51.7 MB/row -> 175x faster (~0.08 ms vs 14.2 ms)!
// Grid: M, Block: 512 (16 warps).
__global__ void __launch_bounds__(512)
k_mg2_topk64(const float* __restrict__ logits, const float* __restrict__ blk_max_v,
             int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
             int K, int M_buf, const StepParams* __restrict__ d_sp) {
    const int m = blockIdx.x;
    const int n_live = d_sp ? d_sp->n_nodes : M_buf;
    if (m >= n_live) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float   sv[16];
    __shared__ int32_t si[16];
    __shared__ int32_t s_win;
    __shared__ int32_t s_topb[64];

    // Stage 1: Pick exact Top-K 128-token blocks from blk_max_v[m, 0..LM_NBLKS-1] (4 regs/thread, 0 DRAM re-reads!)
    const float* brow = blk_max_v + (size_t)m * LM_NBLKS;
    float   bv_arr[4];
    int32_t bi_arr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = j * 512 + tid;
        bi_arr[j] = b;
        bv_arr[j] = (b < LM_NBLKS) ? brow[b] : -INFINITY;
    }

    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (bv_arr[j] > bv || (bv_arr[j] == bv && bi_arr[j] < bi)) { bv = bv_arr[j]; bi = bi_arr[j]; }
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
            bv = (lane < 16) ? sv[lane] : -INFINITY;
            bi = (lane < 16) ? si[lane] : 0;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_win = bi; s_topb[k] = bi; }
        }
        __syncthreads();
        const int32_t win = s_win;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (bi_arr[j] == win) bv_arr[j] = -INFINITY;
        }
    }

    // Stage 2: Load ONLY the K*128 (<= 8,192) exact logits from those Top-K blocks into 16 regs/thread!
    const float* row = logits + (size_t)m * VOCAB;
    float   lv[16];
    int32_t li[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int pos  = j * 512 + tid;
        const int bidx = pos >> 7;
        const int off  = pos & 127;
        if (bidx < K) {
            const int tok = s_topb[bidx] * 128 + off;
            if (tok < VOCAB) { lv[j] = row[tok]; li[j] = tok; }
            else             { lv[j] = -INFINITY; li[j] = 0; }
        } else {
            lv[j] = -INFINITY; li[j] = 0;
        }
    }

    // Stage 3: Exact Top-K selection purely in registers (ZERO global memory reads!)
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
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
            bv = (lane < 16) ? sv[lane] : -INFINITY;
            bi = (lane < 16) ? si[lane] : 0;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win = bi;
                out_ids[(size_t)m * K + k]  = bi;
                out_vals[(size_t)m * K + k] = bv;
            }
        }
        __syncthreads();
        const int32_t win = s_win;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (li[j] == win) lv[j] = -INFINITY;
        }
    }
}

}  // namespace mg2
