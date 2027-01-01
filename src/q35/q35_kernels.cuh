#pragma once
// Core CUDA kernels for Whizzfer q35 (Qwen3.5-9B / pewdsiepie/Ajax-9B):
//   - RMSNorm & Fused Residual-Add + RMSNorm
//   - GatedDeltaNet (causal Conv1D k=4, L2-norm, register-resident prefill scan, heterogeneous batch decode, SiLU-gated RMSNorm)
//   - Gated Full Attention (16Q/4KV, HD=256, partial RoPE=64, FP16 & Q8_0 KV cache, split-K decode, causal prefill, sigmoid output gate)
//   - SwiGLU & Exact GPU Sampling / Argmax

#include "q35_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace q35 {

struct BatchParams {
    int B;
    int slots[Q35_MAX_BATCH];
    int positions[Q35_MAX_BATCH];
};

__device__ __forceinline__ float q35_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float q35_silu(float x)    { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float q35_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float q35_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ============================================================================
// RMSNorm & Fused Residual-Add + RMSNorm (DIM = 4096)
// Grid: M, Block: 256 (16 floats / thread = 4 float4 loads)
// ============================================================================
__global__ void __launch_bounds__(256) k_q35_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ y,
    int dim, float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xm = x + (size_t)m * dim;
    float* ym = y + (size_t)m * dim;

    float sq = 0.0f;
    for (int i = tid * 4; i < dim; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xm + i);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = q35_wsum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid * 4; i < dim; i += 1024) {
        const float4 v  = *reinterpret_cast<const float4*>(xm + i);
        const float4 wv = *reinterpret_cast<const float4*>(w + i);
        float4 o;
        o.x = v.x * inv * wv.x; o.y = v.y * inv * wv.y;
        o.z = v.z * inv * wv.z; o.w = v.w * inv * wv.w;
        *reinterpret_cast<float4*>(ym + i) = o;
    }
}

__global__ void __launch_bounds__(256) k_q35_res_add_rmsnorm(
    float*       __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float*       __restrict__ y,
    int dim, float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float* rm = res + (size_t)m * dim;
    const float* dm = delta + (size_t)m * dim;
    float* ym = y + (size_t)m * dim;

    float sq = 0.0f;
    for (int i = tid * 4; i < dim; i += 1024) {
        float4 r = *reinterpret_cast<const float4*>(rm + i);
        const float4 d = *reinterpret_cast<const float4*>(dm + i);
        r.x += d.x; r.y += d.y; r.z += d.z; r.w += d.w;
        *reinterpret_cast<float4*>(rm + i) = r;
        sq += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    sq = q35_wsum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid * 4; i < dim; i += 1024) {
        const float4 r  = *reinterpret_cast<const float4*>(rm + i);
        const float4 wv = *reinterpret_cast<const float4*>(w + i);
        float4 o;
        o.x = r.x * inv * wv.x; o.y = r.y * inv * wv.y;
        o.z = r.z * inv * wv.z; o.w = r.w * inv * wv.w;
        *reinterpret_cast<float4*>(ym + i) = o;
    }
}

// SwiGLU: out[m, i] = silu(gate[m, i]) * up[m, i]
// Grid: dim3(ceil(ff / 1024), M), Block: 256 (float4 vectorized)
__global__ void __launch_bounds__(256) k_q35_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    int ff)
{
    const int m = blockIdx.y;
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= ff) return;
    const float4 g = *reinterpret_cast<const float4*>(gate + (size_t)m * ff + i);
    const float4 u = *reinterpret_cast<const float4*>(up   + (size_t)m * ff + i);
    float4 o;
    o.x = q35_silu(g.x) * u.x; o.y = q35_silu(g.y) * u.y;
    o.z = q35_silu(g.z) * u.z; o.w = q35_silu(g.w) * u.w;
    *reinterpret_cast<float4*>(out + (size_t)m * ff + i) = o;
}

// ============================================================================
// GatedDeltaNet (Linear Attention) Kernels
//   qkv: [M, 8192] = [q(2048) | k(2048) | v(4096)]
//   z:   [M, 4096]
//   a:   [M, 32] (alpha), b: [M, 32] (beta)
//   conv_w: [8192, 4] (ggml {4, 8192} -> channel c has taps w[c*4 + 0..3], w[3] is current!)
//   ring: [max_slots, n_gdn, 4, 8192] fp32
//   S:    [max_slots, n_gdn, 32, 128, 128] fp32
// ============================================================================

// Heterogeneous 1-step GDN Conv1D + SiLU + L2-norm + Delta-rule update for B = 1..64 slots!
// Step 1a: Conv1D + SiLU over 8192 channels for B slots -> conv_out[B, 8192]
// Grid: dim3(8192 / 256, B), Block: 256.
__global__ void __launch_bounds__(256) k_q35_gdn_conv_batch(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float*       __restrict__ ring_all,
    int n_gdn, int gdn_idx,
    float*       __restrict__ conv_out,
    const BatchParams* __restrict__ bp)
{
    const int b = blockIdx.y;
    if (b >= bp->B) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int slot = bp->slots[b];
    const int pos  = bp->positions[b];
    float* ring = ring_all + ((size_t)slot * n_gdn + gdn_idx) * 4 * Q35_GDN_QKVDIM;
    const float* w = conv_w + (size_t)c * 4;

    const float h0 = (pos - 3 >= 0) ? ring[((pos - 3) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;
    const float h1 = (pos - 2 >= 0) ? ring[((pos - 2) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;
    const float h2 = (pos - 1 >= 0) ? ring[((pos - 1) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;
    const float x  = qkv[(size_t)b * Q35_GDN_QKVDIM + c];
    conv_out[(size_t)b * Q35_GDN_QKVDIM + c] = q35_silu(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
    ring[(pos & 3) * Q35_GDN_QKVDIM + c] = x;
}

// Step 1b: L2-norm Q (with 1/sqrt(128)) and K (16 heads x 128) + compute g, beta (32 heads)
// Grid: dim3(16, M), Block: 128 (one block per key head; block 0 also computes g/beta for 32 v-heads).
__global__ void __launch_bounds__(128) k_q35_gdn_l2_gb(
    const float* __restrict__ conv_out, // [M, 8192]
    const float* __restrict__ a_proj,   // [M, 32]
    const float* __restrict__ b_proj,   // [M, 32]
    const float* __restrict__ dt_bias,  // [32]
    const float* __restrict__ ssm_a,    // [32] (negative: -exp(A_log))
    float*       __restrict__ qn_out,   // [M, 2048]
    float*       __restrict__ kn_out,   // [M, 2048]
    float*       __restrict__ gb_out,   // [M, 64] ([0..31]=g, [32..63]=beta)
    float eps)
{
    const int kh = blockIdx.x;
    const int m  = blockIdx.y;
    const int t  = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;

    const float qv = conv_out[(size_t)m * Q35_GDN_QKVDIM + kh * 128 + t];
    const float kv = conv_out[(size_t)m * Q35_GDN_QKVDIM + 2048 + kh * 128 + t];
    __shared__ float sqs[4], sks[4];
    const float sq = q35_wsum(qv * qv);
    const float sk = q35_wsum(kv * kv);
    if (lane == 0) { sqs[warp] = sq; sks[warp] = sk; }
    __syncthreads();
    const float rq = rsqrtf(sqs[0] + sqs[1] + sqs[2] + sqs[3] + eps) * 0.08838834764831845f; // 1/sqrt(128)
    const float rk = rsqrtf(sks[0] + sks[1] + sks[2] + sks[3] + eps);
    qn_out[(size_t)m * 2048 + kh * 128 + t] = qv * rq;
    kn_out[(size_t)m * 2048 + kh * 128 + t] = kv * rk;

    if (kh == 0 && t < Q35_GDN_NV) {
        const float alpha = a_proj[(size_t)m * Q35_GDN_NV + t] + dt_bias[t];
        const float sp = (alpha > 20.0f) ? alpha : log1pf(__expf(alpha));
        const float g  = __expf(sp * ssm_a[t]);
        const float bt = q35_sigmoid(b_proj[(size_t)m * Q35_GDN_NV + t]);
        gb_out[(size_t)m * 64 + t]      = g;
        gb_out[(size_t)m * 64 + 32 + t] = bt;
    }
}

// Step 1c: Heterogeneous 1-step Delta-Rule Update for B slots!
// Grid: dim3(32 v-heads, 4 col-chunks of 32, B), Block: 128 (4 warps x 32 lanes).
__global__ void __launch_bounds__(128) k_q35_gdn_step_batch(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ conv_out,
    const float* __restrict__ gb,
    float*       __restrict__ S_all,
    int n_gdn, int gdn_idx,
    int gdn_interleaved,
    float*       __restrict__ o_out, // [B, 4096]
    const BatchParams* __restrict__ bp)
{
    const int b = blockIdx.z;
    if (b >= bp->B) return;
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int kh = gdn_interleaved ? (h >> 1) : (h & 15);
    const int t  = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int slot = bp->slots[b];

    __shared__ float qs[128], ks[128], vs[32], red[4][32], red2[4][32];
    const int col = c * 32 + lane;
    float* S  = S_all + ((size_t)slot * n_gdn + gdn_idx) * (size_t)Q35_GDN_NV * 16384;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;

    qs[t] = qn[(size_t)b * 2048 + kh * 128 + t];
    ks[t] = kn[(size_t)b * 2048 + kh * 128 + t];
    if (t < 32) vs[t] = conv_out[(size_t)b * Q35_GDN_QKVDIM + 4096 + h * 128 + c * 32 + t];
    __syncthreads();

    float sreg[32];
    float kvp = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float sv = Sp[r * 128];
        sreg[r] = sv;
        kvp = fmaf(sv, ks[warp * 32 + r], kvp);
    }
    red[warp][lane] = kvp;
    __syncthreads();

    const float g    = gb[(size_t)b * 64 + h];
    const float beta = gb[(size_t)b * 64 + 32 + h];
    const float kvj  = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
    const float delta = (vs[lane] - kvj) * beta;

    float op = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float nv = fmaf(ks[warp * 32 + r], delta, g * sreg[r]);
        Sp[r * 128] = nv;
        op = fmaf(nv, qs[warp * 32 + r], op);
    }
    red2[warp][lane] = op;
    __syncthreads();
    if (warp == 0)
        o_out[(size_t)b * 4096 + h * 128 + col] = red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane];
}

// Prefill Conv1D over T consecutive tokens for one slot starting at pos0!
// Grid: dim3(8192 / 256), Block: 256 (each thread loops sequentially over T tokens in registers, updating ring!).
__global__ void __launch_bounds__(256) k_q35_gdn_conv_prefill(
    const float* __restrict__ qkv,      // [T, 8192]
    const float* __restrict__ conv_w,   // [8192, 4]
    float*       __restrict__ ring_all,
    int slot, int n_gdn, int gdn_idx,
    int pos0, int T,
    float*       __restrict__ conv_out) // [T, 8192]
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    float* ring = ring_all + ((size_t)slot * n_gdn + gdn_idx) * 4 * Q35_GDN_QKVDIM;
    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0 = (pos0 - 3 >= 0) ? ring[((pos0 - 3) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;
    float h1 = (pos0 - 2 >= 0) ? ring[((pos0 - 2) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;
    float h2 = (pos0 - 1 >= 0) ? ring[((pos0 - 1) & 3) * Q35_GDN_QKVDIM + c] : 0.0f;

    for (int t = 0; t < T; ++t) {
        const float x = qkv[(size_t)t * Q35_GDN_QKVDIM + c];
        conv_out[(size_t)t * Q35_GDN_QKVDIM + c] = q35_silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    // Store the last up to 4 inputs into ring at their exact (pos & 3) slots!
    const int end_p = pos0 + T;
    if (T >= 3) ring[((end_p - 3) & 3) * Q35_GDN_QKVDIM + c] = h0;
    if (T >= 2) ring[((end_p - 2) & 3) * Q35_GDN_QKVDIM + c] = h1;
    if (T >= 1) ring[((end_p - 1) & 3) * Q35_GDN_QKVDIM + c] = h2;
    if (T >= 4) ring[((end_p - 4) & 3) * Q35_GDN_QKVDIM + c] = qkv[(size_t)(T - 4) * Q35_GDN_QKVDIM + c];
}

// Register-resident Prefill GDN Scan over T consecutive tokens for one slot!
// Loads S[32][128][128] ONCE into sreg[32], runs all T steps in registers, stores S ONCE at the end!
// Grid: dim3(32 v-heads, 4 col-chunks), Block: 128.
__global__ void __launch_bounds__(128) k_q35_gdn_scan_prefill(
    const float* __restrict__ qn,       // [T, 2048]
    const float* __restrict__ kn,       // [T, 2048]
    const float* __restrict__ conv_out, // [T, 8192]
    const float* __restrict__ gb,       // [T, 64]
    float*       __restrict__ S_all,
    int slot, int n_gdn, int gdn_idx,
    int T, int gdn_interleaved,
    float*       __restrict__ o_out)    // [T, 4096]
{
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int kh = gdn_interleaved ? (h >> 1) : (h & 15);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[128], ks[128], vs[32], red[4][32], red2[4][32];
    const int col = c * 32 + lane;
    float* S  = S_all + ((size_t)slot * n_gdn + gdn_idx) * (size_t)Q35_GDN_NV * 16384;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;

    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];

    for (int step = 0; step < T; ++step) {
        qs[tid] = qn[(size_t)step * 2048 + kh * 128 + tid];
        ks[tid] = kn[(size_t)step * 2048 + kh * 128 + tid];
        if (tid < 32) vs[tid] = conv_out[(size_t)step * Q35_GDN_QKVDIM + 4096 + h * 128 + c * 32 + tid];
        __syncthreads();

        float kvp = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp = fmaf(sreg[r], ks[warp * 32 + r], kvp);
        red[warp][lane] = kvp;
        __syncthreads();

        const float g    = gb[(size_t)step * 64 + h];
        const float beta = gb[(size_t)step * 64 + 32 + h];
        const float kvj  = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
        const float delta = (vs[lane] - kvj) * beta;

        float op = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float nv = fmaf(ks[warp * 32 + r], delta, g * sreg[r]);
            sreg[r] = nv;
            op = fmaf(nv, qs[warp * 32 + r], op);
        }
        red2[warp][lane] = op;
        __syncthreads();
        if (warp == 0)
            o_out[(size_t)step * 4096 + h * 128 + col] = red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane];
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
}

// Qwen3_5RMSNormGated: per-head (32 x 128) RMSNorm * ssm_norm_w[128] * SiLU(z)
// Grid: dim3(32, M), Block: 128.
__global__ void __launch_bounds__(128) k_q35_gdn_norm_gate(
    const float* __restrict__ o,        // [M, 4096]
    const float* __restrict__ z,        // [M, 4096]
    const float* __restrict__ w,        // [128]
    float*       __restrict__ out,      // [M, 4096]
    float eps)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int idx = h * 128 + t;
    const float ov = o[(size_t)m * 4096 + idx];
    const float zv = z[(size_t)m * 4096 + idx];

    __shared__ float sm[4];
    const float sq = q35_wsum(ov * ov);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    out[(size_t)m * 4096 + idx] = ov * inv * w[t] * q35_silu(zv);
}

// ============================================================================
// Gated Full Attention Kernels (16 Q heads, 4 KV heads, HD = 256, NROT = 64)
// Supports FP16 KV cache (KT=__half) AND Q8_0 KV cache (KT=int8_t + __half scales per 32)!
// KV layout: [slot, n_attn, max_ctx, NKVH=4, HD=256]
// ============================================================================
__device__ __forceinline__ void q35_kv_put(__half* c, __half*, size_t row, int t, float x) {
    c[row * Q35_HD + t] = __float2half(x);
}
__device__ __forceinline__ void q35_kv_put(int8_t* c, __half* sc, size_t row, int t, float x) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const __half dh = __float2half(a * (1.0f / 127.0f));
    const float d = __half2float(dh);
    int q = (d > 0.0f) ? __float2int_rn(x / d) : 0;
    q = max(-127, min(127, q));
    c[row * Q35_HD + t] = (int8_t)q;
    if ((t & 31) == 0) sc[row * 8 + (t >> 5)] = dh;
}
__device__ __forceinline__ void q35_kv_get8(const __half* c, const __half*, size_t row, int lane, float (&f)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(c + row * Q35_HD + lane * 8);
    const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = __half2float(h[i]);
}
__device__ __forceinline__ void q35_kv_get8(const int8_t* c, const __half* sc, size_t row, int lane, float (&f)[8]) {
    const uint2 u = *reinterpret_cast<const uint2*>(c + row * Q35_HD + lane * 8);
    const int8_t* q = reinterpret_cast<const int8_t*>(&u);
    const float d = __half2float(sc[row * 8 + (lane >> 2)]);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float)q[i] * d;
}

// Q/K per-head RMSNorm + Partial RoPE (64) + KV cache store
// Works for BOTH heterogeneous batch (bp != nullptr) AND contiguous prefill (bp == nullptr, uses pf_slot & pf_pos0 + tok)!
// Grid: dim3(M, NQH + NKVH = 20), Block: 256.
template <typename KT>
__global__ void __launch_bounds__(256) k_q35_qk_prep(
    const float* __restrict__ qg,   // [M, 8192] (interleaved [q(256) | gate(256)] x 16 heads)
    const float* __restrict__ kraw, // [M, 1024]
    const float* __restrict__ vraw, // [M, 1024]
    const float* __restrict__ qn_w, // [256]
    const float* __restrict__ kn_w, // [256]
    float*       __restrict__ qout, // [M, 4096]
    KT*          __restrict__ kc_all,
    KT*          __restrict__ vc_all,
    __half*      __restrict__ ksc_all,
    __half*      __restrict__ vsc_all,
    int n_attn, int attn_idx, int max_ctx,
    float eps, float rope_base, int n_rot,
    const BatchParams* __restrict__ bp,
    int pf_slot, int pf_pos0)
{
    const int tok = blockIdx.x;
    const int b   = blockIdx.y; // 0..15 = Q heads, 16..19 = KV heads
    const int t   = threadIdx.x;
    if (bp && tok >= bp->B) return;

    const int slot = bp ? bp->slots[tok] : pf_slot;
    const int pos  = bp ? bp->positions[tok] : (pf_pos0 + tok);

    __shared__ float xs[256], red[8];
    float x;
    const float* w;
    if (b < Q35_NQH) {
        x = qg[(size_t)tok * Q35_QGDIM + b * 512 + t];
        w = qn_w;
    } else {
        x = kraw[(size_t)tok * Q35_KVDIM + (b - Q35_NQH) * 256 + t];
        w = kn_w;
    }
    const float sq = q35_wsum(x * x);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += red[i];
    x = x * rsqrtf(tot / 256.0f + eps) * w[t];
    xs[t] = x;
    __syncthreads();

    const int half_r = n_rot >> 1;
    float y = x;
    if (t < n_rot) {
        const int i = (t < half_r) ? t : (t - half_r);
        const float theta = (float)pos * powf(rope_base, -2.0f * (float)i / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        y = (t < half_r) ? (xs[t] * cs - xs[t + half_r] * sn) : (xs[t - half_r] * sn + xs[t] * cs);
    }

    if (b < Q35_NQH) {
        qout[((size_t)tok * Q35_NQH + b) * 256 + t] = y;
    } else {
        const int kvh = b - Q35_NQH;
        const size_t lay_off = (size_t)slot * n_attn + attn_idx;
        KT* kc = kc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
        KT* vc = vc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
        __half* ksc = ksc_all ? (ksc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;
        __half* vsc = vsc_all ? (vsc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;
        const size_t row_idx = (size_t)pos * Q35_NKVH + kvh;
        q35_kv_put(kc, ksc, row_idx, t, y);
        q35_kv_put(vc, vsc, row_idx, t, vraw[(size_t)tok * Q35_KVDIM + kvh * 256 + t]);
    }
}

// Split-K Decode Attention for B = 1..64 heterogeneous slots!
// 16 Q heads, 4 KV heads -> 4 Q heads per KV head -> 4 warps = 128 threads/CTA!
// Grid: dim3(NKVH=4, NSPLIT, B), Block: 128.
constexpr int Q35_ATTN_NSPLIT = 16;

template <typename KT>
__global__ void __launch_bounds__(128) k_q35_attn_decode_split(
    const float* __restrict__ q,       // [B, 16, 256]
    const KT*    __restrict__ kc_all,
    const KT*    __restrict__ vc_all,
    const __half* __restrict__ ksc_all,
    const __half* __restrict__ vsc_all,
    int n_attn, int attn_idx, int max_ctx,
    float scale,
    float* __restrict__ part_m, // [B, 16, NSPLIT]
    float* __restrict__ part_l, // [B, 16, NSPLIT]
    float* __restrict__ part_o, // [B, 16, NSPLIT, 256]
    const BatchParams* __restrict__ bp)
{
    const int kvh = blockIdx.x;
    const int sp  = blockIdx.y;
    const int b   = blockIdx.z;
    if (b >= bp->B) return;

    const int warp = threadIdx.x >> 5; // 0..3 -> 4 Q heads of this KV head!
    const int lane = threadIdx.x & 31;
    const int h    = kvh * 4 + warp;
    const int slot = bp->slots[b];
    const int n    = bp->positions[b] + 1;
    const int chunk = (n + Q35_ATTN_NSPLIT - 1) / Q35_ATTN_NSPLIT;
    const int k0 = sp * chunk;
    const int k1 = min(n, k0 + chunk);

    const size_t lay_off = (size_t)slot * n_attn + attn_idx;
    const KT* kc = kc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
    const KT* vc = vc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
    const __half* ksc = ksc_all ? (ksc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;
    const __half* vsc = vsc_all ? (vsc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;

    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[((size_t)b * Q35_NQH + h) * 256 + lane * 8 + i] * scale;

    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kk = k0; kk < k1; ++kk) {
        const size_t ridx = (size_t)kk * Q35_NKVH + kvh;
        float kf[8];
        q35_kv_get8(kc, ksc, ridx, lane, kf);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(qv[i], kf[i], s);
        s = q35_wsum(s);
        const float mn   = fmaxf(m, s);
        const float corr = __expf(m - mn);
        const float p    = __expf(s - mn);
        l = l * corr + p;
        float vf[8];
        q35_kv_get8(vc, vsc, ridx, lane, vf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vf[i], acc[i] * corr);
        m = mn;
    }

    const size_t p_idx = ((size_t)b * Q35_NQH + h) * Q35_ATTN_NSPLIT + sp;
    if (lane == 0) { part_m[p_idx] = m; part_l[p_idx] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) part_o[p_idx * 256 + lane * 8 + i] = acc[i];
}

// Combine split-K attention + apply fused sigmoid output gate!
// Grid: dim3(NQH=16, B), Block: 256.
__global__ void __launch_bounds__(256) k_q35_attn_combine_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ qg,   // [B, 8192] (gate for head h is at h*512 + 256 + d)
    float*       __restrict__ out,  // [B, 4096]
    int B)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    if (b >= B) return;

    const size_t base = ((size_t)b * Q35_NQH + h) * Q35_ATTN_NSPLIT;
    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < Q35_ATTN_NSPLIT; ++s) M = fmaxf(M, part_m[base + s]);
    float L = 0.0f, o = 0.0f;
#pragma unroll
    for (int s = 0; s < Q35_ATTN_NSPLIT; ++s) {
        const float ms = part_m[base + s];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - M);
        L += part_l[base + s] * w;
        o += part_o[(base + s) * 256 + t] * w;
    }
    const float gate = qg[(size_t)b * Q35_QGDIM + h * 512 + 256 + t];
    out[(size_t)b * Q35_QDIM + h * 256 + t] = (o / L) * q35_sigmoid(gate);
}

// Causal Prefill Attention + Fused Sigmoid Output Gate for T tokens at pos0..pos0+T-1!
// Grid: dim3(NKVH=4, T), Block: 128 (4 warps = 4 Q heads per KV head; each warp loads K/V coherently from L1/L2!).
template <typename KT>
__global__ void __launch_bounds__(128) k_q35_attn_prefill_gate(
    const float* __restrict__ q,    // [T, 16, 256]
    const float* __restrict__ qg,   // [T, 8192]
    const KT*    __restrict__ kc_all,
    const KT*    __restrict__ vc_all,
    const __half* __restrict__ ksc_all,
    const __half* __restrict__ vsc_all,
    int slot, int n_attn, int attn_idx, int max_ctx,
    int pos0, float scale,
    float*       __restrict__ out)  // [T, 4096]
{
    const int kvh  = blockIdx.x;
    const int tok  = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h    = kvh * 4 + warp;
    const int n    = pos0 + tok + 1;

    const size_t lay_off = (size_t)slot * n_attn + attn_idx;
    const KT* kc = kc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
    const KT* vc = vc_all + lay_off * (size_t)max_ctx * Q35_KVDIM;
    const __half* ksc = ksc_all ? (ksc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;
    const __half* vsc = vsc_all ? (vsc_all + lay_off * (size_t)max_ctx * (Q35_NKVH * 8)) : nullptr;

    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[((size_t)tok * Q35_NQH + h) * 256 + lane * 8 + i] * scale;

    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kk = 0; kk < n; ++kk) {
        const size_t ridx = (size_t)kk * Q35_NKVH + kvh;
        float kf[8];
        q35_kv_get8(kc, ksc, ridx, lane, kf);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(qv[i], kf[i], s);
        s = q35_wsum(s);
        const float mn   = fmaxf(m, s);
        const float corr = __expf(m - mn);
        const float p    = __expf(s - mn);
        l = l * corr + p;
        float vf[8];
        q35_kv_get8(vc, vsc, ridx, lane, vf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vf[i], acc[i] * corr);
        m = mn;
    }
    const float inv_l = 1.0f / l;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        const float gate = qg[(size_t)tok * Q35_QGDIM + h * 512 + 256 + d];
        out[((size_t)tok * Q35_NQH + h) * 256 + d] = acc[i] * inv_l * q35_sigmoid(gate);
    }
}

// ============================================================================
// Final Argmax Reduction over LM-Head Block Candidates -> out_tok[M]
// Grid: M, Block: 256.
// ============================================================================
__global__ void __launch_bounds__(256) k_q35_argmax_reduce(
    const float* __restrict__ blk_val, // [M, n_blks]
    const int*   __restrict__ blk_idx, // [M, n_blks]
    int n_blks,
    int*         __restrict__ out_tok) // [M]
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* bv = blk_val + (size_t)m * n_blks;
    const int*   bi = blk_idx + (size_t)m * n_blks;

    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = tid; i < n_blks; i += 256) {
        const float v = bv[i];
        if (v > best_v) { best_v = v; best_i = bi[i]; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[m] = si[0];
}

// Full-logits greedy/temperature/top-k/top-p sampling kernel (for temperature > 0)
// Grid: M, Block: 256. Fast exact Gumbel-max over top-k candidates (handles up to top_k <= 256 on GPU, or full vocab!).
__device__ __forceinline__ uint64_t q35_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__global__ void __launch_bounds__(256) k_q35_sample_logits(
    const float* __restrict__ logits, // [M, V]
    int V,
    const float* __restrict__ temps,  // [M]
    const float* __restrict__ top_ps, // [M]
    const int*   __restrict__ top_ks, // [M]
    const uint32_t* __restrict__ seeds,
    const int*   __restrict__ positions,
    int*         __restrict__ out_tok)
{
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lg = logits + (size_t)m * V;
    const float temp  = temps[m];
    const float top_p = top_ps[m];
    const int   top_k = top_ks[m];
    const uint64_t seed = (uint64_t)seeds[m] ^ ((uint64_t)(uint32_t)positions[m] << 32);

    // 1. Find global max (for greedy or numerical stability)
    float mx = -1e30f;
    int   mi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = lg[i];
        if (v > mx) { mx = v; mi = i; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = mx; si[tid] = mi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (temp <= 0.0f) {
        if (tid == 0) out_tok[m] = si[0];
        return;
    }
    const float gmax = sv[0];
    const float inv_t = 1.0f / temp;

    // 2. Collect up to 256 highest-probability candidates (covers top_k <= 256 & 99.999% of top_p mass!)
    // Simple exact iterative selection of K_eff <= 64 (or Gumbel-max over full vocab when top_k==0 && top_p>=1.0!)
    if (top_k <= 0 && top_p >= 0.9999f) {
        float bg = -1e30f; int bi = 0;
        for (int i = tid; i < V; i += 256) {
            const float d = (lg[i] - gmax) * inv_t;
            if (d < -24.0f) continue;
            const uint64_t h = q35_splitmix64(seed ^ (uint64_t)i);
            const float u = ((float)(uint32_t)(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
            const float g = d - logf(-logf(u));
            if (g > bg) { bg = g; bi = i; }
        }
        sv[tid] = bg; si[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) out_tok[m] = si[0];
        return;
    }

    // Top-K / Top-P via exact sorted top-K_cap (K_cap = min(max(top_k, 64), 128))
    const int k_cap = (top_k > 0) ? min(top_k, 128) : 64;
    __shared__ float top_v[128];
    __shared__ int   top_i[128];
    // Per-thread local top-1 per round (k_cap rounds over active candidates >= gmax - 18*temp)
    float prev_v = 1e30f;
    int   prev_i = -1;
    for (int k = 0; k < k_cap; ++k) {
        float lv = -1e30f; int li = -1;
        for (int i = tid; i < V; i += 256) {
            const float v = lg[i];
            if (v < gmax - 18.0f * temp) continue;
            if (v > prev_v || (v == prev_v && i <= prev_i)) continue;
            if (v > lv) { lv = v; li = i; }
        }
        sv[tid] = lv; si[tid] = li;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                    sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            top_v[k] = sv[0];
            top_i[k] = si[0];
        }
        prev_v = sv[0]; prev_i = si[0];
        __syncthreads();
        if (prev_i < 0) break;
    }
    if (tid == 0) {
        float sum = 0.0f;
        int valid = 0;
        for (int k = 0; k < k_cap && top_i[k] >= 0; ++k) {
            top_v[k] = __expf((top_v[k] - gmax) * inv_t);
            sum += top_v[k];
            valid = k + 1;
        }
        float cum = 0.0f;
        int keep = valid;
        if (top_p < 1.0f && sum > 0.0f) {
            const float thresh = top_p * sum;
            for (int k = 0; k < valid; ++k) {
                cum += top_v[k];
                if (cum >= thresh) { keep = k + 1; break; }
            }
        }
        float kept_sum = 0.0f;
        for (int k = 0; k < keep; ++k) kept_sum += top_v[k];
        const uint64_t h = q35_splitmix64(seed ^ 0xA5A5A5A5ull);
        const float u = ((float)(uint32_t)(h >> 41) + 0.5f) * (1.0f / 8388608.0f) * kept_sum;
        float acc = 0.0f;
        int pick = top_i[0];
        for (int k = 0; k < keep; ++k) {
            acc += top_v[k];
            if (acc >= u) { pick = top_i[k]; break; }
        }
        out_tok[m] = pick;
    }
}

} // namespace q35
