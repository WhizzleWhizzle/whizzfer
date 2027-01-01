#pragma once
// Fast GGUF quantized GEMV (M=1), Tiled GEMM (M=2..256), Embedding lookup, and Fused-Argmax LM Head
// for Whizzfer q35 (Qwen3.5-9B / pewdsiepie/Ajax-9B-GGUF).
// Reuses proven ggml block dot/unpack primitives from ../quant.cuh.

#include "q35_common.h"
#include "../gguf.h"
#include "../quant.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q35 {

struct GgufMat {
    const uint8_t* data      = nullptr;
    int            type      = T_Q4_K;
    int            K         = 0;
    int            N         = 0;
    int            row_bytes = 0;
};

struct Q8Act {
    int8_t* q = nullptr; // [M, K]
    float*  d = nullptr; // [M, K/32]
    float*  s = nullptr; // [M, K/32]
};

// Also add Q8_0 support directly into a local unpack helper (extends ../quant.cuh unpack_item<T>)
template <int T>
DEVI W32 q35_unpack_item(const uint8_t* row, int item) {
    if constexpr (T == T_Q8_0) {
        const uint8_t* b = row + (size_t)item * 34;
        W32 w;
        w.a = w.a2 = h2f(b);
        w.b = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) w.q[i] = ld_b2(b + 2 + 4 * i);
        return w;
    } else {
        return unpack_item<T>(row, item);
    }
}

// Quantize activation rows x[M, K] -> Q8Act (32-element blocks)
// Grid: dim3(K / 256, M), Block: 256 (8 warps = 8 blocks of 32).
__global__ void __launch_bounds__(256) k_q35_quant_rows(
    const float* __restrict__ x, int K, Q8Act out)
{
    const int m    = blockIdx.y;
    const int b    = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    if (b >= nb) return;
    const float v = x[(size_t)m * K + b * 32 + lane];
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    out.q[(size_t)m * K + b * 32 + lane] = q;
    if (lane == 0) {
        out.d[(size_t)m * nb + b] = d;
        out.s[(size_t)m * nb + b] = s;
    }
}

// ============================================================================
// M=1 Decode GEMV (quantized): y[N] = W[N, K] @ xq[K] (+ optional residual add)
// 1 warp per output row, 8 warps/CTA -> Grid(ceil(N/8)), Block(256).
// Loads xq/xd/xs into SMEM once per CTA (K=4096 -> 4.5 KB; K=12288 -> 13.5 KB).
// ============================================================================
template <int T, int K, bool ADD_Y>
__global__ void __launch_bounds__(256) k_q35_gemv_q(
    const uint8_t* __restrict__ W, int row_bytes, int N,
    const int8_t*  __restrict__ xq_g,
    const float*   __restrict__ xd_g,
    const float*   __restrict__ xs_g,
    float*         __restrict__ y)
{
    constexpr int NB  = K / 32;
    constexpr int IPL = NB / 32; // K=4096 -> 4; K=12288 -> 12
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[NB], xs[NB];

    for (int i = threadIdx.x; i < K / 16; i += 256)
        reinterpret_cast<int4*>(xq)[i] = reinterpret_cast<const int4*>(xq_g)[i];
    for (int i = threadIdx.x; i < NB; i += 256) {
        xd[i] = xd_g[i];
        xs[i] = xs_g[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const uint8_t* wrow = W + (size_t)row * row_bytes;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = lane + 32 * i;
        const int4* p4 = reinterpret_cast<const int4*>(xq + it * 32);
        const int4 a = p4[0], b = p4[1];
        const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        acc += dot_item<T>(wrow, it, xv, xd[it], xs[it]);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ADD_Y) y[row] += acc;
        else y[row] = acc;
    }
}

// Warp-level transpose reduction for 32 accumulators (RW rows x TT tokens = 32)
DEVI float q35_transpose_reduce32(float* v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const bool up = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = up ? v[i] : v[i + off];
            const float keep = up ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
    return v[0];
}

// ============================================================================
// Multi-token Tiled GEMM (quantized): y[M, N] = xq[M, K] @ W[N, K]^T
// TT tokens per tile (TT=4 or 8), RW = 32/TT rows per warp, 8 warps/CTA.
// Processes K in 4096-element chunks so SMEM stays <= 36 KB even for K=12288!
// Grid: dim3(ceil(M/TT), ceil(N/(8*RW))), Block: 256.
// ============================================================================
template <int T, int TT, bool ADD_Y>
__global__ void __launch_bounds__(256) k_q35_gemm_q(
    const uint8_t* __restrict__ W, int row_bytes, int K, int N, int M,
    Q8Act in, float* __restrict__ y, int y_ld)
{
    constexpr int RW = 32 / TT;
    constexpr int CHUNK_K  = 2048;          // 64 items per chunk -> 8*2048 = 16 KB SMEM!
    constexpr int CHUNK_NB = CHUNK_K / 32;  // 64
    __shared__ __align__(16) int8_t xq[TT * CHUNK_K];
    __shared__ float xd[TT * CHUNK_NB], xs[TT * CHUNK_NB];

    const int t0   = blockIdx.x * TT;
    const int nt   = min(TT, M - t0);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0   = (blockIdx.y * 8 + warp) * RW;
    const int nb_tot = K >> 5;

    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CHUNK_K) {
        const int b0 = k0 >> 5;
        for (int i = threadIdx.x; i < TT * (CHUNK_K / 16); i += 256) {
            const int t  = i / (CHUNK_K / 16);
            const int j4 = i % (CHUNK_K / 16);
            if (t < nt) {
                reinterpret_cast<int4*>(xq)[i] =
                    reinterpret_cast<const int4*>(in.q + (size_t)(t0 + t) * K + k0)[j4];
            } else {
                reinterpret_cast<int4*>(xq)[i] = make_int4(0, 0, 0, 0);
            }
        }
        for (int i = threadIdx.x; i < TT * CHUNK_NB; i += 256) {
            const int t = i / CHUNK_NB;
            const int b = i % CHUNK_NB;
            if (t < nt) {
                xd[i] = in.d[(size_t)(t0 + t) * nb_tot + b0 + b];
                xs[i] = in.s[(size_t)(t0 + t) * nb_tot + b0 + b];
            } else {
                xd[i] = 0.0f;
                xs[i] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ii = 0; ii < 2; ++ii) { // 64 items / 32 lanes = 2
            const int it_loc = lane + 32 * ii;
            const int it_glb = b0 + it_loc;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = r0 + r;
                if (row >= N) continue;
                const W32 w = q35_unpack_item<T>(W + (size_t)row * row_bytes, it_glb);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const int4* p4 = reinterpret_cast<const int4*>(xq + t * CHUNK_K + it_loc * 32);
                    const int4 a = p4[0], b = p4[1];
                    const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    acc[r * TT + t] += dot_w32(w, xv, xd[t * CHUNK_NB + it_loc], xs[t * CHUNK_NB + it_loc]);
                }
            }
        }
        __syncthreads();
    }

    const float v = q35_transpose_reduce32(acc);
    const int r = lane / TT;
    const int t = lane % TT;
    const int row = r0 + r;
    if (row < N && t < nt) {
        if constexpr (ADD_Y) y[(size_t)(t0 + t) * y_ld + row] += v;
        else y[(size_t)(t0 + t) * y_ld + row] = v;
    }
}

// Generic FP16 / BF16 / F32 linear projection (for F16/BF16/F32 matrices, e.g. EXL3 small in_proj_a/b or F16 GGUF)
// Grid: dim3(ceil(N/8), M), Block: 256 (1 warp/row).
template <int SRC_TYPE, bool ADD_Y>
__global__ void __launch_bounds__(256) k_q35_linear_dense(
    const void*  __restrict__ W, int K, int N,
    const float* __restrict__ x, float* __restrict__ y, int y_ld)
{
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const float* xm = x + (size_t)m * K;
    float acc = 0.0f;
    if constexpr (SRC_TYPE == T_F16) {
        const half* wr = reinterpret_cast<const half*>(W) + (size_t)row * K;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(xm + k);
            const half2 h0 = *reinterpret_cast<const half2*>(wr + k);
            const half2 h1 = *reinterpret_cast<const half2*>(wr + k + 2);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f1.x, fmaf(xv.w, f1.y, acc))));
        }
    } else if constexpr (SRC_TYPE == T_BF16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(W) + (size_t)row * K;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(xm + k);
            const float4 wv = ld_w4(reinterpret_cast<const uint16_t*>(wr + k));
            acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(W) + (size_t)row * K;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(xm + k);
            const float4 wv = *reinterpret_cast<const float4*>(wr + k);
            acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ADD_Y) y[(size_t)m * y_ld + row] += acc;
        else y[(size_t)m * y_ld + row] = acc;
    }
}

// ============================================================================
// GPU Token Embedding Lookup (Q4_K / Q6_K / Q5_K / Q8_0 / F16 / BF16 / F32)
// Grid: dim3(K / 256, M), Block: 256.
// ============================================================================
__global__ void __launch_bounds__(256) k_q35_embed_gguf(
    const uint8_t* __restrict__ W, int type, int row_bytes, int K,
    const int*     __restrict__ tok_ids, float* __restrict__ out)
{
    const int m   = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= K) return;
    const int tid = tok_ids[m];
    const uint8_t* row = W + (size_t)tid * row_bytes;
    float v = 0.0f;
    if (type == T_Q4_K) {
        const int sb = col >> 8;
        const int in_sb = col & 255;
        const int j = in_sb >> 5;
        const int l = in_sb & 31;
        const uint8_t* b = row + sb * 144;
        int sc, mn; scale_min_k4(j, b + 4, sc, mn);
        const uint8_t byte = b[16 + 32 * (j >> 1) + l];
        const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
        v = h2f(b) * (float)sc * (float)q - h2f(b + 2) * (float)mn;
    } else if (type == T_Q6_K) {
        const int sb = col >> 8;
        const int in_sb = col & 255;
        const int n  = in_sb >> 7;
        const int r  = in_sb & 127;
        const int mm = r >> 5;
        const int l  = r & 31;
        const uint8_t* b = row + sb * 210;
        const uint8_t ql = b[n * 64 + ((mm & 1) ? 32 : 0) + l];
        const uint8_t qh = b[128 + n * 32 + l];
        const int8_t sc = reinterpret_cast<const int8_t*>(b + 192)[n * 8 + 2 * mm + (l >> 4)];
        const int lo = (mm >= 2) ? (ql >> 4) : (ql & 0xF);
        const int hi = ((qh >> (2 * mm)) & 3) << 4;
        v = h2f(b + 208) * (float)sc * (float)((lo | hi) - 32);
    } else if (type == T_Q5_K) {
        const int sb = col >> 8;
        const int in_sb = col & 255;
        const int j = in_sb >> 5;
        const int l = in_sb & 31;
        const uint8_t* b = row + sb * 176;
        int sc, mn; scale_min_k4(j, b + 4, sc, mn);
        const uint8_t byte = b[48 + 32 * (j >> 1) + l];
        const int lo = (j & 1) ? (byte >> 4) : (byte & 0xF);
        const int hi = ((b[16 + l] >> j) & 1) << 4;
        v = h2f(b) * (float)sc * (float)(lo | hi) - h2f(b + 2) * (float)mn;
    } else if (type == T_Q8_0) {
        const int blk = col >> 5;
        const int l   = col & 31;
        const uint8_t* b = row + blk * 34;
        v = h2f(b) * (float)reinterpret_cast<const int8_t*>(b + 2)[l];
    } else if (type == T_F16) {
        v = __half2float(reinterpret_cast<const half*>(row)[col]);
    } else if (type == T_BF16) {
        v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row)[col]);
    } else if (type == T_F32) {
        v = reinterpret_cast<const float*>(row)[col];
    }
    out[(size_t)m * K + col] = v;
}

// ============================================================================
// LM Head (quantized GGUF) with optional fused block-level argmax!
// For M tokens (usually M=1 decode or B=1..64 batch):
// If logits_out != nullptr, writes logits[m, v]; if blk_val != nullptr, also reduces block argmax.
// Grid: dim3(ceil(V / 8), M), Block: 256 (1 warp/vocab row -> 8 rows/block).
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256) k_q35_lm_head_gguf(
    const uint8_t* __restrict__ W, int row_bytes, int V,
    const int8_t*  __restrict__ xq_all,
    const float*   __restrict__ xd_all,
    const float*   __restrict__ xs_all,
    float*         __restrict__ logits_out,
    float*         __restrict__ blk_val,
    int*           __restrict__ blk_idx)
{
    constexpr int K   = Q35_DIM;
    constexpr int NB  = K / 32;
    constexpr int IPL = NB / 32; // 4
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[NB], xs[NB];
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];

    const int m = blockIdx.y;
    const int8_t* xq_g = xq_all + (size_t)m * K;
    const float*  xd_g = xd_all + (size_t)m * NB;
    const float*  xs_g = xs_all + (size_t)m * NB;

    for (int i = threadIdx.x; i < K / 16; i += 256)
        reinterpret_cast<int4*>(xq)[i] = reinterpret_cast<const int4*>(xq_g)[i];
    for (int i = threadIdx.x; i < NB; i += 256) {
        xd[i] = xd_g[i];
        xs[i] = xs_g[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    float acc = -1e30f;
    if (row < V) {
        acc = 0.0f;
        const uint8_t* wrow = W + (size_t)row * row_bytes;
#pragma unroll
        for (int i = 0; i < IPL; ++i) {
            const int it = lane + 32 * i;
            const int4* p4 = reinterpret_cast<const int4*>(xq + it * 32);
            const int4 a = p4[0], b = p4[1];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            acc += dot_item<T>(wrow, it, xv, xd[it], xs[it]);
        }
        acc = warp_sum(acc);
        if (lane == 0 && logits_out) logits_out[(size_t)m * V + row] = acc;
    }
    if (blk_val && lane == 0) {
        sm_v[warp] = acc;
        sm_i[warp] = row;
    }
    if (blk_val) {
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = sm_v[0]; int bi = sm_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
            }
            const int nb_v = (V + 7) / 8;
            blk_val[(size_t)m * nb_v + blockIdx.x] = bv;
            blk_idx[(size_t)m * nb_v + blockIdx.x] = bi;
        }
    }
}

// Dispatch helpers for any GGUF weight type!
template <bool ADD_Y>
inline void launch_gguf_linear_q(
    cudaStream_t st, const GgufMat& mat, int M,
    const float* x_f32, const Q8Act& xq, float* y, int y_ld)
{
    if (mat.type == T_F16 || mat.type == T_BF16 || mat.type == T_F32) {
        dim3 gr((mat.N + 7) / 8, M);
        if (mat.type == T_F16)       k_q35_linear_dense<T_F16, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, y, y_ld);
        else if (mat.type == T_BF16) k_q35_linear_dense<T_BF16, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, y, y_ld);
        else                         k_q35_linear_dense<T_F32, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, y, y_ld);
        return;
    }
    if (M == 1) {
        dim3 gr((mat.N + 7) / 8);
        auto disp_k = [&](auto tag_T) {
            constexpr int TT_ = decltype(tag_T)::value;
            if (mat.K == 4096)       k_q35_gemv_q<TT_, 4096, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, y);
            else if (mat.K == 12288) k_q35_gemv_q<TT_, 12288, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, y);
        };
        if (mat.type == T_Q4_K)       disp_k(std::integral_constant<int, T_Q4_K>{});
        else if (mat.type == T_Q6_K)  disp_k(std::integral_constant<int, T_Q6_K>{});
        else if (mat.type == T_Q5_K)  disp_k(std::integral_constant<int, T_Q5_K>{});
        else if (mat.type == T_Q8_0)  disp_k(std::integral_constant<int, T_Q8_0>{});
        else if (mat.type == T_IQ4_XS) disp_k(std::integral_constant<int, T_IQ4_XS>{});
        return;
    }
    // Multi-token M >= 2: use TT=4 for small batches (M <= 4), TT=8 for larger batches/prefill!
    auto disp_m = [&](auto tag_T) {
        constexpr int TT_ = decltype(tag_T)::value;
        if (M <= 4) {
            constexpr int TTOK = 4, ROWS = 8 * (32 / TTOK);
            dim3 gr((M + TTOK - 1) / TTOK, (mat.N + ROWS - 1) / ROWS);
            k_q35_gemm_q<TT_, TTOK, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.K, mat.N, M, xq, y, y_ld);
        } else {
            constexpr int TTOK = 8, ROWS = 8 * (32 / TTOK);
            dim3 gr((M + TTOK - 1) / TTOK, (mat.N + ROWS - 1) / ROWS);
            k_q35_gemm_q<TT_, TTOK, ADD_Y><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.K, mat.N, M, xq, y, y_ld);
        }
    };
    if (mat.type == T_Q4_K)       disp_m(std::integral_constant<int, T_Q4_K>{});
    else if (mat.type == T_Q6_K)  disp_m(std::integral_constant<int, T_Q6_K>{});
    else if (mat.type == T_Q5_K)  disp_m(std::integral_constant<int, T_Q5_K>{});
    else if (mat.type == T_Q8_0)  disp_m(std::integral_constant<int, T_Q8_0>{});
    else if (mat.type == T_IQ4_XS) disp_m(std::integral_constant<int, T_IQ4_XS>{});
}

inline void launch_gguf_lm_head(
    cudaStream_t st, const GgufMat& mat, int M,
    const float* x_f32, const Q8Act& xq,
    float* logits_out, float* blk_val, int* blk_idx)
{
    if (mat.type == T_F16 || mat.type == T_BF16 || mat.type == T_F32) {
        dim3 gr((mat.N + 7) / 8, M);
        if (mat.type == T_F16)       k_q35_linear_dense<T_F16, false><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, logits_out, mat.N);
        else if (mat.type == T_BF16) k_q35_linear_dense<T_BF16, false><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, logits_out, mat.N);
        else                         k_q35_linear_dense<T_F32, false><<<gr, 256, 0, st>>>(mat.data, mat.K, mat.N, x_f32, logits_out, mat.N);
        return;
    }
    dim3 gr((mat.N + 7) / 8, M);
    if (mat.type == T_Q6_K)       k_q35_lm_head_gguf<T_Q6_K><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, logits_out, blk_val, blk_idx);
    else if (mat.type == T_Q4_K)  k_q35_lm_head_gguf<T_Q4_K><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, logits_out, blk_val, blk_idx);
    else if (mat.type == T_Q5_K)  k_q35_lm_head_gguf<T_Q5_K><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, logits_out, blk_val, blk_idx);
    else if (mat.type == T_Q8_0)  k_q35_lm_head_gguf<T_Q8_0><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, logits_out, blk_val, blk_idx);
    else if (mat.type == T_IQ4_XS) k_q35_lm_head_gguf<T_IQ4_XS><<<gr, 256, 0, st>>>(mat.data, mat.row_bytes, mat.N, xq.q, xq.d, xq.s, logits_out, blk_val, blk_idx);
}

} // namespace q35
