#pragma once
// Option B Backend for Whizzfer q35: ExLlamaV3 (EXL3) Trellis Linear Projections
// Directly reuses ALL Tier 1-3 optimized EXL3 kernels from ../mg2/mg2_gemm.h + ../mg2/mg2_exl3.cuh
// (zero-sW 4.0 bpw register+shuffle, PRMT 8-bit TileWin, coalesced STG.128, TOK=64/128 WideBatch,
//  and fused Hadamard + block-argmax LM head)!

#include "q35_common.h"
#include "../mg2/mg2_gemm.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q35 {

// Convert half/float [split_k, M_stride, N] + Hadamard128 * svh -> float y[M, y_ld] (with optional ADD_Y!)
// Grid: dim3(N / 128, M), Block: 32 (1 warp per 128-element block).
template <typename SrcT, bool ADD_Y>
__global__ void __launch_bounds__(32) k_q35_exl3_rot_out(
    const SrcT* __restrict__ part, // [split_k, M_stride, N]
    const half* __restrict__ svh,  // [N]
    float*      __restrict__ y,    // [M, y_ld]
    int M_stride, int N, int y_ld, int split_k)
{
    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t stride = (size_t)M_stride * N;
    const int base = blk * 128;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const SrcT* p = part + (size_t)s * stride + (size_t)row * N + base;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (sizeof(SrcT) == 2) v[k] += __half2float(p[lane * 4 + k]);
            else v[k] += p[lane * 4 + k];
        }
    }
    mg2::hadamard128_warp(v);
    const half2* svh2 = reinterpret_cast<const half2*>(svh + base + lane * 4);
    const float2 s0 = __half22float2(svh2[0]);
    const float2 s1 = __half22float2(svh2[1]);
    float* dst = y + (size_t)row * y_ld + base + lane * 4;
    if constexpr (ADD_Y) {
        dst[0] += v[0] * s0.x; dst[1] += v[1] * s0.y;
        dst[2] += v[2] * s1.x; dst[3] += v[3] * s1.y;
    } else {
        dst[0] = v[0] * s0.x; dst[1] = v[1] * s0.y;
        dst[2] = v[2] * s1.x; dst[3] = v[3] * s1.y;
    }
}

// Launch one EXL3 matrix projection: y[M, N] = x[M, K] @ mat^T (optional += y)
// Uses CTA FP16 for M <= 32 (M=1, 8, 16, 24, 32 buckets) and WideBatch INT8 (TOK=64/128) for M > 32!
template <bool ADD_Y>
inline void launch_exl3_linear(
    cudaStream_t st,
    const mg2::Exl3Mat& mat,
    int M,
    const float* x,
    half*    s_xrot_f16,  // [32, K]
    int8_t*  s_xrot_s8,   // [M, K]
    float*   s_xsc,       // [4, M]
    float*   s_part,      // [4, 32, N] float OR [2, M, N] half
    float*   y,
    int      y_ld,
    int      split_k)
{
    if (M <= 32) {
        const int sp = (split_k > 0) ? split_k : ((mat.K >= 12288) ? 4 : 2);
        const int mb = (M == 1) ? 1 : ((M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 24) ? 24 : 32)));
        mg2::k_exl3_rot_in_f16<<<dim3(mat.K / 128, M), 32, 0, st>>>(x, mat.suh, s_xrot_f16, mat.K);
        mg2::Exl3CtaBatch cb;
        cb.add(mat, s_xrot_f16, s_part, sp);
        if (mb == 1)       mg2::dispatch_exl3_cta_f16<1> (st, cb);
        else if (mb == 8)  mg2::dispatch_exl3_cta_f16<8> (st, cb);
        else if (mb == 16) mg2::dispatch_exl3_cta_f16<16>(st, cb);
        else if (mb == 24) mg2::dispatch_exl3_cta_f16<24>(st, cb);
        else               mg2::dispatch_exl3_cta_f16<32>(st, cb);
        k_q35_exl3_rot_out<float, ADD_Y><<<dim3(mat.N / 128, M), 32, 0, st>>>(s_part, mat.svh, y, mb, mat.N, y_ld, sp);
    } else {
        const int sp = (mat.K >= 12288) ? 2 : 1;
        half* part_h = reinterpret_cast<half*>(s_part);
        mg2::k_exl3_rot_in_s8_wide<float><<<dim3(sp, M), 256, 0, st>>>(x, mat.suh, s_xrot_s8, s_xsc, mat.K, sp);
        mg2::WideBatch wb;
        wb.rows = M;
        wb.add(mat, s_xrot_s8, s_xsc, part_h, sp);
        mg2::run_exl3_wide_batch(st, wb);
        k_q35_exl3_rot_out<half, ADD_Y><<<dim3(mat.N / 128, M), 32, 0, st>>>(part_h, mat.svh, y, M, mat.N, y_ld, sp);
    }
}

// Launch fused EXL3 LM head (uses mg2's zero-s_part fused Hadamard + block-argmax kernel!)
inline void launch_exl3_lm_head(
    cudaStream_t st,
    const mg2::Exl3Mat& mat,
    int M,
    const float* x,
    half*  s_xrot_f16,
    float* logits_out,
    float* blk_val,
    int*   blk_idx)
{
    const int n_blks = mat.N / 128;
    for (int off = 0; off < M; off += 32) {
        const int cur = (M - off < 32) ? (M - off) : 32;
        const int mb  = (cur == 1) ? 1 : ((cur <= 8) ? 8 : ((cur <= 16) ? 16 : ((cur <= 24) ? 24 : 32)));
        mg2::k_exl3_rot_in_f16<<<dim3(mat.K / 128, cur), 32, 0, st>>>(
            x + (size_t)off * mat.K, mat.suh, s_xrot_f16, mat.K);
        float* lptr = logits_out ? (logits_out + (size_t)off * mat.N) : nullptr;
        float* bv   = blk_val ? (blk_val + (size_t)off * n_blks) : nullptr;
        int*   bi   = blk_idx ? (blk_idx + (size_t)off * n_blks) : nullptr;
        // apply_softcap = 0 (Qwen3.5 has NO logit softcap!)
        mg2::run_exl3_lm_head_f16(st, mb, mat, s_xrot_f16, lptr, bv, bi, mat.N, 1.0f, 1.0f, 0, nullptr);
    }
}

} // namespace q35
