#pragma once
// Composable Multi-LoRA (up to 2 simultaneous adapters: e.g., Ajax-9B r=32 + S2S-OPSD r=16)
// for Whizzfer q35 (both GGUF & EXL3 backends!).
// Uses load-time transposed Bt[rank, out_f] for 100% coalesced warp reads + M-tiled prefill/batching.

#include "q35_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q35 {

struct LoraPair {
    const half* A  = nullptr; // [rank, in_f] row-major
    const half* Bt = nullptr; // [rank, out_f] transposed at load for coalesced warps!
    int         rank  = 0;
    int         in_f  = 0;
    int         out_f = 0;
    float       base_scale = 0.0f; // alpha / rank
};

struct LoraAdapter {
    bool     loaded = false;
    int      n_modules = 0;
    int      max_rank = 0;
    float    scale_mult = 1.0f;
    half*    d_buf = nullptr; // single contiguous GPU allocation for all A and Bt
    LoraPair mods[Q35_LAYERS][LORA_NUM_MODS];
};

// M-tiled down projection: h[m, r] = sum_k x[m, k] * A[r, k]
// Grid: dim3(rank, ceil(M / TM)), Block: 256 (8 warps x 32 lanes).
template <int TM>
__global__ void __launch_bounds__(256) k_q35_lora_down(
    const float* __restrict__ x,      // [M, in_f]
    const half*  __restrict__ A,      // [rank, in_f]
    float*       __restrict__ h,      // [M, rank]
    int M, int in_f, int rank)
{
    const int r  = blockIdx.x;
    const int m0 = blockIdx.y * TM;
    if (r >= rank || m0 >= M) return;
    const int tid = threadIdx.x;
    const int n4 = in_f >> 2;
    const half2* __restrict__ Ar = reinterpret_cast<const half2*>(A + (size_t)r * in_f);

    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    for (int i = tid; i < n4; i += 256) {
        const half2 a0 = Ar[2 * i];
        const half2 a1 = Ar[2 * i + 1];
        const float2 af0 = __half22float2(a0);
        const float2 af1 = __half22float2(a1);
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (m0 + t < M) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)(m0 + t) * in_f)[i];
                acc[t] = fmaf(xv.x, af0.x, acc[t]);
                acc[t] = fmaf(xv.y, af0.y, acc[t]);
                acc[t] = fmaf(xv.z, af1.x, acc[t]);
                acc[t] = fmaf(xv.w, af1.y, acc[t]);
            }
        }
    }

    __shared__ float sm[TM][8];
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[t][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (m0 + t < M) {
                float v = sm[t][lane];
                v += __shfl_xor_sync(0xffu, v, 4);
                v += __shfl_xor_sync(0xffu, v, 2);
                v += __shfl_xor_sync(0xffu, v, 1);
                if (lane == 0) h[(size_t)(m0 + t) * rank + r] = v;
            }
        }
    }
}

// M-tiled up projection with coalesced Bt[rank, out_f] reads:
// y[m, o] += scale * sum_r h[m, r] * Bt[r, o]
// Grid: dim3(ceil(out_f / 256), ceil(M / TM)), Block: 256.
template <int TM>
__global__ void __launch_bounds__(256) k_q35_lora_up_add(
    const float* __restrict__ h,      // [M, rank]
    const half*  __restrict__ Bt,     // [rank, out_f]
    float*       __restrict__ y,      // [M, y_ld] (in-place +=)
    int M, int out_f, int y_ld, int rank, float scale)
{
    const int o  = blockIdx.x * 256 + threadIdx.x;
    const int m0 = blockIdx.y * TM;
    if (m0 >= M) return;

    __shared__ float sh[TM][Q35_MAX_RANK];
    for (int idx = threadIdx.x; idx < TM * rank; idx += 256) {
        const int t = idx / rank, r = idx % rank;
        sh[t][r] = (m0 + t < M) ? h[(size_t)(m0 + t) * rank + r] : 0.0f;
    }
    __syncthreads();
    if (o >= out_f) return;

    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    for (int r = 0; r < rank; ++r) {
        const float b = __half2float(Bt[(size_t)r * out_f + o]);
#pragma unroll
        for (int t = 0; t < TM; ++t) acc[t] = fmaf(sh[t][r], b, acc[t]);
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (m0 + t < M) y[(size_t)(m0 + t) * y_ld + o] += acc[t] * scale;
    }
}

// Helper: apply ALL active LoRAs (0..Q35_MAX_LORAS-1) for (layer, mod_id) in-place onto y[M, y_ld]
inline void apply_loras_add(
    cudaStream_t st,
    const LoraAdapter (&loras)[Q35_MAX_LORAS],
    int layer, Q35LoraMod mod_id,
    const float* x, float* y, float* d_tmp_h,
    int M, int y_ld)
{
    for (int li = 0; li < Q35_MAX_LORAS; ++li) {
        const LoraAdapter& ad = loras[li];
        if (!ad.loaded || ad.scale_mult == 0.0f) continue;
        const LoraPair& lp = ad.mods[layer][mod_id];
        if (!lp.A || !lp.Bt || lp.rank <= 0) continue;
        const float sc = lp.base_scale * ad.scale_mult;
        if (sc == 0.0f) continue;
        if (M <= 16) {
            k_q35_lora_down<1><<<dim3(lp.rank, M), 256, 0, st>>>(x, lp.A, d_tmp_h, M, lp.in_f, lp.rank);
            k_q35_lora_up_add<1><<<dim3((lp.out_f + 255) / 256, M), 256, 0, st>>>(d_tmp_h, lp.Bt, y, M, lp.out_f, y_ld, lp.rank, sc);
        } else {
            k_q35_lora_down<8><<<dim3(lp.rank, (M + 7) / 8), 256, 0, st>>>(x, lp.A, d_tmp_h, M, lp.in_f, lp.rank);
            k_q35_lora_up_add<8><<<dim3((lp.out_f + 255) / 256, (M + 7) / 8), 256, 0, st>>>(d_tmp_h, lp.Bt, y, M, lp.out_f, y_ld, lp.rank, sc);
        }
    }
}

} // namespace q35
