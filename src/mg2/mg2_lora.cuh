// Whizzfer mg2: Native Fused r=16 LoRA Hot-Plug (L24..L51) for S2S-OPSD / Ref-PMO Adapters!
// Applies unquantized FP16 delta = scale * (X @ A^T) @ B^T on top of EXL3 base weights:
//   - Only 112.8 MB VRAM for all 28 layers (L24..L51, r=16, 8 projections/layer)
//   - B transposed to [r, out_f] at load time -> 100% coalesced 128B warp reads (8x faster!)
//   - M-tiled TM=8 down / TM=16 up for prefill W=256 (8-16x fewer LoRA weight reads!)
//   - Optional FP16 output mode (half* Y) enables full WIDE_M=256 prefill with LoRA!
//   - Zero-reload hot-toggle via `d_lora_scale` + `d_n_live` for CUDA-Graph-capturable batch decode!
#pragma once
#include "mg2_exl3.cuh"
#include "mg2_kv.cuh"

namespace mg2 {

constexpr int LORA_MAX_R     = 32;
constexpr int LORA_START_DEF = 24;

// Binary file header written by tools/convert_mg2_lora.py from PyTorch lora_*.pt
struct LoraFileHeader {
    uint32_t magic;        // 0x41524F4Cu ("LORA")
    uint32_t version;      // 1
    int32_t  start_layer;  // e.g. 24
    int32_t  end_layer;    // e.g. 52 (exclusive)
    int32_t  rank;         // e.g. 16
    float    alpha;        // e.g. 32.0 -> base_scale = alpha / rank = 2.0
};

struct LoraProj {
    const half* A  = nullptr;  // [r, in_f] row-major FP16
    const half* Bt = nullptr;  // [r, out_f] row-major FP16 (transposed at load time for 100% coalescing!)
    int in_f  = 0;
    int out_f = 0;
};

struct LoraLayer {
    bool active = false;
    int  rank   = 0;
    float base_scale = 0.0f;  // alpha / rank
    LoraProj q, k, v, g, o, gate, up, down;
};

// ---- Single-Projection Down: TM=1 (M <= 32) or TM=8 (M > 32, 8x fewer A reads!)
template <int TM>
__global__ void __launch_bounds__(256)
k_lora_down_t(const float* __restrict__ X, const half* __restrict__ A, float* __restrict__ Z,
              int M, int in_f, int r, const float* __restrict__ d_mult,
              const Tree32* __restrict__ d_tree, const int32_t* __restrict__ d_n_live) {
    const float mult = d_mult ? *d_mult : 1.0f;
    if (mult == 0.0f) return;
    const int ri = blockIdx.x;
    const int m0 = blockIdx.y * TM;
    const int n_live = d_tree ? d_tree->n_nodes : (d_n_live ? *d_n_live : M);
    if (m0 >= n_live || ri >= r) return;
    const int m_cnt = min(TM, n_live - m0);

    const half* ar = A + (size_t)ri * in_f;
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    const int n4 = in_f >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const uint2  ah = reinterpret_cast<const uint2*>(ar)[i];
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ah.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ah.y));
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            const float4 xv = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * in_f)[i];
            acc[t] = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, a1.x, fmaf(xv.w, a1.y, acc[t]))));
        }
    }
    __shared__ float sm[TM][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= m_cnt) break;
        const float ws = warp_sum(acc[t]);
        if (lane == 0) sm[t][warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            float s = (lane < 8) ? sm[t][lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) Z[(size_t)(m0 + t) * r + ri] = s * mult;
        }
    }
}

// ---- Single-Projection Up (100% coalesced Bt[r, out_f]! TM=1 for M<=32, TM=16 for M>32!)
template <bool ADD_INPLACE, int TM, typename OutT = float>
__global__ void __launch_bounds__(256)
k_lora_up_t(const float* __restrict__ Z, const half* __restrict__ Bt, OutT* __restrict__ Y,
            int M, int out_f, int r, float base_scale, const float* __restrict__ d_mult,
            const Tree32* __restrict__ d_tree, const int32_t* __restrict__ d_n_live) {
    const float mult = d_mult ? *d_mult : 1.0f;
    const int m0 = blockIdx.y * TM;
    const int o  = blockIdx.x * 256 + threadIdx.x;
    const int n_live = d_tree ? d_tree->n_nodes : (d_n_live ? *d_n_live : M);
    if (m0 >= n_live) return;
    const int m_cnt = min(TM, n_live - m0);
    if (mult == 0.0f) {
        if constexpr (!ADD_INPLACE) {
            if (o < out_f) {
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t >= m_cnt) break;
                    if constexpr (sizeof(OutT) == 2) Y[(size_t)(m0 + t) * out_f + o] = __float2half(0.0f);
                    else                             Y[(size_t)(m0 + t) * out_f + o] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ float zs[TM][LORA_MAX_R];
    for (int idx = threadIdx.x; idx < m_cnt * r; idx += 256) {
        const int t  = idx / r;
        const int ri = idx - t * r;
        zs[t][ri] = Z[(size_t)(m0 + t) * r + ri] * base_scale;
    }
    __syncthreads();
    if (o >= out_f) return;

    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    for (int ri = 0; ri < r; ++ri) {
        const float bv = __half2float(__ldg(Bt + (size_t)ri * out_f + o));
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            acc[t] = fmaf(zs[t][ri], bv, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= m_cnt) break;
        const size_t idx = (size_t)(m0 + t) * out_f + o;
        if constexpr (sizeof(OutT) == 2) {
            if constexpr (ADD_INPLACE) Y[idx] = __float2half_rn(__half2float(Y[idx]) + acc[t]);
            else                       Y[idx] = __float2half_rn(acc[t]);
        } else {
            if constexpr (ADD_INPLACE) Y[idx] += acc[t];
            else                       Y[idx] = acc[t];
        }
    }
}

template <typename OutT = float>
inline void launch_lora_proj(cudaStream_t st, const LoraProj& P, int r, float base_scale,
                             const float* X, float* Z_tmp, OutT* Y_delta,
                             int M, const float* d_mult, const Tree32* d_tree,
                             bool add_inplace = false, const int32_t* d_n_live = nullptr) {
    if (!P.A || !P.Bt || r <= 0) return;
    if (M > 32) {
        k_lora_down_t<8><<<dim3(r, (M + 7) / 8), 256, 0, st>>>(X, P.A, Z_tmp, M, P.in_f, r, d_mult, d_tree, d_n_live);
        if (add_inplace)
            k_lora_up_t<true,  16, OutT><<<dim3((P.out_f + 255) / 256, (M + 15) / 16), 256, 0, st>>>(Z_tmp, P.Bt, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree, d_n_live);
        else
            k_lora_up_t<false, 16, OutT><<<dim3((P.out_f + 255) / 256, (M + 15) / 16), 256, 0, st>>>(Z_tmp, P.Bt, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree, d_n_live);
    } else {
        k_lora_down_t<1><<<dim3(r, M), 256, 0, st>>>(X, P.A, Z_tmp, M, P.in_f, r, d_mult, d_tree, d_n_live);
        if (add_inplace)
            k_lora_up_t<true,  1, OutT><<<dim3((P.out_f + 255) / 256, M), 256, 0, st>>>(Z_tmp, P.Bt, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree, d_n_live);
        else
            k_lora_up_t<false, 1, OutT><<<dim3((P.out_f + 255) / 256, M), 256, 0, st>>>(Z_tmp, P.Bt, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree, d_n_live);
    }
}

// ---- Batched Fused Multi-Projection LoRA (shares ONE read of X[M, in_f] across 2..4 projections!)
template <typename OutT = float>
struct LoraMultiBatchT {
    static constexpr int MAX_P = 4;
    const half* A[MAX_P]  = {};
    const half* Bt[MAX_P] = {};
    OutT*       Y[MAX_P]  = {};
    int         out_f[MAX_P] = {};
    int         cta_base[MAX_P] = {};
    int         n_proj = 0;
    int         total_up_ctas = 0;
    int         in_f = 0;
    int         r = 0;
    float       base_scale = 0.0f;

    void add(const LoraProj& p, OutT* y_out) {
        const int i = n_proj++;
        A[i] = p.A; Bt[i] = p.Bt; Y[i] = y_out; out_f[i] = p.out_f;
        cta_base[i] = total_up_ctas;
        total_up_ctas += (p.out_f + 255) >> 8;
        in_f = p.in_f;
    }
};

using LoraMultiBatch    = LoraMultiBatchT<float>;
using LoraMultiBatchF16 = LoraMultiBatchT<half>;

// Batched Down (TM=1 for M<=32, TM=8 for M>32 -> 8x fewer A reads + 2-4x fewer X reads!)
template <int TM, typename OutT>
__global__ void __launch_bounds__(256)
k_lora_down_multi_t(const float* __restrict__ X, LoraMultiBatchT<OutT> b, float* __restrict__ Z,
                    int M, const float* __restrict__ d_mult,
                    const Tree32* __restrict__ d_tree, const int32_t* __restrict__ d_n_live) {
    const float mult = d_mult ? *d_mult : 1.0f;
    if (mult == 0.0f) return;
    const int ri = blockIdx.x;
    const int m0 = blockIdx.y * TM;
    const int n_live = d_tree ? d_tree->n_nodes : (d_n_live ? *d_n_live : M);
    if (m0 >= n_live || ri >= b.r) return;
    const int m_cnt = min(TM, n_live - m0);

    float acc[LoraMultiBatchT<OutT>::MAX_P][TM];
#pragma unroll
    for (int p = 0; p < LoraMultiBatchT<OutT>::MAX_P; ++p)
#pragma unroll
        for (int t = 0; t < TM; ++t) acc[p][t] = 0.0f;

    const int n4 = b.in_f >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float2 a0v[LoraMultiBatchT<OutT>::MAX_P], a1v[LoraMultiBatchT<OutT>::MAX_P];
#pragma unroll
        for (int p = 0; p < LoraMultiBatchT<OutT>::MAX_P; ++p) {
            if (p >= b.n_proj) break;
            const uint2 ah = reinterpret_cast<const uint2*>(b.A[p] + (size_t)ri * b.in_f)[i];
            a0v[p] = __half22float2(*reinterpret_cast<const half2*>(&ah.x));
            a1v[p] = __half22float2(*reinterpret_cast<const half2*>(&ah.y));
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            const float4 xv = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * b.in_f)[i];
#pragma unroll
            for (int p = 0; p < LoraMultiBatchT<OutT>::MAX_P; ++p) {
                if (p >= b.n_proj) break;
                acc[p][t] = fmaf(xv.x, a0v[p].x, fmaf(xv.y, a0v[p].y, fmaf(xv.z, a1v[p].x, fmaf(xv.w, a1v[p].y, acc[p][t]))));
            }
        }
    }
    __shared__ float sm[LoraMultiBatchT<OutT>::MAX_P][TM][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < LoraMultiBatchT<OutT>::MAX_P; ++p) {
        if (p >= b.n_proj) break;
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            const float ws = warp_sum(acc[p][t]);
            if (lane == 0) sm[p][t][warp] = ws;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int p = 0; p < LoraMultiBatchT<OutT>::MAX_P; ++p) {
            if (p >= b.n_proj) break;
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= m_cnt) break;
                float s = (lane < 8) ? sm[p][t][lane] : 0.0f;
                s = warp_sum(s);
                if (lane == 0) Z[((size_t)p * M + (m0 + t)) * b.r + ri] = s * mult;
            }
        }
    }
}

// Batched Up (100% coalesced Bt[r, out_f]! TM=1 for M<=32, TM=16 for M>32!)
template <int TM, typename OutT>
__global__ void __launch_bounds__(256)
k_lora_up_multi_t(const float* __restrict__ Z, LoraMultiBatchT<OutT> b,
                  int M, const float* __restrict__ d_mult,
                  const Tree32* __restrict__ d_tree, const int32_t* __restrict__ d_n_live) {
    const float mult = d_mult ? *d_mult : 1.0f;
    const int cid = blockIdx.x;
    const int m0  = blockIdx.y * TM;
    const int n_live = d_tree ? d_tree->n_nodes : (d_n_live ? *d_n_live : M);
    if (m0 >= n_live) return;
    const int m_cnt = min(TM, n_live - m0);

    int pi = 0;
#pragma unroll
    for (int i = 1; i < LoraMultiBatchT<OutT>::MAX_P; ++i) {
        if (i < b.n_proj && cid >= b.cta_base[i]) pi = i;
    }
    const int out_f = b.out_f[pi];
    const int o = (cid - b.cta_base[pi]) * 256 + threadIdx.x;
    if (mult == 0.0f) {
        if (o < out_f) {
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= m_cnt) break;
                if constexpr (sizeof(OutT) == 2) b.Y[pi][(size_t)(m0 + t) * out_f + o] = __float2half(0.0f);
                else                             b.Y[pi][(size_t)(m0 + t) * out_f + o] = 0.0f;
            }
        }
        return;
    }

    __shared__ float zs[TM][LORA_MAX_R];
    for (int idx = threadIdx.x; idx < m_cnt * b.r; idx += 256) {
        const int t  = idx / b.r;
        const int ri = idx - t * b.r;
        zs[t][ri] = Z[((size_t)pi * M + (m0 + t)) * b.r + ri] * b.base_scale;
    }
    __syncthreads();
    if (o >= out_f) return;

    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    const half* Bt = b.Bt[pi];
    for (int ri = 0; ri < b.r; ++ri) {
        const float bv = __half2float(__ldg(Bt + (size_t)ri * out_f + o));
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= m_cnt) break;
            acc[t] = fmaf(zs[t][ri], bv, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= m_cnt) break;
        const size_t idx = (size_t)(m0 + t) * out_f + o;
        if constexpr (sizeof(OutT) == 2) b.Y[pi][idx] = __float2half_rn(acc[t]);
        else                             b.Y[pi][idx] = acc[t];
    }
}

template <typename OutT>
inline void launch_lora_multi(cudaStream_t st, const LoraMultiBatchT<OutT>& b,
                              const float* X, float* Z_tmp, int M,
                              const float* d_mult, const Tree32* d_tree,
                              const int32_t* d_n_live = nullptr) {
    if (b.n_proj <= 0 || b.r <= 0) return;
    if (M > 32) {
        k_lora_down_multi_t<8, OutT><<<dim3(b.r, (M + 7) / 8), 256, 0, st>>>(X, b, Z_tmp, M, d_mult, d_tree, d_n_live);
        k_lora_up_multi_t<16, OutT><<<dim3(b.total_up_ctas, (M + 15) / 16), 256, 0, st>>>(Z_tmp, b, M, d_mult, d_tree, d_n_live);
    } else {
        k_lora_down_multi_t<1, OutT><<<dim3(b.r, M), 256, 0, st>>>(X, b, Z_tmp, M, d_mult, d_tree, d_n_live);
        k_lora_up_multi_t<1, OutT><<<dim3(b.total_up_ctas, M), 256, 0, st>>>(Z_tmp, b, M, d_mult, d_tree, d_n_live);
    }
}

}  // namespace mg2
