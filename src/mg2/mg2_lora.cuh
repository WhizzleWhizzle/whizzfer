// Whizzfer mg2: Native Fused r=16 LoRA Hot-Plug (L24..L51) for S2S-OPSD / Ref-PMO Adapters!
// Applies unquantized FP16 delta = scale * (X @ A^T) @ B^T on top of EXL3 base weights:
//   - Only 112.8 MB VRAM for all 28 layers (L24..L51, r=16, 8 projections/layer)
//   - ~0.15-0.25 ms total overhead across all 28 layers at M=1..32!
//   - Zero-reload hot-toggle via `d_lora_scale` (0.0f = Base, 1.0f = S2S-OPSD)!
//   - Zero 4-bit quantization loss on the delicate KL=0.078 RL update!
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
    const half* A = nullptr;  // [r, in_f] row-major FP16
    const half* B = nullptr;  // [out_f, r] row-major FP16
    int in_f  = 0;
    int out_f = 0;
};

struct LoraLayer {
    bool active = false;
    int  rank   = 0;
    float base_scale = 0.0f;  // alpha / rank
    LoraProj q, k, v, g, o, gate, up, down;
};

// Step 1: Z[M, r] = X[M, in_f] @ A[r, in_f]^T  (small dot product: r=16, M<=32!)
// Grid: dim3(r, M), Block: 256 (8 warps reduce across in_f -> ~2 microseconds!).
__global__ void __launch_bounds__(256)
k_lora_down(const float* __restrict__ X, const half* __restrict__ A, float* __restrict__ Z,
            int M, int in_f, int r, const float* __restrict__ d_mult, const Tree32* __restrict__ d_tree) {
    const float mult = d_mult ? *d_mult : 1.0f;
    if (mult == 0.0f) return;
    const int ri = blockIdx.x;
    const int m  = blockIdx.y;
    if (m >= M || ri >= r) return;
    if (d_tree && m >= d_tree->n_nodes) return;

    const float* xr = X + (size_t)m * in_f;
    const half*  ar = A + (size_t)ri * in_f;
    float acc = 0.0f;
    const int n4 = in_f >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float4 xv = reinterpret_cast<const float4*>(xr)[i];
        const uint2  ah = reinterpret_cast<const uint2*>(ar)[i];
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ah.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ah.y));
        acc = fmaf(xv.x, a0.x, acc);
        acc = fmaf(xv.y, a0.y, acc);
        acc = fmaf(xv.z, a1.x, acc);
        acc = fmaf(xv.w, a1.y, acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) Z[(size_t)m * r + ri] = s * mult;
    }
}

// Step 2: Y[M, out_f] = base_scale * Z[M, r] @ B[out_f, r]^T  (writes standalone delta buffer, or adds in-place!)
// Grid: dim3((out_f + 255) / 256, M), Block: 256. Reads Z[m, 0..r-1] into shared mem once!
template <bool ADD_INPLACE>
__global__ void __launch_bounds__(256)
k_lora_up(const float* __restrict__ Z, const half* __restrict__ B, float* __restrict__ Y,
          int M, int out_f, int r, float base_scale, const float* __restrict__ d_mult, const Tree32* __restrict__ d_tree) {
    const float mult = d_mult ? *d_mult : 1.0f;
    const int m = blockIdx.y;
    const int o = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || o >= out_f) return;
    if (d_tree && m >= d_tree->n_nodes) return;
    if (mult == 0.0f) {
        if constexpr (!ADD_INPLACE) Y[(size_t)m * out_f + o] = 0.0f;
        return;
    }

    __shared__ float zs[LORA_MAX_R];
    if (threadIdx.x < r) zs[threadIdx.x] = Z[(size_t)m * r + threadIdx.x] * base_scale;
    __syncthreads();

    const half* br = B + (size_t)o * r;
    float acc = 0.0f;
    for (int i = 0; i < r; i += 2) {
        const half2 bv = *reinterpret_cast<const half2*>(br + i);
        const float2 bf = __half22float2(bv);
        acc = fmaf(zs[i], bf.x, acc);
        if (i + 1 < r) acc = fmaf(zs[i + 1], bf.y, acc);
    }
    if constexpr (ADD_INPLACE) Y[(size_t)m * out_f + o] += acc;
    else                       Y[(size_t)m * out_f + o] = acc;
}

// Helper: compute delta [M, out_f] = (mult * base_scale) * (X @ A^T) @ B^T
inline void launch_lora_proj(cudaStream_t st, const LoraProj& P, int r, float base_scale,
                             const float* X, float* Z_tmp, float* Y_delta,
                             int M, const float* d_mult, const Tree32* d_tree, bool add_inplace = false) {
    if (!P.A || !P.B || r <= 0) return;
    k_lora_down<<<dim3(r, M), 256, 0, st>>>(X, P.A, Z_tmp, M, P.in_f, r, d_mult, d_tree);
    if (add_inplace)
        k_lora_up<true><<<dim3((P.out_f + 255) / 256, M), 256, 0, st>>>(Z_tmp, P.B, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree);
    else
        k_lora_up<false><<<dim3((P.out_f + 255) / 256, M), 256, 0, st>>>(Z_tmp, P.B, Y_delta, M, P.out_f, r, base_scale, d_mult, d_tree);
}

// ---- Batched Fused Multi-Projection LoRA (shares ONE read of X[M, in_f] across 2..4 projections!)
// Cuts 28-layer LoRA kernel launches in HALF (448 -> 224) and input X reads 2-4x!
struct LoraMultiBatch {
    static constexpr int MAX_P = 4;
    const half* A[MAX_P] = {};
    const half* B[MAX_P] = {};
    float*      Y[MAX_P] = {};
    int         out_f[MAX_P] = {};
    int         cta_base[MAX_P] = {};
    int         n_proj = 0;
    int         total_up_ctas = 0;
    int         in_f = 0;
    int         r = 0;
    float       base_scale = 0.0f;

    void add(const LoraProj& p, float* y_out) {
        const int i = n_proj++;
        A[i] = p.A; B[i] = p.B; Y[i] = y_out; out_f[i] = p.out_f;
        cta_base[i] = total_up_ctas;
        total_up_ctas += (p.out_f + 255) >> 8;
        in_f = p.in_f;
    }
};

// Batched Down: computes Z[p, m, ri] for ALL n_proj sharing ONE load of X[m, in_f]!
// Grid: dim3(r, M), Block: 256. Z layout: [n_proj, M, r] (uses s_lora_z, <= 4*256*32*4 = 128 KB!).
__global__ void __launch_bounds__(256)
k_lora_down_multi(const float* __restrict__ X, LoraMultiBatch b, float* __restrict__ Z,
                  int M, const float* __restrict__ d_mult, const Tree32* __restrict__ d_tree) {
    const float mult = d_mult ? *d_mult : 1.0f;
    if (mult == 0.0f) return;
    const int ri = blockIdx.x;
    const int m  = blockIdx.y;
    if (m >= M || ri >= b.r) return;
    if (d_tree && m >= d_tree->n_nodes) return;

    const float* xr = X + (size_t)m * b.in_f;
    float acc[LoraMultiBatch::MAX_P] = {0.f, 0.f, 0.f, 0.f};
    const int n4 = b.in_f >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float4 xv = reinterpret_cast<const float4*>(xr)[i];
#pragma unroll
        for (int p = 0; p < LoraMultiBatch::MAX_P; ++p) {
            if (p >= b.n_proj) break;
            const uint2 ah = reinterpret_cast<const uint2*>(b.A[p] + (size_t)ri * b.in_f)[i];
            const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ah.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ah.y));
            acc[p] = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, a1.x, fmaf(xv.w, a1.y, acc[p]))));
        }
    }
    __shared__ float sm[LoraMultiBatch::MAX_P][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < LoraMultiBatch::MAX_P; ++p) {
        if (p >= b.n_proj) break;
        const float ws = warp_sum(acc[p]);
        if (lane == 0) sm[p][warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int p = 0; p < LoraMultiBatch::MAX_P; ++p) {
            if (p >= b.n_proj) break;
            float s = (lane < 8) ? sm[p][lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) Z[((size_t)p * M + m) * b.r + ri] = s * mult;
        }
    }
}

// Batched Up: computes Y[p][m, o] across all projections in ONE launch!
// Grid: dim3(total_up_ctas, M), Block: 256.
__global__ void __launch_bounds__(256)
k_lora_up_multi(const float* __restrict__ Z, LoraMultiBatch b,
                int M, const float* __restrict__ d_mult, const Tree32* __restrict__ d_tree) {
    const float mult = d_mult ? *d_mult : 1.0f;
    const int cid = blockIdx.x;
    const int m   = blockIdx.y;
    if (m >= M) return;
    if (d_tree && m >= d_tree->n_nodes) return;

    int pi = 0;
#pragma unroll
    for (int i = 1; i < LoraMultiBatch::MAX_P; ++i) {
        if (i < b.n_proj && cid >= b.cta_base[i]) pi = i;
    }
    const int o = (cid - b.cta_base[pi]) * 256 + threadIdx.x;
    if (mult == 0.0f) {
        if (o < b.out_f[pi]) b.Y[pi][(size_t)m * b.out_f[pi] + o] = 0.0f;
        return;
    }
    __shared__ float zs[LORA_MAX_R];
    if (threadIdx.x < b.r) zs[threadIdx.x] = Z[((size_t)pi * M + m) * b.r + threadIdx.x] * b.base_scale;
    __syncthreads();
    if (o >= b.out_f[pi]) return;

    const half* br = b.B[pi] + (size_t)o * b.r;
    float acc = 0.0f;
    for (int i = 0; i < b.r; i += 2) {
        const half2 bv = *reinterpret_cast<const half2*>(br + i);
        const float2 bf = __half22float2(bv);
        acc = fmaf(zs[i], bf.x, acc);
        if (i + 1 < b.r) acc = fmaf(zs[i + 1], bf.y, acc);
    }
    b.Y[pi][(size_t)m * b.out_f[pi] + o] = acc;
}

inline void launch_lora_multi(cudaStream_t st, const LoraMultiBatch& b,
                              const float* X, float* Z_tmp, int M,
                              const float* d_mult, const Tree32* d_tree) {
    if (b.n_proj <= 0 || b.r <= 0) return;
    k_lora_down_multi<<<dim3(b.r, M), 256, 0, st>>>(X, b, Z_tmp, M, d_mult, d_tree);
    k_lora_up_multi<<<dim3(b.total_up_ctas, M), 256, 0, st>>>(Z_tmp, b, M, d_mult, d_tree);
}

}  // namespace mg2
