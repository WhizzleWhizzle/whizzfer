// Mistral 5 Nano engine: GPU kernels of the decode / verify step (1..MAXT tokens).
// Numerics follow ref_impl/mistral5_ref.py (fp32 activations; MXFP8 / fp8 quantization steps of the model's recipe
// when quant is on). Sums run in a different order than the reference: results agree to float32 rounding.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "m5_cpu.h"

namespace m5 {

constexpr int DIM = 3072;
constexpr int GH = 24, GK = 128, GV = 64, GNH = 3;
constexpr int GQ = GH * GK, GKK = GH * GNH * GK, GVV = GH * GNH * GV;       // 3072, 9216, 4608
constexpr int GCONV = GQ + GKK + GVV;                                       // 16896 conv channels
constexpr int GGATE = GH * GV;                                              // 1536
constexpr int GPROJ = GCONV + GGATE + GH + GH * GNH;                        // 18528 rows of the fused projection
constexpr int NQH = 16, HD = 256, QKV = NQH * HD + 2 * HD;                 // 4608
constexpr int IDXD = 128, DSA_NH = 4, DSA_TOPK = 2048, DSA_CH = 16;        // 16 chunks x 128 = 2048
constexpr int VOCAB = 262144;
constexpr int SHID = 4096, FHID = 12288;
constexpr float EPS = 1e-5f, EPS_IDX = 1e-6f, CLAMP = 16.f;

struct DParams {       // per-step values, copied in by the graph's first node
    int tok[MAXT];
    int pos;           // position of the first token of the step
    int ntok;
    uint32_t step;     // exchange sequence number (step + 1 is posted)
    int pad;
    int nxt[MAXT];     // MTP: the token after tok[t] when known (prompt), else -1: the step's own argmax
    int flags;         // F_SHADOW: GDP layers keep their state after the first token; F_ROLLBACK: start from that state
};
constexpr int F_SHADOW = 1, F_ROLLBACK = 2;

// ---------------------------------------------------------------- numerics helpers
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ __forceinline__ float fp8_rne_d(float v) {  // e4m3fn RNE after clipping to +-448, as fp8() in the reference
    v = fminf(fmaxf(v, -448.f), 448.f);
    if (fabsf(v) < 0.015625f) return __fmul_rn(rintf(__fmul_rn(v, 512.f)), 1.f / 512.f);
    uint32_t b = __float_as_uint(v);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    return __uint_as_float(b & 0xFFF00000u);
}

// MXFP8 of one value per lane, blocks = the 32 lanes of the warp (amax over the warp); quant 0: identity
__device__ __forceinline__ float mxfp8_lane(float y, int quant) {
    if (!quant) return y;
    float a = fabsf(y);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t bits = __float_as_uint(__fmul_rn(a, 1.f / 448.f));
    const int e = (bits >> 23) & 0xFF;
    const uint32_t m = bits & 0x7FFFFF;
    int e8 = e + ((m != 0) && (e != 0 || m > 0x400000));
    e8 = min(e8, 254);
    const float inv = e8 == 0 ? 0.f : __uint_as_float((uint32_t)(254 - e8) << 23);
    const float sc = __uint_as_float((uint32_t)e8 << 23);
    return __fmul_rn(fp8_rne_d(__fmul_rn(y, inv)), sc);
}

// fp8 with a power-of-two scale pow2_up(amax / 448) per group (the KV cache and indexer rule). Returns the code value
// (unscaled fp8 value) and the scale; group = the lanes of a warp times `per` values each (per = 4 -> 128).
__device__ __forceinline__ float pow2_up_d(float x) {
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

// float -> e4m3fn code byte (exact match to fp8_rne_d; saturates to +-448, never emits NaN)
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    v = fminf(fmaxf(v, -448.f), 448.f);
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float av = fabsf(v);
    if (av < 0.015625f) {
        const uint32_t m = (uint32_t)__float2int_rn(__fmul_rn(av, 512.f));
        return (uint8_t)(sign | (m & 0x7Fu));
    }
    uint32_t b = __float_as_uint(av);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    const uint32_t e = ((b >> 23) & 0xFFu) - 120u;
    const uint32_t m = (b >> 20) & 0x7u;
    return (uint8_t)(sign | (e << 3) | m);
}

__device__ __forceinline__ uint8_t pow2_to_e8m0(float s) {
    return (s == 0.f) ? 0u : (uint8_t)((__float_as_uint(s) >> 23) & 0xFFu);
}

__device__ __forceinline__ uint32_t dsa_f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// one warp = block b (32 values, one per lane) of a token's quantized latent -> the CPU's integer form (XQ, m5_cpu.h).
// Clears *ok when a value is not representable (not MXFP8, or out of exponent range).
__device__ __forceinline__ void xq_lane(float q, int b, XQ* xq, int* ok) {
    const int lane = threadIdx.x & 31;
    float a = fabsf(q);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    int eb = 0, xi = 0;
    bool good = true;
    if (a > 0.f) {
        const int e = (__float_as_uint(a) >> 23) & 0xFF;
        eb = e - 127 - 17;  // |x| < 2^(e - 126) -> |x_int| < 2^18
        good = e != 0 && e != 255 && eb >= -125;
    }
    if (good) {
        const float v = __fmul_rn(q, __uint_as_float((uint32_t)(127 - eb) << 23));
        xi = __float2int_rz(v);
        good = (float)xi == v;
    }
    if (!__all_sync(0xffffffffu, good)) {
        if (lane == 0) *ok = 0;
        return;
    }
    const int p = b >> 1, half = b & 1, pos = half * 16 + (lane >> 1);
    int8_t* d = (lane & 1) ? xq->O[p][0] : xq->E[p][0];
    d[pos] = (int8_t)(xi & 127);
    d[32 + pos] = (int8_t)((xi >> 7) & 127);
    d[64 + pos] = (int8_t)(xi >> 14);
    int c = xi;
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 4);
    if ((lane & 7) == 0) xq->C[p][half * 4 + (lane >> 3)] = 12 * c;
    if (lane < 4) xq->S[p][half * 4 + lane] = __uint_as_float((uint32_t)(126 + eb) << 23);
}

__device__ __forceinline__ float clamped_relu2(float x) {
    const float t = fmaxf(__fmul_rn(CLAMP, tanhf(__fdiv_rn(x, CLAMP))), 0.f);
    return __fmul_rn(t, t);
}

__device__ __forceinline__ float sigmoidf_(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block-wide sum, blockDim.x a multiple of 32, <= 1024; sh: 32 floats of shared memory
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : 0.f;
    r = warp_sum(r);
    return r;
}

__device__ __forceinline__ unsigned ld_acquire_sys(const volatile unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_sys(volatile unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_stream1(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

// ---------------------------------------------------------------- embedding
// X[t][s][d] = embed(tok[t]) for the 3 streams; emb: BF16 table in mapped host memory
__global__ void k_embed(const uint16_t* __restrict__ emb, const DParams* dp, float* X) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const uint16_t* row = emb + (size_t)dp->tok[t] * DIM;
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
        const float v = bf2f(row[d]);
        float* x = X + (size_t)t * 3 * DIM;
        x[d] = v; x[DIM + d] = v; x[2 * DIM + d] = v;
    }
}

// ---------------------------------------------------------------- wide residual write + reads
struct WR {
    const float* upd0;  // update [MAXT][DIM] (null: no write)
    const float* upd1;  // optional second update, summed in fp32 (routed + shared)
    float ret[3], wr[3];
    int nread;
    float f[2][3];      // sigmoid(read_logit)
    const float* nw[2]; // RMSNorm weights
    float* out[2];      // [MAXT][DIM] normalized read
    float* outq[2];     // optional MXFP8 copy of out
    int quant;
};
// grid = MAXT (blocks past ntok exit), block = 1024 (3 elements per thread; a warp's 32 elements = one MXFP8 block)
__global__ void __launch_bounds__(1024) k_wr(float* X, const DParams* dp, WR p) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    float* x = X + (size_t)t * 3 * DIM;
    float v[3][3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = threadIdx.x + k * 1024;
#pragma unroll
        for (int s = 0; s < 3; s++) v[s][k] = x[s * DIM + d];
        if (p.upd0) {
            float u = p.upd0[(size_t)t * DIM + d];
            if (p.upd1) u = __fadd_rn(u, p.upd1[(size_t)t * DIM + d]);
#pragma unroll
            for (int s = 0; s < 3; s++) {
                v[s][k] = __fadd_rn(__fmul_rn(v[s][k], p.ret[s]), __fmul_rn(u, p.wr[s]));
                x[s * DIM + d] = v[s][k];
            }
        }
    }
    for (int r = 0; r < p.nread; r++) {
        float m[3], ss = 0.f;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            m[k] = __fadd_rn(__fadd_rn(__fmul_rn(p.f[r][0], v[0][k]), __fmul_rn(p.f[r][1], v[1][k])), __fmul_rn(p.f[r][2], v[2][k]));
            ss += m[k] * m[k];
        }
        ss = block_sum(ss, sh);
        const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)DIM), EPS));
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int d = threadIdx.x + k * 1024;
            const float y = __fmul_rn(__fdiv_rn(m[k], den), p.nw[r][d]);
            p.out[r][(size_t)t * DIM + d] = y;
            if (p.outq[r]) p.outq[r][(size_t)t * DIM + d] = mxfp8_lane(y, p.quant);
        }
    }
}

// ---------------------------------------------------------------- GEMV, BF16 weights x fp32 inputs
// y[t][r] = sum_k W[r][k] x[t][k]; 8 warps x 4 rows per block. Optional RMSNorm prologue on x (rms_w != null).
template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int K, const float* __restrict__ x,
                                                   float* __restrict__ y, int ldy, const float* rms_w, const DParams* dp) {
    extern __shared__ float xs[];  // NT * K
    __shared__ float sh[32];
    const int nt = min(NT, dp->ntok);
    for (int i = threadIdx.x; i < NT * K / 4; i += 256) ((float4*)xs)[i] = ((const float4*)x)[i];
    __syncthreads();
    if (rms_w) {
        for (int t = 0; t < nt; t++) {
            float ss = 0.f;
            for (int k = threadIdx.x; k < K; k += 256) ss += xs[t * K + k] * xs[t * K + k];
            ss = block_sum(ss, sh);
            const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)K), EPS));
            __syncthreads();
            for (int k = threadIdx.x; k < K; k += 256) xs[t * K + k] = __fmul_rn(__fdiv_rn(xs[t * K + k], den), rms_w[k]);
        }
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= rows) return;
    float acc[4][NT];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    const int nk = K / 8;
    const uint16_t* wr[4];
#pragma unroll
    for (int r = 0; r < 4; r++) wr[r] = W + (size_t)min(row0 + r, rows - 1) * K;
#pragma unroll 2
    for (int c = lane; c < nk; c += 32) {
        uint4 w[4];
#pragma unroll
        for (int r = 0; r < 4; r++) w[r] = ld_stream(wr[r] + c * 8);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float4 a = *(const float4*)(xs + t * K + c * 8), b = *(const float4*)(xs + t * K + c * 8 + 4);
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float s = acc[r][t];
                s = fmaf(__uint_as_float(w[r].x << 16), a.x, s);
                s = fmaf(__uint_as_float(w[r].x & 0xffff0000u), a.y, s);
                s = fmaf(__uint_as_float(w[r].y << 16), a.z, s);
                s = fmaf(__uint_as_float(w[r].y & 0xffff0000u), a.w, s);
                s = fmaf(__uint_as_float(w[r].z << 16), b.x, s);
                s = fmaf(__uint_as_float(w[r].z & 0xffff0000u), b.y, s);
                s = fmaf(__uint_as_float(w[r].w << 16), b.z, s);
                s = fmaf(__uint_as_float(w[r].w & 0xffff0000u), b.w, s);
                acc[r][t] = s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float s = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < rows && t < nt) y[(size_t)t * ldy + row0 + r] = s;
        }
}

// ---------------------------------------------------------------- GEMV, BF16 weights stored losslessly in 12.25 bits
// Per 32 weights along K: one base exponent (the group's largest; 0 = the group is stored raw in exc), per weight a
// sign|mantissa byte and a 4-bit exponent offset below the base. Per 8 weights (a chunk) the offsets are one word:
// even weights' nibbles in bits 0-15, odd weights' in 16-31. An escaped group's chunks start (sm) with its exc index.
// The kernel rebuilds the exact BF16 words and accumulates in the same order as k_gemv_bf16 (bit-identical results).
struct C12 {
    const uint8_t* sm;
    const uint32_t* off;
    const uint8_t* base;
    const uint4* exc;
};

__global__ void k_c12_encode(const uint16_t* __restrict__ W, size_t ngroups, uint8_t* sm, uint32_t* off, uint8_t* base,
                             uint4* exc, unsigned* nexc, unsigned cap) {
    const size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const uint4* src = (const uint4*)(W + g * 32);
    uint16_t v[32];
#pragma unroll
    for (int i = 0; i < 4; i++) *(uint4*)(v + 8 * i) = src[i];
    int emax = 0, emin = 255;
#pragma unroll
    for (int i = 0; i < 32; i++) { const int e = (v[i] >> 7) & 0xFF; emax = max(emax, e); emin = min(emin, e); }
    uint8_t* s = sm + g * 32;
    if (emax == 0 || emax == 255 || emax - emin > 15) {
        const unsigned idx = atomicAdd(nexc, 1u);
        base[g] = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) *(uint32_t*)(s + 8 * q) = idx;
        if (idx < cap)
#pragma unroll
            for (int i = 0; i < 4; i++) exc[(size_t)idx * 4 + i] = src[i];
        return;
    }
    base[g] = (uint8_t)emax;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        uint32_t o = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t x = v[8 * q + j];
            o |= (uint32_t)(emax - (int)((x >> 7) & 0xFF)) << ((j & 1) * 16 + (j >> 1) * 4);
            s[8 * q + j] = (uint8_t)(((x >> 8) & 0x80) | (x & 0x7F));
        }
        off[g * 4 + q] = o;
    }
}

// the 8 BF16 weights of a chunk, as k_gemv_bf16 loads them (word k = weight 2k | weight 2k+1 << 16)
__device__ __forceinline__ uint4 c12_decode(const C12& W, uint2 s, uint32_t o, uint32_t b, int c) {
    if (b == 0) return W.exc[(size_t)s.x * 4 + (c & 3)];
    const uint32_t b2 = b | (b << 16);
    uint32_t w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t S2 = __byte_perm(k < 2 ? s.x : s.y, 0, (k & 1) ? 0x4342 : 0x4140);
        const uint32_t O2 = (o >> (4 * k)) & 0x000F000Fu;
        w[k] = ((S2 << 8) & 0x80008000u) | ((b2 - O2) << 7) | (S2 & 0x007F007Fu);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_c12(C12 W, int rows, int K, const float* __restrict__ x, float* __restrict__ y,
                                                  int ldy, const float* rms_w, const DParams* dp) {
    extern __shared__ float xs[];  // NT * K
    __shared__ float sh[32];
    const int nt = min(NT, dp->ntok);
    for (int i = threadIdx.x; i < NT * K / 4; i += 256) ((float4*)xs)[i] = ((const float4*)x)[i];
    __syncthreads();
    if (rms_w) {
        for (int t = 0; t < nt; t++) {
            float ss = 0.f;
            for (int k = threadIdx.x; k < K; k += 256) ss += xs[t * K + k] * xs[t * K + k];
            ss = block_sum(ss, sh);
            const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)K), EPS));
            __syncthreads();
            for (int k = threadIdx.x; k < K; k += 256) xs[t * K + k] = __fmul_rn(__fdiv_rn(xs[t * K + k], den), rms_w[k]);
        }
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= rows) return;
    float acc[4][NT];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    const int nk = K / 8;
    const uint8_t* smr[4];
    const uint32_t* offr[4];
    const uint8_t* br[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const size_t row = (size_t)min(row0 + r, rows - 1);
        smr[r] = W.sm + row * K;
        offr[r] = W.off + row * (K / 8);
        br[r] = W.base + row * (K / 32);
    }
    if constexpr (NT < 4) {
#pragma unroll 4
        for (int c = lane; c < nk; c += 32) {
            uint2 sv[4];
            uint32_t ov[4], bv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                bv[r] = __ldg(br[r] + (c >> 2));
                sv[r] = ld_stream2(smr[r] + c * 8);
                ov[r] = ld_stream1(offr[r] + c);
            }
            uint4 w[4];
#pragma unroll
            for (int r = 0; r < 4; r++) w[r] = c12_decode(W, sv[r], ov[r], bv[r], c);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const float4 a = *(const float4*)(xs + t * K + c * 8), b = *(const float4*)(xs + t * K + c * 8 + 4);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float s = acc[r][t];
                    s = fmaf(__uint_as_float(w[r].x << 16), a.x, s);
                    s = fmaf(__uint_as_float(w[r].x & 0xffff0000u), a.y, s);
                    s = fmaf(__uint_as_float(w[r].y << 16), a.z, s);
                    s = fmaf(__uint_as_float(w[r].y & 0xffff0000u), a.w, s);
                    s = fmaf(__uint_as_float(w[r].z << 16), b.x, s);
                    s = fmaf(__uint_as_float(w[r].z & 0xffff0000u), b.y, s);
                    s = fmaf(__uint_as_float(w[r].w << 16), b.z, s);
                    s = fmaf(__uint_as_float(w[r].w & 0xffff0000u), b.w, s);
                    acc[r][t] = s;
                }
            }
        }
    } else {
#pragma unroll 2
        for (int c = lane; c < nk; c += 32) {
            uint2 sv[4];
            uint32_t ov[4], bv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                bv[r] = __ldg(br[r] + (c >> 2));
                sv[r] = ld_stream2(smr[r] + c * 8);
                ov[r] = ld_stream1(offr[r] + c);
            }
            uint4 w[4];
#pragma unroll
            for (int r = 0; r < 4; r++) w[r] = c12_decode(W, sv[r], ov[r], bv[r], c);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const float4 a = *(const float4*)(xs + t * K + c * 8), b = *(const float4*)(xs + t * K + c * 8 + 4);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float s = acc[r][t];
                    s = fmaf(__uint_as_float(w[r].x << 16), a.x, s);
                    s = fmaf(__uint_as_float(w[r].x & 0xffff0000u), a.y, s);
                    s = fmaf(__uint_as_float(w[r].y << 16), a.z, s);
                    s = fmaf(__uint_as_float(w[r].y & 0xffff0000u), a.w, s);
                    s = fmaf(__uint_as_float(w[r].z << 16), b.x, s);
                    s = fmaf(__uint_as_float(w[r].z & 0xffff0000u), b.y, s);
                    s = fmaf(__uint_as_float(w[r].w << 16), b.z, s);
                    s = fmaf(__uint_as_float(w[r].w & 0xffff0000u), b.w, s);
                    acc[r][t] = s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float s = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < rows && t < nt) y[(size_t)t * ldy + row0 + r] = s;
        }
}

// ---------------------------------------------------------------- GEMV, MXFP8 weights x MXFP8 inputs (dequantized)
__device__ __forceinline__ float e8m0f(uint32_t s) { return s ? __uint_as_float(s << 23) : __uint_as_float(0x00400000u); }
// 4 e4m3fn bytes -> 4 floats (exact)
__device__ __forceinline__ void fp8x4(uint32_t w, float* f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w & 0xFFFF)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w >> 16)));
    const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0)), b = __half22float2(*reinterpret_cast<__half2*>(&h1));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
#else
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t by = (w >> (8 * i)) & 0xFF, em = by & 0x7Fu;
        const float v = em < 8 ? (float)em * (1.f / 512.f) : __uint_as_float((em + (120u << 3)) << 20);
        f[i] = (by & 0x80u) ? -v : v;
    }
#endif
}
// 16 fp8 weights (uint4) . 16 activations
__device__ __forceinline__ float dot16_fp8(uint4 w, const float* x) {
    float s = 0.f;
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 a = *(const float4*)(x + 4 * i);
        float f[4];
        fp8x4(ws[i], f);
        s = fmaf(f[0], a.x, s);
        s = fmaf(f[1], a.y, s);
        s = fmaf(f[2], a.z, s);
        s = fmaf(f[3], a.w, s);
    }
    return s;
}
// EPI 0: y = W x;  EPI 1: y = MXFP8(clamped_relu2(W x)) over the block's 32 rows (rows % 32 == 0)
// Tiles K in chunks of <= 4096 so shared memory stays <= 64 KB even for NT = 4 and K = FHID (12288), bit-identical.
template <int NT, int EPI>
__global__ void __launch_bounds__(256) k_gemv_fp8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int rows, int K,
                                                  const float* __restrict__ x, float* __restrict__ y, int ldy, int quant,
                                                  const DParams* dp, int min_ctx = 0) {
    if (min_ctx > 0 && dp->pos + dp->ntok <= min_ctx) return;
    extern __shared__ float xs[];  // NT * min(K, 4096)
    __shared__ float ys[NT][32];
    const int nt = min(NT, dp->ntok);
    const int ks = K > 4096 ? 4096 : K;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    float acc[4][NT];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    for (int k0 = 0; k0 < K; k0 += ks) {
        const int ck = min(ks, K - k0);
        for (int t = 0; t < NT; t++) {
            const float4* src = (const float4*)(x + (size_t)t * K + k0);
            float4* dst = (float4*)(xs + t * ck);
            for (int i = threadIdx.x; i < ck / 4; i += 256) dst[i] = src[i];
        }
        __syncthreads();
        const int nk = ck / 16;
        if (row0 < rows) {
#pragma unroll 2
            for (int c = lane; c < nk; c += 32) {
                uint4 w[4];
                float sc[4];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int row = min(row0 + r, rows - 1);
                    w[r] = ld_stream(W + (size_t)row * K + k0 + c * 16);
                    sc[r] = e8m0f(S[(size_t)row * (K / 32) + (k0 >> 5) + (c >> 1)]);
                }
#pragma unroll
                for (int t = 0; t < NT; t++)
#pragma unroll
                    for (int r = 0; r < 4; r++) acc[r][t] = fmaf(dot16_fp8(w[r], xs + t * ck + c * 16), sc[r], acc[r][t]);
            }
        }
        if (k0 + ks < K) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float s = warp_sum(acc[r][t]);
            if (EPI == 0) {
                if (lane == 0 && row0 + r < rows && t < nt) y[(size_t)t * ldy + row0 + r] = s;
            } else {
                if (lane == 0) ys[t][warp * 4 + r] = s;
            }
        }
    if (EPI == 1) {
        __syncthreads();
        if (warp < nt) {
            const float h = mxfp8_lane(clamped_relu2(ys[warp][lane]), quant);
            y[(size_t)warp * ldy + blockIdx.x * 32 + lane] = h;
        }
    }
}

// ---------------------------------------------------------------- GDP (gated DeltaProduct), one block per head
// proj [NT][GPROJ]: q | k | v | gate | decay a | beta b. conv_state [3][GCONV] (oldest first), S [GH][GV][GK].
// y [NT][GGATE] = RMSNorm_head(o * silu(gate)) * o_norm.
__global__ void __launch_bounds__(256) k_gdp(const float* __restrict__ proj, const float* __restrict__ conv_w, float* conv_state,
                                             const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                             const float* __restrict__ o_norm, float* S, float* __restrict__ yout,
                                             float* Ssh, float* conv_sh, const DParams* dp) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float qv[GK], kv[GNH][GK], vv[GNH][GV], ov[GV], sh[32];
    __shared__ float beta[GNH], alpha_s;
    // this head's conv channels: q [h*128, +128), k [GQ + h*384, +384), v [GQ+GKK + h*192, +192)
    auto chan = [&](int i) { return i < GK ? h * GK + i : i < GK + GNH * GK ? GQ + h * GNH * GK + (i - GK) : GQ + GKK + h * GNH * GV + (i - GK - GNH * GK); };
    constexpr int NCH = GK + GNH * GK + GNH * GV;  // 704
    // S rows: warp w owns v-rows [8w, 8w+8), lane owns k = lane + 32 j
    // Shadow slots [0 .. MAXT - 2]: flags bit 0 = F_SHADOW (save after each t < nt - 1); bits 1..2 = rollback slot (1..3 -> slot 0..2).
    float Sr[8][4];
    float* Sh = S + (size_t)h * GV * GK;
    const size_t s_stride = (size_t)GH * GV * GK;
    const size_t c_stride = (size_t)3 * GCONV;
    const int rb = (dp->flags >> 1) & 3;
    const int nt = dp->ntok;
    const bool wsh = nt >= 2 && (dp->flags & F_SHADOW);
    {
        const float* src = rb ? (Ssh + (size_t)(rb - 1) * s_stride + (size_t)h * GV * GK) : Sh;
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) Sr[i][j] = src[(warp * 8 + i) * GK + lane + 32 * j];
    }
    for (int t = 0; t < nt; t++) {
        const float* p = proj + (size_t)t * GPROJ;
        for (int i = tid; i < NCH; i += 256) {
            const int c = chan(i);
            const float x3 = p[c];
            const float* cs = (t == 0 && rb) ? (conv_sh + (size_t)(rb - 1) * c_stride) : conv_state;
            const float x0 = cs[c], x1 = cs[GCONV + c], x2 = cs[2 * GCONV + c];
            const float* w = conv_w + (size_t)c * 4;
            float cv = __fmul_rn(w[0], x0);
            cv = __fadd_rn(cv, __fmul_rn(w[1], x1));
            cv = __fadd_rn(cv, __fmul_rn(w[2], x2));
            cv = __fadd_rn(cv, __fmul_rn(w[3], x3));
            conv_state[c] = x1; conv_state[GCONV + c] = x2; conv_state[2 * GCONV + c] = x3;
            if (wsh && t < nt - 1) {
                float* csh = conv_sh + (size_t)t * c_stride;
                csh[c] = x1; csh[GCONV + c] = x2; csh[2 * GCONV + c] = x3;
            }
            cv = __fmul_rn(cv, sigmoidf_(cv));  // silu
            if (i < GK) qv[i] = cv;
            else if (i < GK + GNH * GK) kv[(i - GK) / GK][(i - GK) % GK] = cv;
            else vv[(i - GK - GNH * GK) / GV][(i - GK - GNH * GK) % GV] = cv;
        }
        __syncthreads();
        if (warp < 1 + GNH) {  // L2 norms: warp 0 q (and scale), warps 1..3 the three keys
            float* v = warp == 0 ? qv : kv[warp - 1];
            float ss = 0.f;
            for (int i = lane; i < GK; i += 32) ss += v[i] * v[i];
            ss = warp_sum(ss);
            const float den = __fsqrt_rn(__fadd_rn(ss, 1e-6f));
            for (int i = lane; i < GK; i += 32) {
                float r = __fdiv_rn(v[i], den);
                if (warp == 0) r = __fmul_rn(r, 0.08838834764831845f);  // 128^-0.5
                v[i] = r;
            }
        } else if (warp == 4 && lane < GNH) {
            beta[lane] = sigmoidf_(p[GCONV + GGATE + GH + h * GNH + lane]);
        } else if (warp == 5 && lane == 0) {
            const float a = __fadd_rn(p[GCONV + GGATE + h], dt_bias[h]);
            const float sp = a > 20.f ? a : log1pf(expf(fminf(a, 20.f)));
            const float g = __fmul_rn(-expf(A_log[h]), sp);
            alpha_s = expf(g);
        }
        __syncthreads();
        const float al = alpha_s;
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) Sr[i][j] = __fmul_rn(Sr[i][j], al);
        for (int n = 0; n < GNH; n++) {
            float kk[4];
#pragma unroll
            for (int j = 0; j < 4; j++) kk[j] = kv[n][lane + 32 * j];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float u = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) u = fmaf(Sr[i][j], kk[j], u);
                u = warp_sum(u);
                const float c = __fmul_rn(beta[n], __fsub_rn(vv[n][warp * 8 + i], u));
#pragma unroll
                for (int j = 0; j < 4; j++) Sr[i][j] = __fadd_rn(Sr[i][j], __fmul_rn(c, kk[j]));
            }
        }
        if (wsh && t < nt - 1) {
            float* Shs = Ssh + (size_t)t * s_stride + (size_t)h * GV * GK;
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) Shs[(warp * 8 + i) * GK + lane + 32 * j] = Sr[i][j];
        }
        {
            float qq[4];
#pragma unroll
            for (int j = 0; j < 4; j++) qq[j] = qv[lane + 32 * j];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float o = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) o = fmaf(Sr[i][j], qq[j], o);
                o = warp_sum(o);
                if (lane == 0) ov[warp * 8 + i] = o;
            }
        }
        __syncthreads();
        if (warp < 2) {  // gated RMSNorm over the head's 64 values
            const int vi = warp * 32 + lane;
            const float g = p[GCONV + h * GV + vi];
            const float yv = __fmul_rn(ov[vi], __fmul_rn(g, sigmoidf_(g)));
            float ss = warp_sum(yv * yv);
            __shared__ float ss2[2];
            if (lane == 0) ss2[warp] = ss;
            asm volatile("bar.sync 1, 64;");
            const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss2[0] + ss2[1], (float)GV), EPS));
            yout[(size_t)t * GGATE + h * GV + vi] = __fmul_rn(__fdiv_rn(yv, den), o_norm[h * GV + vi]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) Sh[(warp * 8 + i) * GK + lane + 32 * j] = Sr[i][j];
}

// ---------------------------------------------------------------- sparse MQA attention (decode, no indexer yet)
// qkv [NT][QKV] = q (16x256) | k (256) | v (256). Cache: K, V fp8 codes [ctx][256] + scales [ctx][2] (pow2 per 128);
// indexer keys: codes [ctx][128] + scale [ctx]. kv_quant 0 stores float-exact copies instead (codes as float).
__global__ void __launch_bounds__(256) k_mqa_prep(const float* __restrict__ qkv, const float* __restrict__ ikraw,
                                                  const float* __restrict__ kn_w, const float* __restrict__ kn_b,
                                                  float* Kc, float* Vc, float* IKc, int quant, const DParams* dp) {
    // one block per token; warps 0-1: K groups, 2-3: V groups, 4: indexer key (LayerNorm + fp8 group of 128)
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int pos = dp->pos + t;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 4) {
        const float* src = qkv + (size_t)t * QKV + NQH * HD + (warp >> 1) * HD + (warp & 1) * 128;
        float* dst = ((warp >> 1) ? Vc : Kc) + (size_t)pos * HD + (warp & 1) * 128;
        float v[4];
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = src[lane + 32 * j]; a = fmaxf(a, fabsf(v[j])); }
        a = warp_max(a);
        if (quant) {
            const float s = pow2_up_d(__fdiv_rn(a, 448.f));
            const float inv = s == 0.f ? 0.f : __fdiv_rn(1.f, s);
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = __fmul_rn(fp8_rne_d(__fmul_rn(v[j], inv)), s);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) dst[lane + 32 * j] = v[j];
    } else if (warp == 4) {
        const float* src = ikraw + (size_t)t * IDXD;
        float v[4], s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = src[lane + 32 * j]; s += v[j]; }
        const float mu = __fdiv_rn(warp_sum(s), (float)IDXD);
        float var = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { const float d = __fsub_rn(v[j], mu); var += d * d; }
        var = __fdiv_rn(warp_sum(var), (float)IDXD);
        const float den = __fsqrt_rn(__fadd_rn(var, EPS_IDX));
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = lane + 32 * j;
            v[j] = __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v[j], mu), den), kn_w[i]), kn_b[i]);
            a = fmaxf(a, fabsf(v[j]));
        }
        a = warp_max(a);
        if (quant) {
            const float sc = pow2_up_d(__fdiv_rn(a, 448.f));
            const float inv = sc == 0.f ? 0.f : __fdiv_rn(1.f, sc);
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = __fmul_rn(fp8_rne_d(__fmul_rn(v[j], inv)), sc);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) IKc[(size_t)pos * IDXD + lane + 32 * j] = v[j];
    }
}

// flash-decoding: grid (chunks of 128 positions, NT); each block: 16 heads x its chunk -> partial (m, l, o[256])
constexpr int ACH = 128;
__global__ void __launch_bounds__(256) k_mqa_attn(const float* __restrict__ qkv, const float* __restrict__ Kc,
                                                  const float* __restrict__ Vc, float* part_m, float* part_l, float* part_o,
                                                  int maxch, const DParams* dp) {
    const int t = blockIdx.y;
    if (t >= dp->ntok) return;
    const int n = dp->pos + t + 1;  // causal: positions [0, n)
    const int c0 = blockIdx.x * ACH;
    if (c0 >= n) return;
    const int c1 = min(n, c0 + ACH);
    __shared__ float q[NQH][HD];
    __shared__ float sc[NQH][ACH];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < NQH * HD; i += 256) q[i / HD][i % HD] = qkv[(size_t)t * QKV + i];
    __syncthreads();
    // scores: warp w handles positions c0 + w + 8 i; lane = dims [8 lane, +8)
    for (int pp = c0 + warp; pp < c1; pp += 8) {
        const float* kr = Kc + (size_t)pp * HD + lane * 8;
        const float4 ka = *(const float4*)kr, kb = *(const float4*)(kr + 4);
#pragma unroll
        for (int hh = 0; hh < NQH; hh++) {
            const float* qq = &q[hh][lane * 8];
            float s = ka.x * qq[0] + ka.y * qq[1] + ka.z * qq[2] + ka.w * qq[3] + kb.x * qq[4] + kb.y * qq[5] + kb.z * qq[6] + kb.w * qq[7];
            s = warp_sum(s);
            if (lane == 0) sc[hh][pp - c0] = __fmul_rn(s, 0.0625f);
        }
    }
    __syncthreads();
    // per head: max and exp (warp w handles heads w, w + 8)
    for (int hh = warp; hh < NQH; hh += 8) {
        float m = -INFINITY;
        for (int i = lane; i < c1 - c0; i += 32) m = fmaxf(m, sc[hh][i]);
        m = warp_max(m);
        float l = 0.f;
        for (int i = lane; i < c1 - c0; i += 32) { const float e = expf(sc[hh][i] - m); sc[hh][i] = e; l += e; }
        l = warp_sum(l);
        if (lane == 0) {
            const size_t pi = ((size_t)t * maxch + blockIdx.x) * NQH + hh;
            part_m[pi] = m; part_l[pi] = l;
        }
    }
    __syncthreads();
    // o[h][d] = sum_p e[h][p] V[p][d]: thread = dim d
    float o[NQH];
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) o[hh] = 0.f;
    for (int pp = c0; pp < c1; pp++) {
        const float v = Vc[(size_t)pp * HD + tid];
#pragma unroll
        for (int hh = 0; hh < NQH; hh++) o[hh] = fmaf(sc[hh][pp - c0], v, o[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) part_o[(((size_t)t * maxch + blockIdx.x) * NQH + hh) * HD + tid] = o[hh];
}
// combine the chunks -> out [NT][4096] (MXFP8-quantized for wo); grid NT, block 256 (thread = dim)
__global__ void __launch_bounds__(256) k_mqa_combine(const float* part_m, const float* part_l, const float* part_o, float* outq,
                                                     int maxch, int quant, const DParams* dp) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int n = dp->pos + t + 1, nch = min(maxch, (n + ACH - 1) / ACH);
    const int d = threadIdx.x;
    for (int hh = 0; hh < NQH; hh++) {
        float m = -INFINITY;
        for (int c = 0; c < nch; c++) m = fmaxf(m, part_m[((size_t)t * maxch + c) * NQH + hh]);
        float l = 0.f, o = 0.f;
        for (int c = 0; c < nch; c++) {
            const size_t pi = ((size_t)t * maxch + c) * NQH + hh;
            const float f = expf(part_m[pi] - m);
            l = fmaf(part_l[pi], f, l);
            o = fmaf(part_o[pi * HD + d], f, o);
        }
        outq[(size_t)t * NQH * HD + hh * HD + d] = mxfp8_lane(__fdiv_rn(o, l), quant);
    }
}

// ---------------------------------------------------------------- packed FP8/BF16 KV + native DSA sparse indexer (quant=1)
// Packed trunk cache: Kc_q/Vc_q uint8_t[ctx][256] + Kc_s/Vc_s uint8_t[ctx][2], IKc_q uint8_t[ctx][128] + IKc_s uint8_t[ctx].
// Bit-identical values to k_mqa_prep(quant=1) at 3.95x smaller VRAM footprint!
__global__ void __launch_bounds__(256) k_mqa_prep_fp8(const float* __restrict__ qkv, const float* __restrict__ ikraw,
                                                      const float* __restrict__ kn_w, const float* __restrict__ kn_b,
                                                      uint8_t* Kc_q, uint8_t* Kc_s, uint8_t* Vc_q, uint8_t* Vc_s,
                                                      uint8_t* IKc_q, uint8_t* IKc_s, const DParams* dp) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int pos = dp->pos + t;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 4) {
        const int is_v = warp >> 1, grp = warp & 1;
        const float* src = qkv + (size_t)t * QKV + NQH * HD + is_v * HD + grp * 128;
        uint8_t* dq = (is_v ? Vc_q : Kc_q) + (size_t)pos * HD + grp * 128;
        uint8_t* ds = (is_v ? Vc_s : Kc_s) + (size_t)pos * 2 + grp;
        float v[4];
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = src[lane + 32 * j]; a = fmaxf(a, fabsf(v[j])); }
        a = warp_max(a);
        const float s = pow2_up_d(__fdiv_rn(a, 448.f));
        const float inv = s == 0.f ? 0.f : __fdiv_rn(1.f, s);
        if (lane == 0) *ds = pow2_to_e8m0(s);
#pragma unroll
        for (int j = 0; j < 4; j++) dq[lane + 32 * j] = f32_to_e4m3(__fmul_rn(v[j], inv));
    } else if (warp == 4) {
        const float* src = ikraw + (size_t)t * IDXD;
        float v[4], sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = src[lane + 32 * j]; sum += v[j]; }
        const float mu = __fdiv_rn(warp_sum(sum), (float)IDXD);
        float var = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { const float d = __fsub_rn(v[j], mu); var += d * d; }
        var = __fdiv_rn(warp_sum(var), (float)IDXD);
        const float den = __fsqrt_rn(__fadd_rn(var, EPS_IDX));
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = lane + 32 * j;
            v[j] = __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v[j], mu), den), kn_w[i]), kn_b[i]);
            a = fmaxf(a, fabsf(v[j]));
        }
        a = warp_max(a);
        const float sc = pow2_up_d(__fdiv_rn(a, 448.f));
        const float inv = sc == 0.f ? 0.f : __fdiv_rn(1.f, sc);
        if (lane == 0) IKc_s[pos] = pow2_to_e8m0(sc);
#pragma unroll
        for (int j = 0; j < 4; j++) IKc_q[(size_t)pos * IDXD + lane + 32 * j] = f32_to_e4m3(__fmul_rn(v[j], inv));
    }
}

// Packed MTP cache: Kc_bf/Vc_bf uint16_t[ctx][256] (BF16, since mtp.dsa.fp8_kv_cache=false), IKc_q/s FP8.
__global__ void __launch_bounds__(256) k_mqa_prep_bf16(const float* __restrict__ qkv, const float* __restrict__ ikraw,
                                                       const float* __restrict__ kn_w, const float* __restrict__ kn_b,
                                                       uint16_t* Kc_bf, uint16_t* Vc_bf,
                                                       uint8_t* IKc_q, uint8_t* IKc_s, const DParams* dp) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int pos = dp->pos + t;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 4) {
        const int is_v = warp >> 1, grp = warp & 1;
        const float* src = qkv + (size_t)t * QKV + NQH * HD + is_v * HD + grp * 128;
        uint16_t* dst = (is_v ? Vc_bf : Kc_bf) + (size_t)pos * HD + grp * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[lane + 32 * j] = __bfloat16_as_ushort(__float2bfloat16_rn(src[lane + 32 * j]));
    } else if (warp == 4) {
        const float* src = ikraw + (size_t)t * IDXD;
        float v[4], sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = src[lane + 32 * j]; sum += v[j]; }
        const float mu = __fdiv_rn(warp_sum(sum), (float)IDXD);
        float var = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { const float d = __fsub_rn(v[j], mu); var += d * d; }
        var = __fdiv_rn(warp_sum(var), (float)IDXD);
        const float den = __fsqrt_rn(__fadd_rn(var, EPS_IDX));
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = lane + 32 * j;
            v[j] = __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v[j], mu), den), kn_w[i]), kn_b[i]);
            a = fmaxf(a, fabsf(v[j]));
        }
        a = warp_max(a);
        const float sc = pow2_up_d(__fdiv_rn(a, 448.f));
        const float inv = sc == 0.f ? 0.f : __fdiv_rn(1.f, sc);
        if (lane == 0) IKc_s[pos] = pow2_to_e8m0(sc);
#pragma unroll
        for (int j = 0; j < 4; j++) IKc_q[(size_t)pos * IDXD + lane + 32 * j] = f32_to_e4m3(__fmul_rn(v[j], inv));
    }
}

// DSA query input LayerNorm -> MXFP8 + weights_proj (4 x 3072 BF16) scaled by 1/sqrt(4*128).
// Gated: skips work when (pos + t + 1) <= min_ctx. Grid MAXT (or cnt), block 1024.
__global__ void __launch_bounds__(1024) k_dsa_qprep(const float* __restrict__ xa, const float* __restrict__ qn_w,
                                                    const float* __restrict__ qn_b, const uint16_t* __restrict__ wp,
                                                    float* __restrict__ qn_out, float* __restrict__ iw_out,
                                                    int min_ctx, const DParams* dp) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    if (dp->pos + t + 1 <= min_ctx) return;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const float* x = xa + (size_t)t * DIM;
    float v[3], s = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) { v[k] = x[k * 1024 + tid]; s += v[k]; }
    const float mu = __fdiv_rn(block_sum(s, sh), (float)DIM);
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) { const float d = __fsub_rn(v[k], mu); var += d * d; }
    const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(block_sum(var, sh), (float)DIM), EPS_IDX));
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = k * 1024 + tid;
        const float y = __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v[k], mu), den), qn_w[d]), qn_b[d]);
        qn_out[(size_t)t * DIM + d] = mxfp8_lane(y, 1);
    }
    // weights_proj: 4 heads x 3072 BF16, scaled by 1/sqrt(DSA_NH * IDXD) = 1/sqrt(512)
    constexpr float W_SCALE = 0.04419417382415922f;
    for (int h = 0; h < DSA_NH; h++) {
        const uint16_t* wrow = wp + (size_t)h * DIM;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 3; k++) acc = fmaf(bf2f(wrow[k * 1024 + tid]), v[k], acc);
        const float tot = block_sum(acc, sh);
        if (tid == 0) iw_out[(size_t)t * DSA_NH + h] = __fmul_rn(tot, W_SCALE);
    }
}

// Quantize indexer queries iq[t][h][0..127] to FP8 (group of 128) in-place, gated on pos + t + 1 > min_ctx.
// Grid (DSA_NH, NT), block 32 (one warp per head).
__global__ void __launch_bounds__(32) k_dsa_qfp8(float* __restrict__ iq, int min_ctx, const DParams* dp) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= dp->ntok || dp->pos + t + 1 <= min_ctx) return;
    const int lane = threadIdx.x;
    float* q = iq + ((size_t)t * DSA_NH + h) * IDXD;
    float v[4], a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) { v[j] = q[lane + 32 * j]; a = fmaxf(a, fabsf(v[j])); }
    a = warp_max(a);
    const float s = pow2_up_d(__fdiv_rn(a, 448.f));
    const float inv = s == 0.f ? 0.f : __fdiv_rn(1.f, s);
#pragma unroll
    for (int j = 0; j < 4; j++) q[lane + 32 * j] = __fmul_rn(fp8_rne_d(__fmul_rn(v[j], inv)), s);
}

// Fused multi-token DSA scoring: score[t][p] = sum_{h=0..3} iw[t][h] * relu(dot(iq[t][h], IKc[p])).
// Reads IKc_q/IKc_s ONCE per position for all NT tokens in a verify pass (up to 4x less DRAM bandwidth at 128K!).
// 8 threads per position (dot16_fp8 over 16 dims), 32 positions per block of 256. Grid ceil(max_ctx / 32), block 256.
template <int NT>
__global__ void __launch_bounds__(256) k_dsa_score(const float* __restrict__ iq, const float* __restrict__ iw,
                                                   const uint8_t* __restrict__ IKc_q, const uint8_t* __restrict__ IKc_s,
                                                   float* __restrict__ scores, int ld, int min_ctx, const DParams* dp) {
    const int nt = min(NT, dp->ntok);
    const int n_max = dp->pos + nt;
    if (n_max <= min_ctx) return;
    const int p0 = blockIdx.x * 32;
    if (p0 >= n_max) return;
    __shared__ float sq[NT][DSA_NH][IDXD];
    __shared__ float sw[NT][DSA_NH];
    const int tid = threadIdx.x;
    for (int i = tid; i < NT * DSA_NH * IDXD; i += 256) {
        const int t = i / (DSA_NH * IDXD);
        const int rem = i - t * (DSA_NH * IDXD);
        if (t < nt) sq[t][rem / IDXD][rem % IDXD] = iq[i];
    }
    if (tid < NT * DSA_NH) {
        const int t = tid / DSA_NH;
        if (t < nt) sw[t][tid % DSA_NH] = iw[tid];
    }
    __syncthreads();
    const int p = p0 + (tid >> 3);
    if (p >= n_max) return;
    const int sub = tid & 7;  // 0..7 -> dims [sub*16 .. sub*16+15]
    const uint4 kw = *(const uint4*)(IKc_q + (size_t)p * IDXD + sub * 16);
    const float sk = (sub == 0) ? e8m0f(IKc_s[p]) : 0.f;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= nt) break;
        const int n_t = dp->pos + t + 1;
        if (n_t <= min_ctx || p >= n_t) continue;
        float d[DSA_NH];
#pragma unroll
        for (int h = 0; h < DSA_NH; h++) d[h] = dot16_fp8(kw, &sq[t][h][sub * 16]);
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
#pragma unroll
            for (int h = 0; h < DSA_NH; h++) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
        }
        if (sub == 0) {
            float acc = 0.f;
#pragma unroll
            for (int h = 0; h < DSA_NH; h++) acc = fmaf(sw[t][h], fmaxf(__fmul_rn(d[h], sk), 0.f), acc);
            scores[(size_t)t * ld + p] = acc;
        }
    }
}

// Fast deterministic 3-pass (11/11/10-bit) warp-aggregated radix top-K selector (K = DSA_TOPK = 2048).
// Uses __match_any_sync to eliminate 1024-way shared-memory atomic contention and breaks early on exact boundary hits.
__device__ void dsa_select_topk(const float* scores, int n, int* sel, int* nsel_out) {
    __shared__ unsigned int hist[2048];
    __shared__ unsigned int prefix, prefix_mask, need, done_radix;
    __shared__ int cnt_gt, cnt_eq;
    __shared__ int warp_eq[32], warp_gt[32];
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31;
    if (tid == 0) { prefix = 0; prefix_mask = 0; need = DSA_TOPK; done_radix = 0; }
    __syncthreads();
    constexpr int SHIFTS[3] = {21, 10, 0};
    constexpr unsigned int NB[3] = {2048u, 2048u, 1024u};
    for (int pass = 0; pass < 3; pass++) {
        if (done_radix) break;
        const int shift = SHIFTS[pass];
        const unsigned int nb = NB[pass], bmask = nb - 1u;
        for (unsigned int i = tid; i < nb; i += nt) hist[i] = 0u;
        __syncthreads();
        const unsigned int pm = prefix_mask, px = prefix;
        for (int i0 = 0; i0 < n; i0 += nt) {
            const int i = i0 + tid;
            const bool valid = (i < n);
            const uint32_t k = valid ? dsa_f2key(scores[i]) : 0u;
            const bool match = valid && ((k & pm) == px);
            const unsigned int active = __ballot_sync(0xffffffffu, match);
            if (match) {
                const uint32_t b = (k >> shift) & bmask;
                const unsigned int same = __match_any_sync(active, b);
                if (lane == (__ffs(same) - 1)) atomicAdd(&hist[b], (unsigned int)__popc(same));
            }
        }
        __syncthreads();
        // Parallel 1-warp top-down bucket scan (32 chunks of 64 or 32 buckets)
        if (tid < 32) {
            const int per = (int)(nb >> 5);  // 64 or 32
            const int chunk = 31 - tid;      // chunk 31 = highest buckets first
            unsigned int csum = 0u;
            for (int j = chunk * per + per - 1; j >= chunk * per; --j) csum += hist[j];
            unsigned int incl = csum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                unsigned int prev = __shfl_up_sync(0xffffffffu, incl, o);
                if (tid >= o) incl += prev;
            }
            const unsigned int excl = incl - csum;
            const unsigned int hit_mask = __ballot_sync(0xffffffffu, incl >= need);
            const int win_lane = hit_mask ? (__ffs(hit_mask) - 1) : 31;
            if (tid == win_lane) {
                unsigned int acc = excl;
                int d = chunk * per + per - 1;
                for (; d >= chunk * per; --d) {
                    if (acc + hist[d] >= need) break;
                    acc += hist[d];
                }
                if (d < 0) d = 0;
                const unsigned int rem = need - acc;
                need = rem;
                prefix |= (unsigned int)d << shift;
                prefix_mask |= bmask << shift;
                if (hist[d] == rem) done_radix = 1u;  // exact cutoff: all remaining ties belong in top-K
            }
        }
        __syncthreads();
    }
    if (tid == 0) { cnt_gt = 0; cnt_eq = 0; }
    __syncthreads();
    const uint32_t thr = prefix, pm = prefix_mask;
    for (int i0 = 0; i0 < n; i0 += nt) {
        const int i = i0 + tid;
        const uint32_t k = i < n ? (dsa_f2key(scores[i]) & pm) : 0u;
        const bool gt = i < n && k > thr, eq = i < n && k == thr;
        const unsigned int bal = __ballot_sync(0xffffffffu, eq), balg = __ballot_sync(0xffffffffu, gt);
        if (lane == 0) { warp_eq[tid >> 5] = __popc(bal); warp_gt[tid >> 5] = __popc(balg); }
        __syncthreads();
        if (gt) {
            int before = 0;
            for (int w = 0; w < (tid >> 5); ++w) before += warp_gt[w];
            before += __popc(balg & ((1u << lane) - 1));
            sel[cnt_gt + before] = i;
        }
        if (eq) {
            int before = 0;
            for (int w = 0; w < (tid >> 5); ++w) before += warp_eq[w];
            before += __popc(bal & ((1u << lane) - 1));
            const int r = cnt_eq + before;
            if (r < (int)need) sel[DSA_TOPK - (int)need + r] = i;
        }
        __syncthreads();
        if (tid == 0) {
            int te = 0, tg = 0;
            for (int w = 0; w < 32; ++w) { te += warp_eq[w]; tg += warp_gt[w]; }
            cnt_eq += te; cnt_gt += tg;
        }
        __syncthreads();
    }
    if (tid == 0) *nsel_out = DSA_TOPK;
}

__global__ void __launch_bounds__(1024) k_dsa_topk(const float* __restrict__ scores, int* __restrict__ sel,
                                                   int* __restrict__ nsel, int ld, int min_ctx, const DParams* dp) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int n = dp->pos + t + 1;
    if (n <= min_ctx) {
        if (threadIdx.x == 0) nsel[t] = 0;
        return;
    }
    dsa_select_topk(scores + (size_t)t * ld, n, sel + (size_t)t * DSA_TOPK, nsel + t);
}

// Decode flash-attention over packed FP8 KV cache with fixed DSA_CH=16 chunks!
// When nsel[t] > 0: attends to the 2048 selected indices (1 chunk = 128 indices).
// When nsel[t] == 0: attends densely to [0, n), striding by DSA_CH*ACH if dense_attn=1 & n > 2048.
__global__ void __launch_bounds__(256) k_mqa_attn_fp8(const float* __restrict__ qkv,
                                                      const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
                                                      const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
                                                      const int* __restrict__ sel, const int* __restrict__ nsel,
                                                      float* part_m, float* part_l, float* part_o, const DParams* dp) {
    const int t = blockIdx.y;
    if (t >= dp->ntok) return;
    const int ns = nsel ? nsel[t] : 0;
    const int n_tot = ns > 0 ? ns : (dp->pos + t + 1);
    const int blk = blockIdx.x;
    if (blk * ACH >= n_tot) return;
    const int* sel_t = ns > 0 ? (sel + (size_t)t * DSA_TOPK) : nullptr;

    __shared__ float q[NQH][HD];
    __shared__ float sc[NQH][ACH];
    __shared__ float ms[NQH], ls[NQH], cf[NQH];
    __shared__ int s_idx[ACH];
    __shared__ float s_vs[ACH][2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < NQH * HD; i += 256) q[i / HD][i % HD] = qkv[(size_t)t * QKV + i];
    if (tid < NQH) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[NQH];
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) o[hh] = 0.f;

    const int grp_v = tid >> 7;  // 0 for dims 0..127, 1 for dims 128..255
    for (int c0 = blk * ACH; c0 < n_tot; c0 += DSA_CH * ACH) {
        const int cnt = min(ACH, n_tot - c0);
        if (tid < cnt) {
            const int pp = sel_t ? sel_t[c0 + tid] : (c0 + tid);
            s_idx[tid] = pp;
            s_vs[tid][0] = e8m0f(Vc_s[(size_t)pp * 2]);
            s_vs[tid][1] = e8m0f(Vc_s[(size_t)pp * 2 + 1]);
        }
        __syncthreads();
        // Scores: warp w handles positions c0 + w + 8*i; lane = dims [8*lane .. 8*lane+7]
        const int grp_k = lane >> 4;  // 0 for lanes 0..15 (dims 0..127), 1 for lanes 16..31 (dims 128..255)
        for (int ii = warp; ii < cnt; ii += 8) {
            const int pp = s_idx[ii];
            const uint2 kw = *(const uint2*)(Kc_q + (size_t)pp * HD + lane * 8);
            const float sk = e8m0f(Kc_s[(size_t)pp * 2 + grp_k]);
            float kf[8];
            fp8x4(kw.x, kf);
            fp8x4(kw.y, kf + 4);
#pragma unroll
            for (int j = 0; j < 8; j++) kf[j] *= sk;
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) {
                const float* qq = &q[hh][lane * 8];
                float s = kf[0]*qq[0] + kf[1]*qq[1] + kf[2]*qq[2] + kf[3]*qq[3]
                        + kf[4]*qq[4] + kf[5]*qq[5] + kf[6]*qq[6] + kf[7]*qq[7];
                s = warp_sum(s);
                if (lane == 0) sc[hh][ii] = __fmul_rn(s, 0.0625f);
            }
        }
        __syncthreads();
        // Online softmax across this chunk (warp w handles heads w, w + 8)
        for (int hh = warp; hh < NQH; hh += 8) {
            float mb = -INFINITY;
            for (int i = lane; i < cnt; i += 32) mb = fmaxf(mb, sc[hh][i]);
            mb = warp_max(mb);
            const float mo = ms[hh];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int i = lane; i < cnt; i += 32) { const float e = expf(sc[hh][i] - mn); sc[hh][i] = e; lb += e; }
            lb = warp_sum(lb);
            if (lane == 0) { ms[hh] = mn; ls[hh] = fmaf(ls[hh], corr, lb); cf[hh] = corr; }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < NQH; hh++) o[hh] *= cf[hh];
        for (int ii = 0; ii < cnt; ii++) {
            const int pp = s_idx[ii];
            const uint8_t by = Vc_q[(size_t)pp * HD + tid];
            const uint32_t em = by & 0x7Fu;
            float fv = em < 8u ? (float)em * (1.f / 512.f) : __uint_as_float((em + (120u << 3)) << 20);
            if (by & 0x80u) fv = -fv;
            const float v = __fmul_rn(fv, s_vs[ii][grp_v]);
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) o[hh] = fmaf(sc[hh][ii], v, o[hh]);
        }
        __syncthreads();
    }
    if (tid < NQH) {
        const size_t pi = ((size_t)t * DSA_CH + blk) * NQH + tid;
        part_m[pi] = ms[tid];
        part_l[pi] = ls[tid];
    }
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) part_o[(((size_t)t * DSA_CH + blk) * NQH + hh) * HD + tid] = o[hh];
}

// Same fixed DSA_CH=16 decode attention for MTP's BF16 KV cache.
__global__ void __launch_bounds__(256) k_mqa_attn_bf16(const float* __restrict__ qkv,
                                                       const uint16_t* __restrict__ Kc_bf, const uint16_t* __restrict__ Vc_bf,
                                                       const int* __restrict__ sel, const int* __restrict__ nsel,
                                                       float* part_m, float* part_l, float* part_o, const DParams* dp) {
    const int t = blockIdx.y;
    if (t >= dp->ntok) return;
    const int ns = nsel ? nsel[t] : 0;
    const int n_tot = ns > 0 ? ns : (dp->pos + t + 1);
    const int blk = blockIdx.x;
    if (blk * ACH >= n_tot) return;
    const int* sel_t = ns > 0 ? (sel + (size_t)t * DSA_TOPK) : nullptr;

    __shared__ float q[NQH][HD];
    __shared__ float sc[NQH][ACH];
    __shared__ float ms[NQH], ls[NQH], cf[NQH];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < NQH * HD; i += 256) q[i / HD][i % HD] = qkv[(size_t)t * QKV + i];
    if (tid < NQH) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[NQH];
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) o[hh] = 0.f;

    for (int c0 = blk * ACH; c0 < n_tot; c0 += DSA_CH * ACH) {
        const int cnt = min(ACH, n_tot - c0);
        for (int ii = warp; ii < cnt; ii += 8) {
            const int pp = sel_t ? sel_t[c0 + ii] : (c0 + ii);
            const uint4 kw = *(const uint4*)(Kc_bf + (size_t)pp * HD + lane * 8);
            const float k0 = bf2f(kw.x & 0xFFFFu), k1 = bf2f(kw.x >> 16);
            const float k2 = bf2f(kw.y & 0xFFFFu), k3 = bf2f(kw.y >> 16);
            const float k4 = bf2f(kw.z & 0xFFFFu), k5 = bf2f(kw.z >> 16);
            const float k6 = bf2f(kw.w & 0xFFFFu), k7 = bf2f(kw.w >> 16);
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) {
                const float* qq = &q[hh][lane * 8];
                float s = k0*qq[0] + k1*qq[1] + k2*qq[2] + k3*qq[3] + k4*qq[4] + k5*qq[5] + k6*qq[6] + k7*qq[7];
                s = warp_sum(s);
                if (lane == 0) sc[hh][ii] = __fmul_rn(s, 0.0625f);
            }
        }
        __syncthreads();
        for (int hh = warp; hh < NQH; hh += 8) {
            float mb = -INFINITY;
            for (int i = lane; i < cnt; i += 32) mb = fmaxf(mb, sc[hh][i]);
            mb = warp_max(mb);
            const float mo = ms[hh];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int i = lane; i < cnt; i += 32) { const float e = expf(sc[hh][i] - mn); sc[hh][i] = e; lb += e; }
            lb = warp_sum(lb);
            if (lane == 0) { ms[hh] = mn; ls[hh] = fmaf(ls[hh], corr, lb); cf[hh] = corr; }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < NQH; hh++) o[hh] *= cf[hh];
        for (int ii = 0; ii < cnt; ii++) {
            const int pp = sel_t ? sel_t[c0 + ii] : (c0 + ii);
            const float v = bf2f(Vc_bf[(size_t)pp * HD + tid]);
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) o[hh] = fmaf(sc[hh][ii], v, o[hh]);
        }
        __syncthreads();
    }
    if (tid < NQH) {
        const size_t pi = ((size_t)t * DSA_CH + blk) * NQH + tid;
        part_m[pi] = ms[tid];
        part_l[pi] = ls[tid];
    }
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) part_o[(((size_t)t * DSA_CH + blk) * NQH + hh) * HD + tid] = o[hh];
}

// ---------------------------------------------------------------- MoE routing
// logits [NT][1280]: router logits (512) | latent (768). One block of 512 threads.
// Writes the route (ids ascending + weights) and the MXFP8 latent to dev buffers and, if slot != null, to the slot
// (then releases seq_in = step + 1).
__global__ void __launch_bounds__(512) k_route(const float* __restrict__ lg, const float* __restrict__ bias, float rscale,
                                               int* ids_out, float* w_out, float* latq, XSlot* slot, int ncpu, int quant,
                                               const DParams* dp) {
    __shared__ float key[NEXP], score[NEXP];
    __shared__ int sel[TOPK];
    __shared__ float rk[16];
    __shared__ int ri[16];
    __shared__ int xok;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nt = dp->ntok;
    for (int t = blockIdx.x; t < nt; t += gridDim.x) {  // decode: one block; prompt: tokens across blocks (slot == null)
        const float* l = lg + (size_t)t * 1280;
        const float s = sigmoidf_(l[tid]);
        score[tid] = s;
        key[tid] = __fadd_rn(s, bias[tid]);
        __syncthreads();
        for (int k = 0; k < TOPK; k++) {  // arg-max with ties -> lowest index (stable argsort of -key)
            float bk = key[tid];
            int bi = tid;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
            }
            if (lane == 0) { rk[warp] = bk; ri[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                bk = lane < 16 ? rk[lane] : -INFINITY;
                bi = lane < 16 ? ri[lane] : 1 << 30;
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
                }
                if (lane == 0) { sel[k] = bi; key[bi] = -INFINITY; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            // weights: scores / sum (in the selection order, as the reference sums) * rscale; then sort by id
            float sum = 0.f;
            for (int k = 0; k < TOPK; k++) sum = __fadd_rn(sum, score[sel[k]]);
            int id[TOPK];
            float w[TOPK];
            for (int k = 0; k < TOPK; k++) { id[k] = sel[k]; w[k] = __fmul_rn(__fdiv_rn(score[sel[k]], sum), rscale); }
            for (int a = 1; a < TOPK; a++)
                for (int b = a; b > 0 && id[b - 1] > id[b]; b--) {
                    int ti = id[b]; id[b] = id[b - 1]; id[b - 1] = ti;
                    float tw = w[b]; w[b] = w[b - 1]; w[b - 1] = tw;
                }
            for (int k = 0; k < TOPK; k++) {
                ids_out[t * TOPK + k] = id[k];
                w_out[t * TOPK + k] = w[k];
                if (slot) { slot->ids[t][k] = id[k]; slot->w[t][k] = w[k]; }
            }
        }
        {  // latent -> MXFP8: values [0, 512) by all warps, [512, 768) by warps 0-7 (each warp = one block of 32)
            const float v0 = l[512 + tid];
            const float q0 = mxfp8_lane(v0, quant);
            latq[t * LAT + tid] = q0;
            if (slot) slot->x[t][tid] = q0;
            if (tid == 0) xok = quant;
            __syncthreads();
            if (slot && quant) xq_lane(q0, warp, &slot->xq[t], &xok);
            if (tid < 256) {
                const float v1 = l[512 + 512 + tid];
                const float q1 = mxfp8_lane(v1, quant);
                latq[t * LAT + 512 + tid] = q1;
                if (slot) slot->x[t][512 + tid] = q1;
                if (slot && quant) xq_lane(q1, 16 + warp, &slot->xq[t], &xok);
            }
        }
        __syncthreads();
        if (slot && tid == 0) slot->xq_ok[t] = xok;
    }
    if (slot) {
        if (tid == 0) {
            slot->ntok = nt;
            for (int t = 0; t < nt; t++) slot->cpumask[t] = (1u << ncpu) - 1u;  // positions [0, ncpu) to the CPU
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) st_release_sys(&slot->seq_in, dp->step + 1);
    }
}

// ---------------------------------------------------------------- routed experts on a GPU
// up: grid (TOPK * nt pairs, 128 row blocks), block 256 = 8 warps x 4 rows; lane < 24 handles one 32-input block
// E2M1 values; read from a shared copy (constant memory serializes lanes reading different entries)
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// expert positions [i0, i0 + ni) of each token; grid.x = MAXT * ni; row blocks blockIdx.y, += gridDim.y (fewer blocks
// with more loads each for zero-copy reads from host memory)
// 32 up rows (row block rb) of one expert: 8 warps x 4 rows, lane < 24 = one 32-input block; x in shared memory (block
// b at b * 33). Returns with ys[32] filled (after a __syncthreads).
__device__ __forceinline__ void up_rows32(const uint8_t* __restrict__ ex, const float* x, const float* lut, int rb, float* ys) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = rb * 32 + warp * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (lane < 24) {
        uint4 w[4];
        uint8_t s[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            w[r] = ld_stream(ex + (size_t)(row0 + r) * (LAT / 2) + lane * 16);
            s[r] = ex[EX_W1 + ((size_t)(row0 >> 2) * (LAT / 32) + lane) * 4 + r];  // s1 grouped by 4 rows
        }
        const float* xb = x + lane * 33;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const uint32_t ws[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
            float a = 0.f;
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint32_t by = (ws[q] >> (8 * b)) & 0xFF;
                    const int j = q * 4 + b;  // byte j -> elements 2j (low), 2j+1 (high)
                    a = fmaf(lut[by & 15], xb[2 * j], a);
                    a = fmaf(lut[by >> 4], xb[2 * j + 1], a);
                }
            acc[r] = __fmul_rn(a, e8m0f(s[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) ys[warp * 4 + r] = v;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256) k_exp_up(const uint8_t* __restrict__ experts, const int* __restrict__ ids,
                                                const float* __restrict__ latq, float* hq, int quant, const DParams* dp,
                                                int i0, int ni) {
    const int t = blockIdx.x / ni;
    const int pair = t * TOPK + i0 + blockIdx.x % ni;
    if (t >= dp->ntok) return;
    __shared__ float x[LAT / 32 * 33];  // block b at b * 33 (no bank conflicts between lanes = blocks)
    __shared__ float ys[32];
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    for (int i = threadIdx.x; i < LAT; i += 256) x[(i >> 5) * 33 + (i & 31)] = latq[t * LAT + i];
    __syncthreads();
    const uint8_t* ex = experts + (size_t)ids[pair] * EX_BYTES;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rb = blockIdx.y; rb < HID / 32; rb += gridDim.y) {
        up_rows32(ex, x, lut, rb, ys);
        if (warp == 0) hq[(size_t)pair * HID + rb * 32 + lane] = mxfp8_lane(clamped_relu2(ys[lane]), quant);
        __syncthreads();
    }
}

// hot experts: the up part of the experts this GPU holds (pool slot hot[e] >= 0; EX_UP bytes each), for every pick of
// the step; writes the activations (after clamped squared ReLU and MXFP8) and a nonzero mask per 32 rows into the
// exchange slot for the CPU's down projection. Lean 3 KB smem / 4-acc kernel saturates all SMs and hits L2 on shared
// experts; warp-level mask skips all-zero 128B PCIe writes while keeping full cache-line write-combining.
// grid (NT * TOPK picks, HID / 32 row blocks), block 256.
__global__ void __launch_bounds__(256) k_hot_up(const uint8_t* __restrict__ pool, const int* __restrict__ hot,
                                                const int* __restrict__ ids, const float* __restrict__ latq, XSlot* slot,
                                                int quant, const DParams* dp) {
    const int pair = blockIdx.x, t = pair / TOPK, i = pair % TOPK;
    if (t >= dp->ntok) return;
    const int sl = hot[ids[pair]];
    if (sl < 0) return;
    __shared__ float x[LAT / 32 * 33];
    __shared__ float ys[32];
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    for (int k = threadIdx.x; k < LAT; k += 256) x[(k >> 5) * 33 + (k & 31)] = latq[t * LAT + k];
    __syncthreads();
    const int rb = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    up_rows32(pool + (size_t)sl * EX_UP, x, lut, rb, ys);
    if (warp == 0) {
        const float h = mxfp8_lane(clamped_relu2(ys[lane]), quant);
        const unsigned m = __ballot_sync(0xffffffffu, h != 0.f);
        if (m) slot->hq[t][i][rb * 32 + lane] = h;  // coalesced 128B PCIe write; skips all-zero blocks completely
        if (lane == 0) slot->hmask[t][i][rb] = m;
    }
}
// after k_hot_up: the activations are in host memory; tell the CPU (seq_hq[which] = step + 1)
__global__ void k_hq_signal(XSlot* slot, const DParams* dp, int which) {
    __threadfence_system();
    st_release_sys(&slot->seq_hq[which].v, dp->step + 1);
}

// down (sparse, w2 by column): grid (pairs, NG2 groups of 8 column blocks), block 96 = 8 outputs per thread
constexpr int NG2 = 16;
__global__ void __launch_bounds__(96) k_exp_down(const uint8_t* __restrict__ experts, const int* __restrict__ ids,
                                                 const float* __restrict__ hq, float* part, const DParams* dp, int i0, int ni) {
    const int t = blockIdx.x / ni;
    const int pair = t * TOPK + i0 + blockIdx.x % ni;
    if (t >= dp->ntok) return;
    const int g = blockIdx.y;
    const uint8_t* ex = experts + (size_t)ids[pair] * EX_BYTES;
    const uint8_t* w2 = ex + EX_W1 + EX_S1;
    const uint8_t* s2 = w2 + EX_W2;
    const float* h = hq + (size_t)pair * HID;
    const int tid = threadIdx.x;
    __shared__ float hs[256];
    __shared__ unsigned msk[8];
    __shared__ float lut[16];
    if (tid < 16) lut[tid] = c_e2m1[tid];
    for (int i = tid; i < 256; i += 96) hs[i] = h[g * 256 + i];
    __syncthreads();
    if (tid < 32) {
        for (int b = 0; b < 8; b++) {
            const unsigned m = __ballot_sync(0xffffffffu, hs[b * 32 + tid] != 0.f);
            if (tid == 0) msk[b] = m;
        }
    }
    __syncthreads();
    float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < 8; b++) {
        unsigned m = msk[b];
        if (!m) continue;
        const int blk = g * 8 + b;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        while (m) {
            int kk[4], n = 0;
            while (m && n < 4) { kk[n++] = __ffs(m) - 1; m &= m - 1; }
            uint32_t wv[4];
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (u < n) wv[u] = *(const uint32_t*)(w2 + (size_t)(blk * 32 + kk[u]) * (LAT / 2) + tid * 4);
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (u < n) {
                    const float hv = hs[b * 32 + kk[u]];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const uint32_t by = (wv[u] >> (8 * q)) & 0xFF;
                        acc[2 * q] = fmaf(lut[by & 15], hv, acc[2 * q]);
                        acc[2 * q + 1] = fmaf(lut[by >> 4], hv, acc[2 * q + 1]);
                    }
                }
        }
        const uint2 sv = *(const uint2*)(s2 + (size_t)blk * LAT + tid * 8);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint32_t sb = ((q < 4 ? sv.x : sv.y) >> (8 * (q & 3))) & 0xFF;
            out[q] = fmaf(acc[q], e8m0f(sb), out[q]);
        }
    }
    float* pp = part + ((size_t)pair * NG2 + g) * LAT + tid * 8;
    *(float4*)pp = make_float4(out[0], out[1], out[2], out[3]);
    *(float4*)(pp + 4) = make_float4(out[4], out[5], out[6], out[7]);
}
// out[t][o] = sum_i w_i * sum_g part (fixed order); optionally posts to a slot (worker GPU)
__global__ void __launch_bounds__(768) k_exp_reduce(const float* __restrict__ part, const float* __restrict__ w, float* routed,
                                                    XSlot* slot, const DParams* dp) {
    const int nt = dp->ntok;
    for (int t = 0; t < nt; t++) {
        const int o = threadIdx.x;
        float acc = 0.f;
        for (int i = 0; i < TOPK; i++) {
            const float* p = part + ((size_t)(t * TOPK + i) * NG2) * LAT + o;
            float z = p[0];
            for (int g = 1; g < NG2; g++) z = __fadd_rn(z, p[(size_t)g * LAT]);
            acc = __fadd_rn(acc, __fmul_rn(w[t * TOPK + i], z));
        }
        if (slot) slot->out[t][o] = acc;
        else routed[(size_t)t * LAT + o] = acc;
    }
    if (slot) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            slot->t_out = gtimer();
            st_release_sys(&slot->seq_out, dp->step + 1);
        }
    }
}

// routed[t] = (CPU's weighted sum of experts [0, i0), from the slot) + w_i z_i for i in [i0, TOPK), in order
__global__ void __launch_bounds__(768) k_exp_combine(const float* __restrict__ part, const float* __restrict__ w, float* routed,
                                                     XSlot* slot, int i0, const DParams* dp, unsigned long long* wait_ns) {
    if (threadIdx.x == 0) {
        const unsigned want = dp->step + 1;
        const unsigned long long t0 = gtimer();
        while (ld_acquire_sys(&slot->seq_out) != want)
            if (gtimer() - t0 > 3000000000ull) { ((DParams*)dp)->pad = 1; break; }
        if (wait_ns) *wait_ns += gtimer() - t0;
    }
    __syncthreads();
    volatile XSlot* s = slot;
    const int nt = dp->ntok, o = threadIdx.x;
    for (int t = 0; t < nt; t++) {
        const unsigned m = s->cpumask[t];
        float z[TOPK];
#pragma unroll
        for (int i = 0; i < TOPK; i++)  // the CPU's experts from the slot (all loads first: host memory latency)
            if ((m >> i) & 1) z[i] = s->z[t][i][o];
#pragma unroll
        for (int i = 0; i < TOPK; i++)
            if (!((m >> i) & 1)) {
                const float* p = part + ((size_t)(t * TOPK + i) * NG2) * LAT + o;
                float a = p[0];
                for (int g = 1; g < NG2; g++) a = __fadd_rn(a, p[(size_t)g * LAT]);
                z[i] = a;
            }
        float acc = 0.f;  // one weighted sum in expert order, wherever each expert ran
#pragma unroll
        for (int i = 0; i < TOPK; i++) acc = __fadd_rn(acc, __fmul_rn(w[t * TOPK + i], z[i]));
        routed[(size_t)t * LAT + o] = acc;
    }
}

// zero-copy staging: the up part (w1, s1) of experts [i0, i0 + ni) of each token, from pinned RAM into VRAM slot
// t * ni + (i - i0) (stride EX_BYTES). Pure loads, 4 x 16 B in flight per thread: ~45 GB/s with 6-8 blocks of 256 in all.
__global__ void __launch_bounds__(256) k_zc_stage(const uint8_t* __restrict__ host, const int* __restrict__ ids, uint8_t* stage,
                                                  const DParams* dp, int i0, int ni) {
    const int t = blockIdx.x / ni;
    if (t >= dp->ntok) return;
    const int l = blockIdx.x % ni;
    const uint4* src = (const uint4*)(host + (size_t)ids[t * TOPK + i0 + l] * EX_BYTES);
    uint4* dst = (uint4*)(stage + (size_t)(t * ni + l) * EX_BYTES);
    constexpr int N16 = (EX_W1 + EX_S1) / 16;
    const int T = gridDim.y * blockDim.x;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < N16; i += 4 * T) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) v[u] = i + u * T < N16 ? src[i + u * T] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; u++) if (i + u * T < N16) dst[i + u * T] = v[u];
    }
}

__global__ void k_stamp(unsigned long long* p) { *(volatile unsigned long long*)p = gtimer(); }

// worker GPU: wait for the slot's request, copy it in
__global__ void k_slot_in(XSlot* slot, int* ids, float* w, float* latq, DParams* dp_local, const DParams* dp) {
    __shared__ int nt;
    if (threadIdx.x == 0) {
        const unsigned want = dp->step + 1;
        const unsigned long long t0 = gtimer();
        while (ld_acquire_sys(&slot->seq_in) != want)
            if (gtimer() - t0 > 3000000000ull) { dp_local->pad = 1; break; }  // 3 s: the main GPU is gone
        slot->t_in = gtimer();
        nt = ((volatile XSlot*)slot)->ntok;
        dp_local->ntok = nt;
        dp_local->step = dp->step;
    }
    __syncthreads();
    volatile XSlot* s = slot;
    for (int i = threadIdx.x; i < nt * TOPK; i += blockDim.x) { ids[i] = s->ids[i / TOPK][i % TOPK]; w[i] = s->w[i / TOPK][i % TOPK]; }
    for (int i = threadIdx.x; i < nt * LAT; i += blockDim.x) latq[i] = s->x[i / LAT][i % LAT];
}
// main GPU: wait for a worker's reply, copy it in
__global__ void k_slot_wait(XSlot* slot, float* routed, const DParams* dp, unsigned long long* wait_ns) {
    if (threadIdx.x == 0) {
        const unsigned want = dp->step + 1;
        const unsigned long long t0 = gtimer();
        while (ld_acquire_sys(&slot->seq_out) != want)
            if (gtimer() - t0 > 3000000000ull) { ((DParams*)dp)->pad = 1; break; }  // 3 s: the worker failed
        if (wait_ns) *wait_ns += gtimer() - t0;
    }
    __syncthreads();
    volatile XSlot* s = slot;
    const int nt = dp->ntok;
    for (int i = threadIdx.x; i < nt * LAT; i += blockDim.x) routed[i] = s->out[i / LAT][i % LAT];
}

// ---------------------------------------------------------------- output
// ---------------------------------------------------------------- MTP (draft) layer
// row t: [norm_e(embed(next token)), norm_h(h_t)] -> MXFP8 input of mtp_linear. The next token is dp->nxt[t] or, when
// that is -1, this step's argmax of row t (decode). When amax == nullptr (chained MTP pass), h row is dp->flags.
__global__ void __launch_bounds__(1024) k_mtp_in(const uint16_t* __restrict__ emb, const int* __restrict__ amax,
                                                 const float* __restrict__ hfin, const float* __restrict__ ne,
                                                 const float* __restrict__ nh, float* xq, int quant, const DParams* dp) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const int tok = dp->nxt[t] >= 0 ? dp->nxt[t] : amax[t];
    const int hrow = amax ? t : dp->flags;
    const uint16_t* row = emb + (size_t)tok * DIM;
    float e[3], h[3], se = 0.f, shh = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = threadIdx.x + k * 1024;
        e[k] = bf2f(row[d]);
        h[k] = hfin[(size_t)hrow * DIM + d];
        se += e[k] * e[k];
        shh += h[k] * h[k];
    }
    se = block_sum(se, sh);
    __syncthreads();
    shh = block_sum(shh, sh);
    const float de = __fsqrt_rn(__fadd_rn(__fdiv_rn(se, (float)DIM), EPS)), dh = __fsqrt_rn(__fadd_rn(__fdiv_rn(shh, (float)DIM), EPS));
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = threadIdx.x + k * 1024;
        xq[(size_t)t * 2 * DIM + d] = mxfp8_lane(__fmul_rn(__fdiv_rn(e[k], de), ne[d]), quant);
        xq[(size_t)t * 2 * DIM + DIM + d] = mxfp8_lane(__fmul_rn(__fdiv_rn(h[k], dh), nh[d]), quant);
    }
}

// out = RMSNorm(a [+ b] [+ c]) * w (and its MXFP8 copy when outq); optional sum written to sum_out. One block of 1024 per row.
__global__ void __launch_bounds__(1024) k_rmsq(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c, float* sum_out,
                                               const float* __restrict__ w, float* out, float* outq, int quant,
                                               const DParams* dp) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    float v[3], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const size_t i = (size_t)t * DIM + threadIdx.x + k * 1024;
        v[k] = b ? __fadd_rn(a[i], b[i]) : a[i];
        if (c) v[k] = __fadd_rn(v[k], c[i]);
        if (sum_out) sum_out[i] = v[k];
        ss += v[k] * v[k];
    }
    ss = block_sum(ss, sh);
    const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)DIM), EPS));
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = threadIdx.x + k * 1024;
        const float y = __fmul_rn(__fdiv_rn(v[k], den), w[d]);
        out[(size_t)t * DIM + d] = y;
        if (outq) outq[(size_t)t * DIM + d] = mxfp8_lane(y, quant);
    }
}

__global__ void k_gather_rows(const uint16_t* __restrict__ src, const int* __restrict__ ids, int n, uint16_t* dst) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const uint4* s = (const uint4*)(src + (size_t)ids[r] * DIM);
    uint4* d = (uint4*)(dst + (size_t)r * DIM);
    for (int i = threadIdx.x; i < DIM / 8; i += blockDim.x) d[i] = s[i];
}

__global__ void k_argmax(const float* __restrict__ logits, int n, int* out, const DParams* dp, float* prob_out = nullptr) {
    const int t = blockIdx.x;
    if (t >= dp->ntok) return;
    const float* l = logits + (size_t)t * n;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (l[i] > bv) { bv = l[i]; bi = i; }
    __shared__ float sv[32], max_s;
    __shared__ int si[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = lane < (int)(blockDim.x >> 5) ? sv[lane] : -INFINITY;
        bi = lane < (int)(blockDim.x >> 5) ? si[lane] : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out[t] = bi; max_s = bv; }
    }
    if (prob_out) {
        __syncthreads();
        const float mv = max_s;
        float se = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) se += __expf(l[i] - mv);
        se = block_sum(se, sv);
        if (threadIdx.x == 0) prob_out[t] = __fdiv_rn(1.f, se);
    }
}

}  // namespace m5
