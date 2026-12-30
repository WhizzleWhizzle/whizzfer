// Whizzfer mg2: High-throughput EXL3 (MUL1 trellis, 2.0..8.0 bpw) CUDA kernels.
// Breakthroughs:
//   - Zero-__syncthreads(), 32-col-per-warp (2 N-tiles/warp) coalesced register-prefetched FP16 m16n8k16
//     verify/decode GEMM for M in {1, 2, 8, 16, 24, 32} -> 2x X reuse, 100% independent warps, 0 spill!
//   - 3-stage cp.async.cg 8-warp INT8 m16n8k32 Wide Prefill (128 cols x 128 tok/CTA, 128 tok/weight read!)
//   - INT8 m16n8k32 DFlash-2 batched GEMM (M=16)
//   - Warp-level Hadamard-128 & pre-permuted MMA activation layouts
//
// Attribution: EXL3 trellis format, MUL1 codebook constant (0x83DCD12D), 16x16 tensor-core
// tile permutation, and Hadamard-128 rotation follow turboderp-org/exllamav3 (MIT).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mg2 {

constexpr uint32_t MUL1_MULT  = 0x83DCD12Du;
constexpr float    MUL1_S8_SC = 0.027069091796875f;  // 4.0f * fp16(0x1EEE)
constexpr int      MAX_SPLIT  = 8;
constexpr int      QSEG_WIDE  = 512;                 // INT8 activation quant segment for wide prefill (16 K-pairs)
constexpr int      WIDE_M     = 256;                 // prefill chunk size
constexpr int      WIDE_TOK   = 128;                 // 128 tokens per CTA per weight read (Q=16 int32 tiles -> ~96 regs, 2 CTAs/SM!)
constexpr int      WIDE_PP    = 2;                   // 2 K-pairs (64 K-elements = 4 trellis tiles) per cp.async stage

struct Exl3Mat {
    const uint32_t* trellis = nullptr;  // [K/16, N/16, tile_u32], 16-byte aligned!
    const half*     suh     = nullptr;  // [K]
    const half*     svh     = nullptr;  // [N]
    int             w16     = 64;       // 16 * bpw: {32,40,48,56,64,72,80,96,112,128}
    int             K       = 0;
    int             N       = 0;
};

// ---- Low-level PTX primitives

__device__ __forceinline__ float bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::evict_first.b32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ldg_ef_u2(const uint32_t* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::evict_first.v2.b32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ldg_ef_u4(const uint32_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int BIT>
__device__ __forceinline__ uint32_t bfe16_c(uint32_t src) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(src), "n"(BIT));
    return r;
}

__device__ __forceinline__ void cpa16_cg(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes  = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cpa16_cg_u(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cpa16_ca(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes  = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cpa_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cpa_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void mma_f16_16816(float& d0, float& d1, float& d2, float& d3,
                                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 2x-rate FP16-accum Tensor Core MMA on GeForce SM 8.6 / 8.9 / 12.0 (352 TFLOPS on RTX 5070 Ti!)
__device__ __forceinline__ void mma_f16_16816_f16(uint32_t& d0, uint32_t& d1,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_16832(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- Warp-level normalized Walsh-Hadamard transform of length 128 (4 floats/lane, scale 1/sqrt(128))
__device__ __forceinline__ void hadamard128_warp(float (&v)[4]) {
    {
        float a = v[0] + v[1], b = v[0] - v[1];
        float c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    }
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const float sgn = (lane & off) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], off);
            v[i] = fmaf(sgn, v[i], o);
        }
    }
    constexpr float inv_s = 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_s;
}

// ---- Pre-permuted MMA activation layouts (every 32-element chunk = 2 K-tiles!)
__device__ __forceinline__ void store_xrot_f16(half* row, int k, const float (&v)[4]) {
    uint32_t* chunk = reinterpret_cast<uint32_t*>(row + (k & ~31));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p     = ((k & 31) >> 1) + i;
        const int tile  = p >> 3;
        const int half8 = (p >> 2) & 1;
        const int tid4  = p & 3;
        const half2 h   = __floats2half2_rn(v[i * 2], v[i * 2 + 1]);
        chunk[tid4 * 4 + tile * 2 + half8] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ void store_xrot_s8_warp(int8_t* row, int k_base, const float (&v)[4], float inv_scale) {
    auto q8 = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv_scale);
        q = max(-127, min(127, q));
        return (uint32_t)(q & 0xFF);
    };
    const uint32_t b01 = q8(v[0]) | (q8(v[1]) << 8);
    const uint32_t b23 = q8(v[2]) | (q8(v[3]) << 8);
    const uint32_t o01 = __shfl_xor_sync(0xffffffffu, b01, 2);
    const uint32_t o23 = __shfl_xor_sync(0xffffffffu, b23, 2);

    const int lane   = threadIdx.x & 31;
    const int chunk  = lane >> 3;
    const int in_chk = lane & 7;
    const int tile   = in_chk >> 2;
    const int sub    = in_chk & 3;
    if (sub < 2) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(row + k_base + chunk * 32);
        dst[(sub * 2 + 0) * 2 + tile] = b01 | (o01 << 16);
        dst[(sub * 2 + 1) * 2 + tile] = b23 | (o23 << 16);
    }
}

// ---- MUL1 codebook decodes

__device__ __forceinline__ uint32_t mul1_f16x2(uint32_t s0, uint32_t s1) {
    const uint32_t h0 = dp4a_u32(s0 * MUL1_MULT, 0x01010101u, 0x6400u);
    const uint32_t h1 = dp4a_u32(s1 * MUL1_MULT, 0x01010101u, 0x6400u);
    const uint32_t pk = (h0 & 0xFFFFu) | (h1 << 16);
    const half2 x     = *reinterpret_cast<const half2*>(&pk);
    constexpr uint32_t k_inv_u  = 0x1EEE1EEEu;
    constexpr uint32_t k_bias_u = 0xC931C931u;
    const half2 r = __hfma2(x, *reinterpret_cast<const half2*>(&k_inv_u), *reinterpret_cast<const half2*>(&k_bias_u));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Direct-window bit extractor for EXL3 bit-width K_BITS + HALF*0.5.
template <int K_BITS, bool HALF>
struct TileWin {
    static constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    static constexpr int K2       = 2 * K_BITS + (HALF ? 1 : 0);
    static constexpr int span     = 16 + (7 * K2 + 1) / 2;
    static constexpr int step     = (4 * K2) % 32;
    static constexpr int align    = (step == 0) ? 32 : (step & -step);
    static constexpr int s_max    = 32 - align;
    static constexpr int NW       = (span + s_max + 31) / 32;

    int at[NW];
    int s;

    __device__ __forceinline__ explicit TileWin(int lane) {
        const int e  = (lane + 1) * 4 * K2;
        const int hi = (e - 1) >> 5;
        s = (-e) & 31;
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = hi - i;
            at[i] = (idx < 0) ? (idx + tile_u32) : idx;
        }
    }

    template <int J>
    __device__ __forceinline__ static uint32_t state(const uint32_t (&n)[3]) {
        constexpr int p = ((7 - J) * K2 + 1) / 2;
        constexpr int w = p >> 5;
        constexpr int b = p & 31;
        if constexpr (b == 0)       return n[w] & 0xFFFFu;
        else if constexpr (b == 16) return n[w] >> 16;
        else if constexpr (b < 16)  return bfe16_c<b>(n[w]);
        else                        return __funnelshift_r(n[w], n[w + 1], b) & 0xFFFFu;
    }

    __device__ __forceinline__ void norm(const uint32_t (&w)[NW], uint32_t (&n)[3]) const {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            if constexpr (s_max == 0) {
                n[i] = (i < NW) ? w[i < NW ? i : NW - 1] : 0u;
            } else {
                const uint32_t lo = (i < NW) ? w[i < NW ? i : NW - 1] : 0u;
                const uint32_t hi = (i + 1 < NW) ? w[(i + 1) < NW ? (i + 1) : NW - 1] : 0u;
                n[i] = (i < NW) ? __funnelshift_r(lo, hi, s) : 0u;
            }
        }
    }

    __device__ __forceinline__ void decode_f16(const uint32_t (&w)[NW],
                                               uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        uint32_t n[3];
        norm(w, n);
        a0 = mul1_f16x2(state<0>(n), state<1>(n));
        a2 = mul1_f16x2(state<2>(n), state<3>(n));
        a1 = mul1_f16x2(state<4>(n), state<5>(n));
        a3 = mul1_f16x2(state<6>(n), state<7>(n));
    }

    __device__ __forceinline__ void decode_s8(const uint32_t (&w)[NW], uint32_t& lo, uint32_t& hi) const {
        uint32_t n[3];
        norm(w, n);
        auto q = [](uint32_t st) -> uint32_t {
            return dp4a_u32(st * MUL1_MULT, 0x40404040u, 0x8100u);
        };
        auto pk4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> uint32_t {
            return __byte_perm(__byte_perm(a, b, 0x0051), __byte_perm(c, d, 0x0051), 0x5410);
        };
        lo = pk4(q(state<0>(n)), q(state<1>(n)), q(state<2>(n)), q(state<3>(n)));
        hi = pk4(q(state<4>(n)), q(state<5>(n)), q(state<6>(n)), q(state<7>(n)));
    }
};

// ============================================================================
// 1. Zero-__syncthreads() 32-col-per-warp (2 N-tiles/warp) EXL3 Verify/Decode GEMM
//    - Each warp owns 2 adjacent 16-column N-tiles (32 output cols) -> 2x X reuse!
//    - ONE coalesced load per lane (u32 for <=4bpw, u2 for >4bpw) prefetched a full K-pair ahead in registers!
//    - Parked in 1 KB per-warp SMEM (__syncwarp() ONLY, ZERO __syncthreads() across warps!)
//    - Supports M in {1, 2, 8, 16, 24, 32} (FP16) and M=16 (INT8 for DFlash-2)!
// ============================================================================

struct Exl3Job {
    const uint32_t* trellis;
    const void*     xrot;       // half* (FP16) or int8_t* (INT8)
    const float*    xsc;        // nullptr (FP16) or [split * M] float* (INT8)
    float*          out;        // [split, M, N] float32 partials
    int             K;
    int             N;
    int             w16;
    int             split;
    int             warp_base;  // 1 warp = 32 output columns (2 N-tiles)!
    int             warp_cnt;   // (N / 32) * split
};

struct Exl3Batch {
    static constexpr int MAX_JOBS = 4;
    Exl3Job jobs[MAX_JOBS];
    int     n_jobs = 0;
    int     total_warps = 0;

    void add(const Exl3Mat& m, const void* xrot, float* out, int split, const float* xsc = nullptr) {
        Exl3Job& j = jobs[n_jobs++];
        j.trellis   = m.trellis;
        j.xrot      = xrot;
        j.xsc       = xsc;
        j.out       = out;
        j.K         = m.K;
        j.N         = m.N;
        j.w16       = m.w16;
        j.split     = split;
        j.warp_base = total_warps;
        j.warp_cnt  = ((m.N + 31) >> 5) * split;
        total_warps += j.warp_cnt;
    }
};

// Coalesced SINGLE-instruction load of TWO adjacent 16x16 trellis tiles (2*T u32s = 128..512B contiguous!)
// into registers, then park contiguously into per-warp SMEM sw_base[0 .. 2*T-1]!
template <int T>
struct TileReg2 {
    static constexpr int MODE = (T <= 16) ? 1 : ((T <= 32) ? 2 : 4);  // u32 / u2 / u4 per lane!
    uint4 v;
    __device__ __forceinline__ void load(const uint32_t* g, int lane, bool has_c1) {
        if constexpr (MODE == 4) {
            const int lim = has_c1 ? (T >> 1) : (T >> 2);
            if (lane < lim) v = ldg_ef_u4(g + lane * 4);
        } else if constexpr (MODE == 2) {
            const int lim = has_c1 ? T : (T >> 1);
            if (lane < lim) { uint2 t = ldg_ef_u2(g + lane * 2); v.x = t.x; v.y = t.y; }
        } else {
            const int lim = has_c1 ? (T * 2) : T;
            if (lane < lim) v.x = ldg_ef_u32(g + lane);
        }
    }
    __device__ __forceinline__ void park(uint32_t* s, int lane, bool has_c1) const {
        if constexpr (MODE == 4) {
            const int lim = has_c1 ? (T >> 1) : (T >> 2);
            if (lane < lim) *reinterpret_cast<uint4*>(s + lane * 4) = v;
        } else if constexpr (MODE == 2) {
            const int lim = has_c1 ? T : (T >> 1);
            if (lane < lim) *reinterpret_cast<uint2*>(s + lane * 2) = make_uint2(v.x, v.y);
        } else {
            const int lim = has_c1 ? (T * 2) : T;
            if (lane < lim) s[lane] = v.x;
        }
    }
};

// Single-tile register loader (used by INT8 DFlash-2 kloop)
template <int T>
struct TileReg {
    static constexpr bool BIG = (T > 32);
    uint2 v;
    __device__ __forceinline__ void load(const uint32_t* g, int lane) {
        if constexpr (BIG) {
            if (lane < (T >> 1)) v = ldg_ef_u2(g + lane * 2);
        } else {
            if (lane < T) v.x = ldg_ef_u32(g + lane);
        }
    }
    __device__ __forceinline__ void park(uint32_t* s, int lane) const {
        if constexpr (BIG) {
            if (lane < (T >> 1)) *reinterpret_cast<uint2*>(s + lane * 2) = v;
        } else {
            if (lane < T) s[lane] = v.x;
        }
    }
};

// 32-col-per-warp (2 N-tiles) FP16 verify/decode K-loop — ZERO __syncthreads(), SINGLE-INST 2-tile prefetch!
template <int K_BITS, bool HALF, int M_ROWS>
__device__ __forceinline__ void exl3_warp2_f16_kloop(
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ xrot,
    float* __restrict__ out_base,
    int K, int N, int tn0, int kp0, int kp1, int lane,
    uint32_t* sw_base) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T  = Win::tile_u32;
    constexpr int NW = Win::NW;
    constexpr int Q  = (M_ROWS + 7) >> 3;

    const int tiles_n = N >> 4;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const Win win(lane);
    const bool has_c1 = (tn0 + 1 < tiles_n);

    float d[2][Q][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int q = 0; q < Q; ++q)
            d[c][q][0] = d[c][q][1] = d[c][q][2] = d[c][q][3] = 0.0f;

    const size_t stride_tk = (size_t)tiles_n * T;
    const uint32_t* g = trellis + ((size_t)(kp0 * 2) * tiles_n + tn0) * T;
    const uint4* xp = reinterpret_cast<const uint4*>(xrot + (size_t)group * K + (size_t)kp0 * 32) + tid4;
    const size_t x_q_stride = (size_t)K;

    if (kp0 < kp1) {
        TileReg2<T> r_cur, r_nxt;
        r_cur.load(g, lane, has_c1);

#pragma unroll 1
        for (int kp = kp0; kp < kp1; ++kp) {
            g += stride_tk;
            r_nxt.load(g, lane, has_c1);

            r_cur.park(sw_base, lane, has_c1);
            __syncwarp();

            uint32_t a0[2], a1[2], a2[2], a3[2];
            {
                uint32_t w[NW];
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = sw_base[win.at[i]];
                win.decode_f16(w, a0[0], a1[0], a2[0], a3[0]);
            }
            if (has_c1) {
                uint32_t w[NW];
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = sw_base[T + win.at[i]];
                win.decode_f16(w, a0[1], a1[1], a2[1], a3[1]);
            }

            if constexpr (Q <= 2) {
                uint4 xv[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    xv[q] = __ldg(xp + (size_t)q * x_q_stride);
                    mma_f16_16816(d[0][q][0], d[0][q][1], d[0][q][2], d[0][q][3], a0[0], a1[0], a2[0], a3[0], xv[q].x, xv[q].y);
                    if (has_c1) mma_f16_16816(d[1][q][0], d[1][q][1], d[1][q][2], d[1][q][3], a0[1], a1[1], a2[1], a3[1], xv[q].x, xv[q].y);
                }

                if (kp + 1 < kp1) {
                    g += stride_tk;
                    r_cur.load(g, lane, has_c1);
                }

                r_nxt.park(sw_base, lane, has_c1);
                __syncwarp();

                {
                    uint32_t w[NW];
#pragma unroll
                    for (int i = 0; i < NW; ++i) w[i] = sw_base[win.at[i]];
                    win.decode_f16(w, a0[0], a1[0], a2[0], a3[0]);
                }
                if (has_c1) {
                    uint32_t w[NW];
#pragma unroll
                    for (int i = 0; i < NW; ++i) w[i] = sw_base[T + win.at[i]];
                    win.decode_f16(w, a0[1], a1[1], a2[1], a3[1]);
                }
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    mma_f16_16816(d[0][q][0], d[0][q][1], d[0][q][2], d[0][q][3], a0[0], a1[0], a2[0], a3[0], xv[q].z, xv[q].w);
                    if (has_c1) mma_f16_16816(d[1][q][0], d[1][q][1], d[1][q][2], d[1][q][3], a0[1], a1[1], a2[1], a3[1], xv[q].z, xv[q].w);
                }
            } else {
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(xp + (size_t)q * x_q_stride));
                    mma_f16_16816(d[0][q][0], d[0][q][1], d[0][q][2], d[0][q][3], a0[0], a1[0], a2[0], a3[0], b.x, b.y);
                    if (has_c1) mma_f16_16816(d[1][q][0], d[1][q][1], d[1][q][2], d[1][q][3], a0[1], a1[1], a2[1], a3[1], b.x, b.y);
                }

                if (kp + 1 < kp1) {
                    g += stride_tk;
                    r_cur.load(g, lane, has_c1);
                }

                r_nxt.park(sw_base, lane, has_c1);
                __syncwarp();

                {
                    uint32_t w[NW];
#pragma unroll
                    for (int i = 0; i < NW; ++i) w[i] = sw_base[win.at[i]];
                    win.decode_f16(w, a0[0], a1[0], a2[0], a3[0]);
                }
                if (has_c1) {
                    uint32_t w[NW];
#pragma unroll
                    for (int i = 0; i < NW; ++i) w[i] = sw_base[T + win.at[i]];
                    win.decode_f16(w, a0[1], a1[1], a2[1], a3[1]);
                }
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(xp + (size_t)q * x_q_stride) + 1);
                    mma_f16_16816(d[0][q][0], d[0][q][1], d[0][q][2], d[0][q][3], a0[0], a1[0], a2[0], a3[0], b.x, b.y);
                    if (has_c1) mma_f16_16816(d[1][q][0], d[1][q][1], d[1][q][2], d[1][q][3], a0[1], a1[1], a2[1], a3[1], b.x, b.y);
                }
            }
            xp += 4;
        }
    }

#pragma unroll
    for (int c = 0; c < 2; ++c) {
        if (c == 1 && !has_c1) break;
        const int col0 = (tn0 + c) * 16 + group;
        const int col1 = col0 + 8;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int m0 = q * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            if (m0 < M_ROWS) {
                out_base[(size_t)m0 * N + col0] = d[c][q][0];
                out_base[(size_t)m0 * N + col1] = d[c][q][2];
            }
            if (m1 < M_ROWS) {
                out_base[(size_t)m1 * N + col0] = d[c][q][1];
                out_base[(size_t)m1 * N + col1] = d[c][q][3];
            }
        }
    }
}

// 32-col-per-warp INT8 m16n8k32 K-loop (DFlash-2 M=16)!
template <int K_BITS, bool HALF, int M_ROWS>
__device__ __forceinline__ void exl3_warp2_s8_kloop(
    const uint32_t* __restrict__ trellis,
    const int8_t* __restrict__ xrot,
    const float* __restrict__ xsc,
    float* __restrict__ out_base,
    int K, int N, int tn0, int kp0, int kp1, int lane,
    uint32_t* sw_base) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T  = Win::tile_u32;
    constexpr int NW = Win::NW;
    constexpr int Q  = (M_ROWS + 7) >> 3;
    constexpr int W_STR = 64;

    const int tiles_n = N >> 4;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const Win win(lane);
    const bool has_c1 = (tn0 + 1 < tiles_n);

    int32_t d[2][Q][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int q = 0; q < Q; ++q)
            d[c][q][0] = d[c][q][1] = d[c][q][2] = d[c][q][3] = 0;

    const size_t stride_tk = (size_t)tiles_n * T;
    const uint32_t* g = trellis + ((size_t)(kp0 * 2) * tiles_n + tn0) * T;
    const uint2* xp = reinterpret_cast<const uint2*>(xrot + (size_t)group * K + (size_t)kp0 * 32) + tid4;
    const size_t x_q_stride = (size_t)K;

    if (kp0 < kp1) {
        TileReg<T> rc0, rc1, rn0, rn1;
        rc0.load(g, lane);
        rc1.load(g + stride_tk, lane);
        if (has_c1) { rn0.load(g + T, lane); rn1.load(g + stride_tk + T, lane); }

#pragma unroll 1
        for (int kp = kp0; kp < kp1; ++kp) {
            rc0.park(sw_base, lane);
            rc1.park(sw_base + W_STR, lane);
            if (has_c1) { rn0.park(sw_base + 2 * W_STR, lane); rn1.park(sw_base + 3 * W_STR, lane); }
            __syncwarp();

            if (kp + 1 < kp1) {
                g += 2 * stride_tk;
                rc0.load(g, lane);
                rc1.load(g + stride_tk, lane);
                if (has_c1) { rn0.load(g + T, lane); rn1.load(g + stride_tk + T, lane); }
            }

            uint32_t a0[2], a1[2], a2[2], a3[2];
            {
                uint32_t w0[NW], w1[NW];
#pragma unroll
                for (int i = 0; i < NW; ++i) { w0[i] = sw_base[win.at[i]]; w1[i] = sw_base[W_STR + win.at[i]]; }
                win.decode_s8(w0, a0[0], a1[0]);
                win.decode_s8(w1, a2[0], a3[0]);
            }
            if (has_c1) {
                uint32_t w0[NW], w1[NW];
#pragma unroll
                for (int i = 0; i < NW; ++i) { w0[i] = sw_base[2*W_STR + win.at[i]]; w1[i] = sw_base[3*W_STR + win.at[i]]; }
                win.decode_s8(w0, a0[1], a1[1]);
                win.decode_s8(w1, a2[1], a3[1]);
            }
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const uint2 b = __ldg(xp + (size_t)q * x_q_stride);
                mma_s8_16832(d[0][q][0], d[0][q][1], d[0][q][2], d[0][q][3], a0[0], a1[0], a2[0], a3[0], b.x, b.y);
                if (has_c1) mma_s8_16832(d[1][q][0], d[1][q][1], d[1][q][2], d[1][q][3], a0[1], a1[1], a2[1], a3[1], b.x, b.y);
            }
            xp += 4;
        }
    }

#pragma unroll
    for (int c = 0; c < 2; ++c) {
        if (c == 1 && !has_c1) break;
        const int col0 = (tn0 + c) * 16 + group;
        const int col1 = col0 + 8;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int m0 = q * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            if (m0 < M_ROWS) {
                const float sc0 = xsc[m0] * MUL1_S8_SC;
                out_base[(size_t)m0 * N + col0] = (float)d[c][q][0] * sc0;
                out_base[(size_t)m0 * N + col1] = (float)d[c][q][2] * sc0;
            }
            if (m1 < M_ROWS) {
                const float sc1 = xsc[m1] * MUL1_S8_SC;
                out_base[(size_t)m1 * N + col0] = (float)d[c][q][1] * sc1;
                out_base[(size_t)m1 * N + col1] = (float)d[c][q][3] * sc1;
            }
        }
    }
}

template <int M_ROWS, bool USE_S8>
__global__ void __launch_bounds__(128, (M_ROWS <= 16) ? 6 : 4)
k_exl3_batch(Exl3Batch batch) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid  = blockIdx.x * 4 + warp;
    if (wid >= batch.total_warps) return;

    int ji = 0;
#pragma unroll
    for (int i = 1; i < Exl3Batch::MAX_JOBS; ++i) {
        if (i < batch.n_jobs && wid >= batch.jobs[i].warp_base) ji = i;
    }
    const Exl3Job& J = batch.jobs[ji];
    const int local   = wid - J.warp_base;
    const int n_warps = (J.N + 31) >> 5;
    const int sp      = local / n_warps;
    const int nw      = local - sp * n_warps;
    const int tn0     = nw * 2;

    const int pairs = J.K >> 5;
    const int per   = (pairs + J.split - 1) / J.split;
    const int kp0   = sp * per;
    const int kp1   = min(kp0 + per, pairs);
    float* out_sp   = J.out + (size_t)sp * M_ROWS * J.N;
    const float* xsc_sp = USE_S8 ? (J.xsc + (size_t)sp * M_ROWS) : nullptr;

    // Per-warp SMEM: 4 warps x (USE_S8 ? 4 : 2) tiles x 64 u32 = 2 KB (FP16) or 4 KB (INT8) — ZERO cross-warp sync!
    constexpr int SLOTS = USE_S8 ? 4 : 2;
    __shared__ __align__(16) uint32_t sW[4][SLOTS * 64];

#define DISPATCH_W16(W16, KB, HLF) \
    case W16: \
        if constexpr (USE_S8) \
            exl3_warp2_s8_kloop<KB, HLF, M_ROWS>(J.trellis, (const int8_t*)J.xrot, xsc_sp, out_sp, J.K, J.N, tn0, kp0, kp1, lane, sW[warp]); \
        else \
            exl3_warp2_f16_kloop<KB, HLF, M_ROWS>(J.trellis, (const half*)J.xrot, out_sp, J.K, J.N, tn0, kp0, kp1, lane, sW[warp]); \
        break

    switch (J.w16) {
        DISPATCH_W16(32,  2, false);
        DISPATCH_W16(40,  2, true);
        DISPATCH_W16(48,  3, false);
        DISPATCH_W16(56,  3, true);
        DISPATCH_W16(64,  4, false);
        DISPATCH_W16(72,  4, true);
        DISPATCH_W16(80,  5, false);
        DISPATCH_W16(96,  6, false);
        DISPATCH_W16(112, 7, false);
        DISPATCH_W16(128, 8, false);
        default: break;
    }
#undef DISPATCH_W16
}

template <int M_ROWS, bool USE_S8 = false>
inline void launch_exl3_batch(cudaStream_t st, const Exl3Batch& batch) {
    if (batch.total_warps <= 0) return;
    const int grid = (batch.total_warps + 3) >> 2;
    k_exl3_batch<M_ROWS, USE_S8><<<grid, 128, 0, st>>>(batch);
}

// ============================================================================
// 1B. 8-Warp CTA 3-Stage cp.async FP16 Verify GEMM (128 cols/CTA, shared sX!)
//     - Ideal for M=24 and M=32 (Q=3,4): ONLY 12-16 accumulator regs -> ZERO L1 thrashing, 8x X reuse!
//     - 2 K-pairs (4 K-tiles = 64 K-elems) per cp.async stage -> HALF the syncs!
// ============================================================================
struct Exl3CtaBatch {
    static constexpr int MAX_JOBS = 4;
    Exl3Job jobs[MAX_JOBS];
    int     n_jobs = 0;
    int     total_ctas = 0;
    int     max_tile_u32 = 16;

    void add(const Exl3Mat& m, const void* xrot, float* out, int split) {
        Exl3Job& j = jobs[n_jobs++];
        j.trellis   = m.trellis;
        j.xrot      = xrot;
        j.xsc       = nullptr;
        j.out       = out;
        j.K         = m.K;
        j.N         = m.N;
        j.w16       = m.w16;
        j.split     = split;
        j.warp_base = total_ctas;                    // stores cta_base
        j.warp_cnt  = ((m.N + 127) >> 7) * split;    // stores cta_cnt
        total_ctas += j.warp_cnt;
        const int tu = m.w16 >> 1;
        if (tu > max_tile_u32) max_tile_u32 = tu;
    }
};

template <int K_BITS, bool HALF, int M_ROWS, int STAGES = 3>
__device__ __forceinline__ void exl3_cta_f16_kloop(
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ xrot,
    float* __restrict__ out_base,
    int K, int N, int tn, int kp0, int kp1, int tid, int warp, int lane,
    uint4* sX, uint32_t* sW) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T       = Win::tile_u32;
    constexpr int NW      = Win::NW;
    constexpr int Q       = (M_ROWS + 7) >> 3;
    constexpr int PP      = 2;                  // 2 K-pairs (4 K-tiles) per stage
    constexpr int NT      = 2 * PP;             // 4 K-tiles
    constexpr int W_STR   = T;                  // Exact tight packing (T is multiple of 4 u32 = 16B!) -> 2x smaller SMEM!
    constexpr int W_STAGE = 8 * NT * W_STR;     // 3.5bpw: 3.5KB/stage, 5.0bpw: 5.0KB/stage, 6.0bpw: 6.0KB/stage!
    constexpr int X_U4_P  = M_ROWS * 4;         // 1 K-pair of M_ROWS rows = M_ROWS * 4 uint4s
    constexpr int X_U4_ST = PP * X_U4_P;        // 2 K-pairs = up to 256 uint4s (4 KB/stage)

    const int tiles_n = N >> 4;
    const bool tn_ok  = (tn < tiles_n);
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const Win win(lane);

    float d[Q][4];
#pragma unroll
    for (int q = 0; q < Q; ++q) d[q][0] = d[q][1] = d[q][2] = d[q][3] = 0.0f;

    const int n_pairs = kp1 - kp0;
    const int total_steps = (n_pairs + PP - 1) / PP;
    if (total_steps <= 0) return;

    const size_t stride_tk = (size_t)tiles_n * T;
    const int tn_base = tn - warp;  // n_blk * 8
    const int rem_n   = min(8, tiles_n - tn_base);
    constexpr int U4_T = T >> 2;
    const int row_u4   = rem_n * U4_T;
    const uint32_t* g_base = trellis + ((size_t)(kp0 * 2) * tiles_n + tn_base) * T;

    // 256 threads load X_U4_ST (<= 256) uint4s: 1 cp.async per thread!
    const bool x_active = (tid < X_U4_ST);
    const int  xp_idx   = tid / X_U4_P;        // 0 or 1
    const int  xrem     = tid - xp_idx * X_U4_P;
    const int  x_row    = xrem >> 2;           // 0 .. M_ROWS-1
    const int  x_u4     = xrem & 3;            // 0 .. 3
    const uint4* gx = reinterpret_cast<const uint4*>(xrot + (size_t)x_row * K + (size_t)(kp0 + xp_idx) * 32) + x_u4;

    auto issue = [&](int buf, int st) {
        const int kp_st = kp0 + st * PP;
        const bool ok   = (st < total_steps);
        if (ok) {
            const int rem_t = min(NT, (kp1 - kp_st) * 2);
            uint32_t* wb_st = sW + buf * W_STAGE;
            // 100% contiguous 256-thread cooperative cp.async.cg.L2::256B across all 8 N-tiles per K-tile row!
            if (rem_n == 8 && rem_t == NT) {
                constexpr int ROW_U4 = 8 * U4_T;
                constexpr int TOT_U4 = NT * ROW_U4;
#pragma unroll
                for (int idx = tid; idx < TOT_U4; idx += 256) {
                    const int t = idx / ROW_U4;
                    const int u = idx - t * ROW_U4;
                    cpa16_cg_u(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4);
                }
            } else {
                const int tot = rem_t * row_u4;
                for (int idx = tid; idx < tot; idx += 256) {
                    const int t = idx / row_u4;
                    const int u = idx - t * row_u4;
                    cpa16_cg_u(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4);
                }
            }
            if (x_active && (kp_st + xp_idx < kp1)) {
                cpa16_ca(sX + buf * X_U4_ST + tid, gx, true);
            }
            g_base += NT * stride_tk;
            gx     += PP * 4;
        }
        cpa_commit();
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue(s, s);

#pragma unroll 1
    for (int st = 0; st < total_steps; ++st) {
        cpa_wait<STAGES - 2>();
        __syncthreads();
        issue((st + (STAGES - 1)) % STAGES, st + (STAGES - 1));

        const int buf = st % STAGES;
        const uint32_t* wb_st = sW + buf * W_STAGE + warp * T;
        const uint4*    xb    = sX + buf * X_U4_ST;
        const int kp_st = kp0 + st * PP;

#pragma unroll
        for (int p = 0; p < PP; ++p) {
            if (kp_st + p >= kp1) break;
            const uint4* xbp = xb + p * X_U4_P + group * 4 + tid4;
            // Tile 0 of pair p
            {
                const uint32_t* wt = wb_st + (p * 2 + 0) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint2 b = *reinterpret_cast<const uint2*>(xbp + q * 32);
                    mma_f16_16816(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3, b.x, b.y);
                }
            }
            // Tile 1 of pair p
            {
                const uint32_t* wt = wb_st + (p * 2 + 1) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint2 b = *(reinterpret_cast<const uint2*>(xbp + q * 32) + 1);
                    mma_f16_16816(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3, b.x, b.y);
                }
            }
        }
    }
    cpa_wait<0>();

    if (tn_ok) {
        const int col0 = tn * 16 + group;
        const int col1 = col0 + 8;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int m0 = q * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            if (m0 < M_ROWS) {
                out_base[(size_t)m0 * N + col0] = d[q][0];
                out_base[(size_t)m0 * N + col1] = d[q][2];
            }
            if (m1 < M_ROWS) {
                out_base[(size_t)m1 * N + col0] = d[q][1];
                out_base[(size_t)m1 * N + col1] = d[q][3];
            }
        }
    }
}

template <int M_ROWS>
__global__ void __launch_bounds__(256, (M_ROWS <= 16) ? 4 : ((M_ROWS <= 24) ? 3 : 2))
k_exl3_cta_f16(Exl3CtaBatch batch) {
    const int cid = blockIdx.x;
    if (cid >= batch.total_ctas) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ji = 0;
#pragma unroll
    for (int i = 1; i < Exl3CtaBatch::MAX_JOBS; ++i) {
        if (i < batch.n_jobs && cid >= batch.jobs[i].warp_base) ji = i;
    }
    const Exl3Job& J = batch.jobs[ji];
    const int local  = cid - J.warp_base;
    const int n_blks = (J.N + 127) >> 7;
    const int sp     = local / n_blks;
    const int n_blk  = local - sp * n_blks;
    const int tn     = n_blk * 8 + warp;

    const int pairs = J.K >> 5;
    const int per   = (pairs + J.split - 1) / J.split;
    const int kp0   = sp * per;
    const int kp1   = min(kp0 + per, pairs);
    float* out_sp   = J.out + (size_t)sp * M_ROWS * J.N;

    const bool use_st4 = (M_ROWS <= 16) && (batch.max_tile_u32 <= 28);
    const size_t sX_bytes = (size_t)(use_st4 ? 4 : 3) * 2 * M_ROWS * 4 * sizeof(uint4);
    extern __shared__ uint8_t smem_raw[];
    uint4*    sX = reinterpret_cast<uint4*>(smem_raw);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem_raw + sX_bytes);

#define DC(W16, KB, HLF) case W16: exl3_cta_f16_kloop<KB, HLF, M_ROWS, 3>(J.trellis, (const half*)J.xrot, out_sp, J.K, J.N, tn, kp0, kp1, tid, warp, lane, sX, sW); break
#define DC4(W16, KB, HLF) case W16: \
    if constexpr (M_ROWS <= 16) { \
        if (use_st4) exl3_cta_f16_kloop<KB, HLF, M_ROWS, 4>(J.trellis, (const half*)J.xrot, out_sp, J.K, J.N, tn, kp0, kp1, tid, warp, lane, sX, sW); \
        else         exl3_cta_f16_kloop<KB, HLF, M_ROWS, 3>(J.trellis, (const half*)J.xrot, out_sp, J.K, J.N, tn, kp0, kp1, tid, warp, lane, sX, sW); \
    } else { \
        exl3_cta_f16_kloop<KB, HLF, M_ROWS, 3>(J.trellis, (const half*)J.xrot, out_sp, J.K, J.N, tn, kp0, kp1, tid, warp, lane, sX, sW); \
    } break
    switch (J.w16) {
        DC4(32, 2, false); DC4(40, 2, true); DC4(48, 3, false); DC4(56, 3, true);
        DC(64,  4, false); DC(72,  4, true); DC(80,  5, false); DC(96,  6, false);
        DC(112, 7, false); DC(128, 8, false);
        default: break;
    }
#undef DC
#undef DC4
}

template <int M_ROWS>
inline void launch_exl3_cta_f16(cudaStream_t st, const Exl3CtaBatch& batch) {
    if (batch.total_ctas <= 0) return;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(k_exl3_cta_f16<M_ROWS>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    const bool use_st4 = (M_ROWS <= 16) && (batch.max_tile_u32 <= 28);
    const size_t x_st  = use_st4 ? 4 : 3;
    const size_t w_u32 = (size_t)x_st * 8 * 4 * batch.max_tile_u32;
    const size_t smem  = x_st * 2 * M_ROWS * 4 * sizeof(uint4) + w_u32 * sizeof(uint32_t);
    k_exl3_cta_f16<M_ROWS><<<batch.total_ctas, 256, smem, st>>>(batch);
}

// ============================================================================
// 2. 3-Stage cp.async.cg Wide Prefill EXL3 INT8 GEMM (128 cols x 128 tok/CTA!)
//    - 8 warps = 128 cols, EACH warp computes 16 cols x 128 tok (Q=16 int32 tiles!)
//    - 128 tokens per weight read -> 2x faster than WIDE_TOK=64!
//    - Running int32 rescale across 512-K segments, 48 KB SMEM (fits 2 CTAs/SM on SM120!)
// ============================================================================

struct WideJob {
    const uint32_t* trellis;
    const int8_t*   xrot;      // [WIDE_M, K] permuted INT8
    const float*    xsc;       // [split, WIDE_M] per-split scales
    half*           out;       // [split, WIDE_M, N] FP16 (pre-Hadamard -> 2x less partial DRAM traffic!)
    int             K;
    int             N;
    int             w16;
    int             split;
    int             cta_base;
    int             cta_cnt;
};

struct WideBatch {
    static constexpr int MAX_JOBS = 4;
    WideJob jobs[MAX_JOBS];
    int     n_jobs = 0;
    int     total_ctas = 0;
    int     rows = WIDE_M;
    int     max_tile_u32 = 16;

    void add(const Exl3Mat& m, const int8_t* xrot, const float* xsc, half* out, int split = 1) {
        WideJob& j = jobs[n_jobs++];
        j.trellis  = m.trellis;
        j.xrot     = xrot;
        j.xsc      = xsc;
        j.out      = out;
        j.K        = m.K;
        j.N        = m.N;
        j.w16      = m.w16;
        j.split    = split;
        j.cta_base = total_ctas;
        const int n_blks = (m.N + 127) >> 7;
        const int m_blks = (rows + WIDE_TOK - 1) / WIDE_TOK;
        j.cta_cnt  = n_blks * m_blks * split;
        total_ctas += j.cta_cnt;
        const int tu = m.w16 >> 1;
        if (tu > max_tile_u32) max_tile_u32 = tu;
    }
};

template <int K_BITS, bool HALF>
__device__ __forceinline__ void exl3_wide_cta_kloop(
    const WideJob& J, int rows, int tok0, int tn, int sp, int tid, int warp, int lane,
    uint4* sX, uint32_t* sW) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T       = Win::tile_u32;
    constexpr int NW      = Win::NW;
    constexpr int Q       = WIDE_TOK / 8;           // 16 N-tiles = 128 tokens!
    constexpr int STAGES  = 3;
    constexpr int NT      = 2 * WIDE_PP;            // 4 K-tiles (64 K-elems) per stage
    constexpr int X_U4_ST = WIDE_PP * WIDE_TOK * 2; // 2 * 128 * 2 = 512 uint4s/stage (8 KB/stage -> 24 KB total!)
    constexpr int W_STAGE = 8 * NT * T;             // Exact tight packing (10.5..24 KB total -> leaves max L1 cache!)

    const int tiles_n = J.N >> 4;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const Win win(lane);

    int32_t c[Q][4];
#pragma unroll
    for (int q = 0; q < Q; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0;

    // Exact per-split K range aligned to 4 K-pairs (128 dims = 1 Hadamard block, multiple of WIDE_PP=2) -> ZERO inner-loop rescale!
    const int pairs   = J.K >> 5;
    const int per_raw = (pairs + J.split - 1) / J.split;
    const int per     = (J.split == 1) ? pairs : ((per_raw + 3) & ~3);
    const int kp0     = sp * per;
    const int kp1     = min(kp0 + per, pairs);
    const int total_steps = (kp1 - kp0) / WIDE_PP;
    if (total_steps <= 0) return;

    const size_t stride_tk = (size_t)tiles_n * T;
    const bool tn_ok = (tn < tiles_n);
    const int tn_base = tn - warp;
    const int rem_n   = min(8, tiles_n - tn_base);
    constexpr int U4_T = T >> 2;
    const int row_u4   = rem_n * U4_T;

    const uint32_t* g_base = J.trellis + ((size_t)(kp0 * 2) * tiles_n + tn_base) * T;
    const int x_row  = tid >> 1;   // 0..127
    const int x_col  = tid & 1;    // 0..1
    const bool x_ok  = (tok0 + x_row < rows);
    const uint4* gx  = reinterpret_cast<const uint4*>(J.xrot + (size_t)(x_ok ? (tok0 + x_row) : 0) * J.K + (size_t)kp0 * 32) + x_col;

    auto issue = [&](int buf, int st) {
        const bool ok = (st < total_steps);
        if (ok) {
            uint32_t* wb_st = sW + buf * W_STAGE;
            if (rem_n == 8) {
                constexpr int ROW_U4 = 8 * U4_T;
                constexpr int TOT_U4 = NT * ROW_U4;
#pragma unroll
                for (int idx = tid; idx < TOT_U4; idx += 256) {
                    const int t = idx / ROW_U4;
                    const int u = idx - t * ROW_U4;
                    cpa16_cg_u(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4);
                }
            } else {
                const int tot = NT * row_u4;
                for (int idx = tid; idx < tot; idx += 256) {
                    const int t = idx / row_u4;
                    const int u = idx - t * row_u4;
                    cpa16_cg_u(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4);
                }
            }
            uint4* xb = sX + buf * X_U4_ST;
            if (x_ok) {
#pragma unroll
                for (int p = 0; p < WIDE_PP; ++p)
                    cpa16_ca(xb + p * (WIDE_TOK * 2) + tid, gx + p * 2, true);
            } else {
#pragma unroll
                for (int p = 0; p < WIDE_PP; ++p)
                    xb[p * (WIDE_TOK * 2) + tid] = make_uint4(0, 0, 0, 0);
            }
            g_base += NT * stride_tk;
            gx     += 2 * WIDE_PP;
        }
        cpa_commit();
    };

    issue(0, 0);
    issue(1, 1);

#pragma unroll 1
    for (int st = 0; st < total_steps; ++st) {
        cpa_wait<1>();
        __syncthreads();
        issue((st + 2) % STAGES, st + 2);

        const int buf = st % STAGES;
        const uint32_t* wb_st = sW + buf * W_STAGE + warp * T;
        const uint2* sb = reinterpret_cast<const uint2*>(sX + buf * X_U4_ST) + group * 4 + tid4;

#pragma unroll
        for (int p = 0; p < WIDE_PP; ++p) {
            const uint32_t* wt0 = wb_st + (p * 2 + 0) * (8 * T);
            const uint32_t* wt1 = wb_st + (p * 2 + 1) * (8 * T);
            uint32_t a0, a1, a2, a3;
            {
                uint32_t w[NW];
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt0[win.at[i]];
                win.decode_s8(w, a0, a1);
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt1[win.at[i]];
                win.decode_s8(w, a2, a3);
            }
            const uint2* sbp = sb + p * (WIDE_TOK * 4);
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const uint2 b = sbp[q * 32];
                mma_s8_16832(c[q][0], c[q][1], c[q][2], c[q][3], a0, a1, a2, a3, b.x, b.y);
            }
        }
    }
    cpa_wait<0>();

    if (tn_ok) {
        const int col0 = tn * 16 + group;
        const int col1 = col0 + 8;
        const float* final_sc = J.xsc + (size_t)sp * WIDE_M + tok0;
        half* out_sp = J.out + (size_t)sp * rows * J.N;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int m0 = tok0 + q * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            if (m0 < rows) {
                const float sc0 = final_sc[q * 8 + tid4 * 2] * MUL1_S8_SC;
                out_sp[(size_t)m0 * J.N + col0] = __float2half_rn((float)c[q][0] * sc0);
                out_sp[(size_t)m0 * J.N + col1] = __float2half_rn((float)c[q][2] * sc0);
            }
            if (m1 < rows) {
                const float sc1 = final_sc[q * 8 + tid4 * 2 + 1] * MUL1_S8_SC;
                out_sp[(size_t)m1 * J.N + col0] = __float2half_rn((float)c[q][1] * sc1);
                out_sp[(size_t)m1 * J.N + col1] = __float2half_rn((float)c[q][3] * sc1);
            }
        }
    }
}

#ifdef MG2_BUILD_GEMM
__global__ void __launch_bounds__(256, 2)
k_exl3_wide_batch(WideBatch batch) {
    const int cid  = blockIdx.x;
    if (cid >= batch.total_ctas) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ji = 0;
#pragma unroll
    for (int i = 1; i < WideBatch::MAX_JOBS; ++i) {
        if (i < batch.n_jobs && cid >= batch.jobs[i].cta_base) ji = i;
    }
    const WideJob& J = batch.jobs[ji];
    const int local  = cid - J.cta_base;
    const int n_blks = (J.N + 127) >> 7;
    const int m_blks = (batch.rows + WIDE_TOK - 1) / WIDE_TOK;
    const int nm     = n_blks * m_blks;
    const int sp     = local / nm;
    const int rem    = local - sp * nm;
    // m_blk INNERMOST so m_blk=0 and m_blk=1 for the same n_blk execute concurrently and SHARE weights in the 48 MB L2 cache!
    const int n_blk  = rem / m_blks;
    const int m_blk  = rem - n_blk * m_blks;
    const int tn     = n_blk * 8 + warp;
    const int tok0   = m_blk * WIDE_TOK;

    extern __shared__ uint8_t smem_raw[];  // 34.5..48 KB tight dynamic smem (24 KB sX + tight sW -> 2 CTAs/SM + max L1!)
    uint4*    sX = reinterpret_cast<uint4*>(smem_raw);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem_raw + 3 * WIDE_PP * WIDE_TOK * 2 * sizeof(uint4));

#define DW(W16, KB, HLF) case W16: exl3_wide_cta_kloop<KB, HLF>(J, batch.rows, tok0, tn, sp, tid, warp, lane, sX, sW); break
    switch (J.w16) {
        DW(32,  2, false); DW(40,  2, true);  DW(48,  3, false); DW(56,  3, true);
        DW(64,  4, false); DW(72,  4, true);  DW(80,  5, false); DW(96,  6, false);
        DW(112, 7, false); DW(128, 8, false);
        default: break;
    }
#undef DW
}

inline void launch_wide_batch(cudaStream_t st, const WideBatch& wb) {
    if (wb.total_ctas <= 0) return;
    constexpr size_t max_smem = 3 * WIDE_PP * WIDE_TOK * 2 * sizeof(uint4) + 3 * 8 * (2 * WIDE_PP) * 64 * sizeof(uint32_t);
    const size_t smem = 3 * WIDE_PP * WIDE_TOK * 2 * sizeof(uint4) + (size_t)3 * 8 * (2 * WIDE_PP) * wb.max_tile_u32 * sizeof(uint32_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(k_exl3_wide_batch, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)max_smem);
        cudaFuncSetAttribute(k_exl3_wide_batch, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    k_exl3_wide_batch<<<wb.total_ctas, 256, smem, st>>>(wb);
}
#endif

// ---- Optimal Split-K picker for 32-col-per-warp (4 warps/CTA = 128 cols/CTA) on RTX 5070 Ti (70 SMs)!
inline int pick_split(int N, int sm_count, int min_sp = 1) {
    const int n_warps = (N + 31) >> 5;
    // Want >= 12-16 warps/SM (3-4 CTAs/SM) for full GDDR7 latency hiding!
    const int target_warps = sm_count * 16;
    int sp = (target_warps + n_warps - 1) / n_warps;
    if (sp < min_sp) sp = min_sp;
    if (sp > MAX_SPLIT) sp = MAX_SPLIT;
    return sp;
}

// ---- Standalone input/output rotate kernels

static __global__ void __launch_bounds__(32)
k_exl3_rot_in_f16(const float* __restrict__ x, const half* __restrict__ suh, half* __restrict__ xrot, int K) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int k0   = blk * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    if (suh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }
    hadamard128_warp(v);
    store_xrot_f16(xrot + (size_t)m * K, k0, v);
}

static __global__ void __launch_bounds__(32)
k_exl3_rot_out_f32(const float* __restrict__ part, const half* __restrict__ svh, float* __restrict__ y,
                   int M, int N, int split) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int n0   = blk * 128 + lane * 4;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t sp_stride = (size_t)M * N;
    for (int s = 0; s < split; ++s) {
        const float4 pv = *reinterpret_cast<const float4*>(part + (size_t)s * sp_stride + (size_t)m * N + n0);
        v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
    }
    hadamard128_warp(v);
    if (svh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh + n0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    }
    *reinterpret_cast<float4*>(y + (size_t)m * N + n0) = make_float4(v[0], v[1], v[2], v[3]);
}

// Per-split INT8 wide rotator (writes 1 scale per split into xsc[sp * WIDE_M + m] -> ZERO inner-loop rescale!).
// Grid: dim3(split, n), Block: 256 (8 warps, works for ANY K multiple of 128!).
static __global__ void __launch_bounds__(256)
k_exl3_rot_in_s8_wide(const float* __restrict__ x, const half* __restrict__ suh,
                      int8_t* __restrict__ xrot, float* __restrict__ xsc, int K, int split = 1) {
    const int sp   = blockIdx.x;
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pairs   = K >> 5;
    const int per_raw = (pairs + split - 1) / split;
    const int per     = (split == 1) ? pairs : ((per_raw + 3) & ~3);
    const int kp0     = sp * per;
    const int kp1     = min(kp0 + per, pairs);
    const int b0      = kp0 >> 2;
    const int b1      = kp1 >> 2;

    __shared__ float wm[8];
    float local_max = 0.0f;
    for (int b = b0 + warp; b < b1; b += 8) {
        const int k0 = b * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        float am = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        local_max = fmaxf(local_max, am);
    }
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    float smax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) smax = fmaxf(smax, wm[i]);
    const float sc = fmaxf(smax / 127.0f, 1e-8f);
    const float inv_sc = (smax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (threadIdx.x == 0) xsc[(size_t)sp * WIDE_M + m] = sc;

    for (int b = b0 + warp; b < b1; b += 8) {
        const int k_blk = b * 128;
        const int k0 = k_blk + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        store_xrot_s8_warp(xrot + (size_t)m * K, k_blk, v, inv_sc);
    }
}

// Multi-suh per-split INT8 wide rotator (Grid: dim3(split, n), Block: 256 -> reads x in L1/L2, writes 1..4 outputs!).
static __global__ void __launch_bounds__(256)
k_exl3_rot_in_s8_wide_multi(
    const float* __restrict__ x, int K, int n_out, int split,
    const half* __restrict__ suh0, int8_t* __restrict__ xr0, float* __restrict__ sc0,
    const half* __restrict__ suh1, int8_t* __restrict__ xr1, float* __restrict__ sc1,
    const half* __restrict__ suh2, int8_t* __restrict__ xr2, float* __restrict__ sc2,
    const half* __restrict__ suh3, int8_t* __restrict__ xr3, float* __restrict__ sc3) {
    const int sp   = blockIdx.x;
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs   = K >> 5;
    const int per_raw = (pairs + split - 1) / split;
    const int per     = (split == 1) ? pairs : ((per_raw + 3) & ~3);
    const int b0      = (sp * per) >> 2;
    const int b1      = min((sp + 1) * per, pairs) >> 2;
    __shared__ float wm[8];

    auto do_one = [&](const half* suh, int8_t* xr, float* sc_out) {
        float local_max = 0.0f;
        for (int b = b0 + warp; b < b1; b += 8) {
            const int k0 = b * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
            float v[4] = {xv.x, xv.y, xv.z, xv.w};
            if (suh) {
                const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
                const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
                const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
            }
            hadamard128_warp(v);
            local_max = fmaxf(local_max, warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
        }
        if (lane == 0) wm[warp] = local_max;
        __syncthreads();
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) smax = fmaxf(smax, wm[i]);
        const float sc = fmaxf(smax / 127.0f, 1e-8f);
        const float inv_sc = (smax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (threadIdx.x == 0) sc_out[(size_t)sp * WIDE_M + m] = sc;
        for (int b = b0 + warp; b < b1; b += 8) {
            const int k_blk = b * 128;
            const int k0 = k_blk + lane * 4;
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
            float v[4] = {xv.x, xv.y, xv.z, xv.w};
            if (suh) {
                const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
                const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
                const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
            }
            hadamard128_warp(v);
            store_xrot_s8_warp(xr + (size_t)m * K, k_blk, v, inv_sc);
        }
        __syncthreads();
    };
    if (n_out >= 1) do_one(suh0, xr0, sc0);
    if (n_out >= 2) do_one(suh1, xr1, sc1);
    if (n_out >= 3) do_one(suh2, xr2, sc2);
    if (n_out >= 4) do_one(suh3, xr3, sc3);
}

static __global__ void __launch_bounds__(256)
k_exl3_rot_in_s8_split(const float* __restrict__ x, const half* __restrict__ suh,
                       int8_t* __restrict__ xrot, float* __restrict__ xsc, int M, int K, int split) {
    const int sp   = blockIdx.x;
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs = K >> 5;
    const int per   = (pairs + split - 1) / split;
    const int kp0   = sp * per;
    const int kp1   = min(kp0 + per, pairs);
    const int b0 = (kp0 * 32) / 128;
    const int b1 = ((kp1 * 32) + 127) / 128;

    __shared__ float sh_max[8];
    float local_max = 0.0f;
    for (int b = b0 + warp; b < b1; b += 8) {
        const int k0 = b * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        local_max = fmaxf(local_max, warp_max(am));
    }
    if (lane == 0) sh_max[warp] = local_max;
    __syncthreads();
    float smax = 0.0f;
    for (int i = 0; i < 8; ++i) smax = fmaxf(smax, sh_max[i]);
    const float sc = (smax > 0.0f) ? (smax / 127.0f) : 1.0f;
    const float inv_sc = (smax > 0.0f) ? (127.0f / smax) : 0.0f;
    if (threadIdx.x == 0) xsc[(size_t)sp * M + m] = sc;

    for (int b = b0 + warp; b < b1; b += 8) {
        const int k_blk = b * 128;
        const int k0 = k_blk + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
        float v[4] = {xv.x, xv.y, xv.z, xv.w};
        if (suh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(suh + k0);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        hadamard128_warp(v);
        const int chunk = lane >> 3;
        const int kp_c  = (k_blk >> 5) + chunk;
        if (kp_c >= kp0 && kp_c < kp1) {
            auto q8 = [&](float val) -> uint32_t {
                int q = __float2int_rn(val * inv_sc);
                q = max(-127, min(127, q));
                return (uint32_t)(q & 0xFF);
            };
            const uint32_t b01 = q8(v[0]) | (q8(v[1]) << 8);
            const uint32_t b23 = q8(v[2]) | (q8(v[3]) << 8);
            const uint32_t o01 = __shfl_xor_sync(0xffffffffu, b01, 2);
            const uint32_t o23 = __shfl_xor_sync(0xffffffffu, b23, 2);
            const int in_chk = lane & 7;
            const int tile   = in_chk >> 2;
            const int sub    = in_chk & 3;
            if (sub < 2) {
                uint32_t* dst = reinterpret_cast<uint32_t*>(xrot + (size_t)m * K + k_blk + chunk * 32);
                dst[(sub * 2 + 0) * 2 + tile] = b01 | (o01 << 16);
                dst[(sub * 2 + 1) * 2 + tile] = b23 | (o23 << 16);
            }
        }
    }
}

}  // namespace mg2
