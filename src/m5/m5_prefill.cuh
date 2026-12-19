// m5 batched prompt processing: the prompt goes through the model block by block (all its tokens at once). Dense
// weights run as tiled GEMMs (BF16 Tensor Core MMA in quant mode, fp32 CUDA-core in --no-quant mode); the routed
// experts of a layer are streamed once from pinned RAM for active experts only, grouped by expert, with BF16 MMA.
// Included by m5_engine.cu after m5_kernels.cuh.
#pragma once
#include <cuda_bf16.h>

namespace m5 {

// ---------------------------------------------------------------- BF16 Tensor Core helpers (sm_86 + sm_120)
__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

// ---------------------------------------------------------------- dense GEMM: Y[t][r] = sum_k W[r][k] X[t][k]
struct GW {  // the weight matrix: 12.25-bit BF16 (c), MXFP8 bytes + e8m0 scale per 32 along K (w8, s8), or BF16 (bf)
    C12 c;
    const uint8_t* w8;
    const uint8_t* s8;
    const uint16_t* bf;
};

// BF16 Tensor Core GEMM: 128 tokens (M) x 128 rows (N) x 32 K-step, 512 threads (16 warps: 4 along T x 4 along R).
// A = X (tokens x K), B = W (rows x K) -> C is [T][R], coalesced float2 stores along R.
// 512 threads -> only 8 weights decoded per thread per K-step (1 c12_decode / 2 fp8x4), 2x less weight decode & traffic.
// WT 0: C12, 1: MXFP8, 2: BF16. rows % 2 == 0, K % 32 == 0, ldy % 2 == 0.
constexpr int TC_M = 128, TC_N = 128, TC_K = 32, TC_STR = 40;
template <int WT>
__global__ void __launch_bounds__(512, 1) k_gemm_tc(GW W, int rows, int K, const float* __restrict__ X, int ldx,
                                                    float* __restrict__ Y, int ldy, int T) {
    __shared__ __align__(16) uint16_t Xs[TC_M][TC_STR];
    __shared__ __align__(16) uint16_t Ws[TC_N][TC_STR];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // wm in 0..3 (32 tokens/warp), wn in 0..3 (32 rows/warp)
    const int t0 = blockIdx.x * TC_M, r0 = blockIdx.y * TC_N;  // tokens along x so all token tiles share weights in L2
    // W loader: adjacent 4 threads share a row and read contiguous K (32B sm, 16B off, broadcast base -> 4x-32x less traffic)
    const int w_lr = tid >> 2, w_q = tid & 3;
    const size_t w_row = (size_t)min(r0 + w_lr, rows - 1);
    // X loader: adjacent 4 threads share a token and read contiguous 128B of floats
    const int x_t = tid >> 2, x_q = tid & 3;
    const bool x_ok = t0 + x_t < T;
    const float* x_ptr = X + (size_t)(x_ok ? t0 + x_t : 0) * ldx + x_q * 8;

    uint2 wa2 = make_uint2(0, 0);
    uint4 wa4 = make_uint4(0, 0, 0, 0);
    uint32_t oo = 0, bb = 0;
    float4 xv0, xv1;

    auto gload = [&](int k0) {
        if (WT == 0) {
            wa2 = *(const uint2*)(W.c.sm + w_row * K + k0 + w_q * 8);
            oo = W.c.off[w_row * (K / 8) + k0 / 8 + w_q];
            bb = W.c.base[w_row * (K / 32) + k0 / 32];
        } else if (WT == 1) {
            wa2 = *(const uint2*)(W.w8 + w_row * K + k0 + w_q * 8);
            bb = W.s8[w_row * (K / 32) + k0 / 32];
        } else {
            wa4 = *(const uint4*)(W.bf + w_row * K + k0 + w_q * 8);
        }
        if (x_ok) {
            xv0 = *(const float4*)(x_ptr + k0);
            xv1 = *(const float4*)(x_ptr + k0 + 4);
        } else {
            xv0 = make_float4(0.f, 0.f, 0.f, 0.f);
            xv1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    auto sstore = [&](int k0) {
        if (WT == 0) {
            *(uint4*)&Ws[w_lr][w_q * 8] = c12_decode(W.c, wa2, oo, bb, k0 / 8 + w_q);
        } else if (WT == 1) {
            const float sc = e8m0f(bb);
            float f[8];
            fp8x4(wa2.x, f); fp8x4(wa2.y, f + 4);
            uint4 d;
            d.x = pack_bf16x2(__fmul_rn(f[0], sc), __fmul_rn(f[1], sc));
            d.y = pack_bf16x2(__fmul_rn(f[2], sc), __fmul_rn(f[3], sc));
            d.z = pack_bf16x2(__fmul_rn(f[4], sc), __fmul_rn(f[5], sc));
            d.w = pack_bf16x2(__fmul_rn(f[6], sc), __fmul_rn(f[7], sc));
            *(uint4*)&Ws[w_lr][w_q * 8] = d;
        } else {
            *(uint4*)&Ws[w_lr][w_q * 8] = wa4;
        }
        uint4 xp;
        xp.x = pack_bf16x2(xv0.x, xv0.y);
        xp.y = pack_bf16x2(xv0.z, xv0.w);
        xp.z = pack_bf16x2(xv1.x, xv1.y);
        xp.w = pack_bf16x2(xv1.z, xv1.w);
        *(uint4*)&Xs[x_t][x_q * 8] = xp;
    };

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[m][n][q] = 0.f;

    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;

    gload(0);
    for (int k0 = 0; k0 < K; k0 += TC_K) {
        sstore(k0);
        __syncthreads();
        if (k0 + TC_K < K) gload(k0 + TC_K);
#pragma unroll
        for (int ks = 0; ks < TC_K; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int m = 0; m < 2; m++)
                ldmatrix_x4(a0[m], a1[m], a2[m], a3[m], &Xs[wm * 32 + m * 16 + a_row_off][ks + a_col_off]);
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &Ws[wn * 32 + ni * 16 + b_row_off][ks + b_col_off]);
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    mma_bf16_16816(acc[m][ni * 2 + 0], a0[m], a1[m], a2[m], a3[m], b0, b1);
                    mma_bf16_16816(acc[m][ni * 2 + 1], a0[m], a1[m], a2[m], a3[m], b2, b3);
                }
            }
        }
        __syncthreads();
    }

    const int g = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int m = 0; m < 2; m++) {
        const int ta = t0 + wm * 32 + m * 16 + g;
        const int tb = ta + 8;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const int r = r0 + wn * 32 + n * 8 + 2 * tig;
            if (r < rows) {
                if (ta < T) *(float2*)(Y + (size_t)ta * ldy + r) = make_float2(acc[m][n][0], acc[m][n][1]);
                if (tb < T) *(float2*)(Y + (size_t)tb * ldy + r) = make_float2(acc[m][n][2], acc[m][n][3]);
            }
        }
    }
}

// 128 rows x 128 tokens per block, K step 32, 256 threads with 8 x 8 outputs each (exact fp32 fallback for --no-quant)
// WT 0: C12, 1: MXFP8, 2: BF16. rows % 4 == 0, K % 32 == 0, ldy % 4 == 0.
constexpr int GB_M = 128, GB_N = 128, GB_K = 32;
template <int WT>
__global__ void __launch_bounds__(256, 2) k_gemm(GW W, int rows, int K, const float* __restrict__ X, int ldx,
                                                 float* __restrict__ Y, int ldy, int T) {
    __shared__ __align__(16) float As[GB_K][GB_M];
    __shared__ __align__(16) float Bs[GB_K][GB_N];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * GB_M, t0 = blockIdx.y * GB_N;
    const int lr = tid & 127, half = tid >> 7;  // loader: row / token lr, K offsets [half * 16, +16)
    const size_t row = (size_t)min(r0 + lr, rows - 1);
    const bool tv = t0 + lr < T;
    const float* xr = X + (size_t)(tv ? t0 + lr : 0) * ldx + half * 16;
    uint4 wa, wb = make_uint4(0, 0, 0, 0);
    uint2 oo = make_uint2(0, 0);
    uint32_t bb = 0;
    float4 xv[4];
    auto gload = [&](int k0) {
        if (WT == 0) {
            wa = *(const uint4*)(W.c.sm + row * K + k0 + half * 16);
            oo = *(const uint2*)(W.c.off + row * (K / 8) + k0 / 8 + half * 2);
            bb = W.c.base[row * (K / 32) + k0 / 32];
        } else if (WT == 1) {
            wa = *(const uint4*)(W.w8 + row * K + k0 + half * 16);
            bb = W.s8[row * (K / 32) + k0 / 32];
        } else {
            wa = *(const uint4*)(W.bf + row * K + k0 + half * 16);
            wb = *(const uint4*)(W.bf + row * K + k0 + half * 16 + 8);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) xv[i] = tv ? *(const float4*)(xr + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto sstore = [&](int k0) {
        float f[16];
        if (WT == 1) {
            const float sc = e8m0f(bb);
            fp8x4(wa.x, f); fp8x4(wa.y, f + 4); fp8x4(wa.z, f + 8); fp8x4(wa.w, f + 12);
#pragma unroll
            for (int j = 0; j < 16; j++) f[j] = __fmul_rn(f[j], sc);
        } else {
            uint4 d0 = wa, d1 = wb;
            if (WT == 0) {
                const int c = k0 / 8 + half * 2;
                d0 = c12_decode(W.c, make_uint2(wa.x, wa.y), oo.x, bb, c);
                d1 = c12_decode(W.c, make_uint2(wa.z, wa.w), oo.y, bb, c + 1);
            }
            const uint32_t u[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int j = 0; j < 8; j++) { f[2 * j] = __uint_as_float(u[j] << 16); f[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u); }
        }
#pragma unroll
        for (int j = 0; j < 16; j++) As[half * 16 + j][lr] = f[j];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            Bs[half * 16 + 4 * i + 0][lr] = xv[i].x;
            Bs[half * 16 + 4 * i + 1][lr] = xv[i].y;
            Bs[half * 16 + 4 * i + 2][lr] = xv[i].z;
            Bs[half * 16 + 4 * i + 3][lr] = xv[i].w;
        }
    };
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
    gload(0);
    for (int k0 = 0; k0 < K; k0 += GB_K) {
        sstore(k0);
        __syncthreads();
        if (k0 + GB_K < K) gload(k0 + GB_K);
#pragma unroll
        for (int k = 0; k < GB_K; k++) {
            const float4 a0 = *(const float4*)&As[k][ty * 4], a1 = *(const float4*)&As[k][64 + ty * 4];
            const float4 b0 = *(const float4*)&Bs[k][tx * 4], b1 = *(const float4*)&Bs[k][64 + tx * 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int t = t0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
        if (t >= T) continue;
#pragma unroll
        for (int ih = 0; ih < 2; ih++) {
            const int r = r0 + ih * 64 + ty * 4;
            if (r < rows) *(float4*)(Y + (size_t)t * ldy + r) = make_float4(acc[ih * 4][j], acc[ih * 4 + 1][j], acc[ih * 4 + 2][j], acc[ih * 4 + 3][j]);
        }
    }
}

// y = MXFP8(clamped_relu2(y)) per 32 rows of each token (the shared / dense FFN up epilogue); a warp per 32 values
__global__ void k_pf_act(float* y, int ld, int rows, int T, int quant) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int nb = rows / 32;
    if (w >= T * nb) return;
    float* p = y + (size_t)(w / nb) * ld + (w % nb) * 32 + lane;
    *p = mxfp8_lane(clamped_relu2(*p), quant);
}

// out = RMSNorm(x) * w over K (the GEMV's RMSNorm prologue: same sums), one block of 256 per row
__global__ void __launch_bounds__(256) k_pf_rms(const float* __restrict__ x, const float* __restrict__ w, float* out, int K) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * K;
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) ss += xr[k] * xr[k];
    ss = block_sum(ss, sh);
    const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)K), EPS));
    for (int k = threadIdx.x; k < K; k += 256) out[(size_t)blockIdx.x * K + k] = __fmul_rn(__fdiv_rn(xr[k], den), w[k]);
}

__global__ void k_pf_embed(const uint16_t* __restrict__ emb, const int* __restrict__ toks, float* X) {
    const int t = blockIdx.x;
    const uint16_t* row = emb + (size_t)toks[t] * DIM;
    float* x = X + (size_t)t * 3 * DIM;
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
        const float v = bf2f(row[d]);
        x[d] = v; x[DIM + d] = v; x[2 * DIM + d] = v;
    }
}

// MTP input rows for the prompt: [norm_e(embed(nxt[t])), norm_h(h_t)] -> MXFP8 (as k_mtp_in, next tokens from an array)
__global__ void __launch_bounds__(1024) k_pf_mtp_in(const uint16_t* __restrict__ emb, const int* __restrict__ nxt,
                                                    const float* __restrict__ hfin, const float* __restrict__ ne,
                                                    const float* __restrict__ nh, float* xq, int quant) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const uint16_t* row = emb + (size_t)nxt[t] * DIM;
    float e[3], h[3], se = 0.f, shh = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int d = threadIdx.x + k * 1024;
        e[k] = bf2f(row[d]);
        h[k] = hfin[(size_t)t * DIM + d];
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

// ---------------------------------------------------------------- routed experts for many tokens
// The host groups the layer's picks (t * TOPK + i) by expert into a list and cuts each expert's run into tiles.
struct PfTile {
    const uint8_t* up;  // the expert's up part (w1, s1 grouped by 4 rows) as this GPU addresses it
    const uint8_t* dn;  // its down part (w2t, s2t)
    int start;          // first list entry of the tile
    int n;              // picks (<= PF_TT)
    int row;            // their first row in the activation buffer
    int pad;
};
constexpr int PF_TT = 16, PF_RB = 4;  // picks per tile; 32-row blocks per up block
constexpr int PF_XS = LAT / 32 * 33;  // one pick's latent in shared memory (32-blocks padded to 33)

__device__ __forceinline__ void st_h(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_h(uint16_t* p, float v) { *p = (uint16_t)(__float_as_uint(v) >> 16); }  // exact for MXFP8
__device__ __forceinline__ float ld_h(float v) { return v; }
__device__ __forceinline__ float ld_h(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// up projection + clamped squared ReLU + MXFP8 for a tile's picks; grid (tiles, HID / 32 / PF_RB), block 256, dynamic
// shared memory PF_TT * PF_XS floats. Per pick the same arithmetic as up_rows32 (bit-identical activations).
template <typename HT>
__global__ void __launch_bounds__(256) k_pf_up(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                               const float* __restrict__ latq, HT* Ph, int quant) {
    extern __shared__ float xs[];
    __shared__ float ys[PF_TT][32];
    __shared__ float lut[16];
    const PfTile tl = tiles[blockIdx.x];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    for (int k = 0; k < tl.n; k++) {
        const float* src = latq + (size_t)(list[tl.start + k] / TOPK) * LAT;
        for (int i = threadIdx.x; i < LAT; i += 256) xs[k * PF_XS + (i >> 5) * 33 + (i & 31)] = src[i];
    }
    __syncthreads();
    for (int q = 0; q < PF_RB; q++) {
        const int rb = blockIdx.y * PF_RB + q;
        const int row0 = rb * 32 + warp * 4;
        float acc[4][PF_TT];
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int k = 0; k < PF_TT; k++) acc[r][k] = 0.f;
        if (lane < 24) {
            uint32_t w[4][4];
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint4 v = ld_stream(tl.up + (size_t)(row0 + r) * (LAT / 2) + lane * 16);
                w[r][0] = v.x; w[r][1] = v.y; w[r][2] = v.z; w[r][3] = v.w;
                sc[r] = e8m0f(tl.up[EX_W1 + ((size_t)(row0 >> 2) * (LAT / 32) + lane) * 4 + r]);
            }
            const float* xb = xs + lane * 33;
#pragma unroll
            for (int c = 0; c < 4; c++) {  // word c = elements 8c .. 8c + 7 (byte b: 2b low nibble, 2b + 1 high)
                float wf[4][8];
#pragma unroll
                for (int r = 0; r < 4; r++)
#pragma unroll
                    for (int b = 0; b < 4; b++) {
                        const uint32_t by = (w[r][c] >> (8 * b)) & 0xFF;
                        wf[r][2 * b] = lut[by & 15];
                        wf[r][2 * b + 1] = lut[by >> 4];
                    }
#pragma unroll
                for (int k = 0; k < PF_TT; k++) {
                    if (k < tl.n) {
                        const float* xk = xb + k * PF_XS + c * 8;
                        float xv[8];
#pragma unroll
                        for (int j = 0; j < 8; j++) xv[j] = xk[j];
#pragma unroll
                        for (int r = 0; r < 4; r++)
#pragma unroll
                            for (int j = 0; j < 8; j++) acc[r][k] = fmaf(wf[r][j], xv[j], acc[r][k]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int k = 0; k < PF_TT; k++) acc[r][k] = __fmul_rn(acc[r][k], sc[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int k = 0; k < PF_TT; k++)
                if (k < tl.n) {
                    const float v = warp_sum(acc[r][k]);
                    if (lane == 0) ys[k][warp * 4 + r] = v;
                }
        __syncthreads();
        for (int k = warp; k < tl.n; k += 8)
            st_h(Ph + (size_t)(tl.row + k) * HID + rb * 32 + lane, mxfp8_lane(clamped_relu2(ys[k][lane]), quant));
        __syncthreads();
    }
}

// down projection for a tile's picks: z[pick][o] = sum over 32-blocks b of 2^s2(b, o) * sum_j h[b * 32 + j] w2(j, o)
// (j ascending, then b ascending: the order of k_exp_down within a block). grid (tiles, LAT / 64), block 64: thread =
// 4 outputs x 4 picks; the next block's loads are issued before the current block's FMAs.
template <typename HT>
__global__ void __launch_bounds__(64) k_pf_down(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                                const HT* __restrict__ Ph, float* __restrict__ Pz) {
    __shared__ __align__(16) float wd[32][64];
    __shared__ __align__(16) float hs[32][PF_TT + 4];
    __shared__ float scs[64];
    __shared__ float lut[16];
    const PfTile tl = tiles[blockIdx.x];
    const int tid = threadIdx.x, og = tid & 15, kg = tid >> 4;
    const int o0 = blockIdx.y * 64;
    if (tid < 16) lut[tid] = c_e2m1[tid];
    const uint8_t* w2 = tl.dn;
    const uint8_t* s2 = w2 + EX_W2;
    uint32_t wr[4];
    HT hr[8];
    uint32_t sr;
    auto gload = [&](int b) {
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int i = tid + 64 * m;  // row j = i >> 3, word i & 7 (outputs (i & 7) * 8 .. + 8)
            wr[m] = *(const uint32_t*)(w2 + (size_t)(b * 32 + (i >> 3)) * (LAT / 2) + o0 / 2 + (i & 7) * 4);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int i = tid + 64 * m, k = i >> 5, j = i & 31;
            hr[m] = k < tl.n ? Ph[(size_t)(tl.row + k) * HID + b * 32 + j] : (HT)0;
        }
        sr = s2[(size_t)b * LAT + o0 + tid];
    };
    float out[4][4];
#pragma unroll
    for (int o = 0; o < 4; o++)
#pragma unroll
        for (int k = 0; k < 4; k++) out[o][k] = 0.f;
    __syncthreads();
    gload(0);
    for (int b = 0; b < HID / 32; b++) {
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int i = tid + 64 * m, j = i >> 3, c = (i & 7) * 8;
            float f[8];
#pragma unroll
            for (int q = 0; q < 8; q++) f[q] = lut[(wr[m] >> (4 * q)) & 15];
            *(float4*)&wd[j][c] = make_float4(f[0], f[1], f[2], f[3]);
            *(float4*)&wd[j][c + 4] = make_float4(f[4], f[5], f[6], f[7]);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int i = tid + 64 * m;
            hs[i & 31][i >> 5] = ld_h(hr[m]);
        }
        scs[tid] = e8m0f(sr);
        __syncthreads();
        if (b + 1 < HID / 32) gload(b + 1);
        float acc[4][4];
#pragma unroll
        for (int o = 0; o < 4; o++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[o][k] = 0.f;
#pragma unroll 8
        for (int j = 0; j < 32; j++) {
            const float4 w4 = *(const float4*)&wd[j][og * 4];
            const float4 h4 = *(const float4*)&hs[j][kg * 4];
            const float wv[4] = {w4.x, w4.y, w4.z, w4.w}, hv[4] = {h4.x, h4.y, h4.z, h4.w};
#pragma unroll
            for (int o = 0; o < 4; o++)
#pragma unroll
                for (int k = 0; k < 4; k++) acc[o][k] = fmaf(wv[o], hv[k], acc[o][k]);
        }
#pragma unroll
        for (int o = 0; o < 4; o++) {
            const float s = scs[og * 4 + o];
#pragma unroll
            for (int k = 0; k < 4; k++) out[o][k] = fmaf(acc[o][k], s, out[o][k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int kk = kg * 4 + k;
        if (kk < tl.n)
            *(float4*)(Pz + (size_t)list[tl.start + kk] * LAT + o0 + og * 4) = make_float4(out[0][k], out[1][k], out[2][k], out[3][k]);
    }
}

// routed[t][o] = sum_i w[t][i] * z[t][i][o], i ascending (expert ids ascending; as k_exp_combine)
__global__ void __launch_bounds__(LAT) k_pf_combine(const float* __restrict__ Pz, const float* __restrict__ w, float* routed) {
    const int t = blockIdx.x, o = threadIdx.x;
    float acc = 0.f;
    for (int i = 0; i < TOPK; i++) acc = __fadd_rn(acc, __fmul_rn(w[t * TOPK + i], Pz[((size_t)t * TOPK + i) * LAT + o]));
    routed[(size_t)t * LAT + o] = acc;
}

// ---------------------------------------------------------------- Tensor Core routed experts (quant=1, exact for MXFP4 x MXFP8)
// Every e2m1 weight and every MXFP8 activation is bit-exact in BF16. Tile = up to 32 picks (PF_TT_TC) x 128 rows/outputs.
constexpr int PF_TT_TC = 32;
__constant__ uint16_t c_e2m1_bf16[16] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0
};

// up projection + clamped squared ReLU + MXFP8: grid (tiles, HID / 128), block 128 (4 warps x 32 rows/warp = exact MXFP8 block)
__global__ void __launch_bounds__(128, 4) k_pf_up_tc(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                                     const float* __restrict__ latq, uint16_t* Ph) {
    __shared__ union {
        struct {
            __align__(16) uint16_t Xs[PF_TT_TC][40];
            __align__(16) uint16_t Ws[128][40];
        } mm;
        float epi[4][16][33];
    } sm;
    __shared__ uint32_t lut2[256];
    __shared__ float sc[128];
    __shared__ int tok_s[PF_TT_TC];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const PfTile tl = tiles[blockIdx.x];
    const int row0 = blockIdx.y * 128;

#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * 128;
        lut2[idx] = (uint32_t)c_e2m1_bf16[idx & 15] | ((uint32_t)c_e2m1_bf16[idx >> 4] << 16);
    }
    if (tid < PF_TT_TC) tok_s[tid] = tid < tl.n ? (list[tl.start + tid] / TOPK) : -1;
    __syncthreads();

    const int m_cnt = tl.n > 16 ? 2 : 1;
    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[m][n][q] = 0.f;

    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int wr0 = warp * 32;
    const int tig = lane & 3;
    const int w_r = row0 + tid;
    const uint8_t* w1_row = tl.up + (size_t)w_r * (LAT / 2);
    const uint8_t* s1_row = tl.up + EX_W1 + (size_t)(w_r >> 2) * (LAT / 32) * 4 + (w_r & 3);
    const int x_k = tid >> 2, x_q = tid & 3;
    const int x_tok = tok_s[x_k];

    uint4 g_wv;
    uint32_t g_sb;
    float4 g_v0 = make_float4(0.f, 0.f, 0.f, 0.f), g_v1 = make_float4(0.f, 0.f, 0.f, 0.f);
    auto gload = [&](int b) {
        if (x_tok >= 0) {
            const float* xp = latq + (size_t)x_tok * LAT + b * 32 + x_q * 8;
            g_v0 = *(const float4*)xp;
            g_v1 = *(const float4*)(xp + 4);
        }
        g_wv = *(const uint4*)(w1_row + b * 16);
        g_sb = s1_row[b * 4];
    };
    gload(0);

    for (int b = 0; b < LAT / 32; b++) {
        uint4 pk;
        pk.x = (__float_as_uint(g_v0.x) >> 16) | (__float_as_uint(g_v0.y) & 0xFFFF0000u);
        pk.y = (__float_as_uint(g_v0.z) >> 16) | (__float_as_uint(g_v0.w) & 0xFFFF0000u);
        pk.z = (__float_as_uint(g_v1.x) >> 16) | (__float_as_uint(g_v1.y) & 0xFFFF0000u);
        pk.w = (__float_as_uint(g_v1.z) >> 16) | (__float_as_uint(g_v1.w) & 0xFFFF0000u);
        *(uint4*)&sm.mm.Xs[x_k][x_q * 8] = pk;
        sc[tid] = e8m0f(g_sb);
        const uint32_t ws[4] = {g_wv.x, g_wv.y, g_wv.z, g_wv.w};
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint32_t w = ws[c];
            uint4 d;
            d.x = lut2[w & 0xFF];
            d.y = lut2[(w >> 8) & 0xFF];
            d.z = lut2[(w >> 16) & 0xFF];
            d.w = lut2[w >> 24];
            *(uint4*)&sm.mm.Ws[tid][c * 8] = d;
        }
        __syncthreads();
        if (b + 1 < LAT / 32) gload(b + 1);

#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 1 && m_cnt == 1) break;
            float blk[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sm.mm.Xs[m * 16 + a_row_off][ks + a_col_off]);
#pragma unroll
                for (int ni = 0; ni < 2; ni++) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &sm.mm.Ws[wr0 + ni * 16 + b_row_off][ks + b_col_off]);
                    mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                    mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                }
            }
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const float s0 = sc[wr0 + n * 8 + 2 * tig];
                const float s1 = sc[wr0 + n * 8 + 2 * tig + 1];
                acc[m][n][0] = fmaf(blk[n][0], s0, acc[m][n][0]);
                acc[m][n][1] = fmaf(blk[n][1], s1, acc[m][n][1]);
                acc[m][n][2] = fmaf(blk[n][2], s0, acc[m][n][2]);
                acc[m][n][3] = fmaf(blk[n][3], s1, acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    // Epilogue: each warp owns 32 contiguous output rows (one exact MXFP8 block) -> no cross-warp sync needed
    const int g = lane >> 2;
#pragma unroll
    for (int m = 0; m < 2; m++) {
        if (m == 1 && m_cnt == 1) break;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            sm.epi[warp][g][n * 8 + 2 * tig]         = acc[m][n][0];
            sm.epi[warp][g][n * 8 + 2 * tig + 1]     = acc[m][n][1];
            sm.epi[warp][g + 8][n * 8 + 2 * tig]     = acc[m][n][2];
            sm.epi[warp][g + 8][n * 8 + 2 * tig + 1] = acc[m][n][3];
        }
        __syncwarp();
        const int kn = min(16, tl.n - m * 16);
        for (int k = 0; k < kn; k++) {
            const float q = mxfp8_lane(clamped_relu2(sm.epi[warp][k][lane]), 1);
            Ph[(size_t)(tl.row + m * 16 + k) * HID + row0 + wr0 + lane] = (uint16_t)(__float_as_uint(q) >> 16);
        }
        __syncwarp();
    }
}

// down projection: grid (tiles, LAT / 128), block 128 (4 warps x 32 outputs/warp).
// Bank-conflict-free uint32 transpose of w2t (2 j-rows x 16 outputs per thread), pipelined loads, skips empty blocks for small tiles.
__global__ void __launch_bounds__(128, 3) k_pf_down_tc(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                                       const uint16_t* __restrict__ Ph, float* __restrict__ Pz) {
    __shared__ __align__(16) uint16_t Hs[PF_TT_TC][40];
    __shared__ __align__(16) uint16_t Ws[128][40];
    __shared__ uint32_t lut2[256];
    __shared__ float sc[128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const PfTile tl = tiles[blockIdx.x];
    const int o0 = blockIdx.y * 128;

#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * 128;
        lut2[idx] = (uint32_t)c_e2m1_bf16[idx & 15] | ((uint32_t)c_e2m1_bf16[idx >> 4] << 16);
    }
    __syncthreads();

    const int m_cnt = tl.n > 16 ? 2 : 1;
    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[m][n][q] = 0.f;

    const uint8_t* w2 = tl.dn;
    const uint8_t* s2 = w2 + EX_W2;
    const int h_k = tid >> 2, h_q = tid & 3;
    const int w_j2 = tid >> 3, w_og = tid & 7;  // 2 consecutive j rows (2*w_j2, 2*w_j2+1) x 16 outputs (w_og*16 .. +15)
    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int wo0 = warp * 32;
    const int tig = lane & 3;

    auto unpack_w = [&](uint2 r0, uint2 r1, uint32_t sb) {
        sc[tid] = e8m0f(sb);
        const int flip = w_og & 1;
        const int kshift = w_og >> 1;
#pragma unroll
        for (int ki = 0; ki < 8; ki++) {
            const int k = (ki + kshift) & 7;  // bank-free across w_og = 0..7
            const uint32_t w0 = (k & 4) ? r0.y : r0.x;
            const uint32_t w1 = (k & 4) ? r1.y : r1.x;
            const int sh = 8 * (k & 3);
            const uint32_t p0 = lut2[(w0 >> sh) & 0xFF];
            const uint32_t p1 = lut2[(w1 >> sh) & 0xFF];
            const uint32_t lo = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
            const uint32_t hi = (p0 >> 16) | (p1 & 0xFFFF0000u);
            const int o = w_og * 16 + k * 2;
            *(uint32_t*)&Ws[o + flip][2 * w_j2]     = flip ? hi : lo;
            *(uint32_t*)&Ws[o + (flip ^ 1)][2 * w_j2] = flip ? lo : hi;
        }
    };

    if (tl.n <= 8) {
        // Small tile: whole 32-blocks of Ph can be zero -> skip w2t loads & MMAs for empty blocks
        for (int b = 0; b < HID / 32; b++) {
            uint4 hv = make_uint4(0, 0, 0, 0);
            if (h_k < tl.n) hv = *(const uint4*)(Ph + (size_t)(tl.row + h_k) * HID + b * 32 + h_q * 8);
            *(uint4*)&Hs[h_k][h_q * 8] = hv;
            if (!__syncthreads_or((hv.x | hv.y | hv.z | hv.w) != 0)) continue;
            const uint2 r0 = *(const uint2*)(w2 + (size_t)(b * 32 + 2 * w_j2) * (LAT / 2) + o0 / 2 + w_og * 8);
            const uint2 r1 = *(const uint2*)(w2 + (size_t)(b * 32 + 2 * w_j2 + 1) * (LAT / 2) + o0 / 2 + w_og * 8);
            unpack_w(r0, r1, s2[(size_t)b * LAT + o0 + tid]);
            __syncthreads();
            float blk[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &Hs[a_row_off][ks + a_col_off]);
#pragma unroll
                for (int ni = 0; ni < 2; ni++) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &Ws[wo0 + ni * 16 + b_row_off][ks + b_col_off]);
                    mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                    mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                }
            }
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const float s0 = sc[wo0 + n * 8 + 2 * tig];
                const float s1 = sc[wo0 + n * 8 + 2 * tig + 1];
                acc[0][n][0] = fmaf(blk[n][0], s0, acc[0][n][0]);
                acc[0][n][1] = fmaf(blk[n][1], s1, acc[0][n][1]);
                acc[0][n][2] = fmaf(blk[n][2], s0, acc[0][n][2]);
                acc[0][n][3] = fmaf(blk[n][3], s1, acc[0][n][3]);
            }
            __syncthreads();
        }
    } else {
        // Large tile: 2-barrier pipelined loop overlapping next block's global loads with current block's MMAs
        uint4 g_hv = make_uint4(0, 0, 0, 0);
        uint2 g_r0, g_r1;
        uint32_t g_sb;
        auto gload = [&](int b) {
            if (h_k < tl.n) g_hv = *(const uint4*)(Ph + (size_t)(tl.row + h_k) * HID + b * 32 + h_q * 8);
            g_r0 = *(const uint2*)(w2 + (size_t)(b * 32 + 2 * w_j2) * (LAT / 2) + o0 / 2 + w_og * 8);
            g_r1 = *(const uint2*)(w2 + (size_t)(b * 32 + 2 * w_j2 + 1) * (LAT / 2) + o0 / 2 + w_og * 8);
            g_sb = s2[(size_t)b * LAT + o0 + tid];
        };
        gload(0);
        for (int b = 0; b < HID / 32; b++) {
            *(uint4*)&Hs[h_k][h_q * 8] = g_hv;
            unpack_w(g_r0, g_r1, g_sb);
            __syncthreads();
            if (b + 1 < HID / 32) gload(b + 1);
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 1 && m_cnt == 1) break;
                float blk[4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &Hs[m * 16 + a_row_off][ks + a_col_off]);
#pragma unroll
                    for (int ni = 0; ni < 2; ni++) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &Ws[wo0 + ni * 16 + b_row_off][ks + b_col_off]);
                        mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                        mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float s0 = sc[wo0 + n * 8 + 2 * tig];
                    const float s1 = sc[wo0 + n * 8 + 2 * tig + 1];
                    acc[m][n][0] = fmaf(blk[n][0], s0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(blk[n][1], s1, acc[m][n][1]);
                    acc[m][n][2] = fmaf(blk[n][2], s0, acc[m][n][2]);
                    acc[m][n][3] = fmaf(blk[n][3], s1, acc[m][n][3]);
                }
            }
            __syncthreads();
        }
    }

    const int g = lane >> 2;
#pragma unroll
    for (int m = 0; m < 2; m++) {
        if (m == 1 && m_cnt == 1) break;
        const int ka = m * 16 + g, kb = ka + 8;
        const int pa = ka < tl.n ? list[tl.start + ka] : -1;
        const int pb = kb < tl.n ? list[tl.start + kb] : -1;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const int o = o0 + wo0 + n * 8 + 2 * tig;
            if (pa >= 0) *(float2*)(Pz + (size_t)pa * LAT + o) = make_float2(acc[m][n][0], acc[m][n][1]);
            if (pb >= 0) *(float2*)(Pz + (size_t)pb * LAT + o) = make_float2(acc[m][n][2], acc[m][n][3]);
        }
    }
}

// ---------------------------------------------------------------- 64-pick Tensor Core expert kernels (256 threads = 2x4 warps)
// Half the weight traffic and half the per-thread MXFP4 unpack work for large prompts (n >= 1024).
constexpr int PF_TT_64 = 64;

__global__ void __launch_bounds__(256, 2) k_pf_up_tc64(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                                       const float* __restrict__ latq, uint16_t* Ph) {
    __shared__ union {
        struct {
            __align__(16) uint16_t Xs[PF_TT_64][40];
            __align__(16) uint16_t Ws[128][40];
        } mm;
        float epi[8][16][33];
    } sm;
    __shared__ uint32_t lut2[256];
    __shared__ float sc[128];
    __shared__ int tok_s[PF_TT_64];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // wm in 0..1 (32 picks/warp), wn in 0..3 (32 rows/warp)
    const PfTile tl = tiles[blockIdx.x];
    const int row0 = blockIdx.y * 128;

    lut2[tid] = (uint32_t)c_e2m1_bf16[tid & 15] | ((uint32_t)c_e2m1_bf16[tid >> 4] << 16);
    if (tid < PF_TT_64) tok_s[tid] = tid < tl.n ? (list[tl.start + tid] / TOPK) : -1;
    __syncthreads();

    const int pick_base = wm * 32;
    const int local_n = max(0, min(32, tl.n - pick_base));
    const int m_cnt = local_n > 16 ? 2 : (local_n > 0 ? 1 : 0);

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[m][n][q] = 0.f;

    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int wr0 = wn * 32;
    const int tig = lane & 3;
    // W loader: 256 threads = 128 rows x 2 halves (adjacent 2 threads read 16 contiguous bytes of w1_row and share s1_row)
    const int w_lr = tid >> 1, w_half = tid & 1;
    const int w_r = row0 + w_lr;
    const uint8_t* w1_row = tl.up + (size_t)w_r * (LAT / 2) + w_half * 8;
    const uint8_t* s1_row = tl.up + EX_W1 + (size_t)(w_r >> 2) * (LAT / 32) * 4 + (w_r & 3);
    // X loader: 256 threads = 64 picks x 4 quarters (8 floats/thread)
    const int x_k = tid >> 2, x_q = tid & 3;
    const int x_tok = tok_s[x_k];

    uint2 g_wv;
    uint32_t g_sb = 0;
    float4 g_v0 = make_float4(0.f, 0.f, 0.f, 0.f), g_v1 = make_float4(0.f, 0.f, 0.f, 0.f);
    auto gload = [&](int b) {
        if (x_tok >= 0) {
            const float* xp = latq + (size_t)x_tok * LAT + b * 32 + x_q * 8;
            g_v0 = *(const float4*)xp;
            g_v1 = *(const float4*)(xp + 4);
        }
        g_wv = *(const uint2*)(w1_row + b * 16);
        if (w_half == 0) g_sb = s1_row[b * 4];
    };
    gload(0);

    for (int b = 0; b < LAT / 32; b++) {
        uint4 pk;
        pk.x = (__float_as_uint(g_v0.x) >> 16) | (__float_as_uint(g_v0.y) & 0xFFFF0000u);
        pk.y = (__float_as_uint(g_v0.z) >> 16) | (__float_as_uint(g_v0.w) & 0xFFFF0000u);
        pk.z = (__float_as_uint(g_v1.x) >> 16) | (__float_as_uint(g_v1.y) & 0xFFFF0000u);
        pk.w = (__float_as_uint(g_v1.z) >> 16) | (__float_as_uint(g_v1.w) & 0xFFFF0000u);
        *(uint4*)&sm.mm.Xs[x_k][x_q * 8] = pk;
        if (w_half == 0) sc[w_lr] = e8m0f(g_sb);
        const uint32_t ws[2] = {g_wv.x, g_wv.y};
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint32_t w = ws[c];
            uint4 d;
            d.x = lut2[w & 0xFF];
            d.y = lut2[(w >> 8) & 0xFF];
            d.z = lut2[(w >> 16) & 0xFF];
            d.w = lut2[w >> 24];
            *(uint4*)&sm.mm.Ws[w_lr][w_half * 16 + c * 8] = d;
        }
        __syncthreads();
        if (b + 1 < LAT / 32) gload(b + 1);

        if (m_cnt > 0) {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 1 && m_cnt == 1) break;
                float blk[4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sm.mm.Xs[pick_base + m * 16 + a_row_off][ks + a_col_off]);
#pragma unroll
                    for (int ni = 0; ni < 2; ni++) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &sm.mm.Ws[wr0 + ni * 16 + b_row_off][ks + b_col_off]);
                        mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                        mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float s0 = sc[wr0 + n * 8 + 2 * tig];
                    const float s1 = sc[wr0 + n * 8 + 2 * tig + 1];
                    acc[m][n][0] = fmaf(blk[n][0], s0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(blk[n][1], s1, acc[m][n][1]);
                    acc[m][n][2] = fmaf(blk[n][2], s0, acc[m][n][2]);
                    acc[m][n][3] = fmaf(blk[n][3], s1, acc[m][n][3]);
                }
            }
        }
        __syncthreads();
    }

    if (m_cnt > 0) {
        const int g = lane >> 2;
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 1 && m_cnt == 1) break;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                sm.epi[warp][g][n * 8 + 2 * tig]         = acc[m][n][0];
                sm.epi[warp][g][n * 8 + 2 * tig + 1]     = acc[m][n][1];
                sm.epi[warp][g + 8][n * 8 + 2 * tig]     = acc[m][n][2];
                sm.epi[warp][g + 8][n * 8 + 2 * tig + 1] = acc[m][n][3];
            }
            __syncwarp();
            const int kn = min(16, local_n - m * 16);
            for (int k = 0; k < kn; k++) {
                const float q = mxfp8_lane(clamped_relu2(sm.epi[warp][k][lane]), 1);
                Ph[(size_t)(tl.row + pick_base + m * 16 + k) * HID + row0 + wr0 + lane] = (uint16_t)(__float_as_uint(q) >> 16);
            }
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_pf_down_tc64(const PfTile* __restrict__ tiles, const int* __restrict__ list,
                                                         const uint16_t* __restrict__ Ph, float* __restrict__ Pz) {
    __shared__ __align__(16) uint16_t Hs[PF_TT_64][40];
    __shared__ __align__(16) uint16_t Ws[128][40];
    __shared__ uint32_t lut2[256];
    __shared__ float sc[128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const PfTile tl = tiles[blockIdx.x];
    const int o0 = blockIdx.y * 128;

    lut2[tid] = (uint32_t)c_e2m1_bf16[tid & 15] | ((uint32_t)c_e2m1_bf16[tid >> 4] << 16);
    __syncthreads();

    const int pick_base = wm * 32;
    const int local_n = max(0, min(32, tl.n - pick_base));
    const int m_cnt = local_n > 16 ? 2 : (local_n > 0 ? 1 : 0);

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[m][n][q] = 0.f;

    const uint8_t* w2 = tl.dn;
    const uint8_t* s2 = w2 + EX_W2;
    const int h_k = tid >> 2, h_q = tid & 3;
    // 256 threads = 16 j-pairs (2*w_j2, 2*w_j2+1) x 16 output groups (8 outputs = 4 bytes/row)
    const int w_j2 = tid >> 4, w_og = tid & 15;
    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int wo0 = wn * 32;
    const int tig = lane & 3;

    auto unpack_w = [&](uint32_t u0, uint32_t u1, uint32_t sb) {
        if (tid < 128) sc[tid] = e8m0f(sb);
        const int flip = w_og & 1;
        const int kshift = (w_og >> 1) & 3;
#pragma unroll
        for (int ki = 0; ki < 4; ki++) {
            const int k = (ki + kshift) & 3;
            const uint32_t p0 = lut2[(u0 >> (8 * k)) & 0xFF];
            const uint32_t p1 = lut2[(u1 >> (8 * k)) & 0xFF];
            const uint32_t lo = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
            const uint32_t hi = (p0 >> 16) | (p1 & 0xFFFF0000u);
            const int o = w_og * 8 + k * 2;
            *(uint32_t*)&Ws[o + flip][2 * w_j2]       = flip ? hi : lo;
            *(uint32_t*)&Ws[o + (flip ^ 1)][2 * w_j2] = flip ? lo : hi;
        }
    };

    if (tl.n <= 8) {
        for (int b = 0; b < HID / 32; b++) {
            uint4 hv = make_uint4(0, 0, 0, 0);
            if (h_k < tl.n) hv = *(const uint4*)(Ph + (size_t)(tl.row + h_k) * HID + b * 32 + h_q * 8);
            *(uint4*)&Hs[h_k][h_q * 8] = hv;
            if (!__syncthreads_or((hv.x | hv.y | hv.z | hv.w) != 0)) continue;
            const uint32_t u0 = *(const uint32_t*)(w2 + (size_t)(b * 32 + 2 * w_j2) * (LAT / 2) + o0 / 2 + w_og * 4);
            const uint32_t u1 = *(const uint32_t*)(w2 + (size_t)(b * 32 + 2 * w_j2 + 1) * (LAT / 2) + o0 / 2 + w_og * 4);
            unpack_w(u0, u1, tid < 128 ? s2[(size_t)b * LAT + o0 + tid] : 0u);
            __syncthreads();
            if (m_cnt > 0) {
                float blk[4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &Hs[a_row_off][ks + a_col_off]);
#pragma unroll
                    for (int ni = 0; ni < 2; ni++) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &Ws[wo0 + ni * 16 + b_row_off][ks + b_col_off]);
                        mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                        mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float s0 = sc[wo0 + n * 8 + 2 * tig];
                    const float s1 = sc[wo0 + n * 8 + 2 * tig + 1];
                    acc[0][n][0] = fmaf(blk[n][0], s0, acc[0][n][0]);
                    acc[0][n][1] = fmaf(blk[n][1], s1, acc[0][n][1]);
                    acc[0][n][2] = fmaf(blk[n][2], s0, acc[0][n][2]);
                    acc[0][n][3] = fmaf(blk[n][3], s1, acc[0][n][3]);
                }
            }
            __syncthreads();
        }
    } else {
        uint4 g_hv = make_uint4(0, 0, 0, 0);
        uint32_t g_u0 = 0, g_u1 = 0, g_sb = 0;
        auto gload = [&](int b) {
            if (h_k < tl.n) g_hv = *(const uint4*)(Ph + (size_t)(tl.row + h_k) * HID + b * 32 + h_q * 8);
            g_u0 = *(const uint32_t*)(w2 + (size_t)(b * 32 + 2 * w_j2) * (LAT / 2) + o0 / 2 + w_og * 4);
            g_u1 = *(const uint32_t*)(w2 + (size_t)(b * 32 + 2 * w_j2 + 1) * (LAT / 2) + o0 / 2 + w_og * 4);
            if (tid < 128) g_sb = s2[(size_t)b * LAT + o0 + tid];
        };
        gload(0);
        for (int b = 0; b < HID / 32; b++) {
            *(uint4*)&Hs[h_k][h_q * 8] = g_hv;
            unpack_w(g_u0, g_u1, g_sb);
            __syncthreads();
            if (b + 1 < HID / 32) gload(b + 1);
            if (m_cnt > 0) {
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    if (m == 1 && m_cnt == 1) break;
                    float blk[4][4] = {};
#pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &Hs[pick_base + m * 16 + a_row_off][ks + a_col_off]);
#pragma unroll
                        for (int ni = 0; ni < 2; ni++) {
                            uint32_t b0, b1, b2, b3;
                            ldmatrix_x4(b0, b1, b2, b3, &Ws[wo0 + ni * 16 + b_row_off][ks + b_col_off]);
                            mma_bf16_16816(blk[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                            mma_bf16_16816(blk[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
                        }
                    }
#pragma unroll
                    for (int n = 0; n < 4; n++) {
                        const float s0 = sc[wo0 + n * 8 + 2 * tig];
                        const float s1 = sc[wo0 + n * 8 + 2 * tig + 1];
                        acc[m][n][0] = fmaf(blk[n][0], s0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(blk[n][1], s1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(blk[n][2], s0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(blk[n][3], s1, acc[m][n][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (m_cnt > 0) {
        const int g = lane >> 2;
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 1 && m_cnt == 1) break;
            const int ka = pick_base + m * 16 + g, kb = ka + 8;
            const int pa = ka < tl.n ? list[tl.start + ka] : -1;
            const int pb = kb < tl.n ? list[tl.start + kb] : -1;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const int o = o0 + wo0 + n * 8 + 2 * tig;
                if (pa >= 0) *(float2*)(Pz + (size_t)pa * LAT + o) = make_float2(acc[m][n][0], acc[m][n][1]);
                if (pb >= 0) *(float2*)(Pz + (size_t)pb * LAT + o) = make_float2(acc[m][n][2], acc[m][n][3]);
            }
        }
    }
}

// Scatter CPU-computed expert outputs from mapped pinned host RAM into GPU z[pick * LAT].
// 8 blocks x 192 threads, 4 rows in flight per iteration to hide PCIe latency (~25-30 GB/s).
__global__ void __launch_bounds__(192) k_pf_scatter_z(const float* __restrict__ h_z_cpu, const int* __restrict__ list_cpu,
                                                      float* __restrict__ z, int ncpu) {
    const int tid = threadIdx.x;  // 0..191 = LAT/4 float4s per row
    const int stride = gridDim.x;
    for (int r0 = blockIdx.x; r0 < ncpu; r0 += 4 * stride) {
        int pk[4];
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int r = r0 + u * stride;
            if (r < ncpu) {
                pk[u] = list_cpu[r];
                v[u] = ((const float4*)(h_z_cpu + (size_t)r * LAT))[tid];
            } else pk[u] = -1;
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            if (pk[u] >= 0) ((float4*)(z + (size_t)pk[u] * LAT))[tid] = v[u];
        }
    }
}

// Fast PCIe zero-copy staging kernel (8 blocks x 256 threads, 4 x uint4 in flight -> ~25-35 GB/s without host sync)
// Copies masks [nrows * 128 u32], offs [nrows i32], vals [*h_tot u16], and *d_tot from mapped host RAM into GPU 0 VRAM.
__global__ void __launch_bounds__(256) k_pf_stage_sparse(const uint32_t* __restrict__ h_mask, const int* __restrict__ h_off,
                                                         const uint16_t* __restrict__ h_val, const int* __restrict__ h_tot,
                                                         uint32_t* __restrict__ d_mask, int* __restrict__ d_off,
                                                         uint16_t* __restrict__ d_val, int* __restrict__ d_tot,
                                                         int nrows, int val_cap) {
    const int T = gridDim.x * blockDim.x;
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int htot = *h_tot;
    if (idx0 == 0) *d_tot = htot;
    auto copy_u4 = [&](const void* srcp, void* dstp, int n16) {
        const uint4* src = (const uint4*)srcp;
        uint4* dst = (uint4*)dstp;
        for (int i = idx0; i < n16; i += 4 * T) {
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) v[u] = (i + u * T < n16) ? src[i + u * T] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * T < n16) dst[i + u * T] = v[u];
        }
    };
    copy_u4(h_mask, d_mask, nrows * 32);  // nrows * 128 u32 = nrows * 32 u4
    for (int i = idx0; i < nrows; i += T) d_off[i] = h_off[i];
    const int tot = min(htot, val_cap);
    copy_u4(h_val, d_val, (tot + 7) >> 3);  // tot u16 = ceil(tot / 8) u4
}

// Fast PCIe D2H push kernel on GPU 1 (4 blocks x 256 threads, 4 x uint4 writes -> saturates PCIe x4 without host sync)
// Pushes packed sparse buffers from GPU 1 VRAM into mapped pinned host RAM.
__global__ void __launch_bounds__(256) k_pf_push_sparse(const uint32_t* __restrict__ d_mask, const int* __restrict__ d_off,
                                                        const uint16_t* __restrict__ d_val, const int* __restrict__ d_cnt,
                                                        uint32_t* __restrict__ h_mask, int* __restrict__ h_off,
                                                        uint16_t* __restrict__ h_val, int* __restrict__ h_tot,
                                                        int nrows, int d_val_cap) {
    const int T = gridDim.x * blockDim.x;
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = *d_cnt;
    if (idx0 == 0) *h_tot = tot;
    auto copy_u4 = [&](const void* srcp, void* dstp, int n16) {
        const uint4* src = (const uint4*)srcp;
        uint4* dst = (uint4*)dstp;
        for (int i = idx0; i < n16; i += 4 * T) {
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) v[u] = (i + u * T < n16) ? src[i + u * T] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * T < n16) dst[i + u * T] = v[u];
        }
    };
    copy_u4(d_mask, h_mask, nrows * 32);
    for (int i = idx0; i < nrows; i += T) h_off[i] = d_off[i];
    const int ncopy = min(tot, d_val_cap);
    copy_u4(d_val, h_val, (ncopy + 7) >> 3);
}

// ---------------------------------------------------------------- sparse GPU 1 <-> GPU 0 activation packing (~4.8x smaller)
// Pack np rows of HID (4096) BF16 into per-32-block bitmasks [row][128] + compacted nonzero values (exact, 100% lossless).
// Writes to GPU 1 VRAM (fallback to h_vals if past d_val_cap) for full VRAM speed. grid np, block 256.
__global__ void __launch_bounds__(256) k_pf_pack_sparse(const uint16_t* __restrict__ h1, int row_base,
                                                        uint32_t* __restrict__ masks, int* __restrict__ offs,
                                                        uint16_t* __restrict__ d_vals, uint16_t* __restrict__ h_vals,
                                                        int d_val_cap, int* __restrict__ cnt_dev) {
    __shared__ uint32_t msk[128];
    __shared__ uint16_t bcnt[128], boff[128];
    __shared__ uint16_t comp[HID + 2];
    __shared__ int tot_s, row_off_s;
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* src = h1 + (size_t)r * HID;
    for (int b = warp; b < 128; b += 8) {
        const uint16_t v = src[b * 32 + lane];
        const uint32_t m = __ballot_sync(0xffffffffu, (v & 0x7FFFu) != 0);
        if (lane == 0) { msk[b] = m; bcnt[b] = (uint16_t)__popc(m); }
    }
    __syncthreads();
    if (warp == 0) {
        const int c0 = bcnt[4 * lane + 0], c1 = bcnt[4 * lane + 1], c2 = bcnt[4 * lane + 2], c3 = bcnt[4 * lane + 3];
        const int s = c0 + c1 + c2 + c3;
        int inc = s;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += v;
        }
        const int base = inc - s;
        boff[4 * lane + 0] = (uint16_t)base;
        boff[4 * lane + 1] = (uint16_t)(base + c0);
        boff[4 * lane + 2] = (uint16_t)(base + c0 + c1);
        boff[4 * lane + 3] = (uint16_t)(base + c0 + c1 + c2);
        if (lane == 31) {
            tot_s = inc;
            const int padded = (inc + 1) & ~1;  // even-aligned for coalesced uint32 stores/loads
            const int ro = atomicAdd(cnt_dev, padded);
            row_off_s = ro;
            offs[row_base + r] = ro;
            comp[inc] = 0;
        }
    }
    __syncthreads();
    for (int b = warp; b < 128; b += 8) {
        const uint32_t m = msk[b];
        if (m) {
            const uint16_t v = src[b * 32 + lane];
            if (m & (1u << lane)) {
                const int idx = (int)boff[b] + __popc(m & ((1u << lane) - 1u));
                comp[idx] = v;
            }
        }
    }
    __syncthreads();
    if (tid < 128) masks[(size_t)(row_base + r) * 128 + tid] = msk[tid];
    const int ro = row_off_s, npairs = (tot_s + 1) >> 1;
    uint16_t* base_v = (ro + npairs * 2 <= d_val_cap) ? d_vals : h_vals;
    uint32_t* dst32 = (uint32_t*)(base_v + (size_t)ro);
    const uint32_t* src32 = (const uint32_t*)comp;
    for (int i = tid; i < npairs; i += 256) dst32[i] = src32[i];
}

// Unpack np rows from GPU 0 VRAM (or mapped fallback if overflowed val_cap) into dense buffer h [np][HID]. grid np, block 256.
__global__ void __launch_bounds__(256) k_pf_unpack_sparse(const uint32_t* __restrict__ masks, const int* __restrict__ offs,
                                                          const uint16_t* __restrict__ d_vals, const uint16_t* __restrict__ h_vals,
                                                          const int* __restrict__ d_tot, int val_cap,
                                                          uint16_t* __restrict__ h, int row_base) {
    __shared__ uint32_t msk[128];
    __shared__ uint16_t bcnt[128], boff[128];
    __shared__ uint16_t comp[HID + 2];
    __shared__ int tot_s, row_off_s;
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* vals = (*d_tot <= val_cap) ? d_vals : h_vals;
    if (tid < 128) {
        const uint32_t m = masks[(size_t)(row_base + r) * 128 + tid];
        msk[tid] = m;
        bcnt[tid] = (uint16_t)__popc(m);
    }
    if (tid == 0) row_off_s = offs[row_base + r];
    __syncthreads();
    if (warp == 0) {
        const int c0 = bcnt[4 * lane + 0], c1 = bcnt[4 * lane + 1], c2 = bcnt[4 * lane + 2], c3 = bcnt[4 * lane + 3];
        const int s = c0 + c1 + c2 + c3;
        int inc = s;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += v;
        }
        const int base = inc - s;
        boff[4 * lane + 0] = (uint16_t)base;
        boff[4 * lane + 1] = (uint16_t)(base + c0);
        boff[4 * lane + 2] = (uint16_t)(base + c0 + c1);
        boff[4 * lane + 3] = (uint16_t)(base + c0 + c1 + c2);
        if (lane == 31) tot_s = inc;
    }
    __syncthreads();
    const int ro = row_off_s, npairs = (tot_s + 1) >> 1;
    const uint32_t* src32 = (const uint32_t*)(vals + (size_t)ro);
    uint32_t* dst32 = (uint32_t*)comp;
    for (int i = tid; i < npairs; i += 256) dst32[i] = src32[i];
    __syncthreads();
    uint16_t* dst = h + (size_t)r * HID;
    for (int b = warp; b < 128; b += 8) {
        const uint32_t m = msk[b];
        uint16_t v = 0;
        if (m & (1u << lane)) v = comp[(int)boff[b] + __popc(m & ((1u << lane) - 1u))];
        dst[b * 32 + lane] = v;
    }
}

// ---------------------------------------------------------------- Flash-MQA BF16 Tensor Core prefill attention (quant=1)
// 2 query tokens per block (each token = 16 heads = 1 MMA M-tile), 8 warps = 2 tokens x 4 dim-warps (64 dims/warp).
// Eliminates split-K part_o traffic and k_mqa_combine; fuses MXFP8 output quantization into attq. grid ceil(cnt/2), block 256.
__global__ void __launch_bounds__(256) k_pf_mqa_attn(const float* __restrict__ qkv, const float* __restrict__ Kc,
                                                     const float* __restrict__ Vc, float* __restrict__ attq,
                                                     int pos0, int cnt) {
    __shared__ union {
        __align__(16) uint16_t Qs[2][NQH][HD + 8];
        __align__(16) uint16_t Ks[32][HD + 8];
        __align__(16) uint16_t Vs[HD][40];
    } kv;
    __shared__ float Ss[2][4][NQH][32];
    __shared__ __align__(16) uint16_t Ps[2][NQH][40];
    __shared__ float ms[2][NQH], ls[2][NQH], corr[2][NQH];

    const int t_blk = blockIdx.x * 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wt = warp >> 2, wd = warp & 3;  // wt in 0..1 (token), wd in 0..3 (64 dims)
    const int d0 = wd * 64;
    const int max_q_pos = pos0 + min(cnt - 1, t_blk + 1);

    // Load Q for 2 tokens (2 * 16 * 256 = 8192 floats = 32 floats/thread), pre-scaled by 1/16
    {
        const int row = tid >> 3;  // 0..31 -> token = row >> 4, head = row & 15
        const int tq = t_blk + (row >> 4), hh = row & 15;
        const int dg = (tid & 7) * 32;
        if (tq < cnt) {
            const float* qp = qkv + (size_t)tq * QKV + hh * HD + dg;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float4 a = *(const float4*)(qp + c * 8);
                const float4 b = *(const float4*)(qp + c * 8 + 4);
                uint4 pk;
                pk.x = pack_bf16x2(__fmul_rn(a.x, 0.0625f), __fmul_rn(a.y, 0.0625f));
                pk.y = pack_bf16x2(__fmul_rn(a.z, 0.0625f), __fmul_rn(a.w, 0.0625f));
                pk.z = pack_bf16x2(__fmul_rn(b.x, 0.0625f), __fmul_rn(b.y, 0.0625f));
                pk.w = pack_bf16x2(__fmul_rn(b.z, 0.0625f), __fmul_rn(b.w, 0.0625f));
                *(uint4*)&kv.Qs[row >> 4][hh][dg + c * 8] = pk;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; c++) *(uint4*)&kv.Qs[row >> 4][hh][dg + c * 8] = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 2 * NQH) { ms[tid >> 4][tid & 15] = -INFINITY; ls[tid >> 4][tid & 15] = 0.f; }
    __syncthreads();

    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int g = lane >> 2, tig = lane & 3;

    // Keep this warp's Q[16][64] in registers permanently
    uint32_t q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++)
        ldmatrix_x4(q0[ks], q1[ks], q2[ks], q3[ks], &kv.Qs[wt][a_row_off][d0 + ks * 16 + a_col_off]);
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int q = 0; q < 4; q++) O[n][q] = 0.f;

    for (int k0 = 0; k0 <= max_q_pos; k0 += 32) {
        // Load Kc[k0..k0+31][0..255] -> exact BF16 in kv.Ks
        {
            const int kl = tid >> 3, dg = (tid & 7) * 32;
            if (k0 + kl <= max_q_pos) {
                const float* kp = Kc + (size_t)(k0 + kl) * HD + dg;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const float4 a = *(const float4*)(kp + c * 8);
                    const float4 b = *(const float4*)(kp + c * 8 + 4);
                    uint4 pk;
                    pk.x = (__float_as_uint(a.x) >> 16) | (__float_as_uint(a.y) & 0xFFFF0000u);
                    pk.y = (__float_as_uint(a.z) >> 16) | (__float_as_uint(a.w) & 0xFFFF0000u);
                    pk.z = (__float_as_uint(b.x) >> 16) | (__float_as_uint(b.y) & 0xFFFF0000u);
                    pk.w = (__float_as_uint(b.z) >> 16) | (__float_as_uint(b.w) & 0xFFFF0000u);
                    *(uint4*)&kv.Ks[kl][dg + c * 8] = pk;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; c++) *(uint4*)&kv.Ks[kl][dg + c * 8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // S_part[16][32] = Q_wd[16][64] * K_wd[32][64]^T
        float sp[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Ks[ni * 16 + b_row_off][d0 + ks * 16 + b_col_off]);
                mma_bf16_16816(sp[ni * 2 + 0], q0[ks], q1[ks], q2[ks], q3[ks], b0, b1);
                mma_bf16_16816(sp[ni * 2 + 1], q0[ks], q1[ks], q2[ks], q3[ks], b2, b3);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; n++) {
            Ss[wt][wd][g][n * 8 + 2 * tig]         = sp[n][0];
            Ss[wt][wd][g][n * 8 + 2 * tig + 1]     = sp[n][1];
            Ss[wt][wd][g + 8][n * 8 + 2 * tig]     = sp[n][2];
            Ss[wt][wd][g + 8][n * 8 + 2 * tig + 1] = sp[n][3];
        }
        __syncthreads();

        // Online softmax across the 32 keys (4 heads per warp)
        {
            const int q_pos = pos0 + t_blk + wt;
            const bool valid = (t_blk + wt < cnt) && (k0 + lane <= q_pos);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int hh = wd * 4 + i;
                const float s = valid ? (Ss[wt][0][hh][lane] + Ss[wt][1][hh][lane] + Ss[wt][2][hh][lane] + Ss[wt][3][hh][lane]) : -INFINITY;
                const float mb = warp_max(s);
                const float mo = ms[wt][hh];
                const float mn = fmaxf(mo, mb);
                const float cf = (mo == -INFINITY) ? 0.f : expf(mo - mn);
                const float p = valid ? expf(s - mn) : 0.f;
                const float lb = warp_sum(p);
                Ps[wt][hh][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                if (lane == 0) {
                    ms[wt][hh] = mn;
                    ls[wt][hh] = fmaf(ls[wt][hh], cf, lb);
                    corr[wt][hh] = cf;
                }
            }
        }
        __syncthreads();

        // Rescale O and load Vc[k0..k0+31][0..255] transposed into kv.Vs[256][40]
        {
            const float c0 = corr[wt][g], c1 = corr[wt][g + 8];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                O[n][0] *= c0; O[n][1] *= c0;
                O[n][2] *= c1; O[n][3] *= c1;
            }
            const int k2 = tid >> 4, dg = (tid & 15) * 16;
            const bool ok0 = (k0 + 2 * k2) <= max_q_pos;
            const bool ok1 = (k0 + 2 * k2 + 1) <= max_q_pos;
            const float* vp0 = ok0 ? (Vc + (size_t)(k0 + 2 * k2) * HD + dg) : nullptr;
            const float* vp1 = ok1 ? (Vc + (size_t)(k0 + 2 * k2 + 1) * HD + dg) : nullptr;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 a = vp0 ? *(const float4*)(vp0 + q * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 b = vp1 ? *(const float4*)(vp1 + q * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 0][2 * k2] = (__float_as_uint(a.x) >> 16) | (__float_as_uint(b.x) & 0xFFFF0000u);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 1][2 * k2] = (__float_as_uint(a.y) >> 16) | (__float_as_uint(b.y) & 0xFFFF0000u);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 2][2 * k2] = (__float_as_uint(a.z) >> 16) | (__float_as_uint(b.z) & 0xFFFF0000u);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 3][2 * k2] = (__float_as_uint(a.w) >> 16) | (__float_as_uint(b.w) & 0xFFFF0000u);
            }
        }
        __syncthreads();

        // O[16][64] += P[16][32] * V[32][64]
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &Ps[wt][a_row_off][ks + a_col_off]);
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Vs[d0 + ni * 16 + b_row_off][ks + b_col_off]);
                mma_bf16_16816(O[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                mma_bf16_16816(O[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by ls and fuse MXFP8 quantization (2 blocks of 32 dims per warp)
    if (t_blk + wt < cnt) {
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
#pragma unroll
            for (int n = 0; n < 4; n++) {
                Ss[wt][wd][g][n * 8 + 2 * tig]         = O[hf * 4 + n][0];
                Ss[wt][wd][g][n * 8 + 2 * tig + 1]     = O[hf * 4 + n][1];
                Ss[wt][wd][g + 8][n * 8 + 2 * tig]     = O[hf * 4 + n][2];
                Ss[wt][wd][g + 8][n * 8 + 2 * tig + 1] = O[hf * 4 + n][3];
            }
            __syncwarp();
            const int d = d0 + hf * 32 + lane;
            float* outp = attq + (size_t)(t_blk + wt) * NQH * HD + d;
            for (int hh = 0; hh < NQH; hh++) {
                const float v = __fdiv_rn(Ss[wt][wd][hh][lane], ls[wt][hh]);
                outp[hh * HD] = mxfp8_lane(v, 1);
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------- Packed FP8 Flash-MQA & DSA prefill kernels (quant=1)
__device__ __forceinline__ uint32_t f2bf2_exact(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
}

// Batched DSA query LayerNorm -> MXFP8 + weights_proj (4 x 3072 BF16) / sqrt(512). Grid cnt, block 1024.
__global__ void __launch_bounds__(1024) k_pf_dsa_qprep(const float* __restrict__ xa, const float* __restrict__ qn_w,
                                                       const float* __restrict__ qn_b, const uint16_t* __restrict__ wp,
                                                       float* __restrict__ qn_out, float* __restrict__ iw_out,
                                                       int pos0, int min_ctx) {
    const int t = blockIdx.x;
    if (pos0 + t + 1 <= min_ctx) return;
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

__global__ void __launch_bounds__(32) k_pf_dsa_qfp8(float* __restrict__ iq, int pos0, int min_ctx) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (pos0 + t + 1 <= min_ctx) return;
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

// Fused 4-token batched DSA scoring for a tile of tc tokens starting at pos_tile (4x less IKc DRAM traffic!).
// Grid (ceil(max_n / 32), ceil(tc / 4)), block 256.
__global__ void __launch_bounds__(256) k_pf_dsa_score(const float* __restrict__ iq, const float* __restrict__ iw,
                                                      const uint8_t* __restrict__ IKc_q, const uint8_t* __restrict__ IKc_s,
                                                      float* __restrict__ scores, int ld, int pos_tile, int tc, int min_ctx) {
    const int t0 = blockIdx.y * 4;
    const int nt = min(4, tc - t0);
    if (nt <= 0) return;
    const int n_max = pos_tile + t0 + nt;
    if (n_max <= min_ctx) return;
    const int p0 = blockIdx.x * 32;
    if (p0 >= n_max) return;
    __shared__ float sq[4][DSA_NH][IDXD];
    __shared__ float sw[4][DSA_NH];
    const int tid = threadIdx.x;
    for (int i = tid; i < nt * DSA_NH * IDXD; i += 256) {
        const int dt = i / (DSA_NH * IDXD);
        const int rem = i - dt * (DSA_NH * IDXD);
        sq[dt][rem / IDXD][rem % IDXD] = iq[(size_t)(t0 + dt) * DSA_NH * IDXD + rem];
    }
    if (tid < nt * DSA_NH) {
        const int dt = tid / DSA_NH;
        sw[dt][tid % DSA_NH] = iw[(size_t)(t0 + dt) * DSA_NH + (tid % DSA_NH)];
    }
    __syncthreads();
    const int p = p0 + (tid >> 3);
    if (p >= n_max) return;
    const int sub = tid & 7;
    const uint4 kw = *(const uint4*)(IKc_q + (size_t)p * IDXD + sub * 16);
    const float sk = (sub == 0) ? e8m0f(IKc_s[p]) : 0.f;
#pragma unroll
    for (int dt = 0; dt < 4; dt++) {
        if (dt >= nt) break;
        const int t = t0 + dt;
        const int n_t = pos_tile + t + 1;
        if (n_t <= min_ctx || p >= n_t) continue;
        float d[DSA_NH];
#pragma unroll
        for (int h = 0; h < DSA_NH; h++) d[h] = dot16_fp8(kw, &sq[dt][h][sub * 16]);
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
#pragma unroll
            for (int h = 0; h < DSA_NH; h++) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
        }
        if (sub == 0) {
            float acc = 0.f;
#pragma unroll
            for (int h = 0; h < DSA_NH; h++) acc = fmaf(sw[dt][h], fmaxf(__fmul_rn(d[h], sk), 0.f), acc);
            scores[(size_t)t * ld + p] = acc;
        }
    }
}

__global__ void __launch_bounds__(1024) k_pf_dsa_topk(const float* __restrict__ scores, int* __restrict__ sel,
                                                      int* __restrict__ nsel, int ld, int pos_tile, int min_ctx) {
    const int t = blockIdx.x;
    const int n = pos_tile + t + 1;
    if (n <= min_ctx) {
        if (threadIdx.x == 0) nsel[t] = 0;
        return;
    }
    dsa_select_topk(scores + (size_t)t * ld, n, sel + (size_t)t * DSA_TOPK, nsel + t);
}

// Dense Flash-MQA BF16 Tensor Core prefill reading packed FP8 Kc_q/Vc_q (used when pos0+cnt <= 2048 or dense_attn=1).
__global__ void __launch_bounds__(256) k_pf_mqa_attn_fp8(const float* __restrict__ qkv,
                                                         const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
                                                         const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
                                                         float* __restrict__ attq, int pos0, int cnt) {
    __shared__ union {
        __align__(16) uint16_t Qs[2][NQH][HD + 8];
        __align__(16) uint16_t Ks[32][HD + 8];
        __align__(16) uint16_t Vs[HD][40];
    } kv;
    __shared__ float Ss[2][4][NQH][32];
    __shared__ __align__(16) uint16_t Ps[2][NQH][40];
    __shared__ float ms[2][NQH], ls[2][NQH], corr[2][NQH];

    const int t_blk = blockIdx.x * 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wt = warp >> 2, wd = warp & 3;
    const int d0 = wd * 64;
    const int max_q_pos = pos0 + min(cnt - 1, t_blk + 1);

    {
        const int row = tid >> 3;
        const int tq = t_blk + (row >> 4), hh = row & 15;
        const int dg = (tid & 7) * 32;
        if (tq < cnt) {
            const float* qp = qkv + (size_t)tq * QKV + hh * HD + dg;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float4 a = *(const float4*)(qp + c * 8);
                const float4 b = *(const float4*)(qp + c * 8 + 4);
                uint4 pk;
                pk.x = pack_bf16x2(__fmul_rn(a.x, 0.0625f), __fmul_rn(a.y, 0.0625f));
                pk.y = pack_bf16x2(__fmul_rn(a.z, 0.0625f), __fmul_rn(a.w, 0.0625f));
                pk.z = pack_bf16x2(__fmul_rn(b.x, 0.0625f), __fmul_rn(b.y, 0.0625f));
                pk.w = pack_bf16x2(__fmul_rn(b.z, 0.0625f), __fmul_rn(b.w, 0.0625f));
                *(uint4*)&kv.Qs[row >> 4][hh][dg + c * 8] = pk;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; c++) *(uint4*)&kv.Qs[row >> 4][hh][dg + c * 8] = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 2 * NQH) { ms[tid >> 4][tid & 15] = -INFINITY; ls[tid >> 4][tid & 15] = 0.f; }
    __syncthreads();

    const int a_row_off = lane & 15, a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7), b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int g = lane >> 2, tig = lane & 3;

    uint32_t q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++)
        ldmatrix_x4(q0[ks], q1[ks], q2[ks], q3[ks], &kv.Qs[wt][a_row_off][d0 + ks * 16 + a_col_off]);
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int q = 0; q < 4; q++) O[n][q] = 0.f;

    for (int k0 = 0; k0 <= max_q_pos; k0 += 32) {
        {
            const int kl = tid >> 3, dg = (tid & 7) * 32;
            const int grp = dg >> 7;
            if (k0 + kl <= max_q_pos) {
                const int pp = k0 + kl;
                const uint8_t* kp = Kc_q + (size_t)pp * HD + dg;
                const float sk = e8m0f(Kc_s[(size_t)pp * 2 + grp]);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint2 kw = *(const uint2*)(kp + c * 8);
                    float f[8];
                    fp8x4(kw.x, f); fp8x4(kw.y, f + 4);
                    uint4 pk;
                    pk.x = f2bf2_exact(f[0] * sk, f[1] * sk);
                    pk.y = f2bf2_exact(f[2] * sk, f[3] * sk);
                    pk.z = f2bf2_exact(f[4] * sk, f[5] * sk);
                    pk.w = f2bf2_exact(f[6] * sk, f[7] * sk);
                    *(uint4*)&kv.Ks[kl][dg + c * 8] = pk;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; c++) *(uint4*)&kv.Ks[kl][dg + c * 8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Ks[ni * 16 + b_row_off][d0 + ks * 16 + b_col_off]);
                mma_bf16_16816(sp[ni * 2 + 0], q0[ks], q1[ks], q2[ks], q3[ks], b0, b1);
                mma_bf16_16816(sp[ni * 2 + 1], q0[ks], q1[ks], q2[ks], q3[ks], b2, b3);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; n++) {
            Ss[wt][wd][g][n * 8 + 2 * tig]         = sp[n][0];
            Ss[wt][wd][g][n * 8 + 2 * tig + 1]     = sp[n][1];
            Ss[wt][wd][g + 8][n * 8 + 2 * tig]     = sp[n][2];
            Ss[wt][wd][g + 8][n * 8 + 2 * tig + 1] = sp[n][3];
        }
        __syncthreads();

        {
            const int q_pos = pos0 + t_blk + wt;
            const bool valid = (t_blk + wt < cnt) && (k0 + lane <= q_pos);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int hh = wd * 4 + i;
                const float s = valid ? (Ss[wt][0][hh][lane] + Ss[wt][1][hh][lane] + Ss[wt][2][hh][lane] + Ss[wt][3][hh][lane]) : -INFINITY;
                const float mb = warp_max(s);
                const float mo = ms[wt][hh];
                const float mn = fmaxf(mo, mb);
                const float cf = (mo == -INFINITY) ? 0.f : expf(mo - mn);
                const float p = valid ? expf(s - mn) : 0.f;
                const float lb = warp_sum(p);
                Ps[wt][hh][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                if (lane == 0) {
                    ms[wt][hh] = mn;
                    ls[wt][hh] = fmaf(ls[wt][hh], cf, lb);
                    corr[wt][hh] = cf;
                }
            }
        }
        __syncthreads();

        {
            const float c0 = corr[wt][g], c1 = corr[wt][g + 8];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                O[n][0] *= c0; O[n][1] *= c0;
                O[n][2] *= c1; O[n][3] *= c1;
            }
            const int k2 = tid >> 4, dg = (tid & 15) * 16;
            const int grp = dg >> 7;
            const int p0 = k0 + 2 * k2, p1 = p0 + 1;
            const bool ok0 = p0 <= max_q_pos, ok1 = p1 <= max_q_pos;
            const float sv0 = ok0 ? e8m0f(Vc_s[(size_t)p0 * 2 + grp]) : 0.f;
            const float sv1 = ok1 ? e8m0f(Vc_s[(size_t)p1 * 2 + grp]) : 0.f;
            const uint8_t* vp0 = ok0 ? (Vc_q + (size_t)p0 * HD + dg) : nullptr;
            const uint8_t* vp1 = ok1 ? (Vc_q + (size_t)p1 * HD + dg) : nullptr;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float fa[4] = {0.f, 0.f, 0.f, 0.f}, fb[4] = {0.f, 0.f, 0.f, 0.f};
                if (vp0) { fp8x4(*(const uint32_t*)(vp0 + q * 4), fa); }
                if (vp1) { fp8x4(*(const uint32_t*)(vp1 + q * 4), fb); }
                *(uint32_t*)&kv.Vs[dg + q * 4 + 0][2 * k2] = f2bf2_exact(fa[0] * sv0, fb[0] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 1][2 * k2] = f2bf2_exact(fa[1] * sv0, fb[1] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 2][2 * k2] = f2bf2_exact(fa[2] * sv0, fb[2] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 3][2 * k2] = f2bf2_exact(fa[3] * sv0, fb[3] * sv1);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &Ps[wt][a_row_off][ks + a_col_off]);
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Vs[d0 + ni * 16 + b_row_off][ks + b_col_off]);
                mma_bf16_16816(O[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                mma_bf16_16816(O[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    if (t_blk + wt < cnt) {
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
#pragma unroll
            for (int n = 0; n < 4; n++) {
                Ss[wt][wd][g][n * 8 + 2 * tig]         = O[hf * 4 + n][0];
                Ss[wt][wd][g][n * 8 + 2 * tig + 1]     = O[hf * 4 + n][1];
                Ss[wt][wd][g + 8][n * 8 + 2 * tig]     = O[hf * 4 + n][2];
                Ss[wt][wd][g + 8][n * 8 + 2 * tig + 1] = O[hf * 4 + n][3];
            }
            __syncwarp();
            const int d = d0 + hf * 32 + lane;
            float* outp = attq + (size_t)(t_blk + wt) * NQH * HD + d;
            for (int hh = 0; hh < NQH; hh++) {
                const float v = __fdiv_rn(Ss[wt][wd][hh][lane], ls[wt][hh]);
                outp[hh * HD] = mxfp8_lane(v, 1);
            }
            __syncwarp();
        }
    }
}

// Sparse DSA Flash-MQA BF16 Tensor Core prefill reading packed FP8 Kc_q/Vc_q!
// 1 query token per block (grid cnt, block 128 = 4 dim-warps). Attends to 2048 selected indices (or [0..q_pos] if nsel==0).
__global__ void __launch_bounds__(128) k_pf_mqa_attn_fp8_sel(const float* __restrict__ qkv,
                                                             const uint8_t* __restrict__ Kc_q, const uint8_t* __restrict__ Kc_s,
                                                             const uint8_t* __restrict__ Vc_q, const uint8_t* __restrict__ Vc_s,
                                                             const int* __restrict__ sel, const int* __restrict__ nsel,
                                                             float* __restrict__ attq, int pos0) {
    __shared__ union {
        __align__(16) uint16_t Qs[NQH][HD + 8];
        __align__(16) uint16_t Ks[32][HD + 8];
        __align__(16) uint16_t Vs[HD][40];
    } kv;
    __shared__ float Ss[4][NQH][32];
    __shared__ __align__(16) uint16_t Ps[NQH][40];
    __shared__ float ms[NQH], ls[NQH], corr[NQH];
    __shared__ int s_idx[32];

    const int tq = blockIdx.x;
    const int tid = threadIdx.x, wd = tid >> 5, lane = tid & 31;
    const int d0 = wd * 64;
    const int q_pos = pos0 + tq;
    const int ns = nsel[tq];
    const int n_tot = ns > 0 ? ns : (q_pos + 1);
    const int* sel_t = ns > 0 ? (sel + (size_t)tq * DSA_TOPK) : nullptr;

    // Load Q[16][256] (4096 floats / 128 threads = 32 floats per thread) pre-scaled by 1/16
    {
        const int hh = tid >> 3, dg = (tid & 7) * 32;
        const float* qp = qkv + (size_t)tq * QKV + hh * HD + dg;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float4 a = *(const float4*)(qp + c * 8);
            const float4 b = *(const float4*)(qp + c * 8 + 4);
            uint4 pk;
            pk.x = pack_bf16x2(__fmul_rn(a.x, 0.0625f), __fmul_rn(a.y, 0.0625f));
            pk.y = pack_bf16x2(__fmul_rn(a.z, 0.0625f), __fmul_rn(a.w, 0.0625f));
            pk.z = pack_bf16x2(__fmul_rn(b.x, 0.0625f), __fmul_rn(b.y, 0.0625f));
            pk.w = pack_bf16x2(__fmul_rn(b.z, 0.0625f), __fmul_rn(b.w, 0.0625f));
            *(uint4*)&kv.Qs[hh][dg + c * 8] = pk;
        }
    }
    if (tid < NQH) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    const int a_row_off = lane & 15, a_col_off = (lane >> 4) ? 8 : 0;
    const int b_row_off = ((lane >> 4) ? 8 : 0) + (lane & 7), b_col_off = ((lane >> 3) & 1) ? 8 : 0;
    const int g = lane >> 2, tig = lane & 3;

    uint32_t q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++)
        ldmatrix_x4(q0[ks], q1[ks], q2[ks], q3[ks], &kv.Qs[a_row_off][d0 + ks * 16 + a_col_off]);
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int q = 0; q < 4; q++) O[n][q] = 0.f;

    for (int k0 = 0; k0 < n_tot; k0 += 32) {
        if (tid < 32) {
            const int ki = k0 + tid;
            s_idx[tid] = (ki < n_tot) ? (sel_t ? sel_t[ki] : ki) : -1;
        }
        __syncthreads();

        // Load 32 selected K rows (128 threads -> 4 threads per row, each thread reads 64 bytes = 8 uint2)
        {
            const int kl = tid >> 2, dg = (tid & 3) * 64;
            const int grp = dg >> 7;
            const int pp = s_idx[kl];
            if (pp >= 0) {
                const uint8_t* kp = Kc_q + (size_t)pp * HD + dg;
                const float sk = e8m0f(Kc_s[(size_t)pp * 2 + grp]);
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    const uint2 kw = *(const uint2*)(kp + c * 8);
                    float f[8];
                    fp8x4(kw.x, f); fp8x4(kw.y, f + 4);
                    uint4 pk;
                    pk.x = f2bf2_exact(f[0] * sk, f[1] * sk);
                    pk.y = f2bf2_exact(f[2] * sk, f[3] * sk);
                    pk.z = f2bf2_exact(f[4] * sk, f[5] * sk);
                    pk.w = f2bf2_exact(f[6] * sk, f[7] * sk);
                    *(uint4*)&kv.Ks[kl][dg + c * 8] = pk;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 8; c++) *(uint4*)&kv.Ks[kl][dg + c * 8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Ks[ni * 16 + b_row_off][d0 + ks * 16 + b_col_off]);
                mma_bf16_16816(sp[ni * 2 + 0], q0[ks], q1[ks], q2[ks], q3[ks], b0, b1);
                mma_bf16_16816(sp[ni * 2 + 1], q0[ks], q1[ks], q2[ks], q3[ks], b2, b3);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; n++) {
            Ss[wd][g][n * 8 + 2 * tig]         = sp[n][0];
            Ss[wd][g][n * 8 + 2 * tig + 1]     = sp[n][1];
            Ss[wd][g + 8][n * 8 + 2 * tig]     = sp[n][2];
            Ss[wd][g + 8][n * 8 + 2 * tig + 1] = sp[n][3];
        }
        __syncthreads();

        {
            const bool valid = (k0 + lane < n_tot);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int hh = wd * 4 + i;
                const float s = valid ? (Ss[0][hh][lane] + Ss[1][hh][lane] + Ss[2][hh][lane] + Ss[3][hh][lane]) : -INFINITY;
                const float mb = warp_max(s);
                const float mo = ms[hh];
                const float mn = fmaxf(mo, mb);
                const float cf = (mo == -INFINITY) ? 0.f : expf(mo - mn);
                const float p = valid ? expf(s - mn) : 0.f;
                const float lb = warp_sum(p);
                Ps[hh][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
                if (lane == 0) {
                    ms[hh] = mn;
                    ls[hh] = fmaf(ls[hh], cf, lb);
                    corr[hh] = cf;
                }
            }
        }
        __syncthreads();

        // Rescale O and load 32 selected V rows transposed into kv.Vs[256][40]
        {
            const float c0 = corr[g], c1 = corr[g + 8];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                O[n][0] *= c0; O[n][1] *= c0;
                O[n][2] *= c1; O[n][3] *= c1;
            }
            // 128 threads -> k2 in 0..15 (16 pairs of rows), dg in 0..7 * 32 (8 dim groups of 32)
            const int k2 = tid >> 3, dg = (tid & 7) * 32;
            const int grp = dg >> 7;
            const int pp0 = s_idx[2 * k2], pp1 = s_idx[2 * k2 + 1];
            const float sv0 = pp0 >= 0 ? e8m0f(Vc_s[(size_t)pp0 * 2 + grp]) : 0.f;
            const float sv1 = pp1 >= 0 ? e8m0f(Vc_s[(size_t)pp1 * 2 + grp]) : 0.f;
            const uint8_t* vp0 = pp0 >= 0 ? (Vc_q + (size_t)pp0 * HD + dg) : nullptr;
            const uint8_t* vp1 = pp1 >= 0 ? (Vc_q + (size_t)pp1 * HD + dg) : nullptr;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                float fa[4] = {0.f, 0.f, 0.f, 0.f}, fb[4] = {0.f, 0.f, 0.f, 0.f};
                if (vp0) { fp8x4(*(const uint32_t*)(vp0 + q * 4), fa); }
                if (vp1) { fp8x4(*(const uint32_t*)(vp1 + q * 4), fb); }
                *(uint32_t*)&kv.Vs[dg + q * 4 + 0][2 * k2] = f2bf2_exact(fa[0] * sv0, fb[0] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 1][2 * k2] = f2bf2_exact(fa[1] * sv0, fb[1] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 2][2 * k2] = f2bf2_exact(fa[2] * sv0, fb[2] * sv1);
                *(uint32_t*)&kv.Vs[dg + q * 4 + 3][2 * k2] = f2bf2_exact(fa[3] * sv0, fb[3] * sv1);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &Ps[a_row_off][ks + a_col_off]);
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &kv.Vs[d0 + ni * 16 + b_row_off][ks + b_col_off]);
                mma_bf16_16816(O[ni * 2 + 0], a0, a1, a2, a3, b0, b1);
                mma_bf16_16816(O[ni * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
#pragma unroll
        for (int n = 0; n < 4; n++) {
            Ss[wd][g][n * 8 + 2 * tig]         = O[hf * 4 + n][0];
            Ss[wd][g][n * 8 + 2 * tig + 1]     = O[hf * 4 + n][1];
            Ss[wd][g + 8][n * 8 + 2 * tig]     = O[hf * 4 + n][2];
            Ss[wd][g + 8][n * 8 + 2 * tig + 1] = O[hf * 4 + n][3];
        }
        __syncwarp();
        const int d = d0 + hf * 32 + lane;
        float* outp = attq + (size_t)tq * NQH * HD + d;
        for (int hh = 0; hh < NQH; hh++) {
            const float v = __fdiv_rn(Ss[wd][hh][lane], ls[hh]);
            outp[hh * HD] = mxfp8_lane(v, 1);
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------- parallelized prefill GDP (bit-identical to k_gdp)
// Layout of prep [GH][cnt][GDP_STR]: q[128] | k[3][128] | v[3][64] | alpha[1] | beta[3]
constexpr int GDP_STR = 708;

// Stage 1: conv + silu + L2 norms + alpha/beta for all (head, token) in parallel. grid (GH, cnt), block 256.
__global__ void __launch_bounds__(256) k_pf_gdp_prep(const float* __restrict__ proj, const float* __restrict__ conv_w,
                                                     const float* __restrict__ conv_state, const float* __restrict__ A_log,
                                                     const float* __restrict__ dt_bias, float* __restrict__ prep, int cnt) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float qk[GK + GNH * GK];  // 512 floats
    constexpr int NCH = GK + GNH * GK + GNH * GV;  // 704
    auto chan = [&](int i) {
        return i < GK ? h * GK + i : i < GK + GNH * GK ? GQ + h * GNH * GK + (i - GK) : GQ + GKK + h * GNH * GV + (i - GK - GNH * GK);
    };
    float* dst = prep + ((size_t)h * cnt + t) * GDP_STR;
    for (int i = tid; i < NCH; i += 256) {
        const int c = chan(i);
        const float x0 = t >= 3 ? proj[(size_t)(t - 3) * GPROJ + c] : conv_state[(size_t)t * GCONV + c];
        const float x1 = t >= 2 ? proj[(size_t)(t - 2) * GPROJ + c] : conv_state[(size_t)(t + 1) * GCONV + c];
        const float x2 = t >= 1 ? proj[(size_t)(t - 1) * GPROJ + c] : conv_state[(size_t)(t + 2) * GCONV + c];
        const float x3 = proj[(size_t)t * GPROJ + c];
        const float* w = conv_w + (size_t)c * 4;
        float cv = __fmul_rn(w[0], x0);
        cv = __fadd_rn(cv, __fmul_rn(w[1], x1));
        cv = __fadd_rn(cv, __fmul_rn(w[2], x2));
        cv = __fadd_rn(cv, __fmul_rn(w[3], x3));
        cv = __fmul_rn(cv, sigmoidf_(cv));
        if (i < GK + GNH * GK) qk[i] = cv;
        else dst[i] = cv;
    }
    __syncthreads();
    if (warp < 1 + GNH) {
        float* v = qk + warp * GK;
        float ss = 0.f;
        for (int i = lane; i < GK; i += 32) ss += v[i] * v[i];
        ss = warp_sum(ss);
        const float den = __fsqrt_rn(__fadd_rn(ss, 1e-6f));
        for (int i = lane; i < GK; i += 32) {
            float r = __fdiv_rn(v[i], den);
            if (warp == 0) r = __fmul_rn(r, 0.08838834764831845f);
            dst[warp * GK + i] = r;
        }
    } else if (warp == 4 && lane < GNH) {
        dst[705 + lane] = sigmoidf_(proj[(size_t)t * GPROJ + GCONV + GGATE + GH + h * GNH + lane]);
    } else if (warp == 5 && lane == 0) {
        const float a = __fadd_rn(proj[(size_t)t * GPROJ + GCONV + GGATE + h], dt_bias[h]);
        const float sp = a > 20.f ? a : log1pf(expf(fminf(a, 20.f)));
        const float g = __fmul_rn(-expf(A_log[h]), sp);
        dst[704] = expf(g);
    }
}

// Stage 1b: update conv_state[0..2] with the last 3 tokens of the chunk. grid (GCONV + 255) / 256, block 256.
__global__ void __launch_bounds__(256) k_pf_gdp_conv_upd(const float* __restrict__ proj, float* conv_state, int cnt) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GCONV) return;
    const float o0 = conv_state[c], o1 = conv_state[GCONV + c], o2 = conv_state[2 * GCONV + c];
    float nv[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int idx = cnt - 3 + k;
        nv[k] = idx >= 0 ? proj[(size_t)idx * GPROJ + c] : (idx == -3 ? o0 : idx == -2 ? o1 : o2);
    }
    conv_state[c] = nv[0];
    conv_state[GCONV + c] = nv[1];
    conv_state[2 * GCONV + c] = nv[2];
}

// Stage 2: recurrent scan split 4-way across GV (96 blocks x 8 warps = 2 v-rows/warp, zero __syncthreads in loop).
__global__ void __launch_bounds__(256) k_pf_gdp_scan(const float* __restrict__ prep, float* S, float* __restrict__ gy, int cnt) {
    const int h = blockIdx.x, vb = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v0 = vb * 16 + warp * 2;
    float* Sh = S + (size_t)h * GV * GK;
    float Sr[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) Sr[i][j] = Sh[(v0 + i) * GK + lane + 32 * j];
    const float* base = prep + (size_t)h * cnt * GDP_STR;
    for (int t = 0; t < cnt; t++) {
        const float* pt = base + (size_t)t * GDP_STR;
        const float al = pt[704];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) Sr[i][j] = __fmul_rn(Sr[i][j], al);
#pragma unroll
        for (int n = 0; n < GNH; n++) {
            const float bn = pt[705 + n];
            const float* kp = pt + GK + n * GK;
            float kk[4];
#pragma unroll
            for (int j = 0; j < 4; j++) kk[j] = kp[lane + 32 * j];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float u = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) u = fmaf(Sr[i][j], kk[j], u);
                u = warp_sum(u);
                const float c = __fmul_rn(bn, __fsub_rn(pt[512 + n * GV + v0 + i], u));
#pragma unroll
                for (int j = 0; j < 4; j++) Sr[i][j] = __fadd_rn(Sr[i][j], __fmul_rn(c, kk[j]));
            }
        }
        float qq[4];
#pragma unroll
        for (int j = 0; j < 4; j++) qq[j] = pt[lane + 32 * j];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float o = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) o = fmaf(Sr[i][j], qq[j], o);
            o = warp_sum(o);
            if (lane == 0) gy[(size_t)t * GGATE + h * GV + v0 + i] = o;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) Sh[(v0 + i) * GK + lane + 32 * j] = Sr[i][j];
}

// Stage 3: gated RMSNorm over each head's 64 outputs in parallel. grid (GH, cnt), block 64.
__global__ void __launch_bounds__(64) k_pf_gdp_norm(const float* __restrict__ proj, const float* __restrict__ o_norm,
                                                    float* __restrict__ gy, int cnt) {
    __shared__ float ss2[2];
    const int h = blockIdx.x, t = blockIdx.y;
    const int vi = threadIdx.x, warp = vi >> 5, lane = vi & 31;
    const float g = proj[(size_t)t * GPROJ + GCONV + h * GV + vi];
    const float yv = __fmul_rn(gy[(size_t)t * GGATE + h * GV + vi], __fmul_rn(g, sigmoidf_(g)));
    const float ss = warp_sum(yv * yv);
    if (lane == 0) ss2[warp] = ss;
    __syncthreads();
    const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss2[0] + ss2[1], (float)GV), EPS));
    gy[(size_t)t * GGATE + h * GV + vi] = __fmul_rn(__fdiv_rn(yv, den), o_norm[h * GV + vi]);
}

}  // namespace m5
