// Compiled ONCE to build_mg2\mg2_gemm.obj so engine/dflash/vision edits rebuild in ~12 seconds!
// Includes ONLY mg2_gemm.h (never mg2_kv/mg2_ops/mg2_dflash) -> zero duplicate kernel stubs!
#define MG2_BUILD_GEMM
#include "mg2_gemm.h"

namespace mg2 {

static constexpr int GEMM_VOCAB    = 202048;
static constexpr int GEMM_LM_NBLKS = 202112 / 128;  // 1579
static constexpr int GEMM_DF_SLOTS = 15;

// Build exact 1-bit Lloyd-Max copy of target lm_head in H_K * suh basis (coalesced [LM_NBLKS, 208, 128]!).
template <int K_BITS, bool HALF>
static __global__ void __launch_bounds__(256)
k_build_1b_lm_head(const uint32_t* __restrict__ trellis, const half* __restrict__ svh,
                   uint32_t* __restrict__ w1b, half* __restrict__ sc1b, float* __restrict__ wbias,
                   int K, int N_pad) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T  = Win::tile_u32;
    constexpr int NW = Win::NW;

    const int blk   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int tiles_n = N_pad >> 4;
    const int tn      = blk * 8 + warp;
    const int n_base  = blk * 128;
    const Win win(lane);

    __shared__ float    sW[32][128];
    __shared__ uint32_t sT[8][64];

    float sum_abs = 0.0f;
    uint16_t b_prev = 0u;

    const int n_pairs = K >> 5;
    const size_t stride_tk = (size_t)tiles_n * T;

    for (int kp = 0; kp < n_pairs; ++kp) {
        for (int kt = 0; kt < 2; ++kt) {
            const uint32_t* g = trellis + ((size_t)(kp * 2 + kt) * tiles_n + tn) * T;
            for (int i = lane; i < T; i += 32) sT[warp][i] = g[i];
            __syncwarp();
            uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
            for (int i = 0; i < NW; ++i) w[i] = sT[warp][win.at[i]];
            win.decode_f16(w, a0, a1, a2, a3);

            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a0));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a2));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a1));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&a3));

            const int r0 = kt * 16 + tid4 * 2;
            const int c0 = warp * 16 + group;
            const int c1 = c0 + 8;
            sW[r0 + 0][c0] = f0.x; sW[r0 + 1][c0] = f0.y;
            sW[r0 + 8][c0] = f2.x; sW[r0 + 9][c0] = f2.y;
            sW[r0 + 0][c1] = f1.x; sW[r0 + 1][c1] = f1.y;
            sW[r0 + 8][c1] = f3.x; sW[r0 + 9][c1] = f3.y;
        }
        __syncthreads();

        const uint2 shv = *reinterpret_cast<const uint2*>(svh + n_base + lane * 4);
        const float2 sv0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
        const float2 sv1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
        for (int r = warp; r < 32; r += 8) {
            float v[4] = {sW[r][lane*4+0], sW[r][lane*4+1], sW[r][lane*4+2], sW[r][lane*4+3]};
            hadamard128_warp(v);
            sW[r][lane*4+0] = v[0] * sv0.x;
            sW[r][lane*4+1] = v[1] * sv0.y;
            sW[r][lane*4+2] = v[2] * sv1.x;
            sW[r][lane*4+3] = v[3] * sv1.y;
        }
        __syncthreads();

        // Pack 16 sign bits per thread in exact mma_s8_16832 A-fragment order (2 K-pairs per uint32 -> 100% coalesced!)
        {
            const int c0 = warp * 16 + group;
            const int c1 = c0 + 8;
            const int r0 = tid4 * 4;
            const int r1 = r0 + 16;
            uint32_t b16 = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (sW[r0 + i][c0] >= 0.0f) b16 |= (1u << (0  + i));
                if (sW[r0 + i][c1] >= 0.0f) b16 |= (1u << (4  + i));
                if (sW[r1 + i][c0] >= 0.0f) b16 |= (1u << (8  + i));
                if (sW[r1 + i][c1] >= 0.0f) b16 |= (1u << (12 + i));
            }
            if ((kp & 1) == 0) {
                b_prev = (uint16_t)b16;
            } else {
                w1b[((size_t)blk * (n_pairs >> 1) + (kp >> 1)) * 256 + tid] = (uint32_t)b_prev | (b16 << 16);
            }
        }
        if (tid < 128) {
            float sa = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) sa += fabsf(sW[r][tid]);
            sum_abs += sa;
        }
        __syncthreads();
    }

    if (tid < 128) {
        const int n = n_base + tid;
        sc1b[n]  = (n < GEMM_VOCAB) ? __float2half_rn(sum_abs * (1.0f / (float)K)) : __float2half_rn(0.0f);
        if (wbias) wbias[n] = 0.0f;
    }
}

// EXACT 6.0-bpw EXL3 Rescore of top-R blocks per draft slot (256-thread contiguous cooperative cpa16_cg!)
template <int K_BITS, bool HALF>
static __global__ void __launch_bounds__(256, 4)
k_df_rescore_exact(
    const uint32_t* __restrict__ trellis, const half* __restrict__ svh,
    const half*     __restrict__ lm_xrot,
    const int32_t*  __restrict__ top_blks,
    float*          __restrict__ cand_val,
    int32_t*        __restrict__ cand_id,
    int K, int N_pad, int R) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T  = Win::tile_u32;
    constexpr int NW = Win::NW;
    constexpr int STAGES = 3;
    constexpr int PP = 2;
    constexpr int NT = 4;
    constexpr int W_STAGE = 8 * NT * T;

    const int r_idx = blockIdx.x;
    const int slot  = blockIdx.y;
    const int blk   = top_blks[(size_t)slot * R + r_idx];
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int tiles_n = N_pad >> 4;
    const int tn_base = blk * 8;
    const Win win(lane);

    __shared__ uint4    sX[STAGES * PP * 4];
    __shared__ uint32_t sW[STAGES * W_STAGE];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int total_steps = (K >> 5) / PP;
    const size_t stride_tk = (size_t)tiles_n * T;
    const uint32_t* g_base = trellis + (size_t)tn_base * T;
    const uint4*    gx = reinterpret_cast<const uint4*>(lm_xrot + (size_t)slot * K);

    auto issue = [&](int buf, int st) {
        if (st < total_steps) {
            uint32_t* wb_st = sW + buf * W_STAGE;
            constexpr int U4_T   = T >> 2;
            constexpr int ROW_U4 = 8 * U4_T;
            constexpr int TOT_U4 = NT * ROW_U4;
#pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int t = idx / ROW_U4;
                const int u = idx - t * ROW_U4;
                cpa16_cg(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4, true);
            }
            if (tid < PP * 4) cpa16_ca(sX + buf * (PP * 4) + tid, gx + tid, true);
            g_base += NT * stride_tk;
            gx     += PP * 4;
        }
        cpa_commit();
    };
    issue(0, 0); issue(1, 1);

#pragma unroll 1
    for (int st = 0; st < total_steps; ++st) {
        cpa_wait<1>();
        __syncthreads();
        issue((st + 2) % STAGES, st + 2);
        const int buf = st % STAGES;
        const uint32_t* wb_st = sW + buf * W_STAGE + warp * T;
        const uint4*    xb    = sX + buf * (PP * 4);
#pragma unroll
        for (int p = 0; p < PP; ++p) {
            const uint4 xv = xb[p * 4 + tid4];
            {
                const uint32_t* wt = wb_st + (p * 2 + 0) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
                mma_f16_16816(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
            }
            {
                const uint32_t* wt = wb_st + (p * 2 + 1) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
                mma_f16_16816(d0, d1, d2, d3, a0, a1, a2, a3, xv.z, xv.w);
            }
        }
    }
    cpa_wait<0>();

    __shared__ float sOut[128];
    if (tid4 == 0) {
        sOut[warp * 16 + group]     = d0;
        sOut[warp * 16 + group + 8] = d2;
    }
    __syncthreads();
    if (warp == 0) {
        const int n_base = blk * 128;
        float v[4] = {sOut[lane*4+0], sOut[lane*4+1], sOut[lane*4+2], sOut[lane*4+3]};
        hadamard128_warp(v);
        const uint2 shv = *reinterpret_cast<const uint2*>(svh + n_base + lane * 4);
        const float2 sv0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
        const float2 sv1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));
        v[0] *= sv0.x; v[1] *= sv0.y; v[2] *= sv1.x; v[3] *= sv1.y;
        const size_t base_out = (size_t)slot * (R * 128) + r_idx * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = n_base + lane * 4 + i;
            cand_id[base_out + i]  = (id < GEMM_VOCAB) ? id : 0;
            cand_val[base_out + i] = (id < GEMM_VOCAB) ? v[i] : -INFINITY;
        }
    }
}

void run_exl3_cta_f16_1 (cudaStream_t st, const Exl3CtaBatch& batch) { launch_exl3_cta_f16<1>(st, batch); }
void run_exl3_cta_f16_8 (cudaStream_t st, const Exl3CtaBatch& batch) { launch_exl3_cta_f16<8>(st, batch); }
void run_exl3_cta_f16_16(cudaStream_t st, const Exl3CtaBatch& batch) { launch_exl3_cta_f16<16>(st, batch); }
void run_exl3_cta_f16_24(cudaStream_t st, const Exl3CtaBatch& batch) { launch_exl3_cta_f16<24>(st, batch); }
void run_exl3_cta_f16_32(cudaStream_t st, const Exl3CtaBatch& batch) { launch_exl3_cta_f16<32>(st, batch); }
void run_exl3_wide_batch(cudaStream_t st, const WideBatch& wb)       { launch_wide_batch(st, wb); }

// Fused LM-Head EXL3 GEMM + Hadamard-128 * svh + optional softcap + coalesced logits + per-block argmax!
// Grid: N_pad / 128 (1579 CTAs), Block: 256 (8 warps = 128 vocab cols/CTA).
// Reuses idle GEMM SMEM as sOut[8][132] (4.2 KB) -> ZERO s_part FP32 DRAM traffic!
template <int K_BITS, bool HALF, int M_ROWS>
static __global__ void __launch_bounds__(256, (M_ROWS <= 16) ? 4 : ((M_ROWS <= 24) ? 3 : 2))
k_exl3_lm_head_f16(
    const uint32_t* __restrict__ trellis, const half* __restrict__ svh,
    const half*     __restrict__ xrot,
    float*          __restrict__ logits_out,
    float*          __restrict__ blk_max_v,
    int32_t*        __restrict__ blk_max_i,
    int K, int N_pad, int vocab_size,
    float inv_cap, float logit_cap, int apply_softcap,
    const int32_t* __restrict__ d_n_live) {
    constexpr int  T       = K_BITS * 8 + (HALF ? 4 : 0);
    constexpr bool IS_4    = (K_BITS == 4 && !HALF);
    constexpr int  PP      = (!IS_4 && T >= 48) ? 1 : 2;
    constexpr int  STAGES  = (M_ROWS <= 16 && !IS_4 && (2 * PP * T <= 112)) ? 4 : 3;
    constexpr int  Q       = (M_ROWS + 7) >> 3;
    constexpr size_t sX_b  = (size_t)STAGES * PP * M_ROWS * 4 * sizeof(uint4);

    const int blk    = blockIdx.x;
    const int n_blks = N_pad >> 7;
    if (blk >= n_blks) return;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int group  = lane >> 2;
    const int tid4   = lane & 3;
    const int tn     = blk * 8 + warp;

    extern __shared__ uint8_t smem_raw[];
    uint4*    sX = reinterpret_cast<uint4*>(smem_raw);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem_raw + sX_b);

    float d[Q][4];
    exl3_cta_f16_acc<K_BITS, HALF, M_ROWS, STAGES>(
        trellis, xrot, K, N_pad, tn, 0, K >> 5, tid, warp, lane, sX, sW, d);

    const int n_live = d_n_live ? *d_n_live : M_ROWS;
    const int n_base = blk * 128;
    const int n0     = n_base + lane * 4;
    const bool full_blk = (n_base + 128 <= vocab_size);

    float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (svh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh + n0);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        sv[0] = s0.x; sv[1] = s0.y; sv[2] = s1.x; sv[3] = s1.y;
    }

    auto finish_row = [&](int m, float (&v)[4]) {
        hadamard128_warp(v);
        v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3];
        float bv = -INFINITY;
        int32_t bi = 0;
        if (full_blk) {
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = apply_softcap ? (logit_cap * tanhf(v[i] * inv_cap)) : v[i];
                if (x[i] > bv) { bv = x[i]; bi = n0 + i; }
            }
            if (logits_out) {
                *reinterpret_cast<float4*>(logits_out + (size_t)m * vocab_size + n0) =
                    make_float4(x[0], x[1], x[2], x[3]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = n0 + i;
                if (idx < vocab_size) {
                    const float x = apply_softcap ? (logit_cap * tanhf(v[i] * inv_cap)) : v[i];
                    if (logits_out) logits_out[(size_t)m * vocab_size + idx] = x;
                    if (x > bv) { bv = x; bi = idx; }
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            blk_max_v[(size_t)m * n_blks + blk] = bv;
            blk_max_i[(size_t)m * n_blks + blk] = bi;
        }
    };

    float* sOut = reinterpret_cast<float*>(smem_raw);
    const int col0 = warp * 16 + group;
    const int col1 = col0 + 8;

    if constexpr (M_ROWS == 1) {
        __syncthreads();
        if (tid4 == 0) {
            sOut[col0] = d[0][0];
            sOut[col1] = d[0][2];
        }
        __syncthreads();
        if (warp == 0 && n_live > 0) {
            const float4 rv = *reinterpret_cast<const float4*>(sOut + lane * 4);
            float v[4] = {rv.x, rv.y, rv.z, rv.w};
            finish_row(0, v);
        }
    } else {
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            if (q * 8 >= n_live) break;
            __syncthreads();
            const int r0 = tid4 * 2;
            sOut[r0 * 132 + col0]       = d[q][0];
            sOut[r0 * 132 + col1]       = d[q][2];
            sOut[(r0 + 1) * 132 + col0] = d[q][1];
            sOut[(r0 + 1) * 132 + col1] = d[q][3];
            __syncthreads();
            const int m = q * 8 + warp;
            if (m < n_live && m < M_ROWS) {
                const float4 rv = *reinterpret_cast<const float4*>(sOut + warp * 132 + lane * 4);
                float v[4] = {rv.x, rv.y, rv.z, rv.w};
                finish_row(m, v);
            }
        }
    }
}

template <int K_BITS, bool HALF, int M_ROWS>
static inline void launch_lm_head_impl(
    cudaStream_t st, const Exl3Mat& lm_head, const half* xrot,
    float* logits_out, float* blk_max_v, int32_t* blk_max_i,
    int vocab_size, float inv_cap, float logit_cap, int apply_softcap, const int32_t* d_n_live) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(k_exl3_lm_head_f16<K_BITS, HALF, M_ROWS>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    constexpr int  T       = K_BITS * 8 + (HALF ? 4 : 0);
    constexpr bool IS_4    = (K_BITS == 4 && !HALF);
    constexpr int  PP      = (!IS_4 && T >= 48) ? 1 : 2;
    constexpr int  STAGES  = (M_ROWS <= 16 && !IS_4 && (2 * PP * T <= 112)) ? 4 : 3;
    constexpr size_t sX_b  = (size_t)STAGES * PP * M_ROWS * 4 * sizeof(uint4);
    constexpr size_t sW_b  = IS_4 ? 0 : ((size_t)STAGES * 8 * (2 * PP) * T * sizeof(uint32_t));
    constexpr size_t epi_b = (M_ROWS == 1) ? (128 * sizeof(float)) : (8 * 132 * sizeof(float));
    constexpr size_t smem  = (sX_b + sW_b > epi_b) ? (sX_b + sW_b) : epi_b;
    const int n_blks = lm_head.N >> 7;
    k_exl3_lm_head_f16<K_BITS, HALF, M_ROWS><<<n_blks, 256, smem, st>>>(
        lm_head.trellis, lm_head.svh, xrot, logits_out, blk_max_v, blk_max_i,
        lm_head.K, lm_head.N, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
}

template <int M_ROWS>
static inline bool launch_lm_head_m(
    cudaStream_t st, const Exl3Mat& lm_head, const half* xrot,
    float* logits_out, float* blk_max_v, int32_t* blk_max_i,
    int vocab_size, float inv_cap, float logit_cap, int apply_softcap, const int32_t* d_n_live) {
    switch (lm_head.w16) {
        case 64:  launch_lm_head_impl<4, false, M_ROWS>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live); return true;
        case 80:  launch_lm_head_impl<5, false, M_ROWS>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live); return true;
        case 96:  launch_lm_head_impl<6, false, M_ROWS>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live); return true;
        case 128: launch_lm_head_impl<8, false, M_ROWS>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live); return true;
        default:  return false;
    }
}

bool run_exl3_lm_head_f16(cudaStream_t st, int M_bucket, const Exl3Mat& lm_head,
                          const half* xrot, float* logits_out,
                          float* blk_max_v, int32_t* blk_max_i,
                          int vocab_size, float out_mult, float logit_cap,
                          int apply_softcap, const int32_t* d_n_live) {
    const float inv_cap = out_mult / logit_cap;
    if (M_bucket == 1)       return launch_lm_head_m<1> (st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
    else if (M_bucket == 8)  return launch_lm_head_m<8> (st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
    else if (M_bucket == 16) return launch_lm_head_m<16>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
    else if (M_bucket == 24) return launch_lm_head_m<24>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
    else                     return launch_lm_head_m<32>(st, lm_head, xrot, logits_out, blk_max_v, blk_max_i, vocab_size, inv_cap, logit_cap, apply_softcap, d_n_live);
}

void run_build_1b_lm_head(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          uint32_t* w1b, half* sc1b, float* wbias, int K, int N_pad) {
    if (w16 == 96)       k_build_1b_lm_head<6, false><<<GEMM_LM_NBLKS, 256, 0, st>>>(trellis, svh, w1b, sc1b, wbias, K, N_pad);
    else if (w16 == 80)  k_build_1b_lm_head<5, false><<<GEMM_LM_NBLKS, 256, 0, st>>>(trellis, svh, w1b, sc1b, wbias, K, N_pad);
    else if (w16 == 64)  k_build_1b_lm_head<4, false><<<GEMM_LM_NBLKS, 256, 0, st>>>(trellis, svh, w1b, sc1b, wbias, K, N_pad);
    else if (w16 == 128) k_build_1b_lm_head<8, false><<<GEMM_LM_NBLKS, 256, 0, st>>>(trellis, svh, w1b, sc1b, wbias, K, N_pad);
}

// DEDUPLICATED MULTI-SLOT EXACT 6.0-bpw EXL3 Rescore:
// Scores ALL 15 draft slots simultaneously per unique block u in union_blks[0..U-1] (3x fewer DRAM reads!),
// runs Hadamard-128 * svh in SMEM, and emits exact top-8 candidates per (slot, block) -> cand_val/id[15, U * 8]!
template <int K_BITS, bool HALF>
static __global__ void __launch_bounds__(256, 4)
k_df_rescore_union(
    const uint32_t* __restrict__ trellis, const half* __restrict__ svh,
    const half*     __restrict__ lm_xrot,     // [16, K]
    const int32_t*  __restrict__ union_blks,  // [U]
    float*          __restrict__ cand_val,    // [15, U * 8]
    int32_t*        __restrict__ cand_id,     // [15, U * 8]
    int K, int N_pad, int U) {
    using Win = TileWin<K_BITS, HALF>;
    constexpr int T       = Win::tile_u32;
    constexpr int NW      = Win::NW;
    constexpr int STAGES  = 3;
    constexpr int PP      = 2;
    constexpr int NT      = 4;
    constexpr int W_STAGE = 8 * NT * T;
    constexpr int X_U4_P  = 16 * 4;           // 16 rows * 4 uint4s = 64 uint4s per K-pair
    constexpr int X_U4_ST = PP * X_U4_P;      // 128 uint4s/stage (2 KB/stage -> 6 KB total)

    const int u_idx = blockIdx.x;
    const int blk   = union_blks[u_idx];
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int tiles_n = N_pad >> 4;
    const int tn_base = blk * 8;
    const Win win(lane);

    __shared__ uint4    sX[STAGES * X_U4_ST];
    __shared__ uint32_t sW[STAGES * W_STAGE];

    float d[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int total_steps  = (K >> 5) / PP;
    const size_t stride_tk = (size_t)tiles_n * T;
    const uint32_t* g_base = trellis + (size_t)tn_base * T;

    const bool x_active = (tid < X_U4_ST);
    const int  xp_idx   = tid / X_U4_P;
    const int  xrem     = tid - xp_idx * X_U4_P;
    const int  x_row    = xrem >> 2;
    const int  x_u4     = xrem & 3;
    const uint4* gx     = reinterpret_cast<const uint4*>(lm_xrot + (size_t)min(x_row, 14) * K + (size_t)xp_idx * 32) + x_u4;

    auto issue = [&](int buf, int st) {
        if (st < total_steps) {
            uint32_t* wb_st = sW + buf * W_STAGE;
            constexpr int U4_T   = T >> 2;
            constexpr int ROW_U4 = 8 * U4_T;
            constexpr int TOT_U4 = NT * ROW_U4;
#pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int t = idx / ROW_U4;
                const int u = idx - t * ROW_U4;
                cpa16_cg_u(wb_st + (t * 8 * T) + u * 4, g_base + (size_t)t * stride_tk + u * 4);
            }
            if (x_active) cpa16_ca(sX + buf * X_U4_ST + tid, gx, x_row < 15);
            g_base += NT * stride_tk;
            gx     += PP * 4;
        }
        cpa_commit();
    };
    issue(0, 0); issue(1, 1);

#pragma unroll 1
    for (int st = 0; st < total_steps; ++st) {
        cpa_wait<1>();
        __syncthreads();
        issue((st + 2) % STAGES, st + 2);

        const int buf = st % STAGES;
        const uint32_t* wb_st = sW + buf * W_STAGE + warp * T;
        const uint4*    xb    = sX + buf * X_U4_ST;
#pragma unroll
        for (int p = 0; p < PP; ++p) {
            const uint4* xbp = xb + p * X_U4_P + group * 4 + tid4;
            {
                const uint32_t* wt = wb_st + (p * 2 + 0) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint2 b = *reinterpret_cast<const uint2*>(xbp + q * 32);
                    mma_f16_16816(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3, b.x, b.y);
                }
            }
            {
                const uint32_t* wt = wb_st + (p * 2 + 1) * (8 * T);
                uint32_t w[NW], a0, a1, a2, a3;
#pragma unroll
                for (int i = 0; i < NW; ++i) w[i] = wt[win.at[i]];
                win.decode_f16(w, a0, a1, a2, a3);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint2 b = *(reinterpret_cast<const uint2*>(xbp + q * 32) + 1);
                    mma_f16_16816(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3, b.x, b.y);
                }
            }
        }
    }
    cpa_wait<0>();
    __syncthreads();

    // Reuse sW (12..24 KB >= 8 KB!) as sOut[16][128] float32!
    float* sOut = reinterpret_cast<float*>(sW);
    const int col0 = warp * 16 + group;
    const int col1 = col0 + 8;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int m0 = q * 8 + tid4 * 2;
        const int m1 = m0 + 1;
        sOut[m0 * 128 + col0] = d[q][0];
        sOut[m0 * 128 + col1] = d[q][2];
        sOut[m1 * 128 + col0] = d[q][1];
        sOut[m1 * 128 + col1] = d[q][3];
    }
    __syncthreads();

    // 8 warps handle all 15 slots (2 slots/warp): Hadamard-128 * svh + emit exact per-block Top-8!
    const int n_base = blk * 128;
    const uint2 shv = *reinterpret_cast<const uint2*>(svh + n_base + lane * 4);
    const float2 sv0 = __half22float2(*reinterpret_cast<const half2*>(&shv.x));
    const float2 sv1 = __half22float2(*reinterpret_cast<const half2*>(&shv.y));

    for (int s = warp; s < GEMM_DF_SLOTS; s += 8) {
        const float* row = sOut + s * 128 + lane * 4;
        float v[4] = {row[0], row[1], row[2], row[3]};
        hadamard128_warp(v);
        v[0] *= sv0.x; v[1] *= sv0.y; v[2] *= sv1.x; v[3] *= sv1.y;
        int32_t ids[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = n_base + lane * 4 + i;
            ids[i] = (id < GEMM_VOCAB) ? id : 0;
            if (id >= GEMM_VOCAB) v[i] = -INFINITY;
        }
        const size_t out_off = (size_t)s * (U * 8) + (size_t)u_idx * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = v[0]; int32_t bi = ids[0];
            if (v[1] > bv) { bv = v[1]; bi = ids[1]; }
            if (v[2] > bv) { bv = v[2]; bi = ids[2]; }
            if (v[3] > bv) { bv = v[3]; bi = ids[3]; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                cand_val[out_off + k] = bv;
                cand_id[out_off + k]  = bi;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) if (ids[i] == bi) v[i] = -INFINITY;
        }
    }
}

void run_df_rescore_exact(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          const half* lm_xrot, const int32_t* top_blks,
                          float* cand_val, int32_t* cand_id, int K, int N_pad, int R) {
    if (w16 == 96)       k_df_rescore_exact<6, false><<<dim3(R, GEMM_DF_SLOTS), 256, 0, st>>>(trellis, svh, lm_xrot, top_blks, cand_val, cand_id, K, N_pad, R);
    else if (w16 == 80)  k_df_rescore_exact<5, false><<<dim3(R, GEMM_DF_SLOTS), 256, 0, st>>>(trellis, svh, lm_xrot, top_blks, cand_val, cand_id, K, N_pad, R);
    else if (w16 == 64)  k_df_rescore_exact<4, false><<<dim3(R, GEMM_DF_SLOTS), 256, 0, st>>>(trellis, svh, lm_xrot, top_blks, cand_val, cand_id, K, N_pad, R);
    else if (w16 == 128) k_df_rescore_exact<8, false><<<dim3(R, GEMM_DF_SLOTS), 256, 0, st>>>(trellis, svh, lm_xrot, top_blks, cand_val, cand_id, K, N_pad, R);
}

void run_df_rescore_union(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          const half* lm_xrot, const int32_t* union_blks,
                          float* cand_val, int32_t* cand_id, int K, int N_pad, int U) {
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(k_df_rescore_union<6, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    if (w16 == 96)       k_df_rescore_union<6, false><<<U, 256, 0, st>>>(trellis, svh, lm_xrot, union_blks, cand_val, cand_id, K, N_pad, U);
    else if (w16 == 80)  k_df_rescore_union<5, false><<<U, 256, 0, st>>>(trellis, svh, lm_xrot, union_blks, cand_val, cand_id, K, N_pad, U);
    else if (w16 == 64)  k_df_rescore_union<4, false><<<U, 256, 0, st>>>(trellis, svh, lm_xrot, union_blks, cand_val, cand_id, K, N_pad, U);
    else if (w16 == 128) k_df_rescore_union<8, false><<<U, 256, 0, st>>>(trellis, svh, lm_xrot, union_blks, cand_val, cand_id, K, N_pad, U);
}

}  // namespace mg2
