// Whizzfer mg2: Hybrid SWA-2048 FP16 + Global NoPE (TurboQuant-3bit Hadamard Lloyd-Max / Q4_0 / FP16)
// KV Cache and Tree-Aware Tensor Core FlashAttention supporting M = 1..32 speculative trees!
#pragma once
#include "mg2_exl3.cuh"

namespace mg2 {

// ---- Muse Glimmer 1.5 architectural constants
constexpr int   NLAY        = 52;
constexpr int   NSWA        = 39;   // layer % 4 != 3
constexpr int   NGLOBAL     = 13;   // layer % 4 == 3
constexpr int   DIM         = 6656;
constexpr int   FF          = 19968;
constexpr int   VOCAB       = 202048;
constexpr int   NQH         = 32;
constexpr int   NKVH        = 2;
constexpr int   HD          = 128;
constexpr int   GQA         = NQH / NKVH;                 // 16
constexpr int   Q_DIM       = NQH * HD;                   // 4096
constexpr int   KV_DIM      = NKVH * HD;                  // 256
constexpr int   SWA_WIN     = 2048;
constexpr int   SWA_RING    = 2048 + WIDE_M + 32;         // 2336 slots -> 88.9 MiB total (vs 168 MiB for 4096!)
constexpr float ROPE_THETA  = 500000.0f;
constexpr float RMS_EPS     = 1e-5f;
constexpr float POST_EPS    = 1e-8f;
constexpr float QK_SCALE    = 3.87f;
constexpr float ATTN_SCALE  = 0.08838834764831845f;       // 1 / sqrt(128)
constexpr float OUT_MULT    = 0.19611613513818404f;       // 1 / sqrt(26)
constexpr float LOGIT_CAP   = 20.0f;
constexpr int   MAX_VER     = 32;                         // Up to 32-node speculative tree verify!
constexpr int   MAX_BATCH   = 64;                         // Up to 64 concurrent continuous-batching slots!
constexpr int   TREE_DEPTH  = 32;                         // Supports depths 0..31 (DFlash-2 0..15 + suffix graft 16..31!)
constexpr int   ATTN_SPLITS = 32;                         // Split-K chunks for global attention
constexpr int   SWA_SPLITS  = 8;                          // Split-K chunks for SWA-2048 attention

// Continuous-batching descriptor (copied once per batched step to device memory!)
struct BatchParams {
    int32_t B;                       // active batch size (1..MAX_BATCH)
    int32_t toks[MAX_BATCH];         // input token ID for batch item m
    int32_t slot_ids[MAX_BATCH];     // KV slot index (0..max_slots-1) for batch item m
    int32_t positions[MAX_BATCH];    // logical sequence position for batch item m
};

// KV storage modes for the 13 Global NoPE layers:
//   KV_TQ3  = 0: Hadamard-128 + 3-bit Gaussian Lloyd-Max (50 B/head = 2,600 B/tok -> 262K in 650 MiB!)
//   KV_Q4   = 1: Group-32 symmetric Q4_0 (72 B/head = 3,744 B/tok -> 128K in 468 MiB)
//   KV_FP16 = 2: Unquantized FP16 (256 B/head = 13,312 B/tok, diagnostic reference)
constexpr int KV_TQ3  = 0;
constexpr int KV_Q4   = 1;
constexpr int KV_FP16 = 2;

// 32-node speculative tree descriptor (copied to device once per verify step, or written by GPU tree kernel!)
struct Tree32 {
    int32_t  n_nodes;                // 1..32 active nodes
    int32_t  depth[MAX_VER];         // logical offset from pos0 (0..31); token m is at pos0 + depth[m]
    uint32_t anc_mask[MAX_VER];      // bit j is 1 iff node j is an ancestor of (or equal to) node m
    uint8_t  anc[MAX_VER][TREE_DEPTH];

    void set_linear(int n) {
        n_nodes = n;
        for (int m = 0; m < MAX_VER; ++m) {
            depth[m] = m;
            anc_mask[m] = (m < 31) ? ((1u << (m + 1)) - 1u) : 0xFFFFFFFFu;
            for (int d = 0; d < TREE_DEPTH; ++d) anc[m][d] = (uint8_t)(d <= m ? d : m);
        }
    }
};

struct CommitPath {
    int32_t n;                       // number of committed nodes (1..32)
    uint8_t node[TREE_DEPTH];        // node[k] is the verify slot moved to canonical slot pos0 + k (node[k] >= k!)
};

// SWA-2048 ring buffer for one sliding layer (FP16: 88.9 MiB total; optional Q8_0: 47.2 MiB total!)
struct SwaKv {
    int     use_q8 = 0;
    half*   K      = nullptr;  // FP16: [SWA_RING, NKVH, HD]
    half*   V      = nullptr;  // FP16: [SWA_RING, NKVH, HD]
    int8_t* k_q8   = nullptr;  // Q8_0: [SWA_RING, NKVH, HD]
    half*   k_sc   = nullptr;  // Q8_0: [SWA_RING, NKVH, 4]
    int8_t* v_q8   = nullptr;  // Q8_0: [SWA_RING, NKVH, HD]
    half*   v_sc   = nullptr;  // Q8_0: [SWA_RING, NKVH, 4]
};

// Global NoPE KV cache for one global layer (supports TQ3, Q4_0, or FP16; optional GPU/host split at dev_cap)
struct GlobalKv {
    int mode = KV_TQ3;
    int max_ctx = 0;

    // Mode KV_TQ3: per [pos, kh]: lo2[8] uint32 (32B), hi1[4] uint32 (16B), scale half (2B) -> 50 B/head!
    uint32_t* k_lo2 = nullptr;  // [max_ctx, NKVH, 8]
    uint32_t* k_hi1 = nullptr;  // [max_ctx, NKVH, 4]
    half*     k_sc  = nullptr;  // [max_ctx, NKVH]
    uint32_t* v_lo2 = nullptr;  // [max_ctx, NKVH, 8]
    uint32_t* v_hi1 = nullptr;  // [max_ctx, NKVH, 4]
    half*     v_sc  = nullptr;  // [max_ctx, NKVH]

    // Mode KV_Q4: per [pos, kh]: q[16] uint32 (64B, 8 nibbles/u32), sc[4] half (8B, 1 per 32 dims) -> 72 B/head
    uint32_t* k_q4  = nullptr;  // [max_ctx, NKVH, 16]
    half*     k_s4  = nullptr;  // [max_ctx, NKVH, 4]
    uint32_t* v_q4  = nullptr;  // [max_ctx, NKVH, 16]
    half*     v_s4  = nullptr;  // [max_ctx, NKVH, 4]

    // Mode KV_FP16: [max_ctx, NKVH, HD]
    half*     k_f16 = nullptr;
    half*     v_f16 = nullptr;
};

__host__ __device__ __forceinline__ SwaKv swa_kv_for_slot(const SwaKv& base, int slot) {
    if (slot <= 0) return base;
    SwaKv s = base;
    const size_t n_heads = (size_t)slot * SWA_RING * NKVH;
    if (s.use_q8) {
        s.k_q8 += n_heads * HD;
        s.k_sc += n_heads * 4;
        s.v_q8 += n_heads * HD;
        s.v_sc += n_heads * 4;
    } else {
        s.K += n_heads * HD;
        s.V += n_heads * HD;
    }
    return s;
}

__host__ __device__ __forceinline__ GlobalKv glb_kv_for_slot(const GlobalKv& base, int slot) {
    if (slot <= 0) return base;
    GlobalKv g = base;
    const size_t n_heads = (size_t)slot * (size_t)g.max_ctx * NKVH;
    if (g.mode == KV_TQ3) {
        g.k_lo2 += n_heads * 8;
        g.k_hi1 += n_heads * 4;
        g.k_sc  += n_heads;
        g.v_lo2 += n_heads * 8;
        g.v_hi1 += n_heads * 4;
        g.v_sc  += n_heads;
    } else if (g.mode == KV_Q4) {
        g.k_q4 += n_heads * 16;
        g.k_s4 += n_heads * 4;
        g.v_q4 += n_heads * 16;
        g.v_s4 += n_heads * 4;
    } else {
        g.k_f16 += n_heads * HD;
        g.v_f16 += n_heads * HD;
    }
    return g;
}

// ---- Precomputed exact RoPE inv_freq LUT for ROPE_THETA = 500000.0, HD = 128 (ZERO powf() calls!)
__device__ __constant__ float c_rope_inv_freq[64] = {
    1.000000000e+00f, 8.146172339e-01f, 6.636012377e-01f, 5.405810046e-01f,
    4.403666027e-01f, 3.587302238e-01f, 2.922278226e-01f, 2.380538205e-01f,
    1.939227447e-01f, 1.579728099e-01f, 1.286873734e-01f, 1.048309522e-01f,
    8.539710029e-02f, 6.956594961e-02f, 5.666962145e-02f, 4.616405027e-02f,
    3.760603093e-02f, 3.063452089e-02f, 2.495540867e-02f, 2.032910598e-02f,
    1.656044008e-02f, 1.349041989e-02f, 1.098952853e-02f, 8.952259336e-03f,
    7.292664737e-03f, 5.940730376e-03f, 4.839421346e-03f, 3.942276030e-03f,
    3.211445995e-03f, 2.616099253e-03f, 2.131119537e-03f, 1.736046702e-03f,
    1.414213562e-03f, 1.152042740e-03f, 9.384738704e-04f, 7.644969883e-04f,
    6.227724219e-04f, 5.073211477e-04f, 4.132725500e-04f, 3.366589415e-04f,
    2.742481757e-04f, 2.234072903e-04f, 1.819914288e-04f, 1.482533543e-04f,
    1.207697374e-04f, 9.838110942e-05f, 8.014294722e-05f, 6.528582598e-05f,
    5.318295897e-05f, 4.332375492e-05f, 3.529227740e-05f, 2.874969739e-05f,
    2.341999896e-05f, 1.907833477e-05f, 1.554154030e-05f, 1.266040657e-05f,
    1.031338538e-05f, 8.401461468e-06f, 6.843975301e-06f, 5.575220228e-06f,
    4.541670481e-06f, 3.699723044e-06f, 3.013858152e-06f, 2.455140791e-06f
};

// ---- Optimal 3-bit Gaussian Lloyd-Max codebook (unit variance, cos = 0.9826, MSE = 0.0345)
// Direct sign-magnitude encoding: lo2 = mag in {0..3} -> {0.245094, 0.756005, 1.343909, 2.151945}; hi1 = sign (1 if z < 0).
// Enables zero-scale warp-register half2 pair LUT (__shfl_sync) + 1-inst sign XOR in attention!
__device__ __forceinline__ uint32_t quant_tq3_scalar(float z) {
    const float az = fabsf(z);
    const uint32_t mag = (az > 1.049957f) ? ((az > 1.747927f) ? 3u : 2u)
                                          : ((az > 0.500550f) ? 1u : 0u);
    return mag | ((z < 0.0f) ? 4u : 0u);
}

// Build warp-register 16-entry half2 magnitude-pair LUT (lane & 15 -> {m[lo2], m[hi2]})
__device__ __forceinline__ uint32_t make_tq3_pair_lut(int lane) {
    constexpr uint16_t kMag[4] = {0x33D8u, 0x3A0Cu, 0x3D60u, 0x404Eu};  // fp16({0.245094, 0.756005, 1.343909, 2.151945})
    return (uint32_t)kMag[lane & 3] | ((uint32_t)kMag[(lane >> 2) & 3] << 16);
}

// Decode 2 TQ3 sign-magnitude elements -> packed half2 (100% warp-uniform SHFL + 1-inst sign XOR!)
__device__ __forceinline__ uint32_t decode_tq3_pair(uint32_t tq3_lut, uint32_t nib4, uint32_t sg2) {
    const uint32_t mag2 = __shfl_sync(0xffffffffu, tq3_lut, (int)nib4, 16);
    const uint32_t sgn2 = ((sg2 & 3u) * 0x40008000u) & 0x80008000u;
    return mag2 ^ sgn2;
}

// Store one 128-dim head (4 floats per lane in a 32-thread warp!) into TQ3 arrays at `[slot, kh]`.
// Applies Hadamard-128 rotation -> RMS scale -> 3-bit Lloyd-Max -> 100% coalesced lo2[8] + hi1[4] writes!
__device__ __forceinline__ void store_tq3_head_warp(
    float (&v)[4], uint32_t* lo2_base, uint32_t* hi1_base, half* sc_base, size_t head_idx, int lane) {
    hadamard128_warp(v);
    float ss = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    ss = warp_sum(ss);
    const float rms = sqrtf(ss * (1.0f / 128.0f) + 1e-12f);
    const float inv = 1.0f / rms;
    if (lane == 0) sc_base[head_idx] = __float2half_rn(rms);

    const uint32_t c0 = quant_tq3_scalar(v[0] * inv);
    const uint32_t c1 = quant_tq3_scalar(v[1] * inv);
    const uint32_t c2 = quant_tq3_scalar(v[2] * inv);
    const uint32_t c3 = quant_tq3_scalar(v[3] * inv);

    // Pack 4 dims' 2-bit LSBs into 8 bits per lane; 4 consecutive lanes -> 1 uint32 (8 uint32/head)
    const uint32_t lo_b = (c0 & 3u) | ((c1 & 3u) << 2) | ((c2 & 3u) << 4) | ((c3 & 3u) << 6);
    const uint32_t l1   = __shfl_down_sync(0xffffffffu, lo_b, 1);
    const uint32_t l2   = __shfl_down_sync(0xffffffffu, lo_b, 2);
    const uint32_t l3   = __shfl_down_sync(0xffffffffu, lo_b, 3);
    if ((lane & 3) == 0) {
        lo2_base[head_idx * 8 + (lane >> 2)] = lo_b | (l1 << 8) | (l2 << 16) | (l3 << 24);
    }

    // Pack 4 dims' 1-bit MSB into 4 bits per lane; 8 consecutive lanes -> 1 uint32 (4 uint32/head)
    const uint32_t hi_n = (c0 >> 2) | ((c1 >> 2) << 1) | ((c2 >> 2) << 2) | ((c3 >> 2) << 3);
    uint32_t hi_w = hi_n;
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 1) << 4);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 2) << 8);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 3) << 12);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 4) << 16);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 5) << 20);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 6) << 24);
    hi_w |= (__shfl_down_sync(0xffffffffu, hi_n, 7) << 28);
    if ((lane & 7) == 0) {
        hi1_base[head_idx * 4 + (lane >> 3)] = hi_w;
    }
}

// Store one 128-dim head (4 floats/lane) into Q4_0 arrays (4 groups of 32 dims, signed [-7..+7] biased by +8 -> 0..15).
__device__ __forceinline__ void store_q4_head_warp(
    const float (&v)[4], uint32_t* q4_base, half* s4_base, size_t head_idx, int lane) {
    // 8 lanes = 32 dims (1 Q4_0 group)
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const float sc  = (am > 0.0f) ? (am / 7.0f) : 0.0f;
    const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
    if ((lane & 7) == 0) s4_base[head_idx * 4 + (lane >> 3)] = __float2half_rn(sc);

    auto q4 = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        q = max(-7, min(7, q)) + 8;
        return (uint32_t)q;
    };
    const uint32_t n4 = q4(v[0]) | (q4(v[1]) << 4) | (q4(v[2]) << 8) | (q4(v[3]) << 12);
    const uint32_t hi = __shfl_down_sync(0xffffffffu, n4, 1);
    if ((lane & 1) == 0) {
        q4_base[head_idx * 16 + (lane >> 1)] = n4 | (hi << 16);
    }
}

// ---- QK-Norm + RoPE (SWA) or Hadamard-128 (Global TQ3) + KV Cache Store!
// Reads EXL3 split-K partials of [Q(4096), K(256), V(256)] -> reduces + Hadamard-128 * svh -> QK-norm + RoPE/TQ3 -> stores Q_f16 & KV!
// Grid: dim3(NQH + NKVH, M), Block: 32 (1 warp per head!!).
// Note: for Q, writes rotated/scaled Q directly into `q_out[M, NQH, HD]` as FP16 (ready for Tensor Core FlashAttention!).
// For Global TQ3, ALSO applies Hadamard-128 to Q_out right here so attention has ZERO extra Q-rotation cost!!
template <typename PartT = float>
__global__ void __launch_bounds__(32)
k_mg2_qkv_prep(
    const PartT* __restrict__ part_q, const half* __restrict__ svh_q,
    const PartT* __restrict__ part_k, const half* __restrict__ svh_k,
    const PartT* __restrict__ part_v, const half* __restrict__ svh_v,
    const float* __restrict__ lora_q, const float* __restrict__ lora_k, const float* __restrict__ lora_v,
    half* __restrict__ q_out,
    SwaKv swa_kv, GlobalKv glb_kv,
    int is_swa, int kv_mode, int M, int split,
    const int32_t* __restrict__ d_pos, int pos0_fixed, const Tree32* __restrict__ d_tree,
    const int32_t* __restrict__ d_slot = nullptr) {
    const int blk  = blockIdx.x;  // 0..31 = Q heads, 32..33 = KV heads
    const int m    = blockIdx.y;  // 0..M-1
    if (m >= M) return;
    if (d_tree && m >= d_tree->n_nodes) return;
    if (d_slot) {
        const int sl = *d_slot;
        if (sl > 0) { swa_kv = swa_kv_for_slot(swa_kv, sl); glb_kv = glb_kv_for_slot(glb_kv, sl); }
    }
    const int lane = threadIdx.x; // 0..31 (4 contiguous dims: lane*4 .. lane*4+3)
    const int pos0 = d_pos ? *d_pos : pos0_fixed;
    const int rope_pos = pos0 + (d_tree ? d_tree->depth[m] : m);
    const int kv_slot  = pos0 + m;

    auto reduce_had_svh = [&](const PartT* part, const half* svh, const float* lora, int N_dim, int head, float (&v)[4]) {
        const int off = head * HD + lane * 4;
        v[0] = v[1] = v[2] = v[3] = 0.0f;
        const size_t sp_stride = (size_t)M * N_dim;
        for (int s = 0; s < split; ++s) {
            if constexpr (sizeof(PartT) == 2) {
                const uint2 pk = *reinterpret_cast<const uint2*>(part + (size_t)s * sp_stride + (size_t)m * N_dim + off);
                const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
                v[0] += p0.x; v[1] += p0.y; v[2] += p1.x; v[3] += p1.y;
            } else {
                const float4 pv = *reinterpret_cast<const float4*>(part + (size_t)s * sp_stride + (size_t)m * N_dim + off);
                v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
            }
        }
        hadamard128_warp(v);
        if (svh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (lora) {
            const float4 lv = *reinterpret_cast<const float4*>(lora + (size_t)m * N_dim + off);
            v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
        }
    };

    auto apply_rope_warp = [&](float (&v)[4], int p) {
        // rotate_half pairs dim d (0..63, lanes 0..15) with dim d+64 (64..127, lanes 16..31) -> partner is (lane ^ 16)!
        const int d_base = (lane & 15) * 4;
        const bool hi = (lane >= 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[i], 16);
            const float inv_freq = c_rope_inv_freq[d_base + i];
            float s, c;
            __sincosf((float)p * inv_freq, &s, &c);
            v[i] = hi ? (v[i] * c + partner * s) : (v[i] * c - partner * s);
        }
    };

    if (blk < NQH) {
        float q[4];
        reduce_had_svh(part_q, svh_q, lora_q, Q_DIM, blk, q);
        float ss = warp_sum(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS) * QK_SCALE;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
        if (is_swa) {
            apply_rope_warp(q, rope_pos);
        } else if (kv_mode == KV_TQ3) {
            // Orthogonal invariance: rotate Q once here so Q_rot . K_rot == Q . K!
            hadamard128_warp(q);
        }
        // Pre-multiply by ATTN_SCALE into FP16 q_out[m, blk, lane*4..+3]
        half2 h0 = __floats2half2_rn(q[0] * ATTN_SCALE, q[1] * ATTN_SCALE);
        half2 h1 = __floats2half2_rn(q[2] * ATTN_SCALE, q[3] * ATTN_SCALE);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        *reinterpret_cast<uint2*>(q_out + ((size_t)m * NQH + blk) * HD + lane * 4) = pk;
        return;
    }

    // KV head kh = 0 or 1
    const int kh = blk - NQH;
    float kv[4], vv[4];
    reduce_had_svh(part_k, svh_k, lora_k, KV_DIM, kh, kv);
    reduce_had_svh(part_v, svh_v, lora_v, KV_DIM, kh, vv);
    float ss = warp_sum(kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
    kv[0] *= inv; kv[1] *= inv; kv[2] *= inv; kv[3] *= inv;

    if (is_swa) {
        apply_rope_warp(kv, rope_pos);
        const int rslot = kv_slot % SWA_RING;
        const size_t hidx = (size_t)rslot * NKVH + kh;
        if (swa_kv.use_q8) {
            auto store_q8 = [&](const float (&u)[4], int8_t* qdst, half* sdst) {
                float am = fmaxf(fmaxf(fabsf(u[0]), fabsf(u[1])), fmaxf(fabsf(u[2]), fabsf(u[3])));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float sc  = (am > 0.0f) ? (am / 127.0f) : 0.0f;
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if ((lane & 7) == 0) sdst[lane >> 3] = __float2half_rn(sc);
                auto q8 = [&](float x) -> uint8_t { int q = __float2int_rn(x * inv); return (uint8_t)(int8_t)max(-127, min(127, q)); };
                reinterpret_cast<uint32_t*>(qdst)[lane] =
                    (uint32_t)q8(u[0]) | ((uint32_t)q8(u[1]) << 8) | ((uint32_t)q8(u[2]) << 16) | ((uint32_t)q8(u[3]) << 24);
            };
            store_q8(kv, swa_kv.k_q8 + hidx * HD, swa_kv.k_sc + hidx * 4);
            store_q8(vv, swa_kv.v_q8 + hidx * HD, swa_kv.v_sc + hidx * 4);
        } else {
            half2 hk0 = __floats2half2_rn(kv[0], kv[1]), hk1 = __floats2half2_rn(kv[2], kv[3]);
            half2 hv0 = __floats2half2_rn(vv[0], vv[1]), hv1 = __floats2half2_rn(vv[2], vv[3]);
            *reinterpret_cast<uint2*>(swa_kv.K + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
            *reinterpret_cast<uint2*>(swa_kv.V + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
        }
    } else {
        if (kv_slot < 0 || kv_slot >= glb_kv.max_ctx) return;
        const size_t hidx = (size_t)kv_slot * NKVH + kh;
        if (kv_mode == KV_TQ3) {
            store_tq3_head_warp(kv, glb_kv.k_lo2, glb_kv.k_hi1, glb_kv.k_sc, hidx, lane);
            store_tq3_head_warp(vv, glb_kv.v_lo2, glb_kv.v_hi1, glb_kv.v_sc, hidx, lane);
        } else if (kv_mode == KV_Q4) {
            store_q4_head_warp(kv, glb_kv.k_q4, glb_kv.k_s4, hidx, lane);
            store_q4_head_warp(vv, glb_kv.v_q4, glb_kv.v_s4, hidx, lane);
        } else {
            half2 hk0 = __floats2half2_rn(kv[0], kv[1]), hk1 = __floats2half2_rn(kv[2], kv[3]);
            half2 hv0 = __floats2half2_rn(vv[0], vv[1]), hv1 = __floats2half2_rn(vv[2], vv[3]);
            *reinterpret_cast<uint2*>(glb_kv.k_f16 + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
            *reinterpret_cast<uint2*>(glb_kv.v_f16 + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
        }
    }
}

// ---- Tree-Aware Tensor Core FlashAttention:
//   - MODE=0 (Prefill single-split W=256): 16 warps/CTA (512 threads), sQ in bank-free SMEM (88.6 KB, 1 CTA/SM!),
//                                          256t K + 256t V parallel load (16 elems/thread -> 4x faster TQ3 decode, 2x fewer CTAs!)
//   - MODE=1 (Decode/Verify M=1..32):      4 warps/CTA (128 threads, 4 CTAs/SM, 0 dynamic SMEM!), split-K, 2 syncs/tile!
//   - MODE=2 (Prefill split-K W=256):      16 warps/CTA (512 threads), sQ in SMEM, nch=4 split-K for 32K/120K Global!
//   - KV_TYPE: 0=FP16 (SWA or Global FP16; SWA auto-supports swa_kv.use_q8!), 1=Q4_0, 2=TQ3 (Hadamard-128 3-bit Lloyd-Max)
constexpr size_t PF_ATTN_SQ_BYTES = (size_t)16 * 16 * 136 * sizeof(half);  // 69,632 B dynamic SMEM (total 88.6 KB <= 100 KB!)

template <int IS_SWA, int KV_TYPE, int MODE>
__global__ void __launch_bounds__((MODE == 1) ? 128 : 512, (MODE == 1) ? 4 : 1)
k_mg2_attn_tc(
    const half* __restrict__ q_in,
    SwaKv swa_kv, GlobalKv glb_kv,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    // For MODE==0 (prefill single-split output):
    const float* __restrict__ part_gate, const half* __restrict__ svh_gate,
    float* __restrict__ prefill_out_f32,
    int nch, int M, int pos0_fixed, const int32_t* __restrict__ d_pos, const Tree32* __restrict__ d_tree,
    const int32_t* __restrict__ d_slot = nullptr) {
    constexpr bool IS_SPLIT = (MODE != 0);
    constexpr int  NWARPS   = (MODE == 1) ? 4 : 16;
    if (d_slot) {
        const int sl = *d_slot;
        if (sl > 0) { swa_kv = swa_kv_for_slot(swa_kv, sl); glb_kv = glb_kv_for_slot(glb_kv, sl); }
    }
    const int pos0   = (MODE == 1 && d_pos)  ? *d_pos : pos0_fixed;
    const int n_live = (MODE == 1 && d_tree) ? d_tree->n_nodes : M;
    const int ch     = IS_SPLIT ? blockIdx.x : 0;
    const int kh     = IS_SPLIT ? blockIdx.y : blockIdx.x;
    const int m_base = (IS_SPLIT ? blockIdx.z : blockIdx.y) * NWARPS;
    if (m_base >= n_live) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int m       = m_base + warp;
    const bool m_val  = (m < n_live);
    const int m_clamp = min(m, n_live - 1);
    const int my_dep  = (MODE == 1 && d_tree) ? d_tree->depth[m_clamp] : m_clamp;
    const uint32_t my_mask = (MODE == 1 && d_tree) ? d_tree->anc_mask[m_clamp] : 0u;

    // Shared KV range [p_min, p_max) across all NWARPS query nodes in this CTA:
    const int p_min = IS_SWA ? max(0, pos0 - (SWA_WIN - 1)) : 0;
    const int p_max = pos0 + ((MODE == 1 && d_tree) ? n_live : min(m_base + NWARPS, n_live));
    int c0 = p_min, c1 = p_max;
    if constexpr (IS_SPLIT) {
        const int plen  = p_max - p_min;
        const int chunk = (((plen + nch - 1) / nch) + 31) & ~31;
        c0 = p_min + ch * chunk;
        c1 = min(p_max, c0 + chunk);
        if (c0 >= c1) {
            if (m_val && lane < GQA) {
                const size_t pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA + lane;
                part_m[pi] = -INFINITY;
                part_l[pi] = 0.0f;
            }
            return;
        }
    }

    const int my_swa_min = IS_SWA ? max(0, (pos0 + my_dep) - (SWA_WIN - 1)) : 0;
    const int full_beg   = max(c0, my_swa_min);
    const int full_end   = min(c1, pos0);

    // For MODE=0,2 (512t prefill): preload Q[16 warps, 16 GQA heads, 136 padded stride] into bank-free dynamic SMEM!
    // For MODE=1 (128t verify/decode): stream Q from L1 cache (__ldg) with 0 dynamic SMEM and 4 CTAs/SM!
    extern __shared__ half sQ_dyn[];
    const half* qrow = q_in + ((size_t)m_clamp * NQH + kh * GQA) * HD;
    half* my_sQ = (MODE == 1) ? nullptr : (sQ_dyn + warp * (16 * 136));
    if constexpr (MODE != 1) {
#pragma unroll
        for (int r = 0; r < 16; r += 2) {
            const int rr = r + (lane >> 4);
            const int u4 = lane & 15;
            *reinterpret_cast<uint4*>(my_sQ + rr * 136 + u4 * 8) =
                *reinterpret_cast<const uint4*>(qrow + rr * HD + u4 * 8);
        }
        __syncwarp();
    }
    const half* q0p = (MODE == 1) ? (qrow + g * HD)       : (my_sQ + g * 136);
    const half* q1p = (MODE == 1) ? (qrow + (g + 8) * HD) : (my_sQ + (g + 8) * 136);

    // Separate Ks[32][136] (8704 B) + Vs[128][40] + 16-half bank-shift (10272 B) + factored TQ3 scales (256 B)
    __shared__ half  sK[32 * 136];
    __shared__ half  sV[128 * 40 + 16];
    __shared__ float sKsc[32];
    __shared__ float sVsc[32];
    auto Ks = [&](int ii, int d) -> half& { return sK[ii * 136 + d]; };
    auto Vs = [&](int d, int ii) -> half& { return sV[d * 40 + ((d >> 4) << 1) + ii]; };
    const uint32_t tq3_lut = (!IS_SWA && KV_TYPE == 2) ? make_tq3_pair_lut(lane) : 0u;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    // 16-element-per-thread parallel K/V loaders for 512t prefill (256t K + 256t V -> HALF work/thread & HALF CTAs!)
    auto load_k_tile16 = [&](int t_idx, int k0, int cnt) {
        const int ii   = t_idx >> 3;   // 0..31
        const int seg8 = t_idx & 7;    // 0..7 (each = 16 dims!)
        const int seg4 = seg8 >> 1;    // 0..3
        const int hlf  = seg8 & 1;     // 0 or 1
        const int d0   = seg8 * 16;
        const bool valid = (ii < cnt);
        half* kdst = &Ks(ii, d0);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg8 == 0) sKsc[ii] = valid ? __half2float(__ldg(glb_kv.k_sc + hidx)) : 0.0f;
            const uint32_t lw = valid ? __ldg(glb_kv.k_lo2 + hidx * 8 + seg8) : 0u;
            const uint32_t hw = valid ? (__ldg(glb_kv.k_hi1 + hidx * 4 + seg4) >> (hlf * 16)) : 0u;
            uint4 pk0, pk1;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
            pk0.x = decode_tq3_pair(tq3_lut, (lw >>  0) & 0xFu, (hw >>  0) & 3u) & msk;
            pk0.y = decode_tq3_pair(tq3_lut, (lw >>  4) & 0xFu, (hw >>  2) & 3u) & msk;
            pk0.z = decode_tq3_pair(tq3_lut, (lw >>  8) & 0xFu, (hw >>  4) & 3u) & msk;
            pk0.w = decode_tq3_pair(tq3_lut, (lw >> 12) & 0xFu, (hw >>  6) & 3u) & msk;
            pk1.x = decode_tq3_pair(tq3_lut, (lw >> 16) & 0xFu, (hw >>  8) & 3u) & msk;
            pk1.y = decode_tq3_pair(tq3_lut, (lw >> 20) & 0xFu, (hw >> 10) & 3u) & msk;
            pk1.z = decode_tq3_pair(tq3_lut, (lw >> 24) & 0xFu, (hw >> 12) & 3u) & msk;
            pk1.w = decode_tq3_pair(tq3_lut, (lw >> 28) & 0xFu, (hw >> 14) & 3u) & msk;
            reinterpret_cast<uint4*>(kdst)[0] = pk0;
            reinterpret_cast<uint4*>(kdst)[1] = pk1;
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int slot = p % SWA_RING;
                const size_t hidx = (size_t)slot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.k_sc + hidx * 4 + seg4));
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(swa_kv.k_q8 + hidx * HD + d0));
                    const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
                    half2* kd2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t u = ws[w];
                        kd2[w * 2 + 0] = __floats2half2_rn((float)(int8_t)(u & 0xFFu) * sc, (float)(int8_t)((u >> 8) & 0xFFu) * sc);
                        kd2[w * 2 + 1] = __floats2half2_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc, (float)(int8_t)(u >> 24) * sc);
                    }
                } else {
                    const half* ksrc = swa_kv.K + hidx * HD + d0;
                    ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                }
            } else if constexpr (KV_TYPE == 0) {
                const half* ksrc = glb_kv.k_f16 + ((size_t)p * NKVH + kh) * HD + d0;
                ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.k_s4 + hidx * 4 + seg4));
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(glb_kv.k_q4 + hidx * 16 + seg8 * 2));
                const uint32_t ws[2] = {pk.x, pk.y};
                half2* kdst2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; i += 2)
                        kdst2[w * 4 + (i >> 1)] = __floats2half2_rn((float)((int)((v >> (4 * i)) & 0xFu) - 8) * sc,
                                                                     (float)((int)((v >> (4 * i + 4)) & 0xFu) - 8) * sc);
                }
            }
        } else {
            ((uint4*)kdst)[0] = make_uint4(0, 0, 0, 0); ((uint4*)kdst)[1] = make_uint4(0, 0, 0, 0);
        }
    };

    auto load_v_tile16 = [&](int t_idx, int k0, int cnt) {
        const int ii   = t_idx >> 3;
        const int seg8 = t_idx & 7;
        const int seg4 = seg8 >> 1;
        const int hlf  = seg8 & 1;
        const int d0   = seg8 * 16;
        const bool valid = (ii < cnt);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg8 == 0) sVsc[ii] = valid ? __half2float(__ldg(glb_kv.v_sc + hidx)) : 0.0f;
            const uint32_t lw = valid ? __ldg(glb_kv.v_lo2 + hidx * 8 + seg8) : 0u;
            const uint32_t hw = valid ? (__ldg(glb_kv.v_hi1 + hidx * 4 + seg4) >> (hlf * 16)) : 0u;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const uint32_t v2 = decode_tq3_pair(tq3_lut, (lw >> (2 * i)) & 0xFu, (hw >> i) & 3u) & msk;
                Vs(d0 + i + 0, ii) = __ushort_as_half((uint16_t)v2);
                Vs(d0 + i + 1, ii) = __ushort_as_half((uint16_t)(v2 >> 16));
            }
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int slot = p % SWA_RING;
                const size_t hidx = (size_t)slot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.v_sc + hidx * 4 + seg4));
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(swa_kv.v_q8 + hidx * HD + d0));
                    const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t u = ws[w];
                        Vs(d0 + w * 4 + 0, ii) = __float2half_rn((float)(int8_t)(u & 0xFFu) * sc);
                        Vs(d0 + w * 4 + 1, ii) = __float2half_rn((float)(int8_t)((u >> 8) & 0xFFu) * sc);
                        Vs(d0 + w * 4 + 2, ii) = __float2half_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc);
                        Vs(d0 + w * 4 + 3, ii) = __float2half_rn((float)(int8_t)(u >> 24) * sc);
                    }
                } else {
                    const uint4* vsrc = reinterpret_cast<const uint4*>(swa_kv.V + hidx * HD + d0);
#pragma unroll
                    for (int g8 = 0; g8 < 2; ++g8) {
                        const uint4 v4 = vsrc[g8];
                        const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                            Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                            Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                        }
                    }
                }
            } else if constexpr (KV_TYPE == 0) {
                const uint4* vsrc = reinterpret_cast<const uint4*>(glb_kv.v_f16 + ((size_t)p * NKVH + kh) * HD + d0);
#pragma unroll
                for (int g8 = 0; g8 < 2; ++g8) {
                    const uint4 v4 = vsrc[g8];
                    const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                        Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                        Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                    }
                }
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.v_s4 + hidx * 4 + seg4));
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(glb_kv.v_q4 + hidx * 16 + seg8 * 2));
                const uint32_t ws[2] = {pk.x, pk.y};
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        Vs(d0 + w * 8 + i, ii) = __float2half_rn((float)((int)((v >> (4 * i)) & 0xFu) - 8) * sc);
                }
            }
        } else {
            const half hz = __float2half(0.0f);
#pragma unroll
            for (int k = 0; k < 16; ++k) Vs(d0 + k, ii) = hz;
        }
    };

    // Factored-scale warp-LUT TQ3 decode directly to Ks (2 insts/elem, coalesced STS.128, ZERO scale ALU!)
    auto load_k_tile = [&](int t_idx, int k0, int cnt) {
        const int ii  = t_idx >> 2;
        const int seg = t_idx & 3;
        const bool valid = (ii < cnt);
        half* kdst = &Ks(ii, seg * 32);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg == 0) sKsc[ii] = valid ? __half2float(__ldg(glb_kv.k_sc + hidx)) : 0.0f;
            const uint2 lo = valid ? __ldg(reinterpret_cast<const uint2*>(glb_kv.k_lo2 + hidx * 8 + seg * 2)) : make_uint2(0u, 0u);
            const uint32_t hi = valid ? __ldg(glb_kv.k_hi1 + hidx * 4 + seg) : 0u;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
            const uint32_t los[2] = {lo.x, lo.y};
            uint4* kdst4 = reinterpret_cast<uint4*>(kdst);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t lw = los[w];
                const uint32_t hw = (w == 0) ? hi : (hi >> 16);
                uint4 pk0, pk1;
                pk0.x = decode_tq3_pair(tq3_lut, (lw >>  0) & 0xFu, (hw >>  0) & 3u) & msk;
                pk0.y = decode_tq3_pair(tq3_lut, (lw >>  4) & 0xFu, (hw >>  2) & 3u) & msk;
                pk0.z = decode_tq3_pair(tq3_lut, (lw >>  8) & 0xFu, (hw >>  4) & 3u) & msk;
                pk0.w = decode_tq3_pair(tq3_lut, (lw >> 12) & 0xFu, (hw >>  6) & 3u) & msk;
                pk1.x = decode_tq3_pair(tq3_lut, (lw >> 16) & 0xFu, (hw >>  8) & 3u) & msk;
                pk1.y = decode_tq3_pair(tq3_lut, (lw >> 20) & 0xFu, (hw >> 10) & 3u) & msk;
                pk1.z = decode_tq3_pair(tq3_lut, (lw >> 24) & 0xFu, (hw >> 12) & 3u) & msk;
                pk1.w = decode_tq3_pair(tq3_lut, (lw >> 28) & 0xFu, (hw >> 14) & 3u) & msk;
                kdst4[w * 2 + 0] = pk0;
                kdst4[w * 2 + 1] = pk1;
            }
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int slot = p % SWA_RING;
                const size_t hidx = (size_t)slot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.k_sc + hidx * 4 + seg));
                    const uint4* qp = reinterpret_cast<const uint4*>(swa_kv.k_q8 + hidx * HD + seg * 32);
                    half2* kd2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const uint4 q4 = __ldg(qp + g);
                        const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = ws[w];
                            kd2[g * 8 + w * 2 + 0] = __floats2half2_rn((float)(int8_t)(u & 0xFFu) * sc, (float)(int8_t)((u >> 8) & 0xFFu) * sc);
                            kd2[g * 8 + w * 2 + 1] = __floats2half2_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc, (float)(int8_t)(u >> 24) * sc);
                        }
                    }
                } else {
                    const half* ksrc = swa_kv.K + hidx * HD + seg * 32;
                    ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                    ((uint4*)kdst)[2] = ((const uint4*)ksrc)[2]; ((uint4*)kdst)[3] = ((const uint4*)ksrc)[3];
                }
            } else if constexpr (KV_TYPE == 0) {
                const half* ksrc = glb_kv.k_f16 + ((size_t)p * NKVH + kh) * HD + seg * 32;
                ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                ((uint4*)kdst)[2] = ((const uint4*)ksrc)[2]; ((uint4*)kdst)[3] = ((const uint4*)ksrc)[3];
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.k_s4 + hidx * 4 + seg));
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(glb_kv.k_q4 + hidx * 16 + seg * 4));
                const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
                half2* kdst2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const int q0 = (int)((v >> (4 * i)) & 0xFu) - 8;
                        const int q1 = (int)((v >> (4 * i + 4)) & 0xFu) - 8;
                        kdst2[w * 4 + (i >> 1)] = __floats2half2_rn((float)q0 * sc, (float)q1 * sc);
                    }
                }
            }
        } else {
            ((uint4*)kdst)[0] = make_uint4(0, 0, 0, 0); ((uint4*)kdst)[1] = make_uint4(0, 0, 0, 0);
            ((uint4*)kdst)[2] = make_uint4(0, 0, 0, 0); ((uint4*)kdst)[3] = make_uint4(0, 0, 0, 0);
        }
    };

    // Coalesced global load (ii = t_idx >> 2, seg = t_idx & 3) + seg bank-shift on Vs -> 100% coalesced AND zero bank conflicts!
    auto load_v_tile = [&](int t_idx, int k0, int cnt) {
        const int ii  = t_idx >> 2;
        const int seg = t_idx & 3;
        const int d0  = seg * 32;
        const bool valid = (ii < cnt);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg == 0) sVsc[ii] = valid ? __half2float(__ldg(glb_kv.v_sc + hidx)) : 0.0f;
            const uint2 lo = valid ? __ldg(reinterpret_cast<const uint2*>(glb_kv.v_lo2 + hidx * 8 + seg * 2)) : make_uint2(0u, 0u);
            const uint32_t hi = valid ? __ldg(glb_kv.v_hi1 + hidx * 4 + seg) : 0u;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
            const uint32_t los[2] = {lo.x, lo.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t lw = los[w];
                const uint32_t hw = (w == 0) ? hi : (hi >> 16);
#pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const uint32_t v2 = decode_tq3_pair(tq3_lut, (lw >> (2 * i)) & 0xFu, (hw >> i) & 3u) & msk;
                    Vs(d0 + w * 16 + i + 0, ii) = __ushort_as_half((uint16_t)v2);
                    Vs(d0 + w * 16 + i + 1, ii) = __ushort_as_half((uint16_t)(v2 >> 16));
                }
            }
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int slot = p % SWA_RING;
                const size_t hidx = (size_t)slot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.v_sc + hidx * 4 + seg));
                    const uint4* qp = reinterpret_cast<const uint4*>(swa_kv.v_q8 + hidx * HD + d0);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const uint4 q4 = __ldg(qp + g);
                        const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = ws[w];
                            Vs(d0 + g * 16 + w * 4 + 0, ii) = __float2half_rn((float)(int8_t)(u & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 1, ii) = __float2half_rn((float)(int8_t)((u >> 8) & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 2, ii) = __float2half_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 3, ii) = __float2half_rn((float)(int8_t)(u >> 24) * sc);
                        }
                    }
                } else {
                    const uint4* vsrc = reinterpret_cast<const uint4*>(swa_kv.V + hidx * HD + d0);
#pragma unroll
                    for (int g8 = 0; g8 < 4; ++g8) {
                        const uint4 v4 = vsrc[g8];
                        const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                            Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                            Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                        }
                    }
                }
            } else if constexpr (KV_TYPE == 0) {
                const uint4* vsrc = reinterpret_cast<const uint4*>(glb_kv.v_f16 + ((size_t)p * NKVH + kh) * HD + d0);
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    const uint4 v4 = vsrc[g8];
                    const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                        Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                        Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                    }
                }
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.v_s4 + hidx * 4 + seg));
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(glb_kv.v_q4 + hidx * 16 + seg * 4));
                const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = (int)((v >> (4 * i)) & 0xFu) - 8;
                        Vs(d0 + w * 8 + i, ii) = __float2half_rn((float)q * sc);
                    }
                }
            }
        } else {
            const half hz = __float2half(0.0f);
#pragma unroll
            for (int k = 0; k < 32; ++k) Vs(d0 + k, ii) = hz;
        }
    };

    for (int k0 = c0; k0 < c1; k0 += 32) {
        const int cnt = min(32, c1 - k0);

        // 1. Load K & V tiles (for 512t prefill: 256t K + 256t V parallel 16-elem/thread!)
        if constexpr (MODE == 1) {
            load_k_tile(tid, k0, cnt);
            load_v_tile(tid, k0, cnt);
        } else {
            if (tid < 256) load_k_tile16(tid, k0, cnt);
            else           load_v_tile16(tid - 256, k0, cnt);
        }
        __syncthreads();

        // 2. Q * K^T via FP16 Tensor Cores (2x-rate FP16-accum on Prefill MODE=0,2 -> 352 TFLOPS! FP32-accum on Verify MODE=1!)
        float s[4][4];
        if constexpr (MODE != 1) {
            uint32_t sh[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + tig * 2;
                const uint32_t q0 = *reinterpret_cast<const uint32_t*>(q0p + d0);
                const uint32_t q1 = *reinterpret_cast<const uint32_t*>(q1p + d0);
                const uint32_t q2 = *reinterpret_cast<const uint32_t*>(q0p + d0 + 8);
                const uint32_t q3 = *reinterpret_cast<const uint32_t*>(q1p + d0 + 8);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const half* kp = &Ks(nt * 8 + g, d0);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + 8);
                    mma_f16_16816_f16(sh[nt][0], sh[nt][1], q0, q1, q2, q3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sh[nt][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sh[nt][1]));
                s[nt][0] = f0.x; s[nt][1] = f0.y; s[nt][2] = f1.x; s[nt][3] = f1.y;
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + tig * 2;
                const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0));
                const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0));
                const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0 + 8));
                const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0 + 8));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const half* kp = &Ks(nt * 8 + g, d0);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + 8);
                    mma_f16_16816(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                  q0, q1, q2, q3, b0, b1);
                }
            }
        }

        // Apply factored TQ3 K-scale ONCE per key column (outside 128-dim dot product!)
        if constexpr (!IS_SWA && KV_TYPE == 2) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int jj = nt * 8 + tig * 2;
                const float ks0 = sKsc[jj];
                const float ks1 = sKsc[jj + 1];
                s[nt][0] *= ks0; s[nt][2] *= ks0;
                s[nt][1] *= ks1; s[nt][3] *= ks1;
            }
        }

        // Apply Tree / Causal / SWA masks (with fast-path skip for 99% of interior tiles!)
        float mb0 = -INFINITY, mb1 = -INFINITY;
        if (k0 >= full_beg && k0 + 32 <= full_end) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            auto is_valid_pos = [&](int p) -> bool {
                if (p >= c1) return false;
                if (p < pos0) return (p >= my_swa_min);
                const int j = p - pos0;
                if (d_tree) return (j < n_live) && (((my_mask >> j) & 1u) != 0u);
                return (j <= m_clamp);
            };
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int p0 = k0 + nt * 8 + tig * 2;
                const int p1 = p0 + 1;
                if (!is_valid_pos(p0)) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
                if (!is_valid_pos(p1)) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
                mb0 = fmaxf(mb0, fmaxf(s[nt][0], s[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
        const float corr0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - mn1);
        if (corr0 != 1.0f || corr1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= corr0; o[dt][1] *= corr0;
                o[dt][2] *= corr1; o[dt][3] *= corr1;
            }
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = (s[nt][0] == -INFINITY) ? 0.0f : __expf(s[nt][0] - mn0);
            const float e1 = (s[nt][1] == -INFINITY) ? 0.0f : __expf(s[nt][1] - mn0);
            const float e2 = (s[nt][2] == -INFINITY) ? 0.0f : __expf(s[nt][2] - mn1);
            const float e3 = (s[nt][3] == -INFINITY) ? 0.0f : __expf(s[nt][3] - mn1);
            lb0 += e0 + e1; lb1 += e2 + e3;
            float p0 = e0, p1 = e1, p2 = e2, p3 = e3;
            if constexpr (!IS_SWA && KV_TYPE == 2) {
                const int jj = nt * 8 + tig * 2;
                const float vs0 = sVsc[jj];
                const float vs1 = sVsc[jj + 1];
                p0 *= vs0; p2 *= vs0;
                p1 *= vs1; p3 *= vs1;
            }
            const half2 p01 = __floats2half2_rn(p0, p1);
            const half2 p23 = __floats2half2_rn(p2, p3);
            pa[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const uint32_t*>(&p01);
            pa[nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&p23);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        m0 = mn0; l0 = fmaf(l0, corr0, lb0);
        m1 = mn1; l1 = fmaf(l1, corr1, lb1);

        // 3. P * V via FP16 Tensor Cores (2x-rate FP16-accum 32-token tile + FP32 outer accumulator on Prefill MODE=0,2!)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const half* vp = &Vs(dt * 8 + g, 0);
            if constexpr (MODE != 1) {
                uint32_t pv0 = 0u, pv1 = 0u;
                mma_f16_16816_f16(pv0, pv1, pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                  *reinterpret_cast<const uint32_t*>(vp + tig * 2),
                                  *reinterpret_cast<const uint32_t*>(vp + 8 + tig * 2));
                mma_f16_16816_f16(pv0, pv1, pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                  *reinterpret_cast<const uint32_t*>(vp + 16 + tig * 2),
                                  *reinterpret_cast<const uint32_t*>(vp + 24 + tig * 2));
                const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv0));
                const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv1));
                o[dt][0] += p0.x; o[dt][1] += p0.y;
                o[dt][2] += p1.x; o[dt][3] += p1.y;
            } else {
                mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                              *reinterpret_cast<const uint32_t*>(vp + tig * 2),
                              *reinterpret_cast<const uint32_t*>(vp + 8 + tig * 2));
                mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                              *reinterpret_cast<const uint32_t*>(vp + 16 + tig * 2),
                              *reinterpret_cast<const uint32_t*>(vp + 24 + tig * 2));
            }
        }
        __syncthreads();
    }

    if (!m_val) return;

    if constexpr (IS_SPLIT) {
        const size_t base_pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA;
        if (tig == 0) {
            part_m[base_pi + g]     = m0; part_l[base_pi + g]     = l0;
            part_m[base_pi + g + 8] = m1; part_l[base_pi + g + 8] = l1;
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + tig * 2;
            part_o[(base_pi + g) * HD + d0]         = o[dt][0];
            part_o[(base_pi + g) * HD + d0 + 1]     = o[dt][1];
            part_o[(base_pi + g + 8) * HD + d0]     = o[dt][2];
            part_o[(base_pi + g + 8) * HD + d0 + 1] = o[dt][3];
        }
    } else {
        const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* orow = prefill_out_f32 + ((size_t)m * NQH + kh * GQA) * HD;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + tig * 2;
            orow[g * HD + d0]         = o[dt][0] * il0;
            orow[g * HD + d0 + 1]     = o[dt][1] * il0;
            orow[(g + 8) * HD + d0]   = o[dt][2] * il1;
            orow[(g + 8) * HD + d0+1] = o[dt][3] * il1;
        }
    }
}

template <int IS_SWA, int KV_TYPE, int MODE>
inline void launch_pf_attn_tc(
    cudaStream_t st, dim3 grid,
    const half* q_in, SwaKv swa_kv, GlobalKv glb_kv,
    float* part_m, float* part_l, float* part_o, float* prefill_out_f32,
    int nch, int M, int pos0) {
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(k_mg2_attn_tc<IS_SWA, KV_TYPE, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PF_ATTN_SQ_BYTES);
        cudaFuncSetAttribute(k_mg2_attn_tc<IS_SWA, KV_TYPE, MODE>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    k_mg2_attn_tc<IS_SWA, KV_TYPE, MODE><<<grid, 512, PF_ATTN_SQ_BYTES, st>>>(
        q_in, swa_kv, glb_kv, part_m, part_l, part_o, nullptr, nullptr, prefill_out_f32,
        nch, M, pos0, nullptr, nullptr);
}

template <int IS_SWA, int KV_TYPE>
inline void launch_verify_attn_tc(
    cudaStream_t st, dim3 grid,
    const half* q_in, SwaKv swa_kv, GlobalKv glb_kv,
    float* part_m, float* part_l, float* part_o,
    int nch, int M, const int32_t* d_pos, const Tree32* d_tree, const int32_t* d_slot = nullptr) {
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(k_mg2_attn_tc<IS_SWA, KV_TYPE, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    k_mg2_attn_tc<IS_SWA, KV_TYPE, 1><<<grid, 128, 0, st>>>(
        q_in, swa_kv, glb_kv, part_m, part_l, part_o, nullptr, nullptr, nullptr,
        nch, M, 0, d_pos, d_tree, d_slot);
}

// ---- Fused Attention Split-K Combine + Inverse-Hadamard (if TQ3) + * sigmoid(gate) + o_proj suh + Hadamard-128 -> xrot_o!
// Grid: dim3(NQH, M), Block: 32 (1 warp per 128-dim head = 1 Hadamard-128 block -> ZERO shared memory!!).
// Also writes unrotated gated attention output `attn_unrot_f32` ONLY if non-null (when LoRA active on this layer!).
__global__ void __launch_bounds__(32)
k_mg2_attn_merge_gate_rot(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
    const float* __restrict__ part_gate, const half* __restrict__ svh_gate, const float* __restrict__ lora_gate,
    const half* __restrict__ o_suh,
    half* __restrict__ o_xrot_f16,
    float* __restrict__ attn_unrot_f32,  // optional (non-null only when LoRA active on L24..L51!)
    int nch, int split_gate, int M, int inv_had_v, const Tree32* __restrict__ d_tree,
    const int32_t* __restrict__ d_n_live = nullptr) {
    const int hh   = blockIdx.x;  // 0..31 (each head = 128 dims = exact 1 Hadamard block!)
    const int m    = blockIdx.y;
    if (m >= M) return;
    if (d_tree && m >= d_tree->n_nodes) return;
    if (d_n_live && m >= *d_n_live) return;
    const int lane = threadIdx.x; // 0..31 (4 contiguous dims: lane*4 .. lane*4+3)
    const int kh   = hh / GQA;
    const int hloc = hh % GQA;
    const int off  = hh * HD + lane * 4;

    // 1. Reduce split-K attention partials
    float mx = -INFINITY;
    for (int ch = 0; ch < nch; ++ch) {
        const size_t pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA + hloc;
        mx = fmaxf(mx, part_m[pi]);
    }
    float ls = 0.0f;
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ch = 0; ch < nch; ++ch) {
        const size_t pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA + hloc;
        const float pm = part_m[pi];
        if (pm == -INFINITY) continue;
        const float f = expf(pm - mx);
        ls = fmaf(part_l[pi], f, ls);
        const float4 po = *reinterpret_cast<const float4*>(part_o + pi * HD + lane * 4);
        o[0] = fmaf(po.x, f, o[0]); o[1] = fmaf(po.y, f, o[1]);
        o[2] = fmaf(po.z, f, o[2]); o[3] = fmaf(po.w, f, o[3]);
    }
    const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    o[0] *= inv_l; o[1] *= inv_l; o[2] *= inv_l; o[3] *= inv_l;

    // 2. If Global TQ3 KV, undo Hadamard-128 on V output ONCE! (H_128^2 = I)
    if (inv_had_v) hadamard128_warp(o);

    // 3. Reduce gate_proj partials -> Hadamard-128 * svh_gate (+ optional LoRA) -> sigmoid(gate)
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t sp_stride = (size_t)M * Q_DIM;
    for (int s = 0; s < split_gate; ++s) {
        const float4 gv = *reinterpret_cast<const float4*>(part_gate + (size_t)s * sp_stride + (size_t)m * Q_DIM + off);
        g[0] += gv.x; g[1] += gv.y; g[2] += gv.z; g[3] += gv.w;
    }
    hadamard128_warp(g);
    if (svh_gate) {
        const uint2 sh = *reinterpret_cast<const uint2*>(svh_gate + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        g[0] *= s0.x; g[1] *= s0.y; g[2] *= s1.x; g[3] *= s1.y;
    }
    if (lora_gate) {
        const float4 lg = *reinterpret_cast<const float4*>(lora_gate + (size_t)m * Q_DIM + off);
        g[0] += lg.x; g[1] += lg.y; g[2] += lg.z; g[3] += lg.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= 1.0f / (1.0f + expf(-g[i]));

    if (attn_unrot_f32) {
        *reinterpret_cast<float4*>(attn_unrot_f32 + (size_t)m * Q_DIM + off) = make_float4(o[0], o[1], o[2], o[3]);
    }

    // 4. Rotate for o_proj: o * o_suh -> Hadamard-128 -> xrot_f16!
    if (o_suh) {
        const uint2 sh = *reinterpret_cast<const uint2*>(o_suh + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
        o[0] *= s0.x; o[1] *= s0.y; o[2] *= s1.x; o[3] *= s1.y;
    }
    hadamard128_warp(o);
    store_xrot_f16(o_xrot_f16 + (size_t)m * Q_DIM, off, o);
}

// ---- Commit accepted tree path KV slots in-place across all 52 layers!
// For k = 0 .. path.n - 1: copies slot (pos0 + path.node[k]) -> canonical slot (pos0 + k).
// Because path.node[k] >= k ALWAYS in a topologically ordered tree, ascending k NEVER clobbers uncopied data!
// Grid: dim3(NLAY, NKVH), Block: 32. Runs in < 0.03 ms!
struct AllKvPtrs {
    SwaKv    swa[NLAY];
    GlobalKv glb[NLAY];
    uint8_t  is_swa[NLAY];
};

__global__ void __launch_bounds__(32)
k_mg2_commit_kv(AllKvPtrs kvs, int pos0, CommitPath path, int slot_id = 0) {
    const int l    = blockIdx.x;
    const int kh   = blockIdx.y;
    const int lane = threadIdx.x;
    const SwaKv swa_l = swa_kv_for_slot(kvs.swa[l], slot_id);
    const GlobalKv glb_l = glb_kv_for_slot(kvs.glb[l], slot_id);
    for (int k = 0; k < path.n; ++k) {
        const int src_rel = path.node[k];
        if (src_rel == k) continue;  // already in canonical slot!
        const int src_p = pos0 + src_rel;
        const int dst_p = pos0 + k;
        if (kvs.is_swa[l]) {
            const int sr = src_p % SWA_RING, dr = dst_p % SWA_RING;
            const size_t sh = (size_t)sr * NKVH + kh, dh = (size_t)dr * NKVH + kh;
            if (swa_l.use_q8) {
                reinterpret_cast<uint32_t*>(swa_l.k_q8 + dh * HD)[lane] = reinterpret_cast<const uint32_t*>(swa_l.k_q8 + sh * HD)[lane];
                reinterpret_cast<uint32_t*>(swa_l.v_q8 + dh * HD)[lane] = reinterpret_cast<const uint32_t*>(swa_l.v_q8 + sh * HD)[lane];
                if (lane < 4) {
                    swa_l.k_sc[dh * 4 + lane] = swa_l.k_sc[sh * 4 + lane];
                    swa_l.v_sc[dh * 4 + lane] = swa_l.v_sc[sh * 4 + lane];
                }
            } else {
                reinterpret_cast<uint2*>(swa_l.K + dh * HD)[lane] = reinterpret_cast<const uint2*>(swa_l.K + sh * HD)[lane];
                reinterpret_cast<uint2*>(swa_l.V + dh * HD)[lane] = reinterpret_cast<const uint2*>(swa_l.V + sh * HD)[lane];
            }
        } else {
            const GlobalKv& G = glb_l;
            const size_t sh = (size_t)src_p * NKVH + kh, dh = (size_t)dst_p * NKVH + kh;
            if (G.mode == KV_TQ3) {
                if (lane < 8) { G.k_lo2[dh * 8 + lane] = G.k_lo2[sh * 8 + lane]; G.v_lo2[dh * 8 + lane] = G.v_lo2[sh * 8 + lane]; }
                if (lane < 4) { G.k_hi1[dh * 4 + lane] = G.k_hi1[sh * 4 + lane]; G.v_hi1[dh * 4 + lane] = G.v_hi1[sh * 4 + lane]; }
                if (lane == 0) { G.k_sc[dh] = G.k_sc[sh]; G.v_sc[dh] = G.v_sc[sh]; }
            } else if (G.mode == KV_Q4) {
                if (lane < 16) { G.k_q4[dh * 16 + lane] = G.k_q4[sh * 16 + lane]; G.v_q4[dh * 16 + lane] = G.v_q4[sh * 16 + lane]; }
                if (lane < 4)  { G.k_s4[dh * 4 + lane]  = G.k_s4[sh * 4 + lane];  G.v_s4[dh * 4 + lane]  = G.v_s4[sh * 4 + lane]; }
            } else {
                reinterpret_cast<uint2*>(G.k_f16 + dh * HD)[lane] = reinterpret_cast<const uint2*>(G.k_f16 + sh * HD)[lane];
                reinterpret_cast<uint2*>(G.v_f16 + dh * HD)[lane] = reinterpret_cast<const uint2*>(G.v_f16 + sh * HD)[lane];
            }
        }
    }
}

// ============================================================================
// Continuous-Batching Kernels (Multi-Slot QKV-Prep, Batched TC FlashAttention,
// and Fast GPU-to-GPU Shared-Prefix KV Fork!)
// ============================================================================

template <typename PartT = float>
__global__ void __launch_bounds__(32)
k_mg2_qkv_prep_batch(
    const PartT* __restrict__ part_q, const half* __restrict__ svh_q,
    const PartT* __restrict__ part_k, const half* __restrict__ svh_k,
    const PartT* __restrict__ part_v, const half* __restrict__ svh_v,
    const float* __restrict__ lora_q, const float* __restrict__ lora_k, const float* __restrict__ lora_v,
    half* __restrict__ q_out,
    SwaKv swa_base, GlobalKv glb_base,
    int is_swa, int kv_mode, int M_buf, int split,
    const BatchParams* __restrict__ d_bp) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    if (!d_bp || m >= d_bp->B) return;
    const int lane = threadIdx.x;
    const int slot = d_bp->slot_ids[m];
    const int pos  = d_bp->positions[m];

    auto reduce_had_svh = [&](const PartT* part, const half* svh, const float* lora, int N_dim, int head, float (&v)[4]) {
        const int off = head * HD + lane * 4;
        v[0] = v[1] = v[2] = v[3] = 0.0f;
        const size_t sp_stride = (size_t)M_buf * N_dim;
        for (int s = 0; s < split; ++s) {
            if constexpr (sizeof(PartT) == 2) {
                const uint2 pk = *reinterpret_cast<const uint2*>(part + (size_t)s * sp_stride + (size_t)m * N_dim + off);
                const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
                v[0] += p0.x; v[1] += p0.y; v[2] += p1.x; v[3] += p1.y;
            } else {
                const float4 pv = *reinterpret_cast<const float4*>(part + (size_t)s * sp_stride + (size_t)m * N_dim + off);
                v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
            }
        }
        hadamard128_warp(v);
        if (svh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(svh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
        }
        if (lora) {
            const float4 lv = *reinterpret_cast<const float4*>(lora + (size_t)m * N_dim + off);
            v[0] += lv.x; v[1] += lv.y; v[2] += lv.z; v[3] += lv.w;
        }
    };

    auto apply_rope_warp = [&](float (&v)[4], int p) {
        const int d_base = (lane & 15) * 4;
        const bool hi = (lane >= 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[i], 16);
            const float inv_freq = c_rope_inv_freq[d_base + i];
            float s, c;
            __sincosf((float)p * inv_freq, &s, &c);
            v[i] = hi ? (v[i] * c + partner * s) : (v[i] * c - partner * s);
        }
    };

    if (blk < NQH) {
        float q[4];
        reduce_had_svh(part_q, svh_q, lora_q, Q_DIM, blk, q);
        float ss = warp_sum(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS) * QK_SCALE;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
        if (is_swa) {
            apply_rope_warp(q, pos);
        } else if (kv_mode == KV_TQ3) {
            hadamard128_warp(q);
        }
        half2 h0 = __floats2half2_rn(q[0] * ATTN_SCALE, q[1] * ATTN_SCALE);
        half2 h1 = __floats2half2_rn(q[2] * ATTN_SCALE, q[3] * ATTN_SCALE);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        *reinterpret_cast<uint2*>(q_out + ((size_t)m * NQH + blk) * HD + lane * 4) = pk;
        return;
    }

    const int kh = blk - NQH;
    float kv[4], vv[4];
    reduce_had_svh(part_k, svh_k, lora_k, KV_DIM, kh, kv);
    reduce_had_svh(part_v, svh_v, lora_v, KV_DIM, kh, vv);
    float ss = warp_sum(kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + RMS_EPS);
    kv[0] *= inv; kv[1] *= inv; kv[2] *= inv; kv[3] *= inv;

    if (is_swa) {
        SwaKv swa_kv = swa_kv_for_slot(swa_base, slot);
        apply_rope_warp(kv, pos);
        const int rslot = pos % SWA_RING;
        const size_t hidx = (size_t)rslot * NKVH + kh;
        if (swa_kv.use_q8) {
            auto store_q8 = [&](const float (&u)[4], int8_t* qdst, half* sdst) {
                float am = fmaxf(fmaxf(fabsf(u[0]), fabsf(u[1])), fmaxf(fabsf(u[2]), fabsf(u[3])));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float sc  = (am > 0.0f) ? (am / 127.0f) : 0.0f;
                const float inv_q = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if ((lane & 7) == 0) sdst[lane >> 3] = __float2half_rn(sc);
                auto q8 = [&](float x) -> uint8_t { int q = __float2int_rn(x * inv_q); return (uint8_t)(int8_t)max(-127, min(127, q)); };
                reinterpret_cast<uint32_t*>(qdst)[lane] =
                    (uint32_t)q8(u[0]) | ((uint32_t)q8(u[1]) << 8) | ((uint32_t)q8(u[2]) << 16) | ((uint32_t)q8(u[3]) << 24);
            };
            store_q8(kv, swa_kv.k_q8 + hidx * HD, swa_kv.k_sc + hidx * 4);
            store_q8(vv, swa_kv.v_q8 + hidx * HD, swa_kv.v_sc + hidx * 4);
        } else {
            half2 hk0 = __floats2half2_rn(kv[0], kv[1]), hk1 = __floats2half2_rn(kv[2], kv[3]);
            half2 hv0 = __floats2half2_rn(vv[0], vv[1]), hv1 = __floats2half2_rn(vv[2], vv[3]);
            *reinterpret_cast<uint2*>(swa_kv.K + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
            *reinterpret_cast<uint2*>(swa_kv.V + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
        }
    } else {
        GlobalKv glb_kv = glb_kv_for_slot(glb_base, slot);
        if (pos < 0 || pos >= glb_kv.max_ctx) return;
        const size_t hidx = (size_t)pos * NKVH + kh;
        if (kv_mode == KV_TQ3) {
            store_tq3_head_warp(kv, glb_kv.k_lo2, glb_kv.k_hi1, glb_kv.k_sc, hidx, lane);
            store_tq3_head_warp(vv, glb_kv.v_lo2, glb_kv.v_hi1, glb_kv.v_sc, hidx, lane);
        } else if (kv_mode == KV_Q4) {
            store_q4_head_warp(kv, glb_kv.k_q4, glb_kv.k_s4, hidx, lane);
            store_q4_head_warp(vv, glb_kv.v_q4, glb_kv.v_s4, hidx, lane);
        } else {
            half2 hk0 = __floats2half2_rn(kv[0], kv[1]), hk1 = __floats2half2_rn(kv[2], kv[3]);
            half2 hv0 = __floats2half2_rn(vv[0], vv[1]), hv1 = __floats2half2_rn(vv[2], vv[3]);
            *reinterpret_cast<uint2*>(glb_kv.k_f16 + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
            *reinterpret_cast<uint2*>(glb_kv.v_f16 + hidx * HD + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
        }
    }
}

// 4-warp Tensor Core Split-K Batched Decode Attention:
// Grid: dim3(nch, NKVH, B), Block: 128 (4 warps). Each CTA processes 1 (chunk, kv_head, batch_item)
// against that item's own KV slot and position! 100% coalesced + zero dynamic SMEM!
template <int IS_SWA, int KV_TYPE>
__global__ void __launch_bounds__(128, 4)
k_mg2_attn_batch_tc(
    const half* __restrict__ q_in,
    SwaKv swa_base, GlobalKv glb_base,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int nch, const BatchParams* __restrict__ d_bp) {
    const int ch = blockIdx.x;
    const int kh = blockIdx.y;
    const int m  = blockIdx.z;
    if (!d_bp || m >= d_bp->B) return;

    const int slot = d_bp->slot_ids[m];
    const int pos  = d_bp->positions[m];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int p_min = IS_SWA ? max(0, pos - (SWA_WIN - 1)) : 0;
    const int p_max = pos + 1;
    const int plen  = p_max - p_min;
    const int chunk = (((plen + nch - 1) / nch) + 31) & ~31;
    const int c0    = p_min + ch * chunk;
    const int c1    = min(p_max, c0 + chunk);
    const size_t base_pi = (((size_t)m * NKVH + kh) * nch + ch) * GQA;
    if (c0 >= c1) {
        if (tid < GQA) {
            part_m[base_pi + tid] = -INFINITY;
            part_l[base_pi + tid] = 0.0f;
        }
        return;
    }

    const SwaKv swa_kv = swa_kv_for_slot(swa_base, slot);
    const GlobalKv glb_kv = glb_kv_for_slot(glb_base, slot);

    const half* qrow = q_in + ((size_t)m * NQH + kh * GQA) * HD;
    const half* q0p  = qrow + g * HD;
    const half* q1p  = qrow + (g + 8) * HD;

    union SmemUnion {
        struct {
            half sK[32 * 136];
            half sV[128 * 40 + 16];
        } kv;
        float sm_o[4][16][64];
    };
    __shared__ SmemUnion su;
    __shared__ float sm_m[4][16];
    __shared__ float sm_l[4][16];
    __shared__ float sKsc[32];
    __shared__ float sVsc[32];

    auto Ks = [&](int ii, int d) -> half& { return su.kv.sK[ii * 136 + d]; };
    auto Vs = [&](int d, int ii) -> half& { return su.kv.sV[d * 40 + ((d >> 4) << 1) + ii]; };
    const uint32_t tq3_lut = (!IS_SWA && KV_TYPE == 2) ? make_tq3_pair_lut(lane) : 0u;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    auto load_k_tile = [&](int t_idx, int k0, int cnt) {
        const int ii  = t_idx >> 2;
        const int seg = t_idx & 3;
        const bool valid = (ii < cnt);
        half* kdst = &Ks(ii, seg * 32);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg == 0) sKsc[ii] = valid ? __half2float(__ldg(glb_kv.k_sc + hidx)) : 0.0f;
            const uint2 lo = valid ? __ldg(reinterpret_cast<const uint2*>(glb_kv.k_lo2 + hidx * 8 + seg * 2)) : make_uint2(0u, 0u);
            const uint32_t hi = valid ? __ldg(glb_kv.k_hi1 + hidx * 4 + seg) : 0u;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
            const uint32_t los[2] = {lo.x, lo.y};
            uint4* kdst4 = reinterpret_cast<uint4*>(kdst);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t lw = los[w];
                const uint32_t hw = (w == 0) ? hi : (hi >> 16);
                uint4 pk0, pk1;
                pk0.x = decode_tq3_pair(tq3_lut, (lw >>  0) & 0xFu, (hw >>  0) & 3u) & msk;
                pk0.y = decode_tq3_pair(tq3_lut, (lw >>  4) & 0xFu, (hw >>  2) & 3u) & msk;
                pk0.z = decode_tq3_pair(tq3_lut, (lw >>  8) & 0xFu, (hw >>  4) & 3u) & msk;
                pk0.w = decode_tq3_pair(tq3_lut, (lw >> 12) & 0xFu, (hw >>  6) & 3u) & msk;
                pk1.x = decode_tq3_pair(tq3_lut, (lw >> 16) & 0xFu, (hw >>  8) & 3u) & msk;
                pk1.y = decode_tq3_pair(tq3_lut, (lw >> 20) & 0xFu, (hw >> 10) & 3u) & msk;
                pk1.z = decode_tq3_pair(tq3_lut, (lw >> 24) & 0xFu, (hw >> 12) & 3u) & msk;
                pk1.w = decode_tq3_pair(tq3_lut, (lw >> 28) & 0xFu, (hw >> 14) & 3u) & msk;
                kdst4[w * 2 + 0] = pk0;
                kdst4[w * 2 + 1] = pk1;
            }
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int rslot = p % SWA_RING;
                const size_t hidx = (size_t)rslot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.k_sc + hidx * 4 + seg));
                    const uint4* qp = reinterpret_cast<const uint4*>(swa_kv.k_q8 + hidx * HD + seg * 32);
                    half2* kd2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const uint4 q4 = __ldg(qp + g);
                        const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = ws[w];
                            kd2[g * 8 + w * 2 + 0] = __floats2half2_rn((float)(int8_t)(u & 0xFFu) * sc, (float)(int8_t)((u >> 8) & 0xFFu) * sc);
                            kd2[g * 8 + w * 2 + 1] = __floats2half2_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc, (float)(int8_t)(u >> 24) * sc);
                        }
                    }
                } else {
                    const half* ksrc = swa_kv.K + hidx * HD + seg * 32;
                    ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                    ((uint4*)kdst)[2] = ((const uint4*)ksrc)[2]; ((uint4*)kdst)[3] = ((const uint4*)ksrc)[3];
                }
            } else if constexpr (KV_TYPE == 0) {
                const half* ksrc = glb_kv.k_f16 + ((size_t)p * NKVH + kh) * HD + seg * 32;
                ((uint4*)kdst)[0] = ((const uint4*)ksrc)[0]; ((uint4*)kdst)[1] = ((const uint4*)ksrc)[1];
                ((uint4*)kdst)[2] = ((const uint4*)ksrc)[2]; ((uint4*)kdst)[3] = ((const uint4*)ksrc)[3];
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.k_s4 + hidx * 4 + seg));
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(glb_kv.k_q4 + hidx * 16 + seg * 4));
                const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
                half2* kdst2 = reinterpret_cast<half2*>(kdst);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const int q0 = (int)((v >> (4 * i)) & 0xFu) - 8;
                        const int q1 = (int)((v >> (4 * i + 4)) & 0xFu) - 8;
                        kdst2[w * 4 + (i >> 1)] = __floats2half2_rn((float)q0 * sc, (float)q1 * sc);
                    }
                }
            }
        } else {
            ((uint4*)kdst)[0] = make_uint4(0, 0, 0, 0); ((uint4*)kdst)[1] = make_uint4(0, 0, 0, 0);
            ((uint4*)kdst)[2] = make_uint4(0, 0, 0, 0); ((uint4*)kdst)[3] = make_uint4(0, 0, 0, 0);
        }
    };

    auto load_v_tile = [&](int t_idx, int k0, int cnt) {
        const int ii  = t_idx >> 2;
        const int seg = t_idx & 3;
        const int d0  = seg * 32;
        const bool valid = (ii < cnt);
        if constexpr (!IS_SWA && KV_TYPE == 2) {
            const size_t hidx = (size_t)(k0 + ii) * NKVH + kh;
            if (seg == 0) sVsc[ii] = valid ? __half2float(__ldg(glb_kv.v_sc + hidx)) : 0.0f;
            const uint2 lo = valid ? __ldg(reinterpret_cast<const uint2*>(glb_kv.v_lo2 + hidx * 8 + seg * 2)) : make_uint2(0u, 0u);
            const uint32_t hi = valid ? __ldg(glb_kv.v_hi1 + hidx * 4 + seg) : 0u;
            const uint32_t msk = valid ? 0xFFFFFFFFu : 0u;
            const uint32_t los[2] = {lo.x, lo.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t lw = los[w];
                const uint32_t hw = (w == 0) ? hi : (hi >> 16);
#pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const uint32_t v2 = decode_tq3_pair(tq3_lut, (lw >> (2 * i)) & 0xFu, (hw >> i) & 3u) & msk;
                    Vs(d0 + w * 16 + i + 0, ii) = __ushort_as_half((uint16_t)v2);
                    Vs(d0 + w * 16 + i + 1, ii) = __ushort_as_half((uint16_t)(v2 >> 16));
                }
            }
            return;
        }
        if (valid) {
            const int p = k0 + ii;
            if constexpr (IS_SWA) {
                const int rslot = p % SWA_RING;
                const size_t hidx = (size_t)rslot * NKVH + kh;
                if (swa_kv.use_q8) {
                    const float sc = __half2float(__ldg(swa_kv.v_sc + hidx * 4 + seg));
                    const uint4* qp = reinterpret_cast<const uint4*>(swa_kv.v_q8 + hidx * HD + d0);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const uint4 q4 = __ldg(qp + g);
                        const uint32_t ws[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = ws[w];
                            Vs(d0 + g * 16 + w * 4 + 0, ii) = __float2half_rn((float)(int8_t)(u & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 1, ii) = __float2half_rn((float)(int8_t)((u >> 8) & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 2, ii) = __float2half_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc);
                            Vs(d0 + g * 16 + w * 4 + 3, ii) = __float2half_rn((float)(int8_t)(u >> 24) * sc);
                        }
                    }
                } else {
                    const uint4* vsrc = reinterpret_cast<const uint4*>(swa_kv.V + hidx * HD + d0);
#pragma unroll
                    for (int g8 = 0; g8 < 4; ++g8) {
                        const uint4 v4 = vsrc[g8];
                        const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                            Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                            Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                        }
                    }
                }
            } else if constexpr (KV_TYPE == 0) {
                const uint4* vsrc = reinterpret_cast<const uint4*>(glb_kv.v_f16 + ((size_t)p * NKVH + kh) * HD + d0);
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    const uint4 v4 = vsrc[g8];
                    const uint32_t us[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const half2 h2 = *reinterpret_cast<const half2*>(&us[j]);
                        Vs(d0 + g8 * 8 + j * 2 + 0, ii) = __low2half(h2);
                        Vs(d0 + g8 * 8 + j * 2 + 1, ii) = __high2half(h2);
                    }
                }
            } else {
                const size_t hidx = (size_t)p * NKVH + kh;
                const float sc = __half2float(__ldg(glb_kv.v_s4 + hidx * 4 + seg));
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(glb_kv.v_q4 + hidx * 16 + seg * 4));
                const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = ws[w];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = (int)((v >> (4 * i)) & 0xFu) - 8;
                        Vs(d0 + w * 8 + i, ii) = __float2half_rn((float)q * sc);
                    }
                }
            }
        } else {
            const half hz = __float2half(0.0f);
#pragma unroll
            for (int k = 0; k < 32; ++k) Vs(d0 + k, ii) = hz;
        }
    };

    for (int k0 = c0; k0 < c1; k0 += 32) {
        const int cnt = min(32, c1 - k0);
        load_k_tile(tid, k0, cnt);
        load_v_tile(tid, k0, cnt);
        __syncthreads();

        const int p0 = k0 + warp * 8 + tig * 2;
        const int p1 = p0 + 1;
        if (k0 + warp * 8 < c1) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + tig * 2;
                const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0));
                const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0));
                const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(q0p + d0 + 8));
                const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(q1p + d0 + 8));
                const half* kp = &Ks(warp * 8 + g, d0);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + 8);
                mma_f16_16816(s0, s1, s2, s3, q0, q1, q2, q3, b0, b1);
            }
            if constexpr (!IS_SWA && KV_TYPE == 2) {
                const int jj = warp * 8 + tig * 2;
                const float ks0 = sKsc[jj];
                const float ks1 = sKsc[jj + 1];
                s0 *= ks0; s2 *= ks0;
                s1 *= ks1; s3 *= ks1;
            }
            if (p0 >= c1) { s0 = -INFINITY; s2 = -INFINITY; }
            if (p1 >= c1) { s1 = -INFINITY; s3 = -INFINITY; }

            float mb0 = fmaxf(s0, s1), mb1 = fmaxf(s2, s3);
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

            const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
            const float corr0 = (m0 == -INFINITY || mn0 == -INFINITY) ? 0.0f : __expf(m0 - mn0);
            const float corr1 = (m1 == -INFINITY || mn1 == -INFINITY) ? 0.0f : __expf(m1 - mn1);
            if (corr0 != 1.0f || corr1 != 1.0f) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= corr0; o[dt][1] *= corr0;
                    o[dt][2] *= corr1; o[dt][3] *= corr1;
                }
            }
            const float e0 = (s0 == -INFINITY) ? 0.0f : __expf(s0 - mn0);
            const float e1 = (s1 == -INFINITY) ? 0.0f : __expf(s1 - mn0);
            const float e2 = (s2 == -INFINITY) ? 0.0f : __expf(s2 - mn1);
            const float e3 = (s3 == -INFINITY) ? 0.0f : __expf(s3 - mn1);
            float lb0 = e0 + e1, lb1 = e2 + e3;
            lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
            lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
            m0 = mn0; l0 = fmaf(l0, corr0, lb0);
            m1 = mn1; l1 = fmaf(l1, corr1, lb1);

            float pv0 = e0, pv1 = e1, pv2 = e2, pv3 = e3;
            if constexpr (!IS_SWA && KV_TYPE == 2) {
                const int jj = warp * 8 + tig * 2;
                const float vs0 = sVsc[jj];
                const float vs1 = sVsc[jj + 1];
                pv0 *= vs0; pv2 *= vs0;
                pv1 *= vs1; pv3 *= vs1;
            }
            const half2 p01 = __floats2half2_rn(pv0, pv1);
            const half2 p23 = __floats2half2_rn(pv2, pv3);
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p01);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p23);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const half* vp = &Vs(dt * 8 + g, warp * 8);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vp + tig * 2);
                mma_f16_16816(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa0, pa1, 0u, 0u, b0, 0u);
            }
        }
        __syncthreads();
    }

    // Merge 4 warps' online-softmax accumulators in shared memory!
    if (tig == 0) {
        sm_m[warp][g]     = m0; sm_l[warp][g]     = l0;
        sm_m[warp][g + 8] = m1; sm_l[warp][g + 8] = l1;
    }
    __syncthreads();

    if (tid < GQA) {
        const float Mh = fmaxf(fmaxf(sm_m[0][tid], sm_m[1][tid]), fmaxf(sm_m[2][tid], sm_m[3][tid]));
        float Lh = 0.0f;
        if (Mh != -INFINITY) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (sm_m[u][tid] != -INFINITY) Lh = fmaf(sm_l[u][tid], __expf(sm_m[u][tid] - Mh), Lh);
            }
        }
        part_m[base_pi + tid] = Mh;
        part_l[base_pi + tid] = Lh;
    }

    // Merge 128 output dims in two 64-dim halves using su.sm_o[4][16][64] (16 KB <= 18.9 KB!)
    for (int half_d = 0; half_d < 2; ++half_d) {
        const int dt_base = half_d * 8;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 8 + tig * 2;
            su.sm_o[warp][g][d0]         = o[dt_base + dt][0];
            su.sm_o[warp][g][d0 + 1]     = o[dt_base + dt][1];
            su.sm_o[warp][g + 8][d0]     = o[dt_base + dt][2];
            su.sm_o[warp][g + 8][d0 + 1] = o[dt_base + dt][3];
        }
        __syncthreads();
        for (int h = warp; h < GQA; h += 4) {
            const float Mh = fmaxf(fmaxf(sm_m[0][h], sm_m[1][h]), fmaxf(sm_m[2][h], sm_m[3][h]));
            const float sc0 = (Mh == -INFINITY || sm_m[0][h] == -INFINITY) ? 0.0f : __expf(sm_m[0][h] - Mh);
            const float sc1 = (Mh == -INFINITY || sm_m[1][h] == -INFINITY) ? 0.0f : __expf(sm_m[1][h] - Mh);
            const float sc2 = (Mh == -INFINITY || sm_m[2][h] == -INFINITY) ? 0.0f : __expf(sm_m[2][h] - Mh);
            const float sc3 = (Mh == -INFINITY || sm_m[3][h] == -INFINITY) ? 0.0f : __expf(sm_m[3][h] - Mh);
            for (int dl = lane; dl < 64; dl += 32) {
                const float val = su.sm_o[0][h][dl] * sc0 + su.sm_o[1][h][dl] * sc1
                                + su.sm_o[2][h][dl] * sc2 + su.sm_o[3][h][dl] * sc3;
                part_o[(base_pi + h) * HD + half_d * 64 + dl] = val;
            }
        }
        __syncthreads();
    }
}

template <int IS_SWA, int KV_TYPE>
inline void launch_batch_attn_tc(
    cudaStream_t st, dim3 grid,
    const half* q_in, SwaKv swa_base, GlobalKv glb_base,
    float* part_m, float* part_l, float* part_o,
    int nch, const BatchParams* d_bp) {
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(k_mg2_attn_batch_tc<IS_SWA, KV_TYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    k_mg2_attn_batch_tc<IS_SWA, KV_TYPE><<<grid, 128, 0, st>>>(
        q_in, swa_base, glb_base, part_m, part_l, part_o, nch, d_bp);
}

// Fast GPU-to-GPU shared-prefix clone across all 52 layers (Global [0..n_prefix) + SWA [max(0,n_prefix-SWA_WIN)..n_prefix)).
// Grid: dim3(NLAY, NKVH), Block: 256 (8 warps = 8 positions in parallel per (layer, head)).
__global__ void __launch_bounds__(256)
k_mg2_fork_kv(AllKvPtrs kvs, int src_slot, int dst_slot, int n_prefix) {
    if (src_slot == dst_slot || n_prefix <= 0) return;
    const int l    = blockIdx.x;
    const int kh   = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (kvs.is_swa[l]) {
        const SwaKv src = swa_kv_for_slot(kvs.swa[l], src_slot);
        const SwaKv dst = swa_kv_for_slot(kvs.swa[l], dst_slot);
        const int p0 = max(0, n_prefix - SWA_WIN);
        for (int p = p0 + warp; p < n_prefix; p += 8) {
            const int r = p % SWA_RING;
            const size_t h = (size_t)r * NKVH + kh;
            if (src.use_q8) {
                reinterpret_cast<uint32_t*>(dst.k_q8 + h * HD)[lane] = reinterpret_cast<const uint32_t*>(src.k_q8 + h * HD)[lane];
                reinterpret_cast<uint32_t*>(dst.v_q8 + h * HD)[lane] = reinterpret_cast<const uint32_t*>(src.v_q8 + h * HD)[lane];
                if (lane < 4) { dst.k_sc[h * 4 + lane] = src.k_sc[h * 4 + lane]; dst.v_sc[h * 4 + lane] = src.v_sc[h * 4 + lane]; }
            } else {
                reinterpret_cast<uint2*>(dst.K + h * HD)[lane] = reinterpret_cast<const uint2*>(src.K + h * HD)[lane];
                reinterpret_cast<uint2*>(dst.V + h * HD)[lane] = reinterpret_cast<const uint2*>(src.V + h * HD)[lane];
            }
        }
    } else {
        const GlobalKv src = glb_kv_for_slot(kvs.glb[l], src_slot);
        const GlobalKv dst = glb_kv_for_slot(kvs.glb[l], dst_slot);
        const int np = min(n_prefix, src.max_ctx);
        for (int p = warp; p < np; p += 8) {
            const size_t h = (size_t)p * NKVH + kh;
            if (src.mode == KV_TQ3) {
                if (lane < 8) { dst.k_lo2[h * 8 + lane] = src.k_lo2[h * 8 + lane]; dst.v_lo2[h * 8 + lane] = src.v_lo2[h * 8 + lane]; }
                if (lane < 4) { dst.k_hi1[h * 4 + lane] = src.k_hi1[h * 4 + lane]; dst.v_hi1[h * 4 + lane] = src.v_hi1[h * 4 + lane]; }
                if (lane == 0) { dst.k_sc[h] = src.k_sc[h]; dst.v_sc[h] = src.v_sc[h]; }
            } else if (src.mode == KV_Q4) {
                if (lane < 16) { dst.k_q4[h * 16 + lane] = src.k_q4[h * 16 + lane]; dst.v_q4[h * 16 + lane] = src.v_q4[h * 16 + lane]; }
                if (lane < 4)  { dst.k_s4[h * 4 + lane]  = src.k_s4[h * 4 + lane];  dst.v_s4[h * 4 + lane]  = src.v_s4[h * 4 + lane]; }
            } else {
                reinterpret_cast<uint2*>(dst.k_f16 + h * HD)[lane] = reinterpret_cast<const uint2*>(src.k_f16 + h * HD)[lane];
                reinterpret_cast<uint2*>(dst.v_f16 + h * HD)[lane] = reinterpret_cast<const uint2*>(src.v_f16 + h * HD)[lane];
            }
        }
    }
}

}  // namespace mg2
