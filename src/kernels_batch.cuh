// Heterogeneous continuous-batching kernels for Qwen4-35B-A3B (B = 1..64 independent slots & positions).
// Reuses all batched weight / HC / MoE kernels from kernels_prefill.cuh and adds per-slot stateful ops
// (PLE dilated conv, GDN recurrent step, QK-prep + QSA indexer + FlashAttention).
#pragma once
#include "kernels_prefill.cuh"

constexpr int Q4_MAX_BATCH = 64;

struct Q4BatchParams {
    int B;
    int slots[Q4_MAX_BATCH];
    int positions[Q4_MAX_BATCH];
};

// ---------------------------------------------------------------------------------------------- PLE (heterogeneous batch)
// Grid: dim3(HCD / 256, B), Block: 256. Each slot has its own ple_ring slice of 16 * HCD floats.
__global__ void k_ple_apply_batch(const float* value, const float* st, const float* ncv, const float* conv_w,
                                  float* ple_ring_all, float* res, float eps, const Q4BatchParams* bp) {
    const int b = blockIdx.y;
    if (b >= bp->B) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = c / NE, j = c % NE;
    const int slot = bp->slots[b];
    const int pos = bp->positions[b];
    float* ring = ple_ring_all + (size_t)slot * 16 * HCD;

    const float gate = st[b * 8 + s];
    const float gated = value[(size_t)b * NE + j] * gate;
    const float nrm = gated * rsqrtf(gate * gate * st[b * 8 + 4] + eps) * ncv[c];

    float acc = conv_w[c * 4 + 3] * nrm;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = pos - (3 - k) * 3;
        if (p >= 0) acc += conv_w[c * 4 + k] * ring[(p & 15) * HCD + c];
    }
    res[(size_t)b * HCD + c] += gated + siluf_(acc);
    ring[(pos & 15) * HCD + c] = nrm;
}

// ---------------------------------------------------------------------------------------------- GDN (heterogeneous batch)
// 1-step causal conv over B heterogeneous slots. Grid: dim3(8192 / 256, B), Block: 256.
__global__ void k_gdn_conv_batch(const float* qkvz, const float* conv_w, float* gdn_ring_all,
                                 int n_gdn, int gdn_idx, float* out, const Q4BatchParams* bp) {
    const int b = blockIdx.y;
    if (b >= bp->B) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = bp->slots[b];
    const int pos = bp->positions[b];
    float* ring = gdn_ring_all + ((size_t)slot * n_gdn + gdn_idx) * 4 * 8192;
    const float* w = conv_w + c * 4;

    const float h0 = pos - 3 >= 0 ? ring[((pos - 3) & 3) * 8192 + c] : 0.f;
    const float h1 = pos - 2 >= 0 ? ring[((pos - 2) & 3) * 8192 + c] : 0.f;
    const float h2 = pos - 1 >= 0 ? ring[((pos - 1) & 3) * 8192 + c] : 0.f;
    const float x = qkvz[(size_t)b * 12352 + c];
    out[(size_t)b * 8192 + c] = siluf_(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
    ring[(pos & 3) * 8192 + c] = x;
}

// 1-step delta rule over B heterogeneous slots in parallel! Grid: dim3(32, 4, B), Block: 128.
__global__ void __launch_bounds__(128) k_gdn_step_batch(const float* qn, const float* kn, const float* conv,
                                                        const float* gb, float* gdn_S_all, int n_gdn, int gdn_idx,
                                                        float* o, const Q4BatchParams* bp) {
    const int b = blockIdx.z;
    if (b >= bp->B) return;
    const int h = blockIdx.x, c = blockIdx.y, kh = h & 15;
    const int t_ = threadIdx.x, warp = t_ >> 5, lane = t_ & 31;
    const int slot = bp->slots[b];

    __shared__ float qs[128], ks[128], vs[32], red[4][32], red2[4][32];
    const int col = c * 32 + lane;
    float* S = gdn_S_all + ((size_t)slot * n_gdn + gdn_idx) * 32 * 16384;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;

    qs[t_] = qn[(size_t)b * 2048 + kh * 128 + t_];
    ks[t_] = kn[(size_t)b * 2048 + kh * 128 + t_];
    if (t_ < 32) vs[t_] = conv[(size_t)b * 8192 + 4096 + h * 128 + c * 32 + t_];
    __syncthreads();

    float sreg[32];
    float kvp = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float sv = Sp[r * 128];
        sreg[r] = sv;
        kvp += sv * ks[warp * 32 + r];
    }
    red[warp][lane] = kvp;
    __syncthreads();

    const float g = gb[b * 64 + h], beta = gb[b * 64 + 32 + h];
    const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
    const float delta = (vs[lane] - kvj) * beta;

    float op = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float nv = g * sreg[r] + ks[warp * 32 + r] * delta;
        Sp[r * 128] = nv;
        op += nv * qs[warp * 32 + r];
    }
    red2[warp][lane] = op;
    __syncthreads();
    if (warp == 0) o[(size_t)b * 4096 + h * 128 + col] = red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane];
}

// ---------------------------------------------------------------------------------------------- QSA Attention (heterogeneous batch)
// Q/K RMSNorm + RoPE + per-slot KV write. Grid: dim3(B, 18), Block: 256.
template <typename KT>
__global__ void __launch_bounds__(256) k_qk_prep_batch(const float* qkv, const float* qn_w, const float* kn_w,
                                                       float* qout, KT* kc_all, KT* vc_all,
                                                       __half* ksc_all, __half* vsc_all,
                                                       int n_attn, int attn_idx, int max_ctx,
                                                       float eps, float rope_base, int n_rot,
                                                       const Q4BatchParams* bp) {
    const int tok = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    if (tok >= bp->B) return;
    const int slot = bp->slots[tok];
    const int p = bp->positions[tok];
    const float* row = qkv + (size_t)tok * 9216;
    __shared__ float xs[256], red[8];
    float x;
    const float* w;
    if (b < 16) { x = row[b * 512 + t]; w = qn_w; }
    else { x = row[8192 + (b - 16) * 256 + t]; w = kn_w; }
    float sq = warp_sum(x * x);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    float tot = 0.f; for (int i = 0; i < 8; ++i) tot += red[i];
    x = x * rsqrtf(tot / 256.f + eps) * w[t];
    xs[t] = x;
    __syncthreads();
    const int half = n_rot / 2;
    float y = x;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float theta = (float)p * powf(rope_base, -2.f * (float)i / (float)n_rot);
        float sn, cs; sincosf(theta, &sn, &cs);
        if (t < half) y = xs[t] * cs - xs[t + half] * sn;
        else y = xs[t - half] * sn + xs[t] * cs;
    }
    if (b < 16) {
        qout[((size_t)tok * 16 + b) * 256 + t] = y;
    } else {
        const int kvh = b - 16;
        const size_t lay_off = (size_t)slot * n_attn + attn_idx;
        KT* kc = kc_all + lay_off * (size_t)max_ctx * 512;
        KT* vc = vc_all + lay_off * (size_t)max_ctx * 512;
        __half* ksc = ksc_all ? (ksc_all + lay_off * (size_t)max_ctx * 16) : nullptr;
        __half* vsc = vsc_all ? (vsc_all + lay_off * (size_t)max_ctx * 16) : nullptr;
        kv_put(kc, ksc, (size_t)p * 2 + kvh, t, y);
        kv_put(vc, vsc, (size_t)p * 2 + kvh, t, row[8704 + kvh * 256 + t]);
    }
}

// Per-slot indexer prep + 4-token block pooling. Grid: dim3(B, 5), Block: 128.
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_prep_batch(const float* qraw, const float* kraw,
                                                        const float* qn_w, const float* kn_w,
                                                        float base, int n_rot,
                                                        __half* raw_all, PT* pool_all,
                                                        int n_attn, int attn_idx, int pool_stride,
                                                        float* qout, const Q4BatchParams* bp) {
    __shared__ float xs[128], red[4];
    const int tok = blockIdx.x, blk = blockIdx.y, i = threadIdx.x;
    if (tok >= bp->B) return;
    const int slot = bp->slots[tok];
    const int pos = bp->positions[tok];
    if (blk < 4) {
        if ((pos + 1) / 4 <= QSA_TOPB) return;
        const float x = qraw[(size_t)tok * 512 + blk * 128 + i];
        const float r = rms128(x, red, i);
        // Text batch decode RoPE at scalar position `pos`
        const float vx = x * r * qn_w[i];
        xs[i] = vx;
        __syncthreads();
        const int half = n_rot / 2;
        float y = vx;
        if (i < n_rot) {
            const int j = i < half ? i : i - half;
            const float th = (float)pos * powf(base, -2.f * (float)j / (float)n_rot);
            float sn, cs; sincosf(th, &sn, &cs);
            y = i < half ? (xs[i] * cs - xs[i + half] * sn) : (xs[i - half] * sn + xs[i] * cs);
        }
        qout[(size_t)tok * 512 + blk * 128 + i] = y;
        return;
    }
    const size_t lay_off = (size_t)slot * n_attn + attn_idx;
    __half* raw_cache = raw_all + lay_off * (size_t)IDX_RAW_RING * 128;
    PT* pool_cache = pool_all + lay_off * (size_t)pool_stride * 128;
    const float k = kraw[(size_t)tok * 128 + i];
    const __half kh = __float2half(k);
    raw_cache[(size_t)(pos & IDX_RAW_MASK) * 128 + i] = kh;
    if ((pos + 1) % 4 != 0) return;
    const int pblk = pos / 4;
    float m = __half2float(kh);
    for (int d = 1; d < 4; ++d) m += __half2float(raw_cache[(size_t)((pos - d) & IDX_RAW_MASK) * 128 + i]);
    m *= 0.25f;
    const float r = rms128(m, red, i);
    const float vx = m * r * kn_w[i];
    xs[i] = vx;
    __syncthreads();
    const int half = n_rot / 2;
    float y = vx;
    if (i < n_rot) {
        const int j = i < half ? i : i - half;
        const float th = (float)(pblk * 4) * powf(base, -2.f * (float)j / (float)n_rot);
        float sn, cs; sincosf(th, &sn, &cs);
        y = i < half ? (xs[i] * cs - xs[i + half] * sn) : (xs[i - half] * sn + xs[i] * cs);
    }
    pool_put(pool_cache, (size_t)pblk * 128 + i, y);
}

// Per-slot QSA block scoring. Grid: dim3(ceil(max_nv / 128), B), Block: 128.
template <typename PT>
__global__ void __launch_bounds__(128) k_qsa_score_batch(const float* q, const PT* pool_all,
                                                         int n_attn, int attn_idx, int pool_stride,
                                                         int ld, float* scores, const Q4BatchParams* bp) {
    __shared__ float qs[512];
    const int t = blockIdx.y;
    if (t >= bp->B) return;
    const int slot = bp->slots[t];
    const int nv = (bp->positions[t] + 1) / 4;
    if (nv <= QSA_TOPB || blockIdx.x * 128 >= nv) return;
    for (int i = threadIdx.x; i < 512; i += 128) qs[i] = q[(size_t)t * 512 + i];
    __syncthreads();
    const int b = blockIdx.x * 128 + threadIdx.x;
    if (b >= nv) return;
    const PT* pool_cache = pool_all + ((size_t)slot * n_attn + attn_idx) * (size_t)pool_stride * 128;
    const PT* kp = pool_cache + (size_t)b * 128;
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = 0.f;
#pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            const float4 k4 = pool_get4(kp, i);
            d += qs[h * 128 + 4 * i] * k4.x + qs[h * 128 + 4 * i + 1] * k4.y + qs[h * 128 + 4 * i + 2] * k4.z + qs[h * 128 + 4 * i + 3] * k4.w;
        }
        s += fmaxf(d, 0.f);
    }
    scores[(size_t)t * ld + b] = s * 0.08838834764831845f;
}

// Per-slot QSA top-512 block selection. Grid: B, Block: 1024.
__global__ void __launch_bounds__(1024) k_qsa_topk_batch(const float* scores, int ld, int* sel, int* nsel,
                                                         const Q4BatchParams* bp) {
    const int t = blockIdx.x;
    if (t >= bp->B) return;
    const int pos = bp->positions[t], nv = (pos + 1) / 4;
    if (nv <= QSA_TOPB) { if (threadIdx.x == 0) nsel[t] = 0; return; }
    qsa_select_block(scores + (size_t)t * ld, nv, pos, sel + (size_t)t * QSA_SEL, nsel + t);
}

// Per-slot gated attention (dense or QSA-selected). Grid: dim3(B, 2 kv heads), Block: 256 (8 warps = 8 Q heads).
template <typename KT>
__global__ void __launch_bounds__(256) k_attn_batch(const float* q, const KT* kc_all, const KT* vc_all,
                                                    const __half* ksc_all, const __half* vsc_all,
                                                    int n_attn, int attn_idx, int max_ctx,
                                                    const float* qkv, float scale,
                                                    const int* sel, const int* nsel, float* att,
                                                    const Q4BatchParams* bp) {
    const int t = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= bp->B) return;
    const int slot = bp->slots[t];
    const int pos = bp->positions[t];
    const int h = kvh * 8 + warp;

    const size_t lay_off = (size_t)slot * n_attn + attn_idx;
    const KT* kc = kc_all + lay_off * (size_t)max_ctx * 512;
    const KT* vc = vc_all + lay_off * (size_t)max_ctx * 512;
    const __half* ksc = ksc_all ? (ksc_all + lay_off * (size_t)max_ctx * 16) : nullptr;
    const __half* vsc = vsc_all ? (vsc_all + lay_off * (size_t)max_ctx * 16) : nullptr;

    __shared__ __align__(16) float qs[8][256];
    for (int i = lane; i < 256; i += 32) qs[warp][i] = q[((size_t)t * 16 + h) * 256 + i] * scale;
    __syncwarp();

    const int ns = nsel ? nsel[t] : 0;
    const int n = ns > 0 ? ns : pos + 1;
    const int* sl = sel + (size_t)t * QSA_SEL;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < n; k0 += 32) {
        const int ii = k0 + lane;
        float s = -INFINITY;
        int kk = 0;
        if (ii < n) {
            kk = ns > 0 ? sl[ii] : ii;
            float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (std::is_same<KT, int8_t>::value) {
                const size_t row = (size_t)kk * 2 + kvh;
                const uint2* kp = (const uint2*)(kc + row * 256);
#pragma unroll
                for (int bl = 0; bl < 8; ++bl) {
                    const float sc = __half2float(ksc[row * 8 + bl]);
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const int c = bl * 4 + c4;
                        const uint2 u = kp[c];
                        const int8_t* k8 = (const int8_t*)&u;
                        const float4 qa = *(const float4*)&qs[warp][c * 8], qb = *(const float4*)&qs[warp][c * 8 + 4];
                        d[0] += qa.x * ((float)k8[0] * sc); d[1] += qa.y * ((float)k8[1] * sc);
                        d[2] += qa.z * ((float)k8[2] * sc); d[3] += qa.w * ((float)k8[3] * sc);
                        d[4] += qb.x * ((float)k8[4] * sc); d[5] += qb.y * ((float)k8[5] * sc);
                        d[6] += qb.z * ((float)k8[6] * sc); d[7] += qb.w * ((float)k8[7] * sc);
                    }
                }
            } else {
                const uint4* kp = (const uint4*)(kc + ((size_t)kk * 2 + kvh) * 256);
#pragma unroll 8
                for (int c = 0; c < 32; ++c) {
                    const uint4 u = kp[c];
                    const __half2* h2 = (const __half2*)&u;
                    const float4 qa = *(const float4*)&qs[warp][c * 8], qb = *(const float4*)&qs[warp][c * 8 + 4];
                    const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]), f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
                    d[0] += qa.x * f0.x; d[1] += qa.y * f0.y; d[2] += qa.z * f1.x; d[3] += qa.w * f1.y;
                    d[4] += qb.x * f2.x; d[5] += qb.y * f2.y; d[6] += qb.z * f3.x; d[7] += qb.w * f3.y;
                }
            }
            s = ((d[0] + d[1]) + (d[2] + d[3])) + ((d[4] + d[5]) + (d[6] + d[7]));
        }
        const float tmax = warp_max(s);
        const float mn = fmaxf(m, tmax);
        const float corr = __expf(m - mn);
        const float p = ii < n ? __expf(s - mn) : 0.f;
        l = l * corr + warp_sum(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        const int cnt = min(32, n - k0);
        for (int j = 0; j < cnt; ++j) {
            const float pj = __shfl_sync(0xffffffffu, p, j);
            const int kj = __shfl_sync(0xffffffffu, kk, j);
            if constexpr (std::is_same<KT, int8_t>::value) {
                float vf[8];
                kv_get8(vc, vsc, (size_t)kj * 2 + kvh, lane, vf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += pj * vf[i];
            } else {
                const uint4 vu = *(const uint4*)(vc + ((size_t)kj * 2 + kvh) * 256 + lane * 8);
                const __half2* v2 = (const __half2*)&vu;
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 f = __half22float2(v2[z]);
                    acc[2 * z] += pj * f.x;
                    acc[2 * z + 1] += pj * f.y;
                }
            }
        }
        m = mn;
    }
    const float* gate = qkv + (size_t)t * 9216 + h * 512 + 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) att[(size_t)t * 4096 + h * 256 + lane * 8 + i] = acc[i] / l * sigmoidf_(gate[i]);
}
