// Heterogeneous continuous-batching kernels for Mistral 5 Nano (B = 1..64 independent slots & positions).
// Included by m5_engine.cu after m5_prefill.cuh.
#pragma once

namespace m5 {

constexpr int M5_MAX_BATCH = 64;

struct M5BatchParams {
    int B;
    int slots[M5_MAX_BATCH];
    int positions[M5_MAX_BATCH];
};

// ---------------------------------------------------------------- Heterogeneous 1-step GDP (grid: dim3(GH, B), block: 256)
__global__ void __launch_bounds__(256) k_m5_gdp_batch(
    const float* __restrict__ proj, const float* __restrict__ conv_w, float* conv_all,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm, float* S_all, float* __restrict__ yout,
    const M5BatchParams* bp) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= bp->B) return;
    const int slot = bp->slots[b];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float qv[GK], kv[GNH][GK], vv[GNH][GV], ov[GV];
    __shared__ float beta[GNH], alpha_s;

    auto chan = [&](int i) {
        return i < GK ? h * GK + i : i < GK + GNH * GK ? GQ + h * GNH * GK + (i - GK) : GQ + GKK + h * GNH * GV + (i - GK - GNH * GK);
    };
    constexpr int NCH = GK + GNH * GK + GNH * GV;  // 704

    float* Sh = S_all + ((size_t)slot * GH + h) * GV * GK;
    float* conv_state = conv_all + (size_t)slot * 3 * GCONV;
    const float* p = proj + (size_t)b * GPROJ;

    float Sr[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) Sr[i][j] = Sh[(warp * 8 + i) * GK + lane + 32 * j];

    for (int i = tid; i < NCH; i += 256) {
        const int c = chan(i);
        const float x0 = conv_state[c], x1 = conv_state[GCONV + c], x2 = conv_state[2 * GCONV + c], x3 = p[c];
        const float* w = conv_w + (size_t)c * 4;
        float cv = __fmul_rn(w[0], x0);
        cv = __fadd_rn(cv, __fmul_rn(w[1], x1));
        cv = __fadd_rn(cv, __fmul_rn(w[2], x2));
        cv = __fadd_rn(cv, __fmul_rn(w[3], x3));
        conv_state[c] = x1; conv_state[GCONV + c] = x2; conv_state[2 * GCONV + c] = x3;
        cv = __fmul_rn(cv, sigmoidf_(cv));
        if (i < GK) qv[i] = cv;
        else if (i < GK + GNH * GK) kv[(i - GK) / GK][(i - GK) % GK] = cv;
        else vv[(i - GK - GNH * GK) / GV][(i - GK - GNH * GK) % GV] = cv;
    }
    __syncthreads();

    if (warp < 1 + GNH) {
        float* v = warp == 0 ? qv : kv[warp - 1];
        float ss = 0.f;
        for (int i = lane; i < GK; i += 32) ss += v[i] * v[i];
        ss = warp_sum(ss);
        const float den = __fsqrt_rn(__fadd_rn(ss, 1e-6f));
        for (int i = lane; i < GK; i += 32) {
            float r = __fdiv_rn(v[i], den);
            if (warp == 0) r = __fmul_rn(r, 0.08838834764831845f);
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

    if (warp < 2) {
        const int vi = warp * 32 + lane;
        const float g = p[GCONV + h * GV + vi];
        const float yv = __fmul_rn(ov[vi], __fmul_rn(g, sigmoidf_(g)));
        float ss = warp_sum(yv * yv);
        __shared__ float ss2[2];
        if (lane == 0) ss2[warp] = ss;
        asm volatile("bar.sync 1, 64;");
        const float den = __fsqrt_rn(__fadd_rn(__fdiv_rn(ss2[0] + ss2[1], (float)GV), EPS));
        yout[(size_t)b * GGATE + h * GV + vi] = __fmul_rn(__fdiv_rn(yv, den), o_norm[h * GV + vi]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) Sh[(warp * 8 + i) * GK + lane + 32 * j] = Sr[i][j];
}

// ---------------------------------------------------------------- Heterogeneous MQA Prep (FP8 packed, quant=1)
__global__ void __launch_bounds__(256) k_m5_mqa_prep_fp8_batch(
    const float* __restrict__ qkv, const float* __restrict__ ikraw,
    const float* __restrict__ kn_w, const float* __restrict__ kn_b,
    uint8_t* Kc_q, uint8_t* Kc_s, uint8_t* Vc_q, uint8_t* Vc_s,
    uint8_t* IKc_q, uint8_t* IKc_s, int max_ctx, const M5BatchParams* bp) {
    const int t = blockIdx.x;
    if (t >= bp->B) return;
    const int slot = bp->slots[t];
    const int pos = bp->positions[t];
    const size_t kv_off = (size_t)slot * max_ctx;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < 4) {
        const int is_v = warp >> 1, grp = warp & 1;
        const float* src = qkv + (size_t)t * QKV + NQH * HD + is_v * HD + grp * 128;
        uint8_t* dq = (is_v ? Vc_q : Kc_q) + (kv_off + pos) * HD + grp * 128;
        uint8_t* ds = (is_v ? Vc_s : Kc_s) + (kv_off + pos) * 2 + grp;
        float v[4], a = 0.f;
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
        if (lane == 0) IKc_s[kv_off + pos] = pow2_to_e8m0(sc);
#pragma unroll
        for (int j = 0; j < 4; j++) IKc_q[(kv_off + pos) * IDXD + lane + 32 * j] = f32_to_e4m3(__fmul_rn(v[j], inv));
    }
}

// ---------------------------------------------------------------- Heterogeneous MQA Prep (FP32, quant=0)
__global__ void __launch_bounds__(256) k_m5_mqa_prep_f32_batch(
    const float* __restrict__ qkv, const float* __restrict__ ikraw,
    const float* __restrict__ kn_w, const float* __restrict__ kn_b,
    float* Kc, float* Vc, float* IKc, int max_ctx, const M5BatchParams* bp) {
    const int t = blockIdx.x;
    if (t >= bp->B) return;
    const int slot = bp->slots[t];
    const int pos = bp->positions[t];
    const size_t kv_off = (size_t)slot * max_ctx;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < 4) {
        const float* src = qkv + (size_t)t * QKV + NQH * HD + (warp >> 1) * HD + (warp & 1) * 128;
        float* dst = ((warp >> 1) ? Vc : Kc) + (kv_off + pos) * HD + (warp & 1) * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[lane + 32 * j] = src[lane + 32 * j];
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
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = lane + 32 * j;
            IKc[(kv_off + pos) * IDXD + i] = __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v[j], mu), den), kn_w[i]), kn_b[i]);
        }
    }
}

// ---------------------------------------------------------------- Heterogeneous DSA Sparse Indexer (quant=1)
__global__ void __launch_bounds__(1024) k_m5_dsa_qprep_batch(
    const float* __restrict__ xa, const float* __restrict__ qn_w,
    const float* __restrict__ qn_b, const uint16_t* __restrict__ wp,
    float* __restrict__ qn_out, float* __restrict__ iw_out,
    int min_ctx, const M5BatchParams* bp) {
    const int t = blockIdx.x;
    if (t >= bp->B || bp->positions[t] + 1 <= min_ctx) return;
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

__global__ void __launch_bounds__(32) k_m5_dsa_qfp8_batch(float* __restrict__ iq, int min_ctx, const M5BatchParams* bp) {
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= bp->B || bp->positions[t] + 1 <= min_ctx) return;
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

// Grid: dim3((max_n + 31) / 32, tc), Block: 256. Each block scores 32 IKc positions for batch item `t = b_off + blockIdx.y`.
__global__ void __launch_bounds__(256) k_m5_dsa_score_batch(
    const float* __restrict__ iq, const float* __restrict__ iw,
    const uint8_t* __restrict__ IKc_q_all, const uint8_t* __restrict__ IKc_s_all,
    float* __restrict__ scores, int ld, int max_ctx, int min_ctx, int b_off, const M5BatchParams* bp) {
    const int loc = blockIdx.y;
    const int t = b_off + loc;
    if (t >= bp->B) return;
    const int n_t = bp->positions[t] + 1;
    if (n_t <= min_ctx) return;
    const int p0 = blockIdx.x * 32;
    if (p0 >= n_t) return;

    __shared__ float sq[DSA_NH][IDXD];
    __shared__ float sw[DSA_NH];
    const int tid = threadIdx.x;
    for (int i = tid; i < DSA_NH * IDXD; i += 256) sq[i / IDXD][i % IDXD] = iq[(size_t)t * DSA_NH * IDXD + i];
    if (tid < DSA_NH) sw[tid] = iw[(size_t)t * DSA_NH + tid];
    __syncthreads();

    const int p = p0 + (tid >> 3);
    if (p >= n_t) return;
    const int sub = tid & 7;
    const int slot = bp->slots[t];
    const size_t kv_off = (size_t)slot * max_ctx;
    const uint4 kw = *(const uint4*)(IKc_q_all + (kv_off + p) * IDXD + sub * 16);
    const float sk = (sub == 0) ? e8m0f(IKc_s_all[kv_off + p]) : 0.f;

    float d[DSA_NH];
#pragma unroll
    for (int h = 0; h < DSA_NH; h++) d[h] = dot16_fp8(kw, &sq[h][sub * 16]);
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1) {
#pragma unroll
        for (int h = 0; h < DSA_NH; h++) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
    }
    if (sub == 0) {
        float acc = 0.f;
#pragma unroll
        for (int h = 0; h < DSA_NH; h++) acc = fmaf(sw[h], fmaxf(__fmul_rn(d[h], sk), 0.f), acc);
        scores[(size_t)loc * ld + p] = acc;
    }
}

__global__ void __launch_bounds__(1024) k_m5_dsa_topk_batch(
    const float* __restrict__ scores, int* __restrict__ sel, int* __restrict__ nsel,
    int ld, int min_ctx, int b_off, const M5BatchParams* bp) {
    const int loc = blockIdx.x;
    const int t = b_off + loc;
    if (t >= bp->B) return;
    const int n = bp->positions[t] + 1;
    if (n <= min_ctx) {
        if (threadIdx.x == 0) nsel[t] = 0;
        return;
    }
    dsa_select_topk(scores + (size_t)loc * ld, n, sel + (size_t)t * DSA_TOPK, nsel + t);
}

// ---------------------------------------------------------------- Heterogeneous Tensor Core Flash-MQA (FP8 KV, dense or DSA)
// Grid: B, Block: 128 (4 dim-warps). Reads slot = bp->slots[tq], q_pos = bp->positions[tq].
__global__ void __launch_bounds__(128) k_m5_mqa_attn_fp8_batch(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ Kc_q_all, const uint8_t* __restrict__ Kc_s_all,
    const uint8_t* __restrict__ Vc_q_all, const uint8_t* __restrict__ Vc_s_all,
    const int* __restrict__ sel, const int* __restrict__ nsel,
    float* __restrict__ attq, int max_ctx, const M5BatchParams* bp) {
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
    if (tq >= bp->B) return;
    const int slot = bp->slots[tq];
    const int q_pos = bp->positions[tq];
    const size_t kv_off = (size_t)slot * max_ctx;
    const uint8_t* Kc_q = Kc_q_all + kv_off * HD;
    const uint8_t* Kc_s = Kc_s_all + kv_off * 2;
    const uint8_t* Vc_q = Vc_q_all + kv_off * HD;
    const uint8_t* Vc_s = Vc_s_all + kv_off * 2;

    const int tid = threadIdx.x, wd = tid >> 5, lane = tid & 31;
    const int d0 = wd * 64;
    const int ns = nsel ? nsel[tq] : 0;
    const int n_tot = ns > 0 ? ns : (q_pos + 1);
    const int* sel_t = ns > 0 ? (sel + (size_t)tq * DSA_TOPK) : nullptr;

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

        {
            const float c0 = corr[g], c1 = corr[g + 8];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                O[n][0] *= c0; O[n][1] *= c0;
                O[n][2] *= c1; O[n][3] *= c1;
            }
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

// ---------------------------------------------------------------- Heterogeneous FP32 MQA fallback (quant=0)
// Grid: B, Block: 256. 1 block handles all 16 heads for batch item `t` directly with online softmax (no split-K needed).
__global__ void __launch_bounds__(256) k_m5_mqa_attn_f32_batch(
    const float* __restrict__ qkv, const float* __restrict__ Kc_all, const float* __restrict__ Vc_all,
    float* __restrict__ attq, int max_ctx, const M5BatchParams* bp) {
    const int t = blockIdx.x;
    if (t >= bp->B) return;
    const int slot = bp->slots[t];
    const int n = bp->positions[t] + 1;
    const size_t kv_off = (size_t)slot * max_ctx;
    const float* Kc = Kc_all + kv_off * HD;
    const float* Vc = Vc_all + kv_off * HD;

    __shared__ float q[NQH][HD];
    __shared__ float sc[NQH][64];
    __shared__ float ms[NQH], ls[NQH], cf[NQH];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < NQH * HD; i += 256) q[i / HD][i % HD] = qkv[(size_t)t * QKV + i];
    if (tid < NQH) { ms[tid] = -INFINITY; ls[tid] = 0.f; }
    __syncthreads();

    float o[NQH];
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) o[hh] = 0.f;

    for (int p0 = 0; p0 < n; p0 += 64) {
        const int cnt = min(64, n - p0);
        for (int ii = warp; ii < cnt; ii += 8) {
            const float* kr = Kc + (size_t)(p0 + ii) * HD + lane * 8;
            const float4 ka = *(const float4*)kr, kb = *(const float4*)(kr + 4);
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) {
                const float* qq = &q[hh][lane * 8];
                float s = ka.x*qq[0] + ka.y*qq[1] + ka.z*qq[2] + ka.w*qq[3] + kb.x*qq[4] + kb.y*qq[5] + kb.z*qq[6] + kb.w*qq[7];
                s = warp_sum(s);
                if (lane == 0) sc[hh][ii] = __fmul_rn(s, 0.0625f);
            }
        }
        __syncthreads();
        for (int hh = warp; hh < NQH; hh += 8) {
            float mb = -INFINITY;
            for (int ii = lane; ii < cnt; ii += 32) mb = fmaxf(mb, sc[hh][ii]);
            mb = warp_max(mb);
            const float mo = ms[hh];
            const float mn = fmaxf(mo, mb);
            const float corr = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            float lb = 0.f;
            for (int ii = lane; ii < cnt; ii += 32) { const float e = expf(sc[hh][ii] - mn); sc[hh][ii] = e; lb += e; }
            lb = warp_sum(lb);
            if (lane == 0) { ms[hh] = mn; ls[hh] = fmaf(ls[hh], corr, lb); cf[hh] = corr; }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < NQH; hh++) o[hh] *= cf[hh];
        for (int ii = 0; ii < cnt; ii++) {
            const float v = Vc[(size_t)(p0 + ii) * HD + tid];
#pragma unroll
            for (int hh = 0; hh < NQH; hh++) o[hh] = fmaf(sc[hh][ii], v, o[hh]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < NQH; hh++) attq[(size_t)t * NQH * HD + hh * HD + tid] = __fdiv_rn(o[hh], ls[hh]);
}

}  // namespace m5
