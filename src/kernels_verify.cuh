// Multi-token decode ("verify") kernels for speculative decoding with the MTP draft head, and the MTP's own kernels.
// A verify pass runs NT <= NTV tokens (the last accepted token plus drafts) through the trunk in one pass. Per token
// every result is computed with the same arithmetic, in the same order, as the single-token decode kernels, so a
// verify of N tokens gives the same numbers as N decode steps.
#pragma once
#include "kernels_prefill.cuh"

constexpr int NTV = 8;       // max tokens per verify pass (1 + max drafts)
constexpr int KVS = 8256;    // per token per GDN layer saved for the commit: k[32][128] v[32][128] g[32] beta[32]

// ============================================================================ weight items loaded once, dotted with NT vectors
// WI<T>::dot reproduces dot_item<T> bit for bit (same integer sums, same float expression).
template <int T> struct WI;
template <> struct WI<T_Q8R_ID> {
    float d; int4 a, c;
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 272;
        const int sub = item & 7;
        d = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        a = q4[0]; c = q4[1];
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
        s = dp4a(a.x, xq[0], s); s = dp4a(a.y, xq[1], s); s = dp4a(a.z, xq[2], s); s = dp4a(a.w, xq[3], s);
        s = dp4a(c.x, xq[4], s); s = dp4a(c.y, xq[5], s); s = dp4a(c.z, xq[6], s); s = dp4a(c.w, xq[7], s);
        return __fmul_rn(d * xd, (float)s);
    }
};
template <> struct WI<12> {  // Q4_K
    float d, dmin; int sc, m; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 144;
        const int j = item & 7;
        d = h2f(b); dmin = h2f(b + 2);
        scale_min_k4(j, b + 4, sc, m);
        const int4* qs4 = (const int4*)(b + 16 + 32 * (j >> 1));
        const int4 qa = qs4[0], qb = qs4[1];
        const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (qv[i] >> sh) & 0x0F0F0F0F;
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = dp4a(q[i], xq[i], s);
        return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
    }
};
template <> struct WI<13> {  // Q5_K
    float d, dmin; int sc, m; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 176;
        const int j = item & 7;
        d = h2f(b); dmin = h2f(b + 2);
        scale_min_k4(j, b + 4, sc, m);
        const int4* qh4 = (const int4*)(b + 16);
        const int4* qs4 = (const int4*)(b + 48 + 32 * (j >> 1));
        const int4 ha = qh4[0], hb = qh4[1], qa = qs4[0], qb = qs4[1];
        const int hv[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = ((qv[i] >> sh) & 0x0F0F0F0F) | (((hv[i] >> j) & 0x01010101) << 4);
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = dp4a(q[i], xq[i], s);
        return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
    }
};
template <> struct WI<14> {  // Q6_K
    float d; float sc0, sc1; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 210;
        const int it = item & 7;
        const int n = it >> 2, mm = it & 3;
        const uint8_t* ql = b + n * 64 + ((mm & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + n * 32;
        const int8_t* scs = (const int8_t*)(b + 192) + n * 8 + 2 * mm;
        d = h2f(b + 208);
        sc0 = (float)scs[0]; sc1 = (float)scs[1];
        const int shl = (mm >= 2) ? 4 : 0;
        const int shh = 2 * mm;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lo = (ld_b2(ql + 4 * i) >> shl) & 0x0F0F0F0F;
            int hi = ((ld_b2(qh + 4 * i) >> shh) & 0x03030303) << 4;
            q[i] = __vsubss4(lo | hi, 0x20202020);
        }
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { if (i < 4) s0 = dp4a(q[i], xq[i], s0); else s1 = dp4a(q[i], xq[i], s1); }
        return __fmul_rn(d * xd, __fmaf_rn(sc0, (float)s0, __fmul_rn(sc1, (float)s1)));
    }
};
template <> struct WI<23> {  // IQ4_XS
    float d; int ls; int vx[4], vy[4];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 136;
        const int ib = item & 7;
        d = h2f(b);
        const uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
        const uint32_t* t32 = (const uint32_t*)kvalues_iq4nl_c;
#pragma unroll
        for (int i = 0; i < 4; ++i) { int2 v = nib_table16(ld_b4(qs + 4 * i), t32); vx[i] = v.x; vy[i] = v.y; }
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s = dp4a(vx[i], xq[i], s); s = dp4a(vy[i], xq[i + 4], s); }
        return __fmul_rn(d * (float)(ls - 32) * xd, (float)s);
    }
};

template <int T, int NT, int K>
DEVI void dot_n(const uint8_t* wrow, int it, const int8_t* xq, const float* xd, const float* xs, float* acc) {
    WI<T> w;
    w.load(wrow, it);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq + t * K + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        acc[t] += w.dot(xv, xd[t * (K / 32) + it], xs[t * (K / 32) + it]);
    }
}
template <int K, int NT, int T0, int T1, int T2>
DEVI void seg_dot_v(const Segs& segs, int row, int gl, const int8_t* xq, const float* xd, const float* xs, int& out_idx,
                    float* acc) {
    constexpr int NB = K / 32;
    constexpr int LPR = NB >= 32 ? 32 : NB;
    constexpr int IPL = NB / LPR;
    int si = 0, r = row;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    const Seg& sg = segs.s[si];
    out_idx = sg.out_off + r;
    const uint8_t* wrow = sg.W + (size_t)r * sg.row_bytes;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = gl + i * LPR;
        if (si == 0) dot_n<T0, NT, K>(wrow, it, xq, xd, xs, acc);
        else if (si == 1) dot_n<T1, NT, K>(wrow, it, xq, xd, xs, acc);
        else dot_n<T2, NT, K>(wrow, it, xq, xd, xs, acc);
    }
}

struct OutStoreV {  // y[t][r]
    float* y;
    int ld;
    float scale;
    DEVI void operator()(int t, int r, float v) const { y[(size_t)t * ld + r] = v * scale; }
};
struct OutCombineV {  // res[t][s][j] += v * 2 sigmoid(inject[t][s]), inject rows 260 apart
    float* res;
    const float* inject;
    DEVI void operator()(int t, int j, float v) const {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float* r = res + t * HCD + s * NE + j;
            *r = __fmaf_rn(v * 2.f, sigmoidf_(inject[t * 260 + s]), *r);  // as OutCombine
        }
    }
};

// NT pre-quantized input rows (Q8B, K each); the weights are read once per block of rows. RWO (K >= 1024 only):
// rows a warp in place of GemvShape's 2; each row's work is unchanged, so the results are bit-identical.
template <int K, int NT, int T0, int T1, int T2, class Out, int RWO = 0>
__global__ void __launch_bounds__(256) k_gemvq_v(Segs segs, int rows_total, Q8B in, Out out) {
    pdl_trigger();
    using S = GemvShape<K>;
    static_assert(RWO == 0 || S::LPR == 32, "rows a warp only for K >= 1024");
    constexpr int RW = RWO ? RWO : S::RW;
    __shared__ __align__(16) int8_t xq[NT * K];
    __shared__ float xd[NT * S::NB], xs[NT * S::NB];
    load_q8<NT * K>(Q8{in.q, in.d, in.s}, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane / S::LPR, gl = lane % S::LPR;
    const int row0 = ((blockIdx.x * 8 + warp) * S::RPW + g) * RW;
    float acc[RW][NT];
    int oi[RW];
#pragma unroll
    for (int q = 0; q < RW; ++q) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[q][t] = 0.f;
        oi[q] = 0;
        const int row = row0 + q;
        if (row < rows_total) seg_dot_v<K, NT, T0, T1, T2>(segs, row, gl, xq, xd, xs, oi[q], acc[q]);
    }
#pragma unroll
    for (int q = 0; q < RW; ++q) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[q][t];
            if constexpr (S::LPR == 32) v = warp_sum(v);
            else v = group_sum<S::LPR>(v);
            if (row0 + q < rows_total && gl == 0) out(t, oi[q], v);
        }
    }
}

// ---- k_gemvq_vx: k_gemvq_v (K >= 1024) with each token's input chunk read from shared memory once per item and
// dotted with all RW rows of the warp (k_gemvq_v reads it again for every row), and the input stored lane-major
// (token t, item block i of 32 items, half h, lane l -> int4 t * K/16 + 64 i + 32 h + l) so that the 16-byte reads of a
// warp are contiguous (the item-major layout puts lanes 32 bytes apart: two-way bank conflicts). Every row's sums are
// the same operations in the same order as k_gemvq_v's (acc[q][t] += item i for i ascending, then warp_sum), so the
// results are bit-identical. MODELATOR_GEMVX.
template <int K, int NT>
DEVI void load_q8_lanes(const Q8B& in, int8_t* xq, float* xd, float* xs) {
    constexpr int P = K / 16;  // int4 pieces a token
    for (int d = threadIdx.x; d < NT * P; d += blockDim.x) {  // destination-ordered: conflict-free stores
        const int t = d / P, r = d - t * P;
        const int i = r >> 6, h = (r >> 5) & 1, l = r & 31;
        ((int4*)xq)[d] = ((const int4*)in.q)[t * P + ((i * 32 + l) << 1) + h];
    }
    for (int i = threadIdx.x; i < NT * K / 32; i += blockDim.x) { xd[i] = in.d[i]; xs[i] = in.s[i]; }
}
template <int T, int K, int NT, int R>
DEVI void dot_rows_x(const uint8_t* w0, int row_bytes, int lane, const int8_t* xq, const float* xd, const float* xs,
                     float (*acc)[NT]) {
    constexpr int NB = K / 32, IPL = NB / 32;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = lane + 32 * i;
        WI<T> w[R];
#pragma unroll
        for (int q = 0; q < R; ++q) w[q].load(w0 + (size_t)q * row_bytes, it);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4* p4 = (const int4*)(xq + t * K + i * 1024);
            const int4 a = p4[lane], b = p4[32 + lane];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float dd = xd[t * NB + it], ss = xs[t * NB + it];
#pragma unroll
            for (int q = 0; q < R; ++q) acc[q][t] += w[q].dot(xv, dd, ss);
        }
    }
}
template <int K, int NT, int R, int T0, int T1, int T2>
DEVI void dot_rows_seg(int si, const uint8_t* w0, int row_bytes, int lane, const int8_t* xq, const float* xd,
                       const float* xs, float (*acc)[NT]) {
    if (si == 0) dot_rows_x<T0, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
    else if (si == 1) dot_rows_x<T1, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
    else dot_rows_x<T2, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
}
template <int K, int NT, int T0, int T1, int T2, class Out, int RWO = 0>
__global__ void __launch_bounds__(256) k_gemvq_vx(Segs segs, int rows_total, Q8B in, Out out) {
    pdl_trigger();
    using S = GemvShape<K>;
    static_assert(S::LPR == 32, "k_gemvq_vx: K >= 1024");
    constexpr int RW = RWO ? RWO : S::RW;
    __shared__ __align__(16) int8_t xq[NT * K];
    __shared__ float xd[NT * S::NB], xs[NT * S::NB];
    load_q8_lanes<K, NT>(in, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    if (row0 >= rows_total) return;
    int si = 0, r = row0;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    float acc[RW][NT];
#pragma unroll
    for (int q = 0; q < RW; ++q)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[q][t] = 0.f;
    if (r + RW <= segs.s[si].rows) {  // the warp's rows in one segment (warp-uniform): one pass over the items
        const Seg& sg = segs.s[si];
        dot_rows_seg<K, NT, RW, T0, T1, T2>(si, sg.W + (size_t)r * sg.row_bytes, sg.row_bytes, lane, xq, xd, xs, acc);
#pragma unroll
        for (int q = 0; q < RW; ++q)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = warp_sum(acc[q][t]);
                if (lane == 0) out(t, sg.out_off + r + q, v);
            }
        return;
    }
#pragma unroll
    for (int q = 0; q < RW; ++q) {  // rows across a segment end or past the last row: one at a time
        const int row = row0 + q;
        if (row >= rows_total) break;
        int sj = 0, rr = row;
        while (sj < segs.n - 1 && rr >= segs.s[sj].rows) { rr -= segs.s[sj].rows; ++sj; }
        const Seg& sg = segs.s[sj];
        float a1[1][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) a1[0][t] = 0.f;
        dot_rows_seg<K, NT, 1, T0, T1, T2>(sj, sg.W + (size_t)rr * sg.row_bytes, sg.row_bytes, lane, xq, xd, xs, a1);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(a1[0][t]);
            if (lane == 0) out(t, sg.out_off + rr, v);
        }
    }
}

// ---- hc mixing of verify passes with each weight item unpacked once (WI<T>) and dotted with the NT tokens: the
// same work as k_hc_down_pfv / k_hc_up2_pfv (same tiles, same per-token operations in the same order, WI::dot =
// dot_item bit for bit), without re-reading and re-unpacking the weight tile for every token. MODELATOR_HCPFW.
// grid z > 1 (token groups, g_hcg): block z runs tokens z * NT .. z * NT + NT - 1 (rows of the NTV-token buffers)
template <int T, int NT>
__global__ void __launch_bounds__(256) k_hc_down_pfw(const uint8_t* W, int rows, int row_bytes, const float* res,
                                                     const float* gamma, float eps, float* part, float* rstd_out) {
    {
        const int t0 = blockIdx.z * NT;
        res += (size_t)t0 * HCD; part += (size_t)t0 * 8 * rows; rstd_out += t0 * 4;
    }
    __shared__ __align__(16) uint8_t wt[32 * HC_DN_CHUNK_MAX];
    __shared__ __align__(16) int8_t xq[NT][1024];
    __shared__ float xd[NT][32], xs[NT][32], red[NT][8];
    const int slice = blockIdx.x, s = slice >> 1, half = slice & 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = row_bytes >> 3, r0 = blockIdx.y * 32, nr = min(32, rows - r0);
    {
        const int per_row = chunk >> 4;
        for (int p = threadIdx.x; p < nr * per_row; p += 256) {
            const int lr = p / per_row, c = p - lr * per_row;
            cp_async16(wt + lr * chunk + c * 16, W + (size_t)(r0 + lr) * row_bytes + slice * chunk + c * 16);
        }
        cp_async_commit();
    }
    float gm[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + half * 1024 + (warp + 8 * i) * 32 + lane];
    pdl_trigger();
    pdl_wait();
    float rv[NT][4];  // this thread's 4 values of each token, read once (the sums of squares read the rest)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float* rs = res + t * HCD + s * NE;
#pragma unroll
        for (int i = 0; i < 4; ++i) rv[t][i] = rs[half * 1024 + (warp + 8 * i) * 32 + lane];
        float acc = 0.f;
#pragma unroll
        for (int k = threadIdx.x; k < NE; k += 256) { float v = rs[k]; acc += v * v; }
        acc = warp_sum(acc);
        if (lane == 0) red[t][warp] = acc;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[t][w];
        const float rstd = rsqrtf(tot / NE + eps);
        if (blockIdx.y == 0 && half == 0 && threadIdx.x == 0) rstd_out[t * 4 + s] = rstd;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = warp + 8 * i;
            float v = rv[t][i] * rstd * gm[i];
            int8_t q; float d, sm;
            quant_block_warp(v, q, d, sm);
            xq[t][b * 32 + lane] = q;
            if (lane == 0) { xd[t][b] = d; xs[t][b] = sm; }
        }
    }
    cp_async_wait_all();
    __syncthreads();
    WI<T> w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) if (warp * 4 + i < nr) w[i].load(wt + (warp * 4 + i) * chunk, lane);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq[t] + lane * 32);
        int4 a = p4[0], bq = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
        const float dd = xd[t][lane], ss = xs[t][lane];
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = warp * 4 + i < nr ? w[i].dot(xv, dd, ss) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + warp * 4 + i;
            const float tt = warp_sum(v[i]);
            if (lane == 0 && r < rows) part[(size_t)t * 8 * rows + slice * rows + r] = tt;
        }
    }
}

template <int T, int NT>
__global__ void __launch_bounds__(256) k_hc_up2_pfw(const uint8_t* W, int row_bytes, const float* part, int rows_lo,
                                                    const float* res, const float* gamma, const float* rstd,
                                                    float* mixed, Q8 mixed_q, float* lo_final) {
    {  // token group (grid z), as k_hc_down_pfw
        const int t0 = blockIdx.z * NT;
        part += (size_t)t0 * 8 * rows_lo; res += (size_t)t0 * HCD; rstd += t0 * 4; mixed += (size_t)t0 * NE;
        mixed_q.q += (size_t)t0 * NE; mixed_q.d += t0 * (NE / 32); mixed_q.s += t0 * (NE / 32); lo_final += t0 * 260;
    }
    __shared__ __align__(16) uint8_t wt[128 * HC_UP_ROW_MAX];
    __shared__ __align__(16) int8_t xq[NT][256];
    __shared__ float xd[NT][8], xs[NT][8], mx[NT][32];
    {
        const int span = 32 * row_bytes, pieces = span >> 4;
        for (int p = threadIdx.x; p < 4 * pieces; p += 256) {
            const int si = p / pieces, c = p - si * pieces;
            cp_async16(wt + si * span + c * 16, W + (size_t)(blockIdx.x * 32 + NE * si) * row_bytes + c * 16);
        }
        cp_async_commit();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, it = lane & 7;
    float gm[4] = {0.f, 0.f, 0.f, 0.f};
    if (it == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + blockIdx.x * 32 + warp * 4 + i];
    }
    pdl_trigger();
    pdl_wait();
    float rk[NT][4], rs[NT];  // the final mix's inputs, read before the tile wait
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        rs[t] = rstd[t * 4 + s];
#pragma unroll
        for (int i = 0; i < 4; ++i) rk[t][i] = it == 0 ? res[t * HCD + s * NE + blockIdx.x * 32 + warp * 4 + i] : 0.f;
    }
    float pv[NT][8];  // every token's 8 partial sums, loaded before any store (lo_final may alias part for the compiler)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int p = 0; p < 8; ++p) pv[t][p] = part[(size_t)t * 8 * rows_lo + p * rows_lo + warp * 32 + lane];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float* pt = part + (size_t)t * 8 * rows_lo;
        float* lf = lo_final + t * 260;
        const int k = warp * 32 + lane;
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) v += pv[t][p];
        v *= (1.f / HC);
        if (blockIdx.x == 0) lf[k] = v;
        v = siluf_(v);
        int8_t q; float d, sm;
        quant_block_warp(v, q, d, sm);
        xq[t][k] = q;
        if (lane == 0) { xd[t][warp] = d; xs[t][warp] = sm; }
        if (blockIdx.x == 0 && threadIdx.x < rows_lo - 256) {
            float u = 0.f;
            for (int p = 0; p < 8; ++p) u += pt[p * rows_lo + 256 + threadIdx.x];
            lf[256 + threadIdx.x] = u * (1.f / HC);
        }
    }
    cp_async_wait_all();
    __syncthreads();
    WI<T> w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i].load(wt + (s * 32 + warp * 4 + i) * row_bytes, it);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq[t] + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float dd = xd[t][it], ss = xs[t][it];
        float gv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) gv[i] = w[i].dot(xv, dd, ss);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int jl = warp * 4 + i;
            float g = group_sum<8>(gv[i]);
            float term = 0.f;
            if (it == 0) term = rk[t][i] * rs[t] * gm[i] * sigmoidf_(g);
            term = warp_sum(term) * (1.f / HC);
            if (lane == 0) mx[t][jl] = term;
        }
    }
    __syncthreads();
    if (warp < NT) {
        const int t = warp;
        const float v = mx[t][lane];
        mixed[t * NE + blockIdx.x * 32 + lane] = v;
        const Q8 mq{mixed_q.q + t * NE, mixed_q.d + t * (NE / 32), mixed_q.s + t * (NE / 32)};
        store_q8_block(mq, blockIdx.x, v);
    }
}

// ---- k_hc_down_pfw / k_hc_up2_pfw with the per-token warp reductions batched over the tokens (and the 4 rows /
// blocks of a warp): every value goes through the same operations in the same order (the xor butterflies 16 .. 1,
// redux max, the same divisions), only the schedule changes (the per-token chains of shuffles and divisions ran one
// after another, latency-bound), so the results are bit-identical (bench/hillclimb/hcbench.cu: 0 words differ, 1-8
// tokens); the up kernel's block 0 also loads its tail sums before the token loop. MODELATOR_HCPFB.
// warp butterfly sums of N independent values (each exactly warp_sum's order)
template <int N>
DEVI void warp_sum_n(float* v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
}
template <int W, int N>
DEVI void group_sum_n(float* v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
}

template <int T, int NT>
__global__ void __launch_bounds__(256) k_hc_down_pfb(const uint8_t* W, int rows, int row_bytes, const float* res,
                                              const float* gamma, float eps, float* part, float* rstd_out) {
    {
        const int t0 = blockIdx.z * NT;
        res += (size_t)t0 * HCD; part += (size_t)t0 * 8 * rows; rstd_out += t0 * 4;
    }
    __shared__ __align__(16) uint8_t wt[32 * HC_DN_CHUNK_MAX];
    __shared__ __align__(16) int8_t xq[NT][1024];
    __shared__ float xd[NT][32], xs[NT][32], red[NT][8];
    const int slice = blockIdx.x, s = slice >> 1, half = slice & 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = row_bytes >> 3, r0 = blockIdx.y * 32, nr = min(32, rows - r0);
    {
        const int per_row = chunk >> 4;
        for (int p = threadIdx.x; p < nr * per_row; p += 256) {
            const int lr = p / per_row, c = p - lr * per_row;
            cp_async16(wt + lr * chunk + c * 16, W + (size_t)(r0 + lr) * row_bytes + slice * chunk + c * 16);
        }
        cp_async_commit();
    }
    float gm[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + half * 1024 + (warp + 8 * i) * 32 + lane];
    pdl_trigger();
    pdl_wait();
    float rv[NT][4], acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float* rs = res + t * HCD + s * NE;
#pragma unroll
        for (int i = 0; i < 4; ++i) rv[t][i] = rs[half * 1024 + (warp + 8 * i) * 32 + lane];
        float a = 0.f;
#pragma unroll
        for (int k = threadIdx.x; k < NE; k += 256) { float v = rs[k]; a += v * v; }
        acc[t] = a;
    }
    warp_sum_n<NT>(acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) red[t][warp] = acc[t];
    }
    __syncthreads();
    float v[NT * 4], sm[NT * 4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[t][w];
        const float rstd = rsqrtf(tot / NE + eps);
        if (blockIdx.y == 0 && half == 0 && threadIdx.x == 0) rstd_out[t * 4 + s] = rstd;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[t * 4 + i] = sm[t * 4 + i] = rv[t][i] * rstd * gm[i];
    }
    float am[NT * 4];
#pragma unroll
    for (int j = 0; j < NT * 4; ++j) am[j] = warp_amax(v[j]);
    warp_sum_n<NT * 4>(sm);
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = t * 4 + i, b = warp + 8 * i;
            const float amax = am[j], d = amax / 127.f;
            xq[t][b * 32 + lane] = (int8_t)(amax == 0.f ? 0 : __float2int_rn(v[j] / d));
            if (lane == 0) { xd[t][b] = d; xs[t][b] = sm[j]; }
        }
    cp_async_wait_all();
    __syncthreads();
    WI<T> w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) if (warp * 4 + i < nr) w[i].load(wt + (warp * 4 + i) * chunk, lane);
    float dv[NT * 4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq[t] + lane * 32);
        int4 a = p4[0], bq = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
        const float dd = xd[t][lane], ss = xs[t][lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) dv[t * 4 + i] = warp * 4 + i < nr ? w[i].dot(xv, dd, ss) : 0.f;
    }
    warp_sum_n<NT * 4>(dv);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + warp * 4 + i;
                if (r < rows) part[(size_t)t * 8 * rows + slice * rows + r] = dv[t * 4 + i];
            }
    }
}

template <int T, int NT>
__global__ void __launch_bounds__(256) k_hc_up2_pfb(const uint8_t* W, int row_bytes, const float* part, int rows_lo,
                                              const float* res, const float* gamma, const float* rstd,
                                              float* mixed, Q8 mixed_q, float* lo_final) {
    {
        const int t0 = blockIdx.z * NT;
        part += (size_t)t0 * 8 * rows_lo; res += (size_t)t0 * HCD; rstd += t0 * 4; mixed += (size_t)t0 * NE;
        mixed_q.q += (size_t)t0 * NE; mixed_q.d += t0 * (NE / 32); mixed_q.s += t0 * (NE / 32); lo_final += t0 * 260;
    }
    __shared__ __align__(16) uint8_t wt[128 * HC_UP_ROW_MAX];
    __shared__ __align__(16) int8_t xq[NT][256];
    __shared__ float xd[NT][8], xs[NT][8], mx[NT][32];
    {
        const int span = 32 * row_bytes, pieces = span >> 4;
        for (int p = threadIdx.x; p < 4 * pieces; p += 256) {
            const int si = p / pieces, c = p - si * pieces;
            cp_async16(wt + si * span + c * 16, W + (size_t)(blockIdx.x * 32 + NE * si) * row_bytes + c * 16);
        }
        cp_async_commit();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, it = lane & 7;
    float gm[4] = {0.f, 0.f, 0.f, 0.f};
    if (it == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + blockIdx.x * 32 + warp * 4 + i];
    }
    pdl_trigger();
    pdl_wait();
    float rk[NT][4], rs[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        rs[t] = rstd[t * 4 + s];
#pragma unroll
        for (int i = 0; i < 4; ++i) rk[t][i] = it == 0 ? res[t * HCD + s * NE + blockIdx.x * 32 + warp * 4 + i] : 0.f;
    }
    float pv[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int p = 0; p < 8; ++p) pv[t][p] = part[(size_t)t * 8 * rows_lo + p * rows_lo + warp * 32 + lane];
    const bool tail = blockIdx.x == 0 && threadIdx.x < rows_lo - 256;
    float ut[NT];
    if (tail) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float u = 0.f;
            for (int p = 0; p < 8; ++p) u += part[(size_t)t * 8 * rows_lo + p * rows_lo + 256 + threadIdx.x];
            ut[t] = u;
        }
    }
    const int k = warp * 32 + lane;
    float v[NT], sm[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float a = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) a += pv[t][p];
        a *= (1.f / HC);
        if (blockIdx.x == 0) lo_final[t * 260 + k] = a;
        v[t] = sm[t] = siluf_(a);
    }
    if (tail) {
#pragma unroll
        for (int t = 0; t < NT; ++t) lo_final[t * 260 + 256 + threadIdx.x] = ut[t] * (1.f / HC);
    }
    float am[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) am[t] = warp_amax(v[t]);
    warp_sum_n<NT>(sm);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float d = am[t] / 127.f;
        xq[t][k] = (int8_t)(am[t] == 0.f ? 0 : __float2int_rn(v[t] / d));
        if (lane == 0) { xd[t][warp] = d; xs[t][warp] = sm[t]; }
    }
    cp_async_wait_all();
    __syncthreads();
    WI<T> w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i].load(wt + (s * 32 + warp * 4 + i) * row_bytes, it);
    float g[NT * 4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq[t] + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float dd = xd[t][it], ss = xs[t][it];
#pragma unroll
        for (int i = 0; i < 4; ++i) g[t * 4 + i] = w[i].dot(xv, dd, ss);
    }
    group_sum_n<8, NT * 4>(g);
    float term[NT * 4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x = 0.f;
            if (it == 0) x = rk[t][i] * rs[t] * gm[i] * sigmoidf_(g[t * 4 + i]);
            term[t * 4 + i] = x;
        }
    warp_sum_n<NT * 4>(term);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) mx[t][warp * 4 + i] = term[t * 4 + i] * (1.f / HC);
    }
    __syncthreads();
    if (warp < NT) {
        const int t = warp;
        const float vv = mx[t][lane];
        mixed[t * NE + blockIdx.x * 32 + lane] = vv;
        const Q8 mq{mixed_q.q + t * NE, mixed_q.d + t * (NE / 32), mixed_q.s + t * (NE / 32)};
        store_q8_block(mq, blockIdx.x, vv);
    }
}

// BF16 weights, NT float inputs (x rows xld apart, 16-byte aligned), y[t][rows]; per token the same sum as
// k_gemv_float<true> (each lane's products in k order, then warp_sum). RW rows a warp share each input load, and the
// inputs load as float4 (the scalar loads of 8 tokens were 64 loads per 8 weights: the PLE grew 0.066 ms a token).
template <int NT, int RW>
__global__ void __launch_bounds__(256) k_gemv_bf16_v(const void* W, int rows, int K, const float* x, int xld, float* y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + warp) * RW;
    if (r0 >= rows) return;
    float acc[RW][NT];
#pragma unroll
    for (int q = 0; q < RW; ++q)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[q][t] = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        float wf[RW][8];
#pragma unroll
        for (int q = 0; q < RW; ++q) {
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r0 + q < rows) u = *(const uint4*)((const __nv_bfloat16*)W + (size_t)(r0 + q) * K + k);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&u;
#pragma unroll
            for (int i = 0; i < 8; ++i) wf[q][i] = __bfloat162float(wb[i]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 a = *(const float4*)(x + (size_t)t * xld + k), b = *(const float4*)(x + (size_t)t * xld + k + 4);
            const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int q = 0; q < RW; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[q][t] += wf[q][i] * xv[i];
        }
    }
#pragma unroll
    for (int q = 0; q < RW; ++q)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[q][t]);
            if (lane == 0 && r0 + q < rows) y[(size_t)t * rows + r0 + q] = v;
        }
}

// PLE gated conv for NT consecutive tokens (thread per channel, tokens in order: same as NT k_ple_apply launches)
__global__ void k_ple_apply_v(const float* value, const float* st, const float* ncv, const float* conv_w, float* ring,
                              float* res, const int* pos_p, float eps, int NT) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = c / NE, j = c % NE;
    for (int t = 0; t < NT; ++t) {
        const int pos = *pos_p + t;
        const float gate = st[t * 8 + s];
        const float gated = value[t * NE + j] * gate;
        const float rstd = rsqrtf(gate * gate * st[t * 8 + 4] + eps);
        const float nrm = gated * rstd * ncv[c];
        float acc = conv_w[c * 4 + 3] * nrm;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = pos - (3 - k) * 3;
            if (p >= 0) acc += conv_w[c * 4 + k] * ring[(p & 15) * HCD + c];
        }
        ring[(pos & 15) * HCD + c] = nrm;
        res[t * HCD + c] += gated + siluf_(acc);
    }
}

// ============================================================================ gated DeltaNet over NT tokens
// Like k_gdn, token by token. The state after token 0 and token 0's conv input are written (token 0 is always
// accepted); later tokens only produce outputs, and their normalized k, conv'd v, g and beta go to kvs for k_gdn_commit.
// qkvz: [NT][12352] (ba at +12288); o: [NT][4096]; kvs: [NT][KVS]
__global__ void __launch_bounds__(128) k_gdn_v(const float* qkvz, const float* conv_w, float* ring, const float* dt_bias,
                                               const float* ssm_a, float* S, float* o, float* kvs, const int* pos_p,
                                               int NT, float eps) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    __shared__ float qs[128], ks[128], red[4][32];
    __shared__ float vs[32];
    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];

    for (int tok = 0; tok < NT; ++tok) {
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        const float* ba = x + 12288;
        auto conv = [&](int ch, float xv) -> float {
            const float* w = conv_w + ch * 4;
            float acc = w[3] * xv;
#pragma unroll
            for (int i = 1; i <= 3; ++i) {
                const int p = pos - i;
                if (p >= 0) acc += w[3 - i] * (p >= pos0 ? qkvz[(size_t)(p - pos0) * 12352 + ch] : ring[(p & 3) * 8192 + ch]);
            }
            return siluf_(acc);
        };
        {
            const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
            const float xq_ = x[chq], xk_ = x[chk];
            float qv = conv(chq, xq_), kv = conv(chk, xk_);
            qs[t] = qv; ks[t] = kv;
            if (tok == 0 && h < 16 && c == 0) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
        }
        if (t < 32) {
            const int chv = 4096 + h * 128 + c * 32 + t;
            const float xv_ = x[chv];
            vs[t] = conv(chv, xv_);
            if (tok == 0) ring[(pos & 3) * 8192 + chv] = xv_;
        }
        __syncthreads();
        {
            float a = qs[t] * qs[t], b = ks[t] * ks[t];
            a = warp_sum(a); b = warp_sum(b);
            if (lane == 0) { red[warp][0] = a; red[warp][1] = b; }
            __syncthreads();
            float sq = red[0][0] + red[1][0] + red[2][0] + red[3][0];
            float sk = red[0][1] + red[1][1] + red[2][1] + red[3][1];
            __syncthreads();
            qs[t] = qs[t] * rsqrtf(sq + eps) * rsqrtf(128.f);
            ks[t] = ks[t] * rsqrtf(sk + eps);
        }
        __syncthreads();
        const float beta = sigmoidf_(ba[h]);
        const float alpha = ba[32 + h] + dt_bias[h];
        const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
        const float g = __expf(sp * ssm_a[h]);
        if (tok > 0) {  // what the commit needs
            float* kv_ = kvs + (size_t)tok * KVS;
            if (c == 0) kv_[h * 128 + t] = ks[t];
            if (warp == 0) kv_[4096 + h * 128 + col] = vs[lane];
            if (c == 0 && t == 0) { kv_[8192 + h] = g; kv_[8224 + h] = beta; }
        }
        float kvp = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp += sreg[r] * ks[warp * 32 + r];
        red[warp][lane] = kvp;
        __syncthreads();
        const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
        const float delta = (vs[lane] - kvj) * beta;
        float op = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            float sn = g * sreg[r] + ks[warp * 32 + r] * delta;
            sreg[r] = sn;
            op += sn * qs[warp * 32 + r];
        }
        if (tok == 0) {
#pragma unroll
            for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
        }
        __syncthreads();
        red[warp][lane] = op;
        __syncthreads();
        if (warp == 0) o[(size_t)tok * 4096 + h * 128 + col] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
        __syncthreads();
    }
}

// k_gdn_v with the state-independent work (conv, q/k norms, gates, the commit's kvs) done for all NT tokens first, so
// the sequential loop over tokens keeps only the state recurrence (2 block syncs per token instead of 7, and no global
// loads in it). Every value is computed by the same expressions in the same order as k_gdn_v: bit-identical.
__global__ void __launch_bounds__(128) k_gdn_v2(const float* qkvz, const float* conv_w, float* ring, const float* dt_bias,
                                                const float* ssm_a, float* S, float* o, float* kvs, const int* pos_p,
                                                int NT, float eps) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    __shared__ float qs[NTV][128], ks[NTV][128], vs[NTV][32], gb[NTV][2], nr[NTV][4][2], ra[4][32], rb[4][32];
    const int col = c * 32 + lane;
    auto conv = [&](int pos, int ch, float xv) -> float {
        const float* w = conv_w + ch * 4;
        float acc = w[3] * xv;
#pragma unroll
        for (int i = 1; i <= 3; ++i) {
            const int p = pos - i;
            if (p >= 0) acc += w[3 - i] * (p >= pos0 ? qkvz[(size_t)(p - pos0) * 12352 + ch] : ring[(p & 3) * 8192 + ch]);
        }
        return siluf_(acc);
    };
    // phase 1, independent per token: conv'd q, k (this thread's channel) and v (t < 32), the warps' sums of squares;
    // the gates (thread t: token t). The ring slot written (token 0's position) is never read here.
    for (int tok = 0; tok < NT; ++tok) {
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
        const float xq_ = x[chq], xk_ = x[chk];
        const float qv = conv(pos, chq, xq_), kv = conv(pos, chk, xk_);
        qs[tok][t] = qv; ks[tok][t] = kv;
        if (tok == 0 && h < 16 && c == 0) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
        if (t < 32) {
            const int chv = 4096 + h * 128 + c * 32 + t;
            const float xv_ = x[chv];
            vs[tok][t] = conv(pos, chv, xv_);
            if (tok == 0) ring[(pos & 3) * 8192 + chv] = xv_;
        }
        float a = qv * qv, b = kv * kv;
        a = warp_sum(a); b = warp_sum(b);
        if (lane == 0) { nr[tok][warp][0] = a; nr[tok][warp][1] = b; }
    }
    if (t < NT) {
        const float* ba = qkvz + (size_t)t * 12352 + 12288;
        const float beta = sigmoidf_(ba[h]);
        const float alpha = ba[32 + h] + dt_bias[h];
        const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
        gb[t][0] = __expf(sp * ssm_a[h]);
        gb[t][1] = beta;
    }
    __syncthreads();
    for (int tok = 0; tok < NT; ++tok) {
        const float sq = nr[tok][0][0] + nr[tok][1][0] + nr[tok][2][0] + nr[tok][3][0];
        const float sk = nr[tok][0][1] + nr[tok][1][1] + nr[tok][2][1] + nr[tok][3][1];
        qs[tok][t] = qs[tok][t] * rsqrtf(sq + eps) * rsqrtf(128.f);
        ks[tok][t] = ks[tok][t] * rsqrtf(sk + eps);
    }
    __syncthreads();
    for (int tok = 1; tok < NT; ++tok) {  // what the commit needs
        float* kv_ = kvs + (size_t)tok * KVS;
        if (c == 0) kv_[h * 128 + t] = ks[tok][t];
        if (warp == 0) kv_[4096 + h * 128 + col] = vs[tok][lane];
        if (c == 0 && t == 0) { kv_[8192 + h] = gb[tok][0]; kv_[8224 + h] = gb[tok][1]; }
    }
    // phase 2: the recurrence (ra / rb alternate, so each token needs two syncs)
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];
    for (int tok = 0; tok < NT; ++tok) {
        const float g = gb[tok][0], beta = gb[tok][1];
        const float* kk = ks[tok] + warp * 32;
        const float* qq = qs[tok] + warp * 32;
        float kvp = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp += sreg[r] * kk[r];
        ra[warp][lane] = kvp;
        __syncthreads();
        const float kvj = g * (ra[0][lane] + ra[1][lane] + ra[2][lane] + ra[3][lane]);
        const float delta = (vs[tok][lane] - kvj) * beta;
        float op = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            float sn = g * sreg[r] + kk[r] * delta;
            sreg[r] = sn;
            op += sn * qq[r];
        }
        if (tok == 0) {
#pragma unroll
            for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
        }
        rb[warp][lane] = op;
        __syncthreads();
        if (warp == 0) o[(size_t)tok * 4096 + h * 128 + col] = rb[0][lane] + rb[1][lane] + rb[2][lane] + rb[3][lane];
    }
}

// k_gdn_v2 with one block a head and one thread a state column (all 128 rows of it in registers), so the recurrence
// needs no block syncs: the column's dot with k, its update and its dot with q stay in the thread. The same operations
// in the same order per value as k_gdn_v2 (each column's four 32-row partial sums, added in warp order), so the result
// is bit-identical. grid 32 heads, block 128 (thread t: q / k row t and state column t).
// pend (deferred commit, g_gdncd): the last pass's accepted drafts 1..*pend, whose state updates k_gdn_commit would have
// made, are applied first from their saved k / v / gates (kvs, this block's head only; k_gdn_commit's arithmetic).
__global__ void __launch_bounds__(128) k_gdn_v3(const float* qkvz, const float* conv_w, float* ring, const float* dt_bias,
                                                const float* ssm_a, float* S, float* o, float* kvs, const int* pos_p,
                                                int NT, float eps, const int* pend, const float* zq = nullptr,
                                                const float* nw = nullptr, Q8 oq = Q8{}) {
    const int h = blockIdx.x;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    __shared__ float qs[NTV][128], ks[NTV][128], vs[NTV][128], gb[NTV][2], nr[NTV][4][2];
    __shared__ float pk[NTV - 1][128], pv[NTV - 1][128], pgb[NTV - 1][2];
    __shared__ float ob[NTV][128], pr[NTV][4];  // fused k_gdn_post (oq.q): the outputs, their warps' squares
    const int pa = pend ? *pend : 0;
    for (int p = 0; p < pa; ++p) {  // staged before phase 1 writes this pass's kvs over them
        const float* kv_ = kvs + (size_t)(p + 1) * KVS;
        pk[p][t] = kv_[h * 128 + t];
        pv[p][t] = kv_[4096 + h * 128 + t];
        if (t == 0) { pgb[p][0] = kv_[8192 + h]; pgb[p][1] = kv_[8224 + h]; }
    }
    __syncthreads();
    auto conv = [&](int pos, int ch, float xv) -> float {
        const float* w = conv_w + ch * 4;
        float acc = w[3] * xv;
#pragma unroll
        for (int i = 1; i <= 3; ++i) {
            const int p = pos - i;
            if (p >= 0) acc += w[3 - i] * (p >= pos0 ? qkvz[(size_t)(p - pos0) * 12352 + ch] : ring[(p & 3) * 8192 + ch]);
        }
        return siluf_(acc);
    };
    // phase 1 as k_gdn_v2 (the ring slot written, token 0's position, is never read here)
    for (int tok = 0; tok < NT; ++tok) {
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t, chv = 4096 + h * 128 + t;
        const float xq_ = x[chq], xk_ = x[chk], xv_ = x[chv];
        const float qv = conv(pos, chq, xq_), kv = conv(pos, chk, xk_);
        qs[tok][t] = qv; ks[tok][t] = kv;
        vs[tok][t] = conv(pos, chv, xv_);
        if (tok == 0) {
            if (h < 16) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
            ring[(pos & 3) * 8192 + chv] = xv_;
        }
        float a = qv * qv, b = kv * kv;
        a = warp_sum(a); b = warp_sum(b);
        if (lane == 0) { nr[tok][warp][0] = a; nr[tok][warp][1] = b; }
    }
    if (t < NT) {
        const float* ba = qkvz + (size_t)t * 12352 + 12288;
        const float beta = sigmoidf_(ba[h]);
        const float alpha = ba[32 + h] + dt_bias[h];
        const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
        gb[t][0] = __expf(sp * ssm_a[h]);
        gb[t][1] = beta;
    }
    __syncthreads();
    for (int tok = 0; tok < NT; ++tok) {
        const float sq = nr[tok][0][0] + nr[tok][1][0] + nr[tok][2][0] + nr[tok][3][0];
        const float sk = nr[tok][0][1] + nr[tok][1][1] + nr[tok][2][1] + nr[tok][3][1];
        qs[tok][t] = qs[tok][t] * rsqrtf(sq + eps) * rsqrtf(128.f);
        ks[tok][t] = ks[tok][t] * rsqrtf(sk + eps);
    }
    __syncthreads();
    for (int tok = 1; tok < NT; ++tok) {  // what the commit needs
        float* kv_ = kvs + (size_t)tok * KVS;
        kv_[h * 128 + t] = ks[tok][t];
        kv_[4096 + h * 128 + t] = vs[tok][t];
        if (t == 0) { kv_[8192 + h] = gb[tok][0]; kv_[8224 + h] = gb[tok][1]; }
    }
    // phase 2: the recurrence, column t, rows 0..127 (warp chunk w = rows 32w..32w+31 of k_gdn_v2)
    float* Sp = S + (size_t)h * 16384 + t;
    float sreg[128];
#pragma unroll
    for (int r = 0; r < 128; ++r) sreg[r] = Sp[r * 128];
    for (int p = 0; p < pa; ++p) {  // the deferred commit (k_gdn_commit's update, no output)
        const float g = pgb[p][0], beta = pgb[p][1];
        const float* kk = pk[p];
        float pw[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float kvp = 0.f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kvp += sreg[w * 32 + r] * kk[w * 32 + r];
            pw[w] = kvp;
        }
        const float kvj = g * (pw[0] + pw[1] + pw[2] + pw[3]);
        const float delta = (pv[p][t] - kvj) * beta;
#pragma unroll
        for (int r = 0; r < 128; ++r) sreg[r] = g * sreg[r] + kk[r] * delta;
    }
    for (int tok = 0; tok < NT; ++tok) {
        const float g = gb[tok][0], beta = gb[tok][1];
        const float* kk = ks[tok];
        const float* qq = qs[tok];
        float pw[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float kvp = 0.f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kvp += sreg[w * 32 + r] * kk[w * 32 + r];
            pw[w] = kvp;
        }
        const float kvj = g * (pw[0] + pw[1] + pw[2] + pw[3]);
        const float delta = (vs[tok][t] - kvj) * beta;
        float ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float op = 0.f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                float sn = g * sreg[w * 32 + r] + kk[w * 32 + r] * delta;
                sreg[w * 32 + r] = sn;
                op += sn * qq[w * 32 + r];
            }
            ow[w] = op;
        }
        if (tok == 0) {
#pragma unroll
            for (int r = 0; r < 128; ++r) Sp[r * 128] = sreg[r];
        }
        const float ov = ow[0] + ow[1] + ow[2] + ow[3];
        o[(size_t)tok * 4096 + h * 128 + t] = ov;
        ob[tok][t] = ov;
    }
    if (!oq.q) return;
    // fused k_gdn_post (g_gdnpf & 1): per token the head's RMS norm * w * sigmoid(z), quantized (k_gdn_post's arithmetic)
    for (int tok = 0; tok < NT; ++tok) {
        const float v = ob[tok][t];
        const float sq = warp_sum(v * v);
        if (lane == 0) pr[tok][warp] = sq;
    }
    __syncthreads();
    for (int tok = 0; tok < NT; ++tok) {
        const float v = ob[tok][t];
        const float rstd = rsqrtf((pr[tok][0] + pr[tok][1] + pr[tok][2] + pr[tok][3]) / 128.f + eps);
        const float y = v * rstd * nw[t] * sigmoidf_(zq[(size_t)tok * 12352 + h * 128 + t]);
        store_q8_block(Q8{oq.q + tok * 4096, oq.d + tok * 128, oq.s + tok * 128}, h * 4 + warp, y);
    }
}

// k_gdn with k_gdn_post fused (g_gdnpf & 2): the body is k_gdn's; then the last of the head's 4 column blocks (a per-head
// arrival counter, reset by that block for the next launch) normalizes, gates and quantizes the head's 128 outputs with
// k_gdn_post's arithmetic. Bit-identical to k_gdn + k_gdn_post. grid (32 heads, 4 column chunks), block 128.
__global__ void __launch_bounds__(128) k_gdn_pf(const float* qkvz, const float* ba, const float* conv_w, float* ring,
                                                const float* dt_bias, const float* ssm_a, float* S, float* o,
                                                const int* pos_p, float eps, int* pcnt, const float* z, const float* nw,
                                                Q8 oq) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos = *pos_p;
    __shared__ float qs[128], ks[128], red[4][32], red2[4];
    __shared__ float vs[32];

    auto conv = [&](int ch, float x) -> float {
        const float* w = conv_w + ch * 4;
        float acc = w[3] * x;
#pragma unroll
        for (int i = 1; i <= 3; ++i) {
            const int p = pos - i;
            if (p >= 0) acc += w[3 - i] * ring[(p & 3) * 8192 + ch];
        }
        return siluf_(acc);
    };
    // q, k channels (t = 0..127)
    {
        const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
        const float xq_ = qkvz[chq], xk_ = qkvz[chk];
        float qv = conv(chq, xq_), kv = conv(chk, xk_);
        qs[t] = qv; ks[t] = kv;
        if (h < 16 && c == 0) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
    }
    if (t < 32) {
        const int chv = 4096 + h * 128 + c * 32 + t;
        const float xv_ = qkvz[chv];
        vs[t] = conv(chv, xv_);
        ring[(pos & 3) * 8192 + chv] = xv_;
    }
    __syncthreads();
    // l2 norms of q and k
    {
        float a = qs[t] * qs[t], b = ks[t] * ks[t];
        a = warp_sum(a); b = warp_sum(b);
        if (lane == 0) { red[warp][0] = a; red[warp][1] = b; }
        __syncthreads();
        float sq = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        float sk = red[0][1] + red[1][1] + red[2][1] + red[3][1];
        __syncthreads();
        qs[t] = qs[t] * rsqrtf(sq + eps) * rsqrtf(128.f);  // fold the 1/sqrt(d) output scale into q
        ks[t] = ks[t] * rsqrtf(sk + eps);
    }
    __syncthreads();
    const float beta = sigmoidf_(ba[h]);
    const float alpha = ba[32 + h] + dt_bias[h];
    const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
    const float g = __expf(sp * ssm_a[h]);

    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
    float kvp = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        sreg[r] = Sp[r * 128];
        kvp += sreg[r] * ks[warp * 32 + r];
    }
    red[warp][lane] = kvp;
    __syncthreads();
    const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
    const float delta = (vs[lane] - kvj) * beta;
    float op = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        float sn = g * sreg[r] + ks[warp * 32 + r] * delta;
        Sp[r * 128] = sn;
        op += sn * qs[warp * 32 + r];
    }
    __syncthreads();
    red[warp][lane] = op;
    __syncthreads();
    if (warp == 0) o[h * 128 + col] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (t == 0) {
        last = atomicAdd(pcnt + h, 1) == 3;
        if (last) pcnt[h] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float v = __ldcg(o + h * 128 + t);
    const float sq = warp_sum(v * v);
    if (lane == 0) red2[warp] = sq;
    __syncthreads();
    const float rstd = rsqrtf((red2[0] + red2[1] + red2[2] + red2[3]) / 128.f + eps);
    const float y = v * rstd * nw[t] * sigmoidf_(z[h * 128 + t]);
    store_q8_block(oq, h * 4 + warp, y);
}

// deferred commit (g_gdncd): the accepted drafts' conv inputs into every GDN layer's ring now (k_gdn_commit's ring
// part, the same values); their state updates wait for the next verify pass's k_gdn_v3, or for the flush before a plain
// step or a prompt (k_gdn_commit). *pend_out = a. grid n_gdn layers, block 256.
__global__ void __launch_bounds__(256) k_gdn_ring_commit(float* ring_all, const float* qkvz_all, const int* acc,
                                                         const int* pos_p, int* pend_out) {
    const int a = acc[0], l = blockIdx.x;
    if (l == 0 && threadIdx.x == 0) *pend_out = a;
    if (a <= 0) return;
    const int pos0 = *pos_p;
    float* ring = ring_all + (size_t)l * 4 * 8192;
    const float* qkvz = qkvz_all + (size_t)l * NTV * 12352;
    for (int tok = 1; tok <= a; ++tok) {
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        for (int ch = threadIdx.x; ch < 8192; ch += 256) ring[(pos & 3) * 8192 + ch] = x[ch];
    }
}

// Apply the accepted drafts (tokens 1..a of the last verify) to every GDN layer's state and conv ring.
// grid (32 heads, 4 column chunks, n_gdn layers), block 128. acc[0] = a.
__global__ void __launch_bounds__(128) k_gdn_commit(float* S_all, float* ring_all, const float* qkvz_all, const float* kvs_all,
                                                    const int* acc, const int* pos_p) {
    const int a = acc[0];
    if (a <= 0) return;
    const int h = blockIdx.x, c = blockIdx.y, l = blockIdx.z;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    float* S = S_all + (size_t)l * 32 * 16384;
    float* ring = ring_all + (size_t)l * 4 * 8192;
    const float* qkvz = qkvz_all + (size_t)l * NTV * 12352;
    const float* kvs = kvs_all + (size_t)l * NTV * KVS;
    __shared__ float ks[128], vs[32], red[4][32];
    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];
    for (int tok = 1; tok <= a; ++tok) {
        const float* kv_ = kvs + (size_t)tok * KVS;
        ks[t] = kv_[h * 128 + t];
        if (t < 32) vs[t] = kv_[4096 + h * 128 + c * 32 + t];
        const float g = kv_[8192 + h], beta = kv_[8224 + h];
        __syncthreads();
        float kvp = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp += sreg[r] * ks[warp * 32 + r];
        red[warp][lane] = kvp;
        __syncthreads();
        const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
        const float delta = (vs[lane] - kvj) * beta;
#pragma unroll
        for (int r = 0; r < 32; ++r) sreg[r] = g * sreg[r] + ks[warp * 32 + r] * delta;
        // conv inputs of this position into the ring (same channel ownership as k_gdn)
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        if (h < 16 && c == 0) {
            const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
            ring[(pos & 3) * 8192 + chq] = x[chq];
            ring[(pos & 3) * 8192 + chk] = x[chk];
        }
        if (t < 32) { const int chv = 4096 + h * 128 + c * 32 + t; ring[(pos & 3) * 8192 + chv] = x[chv]; }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
}

// QSA indexer: pool the blocks completed by the NT tokens (after k_idx_prep wrote every raw key; pool = false there).
// Same arithmetic as the pooling in k_idx_prep (the current key in fp32 from kraw). grid NT x 128.
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_pool_v(const float* kraw, const float* kn_w, float base, int n_rot,
                                                    const int* pos_p, const __half* raw_cache, PT* pool_cache) {
    __shared__ float xs[128], red[4];
    const int t = threadIdx.x;
    const int pos = *pos_p + blockIdx.x;
    if ((pos + 1) % 4 != 0) return;
    const float k = kraw[blockIdx.x * 128 + t];
    const int blk = pos / 4;
    float m = k;
    for (int i = 1; i < 4; ++i) m += __half2float(raw_cache[(size_t)((pos - i) & IDX_RAW_MASK) * 128 + t]);
    m = __half2float(__float2half(k)) + (m - k);
    m *= 0.25f;
    const float r = rms128(m, red, t);
    pool_put(pool_cache, (size_t)blk * 128 + t, rope128(m * r * kn_w[t], xs, t, blk * 4, base, n_rot));
}

// ============================================================================ cross-GPU exchange, NT tokens
struct alignas(128) XchSlotV {
    int8_t xq[NTV * NE];
    float xd[NTV * 64], xs[NTV * 64];
    MoeRoute route[NTV];
    alignas(16) float out[NTV * NE];
    unsigned int seq_in;
    unsigned int pad0[31];
    unsigned int seq_out;
    unsigned int pad1[31];
};
__global__ void k_xsend_v(Q8 x, const MoeRoute* route, XchSlotV* slot, const unsigned int* step, int il, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NT * NE / 16; i += blockDim.x) ((int4*)slot->xq)[i] = ((const int4*)x.q)[i];
    for (int i = threadIdx.x; i < NT * 64; i += blockDim.x) { slot->xd[i] = x.d[i]; slot->xs[i] = x.s[i]; }
    const int nw = NT * (int)(sizeof(MoeRoute) / 4);
    for (int i = threadIdx.x; i < nw; i += blockDim.x) ((unsigned int*)slot->route)[i] = ((const unsigned int*)route)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(&slot->seq_in, seq);
}
__global__ void k_xrecv_v(XchSlotV* slot, const unsigned int* step, int il, Q8 x, MoeRoute* route, unsigned int* err, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) { ok = spin_until(&slot->seq_in, seq, err); d_xstat[3] = gtimer(); }
    __syncthreads();
    for (int i = threadIdx.x; i < NT * NE / 16; i += blockDim.x) ((int4*)x.q)[i] = __ldcv((const int4*)slot->xq + i);
    for (int i = threadIdx.x; i < NT * 64; i += blockDim.x) { x.d[i] = __ldcv(slot->xd + i); x.s[i] = __ldcv(slot->xs + i); }
    const int nw = NT * (int)(sizeof(MoeRoute) / 4);
    for (int i = threadIdx.x; i < nw; i += blockDim.x) ((unsigned int*)route)[i] = __ldcv((const unsigned int*)slot->route + i);
}
__global__ void k_xreply_v(const float* part, XchSlotV* slot, const unsigned int* step, int il, int NT, const MoeRoute* route) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NT * NE / 4; i += blockDim.x) ((float4*)slot->out)[i] = ((const float4*)part)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { st_release_sys(&slot->seq_out, seq); xstat_reply(route, NT); }
}
__global__ void k_xwait_v(XchSlotV* slot, const unsigned int* step, int il, float* ext, unsigned int* err, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) {
        const unsigned long long t0 = gtimer();
        ok = spin_until(&slot->seq_out, seq, err);
        atomicAdd(&d_xstat[0], gtimer() - t0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NT * NE / 4; i += blockDim.x) ((float4*)ext)[i] = __ldcv((const float4*)slot->out + i);
}

// GPU0, an offloaded layer with g_xwf: the shared expert's down sums (k_moe_down2 mode 2 into sh) ran before the wait;
// this kernel waits for the second card's reply and adds both into res with k_moe_down2's lane-0 arithmetic for mode
// 2|4 (acc = sh + ext; res += acc * 2 * sigmoid(inject)), so only this small kernel follows the reply. Bit-identical
// to k_xwait(_v) + k_moe_down2(2|4). flag / out: the slot's seq_out / out (token t at t * NE). grid NE / 256 blocks of
// 256 (each polls the flag), NT tokens.
__global__ void __launch_bounds__(256) k_xwait_add(const unsigned int* flag, const float* out, const unsigned int* step,
                                                   int il, const float* sh, float* res, const float* inject,
                                                   unsigned int* err, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) {
        const unsigned long long t0 = gtimer();
        ok = spin_until(flag, seq, err);
        if (blockIdx.x == 0) atomicAdd(&d_xstat[0], gtimer() - t0);
    }
    __syncthreads();
    (void)ok;
    const int j = blockIdx.x * 256 + threadIdx.x;
    for (int t = 0; t < NT; ++t) {
        float acc = sh[t * NE + j];
        acc += __ldcv(out + t * NE + j);
        float* r = res + (size_t)t * HCD;
        const float* inj = inject + t * 260;
#pragma unroll
        for (int s = 0; s < HC; ++s) r[s * NE + j] += acc * 2.f * sigmoidf_(inj[s]);
    }
}

// ============================================================================ LM head on both cards (MODELATOR_LMS)
// The main card scores rows [0, r0) of the LM head; the second card scores rows [r0, n) at the same time and sends each
// token's top LMS_K keys (value-ordered bits << 32 | ~index, as k_argmax). The main card sets its logits beyond r0 to
// -inf except those keys' values: the argmax, and sampling with top_k <= LMS_K, see exactly what the full row gives.
constexpr int LMS_K = 64;
DEVI unsigned long long logit_key(float v, int idx) {
    unsigned int u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned int)(0xFFFFFFFFu - (unsigned)idx);
}
DEVI float key_value(unsigned long long k) {
    unsigned int u = (unsigned int)(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(u);
}
// a[0 .. P) descending (P a power of two <= 2048), all 1024 threads
DEVI void bitonic_desc(unsigned long long* a, int P) {
    for (int k = 2; k <= P; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += 1024) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long x = a[i], y = a[l];
                    if ((i & k) == 0 ? x < y : x > y) { a[i] = y; a[l] = x; }
                }
            }
            __syncthreads();
        }
}
// second card: block t = token t: the top LMS_K keys of lg[t][0 .. n) (global index base + i), descending, into the
// slot's out words; the last block to finish raises the reply flag (cnt: a zeroed device counter, reset here)
__global__ void __launch_bounds__(1024) k_lms_topk(const float* lg, int n, int ld, int base, XchSlotV* slot,
                                                   const unsigned int* step, int il, int NT, unsigned int* cnt) {
    constexpr int CAP = 2048;
    __shared__ unsigned long long sm[CAP];
    __shared__ int nc;
    __shared__ unsigned long long red[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    lg += (size_t)t * ld;
    unsigned long long m = 0;  // this thread's largest key (indices tid, tid + 1024, ...)
    for (int i = tid; i < n; i += 1024) { const unsigned long long k = logit_key(lg[i], base + i); m = k > m ? k : m; }
    sm[tid] = m;
    __syncthreads();
    bitonic_desc(sm, 1024);
    // LMS_K threads hold a key >= thr, so at least LMS_K elements do, and so does every element of the top LMS_K
    const unsigned long long thr = sm[LMS_K - 1];
    __syncthreads();
    if (tid == 0) nc = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) {
        const unsigned long long k = logit_key(lg[i], base + i);
        if (k >= thr) { const int j = atomicAdd(&nc, 1); if (j < CAP) sm[j] = k; }
    }
    __syncthreads();
    unsigned long long* out = (unsigned long long*)slot->out + (size_t)t * LMS_K;
    const int c = nc;
    if (c <= CAP) {
        int P = LMS_K;
        while (P < c) P <<= 1;
        for (int i = c + tid; i < P; i += 1024) sm[i] = 0;
        __syncthreads();
        bitonic_desc(sm, P);
        if (tid < LMS_K) out[tid] = sm[tid];
    } else {  // more than CAP ties at the threshold: LMS_K rounds of the largest key below the last one
        unsigned long long prev = ~0ull;
        for (int r = 0; r < LMS_K; ++r) {
            unsigned long long b = 0;
            for (int i = tid; i < n; i += 1024) {
                const unsigned long long k = logit_key(lg[i], base + i);
                if (k < prev && k > b) b = k;
            }
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned long long ob = __shfl_xor_sync(0xffffffffu, b, o);
                b = ob > b ? ob : b;
            }
            if ((tid & 31) == 0) red[tid >> 5] = b;
            __syncthreads();
            if (tid < 32) {
                b = red[tid];
                for (int o = 16; o > 0; o >>= 1) {
                    const unsigned long long ob = __shfl_xor_sync(0xffffffffu, b, o);
                    b = ob > b ? ob : b;
                }
                if (tid == 0) red[0] = b;
            }
            __syncthreads();
            prev = red[0];
            if (tid == 0) out[r] = prev;
            __syncthreads();
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
        if (atomicAdd(cnt, 1u) == (unsigned)NT - 1) {
            *cnt = 0;
            __threadfence_system();
            st_release_sys(&slot->seq_out, seq);
        }
    }
}
// main card: grid (blocks over [r0, n), NT): logits[t][r0 .. n) = -inf, then (after the second card's reply) its keys'
// values at their indices
__global__ void k_lms_merge(XchSlotV* slot, const unsigned int* step, int il, float* lg, int ld, int r0, int n,
                            unsigned int* err) {
    const int t = blockIdx.y;
    float* row = lg + (size_t)t * ld;
    const int lo = r0 + blockIdx.x * 4096, hi = min(n, lo + 4096);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) row[i] = -INFINITY;
    __shared__ bool ok;
    if (threadIdx.x == 0) {
        const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
        ok = spin_until(&slot->seq_out, seq, err);
    }
    __syncthreads();
    if (threadIdx.x < LMS_K) {
        const unsigned long long k = __ldcv((const unsigned long long*)slot->out + (size_t)t * LMS_K + threadIdx.x);
        const int i = (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu));
        if (k && i >= lo && i < hi) row[i] = key_value(k);
    }
}

// ============================================================================ MTP head
DEVI int argmax_id(unsigned long long k) { return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu)); }

// the MTP input of one row: x_s = [enorm(e) ; hnorm(h)_s] (4096) for the 4 hc streams, quantized as 4 rows of a Q8B.
// e: 2048 floats in shared memory (filled by the caller), h: the 8192-float hc residual of the previous position.
DEVI void mtp_prep_core(const float* e, const float* h, const float* enorm_w, const float* hnorm_w, float eps, Q8B out,
                        int row, int s) {
    __shared__ float red[8], rr[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float se = 0.f, sh = 0.f;
    for (int k = tid; k < NE; k += 256) { se += e[k] * e[k]; const float v = h[s * NE + k]; sh += v * v; }
    se = warp_sum(se); sh = warp_sum(sh);
    if (lane == 0) red[warp] = se;
    __syncthreads();
    if (tid == 0) { float a = 0; for (int w = 0; w < 8; ++w) a += red[w]; rr[0] = rsqrtf(a / NE + eps); }
    __syncthreads();
    if (lane == 0) red[warp] = sh;
    __syncthreads();
    if (tid == 0) { float a = 0; for (int w = 0; w < 8; ++w) a += red[w]; rr[1] = rsqrtf(a / NE + eps); }
    __syncthreads();
    const Q8 o{out.q + (size_t)row * 4096, out.d + (size_t)row * 128, out.s + (size_t)row * 128};
    for (int b = warp; b < 128; b += 8) {
        float v;
        if (b < 64) { const int k = b * 32 + lane; v = e[k] * rr[0] * enorm_w[k]; }
        else { const int k = (b - 64) * 32 + lane; v = h[s * NE + k] * rr[1] * hnorm_w[s * NE + k]; }
        store_q8_block(o, b, v);
    }
}
// decode row: token from *tok_p, embedding dequantized from the Q5_K table (host-mapped). grid 4 (streams) x 256.
__global__ void __launch_bounds__(256) k_mtp_prep(const uint8_t* emb_tab, int row_bytes, const int* tok_p, const float* h,
                                                  const float* enorm_w, const float* hnorm_w, float eps, Q8B out) {
    __shared__ float e[NE];
    const uint8_t* rowp = emb_tab + (size_t)(*tok_p) * row_bytes;
    for (int v = threadIdx.x; v < NE; v += 256) {  // Q5_K dequant, as dequantize_row_q5_K
        const uint8_t* b = rowp + (v >> 8) * 176;
        const int w = v & 255, j = w >> 5, l = w & 31;
        int sc, m; scale_min_k4(j, b + 4, sc, m);
        const float d1 = h2f(b) * sc, m1 = h2f(b + 2) * m;
        const uint8_t ql = b[48 + (j >> 1) * 32 + l];
        const int q = ((j & 1) ? (ql >> 4) : (ql & 0xF)) + ((b[16 + l] >> j) & 1 ? 16 : 0);
        e[v] = d1 * q - m1;
    }
    __syncthreads();
    mtp_prep_core(e, h, enorm_w, hnorm_w, eps, out, blockIdx.x, blockIdx.x);
}
// prefill rows: e[t] from the chunk's dequantized embeddings, h = previous final residual (hprev for t = 0).
// grid (4 streams, T) x 256 -> rows t*4+s
__global__ void __launch_bounds__(256) k_mtp_prep_b(const float* emb, const float* res, const float* hprev,
                                                    const float* enorm_w, const float* hnorm_w, float eps, Q8B out) {
    __shared__ float e[NE];
    const int t = blockIdx.y, s = blockIdx.x;
    for (int v = threadIdx.x; v < NE; v += 256) e[v] = emb[(size_t)t * NE + v];
    __syncthreads();
    const float* h = t == 0 ? hprev : res + (size_t)(t - 1) * HCD;
    mtp_prep_core(e, h, enorm_w, hnorm_w, eps, out, t * 4 + s, s);
}

// verify passes: the MTP cache entries of all R = NT rows in one batch (row 0: the pass's first token with hprev, the
// MTP entry mtp_kv_row wrote at the start of the pass; row r >= 1: token r with the final residual of token r - 1).
// Every row gets the same values as from mtp_kv_row. grid (4 streams, R) x 256 -> rows r*4+s. With pos_out: the rows'
// positions, row 0 at *pos0_p, row r at *pos_p + r (rejected rows land on positions that draft rows or later passes
// write again before any row reads them)
__global__ void __launch_bounds__(256) k_mtp_prep_v(const uint8_t* emb_tab, int row_bytes, const int* toks,
                                                    const float* hprev, const float* res, const float* enorm_w,
                                                    const float* hnorm_w, float eps, Q8B out, const int* pos0_p,
                                                    const int* pos_p, int* pos_out) {
    __shared__ float e[NE];
    const int t = blockIdx.y, s = blockIdx.x;
    if (pos_out && s == 0 && threadIdx.x == 0) pos_out[t] = t == 0 ? *pos0_p : *pos_p + t;
    const uint8_t* rowp = emb_tab + (size_t)toks[t] * row_bytes;
    for (int v = threadIdx.x; v < NE; v += 256) {  // Q5_K dequant, as dequantize_row_q5_K
        const uint8_t* b = rowp + (v >> 8) * 176;
        const int w = v & 255, j = w >> 5, l = w & 31;
        int sc, m; scale_min_k4(j, b + 4, sc, m);
        const float d1 = h2f(b) * sc, m1 = h2f(b + 2) * m;
        const uint8_t ql = b[48 + (j >> 1) * 32 + l];
        const int q = ((j & 1) ? (ql >> 4) : (ql & 0xF)) + ((b[16 + l] >> j) & 1 ? 16 : 0);
        e[v] = d1 * q - m1;
    }
    __syncthreads();
    const float* h = t == 0 ? hprev : res + (size_t)(t - 1) * HCD;
    mtp_prep_core(e, h, enorm_w, hnorm_w, eps, out, t * 4 + s, s);
}
// the K/V entries of the R rows at pos_arr[r] (the k half of k_qk_prep, same arithmetic) and their raw indexer keys
// (pooled after by k_idx_pool_vp). grid (2 kv heads, R) x 256; qkv rows of 9216 (k at 8192, v at 8704), kraw_i of 128
template <typename KT>
__global__ void __launch_bounds__(256) k_mtp_put_v(const float* qkv, const float* kn_w, KT* kc, KT* vc, __half* ksc,
                                                   __half* vsc, const float* kraw_i, __half* raw_cache,
                                                   const int* pos_arr, float eps, float rope_base, int n_rot, int max_ctx) {
    const int kvh = blockIdx.x, t = threadIdx.x, r = blockIdx.y;
    const int pos = pos_arr[r];
    const float* kraw = qkv + (size_t)r * 9216 + 8192;
    const float* vraw = qkv + (size_t)r * 9216 + 8704;
    if (kvh == 0 && t < 128 && pos < max_ctx) raw_cache[(size_t)(pos & IDX_RAW_MASK) * 128 + t] = __float2half(kraw_i[r * 128 + t]);
    __shared__ float xs[256], red[8];
    float x = kraw[kvh * 256 + t];
    float sq = warp_sum(x * x);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    float tot = 0; for (int i = 0; i < 8; ++i) tot += red[i];
    x = x * rsqrtf(tot / 256.f + eps) * kn_w[t];
    xs[t] = x;
    __syncthreads();
    const int half = n_rot / 2;
    float y = x;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float theta = rope_p(pos, i) * powf(rope_base, -2.f * (float)i / (float)n_rot);
        float sn, cs; sincosf(theta, &sn, &cs);
        if (t < half) y = xs[t] * cs - xs[t + half] * sn;
        else y = xs[t - half] * sn + xs[t] * cs;
    }
    kv_put(kc, ksc, (size_t)pos * 2 + kvh, t, y);
    kv_put(vc, vsc, (size_t)pos * 2 + kvh, t, vraw[kvh * 256 + t]);
}
// k_idx_pool_v for rows at the positions pos_arr[r] (after k_mtp_put_v wrote every raw key). grid R x 128
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_pool_vp(const float* kraw, const float* kn_w, float base, int n_rot,
                                                     const int* pos_arr, const __half* raw_cache, PT* pool_cache, int max_ctx) {
    __shared__ float xs[128], red[4];
    const int t = threadIdx.x;
    const int pos = pos_arr[blockIdx.x];
    if (pos >= max_ctx || (pos + 1) % 4 != 0) return;
    const float k = kraw[blockIdx.x * 128 + t];
    const int blk = pos / 4;
    float m = k;
    for (int i = 1; i < 4; ++i) m += __half2float(raw_cache[(size_t)((pos - i) & IDX_RAW_MASK) * 128 + t]);
    m = __half2float(__float2half(k)) + (m - k);
    m *= 0.25f;
    const float r = rms128(m, red, t);
    pool_put(pool_cache, (size_t)blk * 128 + t, rope128(m * r * kn_w[t], xs, t, blk * 4, base, n_rot));
}

// Q4_0 copy of rows of a weight matrix (ggml's quantize_row_q4_0_ref rounding): one warp per row, 2 items per lane.
// For the draft-only LM head: row r copies source row map[r] (row r if map is null).
template <int T>
__global__ void k_make_q4_0(const uint8_t* src, int src_rb, int rows, int K, uint8_t* dst, const int* map) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int nit = K / 32;
    const uint8_t* srow = src + (size_t)(map ? map[r] : r) * src_rb;
    for (int it = lane; it < nit; it += 32) {
        const W32 w = unpack_item<T>(srow, it);
        float x[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = (int)(int8_t)((w.q[i] >> (8 * k)) & 0xff);
                x[4 * i + k] = (i < 4 ? w.a : w.a2) * (float)q - w.b;
            }
        }
        float amax = 0.f, mx = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) if (fabsf(x[i]) > amax) { amax = fabsf(x[i]); mx = x[i]; }
        const float d = mx / -8.f, id = d != 0.f ? 1.f / d : 0.f;
        uint8_t* o = dst + ((size_t)r * nit + it) * 18;
        const __half hd = __float2half(d);
        *(__half*)o = hd;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int a = min(15, (int)(int8_t)(x[j] * id + 8.5f)), b = min(15, (int)(int8_t)(x[16 + j] * id + 8.5f));
            o[2 + j] = (uint8_t)(a | (b << 4));
        }
    }
}

// ---- sketched draft head (g_dsketch): a 1-bit copy of the draft-vocabulary rows (sign bits of the 2048 weights + the
// row's mean |w|, 260 bytes a row against 1680 of Q6_K) gives a coarse logit for every row; rows within delta of the
// coarse maximum then get their exact logits (k_gemvq_map's arithmetic: bit-identical), the others an affine map of the
// coarse value (tail_a, tail_b: fitted so the greedy confidence's softmax sum stays close to the exact one). Drafts
// only: verification never reads these logits, so the output is unchanged.
DEVI float key2f32(unsigned int u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
DEVI int spread4(unsigned int n) { return (int)((n * 0x00204081u) & 0x01010101u); }  // bits 0..3 -> bytes 0..3 (0 / 1)

// the sketch of rows map[0..rows) (row r if map is null): sign bits (bit k of word b: weight 32 b + k >= 0), mean |w|
template <int T>
__global__ void k_make_sketch(const uint8_t* src, int src_rb, int rows, int K, const int* map, uint32_t* bits, float* scale) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int nit = K / 32;
    const uint8_t* srow = src + (size_t)(map ? map[r] : r) * src_rb;
    float sa = 0.f;
    for (int it = lane; it < nit; it += 32) {
        const W32 w = unpack_item<T>(srow, it);
        unsigned int word = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = (int)(int8_t)((w.q[i] >> (8 * k)) & 0xff);
                const float x = (i < 4 ? w.a : w.a2) * (float)q - w.b;
                sa += fabsf(x);
                if (x >= 0.f) word |= 1u << (4 * i + k);
            }
        bits[(size_t)r * nit + it] = word;
    }
    sa = warp_sum(sa);
    if (lane == 0) scale[r] = sa / K;
}

// coarse logits (K = 2048): logit = scale * sum_b d_b (2 sum_{k: bit set} q_bk - sum_k q_bk); lane l holds input
// blocks 2l, 2l + 1 in registers. mkey: atomicMax of the coarse maximum (f2key order; zeroed by the caller).
__global__ void __launch_bounds__(256) k_sketch_coarse(const uint2* bits, const float* scale, int rows, Q8 in, float* out,
                                                       unsigned int* mkey, const int* map = nullptr) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int xw[16];
    {
        const int4* q4 = (const int4*)(in.q + lane * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int4 v = q4[i]; xw[4 * i] = v.x; xw[4 * i + 1] = v.y; xw[4 * i + 2] = v.z; xw[4 * i + 3] = v.w; }
    }
    const float d0 = in.d[2 * lane], d1 = in.d[2 * lane + 1];
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) { s0 = __dp4a(xw[g], 0x01010101, s0); s1 = __dp4a(xw[8 + g], 0x01010101, s1); }
    float best = -INFINITY;
    for (int r = blockIdx.x * 8 + warp; r < rows; r += gridDim.x * 8) {
        const int sr = map ? map[r] : r;  // the sketch row (map: the full sketch, read through the draft map)
        const uint2 b = bits[(size_t)sr * 32 + lane];
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            a0 = __dp4a(spread4((b.x >> (4 * g)) & 15u), xw[g], a0);
            a1 = __dp4a(spread4((b.y >> (4 * g)) & 15u), xw[8 + g], a1);
        }
        float v = d0 * (float)(2 * a0 - s0) + d1 * (float)(2 * a1 - s1);
        v = warp_sum(v) * scale[sr];
        if (lane == 0) out[r] = v;
        best = fmaxf(best, v);
    }
    __shared__ float bm[8];
    if (lane == 0) bm[warp] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = bm[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, bm[w]);
        atomicMax(mkey, f2key(m));
    }
}

// logits[r] = the exact logit of LM-head row map[r] (k_gemvq_map<K, T>'s arithmetic) for rows with
// coarse[r] >= max - delta, else max + tail_a * (coarse[r] - max) + tail_b (max: the coarse maximum, from mkey)
template <int K, int T>
__global__ void __launch_bounds__(256) k_sketch_fix(const uint8_t* W, int row_bytes, const int* map, int rows, Q8 in,
                                                    const float* coarse, float* logits, const unsigned int* mkey,
                                                    float delta, float tail_a, float tail_b) {
    using S = GemvShape<K>;
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[S::NB], xs[S::NB];
    load_q8<K>(in, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float mx = key2f32(*mkey), t = mx - delta;
    for (int base = (blockIdx.x * 8 + warp) * 32; base < rows; base += gridDim.x * 8 * 32) {
        const int r = base + lane;
        const float cv = r < rows ? coarse[r] : -INFINITY;
        unsigned int m = __ballot_sync(0xffffffffu, cv >= t);
        if (r < rows && !(cv >= t)) logits[r] = mx + tail_a * (cv - mx) + tail_b;
        while (m) {
            const int row = base + __ffs(m) - 1;
            m &= m - 1;
            const uint8_t* wrow = W + (size_t)(map ? map[row] : row) * row_bytes;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < S::NB / 32; ++i) {
                const int it = lane + i * 32;
                const int4* p4 = (const int4*)(xq + it * 32);
                const int4 u = p4[0], w = p4[1];
                int xv[8] = {u.x, u.y, u.z, u.w, w.x, w.y, w.z, w.w};
                a += dot_item<T>(wrow, it, xv, xd[it], xs[it]);
            }
            const float v = warp_sum(a);
            if (lane == 0) logits[row] = v * 1.f;
        }
    }
}

// ---- greedy LM head from the sketch of every row (g_lsk in engine.cu)
constexpr int LSK_NST = 128;  // probe statistics (k_lsk_stats, k_lsk_cmp)

// coarse logits of NT tokens over rows 0..rows-1 of a K = 2048 sketch (k_sketch_coarse's arithmetic for each token, each
// row's sign bits read once; four rows a warp per step): out[t * ld + r]; mkey[t]: atomicMax of token t's coarse
// maximum (f2key; zeroed by the caller). Token t's input: in.q + 2048 t, in.d + 64 t.
template <int NT>
__global__ void __launch_bounds__(256) k_sketch_coarse_n(const uint2* bits, const float* scale, int rows, Q8 in,
                                                         float* out, size_t ld, unsigned int* mkey) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int xw[NT][16];
    float d0[NT], d1[NT], best[NT];
    int s0[NT], s1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* q4 = (const int4*)(in.q + (size_t)t * 2048 + lane * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int4 v = q4[i];
            xw[t][4 * i] = v.x; xw[t][4 * i + 1] = v.y; xw[t][4 * i + 2] = v.z; xw[t][4 * i + 3] = v.w;
        }
        d0[t] = in.d[t * 64 + 2 * lane]; d1[t] = in.d[t * 64 + 2 * lane + 1];
        s0[t] = 0; s1[t] = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) { s0[t] = __dp4a(xw[t][g], 0x01010101, s0[t]); s1[t] = __dp4a(xw[t][8 + g], 0x01010101, s1[t]); }
        best[t] = -INFINITY;
    }
    for (int r0 = (blockIdx.x * 8 + warp) * 4; r0 < rows; r0 += gridDim.x * 8 * 4) {
        uint2 b[4];
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + j < rows ? r0 + j : rows - 1;
            b[j] = bits[(size_t)r * 32 + lane];
            sc[j] = scale[r];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (r0 + j >= rows) break;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int a0 = 0, a1 = 0;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    a0 = __dp4a(spread4((b[j].x >> (4 * g)) & 15u), xw[t][g], a0);
                    a1 = __dp4a(spread4((b[j].y >> (4 * g)) & 15u), xw[t][8 + g], a1);
                }
                float v = d0[t] * (float)(2 * a0 - s0[t]) + d1[t] * (float)(2 * a1 - s1[t]);
                v = warp_sum(v) * sc[j];
                if (lane == 0) out[(size_t)t * ld + r0 + j] = v;
                best[t] = fmaxf(best[t], v);
            }
        }
    }
    __shared__ float bm[NT][8];
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < NT; ++t) bm[t][warp] = best[t];
    __syncthreads();
    if (threadIdx.x < NT) {
        float m = bm[threadIdx.x][0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, bm[threadIdx.x][w]);
        atomicMax(mkey + threadIdx.x, f2key(m));
    }
}

// the greedy head for token t = blockIdx.y: rows whose coarse logit (logits[t * ld + r], from k_sketch_coarse_n) is >=
// the coarse maximum - delta get their exact logit (k_sketch_fix's arithmetic: the LM head's, bit for bit); best[t]:
// atomicMax of k_argmax's key over those rows only (zeroed by the caller). The other rows keep their coarse logit.
template <int K, int T>
__global__ void __launch_bounds__(256) k_sketch_fix_n(const uint8_t* W, int row_bytes, int rows, Q8 in, float* logits,
                                                      size_t ld, const unsigned int* mkey, float delta,
                                                      unsigned long long* best) {
    using S = GemvShape<K>;
    const int t = blockIdx.y;
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[S::NB], xs[S::NB];
    load_q8<K>(Q8{in.q + (size_t)t * K, in.d + (size_t)t * S::NB, in.s + (size_t)t * S::NB}, xq, xd, xs);
    __syncthreads();
    logits += (size_t)t * ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float th = key2f32(mkey[t]) - delta;
    unsigned long long bk = 0;
    for (int base = (blockIdx.x * 8 + warp) * 32; base < rows; base += gridDim.x * 8 * 32) {
        const int r = base + lane;
        const float cv = r < rows ? logits[r] : -INFINITY;
        unsigned int m = __ballot_sync(0xffffffffu, cv >= th);
        while (m) {
            const int row = base + __ffs(m) - 1;
            m &= m - 1;
            const uint8_t* wrow = W + (size_t)row * row_bytes;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < S::NB / 32; ++i) {
                const int it = lane + i * 32;
                const int4* p4 = (const int4*)(xq + it * 32);
                const int4 u = p4[0], w = p4[1];
                int xv[8] = {u.x, u.y, u.z, u.w, w.x, w.y, w.z, w.w};
                a += dot_item<T>(wrow, it, xv, xd[it], xs[it]);
            }
            const float v = warp_sum(a) * 1.f;
            if (lane == 0) {
                logits[row] = v;
                const unsigned long long key = ((unsigned long long)f2key(v) << 32) | (unsigned int)(0xFFFFFFFFu - (unsigned)row);
                bk = key > bk ? key : bk;
            }
        }
    }
    if (lane == 0 && bk) atomicMax(best + t, bk);
}

// MODELATOR_LMSK=probe, token t = blockIdx.x (best[t]: the exact head's argmax key, coarse: k_sketch_coarse_n's logits):
// st[0] tokens; st[1 + min(63, gap / 0.25)] with gap = the coarse maximum - the argmax row's coarse logit; st[65 + b],
// b the bucket of the argmax row's coarse rank (0: rank 0, b >= 1: ranks 2^(b-1) .. 2^b - 1, 19: >= 2^18); st[85 + i]
// the rows within D[i] of the coarse maximum summed over tokens, st[92 + i] their maximum (D: 2 4 6 8 10 12 16)
__global__ void __launch_bounds__(1024) k_lsk_stats(const float* coarse, size_t ld, int rows, const unsigned int* mkey,
                                                    const unsigned long long* best, unsigned long long* st) {
    const int t = blockIdx.x;
    coarse += (size_t)t * ld;
    const int id = argmax_id(best[t]);
    const float mx = key2f32(mkey[t]), c = coarse[id];
    const float D[7] = {2.f, 4.f, 6.f, 8.f, 10.f, 12.f, 16.f};
    unsigned int rk = 0, n[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        const float v = coarse[r];
        rk += v > c;
#pragma unroll
        for (int i = 0; i < 7; ++i) n[i] += v >= mx - D[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        rk += __shfl_xor_sync(0xffffffffu, rk, o);
#pragma unroll
        for (int i = 0; i < 7; ++i) n[i] += __shfl_xor_sync(0xffffffffu, n[i], o);
    }
    __shared__ unsigned int s[8];
    if (threadIdx.x < 8) s[threadIdx.x] = 0;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&s[0], rk);
        for (int i = 0; i < 7; ++i) atomicAdd(&s[1 + i], n[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(st, 1ull);
        int gb = (int)((mx - c) / 0.25f);
        gb = gb < 0 ? 0 : (gb > 63 ? 63 : gb);
        atomicAdd(st + 1 + gb, 1ull);
        const unsigned int R = s[0];
        int rb = R == 0 ? 0 : 32 - __clz(R);
        rb = rb > 19 ? 19 : rb;
        atomicAdd(st + 65 + rb, 1ull);
        for (int i = 0; i < 7; ++i) {
            atomicAdd(st + 85 + i, (unsigned long long)s[1 + i]);
            atomicMax(st + 92 + i, (unsigned long long)s[1 + i]);
        }
    }
}
// st[99] tokens whose sketched-head key differs from the exact head's, st[100] of them with another token
__global__ void k_lsk_cmp(const unsigned long long* a, const unsigned long long* b, int NT, unsigned long long* st) {
    const int t = threadIdx.x;
    if (t < NT && a[t] != b[t]) {
        atomicAdd(st + 99, 1ull);
        if (argmax_id(a[t]) != argmax_id(b[t])) atomicAdd(st + 100, 1ull);
    }
}

// after a verify pass: accepted drafts a, bonus token b, positions of the MTP rows, the residual the draft starts from.
// io[0] = a, io[1] = b, io[2 + j] = draft j (written later). cpos[i]: catch-up row i (1..NT-1) position or a scratch
// slot past max_ctx when rejected; dpos[j]: draft row j position.
__global__ void k_accept(const unsigned long long* best, const int* toks, int NT, const float* res_v, int* io, int* cpos,
                         int* dpos, float* mtp_h, float* mtp_hprev, const int* pos_p, int max_ctx) {
    __shared__ int a_s;
    if (threadIdx.x == 0) {
        int a = 0;
        while (a < NT - 1 && argmax_id(best[a]) == toks[a + 1]) ++a;
        const int pos = *pos_p;
        io[0] = a; io[1] = argmax_id(best[a]);
        for (int i = 1; i < NTV; ++i) cpos[i] = i <= a ? pos + i : max_ctx + i;
        cpos[0] = toks[8];  // the pass's first MTP row (k_mtp_prep_v): its position or a scratch slot
        for (int j = 0; j < NTV; ++j) dpos[j] = pos + a + 1 + j;
        a_s = a;
    }
    __syncthreads();
    const float* src = res_v + (size_t)a_s * HCD;
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) { const float v = src[i]; mtp_h[i] = v; mtp_hprev[i] = v; }
}
// after draft row j: the drafted token (map: draft row -> token id, or null), and the MTP residual as the next row's h
__global__ void k_draft_store(const unsigned long long* best, int j, int* drafts, int* io, const float* res_m, float* mtp_h,
                              const int* map) {
    if (threadIdx.x == 0) { const int r = argmax_id(*best), id = map ? map[r] : r; drafts[j] = id; io[2 + j] = id; }
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) mtp_h[i] = res_m[i];
}
__global__ void k_copy_f(const float* src, float* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// ---- confidence-based draft length
// io layout after a verify pass: io[0] = accepted drafts, io[1] = bonus token, io[2 + j] = draft j,
// io[IO_CONF + j] = chain confidence after draft j (float bits: product of the drafts' softmax probabilities),
// io[IO_GO + j] = 1 if draft row j was computed (row 0 always; flag j written by the confidence kernel of row j - 1).
constexpr int IO_CONF = 16, IO_GO = 32, IO_INTS = 64;
constexpr int SUMEXP_BLOCKS = 128;
DEVI float key2f(unsigned long long k) {  // inverse of the argmax key's order-preserving float map
    const unsigned int u = (unsigned int)(k >> 32);
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}
// softmax denominator of a draft row's logits relative to their max (from the argmax key), per-block partial sums
// (fixed order: deterministic, no atomics)
__global__ void __launch_bounds__(256) k_sumexp(const float* logits, int n, const unsigned long long* best, float* part) {
    const float mx = key2f(*best);
    float s = 0.f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) s += __expf(logits[i] - mx);
    s = warp_sum(s);
    __shared__ float w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < 8; ++i) t += w[i];
        part[blockIdx.x] = t;
    }
}
// after draft row j: p_j = 1 / sum, chain_j = chain_{j-1} * p_j; draft row j + 1 is computed iff chain_j >= par[0]
// (graph mode: through the conditional handle of row j + 1; otherwise rows always run and only the flag counts)
__global__ void k_conf(const float* part, int j, int K, int* io, const float* par, cudaGraphConditionalHandle h, int use_h) {
    if (threadIdx.x != 0) return;
    float t = 0.f;
    for (int i = 0; i < SUMEXP_BLOCKS; ++i) t += part[i];
    const float prev = j == 0 ? 1.f : __int_as_float(io[IO_CONF + j - 1]);
    const float chain = prev * (1.f / t);
    io[IO_CONF + j] = __float_as_int(chain);
    if (j + 1 < K) {
        const int go = chain >= par[0] ? 1 : 0;
        io[IO_GO + j + 1] = go;
        if (use_h) cudaGraphSetConditional(h, go);
    }
}
