// generated from src/kernels_verify.cuh (k_hc_down_pfw, k_hc_up2_pfw) with clock stamps (TS) and the up kernel's HO switch
template <int T, int NT>
__global__ void __launch_bounds__(256) k_dn_i(const uint8_t* W, int rows, int row_bytes, const float* res,
                                                     const float* gamma, float eps, float* part, float* rstd_out, unsigned long long* ts) {
    TS(0)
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
    TS(1)
    float gm[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + half * 1024 + (warp + 8 * i) * 32 + lane];
    pdl_trigger();
    pdl_wait();
    TS(2)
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
    TS(3)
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
    TS(4)
    cp_async_wait_all();
    __syncthreads();
    TS(5)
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
    TS(6)
}

template <int T, int NT, int HO>
__global__ void __launch_bounds__(256) k_up_i(const uint8_t* W, int row_bytes, const float* part, int rows_lo,
                                                    const float* res, const float* gamma, const float* rstd,
                                                    float* mixed, Q8 mixed_q, float* lo_final, unsigned long long* ts) {
    TS(0)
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
    TS(1)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, it = lane & 7;
    float gm[4] = {0.f, 0.f, 0.f, 0.f};
    if (it == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) gm[i] = gamma[s * NE + blockIdx.x * 32 + warp * 4 + i];
    }
    pdl_trigger();
    pdl_wait();
    TS(2)
    float rk[NT][4], rs[NT];  // the final mix's inputs, read before the tile wait
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        rs[t] = rstd[t * 4 + s];
#pragma unroll
        for (int i = 0; i < 4; ++i) rk[t][i] = it == 0 ? res[t * HCD + s * NE + blockIdx.x * 32 + warp * 4 + i] : 0.f;
    }
    float ut[NT];  // HO: block 0's sums of the last rows_lo - 256 rows, same additions in the same order
    if (HO && blockIdx.x == 0 && threadIdx.x < rows_lo - 256) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float u = 0.f;
            for (int p = 0; p < 8; ++p) u += part[(size_t)t * 8 * rows_lo + p * rows_lo + 256 + threadIdx.x];
            ut[t] = u;
        }
    }
    float pv[NT][8];  // every token's 8 partial sums, loaded before any store (lo_final may alias part for the compiler)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int p = 0; p < 8; ++p) pv[t][p] = part[(size_t)t * 8 * rows_lo + p * rows_lo + warp * 32 + lane];
    TS(3)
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
            if (HO) lf[256 + threadIdx.x] = ut[t] * (1.f / HC);
            else {
                float u = 0.f;
                for (int p = 0; p < 8; ++p) u += pt[p * rows_lo + 256 + threadIdx.x];
                lf[256 + threadIdx.x] = u * (1.f / HC);
            }
        }
    }
    TS(4)
    cp_async_wait_all();
    __syncthreads();
    TS(5)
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
    TS(6)
    __syncthreads();
    if (warp < NT) {
        const int t = warp;
        const float v = mx[t][lane];
        mixed[t * NE + blockIdx.x * 32 + lane] = v;
        const Q8 mq{mixed_q.q + t * NE, mixed_q.d + t * (NE / 32), mixed_q.s + t * (NE / 32)};
        store_q8_block(mq, blockIdx.x, v);
    }
    TS(7)
}
