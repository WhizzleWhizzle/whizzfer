// kbench: standalone timing (and bit-exactness of variants) of verify-pass kernels, with synthetic weights in the
// engine's formats. Times are best-of-3 graph replays of 100 launches (hot: one weight copy, L2-resident; cold:
// cycling through 40 copies). Variants live in this file next to the engine's kernels they are compared against.
// Build: nvcc -O3 -std=c++17 -I../../src -gencode arch=compute_120,code=sm_120 kbench.cu -o kbench.exe
#include "gguf.h"
#include "kernels_verify.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error %s at line %d: %s\n", cudaGetErrorString(e_), __LINE__, #x); \
            exit(1);                                                                                 \
        }                                                                                            \
    } while (0)

template <class F>
static double time_us(cudaStream_t st, F&& f, int rep = 100) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < rep; ++i) f();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int k = 0; k < 4; ++k) {
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (k) best = std::min(best, ms * 1000.0 / rep);
    }
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b);
    return best;
}

static uint32_t g_seed = 12345;
static uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }
static float frand(float lo, float hi) { return lo + (hi - lo) * (rnd() & 0xFFFF) / 65535.f; }
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }

// Q8R_ID rows: per 256 weights 8 half scales + 256 int8
static void fill_q8r(uint8_t* p, int rows, int K) {
    const int rb = K / 256 * 272;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + (size_t)r * rb + b * 272;
            for (int i = 0; i < 8; ++i) { uint16_t h = f2h(frand(0.001f, 0.01f)); memcpy(q + 2 * i, &h, 2); }
            for (int i = 16; i < 272; ++i) q[i] = (uint8_t)rnd();
        }
}
// Q6_K rows: ql[128] qh[64] scales[16] (int8) d (half)
static void fill_q6k(uint8_t* p, int rows, int K) {
    const int rb = K / 256 * 210;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + (size_t)r * rb + b * 210;
            for (int i = 0; i < 208; ++i) q[i] = (uint8_t)rnd();
            for (int i = 192; i < 208; ++i) q[i] = (uint8_t)((int)(rnd() % 64) - 32);
            uint16_t h = f2h(frand(0.0005f, 0.002f)); memcpy(q + 208, &h, 2);
        }
}

template <class T> static T* dnew(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static void up_f(float* d, size_t n, float lo, float hi) {
    std::vector<float> h(n); for (auto& v : h) v = frand(lo, hi);
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
}

// Q5_K rows: d, dmin (half), scales[12], qh[32], qs[128]
static void fill_q5k(uint8_t* p, int rows, int K) {
    const int rb = K / 256 * 176;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + (size_t)r * rb + b * 176;
            uint16_t h = f2h(frand(0.0005f, 0.002f)); memcpy(q, &h, 2);
            h = f2h(frand(0.0f, 0.001f)); memcpy(q + 2, &h, 2);
            for (int i = 4; i < 176; ++i) q[i] = (uint8_t)rnd();
        }
}

// ---- verify GEMV v2 (k_gemvq_vx with coalesced input loads and every weight item of the warp's rows loaded first)
template <int K, int NT>
DEVI void load_q8_lanes2(const Q8B& in, int8_t* xq, float* xd, float* xs) {
    constexpr int P = K / 16;
    for (int p = threadIdx.x; p < NT * P; p += blockDim.x) {  // source-ordered: coalesced global loads
        const int t = p / P, r = p - t * P;
        const int it = r >> 1, h = r & 1;
        ((int4*)xq)[t * P + (it >> 5) * 64 + h * 32 + (it & 31)] = ((const int4*)in.q)[p];
    }
    for (int i = threadIdx.x; i < NT * K / 32; i += blockDim.x) { xd[i] = in.d[i]; xs[i] = in.s[i]; }
}
template <int T, int K, int NT, int R>
DEVI void dot_rows_x2(const uint8_t* w0, int row_bytes, int lane, const int8_t* xq, const float* xd, const float* xs,
                      float (*acc)[NT]) {
    constexpr int NB = K / 32, IPL = NB / 32;
    WI<T> w[IPL][R];
#pragma unroll
    for (int i = 0; i < IPL; ++i)
#pragma unroll
        for (int q = 0; q < R; ++q) w[i][q].load(w0 + (size_t)q * row_bytes, lane + 32 * i);
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = lane + 32 * i;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4* p4 = (const int4*)(xq + t * K + i * 1024);
            const int4 a = p4[lane], b = p4[32 + lane];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float dd = xd[t * NB + it], ss = xs[t * NB + it];
#pragma unroll
            for (int q = 0; q < R; ++q) acc[q][t] += w[i][q].dot(xv, dd, ss);
        }
    }
}
template <int K, int NT, int R, int T0, int T1, int T2>
DEVI void dot_rows_seg2(int si, const uint8_t* w0, int row_bytes, int lane, const int8_t* xq, const float* xd,
                        const float* xs, float (*acc)[NT]) {
    if (si == 0) dot_rows_x2<T0, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
    else if (si == 1) dot_rows_x2<T1, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
    else dot_rows_x2<T2, K, NT, R>(w0, row_bytes, lane, xq, xd, xs, acc);
}
template <int K, int NT, int T0, int T1, int T2, class Out, int RWO = 0>
__global__ void __launch_bounds__(256) k_gemvq_vx2(Segs segs, int rows_total, Q8B in, Out out) {
    using S = GemvShape<K>;
    constexpr int RW = RWO ? RWO : S::RW;
    __shared__ __align__(16) int8_t xq[NT * K];
    __shared__ float xd[NT * S::NB], xs[NT * S::NB];
    load_q8_lanes2<K, NT>(in, xq, xd, xs);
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
    if (r + RW <= segs.s[si].rows) {
        const Seg& sg = segs.s[si];
        dot_rows_seg2<K, NT, RW, T0, T1, T2>(si, sg.W + (size_t)r * sg.row_bytes, sg.row_bytes, lane, xq, xd, xs, acc);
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
    for (int q = 0; q < RW; ++q) {
        const int row = row0 + q;
        if (row >= rows_total) break;
        int sj = 0, rr = row;
        while (sj < segs.n - 1 && rr >= segs.s[sj].rows) { rr -= segs.s[sj].rows; ++sj; }
        const Seg& sg = segs.s[sj];
        float a1[1][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) a1[0][t] = 0.f;
        dot_rows_seg2<K, NT, 1, T0, T1, T2>(sj, sg.W + (size_t)rr * sg.row_bytes, sg.row_bytes, lane, xq, xd, xs, a1);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(a1[0][t]);
            if (lane == 0) out(t, sg.out_off + rr, v);
        }
    }
}

// launch variant v (0 k_gemvq_v, 1 k_gemvq_vx, 2 k_gemvq_vx2) at NT tokens and RWO (0 = 2 rows a warp, 4, 8)
template <int K, int T0, int T1, int T2, int NT, int RWO>
static void gv_launch(int v, cudaStream_t st, const Segs& sg, int rows, const Q8B& b, OutStoreV o) {
    constexpr int RPB = RWO ? 8 * RWO : GemvShape<K>::ROWS_PER_BLOCK;
    const int grid = (rows + RPB - 1) / RPB;
    if (v == 0) k_gemvq_v<K, NT, T0, T1, T2, OutStoreV, RWO><<<grid, 256, 0, st>>>(sg, rows, b, o);
    else if (v == 1) k_gemvq_vx<K, NT, T0, T1, T2, OutStoreV, RWO><<<grid, 256, 0, st>>>(sg, rows, b, o);
    else k_gemvq_vx2<K, NT, T0, T1, T2, OutStoreV, RWO><<<grid, 256, 0, st>>>(sg, rows, b, o);
}
template <int K, int T0, int T1, int T2, int RWO>
static void gv_nt(int nt, int v, cudaStream_t st, const Segs& sg, int rows, const Q8B& b, OutStoreV o) {
    switch (nt) {
        case 1: gv_launch<K, T0, T1, T2, 1, RWO>(v, st, sg, rows, b, o); break;
        case 2: gv_launch<K, T0, T1, T2, 2, RWO>(v, st, sg, rows, b, o); break;
        case 3: gv_launch<K, T0, T1, T2, 3, RWO>(v, st, sg, rows, b, o); break;
        case 4: gv_launch<K, T0, T1, T2, 4, RWO>(v, st, sg, rows, b, o); break;
        case 5: gv_launch<K, T0, T1, T2, 5, RWO>(v, st, sg, rows, b, o); break;
        case 6: gv_launch<K, T0, T1, T2, 6, RWO>(v, st, sg, rows, b, o); break;
        case 7: gv_launch<K, T0, T1, T2, 7, RWO>(v, st, sg, rows, b, o); break;
        default: gv_launch<K, T0, T1, T2, 8, RWO>(v, st, sg, rows, b, o); break;
    }
}
template <int K, int T0, int T1, int T2>
static void gv_run(int rw, int nt, int v, cudaStream_t st, const Segs& sg, int rows, const Q8B& b, OutStoreV o) {
    if (rw == 4) gv_nt<K, T0, T1, T2, 4>(nt, v, st, sg, rows, b, o);
    else if (rw == 8) gv_nt<K, T0, T1, T2, 8>(nt, v, st, sg, rows, b, o);
    else gv_nt<K, T0, T1, T2, 0>(nt, v, st, sg, rows, b, o);
}
// one GEMV shape: segment 0 (T0, rows0) and optionally segment 1 (T1, rows1), NCOP weight copies (cold = cycling)
template <int K, int T0, int T1>
static void bench_gemv(const char* name, cudaStream_t st, int rows0, int rb0, int rows1, int rb1, int ncop,
                       void (*fill0)(uint8_t*, int, int), void (*fill1)(uint8_t*, int, int)) {
    const size_t b0 = (size_t)rows0 * rb0, b1 = (size_t)rows1 * rb1, bc = b0 + b1;
    std::vector<uint8_t> h(bc);
    fill0(h.data(), rows0, K);
    if (rows1) fill1(h.data() + b0, rows1, K);
    uint8_t* w = dnew<uint8_t>(bc * ncop);
    for (int c = 0; c < ncop; ++c) CK(cudaMemcpy(w + c * bc, h.data(), bc, cudaMemcpyHostToDevice));
    const int rows = rows0 + rows1;
    std::vector<int8_t> hq((size_t)NTV * K);
    for (auto& v : hq) v = (int8_t)((int)(rnd() % 255) - 127);
    Q8B in{dnew<int8_t>((size_t)NTV * K), dnew<float>(NTV * K / 32), dnew<float>(NTV * K / 32)};
    CK(cudaMemcpy(in.q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    up_f(in.d, NTV * K / 32, 0.001f, 0.02f);
    up_f(in.s, NTV * K / 32, -10.f, 10.f);
    float* y = dnew<float>((size_t)NTV * rows);
    auto segs = [&](int c) {
        Segs s; s.n = rows1 ? 2 : 1;
        s.s[0] = {w + c * bc, rows0, rb0, 0};
        if (rows1) s.s[1] = {w + c * bc + b0, rows1, rb1, rows0};
        return s;
    };
    std::vector<uint32_t> r0((size_t)NTV * rows), r1((size_t)NTV * rows);
    size_t bad = 0;
    printf("%s (%d rows, %.1f MB, %d copies), us cold: v0 k_gemvq_v / v1 k_gemvq_vx / v2 k_gemvq_vx2\n", name, rows,
           bc / 1e6, ncop);
    printf("  NT | RW2: v0 v1 v2 | RW4: v0 v1 v2 | RW8: v0 v1 v2\n");
    for (int nt = 1; nt <= NTV; ++nt) {
        printf("  %d |", nt);
        for (int rw : {2, 4, 8}) {
            for (int v = 0; v < 3; ++v) {
                int k = 0;
                const double us = time_us(st, [&] { gv_run<K, T0, T1, T1>(rw, nt, v, st, segs(k++ % ncop), rows, in, OutStoreV{y, rows, 1.f}); },
                                          ncop > 1 ? 120 : 10);
                printf(" %7.2f", us);
                // exactness against v0
                CK(cudaMemset(y, 0xff, (size_t)NTV * rows * 4));
                gv_run<K, T0, T1, T1>(rw, nt, v, st, segs(0), rows, in, OutStoreV{y, rows, 1.f});
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy((v ? r1 : r0).data(), y, (size_t)nt * rows * 4, cudaMemcpyDeviceToHost));
                if (v) for (size_t i = 0; i < (size_t)nt * rows; ++i) bad += r0[i] != r1[i];
            }
            printf(" |");
        }
        printf("\n");
    }
    printf("  exactness: %zu values differ from v0\n", bad);
    CK(cudaFree(w)); CK(cudaFree(in.q)); CK(cudaFree(in.d)); CK(cudaFree(in.s)); CK(cudaFree(y));
}

int main(int argc, char** argv) {
    CK(cudaSetDevice(0));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const bool all = argc < 2 || !strcmp(argv[1], "--all");
    if (all || !strcmp(argv[1], "--gemv")) {
        bench_gemv<NE, T_Q5_K, T_Q8R_ID>("gdn_in Q5_K + Q8R 2048", st, 12288, NE / 256 * 176, 64, NE / 256 * 272, 8, fill_q5k, fill_q8r);
        bench_gemv<4096, T_Q8R_ID, T_Q8R_ID>("ssm_out Q8R 4096", st, NE, 4096 / 256 * 272, 0, 0, 16, fill_q8r, fill_q8r);
        bench_gemv<NE, T_Q8R_ID, T_Q8R_ID>("attn_in Q8R 2048", st, 9216, NE / 256 * 272, 0, 0, 8, fill_q8r, fill_q8r);
        bench_gemv<4096, T_Q5_K, T_Q5_K>("mtp eh Q5_K 4096", st, NE, 4096 / 256 * 176, 0, 0, 16, fill_q5k, fill_q5k);
        bench_gemv<NE, T_Q6_K, T_Q6_K>("lm_head Q6_K 2048", st, 248320, NE / 256 * 210, 0, 0, 1, fill_q6k, fill_q6k);
        if (!all) return 0;
    }
    constexpr int NC = 40;  // weight copies for cold timings
    // hc mixing of a layer: down Q8R_ID 8192 -> 260 rows, up Q6_K 256 -> 4 x 2048 rows
    const int rows = 260, rb_dn = HCD / 256 * 272, rb_up = 210;
    const size_t dn_b = (size_t)rows * rb_dn, up_b = (size_t)HC * NE * rb_up;
    std::vector<uint8_t> h_dn(dn_b), h_up(up_b);
    fill_q8r(h_dn.data(), rows, HCD);
    fill_q6k(h_up.data(), HC * NE, 256);
    uint8_t* dn = dnew<uint8_t>(dn_b * NC);
    uint8_t* up = dnew<uint8_t>(up_b * NC);
    for (int c = 0; c < NC; ++c) {
        CK(cudaMemcpy(dn + c * dn_b, h_dn.data(), dn_b, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(up + c * up_b, h_up.data(), up_b, cudaMemcpyHostToDevice));
    }
    float* res = dnew<float>((size_t)NTV * HCD);   up_f(res, (size_t)NTV * HCD, -2.f, 2.f);
    float* gamma = dnew<float>(HCD);               up_f(gamma, HCD, 0.5f, 1.5f);
    float* part = dnew<float>((size_t)NTV * 8 * rows);
    float* rstd = dnew<float>(NTV * 4);
    float* mixed = dnew<float>((size_t)NTV * NE);
    float* lo_f = dnew<float>(NTV * 260);
    Q8 mq{dnew<int8_t>((size_t)NTV * NE), dnew<float>(NTV * NE / 32), dnew<float>(NTV * NE / 32)};
    const float eps = 1e-6f;

    printf("hc mixing kernels (us), hot / cold:\n  NT   down hot  down cold    up hot   up cold   pair hot  pair cold   z: dn hot   up hot  pair cold\n");
    for (int nt = 1; nt <= NTV; ++nt) {
        int k = 0;
        auto down = [&](int c) {
            const dim3 gd(8, (rows + 31) / 32, 1);
            switch (nt) {
#define D(n) case n: k_hc_down_pfw<T_Q8R_ID, n><<<gd, 256, 0, st>>>(dn + c * dn_b, rows, rb_dn, res, gamma, eps, part, rstd); break;
                D(1) D(2) D(3) D(4) D(5) D(6) D(7) D(8)
#undef D
            }
        };
        auto upk = [&](int c) {
            const dim3 gu(NE / 32, 1, 1);
            switch (nt) {
#define U(n) case n: k_hc_up2_pfw<T_Q6_K, n><<<gu, 256, 0, st>>>(up + c * up_b, rb_up, part, rows, res, gamma, rstd, mixed, mq, lo_f); break;
                U(1) U(2) U(3) U(4) U(5) U(6) U(7) U(8)
#undef U
            }
        };
        const double dh = time_us(st, [&] { down(0); });
        k = 0; const double dc = time_us(st, [&] { down(k++ % NC); }, 120);
        const double uh = time_us(st, [&] { upk(0); });
        k = 0; const double uc = time_us(st, [&] { upk(k++ % NC); }, 120);
        const double ph = time_us(st, [&] { down(0); upk(0); });
        k = 0; const double pc = time_us(st, [&] { const int c = k++ % NC; down(c); upk(c); }, 120);
        // token-parallel: the 1-token kernels over grid z = nt (each block one token)
        auto downz = [&](int c) { k_hc_down_pfw<T_Q8R_ID, 1><<<dim3(8, (rows + 31) / 32, nt), 256, 0, st>>>(dn + c * dn_b, rows, rb_dn, res, gamma, eps, part, rstd); };
        auto upz = [&](int c) { k_hc_up2_pfw<T_Q6_K, 1><<<dim3(NE / 32, 1, nt), 256, 0, st>>>(up + c * up_b, rb_up, part, rows, res, gamma, rstd, mixed, mq, lo_f); };
        const double zdh = time_us(st, [&] { downz(0); });
        const double zuh = time_us(st, [&] { upz(0); });
        k = 0; const double zpc = time_us(st, [&] { const int c = k++ % NC; downz(c); upz(c); }, 120);
        printf("  %2d %10.2f %10.2f %9.2f %9.2f %10.2f %10.2f   %9.2f %8.2f %9.2f\n", nt, dh, dc, uh, uc, ph, pc, zdh, zuh, zpc);
    }
    // GDN core of a verify pass (k_gdn_v2, grid 32 heads x 4 column groups) and its output norm (k_gdn_post)
    {
        float* qkvz = dnew<float>((size_t)NTV * 12352);  up_f(qkvz, (size_t)NTV * 12352, -1.f, 1.f);
        float* convw = dnew<float>(8192 * 4);           up_f(convw, 8192 * 4, -0.5f, 0.5f);
        float* ring = dnew<float>(4 * 8192);             up_f(ring, 4 * 8192, -1.f, 1.f);
        float* dtb = dnew<float>(32);                    up_f(dtb, 32, -1.f, 1.f);
        float* ssa = dnew<float>(32);                    up_f(ssa, 32, -1.f, -0.1f);
        float* S = dnew<float>((size_t)NC * 32 * 16384); up_f(S, (size_t)NC * 32 * 16384, -0.1f, 0.1f);
        float* o = dnew<float>((size_t)NTV * 4096);
        float* kvs = dnew<float>((size_t)NTV * KVS);
        float* nw = dnew<float>(128);                    up_f(nw, 128, 0.5f, 1.5f);
        Q8 oq{dnew<int8_t>((size_t)NTV * 4096), dnew<float>(NTV * 128), dnew<float>(NTV * 128)};
        int* pos = dnew<int>(1);
        const int p0 = 1000;
        CK(cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice));
        printf("GDN core (us):\n  NT   gdn_v2 hot  gdn_v2 cold   post hot\n");
        for (int nt = 1; nt <= NTV; ++nt) {
            int k = 0;
            const double gh = time_us(st, [&] { k_gdn_v2<<<dim3(32, 4), 128, 0, st>>>(qkvz, convw, ring, dtb, ssa, S, o, kvs, pos, nt, eps); });
            const double gc = time_us(st, [&] { k_gdn_v2<<<dim3(32, 4), 128, 0, st>>>(qkvz, convw, ring, dtb, ssa, S + (size_t)(k++ % NC) * 32 * 16384, o, kvs, pos, nt, eps); }, 120);
            const double ph = time_us(st, [&] { k_gdn_post<<<dim3(32, nt), 128, 0, st>>>(o, qkvz + 8192, nw, eps, oq, 12352); });
            printf("  %2d %12.2f %12.2f %10.2f\n", nt, gh, gc, ph);
        }
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return 0;
}
