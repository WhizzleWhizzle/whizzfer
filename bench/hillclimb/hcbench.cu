// hcbench: where the verify passes' hc mixing kernels (k_hc_down_pfw, k_hc_up2_pfw) spend their time per token.
// Instrumented copies (hc_kernels_i.inc, generated from src/kernels_verify.cuh) record clock64() at stage boundaries
// in the first and the last block; HO=1 loads the up kernel's block-0 tail sums before the token loop (same additions:
// bit-identical, checked). Times: best-of-3 graph replays of 100 launches, one weight copy (hot).
// Build: nvcc -O3 -std=c++17 -I../../src -gencode arch=compute_120,code=sm_120 hcbench.cu -o hcbench.exe
#include "gguf.h"
#include "kernels_verify.cuh"

#include <cuda_runtime.h>
#include <algorithm>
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

#define TS(k)                                                                                      \
    if (ts && threadIdx.x == 0) {                                                                  \
        if (blockIdx.x == 0 && blockIdx.y == 0) ts[k] = clock64();                                 \
        else if (blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) ts[16 + (k)] = clock64(); \
    }
#include "hc_kernels_i.inc"
#include "hc_kernels_b.inc"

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
template <class T> static T* dnew(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static void up_f(float* d, size_t n, float lo, float hi) {
    std::vector<float> h(n); for (auto& v : h) v = frand(lo, hi);
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
}
static void fill_q8r(uint8_t* p, int rows, int K) {
    const int rb = K / 256 * 272;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + (size_t)r * rb + b * 272;
            for (int i = 0; i < 8; ++i) { uint16_t h = f2h(frand(0.001f, 0.01f)); memcpy(q + 2 * i, &h, 2); }
            for (int i = 16; i < 272; ++i) q[i] = (uint8_t)rnd();
        }
}
static void fill_q6k(uint8_t* p, int rows, int K) {
    const int rb = K / 256 * 210;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + (size_t)r * rb + b * 210;
            for (int i = 0; i < 192; ++i) q[i] = (uint8_t)rnd();
            for (int i = 192; i < 208; ++i) q[i] = (uint8_t)((int)(rnd() % 64) - 32);
            uint16_t h = f2h(frand(0.0005f, 0.002f)); memcpy(q + 208, &h, 2);
        }
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int rows = 260, rb_dn = HCD / 256 * 272, rb_up = 210;
    const size_t dn_b = (size_t)rows * rb_dn, up_b = (size_t)HC * NE * rb_up;
    std::vector<uint8_t> h_dn(dn_b), h_up(up_b);
    fill_q8r(h_dn.data(), rows, HCD);
    fill_q6k(h_up.data(), HC * NE, 256);
    uint8_t* dn = dnew<uint8_t>(dn_b);
    uint8_t* up = dnew<uint8_t>(up_b);
    CK(cudaMemcpy(dn, h_dn.data(), dn_b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(up, h_up.data(), up_b, cudaMemcpyHostToDevice));
    float* res = dnew<float>((size_t)NTV * HCD);   up_f(res, (size_t)NTV * HCD, -2.f, 2.f);
    float* gamma = dnew<float>(HCD);               up_f(gamma, HCD, 0.5f, 1.5f);
    float* part = dnew<float>((size_t)NTV * 8 * rows);
    float* rstd = dnew<float>(NTV * 4);
    float* mixed = dnew<float>((size_t)NTV * NE);
    float* lo_f = dnew<float>(NTV * 260);
    Q8 mq{dnew<int8_t>((size_t)NTV * NE), dnew<float>(NTV * NE / 32), dnew<float>(NTV * NE / 32)};
    const float eps = 1e-6f;
    unsigned long long* ts = dnew<unsigned long long>(32);
    const dim3 gd(8, (rows + 31) / 32, 1), gu(NE / 32, 1, 1);
    auto down = [&](int nt, unsigned long long* t) {
        switch (nt) {
#define D(n) case n: k_dn_i<T_Q8R_ID, n><<<gd, 256, 0, st>>>(dn, rows, rb_dn, res, gamma, eps, part, rstd, t); break;
            D(1) D(2) D(3) D(4) D(5) D(6) D(7) D(8)
#undef D
        }
    };
    auto upk = [&](int nt, int ho, unsigned long long* t) {
        switch (nt * 2 + ho) {
#define U(n) case 2 * n: k_up_i<T_Q6_K, n, 0><<<gu, 256, 0, st>>>(up, rb_up, part, rows, res, gamma, rstd, mixed, mq, lo_f, t); break; \
             case 2 * n + 1: k_up_i<T_Q6_K, n, 1><<<gu, 256, 0, st>>>(up, rb_up, part, rows, res, gamma, rstd, mixed, mq, lo_f, t); break;
            U(1) U(2) U(3) U(4) U(5) U(6) U(7) U(8)
#undef U
        }
    };
    auto downb = [&](int nt, unsigned long long* t) {
        switch (nt) {
#define D(n) case n: k_dn_b<T_Q8R_ID, n><<<gd, 256, 0, st>>>(dn, rows, rb_dn, res, gamma, eps, part, rstd, t); break;
            D(1) D(2) D(3) D(4) D(5) D(6) D(7) D(8)
#undef D
        }
    };
    auto upb = [&](int nt, unsigned long long* t) {
        switch (nt) {
#define U(n) case n: k_up_b<T_Q6_K, n><<<gu, 256, 0, st>>>(up, rb_up, part, rows, res, gamma, rstd, mixed, mq, lo_f, t); break;
            U(1) U(2) U(3) U(4) U(5) U(6) U(7) U(8)
#undef U
        }
    };
    // every output of a down + up pair, as raw words
    const size_t n_part = (size_t)NTV * 8 * rows, n_out = n_part + NTV * 4 + (size_t)NTV * NE + NTV * 260 + (size_t)NTV * NE / 4 + 2 * (size_t)NTV * NE / 32;
    auto snap = [&](std::vector<uint32_t>& o) {
        CK(cudaDeviceSynchronize());
        o.assign(n_out, 0);
        uint32_t* p = o.data();
        CK(cudaMemcpy(p, part, n_part * 4, cudaMemcpyDeviceToHost)); p += n_part;
        CK(cudaMemcpy(p, rstd, NTV * 4 * 4, cudaMemcpyDeviceToHost)); p += NTV * 4;
        CK(cudaMemcpy(p, mixed, (size_t)NTV * NE * 4, cudaMemcpyDeviceToHost)); p += (size_t)NTV * NE;
        CK(cudaMemcpy(p, lo_f, NTV * 260 * 4, cudaMemcpyDeviceToHost)); p += NTV * 260;
        CK(cudaMemcpy(p, mq.q, (size_t)NTV * NE, cudaMemcpyDeviceToHost)); p += (size_t)NTV * NE / 4;
        CK(cudaMemcpy(p, mq.d, NTV * NE / 32 * 4, cudaMemcpyDeviceToHost)); p += NTV * NE / 32;
        CK(cudaMemcpy(p, mq.s, NTV * NE / 32 * 4, cudaMemcpyDeviceToHost));
    };
    auto clear = [&] {
        CK(cudaMemset(part, 0, n_part * 4)); CK(cudaMemset(rstd, 0, NTV * 4 * 4));
        CK(cudaMemset(mixed, 0, (size_t)NTV * NE * 4)); CK(cudaMemset(lo_f, 0, NTV * 260 * 4));
        CK(cudaMemset(mq.q, 0, (size_t)NTV * NE)); CK(cudaMemset(mq.d, 0, NTV * NE / 32 * 4));
        CK(cudaMemset(mq.s, 0, NTV * NE / 32 * 4));
    };
    auto stamps = [&](const char* name, int n, auto launch) {
        CK(cudaMemset(ts, 0, 32 * 8));
        launch();
        CK(cudaDeviceSynchronize());
        unsigned long long h[32];
        CK(cudaMemcpy(h, ts, sizeof h, cudaMemcpyDeviceToHost));
        for (int b = 0; b < 2; ++b) {
            printf("    %s %s block, cycles a stage:", name, b ? "last " : "first");
            for (int k = 1; k < n; ++k) printf(" %6lld", (long long)(h[16 * b + k] - h[16 * b + k - 1]));
            printf("  | total %lld\n", (long long)(h[16 * b + n - 1] - h[16 * b]));
        }
    };
    printf("hc kernels (us, hot), instrumented copies; stages: down = weight issue / gamma+pdl / sums of squares / "
           "quantize / tile wait / dot; up = weight issue / pdl / tail+partial loads / mix+quantize / tile wait / dot / "
           "final store\n");
    printf("  NT   down     up   up HO   (exactness HO vs not: values differ)\n");
    size_t bad_all = 0;
    for (int nt = 1; nt <= NTV; ++nt) {
        const double td = time_us(st, [&] { down(nt, nullptr); });
        const double tu = time_us(st, [&] { upk(nt, 0, nullptr); });
        const double th = time_us(st, [&] { upk(nt, 1, nullptr); });
        // exactness of HO
        std::vector<uint32_t> a(NTV * (NE + 260)), b(a.size());
        down(nt, nullptr); upk(nt, 0, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(a.data(), mixed, NTV * NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a.data() + NTV * NE, lo_f, NTV * 260 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(mixed, 0, NTV * NE * 4)); CK(cudaMemset(lo_f, 0, NTV * 260 * 4));
        upk(nt, 1, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(b.data(), mixed, NTV * NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + NTV * NE, lo_f, NTV * 260 * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
        bad_all += bad;
        printf("  %2d %6.2f %6.2f %7.2f   %zu\n", nt, td, tu, th, bad);
        if (nt == 1 || nt == 4 || nt == 8) {
            stamps("down ", 7, [&] { down(nt, ts); });
            stamps("up   ", 8, [&] { upk(nt, 0, ts); });
            stamps("up HO", 8, [&] { upk(nt, 1, ts); });
        }
    }
    printf("exactness: %zu values differ in all\n", bad_all);
    printf("batched reductions (b) vs the engine kernels: us hot, and words that differ over part, rstd, mixed, lo_final, "
           "mixed_q\n  NT   down  down b     up    up b   differ\n");
    size_t badb_all = 0;
    for (int nt = 1; nt <= NTV; ++nt) {
        const double td = time_us(st, [&] { down(nt, nullptr); });
        const double tdb = time_us(st, [&] { downb(nt, nullptr); });
        const double tu = time_us(st, [&] { upk(nt, 0, nullptr); });
        const double tub = time_us(st, [&] { upb(nt, nullptr); });
        std::vector<uint32_t> a, b;
        clear(); down(nt, nullptr); upk(nt, 0, nullptr); snap(a);
        clear(); downb(nt, nullptr); upb(nt, nullptr); snap(b);
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
        badb_all += bad;
        printf("  %2d %6.2f %7.2f %6.2f %7.2f   %zu\n", nt, td, tdb, tu, tub, bad);
        if (nt == 4 || nt == 8) {
            stamps("down b", 7, [&] { downb(nt, ts); });
            stamps("up b  ", 8, [&] { upb(nt, ts); });
        }
    }
    printf("exactness b: %zu words differ in all\n", badb_all);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return 0;
}
