// skbench: prototype of a sketched draft head. Today a draft row's head is k_gemvq_map<NE, T_Q6_K> over the 129438
// listed rows of the LM head (217 MB of Q6_K). The sketch: a 1-bit copy of those rows (sign bits + a scale a row,
// 33 MB) gives coarse logits for every row; rows whose coarse logit is within delta of the coarse maximum then get their
// exact logits (the same arithmetic as k_gemvq_map, so bit-identical), the rest keep the coarse value. Drafts only:
// verification never sees these logits. Times: best-of-3 graph replays; cold = cycling through weight copies.
// Build: nvcc -O3 -std=c++17 -I../../src -gencode arch=compute_120,code=sm_120 skbench.cu -o skbench.exe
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

template <class F>
static double time_us(cudaStream_t st, F&& f, int rep = 50) {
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

// ---- the sketch kernels (candidates for kernels_verify.cuh)
DEVI float key2f32(unsigned int u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
DEVI int spread4(unsigned int n) { return (int)((n * 0x00204081u) & 0x01010101u); }  // bits 0..3 -> bytes 0..3 (0 / 1)

// coarse logits: row r = 64 words of sign bits (bit k of word b: weight 32 b + k >= 0) and scale[r] (mean |w|);
// logit = scale * sum_b d_b (2 sum_{k: bit set} q_bk - sum_k q_bk). Lane l holds input blocks 2l, 2l + 1 in registers.
// mkey: atomicMax of the coarse maximum (order-preserving key; zero it first).
__global__ void __launch_bounds__(256) k_sketch_coarse(const uint2* bits, const float* scale, int rows, Q8 in, float* out,
                                                       unsigned int* mkey) {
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
        const uint2 b = bits[(size_t)r * 32 + lane];
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            a0 = __dp4a(spread4((b.x >> (4 * g)) & 15u), xw[g], a0);
            a1 = __dp4a(spread4((b.y >> (4 * g)) & 15u), xw[8 + g], a1);
        }
        float v = d0 * (float)(2 * a0 - s0) + d1 * (float)(2 * a1 - s1);
        v = warp_sum(v) * scale[r];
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

// logits[r] = the exact logit of LM-head row map[r] (computed as k_gemvq_map<K, T> does: bit-identical) for rows with
// coarse[r] >= max - delta (max from mkey; or >= thr if mkey is null), coarse[r] for the others.
template <int K, int T>
__global__ void __launch_bounds__(256) k_sketch_fix(const uint8_t* W, int row_bytes, const int* map, int rows, Q8 in,
                                                    const float* coarse, float* logits, const unsigned int* mkey,
                                                    float delta, float thr) {
    using S = GemvShape<K>;
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[S::NB], xs[S::NB];
    load_q8<K>(in, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float t = mkey ? key2f32(*mkey) - delta : thr;
    for (int base = (blockIdx.x * 8 + warp) * 32; base < rows; base += gridDim.x * 8 * 32) {
        const int r = base + lane;
        const float cv = r < rows ? coarse[r] : -INFINITY;
        unsigned int m = __ballot_sync(0xffffffffu, cv >= t);
        if (r < rows && !(cv >= t)) logits[r] = cv;
        while (m) {
            const int row = base + __ffs(m) - 1;
            m &= m - 1;
            const uint8_t* wrow = W + (size_t)map[row] * row_bytes;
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

// the sketch of rows map[0..rows): sign bits and mean |w|, from the dequantized source rows (unpack_item)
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

// Q6_K rows: ql[128] qh[64] scales[16] (int8) d (half)
static void fill_q6k(uint8_t* p, size_t rows, int K) {
    const int rb = K / 256 * 210;
    for (size_t r = 0; r < rows; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* q = p + r * rb + b * 210;
            for (int i = 0; i < 192; ++i) q[i] = (uint8_t)rnd();
            for (int i = 192; i < 208; ++i) q[i] = (uint8_t)((int)(rnd() % 64) - 32);
            uint16_t h = f2h(frand(0.0005f, 0.002f)); memcpy(q + 208, &h, 2);
        }
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    constexpr int VOC = 248320, DV = 129438, RB = NE / 256 * 210;
    std::vector<uint8_t> hw((size_t)VOC * RB);
    fill_q6k(hw.data(), VOC, NE);
    uint8_t* W = dnew<uint8_t>(hw.size());
    CK(cudaMemcpy(W, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    std::vector<int> hmap(DV);  // the shipped list's shape: a prefix, then scattered ids
    for (int i = 0; i < DV; ++i) hmap[i] = i < 98304 ? i : 98304 + (int)((long long)(i - 98304) * (VOC - 98305) / (DV - 98304));
    int* map = dnew<int>(DV);
    CK(cudaMemcpy(map, hmap.data(), DV * 4, cudaMemcpyHostToDevice));
    std::vector<int8_t> hq(NE);
    for (auto& v : hq) v = (int8_t)((int)(rnd() % 255) - 127);
    std::vector<float> hd(NE / 32), hs(NE / 32);
    for (int b = 0; b < NE / 32; ++b) {
        hd[b] = frand(0.001f, 0.02f);
        int sq = 0; for (int k = 0; k < 32; ++k) sq += hq[b * 32 + k];
        hs[b] = hd[b] * sq;
    }
    Q8 in{dnew<int8_t>(NE), dnew<float>(NE / 32), dnew<float>(NE / 32)};
    CK(cudaMemcpy(in.q, hq.data(), NE, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(in.d, hd.data(), NE / 32 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(in.s, hs.data(), NE / 32 * 4, cudaMemcpyHostToDevice));
    constexpr int NC = 4;  // sketch copies (cold)
    const size_t sk_w = (size_t)DV * (NE / 32);
    uint32_t* bits = dnew<uint32_t>(sk_w * NC);
    float* scale = dnew<float>((size_t)DV * NC);
    k_make_sketch<T_Q6_K><<<(DV + 7) / 8, 256>>>(W, RB, DV, NE, map, bits, scale);
    CK(cudaGetLastError());
    for (int c = 1; c < NC; ++c) {
        CK(cudaMemcpy(bits + c * sk_w, bits, sk_w * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(scale + (size_t)c * DV, scale, DV * 4, cudaMemcpyDeviceToDevice));
    }
    float* L0 = dnew<float>(DV);
    float* L1 = dnew<float>(DV);
    unsigned int* mkey = dnew<unsigned int>(1);
    printf("draft head of %d rows: Q6_K map %.1f MB, sketch %.1f MB\n", DV, (double)DV * RB / 1e6, (sk_w * 4 + DV * 4.0) / 1e6);
    const double tb = time_us(st, [&] {
        k_gemvq_map<NE, T_Q6_K><<<(DV + 15) / 16, 256, 0, st>>>(W, RB, map, DV, in, OutStore{L0, 1.f});
    }, 20);
    printf("  k_gemvq_map (today)        %8.2f us\n", tb);
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int gm : {2, 4, 8}) {
        int k = 0;
        const double hot = time_us(st, [&] {
            k_sketch_coarse<<<sms * gm, 256, 0, st>>>((const uint2*)bits, scale, DV, in, L1, mkey);
        });
        const double cold = time_us(st, [&] {
            const int c = k++ % NC;
            k_sketch_coarse<<<sms * gm, 256, 0, st>>>((const uint2*)(bits + c * sk_w), scale + (size_t)c * DV, DV, in, L1, mkey);
        }, 40);
        printf("  k_sketch_coarse grid %d x SMs: hot %8.2f us, cold %8.2f us\n", gm, hot, cold);
    }
    // exactness of the fixed rows: every row a candidate -> must equal k_gemvq_map bit for bit
    k_gemvq_map<NE, T_Q6_K><<<(DV + 15) / 16, 256, 0, st>>>(W, RB, map, DV, in, OutStore{L0, 1.f});
    CK(cudaMemsetAsync(mkey, 0, 4, st));
    k_sketch_coarse<<<sms * 4, 256, 0, st>>>((const uint2*)bits, scale, DV, in, L1, mkey);
    std::vector<float> c0(DV);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(c0.data(), L1, DV * 4, cudaMemcpyDeviceToHost));
    k_sketch_fix<NE, T_Q6_K><<<sms * 2, 256, 0, st>>>(W, RB, map, DV, in, L1, L1, nullptr, 0.f, -INFINITY);
    std::vector<uint32_t> r0(DV), r1(DV);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(r0.data(), L0, DV * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r1.data(), L1, DV * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (int i = 0; i < DV; ++i) bad += r0[i] != r1[i];
    printf("  fix with every row a candidate: %zu of %d rows differ from k_gemvq_map\n", bad, DV);
    // coarse vs exact on this synthetic data (random weights: only a smoke test of the sketch's arithmetic)
    {
        std::vector<float> e(DV); memcpy(e.data(), r0.data(), DV * 4);
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        for (int i = 0; i < DV; ++i) { sx += c0[i]; sy += e[i]; sxx += (double)c0[i] * c0[i]; syy += (double)e[i] * e[i]; sxy += (double)c0[i] * e[i]; }
        const double n = DV, cov = sxy / n - sx / n * sy / n;
        printf("  coarse vs exact correlation on random rows %.3f\n", cov / sqrt((sxx / n - sx * sx / n / n) * (syy / n - sy * sy / n / n)));
    }
    // fix cost by candidate count (thresholds from the sorted coarse values), cold (weights 417 MB)
    std::vector<float> srt = c0;
    std::sort(srt.begin(), srt.end(), std::greater<float>());
    for (int nc : {16, 64, 256, 1024, 4096, 16384}) {
        const float thr = srt[nc - 1];
        CK(cudaMemcpy(L1, c0.data(), DV * 4, cudaMemcpyHostToDevice));
        for (int gm : {1, 2}) {
            const double t = time_us(st, [&] {
                k_sketch_fix<NE, T_Q6_K><<<sms * gm, 256, 0, st>>>(W, RB, map, DV, in, L1, L0, nullptr, 0.f, thr);
            }, 40);
            printf("  k_sketch_fix %5d candidates, grid %d x SMs: %8.2f us\n", nc, gm, t);
        }
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return 0;
}
