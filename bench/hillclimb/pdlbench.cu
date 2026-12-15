// Kernel boundaries in a CUDA graph: a chain of streaming-read kernels shaped like a decode step's GEMVs (cold
// weights: every launch reads its own buffer, 1.5 GB in all, so nothing stays in the 48 MB L2), launched
//   0  plainly (stream order),
//   1  with programmatic dependent launch (PDL): each kernel waits (griddepcontrol.wait) before touching the previous
//      kernel's output; blocks trigger (griddepcontrol.launch_dependents) only by exiting,
//   2  PDL, each block triggers after its loads (before its reduction and store),
//   3  PDL, each block triggers at its start (before its wait: launches run ahead as far as SM slots allow),
//   4  as 2, and each block issues its first batch of weight loads before the wait (weights do not depend on the
//      previous kernel), so they overlap the previous kernel's tail,
//   5  as 3 with the early first batch (closest to modelator's GPDL, with register loads instead of an L2 prefetch),
//   6  each block triggers right after its wait, with the early first batch (look-ahead bounded to one kernel),
//   7-9 plain launches; each block, after issuing its own reads, prefetches into the L2 the first 8 / 16 / 32 KB of
//      the next kernel's block ranges (block b covers next blocks b, b + grid, ..): the tail prefetches the next
//      kernel's head, and no block of the next kernel sits on an SM early.
// Every kernel adds 1 to the previous kernel's value: the chain must end at an exact count (ordering check).
// Configurations: the step-like mix fully resident; low occupancy (48 KB shared memory a block, three waves); and
// every third kernel unable to load early (like routed experts, whose rows come from the router).
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 pdlbench.cu -o pdlbench.exe
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error %s at line %d: %s\n", cudaGetErrorString(e_), __LINE__, #x); \
            exit(1);                                                                                 \
        }                                                                                            \
    } while (0)

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }

// each block reads `per_block` int4s of buf (coalesced, 8 loads in flight a thread) and writes in + 1 (and a sum of
// what it read, so the loads stay). pre = 0: this kernel cannot load early (its rows would depend on the previous
// kernel). smem: dynamic shared memory touched once (to lower the occupancy).
struct Next { const char* p; size_t per_block_bytes; int blocks; int pre_bytes; };
__global__ void __launch_bounds__(256) k_stream(const int4* __restrict__ buf, size_t per_block, const float* in,
                                                float* out, int* sink, int mode, int pre, Next nx) {
    extern __shared__ int dyn[];
    if (mode == 3 || mode == 5) pdl_trigger();
    const int4* p = buf + (size_t)blockIdx.x * per_block;
    int acc = 0;
    size_t i0 = threadIdx.x;
    if (mode >= 4 && pre) {  // first batch before the wait
        int4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = i0 + k * 256 < per_block ? __ldcs(p + i0 + k * 256) : make_int4(0, 0, 0, 0);
        pdl_wait();
        if (mode == 6) pdl_trigger();
#pragma unroll
        for (int k = 0; k < 8; ++k) acc += v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
        i0 += 256 * 8;
    } else {
        pdl_wait();
        if (mode == 6) pdl_trigger();
    }
    const float x0 = in[blockIdx.x & 63];
    dyn[threadIdx.x] = acc;
    for (size_t i = i0; i < per_block; i += 256 * 8) {
        int4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = i + k * 256 < per_block ? __ldcs(p + i + k * 256) : make_int4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc += v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
    }
    if (mode >= 7 && nx.p) {  // tail prefetch of the next kernel's block heads
        for (int j = blockIdx.x; j < nx.blocks; j += gridDim.x) {
            const char* base = nx.p + (size_t)j * nx.per_block_bytes;
            const int lim = (int)min((size_t)nx.pre_bytes, nx.per_block_bytes);
            for (int off = threadIdx.x * 128; off < lim; off += 256 * 128)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(base + off));
        }
    }
    if (mode == 2 || mode == 4) pdl_trigger();
    __shared__ int red[8];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc + dyn[threadIdx.x] * 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int w = 0; w < 8; ++w) t += red[w];
        if (blockIdx.x < 64) out[blockIdx.x] = x0 + 1.f;
        sink[blockIdx.x & 1023] = t;
    }
}

struct L { size_t off, per_block; int blocks; int pre; };

static void run(const char* what, const std::vector<L>& ls, int4* big, int smem, cudaStream_t st, size_t bytes) {
    const int N = (int)ls.size();
    float *io0, *io1;
    int* sink;
    CK(cudaMalloc(&io0, 64 * 4));
    CK(cudaMalloc(&io1, 64 * 4));
    CK(cudaMalloc(&sink, 1024 * 4));
    CK(cudaFuncSetAttribute(k_stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    printf("-- %s\n", what);
    for (int mode = 0; mode < 10; ++mode) {
        CK(cudaMemset(io0, 0, 64 * 4));
        CK(cudaMemset(io1, 0, 64 * 4));
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        for (int i = 0; i < N; ++i) {
            const L& l = ls[i];
            const float* in = (i & 1) ? io1 : io0;
            float* out = (i & 1) ? io0 : io1;
            cudaLaunchConfig_t c = {};
            c.gridDim = dim3(l.blocks);
            c.blockDim = dim3(256);
            c.dynamicSmemBytes = smem;
            c.stream = st;
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[0].val.programmaticStreamSerializationAllowed = mode > 0 && mode < 7 && i > 0;
            c.attrs = at;
            c.numAttrs = 1;
            Next nx = {nullptr, 0, 0, 0};
            if (mode >= 7 && i + 1 < N) {
                const L& m = ls[i + 1];
                nx = {(const char*)(big + m.off), m.per_block * 16, m.blocks, 8192 << (mode - 7)};
            }
            CK(cudaLaunchKernelEx(&c, k_stream, (const int4*)(big + l.off), l.per_block, in, out, sink, mode, l.pre, nx));
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        float best = 1e9f;
        const int reps = 20;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(a, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            best = ms < best ? ms : best;
        }
        float h0[64], h1[64];
        CK(cudaMemcpy(h0, io0, 64 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1, io1, 64 * 4, cudaMemcpyDeviceToHost));
        const float want0 = (float)((reps + 1) * N), want1 = want0 - 1.f;
        int bad = 0;
        for (int k = 0; k < 64; ++k) bad += (h0[k] != want0) + (h1[k] != want1);
        const char* nm[] = {"plain launches", "PDL, trigger at exit", "PDL, trigger after loads", "PDL, trigger at start",
                            "PDL, late trigger + early loads", "PDL, start trigger + early loads",
                            "PDL, trigger after wait + early loads", "plain, tail prefetch 8 KB a next block",
                            "plain, tail prefetch 16 KB a next block", "plain, tail prefetch 32 KB a next block"};
        printf("mode %d %-38s %8.1f us a step  %.2f us a kernel  %4.0f GB/s  %s\n", mode, nm[mode], best * 1e3,
               best * 1e3 / N, bytes / (best * 1e6), bad ? "ORDER BROKEN" : "order ok");
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaFree(io0));
    CK(cudaFree(io1));
    CK(cudaFree(sink));
}

// Persistent: one cooperative kernel runs every kernel of the chain as a phase (virtual blocks vb = blockIdx.x,
// blockIdx.x + grid, ..), with a grid barrier between phases. early: before the barrier each block loads its first
// virtual block's first batch of the next phase (the weights do not depend on the barrier), as the PDL early loads
// do, without any block of a later kernel occupying an SM.
struct Ph { const int4* p; size_t per_block; int blocks; int pre; };
__device__ unsigned int g_bar_cnt = 0, g_bar_gen = 0;
__device__ __forceinline__ unsigned int ld_acq(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void grid_bar(unsigned int& gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_bar_cnt, 1u) == gridDim.x - 1) {
            g_bar_cnt = 0;
            __threadfence();
            atomicAdd(&g_bar_gen, 1u);
        } else {
            while (ld_acq(&g_bar_gen) == gen) {}
        }
        ++gen;
    }
    __syncthreads();
}
__global__ void __launch_bounds__(256) k_persist(const Ph* ph, int n, float* io0, float* io1, int* sink, int early) {
    extern __shared__ int dyn[];
    __shared__ int red[8];
    unsigned int gen = 0;
    if (threadIdx.x == 0) gen = ld_acq(&g_bar_gen);
    int4 nv[8];
    bool have = false;
    for (int i = 0; i < n; ++i) {
        const Ph P = ph[i];
        const float* in = (i & 1) ? io1 : io0;
        float* out = (i & 1) ? io0 : io1;
        for (int vb = blockIdx.x; vb < P.blocks; vb += gridDim.x) {
            const int4* p = P.p + (size_t)vb * P.per_block;
            int acc = 0;
            size_t i0 = threadIdx.x;
            if (have && vb == (int)blockIdx.x) {
#pragma unroll
                for (int k = 0; k < 8; ++k) acc += nv[k].x ^ nv[k].y ^ nv[k].z ^ nv[k].w;
                i0 += 256 * 8;
            }
            const float x0 = __ldcg(in + (vb & 63));
            dyn[threadIdx.x] = acc;
            for (size_t j = i0; j < P.per_block; j += 256 * 8) {
                int4 v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = j + k * 256 < P.per_block ? __ldcs(p + j + k * 256) : make_int4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc += v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc + dyn[threadIdx.x] * 0;
            __syncthreads();
            if (threadIdx.x == 0) {
                int t = 0;
                for (int w = 0; w < 8; ++w) t += red[w];
                if (vb < 64) __stcg(out + vb, x0 + 1.f);
                sink[vb & 1023] = t;
            }
            __syncthreads();
        }
        have = false;
        if (early && i + 1 < n) {
            const Ph Q = ph[i + 1];
            if (Q.pre && (int)blockIdx.x < Q.blocks) {
                const int4* q = Q.p + (size_t)blockIdx.x * Q.per_block;
#pragma unroll
                for (int k = 0; k < 8; ++k) nv[k] = threadIdx.x + k * 256 < Q.per_block ? __ldcs(q + threadIdx.x + k * 256) : make_int4(0, 0, 0, 0);
                have = true;
            }
        }
        grid_bar(gen);
    }
}

static void run_persist(const std::vector<L>& ls, int4* big, int smem, cudaStream_t st, size_t bytes, int nsm) {
    const int N = (int)ls.size();
    std::vector<Ph> hp(N);
    for (int i = 0; i < N; ++i) hp[i] = {big + ls[i].off, ls[i].per_block, ls[i].blocks, ls[i].pre};
    Ph* dp;
    float *io0, *io1;
    int* sink;
    CK(cudaMalloc(&dp, N * sizeof(Ph)));
    CK(cudaMemcpy(dp, hp.data(), N * sizeof(Ph), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&io0, 64 * 4));
    CK(cudaMalloc(&io1, 64 * 4));
    CK(cudaMalloc(&sink, 1024 * 4));
    CK(cudaFuncSetAttribute(k_persist, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    int occ = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_persist, 256, smem));
    for (int per_sm = 1; per_sm <= 4; per_sm *= 2) {
        if (per_sm > occ) break;
        for (int early = 0; early < 2; ++early) {
            CK(cudaMemset(io0, 0, 64 * 4));
            CK(cudaMemset(io1, 0, 64 * 4));
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            cudaLaunchConfig_t c = {};
            c.gridDim = dim3(nsm * per_sm);
            c.blockDim = dim3(256);
            c.dynamicSmemBytes = smem;
            c.stream = st;
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeCooperative;
            at[0].val.cooperative = 1;
            c.attrs = at;
            c.numAttrs = 1;
            CK(cudaLaunchKernelEx(&c, k_persist, (const Ph*)dp, N, io0, io1, sink, early));
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            float best = 1e9f;
            const int reps = 20;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(a, st));
                CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(b, st));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                best = ms < best ? ms : best;
            }
            float h0[64], h1[64];
            CK(cudaMemcpy(h0, io0, 64 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1, io1, 64 * 4, cudaMemcpyDeviceToHost));
            const float want0 = (float)((reps + 1) * N), want1 = want0 - 1.f;
            int bad = 0;
            for (int k = 0; k < 64; ++k) bad += (h0[k] != want0) + (h1[k] != want1);
            printf("persistent, %d blocks an SM, %-16s %8.1f us a step  %.2f us a phase  %4.0f GB/s  %s\n", per_sm,
                   early ? "early loads" : "no early loads", best * 1e3, best * 1e3 / N, bytes / (best * 1e6),
                   bad ? "ORDER BROKEN" : "order ok");
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
        }
    }
    CK(cudaFree(dp));
    CK(cudaFree(io0));
    CK(cudaFree(io1));
    CK(cudaFree(sink));
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    // a step-like mix (MB): gdn_in 17.4, small 2.1 (router-like), ssm_out 8.9, mixing 2.3 + 1.7, experts 11.1 + 5.8
    const double mb[] = {17.4, 2.1, 8.9, 2.3, 1.7, 11.1, 5.8, 0.5};
    const int nmb = sizeof(mb) / sizeof(mb[0]);
    const size_t total = (size_t)1536 << 20;
    int4* big;
    CK(cudaMalloc(&big, total));
    CK(cudaMemset(big, 1, total));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int N = 400;  // kernels a graph
    {
        int* sink;
        float* f;
        CK(cudaMalloc(&sink, 1024 * 4));
        CK(cudaMalloc(&f, 64 * 4));
        CK(cudaMemset(f, 0, 64 * 4));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        const int blocks = pr.multiProcessorCount * 8;
        const size_t pb = total / 16 / blocks;
        const Next nn = {nullptr, 0, 0, 0};
        k_stream<<<blocks, 256, 1024, st>>>(big, pb, f, f, sink, 0, 1, nn);
        CK(cudaEventRecord(a, st));
        for (int r = 0; r < 5; ++r) k_stream<<<blocks, 256, 1024, st>>>(big, pb, f, f, sink, 0, 1, nn);
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        printf("%s: streaming read %.0f GB/s; chains of %d kernels\n", pr.name, 5.0 * pb * blocks * 16 / (ms * 1e6), N);
    }
    for (int cfgi = 0; cfgi < 3; ++cfgi) {
        // 0: resident (140-280 blocks, no extra shared memory); 1: low occupancy (48 KB a block: 2 blocks an SM,
        // 3 waves of them); 2: as 0 with every third kernel unable to load early
        std::vector<L> ls;
        size_t off = 0, bytes = 0;
        const int smem = cfgi == 1 ? 48 * 1024 : 1024;  // the kernel touches 1 KB of it
        for (int i = 0; i < N; ++i) {
            const size_t b = (size_t)(mb[i % nmb] * 1e6) / 16 * 16;
            int blocks = b >= 4000000 ? 2 * pr.multiProcessorCount * 2 : pr.multiProcessorCount * 2;
            if (cfgi == 1) blocks = 3 * 2 * pr.multiProcessorCount;
            const size_t pb = (b / 16 + blocks - 1) / blocks;
            if ((off + pb * blocks) * 16 > total) off = 0;
            ls.push_back({off, pb, blocks, cfgi == 2 ? (i % 3 != 2) : 1});
            off += pb * blocks;
            bytes += pb * blocks * 16;
        }
        const char* what[] = {"resident (140-280 blocks)", "low occupancy (48 KB smem a block, 3 waves)",
                              "resident, every third kernel without early loads"};
        char buf[200];
        snprintf(buf, sizeof buf, "%s, %.1f MB a step", what[cfgi], bytes / 1e6);
        run(buf, ls, big, smem, st, bytes);
        run_persist(ls, big, smem, st, bytes, pr.multiProcessorCount);
    }
    return 0;
}
