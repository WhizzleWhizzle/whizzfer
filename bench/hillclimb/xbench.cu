// Cross-GPU round trip through mapped pinned host memory (modelator's exchange path): a kernel on GPU 0 and one on
// GPU 1 ping-pong N times. Reports the round-trip time for several payload sizes (bytes sent to GPU 1 / returned).
// Build: nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 xbench.cu -o xbench.exe
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error %s at line %d: %s\n", cudaGetErrorString(e_), __LINE__, #x); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)

__device__ __forceinline__ unsigned ld_acq(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

struct alignas(128) Slot {
    unsigned flag_in;
    unsigned pad0[31];
    unsigned flag_out;
    unsigned pad1[31];
    int4 data_in[1024];   // up to 16 KB each way
    int4 data_out[1024];
};

// GPU 0: send (payload words), wait for the reply, read it
__global__ void ping(Slot* s, int n, int win, int wout, int sleep_ns, int* sink) {
    int acc = 0;
    for (int i = 1; i <= n; ++i) {
        for (int k = threadIdx.x; k < win; k += blockDim.x) s->data_in[k] = make_int4(i, k, 0, 0);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            st_rel(&s->flag_in, i);
            while (ld_acq(&s->flag_out) != (unsigned)i) if (sleep_ns) __nanosleep(sleep_ns);
        }
        __syncthreads();
        for (int k = threadIdx.x; k < wout; k += blockDim.x) acc += __ldcv(&s->data_out[k].x);
    }
    if (acc == 0x7fffffff) *sink = acc;
}
// GPU 1: wait, read the payload, reply
__global__ void pong(Slot* s, int n, int win, int wout, int sleep_ns, int* sink) {
    int acc = 0;
    for (int i = 1; i <= n; ++i) {
        if (threadIdx.x == 0) while (ld_acq(&s->flag_in) != (unsigned)i) if (sleep_ns) __nanosleep(sleep_ns);
        __syncthreads();
        for (int k = threadIdx.x; k < win; k += blockDim.x) acc += __ldcv(&s->data_in[k].x);
        for (int k = threadIdx.x; k < wout; k += blockDim.x) s->data_out[k] = make_int4(i, k, acc, 0);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) st_rel(&s->flag_out, i);
    }
    if (acc == 0x7fffffff) *sink = acc;
}

int main(int argc, char** argv) {
    const int d0 = argc > 1 ? atoi(argv[1]) : 0, d1 = argc > 2 ? atoi(argv[2]) : 1;
    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, d0, d1));
    CK(cudaDeviceCanAccessPeer(&can10, d1, d0));
    printf("peer access %d->%d: %d, %d->%d: %d\n", d0, d1, can01, d1, d0, can10);
    Slot* s;
    CK(cudaHostAlloc(&s, sizeof(Slot), cudaHostAllocMapped | cudaHostAllocPortable));
    int *k0, *k1;
    cudaStream_t s0, s1;
    CK(cudaSetDevice(d1)); CK(cudaMalloc(&k1, 4)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaSetDevice(d0)); CK(cudaMalloc(&k0, 4)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    struct Case { int in_bytes, out_bytes, sleep; } cases[] = {
        {0, 0, 0}, {0, 0, 64}, {2560, 8192, 0}, {2560, 8192, 64}, {10240, 32768 - 16, 0}};
    for (const Case& c : cases) {
        const int win = c.in_bytes / 16, wout = c.out_bytes / 16;
        for (int rep = 0; rep < 2; ++rep) {
            const int n = 20000;
            s->flag_in = 0; s->flag_out = 0;
            CK(cudaSetDevice(d1));
            pong<<<1, 256, 0, s1>>>(s, n, win, wout, c.sleep, k1);
            CK(cudaSetDevice(d0));
            auto t0 = std::chrono::steady_clock::now();
            ping<<<1, 256, 0, s0>>>(s, n, win, wout, c.sleep, k0);
            CK(cudaStreamSynchronize(s0));
            auto t1 = std::chrono::steady_clock::now();
            CK(cudaSetDevice(d1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(d0));
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
            if (rep) printf("round trip, %5d B out / %5d B back, spin sleep %2d ns: %6.2f us\n", c.in_bytes, c.out_bytes,
                            c.sleep, us);
        }
    }
    // the same with the roles swapped (GPU 1 initiates)
    {
        const int n = 20000;
        s->flag_in = 0; s->flag_out = 0;
        CK(cudaSetDevice(d0));
        pong<<<1, 256, 0, s0>>>(s, n, 160, 512, 0, k0);
        CK(cudaSetDevice(d1));
        auto t0 = std::chrono::steady_clock::now();
        ping<<<1, 256, 0, s1>>>(s, n, 160, 512, 0, k1);
        CK(cudaStreamSynchronize(s1));
        auto t1 = std::chrono::steady_clock::now();
        CK(cudaSetDevice(d0)); CK(cudaStreamSynchronize(s0));
        printf("round trip initiated by GPU %d, 2560 B / 8192 B: %6.2f us\n", d1,
               std::chrono::duration<double, std::micro>(t1 - t0).count() / n);
    }
    return 0;
}
