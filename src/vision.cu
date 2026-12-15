// Qwen4 vision encoder (llama.cpp mmproj GGUF, projector "qwen3vl_merger"), the same computation as transformers'
// Qwen3-VL vision tower (and llama.cpp's mtmd qwen3vl graph):
//   patches of 16 x 16 pixels (the image counted twice in time, so the two temporal kernels add up), + bias,
//   + the 48 x 48 learned position grid resized bilinearly (align corners) to the patch grid,
//   27 pre-norm blocks (LayerNorm, attention with 16 heads of 72 and 2D rope, LayerNorm, MLP 4304 with tanh GELU),
//   then the merger: LayerNorm, 2 x 2 neighbouring patches concatenated (4608), linear, GELU (erf), linear -> 2048.
// Patches are kept in merge order (each 2 x 2 group contiguous, groups row-major), so the merger is a reshape.
// Matrix products run on tensor cores with FP16 inputs and FP32 accumulation: the BF16 weights convert to FP16 without
// loss (apart from values under 2^-14, which keep fewer bits), and FP16 activations carry 3 more bits than BF16 ones
// (BF16 activations: 1% relative error at the output against an FP32 reference; FP16: see ref_impl/vision_ref.py).
// The residual stream, norms, rope and attention are FP32.
#include "vision.h"
#include "gguf.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using h16 = __half;

#define VCK(x)                                                                                                  \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess)                                                                                  \
            throw std::runtime_error(std::string("vision: CUDA error ") + cudaGetErrorString(e_) + " at " +     \
                                     __FILE__ + ":" + std::to_string(__LINE__));                                \
    } while (0)

namespace {

constexpr int VE = 1152, VH = 16, VD = 72, VFF = 4304, VPATCH = 16, VMERGE = 2, VGRID = 48, VPIX = 3 * VPATCH * VPATCH;

// ------------------------------------------------------------------------------------------------- kernels
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }

// patch t (merge order) -> its row and column in the patch grid (gw patches per row)
__device__ __forceinline__ void merge_rc(int t, int gw, int& r, int& c) {
    const int b = t >> 2, q = t & 3, gw2 = gw >> 1;
    r = (b / gw2) * 2 + (q >> 1);
    c = (b % gw2) * 2 + (q & 1);
}

// x[t] = Wp . pixels(t) + bias + position embedding. grid N, block 256. wt: [768][1152] (both temporal kernels added)
__global__ void __launch_bounds__(256) k_patch_embed(const uint8_t* rgb, int W, int gh, int gw, const float* wt,
                                                     const float* bias, const float* pos_grid, float* x) {
    __shared__ float px[VPIX];
    const int t = blockIdx.x;
    int r, c;
    merge_rc(t, gw, r, c);
    for (int e = threadIdx.x; e < VPIX; e += blockDim.x) {
        const int ch = e / (VPATCH * VPATCH), kh = (e / VPATCH) % VPATCH, kw = e % VPATCH;
        const int y = r * VPATCH + kh, xx = c * VPATCH + kw;
        // rescale 1/255, then normalize with mean 0.5 and std 0.5
        px[e] = ((float)rgb[((size_t)y * W + xx) * 3 + ch] * (1.f / 255.f) - 0.5f) / 0.5f;
    }
    __syncthreads();
    // bilinear weights on the 48 x 48 grid, align corners (torch.linspace(0, 47, n))
    const float fy = gh > 1 ? (float)r * (float)(VGRID - 1) / (float)(gh - 1) : 0.f;
    const float fx = gw > 1 ? (float)c * (float)(VGRID - 1) / (float)(gw - 1) : 0.f;
    const int y0 = (int)fy, x0 = (int)fx;
    const int y1 = min(y0 + 1, VGRID - 1), x1 = min(x0 + 1, VGRID - 1);
    const float dy = fy - (float)y0, dx = fx - (float)x0;
    const float w00 = (1.f - dy) * (1.f - dx), w01 = (1.f - dy) * dx, w10 = dy * (1.f - dx), w11 = dy * dx;
    const float* p00 = pos_grid + (size_t)(y0 * VGRID + x0) * VE;
    const float* p01 = pos_grid + (size_t)(y0 * VGRID + x1) * VE;
    const float* p10 = pos_grid + (size_t)(y1 * VGRID + x0) * VE;
    const float* p11 = pos_grid + (size_t)(y1 * VGRID + x1) * VE;
    for (int o = threadIdx.x; o < VE; o += blockDim.x) {
        float acc = 0.f;
        for (int e = 0; e < VPIX; ++e) acc = fmaf(wt[(size_t)e * VE + o], px[e], acc);
        acc += bias[o];
        acc += w00 * p00[o] + w01 * p01[o] + w10 * p10[o] + w11 * p11[o];
        x[(size_t)t * VE + o] = acc;
    }
}

// LayerNorm of N rows of 1152 -> fp16. grid N, block 128 (9 values a thread)
__global__ void __launch_bounds__(128) k_layernorm(const float* x, const float* w, const float* b, float eps, h16* y) {
    const float* xr = x + (size_t)blockIdx.x * VE;
    float v[VE / 128];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < VE / 128; ++i) { v[i] = xr[threadIdx.x + i * 128]; s += v[i]; }
    __shared__ float red[4];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    const float mean = (red[0] + red[1] + red[2] + red[3]) / (float)VE;
    __syncthreads();
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < VE / 128; ++i) { const float d = v[i] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = q;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)VE + eps);
    h16* yr = y + (size_t)blockIdx.x * VE;
#pragma unroll
    for (int i = 0; i < VE / 128; ++i) {
        const int k = threadIdx.x + i * 128;
        yr[k] = __float2half_rn((v[i] - mean) * rstd * w[k] + b[k]);
    }
}

// C[n][m] = A[n][:] . W[m][:] + bias[m], A: N x K fp16 (row stride K), W: M x K fp16; K a multiple of 8.
// Block tile 128 x 128, K step 32, 8 warps of 64 x 32, wmma 16 x 16 x 16 (fp16 in, fp32 accumulate).
enum { EPI_F32 = 0, EPI_ADD = 1, EPI_GELU_TANH = 2, EPI_GELU_ERF = 3 };
constexpr int GT = 128, GK = 32, GLD = GK + 8;

template <int EPI>
__global__ void __launch_bounds__(256) k_vgemm(const h16* __restrict__ A, const h16* __restrict__ Wt,
                                               const float* __restrict__ bias, int N, int M, int K, void* out, int ldo) {
    using namespace nvcuda;
    __shared__ __align__(32) h16 sA[2][GT * GLD];
    __shared__ __align__(32) h16 sW[2][GT * GLD];
    const int n0 = blockIdx.y * GT, m0 = blockIdx.x * GT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wn = warp >> 2, wm = warp & 3;  // warp rows wn*64.., cols wm*32..

    // each thread loads 2 chunks of 8 fp16 of A and of W per K step: chunk id = tid + i * 256 (512 = 128 rows x 4)
    uint4 ra[2], rw[2];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int k = k0 + ch * 8;
            const int n = n0 + row, m = m0 + row;
            ra[i] = (n < N && k < K) ? *(const uint4*)(A + (size_t)n * K + k) : make_uint4(0, 0, 0, 0);
            rw[i] = (m < M && k < K) ? *(const uint4*)(Wt + (size_t)m * K + k) : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            *(uint4*)(&sA[buf][row * GLD + ch * 8]) = ra[i];
            *(uint4*)(&sW[buf][row * GLD + ch * 8]) = rw[i];
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    const int nk = (K + GK - 1) / GK;
    gload(0);
    sstore(0);
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < nk) gload((kt + 1) * GK);
#pragma unroll
        for (int kk = 0; kk < GK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, h16, wmma::row_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, h16, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(fa[i], &sA[cur][(wn * 64 + i * 16) * GLD + kk], GLD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sW[cur][(wm * 32 + j * 16) * GLD + kk], GLD);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) sstore(cur ^ 1);
        __syncthreads();
    }

    // epilogue through a 16 x 16 fp32 scratch per warp (in sA, free now)
    float* scr = (float*)&sA[0][0] + warp * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(scr, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = lane * 8 + q, r = e >> 4, c = e & 15;
                const int n = n0 + wn * 64 + i * 16 + r, m = m0 + wm * 32 + j * 16 + c;
                if (n < N && m < M) {
                    const float v = scr[e] + bias[m];
                    const size_t o = (size_t)n * ldo + m;
                    if (EPI == EPI_F32) ((float*)out)[o] = v;
                    else if (EPI == EPI_ADD) ((float*)out)[o] += v;
                    else if (EPI == EPI_GELU_TANH) ((h16*)out)[o] = __float2half_rn(gelu_tanh(v));
                    else ((h16*)out)[o] = __float2half_rn(gelu_erf(v));
                }
            }
            __syncwarp();
        }
}

// 2D rope on q and k (in place in qkv [N][3456]): head dims j < 36 rotate with dim j + 36; the angle is
// row * f(j) for j < 18 and col * f(j - 18) after, f(k) = 10000^(-2k / 36). grid (N, 2), block (36, 16 heads)
__global__ void k_vrope(float* qkv, int gw) {
    const int t = blockIdx.x, which = blockIdx.y, j = threadIdx.x, h = threadIdx.y;
    int r, c;
    merge_rc(t, gw, r, c);
    const int k = j < 18 ? j : j - 18;
    const float ang = (float)(j < 18 ? r : c) * powf(10000.f, -2.f * (float)k / 36.f);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float* v = qkv + (size_t)t * 3 * VE + which * VE + h * VD;
    const float x0 = v[j], x1 = v[j + 36];
    v[j] = x0 * cs - x1 * sn;
    v[j + 36] = x1 * cs + x0 * sn;
}

// full (non-causal) attention over the N patches, one query per thread, keys in tiles of 32 through shared memory,
// online softmax. grid (ceil(N / 64), 16 heads), block 64. out: fp16 [N][1152]
constexpr int AQ = 64, AK = 32;
__global__ void __launch_bounds__(AQ) k_vattn(const float* __restrict__ qkv, int N, h16* out) {
    __shared__ float sk[AK][VD], sv[AK][VD];
    const int h = blockIdx.y, qi = blockIdx.x * AQ + threadIdx.x;
    const bool live = qi < N;
    const float scale = rsqrtf((float)VD);
    float q[VD], o[VD];
    const float* qr = qkv + (size_t)(live ? qi : 0) * 3 * VE + h * VD;
#pragma unroll
    for (int d = 0; d < VD; ++d) { q[d] = qr[d] * scale; o[d] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int k0 = 0; k0 < N; k0 += AK) {
        __syncthreads();
        for (int e = threadIdx.x; e < AK * VD; e += AQ) {
            const int kk = e / VD, d = e % VD, key = k0 + kk;
            const float* kr = qkv + (size_t)(key < N ? key : 0) * 3 * VE + h * VD;
            sk[kk][d] = key < N ? kr[VE + d] : 0.f;
            sv[kk][d] = key < N ? kr[2 * VE + d] : 0.f;
        }
        __syncthreads();
        float s[AK];
        float mt = -INFINITY;
#pragma unroll
        for (int kk = 0; kk < AK; ++kk) {
            float a = 0.f;
#pragma unroll
            for (int d = 0; d < VD; ++d) a = fmaf(q[d], sk[kk][d], a);
            s[kk] = k0 + kk < N ? a : -INFINITY;
            mt = fmaxf(mt, s[kk]);
        }
        const float mn = fmaxf(m, mt);
        const float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int d = 0; d < VD; ++d) o[d] *= corr;
#pragma unroll
        for (int kk = 0; kk < AK; ++kk) {
            const float p = __expf(s[kk] - mn);
            l += p;
#pragma unroll
            for (int d = 0; d < VD; ++d) o[d] = fmaf(p, sv[kk][d], o[d]);
        }
        m = mn;
    }
    if (!live) return;
    const float inv = 1.f / l;
    h16* orow = out + (size_t)qi * VE + h * VD;
#pragma unroll
    for (int d = 0; d < VD; ++d) orow[d] = __float2half_rn(o[d] * inv);
}

// ------------------------------------------------------------------------------------------------- host helpers
float bf16_to_f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
float half_to_f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {  // subnormal
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400));
            u = s | ((uint32_t)(127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
std::vector<float> to_f32(const GgufTensor& t) {
    const size_t n = (size_t)(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
    std::vector<float> v(n);
    if (t.type == T_F32) memcpy(v.data(), t.data, n * 4);
    else if (t.type == T_BF16) for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f(((const uint16_t*)t.data)[i]);
    else if (t.type == T_F16) for (size_t i = 0; i < n; ++i) v[i] = half_to_f(((const uint16_t*)t.data)[i]);
    else throw std::runtime_error("vision: tensor " + t.name + " has type " + type_name(t.type) + " (F32, F16 or BF16 expected)");
    return v;
}
std::vector<uint16_t> to_f16(const GgufTensor& t) {
    const size_t n = (size_t)(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
    std::vector<uint16_t> v(n);
    if (t.type == T_F16) { memcpy(v.data(), t.data, n * 2); return v; }
    const std::vector<float> f = to_f32(t);
    for (size_t i = 0; i < n; ++i) {
        if (!(std::fabs(f[i]) <= 65504.f)) throw std::runtime_error("vision: tensor " + t.name + " has values outside the FP16 range");
        const __half_raw r = __float2half_rn(f[i]);
        v[i] = r.x;
    }
    return v;
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

}  // namespace

// ------------------------------------------------------------------------------------------------- the encoder
// The weights are in two parts: the small ones (norms, biases, the patch kernel and the position grid, ~16 MB) live on
// the GPU; the matrices come in 28 units (one per layer, then the merger's two) that either live on the GPU too
// (resident, when it has room) or stay in pinned host memory and are copied to one of two staging buffers while the
// previous unit computes (streamed: ~120 MB of GPU memory instead of 0.9 GB, about 0.9 GB over PCIe per image).
struct VisionEncoder::Impl {
    int dev = -1;
    bool verbose = true;
    float eps = 1e-6f;
    int n_layer = 27;
    int out_dim = 2048;
    bool streamed = false;
    char* dsmall = nullptr;                  // small weights (device)
    char* hunits = nullptr;                  // matrices (pinned host), unit u at unit_off[u]
    char* dunits = nullptr;                  // resident: the matrices on the device, same layout
    char* stage[2] = {nullptr, nullptr};     // streamed: staging buffers of max unit size
    std::vector<size_t> unit_off, unit_size;
    size_t units_total = 0, unit_max = 0;
    // offsets of a layer unit's matrices (the same in every layer unit) and of the merger unit's
    size_t o_qkv = 0, o_out = 0, o_up = 0, o_down = 0, o_mm0 = 0, o_mm2 = 0;
    struct Lw { const float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *qkv_b, *out_b, *up_b, *down_b; };
    std::vector<Lw> L;
    const float *patch_wt = nullptr, *patch_b = nullptr, *pos_grid = nullptr, *post_w = nullptr, *post_b = nullptr;
    const float *mm0_b = nullptr, *mm2_b = nullptr;
    cudaStream_t st = nullptr, cs = nullptr;  // compute, copy
    cudaEvent_t ev_in[2] = {nullptr, nullptr}, ev_free[2] = {nullptr, nullptr};
    char* work = nullptr;
    size_t work_cap = 0;

    template <int EPI>
    void gemm(const h16* A, const h16* W, const float* b, int N, int M, int K, void* out) {
        const dim3 grid((M + GT - 1) / GT, (N + GT - 1) / GT);
        k_vgemm<EPI><<<grid, 256, 0, st>>>(A, W, b, N, M, K, out, M);
        VCK(cudaGetLastError());
    }
};

VisionEncoder::VisionEncoder(const std::string& path, const std::vector<int>& devs, int reserve_mb, bool verbose)
    : p_(new Impl) {
    auto& p = *p_;
    p.verbose = verbose;
    GgufFile f(path);
    if (!f.has_kv("clip.projector_type") || f.kv("clip.projector_type").s != "qwen3vl_merger")
        throw std::runtime_error("vision: " + path + " is not a Qwen3-VL style mmproj (clip.projector_type " +
                                 (f.has_kv("clip.projector_type") ? f.kv("clip.projector_type").s : "missing") + ")");
    auto need_i = [&](const char* k, int64_t v) {
        if (!f.has_kv(k) || f.kv_int(k) != v)
            throw std::runtime_error(std::string("vision: unsupported ") + k + " (expected " + std::to_string(v) + ")");
    };
    need_i("clip.vision.embedding_length", VE);
    need_i("clip.vision.attention.head_count", VH);
    need_i("clip.vision.feed_forward_length", VFF);
    need_i("clip.vision.patch_size", VPATCH);
    need_i("clip.vision.spatial_merge_size", VMERGE);
    p.n_layer = (int)f.kv_int("clip.vision.block_count");
    if (f.has_kv("clip.vision.attention.layer_norm_epsilon")) p.eps = (float)f.kv_float("clip.vision.attention.layer_norm_epsilon");
    if (f.has_kv("clip.vision.is_deepstack_layers"))
        for (int64_t b : f.kv("clip.vision.is_deepstack_layers").ai)
            if (b) throw std::runtime_error("vision: deepstack layers are not supported");
    for (const char* k : {"clip.vision.image_mean", "clip.vision.image_std"})
        if (f.has_kv(k))
            for (double m : f.kv(k).af)
                if (std::fabs(m - 0.5) > 1e-6) throw std::runtime_error(std::string("vision: ") + k + " other than 0.5 is not supported");
    const auto& pos = f.get("v.position_embd.weight");
    if (pos.ne[0] != VE || pos.ne[1] != VGRID * VGRID) throw std::runtime_error("vision: position grid is not 48 x 48");
    const auto& mm2 = f.get("mm.2.weight");
    p.out_dim = (int)mm2.ne[1];
    auto T = [&](const std::string& n) -> const GgufTensor& { return f.get(n); };
    auto checkw = [&](const GgufTensor& t, int64_t k, int64_t m) {
        if (t.ne[0] != k || t.ne[1] != m) throw std::runtime_error("vision: unexpected shape of " + t.name);
    };

    // small weights: one host blob, copied to the device below
    std::vector<char> small;
    auto add_f = [&](const std::vector<float>& v) {
        const size_t off = small.size();
        small.resize(off + align256(v.size() * 4));
        memcpy(small.data() + off, v.data(), v.size() * 4);
        return off;
    };
    // patch kernels: [16, 16, 3, 1152] twice (the two time steps of one image add up) -> transposed [768][1152]
    std::vector<float> w0 = to_f32(T("v.patch_embd.weight")), w1 = to_f32(T("v.patch_embd.weight.1"));
    if (w0.size() != (size_t)VPIX * VE || w1.size() != w0.size()) throw std::runtime_error("vision: unexpected patch kernel shape");
    std::vector<float> wt((size_t)VPIX * VE);
    for (int o = 0; o < VE; ++o)
        for (int e = 0; e < VPIX; ++e) wt[(size_t)e * VE + o] = w0[(size_t)o * VPIX + e] + w1[(size_t)o * VPIX + e];
    const size_t o_pw = add_f(wt), o_pb = add_f(to_f32(T("v.patch_embd.bias"))), o_pos = add_f(to_f32(pos));
    const size_t o_postw = add_f(to_f32(T("v.post_ln.weight"))), o_postb = add_f(to_f32(T("v.post_ln.bias")));
    const size_t o_m0b = add_f(to_f32(T("mm.0.bias"))), o_m2b = add_f(to_f32(T("mm.2.bias")));
    std::vector<std::array<size_t, 8>> lsm(p.n_layer);
    for (int il = 0; il < p.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        const char* nm[8] = {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias", "attn_qkv.bias", "attn_out.bias",
                             "ffn_up.bias", "ffn_down.bias"};
        for (int k = 0; k < 8; ++k) lsm[il][k] = add_f(to_f32(T(b + nm[k])));
    }

    // matrix units
    const size_t b_qkv = (size_t)3 * VE * VE * 2, b_out = (size_t)VE * VE * 2, b_ff = (size_t)VFF * VE * 2;
    p.o_qkv = 0; p.o_out = align256(b_qkv); p.o_up = p.o_out + align256(b_out); p.o_down = p.o_up + align256(b_ff);
    const size_t layer_bytes = p.o_down + align256(b_ff);
    const size_t b_mm0 = (size_t)4 * VE * 4 * VE * 2, b_mm2 = (size_t)p.out_dim * 4 * VE * 2;
    p.o_mm0 = 0; p.o_mm2 = align256(b_mm0);
    const size_t merger_bytes = p.o_mm2 + align256(b_mm2);
    for (int u = 0; u <= p.n_layer; ++u) {
        p.unit_off.push_back(p.units_total);
        p.unit_size.push_back(u < p.n_layer ? layer_bytes : merger_bytes);
        p.units_total += p.unit_size.back();
    }
    p.unit_max = std::max(layer_bytes, merger_bytes);
    if (cudaHostAlloc(&p.hunits, p.units_total, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("vision: cannot pin " + std::to_string(p.units_total >> 20) + " MiB of host memory");
    }
    auto put = [&](size_t off, const GgufTensor& t, int64_t k, int64_t m) {
        checkw(t, k, m);
        const std::vector<uint16_t> h = to_f16(t);
        memcpy(p.hunits + off, h.data(), h.size() * 2);
    };
    for (int il = 0; il < p.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        const size_t u = p.unit_off[il];
        put(u + p.o_qkv, T(b + "attn_qkv.weight"), VE, 3 * VE);
        put(u + p.o_out, T(b + "attn_out.weight"), VE, VE);
        put(u + p.o_up, T(b + "ffn_up.weight"), VE, VFF);
        put(u + p.o_down, T(b + "ffn_down.weight"), VFF, VE);
    }
    put(p.unit_off[p.n_layer] + p.o_mm0, T("mm.0.weight"), 4 * VE, 4 * VE);
    put(p.unit_off[p.n_layer] + p.o_mm2, mm2, 4 * VE, p.out_dim);

    // a device with room: everything resident if possible, else streamed
    int prev = 0;
    VCK(cudaGetDevice(&prev));
    const size_t res = (size_t)reserve_mb << 20;
    const size_t need_res = small.size() + p.units_total + res, need_str = small.size() + 2 * p.unit_max + res;
    std::string seen;
    for (int pass = 0; pass < 2 && p.dev < 0; ++pass)
        for (int d : devs) {
            VCK(cudaSetDevice(d));
            size_t fr = 0, tot = 0;
            VCK(cudaMemGetInfo(&fr, &tot));
            if (pass == 0)
                seen += (seen.empty() ? "" : ", ") + std::string("GPU ") + std::to_string(d) + " " + std::to_string(fr >> 20) + " MiB free";
            if (fr >= (pass == 0 ? need_res : need_str)) { p.dev = d; p.streamed = pass == 1; break; }
        }
    if (p.dev < 0) {
        cudaSetDevice(prev);
        cudaFreeHost(p.hunits);
        p.hunits = nullptr;
        throw std::runtime_error("vision: not enough GPU memory for the vision encoder (needs " + std::to_string(need_str >> 20) +
                                 " MiB; " + seen + "). Free some, e.g. a smaller context or split.");
    }
    VCK(cudaSetDevice(p.dev));
    VCK(cudaMalloc(&p.dsmall, small.size()));
    VCK(cudaMemcpy(p.dsmall, small.data(), small.size(), cudaMemcpyHostToDevice));
    if (p.streamed) {
        for (auto& s : p.stage) VCK(cudaMalloc(&s, p.unit_max));
    } else {
        VCK(cudaMalloc(&p.dunits, p.units_total));
        VCK(cudaMemcpy(p.dunits, p.hunits, p.units_total, cudaMemcpyHostToDevice));
        cudaFreeHost(p.hunits);
        p.hunits = nullptr;
    }
    VCK(cudaStreamCreateWithFlags(&p.st, cudaStreamNonBlocking));
    VCK(cudaStreamCreateWithFlags(&p.cs, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        VCK(cudaEventCreateWithFlags(&p.ev_in[i], cudaEventDisableTiming));
        VCK(cudaEventCreateWithFlags(&p.ev_free[i], cudaEventDisableTiming));
    }
    auto F = [&](size_t o) { return (const float*)(p.dsmall + o); };
    p.patch_wt = F(o_pw); p.patch_b = F(o_pb); p.pos_grid = F(o_pos); p.post_w = F(o_postw); p.post_b = F(o_postb);
    p.mm0_b = F(o_m0b); p.mm2_b = F(o_m2b);
    p.L.resize(p.n_layer);
    for (int il = 0; il < p.n_layer; ++il) {
        const auto& a = lsm[il];
        p.L[il] = {F(a[0]), F(a[1]), F(a[2]), F(a[3]), F(a[4]), F(a[5]), F(a[6]), F(a[7])};
    }
    if (verbose)
        fprintf(stderr, "[modelator] vision encoder: %d layers on GPU %d, %s (%s)\n", p.n_layer, p.dev,
                p.streamed ? "matrices streamed from pinned RAM, 0.12 GB on the GPU" : "0.9 GB resident", seen.c_str());
    VCK(cudaSetDevice(prev));
}

VisionEncoder::~VisionEncoder() {
    auto& p = *p_;
    int prev = 0;
    cudaGetDevice(&prev);
    if (p.dev >= 0) {
        cudaSetDevice(p.dev);
        if (p.st) cudaStreamSynchronize(p.st);
        if (p.cs) cudaStreamSynchronize(p.cs);
        for (int i = 0; i < 2; ++i) {
            if (p.ev_in[i]) cudaEventDestroy(p.ev_in[i]);
            if (p.ev_free[i]) cudaEventDestroy(p.ev_free[i]);
            if (p.stage[i]) cudaFree(p.stage[i]);
        }
        if (p.st) cudaStreamDestroy(p.st);
        if (p.cs) cudaStreamDestroy(p.cs);
        if (p.work) cudaFree(p.work);
        if (p.dunits) cudaFree(p.dunits);
        if (p.dsmall) cudaFree(p.dsmall);
    }
    if (p.hunits) cudaFreeHost(p.hunits);
    cudaSetDevice(prev);
}

int VisionEncoder::cell() const { return VPATCH * VMERGE; }
int VisionEncoder::out_dim() const { return p_->out_dim; }
int VisionEncoder::device() const { return p_->dev; }

size_t VisionEncoder::work_bytes(int H, int W) const {
    const size_t N = (size_t)(H / VPATCH) * (W / VPATCH);
    return align256((size_t)H * W * 3) + align256(N * VE * 4) + align256(N * VE * 2) * 2 + align256(N * 3 * VE * 4) +
           align256(N * VFF * 2) + align256(N / 4 * p_->out_dim * 4);
}

void VisionEncoder::encode(const uint8_t* rgb, int H, int W, float* out) {
    auto& p = *p_;
    const int cs = cell();
    if (H <= 0 || W <= 0 || H % cs || W % cs)
        throw std::runtime_error("vision: image sides must be positive multiples of " + std::to_string(cs) + " pixels");
    const int gh = H / VPATCH, gw = W / VPATCH, N = gh * gw, NM = N / 4;
    int prev = 0;
    VCK(cudaGetDevice(&prev));
    struct Restore { int d; ~Restore() { cudaSetDevice(d); } } restore{prev};
    VCK(cudaSetDevice(p.dev));
    const size_t need = work_bytes(H, W);
    if (need > p.work_cap) {
        if (p.work) { VCK(cudaFree(p.work)); p.work = nullptr; p.work_cap = 0; }
        if (cudaMalloc(&p.work, need) != cudaSuccess) {
            cudaGetLastError();
            p.work = nullptr;
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            throw std::runtime_error("vision: not enough GPU memory for a " + std::to_string(W) + " x " + std::to_string(H) +
                                     " image (needs " + std::to_string(need >> 20) + " MiB, " + std::to_string(fr >> 20) +
                                     " MiB free); use a smaller image or a lower image_max_tokens");
        }
        p.work_cap = need;
    }
    char* w = p.work;
    auto take = [&](size_t b) { char* r = w; w += align256(b); return r; };
    uint8_t* d_rgb = (uint8_t*)take((size_t)H * W * 3);
    float* x = (float*)take((size_t)N * VE * 4);
    h16* xb = (h16*)take((size_t)N * VE * 2);
    h16* att = (h16*)take((size_t)N * VE * 2);
    float* qkv = (float*)take((size_t)N * 3 * VE * 4);
    h16* hid = (h16*)take((size_t)N * VFF * 2);
    float* res = (float*)take((size_t)NM * p.out_dim * 4);

    // unit u's matrices: resident, or copied into stage[u & 1] once the unit two back no longer reads it
    const int n_units = p.n_layer + 1;
    auto fetch = [&](int u) {
        if (!p.streamed) return;
        const int s = u & 1;
        if (u >= 2) VCK(cudaStreamWaitEvent(p.cs, p.ev_free[s], 0));
        VCK(cudaMemcpyAsync(p.stage[s], p.hunits + p.unit_off[u], p.unit_size[u], cudaMemcpyHostToDevice, p.cs));
        VCK(cudaEventRecord(p.ev_in[s], p.cs));
    };
    auto unit = [&](int u) -> const char* {
        if (!p.streamed) return p.dunits + p.unit_off[u];
        VCK(cudaStreamWaitEvent(p.st, p.ev_in[u & 1], 0));
        return p.stage[u & 1];
    };
    auto done = [&](int u) {
        if (p.streamed) VCK(cudaEventRecord(p.ev_free[u & 1], p.st));
        if (u + 2 < n_units) fetch(u + 2);
    };
    fetch(0);
    fetch(1);

    VCK(cudaMemcpyAsync(d_rgb, rgb, (size_t)H * W * 3, cudaMemcpyHostToDevice, p.st));
    k_patch_embed<<<N, 256, 0, p.st>>>(d_rgb, W, gh, gw, p.patch_wt, p.patch_b, p.pos_grid, x);
    VCK(cudaGetLastError());
    for (int il = 0; il < p.n_layer; ++il) {
        const auto& y = p.L[il];
        const char* u = unit(il);
        const h16 *qkv_w = (const h16*)(u + p.o_qkv), *out_w = (const h16*)(u + p.o_out);
        const h16 *up_w = (const h16*)(u + p.o_up), *down_w = (const h16*)(u + p.o_down);
        k_layernorm<<<N, 128, 0, p.st>>>(x, y.ln1_w, y.ln1_b, p.eps, xb);
        p.gemm<EPI_F32>(xb, qkv_w, y.qkv_b, N, 3 * VE, VE, qkv);
        k_vrope<<<dim3(N, 2), dim3(36, VH), 0, p.st>>>(qkv, gw);
        k_vattn<<<dim3((N + AQ - 1) / AQ, VH), AQ, 0, p.st>>>(qkv, N, att);
        VCK(cudaGetLastError());
        p.gemm<EPI_ADD>(att, out_w, y.out_b, N, VE, VE, x);
        k_layernorm<<<N, 128, 0, p.st>>>(x, y.ln2_w, y.ln2_b, p.eps, xb);
        p.gemm<EPI_GELU_TANH>(xb, up_w, y.up_b, N, VFF, VE, hid);
        p.gemm<EPI_ADD>(hid, down_w, y.down_b, N, VE, VFF, x);
        done(il);
    }
    const char* u = unit(p.n_layer);
    k_layernorm<<<N, 128, 0, p.st>>>(x, p.post_w, p.post_b, p.eps, xb);  // [N][1152] = [N/4][4608]
    p.gemm<EPI_GELU_ERF>(xb, (const h16*)(u + p.o_mm0), p.mm0_b, NM, 4 * VE, 4 * VE, att);
    p.gemm<EPI_F32>(att, (const h16*)(u + p.o_mm2), p.mm2_b, NM, p.out_dim, 4 * VE, res);
    done(p.n_layer);
    VCK(cudaMemcpyAsync(out, res, (size_t)NM * p.out_dim * 4, cudaMemcpyDeviceToHost, p.st));
    VCK(cudaStreamSynchronize(p.st));
}
