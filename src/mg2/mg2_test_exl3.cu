// Unit test & raw RTX 5070 Ti bandwidth benchmark for Whizzfer mg2 EXL3 kernels (M=1,16,24,32 + W=256).
#define MG2_BUILD_GEMM
#include "mg2_exl3.cuh"
#include "mg2_load.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mg2;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, f = 0;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else { exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; } f = sign | ((exp + 112) << 23) | ((mant & 0x03FFu) << 13); }
    } else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
    else f = sign | ((exp + 112) << 23) | (mant << 13);
    float out; memcpy(&out, &f, 4); return out;
}

static uint16_t f32_to_fp16(float v) {
    __half h = __float2half(v);
    uint16_t u; memcpy(&u, &h, 2); return u;
}

static float decode_mul1_ref(uint32_t idx16) {
    uint32_t x = (idx16 & 0xFFFFu) * MUL1_MULT;
    uint32_t bs = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    float hv = fp16_to_f32((uint16_t)(0x6400u + bs));
    float ki = fp16_to_f32(0x1EEEu), kb = fp16_to_f32(0xC931u);
    return fp16_to_f32(f32_to_fp16(std::fma(hv, ki, kb)));
}

static void had128_cpu(float* v) {
    for (int st = 1; st < 128; st <<= 1)
        for (int i = 0; i < 128; i += (st << 1))
            for (int j = 0; j < st; ++j) {
                float a = v[i + j], b = v[i + j + st];
                v[i + j] = a + b; v[i + j + st] = a - b;
            }
    float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

static void exl3_cpu_ref(const float* x, const uint32_t* trellis, const uint16_t* suh, const uint16_t* svh,
                         float* y, int K, int N, int w16) {
    const int K2 = w16 / 8;  // 2 * bpw (e.g., 5 for 2.5bpw, 8 for 4.0bpw)
    const int tile_u32 = w16 / 2;
    const int tile_bits = tile_u32 * 32;
    std::vector<float> xr(K);
    for (int i = 0; i < K; ++i) xr[i] = x[i] * (suh ? fp16_to_f32(suh[i]) : 1.0f);
    for (int b = 0; b < K; b += 128) had128_cpu(xr.data() + b);
    std::fill(y, y + N, 0.0f);
    const int tk_n = K / 16, tn_n = N / 16;
    for (int tk = 0; tk < tk_n; ++tk) {
        for (int tn = 0; tn < tn_n; ++tn) {
            const uint32_t* p = trellis + ((size_t)tk * tn_n + tn) * tile_u32;
            for (int t = 0; t < 32; ++t) {
                const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
                const int c0 = t / 4, c1 = c0 + 8;
                const int rr[8] = {r0, r1, r2, r3, r0, r1, r2, r3};
                const int cc[8] = {c0, c0, c0, c0, c1, c1, c1, c1};
                for (int e = 0; e < 8; ++e) {
                    const int toff = t * 8 + e;
                    // Exact ExLlamaV3 big-endian-across-uint32 bit extraction (supports both integer and .5 bpw!)
                    const int b1 = ((toff + 1) * K2) / 2 + tile_bits;
                    const int b0 = b1 - 16;
                    const int i0 = b0 / 32;
                    const int i1 = (b1 - 1) / 32;
                    const int s0 = (i1 + 1) * 32 - b1;
                    const uint32_t a = p[i0 % tile_u32];
                    const uint32_t b = p[i1 % tile_u32];
                    const uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
                    const uint32_t st = (uint32_t)((merged >> s0) & 0xFFFFu);
                    const float w = decode_mul1_ref(st);
                    y[tn * 16 + cc[e]] += xr[tk * 16 + rr[e]] * w;
                }
            }
        }
    }
    for (int b = 0; b < N; b += 128) had128_cpu(y + b);
    if (svh) for (int i = 0; i < N; ++i) y[i] *= fp16_to_f32(svh[i]);
}

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU 0: %s | SMs=%d | VRAM=%.2f GiB | SM %d.%d\n",
           prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.major, prop.minor);

    // 1. Verify ALL 10 bit-widths against CPU reference!
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int K = 512, N = 256, M = 32;
    std::vector<float> h_x(M * K);
    for (auto& v : h_x) v = nd(rng);
    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (auto& v : h_suh) v = f32_to_fp16((rng() & 1) ? 1.0f : -1.0f);
    for (auto& v : h_svh) v = f32_to_fp16(0.5f + 0.5f * ((rng() & 255) / 255.0f));

    float *d_x, *d_part, *d_y, *d_xsc;
    half *d_suh, *d_svh, *d_xrot_f16;
    int8_t *d_xrot_s8;
    CK(cudaMalloc(&d_x, WIDE_M * K * sizeof(float)));
    CK(cudaMalloc(&d_suh, K * sizeof(half)));
    CK(cudaMalloc(&d_svh, N * sizeof(half)));
    CK(cudaMalloc(&d_xrot_f16, M * K * sizeof(half)));
    CK(cudaMalloc(&d_xrot_s8, WIDE_M * K * sizeof(int8_t)));
    CK(cudaMalloc(&d_xsc, WIDE_M * 128 * sizeof(float)));
    CK(cudaMalloc(&d_part, MAX_SPLIT * WIDE_M * N * sizeof(float)));
    CK(cudaMalloc(&d_y, WIDE_M * N * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half), cudaMemcpyHostToDevice));

    const int w16s[] = {32, 40, 48, 56, 64, 72, 80, 96, 112, 128};
    for (int w16 : w16s) {
        const size_t n_u32 = (size_t)(K / 16) * (N / 16) * (w16 / 2);
        std::vector<uint32_t> h_tr(n_u32);
        for (auto& u : h_tr) u = rng();
        uint32_t* d_tr = nullptr;
        CK(cudaMalloc(&d_tr, n_u32 * 4));
        CK(cudaMemcpy(d_tr, h_tr.data(), n_u32 * 4, cudaMemcpyHostToDevice));

        // CPU ref on row 0 and row 31
        std::vector<float> y_ref0(N), y_ref31(N);
        exl3_cpu_ref(h_x.data(), h_tr.data(), h_suh.data(), h_svh.data(), y_ref0.data(), K, N, w16);
        exl3_cpu_ref(h_x.data() + 31 * K, h_tr.data(), h_suh.data(), h_svh.data(), y_ref31.data(), K, N, w16);

        Exl3Mat mat{d_tr, d_suh, d_svh, w16, K, N};
        k_exl3_rot_in_f16<<<dim3(K / 128, M), 32>>>(d_x, d_suh, d_xrot_f16, K);
        Exl3Batch b; b.add(mat, d_xrot_f16, d_part, 2);
        launch_exl3_batch<32, false>(0, b);
        k_exl3_rot_out_f32<<<dim3(N / 128, M), 32>>>(d_part, d_svh, d_y, M, N, 2);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_y(M * N);
        CK(cudaMemcpy(h_y.data(), d_y, M * N * 4, cudaMemcpyDeviceToHost));
        double max_e = 0, rms_ref = 0, rms_e = 0;
        for (int i = 0; i < N; ++i) {
            double e0 = fabs(h_y[i] - y_ref0[i]), e31 = fabs(h_y[31 * N + i] - y_ref31[i]);
            max_e = std::max({max_e, e0, e31});
            rms_e += e0 * e0 + e31 * e31;
            rms_ref += y_ref0[i] * y_ref0[i] + y_ref31[i] * y_ref31[i];
        }
        double rel_f16 = std::sqrt(rms_e / (rms_ref + 1e-12));

        // Also verify INT8 M=16 path!
        k_exl3_rot_in_s8_split<<<dim3(2, 16), 256>>>(d_x, d_suh, d_xrot_s8, d_xsc, 16, K, 2);
        Exl3Batch b8; b8.add(mat, d_xrot_s8, d_part, 2, d_xsc);
        launch_exl3_batch<16, true>(0, b8);
        k_exl3_rot_out_f32<<<dim3(N / 128, 16), 32>>>(d_part, d_svh, d_y, 16, N, 2);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_y.data(), d_y, 16 * N * 4, cudaMemcpyDeviceToHost));
        double rms_e8 = 0, rms_r8 = 0;
        for (int i = 0; i < N; ++i) {
            double e0 = fabs(h_y[i] - y_ref0[i]);
            rms_e8 += e0 * e0; rms_r8 += y_ref0[i] * y_ref0[i];
        }
        double rel_s8 = std::sqrt(rms_e8 / (rms_r8 + 1e-12));
        // Also verify Wide W=256 INT8 (FP16 output!) kernel accuracy on row 0 and row 31!
        k_exl3_rot_in_s8_wide<<<dim3(1, WIDE_M), 256>>>(d_x, d_suh, d_xrot_s8, d_xsc, K, 1);
        WideBatch wb; wb.rows = WIDE_M; wb.add(mat, d_xrot_s8, d_xsc, (half*)d_part);
        launch_wide_batch(0, wb);
        std::vector<uint16_t> h_pw(32 * N);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_pw.data(), d_part, 32 * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::vector<float> h_pf(32 * N);
        for (size_t i = 0; i < h_pw.size(); ++i) h_pf[i] = fp16_to_f32(h_pw[i]);
        CK(cudaMemcpy(d_part, h_pf.data(), 32 * N * sizeof(float), cudaMemcpyHostToDevice));
        k_exl3_rot_out_f32<<<dim3(N / 128, 32), 32>>>(d_part, d_svh, d_y, 32, N, 1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_y.data(), d_y, 32 * N * 4, cudaMemcpyDeviceToHost));
        double rms_ew = 0, rms_rw = 0;
        for (int i = 0; i < N; ++i) {
            double e0 = fabs(h_y[i] - y_ref0[i]), e31 = fabs(h_y[31 * N + i] - y_ref31[i]);
            rms_ew += e0 * e0 + e31 * e31; rms_rw += y_ref0[i] * y_ref0[i] + y_ref31[i] * y_ref31[i];
        }
        double rel_wide = std::sqrt(rms_ew / (rms_rw + 1e-12));
        // Also verify CTA FP16 M=32 kernel accuracy!
        Exl3CtaBatch cb; cb.add(mat, d_xrot_f16, d_part, 2);
        launch_exl3_cta_f16<32>(0, cb);
        k_exl3_rot_out_f32<<<dim3(N / 128, M), 32>>>(d_part, d_svh, d_y, M, N, 2);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_y.data(), d_y, M * N * 4, cudaMemcpyDeviceToHost));
        double rms_ec = 0, rms_rc = 0;
        for (int i = 0; i < N; ++i) {
            double e0 = fabs(h_y[i] - y_ref0[i]), e31 = fabs(h_y[31 * N + i] - y_ref31[i]);
            rms_ec += e0 * e0 + e31 * e31; rms_rc += y_ref0[i] * y_ref0[i] + y_ref31[i] * y_ref31[i];
        }
        double rel_cta = std::sqrt(rms_ec / (rms_rc + 1e-12));
        printf("  w16=%3d (%3.1f bpw): W2_M32=%.6f | CTA_M32=%.6f | S8_M16=%.5f | WIDE256=%.5f\n",
               w16, w16 / 16.0, rel_f16, rel_cta, rel_s8, rel_wide);
        cudaFree(d_tr);
    }

    // 2. Real-size RTX 5070 Ti bandwidth benchmark on ACTUAL Muse-Glimmer layer dimensions!
    SafeTensors st;
    std::string err;
    if (st.open("F:/LLM/ember-glimmer-1.5-30b", &err)) {
        printf("\n=== Real-Size Layer Benchmark on F:/LLM/ember-glimmer-1.5-30b (RTX 5070 Ti) ===\n");
        auto load_mat = [&](const std::string& pfx) -> Exl3Mat {
            Exl3Mat m{};
            const STensor* tr = st.find(pfx + ".trellis");
            const STensor* su = st.find(pfx + ".suh");
            const STensor* sv = st.find(pfx + ".svh");
            m.K = (int)tr->shape[0] * 16; m.N = (int)tr->shape[1] * 16; m.w16 = (int)tr->shape[2];
            uint32_t* dtr; half *dsu, *dsv;
            cudaMalloc(&dtr, tr->nbytes); cudaMalloc(&dsu, su->nbytes); cudaMalloc(&dsv, sv->nbytes);
            std::vector<uint8_t> buf(tr->nbytes); st.read(*tr, buf.data(), &err); cudaMemcpy(dtr, buf.data(), tr->nbytes, cudaMemcpyHostToDevice);
            buf.resize(su->nbytes); st.read(*su, buf.data(), &err); cudaMemcpy(dsu, buf.data(), su->nbytes, cudaMemcpyHostToDevice);
            buf.resize(sv->nbytes); st.read(*sv, buf.data(), &err); cudaMemcpy(dsv, buf.data(), sv->nbytes, cudaMemcpyHostToDevice);
            m.trellis = dtr; m.suh = dsu; m.svh = dsv;
            return m;
        };
        std::string pre = "model.language_model.layers.0.";
        Exl3Mat mq = load_mat(pre + "self_attn.q_proj");
        Exl3Mat mk = load_mat(pre + "self_attn.k_proj");
        Exl3Mat mv = load_mat(pre + "self_attn.v_proj");
        Exl3Mat mg = load_mat(pre + "self_attn.gate_proj");
        Exl3Mat mo = load_mat(pre + "self_attn.o_proj");
        Exl3Mat mgu_g = load_mat(pre + "mlp.gate_proj");
        Exl3Mat mgu_u = load_mat(pre + "mlp.up_proj");
        Exl3Mat md = load_mat(pre + "mlp.down_proj");

        size_t layer_bytes = 0;
        for (const auto& m : {mq, mk, mv, mg, mo, mgu_g, mgu_u, md})
            layer_bytes += (size_t)(m.K / 16) * (m.N / 16) * (m.w16 / 2) * 4;
        printf("Layer 0 trellis bytes: %.2f MB (bpw: q=%.1f k=%.1f v=%.1f g=%.1f o=%.1f gate=%.1f up=%.1f down=%.1f)\n",
               layer_bytes / 1e6, mq.w16/16.0, mk.w16/16.0, mv.w16/16.0, mg.w16/16.0, mo.w16/16.0, mgu_g.w16/16.0, mgu_u.w16/16.0, md.w16/16.0);

        half *bx; float *bp; int8_t *bx8; float *bsc8;
        CK(cudaMalloc(&bx, 4 * 32 * 19968 * sizeof(half)));
        CK(cudaMalloc(&bp, MAX_SPLIT * 32 * 39936 * sizeof(float)));
        CK(cudaMalloc(&bx8, 4 * WIDE_M * 19968 * sizeof(int8_t)));
        CK(cudaMalloc(&bsc8, 4 * WIDE_M * 128 * sizeof(float)));
        CK(cudaMemset(bx, 0, 4 * 32 * 19968 * sizeof(half)));
        CK(cudaMemset(bx8, 0, 4 * WIDE_M * 19968 * sizeof(int8_t)));
        CK(cudaMemset(bsc8, 0, 4 * WIDE_M * 128 * sizeof(float)));

        auto bench_w2 = [&](auto tag_M, const char* label, int sp1, int sp2, int sp3, int sp4) {
            constexpr int MR = decltype(tag_M)::value;
            Exl3Batch b1;
            b1.add(mq, bx, bp, sp1);
            b1.add(mk, bx + MR * 6656, bp + sp1 * MR * 4096, sp1);
            b1.add(mv, bx + 2 * MR * 6656, bp + sp1 * MR * 4352, sp1);
            b1.add(mg, bx + 3 * MR * 6656, bp + sp1 * MR * 4608, sp1);
            Exl3Batch b2; b2.add(mo, bx, bp, sp2);
            Exl3Batch b3; b3.add(mgu_g, bx, bp, sp3); b3.add(mgu_u, bx + MR * 6656, bp + sp3 * MR * 19968, sp3);
            Exl3Batch b4; b4.add(md, bx, bp, sp4);

            for (int w = 0; w < 10; ++w) {
                launch_exl3_batch<MR>(0, b1); launch_exl3_batch<MR>(0, b2);
                launch_exl3_batch<MR>(0, b3); launch_exl3_batch<MR>(0, b4);
            }
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaDeviceSynchronize();
            cudaEventRecord(t0);
            for (int it = 0; it < 50; ++it) {
                launch_exl3_batch<MR>(0, b1); launch_exl3_batch<MR>(0, b2);
                launch_exl3_batch<MR>(0, b3); launch_exl3_batch<MR>(0, b4);
            }
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float dt = 0; cudaEventElapsedTime(&dt, t0, t1);
            cudaEventDestroy(t0); cudaEventDestroy(t1);
            float per_l = dt / 50.0f;
            double gbs = (layer_bytes / 1e9) / (per_l / 1e3);
            printf("  W2  %s (sp=%d/%d/%d/%d): %.3f ms/L (cold-L2) -> %.1f GB/s | proj52(13.8GB)=%.2f ms\n",
                   label, sp1, sp2, sp3, sp4, per_l, gbs, (13.798 / gbs) * 1000.0);
        };
        auto bench_cta = [&](auto tag_M, const char* label, int sp1, int sp2, int sp3, int sp4) {
            constexpr int MR = decltype(tag_M)::value;
            Exl3CtaBatch b1;
            b1.add(mq, bx, bp, sp1);
            b1.add(mk, bx + MR * 6656, bp + sp1 * MR * 4096, sp1);
            b1.add(mv, bx + 2 * MR * 6656, bp + sp1 * MR * 4352, sp1);
            b1.add(mg, bx + 3 * MR * 6656, bp + sp1 * MR * 4608, sp1);
            Exl3CtaBatch b2; b2.add(mo, bx, bp, sp2);
            Exl3CtaBatch b3; b3.add(mgu_g, bx, bp, sp3); b3.add(mgu_u, bx + MR * 6656, bp + sp3 * MR * 19968, sp3);
            Exl3CtaBatch b4; b4.add(md, bx, bp, sp4);

            for (int w = 0; w < 10; ++w) {
                launch_exl3_cta_f16<MR>(0, b1); launch_exl3_cta_f16<MR>(0, b2);
                launch_exl3_cta_f16<MR>(0, b3); launch_exl3_cta_f16<MR>(0, b4);
            }
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaDeviceSynchronize();
            cudaEventRecord(t0);
            for (int it = 0; it < 50; ++it) {
                launch_exl3_cta_f16<MR>(0, b1); launch_exl3_cta_f16<MR>(0, b2);
                launch_exl3_cta_f16<MR>(0, b3); launch_exl3_cta_f16<MR>(0, b4);
            }
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float dt = 0; cudaEventElapsedTime(&dt, t0, t1);
            cudaEventDestroy(t0); cudaEventDestroy(t1);
            float per_l = dt / 50.0f;
            double gbs = (layer_bytes / 1e9) / (per_l / 1e3);
            printf("  CTA %s (sp=%d/%d/%d/%d): %.3f ms/L (cold-L2) -> %.1f GB/s | proj52(13.8GB)=%.2f ms\n",
                   label, sp1, sp2, sp3, sp4, per_l, gbs, (13.798 / gbs) * 1000.0);
        };

        // Query exact SM 12.0 active CTAs/SM for k_exl3_cta_f16<16> across bit-widths!
        for (int bpw2 : {7, 8, 10, 12}) {
            const int tu = bpw2 * 4;
            const size_t sm = (size_t)3 * 2 * 16 * 4 * sizeof(uint4) + (size_t)3 * 8 * 4 * tu * sizeof(uint32_t);
            int occ = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_exl3_cta_f16<16>, 256, sm);
            printf("  [OCC M=16 %.1f bpw] smem=%zu B -> %d CTAs/SM (%d CTAs/wave on 70 SMs)\n",
                   bpw2 * 0.5, sm, occ, occ * 70);
        }
        cudaFuncSetAttribute(k_exl3_cta_f16<16>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        for (int bpw2 : {7, 8, 10, 12}) {
            const int tu = bpw2 * 4;
            const size_t sm = (size_t)3 * 2 * 16 * 4 * sizeof(uint4) + (size_t)3 * 8 * 4 * tu * sizeof(uint32_t);
            int occ = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_exl3_cta_f16<16>, 256, sm);
            printf("  [OCC MAX-SHM M=16 %.1f bpw] smem=%zu B -> %d CTAs/SM (%d CTAs/wave)\n",
                   bpw2 * 0.5, sm, occ, occ * 70);
        }

        bench_cta(std::integral_constant<int, 1>{},  "M= 1", 4, 4, 2, 8);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 4, 2, 8);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 3, 4, 2, 8);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 5, 1, 5);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 5, 2, 5);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 4, 1, 5);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 4, 3, 5);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 3, 4, 1, 4);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 4, 2, 4);
        bench_cta(std::integral_constant<int, 16>{}, "M=16", 4, 4, 2, 6);
        auto bench_cta_asym = [&](auto tag_M, const char* label, int sp1, int sp2, int sp3g, int sp3u, int sp4) {
            constexpr int MR = decltype(tag_M)::value;
            Exl3CtaBatch b1;
            b1.add(mq, bx, bp, sp1); b1.add(mk, bx + MR * 6656, bp + sp1 * MR * 4096, sp1);
            b1.add(mv, bx + 2 * MR * 6656, bp + sp1 * MR * 4352, sp1); b1.add(mg, bx + 3 * MR * 6656, bp + sp1 * MR * 4608, sp1);
            Exl3CtaBatch b2; b2.add(mo, bx, bp, sp2);
            Exl3CtaBatch b3; b3.add(mgu_u, bx + MR * 6656, bp + sp3g * MR * 19968, sp3u); b3.add(mgu_g, bx, bp, sp3g);
            Exl3CtaBatch b4; b4.add(md, bx, bp, sp4);
            for (int w = 0; w < 10; ++w) { launch_exl3_cta_f16<MR>(0, b1); launch_exl3_cta_f16<MR>(0, b2); launch_exl3_cta_f16<MR>(0, b3); launch_exl3_cta_f16<MR>(0, b4); }
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1); cudaDeviceSynchronize(); cudaEventRecord(t0);
            for (int it = 0; it < 50; ++it) { launch_exl3_cta_f16<MR>(0, b1); launch_exl3_cta_f16<MR>(0, b2); launch_exl3_cta_f16<MR>(0, b3); launch_exl3_cta_f16<MR>(0, b4); }
            cudaEventRecord(t1); cudaEventSynchronize(t1); float dt = 0; cudaEventElapsedTime(&dt, t0, t1);
            cudaEventDestroy(t0); cudaEventDestroy(t1);
            float per_l = dt / 50.0f; double gbs = (layer_bytes / 1e9) / (per_l / 1e3);
            printf("  CTA %s (sp=%d/%d/(%d,%d)/%d): %.3f ms/L -> %.1f GB/s | proj52(13.8GB)=%.2f ms\n",
                   label, sp1, sp2, sp3g, sp3u, sp4, per_l, gbs, (13.798 / gbs) * 1000.0);
        };
        bench_cta_asym(std::integral_constant<int, 16>{}, "M=16", 4, 4, 2, 3, 5);
        bench_cta_asym(std::integral_constant<int, 16>{}, "M=16", 4, 4, 3, 4, 5);
        bench_cta_asym(std::integral_constant<int, 16>{}, "M=16", 4, 4, 3, 3, 5);
        bench_cta_asym(std::integral_constant<int, 16>{}, "M=16", 4, 4, 2, 3, 10);
        bench_cta(std::integral_constant<int, 24>{}, "M=24", 4, 4, 2, 8);
        bench_cta(std::integral_constant<int, 32>{}, "M=32", 4, 4, 2, 8);

        // Wide prefill W=256 FP16-output benchmark (cold-L2 combined!)
        half *bpw; CK(cudaMalloc(&bpw, 4 * WIDE_M * 39936 * sizeof(half)));
        auto run_wide = [&](const char* lbl, int s1, int s2, int s3, int s4) {
            WideBatch wb1; wb1.rows = WIDE_M; wb1.add(mq, bx8, bsc8, bpw, s1); wb1.add(mk, bx8, bsc8, bpw + s1*WIDE_M*4096, s1); wb1.add(mv, bx8, bsc8, bpw + s1*WIDE_M*4352, s1); wb1.add(mg, bx8, bsc8, bpw + s1*WIDE_M*4608, s1);
            WideBatch wb2; wb2.rows = WIDE_M; wb2.add(mo, bx8, bsc8, bpw, s2);
            WideBatch wb3; wb3.rows = WIDE_M; wb3.add(mgu_u, bx8, bsc8, bpw + s3*WIDE_M*19968, s3); wb3.add(mgu_g, bx8, bsc8, bpw, s3);
            WideBatch wb4; wb4.rows = WIDE_M; wb4.add(md, bx8, bsc8, bpw, s4);
            for (int w = 0; w < 5; ++w) { launch_wide_batch(0, wb1); launch_wide_batch(0, wb2); launch_wide_batch(0, wb3); launch_wide_batch(0, wb4); }
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaDeviceSynchronize();
            cudaEventRecord(t0);
            for (int it = 0; it < 20; ++it) { launch_wide_batch(0, wb1); launch_wide_batch(0, wb2); launch_wide_batch(0, wb3); launch_wide_batch(0, wb4); }
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float dt = 0; cudaEventElapsedTime(&dt, t0, t1);
            cudaEventDestroy(t0); cudaEventDestroy(t1);
            float per_wl = dt / 20.0f;
            printf("  %s (sp=%d/%d/%d/%d): %.3f ms/L (cold-L2) -> 52L=%.1f ms -> %.0f tok/s!\n",
                   lbl, s1, s2, s3, s4, per_wl, per_wl * 52.0f, (256.0 * 1000.0) / (per_wl * 52.0f));
        };
        run_wide("WIDE256_1212", 1, 2, 1, 2);
        run_wide("WIDE256_2212", 2, 2, 1, 2);
        run_wide("WIDE256_2414", 2, 4, 1, 4);
        run_wide("WIDE256_2424", 2, 4, 2, 4);
    }
    return 0;
}
