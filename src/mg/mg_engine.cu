// Muse Glimmer 1.5 (30B dense NVFP4) + DFlash-2 (5-layer NVFP4) Dual-GPU CUDA Engine.
#include "mg_engine.h"
#include "mg_kernels.cuh"
#include "mg_load.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace mg {

#define CK(call)                                                                                    \
    do {                                                                                            \
        cudaError_t e_ = (call);                                                                    \
        if (e_ != cudaSuccess) {                                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);\
            abort();                                                                                \
        }                                                                                           \
    } while (0)

static inline float h_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline int tap_slot_for_layer(int l) {
    for (int i = 0; i < DF_TAPS; i++) if (DF_TAP_IDS[i] == l) return i;
    return -1;
}

struct NVFP4Mat {
    uint8_t* W = nullptr;   // [rows, K/2]
    uint8_t* S = nullptr;   // [rows, K/16]
    float scale2 = 1.0f;
    int rows = 0;
    int K = 0;
};

struct TargetLayer {
    int dev = 0;
    bool is_swa = true;
    uint16_t* in_norm = nullptr;
    uint16_t* post_attn_norm = nullptr;
    uint16_t* pre_ffn_norm = nullptr;
    uint16_t* post_ffn_norm = nullptr;
    NVFP4Mat qkvg;     // [8704, 6656] = [q(4096), k(256), v(256), gate(4096)]
    NVFP4Mat o_proj;   // [6656, 4096]
    NVFP4Mat gu;       // [39936, 6656] = [mlp.gate(19968), mlp.up(19968)]
    NVFP4Mat down;     // [6656, 19968]

    // KV Cache (SWA: BF16 ring[SWA_RING]; Global: NVFP4 [max_ctx] or BF16 [max_ctx])
    uint16_t* Kc_bf = nullptr;
    uint16_t* Vc_bf = nullptr;
    uint8_t*  Kc_q  = nullptr;
    uint8_t*  Kc_s  = nullptr;
    uint8_t*  Vc_q  = nullptr;
    uint8_t*  Vc_s  = nullptr;
};

struct DFLayer {
    uint16_t* in_norm = nullptr;
    uint16_t* post_attn_norm = nullptr;
    uint16_t* q_norm = nullptr;
    uint16_t* k_norm = nullptr;
    uint16_t* attn_conv_base = nullptr;  // [2, 2, 6656] BF16
    uint16_t* attn_conv_proj = nullptr;  // [1664, 6656] BF16
    uint16_t* mlp_conv_base  = nullptr;  // [2, 2, 6656] BF16
    uint16_t* mlp_conv_proj  = nullptr;  // [1664, 6656] BF16
    NVFP4Mat kvq;       // [6144, 6656] = [k(1024), v(1024), q(4096)]
    NVFP4Mat o_proj;    // [6656, 4096]
    NVFP4Mat gu;        // [39936, 6656] = [gate(19968), up(19968)]
    NVFP4Mat down;      // [6656, 19968]
    // SWA-2048 BF16 KV ring
    uint16_t* Kc_bf = nullptr;  // [DF_SWA, DF_KV_DIM]
    uint16_t* Vc_bf = nullptr;  // [DF_SWA, DF_KV_DIM]
};

struct DevArena {
    int dev = 0;
    std::vector<void*> ptrs;
    size_t total_bytes = 0;

    void* alloc(size_t n) {
        if (n == 0) return nullptr;
        CK(cudaSetDevice(dev));
        void* p = nullptr;
        size_t aligned = (n + 255) & ~size_t(255);
        cudaError_t e = cudaMalloc(&p, aligned);
        if (e != cudaSuccess) return nullptr;
        ptrs.push_back(p);
        total_bytes += aligned;
        return p;
    }

    void free_all() {
        if (ptrs.empty()) return;
        cudaSetDevice(dev);
        for (void* p : ptrs) cudaFree(p);
        ptrs.clear();
        total_bytes = 0;
    }
};

struct Engine::Impl {
    Options opt;
    bool loaded = false;
    int ngpus = 0;
    int split = NLAY;      // GPU 0 owns [0..split-1], GPU 1 owns [split..NLAY-1]
    bool peer_ok = false;

    cudaStream_t s0 = nullptr, s1 = nullptr;
    DevArena a0{0}, a1{1};

    // Pinned host weights (zero-copy mapped to GPU 0)
    uint8_t* h_emb_W = nullptr;
    uint8_t* h_emb_S = nullptr;
    uint8_t* d_emb_W = nullptr;
    uint8_t* d_emb_S = nullptr;
    float emb_scale2 = 1.0f;
    size_t pinned_bytes = 0;

    // Target model weights
    TargetLayer layers[NLAY];
    uint16_t* d_final_norm = nullptr;  // GPU 0 [DIM]
    NVFP4Mat lm_head;                  // GPU 0 [VOCAB, DIM]

    // DFlash-2 weights (all on GPU 0 except pred/succ codebooks in host RAM!)
    bool df_loaded = false;
    NVFP4Mat df_fc;                    // [DIM, 5*DIM]
    uint16_t* df_hidden_norm = nullptr;
    uint16_t* df_final_norm  = nullptr;
    uint16_t* df_sel_hidden  = nullptr; // [256, DIM] BF16
    DFLayer df_layers[DF_NLAY];
    std::vector<uint16_t> h_pred_cb;    // [VOCAB, 256] BF16 in host RAM
    std::vector<uint16_t> h_succ_cb;    // [VOCAB, 256] BF16 in host RAM

    // Runtime device scratch buffers (GPU 0 & GPU 1)
    int pf_max = 256;
    int max_slots = 1;
    int glb_cap = 0;
    float*    x0 = nullptr;       // [pf_max, DIM]
    uint16_t* h_bf0 = nullptr;    // [pf_max, FF]
    float*    qkvg0 = nullptr;    // [pf_max, QKV_G_DIM]
    float*    gu0 = nullptr;      // [pf_max, 2*FF]
    float*    sub0 = nullptr;     // [pf_max, DIM]
    float*    part_m0 = nullptr;  // [MAX_VER * NKVH * ATTN_CH * GQA]
    float*    part_l0 = nullptr;
    float*    part_o0 = nullptr;  // [MAX_VER * NKVH * ATTN_CH * GQA * HD]
    float*    logits0 = nullptr;  // [MAX_VER, VOCAB]
    int*      d_amax0 = nullptr;  // [MAX_BATCH]
    int*      d_topk_ids0 = nullptr;   // [MAX_BATCH, 64]
    float*    d_topk_vals0 = nullptr;  // [MAX_BATCH, 64]
    DParams*  d_dp0 = nullptr;
    BParams*  d_bp0 = nullptr;
    int*      d_toks_pf0 = nullptr;    // [pf_max]

    // GPU 1 scratch (only if split < NLAY)
    float*    x1 = nullptr;       // [pf_max, DIM]
    uint16_t* h_bf1 = nullptr;    // [pf_max, FF]
    float*    qkvg1 = nullptr;    // [pf_max, QKV_G_DIM]
    float*    gu1 = nullptr;      // [pf_max, 2*FF]
    float*    sub1 = nullptr;     // [pf_max, DIM]
    float*    part_m1 = nullptr;
    float*    part_l1 = nullptr;
    float*    part_o1 = nullptr;
    DParams*  d_dp1 = nullptr;
    BParams*  d_bp1 = nullptr;

    // Cross-GPU tap buffers & pinned bounce buffers
    uint16_t* tap_bf0 = nullptr;          // GPU 0 [pf_max, DF_TAPS * DIM]
    uint16_t* tap_rx0 = nullptr;          // GPU 0 [pf_max, DIM]
    uint16_t* tap_bf1[DF_TAPS] = {};      // GPU 1 [pf_max, DIM] for taps >= split
    float*    h_x_bounce = nullptr;       // pinned [pf_max, DIM]
    uint16_t* h_tap_bounce = nullptr;     // pinned [pf_max, DIM]
    DParams*  h_dp_pin = nullptr;         // pinned DParams
    BParams*  h_bp_pin = nullptr;         // pinned BParams
    int*      h_amax_pin = nullptr;       // pinned [MAX_BATCH]
    int*      h_topk_ids_pin = nullptr;   // pinned [MAX_BATCH, 64]
    float*    h_topk_vals_pin = nullptr;  // pinned [MAX_BATCH, 64]
    float*    h_logits_pin = nullptr;     // pinned [VOCAB] (only allocated lazily when top_k==0 or >64)

    // DFlash-2 scratch buffers on GPU 0
    float*    df_inj_f = nullptr;     // [pf_max, DIM]
    uint16_t* df_inj_bf = nullptr;    // [pf_max, DIM]
    float*    df_inj_kv = nullptr;    // [pf_max, 2 * DF_KV_DIM]
    float*    df_x = nullptr;         // [DF_BLOCK, DIM]
    float*    df_hn_f = nullptr;      // [DF_BLOCK, DIM]
    uint16_t* df_h_bf = nullptr;      // [DF_BLOCK, FF]
    float*    df_dyn = nullptr;       // [DF_BLOCK, DF_CONV_PROJ]
    float*    df_kvq = nullptr;       // [DF_BLOCK, DF_KVQ_DIM]
    uint16_t* df_bk = nullptr;        // [DF_BLOCK, DF_KV_DIM]
    uint16_t* df_bv = nullptr;        // [DF_BLOCK, DF_KV_DIM]
    float*    df_sub = nullptr;       // [DF_BLOCK, DIM]
    float*    df_sub2 = nullptr;      // [DF_BLOCK, DIM]
    float*    df_gu = nullptr;        // [DF_BLOCK, 2 * FF]
    float*    df_gate = nullptr;      // [DF_BLOCK, DF_SEL_RANK]
    int*      df_cids = nullptr;      // [DF_BLOCK, DF_SEL_TOPK]
    float*    df_cvals = nullptr;     // [DF_BLOCK, DF_SEL_TOPK]
    DParams*  d_df_dp = nullptr;
    DParams*  h_df_dp_pin = nullptr;
    int*      h_df_cids_pin = nullptr;   // pinned [DF_BLOCK, DF_SEL_TOPK]
    float*    h_df_cvals_pin = nullptr;  // pinned [DF_BLOCK, DF_SEL_TOPK]
    float*    h_df_gate_pin = nullptr;   // pinned [DF_BLOCK, DF_SEL_RANK]

    // Captured CUDA graphs
    bool graphs_ready = false;
    cudaGraphExec_t g0_n1_pre = nullptr, g1_n1_mid = nullptr, g0_n1_post = nullptr;
    cudaGraphExec_t g0_v_pre = nullptr,  g1_v_mid = nullptr,  g0_v_post = nullptr;
    cudaGraphExec_t g_df_draft = nullptr;

    // Per-slot RNGs for exact stochastic sampling + DFlash-2 probabilistic drafting
    std::vector<std::mt19937> slot_rng_tgt;
    std::vector<std::mt19937> slot_rng_dft;

    // DFlash-2 KV ring ownership (shared single 20 MiB SWA ring for B==1 auto-speculation)
    int  df_owner_slot = -1;
    int  df_owner_pos = 0;
    bool df_owner_valid = false;

    int clamp_slot(int s) const {
        return std::max(0, std::min(max_slots - 1, s));
    }

    // ---- Helper: load BF16 tensor to device
    bool load_bf16(const SafeTensors& st, const std::string& name, DevArena& ar, uint16_t** dst,
                   size_t expected_elems, std::string* err) {
        const STensor* t = st.find(name);
        if (!t) { if (err) *err = "missing tensor: " + name; return false; }
        const size_t nb = expected_elems * 2;
        if (t->nbytes != nb) {
            if (err) *err = "size mismatch for " + name + ": got " + std::to_string(t->nbytes) + ", expected " + std::to_string(nb);
            return false;
        }
        std::vector<uint8_t> tmp(nb);
        if (!st.read(*t, tmp.data(), err)) return false;
        void* dp = ar.alloc(nb);
        if (!dp) { if (err) *err = "OOM allocating " + name; return false; }
        CK(cudaSetDevice(ar.dev));
        CK(cudaMemcpy(dp, tmp.data(), nb, cudaMemcpyHostToDevice));
        *dst = (uint16_t*)dp;
        return true;
    }

    // ---- Helper: load 1..4 NVFP4 tensors concatenated along rows (verifying identical scale2!)
    bool load_nvfp4_concat(const SafeTensors& st, const std::vector<std::string>& prefixes,
                           int K, DevArena& ar, NVFP4Mat* out, std::string* err) {
        int total_rows = 0;
        float s2 = 0.f;
        std::vector<const STensor*> wt, sct;
        for (size_t i = 0; i < prefixes.size(); i++) {
            const STensor* tw = st.find(prefixes[i] + ".weight");
            const STensor* ts = st.find(prefixes[i] + ".weight_scale");
            const STensor* t2 = st.find(prefixes[i] + ".weight_scale_2");
            if (!tw || !ts || !t2) {
                if (err) *err = "missing NVFP4 tensors for " + prefixes[i];
                return false;
            }
            if (tw->shape.size() != 2 || tw->shape[1] != K / 2) {
                if (err) *err = "unexpected shape for " + prefixes[i] + ".weight";
                return false;
            }
            float cur_s2 = 0.f;
            if (!st.read(*t2, &cur_s2, err)) return false;
            if (i == 0) s2 = cur_s2;
            else if (fabsf(cur_s2 - s2) > fabsf(s2) * 1e-5f + 1e-12f) {
                if (err) *err = "mismatched weight_scale_2 across fused projections: " + prefixes[0] + " vs " + prefixes[i];
                return false;
            }
            total_rows += (int)tw->shape[0];
            wt.push_back(tw);
            sct.push_back(ts);
        }
        const size_t w_bytes = (size_t)total_rows * (K / 2);
        const size_t s_bytes = (size_t)total_rows * (K / 16);
        std::vector<uint8_t> hw(w_bytes), hs(s_bytes);
        size_t woff = 0, soff = 0;
        for (size_t i = 0; i < wt.size(); i++) {
            if (!st.read(*wt[i], hw.data() + woff, err)) return false;
            if (!st.read(*sct[i], hs.data() + soff, err)) return false;
            woff += wt[i]->nbytes;
            soff += sct[i]->nbytes;
        }
        void* dw = ar.alloc(w_bytes);
        void* ds = ar.alloc(s_bytes);
        if (!dw || !ds) { if (err) *err = "GPU OOM allocating NVFP4 " + prefixes[0]; return false; }
        CK(cudaSetDevice(ar.dev));
        CK(cudaMemcpy(dw, hw.data(), w_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, hs.data(), s_bytes, cudaMemcpyHostToDevice));
        out->W = (uint8_t*)dw;
        out->S = (uint8_t*)ds;
        out->scale2 = s2;
        out->rows = total_rows;
        out->K = K;
        return true;
    }

    // ---- Launch NVFP4 MatMul: auto-selects GEMV1 (n=1), BM=32/64 LUT TC<16>, TC<32>, or 8-warp TC64_PF!
    static void launch_nvfp4(const NVFP4Mat& M, const uint16_t* X_bf, float* Y, int ldy,
                             int n_grid, int T_fixed, const DParams* dp, cudaStream_t st) {
        if (n_grid == 1 && M.K <= FF) {
            const int blocks = (M.rows + 15) / 16;
            const size_t smem = (size_t)M.K * sizeof(uint16_t);
            k_nvfp4_gemv1<<<blocks, 256, smem, st>>>(M.W, M.S, M.scale2, M.rows, M.K, X_bf, Y);
        } else if (n_grid <= 16) {
            dim3 g((M.rows + 63) / 64, (n_grid + 15) / 16);
            k_nvfp4_mm_tc<64, 16><<<g, 128, 0, st>>>(M.W, M.S, M.scale2, M.rows, M.K, X_bf, Y, ldy, T_fixed, dp);
        } else if (n_grid <= 32) {
            dim3 g((M.rows + 63) / 64, (n_grid + 31) / 32);
            k_nvfp4_mm_tc<64, 32><<<g, 128, 0, st>>>(M.W, M.S, M.scale2, M.rows, M.K, X_bf, Y, ldy, T_fixed, dp);
        } else {
            dim3 g((M.rows + 63) / 64, (n_grid + 63) / 64);
            k_nvfp4_mm_tc64_pf<<<g, 256, 0, st>>>(M.W, M.S, M.scale2, M.rows, M.K, X_bf, Y, ldy, T_fixed);
        }
    }

    // ---- Run layers [l_begin .. l_end) on device `dev` (for either decode/verify with `dp != nullptr` or prefill with `dp == nullptr`)
    void run_layer_range(int dev, int l_begin, int l_end, int n_grid, int pos0_fixed,
                         const DParams* dp, bool save_taps, bool is_prefill, cudaStream_t st,
                         int slot_fixed = 0) {
        if (l_begin >= l_end) return;
        float* x       = (dev == 0) ? x0 : x1;
        uint16_t* h_bf = (dev == 0) ? h_bf0 : h_bf1;
        float* qkvg    = (dev == 0) ? qkvg0 : qkvg1;
        float* gu      = (dev == 0) ? gu0 : gu1;
        float* sub     = (dev == 0) ? sub0 : sub1;
        float* pm      = (dev == 0) ? part_m0 : part_m1;
        float* pl      = (dev == 0) ? part_l0 : part_l1;
        float* po      = (dev == 0) ? part_o0 : part_o1;

        // First layer in this device's range needs input_layernorm (subsequent layers fuse it into previous post_ffn_norm!)
        {
            const TargetLayer& L0 = layers[l_begin];
            if (save_taps) {
                int tslot = tap_slot_for_layer(l_begin);
                if (tslot >= 0) {
                    if (dev == 0) k_mg_save_tap<<<dim3((DIM + 511) / 512, n_grid), 256, 0, st>>>(x, tap_bf0, tslot, DF_TAPS, n_grid, dp);
                    else          k_mg_save_tap<<<dim3((DIM + 511) / 512, n_grid), 256, 0, st>>>(x, tap_bf1[tslot], 0, 1, n_grid, dp);
                }
            }
            k_rmsnorm<<<n_grid, 256, 0, st>>>(x, L0.in_norm, nullptr, h_bf, DIM, RMS_EPS, /*centered=*/1, dp);
        }

        for (int l = l_begin; l < l_end; l++) {
            const TargetLayer& L = layers[l];

            // 1. QKVG projection
            launch_nvfp4(L.qkvg, h_bf, qkvg, QKV_G_DIM, n_grid, n_grid, dp, st);

            // 2. QK-norm + RoPE (SWA) + KV write
            k_mg_qk_prep<<<dim3(NQH + NKVH, n_grid), 64, 0, st>>>(
                qkvg, L.Kc_bf, L.Vc_bf, L.Kc_q, L.Kc_s, L.Vc_q, L.Vc_s,
                L.is_swa ? 1 : 0, opt.kv_fp4, pos0_fixed, dp, glb_cap, slot_fixed);

            // 3. Attention + Gate -> h_bf[n, Q_DIM]
            if (is_prefill) {
                dim3 ga(NKVH, (n_grid + 3) / 4);
                if (L.is_swa) {
                    k_mg_attn_tc<1, 0, 0><<<ga, 128, 0, st>>>(
                        qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_bf, 1, pos0_fixed, n_grid, nullptr, glb_cap, slot_fixed);
                } else if (opt.kv_fp4) {
                    k_mg_attn_tc<0, 1, 0><<<ga, 128, 0, st>>>(
                        qkvg, nullptr, nullptr, L.Kc_q, L.Kc_s, L.Vc_q, L.Vc_s,
                        nullptr, nullptr, nullptr, h_bf, 1, pos0_fixed, n_grid, nullptr, glb_cap, slot_fixed);
                } else {
                    k_mg_attn_tc<0, 0, 0><<<ga, 128, 0, st>>>(
                        qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_bf, 1, pos0_fixed, n_grid, nullptr, glb_cap, slot_fixed);
                }
            } else {
                // Use vectorized uint4 Tensor Core split-K attention for BOTH n=1 and n=2..16 (guarantees 100% bit-identical PLAIN vs DFLASH2!)
                const int nch = L.is_swa ? SWA_CH : ATTN_CH;
                dim3 ga(nch, NKVH, (n_grid + 3) / 4);
                if (L.is_swa) {
                    k_mg_attn_tc<1, 0, 1><<<ga, 128, 0, st>>>(
                        qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                        pm, pl, po, nullptr, nch, pos0_fixed, n_grid, dp, glb_cap, slot_fixed);
                } else if (opt.kv_fp4) {
                    k_mg_attn_tc<0, 1, 1><<<ga, 128, 0, st>>>(
                        qkvg, nullptr, nullptr, L.Kc_q, L.Kc_s, L.Vc_q, L.Vc_s,
                        pm, pl, po, nullptr, nch, pos0_fixed, n_grid, dp, glb_cap, slot_fixed);
                } else {
                    k_mg_attn_tc<0, 0, 1><<<ga, 128, 0, st>>>(
                        qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                        pm, pl, po, nullptr, nch, pos0_fixed, n_grid, dp, glb_cap, slot_fixed);
                }
                k_mg_attn_combine_gate<<<dim3(NQH, n_grid), 128, 0, st>>>(pm, pl, po, qkvg, h_bf, nch, dp);
            }

            // 4. o_proj -> sub
            launch_nvfp4(L.o_proj, h_bf, sub, DIM, n_grid, n_grid, dp, st);

            // 5. Fused post_attention_layernorm + residual add + pre_feedforward_layernorm -> h_bf
            k_postnorm_add_prenorm<<<n_grid, 256, 0, st>>>(
                x, sub, L.post_attn_norm, POST_EPS, L.pre_ffn_norm, RMS_EPS,
                nullptr, h_bf, DIM, /*pre_centered=*/1, dp);

            // 6. MLP gate+up -> gu, SwiGLU -> h_bf, down_proj -> sub
            launch_nvfp4(L.gu, h_bf, gu, 2 * FF, n_grid, n_grid, dp, st);
            k_swiglu_bf16<<<dim3((FF + 255) / 256, n_grid), 256, 0, st>>>(gu, h_bf, FF, dp);
            launch_nvfp4(L.down, h_bf, sub, DIM, n_grid, n_grid, dp, st);

            // 7. post_feedforward_layernorm + residual add (+ fuse next layer's input_layernorm if on same GPU!)
            const bool has_next = (l + 1 < l_end);
            const uint16_t* next_in_norm = has_next ? layers[l + 1].in_norm : nullptr;
            k_postnorm_add_prenorm<<<n_grid, 256, 0, st>>>(
                x, sub, L.post_ffn_norm, POST_EPS, next_in_norm, RMS_EPS,
                nullptr, has_next ? h_bf : nullptr, DIM, /*pre_centered=*/1, dp);

            // Tap residual `x` entering layer `l + 1`!
            if (save_taps && has_next) {
                int tslot = tap_slot_for_layer(l + 1);
                if (tslot >= 0) {
                    if (dev == 0) k_mg_save_tap<<<dim3((DIM + 511) / 512, n_grid), 256, 0, st>>>(x, tap_bf0, tslot, DF_TAPS, n_grid, dp);
                    else          k_mg_save_tap<<<dim3((DIM + 511) / 512, n_grid), 256, 0, st>>>(x, tap_bf1[tslot], 0, 1, n_grid, dp);
                }
            }
        }
    }

    // ---- Run layers [l_begin .. l_end) on device `dev` for heterogeneous continuous batching (B = 1..64)
    void run_layer_range_batch(int dev, int l_begin, int l_end, int B, const BParams* d_bp, cudaStream_t st) {
        if (l_begin >= l_end || B <= 0) return;
        float* x       = (dev == 0) ? x0 : x1;
        uint16_t* h_bf = (dev == 0) ? h_bf0 : h_bf1;
        float* qkvg    = (dev == 0) ? qkvg0 : qkvg1;
        float* gu      = (dev == 0) ? gu0 : gu1;
        float* sub     = (dev == 0) ? sub0 : sub1;
        float* pm      = (dev == 0) ? part_m0 : part_m1;
        float* pl      = (dev == 0) ? part_l0 : part_l1;
        float* po      = (dev == 0) ? part_o0 : part_o1;

        k_rmsnorm<<<B, 256, 0, st>>>(x, layers[l_begin].in_norm, nullptr, h_bf, DIM, RMS_EPS, /*centered=*/1, nullptr);

        // Ensure B * nch <= MAX_VER * ATTN_CH (512) so part_m/l/o fit in zero extra scratch VRAM
        const int glb_nch = std::min(ATTN_CH, std::max(1, (MAX_VER * ATTN_CH) / B));
        const int swa_nch = std::min(SWA_CH,  std::max(1, (MAX_VER * ATTN_CH) / B));

        for (int l = l_begin; l < l_end; l++) {
            const TargetLayer& L = layers[l];

            // 1. Batched QKVG projection
            launch_nvfp4(L.qkvg, h_bf, qkvg, QKV_G_DIM, B, B, nullptr, st);

            // 2. Heterogeneous per-slot QK-norm + RoPE + KV write
            k_mg_qk_prep_batch<<<dim3(NQH + NKVH, B), 64, 0, st>>>(
                qkvg, L.Kc_bf, L.Vc_bf, L.Kc_q, L.Kc_s, L.Vc_q, L.Vc_s,
                L.is_swa ? 1 : 0, opt.kv_fp4, glb_cap, d_bp);

            // 3. Heterogeneous per-slot BF16 Tensor Core Split-K FlashAttention + Gate
            const int nch = L.is_swa ? swa_nch : glb_nch;
            dim3 ga(nch, NKVH, B);
            if (L.is_swa) {
                k_mg_attn_batch_tc<1, 0><<<ga, 128, 0, st>>>(
                    qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                    pm, pl, po, nch, glb_cap, d_bp);
            } else if (opt.kv_fp4) {
                k_mg_attn_batch_tc<0, 1><<<ga, 128, 0, st>>>(
                    qkvg, nullptr, nullptr, L.Kc_q, L.Kc_s, L.Vc_q, L.Vc_s,
                    pm, pl, po, nch, glb_cap, d_bp);
            } else {
                k_mg_attn_batch_tc<0, 0><<<ga, 128, 0, st>>>(
                    qkvg, L.Kc_bf, L.Vc_bf, nullptr, nullptr, nullptr, nullptr,
                    pm, pl, po, nch, glb_cap, d_bp);
            }
            k_mg_attn_combine_gate<<<dim3(NQH, B), 128, 0, st>>>(pm, pl, po, qkvg, h_bf, nch, nullptr);

            // 4. Batched o_proj -> sub
            launch_nvfp4(L.o_proj, h_bf, sub, DIM, B, B, nullptr, st);

            // 5. Fused post_attn_norm + residual + pre_ffn_norm
            k_postnorm_add_prenorm<<<B, 256, 0, st>>>(
                x, sub, L.post_attn_norm, POST_EPS, L.pre_ffn_norm, RMS_EPS,
                nullptr, h_bf, DIM, /*pre_centered=*/1, nullptr);

            // 6. Batched MLP gate+up -> SwiGLU -> down_proj
            launch_nvfp4(L.gu, h_bf, gu, 2 * FF, B, B, nullptr, st);
            k_swiglu_bf16<<<dim3((FF + 255) / 256, B), 256, 0, st>>>(gu, h_bf, FF, nullptr);
            launch_nvfp4(L.down, h_bf, sub, DIM, B, B, nullptr, st);

            // 7. post_ffn_norm + residual (+ fuse next layer's input_layernorm)
            const bool has_next = (l + 1 < l_end);
            const uint16_t* next_in_norm = has_next ? layers[l + 1].in_norm : nullptr;
            k_postnorm_add_prenorm<<<B, 256, 0, st>>>(
                x, sub, L.post_ffn_norm, POST_EPS, next_in_norm, RMS_EPS,
                nullptr, has_next ? h_bf : nullptr, DIM, /*pre_centered=*/1, nullptr);
        }
    }

    // ---- Copy x [ntok, DIM] between GPU 0 and GPU 1
    void copy_x_0_to_1(int ntok) {
        const size_t nb = (size_t)ntok * DIM * sizeof(float);
        if (peer_ok) {
            CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpyPeerAsync(x1, 1, x0, 0, nb, s1));
        } else {
            // Ensure previous GPU 1 H2D from h_x_bounce completed before GPU 0 overwrites it
            CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
            CK(cudaSetDevice(0));
            CK(cudaMemcpyAsync(h_x_bounce, x0, nb, cudaMemcpyDeviceToHost, s0));
            CK(cudaStreamSynchronize(s0));
            CK(cudaSetDevice(1));
            CK(cudaMemcpyAsync(x1, h_x_bounce, nb, cudaMemcpyHostToDevice, s1));
        }
    }

    void copy_x_and_taps_1_to_0(int ntok, bool need_taps) {
        const size_t x_nb = (size_t)ntok * DIM * sizeof(float);
        const size_t t_nb = (size_t)ntok * DIM * sizeof(uint16_t);
        if (peer_ok) {
            CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
            CK(cudaSetDevice(0));
            CK(cudaMemcpyPeerAsync(x0, 0, x1, 1, x_nb, s0));
            if (need_taps) {
                for (int s = 0; s < DF_TAPS; s++) {
                    if (DF_TAP_IDS[s] >= split) {
                        CK(cudaMemcpyPeerAsync(tap_rx0, 0, tap_bf1[s], 1, t_nb, s0));
                        k_mg_place_tap_bf<<<dim3((DIM + 511) / 512, ntok), 256, 0, s0>>>(tap_rx0, tap_bf0, s, ntok, nullptr);
                    }
                }
            }
        } else {
            CK(cudaSetDevice(1));
            CK(cudaMemcpyAsync(h_x_bounce, x1, x_nb, cudaMemcpyDeviceToHost, s1));
            CK(cudaStreamSynchronize(s1));
            CK(cudaSetDevice(0));
            CK(cudaMemcpyAsync(x0, h_x_bounce, x_nb, cudaMemcpyHostToDevice, s0));
            if (need_taps) {
                for (int s = 0; s < DF_TAPS; s++) {
                    if (DF_TAP_IDS[s] >= split) {
                        CK(cudaSetDevice(1));
                        CK(cudaMemcpyAsync(h_tap_bounce, tap_bf1[s], t_nb, cudaMemcpyDeviceToHost, s1));
                        CK(cudaStreamSynchronize(s1));
                        CK(cudaSetDevice(0));
                        CK(cudaMemcpyAsync(tap_rx0, h_tap_bounce, t_nb, cudaMemcpyHostToDevice, s0));
                        k_mg_place_tap_bf<<<dim3((DIM + 511) / 512, ntok), 256, 0, s0>>>(tap_rx0, tap_bf0, s, ntok, nullptr);
                    }
                }
            }
        }
    }

    // ---- Inject `n` consecutive tapped tokens from tap_bf0[src_off .. src_off+n-1] at positions [pos0 .. pos0+n-1] into DFlash-2 SWA ring!
    void dflash_inject(int src_off, int n, int pos0) {
        if (!df_loaded || n <= 0) return;
        CK(cudaSetDevice(0));
        const uint16_t* tap_ptr = tap_bf0 + (size_t)src_off * (DF_TAPS * DIM);
        // 1. fc: [n, 5*DIM] BF16 -> [n, DIM] F32
        {
            if (n <= 16) {
                dim3 g((DIM + 63) / 64, (n + 15) / 16);
                k_nvfp4_mm_tc<64, 16><<<g, 128, 0, s0>>>(df_fc.W, df_fc.S, df_fc.scale2, DIM, DF_TAPS * DIM,
                                                         tap_ptr, df_inj_f, DIM, n, nullptr);
            } else if (n <= 32) {
                dim3 g((DIM + 63) / 64, (n + 31) / 32);
                k_nvfp4_mm_tc<64, 32><<<g, 128, 0, s0>>>(df_fc.W, df_fc.S, df_fc.scale2, DIM, DF_TAPS * DIM,
                                                         tap_ptr, df_inj_f, DIM, n, nullptr);
            } else {
                dim3 g((DIM + 63) / 64, (n + 63) / 64);
                k_nvfp4_mm_tc64_pf<<<g, 256, 0, s0>>>(df_fc.W, df_fc.S, df_fc.scale2, DIM, DF_TAPS * DIM,
                                                      tap_ptr, df_inj_f, DIM, n);
            }
        }
        // 2. hidden_norm (standard weight RMSNorm, eps=1e-5) -> df_inj_bf
        k_rmsnorm<<<n, 256, 0, s0>>>(df_inj_f, df_hidden_norm, nullptr, df_inj_bf, DIM, RMS_EPS, /*centered=*/0, nullptr);

        // 3. For each of 5 DFlash-2 layers: project K+V (first 2048 rows of kvq!), k_norm + RoPE -> SWA-2048 ring
        for (int il = 0; il < DF_NLAY; il++) {
            const DFLayer& DL = df_layers[il];
            NVFP4Mat kv_only = DL.kvq;
            kv_only.rows = 2 * DF_KV_DIM;  // 2048 = [k(1024), v(1024)]
            launch_nvfp4(kv_only, df_inj_bf, df_inj_kv, 2 * DF_KV_DIM, n, n, nullptr, s0);
            k_df_inject_kv<<<dim3(DF_NKVH, n), 64, 0, s0>>>(df_inj_kv, DL.k_norm, DL.Kc_bf, DL.Vc_bf, pos0, n);
        }
    }

    // ---- Record DFlash-2 16-token noise block forward pass (either eager or inside graph capture)
    void record_df_draft_body(cudaStream_t st) {
        // 1. Shared target embed_tokens lookup (raw un-normed unless opt.df_embd_norm=1)
        k_nvfp4_embed<<<DF_BLOCK, 256, 0, st>>>(d_emb_W, d_emb_S, emb_scale2, nullptr, df_x, opt.df_embd_norm, d_df_dp);

        for (int il = 0; il < DF_NLAY; il++) {
            const DFLayer& DL = df_layers[il];
            // Attention block
            k_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, DL.in_norm, df_hn_f, df_h_bf, DIM, RMS_EPS, /*centered=*/0, nullptr);
            k_bf16_mm_tc16<<<dim3((DF_CONV_PROJ + 63) / 64, 1), 128, 0, st>>>(
                DL.attn_conv_proj, DF_CONV_PROJ, DIM, df_h_bf, df_dyn, DF_CONV_PROJ, DF_BLOCK, nullptr);
            k_df_conv<<<dim3((DIM + 255) / 256, DF_BLOCK), 256, 0, st>>>(
                df_hn_f, df_dyn, DL.attn_conv_base, nullptr, df_h_bf, /*side=*/0, DF_BLOCK);

            launch_nvfp4(DL.kvq, df_h_bf, df_kvq, DF_KVQ_DIM, DF_BLOCK, DF_BLOCK, nullptr, st);
            k_df_qk_prep<<<dim3(DF_NQH + DF_NKVH, DF_BLOCK), 64, 0, st>>>(
                df_kvq, DL.q_norm, DL.k_norm, df_bk, df_bv, 0, DF_BLOCK, d_df_dp);
            k_df_attn<<<dim3(DF_NKVH, DF_BLOCK), 128, 0, st>>>(
                df_kvq, DL.Kc_bf, DL.Vc_bf, df_bk, df_bv, df_h_bf, 0, DF_BLOCK, d_df_dp);

            launch_nvfp4(DL.o_proj, df_h_bf, df_sub, DIM, DF_BLOCK, DF_BLOCK, nullptr, st);
            k_df_conv<<<dim3((DIM + 255) / 256, DF_BLOCK), 256, 0, st>>>(
                df_sub, df_dyn, DL.attn_conv_base, df_sub2, nullptr, /*side=*/1, DF_BLOCK);
            k_add_inplace<<<(DF_BLOCK * DIM + 255) / 256, 256, 0, st>>>(df_x, df_sub2, DF_BLOCK * DIM);

            // MLP block
            k_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, DL.post_attn_norm, df_hn_f, df_h_bf, DIM, RMS_EPS, /*centered=*/0, nullptr);
            k_bf16_mm_tc16<<<dim3((DF_CONV_PROJ + 63) / 64, 1), 128, 0, st>>>(
                DL.mlp_conv_proj, DF_CONV_PROJ, DIM, df_h_bf, df_dyn, DF_CONV_PROJ, DF_BLOCK, nullptr);
            k_df_conv<<<dim3((DIM + 255) / 256, DF_BLOCK), 256, 0, st>>>(
                df_hn_f, df_dyn, DL.mlp_conv_base, nullptr, df_h_bf, /*side=*/0, DF_BLOCK);

            launch_nvfp4(DL.gu, df_h_bf, df_gu, 2 * FF, DF_BLOCK, DF_BLOCK, nullptr, st);
            k_swiglu_bf16<<<dim3((FF + 255) / 256, DF_BLOCK), 256, 0, st>>>(df_gu, df_h_bf, FF, nullptr);
            launch_nvfp4(DL.down, df_h_bf, df_sub, DIM, DF_BLOCK, DF_BLOCK, nullptr, st);
            k_df_conv<<<dim3((DIM + 255) / 256, DF_BLOCK), 256, 0, st>>>(
                df_sub, df_dyn, DL.mlp_conv_base, df_sub2, nullptr, /*side=*/1, DF_BLOCK);
            k_add_inplace<<<(DF_BLOCK * DIM + 255) / 256, 256, 0, st>>>(df_x, df_sub2, DF_BLOCK * DIM);
        }

        // Final norm -> df_h_bf (used for BOTH selector hidden_projection TC16 AND target lm_head!)
        k_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, df_final_norm, nullptr, df_h_bf, DIM, RMS_EPS, /*centered=*/0, nullptr);
        k_bf16_mm_tc16<<<dim3((DF_SEL_RANK + 63) / 64, 1), 128, 0, st>>>(
            df_sel_hidden, DF_SEL_RANK, DIM, df_h_bf, df_gate, DF_SEL_RANK, DF_BLOCK, nullptr);
        dim3 g_lm((VOCAB + 63) / 64, 1);
        k_nvfp4_mm_tc<64, 16><<<g_lm, 128, 0, st>>>(lm_head.W, lm_head.S, lm_head.scale2, VOCAB, DIM,
                                                    df_h_bf, logits0, VOCAB, DF_BLOCK, nullptr);
        k_mg_topk<<<DF_BLOCK, 1024, 0, st>>>(logits0, df_cids, df_cvals, DF_SEL_TOPK, opt.df_softcap_mode, DF_BLOCK, nullptr);
    }

    // ---- Capture CUDA graphs for n=1, verify (n=2..16), and DFlash-2 draft (16)
    void capture_graphs() {
        if (!opt.use_graphs || graphs_ready) return;
        destroy_graphs();

        // Initialize d_dp0 / d_dp1 with safe dummy values (pos=0, ntok=1, slot=0, tok=0) before capture
        DParams dummy{};
        dummy.pos = 0;
        dummy.ntok = 1;
        dummy.df_ctx_len = 0;
        dummy.slot_id = 0;
        for (int i = 0; i < MAX_VER; i++) dummy.toks[i] = 0;
        CK(cudaSetDevice(0)); CK(cudaMemcpy(d_dp0, &dummy, sizeof(DParams), cudaMemcpyHostToDevice));
        if (split < NLAY) { CK(cudaSetDevice(1)); CK(cudaMemcpy(d_dp1, &dummy, sizeof(DParams), cudaMemcpyHostToDevice)); }

        auto cap = [](int dev, cudaStream_t st, cudaGraphExec_t* out, auto&& fn) {
            CK(cudaSetDevice(dev));
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            fn();
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(out, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
        };

        // 1. Single-token decode graphs (n = 1)
        cap(0, s0, &g0_n1_pre, [&]() {
            k_nvfp4_embed<<<1, 256, 0, s0>>>(d_emb_W, d_emb_S, emb_scale2, nullptr, x0, 1, d_dp0);
            run_layer_range(0, 0, split, 1, 0, d_dp0, df_loaded, false, s0);
        });
        if (split < NLAY) {
            cap(1, s1, &g1_n1_mid, [&]() {
                run_layer_range(1, split, NLAY, 1, 0, d_dp1, df_loaded, false, s1);
            });
        }
        cap(0, s0, &g0_n1_post, [&]() {
            k_rmsnorm<<<1, 256, 0, s0>>>(x0, d_final_norm, nullptr, h_bf0, DIM, RMS_EPS, /*centered=*/0, d_dp0);
            launch_nvfp4(lm_head, h_bf0, logits0, VOCAB, 1, 1, d_dp0, s0);
            k_mg_logit_softcap_argmax<<<1, 1024, 0, s0>>>(logits0, d_amax0, 1, 1, d_dp0);
        });

        // 2. Multi-token verify graphs (n = 2..16, dynamically masked by d_dp->ntok!)
        cap(0, s0, &g0_v_pre, [&]() {
            k_nvfp4_embed<<<MAX_VER, 256, 0, s0>>>(d_emb_W, d_emb_S, emb_scale2, nullptr, x0, 1, d_dp0);
            run_layer_range(0, 0, split, MAX_VER, 0, d_dp0, df_loaded, false, s0);
        });
        if (split < NLAY) {
            cap(1, s1, &g1_v_mid, [&]() {
                run_layer_range(1, split, NLAY, MAX_VER, 0, d_dp1, df_loaded, false, s1);
            });
        }
        cap(0, s0, &g0_v_post, [&]() {
            k_rmsnorm<<<MAX_VER, 256, 0, s0>>>(x0, d_final_norm, nullptr, h_bf0, DIM, RMS_EPS, /*centered=*/0, d_dp0);
            launch_nvfp4(lm_head, h_bf0, logits0, VOCAB, MAX_VER, MAX_VER, d_dp0, s0);
            k_mg_logit_softcap_argmax<<<MAX_VER, 1024, 0, s0>>>(logits0, d_amax0, 1, MAX_VER, d_dp0);
        });

        // 3. DFlash-2 16-token draft graph
        if (df_loaded) {
            dummy.ntok = DF_BLOCK;
            CK(cudaSetDevice(0)); CK(cudaMemcpy(d_df_dp, &dummy, sizeof(DParams), cudaMemcpyHostToDevice));
            cap(0, s0, &g_df_draft, [&]() { record_df_draft_body(s0); });
        }

        graphs_ready = true;
    }

    void destroy_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(g0_n1_pre); clr(g1_n1_mid); clr(g0_n1_post);
        clr(g0_v_pre);  clr(g1_v_mid);  clr(g0_v_post);
        clr(g_df_draft);
        graphs_ready = false;
    }

    // ---- Run target forward for n = 1..16 tokens starting at `pos` (populates logits0[0..n-1] softcapped + d_amax0[0..n-1] + tap_bf0[0..n-1])
    double prof_g0_pre = 0, prof_c01 = 0, prof_g1 = 0, prof_c10 = 0, prof_g0_post = 0;
    double prof_df_draft = 0, prof_df_sel = 0, prof_df_inj = 0;
    int prof_steps = 0;

    void forward_target_step(const int* toks, int n, int pos, int slot = 0) {
        h_dp_pin->pos = pos;
        h_dp_pin->ntok = n;
        h_dp_pin->df_ctx_len = pos;
        h_dp_pin->slot_id = slot;
        for (int i = 0; i < n; i++) h_dp_pin->toks[i] = std::max(0, std::min(VOCAB - 1, toks[i]));
        for (int i = n; i < MAX_VER; i++) h_dp_pin->toks[i] = 0;

        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(d_dp0, h_dp_pin, sizeof(DParams), cudaMemcpyHostToDevice, s0));
        if (split < NLAY) {
            CK(cudaSetDevice(1));
            CK(cudaMemcpyAsync(d_dp1, h_dp_pin, sizeof(DParams), cudaMemcpyHostToDevice, s1));
        }

        const bool pr = (opt.verbose >= 2);
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        double t0 = pr ? now_ms() : 0.0;

        if (graphs_ready) {
            const bool is1 = (n == 1);
            CK(cudaSetDevice(0));
            CK(cudaGraphLaunch(is1 ? g0_n1_pre : g0_v_pre, s0));
            if (pr) { CK(cudaStreamSynchronize(s0)); double t1 = now_ms(); prof_g0_pre += t1 - t0; t0 = t1; }
            if (split < NLAY) {
                copy_x_0_to_1(n);
                if (pr) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1)); double t1 = now_ms(); prof_c01 += t1 - t0; t0 = t1; }
                CK(cudaSetDevice(1));
                CK(cudaGraphLaunch(is1 ? g1_n1_mid : g1_v_mid, s1));
                if (pr) { CK(cudaStreamSynchronize(s1)); double t1 = now_ms(); prof_g1 += t1 - t0; t0 = t1; }
                copy_x_and_taps_1_to_0(n, df_loaded);
                if (pr) { CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0)); double t1 = now_ms(); prof_c10 += t1 - t0; t0 = t1; }
            }
            CK(cudaSetDevice(0));
            CK(cudaGraphLaunch(is1 ? g0_n1_post : g0_v_post, s0));
            if (pr) { CK(cudaStreamSynchronize(s0)); double t1 = now_ms(); prof_g0_post += t1 - t0; }
        } else {
            CK(cudaSetDevice(0));
            k_nvfp4_embed<<<n, 256, 0, s0>>>(d_emb_W, d_emb_S, emb_scale2, nullptr, x0, 1, d_dp0);
            run_layer_range(0, 0, split, n, pos, d_dp0, df_loaded, false, s0);
            if (split < NLAY) {
                copy_x_0_to_1(n);
                CK(cudaSetDevice(1));
                run_layer_range(1, split, NLAY, n, pos, d_dp1, df_loaded, false, s1);
                copy_x_and_taps_1_to_0(n, df_loaded);
            }
            CK(cudaSetDevice(0));
            k_rmsnorm<<<n, 256, 0, s0>>>(x0, d_final_norm, nullptr, h_bf0, DIM, RMS_EPS, /*centered=*/0, d_dp0);
            launch_nvfp4(lm_head, h_bf0, logits0, VOCAB, n, n, d_dp0, s0);
            k_mg_logit_softcap_argmax<<<n, 1024, 0, s0>>>(logits0, d_amax0, 1, n, d_dp0);
        }
    }

    // ---- Exact target probability distribution for a single row `t` in logits0[t]
    // Computes truncated & normalized distribution (ids, probs) matching temperature, top_k, top_p!
    void build_target_dist(int t, int topk_stride, const SamplingParams& sp,
                           std::vector<int>& out_ids, std::vector<float>& out_probs) {
        out_ids.clear();
        out_probs.clear();
        const float inv_t = 1.0f / sp.temperature;
        const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;

        if (eff_k <= 64 && topk_stride >= eff_k) {
            // Fast path: top-K already extracted by GPU k_mg_topk into h_topk_ids_pin / h_topk_vals_pin!
            const int* ids = h_topk_ids_pin + t * topk_stride;
            const float* vals = h_topk_vals_pin + t * topk_stride;
            const float mx = vals[0];
            std::vector<float> pr(eff_k);
            float sum = 0.f;
            for (int i = 0; i < eff_k; i++) {
                pr[i] = expf((vals[i] - mx) * inv_t);
                sum += pr[i];
            }
            float inv_s = (sum > 0.f) ? (1.f / sum) : 0.f;
            float cum = 0.f;
            float keep_sum = 0.f;
            for (int i = 0; i < eff_k; i++) {
                const float p = pr[i] * inv_s;
                out_ids.push_back(ids[i]);
                out_probs.push_back(p);
                keep_sum += p;
                cum += p;
                if (sp.top_p < 1.0f && cum >= sp.top_p) break;
            }
            if (keep_sum > 0.f && keep_sum < 1.f) {
                float r = 1.f / keep_sum;
                for (float& v : out_probs) v *= r;
            }
            return;
        }

        // General full-vocab path (top_k == 0 or top_k > 64)
        if (!h_logits_pin) CK(cudaHostAlloc(&h_logits_pin, (size_t)VOCAB * sizeof(float), cudaHostAllocDefault));
        CK(cudaSetDevice(0));
        CK(cudaMemcpy(h_logits_pin, logits0 + (size_t)t * VOCAB, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<std::pair<float, int>> items;
        items.reserve(VOCAB);
        for (int i = 0; i < VOCAB; i++) items.emplace_back(h_logits_pin[i], i);
        if (eff_k < VOCAB) {
            std::nth_element(items.begin(), items.begin() + eff_k, items.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            items.resize(eff_k);
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const float mx = items[0].first;
        double sum = 0.0;
        std::vector<float> pr(items.size());
        for (size_t i = 0; i < items.size(); i++) {
            pr[i] = expf((items[i].first - mx) * inv_t);
            sum += pr[i];
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.f;
        float cum = 0.f, keep_sum = 0.f;
        for (size_t i = 0; i < items.size(); i++) {
            const float p = pr[i] * inv_s;
            out_ids.push_back(items[i].second);
            out_probs.push_back(p);
            keep_sum += p;
            cum += p;
            if (sp.top_p < 1.0f && cum >= sp.top_p) break;
        }
        if (keep_sum > 0.f && keep_sum < 1.f) {
            float r = 1.f / keep_sum;
            for (float& v : out_probs) v *= r;
        }
    }

    int sample_categorical_rng(std::mt19937& rng, const std::vector<int>& ids, const std::vector<float>& probs) {
        if (ids.empty()) return 0;
        std::uniform_real_distribution<float> dist(0.f, 1.f);
        float u = dist(rng);
        float c = 0.f;
        for (size_t i = 0; i < ids.size(); i++) {
            c += probs[i];
            if (u <= c) return ids[i];
        }
        return ids.back();
    }

    // ---- Run DFlash-2 draft block (returns up to `n_draft` <= 15 draft tokens + candidate q distributions)
    void run_dflash_draft(int slot, int anchor_tok, int pos, int n_draft, const SamplingParams& sp, DraftResult* out) {
        out->n_draft = std::max(0, std::min(DF_BLOCK - 1, n_draft));
        if (!df_loaded || out->n_draft <= 0) return;

        h_df_dp_pin->pos = pos;
        h_df_dp_pin->ntok = DF_BLOCK;
        h_df_dp_pin->df_ctx_len = pos;
        h_df_dp_pin->slot_id = slot;
        h_df_dp_pin->toks[0] = std::max(0, std::min(VOCAB - 1, anchor_tok));
        for (int i = 1; i < DF_BLOCK; i++) h_df_dp_pin->toks[i] = DF_MASK_TOK;

        CK(cudaSetDevice(0));
        auto t_df0 = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(d_df_dp, h_df_dp_pin, sizeof(DParams), cudaMemcpyHostToDevice, s0));
        if (graphs_ready && g_df_draft) {
            CK(cudaGraphLaunch(g_df_draft, s0));
        } else {
            record_df_draft_body(s0);
        }
        CK(cudaMemcpyAsync(h_df_cids_pin,  df_cids,  DF_BLOCK * DF_SEL_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(h_df_cvals_pin, df_cvals, DF_BLOCK * DF_SEL_TOPK * sizeof(float), cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(h_df_gate_pin,  df_gate,  DF_BLOCK * DF_SEL_RANK * sizeof(float), cudaMemcpyDeviceToHost, s0));
        CK(cudaStreamSynchronize(s0));
        auto t_df1 = std::chrono::steady_clock::now();
        if (opt.verbose >= 2) prof_df_draft += std::chrono::duration<double, std::milli>(t_df1 - t_df0).count();

        // Walk CandidateSelector on host (< 0.03 ms, 0 GPU VRAM!)
        const bool probabilistic = (sp.temperature > 0.f);
        const float inv_t = probabilistic ? (1.0f / sp.temperature) : 1.0f;
        int prev_tok = anchor_tok;
        float cond[DF_SEL_RANK];
        float scores[DF_SEL_TOPK];
        float probs[DF_SEL_TOPK];
        int order[DF_SEL_TOPK];

        for (int i = 1; i <= out->n_draft; i++) {
            const int* cids = h_df_cids_pin + i * DF_SEL_TOPK;
            const float* unary = h_df_cvals_pin + i * DF_SEL_TOPK;
            const float* gate = h_df_gate_pin + i * DF_SEL_RANK;
            const uint16_t* pred = h_pred_cb.data() + (size_t)prev_tok * DF_SEL_RANK;

            for (int r = 0; r < DF_SEL_RANK; r++) cond[r] = h_bf2f(pred[r]) * gate[r];

            int best_k = 0;
            float best_s = -1e30f;
            for (int k = 0; k < DF_SEL_TOPK; k++) {
                const int cid = cids[k];
                const uint16_t* succ = h_succ_cb.data() + (size_t)cid * DF_SEL_RANK;
                float dot = 0.f;
                for (int r = 0; r < DF_SEL_RANK; r++) dot += cond[r] * h_bf2f(succ[r]);
                float sc = unary[k] + dot;
                if (opt.df_softcap_mode == 1) sc = LOGIT_CAP * tanhf(sc / LOGIT_CAP);
                scores[k] = sc;
                if (sc > best_s || (sc == best_s && cid < cids[best_k])) {
                    best_s = sc;
                    best_k = k;
                }
            }

            int pick_k = best_k;
            if (probabilistic) {
                float sum = 0.f;
                for (int k = 0; k < DF_SEL_TOPK; k++) {
                    probs[k] = expf((scores[k] - best_s) * inv_t);
                    sum += probs[k];
                }
                const float inv_s = (sum > 0.f) ? (1.f / sum) : 0.f;
                for (int k = 0; k < DF_SEL_TOPK; k++) {
                    probs[k] *= inv_s;
                    out->cand_ids[i - 1][k] = cids[k];
                    out->cand_q[i - 1][k] = probs[k];
                    order[k] = k;
                }
                std::sort(order, order + DF_SEL_TOPK, [&](int a, int b) { return cids[a] < cids[b]; });
                std::uniform_real_distribution<float> dist(0.f, 1.f);
                float u = dist(slot_rng_dft[clamp_slot(slot)]);
                float c = 0.f;
                pick_k = best_k;
                for (int j = 0; j < DF_SEL_TOPK; j++) {
                    c += probs[order[j]];
                    if (u <= c) { pick_k = order[j]; break; }
                }
                out->chosen_q[i - 1] = probs[pick_k];
            }
            prev_tok = cids[pick_k];
            out->toks[i - 1] = prev_tok;
        }
    }
};

// ============================================================================
// Engine public API
// ============================================================================

Engine::Engine() : p(new Impl()) {}
Engine::~Engine() { unload(); delete p; }

bool Engine::is_loaded() const { return p->loaded; }
bool Engine::has_dflash() const { return p->df_loaded; }
bool Engine::slot_has_dflash(int slot, int pos) const {
    return p->df_loaded && p->df_owner_valid && p->df_owner_slot == slot && p->df_owner_pos == pos;
}
int Engine::max_ctx() const { return p->opt.max_ctx; }
int Engine::max_slots() const { return p->max_slots; }
int Engine::split_layer() const { return p->split; }
int Engine::num_gpus() const { return p->ngpus; }

void Engine::set_slot_seed(int slot, uint32_t seed) {
    if (p->slot_rng_tgt.empty()) return;
    int s = p->clamp_slot(slot);
    p->slot_rng_tgt[s].seed(seed);
    p->slot_rng_dft[s].seed(seed ^ 0x85ebca6bu);
}

void Engine::set_seed(uint32_t seed) {
    for (int s = 0; s < (int)p->slot_rng_tgt.size(); s++) {
        p->slot_rng_tgt[s].seed(seed + (uint32_t)s * 2654435761u);
        p->slot_rng_dft[s].seed((seed + (uint32_t)s * 2654435761u) ^ 0x85ebca6bu);
    }
}

bool Engine::load(const Options& opt, std::string* err) {
    unload();
    p->opt = opt;
    p->max_slots = std::max(1, std::min(MAX_BATCH, opt.max_slots));
    p->glb_cap   = (opt.max_ctx + MAX_VER + 15) & ~15;
    p->pf_max    = std::max(MAX_BATCH, std::min(512, opt.pf_chunk));
    p->slot_rng_tgt.assign(p->max_slots, std::mt19937(42));
    p->slot_rng_dft.assign(p->max_slots, std::mt19937(42 ^ 0x85ebca6bu));
    p->df_owner_slot = -1;
    p->df_owner_pos = 0;
    p->df_owner_valid = false;

    CK(cudaGetDeviceCount(&p->ngpus));
    if (p->ngpus <= 0) {
        if (err) *err = "No CUDA GPUs detected";
        return false;
    }

    // Check P2P if multi-GPU
    if (p->ngpus >= 2) {
        int c01 = 0, c10 = 0;
        cudaDeviceCanAccessPeer(&c01, 0, 1);
        cudaDeviceCanAccessPeer(&c10, 1, 0);
        if (c01 && c10) {
            cudaSetDevice(0); cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            cudaSetDevice(1); cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                p->peer_ok = true;
            }
            cudaGetLastError();
        }
    }

    CK(cudaSetDevice(0)); CK(cudaStreamCreate(&p->s0));
    if (p->ngpus >= 2) { CK(cudaSetDevice(1)); CK(cudaStreamCreate(&p->s1)); }

    // Open target safetensors
    SafeTensors st;
    if (!st.open(opt.model_dir, err)) return false;

    // Auto-detect DFlash-2 assistant directory if requested
    std::string df_dir = opt.draft_dir;
    if (opt.use_dflash && df_dir.empty()) {
        std::string cand = opt.model_dir;
        while (!cand.empty() && (cand.back() == '/' || cand.back() == '\\')) cand.pop_back();
        cand += "-assistant";
        if (fs::exists(cand + "/model.safetensors")) df_dir = cand;
    }
    SafeTensors st_df;
    bool want_df = opt.use_dflash && !df_dir.empty() && fs::exists(df_dir + "/model.safetensors");
    if (want_df) {
        if (!st_df.open(df_dir, err)) {
            fprintf(stderr, "[mg] warning: failed to open DFlash-2 assistant at %s (%s); continuing without DFlash-2\n",
                    df_dir.c_str(), err ? err->c_str() : "");
            want_df = false;
            if (err) err->clear();
        }
    }

    // 1. Load embed_tokens into zero-copy pinned host RAM (saves 756.5 MB GPU 0 VRAM!)
    {
        const STensor* tw = st.find("model.language_model.embed_tokens.weight");
        const STensor* ts = st.find("model.language_model.embed_tokens.weight_scale");
        const STensor* t2 = st.find("model.language_model.embed_tokens.weight_scale_2");
        if (!tw || !ts || !t2) { if (err) *err = "missing embed_tokens NVFP4 tensors"; unload(); return false; }
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc(&p->h_emb_W, tw->nbytes, cudaHostAllocMapped));
        CK(cudaHostAlloc(&p->h_emb_S, ts->nbytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&p->d_emb_W, p->h_emb_W, 0));
        CK(cudaHostGetDevicePointer(&p->d_emb_S, p->h_emb_S, 0));
        p->pinned_bytes += tw->nbytes + ts->nbytes;
        if (!st.read(*tw, p->h_emb_W, err)) { unload(); return false; }
        if (!st.read(*ts, p->h_emb_S, err)) { unload(); return false; }
        if (!st.read(*t2, &p->emb_scale2, err)) { unload(); return false; }
    }

    // 2. Load final norm and lm_head onto GPU 0
    if (!p->load_bf16(st, "model.language_model.norm.weight", p->a0, &p->d_final_norm, DIM, err)) { unload(); return false; }
    if (!p->load_nvfp4_concat(st, {"lm_head"}, DIM, p->a0, &p->lm_head, err)) { unload(); return false; }

    // 3. Load DFlash-2 onto GPU 0 (+ codebooks in host RAM) if available
    if (want_df) {
        bool ok = true;
        ok = ok && p->load_nvfp4_concat(st_df, {"fc"}, DF_TAPS * DIM, p->a0, &p->df_fc, err);
        ok = ok && p->load_bf16(st_df, "hidden_norm.weight", p->a0, &p->df_hidden_norm, DIM, err);
        ok = ok && p->load_bf16(st_df, "norm.weight", p->a0, &p->df_final_norm, DIM, err);
        ok = ok && p->load_bf16(st_df, "candidate_selector.hidden_projection.weight", p->a0, &p->df_sel_hidden, (size_t)DF_SEL_RANK * DIM, err);
        for (int il = 0; il < DF_NLAY && ok; il++) {
            std::string pre = "layers." + std::to_string(il) + ".";
            DFLayer& DL = p->df_layers[il];
            ok = ok && p->load_bf16(st_df, pre + "input_layernorm.weight", p->a0, &DL.in_norm, DIM, err);
            ok = ok && p->load_bf16(st_df, pre + "post_attention_layernorm.weight", p->a0, &DL.post_attn_norm, DIM, err);
            ok = ok && p->load_bf16(st_df, pre + "self_attn.q_norm.weight", p->a0, &DL.q_norm, DF_HD, err);
            ok = ok && p->load_bf16(st_df, pre + "self_attn.k_norm.weight", p->a0, &DL.k_norm, DF_HD, err);
            ok = ok && p->load_bf16(st_df, pre + "attention_conv.base_kernel", p->a0, &DL.attn_conv_base, (size_t)2 * 2 * DIM, err);
            ok = ok && p->load_bf16(st_df, pre + "attention_conv.kernel_projection.weight", p->a0, &DL.attn_conv_proj, (size_t)DF_CONV_PROJ * DIM, err);
            ok = ok && p->load_bf16(st_df, pre + "mlp_conv.base_kernel", p->a0, &DL.mlp_conv_base, (size_t)2 * 2 * DIM, err);
            ok = ok && p->load_bf16(st_df, pre + "mlp_conv.kernel_projection.weight", p->a0, &DL.mlp_conv_proj, (size_t)DF_CONV_PROJ * DIM, err);
            // Fuse [k_proj(1024), v_proj(1024), q_proj(4096)] so inject uses first 2048 rows and draft uses all 6144 rows!
            ok = ok && p->load_nvfp4_concat(st_df, {pre + "self_attn.k_proj", pre + "self_attn.v_proj", pre + "self_attn.q_proj"}, DIM, p->a0, &DL.kvq, err);
            ok = ok && p->load_nvfp4_concat(st_df, {pre + "self_attn.o_proj"}, Q_DIM, p->a0, &DL.o_proj, err);
            ok = ok && p->load_nvfp4_concat(st_df, {pre + "mlp.gate_proj", pre + "mlp.up_proj"}, DIM, p->a0, &DL.gu, err);
            ok = ok && p->load_nvfp4_concat(st_df, {pre + "mlp.down_proj"}, FF, p->a0, &DL.down, err);
            // SWA-2048 BF16 KV ring
            const size_t kv_nb = (size_t)DF_SWA * DF_KV_DIM * sizeof(uint16_t);
            DL.Kc_bf = (uint16_t*)p->a0.alloc(kv_nb);
            DL.Vc_bf = (uint16_t*)p->a0.alloc(kv_nb);
            if (!DL.Kc_bf || !DL.Vc_bf) { ok = false; if (err) *err = "OOM allocating DFlash-2 KV ring"; }
            else { CK(cudaMemset(DL.Kc_bf, 0, kv_nb)); CK(cudaMemset(DL.Vc_bf, 0, kv_nb)); }
        }
        if (ok) {
            p->h_pred_cb.resize((size_t)VOCAB * DF_SEL_RANK);
            p->h_succ_cb.resize((size_t)VOCAB * DF_SEL_RANK);
            ok = ok && st_df.read_name("candidate_selector.predecessor_codebook", p->h_pred_cb.data(), p->h_pred_cb.size() * 2, err);
            ok = ok && st_df.read_name("candidate_selector.successor_codebook", p->h_succ_cb.data(), p->h_succ_cb.size() * 2, err);
        }
        if (!ok) { unload(); return false; }
        p->df_loaded = true;
    }

    // 4. Allocate GPU 0 scratch buffers BEFORE deciding auto-split so cudaMemGetInfo gives exact remaining VRAM!
    auto alloc_scratch0 = [&]() -> bool {
        const int T = p->pf_max;
        p->x0         = (float*)p->a0.alloc((size_t)T * DIM * 4);
        p->h_bf0      = (uint16_t*)p->a0.alloc((size_t)T * FF * 2);
        p->qkvg0      = (float*)p->a0.alloc((size_t)T * QKV_G_DIM * 4);
        p->gu0        = (float*)p->a0.alloc((size_t)T * 2 * FF * 4);
        p->sub0       = (float*)p->a0.alloc((size_t)T * DIM * 4);
        p->part_m0    = (float*)p->a0.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * 4);
        p->part_l0    = (float*)p->a0.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * 4);
        p->part_o0    = (float*)p->a0.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * HD * 4);
        p->logits0    = (float*)p->a0.alloc((size_t)MAX_VER * VOCAB * 4);
        p->d_amax0    = (int*)p->a0.alloc(MAX_BATCH * sizeof(int));
        p->d_topk_ids0  = (int*)p->a0.alloc(MAX_BATCH * 64 * sizeof(int));
        p->d_topk_vals0 = (float*)p->a0.alloc(MAX_BATCH * 64 * sizeof(float));
        p->d_dp0      = (DParams*)p->a0.alloc(sizeof(DParams));
        p->d_bp0      = (BParams*)p->a0.alloc(sizeof(BParams));
        p->d_toks_pf0 = (int*)p->a0.alloc(T * sizeof(int));
        if (!p->x0 || !p->h_bf0 || !p->qkvg0 || !p->gu0 || !p->sub0 || !p->part_o0 || !p->logits0 || !p->d_dp0 || !p->d_bp0) return false;

        if (p->df_loaded) {
            p->tap_bf0   = (uint16_t*)p->a0.alloc((size_t)T * DF_TAPS * DIM * 2);
            p->tap_rx0   = (uint16_t*)p->a0.alloc((size_t)T * DIM * 2);
            p->df_inj_f  = (float*)p->a0.alloc((size_t)T * DIM * 4);
            p->df_inj_bf = (uint16_t*)p->a0.alloc((size_t)T * DIM * 2);
            p->df_inj_kv = (float*)p->a0.alloc((size_t)T * 2 * DF_KV_DIM * 4);
            p->df_x      = (float*)p->a0.alloc((size_t)DF_BLOCK * DIM * 4);
            p->df_hn_f   = (float*)p->a0.alloc((size_t)DF_BLOCK * DIM * 4);
            p->df_h_bf   = (uint16_t*)p->a0.alloc((size_t)DF_BLOCK * FF * 2);
            p->df_dyn    = (float*)p->a0.alloc((size_t)DF_BLOCK * DF_CONV_PROJ * 4);
            p->df_kvq    = (float*)p->a0.alloc((size_t)DF_BLOCK * DF_KVQ_DIM * 4);
            p->df_bk     = (uint16_t*)p->a0.alloc((size_t)DF_BLOCK * DF_KV_DIM * 2);
            p->df_bv     = (uint16_t*)p->a0.alloc((size_t)DF_BLOCK * DF_KV_DIM * 2);
            p->df_sub    = (float*)p->a0.alloc((size_t)DF_BLOCK * DIM * 4);
            p->df_sub2   = (float*)p->a0.alloc((size_t)DF_BLOCK * DIM * 4);
            p->df_gu     = (float*)p->a0.alloc((size_t)DF_BLOCK * 2 * FF * 4);
            p->df_gate   = (float*)p->a0.alloc((size_t)DF_BLOCK * DF_SEL_RANK * 4);
            p->df_cids   = (int*)p->a0.alloc((size_t)DF_BLOCK * DF_SEL_TOPK * sizeof(int));
            p->df_cvals  = (float*)p->a0.alloc((size_t)DF_BLOCK * DF_SEL_TOPK * sizeof(float));
            p->d_df_dp   = (DParams*)p->a0.alloc(sizeof(DParams));
            if (!p->tap_bf0 || !p->df_inj_kv || !p->df_gu || !p->d_df_dp) return false;
        }
        return true;
    };
    if (!alloc_scratch0()) { if (err) *err = "GPU 0 OOM allocating scratch buffers"; unload(); return false; }

    // 5. Decide optimal layer split (maximize GPU 0 layers while keeping safe VRAM headroom!)
    auto layer_vram_bytes = [&](int l) -> size_t {
        // Weights: qkvg(8704*6656) + o(6656*4096) + gu(39936*6656) + down(6656*19968)
        // NVFP4 = 0.5625 B/elem (0.5B data + 0.0625B scale)
        const size_t w_elems = (size_t)QKV_G_DIM * DIM + (size_t)DIM * Q_DIM + (size_t)(2 * FF) * DIM + (size_t)DIM * FF;
        const size_t w_nb = (w_elems / 2) + (w_elems / 16) + 4 * DIM * 2 + 65536;
        const bool is_swa = (l % 4 != 3);
        size_t kv_nb = 0;
        if (is_swa) {
            kv_nb = 2ULL * p->max_slots * SWA_RING * KV_DIM * 2;  // 4.19 MB/slot fixed
        } else if (opt.kv_fp4) {
            kv_nb = 2ULL * p->max_slots * p->glb_cap * ((KV_DIM / 2) + (KV_DIM / 16));  // 288 B/tok/slot
        } else {
            kv_nb = 2ULL * p->max_slots * p->glb_cap * KV_DIM * 2;  // 1024 B/tok/slot
        }
        return w_nb + kv_nb;
    };

    if (p->ngpus == 1) {
        p->split = NLAY;
    } else if (opt.gpu0_layers >= 0) {
        p->split = std::max(0, std::min(NLAY, opt.gpu0_layers));
    } else {
        CK(cudaSetDevice(0));
        size_t free0 = 0, tot0 = 0;
        CK(cudaMemGetInfo(&free0, &tot0));
        // Reserve ~450 MiB headroom on GPU 0 (WDDM display/CUDA graph safety) to maximize RTX 5070 Ti layers!
        const size_t reserve0 = 450ULL * 1024 * 1024;
        size_t budget0 = (free0 > reserve0) ? (free0 - reserve0) : 0;
        size_t acc = 0;
        int n0 = 0;
        for (int l = 0; l < NLAY; l++) {
            size_t need = layer_vram_bytes(l);
            if (acc + need <= budget0) { acc += need; n0++; }
            else break;
        }
        p->split = n0;
    }

    // Allocate GPU 1 scratch if split < NLAY
    if (p->split < NLAY) {
        const int T = p->pf_max;
        p->x1      = (float*)p->a1.alloc((size_t)T * DIM * 4);
        p->h_bf1   = (uint16_t*)p->a1.alloc((size_t)T * FF * 2);
        p->qkvg1   = (float*)p->a1.alloc((size_t)T * QKV_G_DIM * 4);
        p->gu1     = (float*)p->a1.alloc((size_t)T * 2 * FF * 4);
        p->sub1    = (float*)p->a1.alloc((size_t)T * DIM * 4);
        p->part_m1 = (float*)p->a1.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * 4);
        p->part_l1 = (float*)p->a1.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * 4);
        p->part_o1 = (float*)p->a1.alloc((size_t)MAX_VER * NKVH * ATTN_CH * GQA * HD * 4);
        p->d_dp1   = (DParams*)p->a1.alloc(sizeof(DParams));
        p->d_bp1   = (BParams*)p->a1.alloc(sizeof(BParams));
        if (!p->x1 || !p->h_bf1 || !p->qkvg1 || !p->gu1 || !p->sub1 || !p->part_o1 || !p->d_dp1 || !p->d_bp1) {
            if (err) *err = "GPU 1 OOM allocating scratch buffers";
            unload();
            return false;
        }
        if (p->df_loaded) {
            for (int s = 0; s < DF_TAPS; s++) {
                if (DF_TAP_IDS[s] >= p->split) {
                    p->tap_bf1[s] = (uint16_t*)p->a1.alloc((size_t)T * DIM * 2);
                    if (!p->tap_bf1[s]) { if (err) *err = "GPU 1 OOM allocating tap buffer"; unload(); return false; }
                }
            }
        }
    }

    // Allocate small pinned host transfer buffers
    CK(cudaSetDevice(0));
    CK(cudaHostAlloc(&p->h_x_bounce, (size_t)p->pf_max * DIM * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_tap_bounce, (size_t)p->pf_max * DIM * sizeof(uint16_t), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_dp_pin, sizeof(DParams), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_bp_pin, sizeof(BParams), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_amax_pin, MAX_BATCH * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_topk_ids_pin, MAX_BATCH * 64 * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_topk_vals_pin, MAX_BATCH * 64 * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_df_dp_pin, sizeof(DParams), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_df_cids_pin, DF_BLOCK * DF_SEL_TOPK * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_df_cvals_pin, DF_BLOCK * DF_SEL_TOPK * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc(&p->h_df_gate_pin, DF_BLOCK * DF_SEL_RANK * sizeof(float), cudaHostAllocDefault));

    // 6. Load all 52 target layers across GPU 0 [0..split-1] and GPU 1 [split..51]
    for (int l = 0; l < NLAY; l++) {
        const int dev = (l < p->split) ? 0 : 1;
        DevArena& ar = (dev == 0) ? p->a0 : p->a1;
        TargetLayer& L = p->layers[l];
        L.dev = dev;
        L.is_swa = (l % 4 != 3);
        const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";

        bool ok = true;
        ok = ok && p->load_bf16(st, pre + "input_layernorm.weight", ar, &L.in_norm, DIM, err);
        ok = ok && p->load_bf16(st, pre + "post_attention_layernorm.weight", ar, &L.post_attn_norm, DIM, err);
        ok = ok && p->load_bf16(st, pre + "pre_feedforward_layernorm.weight", ar, &L.pre_ffn_norm, DIM, err);
        ok = ok && p->load_bf16(st, pre + "post_feedforward_layernorm.weight", ar, &L.post_ffn_norm, DIM, err);
        ok = ok && p->load_nvfp4_concat(st, {pre + "self_attn.q_proj", pre + "self_attn.k_proj",
                                             pre + "self_attn.v_proj", pre + "self_attn.gate_proj"}, DIM, ar, &L.qkvg, err);
        ok = ok && p->load_nvfp4_concat(st, {pre + "self_attn.o_proj"}, Q_DIM, ar, &L.o_proj, err);
        ok = ok && p->load_nvfp4_concat(st, {pre + "mlp.gate_proj", pre + "mlp.up_proj"}, DIM, ar, &L.gu, err);
        ok = ok && p->load_nvfp4_concat(st, {pre + "mlp.down_proj"}, FF, ar, &L.down, err);
        if (!ok) { unload(); return false; }

        // Allocate multi-slot KV cache
        CK(cudaSetDevice(dev));
        if (L.is_swa) {
            const size_t nb = (size_t)p->max_slots * SWA_RING * KV_DIM * sizeof(uint16_t);
            L.Kc_bf = (uint16_t*)ar.alloc(nb);
            L.Vc_bf = (uint16_t*)ar.alloc(nb);
            if (!L.Kc_bf || !L.Vc_bf) { if (err) *err = "OOM allocating SWA KV cache at layer " + std::to_string(l); unload(); return false; }
            CK(cudaMemset(L.Kc_bf, 0, nb));
            CK(cudaMemset(L.Vc_bf, 0, nb));
        } else if (opt.kv_fp4) {
            const size_t qnb = (size_t)p->max_slots * p->glb_cap * (KV_DIM / 2);
            const size_t snb = (size_t)p->max_slots * p->glb_cap * (KV_DIM / 16);
            L.Kc_q = (uint8_t*)ar.alloc(qnb);
            L.Kc_s = (uint8_t*)ar.alloc(snb);
            L.Vc_q = (uint8_t*)ar.alloc(qnb);
            L.Vc_s = (uint8_t*)ar.alloc(snb);
            if (!L.Kc_q || !L.Kc_s || !L.Vc_q || !L.Vc_s) {
                if (err) *err = "OOM allocating NVFP4 global KV cache at layer " + std::to_string(l);
                unload();
                return false;
            }
        } else {
            const size_t nb = (size_t)p->max_slots * p->glb_cap * KV_DIM * sizeof(uint16_t);
            L.Kc_bf = (uint16_t*)ar.alloc(nb);
            L.Vc_bf = (uint16_t*)ar.alloc(nb);
            if (!L.Kc_bf || !L.Vc_bf) {
                if (err) *err = "OOM allocating BF16 global KV cache at layer " + std::to_string(l);
                unload();
                return false;
            }
        }
    }

    p->loaded = true;
    p->capture_graphs();

    if (opt.verbose) {
        Info inf = info();
        fprintf(stderr,
                "[mg] loaded Muse Glimmer 1.5 NVFP4: %d GPU(s), split=%d/%d layers, max_ctx=%d, max_slots=%d, kv=%s, dflash2=%s, graphs=%s\n"
                "[mg] VRAM: GPU0=%zu MiB, GPU1=%zu MiB, pinned_host=%zu MiB, p2p=%d\n",
                inf.num_gpus, inf.gpu0_layers, inf.gpu1_layers, inf.max_ctx, inf.max_slots,
                opt.kv_fp4 ? "NVFP4(3744 B/tok)" : "BF16(13312 B/tok)",
                p->df_loaded ? "ON" : "OFF",
                p->graphs_ready ? "ON" : "OFF",
                inf.gpu0_vram_mb, inf.gpu1_vram_mb, inf.host_pinned_mb, p->peer_ok ? 1 : 0);
    }
    return true;
}

void Engine::unload() {
    if (!p) return;
    p->destroy_graphs();
    if (p->s0) { cudaSetDevice(0); cudaStreamSynchronize(p->s0); cudaStreamDestroy(p->s0); p->s0 = nullptr; }
    if (p->s1) { cudaSetDevice(1); cudaStreamSynchronize(p->s1); cudaStreamDestroy(p->s1); p->s1 = nullptr; }
    p->a0.free_all();
    p->a1.free_all();
    auto fh = [](auto*& ptr) { if (ptr) { cudaFreeHost(ptr); ptr = nullptr; } };
    fh(p->h_emb_W); fh(p->h_emb_S); p->d_emb_W = nullptr; p->d_emb_S = nullptr;
    fh(p->h_x_bounce); fh(p->h_tap_bounce); fh(p->h_dp_pin); fh(p->h_bp_pin);
    fh(p->h_amax_pin); fh(p->h_topk_ids_pin); fh(p->h_topk_vals_pin); fh(p->h_logits_pin);
    fh(p->h_df_dp_pin); fh(p->h_df_cids_pin); fh(p->h_df_cvals_pin); fh(p->h_df_gate_pin);
    p->h_pred_cb.clear(); p->h_pred_cb.shrink_to_fit();
    p->h_succ_cb.clear(); p->h_succ_cb.shrink_to_fit();
    p->pinned_bytes = 0;
    p->df_loaded = false;
    p->loaded = false;
    for (int l = 0; l < NLAY; l++) p->layers[l] = TargetLayer{};
    for (int il = 0; il < DF_NLAY; il++) p->df_layers[il] = DFLayer{};
    for (int s = 0; s < DF_TAPS; s++) p->tap_bf1[s] = nullptr;
}

void Engine::reset_slot(int slot) {
    if (!p->loaded) return;
    slot = p->clamp_slot(slot);
    const size_t swa_off = (size_t)slot * SWA_RING * KV_DIM;
    const size_t nb = (size_t)SWA_RING * KV_DIM * sizeof(uint16_t);
    for (int l = 0; l < NLAY; l++) {
        if (p->layers[l].is_swa && p->layers[l].Kc_bf) {
            CK(cudaSetDevice(p->layers[l].dev));
            cudaStream_t st = (p->layers[l].dev == 0) ? p->s0 : p->s1;
            CK(cudaMemsetAsync(p->layers[l].Kc_bf + swa_off, 0, nb, st));
            CK(cudaMemsetAsync(p->layers[l].Vc_bf + swa_off, 0, nb, st));
        }
    }
    if (p->df_loaded && p->df_owner_slot == slot) {
        p->df_owner_valid = false;
        p->df_owner_pos = 0;
        CK(cudaSetDevice(0));
        const size_t df_nb = (size_t)DF_SWA * DF_KV_DIM * sizeof(uint16_t);
        for (int il = 0; il < DF_NLAY; il++) {
            CK(cudaMemsetAsync(p->df_layers[il].Kc_bf, 0, df_nb, p->s0));
            CK(cudaMemsetAsync(p->df_layers[il].Vc_bf, 0, df_nb, p->s0));
        }
    }
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
    if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
}

void Engine::reset() {
    if (!p->loaded) return;
    p->prof_g0_pre = p->prof_c01 = p->prof_g1 = p->prof_c10 = p->prof_g0_post = 0;
    p->prof_df_draft = p->prof_df_sel = p->prof_df_inj = 0;
    p->prof_steps = 0;
    p->df_owner_slot = -1;
    p->df_owner_pos = 0;
    p->df_owner_valid = false;
    // Zero all SWA rings for determinism (global KV is always addressed causally [0..pos])
    for (int l = 0; l < NLAY; l++) {
        if (p->layers[l].is_swa && p->layers[l].Kc_bf) {
            CK(cudaSetDevice(p->layers[l].dev));
            const size_t nb = (size_t)p->max_slots * SWA_RING * KV_DIM * sizeof(uint16_t);
            CK(cudaMemsetAsync(p->layers[l].Kc_bf, 0, nb, p->layers[l].dev == 0 ? p->s0 : p->s1));
            CK(cudaMemsetAsync(p->layers[l].Vc_bf, 0, nb, p->layers[l].dev == 0 ? p->s0 : p->s1));
        }
    }
    if (p->df_loaded) {
        CK(cudaSetDevice(0));
        const size_t nb = (size_t)DF_SWA * DF_KV_DIM * sizeof(uint16_t);
        for (int il = 0; il < DF_NLAY; il++) {
            CK(cudaMemsetAsync(p->df_layers[il].Kc_bf, 0, nb, p->s0));
            CK(cudaMemsetAsync(p->df_layers[il].Vc_bf, 0, nb, p->s0));
        }
    }
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
    if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
}

void Engine::fork_slot(int src_slot, int dst_slot, int n_prefix) {
    if (!p->loaded || n_prefix <= 0) return;
    src_slot = p->clamp_slot(src_slot);
    dst_slot = p->clamp_slot(dst_slot);
    if (src_slot == dst_slot) return;
    n_prefix = std::min(n_prefix, p->opt.max_ctx);
    if (p->df_owner_slot == dst_slot) p->df_owner_valid = false;

    const int n_swa = std::min(n_prefix, SWA_WIN);
    const int p0 = n_prefix - n_swa;
    const int r0 = p0 & SWA_MASK;
    const int first = std::min(n_swa, SWA_RING - r0);
    const int second = n_swa - first;
    const size_t swa_row_nb = (size_t)KV_DIM * sizeof(uint16_t);

    for (int l = 0; l < NLAY; l++) {
        TargetLayer& L = p->layers[l];
        CK(cudaSetDevice(L.dev));
        cudaStream_t st = (L.dev == 0) ? p->s0 : p->s1;
        if (L.is_swa) {
            const size_t s_off = (size_t)src_slot * SWA_RING * KV_DIM;
            const size_t d_off = (size_t)dst_slot * SWA_RING * KV_DIM;
            auto copy_ring = [&](uint16_t* base) {
                CK(cudaMemcpyAsync(base + d_off + (size_t)r0 * KV_DIM,
                                   base + s_off + (size_t)r0 * KV_DIM,
                                   (size_t)first * swa_row_nb, cudaMemcpyDeviceToDevice, st));
                if (second > 0) {
                    CK(cudaMemcpyAsync(base + d_off, base + s_off,
                                       (size_t)second * swa_row_nb, cudaMemcpyDeviceToDevice, st));
                }
            };
            copy_ring(L.Kc_bf);
            copy_ring(L.Vc_bf);
        } else if (p->opt.kv_fp4) {
            const size_t sq = (size_t)src_slot * p->glb_cap * (KV_DIM / 2);
            const size_t dq = (size_t)dst_slot * p->glb_cap * (KV_DIM / 2);
            const size_t ss = (size_t)src_slot * p->glb_cap * (KV_DIM / 16);
            const size_t ds = (size_t)dst_slot * p->glb_cap * (KV_DIM / 16);
            const size_t qnb = (size_t)n_prefix * (KV_DIM / 2);
            const size_t snb = (size_t)n_prefix * (KV_DIM / 16);
            CK(cudaMemcpyAsync(L.Kc_q + dq, L.Kc_q + sq, qnb, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(L.Kc_s + ds, L.Kc_s + ss, snb, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(L.Vc_q + dq, L.Vc_q + sq, qnb, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(L.Vc_s + ds, L.Vc_s + ss, snb, cudaMemcpyDeviceToDevice, st));
        } else {
            const size_t sb = (size_t)src_slot * p->glb_cap * KV_DIM;
            const size_t db = (size_t)dst_slot * p->glb_cap * KV_DIM;
            const size_t nb = (size_t)n_prefix * KV_DIM * sizeof(uint16_t);
            CK(cudaMemcpyAsync(L.Kc_bf + db, L.Kc_bf + sb, nb, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(L.Vc_bf + db, L.Vc_bf + sb, nb, cudaMemcpyDeviceToDevice, st));
        }
    }
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
    if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
}

int Engine::prefill(const int* toks, int n, int pos0, const SamplingParams& sp) {
    return prefill_slot(0, toks, n, pos0, sp, true, true);
}

int Engine::prefill_slot(int slot, const int* toks, int n, int pos0, const SamplingParams& sp,
                         bool compute_logits, bool claim_dflash) {
    if (!p->loaded || n <= 0) return -1;
    slot = p->clamp_slot(slot);
    const int pos_end = pos0 + n;
    const int df_keep_start = std::max(pos0, pos_end - DF_SWA);  // DFlash-2 only sees last 2048 positions!

    // Determine whether this prefill cleanly maintains or takes over the DFlash-2 SWA ring
    bool do_df = false;
    if (p->df_loaded && claim_dflash) {
        if (pos0 == 0 || (p->df_owner_valid && p->df_owner_slot == slot && p->df_owner_pos == pos0)) {
            do_df = true;
        } else if (p->df_owner_slot == slot) {
            p->df_owner_valid = false;
        }
    } else if (p->df_owner_slot == slot) {
        p->df_owner_valid = false;
    }

    int off = 0;
    while (off < n) {
        const int cn = std::min(p->pf_max, n - off);
        const int cpos = pos0 + off;
        const bool is_last = (off + cn == n);
        // Only tap & inject chunks overlapping [df_keep_start .. pos_end)
        const int inj_beg = std::max(cpos, df_keep_start);
        const int inj_end = cpos + cn;
        const bool need_tap = do_df && (inj_beg < inj_end);

        if (cn <= 16 && is_last && compute_logits) {
            // Short tail <= 16: use decode/verify path (graph-accelerated!)
            p->forward_target_step(toks + off, cn, cpos, slot);
            if (need_tap) {
                p->dflash_inject(inj_beg - cpos, inj_end - inj_beg, inj_beg);
            }
            if (do_df) {
                p->df_owner_slot = slot;
                p->df_owner_pos = pos_end;
                p->df_owner_valid = true;
            }
            const int last_row = cn - 1;
            if (sp.temperature <= 0.f) {
                CK(cudaSetDevice(0));
                CK(cudaMemcpyAsync(p->h_amax_pin, p->d_amax0, cn * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
                CK(cudaStreamSynchronize(p->s0));
                return p->h_amax_pin[last_row];
            } else {
                const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
                if (eff_k <= 64) {
                    CK(cudaSetDevice(0));
                    k_mg_topk<<<cn, 1024, 0, p->s0>>>(p->logits0, p->d_topk_ids0, p->d_topk_vals0, eff_k, /*softcap_mode=*/0, cn, nullptr);
                    CK(cudaMemcpyAsync(p->h_topk_ids_pin, p->d_topk_ids0, cn * eff_k * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
                    CK(cudaMemcpyAsync(p->h_topk_vals_pin, p->d_topk_vals0, cn * eff_k * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
                    CK(cudaStreamSynchronize(p->s0));
                } else {
                    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
                }
                std::vector<int> ids; std::vector<float> pr;
                p->build_target_dist(last_row, eff_k <= 64 ? eff_k : 0, sp, ids, pr);
                return p->sample_categorical_rng(p->slot_rng_tgt[slot], ids, pr);
            }
        }

        // Batched prefill chunk (cn up to pf_max = 256)
        std::vector<int> clean_toks(cn);
        for (int i = 0; i < cn; i++) clean_toks[i] = std::max(0, std::min(VOCAB - 1, toks[off + i]));
        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(p->d_toks_pf0, clean_toks.data(), cn * sizeof(int), cudaMemcpyHostToDevice, p->s0));
        k_nvfp4_embed<<<cn, 256, 0, p->s0>>>(p->d_emb_W, p->d_emb_S, p->emb_scale2, p->d_toks_pf0, p->x0, 1, nullptr);
        p->run_layer_range(0, 0, p->split, cn, cpos, nullptr, need_tap, /*is_prefill=*/true, p->s0, slot);
        if (p->split < NLAY) {
            p->copy_x_0_to_1(cn);
            CK(cudaSetDevice(1));
            p->run_layer_range(1, p->split, NLAY, cn, cpos, nullptr, need_tap, /*is_prefill=*/true, p->s1, slot);
            if ((is_last && compute_logits) || need_tap) {
                p->copy_x_and_taps_1_to_0(cn, need_tap);
            }
        }
        if (need_tap) {
            p->dflash_inject(inj_beg - cpos, inj_end - inj_beg, inj_beg);
        }

        if (is_last) {
            if (do_df) {
                p->df_owner_slot = slot;
                p->df_owner_pos = pos_end;
                p->df_owner_valid = true;
            }
            if (!compute_logits) {
                CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
                if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
                return -1;
            }
            // Only run final norm + lm_head on the SINGLE last token (cn - 1)!
            CK(cudaSetDevice(0));
            const float* last_x = p->x0 + (size_t)(cn - 1) * DIM;
            k_rmsnorm<<<1, 256, 0, p->s0>>>(last_x, p->d_final_norm, nullptr, p->h_bf0, DIM, RMS_EPS, /*centered=*/0, nullptr);
            p->launch_nvfp4(p->lm_head, p->h_bf0, p->logits0, VOCAB, 1, 1, nullptr, p->s0);
            k_mg_logit_softcap_argmax<<<1, 1024, 0, p->s0>>>(p->logits0, p->d_amax0, 1, 1, nullptr);
            if (sp.temperature <= 0.f) {
                CK(cudaMemcpyAsync(p->h_amax_pin, p->d_amax0, sizeof(int), cudaMemcpyDeviceToHost, p->s0));
                CK(cudaStreamSynchronize(p->s0));
                return p->h_amax_pin[0];
            } else {
                const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
                if (eff_k <= 64) {
                    k_mg_topk<<<1, 1024, 0, p->s0>>>(p->logits0, p->d_topk_ids0, p->d_topk_vals0, eff_k, /*softcap_mode=*/0, 1, nullptr);
                    CK(cudaMemcpyAsync(p->h_topk_ids_pin, p->d_topk_ids0, eff_k * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
                    CK(cudaMemcpyAsync(p->h_topk_vals_pin, p->d_topk_vals0, eff_k * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
                }
                CK(cudaStreamSynchronize(p->s0));
                std::vector<int> ids; std::vector<float> pr;
                p->build_target_dist(0, eff_k <= 64 ? eff_k : 0, sp, ids, pr);
                return p->sample_categorical_rng(p->slot_rng_tgt[slot], ids, pr);
            }
        }
        off += cn;
    }
    return -1;
}

int Engine::decode_one(int tok, int pos, const SamplingParams& sp) {
    return decode_one_slot(0, tok, pos, sp);
}

int Engine::decode_one_slot(int slot, int tok, int pos, const SamplingParams& sp) {
    if (!p->loaded) return -1;
    slot = p->clamp_slot(slot);
    p->forward_target_step(&tok, 1, pos, slot);
    if (p->df_loaded && p->df_owner_valid && p->df_owner_slot == slot && p->df_owner_pos == pos) {
        p->dflash_inject(0, 1, pos);
        p->df_owner_pos = pos + 1;
    } else if (p->df_owner_slot == slot) {
        p->df_owner_valid = false;
    }
    CK(cudaSetDevice(0));
    if (sp.temperature <= 0.f) {
        CK(cudaMemcpyAsync(p->h_amax_pin, p->d_amax0, sizeof(int), cudaMemcpyDeviceToHost, p->s0));
        CK(cudaStreamSynchronize(p->s0));
        return p->h_amax_pin[0];
    }
    const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
    if (eff_k <= 64) {
        k_mg_topk<<<1, 1024, 0, p->s0>>>(p->logits0, p->d_topk_ids0, p->d_topk_vals0, eff_k, /*softcap_mode=*/0, 1, nullptr);
        CK(cudaMemcpyAsync(p->h_topk_ids_pin, p->d_topk_ids0, eff_k * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
        CK(cudaMemcpyAsync(p->h_topk_vals_pin, p->d_topk_vals0, eff_k * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
    }
    CK(cudaStreamSynchronize(p->s0));
    std::vector<int> ids; std::vector<float> pr;
    p->build_target_dist(0, eff_k <= 64 ? eff_k : 0, sp, ids, pr);
    return p->sample_categorical_rng(p->slot_rng_tgt[slot], ids, pr);
}

void Engine::decode_batch(const int* slots, const int* toks, const int* positions, int B,
                          const SamplingParams* sps, int* out_toks) {
    if (!p->loaded || B <= 0 || !slots || !toks || !positions || !sps || !out_toks) return;
    if (B == 1) {
        out_toks[0] = decode_one_slot(slots[0], toks[0], positions[0], sps[0]);
        return;
    }
    B = std::min(B, MAX_BATCH);

    // Prepare heterogeneous BParams on host pinned memory
    p->h_bp_pin->B = B;
    for (int b = 0; b < B; b++) {
        const int s = p->clamp_slot(slots[b]);
        p->h_bp_pin->slots[b] = s;
        p->h_bp_pin->toks[b] = std::max(0, std::min(VOCAB - 1, toks[b]));
        p->h_bp_pin->positions[b] = positions[b];
        if (p->df_owner_slot == s) p->df_owner_valid = false;
    }

    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(p->d_bp0, p->h_bp_pin, sizeof(BParams), cudaMemcpyHostToDevice, p->s0));
    if (p->split < NLAY) {
        CK(cudaSetDevice(1));
        CK(cudaMemcpyAsync(p->d_bp1, p->h_bp_pin, sizeof(BParams), cudaMemcpyHostToDevice, p->s1));
    }

    // 1. Batched embedding + all 52 layers (GPU 0 + optional GPU 1)
    CK(cudaSetDevice(0));
    k_nvfp4_embed<<<B, 256, 0, p->s0>>>(p->d_emb_W, p->d_emb_S, p->emb_scale2, p->d_bp0->toks, p->x0, 1, nullptr);
    p->run_layer_range_batch(0, 0, p->split, B, p->d_bp0, p->s0);
    if (p->split < NLAY) {
        p->copy_x_0_to_1(B);
        CK(cudaSetDevice(1));
        p->run_layer_range_batch(1, p->split, NLAY, B, p->d_bp1, p->s1);
        p->copy_x_and_taps_1_to_0(B, /*need_taps=*/false);
    }

    // 2. Final RMSNorm for all B items -> h_bf0[0..B-1][DIM]
    CK(cudaSetDevice(0));
    k_rmsnorm<<<B, 256, 0, p->s0>>>(p->x0, p->d_final_norm, nullptr, p->h_bf0, DIM, RMS_EPS, /*centered=*/0, nullptr);

    // 3. Chunked LM head + softcap + per-item greedy/stochastic sampling (reuses existing 12.9 MiB logits0!)
    std::vector<int> ids;
    std::vector<float> pr;
    for (int off = 0; off < B; off += MAX_VER) {
        const int cn = std::min(MAX_VER, B - off);
        p->launch_nvfp4(p->lm_head, p->h_bf0 + (size_t)off * DIM, p->logits0, VOCAB, cn, cn, nullptr, p->s0);
        k_mg_logit_softcap_argmax<<<cn, 1024, 0, p->s0>>>(p->logits0, p->d_amax0, 1, cn, nullptr);

        int max_small_k = 0;
        bool any_stoch = false;
        for (int r = 0; r < cn; r++) {
            const SamplingParams& sp = sps[off + r];
            if (sp.temperature > 0.f) {
                any_stoch = true;
                if (sp.top_k > 0 && sp.top_k <= 64) max_small_k = std::max(max_small_k, sp.top_k);
            }
        }
        CK(cudaMemcpyAsync(p->h_amax_pin, p->d_amax0, cn * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
        if (max_small_k > 0) {
            k_mg_topk<<<cn, 1024, 0, p->s0>>>(p->logits0, p->d_topk_ids0, p->d_topk_vals0, max_small_k, 0, cn, nullptr);
            CK(cudaMemcpyAsync(p->h_topk_ids_pin,  p->d_topk_ids0,  cn * max_small_k * sizeof(int),   cudaMemcpyDeviceToHost, p->s0));
            CK(cudaMemcpyAsync(p->h_topk_vals_pin, p->d_topk_vals0, cn * max_small_k * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
        }
        CK(cudaStreamSynchronize(p->s0));

        for (int r = 0; r < cn; r++) {
            const SamplingParams& sp = sps[off + r];
            if (!any_stoch || sp.temperature <= 0.f) {
                out_toks[off + r] = p->h_amax_pin[r];
            } else {
                const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
                p->build_target_dist(r, (eff_k <= 64) ? max_small_k : 0, sp, ids, pr);
                out_toks[off + r] = p->sample_categorical_rng(p->slot_rng_tgt[p->h_bp_pin->slots[off + r]], ids, pr);
            }
        }
    }
}

static inline bool is_eos_tok(int tok, const int* eos_ids, int n_eos) {
    for (int i = 0; i < n_eos; i++) if (tok == eos_ids[i]) return true;
    return false;
}

void Engine::decode_dflash(int anchor_tok, int pos, int n_draft, int max_emit,
                           const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out) {
    decode_dflash_slot(0, anchor_tok, pos, n_draft, max_emit, eos_ids, n_eos, sp, out);
}

void Engine::decode_dflash_slot(int slot, int anchor_tok, int pos, int n_draft, int max_emit,
                                const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out) {
    *out = VerifyOut{};
    if (!p->loaded || max_emit <= 0) return;
    slot = p->clamp_slot(slot);

    const bool df_ready = p->df_loaded && p->df_owner_valid && p->df_owner_slot == slot && p->df_owner_pos == pos;
    const int max_d = df_ready ? std::min({DF_BLOCK - 1, n_draft, max_emit - 1, p->opt.max_ctx - pos - 1}) : 0;
    if (max_d <= 0) {
        int next = decode_one_slot(slot, anchor_tok, pos, sp);
        out->n_commit = 1;
        out->committed[0] = anchor_tok;
        out->next_tok = next;
        if (is_eos_tok(next, eos_ids, n_eos)) {
            out->hit_eos = 1;
            out->n_emit = 0;
        } else {
            out->n_emit = 1;
            out->toks[0] = next;
            out->drafted[0] = 0;
        }
        return;
    }

    // 1. Draft max_d tokens using DFlash-2
    DraftResult dr{};
    p->run_dflash_draft(slot, anchor_tok, pos, max_d, sp, &dr);

    // 2. Verify [anchor_tok, dr.toks[0..max_d-1]] in ONE parallel target forward pass!
    int vtoks[MAX_VER];
    vtoks[0] = anchor_tok;
    for (int i = 0; i < dr.n_draft; i++) vtoks[i + 1] = dr.toks[i];
    const int n_ver = dr.n_draft + 1;
    p->forward_target_step(vtoks, n_ver, pos, slot);

    int acc = 0;
    int bonus = 0;
    bool hit_eos = false;

    if (sp.temperature <= 0.f) {
        // Exact greedy verification (100% bit-identical to plain decode_one!)
        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(p->h_amax_pin, p->d_amax0, n_ver * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
        CK(cudaStreamSynchronize(p->s0));
        while (acc < dr.n_draft && p->h_amax_pin[acc] == dr.toks[acc]) {
            const int tok_ok = dr.toks[acc];
            if (is_eos_tok(tok_ok, eos_ids, n_eos)) {
                bonus = tok_ok;
                hit_eos = true;
                break;
            }
            out->toks[acc] = tok_ok;
            out->drafted[acc] = 1;
            acc++;
            if (acc >= max_emit) break;
        }
        if (!hit_eos) {
            bonus = p->h_amax_pin[acc];
            if (is_eos_tok(bonus, eos_ids, n_eos)) hit_eos = true;
        }
    } else {
        // Exact speculative rejection sampling (Leviathan et al. 2023)
        const int eff_k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
        CK(cudaSetDevice(0));
        if (eff_k <= 64) {
            k_mg_topk<<<n_ver, 1024, 0, p->s0>>>(p->logits0, p->d_topk_ids0, p->d_topk_vals0, eff_k, /*softcap_mode=*/0, n_ver, nullptr);
            CK(cudaMemcpyAsync(p->h_topk_ids_pin, p->d_topk_ids0, n_ver * eff_k * sizeof(int), cudaMemcpyDeviceToHost, p->s0));
            CK(cudaMemcpyAsync(p->h_topk_vals_pin, p->d_topk_vals0, n_ver * eff_k * sizeof(float), cudaMemcpyDeviceToHost, p->s0));
        }
        CK(cudaStreamSynchronize(p->s0));

        std::vector<int> p_ids;
        std::vector<float> p_pr;
        std::uniform_real_distribution<float> udist(0.f, 1.f);
        auto& rng = p->slot_rng_tgt[slot];
        bool rejected = false;

        for (int k = 0; k < dr.n_draft; k++) {
            p->build_target_dist(k, eff_k <= 64 ? eff_k : 0, sp, p_ids, p_pr);
            const int x = dr.toks[k];
            float px = 0.f;
            for (size_t j = 0; j < p_ids.size(); j++) {
                if (p_ids[j] == x) { px = p_pr[j]; break; }
            }
            const float qx = dr.chosen_q[k];
            const float u = udist(rng);
            if (qx > 0.f && u * qx <= px) {
                if (is_eos_tok(x, eos_ids, n_eos)) {
                    bonus = x;
                    hit_eos = true;
                    rejected = true;
                    break;
                }
                out->toks[acc] = x;
                out->drafted[acc] = 1;
                acc++;
                if (acc >= max_emit) {
                    // We reached max_emit on accepted drafts; still compute next_tok at row `acc`
                    p->build_target_dist(acc, eff_k <= 64 ? eff_k : 0, sp, p_ids, p_pr);
                    bonus = p->sample_categorical_rng(rng, p_ids, p_pr);
                    rejected = true;
                    break;
                }
            } else {
                // Sample bonus from normalized residual distribution max(0, p(v) - q(v))!
                std::vector<float> res_pr(p_ids.size(), 0.f);
                float rsum = 0.f;
                for (size_t j = 0; j < p_ids.size(); j++) {
                    const int vid = p_ids[j];
                    float qv = 0.f;
                    for (int c = 0; c < DF_SEL_TOPK; c++) {
                        if (dr.cand_ids[k][c] == vid) { qv = dr.cand_q[k][c]; break; }
                    }
                    const float d = std::max(0.f, p_pr[j] - qv);
                    res_pr[j] = d;
                    rsum += d;
                }
                if (rsum > 1e-12f) {
                    const float inv_r = 1.f / rsum;
                    for (float& v : res_pr) v *= inv_r;
                    bonus = p->sample_categorical_rng(rng, p_ids, res_pr);
                } else {
                    bonus = p->sample_categorical_rng(rng, p_ids, p_pr);
                }
                if (is_eos_tok(bonus, eos_ids, n_eos)) hit_eos = true;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            p->build_target_dist(dr.n_draft, eff_k <= 64 ? eff_k : 0, sp, p_ids, p_pr);
            bonus = p->sample_categorical_rng(rng, p_ids, p_pr);
            if (is_eos_tok(bonus, eos_ids, n_eos)) hit_eos = true;
        }
    }

    // Commit vtoks[0 .. acc] (`acc + 1` input tokens at [pos .. pos + acc])!
    out->n_commit = acc + 1;
    for (int k = 0; k < out->n_commit; k++) out->committed[k] = vtoks[k];
    out->n_acc = acc;
    out->next_tok = bonus;
    out->hit_eos = hit_eos ? 1 : 0;
    if (hit_eos || acc >= max_emit) {
        out->n_emit = acc;
    } else {
        out->toks[acc] = bonus;
        out->drafted[acc] = 0;
        out->n_emit = acc + 1;
    }

    // 3. Inject ONLY the `n_commit` committed positions [pos .. pos + n_commit - 1] into DFlash-2 SWA-2048 ring!
    auto ti0 = std::chrono::steady_clock::now();
    p->dflash_inject(0, out->n_commit, pos);
    p->df_owner_slot = slot;
    p->df_owner_pos = pos + out->n_commit;
    p->df_owner_valid = true;
    if (p->opt.verbose >= 2) {
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
        p->prof_df_inj += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        p->prof_steps++;
        if (p->prof_steps % 20 == 0) {
            const double d = (double)p->prof_steps;
            fprintf(stderr, "[prof avg over %d steps] df_draft=%.2f ms | g0_pre(42L)=%.2f ms | c01=%.2f | g1_mid(10L)=%.2f ms | c10=%.2f | g0_post(lm)=%.2f ms | df_inj=%.2f ms | sum=%.2f ms\n",
                    p->prof_steps, p->prof_df_draft/d, p->prof_g0_pre/d, p->prof_c01/d, p->prof_g1/d, p->prof_c10/d, p->prof_g0_post/d, p->prof_df_inj/d,
                    (p->prof_df_draft + p->prof_g0_pre + p->prof_c01 + p->prof_g1 + p->prof_c10 + p->prof_g0_post + p->prof_df_inj)/d);
        }
    }
}

// ============================================================================
// Prefix-cache Checkpoints & Multi-session RAM State Serialization
// ============================================================================

static size_t swa_active_slots(int pos, int win) {
    return (size_t)std::max(0, std::min(pos, win));
}

size_t Engine::ckpt_bytes(int pos) const {
    if (!p->loaded || pos <= 0) return 0;
    const size_t n_swa = swa_active_slots(pos, SWA_WIN);
    const size_t n_df  = p->df_loaded ? swa_active_slots(pos, DF_SWA) : 0;
    int swa_cnt = 0;
    for (int l = 0; l < NLAY; l++) if (p->layers[l].is_swa) swa_cnt++;
    const size_t target_swa = (size_t)swa_cnt * 2ULL * n_swa * KV_DIM * sizeof(uint16_t);
    const size_t df_swa     = (size_t)(p->df_loaded ? DF_NLAY : 0) * 2ULL * n_df * DF_KV_DIM * sizeof(uint16_t);
    return target_swa + df_swa;
}

static void save_ring_slice(int dev, const uint16_t* d_ring, int ring_sz, int row_elems,
                            int pos, int win, uint8_t*& dst) {
    const int n = std::max(0, std::min(pos, win));
    if (n == 0) return;
    const int p0 = pos - n;
    const int mask = ring_sz - 1;
    const int s0 = p0 & mask;
    const int first = std::min(n, ring_sz - s0);
    const int second = n - first;
    const size_t row_bytes = (size_t)row_elems * sizeof(uint16_t);
    CK(cudaSetDevice(dev));
    CK(cudaMemcpy(dst, d_ring + (size_t)s0 * row_elems, (size_t)first * row_bytes, cudaMemcpyDeviceToHost));
    dst += (size_t)first * row_bytes;
    if (second > 0) {
        CK(cudaMemcpy(dst, d_ring, (size_t)second * row_bytes, cudaMemcpyDeviceToHost));
        dst += (size_t)second * row_bytes;
    }
}

static void load_ring_slice(int dev, uint16_t* d_ring, int ring_sz, int row_elems,
                            int pos, int win, const uint8_t*& src) {
    const int n = std::max(0, std::min(pos, win));
    if (n == 0) return;
    const int p0 = pos - n;
    const int mask = ring_sz - 1;
    const int s0 = p0 & mask;
    const int first = std::min(n, ring_sz - s0);
    const int second = n - first;
    const size_t row_bytes = (size_t)row_elems * sizeof(uint16_t);
    CK(cudaSetDevice(dev));
    CK(cudaMemcpy(d_ring + (size_t)s0 * row_elems, src, (size_t)first * row_bytes, cudaMemcpyHostToDevice));
    src += (size_t)first * row_bytes;
    if (second > 0) {
        CK(cudaMemcpy(d_ring, src, (size_t)second * row_bytes, cudaMemcpyHostToDevice));
        src += (size_t)second * row_bytes;
    }
}

void Engine::ckpt_save(void* dst_v, int pos, int slot) const {
    if (!p->loaded || pos <= 0) return;
    slot = p->clamp_slot(slot);
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
    if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
    uint8_t* dst = (uint8_t*)dst_v;
    const size_t swa_off = (size_t)slot * SWA_RING * KV_DIM;
    for (int l = 0; l < NLAY; l++) {
        const TargetLayer& L = p->layers[l];
        if (!L.is_swa) continue;
        save_ring_slice(L.dev, L.Kc_bf + swa_off, SWA_RING, KV_DIM, pos, SWA_WIN, dst);
        save_ring_slice(L.dev, L.Vc_bf + swa_off, SWA_RING, KV_DIM, pos, SWA_WIN, dst);
    }
    if (p->df_loaded) {
        for (int il = 0; il < DF_NLAY; il++) {
            save_ring_slice(0, p->df_layers[il].Kc_bf, DF_SWA, DF_KV_DIM, pos, DF_SWA, dst);
            save_ring_slice(0, p->df_layers[il].Vc_bf, DF_SWA, DF_KV_DIM, pos, DF_SWA, dst);
        }
    }
}

void Engine::ckpt_load(const void* src_v, int pos, int slot) {
    if (!p->loaded || pos <= 0) return;
    slot = p->clamp_slot(slot);
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(p->s0));
    if (p->split < NLAY) { CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(p->s1)); }
    const uint8_t* src = (const uint8_t*)src_v;
    const size_t swa_off = (size_t)slot * SWA_RING * KV_DIM;
    for (int l = 0; l < NLAY; l++) {
        TargetLayer& L = p->layers[l];
        if (!L.is_swa) continue;
        load_ring_slice(L.dev, L.Kc_bf + swa_off, SWA_RING, KV_DIM, pos, SWA_WIN, src);
        load_ring_slice(L.dev, L.Vc_bf + swa_off, SWA_RING, KV_DIM, pos, SWA_WIN, src);
    }
    if (p->df_loaded) {
        for (int il = 0; il < DF_NLAY; il++) {
            load_ring_slice(0, p->df_layers[il].Kc_bf, DF_SWA, DF_KV_DIM, pos, DF_SWA, src);
            load_ring_slice(0, p->df_layers[il].Vc_bf, DF_SWA, DF_KV_DIM, pos, DF_SWA, src);
        }
        p->df_owner_slot = slot;
        p->df_owner_pos = pos;
        p->df_owner_valid = true;
    }
}

size_t Engine::state_bytes(int pos) const {
    if (!p->loaded || pos <= 0) return 0;
    size_t b = ckpt_bytes(pos);
    int glob_cnt = 0;
    for (int l = 0; l < NLAY; l++) if (!p->layers[l].is_swa) glob_cnt++;
    if (p->opt.kv_fp4) {
        b += (size_t)glob_cnt * 2ULL * pos * ((KV_DIM / 2) + (KV_DIM / 16));
    } else {
        b += (size_t)glob_cnt * 2ULL * pos * KV_DIM * sizeof(uint16_t);
    }
    return b;
}

void Engine::state_save(void* dst_v, int pos, int slot) const {
    if (!p->loaded || pos <= 0) return;
    slot = p->clamp_slot(slot);
    ckpt_save(dst_v, pos, slot);
    uint8_t* dst = (uint8_t*)dst_v + ckpt_bytes(pos);
    const size_t q_off = (size_t)slot * p->glb_cap * (KV_DIM / 2);
    const size_t s_off = (size_t)slot * p->glb_cap * (KV_DIM / 16);
    const size_t b_off = (size_t)slot * p->glb_cap * KV_DIM;
    for (int l = 0; l < NLAY; l++) {
        const TargetLayer& L = p->layers[l];
        if (L.is_swa) continue;
        CK(cudaSetDevice(L.dev));
        if (p->opt.kv_fp4) {
            const size_t qnb = (size_t)pos * (KV_DIM / 2);
            const size_t snb = (size_t)pos * (KV_DIM / 16);
            CK(cudaMemcpy(dst, L.Kc_q + q_off, qnb, cudaMemcpyDeviceToHost)); dst += qnb;
            CK(cudaMemcpy(dst, L.Kc_s + s_off, snb, cudaMemcpyDeviceToHost)); dst += snb;
            CK(cudaMemcpy(dst, L.Vc_q + q_off, qnb, cudaMemcpyDeviceToHost)); dst += qnb;
            CK(cudaMemcpy(dst, L.Vc_s + s_off, snb, cudaMemcpyDeviceToHost)); dst += snb;
        } else {
            const size_t nb = (size_t)pos * KV_DIM * sizeof(uint16_t);
            CK(cudaMemcpy(dst, L.Kc_bf + b_off, nb, cudaMemcpyDeviceToHost)); dst += nb;
            CK(cudaMemcpy(dst, L.Vc_bf + b_off, nb, cudaMemcpyDeviceToHost)); dst += nb;
        }
    }
}

void Engine::state_load(const void* src_v, int pos, int slot) {
    if (!p->loaded || pos <= 0) return;
    slot = p->clamp_slot(slot);
    ckpt_load(src_v, pos, slot);
    const uint8_t* src = (const uint8_t*)src_v + ckpt_bytes(pos);
    const size_t q_off = (size_t)slot * p->glb_cap * (KV_DIM / 2);
    const size_t s_off = (size_t)slot * p->glb_cap * (KV_DIM / 16);
    const size_t b_off = (size_t)slot * p->glb_cap * KV_DIM;
    for (int l = 0; l < NLAY; l++) {
        TargetLayer& L = p->layers[l];
        if (L.is_swa) continue;
        CK(cudaSetDevice(L.dev));
        if (p->opt.kv_fp4) {
            const size_t qnb = (size_t)pos * (KV_DIM / 2);
            const size_t snb = (size_t)pos * (KV_DIM / 16);
            CK(cudaMemcpy(L.Kc_q + q_off, src, qnb, cudaMemcpyHostToDevice)); src += qnb;
            CK(cudaMemcpy(L.Kc_s + s_off, src, snb, cudaMemcpyHostToDevice)); src += snb;
            CK(cudaMemcpy(L.Vc_q + q_off, src, qnb, cudaMemcpyHostToDevice)); src += qnb;
            CK(cudaMemcpy(L.Vc_s + s_off, src, snb, cudaMemcpyHostToDevice)); src += snb;
        } else {
            const size_t nb = (size_t)pos * KV_DIM * sizeof(uint16_t);
            CK(cudaMemcpy(L.Kc_bf + b_off, src, nb, cudaMemcpyHostToDevice)); src += nb;
            CK(cudaMemcpy(L.Vc_bf + b_off, src, nb, cudaMemcpyHostToDevice)); src += nb;
        }
    }
}

Engine::Info Engine::info() const {
    Info inf;
    inf.num_gpus = p->ngpus;
    inf.gpu0_layers = p->split;
    inf.gpu1_layers = NLAY - p->split;
    inf.kv_fp4 = p->opt.kv_fp4;
    inf.has_dflash = p->df_loaded ? 1 : 0;
    inf.max_ctx = p->opt.max_ctx;
    inf.max_slots = p->max_slots;
    inf.gpu0_vram_mb = p->a0.total_bytes / (1024 * 1024);
    inf.gpu1_vram_mb = p->a1.total_bytes / (1024 * 1024);
    inf.host_pinned_mb = (p->pinned_bytes + (p->h_pred_cb.size() + p->h_succ_cb.size()) * 2) / (1024 * 1024);
    return inf;
}

}  // namespace mg
