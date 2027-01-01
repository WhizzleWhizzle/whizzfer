// Whizzfer mg2: Complete Single-GPU 16GB EXL3 Engine + DFlash-2 (2.8bpw EXL3)
// + 1-Bit Block-Screen Draft Head + M=16/24/32 Tree + O(1) 4-Gram Suffix Grafting
// + TQ3 262K Global KV + Fused r=16 LoRA Hot-Plug + Wide W=256 Prefill!
#include "mg2_engine.h"
#include "mg2_load.h"
#include "mg2_gemm.h"
#include "mg2_kv.cuh"
#include "mg2_lora.cuh"
#include "mg2_ops.cuh"
#include "mg2_dflash.cuh"
#include "mg2_vision.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace mg2 {

#define CK(call) do {                                                                 \
    cudaError_t _e = (call);                                                          \
    if (_e != cudaSuccess) {                                                          \
        fprintf(stderr, "[mg2] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        return false;                                                                 \
    }                                                                                 \
} while (0)

#define CKV(call) do {                                                                \
    cudaError_t _e = (call);                                                          \
    if (_e != cudaSuccess) {                                                          \
        fprintf(stderr, "[mg2] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
    }                                                                                 \
} while (0)

struct DevArena {
    uint8_t* base = nullptr;
    size_t   cap  = 0;
    size_t   used = 0;

    bool init(size_t bytes, cudaStream_t s = nullptr) {
        free_all();
        if (bytes == 0) return true;
        if (cudaMalloc(&base, bytes) != cudaSuccess) { base = nullptr; return false; }
        if (s) cudaMemsetAsync(base, 0, bytes, s);
        else   { cudaMemset(base, 0, bytes); cudaDeviceSynchronize(); }
        cap = bytes;
        used = 0;
        return true;
    }
    void* alloc(size_t bytes, size_t align = 256) {
        size_t off = (used + align - 1) & ~(align - 1);
        if (off + bytes > cap) return nullptr;
        used = off + bytes;
        return base + off;
    }
    void free_all() {
        if (base) { cudaFree(base); base = nullptr; }
        cap = used = 0;
    }
};

struct TargetLayer {
    bool is_swa = true;
    uint16_t* in_norm        = nullptr;
    uint16_t* post_attn_norm = nullptr;
    uint16_t* pre_ffn_norm   = nullptr;
    uint16_t* post_ffn_norm  = nullptr;
    Exl3Mat q, k, v, gate, o, mlp_gate, mlp_up, mlp_down;
    SwaKv    swa_kv{};
    GlobalKv glb_kv{};
};

struct Engine::Impl {
    Options opt;
    bool loaded = false;
    bool lora_loaded = false;
    bool df_loaded = false;
    bool vision_avail = false;
    std::string vision_path;
    int  sm_count = 70;
    int  max_slots = 1;
    cudaStream_t st = nullptr;

    DevArena weight_arena;
    DevArena kv_arena;
    DevArena df_arena;
    DevArena lora_arena;
    DevArena scratch_arena;

    // Pinned zero-copy host BF16 embeddings (0 MiB VRAM!)
    uint16_t* h_emb_bf16 = nullptr;
    uint16_t* d_emb_bf16 = nullptr;
    size_t    host_pinned_bytes = 0;

    // Target 52-layer weights
    TargetLayer layers[NLAY];
    uint16_t*   final_norm = nullptr;
    Exl3Mat     lm_head{};
    AllKvPtrs   all_kv{};

    // DFlash-2 2.8-bpw EXL3 assistant + 1-bit block-screen draft head
    Exl3Mat   df_fc{};
    uint16_t* df_hidden_norm = nullptr;
    uint16_t* df_final_norm  = nullptr;
    half*     df_sel_hidden  = nullptr;  // F16 [256, 6656]
    DfLayer   df_layers[DF_NLAY];
    LmHead1b  lm1b{};
    std::vector<uint16_t> h_pred_cb;     // host BF16 [202048, 256] (0 MiB VRAM!)
    std::vector<uint16_t> h_succ_cb;     // host BF16 [202048, 256] (0 MiB VRAM!)
    DfStepParams* d_df_dp    = nullptr;
    DfStepParams* h_df_dp    = nullptr;
    DfInjParams*  d_df_ip    = nullptr;
    DfInjParams*  h_df_ip    = nullptr;
    int32_t*  d_df_cids      = nullptr;  // [DF_SLOTS, DF_SEL_TOPK]
    float*    d_df_cvals     = nullptr;  // [DF_SLOTS, DF_SEL_TOPK]
    float*    d_df_gate      = nullptr;  // [DF_BLOCK, DF_SEL_RANK]
    int32_t*  h_df_cids      = nullptr;
    float*    h_df_cvals     = nullptr;
    float*    h_df_gate      = nullptr;
    std::vector<SuffixIndex> slot_suffix;
    int       df_owner_slot  = 0;
    int       df_owner_pos   = 0;
    bool      df_owner_valid = false;
    int64_t total_grafted = 0;

    // Optional Fused r=16 LoRA (L24..L51)
    LoraLayer lora[NLAY];
    int       lora_start = NLAY;
    int       lora_end   = NLAY;
    int       lora_rank  = 0;
    float*    d_lora_mult = nullptr;

    // Step parameters, tree descriptors, batch descriptors, and pinned host bounce buffers
    StepParams*  d_sp = nullptr;
    StepParams*  h_sp = nullptr;
    BatchParams* d_bp = nullptr;
    BatchParams* h_bp = nullptr;
    Tree32*      d_tree = nullptr;
    Tree32*      h_tree = nullptr;
    int32_t*    d_amax = nullptr;
    int32_t*    h_amax = nullptr;
    int32_t*    d_topk_ids = nullptr;
    float*      d_topk_vals = nullptr;
    int32_t*    h_topk_ids = nullptr;
    float*      h_topk_vals = nullptr;

    // Compact overlaid scratch pointers (inside scratch_arena!)
    float*    s_res        = nullptr;  // [WIDE_M, DIM] = 6.8 MB
    float*    s_xnorm      = nullptr;  // [WIDE_M, DIM] = 6.8 MB
    uint16_t* s_taps_bf16  = nullptr;  // [WIDE_M, DF_TAPS, DIM] = 17.0 MB
    half*     s_q_f16      = nullptr;  // [WIDE_M, Q_DIM] = 2.1 MB
    float*    s_part_m     = nullptr;
    float*    s_part_l     = nullptr;
    float*    s_part_o     = nullptr;  // 16.8 MB
    float*    s_blk_max_v  = nullptr;
    int32_t*  s_blk_max_i  = nullptr;
    float*    s_norm_ss0   = nullptr;  // [MAX_VER, 4] for 64..128-CTA split-DIM post-norm
    float*    s_norm_ss1   = nullptr;  // [MAX_VER, 4] for 64..128-CTA split-DIM pre-norm
    float*    s_lora_z     = nullptr;
    float*    s_xsc        = nullptr;
    float*    s_part       = nullptr;  // 39.0 MiB
    float*    s_unrot_tmp  = nullptr;  // 19.5 MiB (contiguous with s_xrot_s8 -> overlaid by s_logits 24.7 MiB!)
    int8_t*   s_xrot_s8    = nullptr;  // 9.75 MiB (also overlays s_xrot_f16!)
    half*     s_xrot_f16   = nullptr;
    float*    s_logits     = nullptr;  // 24.7 MiB (overlays s_unrot_tmp + s_xrot_s8!)
    float*    s_lora_d0    = nullptr;
    float*    s_lora_d1    = nullptr;
    float*    s_lora_d2    = nullptr;
    float*    s_lora_d3    = nullptr;

    // Lazy CUDA Graphs (capture ONLY what is actually used -> saves ~550 MiB VRAM!)
    static constexpr int N_MODES = 4;        // 0:M=1, 1:M=16, 2:M=24, 3:M=32
    static constexpr int N_BATCH_MODES = 4;  // 0:M=8, 1:M=16, 2:M=24, 3:M=32
    cudaGraphExec_t g_ver_greedy[N_MODES] = {};
    cudaGraphExec_t g_ver_logits[N_MODES] = {};
    cudaGraphExec_t g_batch_greedy[N_BATCH_MODES] = {};
    cudaGraphExec_t g_batch_logits[N_BATCH_MODES] = {};
    cudaGraphExec_t g_df_draft = nullptr;
    cudaGraphExec_t g_df_inj   = nullptr;

    std::mt19937 rng{42};
    std::vector<std::mt19937> slot_rng;
    StepProfile prof{};

    // SM-aware base splits (tuned across 46-SM RTX 3070, 70-SM RTX 5070 Ti, and 108-SM A100!)
    void get_base_splits(int M, int& sp1, int& sp2, int& sp4) const {
        if (sm_count <= 56) {
            if (M <= 16)      { sp1 = 4; sp2 = 5; sp4 = 5; }
            else              { sp1 = 3; sp2 = 4; sp4 = 4; }
        } else if (sm_count <= 84) {
            if (M <= 16)      { sp1 = 4; sp2 = 4; sp4 = 5; }
            else if (M <= 24) { sp1 = 3; sp2 = 4; sp4 = 4; }
            else              { sp1 = 4; sp2 = 4; sp4 = 6; }
        } else {
            if (M <= 16)      { sp1 = 6; sp2 = 6; sp4 = 8; }
            else              { sp1 = 5; sp2 = 6; sp4 = 6; }
        }
    }

    // Per-layer MLP gate/up splits: symmetric layers use balanced homogeneous splits (enabling zero-sW 4.0 bpw kernel!)
    void get_b3_splits(int M, int w16_g, int w16_u, int& sp3g, int& sp3u) const {
        if (sm_count <= 56) {
            if (w16_g == w16_u) { sp3g = 1; sp3u = 1; }
            else if (w16_u > w16_g) { sp3g = 1; sp3u = (M <= 16) ? 2 : 1; }
            else                    { sp3g = (M <= 16) ? 2 : 1; sp3u = 1; }
        } else if (sm_count <= 84) {
            if (w16_g == w16_u) { sp3g = (M <= 16) ? 2 : 1; sp3u = sp3g; }
            else if (w16_u > w16_g) { sp3g = (M <= 16) ? 2 : 1; sp3u = (M <= 16) ? 3 : 2; }
            else                    { sp3g = (M <= 16) ? 3 : 2; sp3u = (M <= 16) ? 2 : 1; }
        } else {
            if (w16_g == w16_u) { sp3g = 2; sp3u = 2; }
            else if (w16_u > w16_g) { sp3g = 2; sp3u = 3; }
            else                    { sp3g = 3; sp3u = 2; }
        }
    }

    static void add_b1_ordered(Exl3CtaBatch& b1, const TargetLayer& L,
                               half* xr0, half* xr1, half* xr2, half* xr3,
                               float* pq, float* pk, float* pv, float* pg, int sp1) {
        // Launch heavy 6.0-bpw k/v FIRST so they never form a tail straggler, then heavier of q/gate!
        b1.add(L.k, xr1, pk, sp1);
        b1.add(L.v, xr2, pv, sp1);
        if (L.q.w16 >= L.gate.w16) {
            b1.add(L.q, xr0, pq, sp1);
            b1.add(L.gate, xr3, pg, sp1);
        } else {
            b1.add(L.gate, xr3, pg, sp1);
            b1.add(L.q, xr0, pq, sp1);
        }
    }

    static void add_b3_ordered(Exl3CtaBatch& b3, const TargetLayer& L,
                               half* xr0, half* xr1, float* pmg, float* pmu, int sp3g, int sp3u) {
        if (L.mlp_up.w16 >= L.mlp_gate.w16) {
            b3.add(L.mlp_up, xr1, pmu, sp3u);
            b3.add(L.mlp_gate, xr0, pmg, sp3g);
        } else {
            b3.add(L.mlp_gate, xr0, pmg, sp3g);
            b3.add(L.mlp_up, xr1, pmu, sp3u);
        }
    }

    template <int M_BKT>
    void launch_lm_head_fused(cudaStream_t s, const half* xrot, float* logits_out,
                              int apply_softcap, const int32_t* d_n_live, const StepParams* d_sp_fb) {
        if (!run_exl3_lm_head_f16(s, M_BKT, lm_head, xrot, logits_out, s_blk_max_v, s_blk_max_i,
                                  VOCAB, OUT_MULT, LOGIT_CAP, apply_softcap, d_n_live)) {
            Exl3CtaBatch blm; blm.add(lm_head, xrot, s_part, 1);
            dispatch_exl3_cta_f16<M_BKT>(s, blm);
            k_mg2_lm_rot_softcap<<<dim3(LM_NBLKS, M_BKT), 32, 0, s>>>(
                s_part, lm_head.svh, logits_out, s_blk_max_v, s_blk_max_i, M_BKT, apply_softcap, d_sp_fb);
        }
    }

    int df_union_blocks(int R) const {
        if (R > 18) return std::min(192, R * 4);
        int u = std::max(1, sm_count);
        while (u < 70) u += std::max(1, sm_count);
        return std::min(192, u);
    }

    int tap_slot_for_after_layer(int l) const {
        const int eff = l + (1 - opt.tap_shift);
        for (int s = 0; s < DF_TAPS; ++s) if (DF_TAP_IDS[s] == eff) return s;
        return -1;
    }

    bool load_exl3_mat(const SafeTensors& stf, const std::string& pfx, DevArena& ar, Exl3Mat* out,
                       std::vector<uint8_t>& scratch_h, std::string* err) {
        const STensor* tr = stf.find(pfx + ".trellis");
        const STensor* su = stf.find(pfx + ".suh");
        const STensor* sv = stf.find(pfx + ".svh");
        if (!tr || !su || !sv) { if (err) *err = "missing EXL3 tensor for " + pfx; return false; }
        out->K   = (int)tr->shape[0] * 16;
        out->N   = (int)tr->shape[1] * 16;
        out->w16 = (int)tr->shape[2];
        auto cp = [&](const STensor& t, void** dst) -> bool {
            if (scratch_h.size() < t.nbytes) scratch_h.resize(t.nbytes);
            if (!stf.read(t, scratch_h.data(), err)) return false;
            void* d = ar.alloc(t.nbytes, 256);
            if (!d) { if (err) *err = "VRAM arena OOM on " + pfx; return false; }
            if (cudaMemcpyAsync(d, scratch_h.data(), t.nbytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                if (err) *err = "cudaMemcpyAsync failed on " + pfx; return false;
            }
            *dst = d;
            return true;
        };
        void *dtr = nullptr, *dsu = nullptr, *dsv = nullptr;
        if (!cp(*tr, &dtr) || !cp(*su, &dsu) || !cp(*sv, &dsv)) return false;
        out->trellis = (const uint32_t*)dtr;
        out->suh     = (const half*)dsu;
        out->svh     = (const half*)dsv;
        return true;
    }

    bool load_raw_tensor(const SafeTensors& stf, const std::string& name, DevArena& ar, void** dst,
                         size_t expected_bytes, std::vector<uint8_t>& scratch_h, std::string* err) {
        const STensor* t = stf.find(name);
        if (!t) { if (err) *err = "missing tensor " + name; return false; }
        if (expected_bytes > 0 && t->nbytes != expected_bytes) {
            if (err) *err = "size mismatch on " + name; return false;
        }
        if (scratch_h.size() < t->nbytes) scratch_h.resize(t->nbytes);
        if (!stf.read(*t, scratch_h.data(), err)) return false;
        void* d = ar.alloc(t->nbytes, 256);
        if (!d) { if (err) *err = "VRAM arena OOM on " + name; return false; }
        if (cudaMemcpyAsync(d, scratch_h.data(), t->nbytes, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        *dst = d;
        return true;
    }

    bool load_conv_proj_i4(const SafeTensors& stf, const std::string& name, DevArena& ar, Int4Mat* out,
                           std::vector<uint8_t>& scratch_h, std::string* err) {
        const STensor* t = stf.find(name);
        if (!t) { if (err) *err = "missing conv tensor " + name; return false; }
        const int N = (int)t->shape[0], K = (int)t->shape[1];
        if (scratch_h.size() < t->nbytes) scratch_h.resize(t->nbytes);
        if (!stf.read(*t, scratch_h.data(), err)) return false;
        // Stage FP16 into s_part (41 MB > 22.1 MB!) on `st` and quantize on GPU -> INT4 group-32 in df_arena!
        CK(cudaMemcpyAsync(s_part, scratch_h.data(), t->nbytes, cudaMemcpyHostToDevice, st));
        uint8_t* dq  = (uint8_t*)ar.alloc((size_t)N * (K / 2), 256);
        half*    dsc = (half*)   ar.alloc((size_t)N * (K / 32) * 2, 256);
        if (!dq || !dsc) { if (err) *err = "df_arena OOM on conv " + name; return false; }
        k_quant_f16_to_i4<<<dim3(N / 16, K / 32), 32, 0, st>>>((const half*)s_part, dq, dsc, N, K);
        CK(cudaStreamSynchronize(st));
        out->q = dq; out->sc = dsc; out->N = N; out->K = K;
        return true;
    }

    bool load_dflash(const std::string& dir, std::vector<uint8_t>& htmp, std::string* err) {
        SafeTensors dfst;
        if (!dfst.open(dir, err)) return false;

        // 1. Load BF16 codebooks into host RAM (206 MB host, 0 VRAM!)
        const STensor* tp = dfst.find("candidate_selector.predecessor_codebook");
        const STensor* ts = dfst.find("candidate_selector.successor_codebook");
        if (!tp || !ts) { if (err) *err = "missing DFlash-2 codebooks"; return false; }
        h_pred_cb.resize((size_t)VOCAB * DF_SEL_RANK);
        h_succ_cb.resize((size_t)VOCAB * DF_SEL_RANK);
        if (!dfst.read(*tp, h_pred_cb.data(), err)) return false;
        if (!dfst.read(*ts, h_succ_cb.data(), err)) return false;

        // 2. Measure exact VRAM needed for DFlash-2 EXL3 + INT4 convs + Q8_0 KV + optional 1-bit head
        size_t df_bytes = 4 * 1024 * 1024;
        auto add_sz = [&](const std::string& n) {
            const STensor* t = dfst.find(n);
            if (t) df_bytes += (t->nbytes + 255) & ~size_t(255);
        };
        add_sz("fc.trellis"); add_sz("fc.suh"); add_sz("fc.svh");
        add_sz("hidden_norm.weight"); add_sz("norm.weight");
        add_sz("candidate_selector.hidden_projection.weight");
        const char* pnames[7] = {
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
        };
        for (int il = 0; il < DF_NLAY; ++il) {
            std::string pre = "layers." + std::to_string(il) + ".";
            add_sz(pre + "input_layernorm.weight");
            add_sz(pre + "post_attention_layernorm.weight");
            add_sz(pre + "self_attn.q_norm.weight");
            add_sz(pre + "self_attn.k_norm.weight");
            add_sz(pre + "attention_conv.base_kernel");
            add_sz(pre + "mlp_conv.base_kernel");
            for (const char* pn : pnames) {
                add_sz(pre + pn + ".trellis"); add_sz(pre + pn + ".suh"); add_sz(pre + pn + ".svh");
            }
            // INT4 conv_proj (2 per layer) + Q8_0 SWA-2048 KV cache
            df_bytes += 2 * (((size_t)DF_CONV_PROJ * (DIM / 2) + 256) + ((size_t)DF_CONV_PROJ * (DIM / 32) * 2 + 256));
            df_bytes += 2 * (((size_t)DF_SWA * DF_NKVH * DF_HD + 256) + ((size_t)DF_SWA * DF_NKVH * 4 * 2 + 256));
        }
        if (opt.use_1b_head) {
            df_bytes += ((size_t)VOCAB_PAD * DF_K_U32 * 4 + 256)
                      + ((size_t)VOCAB_PAD * 2 + 256)
                      + ((size_t)VOCAB_PAD * 4 + 256);
        }
        if (!df_arena.init(df_bytes, st)) {
            if (err) *err = "VRAM OOM allocating DFlash-2 arena (" + std::to_string(df_bytes / (1024*1024)) + " MiB)";
            return false;
        }

        if (!load_exl3_mat(dfst, "fc", df_arena, &df_fc, htmp, err)) return false;
        if (!load_raw_tensor(dfst, "hidden_norm.weight", df_arena, (void**)&df_hidden_norm, DIM * 2, htmp, err)) return false;
        if (!load_raw_tensor(dfst, "norm.weight",        df_arena, (void**)&df_final_norm,  DIM * 2, htmp, err)) return false;
        if (!load_raw_tensor(dfst, "candidate_selector.hidden_projection.weight", df_arena, (void**)&df_sel_hidden,
                             (size_t)DF_SEL_RANK * DIM * 2, htmp, err)) return false;

        for (int il = 0; il < DF_NLAY; ++il) {
            DfLayer& DL = df_layers[il];
            std::string pre = "layers." + std::to_string(il) + ".";
            if (!load_raw_tensor(dfst, pre + "input_layernorm.weight",          df_arena, (void**)&DL.in_norm,        DIM * 2, htmp, err)) return false;
            if (!load_raw_tensor(dfst, pre + "post_attention_layernorm.weight", df_arena, (void**)&DL.post_attn_norm, DIM * 2, htmp, err)) return false;
            if (!load_raw_tensor(dfst, pre + "self_attn.q_norm.weight",         df_arena, (void**)&DL.q_norm,         DF_HD * 2, htmp, err)) return false;
            if (!load_raw_tensor(dfst, pre + "self_attn.k_norm.weight",         df_arena, (void**)&DL.k_norm,         DF_HD * 2, htmp, err)) return false;
            if (!load_raw_tensor(dfst, pre + "attention_conv.base_kernel",      df_arena, (void**)&DL.attn_conv_base, 4 * DIM * 2, htmp, err)) return false;
            if (!load_raw_tensor(dfst, pre + "mlp_conv.base_kernel",            df_arena, (void**)&DL.mlp_conv_base,  4 * DIM * 2, htmp, err)) return false;
            if (!load_conv_proj_i4(dfst, pre + "attention_conv.kernel_projection.weight", df_arena, &DL.attn_conv_proj, htmp, err)) return false;
            if (!load_conv_proj_i4(dfst, pre + "mlp_conv.kernel_projection.weight",       df_arena, &DL.mlp_conv_proj,  htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "self_attn.q_proj", df_arena, &DL.q,    htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "self_attn.k_proj", df_arena, &DL.k,    htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "self_attn.v_proj", df_arena, &DL.v,    htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "self_attn.o_proj", df_arena, &DL.o,    htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "mlp.gate_proj",    df_arena, &DL.gate, htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "mlp.up_proj",      df_arena, &DL.up,   htmp, err)) return false;
            if (!load_exl3_mat(dfst, pre + "mlp.down_proj",    df_arena, &DL.down, htmp, err)) return false;

            DL.kv.k_q8 = (int8_t*)df_arena.alloc((size_t)DF_SWA * DF_NKVH * DF_HD, 256);
            DL.kv.k_sc = (half*)  df_arena.alloc((size_t)DF_SWA * DF_NKVH * 4 * 2, 256);
            DL.kv.v_q8 = (int8_t*)df_arena.alloc((size_t)DF_SWA * DF_NKVH * DF_HD, 256);
            DL.kv.v_sc = (half*)  df_arena.alloc((size_t)DF_SWA * DF_NKVH * 4 * 2, 256);
        }

        d_df_dp    = (DfStepParams*)df_arena.alloc(sizeof(DfStepParams), 256);
        d_df_ip    = (DfInjParams*) df_arena.alloc(sizeof(DfInjParams),  256);
        d_df_cids  = (int32_t*)     df_arena.alloc(DF_SLOTS * DF_SEL_TOPK * sizeof(int32_t), 256);
        d_df_cvals = (float*)       df_arena.alloc(DF_SLOTS * DF_SEL_TOPK * sizeof(float), 256);
        d_df_gate  = (float*)       df_arena.alloc(DF_BLOCK * DF_SEL_RANK * sizeof(float), 256);
        CK(cudaHostAlloc(&h_df_dp,    sizeof(DfStepParams), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_df_ip,    sizeof(DfInjParams),  cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_df_cids,  DF_SLOTS * DF_SEL_TOPK * sizeof(int32_t), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_df_cvals, DF_SLOTS * DF_SEL_TOPK * sizeof(float),   cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_df_gate,  DF_BLOCK * DF_SEL_RANK * sizeof(float),   cudaHostAllocDefault));

        // 3. Build 1-bit Lloyd-Max block-screen copy of target lm_head on GPU (~10 ms!)
        if (opt.use_1b_head) {
            lm1b.w1b   = (uint32_t*)df_arena.alloc((size_t)VOCAB_PAD * DF_K_U32 * 4, 256);
            lm1b.sc1b  = (half*)    df_arena.alloc((size_t)VOCAB_PAD * 2, 256);
            lm1b.wbias = (float*)   df_arena.alloc((size_t)VOCAB_PAD * 4, 256);
            if (!lm1b.w1b || !lm1b.sc1b || !lm1b.wbias) {
                if (err) *err = "df_arena OOM on 1-bit draft head"; return false;
            }
            auto t0 = std::chrono::steady_clock::now();
            run_build_1b_lm_head(st, lm_head.w16, lm_head.trellis, lm_head.svh, lm1b.w1b, lm1b.sc1b, lm1b.wbias, lm_head.K, lm_head.N);
            CK(cudaStreamSynchronize(st));
            lm1b.ready = true;
            if (opt.verbose) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "[mg2] Built 1-bit Lloyd-Max draft head (160.3 MiB) in %.1f ms (R=%d)\n", ms, opt.screen_blocks);
            }
        }

        df_loaded = true;
        return true;
    }

    bool load_lora_file(const std::string& path, std::string* err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { if (err) *err = "cannot open LoRA file: " + path; return false; }
        LoraFileHeader hdr{};
        f.read((char*)&hdr, sizeof(hdr));
        if (!f || hdr.magic != 0x41524F4Cu || hdr.version != 1) {
            if (err) *err = "invalid LoRA header"; return false;
        }
        lora_start = hdr.start_layer;
        lora_end   = hdr.end_layer;
        lora_rank  = hdr.rank;
        const float base_scale = hdr.alpha / (float)hdr.rank;
        const int dims[8][2] = {
            {DIM, Q_DIM}, {DIM, KV_DIM}, {DIM, KV_DIM}, {DIM, Q_DIM},
            {Q_DIM, DIM}, {DIM, FF}, {DIM, FF}, {FF, DIM}
        };
        size_t per_l = 0;
        for (int p = 0; p < 8; ++p) {
            per_l += ((size_t)hdr.rank * dims[p][0] * 2 + 255) & ~size_t(255);
            per_l += ((size_t)dims[p][1] * hdr.rank * 2 + 255) & ~size_t(255);
        }
        if (!lora_arena.init(per_l * (size_t)(lora_end - lora_start) + 4096, st)) {
            if (err) *err = "VRAM OOM allocating LoRA arena"; return false;
        }
        std::vector<uint8_t> hbuf, hbuf_t;
        for (int l = lora_start; l < lora_end; ++l) {
            LoraLayer& LL = lora[l];
            LL.active = true; LL.rank = hdr.rank; LL.base_scale = base_scale;
            LoraProj* projs[8] = {&LL.q, &LL.k, &LL.v, &LL.g, &LL.o, &LL.gate, &LL.up, &LL.down};
            for (int p = 0; p < 8; ++p) {
                projs[p]->in_f = dims[p][0]; projs[p]->out_f = dims[p][1];
                const size_t nbA = (size_t)hdr.rank * dims[p][0] * 2;
                const size_t nbB = (size_t)dims[p][1] * hdr.rank * 2;
                if (hbuf.size() < std::max(nbA, nbB)) hbuf.resize(std::max(nbA, nbB));
                if (hbuf_t.size() < nbB) hbuf_t.resize(nbB);
                f.read((char*)hbuf.data(), nbA);
                void* dA = lora_arena.alloc(nbA, 256);
                if (!f || !dA || cudaMemcpyAsync(dA, hbuf.data(), nbA, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                f.read((char*)hbuf.data(), nbB);
                // Transpose B from [out_f, r] -> Bt [r, out_f] for 100% coalesced 128B warp reads!
                const uint16_t* srcB = reinterpret_cast<const uint16_t*>(hbuf.data());
                uint16_t*       dstB = reinterpret_cast<uint16_t*>(hbuf_t.data());
                const int out_f = dims[p][1], r = hdr.rank;
                for (int o = 0; o < out_f; ++o) {
                    for (int ri = 0; ri < r; ++ri) {
                        dstB[(size_t)ri * out_f + o] = srcB[(size_t)o * r + ri];
                    }
                }
                void* dB = lora_arena.alloc(nbB, 256);
                if (!f || !dB || cudaMemcpyAsync(dB, hbuf_t.data(), nbB, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                projs[p]->A = (const half*)dA; projs[p]->Bt = (const half*)dB;
            }
        }
        lora_loaded = true;
        if (opt.verbose) {
            fprintf(stderr, "[mg2] Loaded LoRA L%d..L%d (r=%d, alpha=%.1f, mult=%.2f): %.1f MiB VRAM\n",
                    lora_start, lora_end - 1, lora_rank, hdr.alpha, opt.lora_scale, lora_arena.used / (1024.0 * 1024.0));
        }
        return true;
    }

    bool load(const Options& o, std::string* err) {
        unload();
        opt = o;
        // User-space spin sync cuts Windows WDDM kernel-mode wakeup latency (~200 us/sync -> ~2 us/sync)!
        (void)cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        (void)cudaGetLastError();
        CK(cudaSetDevice(opt.gpu));
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, opt.gpu));
        sm_count = prop.multiProcessorCount;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        SafeTensors stf;
        if (!stf.open(opt.model_dir, err)) return false;

        // 1. Pinned zero-copy BF16 embed_tokens (0 MiB VRAM!)
        const STensor* temb = stf.find("model.language_model.embed_tokens.weight");
        if (!temb) { if (err) *err = "missing embed_tokens.weight"; return false; }
        const size_t emb_bytes = (size_t)VOCAB * DIM * 2;
        CK(cudaHostAlloc(&h_emb_bf16, emb_bytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_emb_bf16, h_emb_bf16, 0));
        host_pinned_bytes += emb_bytes;
        {
            // Read via normal host buffer then memcpy to mapped pinned memory (avoids slow kernel copy_to_user into WC/dxg pages on Linux/WSL2)
            std::vector<uint8_t> emb_tmp(emb_bytes);
            if (!stf.read(*temb, emb_tmp.data(), err)) return false;
            memcpy(h_emb_bf16, emb_tmp.data(), emb_bytes);
        }

        // 2. Load 52-layer EXL3 target weights + lm_head
        size_t w_total = 4 * 1024 * 1024;
        auto add_sz = [&](const std::string& n) {
            const STensor* t = stf.find(n);
            if (t) w_total += (t->nbytes + 255) & ~size_t(255);
        };
        add_sz("model.language_model.norm.weight");
        add_sz("lm_head.trellis"); add_sz("lm_head.suh"); add_sz("lm_head.svh");
        const char* pnames[8] = {
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
        };
        const int n_unique_layers = (opt.alias_layers > 0 && opt.alias_layers < NLAY) ? opt.alias_layers : NLAY;
        for (int l = 0; l < n_unique_layers; ++l) {
            std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            add_sz(pre + "input_layernorm.weight");
            add_sz(pre + "post_attention_layernorm.weight");
            add_sz(pre + "pre_feedforward_layernorm.weight");
            add_sz(pre + "post_feedforward_layernorm.weight");
            for (const char* pn : pnames) {
                add_sz(pre + pn + ".trellis"); add_sz(pre + pn + ".suh"); add_sz(pre + pn + ".svh");
            }
        }
        if (!weight_arena.init(w_total, st)) {
            if (err) *err = "VRAM OOM allocating target weights"; return false;
        }
        std::vector<uint8_t> htmp;
        htmp.reserve(256 * 1024 * 1024);
        if (!load_raw_tensor(stf, "model.language_model.norm.weight", weight_arena, (void**)&final_norm, DIM * 2, htmp, err)) return false;
        if (!load_exl3_mat(stf, "lm_head", weight_arena, &lm_head, htmp, err)) return false;

        for (int l = 0; l < NLAY; ++l) {
            TargetLayer& L = layers[l];
            L.is_swa = ((l % 4) != 3);
            if (l < n_unique_layers) {
                std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
                if (!load_raw_tensor(stf, pre + "input_layernorm.weight",            weight_arena, (void**)&L.in_norm,        DIM * 2, htmp, err)) return false;
                if (!load_raw_tensor(stf, pre + "post_attention_layernorm.weight",   weight_arena, (void**)&L.post_attn_norm, DIM * 2, htmp, err)) return false;
                if (!load_raw_tensor(stf, pre + "pre_feedforward_layernorm.weight",  weight_arena, (void**)&L.pre_ffn_norm,   DIM * 2, htmp, err)) return false;
                if (!load_raw_tensor(stf, pre + "post_feedforward_layernorm.weight", weight_arena, (void**)&L.post_ffn_norm,  DIM * 2, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "self_attn.q_proj",    weight_arena, &L.q, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "self_attn.k_proj",    weight_arena, &L.k, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "self_attn.v_proj",    weight_arena, &L.v, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "self_attn.gate_proj", weight_arena, &L.gate, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "self_attn.o_proj",    weight_arena, &L.o, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "mlp.gate_proj",       weight_arena, &L.mlp_gate, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "mlp.up_proj",         weight_arena, &L.mlp_up, htmp, err)) return false;
                if (!load_exl3_mat(stf, pre + "mlp.down_proj",       weight_arena, &L.mlp_down, htmp, err)) return false;
            } else {
                const TargetLayer& src = layers[l % n_unique_layers];
                L.in_norm        = src.in_norm;
                L.post_attn_norm = src.post_attn_norm;
                L.pre_ffn_norm   = src.pre_ffn_norm;
                L.post_ffn_norm  = src.post_ffn_norm;
                L.q = src.q; L.k = src.k; L.v = src.v; L.gate = src.gate;
                L.o = src.o; L.mlp_gate = src.mlp_gate; L.mlp_up = src.mlp_up; L.mlp_down = src.mlp_down;
            }
        }

        // 3. Allocate Hybrid KV Cache (max_slots x [39 SWA FP16 or Q8_0 + 13 Global TQ3/Q4/FP16])
        max_slots = std::max(1, std::min(MAX_BATCH, opt.max_slots));
        opt.max_slots = max_slots;
        slot_suffix.assign(max_slots, SuffixIndex{});
        slot_rng.clear();
        slot_rng.reserve(max_slots);
        for (int s = 0; s < max_slots; ++s) slot_rng.emplace_back(42u + (uint32_t)s * 2654435761u);
        df_owner_slot = 0; df_owner_pos = 0; df_owner_valid = false;

        const int max_ctx = opt.max_ctx;
        const int kv_cap  = (max_ctx + MAX_VER + 15) & ~15;  // 16-aligned + 32 scratch slots for speculative tree nodes!
        const size_t nsl  = (size_t)max_slots;
        const size_t swa_lb = opt.swa_q8
            ? 2 * ((((size_t)nsl * SWA_RING * NKVH * HD + 255) & ~size_t(255))
                 + (((size_t)nsl * SWA_RING * NKVH * 4 * 2 + 255) & ~size_t(255)))
            : 2 * (((size_t)nsl * SWA_RING * NKVH * HD * sizeof(half) + 255) & ~size_t(255));
        size_t glb_lb = 0;
        if (opt.kv_mode == KV_TQ3) {
            glb_lb = 2 * ((((size_t)nsl * kv_cap * NKVH * 8 * 4 + 255) & ~size_t(255))
                        + (((size_t)nsl * kv_cap * NKVH * 4 * 4 + 255) & ~size_t(255))
                        + (((size_t)nsl * kv_cap * NKVH * 2 + 255)     & ~size_t(255)));
        } else if (opt.kv_mode == KV_Q4) {
            glb_lb = 2 * ((((size_t)nsl * kv_cap * NKVH * 16 * 4 + 255) & ~size_t(255))
                        + (((size_t)nsl * kv_cap * NKVH * 4 * 2 + 255)  & ~size_t(255)));
        } else {
            glb_lb = 2 * (((size_t)nsl * kv_cap * NKVH * HD * 2 + 255) & ~size_t(255));
        }
        if (!kv_arena.init(NSWA * swa_lb + NGLOBAL * glb_lb + 65536, st)) {
            if (err) *err = "VRAM OOM allocating KV cache (" + std::to_string((NSWA * swa_lb + NGLOBAL * glb_lb) / (1024*1024)) + " MiB for " + std::to_string(max_slots) + " slots)";
            return false;
        }
        for (int l = 0; l < NLAY; ++l) {
            TargetLayer& L = layers[l];
            all_kv.is_swa[l] = L.is_swa ? 1 : 0;
            if (L.is_swa) {
                L.swa_kv = {};
                L.swa_kv.use_q8 = opt.swa_q8 ? 1 : 0;
                if (opt.swa_q8) {
                    L.swa_kv.k_q8 = (int8_t*)kv_arena.alloc(nsl * SWA_RING * NKVH * HD, 256);
                    L.swa_kv.k_sc = (half*)  kv_arena.alloc(nsl * SWA_RING * NKVH * 4 * 2, 256);
                    L.swa_kv.v_q8 = (int8_t*)kv_arena.alloc(nsl * SWA_RING * NKVH * HD, 256);
                    L.swa_kv.v_sc = (half*)  kv_arena.alloc(nsl * SWA_RING * NKVH * 4 * 2, 256);
                } else {
                    const size_t nb = nsl * SWA_RING * NKVH * HD * sizeof(half);
                    L.swa_kv.K = (half*)kv_arena.alloc(nb, 256);
                    L.swa_kv.V = (half*)kv_arena.alloc(nb, 256);
                }
                all_kv.swa[l] = L.swa_kv;
            } else {
                GlobalKv& G = L.glb_kv;
                G.mode = opt.kv_mode; G.max_ctx = kv_cap;
                if (opt.kv_mode == KV_TQ3) {
                    G.k_lo2 = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 8 * 4, 256);
                    G.k_hi1 = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 4 * 4, 256);
                    G.k_sc  = (half*)    kv_arena.alloc(nsl * kv_cap * NKVH * 2,     256);
                    G.v_lo2 = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 8 * 4, 256);
                    G.v_hi1 = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 4 * 4, 256);
                    G.v_sc  = (half*)    kv_arena.alloc(nsl * kv_cap * NKVH * 2,     256);
                } else if (opt.kv_mode == KV_Q4) {
                    G.k_q4  = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 16 * 4, 256);
                    G.k_s4  = (half*)    kv_arena.alloc(nsl * kv_cap * NKVH * 4 * 2,  256);
                    G.v_q4  = (uint32_t*)kv_arena.alloc(nsl * kv_cap * NKVH * 16 * 4, 256);
                    G.v_s4  = (half*)    kv_arena.alloc(nsl * kv_cap * NKVH * 4 * 2,  256);
                } else {
                    G.k_f16 = (half*)kv_arena.alloc(nsl * kv_cap * NKVH * HD * 2, 256);
                    G.v_f16 = (half*)kv_arena.alloc(nsl * kv_cap * NKVH * HD * 2, 256);
                }
                all_kv.glb[l] = G;
            }
        }

        // 4. Allocate compact Overlaid Scratch Arena (120 MiB single-slot; 124 MiB multi-slot!)
        const int batch_cap = (max_slots > 1) ? MAX_BATCH : MAX_VER;
        const size_t scratch_bytes = (max_slots > 1) ? (124ULL * 1024 * 1024) : (120ULL * 1024 * 1024);
        if (!scratch_arena.init(scratch_bytes, st)) {
            if (err) *err = "VRAM OOM allocating scratch arena"; return false;
        }
        s_res       = (float*)    scratch_arena.alloc((size_t)WIDE_M * DIM * 4);
        s_xnorm     = (float*)    scratch_arena.alloc((size_t)WIDE_M * DIM * 4);
        s_taps_bf16 = (uint16_t*) scratch_arena.alloc((size_t)WIDE_M * DF_TAPS * DIM * 2);
        s_q_f16     = (half*)     scratch_arena.alloc((size_t)WIDE_M * Q_DIM * 2);
        s_part_m    = (float*)    scratch_arena.alloc((size_t)batch_cap * NKVH * ATTN_SPLITS * GQA * 4);
        s_part_l    = (float*)    scratch_arena.alloc((size_t)batch_cap * NKVH * ATTN_SPLITS * GQA * 4);
        s_part_o    = (float*)    scratch_arena.alloc((size_t)MAX_VER * NKVH * ATTN_SPLITS * GQA * HD * 4);
        s_blk_max_v = (float*)    scratch_arena.alloc((size_t)batch_cap * LM_NBLKS * 4);
        s_blk_max_i = (int32_t*)  scratch_arena.alloc((size_t)batch_cap * LM_NBLKS * 4);
        s_norm_ss0  = (float*)    scratch_arena.alloc((size_t)batch_cap * NORM_CHUNKS * 4);
        s_norm_ss1  = (float*)    scratch_arena.alloc((size_t)batch_cap * NORM_CHUNKS * 4);
        d_sp        = (StepParams*)scratch_arena.alloc(sizeof(StepParams));
        d_bp        = (BatchParams*)scratch_arena.alloc(sizeof(BatchParams));
        d_tree      = (Tree32*)   scratch_arena.alloc(sizeof(Tree32));
        d_amax      = (int32_t*)  scratch_arena.alloc((size_t)batch_cap * sizeof(int32_t));
        d_topk_ids  = (int32_t*)  scratch_arena.alloc((size_t)batch_cap * 64 * sizeof(int32_t));
        d_topk_vals = (float*)    scratch_arena.alloc((size_t)batch_cap * 64 * sizeof(float));
        d_lora_mult = (float*)    scratch_arena.alloc(sizeof(float));
        s_lora_z    = (float*)    scratch_arena.alloc((size_t)4 * WIDE_M * LORA_MAX_R * 4);
        s_xsc       = (float*)    scratch_arena.alloc((size_t)4 * 256 * WIDE_M * 4);
        s_part      = (float*)    scratch_arena.alloc((size_t)WIDE_M * 2 * FF * 4);
        // s_unrot_tmp (19.5 MiB) + s_xrot_s8 (9.75 MiB) are contiguous = 29.25 MiB -> cleanly overlays s_logits (24.7 MiB)!
        s_unrot_tmp = (float*)    scratch_arena.alloc((size_t)WIDE_M * FF * 4);
        s_xrot_s8   = (int8_t*)   scratch_arena.alloc((size_t)128 * FF * 4);
        s_xrot_f16  = (half*)     s_xrot_s8;
        s_logits    = s_unrot_tmp;
        // During verify (M <= 32), s_unrot_tmp only uses first 2.44 MiB -> place s_lora_d0..3 right after it (ends at 7.95 MiB << 19.5 MiB)!
        s_lora_d0   = s_unrot_tmp + (size_t)MAX_VER * FF;
        s_lora_d1   = s_lora_d0   + (size_t)MAX_VER * FF;
        s_lora_d2   = s_lora_d1   + (size_t)MAX_VER * FF;
        s_lora_d3   = s_lora_d2   + (size_t)MAX_VER * KV_DIM;
        if (!s_xrot_s8) { if (err) *err = "scratch overflow"; return false; }

        CK(cudaHostAlloc(&h_sp,        sizeof(StepParams),  cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_bp,        sizeof(BatchParams), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_tree,      sizeof(Tree32),      cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_amax,      (size_t)batch_cap * sizeof(int32_t), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_topk_ids,  (size_t)batch_cap * 64 * sizeof(int32_t), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_topk_vals, (size_t)batch_cap * 64 * sizeof(float),   cudaHostAllocDefault));
        CK(cudaMemcpyAsync(d_lora_mult, &opt.lora_scale, sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));

        // 5. Optional DFlash-2 + 1-bit Draft Head (uses s_part for staging conv quant!)
        if (opt.use_dflash && !opt.draft_dir.empty()) {
            if (!load_dflash(opt.draft_dir, htmp, err)) return false;
        }
        htmp.clear(); htmp.shrink_to_fit();

        // 6. Optional Fused r=16 LoRA
        if (!opt.lora_path.empty()) {
            if (!load_lora_file(opt.lora_path, err)) return false;
        }
        CK(cudaStreamSynchronize(st));

        // 7. Auto-detect zero-VRAM 6-bpw EXL3 Vision file (0.00 GiB persistent VRAM!)
        vision_path = opt.model_dir + "/model-vision-exl3.safetensors";
        vision_avail = std::filesystem::exists(vision_path);

        loaded = true;
        // Pre-capture hot CUDA graphs once at load time so step 0 has ZERO capture stutter!
        if (opt.use_graphs) {
            const int init_mode = (opt.tree_width <= 1) ? 0 : ((opt.tree_width <= 16) ? 1 : ((opt.tree_width <= 24) ? 2 : 3));
            (void)ensure_verify_graph(init_mode, false);
            if (df_loaded) {
                (void)ensure_df_graph();
                (void)ensure_df_inj_graph();
            }
            CK(cudaStreamSynchronize(st));
        }
        if (opt.verbose) {
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            const char* kvn = (opt.kv_mode == KV_TQ3) ? "TQ3" : (opt.kv_mode == KV_Q4 ? "Q4_0" : "FP16");
            fprintf(stderr,
                    "[mg2] Ready | Target=%.2f GiB | KV(%s%s,%dx%d)=%.0f MiB | DFlash2=%.0f MiB | LoRA=%.0f MiB | Scratch=%.0f MiB | Vision=%s | Free=%.2f GiB\n",
                    weight_arena.used / 1073741824.0, kvn, opt.swa_q8 ? "+SWA8" : "", max_slots, max_ctx, kv_arena.used / 1048576.0,
                    df_arena.used / 1048576.0, lora_arena.used / 1048576.0, scratch_arena.used / 1048576.0,
                    vision_avail ? "6b(0VRAM)" : "off", free_b / 1073741824.0);
        }
        return true;
    }

    void unload() {
        destroy_graphs();
        if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); st = nullptr; }
        weight_arena.free_all();
        kv_arena.free_all();
        df_arena.free_all();
        lora_arena.free_all();
        scratch_arena.free_all();
        auto fh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fh(h_emb_bf16); d_emb_bf16 = nullptr;
        fh(h_sp); fh(h_bp); fh(h_tree); fh(h_amax); fh(h_topk_ids); fh(h_topk_vals);
        fh(h_df_dp); fh(h_df_ip); fh(h_df_cids); fh(h_df_cvals); fh(h_df_gate);
        h_pred_cb.clear(); h_succ_cb.clear();
        host_pinned_bytes = 0;
        lm1b = {};
        loaded = lora_loaded = df_loaded = false;
    }

    // ---- Record 52-Layer Target Verify Forward Pass (M in {1, 16, 24, 32})
    template <int M>
    void record_target_verify(bool write_logits, cudaStream_t s) {
        int sp1, sp2, sp4;
        get_base_splits(M, sp1, sp2, sp4);

        const size_t xrot_stride = (size_t)M * DIM;
        half* xr0 = s_xrot_f16;
        half* xr1 = xr0 + xrot_stride;
        half* xr2 = xr1 + xrot_stride;
        half* xr3 = xr2 + xrot_stride;

        const bool l0_lora = lora_loaded && lora[0].active;
        k_mg2_embed_norm_rot<<<M, 256, 0, s>>>(
            d_emb_bf16, nullptr, d_sp, s_res, layers[0].in_norm,
            l0_lora ? s_xnorm : nullptr,
            layers[0].q.suh, xr0, layers[0].k.suh, xr1, layers[0].v.suh, xr2, layers[0].gate.suh, xr3,
            M, 4);

        const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);

        const bool use_fast_norm = (opt.fast_norm != 0);
        auto run_post_res_pre = [&](const float* part_sub, const half* svh_sub, const float* lora_sub,
                                    const uint16_t* post_w, uint16_t* tap_bf16, int tap_slot,
                                    const uint16_t* pre_w, int pre_centered, float* x_norm_out,
                                    const half* suh0, half* oxr0, const half* suh1, half* oxr1,
                                    const half* suh2, half* oxr2, const half* suh3, half* oxr3,
                                    int split, int n_rot) {
            if (use_fast_norm) {
                dim3 gn(NORM_CHUNKS, M);
                k_mg2_post_red_ss<<<gn, 128, 0, s>>>(part_sub, svh_sub, lora_sub, s_unrot_tmp, s_norm_ss0, M, split, d_sp);
                k_mg2_post_norm_res_ss<<<gn, 128, 0, s>>>(s_unrot_tmp, s_norm_ss0, s_res, post_w, tap_bf16, tap_slot, s_norm_ss1, M, d_sp);
                if (pre_w || x_norm_out || n_rot > 0) {
                    k_mg2_pre_norm_rot<<<gn, 128, 0, s>>>(
                        s_res, s_norm_ss1, pre_w, pre_centered, x_norm_out,
                        suh0, oxr0, suh1, oxr1, suh2, oxr2, suh3, oxr3, M, n_rot, d_sp);
                }
            } else if constexpr (M <= 4) {
                k_mg2_post_res_pre_rot_1024<<<M, 1024, 0, s>>>(
                    part_sub, svh_sub, lora_sub, s_res, post_w, tap_bf16, tap_slot,
                    pre_w, pre_centered, x_norm_out,
                    suh0, oxr0, suh1, oxr1, suh2, oxr2, suh3, oxr3, M, split, n_rot, d_sp);
            } else {
                k_mg2_post_res_pre_rot<<<M, 256, 0, s>>>(
                    part_sub, svh_sub, lora_sub, s_res, post_w, tap_bf16, tap_slot,
                    pre_w, pre_centered, x_norm_out,
                    suh0, oxr0, suh1, oxr1, suh2, oxr2, suh3, oxr3, M, split, n_rot, d_sp);
            }
        };

        for (int l = 0; l < NLAY; ++l) {
            const TargetLayer& L = layers[l];
            const bool use_lora = lora_loaded && lora[l].active;
            const LoraLayer& LL = lora[l];

            float* pq = s_part;
            float* pk = pq + (size_t)sp1 * M * Q_DIM;
            float* pv = pk + (size_t)sp1 * M * KV_DIM;
            float* pg = pv + (size_t)sp1 * M * KV_DIM;
            Exl3CtaBatch b1;
            add_b1_ordered(b1, L, xr0, xr1, xr2, xr3, pq, pk, pv, pg, sp1);
            dispatch_exl3_cta_f16<M>(s, b1);

            float *lq = nullptr, *lk = nullptr, *lv = nullptr, *lg = nullptr;
            if (use_lora) {
                lq = s_lora_d0; lk = s_lora_d1; lv = s_lora_d2; lg = s_lora_d3;
                LoraMultiBatch lb1; lb1.r = LL.rank; lb1.base_scale = LL.base_scale;
                lb1.add(LL.q, lq); lb1.add(LL.k, lk); lb1.add(LL.v, lv); lb1.add(LL.g, lg);
                launch_lora_multi(s, lb1, s_xnorm, s_lora_z, M, d_lora_mult, d_tree);
            }

            k_mg2_qkv_prep<<<dim3(NQH + NKVH, M), 32, 0, s>>>(
                pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, lq, lk, lv,
                s_q_f16, L.swa_kv, L.glb_kv, L.is_swa ? 1 : 0, opt.kv_mode, M, sp1,
                &d_sp->pos0, 0, d_tree, &d_sp->slot_id);

            const int nch = L.is_swa ? SWA_SPLITS : ATTN_SPLITS;
            dim3 ga(nch, NKVH, (M + 3) / 4);
            if (L.is_swa)              launch_verify_attn_tc<1, 0>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree, &d_sp->slot_id);
            else if (kv_type_tpl == 2) launch_verify_attn_tc<0, 2>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree, &d_sp->slot_id);
            else if (kv_type_tpl == 1) launch_verify_attn_tc<0, 1>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree, &d_sp->slot_id);
            else                       launch_verify_attn_tc<0, 0>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree, &d_sp->slot_id);

            const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
            k_mg2_attn_merge_gate_rot<<<dim3(NQH, M), 32, 0, s>>>(
                s_part_m, s_part_l, s_part_o, pg, L.gate.svh, lg,
                L.o.suh, xr0, use_lora ? s_unrot_tmp : nullptr, nch, sp1, M, inv_had_v, d_tree);

            Exl3CtaBatch b2; b2.add(L.o, xr0, s_part, sp2);
            dispatch_exl3_cta_f16<M>(s, b2);
            float* lo = nullptr;
            if (use_lora) {
                lo = s_lora_d0;
                launch_lora_proj(s, LL.o, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, lo, M, d_lora_mult, d_tree);
            }

            run_post_res_pre(s_part, L.o.svh, lo, L.post_attn_norm, nullptr, -1,
                             L.pre_ffn_norm, 1, use_lora ? s_xnorm : nullptr,
                             L.mlp_gate.suh, xr0, L.mlp_up.suh, xr1, nullptr, nullptr, nullptr, nullptr,
                             sp2, 2);

            int sp3g, sp3u;
            get_b3_splits(M, L.mlp_gate.w16, L.mlp_up.w16, sp3g, sp3u);
            float* pmg = s_part;
            float* pmu = pmg + (size_t)sp3g * M * FF;
            Exl3CtaBatch b3;
            add_b3_ordered(b3, L, xr0, xr1, pmg, pmu, sp3g, sp3u);
            dispatch_exl3_cta_f16<M>(s, b3);
            float *lmg = nullptr, *lmu = nullptr;
            if (use_lora) {
                lmg = s_lora_d0; lmu = s_lora_d1;
                LoraMultiBatch lb3; lb3.r = LL.rank; lb3.base_scale = LL.base_scale;
                lb3.add(LL.gate, lmg); lb3.add(LL.up, lmu);
                launch_lora_multi(s, lb3, s_xnorm, s_lora_z, M, d_lora_mult, d_tree);
            }

            k_mg2_swiglu_rot_f16<<<dim3(FF / 128, M), 32, 0, s>>>(
                pmg, L.mlp_gate.svh, lmg, pmu, L.mlp_up.svh, lmu,
                L.mlp_down.suh, xr0, use_lora ? s_unrot_tmp : nullptr, M, sp3g, sp3u, d_sp);

            Exl3CtaBatch b4; b4.add(L.mlp_down, xr0, s_part, sp4);
            dispatch_exl3_cta_f16<M>(s, b4);
            float* ld = nullptr;
            if (use_lora) {
                ld = s_lora_d0;
                launch_lora_proj(s, LL.down, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, ld, M, d_lora_mult, d_tree);
            }

            const int tap_slot = df_loaded ? tap_slot_for_after_layer(l) : -1;
            if (l + 1 < NLAY) {
                const TargetLayer& LN = layers[l + 1];
                const bool next_lora  = lora_loaded && lora[l + 1].active;
                run_post_res_pre(s_part, L.mlp_down.svh, ld, L.post_ffn_norm, s_taps_bf16, tap_slot,
                                 LN.in_norm, 1, next_lora ? s_xnorm : nullptr,
                                 LN.q.suh, xr0, LN.k.suh, xr1, LN.v.suh, xr2, LN.gate.suh, xr3,
                                 sp4, 4);
            } else {
                // Place lm_head rotated input in s_q_f16 (2.0 MiB, idle after L51!) so s_logits has ZERO overlap!
                run_post_res_pre(s_part, L.mlp_down.svh, ld, L.post_ffn_norm, s_taps_bf16, tap_slot,
                                 final_norm, 0, nullptr,
                                 lm_head.suh, s_q_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 sp4, 1);
            }
        }

        launch_lm_head_fused<M>(s, s_q_f16, write_logits ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
        k_mg2_argmax_reduce<<<M, 256, 0, s>>>(s_blk_max_v, s_blk_max_i, d_amax, M, d_sp);
    }

    // ---- Record DFlash-2 5-Layer EXL3 Draft + INT8-TC 1-Bit Block-Screen Draft Head (captured as ONE CUDA Graph!)
    void record_df_draft(cudaStream_t s) {
        float* df_x   = s_res;                          // [16, 6656]
        float* df_hn  = s_xnorm;                        // [16, 6656]
        float* df_dyn = s_unrot_tmp;                    // [16, 1664]
        half*  xr0    = s_xrot_f16;
        half*  xr1    = xr0 + (size_t)DF_BLOCK * DIM;
        half*  xr2    = xr1 + (size_t)DF_BLOCK * DIM;
        half*  df_bk  = s_q_f16 + (size_t)DF_BLOCK * Q_DIM;
        half*  df_bv  = df_bk   + (size_t)DF_BLOCK * DF_KV_DIM;

        k_df_embed_raw<<<DF_BLOCK, 256, 0, s>>>(d_emb_bf16, d_df_dp, df_x);

        for (int il = 0; il < DF_NLAY; ++il) {
            const DfLayer& DL = df_layers[il];

            // Attention block: RMSNorm writes BOTH df_hn (f32) and xr0 (pre-permuted MMA f16 for TC conv_proj!)
            k_df_rmsnorm<<<DF_BLOCK, 256, 0, s>>>(df_x, DL.in_norm, df_hn, DF_BLOCK, xr0);
            k_df_conv_proj_i4<<<DF_CONV_PROJ / 16, 128, 0, s>>>(xr0, DL.attn_conv_proj, df_dyn);
            k_df_conv_pre_rot<<<dim3(DIM / 128, DF_BLOCK), 32, 0, s>>>(
                df_hn, df_dyn, DL.attn_conv_base, DL.q.suh, xr0, DL.k.suh, xr1, DL.v.suh, xr2, 3);

            // Heavy 5.0bpw k,v FIRST (sp_kv=8 -> 64+64 CTAs), lighter 3.0bpw q SECOND (sp_q=4 -> 128 CTAs) = 256 CTAs!
            const int sp_q = 4, sp_kv = 8;
            float* pq = s_part;
            float* pk = pq + (size_t)sp_q  * DF_BLOCK * Q_DIM;
            float* pv = pk + (size_t)sp_kv * DF_BLOCK * DF_KV_DIM;
            Exl3CtaBatch bqkv;
            bqkv.add(DL.k, xr1, pk, sp_kv); bqkv.add(DL.v, xr2, pv, sp_kv); bqkv.add(DL.q, xr0, pq, sp_q);
            dispatch_exl3_cta_f16<DF_BLOCK>(s, bqkv);

            k_df_blk_qkv_prep<<<dim3(DF_NQH + DF_NKVH, DF_BLOCK), 32, 0, s>>>(
                pq, DL.q.svh, pk, DL.k.svh, pv, DL.v.svh, DL.q_norm, DL.k_norm,
                s_q_f16, df_bk, df_bv, sp_q, sp_kv, d_df_dp);

            launch_df_attn_tc_split(s, s_q_f16, DL.kv, df_bk, df_bv, s_part_m, s_part_l, s_part_o, d_df_dp);
            k_df_attn_merge_rot<<<dim3(DF_NQH, DF_BLOCK), 32, 0, s>>>(
                s_part_m, s_part_l, s_part_o, DL.o.suh, xr0);

            const int sp_o = 4;
            Exl3CtaBatch bo; bo.add(DL.o, xr0, s_part, sp_o);
            dispatch_exl3_cta_f16<DF_BLOCK>(s, bo);
            k_df_rot_out_conv_add<<<dim3(DIM / 128, 4), 32, 0, s>>>(s_part, DL.o.svh, df_dyn, DL.attn_conv_base, df_x, sp_o);

            // MLP block
            k_df_rmsnorm<<<DF_BLOCK, 256, 0, s>>>(df_x, DL.post_attn_norm, df_hn, DF_BLOCK, xr0);
            k_df_conv_proj_i4<<<DF_CONV_PROJ / 16, 128, 0, s>>>(xr0, DL.mlp_conv_proj, df_dyn);
            k_df_conv_pre_rot<<<dim3(DIM / 128, DF_BLOCK), 32, 0, s>>>(
                df_hn, df_dyn, DL.mlp_conv_base, DL.gate.suh, xr0, DL.up.suh, xr1, nullptr, nullptr, 2);

            const int sp_gu = (sm_count <= 56) ? 1 : 2;
            float* pmg = s_part;
            float* pmu = pmg + (size_t)sp_gu * DF_BLOCK * FF;
            Exl3CtaBatch bgu; bgu.add(DL.gate, xr0, pmg, sp_gu); bgu.add(DL.up, xr1, pmu, sp_gu);
            dispatch_exl3_cta_f16<DF_BLOCK>(s, bgu);

            k_mg2_swiglu_rot_f16<<<dim3(FF / 128, DF_BLOCK), 32, 0, s>>>(
                pmg, DL.gate.svh, nullptr, pmu, DL.up.svh, nullptr,
                DL.down.suh, xr0, nullptr, DF_BLOCK, sp_gu, sp_gu, nullptr);

            const int sp_dn = 5;
            Exl3CtaBatch bd; bd.add(DL.down, xr0, s_part, sp_dn);
            dispatch_exl3_cta_f16<DF_BLOCK>(s, bd);
            k_df_rot_out_conv_add<<<dim3(DIM / 128, 4), 32, 0, s>>>(s_part, DL.down.svh, df_dyn, DL.mlp_conv_base, df_x, sp_dn);
        }

        // Final norm (also emits pre-permuted MMA FP16 xr0) + Tensor Core CandidateSelector gate projection!
        k_df_rmsnorm<<<DF_BLOCK, 256, 0, s>>>(df_x, df_final_norm, df_hn, DF_BLOCK, xr0);
        CKV(cudaMemsetAsync(d_df_gate, 0, (size_t)DF_BLOCK * DF_SEL_RANK * sizeof(float), s));
        k_df_sel_proj_tc<<<dim3(DF_SEL_RANK / 16, 4), 128, 0, s>>>(xr0, df_sel_hidden, d_df_gate);

        // Draft lm_head on rows 1..15 (INT8-TC 1-bit block-screen + DEDUPLICATED UNION exact 6b rescore!)
        if (opt.use_1b_head && lm1b.ready) {
            const int R = std::max(8, std::min(DF_MAX_R, opt.screen_blocks));
            const int U = df_union_blocks(R);
            uint8_t* sp_base    = reinterpret_cast<uint8_t*>(s_part);
            int8_t*  x_s8       = reinterpret_cast<int8_t*>(sp_base);
            float*   x_sum_q    = reinterpret_cast<float*>(sp_base + 128 * 1024);
            float*   blk_sc     = x_sum_q + 64;
            int32_t* top_blks   = reinterpret_cast<int32_t*>(blk_sc + (size_t)DF_SLOTS * LM_NBLKS + 64);
            int32_t* union_blks = top_blks + (size_t)DF_SLOTS * DF_MAX_R + 64;
            float*   cand_val   = reinterpret_cast<float*>(union_blks + 256);
            int32_t* cand_id    = reinterpret_cast<int32_t*>(cand_val + (size_t)DF_SLOTS * 256 * 8 + 64);

            k_df_prep_1b_and_f16<<<16, 256, 0, s>>>(df_hn, lm_head.suh, xr0, x_s8, x_sum_q);
            k_df_1b_block_screen<<<LM_NBLKS, 256, 0, s>>>(lm1b.w1b, lm1b.sc1b, x_s8, x_sum_q, blk_sc);
            k_df_pick_topR_blocks<<<DF_SLOTS, 256, 0, s>>>(blk_sc, top_blks, R);
            k_df_dedup_union_blocks<<<1, 256, 0, s>>>(top_blks, R, union_blks, U);
            run_df_rescore_union(s, lm_head.w16, lm_head.trellis, lm_head.svh, xr0, union_blks, cand_val, cand_id, lm_head.K, lm_head.N, U);
            k_df_top16_rescore<<<DF_SLOTS, 256, 0, s>>>(cand_val, cand_id, d_df_cids, d_df_cvals, U * 8);
        } else {
            // Exact full 6.0-bpw lm_head fallback (uses s_q_f16 for xr0 so s_logits has ZERO overlap!)
            k_exl3_rot_in_f16<<<dim3(DIM / 128, DF_BLOCK), 32, 0, s>>>(df_hn, lm_head.suh, s_q_f16, DIM);
            launch_lm_head_fused<DF_BLOCK>(s, s_q_f16, s_logits, /*apply_softcap=*/0, nullptr, nullptr);
            k_mg2_topk64<<<DF_SLOTS, 512, 0, s>>>(s_logits + VOCAB, s_blk_max_v + LM_NBLKS, d_df_cids, d_df_cvals, DF_SEL_TOPK, DF_SLOTS, nullptr);
        }
    }

    // ---- Record Graph-Capturable M=16 DFlash-2 Context Injection (3 full-wave batched kernels across ALL 5 layers!)
    void record_df_inj_16(cudaStream_t s) {
        constexpr int mb = 16;
        const int sp_fc = (sm_count >= 85) ? 8 : 5;
        const int sp_kv = (sm_count >= 85) ? 5 : 4;  // 10 jobs * 8 blks * 4 = 320 CTAs homogeneous 5.0 bpw!
        k_df_taps_to_xrot_f16<<<dim3((DF_TAPS * DIM) / 128, mb), 32, 0, s>>>(s_taps_bf16, df_fc.suh, s_xrot_f16, mb, d_df_ip);
        Exl3CtaBatch bfc; bfc.add(df_fc, s_xrot_f16, s_part, sp_fc);
        dispatch_exl3_cta_f16<mb>(s, bfc);
        k_exl3_rot_out_f32<<<dim3(DIM / 128, mb), 32, 0, s>>>(s_part, df_fc.svh, s_res, mb, DIM, sp_fc);
        k_df_rmsnorm<<<mb, 256, 0, s>>>(s_res, df_hidden_norm, s_xnorm, mb, nullptr, d_df_ip);

        DfSu10 su10{};
        DfInj5 inj5{};
        Exl3CtaBatch bkv;
        const size_t xr_str  = (size_t)mb * DIM;
        const size_t job_str = (size_t)sp_kv * mb * DF_KV_DIM;
        for (int il = 0; il < DF_NLAY; ++il) {
            const DfLayer& DL = df_layers[il];
            su10.suh[il * 2 + 0] = DL.k.suh;
            su10.suh[il * 2 + 1] = DL.v.suh;
            inj5.svh_k[il] = DL.k.svh;
            inj5.svh_v[il] = DL.v.svh;
            inj5.kn_w[il]  = DL.k_norm;
            inj5.kv[il]    = DL.kv;
            bkv.add(DL.k, s_xrot_f16 + (size_t)(il * 2 + 0) * xr_str, s_part + (size_t)(il * 2 + 0) * job_str, sp_kv);
            bkv.add(DL.v, s_xrot_f16 + (size_t)(il * 2 + 1) * xr_str, s_part + (size_t)(il * 2 + 1) * job_str, sp_kv);
        }
        k_df_rot_in_10_f16<<<dim3(DIM / 128, mb), 32, 0, s>>>(s_xnorm, su10, s_xrot_f16, mb, mb, d_df_ip);
        dispatch_exl3_cta_f16<mb>(s, bkv);
        k_df_inject_kv_q8_all5<<<dim3(DF_NLAY * DF_NKVH, mb), 32, 0, s>>>(s_part, inj5, 0, mb, mb, sp_kv, d_df_ip);
    }

    cudaGraphExec_t ensure_df_inj_graph() {
        if (!opt.use_graphs || !df_loaded) return nullptr;
        if (g_df_inj) return g_df_inj;
        DfInjParams dummy{0, 1};
        CKV(cudaMemcpyAsync(d_df_ip, &dummy, sizeof(DfInjParams), cudaMemcpyHostToDevice, st));
        cudaGraph_t g = nullptr;
        CKV(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        record_df_inj_16(st);
        CKV(cudaStreamEndCapture(st, &g));
        CKV(cudaGraphInstantiate(&g_df_inj, g, nullptr, nullptr, 0));
        CKV(cudaGraphDestroy(g));
        return g_df_inj;
    }

    // ---- Inject `n` consecutive tapped tokens from s_taps_bf16[src_off .. src_off+n-1] into DFlash-2 Q8_0 KV ring!
    void dflash_inject_clean(int src_off, int n, int pos0) {
        if (!df_loaded || n <= 0) return;
        if (src_off == 0 && n <= 16 && opt.use_graphs) {
            cudaGraphExec_t gr = ensure_df_inj_graph();
            if (gr) {
                h_df_ip->pos0   = pos0;
                h_df_ip->n_live = n;
                CKV(cudaMemcpyAsync(d_df_ip, h_df_ip, sizeof(DfInjParams), cudaMemcpyHostToDevice, st));
                CKV(cudaGraphLaunch(gr, st));
                return;
            }
        }
        int off = 0;
        const int sp_fc = (sm_count >= 85) ? 8 : 5;
        const int sp_kv = (sm_count >= 85) ? 5 : 4;
        while (off < n) {
            const int cur = std::min(MAX_VER, n - off);
            const int mb  = (cur <= 1) ? 1 : ((cur <= 16) ? 16 : ((cur <= 24) ? 24 : 32));
            const uint16_t* tptr = s_taps_bf16 + (size_t)(src_off + off) * (DF_TAPS * DIM);

            k_df_taps_to_xrot_f16<<<dim3((DF_TAPS * DIM) / 128, cur), 32, 0, st>>>(tptr, df_fc.suh, s_xrot_f16, cur);
            Exl3CtaBatch bfc; bfc.add(df_fc, s_xrot_f16, s_part, sp_fc);
            if (mb == 1)       dispatch_exl3_cta_f16<1> (st, bfc);
            else if (mb == 16) dispatch_exl3_cta_f16<16>(st, bfc);
            else if (mb == 24) dispatch_exl3_cta_f16<24>(st, bfc);
            else               dispatch_exl3_cta_f16<32>(st, bfc);

            k_exl3_rot_out_f32<<<dim3(DIM / 128, cur), 32, 0, st>>>(s_part, df_fc.svh, s_res, mb, DIM, sp_fc);
            k_df_rmsnorm<<<cur, 256, 0, st>>>(s_res, df_hidden_norm, s_xnorm, cur);

            DfSu10 su10{};
            DfInj5 inj5{};
            Exl3CtaBatch bkv;
            const size_t xr_str  = (size_t)mb * DIM;
            const size_t job_str = (size_t)sp_kv * mb * DF_KV_DIM;
            for (int il = 0; il < DF_NLAY; ++il) {
                const DfLayer& DL = df_layers[il];
                su10.suh[il * 2 + 0] = DL.k.suh;
                su10.suh[il * 2 + 1] = DL.v.suh;
                inj5.svh_k[il] = DL.k.svh;
                inj5.svh_v[il] = DL.v.svh;
                inj5.kn_w[il]  = DL.k_norm;
                inj5.kv[il]    = DL.kv;
                bkv.add(DL.k, s_xrot_f16 + (size_t)(il * 2 + 0) * xr_str, s_part + (size_t)(il * 2 + 0) * job_str, sp_kv);
                bkv.add(DL.v, s_xrot_f16 + (size_t)(il * 2 + 1) * xr_str, s_part + (size_t)(il * 2 + 1) * job_str, sp_kv);
            }
            k_df_rot_in_10_f16<<<dim3(DIM / 128, cur), 32, 0, st>>>(s_xnorm, su10, s_xrot_f16, cur, mb);
            if (mb == 1)       dispatch_exl3_cta_f16<1> (st, bkv);
            else if (mb == 16) dispatch_exl3_cta_f16<16>(st, bkv);
            else if (mb == 24) dispatch_exl3_cta_f16<24>(st, bkv);
            else               dispatch_exl3_cta_f16<32>(st, bkv);
            k_df_inject_kv_q8_all5<<<dim3(DF_NLAY * DF_NKVH, cur), 32, 0, st>>>(s_part, inj5, pos0 + off, cur, mb, sp_kv);
            off += cur;
        }
    }

    // ---- Lazy graph capture for a single mode (saves ~550 MiB VRAM vs capturing all 8!)
    cudaGraphExec_t ensure_verify_graph(int mode, bool need_logits) {
        if (!opt.use_graphs) return nullptr;
        cudaGraphExec_t& slot = need_logits ? g_ver_logits[mode] : g_ver_greedy[mode];
        if (slot) return slot;

        StepParams dummy{}; dummy.pos0 = 0; dummy.n_nodes = 1;
        Tree32 dtree{}; dtree.set_linear(1);
        CKV(cudaMemcpyAsync(d_sp,   &dummy, sizeof(StepParams), cudaMemcpyHostToDevice, st));
        CKV(cudaMemcpyAsync(d_tree, &dtree, sizeof(Tree32),     cudaMemcpyHostToDevice, st));

        cudaGraph_t g = nullptr;
        CKV(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        if (mode == 0)      record_target_verify<1> (need_logits, st);
        else if (mode == 1) record_target_verify<16>(need_logits, st);
        else if (mode == 2) record_target_verify<24>(need_logits, st);
        else                record_target_verify<32>(need_logits, st);
        CKV(cudaStreamEndCapture(st, &g));
        CKV(cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0));
        CKV(cudaGraphDestroy(g));
        return slot;
    }

    cudaGraphExec_t ensure_df_graph() {
        if (!opt.use_graphs || !df_loaded) return nullptr;
        if (g_df_draft) return g_df_draft;
        DfStepParams dummy{}; dummy.pos0 = 0; dummy.ctx_len = 0;
        for (int i = 0; i < DF_BLOCK; ++i) dummy.toks[i] = 0;
        CKV(cudaMemcpyAsync(d_df_dp, &dummy, sizeof(DfStepParams), cudaMemcpyHostToDevice, st));
        cudaGraph_t g = nullptr;
        CKV(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        record_df_draft(st);
        CKV(cudaStreamEndCapture(st, &g));
        CKV(cudaGraphInstantiate(&g_df_draft, g, nullptr, nullptr, 0));
        CKV(cudaGraphDestroy(g));
        return g_df_draft;
    }

    cudaGraphExec_t ensure_batch_graph(int bmode, bool need_logits) {
        if (!opt.use_graphs) return nullptr;
        cudaGraphExec_t& slot = need_logits ? g_batch_logits[bmode] : g_batch_greedy[bmode];
        if (slot) return slot;

        StepParams dummy_sp{}; dummy_sp.pos0 = 0; dummy_sp.n_nodes = 1;
        BatchParams dummy_bp{}; dummy_bp.B = 1;
        CKV(cudaMemcpyAsync(d_sp, &dummy_sp, sizeof(StepParams),  cudaMemcpyHostToDevice, st));
        CKV(cudaMemcpyAsync(d_bp, &dummy_bp, sizeof(BatchParams), cudaMemcpyHostToDevice, st));

        cudaGraph_t g = nullptr;
        CKV(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        if (bmode == 0)      run_batch_f16<8> (need_logits, st);
        else if (bmode == 1) run_batch_f16<16>(need_logits, st);
        else if (bmode == 2) run_batch_f16<24>(need_logits, st);
        else                 run_batch_f16<32>(need_logits, st);
        CKV(cudaStreamEndCapture(st, &g));
        CKV(cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0));
        CKV(cudaGraphDestroy(g));
        return slot;
    }

    void destroy_graphs() {
        for (int i = 0; i < N_MODES; ++i) {
            if (g_ver_greedy[i]) { cudaGraphExecDestroy(g_ver_greedy[i]); g_ver_greedy[i] = nullptr; }
            if (g_ver_logits[i]) { cudaGraphExecDestroy(g_ver_logits[i]); g_ver_logits[i] = nullptr; }
        }
        for (int i = 0; i < N_BATCH_MODES; ++i) {
            if (g_batch_greedy[i]) { cudaGraphExecDestroy(g_batch_greedy[i]); g_batch_greedy[i] = nullptr; }
            if (g_batch_logits[i]) { cudaGraphExecDestroy(g_batch_logits[i]); g_batch_logits[i] = nullptr; }
        }
        if (g_df_draft) { cudaGraphExecDestroy(g_df_draft); g_df_draft = nullptr; }
        if (g_df_inj)   { cudaGraphExecDestroy(g_df_inj);   g_df_inj   = nullptr; }
    }

    void run_verify(const int* toks, const Tree32& tree, int pos0, bool need_logits, int slot_id = 0) {
        const int n = tree.n_nodes;
        const int mode = (n <= 1) ? 0 : ((n <= 16) ? 1 : ((n <= 24) ? 2 : 3));
        cudaGraphExec_t gr = ensure_verify_graph(mode, need_logits);

        h_sp->pos0    = pos0;
        h_sp->n_nodes = n;
        h_sp->slot_id = slot_id;
        for (int i = 0; i < n; ++i) h_sp->toks[i] = toks[i];
        *h_tree = tree;
        CKV(cudaMemcpyAsync(d_sp,   h_sp,   sizeof(StepParams), cudaMemcpyHostToDevice, st));
        CKV(cudaMemcpyAsync(d_tree, h_tree, sizeof(Tree32),     cudaMemcpyHostToDevice, st));

        if (gr) {
            CKV(cudaGraphLaunch(gr, st));
        } else {
            if (mode == 0)      record_target_verify<1> (need_logits, st);
            else if (mode == 1) record_target_verify<16>(need_logits, st);
            else if (mode == 2) record_target_verify<24>(need_logits, st);
            else                record_target_verify<32>(need_logits, st);
        }
    }

    int run_wide_prefill_chunk(int slot_id, const int* toks, int n, int pos0, bool compute_logits, bool inject_df,
                               const SamplingParams& sp, const uint16_t* d_vis_bf16 = nullptr) {
        if (n <= MAX_VER && !d_vis_bf16) {
            Tree32 tr{}; tr.set_linear(n);
            const bool need_log = compute_logits && (sp.temperature > 0.0f);
            run_verify(toks, tr, pos0, need_log, slot_id);
            if (inject_df && df_loaded) dflash_inject_clean(0, n, pos0);
            if (!compute_logits) { CKV(cudaStreamSynchronize(st)); return -1; }
            return finish_sample_slot(n - 1, sp, slot_id);
        }

        CKV(cudaMemcpyAsync(s_blk_max_i, toks, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        k_mg2_embed_norm_rot<<<n, 256, 0, st>>>(
            d_emb_bf16, s_blk_max_i, nullptr, s_res, layers[0].in_norm, s_xnorm,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n, 0, d_vis_bf16);

        const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);
        const int sp1 = 1, sp2 = 2, sp3 = 1, sp4 = 4;
        const int pf_nch = (pos0 >= 256) ? 4 : 2;  // 64..128 CTAs -> saturates ALL 70 SMs on BOTH SWA & Global!

        half* s_part_h = reinterpret_cast<half*>(s_part);
        int8_t* x8_0 = s_xrot_s8;
        int8_t* x8_1 = x8_0 + (size_t)n * DIM;
        int8_t* x8_2 = x8_1 + (size_t)n * DIM;
        int8_t* x8_3 = x8_2 + (size_t)n * DIM;
        const size_t sc_str = (size_t)MAX_SPLIT * WIDE_M;
        float* sc0 = s_xsc; float* sc1 = sc0 + sc_str; float* sc2 = sc1 + sc_str; float* sc3 = sc2 + sc_str;

        // Rotate Layer 0 inputs ONCE from s_xnorm; layers 1..51 are rotated IN-SMEM inside k_mg2_pf_post_res_pre_rot_s8!
        k_exl3_rot_in_s8_wide_multi<<<dim3(sp1, n), 256, 0, st>>>(
            s_xnorm, DIM, 4, sp1,
            layers[0].q.suh, x8_0, sc0, layers[0].k.suh, x8_1, sc1,
            layers[0].v.suh, x8_2, sc2, layers[0].gate.suh, x8_3, sc3);

        for (int l = 0; l < NLAY; ++l) {
            const TargetLayer& L = layers[l];
            const bool use_lora = lora_loaded && lora[l].active;
            const LoraLayer& LL = lora[l];

            half* pq = s_part_h;
            half* pk = pq + (size_t)sp1 * n * Q_DIM;
            half* pv = pk + (size_t)sp1 * n * KV_DIM;
            half* pg = pv + (size_t)sp1 * n * KV_DIM;
            WideBatch wb1; wb1.rows = n;
            wb1.add(L.q, x8_0, sc0, pq, sp1); wb1.add(L.k, x8_1, sc1, pk, sp1);
            wb1.add(L.v, x8_2, sc2, pv, sp1); wb1.add(L.gate, x8_3, sc3, pg, sp1);
            run_exl3_wide_batch(st, wb1);

            float *lq = nullptr, *lk = nullptr, *lv = nullptr, *lg = nullptr;
            if (use_lora) {
                // Keep s_unrot_tmp[0 .. n*Q_DIM) free for x_unrot; place lq/lk/lv/lg strictly after it (n <= 64 -> <=3.25 MiB << 19.5 MiB).
                lq = s_unrot_tmp + (size_t)n * Q_DIM;
                lk = lq + (size_t)n * Q_DIM;
                lv = lk + (size_t)n * KV_DIM;
                lg = lv + (size_t)n * KV_DIM;
                LoraMultiBatch lb1; lb1.r = LL.rank; lb1.base_scale = LL.base_scale;
                lb1.add(LL.q, lq); lb1.add(LL.k, lk); lb1.add(LL.v, lv); lb1.add(LL.g, lg);
                launch_lora_multi(st, lb1, s_xnorm, s_lora_z, n, d_lora_mult, nullptr);
            }

            const SwaKv swa_s = swa_kv_for_slot(L.swa_kv, slot_id);
            const GlobalKv glb_s = glb_kv_for_slot(L.glb_kv, slot_id);
            k_mg2_qkv_prep<half><<<dim3(NQH + NKVH, n), 32, 0, st>>>(
                pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, lq, lk, lv,
                s_q_f16, swa_s, glb_s, L.is_swa ? 1 : 0, opt.kv_mode, n, sp1, nullptr, pos0, nullptr);

            // 512-thread (16-warp/CTA) 2x-rate FP16-TC sQ-in-SMEM FlashAttention with split-K on ALL layers (saturates 70 SMs!)
            {
                dim3 ga(pf_nch, NKVH, (n + 15) / 16);
                if (L.is_swa)              launch_pf_attn_tc<1, 0, 2>(st, ga, s_q_f16, swa_s, glb_s, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, pos0);
                else if (kv_type_tpl == 2) launch_pf_attn_tc<0, 2, 2>(st, ga, s_q_f16, swa_s, glb_s, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, pos0);
                else if (kv_type_tpl == 1) launch_pf_attn_tc<0, 1, 2>(st, ga, s_q_f16, swa_s, glb_s, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, pos0);
                else                       launch_pf_attn_tc<0, 0, 2>(st, ga, s_q_f16, swa_s, glb_s, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, pos0);
            }

            const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
            // Fused Attention Combine + Inv-Hadamard + Gate + Per-Split INT8 o_proj Rotate (FP16 gate partials, 0 stack spill!)
            k_mg2_pf_attn_gate_rot_s8<2><<<dim3(sp2, n), 256, 0, st>>>(
                s_part_o, s_part_m, s_part_l, s_part_o, pg, L.gate.svh, lg,
                L.o.suh, x8_0, sc0, use_lora ? s_unrot_tmp : nullptr, n, pf_nch, sp1, inv_had_v);

            WideBatch wb2; wb2.rows = n; wb2.add(L.o, x8_0, sc0, s_part_h, sp2);
            run_exl3_wide_batch(st, wb2);
            float* lo = nullptr;
            if (use_lora) {
                // Place lo strictly after x_unrot [0..n*Q_DIM) inside s_unrot_tmp (4.0 + 6.5 = 10.5 MiB <= 19.5 MiB @ n=256!)
                lo = s_unrot_tmp + (size_t)n * Q_DIM;
                launch_lora_proj(st, LL.o, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, lo, n, d_lora_mult, nullptr);
            }

            // SUPER-FUSED Post-Attn + Residual + Pre-FFN + In-SMEM 2-way INT8 Rot (FP16 partials!)
            k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(
                s_part_h, L.o.svh, lo, s_res, L.post_attn_norm, nullptr, -1, L.pre_ffn_norm, 1,
                use_lora ? s_xnorm : nullptr,
                L.mlp_gate.suh, x8_0, sc0, L.mlp_up.suh, x8_1, sc1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n, sp2, 2, sp3);

            half* pmg = s_part_h;
            half* pmu = pmg + (size_t)sp3 * n * FF;
            // Launch heavier of mlp_up/mlp_gate FIRST!
            WideBatch wb3; wb3.rows = n;
            if (L.mlp_up.w16 >= L.mlp_gate.w16) { wb3.add(L.mlp_up, x8_1, sc1, pmu, sp3); wb3.add(L.mlp_gate, x8_0, sc0, pmg, sp3); }
            else                                { wb3.add(L.mlp_gate, x8_0, sc0, pmg, sp3); wb3.add(L.mlp_up, x8_1, sc1, pmu, sp3); }
            run_exl3_wide_batch(st, wb3);

            // Place FP16 lmg_h/lmu_h in the FREE upper 19.5 MiB of s_part -> enables FULL WIDE_M=256 prefill with LoRA!
            half *lmg_h = nullptr, *lmu_h = nullptr;
            if (use_lora) {
                lmg_h = reinterpret_cast<half*>(s_part + (size_t)WIDE_M * FF);
                lmu_h = lmg_h + (size_t)n * FF;
                LoraMultiBatchF16 lb3; lb3.r = LL.rank; lb3.base_scale = LL.base_scale;
                lb3.add(LL.gate, lmg_h); lb3.add(LL.up, lmu_h);
                launch_lora_multi(st, lb3, s_xnorm, s_lora_z, n, d_lora_mult, nullptr);
            }

            // Fused SwiGLU (FP16 partials + FP16 LoRA deltas!) + Per-Split INT8 mlp_down Rotate!
            int8_t* x8_dn = x8_0;
            k_mg2_pf_swiglu_rot_s8<4, half><<<dim3(sp4, n), 256, 0, st>>>(
                pmg, L.mlp_gate.svh, lmg_h, pmu, L.mlp_up.svh, lmu_h,
                L.mlp_down.suh, x8_dn, sc0, use_lora ? s_unrot_tmp : nullptr, n, sp3, sp3);

            WideBatch wb4; wb4.rows = n; wb4.add(L.mlp_down, x8_dn, sc0, s_part_h, sp4);
            run_exl3_wide_batch(st, wb4);
            float* ld = nullptr;
            if (use_lora) {
                // Place ld (<=6.5 MiB) in upper half of s_part ([19.5..26.0 MiB)) — 100% disjoint from part_down ([0..13.0 MiB)) & s_unrot_tmp!
                ld = s_part + (size_t)WIDE_M * FF;
                launch_lora_proj(st, LL.down, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, ld, n, d_lora_mult, nullptr);
            }

            const int tap_slot = (inject_df && df_loaded) ? tap_slot_for_after_layer(l) : -1;
            if (l + 1 < NLAY) {
                const TargetLayer& LN = layers[l + 1];
                const bool next_lora  = lora_loaded && lora[l + 1].active;
                k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(
                    s_part_h, L.mlp_down.svh, ld, s_res, L.post_ffn_norm,
                    s_taps_bf16, tap_slot, LN.in_norm, 1, next_lora ? s_xnorm : nullptr,
                    LN.q.suh, x8_0, sc0, LN.k.suh, x8_1, sc1, LN.v.suh, x8_2, sc2, LN.gate.suh, x8_3, sc3,
                    n, sp4, 4, sp1);
            } else {
                k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(
                    s_part_h, L.mlp_down.svh, ld, s_res, L.post_ffn_norm,
                    s_taps_bf16, tap_slot, compute_logits ? final_norm : nullptr, 0, compute_logits ? s_xnorm : nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    n, sp4, 0, 1);
            }
        }

        // Compute exact FP16 lm_head on LAST token BEFORE dflash_inject overwrites s_xnorm/s_res!
        // Uses s_q_f16 for lm_head rotated input so s_logits has ZERO overlap!
        int out_tok = -1;
        if (compute_logits) {
            k_exl3_rot_in_f16<<<dim3(DIM / 128, 1), 32, 0, st>>>(s_xnorm + (size_t)(n - 1) * DIM, lm_head.suh, s_q_f16, DIM);
            const bool need_log = (sp.temperature > 0.0f);
            launch_lm_head_fused<1>(st, s_q_f16, need_log ? s_logits : nullptr, 1, nullptr, nullptr);
            k_mg2_argmax_reduce<<<1, 256, 0, st>>>(s_blk_max_v, s_blk_max_i, d_amax, 1, nullptr);
            out_tok = finish_sample_slot(0, sp, slot_id);
        }
        if (inject_df && df_loaded) {
            dflash_inject_clean(0, n, pos0);
            CKV(cudaStreamSynchronize(st));
        } else if (!compute_logits) {
            CKV(cudaStreamSynchronize(st));
        }
        return out_tok;
    }

    int sample_from_topk(const int32_t* ids, const float* vals, int eff_k, const SamplingParams& sp, std::mt19937& gen) {
        if (sp.temperature <= 0.0f) return ids[0];
        const float inv_t = 1.0f / sp.temperature;
        const float mx = vals[0];
        double sum = 0.0;
        float pr[64];
        for (int i = 0; i < eff_k; ++i) { pr[i] = expf((vals[i] - mx) * inv_t); sum += pr[i]; }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        float cum = 0.0f;
        int n_keep = 0;
        for (int i = 0; i < eff_k; ++i) {
            pr[i] *= inv_s; cum += pr[i]; n_keep = i + 1;
            if (sp.top_p < 1.0f && cum >= sp.top_p) break;
        }
        std::uniform_real_distribution<float> dist(0.0f, cum);
        float u = dist(gen), c = 0.0f;
        for (int i = 0; i < n_keep; ++i) { c += pr[i]; if (u <= c) return ids[i]; }
        return ids[n_keep - 1];
    }

    int finish_sample_slot(int row, const SamplingParams& sp, int slot_id = 0) {
        if (sp.temperature <= 0.0f) {
            CKV(cudaMemcpyAsync(h_amax, d_amax, (size_t)(row + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CKV(cudaStreamSynchronize(st));
            return h_amax[row];
        }
        const int eff_k = (sp.top_k > 0 && sp.top_k <= 64) ? sp.top_k : 64;
        k_mg2_topk64<<<row + 1, 512, 0, st>>>(s_logits, s_blk_max_v, d_topk_ids, d_topk_vals, eff_k, row + 1, nullptr);
        CKV(cudaMemcpyAsync(h_topk_ids,  d_topk_ids  + (size_t)row * eff_k, eff_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CKV(cudaMemcpyAsync(h_topk_vals, d_topk_vals + (size_t)row * eff_k, eff_k * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CKV(cudaStreamSynchronize(st));
        std::mt19937& gen = (slot_id >= 0 && slot_id < (int)slot_rng.size()) ? slot_rng[slot_id] : rng;
        return sample_from_topk(h_topk_ids, h_topk_vals, eff_k, sp, gen);
    }

    // ---- True Lockstep Continuous-Batching Forward Pass for B <= 32 (100% CUDA-Graph Capturable!)
    template <int M>
    void run_batch_f16(bool need_logits, cudaStream_t s) {
        int sp1, sp2, sp4;
        get_base_splits(M, sp1, sp2, sp4);

        const size_t xrot_stride = (size_t)M * DIM;
        half* xr0 = s_xrot_f16;
        half* xr1 = xr0 + xrot_stride;
        half* xr2 = xr1 + xrot_stride;
        half* xr3 = xr2 + xrot_stride;

        const bool l0_lora = lora_loaded && lora[0].active;
        k_mg2_embed_norm_rot<<<M, 256, 0, s>>>(
            d_emb_bf16, nullptr, d_sp, s_res, layers[0].in_norm,
            l0_lora ? s_xnorm : nullptr,
            layers[0].q.suh, xr0, layers[0].k.suh, xr1, layers[0].v.suh, xr2, layers[0].gate.suh, xr3,
            M, 4);

        const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);
        const bool use_fast_norm = (opt.fast_norm != 0);
        auto run_post_res_pre = [&](const float* part_sub, const half* svh_sub, const float* lora_sub,
                                    const uint16_t* post_w, const uint16_t* pre_w, int pre_centered, float* x_norm_out,
                                    const half* suh0, half* oxr0, const half* suh1, half* oxr1,
                                    const half* suh2, half* oxr2, const half* suh3, half* oxr3,
                                    int split, int n_rot) {
            if (use_fast_norm) {
                dim3 gn(NORM_CHUNKS, M);
                k_mg2_post_red_ss<<<gn, 128, 0, s>>>(part_sub, svh_sub, lora_sub, s_unrot_tmp, s_norm_ss0, M, split, d_sp);
                k_mg2_post_norm_res_ss<<<gn, 128, 0, s>>>(s_unrot_tmp, s_norm_ss0, s_res, post_w, nullptr, -1, s_norm_ss1, M, d_sp);
                if (pre_w || x_norm_out || n_rot > 0) {
                    k_mg2_pre_norm_rot<<<gn, 128, 0, s>>>(
                        s_res, s_norm_ss1, pre_w, pre_centered, x_norm_out,
                        suh0, oxr0, suh1, oxr1, suh2, oxr2, suh3, oxr3, M, n_rot, d_sp);
                }
            } else {
                k_mg2_post_res_pre_rot<<<M, 256, 0, s>>>(
                    part_sub, svh_sub, lora_sub, s_res, post_w, nullptr, -1,
                    pre_w, pre_centered, x_norm_out,
                    suh0, oxr0, suh1, oxr1, suh2, oxr2, suh3, oxr3, M, split, n_rot, d_sp);
            }
        };

        for (int l = 0; l < NLAY; ++l) {
            const TargetLayer& L = layers[l];
            const bool use_lora = lora_loaded && lora[l].active;
            const LoraLayer& LL = lora[l];

            float* pq = s_part;
            float* pk = pq + (size_t)sp1 * M * Q_DIM;
            float* pv = pk + (size_t)sp1 * M * KV_DIM;
            float* pg = pv + (size_t)sp1 * M * KV_DIM;
            Exl3CtaBatch b1;
            add_b1_ordered(b1, L, xr0, xr1, xr2, xr3, pq, pk, pv, pg, sp1);
            dispatch_exl3_cta_f16<M>(s, b1);

            float *lq = nullptr, *lk = nullptr, *lv = nullptr, *lg = nullptr;
            if (use_lora) {
                lq = s_lora_d0; lk = s_lora_d1; lv = s_lora_d2; lg = s_lora_d3;
                LoraMultiBatch lb1; lb1.r = LL.rank; lb1.base_scale = LL.base_scale;
                lb1.add(LL.q, lq); lb1.add(LL.k, lk); lb1.add(LL.v, lv); lb1.add(LL.g, lg);
                launch_lora_multi(s, lb1, s_xnorm, s_lora_z, M, d_lora_mult, nullptr, &d_bp->B);
            }

            k_mg2_qkv_prep_batch<float><<<dim3(NQH + NKVH, M), 32, 0, s>>>(
                pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, lq, lk, lv,
                s_q_f16, L.swa_kv, L.glb_kv, L.is_swa ? 1 : 0, opt.kv_mode, M, sp1, d_bp);

            const int nch = L.is_swa ? SWA_SPLITS : ATTN_SPLITS;
            dim3 ga(nch, NKVH, M);
            if (L.is_swa)              launch_batch_attn_tc<1, 0>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else if (kv_type_tpl == 2) launch_batch_attn_tc<0, 2>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else if (kv_type_tpl == 1) launch_batch_attn_tc<0, 1>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else                       launch_batch_attn_tc<0, 0>(s, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);

            const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
            k_mg2_attn_merge_gate_rot<<<dim3(NQH, M), 32, 0, s>>>(
                s_part_m, s_part_l, s_part_o, pg, L.gate.svh, lg,
                L.o.suh, xr0, use_lora ? s_unrot_tmp : nullptr, nch, sp1, M, inv_had_v, nullptr, &d_bp->B);

            Exl3CtaBatch b2; b2.add(L.o, xr0, s_part, sp2);
            dispatch_exl3_cta_f16<M>(s, b2);
            float* lo = nullptr;
            if (use_lora) {
                lo = s_lora_d0;
                launch_lora_proj(s, LL.o, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, lo, M, d_lora_mult, nullptr, false, &d_bp->B);
            }

            run_post_res_pre(s_part, L.o.svh, lo, L.post_attn_norm, L.pre_ffn_norm, 1,
                             use_lora ? s_xnorm : nullptr,
                             L.mlp_gate.suh, xr0, L.mlp_up.suh, xr1, nullptr, nullptr, nullptr, nullptr, sp2, 2);

            int sp3g, sp3u;
            get_b3_splits(M, L.mlp_gate.w16, L.mlp_up.w16, sp3g, sp3u);
            float* pmg = s_part;
            float* pmu = pmg + (size_t)sp3g * M * FF;
            Exl3CtaBatch b3;
            add_b3_ordered(b3, L, xr0, xr1, pmg, pmu, sp3g, sp3u);
            dispatch_exl3_cta_f16<M>(s, b3);
            float *lmg = nullptr, *lmu = nullptr;
            if (use_lora) {
                lmg = s_lora_d0; lmu = s_lora_d1;
                LoraMultiBatch lb3; lb3.r = LL.rank; lb3.base_scale = LL.base_scale;
                lb3.add(LL.gate, lmg); lb3.add(LL.up, lmu);
                launch_lora_multi(s, lb3, s_xnorm, s_lora_z, M, d_lora_mult, nullptr, &d_bp->B);
            }

            k_mg2_swiglu_rot_f16<<<dim3(FF / 128, M), 32, 0, s>>>(
                pmg, L.mlp_gate.svh, lmg, pmu, L.mlp_up.svh, lmu,
                L.mlp_down.suh, xr0, use_lora ? s_unrot_tmp : nullptr, M, sp3g, sp3u, d_sp);

            Exl3CtaBatch b4; b4.add(L.mlp_down, xr0, s_part, sp4);
            dispatch_exl3_cta_f16<M>(s, b4);
            float* ld = nullptr;
            if (use_lora) {
                ld = s_lora_d0;
                launch_lora_proj(s, LL.down, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, ld, M, d_lora_mult, nullptr, false, &d_bp->B);
            }

            if (l + 1 < NLAY) {
                const TargetLayer& LN = layers[l + 1];
                const bool next_lora  = lora_loaded && lora[l + 1].active;
                run_post_res_pre(s_part, L.mlp_down.svh, ld, L.post_ffn_norm, LN.in_norm, 1,
                                 next_lora ? s_xnorm : nullptr,
                                 LN.q.suh, xr0, LN.k.suh, xr1, LN.v.suh, xr2, LN.gate.suh, xr3, sp4, 4);
            } else {
                run_post_res_pre(s_part, L.mlp_down.svh, ld, L.post_ffn_norm, final_norm, 0, nullptr,
                                 lm_head.suh, s_q_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sp4, 1);
            }
        }

        launch_lm_head_fused<M>(s, s_q_f16, need_logits ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
        k_mg2_argmax_reduce<<<M, 256, 0, s>>>(s_blk_max_v, s_blk_max_i, d_amax, M, d_sp);
    }

    // ---- Wide Continuous-Batching Forward Pass for 33 <= B <= 64 (INT8 Tensor Core 624 TOPS on A100!)
    void run_batch_wide_trunk(int B) {
        k_mg2_embed_norm_rot<<<B, 256, 0, st>>>(
            d_emb_bf16, d_bp->toks, nullptr, s_res, layers[0].in_norm, s_xnorm,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, B, 0, nullptr);

        const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);
        const int sp1 = 1, sp2 = 2, sp3 = 1, sp4 = 4;

        half* s_part_h = reinterpret_cast<half*>(s_part);
        int8_t* x8_0 = s_xrot_s8;
        int8_t* x8_1 = x8_0 + (size_t)B * DIM;
        int8_t* x8_2 = x8_1 + (size_t)B * DIM;
        int8_t* x8_3 = x8_2 + (size_t)B * DIM;
        const size_t sc_str = (size_t)MAX_SPLIT * WIDE_M;
        float* sc0 = s_xsc; float* sc1 = sc0 + sc_str; float* sc2 = sc1 + sc_str; float* sc3 = sc2 + sc_str;

        k_exl3_rot_in_s8_wide_multi<<<dim3(sp1, B), 256, 0, st>>>(
            s_xnorm, DIM, 4, sp1,
            layers[0].q.suh, x8_0, sc0, layers[0].k.suh, x8_1, sc1,
            layers[0].v.suh, x8_2, sc2, layers[0].gate.suh, x8_3, sc3);

        for (int l = 0; l < NLAY; ++l) {
            const TargetLayer& L = layers[l];
            const bool use_lora = lora_loaded && lora[l].active;
            const LoraLayer& LL = lora[l];

            half* pq = s_part_h;
            half* pk = pq + (size_t)sp1 * B * Q_DIM;
            half* pv = pk + (size_t)sp1 * B * KV_DIM;
            half* pg = pv + (size_t)sp1 * B * KV_DIM;
            WideBatch wb1; wb1.rows = B;
            wb1.add(L.q, x8_0, sc0, pq, sp1); wb1.add(L.k, x8_1, sc1, pk, sp1);
            wb1.add(L.v, x8_2, sc2, pv, sp1); wb1.add(L.gate, x8_3, sc3, pg, sp1);
            run_exl3_wide_batch(st, wb1);

            float *lq = nullptr, *lk = nullptr, *lv = nullptr, *lg = nullptr;
            if (use_lora) {
                lq = s_unrot_tmp + (size_t)B * Q_DIM;
                lk = lq + (size_t)B * Q_DIM;
                lv = lk + (size_t)B * KV_DIM;
                lg = lv + (size_t)B * KV_DIM;
                LoraMultiBatch lb1; lb1.r = LL.rank; lb1.base_scale = LL.base_scale;
                lb1.add(LL.q, lq); lb1.add(LL.k, lk); lb1.add(LL.v, lv); lb1.add(LL.g, lg);
                launch_lora_multi(st, lb1, s_xnorm, s_lora_z, B, d_lora_mult, nullptr);
            }

            k_mg2_qkv_prep_batch<half><<<dim3(NQH + NKVH, B), 32, 0, st>>>(
                pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, lq, lk, lv,
                s_q_f16, L.swa_kv, L.glb_kv, L.is_swa ? 1 : 0, opt.kv_mode, B, sp1, d_bp);

            // nch <= 16 guarantees 64 * 2 * 16 = 2048 <= 32 * 2 * 32 -> fits inside existing 16.8 MiB s_part_o!
            const int nch = L.is_swa ? SWA_SPLITS : 16;
            dim3 ga(nch, NKVH, B);
            if (L.is_swa)              launch_batch_attn_tc<1, 0>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else if (kv_type_tpl == 2) launch_batch_attn_tc<0, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else if (kv_type_tpl == 1) launch_batch_attn_tc<0, 1>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);
            else                       launch_batch_attn_tc<0, 0>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, d_bp);

            const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
            k_mg2_pf_attn_gate_rot_s8<2><<<dim3(sp2, B), 256, 0, st>>>(
                s_part_o, s_part_m, s_part_l, s_part_o, pg, L.gate.svh, lg,
                L.o.suh, x8_0, sc0, use_lora ? s_unrot_tmp : nullptr, B, nch, sp1, inv_had_v);

            WideBatch wb2; wb2.rows = B; wb2.add(L.o, x8_0, sc0, s_part_h, sp2);
            run_exl3_wide_batch(st, wb2);
            float* lo = nullptr;
            if (use_lora) {
                lo = s_unrot_tmp + (size_t)B * Q_DIM;
                launch_lora_proj(st, LL.o, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, lo, B, d_lora_mult, nullptr);
            }

            k_mg2_pf_post_res_pre_rot_s8<<<B, 256, 0, st>>>(
                s_part_h, L.o.svh, lo, s_res, L.post_attn_norm, nullptr, -1, L.pre_ffn_norm, 1,
                use_lora ? s_xnorm : nullptr,
                L.mlp_gate.suh, x8_0, sc0, L.mlp_up.suh, x8_1, sc1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                B, sp2, 2, sp3);

            half* pmg = s_part_h;
            half* pmu = pmg + (size_t)sp3 * B * FF;
            WideBatch wb3; wb3.rows = B;
            if (L.mlp_up.w16 >= L.mlp_gate.w16) { wb3.add(L.mlp_up, x8_1, sc1, pmu, sp3); wb3.add(L.mlp_gate, x8_0, sc0, pmg, sp3); }
            else                                { wb3.add(L.mlp_gate, x8_0, sc0, pmg, sp3); wb3.add(L.mlp_up, x8_1, sc1, pmu, sp3); }
            run_exl3_wide_batch(st, wb3);

            half *lmg_h = nullptr, *lmu_h = nullptr;
            if (use_lora) {
                lmg_h = reinterpret_cast<half*>(s_part + (size_t)WIDE_M * FF);
                lmu_h = lmg_h + (size_t)B * FF;
                LoraMultiBatchF16 lb3; lb3.r = LL.rank; lb3.base_scale = LL.base_scale;
                lb3.add(LL.gate, lmg_h); lb3.add(LL.up, lmu_h);
                launch_lora_multi(st, lb3, s_xnorm, s_lora_z, B, d_lora_mult, nullptr);
            }

            k_mg2_pf_swiglu_rot_s8<4, half><<<dim3(sp4, B), 256, 0, st>>>(
                pmg, L.mlp_gate.svh, lmg_h, pmu, L.mlp_up.svh, lmu_h,
                L.mlp_down.suh, x8_0, sc0, use_lora ? s_unrot_tmp : nullptr, B, sp3, sp3);

            WideBatch wb4; wb4.rows = B; wb4.add(L.mlp_down, x8_0, sc0, s_part_h, sp4);
            run_exl3_wide_batch(st, wb4);
            float* ld = nullptr;
            if (use_lora) {
                ld = s_part + (size_t)WIDE_M * FF;
                launch_lora_proj(st, LL.down, LL.rank, LL.base_scale, s_unrot_tmp, s_lora_z, ld, B, d_lora_mult, nullptr);
            }

            if (l + 1 < NLAY) {
                const TargetLayer& LN = layers[l + 1];
                const bool next_lora  = lora_loaded && lora[l + 1].active;
                k_mg2_pf_post_res_pre_rot_s8<<<B, 256, 0, st>>>(
                    s_part_h, L.mlp_down.svh, ld, s_res, L.post_ffn_norm,
                    nullptr, -1, LN.in_norm, 1, next_lora ? s_xnorm : nullptr,
                    LN.q.suh, x8_0, sc0, LN.k.suh, x8_1, sc1, LN.v.suh, x8_2, sc2, LN.gate.suh, x8_3, sc3,
                    B, sp4, 4, sp1);
            } else {
                k_mg2_pf_post_res_pre_rot_s8<<<B, 256, 0, st>>>(
                    s_part_h, L.mlp_down.svh, ld, s_res, L.post_ffn_norm,
                    nullptr, -1, final_norm, 0, s_xnorm,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    B, sp4, 0, 1);
            }
        }
    }

    bool decode_batch_internal(const int* slots, const int* toks, const int* positions, int B,
                               const SamplingParams* sps, int* out_toks) {
        if (!loaded || B <= 0 || B > MAX_BATCH) return false;
        for (int i = 0; i < B; ++i) {
            if (slots[i] < 0 || slots[i] >= max_slots || positions[i] < 0 || positions[i] >= opt.max_ctx) return false;
        }
        if (B == 1) {
            out_toks[0] = decode_one_slot_internal(slots[0], toks[0], positions[0], sps[0]);
            return true;
        }

        // Invalidate DFlash-2 owner if that slot advances without DFlash injection
        for (int i = 0; i < B; ++i) {
            if (df_owner_valid && slots[i] == df_owner_slot) df_owner_valid = false;
        }

        h_bp->B = B;
        bool any_stoch = false;
        int max_k = 64;
        for (int i = 0; i < B; ++i) {
            h_bp->toks[i]      = toks[i];
            h_bp->slot_ids[i]  = slots[i];
            h_bp->positions[i] = positions[i];
            if (sps[i].temperature > 0.0f) any_stoch = true;
        }
        if (B <= 32) {
            const int bmode = (B <= 8) ? 0 : ((B <= 16) ? 1 : ((B <= 24) ? 2 : 3));
            cudaGraphExec_t gr = ensure_batch_graph(bmode, any_stoch);

            h_sp->pos0    = 0;
            h_sp->n_nodes = B;
            h_sp->slot_id = 0;
            for (int i = 0; i < B; ++i) h_sp->toks[i] = toks[i];
            CKV(cudaMemcpyAsync(d_bp, h_bp, sizeof(BatchParams), cudaMemcpyHostToDevice, st));
            CKV(cudaMemcpyAsync(d_sp, h_sp, sizeof(StepParams), cudaMemcpyHostToDevice, st));

            if (gr) {
                CKV(cudaGraphLaunch(gr, st));
            } else {
                if (bmode == 0)      run_batch_f16<8> (any_stoch, st);
                else if (bmode == 1) run_batch_f16<16>(any_stoch, st);
                else if (bmode == 2) run_batch_f16<24>(any_stoch, st);
                else                 run_batch_f16<32>(any_stoch, st);
            }

            if (!any_stoch) {
                CKV(cudaMemcpyAsync(h_amax, d_amax, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CKV(cudaStreamSynchronize(st));
                for (int i = 0; i < B; ++i) out_toks[i] = h_amax[i];
            } else {
                k_mg2_topk64<<<B, 512, 0, st>>>(s_logits, s_blk_max_v, d_topk_ids, d_topk_vals, max_k, B, nullptr);
                CKV(cudaMemcpyAsync(h_topk_ids,  d_topk_ids,  (size_t)B * max_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CKV(cudaMemcpyAsync(h_topk_vals, d_topk_vals, (size_t)B * max_k * sizeof(float),   cudaMemcpyDeviceToHost, st));
                CKV(cudaStreamSynchronize(st));
                for (int i = 0; i < B; ++i) {
                    const int eff_k = (sps[i].top_k > 0 && sps[i].top_k <= 64) ? sps[i].top_k : 64;
                    out_toks[i] = sample_from_topk(h_topk_ids + (size_t)i * max_k, h_topk_vals + (size_t)i * max_k,
                                                   eff_k, sps[i], slot_rng[slots[i]]);
                }
            }
        } else {
            CKV(cudaMemcpyAsync(d_bp, h_bp, sizeof(BatchParams), cudaMemcpyHostToDevice, st));
            run_batch_wide_trunk(B);
            // Score lm_head in chunks of <= 32 tokens using fused FP16 EXL3!
            for (int off = 0; off < B; off += 32) {
                const int cur = std::min(32, B - off);
                bool chunk_stoch = false;
                for (int i = 0; i < cur; ++i) if (sps[off + i].temperature > 0.0f) chunk_stoch = true;

                k_exl3_rot_in_f16<<<dim3(DIM / 128, cur), 32, 0, st>>>(
                    s_xnorm + (size_t)off * DIM, lm_head.suh, s_q_f16, DIM);
                h_sp->n_nodes = cur;
                CKV(cudaMemcpyAsync(d_sp, h_sp, sizeof(StepParams), cudaMemcpyHostToDevice, st));
                if (cur <= 8)       launch_lm_head_fused<8> (st, s_q_f16, chunk_stoch ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
                else if (cur <= 16) launch_lm_head_fused<16>(st, s_q_f16, chunk_stoch ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
                else if (cur <= 24) launch_lm_head_fused<24>(st, s_q_f16, chunk_stoch ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
                else                launch_lm_head_fused<32>(st, s_q_f16, chunk_stoch ? s_logits : nullptr, 1, &d_sp->n_nodes, d_sp);
                k_mg2_argmax_reduce<<<cur, 256, 0, st>>>(s_blk_max_v, s_blk_max_i, d_amax, cur, d_sp);

                if (!chunk_stoch) {
                    CKV(cudaMemcpyAsync(h_amax, d_amax, (size_t)cur * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    CKV(cudaStreamSynchronize(st));
                    for (int i = 0; i < cur; ++i) out_toks[off + i] = h_amax[i];
                } else {
                    k_mg2_topk64<<<cur, 512, 0, st>>>(s_logits, s_blk_max_v, d_topk_ids, d_topk_vals, max_k, cur, nullptr);
                    CKV(cudaMemcpyAsync(h_topk_ids,  d_topk_ids,  (size_t)cur * max_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    CKV(cudaMemcpyAsync(h_topk_vals, d_topk_vals, (size_t)cur * max_k * sizeof(float),   cudaMemcpyDeviceToHost, st));
                    CKV(cudaStreamSynchronize(st));
                    for (int i = 0; i < cur; ++i) {
                        const int eff_k = (sps[off + i].top_k > 0 && sps[off + i].top_k <= 64) ? sps[off + i].top_k : 64;
                        out_toks[off + i] = sample_from_topk(h_topk_ids + (size_t)i * max_k, h_topk_vals + (size_t)i * max_k,
                                                             eff_k, sps[off + i], slot_rng[slots[off + i]]);
                    }
                }
            }
        }

        for (int i = 0; i < B; ++i) slot_suffix[slots[i]].push(toks[i]);
        prof.steps++;
        return true;
    }

    bool fork_slot_internal(int src_slot, int dst_slot, int n_prefix) {
        if (!loaded || src_slot < 0 || src_slot >= max_slots || dst_slot < 0 || dst_slot >= max_slots) return false;
        if (n_prefix < 0 || n_prefix > opt.max_ctx) return false;
        if (src_slot != dst_slot && n_prefix > 0) {
            k_mg2_fork_kv<<<dim3(NLAY, NKVH), 256, 0, st>>>(all_kv, src_slot, dst_slot, n_prefix);
            CKV(cudaStreamSynchronize(st));
        }
        if (df_owner_valid && dst_slot == df_owner_slot && src_slot != dst_slot) df_owner_valid = false;
        slot_suffix[dst_slot].reset();
        return true;
    }

    // ---- Full Speculative Tree Decode Step (DFlash-2 + 1b Screen + M=16/24/32 Tree + Suffix Graft + Exact Verify!)
    void decode_spec_slot(int slot_id, int anchor_tok, int pos, int max_emit,
                          const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out) {
        *out = {};
        auto is_eos = [&](int t) {
            for (int i = 0; i < n_eos; ++i) if (t == eos_ids[i]) return true;
            return false;
        };

        const bool df_ok = df_loaded && opt.tree_width > 1 && max_emit > 1
                        && df_owner_valid && df_owner_slot == slot_id && df_owner_pos == pos;
        if (!df_ok) {
            int nxt = decode_one_slot_internal(slot_id, anchor_tok, pos, sp);
            out->n_commit = 1; out->committed[0] = anchor_tok; out->next_tok = nxt;
            if (is_eos(nxt)) out->hit_eos = 1;
            else if (max_emit > 0) { out->n_emit = 1; out->toks[0] = nxt; out->drafted[0] = 0; }
            return;
        }

        // 1. DFlash-2 GPU Draft + Host Best-First Tree32 + O(1) 4-Gram Suffix Grafting
        auto t0 = std::chrono::steady_clock::now();
        h_df_dp->pos0    = pos;
        h_df_dp->ctx_len = pos;
        h_df_dp->toks[0] = std::max(0, std::min(VOCAB - 1, anchor_tok));
        for (int i = 1; i < DF_BLOCK; ++i) h_df_dp->toks[i] = DF_MASK_TOK;

        cudaGraphExec_t df_gr = ensure_df_graph();
        CKV(cudaMemcpyAsync(d_df_dp, h_df_dp, sizeof(DfStepParams), cudaMemcpyHostToDevice, st));
        if (df_gr) CKV(cudaGraphLaunch(df_gr, st));
        else       record_df_draft(st);

        CKV(cudaMemcpyAsync(h_df_cids,  d_df_cids,  DF_SLOTS * DF_SEL_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CKV(cudaMemcpyAsync(h_df_cvals, d_df_cvals, DF_SLOTS * DF_SEL_TOPK * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CKV(cudaMemcpyAsync(h_df_gate,  d_df_gate,  DF_BLOCK * DF_SEL_RANK * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CKV(cudaStreamSynchronize(st));

        const bool stoch = (sp.temperature > 0.0f);
        const float eff_beta = stoch ? (opt.stoch_q_beta / std::max(0.05f, sp.temperature)) : opt.greedy_beta;
        const int max_d = std::min(TREE_DEPTH - 1, std::min(max_emit - 1, opt.max_ctx - pos - 1));
        SpecTreePlan plan{};
        build_spec_tree(
            anchor_tok, opt.tree_width, max_d,
            h_df_cids, h_df_cvals, h_df_gate,
            h_pred_cb.data(), h_succ_cb.data(),
            &slot_suffix[slot_id], (opt.use_suffix != 0 && !stoch),
            eff_beta, opt.u_scale_mode, &plan);
        total_grafted += plan.n_grafted;
        if (opt.dump_draft && prof.steps == 0) {
            fprintf(stderr, "[DUMP_DRAFT step=0 pos=%d anchor=%d tree_n=%d grafted=%d]\n",
                    pos, anchor_tok, plan.tree.n_nodes, plan.n_grafted);
            for (int s = 0; s < std::min(8, DF_SLOTS); ++s) {
                fprintf(stderr, "  slot %2d top5:", s + 1);
                for (int k = 0; k < 5; ++k) {
                    fprintf(stderr, " %d(%.2f)", h_df_cids[s * DF_SEL_TOPK + k], h_df_cvals[s * DF_SEL_TOPK + k]);
                }
                fprintf(stderr, "\n");
            }
            fprintf(stderr, "  tree toks:");
            for (int i = 0; i < plan.tree.n_nodes; ++i) fprintf(stderr, " %d(d%d,p%d)", plan.toks[i], plan.tree.depth[i], plan.parent[i]);
            fprintf(stderr, "\n");
        }
        auto t1 = std::chrono::steady_clock::now();
        prof.draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Parallel M=16/24/32 Target Tree Verification!
        const int n_nodes = plan.tree.n_nodes;
        run_verify(plan.toks, plan.tree, pos, stoch, slot_id);

        CommitPath path{};
        path.node[0] = 0;
        path.n = 1;
        out->committed[0] = anchor_tok;

        if (!stoch) {
            CKV(cudaMemcpyAsync(h_amax, d_amax, n_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CKV(cudaStreamSynchronize(st));
            auto t2 = std::chrono::steady_clock::now();
            prof.verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

            int u = 0;
            while (true) {
                const int t_next = h_amax[u];
                if (is_eos(t_next)) {
                    out->next_tok = t_next;
                    out->hit_eos  = 1;
                    break;
                }
                // Check if any child v of u matches exact target greedy argmax t_next!
                int match_v = -1;
                for (int i = 0; i < plan.n_children[u]; ++i) {
                    const int v = plan.children[u][i];
                    if (plan.toks[v] == t_next) { match_v = v; break; }
                }
                if (out->n_emit < max_emit) {
                    out->toks[out->n_emit]    = t_next;
                    out->drafted[out->n_emit] = (match_v >= 0) ? 1 : 0;
                    out->n_emit++;
                }
                if (match_v >= 0 && out->n_emit < max_emit && (pos + path.n) < opt.max_ctx) {
                    out->committed[path.n] = t_next;
                    path.node[path.n++]    = (uint8_t)match_v;
                    out->n_acc++;
                    u = match_v;
                } else {
                    out->next_tok = t_next;
                    break;
                }
            }
        } else {
            // Exact Lossless Stochastic Tree Rejection Sampling (SpecInfer / Sequoia theorem!)
            const int eff_k = (sp.top_k > 0 && sp.top_k <= 64) ? sp.top_k : 64;
            k_mg2_topk64<<<n_nodes, 512, 0, st>>>(s_logits, s_blk_max_v, d_topk_ids, d_topk_vals, eff_k, n_nodes, nullptr);
            CKV(cudaMemcpyAsync(h_topk_ids,  d_topk_ids,  (size_t)n_nodes * eff_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CKV(cudaMemcpyAsync(h_topk_vals, d_topk_vals, (size_t)n_nodes * eff_k * sizeof(float),   cudaMemcpyDeviceToHost, st));
            CKV(cudaStreamSynchronize(st));
            auto t2 = std::chrono::steady_clock::now();
            prof.verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

            const float inv_t = 1.0f / sp.temperature;
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);

            int u = 0;
            while (true) {
                const int32_t* ids  = h_topk_ids  + (size_t)u * eff_k;
                const float*   vals = h_topk_vals + (size_t)u * eff_k;
                const float mx = vals[0];
                double sum = 0.0;
                float p[64];
                for (int i = 0; i < eff_k; ++i) { p[i] = expf((vals[i] - mx) * inv_t); sum += p[i]; }
                const float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
                float cum = 0.0f;
                int n_keep = 0;
                for (int i = 0; i < eff_k; ++i) {
                    p[i] *= inv_s; cum += p[i]; n_keep = i + 1;
                    if (sp.top_p < 1.0f && cum >= sp.top_p) break;
                }
                if (cum > 0.0f && cum < 1.0f) { const float r = 1.0f / cum; for (int i = 0; i < n_keep; ++i) p[i] *= r; }

                float p_rem[64];
                for (int i = 0; i < n_keep; ++i) p_rem[i] = p[i];

                // Test each tree child v of u sequentially with exact residual adjustment
                int acc_v = -1;
                for (int ci = 0; ci < plan.n_children[u]; ++ci) {
                    const int v = plan.children[u][ci];
                    const int ctok = plan.toks[v];
                    const float qv = std::max(1e-6f, plan.node_q[v]);
                    int pidx = -1;
                    for (int i = 0; i < n_keep; ++i) if (ids[i] == ctok) { pidx = i; break; }
                    const float pv = (pidx >= 0) ? p_rem[pidx] : 0.0f;
                    const float alpha = std::min(1.0f, pv / qv);
                    if (u01(slot_rng[slot_id]) < alpha) {
                        acc_v = v;
                        break;
                    }
                    if (pidx >= 0) p_rem[pidx] = std::max(0.0f, p_rem[pidx] - qv);
                }

                if (acc_v >= 0) {
                    const int t_next = plan.toks[acc_v];
                    if (is_eos(t_next)) { out->next_tok = t_next; out->hit_eos = 1; break; }
                    if (out->n_emit < max_emit) {
                        out->toks[out->n_emit]    = t_next;
                        out->drafted[out->n_emit] = 1;
                        out->n_emit++;
                    }
                    if (out->n_emit < max_emit && (pos + path.n) < opt.max_ctx) {
                        out->committed[path.n] = t_next;
                        path.node[path.n++]    = (uint8_t)acc_v;
                        out->n_acc++;
                        u = acc_v;
                        continue;
                    } else {
                        out->next_tok = t_next;
                        break;
                    }
                }

                // All children rejected (or leaf): sample bonus token from normalized residual p_rem!
                float rsum = 0.0f;
                for (int i = 0; i < n_keep; ++i) rsum += p_rem[i];
                const float* dist_p = (rsum > 1e-7f) ? p_rem : p;
                const float dsum = (rsum > 1e-7f) ? rsum : 1.0f;
                float r = u01(slot_rng[slot_id]) * dsum, acc = 0.0f;
                int bonus = ids[n_keep - 1];
                for (int i = 0; i < n_keep; ++i) { acc += dist_p[i]; if (r <= acc) { bonus = ids[i]; break; } }

                if (is_eos(bonus)) { out->next_tok = bonus; out->hit_eos = 1; break; }
                if (out->n_emit < max_emit) {
                    out->toks[out->n_emit]    = bonus;
                    out->drafted[out->n_emit] = 0;
                    out->n_emit++;
                }
                out->next_tok = bonus;
                break;
            }
        }

        out->n_commit = path.n;

        // 3. Commit accepted KV slots + compact taps (ONLY if non-identity path!) + Inject accepted tokens into DFlash-2!
        auto t3 = std::chrono::steady_clock::now();
        bool need_move = false;
        for (int k = 0; k < path.n; ++k) if (path.node[k] != k) { need_move = true; break; }
        if (need_move) {
            k_mg2_commit_kv<<<dim3(NLAY, NKVH), 32, 0, st>>>(all_kv, pos, path, slot_id);
            k_mg2_compact_taps<<<dim3((DF_TAPS * DIM + 255) / 256), 256, 0, st>>>(s_taps_bf16, path);
        }
        auto t4 = std::chrono::steady_clock::now();
        // Queue inject asynchronously on `st` (ZERO redundant WDDM sync: next step's df_gr executes back-to-back on `st`!)
        dflash_inject_clean(0, path.n, pos);
        df_owner_pos = pos + path.n;
        auto t5 = std::chrono::steady_clock::now();

        prof.commit_ms += std::chrono::duration<double, std::milli>(t4 - t3).count();
        prof.inject_ms += std::chrono::duration<double, std::milli>(t5 - t4).count();
        prof.steps++;

        slot_suffix[slot_id].push_many(out->committed, path.n);
    }

    int decode_one_slot_internal(int slot_id, int tok, int pos, const SamplingParams& sp) {
        Tree32 tr{}; tr.set_linear(1);
        auto t0 = std::chrono::steady_clock::now();
        run_verify(&tok, tr, pos, sp.temperature > 0.0f, slot_id);
        int out = finish_sample_slot(0, sp, slot_id);
        auto t1 = std::chrono::steady_clock::now();
        if (df_loaded && df_owner_valid && df_owner_slot == slot_id && df_owner_pos == pos) {
            dflash_inject_clean(0, 1, pos);
            df_owner_pos = pos + 1;
            CKV(cudaStreamSynchronize(st));
        } else if (df_owner_valid && df_owner_slot == slot_id) {
            df_owner_valid = false;
        }
        auto t2 = std::chrono::steady_clock::now();
        prof.verify_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof.inject_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        prof.steps++;
        slot_suffix[slot_id].push(tok);
        return out;
    }
    // ---- Checkpoint / Session State Save & Restore (for drop-in mg2.dll server compatibility!)
    size_t swa_layer_bytes() const {
        return opt.swa_q8
            ? 2 * ((size_t)SWA_RING * NKVH * HD + (size_t)SWA_RING * NKVH * 4 * 2)
            : 2 * ((size_t)SWA_RING * NKVH * HD * sizeof(half));
    }
    size_t df_kv_layer_bytes() const {
        return 2 * ((size_t)DF_SWA * DF_NKVH * DF_HD + (size_t)DF_SWA * DF_NKVH * 4 * 2);
    }
    size_t glb_layer_bytes(int pos) const {
        const size_t p = (size_t)std::max(0, std::min(pos, opt.max_ctx));
        if (opt.kv_mode == KV_TQ3) return 2 * (p * NKVH * (8 * 4 + 4 * 4 + 2));
        if (opt.kv_mode == KV_Q4)  return 2 * (p * NKVH * (16 * 4 + 4 * 2));
        return 2 * (p * NKVH * HD * sizeof(half));
    }

    size_t ckpt_bytes(int /*pos*/) const {
        return NSWA * swa_layer_bytes() + (df_loaded ? DF_NLAY * df_kv_layer_bytes() : 0);
    }
    void ckpt_save_slot(int slot_id, void* dst, int /*pos*/) const {
        uint8_t* p = (uint8_t*)dst;
        auto cp = [&](const void* d, size_t n) { CKV(cudaMemcpyAsync(p, d, n, cudaMemcpyDeviceToHost, st)); p += n; };
        for (int l = 0; l < NLAY; ++l) {
            if (!layers[l].is_swa) continue;
            const SwaKv S = swa_kv_for_slot(layers[l].swa_kv, slot_id);
            if (S.use_q8) {
                cp(S.k_q8, (size_t)SWA_RING * NKVH * HD); cp(S.k_sc, (size_t)SWA_RING * NKVH * 4 * 2);
                cp(S.v_q8, (size_t)SWA_RING * NKVH * HD); cp(S.v_sc, (size_t)SWA_RING * NKVH * 4 * 2);
            } else {
                cp(S.K, (size_t)SWA_RING * NKVH * HD * 2); cp(S.V, (size_t)SWA_RING * NKVH * HD * 2);
            }
        }
        if (df_loaded) {
            for (int il = 0; il < DF_NLAY; ++il) {
                const DfKvQ8& K = df_layers[il].kv;
                cp(K.k_q8, (size_t)DF_SWA * DF_NKVH * DF_HD); cp(K.k_sc, (size_t)DF_SWA * DF_NKVH * 4 * 2);
                cp(K.v_q8, (size_t)DF_SWA * DF_NKVH * DF_HD); cp(K.v_sc, (size_t)DF_SWA * DF_NKVH * 4 * 2);
            }
        }
        if (st) CKV(cudaStreamSynchronize(st));
    }
    void ckpt_load_slot(int slot_id, const void* src, int pos) {
        const uint8_t* p = (const uint8_t*)src;
        auto cp = [&](void* d, size_t n) { CKV(cudaMemcpyAsync(d, p, n, cudaMemcpyHostToDevice, st)); p += n; };
        for (int l = 0; l < NLAY; ++l) {
            if (!layers[l].is_swa) continue;
            SwaKv S = swa_kv_for_slot(layers[l].swa_kv, slot_id);
            if (S.use_q8) {
                cp(S.k_q8, (size_t)SWA_RING * NKVH * HD); cp(S.k_sc, (size_t)SWA_RING * NKVH * 4 * 2);
                cp(S.v_q8, (size_t)SWA_RING * NKVH * HD); cp(S.v_sc, (size_t)SWA_RING * NKVH * 4 * 2);
            } else {
                cp(S.K, (size_t)SWA_RING * NKVH * HD * 2); cp(S.V, (size_t)SWA_RING * NKVH * HD * 2);
            }
        }
        if (df_loaded) {
            for (int il = 0; il < DF_NLAY; ++il) {
                DfKvQ8& K = df_layers[il].kv;
                cp(K.k_q8, (size_t)DF_SWA * DF_NKVH * DF_HD); cp(K.k_sc, (size_t)DF_SWA * DF_NKVH * 4 * 2);
                cp(K.v_q8, (size_t)DF_SWA * DF_NKVH * DF_HD); cp(K.v_sc, (size_t)DF_SWA * DF_NKVH * 4 * 2);
            }
            df_owner_slot = slot_id;
            df_owner_pos = pos;
            df_owner_valid = true;
        }
        if (st) CKV(cudaStreamSynchronize(st));
    }
    size_t state_bytes(int pos) const {
        return ckpt_bytes(pos) + NGLOBAL * glb_layer_bytes(pos);
    }
    void state_save_slot(int slot_id, void* dst, int pos) const {
        ckpt_save_slot(slot_id, dst, pos);
        uint8_t* p = (uint8_t*)dst + ckpt_bytes(pos);
        const size_t npos = (size_t)std::max(0, std::min(pos, opt.max_ctx));
        auto cp = [&](const void* d, size_t n) { if (n) CKV(cudaMemcpyAsync(p, d, n, cudaMemcpyDeviceToHost, st)); p += n; };
        for (int l = 0; l < NLAY; ++l) {
            if (layers[l].is_swa) continue;
            const GlobalKv G = glb_kv_for_slot(layers[l].glb_kv, slot_id);
            if (G.mode == KV_TQ3) {
                cp(G.k_lo2, npos * NKVH * 32); cp(G.k_hi1, npos * NKVH * 16); cp(G.k_sc, npos * NKVH * 2);
                cp(G.v_lo2, npos * NKVH * 32); cp(G.v_hi1, npos * NKVH * 16); cp(G.v_sc, npos * NKVH * 2);
            } else if (G.mode == KV_Q4) {
                cp(G.k_q4, npos * NKVH * 64); cp(G.k_s4, npos * NKVH * 8);
                cp(G.v_q4, npos * NKVH * 64); cp(G.v_s4, npos * NKVH * 8);
            } else {
                cp(G.k_f16, npos * NKVH * HD * 2); cp(G.v_f16, npos * NKVH * HD * 2);
            }
        }
        if (st) CKV(cudaStreamSynchronize(st));
    }
    void state_load_slot(int slot_id, const void* src, int pos) {
        ckpt_load_slot(slot_id, src, pos);
        const uint8_t* p = (const uint8_t*)src + ckpt_bytes(pos);
        const size_t npos = (size_t)std::max(0, std::min(pos, opt.max_ctx));
        auto cp = [&](void* d, size_t n) { if (n) CKV(cudaMemcpyAsync(d, p, n, cudaMemcpyHostToDevice, st)); p += n; };
        for (int l = 0; l < NLAY; ++l) {
            if (layers[l].is_swa) continue;
            GlobalKv G = glb_kv_for_slot(layers[l].glb_kv, slot_id);
            if (G.mode == KV_TQ3) {
                cp(G.k_lo2, npos * NKVH * 32); cp(G.k_hi1, npos * NKVH * 16); cp(G.k_sc, npos * NKVH * 2);
                cp(G.v_lo2, npos * NKVH * 32); cp(G.v_hi1, npos * NKVH * 16); cp(G.v_sc, npos * NKVH * 2);
            } else if (G.mode == KV_Q4) {
                cp(G.k_q4, npos * NKVH * 64); cp(G.k_s4, npos * NKVH * 8);
                cp(G.v_q4, npos * NKVH * 64); cp(G.v_s4, npos * NKVH * 8);
            } else {
                cp(G.k_f16, npos * NKVH * HD * 2); cp(G.v_f16, npos * NKVH * HD * 2);
            }
        }
        if (st) CKV(cudaStreamSynchronize(st));
    }
    void run_cuda_profile() {
        if (!loaded) return;
        CKV(cudaStreamSynchronize(st));
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        auto time_fn = [&](auto fn) -> double {
            cudaEventRecord(ev0, st);
            fn();
            cudaEventRecord(ev1, st);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            return (double)ms;
        };

        // 1. Target Verify M=16 breakdown (at pos0=1024, KV populated via prefill)
        {
            const int M = 16;
            int sp1, sp2, sp4;
            get_base_splits(M, sp1, sp2, sp4);
            h_sp->pos0 = 1024; h_sp->n_nodes = M;
            for (int i = 0; i < M; ++i) h_sp->toks[i] = 1000 + i;
            h_tree->set_linear(M);
            cudaMemcpyAsync(d_sp, h_sp, sizeof(StepParams), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_tree, h_tree, sizeof(Tree32), cudaMemcpyHostToDevice, st);
            // Warmup once
            record_target_verify<16>(false, st);
            cudaStreamSynchronize(st);

            double t_emb=0, t_b1=0, t_qkv=0, t_aswa=0, t_aglb=0, t_amrg=0, t_b2=0, t_n1=0, t_b3=0, t_swi=0, t_b4=0, t_n2=0, t_lm=0, t_lmr=0;
            const size_t xrot_stride = (size_t)M * DIM;
            half* xr0 = s_xrot_f16; half* xr1 = xr0 + xrot_stride; half* xr2 = xr1 + xrot_stride; half* xr3 = xr2 + xrot_stride;
            const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);
            const bool use_fn = (opt.fast_norm != 0);

            t_emb = time_fn([&](){
                k_mg2_embed_norm_rot<<<M, 256, 0, st>>>(d_emb_bf16, nullptr, d_sp, s_res, layers[0].in_norm, nullptr,
                    layers[0].q.suh, xr0, layers[0].k.suh, xr1, layers[0].v.suh, xr2, layers[0].gate.suh, xr3, M, 4);
            });
            int sp3g_l0 = 1, sp3u_l0 = 1;
            for (int l = 0; l < NLAY; ++l) {
                const TargetLayer& L = layers[l];
                int sp3g, sp3u;
                get_b3_splits(M, L.mlp_gate.w16, L.mlp_up.w16, sp3g, sp3u);
                if (l == 0) { sp3g_l0 = sp3g; sp3u_l0 = sp3u; }
                float* pq = s_part; float* pk = pq + (size_t)sp1 * M * Q_DIM;
                float* pv = pk + (size_t)sp1 * M * KV_DIM; float* pg = pv + (size_t)sp1 * M * KV_DIM;
                t_b1 += time_fn([&](){
                    Exl3CtaBatch b1; add_b1_ordered(b1, L, xr0, xr1, xr2, xr3, pq, pk, pv, pg, sp1);
                    dispatch_exl3_cta_f16<16>(st, b1);
                });
                t_qkv += time_fn([&](){
                    k_mg2_qkv_prep<<<dim3(NQH + NKVH, M), 32, 0, st>>>(pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, nullptr, nullptr, nullptr,
                        s_q_f16, L.swa_kv, L.glb_kv, L.is_swa ? 1 : 0, opt.kv_mode, M, sp1, &d_sp->pos0, 0, d_tree);
                });
                const int nch = L.is_swa ? SWA_SPLITS : ATTN_SPLITS;
                dim3 ga(nch, NKVH, (M + 3) / 4);
                double ta = time_fn([&](){
                    if (L.is_swa) launch_verify_attn_tc<1, 0>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree);
                    else if (kv_type_tpl == 2) launch_verify_attn_tc<0, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree);
                    else if (kv_type_tpl == 1) launch_verify_attn_tc<0, 1>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree);
                    else launch_verify_attn_tc<0, 0>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nch, M, &d_sp->pos0, d_tree);
                });
                if (L.is_swa) t_aswa += ta; else t_aglb += ta;
                const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
                t_amrg += time_fn([&](){
                    k_mg2_attn_merge_gate_rot<<<dim3(NQH, M), 32, 0, st>>>(s_part_m, s_part_l, s_part_o, pg, L.gate.svh, nullptr,
                        L.o.suh, xr0, nullptr, nch, sp1, M, inv_had_v, d_tree);
                });
                t_b2 += time_fn([&](){
                    Exl3CtaBatch b2; b2.add(L.o, xr0, s_part, sp2); dispatch_exl3_cta_f16<16>(st, b2);
                });
                t_n1 += time_fn([&](){
                    if (use_fn) {
                        dim3 gn(NORM_CHUNKS, M);
                        k_mg2_post_red_ss<<<gn, 128, 0, st>>>(s_part, L.o.svh, nullptr, s_unrot_tmp, s_norm_ss0, M, sp2, d_sp);
                        k_mg2_post_norm_res_ss<<<gn, 128, 0, st>>>(s_unrot_tmp, s_norm_ss0, s_res, L.post_attn_norm, nullptr, -1, s_norm_ss1, M, d_sp);
                        k_mg2_pre_norm_rot<<<gn, 128, 0, st>>>(s_res, s_norm_ss1, L.pre_ffn_norm, 1, nullptr, L.mlp_gate.suh, xr0, L.mlp_up.suh, xr1, nullptr, nullptr, nullptr, nullptr, M, 2, d_sp);
                    } else {
                        k_mg2_post_res_pre_rot<<<M, 256, 0, st>>>(s_part, L.o.svh, nullptr, s_res, L.post_attn_norm, nullptr, -1, L.pre_ffn_norm, 1, nullptr, L.mlp_gate.suh, xr0, L.mlp_up.suh, xr1, nullptr, nullptr, nullptr, nullptr, M, sp2, 2, d_sp);
                    }
                });
                float* pmg = s_part; float* pmu = pmg + (size_t)sp3g * M * FF;
                t_b3 += time_fn([&](){
                    Exl3CtaBatch b3; add_b3_ordered(b3, L, xr0, xr1, pmg, pmu, sp3g, sp3u); dispatch_exl3_cta_f16<16>(st, b3);
                });
                t_swi += time_fn([&](){
                    k_mg2_swiglu_rot_f16<<<dim3(FF / 128, M), 32, 0, st>>>(pmg, L.mlp_gate.svh, nullptr, pmu, L.mlp_up.svh, nullptr, L.mlp_down.suh, xr0, nullptr, M, sp3g, sp3u, d_sp);
                });
                t_b4 += time_fn([&](){
                    Exl3CtaBatch b4; b4.add(L.mlp_down, xr0, s_part, sp4); dispatch_exl3_cta_f16<16>(st, b4);
                });
                const int tap_slot = df_loaded ? tap_slot_for_after_layer(l) : -1;
                t_n2 += time_fn([&](){
                    const uint16_t* pw = (l + 1 < NLAY) ? layers[l + 1].in_norm : final_norm;
                    const int pc = (l + 1 < NLAY) ? 1 : 0;
                    const half* s0 = (l + 1 < NLAY) ? layers[l + 1].q.suh : lm_head.suh;
                    half* x0 = (l + 1 < NLAY) ? xr0 : s_q_f16;
                    const half* s1 = (l + 1 < NLAY) ? layers[l + 1].k.suh : nullptr;
                    const half* s2 = (l + 1 < NLAY) ? layers[l + 1].v.suh : nullptr;
                    const half* s3 = (l + 1 < NLAY) ? layers[l + 1].gate.suh : nullptr;
                    int nr = (l + 1 < NLAY) ? 4 : 1;
                    if (use_fn) {
                        dim3 gn(NORM_CHUNKS, M);
                        k_mg2_post_red_ss<<<gn, 128, 0, st>>>(s_part, L.mlp_down.svh, nullptr, s_unrot_tmp, s_norm_ss0, M, sp4, d_sp);
                        k_mg2_post_norm_res_ss<<<gn, 128, 0, st>>>(s_unrot_tmp, s_norm_ss0, s_res, L.post_ffn_norm, s_taps_bf16, tap_slot, s_norm_ss1, M, d_sp);
                        k_mg2_pre_norm_rot<<<gn, 128, 0, st>>>(s_res, s_norm_ss1, pw, pc, nullptr, s0, x0, s1, xr1, s2, xr2, s3, xr3, M, nr, d_sp);
                    } else {
                        k_mg2_post_res_pre_rot<<<M, 256, 0, st>>>(s_part, L.mlp_down.svh, nullptr, s_res, L.post_ffn_norm, s_taps_bf16, tap_slot, pw, pc, nullptr, s0, x0, s1, xr1, s2, xr2, s3, xr3, M, sp4, nr, d_sp);
                    }
                });
            }
            t_lm = time_fn([&](){ launch_lm_head_fused<16>(st, s_q_f16, nullptr, 1, &d_sp->n_nodes, d_sp); });
            t_lmr = time_fn([&](){ k_mg2_argmax_reduce<<<M, 256, 0, st>>>(s_blk_max_v, s_blk_max_i, d_amax, M, d_sp); });
            double t_gemm = t_b1 + t_b2 + t_b3 + t_b4 + t_lm;
            double t_tot  = t_emb + t_gemm + t_qkv + t_aswa + t_aglb + t_amrg + t_n1 + t_swi + t_n2 + t_lmr;
            // Also measure full CUDA Graph launch latency!
            cudaGraphExec_t gr = ensure_verify_graph(1, false);
            double t_graph = time_fn([&](){ for (int i = 0; i < 10; ++i) cudaGraphLaunch(gr, st); }) / 10.0;
            fprintf(stderr, "\n[PROF VERIFY M=16 pos=1024 sp=%d/%d/(%d,%d)/%d] Graph=%.2f ms | Sum=%.2f ms (GEMM=%.2f, non-GEMM=%.2f)\n",
                    sp1, sp2, sp3g_l0, sp3u_l0, sp4, t_graph, t_tot, t_gemm, t_tot - t_gemm);
            fprintf(stderr, "  emb=%.3f | b1(qkvg)=%.2f b2(o)=%.2f b3(gu)=%.2f b4(dn)=%.2f lm=%.2f\n",
                    t_emb, t_b1, t_b2, t_b3, t_b4, t_lm);
            fprintf(stderr, "  qkv_prep=%.2f attn_swa(39)=%.2f attn_glb(13)=%.2f attn_mrg=%.2f norm1=%.2f swiglu=%.2f norm2=%.2f lm_red=%.2f\n",
                    t_qkv, t_aswa, t_aglb, t_amrg, t_n1, t_swi, t_n2, t_lmr);
        }

        // 2. DFlash-2 Draft breakdown + Inject (n=7) breakdown
        if (df_loaded) {
            h_df_dp->pos0 = 1024; h_df_dp->ctx_len = 1024;
            h_df_dp->toks[0] = 1000; for (int i = 1; i < DF_BLOCK; ++i) h_df_dp->toks[i] = DF_MASK_TOK;
            cudaMemcpyAsync(d_df_dp, h_df_dp, sizeof(DfStepParams), cudaMemcpyHostToDevice, st);
            record_df_draft(st); cudaStreamSynchronize(st);

            float* df_x = s_res; float* df_hn = s_xnorm; float* df_dyn = s_unrot_tmp;
            half* xr0 = s_xrot_f16; half* xr1 = xr0 + (size_t)DF_BLOCK * DIM; half* xr2 = xr1 + (size_t)DF_BLOCK * DIM;
            half* df_bk = s_q_f16 + (size_t)DF_BLOCK * Q_DIM; half* df_bv = df_bk + (size_t)DF_BLOCK * DF_KV_DIM;

            double t_emb=0, t_norm=0, t_cproj=0, t_cpre=0, t_gemm=0, t_qkv=0, t_attn=0, t_misc=0, t_sel=0, t_1b_prep=0, t_1b_scr=0, t_1b_pick=0, t_1b_resc=0, t_1b_t16=0;
            const int sp_gu = (sm_count <= 56) ? 1 : 2;
            t_emb = time_fn([&](){ k_df_embed_raw<<<DF_BLOCK, 256, 0, st>>>(d_emb_bf16, d_df_dp, df_x); });
            for (int il = 0; il < DF_NLAY; ++il) {
                const DfLayer& DL = df_layers[il];
                t_norm  += time_fn([&](){ k_df_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, DL.in_norm, df_hn, DF_BLOCK, xr0); });
                t_cproj += time_fn([&](){ k_df_conv_proj_i4<<<DF_CONV_PROJ / 16, 128, 0, st>>>(xr0, DL.attn_conv_proj, df_dyn); });
                t_cpre  += time_fn([&](){ k_df_conv_pre_rot<<<dim3(DIM / 128, DF_BLOCK), 32, 0, st>>>(df_hn, df_dyn, DL.attn_conv_base, DL.q.suh, xr0, DL.k.suh, xr1, DL.v.suh, xr2, 3); });
                float* pq = s_part; float* pk = pq + (size_t)4 * DF_BLOCK * Q_DIM; float* pv = pk + (size_t)8 * DF_BLOCK * DF_KV_DIM;
                t_gemm  += time_fn([&](){ Exl3CtaBatch b; b.add(DL.k, xr1, pk, 8); b.add(DL.v, xr2, pv, 8); b.add(DL.q, xr0, pq, 4); dispatch_exl3_cta_f16<DF_BLOCK>(st, b); });
                t_qkv   += time_fn([&](){ k_df_blk_qkv_prep<<<dim3(DF_NQH + DF_NKVH, DF_BLOCK), 32, 0, st>>>(pq, DL.q.svh, pk, DL.k.svh, pv, DL.v.svh, DL.q_norm, DL.k_norm, s_q_f16, df_bk, df_bv, 4, 8, d_df_dp); });
                t_attn  += time_fn([&](){ launch_df_attn_tc_split(st, s_q_f16, DL.kv, df_bk, df_bv, s_part_m, s_part_l, s_part_o, d_df_dp); });
                t_misc  += time_fn([&](){ k_df_attn_merge_rot<<<dim3(DF_NQH, DF_BLOCK), 32, 0, st>>>(s_part_m, s_part_l, s_part_o, DL.o.suh, xr0); });
                t_gemm  += time_fn([&](){ Exl3CtaBatch b; b.add(DL.o, xr0, s_part, 4); dispatch_exl3_cta_f16<DF_BLOCK>(st, b); });
                t_misc  += time_fn([&](){ k_df_rot_out_conv_add<<<dim3(DIM / 128, 4), 32, 0, st>>>(s_part, DL.o.svh, df_dyn, DL.attn_conv_base, df_x, 4); });
                t_norm  += time_fn([&](){ k_df_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, DL.post_attn_norm, df_hn, DF_BLOCK, xr0); });
                t_cproj += time_fn([&](){ k_df_conv_proj_i4<<<DF_CONV_PROJ / 16, 128, 0, st>>>(xr0, DL.mlp_conv_proj, df_dyn); });
                t_cpre  += time_fn([&](){ k_df_conv_pre_rot<<<dim3(DIM / 128, DF_BLOCK), 32, 0, st>>>(df_hn, df_dyn, DL.mlp_conv_base, DL.gate.suh, xr0, DL.up.suh, xr1, nullptr, nullptr, 2); });
                float* pmg = s_part; float* pmu = pmg + (size_t)sp_gu * DF_BLOCK * FF;
                t_gemm  += time_fn([&](){ Exl3CtaBatch b; b.add(DL.gate, xr0, pmg, sp_gu); b.add(DL.up, xr1, pmu, sp_gu); dispatch_exl3_cta_f16<DF_BLOCK>(st, b); });
                t_misc  += time_fn([&](){ k_mg2_swiglu_rot_f16<<<dim3(FF / 128, DF_BLOCK), 32, 0, st>>>(pmg, DL.gate.svh, nullptr, pmu, DL.up.svh, nullptr, DL.down.suh, xr0, nullptr, DF_BLOCK, sp_gu, sp_gu, nullptr); });
                t_gemm  += time_fn([&](){ Exl3CtaBatch b; b.add(DL.down, xr0, s_part, 5); dispatch_exl3_cta_f16<DF_BLOCK>(st, b); });
                t_misc  += time_fn([&](){ k_df_rot_out_conv_add<<<dim3(DIM / 128, 4), 32, 0, st>>>(s_part, DL.down.svh, df_dyn, DL.mlp_conv_base, df_x, 5); });
            }
            t_norm += time_fn([&](){ k_df_rmsnorm<<<DF_BLOCK, 256, 0, st>>>(df_x, df_final_norm, df_hn, DF_BLOCK, xr0); });
            t_sel  = time_fn([&](){
                cudaMemsetAsync(d_df_gate, 0, (size_t)DF_BLOCK * DF_SEL_RANK * sizeof(float), st);
                k_df_sel_proj_tc<<<dim3(DF_SEL_RANK / 16, 4), 128, 0, st>>>(xr0, df_sel_hidden, d_df_gate);
            });
            if (opt.use_1b_head && lm1b.ready) {
                const int R = std::max(8, std::min(DF_MAX_R, opt.screen_blocks));
                const int U = df_union_blocks(R);
                uint8_t* sp_base    = reinterpret_cast<uint8_t*>(s_part);
                int8_t*  x_s8       = reinterpret_cast<int8_t*>(sp_base);
                float*   x_sum_q    = reinterpret_cast<float*>(sp_base + 128 * 1024);
                float*   blk_sc     = x_sum_q + 64;
                int32_t* top_blks   = reinterpret_cast<int32_t*>(blk_sc + (size_t)DF_SLOTS * LM_NBLKS + 64);
                int32_t* union_blks = top_blks + (size_t)DF_SLOTS * DF_MAX_R + 64;
                float*   cand_val   = reinterpret_cast<float*>(union_blks + 256);
                int32_t* cand_id    = reinterpret_cast<int32_t*>(cand_val + (size_t)DF_SLOTS * 256 * 8 + 64);
                t_1b_prep = time_fn([&](){ k_df_prep_1b_and_f16<<<16, 256, 0, st>>>(df_hn, lm_head.suh, xr0, x_s8, x_sum_q); });
                t_1b_scr  = time_fn([&](){ k_df_1b_block_screen<<<LM_NBLKS, 256, 0, st>>>(lm1b.w1b, lm1b.sc1b, x_s8, x_sum_q, blk_sc); });
                t_1b_pick = time_fn([&](){ k_df_pick_topR_blocks<<<DF_SLOTS, 256, 0, st>>>(blk_sc, top_blks, R); k_df_dedup_union_blocks<<<1, 256, 0, st>>>(top_blks, R, union_blks, U); });
                t_1b_resc = time_fn([&](){ run_df_rescore_union(st, lm_head.w16, lm_head.trellis, lm_head.svh, xr0, union_blks, cand_val, cand_id, lm_head.K, lm_head.N, U); });
                t_1b_t16  = time_fn([&](){ k_df_top16_rescore<<<DF_SLOTS, 256, 0, st>>>(cand_val, cand_id, d_df_cids, d_df_cvals, U * 8); });
            }
            cudaGraphExec_t df_gr = ensure_df_graph();
            double t_df_gr = time_fn([&](){ for (int i = 0; i < 10; ++i) cudaGraphLaunch(df_gr, st); }) / 10.0;
            // Time CPU build_spec_tree
            cudaMemcpyAsync(h_df_cids, d_df_cids, DF_SLOTS * DF_SEL_TOPK * 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_df_cvals, d_df_cvals, DF_SLOTS * DF_SEL_TOPK * 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_df_gate, d_df_gate, DF_BLOCK * DF_SEL_RANK * 4, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            auto tc0 = std::chrono::steady_clock::now();
            SpecTreePlan plan{};
            for (int it = 0; it < 20; ++it)
                build_spec_tree(1000, 16, 15, h_df_cids, h_df_cvals, h_df_gate, h_pred_cb.data(), h_succ_cb.data(), &slot_suffix[0], true, opt.greedy_beta, opt.u_scale_mode, &plan);
            double t_cpu_tree = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() / 20.0;
            double t_inj7 = time_fn([&](){ for (int i = 0; i < 10; ++i) dflash_inject_clean(0, 7, 1024); }) / 10.0;
            double t_inj16 = time_fn([&](){ for (int i = 0; i < 10; ++i) dflash_inject_clean(0, 16, 1024); }) / 10.0;
            fprintf(stderr, "\n[PROF DFLASH-2 pos=1024 R=%d] Graph=%.2f ms | CPU_tree=%.3f ms | Inj(n=7)=%.3f ms | Inj(n=16)=%.3f ms\n",
                    opt.screen_blocks, t_df_gr, t_cpu_tree, t_inj7, t_inj16);
            fprintf(stderr, "  emb=%.3f norm=%.3f conv_proj(10)=%.3f conv_pre=%.3f exl3_gemm=%.3f qkv=%.3f attn=%.3f misc=%.3f sel=%.3f\n",
                    t_emb, t_norm, t_cproj, t_cpre, t_gemm, t_qkv, t_attn, t_misc, t_sel);
            fprintf(stderr, "  1b_head: prep=%.3f screen=%.3f pickR=%.3f rescore=%.3f top16=%.3f (total=%.3f)\n",
                    t_1b_prep, t_1b_scr, t_1b_pick, t_1b_resc, t_1b_t16, t_1b_prep + t_1b_scr + t_1b_pick + t_1b_resc + t_1b_t16);
        }

        // 3. Wide Prefill W=256 chunk breakdown at pos0=1024 (2K) and pos0=32512 (32K)
        for (int p0 : {1024, 32512}) {
            if (p0 + WIDE_M > opt.max_ctx) continue;
            const int n = WIDE_M;
            const int sp1 = 1, sp2 = 2, sp3 = 1, sp4 = 4;
            const int kv_type_tpl = (opt.kv_mode == KV_TQ3) ? 2 : (opt.kv_mode == KV_Q4 ? 1 : 0);
            const int pf_nch = (p0 >= 256) ? 4 : 2;
            double t_r0=0, t_w1=0, t_qkv=0, t_aswa=0, t_aglb=0, t_pfg=0, t_w2=0, t_n1=0, t_w3=0, t_swi=0, t_w4=0, t_n2=0;
            half* s_part_h = reinterpret_cast<half*>(s_part);
            int8_t* x8_0 = s_xrot_s8; int8_t* x8_1 = x8_0 + (size_t)n * DIM; int8_t* x8_2 = x8_1 + (size_t)n * DIM; int8_t* x8_3 = x8_2 + (size_t)n * DIM;
            const size_t sc_str = (size_t)MAX_SPLIT * WIDE_M;
            float* sc0 = s_xsc; float* sc1 = sc0 + sc_str; float* sc2 = sc1 + sc_str; float* sc3 = sc2 + sc_str;
            t_r0 = time_fn([&](){ k_exl3_rot_in_s8_wide_multi<<<dim3(sp1, n), 256, 0, st>>>(s_xnorm, DIM, 4, sp1, layers[0].q.suh, x8_0, sc0, layers[0].k.suh, x8_1, sc1, layers[0].v.suh, x8_2, sc2, layers[0].gate.suh, x8_3, sc3); });
            for (int l = 0; l < NLAY; ++l) {
                const TargetLayer& L = layers[l];
                half* pq = s_part_h; half* pk = pq + (size_t)sp1 * n * Q_DIM; half* pv = pk + (size_t)sp1 * n * KV_DIM; half* pg = pv + (size_t)sp1 * n * KV_DIM;
                t_w1 += time_fn([&](){ WideBatch wb; wb.rows = n; wb.add(L.q, x8_0, sc0, pq, sp1); wb.add(L.k, x8_1, sc1, pk, sp1); wb.add(L.v, x8_2, sc2, pv, sp1); wb.add(L.gate, x8_3, sc3, pg, sp1); run_exl3_wide_batch(st, wb); });
                t_qkv += time_fn([&](){ k_mg2_qkv_prep<half><<<dim3(NQH + NKVH, n), 32, 0, st>>>(pq, L.q.svh, pk, L.k.svh, pv, L.v.svh, nullptr, nullptr, nullptr, s_q_f16, L.swa_kv, L.glb_kv, L.is_swa ? 1 : 0, opt.kv_mode, n, sp1, nullptr, p0, nullptr); });
                double ta = time_fn([&](){
                    dim3 ga(pf_nch, NKVH, (n + 15) / 16);
                    if (L.is_swa) launch_pf_attn_tc<1, 0, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, p0);
                    else if (kv_type_tpl == 2) launch_pf_attn_tc<0, 2, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, p0);
                    else if (kv_type_tpl == 1) launch_pf_attn_tc<0, 1, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, p0);
                    else launch_pf_attn_tc<0, 0, 2>(st, ga, s_q_f16, L.swa_kv, L.glb_kv, s_part_m, s_part_l, s_part_o, nullptr, pf_nch, n, p0);
                });
                if (L.is_swa) t_aswa += ta; else t_aglb += ta;
                const int inv_had_v = (!L.is_swa && opt.kv_mode == KV_TQ3) ? 1 : 0;
                t_pfg += time_fn([&](){ k_mg2_pf_attn_gate_rot_s8<2><<<dim3(sp2, n), 256, 0, st>>>(s_part_o, s_part_m, s_part_l, s_part_o, pg, L.gate.svh, nullptr, L.o.suh, x8_0, sc0, nullptr, n, pf_nch, sp1, inv_had_v); });
                t_w2  += time_fn([&](){ WideBatch wb; wb.rows = n; wb.add(L.o, x8_0, sc0, s_part_h, sp2); run_exl3_wide_batch(st, wb); });
                t_n1  += time_fn([&](){ k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(s_part_h, L.o.svh, nullptr, s_res, L.post_attn_norm, nullptr, -1, L.pre_ffn_norm, 1, nullptr, L.mlp_gate.suh, x8_0, sc0, L.mlp_up.suh, x8_1, sc1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n, sp2, 2, sp3); });
                half* pmg = s_part_h; half* pmu = pmg + (size_t)sp3 * n * FF;
                t_w3  += time_fn([&](){ WideBatch wb; wb.rows = n; wb.add(L.mlp_up, x8_1, sc1, pmu, sp3); wb.add(L.mlp_gate, x8_0, sc0, pmg, sp3); run_exl3_wide_batch(st, wb); });
                t_swi += time_fn([&](){ k_mg2_pf_swiglu_rot_s8<4, float><<<dim3(sp4, n), 256, 0, st>>>(pmg, L.mlp_gate.svh, nullptr, pmu, L.mlp_up.svh, nullptr, L.mlp_down.suh, x8_0, sc0, nullptr, n, sp3, sp3); });
                t_w4  += time_fn([&](){ WideBatch wb; wb.rows = n; wb.add(L.mlp_down, x8_0, sc0, s_part_h, sp4); run_exl3_wide_batch(st, wb); });
                t_n2  += time_fn([&](){
                    if (l + 1 < NLAY) {
                        const TargetLayer& LN = layers[l + 1];
                        k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(s_part_h, L.mlp_down.svh, nullptr, s_res, L.post_ffn_norm, nullptr, -1, LN.in_norm, 1, nullptr, LN.q.suh, x8_0, sc0, LN.k.suh, x8_1, sc1, LN.v.suh, x8_2, sc2, LN.gate.suh, x8_3, sc3, n, sp4, 4, sp1);
                    } else {
                        k_mg2_pf_post_res_pre_rot_s8<<<n, 256, 0, st>>>(s_part_h, L.mlp_down.svh, nullptr, s_res, L.post_ffn_norm, nullptr, -1, final_norm, 0, s_xnorm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n, sp4, 0, 1);
                    }
                });
            }
            double t_gemm = t_w1 + t_w2 + t_w3 + t_w4;
            double t_tot  = t_r0 + t_gemm + t_qkv + t_aswa + t_aglb + t_pfg + t_n1 + t_swi + t_n2;
            fprintf(stderr, "\n[PROF PREFILL W=256 pos0=%d nch=%d] Total=%.2f ms (%.0f tok/s) | GEMM=%.2f | Attn=%.2f (swa=%.2f glb=%.2f) | FusedNormRot=%.2f | Other=%.2f\n",
                    p0, pf_nch, t_tot, 256.0 / (t_tot / 1000.0), t_gemm, t_aswa + t_aglb, t_aswa, t_aglb, t_r0 + t_n1 + t_n2, t_qkv + t_pfg + t_swi);
            fprintf(stderr, "  w1=%.2f w2=%.2f w3=%.2f w4=%.2f | qkv=%.2f pfg+ro=%.2f n1+rgu=%.2f swi+rdn=%.2f n2+r1=%.2f\n",
                    t_w1, t_w2, t_w3, t_w4, t_qkv, t_pfg, t_n1, t_swi, t_n2);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
};

Engine::Engine() : p(new Impl()) {}
Engine::~Engine() { unload(); delete p; }

bool Engine::load(const Options& opt, std::string* err) { return p->load(opt, err); }
void Engine::unload() { p->unload(); }
void Engine::reset() {
    p->prof = {};
    for (auto& s : p->slot_suffix) s.reset();
    p->df_owner_valid = false;
    p->total_grafted = 0;
}
void Engine::reset_slot(int slot) {
    if (slot < 0 || slot >= p->max_slots) return;
    p->slot_suffix[slot].reset();
    if (p->df_owner_valid && p->df_owner_slot == slot) p->df_owner_valid = false;
}
bool Engine::is_loaded() const { return p->loaded; }
bool Engine::has_dflash() const { return p->df_loaded; }
bool Engine::has_lora() const { return p->lora_loaded; }
int  Engine::max_ctx() const { return p->opt.max_ctx; }
int  Engine::max_slots() const { return p->max_slots; }
bool Engine::slot_has_dflash(int slot, int pos) const {
    return p->df_loaded && p->df_owner_valid && p->df_owner_slot == slot && p->df_owner_pos == pos;
}
void Engine::set_seed(uint32_t seed) {
    p->rng.seed(seed);
    if (!p->slot_rng.empty()) p->slot_rng[0].seed(seed);
}
void Engine::set_slot_seed(int slot, uint32_t seed) {
    if (slot >= 0 && slot < (int)p->slot_rng.size()) p->slot_rng[slot].seed(seed);
}

void Engine::set_lora_scale(float mult) {
    p->opt.lora_scale = mult;
    if (p->loaded && p->d_lora_mult) {
        CKV(cudaMemcpyAsync(p->d_lora_mult, &mult, sizeof(float), cudaMemcpyHostToDevice, p->st));
    }
}

void Engine::set_tree_width(int width) {
    if (width <= 1) p->opt.tree_width = 1;
    else if (width <= 16) p->opt.tree_width = 16;
    else if (width <= 24) p->opt.tree_width = 24;
    else p->opt.tree_width = 32;
}

bool Engine::fork_slot(int src_slot, int dst_slot, int n_prefix) {
    return p->fork_slot_internal(src_slot, dst_slot, n_prefix);
}

int Engine::prefill(const int* toks, int n, int pos0, const SamplingParams& sp) {
    return prefill_slot(0, toks, n, pos0, sp, true, true);
}

int Engine::prefill_slot(int slot, const int* toks, int n, int pos0, const SamplingParams& sp,
                         bool claim_dflash, bool compute_logits) {
    if (!p->loaded || n <= 0 || slot < 0 || slot >= p->max_slots) return -1;
    int off = 0;
    int next_tok = -1;
    const int max_c = WIDE_M;
    const int chunk = std::max(1, std::min(max_c, p->opt.pf_chunk));
    const bool use_df = p->df_loaded && claim_dflash;
    const int df_start_pos = std::max(0, pos0 + n - DF_SWA);
    if (use_df) {
        if (pos0 == 0 || !p->df_owner_valid || p->df_owner_slot != slot || p->df_owner_pos != pos0) {
            p->df_owner_slot = slot;
            p->df_owner_valid = (pos0 == 0);
        }
    }
    while (off < n) {
        const int cur = std::min(chunk, n - off);
        const int cpos = pos0 + off;
        const bool is_last = (off + cur == n);
        const bool need_df = use_df && (cpos + cur > df_start_pos);
        next_tok = p->run_wide_prefill_chunk(slot, toks + off, cur, cpos, is_last && compute_logits, need_df, sp, nullptr);
        off += cur;
    }
    if (use_df) {
        p->df_owner_slot = slot;
        p->df_owner_pos = pos0 + n;
        p->df_owner_valid = true;
    } else if (p->df_owner_valid && p->df_owner_slot == slot) {
        p->df_owner_valid = false;
    }
    p->slot_suffix[slot].push_many(toks, n);
    return next_tok;
}

bool Engine::encode_image_rgb(const uint8_t* rgb, int height, int width,
                              std::vector<uint16_t>* out_bf16, int* out_tokens, std::string* err) {
    if (!p->loaded || !p->vision_avail) {
        if (err) *err = "vision model not available (missing model-vision-exl3.safetensors)";
        return false;
    }
    return VisionRunner::encode_image_rgb(
        p->vision_path, rgb, height, width,
        p->scratch_arena.base, p->scratch_arena.cap, p->st, out_bf16, out_tokens, err);
}

int Engine::prefill_multimodal(const int* toks, int n, const uint16_t* vis_embeds_bf16, int n_vis,
                               int pos0, const SamplingParams& sp) {
    return prefill_multimodal_slot(0, toks, n, vis_embeds_bf16, n_vis, pos0, sp, true, true);
}

int Engine::prefill_multimodal_slot(int slot, const int* toks, int n, const uint16_t* vis_embeds_bf16, int n_vis,
                                    int pos0, const SamplingParams& sp, bool claim_dflash, bool compute_logits) {
    if (!p->loaded || n <= 0 || slot < 0 || slot >= p->max_slots) return -1;
    if (!vis_embeds_bf16 || n_vis <= 0) return prefill_slot(slot, toks, n, pos0, sp, claim_dflash, compute_logits);

    uint16_t* h_vis = nullptr;
    uint16_t* d_vis = nullptr;
    const size_t vbytes = (size_t)n_vis * DIM * sizeof(uint16_t);
    CKV(cudaHostAlloc(&h_vis, vbytes, cudaHostAllocMapped));
    CKV(cudaHostGetDevicePointer(&d_vis, h_vis, 0));
    std::memcpy(h_vis, vis_embeds_bf16, vbytes);

    std::vector<int> mapped(n);
    int vidx = 0;
    for (int i = 0; i < n; ++i) {
        if (toks[i] < 0) mapped[i] = -(++vidx);
        else             mapped[i] = toks[i];
    }

    int off = 0, next_tok = -1;
    const int max_c = WIDE_M;
    const int chunk = std::max(1, std::min(max_c, p->opt.pf_chunk));
    const bool use_df = p->df_loaded && claim_dflash;
    const int df_start_pos = std::max(0, pos0 + n - DF_SWA);
    while (off < n) {
        const int cur = std::min(chunk, n - off);
        const int cpos = pos0 + off;
        const bool is_last = (off + cur == n);
        const bool need_df = use_df && (cpos + cur > df_start_pos);
        next_tok = p->run_wide_prefill_chunk(slot, mapped.data() + off, cur, cpos, is_last && compute_logits, need_df, sp, d_vis);
        off += cur;
    }
    CKV(cudaStreamSynchronize(p->st));
    cudaFreeHost(h_vis);
    if (use_df) {
        p->df_owner_slot = slot;
        p->df_owner_pos = pos0 + n;
        p->df_owner_valid = true;
    } else if (p->df_owner_valid && p->df_owner_slot == slot) {
        p->df_owner_valid = false;
    }
    for (int i = 0; i < n; ++i) if (toks[i] >= 0) p->slot_suffix[slot].push(toks[i]);
    return next_tok;
}

size_t Engine::ckpt_bytes(int pos) const { return p->ckpt_bytes(pos); }
void   Engine::ckpt_save(void* dst, int pos) const { p->ckpt_save_slot(0, dst, pos); }
void   Engine::ckpt_load(const void* src, int pos) { p->ckpt_load_slot(0, src, pos); }
void   Engine::ckpt_save_slot(int slot, void* dst, int pos) const { p->ckpt_save_slot(slot, dst, pos); }
void   Engine::ckpt_load_slot(int slot, const void* src, int pos) { p->ckpt_load_slot(slot, src, pos); }
size_t Engine::state_bytes(int pos) const { return p->state_bytes(pos); }
void   Engine::state_save(void* dst, int pos) const { p->state_save_slot(0, dst, pos); }
void   Engine::state_load(const void* src, int pos) { p->state_load_slot(0, src, pos); }
void   Engine::state_save_slot(int slot, void* dst, int pos) const { p->state_save_slot(slot, dst, pos); }
void   Engine::state_load_slot(int slot, const void* src, int pos) { p->state_load_slot(slot, src, pos); }

int Engine::decode_one(int tok, int pos, const SamplingParams& sp) {
    return decode_one_slot(0, tok, pos, sp);
}

int Engine::decode_one_slot(int slot, int tok, int pos, const SamplingParams& sp) {
    if (!p->loaded || slot < 0 || slot >= p->max_slots) return -1;
    return p->decode_one_slot_internal(slot, tok, pos, sp);
}

bool Engine::decode_batch(const int* slots, const int* toks, const int* positions, int B,
                          const SamplingParams* sps, int* out_toks) {
    return p->decode_batch_internal(slots, toks, positions, B, sps, out_toks);
}

bool Engine::verify_linear_test(const int* toks, int n, int pos0, int* out_argmax) {
    if (!p->loaded || n <= 0 || n > MAX_VER) return false;
    Tree32 tr{}; tr.set_linear(n);
    auto t0 = std::chrono::steady_clock::now();
    p->run_verify(toks, tr, pos0, false, 0);
    CKV(cudaMemcpyAsync(p->h_amax, p->d_amax, n * sizeof(int32_t), cudaMemcpyDeviceToHost, p->st));
    CKV(cudaStreamSynchronize(p->st));
    p->prof.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    p->prof.steps++;
    for (int i = 0; i < n; ++i) out_argmax[i] = p->h_amax[i];
    return true;
}

void Engine::decode_spec(int anchor_tok, int pos, int max_emit,
                         const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out) {
    p->decode_spec_slot(0, anchor_tok, pos, max_emit, eos_ids, n_eos, sp, out);
}

void Engine::decode_spec_slot(int slot, int anchor_tok, int pos, int max_emit,
                              const int* eos_ids, int n_eos, const SamplingParams& sp, VerifyOut* out) {
    if (!p->loaded || slot < 0 || slot >= p->max_slots) { if (out) *out = {}; return; }
    p->decode_spec_slot(slot, anchor_tok, pos, max_emit, eos_ids, n_eos, sp, out);
}

EngineInfo Engine::info() const {
    EngineInfo r{};
    r.kv_mode         = p->opt.kv_mode;
    r.max_ctx         = p->opt.max_ctx;
    r.max_slots       = p->max_slots;
    r.has_dflash      = p->df_loaded ? 1 : 0;
    r.has_lora        = p->lora_loaded ? 1 : 0;
    r.has_vision      = p->vision_avail ? 1 : 0;
    r.tree_width      = p->opt.tree_width;
    r.weight_vram_mb  = p->weight_arena.used / (1024 * 1024);
    r.kv_vram_mb      = p->kv_arena.used / (1024 * 1024);
    r.draft_vram_mb   = p->df_arena.used / (1024 * 1024);
    r.lora_vram_mb    = p->lora_arena.used / (1024 * 1024);
    r.scratch_vram_mb = p->scratch_arena.used / (1024 * 1024);
    r.total_vram_mb   = r.weight_vram_mb + r.kv_vram_mb + r.draft_vram_mb + r.lora_vram_mb + r.scratch_vram_mb;
    r.host_pinned_mb  = p->host_pinned_bytes / (1024 * 1024);
    return r;
}

StepProfile Engine::profile() const { return p->prof; }
void Engine::reset_profile() { p->prof = {}; }
void Engine::run_cuda_profile() { p->run_cuda_profile(); }

}  // namespace mg2
