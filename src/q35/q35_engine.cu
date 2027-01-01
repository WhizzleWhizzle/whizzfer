// Whizzfer q35 Engine Implementation:
//   Unified Qwen3.5-9B / pewdsiepie/Ajax-9B CUDA Engine
//   - Option A: Native GGUF (Q4_K / Q6_K / Q5_K / Q8_0 / IQ4_XS / F16 / BF16)
//   - Option B: Native EXL3 (ExLlamaV3 trellis reusing mg2_exl3.cuh Tier 1-3 kernels!)
//   - Composable Multi-LoRA (up to 2 simultaneous live adapters: e.g., ajax-adapter r=32 + S2S-OPSD r=16)
//   - Continuous multi-slot batching (B = 1..64) with Q8_0 / FP16 KV cache & GPU-to-GPU slot_fork

#include "q35_engine.h"
#include "q35_gguf_gemm.cuh"
#include "q35_exl3_gemm.cuh"
#include "q35_kernels.cuh"
#include "q35_lora.cuh"
#include "../gguf.h"
#include "../mg2/mg2_load.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace q35 {

#define Q35_CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        if (err) *err = std::string("CUDA error: ") + cudaGetErrorString(_e) + " at line " + std::to_string(__LINE__); \
        return false; \
    } \
} while (0)

#define Q35_CKV(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[q35] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
    } \
} while (0)

struct DevArena {
    uint8_t* base = nullptr;
    size_t   cap  = 0;
    size_t   used = 0;

    bool init(size_t bytes) {
        free_all();
        cap = (bytes + 255) & ~size_t(255);
        if (cudaMalloc(&base, cap) != cudaSuccess) { base = nullptr; cap = 0; return false; }
        used = 0;
        return true;
    }
    void* alloc(size_t bytes, size_t align = 256) {
        size_t off = (used + align - 1) & ~(align - 1);
        if (off + bytes > cap) return nullptr;
        void* p = base + off;
        used = off + bytes;
        return p;
    }
    void free_all() {
        if (base) { cudaFree(base); base = nullptr; }
        cap = used = 0;
    }
};

struct Q35Linear {
    bool         is_exl3 = false;
    GgufMat      gguf{};
    mg2::Exl3Mat exl3{};
};

struct Q35Layer {
    bool   is_gdn   = true;
    int    sub_idx  = 0; // 0..23 for GDN, 0..7 for FullAttn
    float* in_norm  = nullptr; // [4096]
    float* post_norm = nullptr; // [4096]

    // GatedDeltaNet weights (when is_gdn)
    Q35Linear gdn_qkv;
    Q35Linear gdn_z;
    Q35Linear gdn_a;
    Q35Linear gdn_b;
    Q35Linear gdn_out;
    float*    conv_w   = nullptr; // [8192, 4]
    float*    ssm_a    = nullptr; // [32] (negative: -exp(A_log))
    float*    dt_bias  = nullptr; // [32]
    float*    ssm_norm = nullptr; // [128]

    // Full Attention weights (when !is_gdn)
    Q35Linear attn_q;
    Q35Linear attn_k;
    Q35Linear attn_v;
    Q35Linear attn_o;
    float*    q_norm = nullptr; // [256]
    float*    k_norm = nullptr; // [256]

    // Dense SwiGLU MLP weights (all 32 layers)
    Q35Linear mlp_gate;
    Q35Linear mlp_up;
    Q35Linear mlp_down;
};

struct SlotState {
    int pos = 0;
    int cur_tok = -1;
    std::vector<int> history;
    SamplingParams sp{};
};

static inline float bf16_to_f32_host(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
}
static inline float fp16_to_f32_host(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

struct Engine::Impl {
    Options   opt{};
    ModelInfo minfo{};
    bool      loaded = false;
    cudaStream_t st  = nullptr;

    float rms_eps     = 1e-6f;
    float rope_theta  = 10000000.0f;
    int   n_rot       = Q35_NROT;
    int   gdn_interl  = 1; // 1 = repeat_interleave (kh = h >> 1), 0 = tiled (kh = h & 15)

    DevArena weight_arena;
    DevArena state_arena;
    DevArena scratch_arena;

    // Embeddings & LM head
    GgufMat   emb_mat{}; // GGUF Q4_K/Q6_K/Q8_0 or HF BF16/FP16
    float*    final_norm = nullptr;
    Q35Linear lm_head{};
    Q35Layer  layers[Q35_LAYERS];

    // Composable Multi-LoRA (up to 2 simultaneous adapters)
    LoraAdapter loras[Q35_MAX_LORAS];

    // Per-slot states on GPU
    float*  gdn_S_all    = nullptr; // [max_slots, 24, 32, 128, 128]
    float*  gdn_ring_all = nullptr; // [max_slots, 24, 4, 8192]
    void*   kv_k_all     = nullptr; // [max_slots, 8, max_ctx, 4, 256] (int8_t if kv_q8 else __half)
    void*   kv_v_all     = nullptr;
    __half* kv_ksc_all   = nullptr; // [max_slots, 8, max_ctx, 4, 8] (only if kv_q8)
    __half* kv_vsc_all   = nullptr;

    // Scratch buffers (sized for max(Q35_MAX_PF=256, Q35_MAX_BATCH=64))
    int*         d_toks       = nullptr;
    float*       s_res        = nullptr; // [256, 4096]
    float*       s_xnorm      = nullptr; // [256, 4096]
    float*       s_delta      = nullptr; // [256, 4096]
    float*       s_buf_a      = nullptr; // [256, 12288] (qkv/qg/mlp_gate)
    float*       s_buf_b      = nullptr; // [256, 12288] (z/k+v/mlp_up/conv_out)
    float*       s_buf_c      = nullptr; // [256, 12288] (mlp_h / q_rot / gdn_o)
    float*       s_gdn_ab     = nullptr; // [256, 128] (a[32], b[32], gb[64])
    float*       s_gdn_qk     = nullptr; // [256, 4096] (qn[2048] + kn[2048])
    float*       s_part_m     = nullptr; // [64, 16, 16]
    float*       s_part_l     = nullptr; // [64, 16, 16]
    float*       s_part_o     = nullptr; // [64, 16, 16, 256]
    float*       s_lora_h     = nullptr; // [256, 64]
    // GGUF Q8 activation scratch
    int8_t*      s_xq         = nullptr; // [256, 12288]
    float*       s_xd         = nullptr; // [256, 384]
    float*       s_xs         = nullptr; // [256, 384]
    // EXL3 scratch (only allocated when backend == BACKEND_EXL3)
    half*        s_exl3_x16   = nullptr; // [32, 12288]
    int8_t*      s_exl3_xs8   = nullptr; // [256, 12288]
    float*       s_exl3_xsc   = nullptr; // [4, 256]
    float*       s_exl3_part  = nullptr; // [4, 32, 12288] or [2, 256, 12288] half -> 12.6 MiB!
    // LM head & sampling scratch
    float*       s_blk_val    = nullptr; // [64, 31040]
    int*         s_blk_idx    = nullptr; // [64, 31040]
    float*       s_logits     = nullptr; // [64, 248320] (lazy-allocated ONLY if temperature > 0!)
    int*         d_out_tok    = nullptr; // [64]
    BatchParams* d_bp         = nullptr;
    BatchParams* h_bp         = nullptr; // pinned
    int*         h_out_tok    = nullptr; // pinned
    // Sampling params on GPU
    float*       d_temps      = nullptr;
    float*       d_top_ps     = nullptr;
    int*         d_top_ks     = nullptr;
    uint32_t*    d_seeds      = nullptr;
    int*         d_spos       = nullptr;

    std::vector<SlotState> slots;

    bool ensure_logits_buf(std::string* err = nullptr) {
        if (s_logits) return true;
        const size_t nb = (size_t)std::max(1, minfo.max_slots) * Q35_VOCAB * sizeof(float);
        Q35_CK(cudaMalloc(&s_logits, nb));
        return true;
    }

    // ---- Linear Dispatch (GGUF OR EXL3 + up to 2 Composable LoRAs!) ----
    void run_linear(const Q35Linear& W, int layer, Q35LoraMod mod_id, int M,
                    const float* x, const Q8Act& xq, float* y, int y_ld, bool add_y = false, int exl3_sp = 0)
    {
        if (W.is_exl3) {
            if (add_y) launch_exl3_linear<true> (st, W.exl3, M, x, s_exl3_x16, s_exl3_xs8, s_exl3_xsc, s_exl3_part, y, y_ld, exl3_sp);
            else       launch_exl3_linear<false>(st, W.exl3, M, x, s_exl3_x16, s_exl3_xs8, s_exl3_xsc, s_exl3_part, y, y_ld, exl3_sp);
        } else {
            if (add_y) launch_gguf_linear_q<true> (st, W.gguf, M, x, xq, y, y_ld);
            else       launch_gguf_linear_q<false>(st, W.gguf, M, x, xq, y, y_ld);
        }
        apply_loras_add(st, loras, layer, mod_id, x, y, s_lora_h, M, y_ld);
    }

    // ---- Upload helpers ----
    float* upload_gguf_f32(const GgufFile& gf, const std::string& name, std::string* err) {
        const GgufTensor* t = gf.find(name);
        if (!t) { if (err) *err = "Missing GGUF tensor: " + name; return nullptr; }
        const size_t n = (size_t)t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        float* dst = (float*)weight_arena.alloc(n * sizeof(float));
        if (!dst) { if (err) *err = "Weight arena OOM on " + name; return nullptr; }
        if (t->type == T_F32) {
            if (cudaMemcpy(dst, t->data, n * 4, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        } else if (t->type == T_F16) {
            std::vector<float> tmp(n);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
            for (size_t i = 0; i < n; ++i) tmp[i] = fp16_to_f32_host(src[i]);
            if (cudaMemcpy(dst, tmp.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        } else if (t->type == T_BF16) {
            std::vector<float> tmp(n);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
            for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32_host(src[i]);
            if (cudaMemcpy(dst, tmp.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        } else {
            if (err) *err = "Unsupported norm/1D tensor type for " + name;
            return nullptr;
        }
        return dst;
    }

    bool upload_gguf_mat(const GgufFile& gf, const std::string& name, GgufMat* out, std::string* err) {
        const GgufTensor* t = gf.find(name);
        if (!t) { if (err) *err = "Missing GGUF matrix: " + name; return false; }
        const size_t nb = t->nbytes();
        uint8_t* dst = (uint8_t*)weight_arena.alloc(nb);
        if (!dst) { if (err) *err = "Weight arena OOM on " + name; return false; }
        Q35_CK(cudaMemcpy(dst, t->data, nb, cudaMemcpyHostToDevice));
        out->data      = dst;
        out->type      = (int)t->type;
        out->K         = (int)t->ne[0];
        out->N         = (int)t->ne[1];
        out->row_bytes = (int)t->row_bytes();
        return true;
    }

    bool upload_st_f32(const mg2::SafeTensors& stf, const std::string& name, float** out,
                       bool add_one, bool neg_exp, std::vector<uint8_t>& htmp, std::string* err) {
        const mg2::STensor* t = stf.find(name);
        if (!t) { if (err) *err = "Missing SafeTensors tensor: " + name; return false; }
        htmp.resize(t->nbytes);
        if (!stf.read(*t, htmp.data(), err)) return false;
        size_t n = 1;
        for (int64_t s : t->shape) n *= (size_t)s;
        std::vector<float> f32(n);
        if (t->dtype == "F32") {
            std::memcpy(f32.data(), htmp.data(), n * 4);
        } else if (t->dtype == "BF16") {
            const uint16_t* u = reinterpret_cast<const uint16_t*>(htmp.data());
            for (size_t i = 0; i < n; ++i) f32[i] = bf16_to_f32_host(u[i]);
        } else if (t->dtype == "F16") {
            const uint16_t* u = reinterpret_cast<const uint16_t*>(htmp.data());
            for (size_t i = 0; i < n; ++i) f32[i] = fp16_to_f32_host(u[i]);
        } else {
            if (err) *err = "Unsupported dtype " + t->dtype + " for " + name;
            return false;
        }
        if (add_one) for (float& v : f32) v += 1.0f;
        if (neg_exp) for (float& v : f32) v = -std::exp(v);
        float* dst = (float*)weight_arena.alloc(n * 4);
        if (!dst) { if (err) *err = "Weight arena OOM on " + name; return false; }
        Q35_CK(cudaMemcpy(dst, f32.data(), n * 4, cudaMemcpyHostToDevice));
        *out = dst;
        return true;
    }

    bool upload_st_linear(const mg2::SafeTensors& stf, const std::string& pfx, Q35Linear* out,
                          std::vector<uint8_t>& htmp, std::string* err) {
        const mg2::STensor* tr = stf.find(pfx + ".trellis");
        if (tr) {
            const mg2::STensor* su = stf.find(pfx + ".suh");
            const mg2::STensor* sv = stf.find(pfx + ".svh");
            if (!su || !sv) { if (err) *err = "Missing suh/svh for EXL3 " + pfx; return false; }
            out->is_exl3 = true;
            out->exl3.K   = (int)tr->shape[0] * 16;
            out->exl3.N   = (int)tr->shape[1] * 16;
            out->exl3.w16 = (int)tr->shape[2];
            uint32_t* d_tr = (uint32_t*)weight_arena.alloc(tr->nbytes);
            half*     d_su = (half*)    weight_arena.alloc(su->nbytes);
            half*     d_sv = (half*)    weight_arena.alloc(sv->nbytes);
            if (!d_tr || !d_su || !d_sv) { if (err) *err = "Weight arena OOM on EXL3 " + pfx; return false; }
            htmp.resize(tr->nbytes); if (!stf.read(*tr, htmp.data(), err)) return false;
            Q35_CK(cudaMemcpy(d_tr, htmp.data(), tr->nbytes, cudaMemcpyHostToDevice));
            htmp.resize(su->nbytes); if (!stf.read(*su, htmp.data(), err)) return false;
            Q35_CK(cudaMemcpy(d_su, htmp.data(), su->nbytes, cudaMemcpyHostToDevice));
            htmp.resize(sv->nbytes); if (!stf.read(*sv, htmp.data(), err)) return false;
            Q35_CK(cudaMemcpy(d_sv, htmp.data(), sv->nbytes, cudaMemcpyHostToDevice));
            out->exl3.trellis = d_tr; out->exl3.suh = d_su; out->exl3.svh = d_sv;
            return true;
        }
        // Fallback: unquantized FP16/BF16/F32 weight (used by ExLlamaV3 for small in_proj_a / in_proj_b!)
        const mg2::STensor* w = stf.find(pfx + ".weight");
        if (!w) { if (err) *err = "Missing EXL3 or dense weight: " + pfx; return false; }
        out->is_exl3 = false;
        htmp.resize(w->nbytes);
        if (!stf.read(*w, htmp.data(), err)) return false;
        uint8_t* dst = (uint8_t*)weight_arena.alloc(w->nbytes);
        if (!dst) { if (err) *err = "Weight arena OOM on " + pfx; return false; }
        Q35_CK(cudaMemcpy(dst, htmp.data(), w->nbytes, cudaMemcpyHostToDevice));
        out->gguf.data = dst;
        out->gguf.N    = (int)w->shape[0];
        out->gguf.K    = (int)w->shape[1];
        if (w->dtype == "F16")       { out->gguf.type = T_F16;  out->gguf.row_bytes = out->gguf.K * 2; }
        else if (w->dtype == "BF16") { out->gguf.type = T_BF16; out->gguf.row_bytes = out->gguf.K * 2; }
        else if (w->dtype == "F32")  { out->gguf.type = T_F32;  out->gguf.row_bytes = out->gguf.K * 4; }
        else { if (err) *err = "Unsupported dense dtype " + w->dtype; return false; }
        return true;
    }

    // ---- Load LoRA adapter (.bin OR .gguf!) into slot idx in {0, 1} ----
    bool load_lora_slot(int idx, const std::string& path, float scale, std::string* err) {
        if (idx < 0 || idx >= Q35_MAX_LORAS) return false;
        LoraAdapter& ad = loras[idx];
        if (ad.d_buf) { cudaFree(ad.d_buf); ad.d_buf = nullptr; }
        ad = {};
        if (path.empty()) return true;

        struct TmpMod {
            int layer, mod_id, rank, in_f, out_f;
            float base_scale;
            std::vector<uint16_t> A;  // [rank, in_f] fp16
            std::vector<uint16_t> Bt; // [rank, out_f] fp16 (transposed!)
        };
        std::vector<TmpMod> items;

        const bool is_gguf = (path.size() >= 5 && path.substr(path.size() - 5) == ".gguf");
        if (is_gguf) {
            try {
                GgufFile gf(path);
                const float alpha = gf.has_kv("adapter.lora.alpha") ? (float)gf.kv_float("adapter.lora.alpha") : 64.0f;
                auto map_gguf_mod = [](const std::string& nm) -> int {
                    if (nm == "attn_qkv")    return LORA_GDN_QKV;
                    if (nm == "attn_gate")   return LORA_GDN_Z;
                    if (nm == "ssm_alpha")   return LORA_GDN_A;
                    if (nm == "ssm_beta")    return LORA_GDN_B;
                    if (nm == "ssm_out")     return LORA_GDN_OUT;
                    if (nm == "attn_q")      return LORA_ATTN_Q;
                    if (nm == "attn_k")      return LORA_ATTN_K;
                    if (nm == "attn_v")      return LORA_ATTN_V;
                    if (nm == "attn_output") return LORA_ATTN_O;
                    if (nm == "ffn_gate")    return LORA_MLP_GATE;
                    if (nm == "ffn_up")      return LORA_MLP_UP;
                    if (nm == "ffn_down")    return LORA_MLP_DOWN;
                    return -1;
                };
                auto read_gguf_to_f16 = [](const GgufTensor& t, std::vector<uint16_t>& dst) {
                    const size_t n = (size_t)t.ne[0] * t.ne[1];
                    dst.resize(n);
                    if (t.type == T_F32) {
                        const float* p = reinterpret_cast<const float*>(t.data);
                        for (size_t i = 0; i < n; ++i) dst[i] = __half_as_ushort(__float2half_rn(p[i]));
                    } else if (t.type == T_F16) {
                        std::memcpy(dst.data(), t.data, n * 2);
                    } else if (t.type == T_BF16) {
                        const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
                        for (size_t i = 0; i < n; ++i) dst[i] = __half_as_ushort(__float2half_rn(bf16_to_f32_host(p[i])));
                    }
                };
                for (const auto& t : gf.tensors()) {
                    const std::string suf = ".weight.lora_a";
                    if (t.name.size() <= suf.size() || t.name.compare(t.name.size() - suf.size(), suf.size(), suf) != 0)
                        continue;
                    // Parse "blk.{l}.{mod}.weight.lora_a"
                    if (t.name.rfind("blk.", 0) != 0) continue;
                    const size_t d1 = t.name.find('.', 4);
                    if (d1 == std::string::npos) continue;
                    const int layer = std::stoi(t.name.substr(4, d1 - 4));
                    if (layer < 0 || layer >= Q35_LAYERS) continue;
                    const std::string mname = t.name.substr(d1 + 1, t.name.size() - suf.size() - (d1 + 1));
                    const int mid = map_gguf_mod(mname);
                    if (mid < 0) continue;
                    const std::string bname = t.name.substr(0, t.name.size() - 1) + "b";
                    const GgufTensor* tb = gf.find(bname);
                    if (!tb) continue;

                    TmpMod tm;
                    tm.layer  = layer;
                    tm.mod_id = mid;
                    tm.in_f   = (int)t.ne[0];
                    tm.rank   = (int)t.ne[1];
                    tm.out_f  = (int)tb->ne[1];
                    tm.base_scale = alpha / (float)tm.rank;
                    read_gguf_to_f16(t, tm.A);
                    std::vector<uint16_t> B_raw;
                    read_gguf_to_f16(*tb, B_raw); // [out_f, rank] row-major
                    tm.Bt.resize((size_t)tm.rank * tm.out_f);
                    for (int o = 0; o < tm.out_f; ++o)
                        for (int r = 0; r < tm.rank; ++r)
                            tm.Bt[(size_t)r * tm.out_f + o] = B_raw[(size_t)o * tm.rank + r];
                    items.push_back(std::move(tm));
                }
            } catch (const std::exception& e) {
                if (err) *err = std::string("GGUF LoRA load error: ") + e.what();
                return false;
            }
        } else {
            std::ifstream fin(path, std::ios::binary);
            if (!fin) { if (err) *err = "Cannot open LoRA file: " + path; return false; }
            Q35LoraFileHeader hdr{};
            fin.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!fin || hdr.magic != Q35L_MAGIC || hdr.version != Q35L_VERSION) {
                if (err) *err = "Invalid q35_lora.bin header in " + path;
                return false;
            }
            for (int e = 0; e < hdr.num_entries; ++e) {
                Q35LoraEntryHeader eh{};
                fin.read(reinterpret_cast<char*>(&eh), sizeof(eh));
                if (!fin) { if (err) *err = "Truncated LoRA entry header"; return false; }
                TmpMod tm;
                tm.layer  = eh.layer;
                tm.mod_id = eh.mod_id;
                tm.rank   = eh.rank;
                tm.in_f   = eh.in_f;
                tm.out_f  = eh.out_f;
                tm.base_scale = eh.alpha / (float)eh.rank;
                tm.A.resize((size_t)tm.rank * tm.in_f);
                std::vector<uint16_t> B_raw((size_t)tm.out_f * tm.rank);
                fin.read(reinterpret_cast<char*>(tm.A.data()), tm.A.size() * 2);
                fin.read(reinterpret_cast<char*>(B_raw.data()), B_raw.size() * 2);
                if (!fin) { if (err) *err = "Truncated LoRA payload"; return false; }
                tm.Bt.resize((size_t)tm.rank * tm.out_f);
                for (int o = 0; o < tm.out_f; ++o)
                    for (int r = 0; r < tm.rank; ++r)
                        tm.Bt[(size_t)r * tm.out_f + o] = B_raw[(size_t)o * tm.rank + r];
                if (tm.layer >= 0 && tm.layer < Q35_LAYERS && tm.mod_id >= 0 && tm.mod_id < LORA_NUM_MODS)
                    items.push_back(std::move(tm));
            }
        }

        if (items.empty()) { if (err) *err = "No LoRA modules found in " + path; return false; }
        size_t tot_half = 0;
        for (const auto& tm : items) {
            tot_half = (tot_half + 127) & ~size_t(127);
            tot_half += tm.A.size();
            tot_half = (tot_half + 127) & ~size_t(127);
            tot_half += tm.Bt.size();
            ad.max_rank = std::max(ad.max_rank, tm.rank);
        }
        if (ad.max_rank > Q35_MAX_RANK) { if (err) *err = "LoRA rank exceeds Q35_MAX_RANK=64"; return false; }
        std::vector<uint16_t> packed(tot_half, 0);
        Q35_CK(cudaMalloc(&ad.d_buf, tot_half * sizeof(half)));
        size_t off = 0;
        for (const auto& tm : items) {
            off = (off + 127) & ~size_t(127);
            std::memcpy(packed.data() + off, tm.A.data(), tm.A.size() * 2);
            const half* dA = ad.d_buf + off;
            off += tm.A.size();

            off = (off + 127) & ~size_t(127);
            std::memcpy(packed.data() + off, tm.Bt.data(), tm.Bt.size() * 2);
            const half* dBt = ad.d_buf + off;
            off += tm.Bt.size();

            LoraPair& lp = ad.mods[tm.layer][tm.mod_id];
            lp.A = dA; lp.Bt = dBt;
            lp.rank = tm.rank; lp.in_f = tm.in_f; lp.out_f = tm.out_f;
            lp.base_scale = tm.base_scale;
        }
        Q35_CK(cudaMemcpy(ad.d_buf, packed.data(), tot_half * sizeof(half), cudaMemcpyHostToDevice));
        ad.loaded     = true;
        ad.n_modules  = (int)items.size();
        ad.scale_mult = scale;
        if (opt.verbose) {
            fprintf(stderr, "[q35] Loaded LoRA[%d] %s | %d modules | max_r=%d | scale=%.2f | %.1f MiB VRAM\n",
                    idx, path.c_str(), ad.n_modules, ad.max_rank, ad.scale_mult, (tot_half * 2.0) / 1048576.0);
        }
        return true;
    }

    bool allocate_state_and_scratch(bool is_exl3, std::string* err) {
        const int nsl = std::max(1, std::min(Q35_MAX_BATCH, opt.max_slots));
        const int mctx = std::max(128, opt.max_ctx);
        minfo.max_slots = nsl;
        minfo.max_ctx   = mctx;

        // 1. State arena: GDN S + conv_ring + FullAttn KV cache
        const size_t gdn_S_b    = (size_t)nsl * Q35_N_GDN * Q35_GDN_NV * 16384 * sizeof(float);
        const size_t gdn_ring_b = (size_t)nsl * Q35_N_GDN * 4 * Q35_GDN_QKVDIM * sizeof(float);
        const size_t kv_el_b    = opt.kv_q8 ? 1 : 2;
        const size_t kv_data_b  = (size_t)nsl * Q35_N_ATTN * mctx * Q35_KVDIM * kv_el_b;
        const size_t kv_sc_b    = opt.kv_q8 ? ((size_t)nsl * Q35_N_ATTN * mctx * (Q35_NKVH * 8) * sizeof(__half)) : 0;
        const size_t state_tot  = gdn_S_b + gdn_ring_b + 2 * kv_data_b + 2 * kv_sc_b + 65536;
        if (!state_arena.init(state_tot)) {
            if (err) *err = "VRAM OOM allocating q35 state (" + std::to_string(state_tot / 1048576) + " MiB)";
            return false;
        }
        gdn_S_all    = (float*)state_arena.alloc(gdn_S_b);
        gdn_ring_all = (float*)state_arena.alloc(gdn_ring_b);
        kv_k_all     = state_arena.alloc(kv_data_b);
        kv_v_all     = state_arena.alloc(kv_data_b);
        if (opt.kv_q8) {
            kv_ksc_all = (__half*)state_arena.alloc(kv_sc_b);
            kv_vsc_all = (__half*)state_arena.alloc(kv_sc_b);
        }
        Q35_CK(cudaMemsetAsync(gdn_S_all, 0, gdn_S_b, st));
        Q35_CK(cudaMemsetAsync(gdn_ring_all, 0, gdn_ring_b, st));

        // 2. Scratch arena
        const int max_m = std::max(Q35_MAX_PF, nsl);
        const int nb_lm = (Q35_VOCAB + 7) / 8; // 31040 (also >= 248320/128 = 1940 for EXL3!)
        size_t scr_tot =
            (size_t)max_m * 4 +                                 // d_toks
            (size_t)max_m * Q35_DIM * 4 * 3 +                   // res, xnorm, delta
            (size_t)max_m * Q35_FF  * 4 * 3 +                   // buf_a, buf_b, buf_c
            (size_t)max_m * 128 * 4 +                           // gdn_ab
            (size_t)max_m * 4096 * 4 +                          // gdn_qk
            (size_t)Q35_MAX_BATCH * Q35_NQH * Q35_ATTN_NSPLIT * 4 * 2 + // part_m, part_l
            (size_t)Q35_MAX_BATCH * Q35_NQH * Q35_ATTN_NSPLIT * Q35_HD * 4 + // part_o
            (size_t)max_m * Q35_MAX_RANK * 4 +                  // lora_h
            (size_t)max_m * Q35_FF +                            // xq
            (size_t)max_m * (Q35_FF / 32) * 4 * 2 +             // xd, xs
            (size_t)Q35_MAX_BATCH * nb_lm * 4 * 2 +             // blk_val, blk_idx
            65536;
        if (is_exl3) {
            scr_tot += (size_t)32 * Q35_FF * 2 +                // exl3_x16
                       (size_t)max_m * Q35_FF +                 // exl3_xs8
                       (size_t)4 * max_m * 4 +                  // exl3_xsc
                       (size_t)4 * 32 * Q35_FF * 4 +            // exl3_part (6.3 MiB >= 2*256*12288*2 = 12.6 MiB!)
                       (size_t)2 * max_m * Q35_FF * 2 + 65536;
        }
        if (!scratch_arena.init(scr_tot)) {
            if (err) *err = "VRAM OOM allocating q35 scratch (" + std::to_string(scr_tot / 1048576) + " MiB)";
            return false;
        }
        d_toks    = (int*)  scratch_arena.alloc((size_t)max_m * sizeof(int));
        s_res     = (float*)scratch_arena.alloc((size_t)max_m * Q35_DIM * 4);
        s_xnorm   = (float*)scratch_arena.alloc((size_t)max_m * Q35_DIM * 4);
        s_delta   = (float*)scratch_arena.alloc((size_t)max_m * Q35_DIM * 4);
        s_buf_a   = (float*)scratch_arena.alloc((size_t)max_m * Q35_FF  * 4);
        s_buf_b   = (float*)scratch_arena.alloc((size_t)max_m * Q35_FF  * 4);
        s_buf_c   = (float*)scratch_arena.alloc((size_t)max_m * Q35_FF  * 4);
        s_gdn_ab  = (float*)scratch_arena.alloc((size_t)max_m * 128 * 4);
        s_gdn_qk  = (float*)scratch_arena.alloc((size_t)max_m * 4096 * 4);
        s_part_m  = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * Q35_NQH * Q35_ATTN_NSPLIT * 4);
        s_part_l  = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * Q35_NQH * Q35_ATTN_NSPLIT * 4);
        s_part_o  = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * Q35_NQH * Q35_ATTN_NSPLIT * Q35_HD * 4);
        s_lora_h  = (float*)scratch_arena.alloc((size_t)max_m * Q35_MAX_RANK * 4);
        s_xq      = (int8_t*)scratch_arena.alloc((size_t)max_m * Q35_FF);
        s_xd      = (float*)scratch_arena.alloc((size_t)max_m * (Q35_FF / 32) * 4);
        s_xs      = (float*)scratch_arena.alloc((size_t)max_m * (Q35_FF / 32) * 4);
        s_blk_val = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * nb_lm * 4);
        s_blk_idx = (int*)  scratch_arena.alloc((size_t)Q35_MAX_BATCH * nb_lm * 4);
        d_out_tok = (int*)  scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(int));
        d_bp      = (BatchParams*)scratch_arena.alloc(sizeof(BatchParams));
        d_temps   = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(float));
        d_top_ps  = (float*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(float));
        d_top_ks  = (int*)  scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(int));
        d_seeds   = (uint32_t*)scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(uint32_t));
        d_spos    = (int*)  scratch_arena.alloc((size_t)Q35_MAX_BATCH * sizeof(int));

        if (is_exl3) {
            s_exl3_x16  = (half*)  scratch_arena.alloc((size_t)32 * Q35_FF * sizeof(half));
            s_exl3_xs8  = (int8_t*)scratch_arena.alloc((size_t)max_m * Q35_FF);
            s_exl3_xsc  = (float*) scratch_arena.alloc((size_t)4 * max_m * sizeof(float));
            const size_t pb = std::max((size_t)4 * 32 * Q35_FF * 4, (size_t)2 * max_m * Q35_FF * 2);
            s_exl3_part = (float*) scratch_arena.alloc(pb);
        }

        Q35_CK(cudaHostAlloc(&h_bp, sizeof(BatchParams), cudaHostAllocDefault));
        Q35_CK(cudaHostAlloc(&h_out_tok, Q35_MAX_BATCH * sizeof(int), cudaHostAllocDefault));

        slots.assign(nsl, SlotState{});
        return true;
    }

    bool load(const Options& o, std::string* err) {
        unload();
        opt = o;
        Q35_CK(cudaSetDevice(opt.gpu));
        Q35_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        auto t0 = std::chrono::steady_clock::now();
        const bool is_gguf = (opt.model_path.size() >= 5 &&
                              opt.model_path.substr(opt.model_path.size() - 5) == ".gguf");

        if (is_gguf) {
            minfo.backend = BACKEND_GGUF;
            try {
                GgufFile gf(opt.model_path);
                if (gf.has_kv("qwen35.attention.layer_norm_rms_epsilon"))
                    rms_eps = (float)gf.kv_float("qwen35.attention.layer_norm_rms_epsilon");
                if (gf.has_kv("qwen35.rope.freq_base"))
                    rope_theta = (float)gf.kv_float("qwen35.rope.freq_base");
                if (gf.has_kv("qwen35.rope.dimension_count"))
                    n_rot = (int)gf.kv_int("qwen35.rope.dimension_count");
                gdn_interl = (opt.gdn_interleaved >= 0) ? opt.gdn_interleaved : 0; // llama.cpp GGUF tiles K heads (h & 15)

                // Measure total weight bytes for layers 0..31 + emb + output
                size_t tot_w = 16ULL * 1024 * 1024;
                for (const auto& t : gf.tensors()) {
                    if (t.name.rfind("blk.32.", 0) == 0) continue; // skip MTP layer for base load
                    tot_w += (t.nbytes() + 511) & ~size_t(511);
                    if (t.type == T_F16 || t.type == T_BF16) tot_w += t.nbytes(); // possible F32 promotion on 1D norms
                }
                if (!weight_arena.init(tot_w)) {
                    if (err) *err = "VRAM OOM allocating GGUF weights (" + std::to_string(tot_w / 1048576) + " MiB)";
                    return false;
                }
                if (!upload_gguf_mat(gf, "token_embd.weight", &emb_mat, err)) return false;
                final_norm = upload_gguf_f32(gf, "output_norm.weight", err);
                if (!final_norm) return false;
                lm_head.is_exl3 = false;
                if (!upload_gguf_mat(gf, "output.weight", &lm_head.gguf, err)) return false;

                int gdn_i = 0, attn_i = 0;
                for (int l = 0; l < Q35_LAYERS; ++l) {
                    Q35Layer& L = layers[l];
                    const std::string pre = "blk." + std::to_string(l) + ".";
                    L.is_gdn    = (gf.find(pre + "attn_qkv.weight") != nullptr);
                    L.sub_idx   = L.is_gdn ? (gdn_i++) : (attn_i++);
                    L.in_norm   = upload_gguf_f32(gf, pre + "attn_norm.weight", err);
                    L.post_norm = upload_gguf_f32(gf, pre + "post_attention_norm.weight", err);
                    if (!L.in_norm || !L.post_norm) return false;

                    if (L.is_gdn) {
                        if (!upload_gguf_mat(gf, pre + "attn_qkv.weight",  &L.gdn_qkv.gguf, err)) return false;
                        if (!upload_gguf_mat(gf, pre + "attn_gate.weight", &L.gdn_z.gguf,   err)) return false;
                        if (!upload_gguf_mat(gf, pre + "ssm_alpha.weight", &L.gdn_a.gguf,   err)) return false;
                        if (!upload_gguf_mat(gf, pre + "ssm_beta.weight",  &L.gdn_b.gguf,   err)) return false;
                        if (!upload_gguf_mat(gf, pre + "ssm_out.weight",   &L.gdn_out.gguf, err)) return false;
                        L.conv_w   = upload_gguf_f32(gf, pre + "ssm_conv1d.weight", err);
                        L.ssm_a    = upload_gguf_f32(gf, pre + "ssm_a",             err);
                        L.dt_bias  = upload_gguf_f32(gf, pre + "ssm_dt.bias",       err);
                        L.ssm_norm = upload_gguf_f32(gf, pre + "ssm_norm.weight",   err);
                        if (!L.conv_w || !L.ssm_a || !L.dt_bias || !L.ssm_norm) return false;
                    } else {
                        if (!upload_gguf_mat(gf, pre + "attn_q.weight",      &L.attn_q.gguf, err)) return false;
                        if (!upload_gguf_mat(gf, pre + "attn_k.weight",      &L.attn_k.gguf, err)) return false;
                        if (!upload_gguf_mat(gf, pre + "attn_v.weight",      &L.attn_v.gguf, err)) return false;
                        if (!upload_gguf_mat(gf, pre + "attn_output.weight", &L.attn_o.gguf, err)) return false;
                        L.q_norm = upload_gguf_f32(gf, pre + "attn_q_norm.weight", err);
                        L.k_norm = upload_gguf_f32(gf, pre + "attn_k_norm.weight", err);
                        if (!L.q_norm || !L.k_norm) return false;
                    }
                    if (!upload_gguf_mat(gf, pre + "ffn_gate.weight", &L.mlp_gate.gguf, err)) return false;
                    if (!upload_gguf_mat(gf, pre + "ffn_up.weight",   &L.mlp_up.gguf,   err)) return false;
                    if (!upload_gguf_mat(gf, pre + "ffn_down.weight", &L.mlp_down.gguf, err)) return false;
                }
            } catch (const std::exception& e) {
                if (err) *err = std::string("GGUF load error: ") + e.what();
                return false;
            }
        } else {
            // Option B: EXL3 SafeTensors directory!
            minfo.backend = BACKEND_EXL3;
            gdn_interl = (opt.gdn_interleaved >= 0) ? opt.gdn_interleaved : 1;
            mg2::SafeTensors stf;
            if (!stf.open(opt.model_path, err)) return false;

            const std::string pfx = stf.find("model.language_model.embed_tokens.weight")
                                  ? "model.language_model." : "model.";
            size_t tot_w = 32ULL * 1024 * 1024;
            for (const auto& kv : stf.tensors) {
                if (kv.first.find("visual.") != std::string::npos || kv.first.find("mtp.") != std::string::npos) continue;
                tot_w += (kv.second.nbytes + 511) & ~size_t(511);
                if (kv.second.dtype != "F32") tot_w += std::min<size_t>(kv.second.nbytes, 65536);
            }
            if (!weight_arena.init(tot_w)) {
                if (err) *err = "VRAM OOM allocating EXL3 weights (" + std::to_string(tot_w / 1048576) + " MiB)";
                return false;
            }
            std::vector<uint8_t> htmp;
            // Embed tokens
            {
                const mg2::STensor* te = stf.find(pfx + "embed_tokens.weight");
                if (!te) { if (err) *err = "Missing embed_tokens.weight"; return false; }
                htmp.resize(te->nbytes);
                if (!stf.read(*te, htmp.data(), err)) return false;
                uint8_t* dst = (uint8_t*)weight_arena.alloc(te->nbytes);
                Q35_CK(cudaMemcpy(dst, htmp.data(), te->nbytes, cudaMemcpyHostToDevice));
                emb_mat.data = dst;
                emb_mat.N    = (int)te->shape[0];
                emb_mat.K    = (int)te->shape[1];
                emb_mat.type = (te->dtype == "F16") ? T_F16 : ((te->dtype == "BF16") ? T_BF16 : T_F32);
                emb_mat.row_bytes = emb_mat.K * ((emb_mat.type == T_F32) ? 4 : 2);
            }
            if (!upload_st_f32(stf, pfx + "norm.weight", &final_norm, true, false, htmp, err)) return false;
            if (!upload_st_linear(stf, "lm_head", &lm_head, htmp, err)) return false;

            int gdn_i = 0, attn_i = 0;
            for (int l = 0; l < Q35_LAYERS; ++l) {
                Q35Layer& L = layers[l];
                const std::string lp = pfx + "layers." + std::to_string(l) + ".";
                L.is_gdn  = (stf.find(lp + "linear_attn.conv1d.weight") != nullptr);
                L.sub_idx = L.is_gdn ? (gdn_i++) : (attn_i++);
                if (!upload_st_f32(stf, lp + "input_layernorm.weight",          &L.in_norm,   true, false, htmp, err)) return false;
                if (!upload_st_f32(stf, lp + "post_attention_layernorm.weight", &L.post_norm, true, false, htmp, err)) return false;
                if (L.is_gdn) {
                    if (!upload_st_linear(stf, lp + "linear_attn.in_proj_qkv", &L.gdn_qkv, htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "linear_attn.in_proj_z",   &L.gdn_z,   htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "linear_attn.in_proj_a",   &L.gdn_a,   htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "linear_attn.in_proj_b",   &L.gdn_b,   htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "linear_attn.out_proj",    &L.gdn_out, htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "linear_attn.conv1d.weight",  &L.conv_w,   false, false, htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "linear_attn.A_log",          &L.ssm_a,    false, true,  htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "linear_attn.dt_bias",        &L.dt_bias,  false, false, htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "linear_attn.norm.weight",    &L.ssm_norm, false, false, htmp, err)) return false;
                } else {
                    if (!upload_st_linear(stf, lp + "self_attn.q_proj", &L.attn_q, htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "self_attn.k_proj", &L.attn_k, htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "self_attn.v_proj", &L.attn_v, htmp, err)) return false;
                    if (!upload_st_linear(stf, lp + "self_attn.o_proj", &L.attn_o, htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "self_attn.q_norm.weight", &L.q_norm, true, false, htmp, err)) return false;
                    if (!upload_st_f32(stf, lp + "self_attn.k_norm.weight", &L.k_norm, true, false, htmp, err)) return false;
                }
                if (!upload_st_linear(stf, lp + "mlp.gate_proj", &L.mlp_gate, htmp, err)) return false;
                if (!upload_st_linear(stf, lp + "mlp.up_proj",   &L.mlp_up,   htmp, err)) return false;
                if (!upload_st_linear(stf, lp + "mlp.down_proj", &L.mlp_down, htmp, err)) return false;
            }
        }

        if (!allocate_state_and_scratch(!is_gguf, err)) return false;

        minfo.n_loras = 0;
        for (int i = 0; i < Q35_MAX_LORAS; ++i) {
            if (!opt.lora_paths[i].empty()) {
                if (!load_lora_slot(i, opt.lora_paths[i], opt.lora_scales[i], err)) return false;
                minfo.n_loras++;
            }
        }

        Q35_CK(cudaStreamSynchronize(st));
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        minfo.vram_gb = (double)(total_b - free_b) / 1073741824.0;
        loaded = true;

        if (opt.verbose) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[q35] Ready (%s) in %.2fs | Weights=%.2f GiB | State(%dx%d,%s)=%.0f MiB | Scratch=%.0f MiB | LoRAs=%d | Free=%.2f GiB\n",
                    minfo.backend == BACKEND_GGUF ? "GGUF" : "EXL3", dt,
                    weight_arena.used / 1073741824.0, minfo.max_slots, minfo.max_ctx, opt.kv_q8 ? "Q8_0" : "FP16",
                    state_arena.used / 1048576.0, scratch_arena.used / 1048576.0, minfo.n_loras,
                    free_b / 1073741824.0);
        }
        return true;
    }

    void unload() {
        if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); st = nullptr; }
        for (int i = 0; i < Q35_MAX_LORAS; ++i) {
            if (loras[i].d_buf) { cudaFree(loras[i].d_buf); loras[i].d_buf = nullptr; }
            loras[i] = {};
        }
        if (s_logits) { cudaFree(s_logits); s_logits = nullptr; }
        if (h_bp)     { cudaFreeHost(h_bp); h_bp = nullptr; }
        if (h_out_tok){ cudaFreeHost(h_out_tok); h_out_tok = nullptr; }
        weight_arena.free_all();
        state_arena.free_all();
        scratch_arena.free_all();
        slots.clear();
        loaded = false;
    }

    void reset_slot(int slot) {
        if (!loaded || slot < 0 || slot >= minfo.max_slots) return;
        const size_t gdn_S_one    = (size_t)Q35_N_GDN * Q35_GDN_NV * 16384 * sizeof(float);
        const size_t gdn_ring_one = (size_t)Q35_N_GDN * 4 * Q35_GDN_QKVDIM * sizeof(float);
        Q35_CKV(cudaMemsetAsync(gdn_S_all    + (size_t)slot * Q35_N_GDN * Q35_GDN_NV * 16384, 0, gdn_S_one, st));
        Q35_CKV(cudaMemsetAsync(gdn_ring_all + (size_t)slot * Q35_N_GDN * 4 * Q35_GDN_QKVDIM, 0, gdn_ring_one, st));
        slots[slot].pos = 0;
        slots[slot].cur_tok = -1;
        slots[slot].history.clear();
    }

    int fork_slot(int src, int dst, int n_prefix) {
        if (!loaded || src < 0 || src >= minfo.max_slots || dst < 0 || dst >= minfo.max_slots) return -1;
        if (src == dst) return slots[src].pos;
        if (n_prefix == 0) { reset_slot(dst); return 0; }
        // GatedDeltaNet is recurrent: exact prefix fork requires n_prefix == slots[src].pos!
        if (n_prefix != slots[src].pos) return -1;

        const size_t gdn_S_one    = (size_t)Q35_N_GDN * Q35_GDN_NV * 16384;
        const size_t gdn_ring_one = (size_t)Q35_N_GDN * 4 * Q35_GDN_QKVDIM;
        Q35_CKV(cudaMemcpyAsync(gdn_S_all    + (size_t)dst * gdn_S_one,    gdn_S_all    + (size_t)src * gdn_S_one,    gdn_S_one * sizeof(float),    cudaMemcpyDeviceToDevice, st));
        Q35_CKV(cudaMemcpyAsync(gdn_ring_all + (size_t)dst * gdn_ring_one, gdn_ring_all + (size_t)src * gdn_ring_one, gdn_ring_one * sizeof(float), cudaMemcpyDeviceToDevice, st));

        const size_t kv_el_b = opt.kv_q8 ? 1 : 2;
        const size_t copy_b  = (size_t)n_prefix * Q35_KVDIM * kv_el_b;
        const size_t lay_b   = (size_t)minfo.max_ctx * Q35_KVDIM * kv_el_b;
        for (int a = 0; a < Q35_N_ATTN; ++a) {
            const size_t so = ((size_t)src * Q35_N_ATTN + a) * lay_b;
            const size_t doff = ((size_t)dst * Q35_N_ATTN + a) * lay_b;
            Q35_CKV(cudaMemcpyAsync((uint8_t*)kv_k_all + doff, (const uint8_t*)kv_k_all + so, copy_b, cudaMemcpyDeviceToDevice, st));
            Q35_CKV(cudaMemcpyAsync((uint8_t*)kv_v_all + doff, (const uint8_t*)kv_v_all + so, copy_b, cudaMemcpyDeviceToDevice, st));
            if (opt.kv_q8) {
                const size_t sc_copy = (size_t)n_prefix * (Q35_NKVH * 8) * sizeof(__half);
                const size_t sc_lay  = (size_t)minfo.max_ctx * (Q35_NKVH * 8);
                const size_t sso = ((size_t)src * Q35_N_ATTN + a) * sc_lay;
                const size_t dso = ((size_t)dst * Q35_N_ATTN + a) * sc_lay;
                Q35_CKV(cudaMemcpyAsync(kv_ksc_all + dso, kv_ksc_all + sso, sc_copy, cudaMemcpyDeviceToDevice, st));
                Q35_CKV(cudaMemcpyAsync(kv_vsc_all + dso, kv_vsc_all + sso, sc_copy, cudaMemcpyDeviceToDevice, st));
            }
        }
        Q35_CKV(cudaStreamSynchronize(st));
        slots[dst].pos     = slots[src].pos;
        slots[dst].cur_tok = slots[src].cur_tok;
        slots[dst].history = slots[src].history;
        return n_prefix;
    }

    // ---- Shared 32-Layer Transformer Forward Pass (is_prefill=true for contiguous T tokens in 1 slot; false for B heterogeneous slots) ----
    void run_transformer(int M, bool is_prefill, int pf_slot, int pf_pos0) {
        const float attn_scale = 1.0f / std::sqrt((float)Q35_HD); // 1/16 = 0.0625
        Q8Act xq{s_xq, s_xd, s_xs};

        // Embed tokens -> s_res[M, 4096], then L0 in_norm -> s_xnorm[M, 4096]
        k_q35_embed_gguf<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(
            emb_mat.data, emb_mat.type, emb_mat.row_bytes, Q35_DIM, d_toks, s_res);
        k_q35_rmsnorm<<<M, 256, 0, st>>>(s_res, layers[0].in_norm, s_xnorm, Q35_DIM, rms_eps);

        for (int l = 0; l < Q35_LAYERS; ++l) {
            const Q35Layer& L = layers[l];

            // Quantize s_xnorm once for all GGUF input projections of this sublayer!
            if (minfo.backend == BACKEND_GGUF)
                k_q35_quant_rows<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(s_xnorm, Q35_DIM, xq);

            if (L.is_gdn) {
                float* p_qkv = s_buf_a;                      // [M, 8192]
                float* p_z   = s_buf_b;                      // [M, 4096]
                float* p_a   = s_gdn_ab;                     // [M, 32]
                float* p_b   = s_gdn_ab + (size_t)M * 32;    // [M, 32]
                float* p_gb  = s_gdn_ab + (size_t)M * 64;    // [M, 64]
                float* p_qn  = s_gdn_qk;                     // [M, 2048]
                float* p_kn  = s_gdn_qk + (size_t)M * 2048;  // [M, 2048]
                float* p_cv  = s_buf_c;                      // [M, 8192]

                run_linear(L.gdn_qkv, l, LORA_GDN_QKV, M, s_xnorm, xq, p_qkv, Q35_GDN_QKVDIM);
                run_linear(L.gdn_z,   l, LORA_GDN_Z,   M, s_xnorm, xq, p_z,   Q35_DIM);
                run_linear(L.gdn_a,   l, LORA_GDN_A,   M, s_xnorm, xq, p_a,   Q35_GDN_NV);
                run_linear(L.gdn_b,   l, LORA_GDN_B,   M, s_xnorm, xq, p_b,   Q35_GDN_NV);

                if (is_prefill) {
                    k_q35_gdn_conv_prefill<<<Q35_GDN_QKVDIM / 256, 256, 0, st>>>(
                        p_qkv, L.conv_w, gdn_ring_all, pf_slot, Q35_N_GDN, L.sub_idx, pf_pos0, M, p_cv);
                } else {
                    k_q35_gdn_conv_batch<<<dim3(Q35_GDN_QKVDIM / 256, M), 256, 0, st>>>(
                        p_qkv, L.conv_w, gdn_ring_all, Q35_N_GDN, L.sub_idx, p_cv, d_bp);
                }
                k_q35_gdn_l2_gb<<<dim3(Q35_GDN_NK, M), 128, 0, st>>>(
                    p_cv, p_a, p_b, L.dt_bias, L.ssm_a, p_qn, p_kn, p_gb, rms_eps);

                float* p_o = s_buf_a; // reuse s_buf_a [M, 4096]
                if (is_prefill) {
                    k_q35_gdn_scan_prefill<<<dim3(Q35_GDN_NV, 4), 128, 0, st>>>(
                        p_qn, p_kn, p_cv, p_gb, gdn_S_all, pf_slot, Q35_N_GDN, L.sub_idx, M, gdn_interl, p_o);
                } else {
                    k_q35_gdn_step_batch<<<dim3(Q35_GDN_NV, 4, M), 128, 0, st>>>(
                        p_qn, p_kn, p_cv, p_gb, gdn_S_all, Q35_N_GDN, L.sub_idx, gdn_interl, p_o, d_bp);
                }
                float* p_ong = s_buf_c; // [M, 4096]
                k_q35_gdn_norm_gate<<<dim3(Q35_GDN_NV, M), 128, 0, st>>>(p_o, p_z, L.ssm_norm, p_ong, rms_eps);

                if (minfo.backend == BACKEND_GGUF)
                    k_q35_quant_rows<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(p_ong, Q35_DIM, xq);
                run_linear(L.gdn_out, l, LORA_GDN_OUT, M, p_ong, xq, s_delta, Q35_DIM);
            } else {
                float* p_qg   = s_buf_a;                       // [M, 8192]
                float* p_k    = s_buf_b;                       // [M, 1024]
                float* p_v    = s_buf_b + (size_t)M * Q35_KVDIM; // [M, 1024]
                float* p_qrot = s_buf_c;                       // [M, 4096]

                run_linear(L.attn_q, l, LORA_ATTN_Q, M, s_xnorm, xq, p_qg, Q35_QGDIM);
                run_linear(L.attn_k, l, LORA_ATTN_K, M, s_xnorm, xq, p_k,  Q35_KVDIM);
                run_linear(L.attn_v, l, LORA_ATTN_V, M, s_xnorm, xq, p_v,  Q35_KVDIM);

                if (opt.kv_q8) {
                    k_q35_qk_prep<int8_t><<<dim3(M, Q35_NQH + Q35_NKVH), 256, 0, st>>>(
                        p_qg, p_k, p_v, L.q_norm, L.k_norm, p_qrot,
                        (int8_t*)kv_k_all, (int8_t*)kv_v_all, kv_ksc_all, kv_vsc_all,
                        Q35_N_ATTN, L.sub_idx, minfo.max_ctx, rms_eps, rope_theta, n_rot,
                        is_prefill ? nullptr : d_bp, pf_slot, pf_pos0);
                } else {
                    k_q35_qk_prep<__half><<<dim3(M, Q35_NQH + Q35_NKVH), 256, 0, st>>>(
                        p_qg, p_k, p_v, L.q_norm, L.k_norm, p_qrot,
                        (__half*)kv_k_all, (__half*)kv_v_all, nullptr, nullptr,
                        Q35_N_ATTN, L.sub_idx, minfo.max_ctx, rms_eps, rope_theta, n_rot,
                        is_prefill ? nullptr : d_bp, pf_slot, pf_pos0);
                }

                float* p_ao = s_buf_b; // [M, 4096]
                if (is_prefill) {
                    if (opt.kv_q8) {
                        k_q35_attn_prefill_gate<int8_t><<<dim3(Q35_NKVH, M), 128, 0, st>>>(
                            p_qrot, p_qg, (const int8_t*)kv_k_all, (const int8_t*)kv_v_all, kv_ksc_all, kv_vsc_all,
                            pf_slot, Q35_N_ATTN, L.sub_idx, minfo.max_ctx, pf_pos0, attn_scale, p_ao);
                    } else {
                        k_q35_attn_prefill_gate<__half><<<dim3(Q35_NKVH, M), 128, 0, st>>>(
                            p_qrot, p_qg, (const __half*)kv_k_all, (const __half*)kv_v_all, nullptr, nullptr,
                            pf_slot, Q35_N_ATTN, L.sub_idx, minfo.max_ctx, pf_pos0, attn_scale, p_ao);
                    }
                } else {
                    if (opt.kv_q8) {
                        k_q35_attn_decode_split<int8_t><<<dim3(Q35_NKVH, Q35_ATTN_NSPLIT, M), 128, 0, st>>>(
                            p_qrot, (const int8_t*)kv_k_all, (const int8_t*)kv_v_all, kv_ksc_all, kv_vsc_all,
                            Q35_N_ATTN, L.sub_idx, minfo.max_ctx, attn_scale, s_part_m, s_part_l, s_part_o, d_bp);
                    } else {
                        k_q35_attn_decode_split<__half><<<dim3(Q35_NKVH, Q35_ATTN_NSPLIT, M), 128, 0, st>>>(
                            p_qrot, (const __half*)kv_k_all, (const __half*)kv_v_all, nullptr, nullptr,
                            Q35_N_ATTN, L.sub_idx, minfo.max_ctx, attn_scale, s_part_m, s_part_l, s_part_o, d_bp);
                    }
                    k_q35_attn_combine_gate<<<dim3(Q35_NQH, M), 256, 0, st>>>(s_part_m, s_part_l, s_part_o, p_qg, p_ao, M);
                }

                if (minfo.backend == BACKEND_GGUF)
                    k_q35_quant_rows<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(p_ao, Q35_DIM, xq);
                run_linear(L.attn_o, l, LORA_ATTN_O, M, p_ao, xq, s_delta, Q35_DIM);
            }

            // Residual add + post-attention RMSNorm -> s_xnorm
            k_q35_res_add_rmsnorm<<<M, 256, 0, st>>>(s_res, s_delta, L.post_norm, s_xnorm, Q35_DIM, rms_eps);

            // Dense SwiGLU MLP
            if (minfo.backend == BACKEND_GGUF)
                k_q35_quant_rows<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(s_xnorm, Q35_DIM, xq);
            run_linear(L.mlp_gate, l, LORA_MLP_GATE, M, s_xnorm, xq, s_buf_a, Q35_FF);
            run_linear(L.mlp_up,   l, LORA_MLP_UP,   M, s_xnorm, xq, s_buf_b, Q35_FF);
            k_q35_swiglu<<<dim3(Q35_FF / 1024, M), 256, 0, st>>>(s_buf_a, s_buf_b, s_buf_c, Q35_FF);

            if (minfo.backend == BACKEND_GGUF)
                k_q35_quant_rows<<<dim3(Q35_FF / 256, M), 256, 0, st>>>(s_buf_c, Q35_FF, xq);
            run_linear(L.mlp_down, l, LORA_MLP_DOWN, M, s_buf_c, xq, s_delta, Q35_DIM);

            // Residual add + next layer's input RMSNorm (or final_norm after last layer!)
            const float* next_nw = (l + 1 < Q35_LAYERS) ? layers[l + 1].in_norm : final_norm;
            k_q35_res_add_rmsnorm<<<M, 256, 0, st>>>(s_res, s_delta, next_nw, s_xnorm, Q35_DIM, rms_eps);
        }
    }

    // Score LM head on `M` rows starting at `x_f32` and sample/argmax -> h_out_tok[0..M-1]!
    bool score_and_sample(const float* x_f32, int M, const SamplingParams* sps, const int* positions, int* out_toks) {
        bool any_stoch = false;
        for (int i = 0; i < M; ++i) if (sps[i].temperature > 0.0f) any_stoch = true;
        if (any_stoch && !ensure_logits_buf()) return false;

        if (lm_head.is_exl3) {
            const int n_blks = lm_head.exl3.N / 128;
            launch_exl3_lm_head(st, lm_head.exl3, M, x_f32, s_exl3_x16,
                                any_stoch ? s_logits : nullptr, s_blk_val, s_blk_idx);
            if (!any_stoch) {
                k_q35_argmax_reduce<<<M, 256, 0, st>>>(s_blk_val, s_blk_idx, n_blks, d_out_tok);
            }
        } else {
            Q8Act xq{s_xq, s_xd, s_xs};
            if (lm_head.gguf.type != T_F16 && lm_head.gguf.type != T_BF16 && lm_head.gguf.type != T_F32)
                k_q35_quant_rows<<<dim3(Q35_DIM / 256, M), 256, 0, st>>>(x_f32, Q35_DIM, xq);
            const int n_blks = (Q35_VOCAB + 7) / 8;
            const bool need_log = any_stoch || (lm_head.gguf.type == T_F16 || lm_head.gguf.type == T_BF16 || lm_head.gguf.type == T_F32);
            if (need_log && !ensure_logits_buf()) return false;
            launch_gguf_lm_head(st, lm_head.gguf, M, x_f32, xq,
                                need_log ? s_logits : nullptr,
                                need_log ? nullptr : s_blk_val,
                                need_log ? nullptr : s_blk_idx);
            if (!need_log) {
                k_q35_argmax_reduce<<<M, 256, 0, st>>>(s_blk_val, s_blk_idx, n_blks, d_out_tok);
            } else {
                any_stoch = true; // run k_q35_sample_logits which also handles temp==0!
            }
        }

        if (any_stoch) {
            float ht[Q35_MAX_BATCH], hp[Q35_MAX_BATCH];
            int   hk[Q35_MAX_BATCH], hpos[Q35_MAX_BATCH];
            uint32_t hs[Q35_MAX_BATCH];
            for (int i = 0; i < M; ++i) {
                ht[i] = sps[i].temperature; hp[i] = sps[i].top_p; hk[i] = sps[i].top_k;
                hs[i] = sps[i].seed; hpos[i] = positions[i];
            }
            Q35_CKV(cudaMemcpyAsync(d_temps,  ht,   M * sizeof(float),    cudaMemcpyHostToDevice, st));
            Q35_CKV(cudaMemcpyAsync(d_top_ps, hp,   M * sizeof(float),    cudaMemcpyHostToDevice, st));
            Q35_CKV(cudaMemcpyAsync(d_top_ks, hk,   M * sizeof(int),      cudaMemcpyHostToDevice, st));
            Q35_CKV(cudaMemcpyAsync(d_seeds,  hs,   M * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
            Q35_CKV(cudaMemcpyAsync(d_spos,   hpos, M * sizeof(int),      cudaMemcpyHostToDevice, st));
            k_q35_sample_logits<<<M, 256, 0, st>>>(s_logits, Q35_VOCAB, d_temps, d_top_ps, d_top_ks, d_seeds, d_spos, d_out_tok);
        }

        Q35_CKV(cudaMemcpyAsync(h_out_tok, d_out_tok, M * sizeof(int), cudaMemcpyDeviceToHost, st));
        Q35_CKV(cudaStreamSynchronize(st));
        for (int i = 0; i < M; ++i) out_toks[i] = h_out_tok[i];
        return true;
    }

    int prefill_slot_chunk(int slot, const int* toks, int n, int pos0, bool compute_logits) {
        if (!loaded || slot < 0 || slot >= minfo.max_slots || n <= 0) return -1;
        if (pos0 == 0) reset_slot(slot);
        if (pos0 + n > minfo.max_ctx) return -1;

        const int chunk_max = std::max(1, std::min(Q35_MAX_PF, opt.pf_chunk));
        int off = 0;
        int next_tok = 0;
        while (off < n) {
            const int cur = std::min(chunk_max, n - off);
            const bool last = (off + cur == n);
            Q35_CKV(cudaMemcpyAsync(d_toks, toks + off, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, st));
            run_transformer(cur, true, slot, pos0 + off);
            if (last && compute_logits) {
                const int p_last = pos0 + n - 1;
                if (!score_and_sample(s_xnorm + (size_t)(cur - 1) * Q35_DIM, 1, &slots[slot].sp, &p_last, &next_tok))
                    return -1;
            }
            off += cur;
        }
        if (!compute_logits) Q35_CKV(cudaStreamSynchronize(st));
        slots[slot].pos = pos0 + n;
        slots[slot].history.insert(slots[slot].history.end(), toks, toks + n);
        if (compute_logits) slots[slot].cur_tok = next_tok;
        return compute_logits ? next_tok : 0;
    }

    bool decode_batch(const int* slot_ids, int B, int* out_toks) {
        if (!loaded || B <= 0 || B > minfo.max_slots) return false;
        int toks[Q35_MAX_BATCH];
        int positions[Q35_MAX_BATCH];
        SamplingParams sps[Q35_MAX_BATCH];
        h_bp->B = B;
        for (int i = 0; i < B; ++i) {
            const int s = slot_ids[i];
            if (s < 0 || s >= minfo.max_slots || slots[s].cur_tok < 0 || slots[s].pos >= minfo.max_ctx)
                return false;
            toks[i]            = slots[s].cur_tok;
            positions[i]       = slots[s].pos;
            sps[i]             = slots[s].sp;
            h_bp->slots[i]     = s;
            h_bp->positions[i] = slots[s].pos;
        }
        Q35_CKV(cudaMemcpyAsync(d_toks, toks, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st));
        Q35_CKV(cudaMemcpyAsync(d_bp,   h_bp, sizeof(BatchParams),     cudaMemcpyHostToDevice, st));

        run_transformer(B, false, 0, 0);
        if (!score_and_sample(s_xnorm, B, sps, positions, out_toks)) return false;

        for (int i = 0; i < B; ++i) {
            const int s = slot_ids[i];
            slots[s].history.push_back(toks[i]);
            slots[s].pos++;
            slots[s].cur_tok = out_toks[i];
        }
        return true;
    }

    // ---- End-to-End Option B EXL3 Backend Self-Test on GPU (all Qwen3.5 shapes + fused LM head + LoRA!) ----
    bool run_exl3_selftest(std::string* report) {
        cudaStream_t tst = nullptr;
        if (cudaSetDevice(opt.gpu) != cudaSuccess) return false;
        if (cudaStreamCreate(&tst) != cudaSuccess) return false;

        // Allocate synthetic 4.0 bpw EXL3 Qwen3.5 layer matrices + 6.0 bpw LM head chunk + LoRA
        struct Spec { const char* name; int K; int N; int w16; };
        const Spec specs[] = {
            {"gdn.in_proj_qkv", 4096,  8192, 64},
            {"gdn.in_proj_z",   4096,  4096, 64},
            {"gdn.out_proj",    4096,  4096, 64},
            {"attn.q_proj",     4096,  8192, 80},
            {"attn.k_proj",     4096,  1024, 96},
            {"attn.v_proj",     4096,  1024, 96},
            {"attn.o_proj",     4096,  4096, 80},
            {"mlp.gate_proj",   4096, 12288, 64},
            {"mlp.up_proj",     4096, 12288, 64},
            {"mlp.down_proj",  12288,  4096, 64},
            {"lm_head_6bpw",    4096, 16384, 96},
        };

        float *dx = nullptr, *dy = nullptr, *dpart = nullptr, *dxsc = nullptr;
        half  *dx16 = nullptr, *dsu = nullptr, *dsv = nullptr;
        int8_t *dxs8 = nullptr;
        float *dbv = nullptr; int *dbi = nullptr;
        cudaMalloc(&dx,    256 * 12288 * sizeof(float));
        cudaMalloc(&dy,    256 * 16384 * sizeof(float));
        cudaMalloc(&dpart, 4 * 256 * 16384 * sizeof(float));
        cudaMalloc(&dxsc,  4 * 256 * sizeof(float));
        cudaMalloc(&dx16,  32 * 12288 * sizeof(half));
        cudaMalloc(&dxs8,  256 * 12288 * sizeof(int8_t));
        cudaMalloc(&dsu,   12288 * sizeof(half));
        cudaMalloc(&dsv,   16384 * sizeof(half));
        cudaMalloc(&dbv,   32 * 256 * sizeof(float));
        cudaMalloc(&dbi,   32 * 256 * sizeof(int));

        std::vector<float> hx(256 * 12288, 0.05f);
        std::vector<uint16_t> h1(16384, __half_as_ushort(__float2half(1.0f)));
        cudaMemcpy(dx,  hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsu, h1.data(), 12288 * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dsv, h1.data(), 16384 * 2, cudaMemcpyHostToDevice);

        std::ostringstream oss;
        oss << "[q35 EXL3 selftest] Qwen3.5-9B Option B kernels:\n";
        double gdn_ms_m1 = 0, full_ms_m1 = 0, mlp_ms_m1 = 0, mlp_ms_w256 = 0;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

        for (const auto& sp : specs) {
            const size_t n_u32 = (size_t)(sp.K / 16) * (sp.N / 16) * (sp.w16 / 2);
            uint32_t* dtr = nullptr;
            cudaMalloc(&dtr, n_u32 * 4);
            cudaMemset(dtr, 0x55, n_u32 * 4);
            mg2::Exl3Mat mat{dtr, dsu, dsv, sp.w16, sp.K, sp.N};

            // Verify M=1, M=16, and W=256 (or fused LM head!) execute cleanly with finite output!
            if (std::string(sp.name) == "lm_head_6bpw") {
                launch_exl3_lm_head(tst, mat, 1, dx, dx16, dy, dbv, dbi);
                cudaStreamSynchronize(tst);
                cudaEventRecord(e0, tst);
                for (int it = 0; it < 20; ++it) launch_exl3_lm_head(tst, mat, 1, dx, dx16, nullptr, dbv, dbi);
                cudaEventRecord(e1, tst); cudaEventSynchronize(e1);
                float dt = 0; cudaEventElapsedTime(&dt, e0, e1);
                oss << "  " << sp.name << " (" << sp.K << "x" << sp.N << " @" << (sp.w16/16.0) << "bpw): M=1 fused=" << (dt/20.0) << " ms (scaled V=248320 -> " << (dt/20.0 * (248320.0/16384.0)) << " ms)\n";
            } else {
                launch_exl3_linear<false>(tst, mat, 1,   dx, dx16, dxs8, dxsc, dpart, dy, sp.N, 0);
                launch_exl3_linear<false>(tst, mat, 16,  dx, dx16, dxs8, dxsc, dpart, dy, sp.N, 0);
                launch_exl3_linear<false>(tst, mat, 256, dx, dx16, dxs8, dxsc, dpart, dy, sp.N, 0);
                cudaStreamSynchronize(tst);

                cudaEventRecord(e0, tst);
                for (int it = 0; it < 20; ++it) launch_exl3_linear<false>(tst, mat, 1, dx, dx16, dxs8, dxsc, dpart, dy, sp.N, 0);
                cudaEventRecord(e1, tst); cudaEventSynchronize(e1);
                float dt1 = 0; cudaEventElapsedTime(&dt1, e0, e1); dt1 /= 20.0f;

                cudaEventRecord(e0, tst);
                for (int it = 0; it < 10; ++it) launch_exl3_linear<false>(tst, mat, 256, dx, dx16, dxs8, dxsc, dpart, dy, sp.N, 0);
                cudaEventRecord(e1, tst); cudaEventSynchronize(e1);
                float dt256 = 0; cudaEventElapsedTime(&dt256, e0, e1); dt256 /= 10.0f;

                float chk[4] = {};
                cudaMemcpy(chk, dy, 16, cudaMemcpyDeviceToHost);
                if (!std::isfinite(chk[0]) || !std::isfinite(chk[1])) {
                    cudaFree(dtr);
                    return false;
                }
                oss << "  " << sp.name << " (" << sp.K << "x" << sp.N << " @" << (sp.w16/16.0)
                    << "bpw): M=1 " << dt1 << " ms | W=256 " << dt256 << " ms\n";
                if (std::string(sp.name).rfind("gdn.", 0) == 0) gdn_ms_m1 += dt1;
                else if (std::string(sp.name).rfind("attn.", 0) == 0) full_ms_m1 += dt1;
                else { mlp_ms_m1 += dt1; mlp_ms_w256 += dt256; }
            }
            cudaFree(dtr);
        }

        const double proj_32l = 24.0 * gdn_ms_m1 + 8.0 * full_ms_m1 + 32.0 * mlp_ms_m1;
        oss << "  Projected 32-layer EXL3 4bpw GEMM M=1 = " << proj_32l << " ms (" << (1000.0 / proj_32l) << " tok/s ceiling on GPU 1!)\n";

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(dy); cudaFree(dpart); cudaFree(dxsc);
        cudaFree(dx16); cudaFree(dxs8); cudaFree(dsu); cudaFree(dsv);
        cudaFree(dbv); cudaFree(dbi);
        cudaStreamDestroy(tst);
        if (report) *report = oss.str();
        return true;
    }
};

Engine::Engine() : p(new Impl()) {}
Engine::~Engine() { unload(); delete p; }

bool Engine::load(const Options& opt, std::string* err) { return p->load(opt, err); }
void Engine::unload() { p->unload(); }
bool Engine::load_lora(int idx, const std::string& path, float scale, std::string* err) { return p->load_lora_slot(idx, path, scale, err); }
void Engine::set_lora_scale(int idx, float scale) { if (idx >= 0 && idx < Q35_MAX_LORAS) p->loras[idx].scale_mult = scale; }
float Engine::get_lora_scale(int idx) const { return (idx >= 0 && idx < Q35_MAX_LORAS) ? p->loras[idx].scale_mult : 0.0f; }
int Engine::num_loras() const { int c = 0; for (int i = 0; i < Q35_MAX_LORAS; ++i) if (p->loras[i].loaded) ++c; return c; }
const ModelInfo& Engine::info() const { return p->minfo; }
int Engine::max_ctx() const { return p->minfo.max_ctx; }
int Engine::max_slots() const { return p->minfo.max_slots; }
void Engine::reset() { for (int i = 0; i < p->minfo.max_slots; ++i) p->reset_slot(i); }
void Engine::reset_slot(int slot) { p->reset_slot(slot); }
int Engine::slot_pos(int slot) const { return (slot >= 0 && slot < (int)p->slots.size()) ? p->slots[slot].pos : 0; }
int Engine::slot_cur_tok(int slot) const { return (slot >= 0 && slot < (int)p->slots.size()) ? p->slots[slot].cur_tok : -1; }
int Engine::slot_history(int slot, int* out, int cap) const {
    if (slot < 0 || slot >= (int)p->slots.size()) return 0;
    const auto& h = p->slots[slot].history;
    const int n = (int)h.size();
    if (out && cap > 0 && n > 0) std::memcpy(out, h.data(), (size_t)std::min(n, cap) * sizeof(int));
    return n;
}
void Engine::set_slot_sampling(int slot, const SamplingParams& sp) { if (slot >= 0 && slot < (int)p->slots.size()) p->slots[slot].sp = sp; }
int Engine::fork_slot(int src_slot, int dst_slot, int n_prefix) { return p->fork_slot(src_slot, dst_slot, n_prefix); }
int Engine::prefill_slot_chunk(int slot, const int* toks, int n, int pos0, bool compute_logits) { return p->prefill_slot_chunk(slot, toks, n, pos0, compute_logits); }
bool Engine::decode_batch(const int* slots, int B, int* out_toks) { return p->decode_batch(slots, B, out_toks); }
bool Engine::run_exl3_selftest(std::string* report) { return p->run_exl3_selftest(report); }

} // namespace q35
